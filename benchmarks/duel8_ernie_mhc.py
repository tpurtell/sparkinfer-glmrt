"""Duel #8 harness: ERNIE 5.5 Flash mHC programs (hidden 4096, four streams).

Ops, as the engine launches them around every attention and MLP sublayer:
  pre       ``ernie55_mhc_pre``: projection + Gram partials, then the finalizer
  post      ``dsv4_mhc_post`` (Flash geometry): the stream update
  post_pre  the stream update followed by the next site's pre, as two programs
            (post, then pre on its output): what the engine launches today
  post_pre_fused
            the same work through ``compile_ernie55_mhc_post_pre_aot`` in a tree
            that has it; a tree without it (the base) runs post and then pre
  head      ``ernie55_mhc_head``: terminal collapse + RMSNorm

Roles:
  drive     interleaved timing of several source trees (``--arm name=root``, reference first),
            warm CUDA graph replay and a cold replay after an L2 flush
  export    CPU-only compile + export for one SM target with resources and SASS opcodes,
            including the shared DeepSeek V4 Pro and GLM5 Flash mHC programs
  sanitize  small launches of every op for a compute-sanitizer run of this process
  profile   repeated graph replays of one op and row count, for nsys

The oracle is float64 torch written from the model definition, independent of the kernels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

import torch

H = 4096
K = 4 * H
MIXES = 24
SPLITS = 64
EPS = 1.0e-6
SINKHORN = 20
POST_ALPHA = 2.0
OPS = ("post_pre", "post_pre_fused", "post", "pre", "head")
PREFILL_ROWS = (128, 256, 512, 1024, 2048, 2752, 4096)
DECODE_ROWS = (1, 2, 4, 8, 16, 32, 64, 80)
ROW_SETS = DECODE_ROWS + PREFILL_ROWS


def build_programs(only=OPS, variant=None) -> dict:
    """The ERNIE mHC programs of whichever b12x tree is importable now (``variant``: a
    partial-kernel layout of the candidate tree, for experiments)."""
    from b12x.integration.cuteafd import dsv4_mhc, ernie55_mhc
    from b12x.integration.cuteafd._common import FLASH

    programs = {}
    extra = {} if variant is None else dict(variant=tuple(variant))
    pair = "post_pre" in only or "post_pre_fused" in only
    if "pre" in only or pair:
        programs["pre"] = ernie55_mhc.compile_ernie55_mhc_pre_aot(**extra)
    if "post" in only or pair:
        programs["post"] = dsv4_mhc.compile_dsv4_mhc_post_aot(FLASH)
    if "head" in only:
        programs["head"] = ernie55_mhc.compile_ernie55_mhc_head_aot()
    if "post_pre_fused" in only and hasattr(ernie55_mhc, "compile_ernie55_mhc_post_pre_aot"):
        programs["post_pre_fused"] = ernie55_mhc.compile_ernie55_mhc_post_pre_aot(**extra)
    return programs


def load_programs(arm: str, root: str, cache_dir: str, only=OPS) -> dict:
    """Compile one arm's programs from its own source tree in this process (private compile cache)."""
    for name in [m for m in sys.modules if m == "b12x" or m.startswith("b12x.")]:
        del sys.modules[name]
    os.environ["B12X_COMPILE_CACHE_DIR"] = cache_dir
    sys.path.insert(0, root)
    try:
        import b12x

        found = Path(b12x.__file__).resolve().parents[1]
        if found != Path(root).resolve():
            raise RuntimeError(f"{arm}: b12x resolved to {found}, expected {root}")
        return build_programs(only)
    finally:
        sys.path.remove(root)


class Data:
    """Inputs shared by every arm: streams, a sublayer delta, previous coefficients, weights."""

    def __init__(self, max_rows: int, seed: int = 8, device: str = "cuda", scale: float = 0.3):
        g = torch.Generator(device="cpu").manual_seed(seed)

        def rand(*shape, std=1.0, dtype=torch.float32):
            return (torch.randn(*shape, generator=g) * std).to(dtype).to(device)

        self.max_rows = max_rows
        common = torch.randn(max_rows, 1, H, generator=g)
        streams = (0.7 * common + 0.7 * torch.randn(max_rows, 4, H, generator=g)) * scale
        self.residual = streams.to(torch.bfloat16).to(device)
        self.x = rand(max_rows, H, std=scale, dtype=torch.bfloat16)
        self.prev_post = (2.0 * torch.sigmoid(torch.randn(max_rows, 4, generator=g))).to(device)
        self.prev_comb = torch.softmax(torch.randn(max_rows, 4, 4, generator=g) * 1.5, dim=-1).to(device)
        self.fn = rand(K, MIXES, std=0.05)
        self.scale = torch.tensor([0.4, 0.3, 0.5], dtype=torch.float32, device=device)
        self.base = rand(MIXES, std=0.5)
        self.norm = (torch.randn(H, generator=g) * 0.2 + 1.0).to(torch.bfloat16).to(device)
        self.fn_head = rand(K, 4, std=0.05)
        self.scale_head = torch.tensor([0.4], dtype=torch.float32, device=device)
        self.base_head = rand(4, std=0.5)

    def rows(self, index) -> "Data":
        """A Data holding the listed rows (weights shared)."""
        other = object.__new__(Data)
        other.__dict__.update(self.__dict__)
        index = torch.as_tensor(index, device=self.residual.device)
        other.max_rows = int(index.numel())
        for name in ("residual", "x", "prev_post", "prev_comb"):
            setattr(other, name, getattr(self, name)[index].contiguous())
        return other


OUTPUTS = {
    "pre": ("post", "comb", "y", "scratch"),
    "post": ("residual_out",),
    "post_pre": ("residual_out", "post", "comb", "y", "scratch"),
    "post_pre_fused": ("residual_out", "post", "comb", "y", "scratch"),
    "head": ("collapsed", "head_out"),
}
# Bits that leave the op. Scratch is compared too (a same-layout tree writes the same partials).
RESULTS = {op: tuple(n for n in names if n != "scratch") for op, names in OUTPUTS.items()}


class Arm:
    """One tree's programs on shared inputs with its own outputs and scratch."""

    GUARD = 4

    def __init__(self, programs: dict, data: Data):
        self.programs, self.data = programs, data
        dev, rows = data.residual.device, data.max_rows
        nan = float("nan")
        self.residual_out = torch.full((rows, 4, H), nan, dtype=torch.bfloat16, device=dev)
        self.post = torch.full((rows, 4), nan, dtype=torch.float32, device=dev)
        self.comb = torch.full((rows, 4, 4), nan, dtype=torch.float32, device=dev)
        self.y = torch.full((rows, H), nan, dtype=torch.bfloat16, device=dev)
        self.collapsed = torch.full((rows, H), nan, dtype=torch.bfloat16, device=dev)
        self.head_out = torch.full((rows, H), nan, dtype=torch.bfloat16, device=dev)
        # Exactly the planned workspace, followed by a guard the launch must not touch.
        words = rows * SPLITS * 25
        if "pre" in programs:
            assert programs["pre"].scratch_bytes(rows)["scratch"] == 4 * words
        self._scratch = torch.full((words + self.GUARD,), nan, dtype=torch.float32, device=dev)
        self._scratch[words:] = 17.0
        self.scratch = self._scratch[:words]
        self._graphs = {}

    @property
    def fused(self) -> bool:
        return "post_pre_fused" in self.programs

    def guard_intact(self) -> bool:
        return bool((self._scratch[-self.GUARD:] == 17.0).all())

    def poison(self):
        for name in ("residual_out", "post", "comb", "y", "collapsed", "head_out", "scratch"):
            getattr(self, name).fill_(float("nan"))

    def launch(self, op: str, rows: int):
        d, p = self.data, self.programs
        stream_weights = (d.fn, d.scale, d.base, d.norm)
        results = (self.post, self.comb, self.y, self.scratch)
        if op == "pre":
            p["pre"].launch(d.residual, *stream_weights, *results, scalars=(rows,))
        elif op == "post":
            p["post"].launch(d.x, d.residual, d.prev_post, d.prev_comb, self.residual_out, scalars=(rows,))
        elif op == "post_pre_fused" and self.fused:
            p["post_pre_fused"].launch(d.x, d.residual, d.prev_post, d.prev_comb, *stream_weights,
                                       self.residual_out, *results, scalars=(rows,))
        elif op in ("post_pre", "post_pre_fused"):
            p["post"].launch(d.x, d.residual, d.prev_post, d.prev_comb, self.residual_out, scalars=(rows,))
            p["pre"].launch(self.residual_out, *stream_weights, *results, scalars=(rows,))
        elif op == "head":
            p["head"].launch(d.residual, d.fn_head, d.scale_head, d.base_head, d.norm, self.collapsed,
                             self.head_out, scalars=(rows,))
        else:
            raise ValueError(op)

    def graph(self, op: str, rows: int):
        key = (op, rows)
        if key not in self._graphs:
            self.launch(op, rows)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self.launch(op, rows)
            self._graphs[key] = g
        return self._graphs[key]

    def run(self, op: str, rows: int, *, graph: bool = False, scratch: bool = False) -> dict:
        """Poison, launch, and return clones of the op's outputs for the live rows."""
        self.poison()
        if graph:
            self.graph(op, rows).replay()
        else:
            self.launch(op, rows)
        torch.cuda.synchronize()
        names = OUTPUTS[op] if scratch else RESULTS[op]
        out = {}
        for name in names:
            value = getattr(self, name)
            if name == "scratch":
                value = value.view(self.data.max_rows, SPLITS, 25)
            out[name] = value[:rows].clone()
            if rows < self.data.max_rows and name != "scratch":
                assert torch.isnan(value[rows:].float()).all(), f"{op}: {name} written past row {rows}"
        assert self.guard_intact(), f"{op}: scratch guard overwritten"
        return out

    def time(self, op: str, rows: int, iters: int) -> float:
        """Mean microseconds per warm graph replay."""
        g = self.graph(op, rows)
        g.replay()
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(iters):
            g.replay()
        b.record()
        b.synchronize()
        return a.elapsed_time(b) * 1000.0 / iters

    def time_cold(self, op: str, rows: int, flush, samples: int) -> float:
        """Median microseconds of one replay that follows an L2 flush."""
        g = self.graph(op, rows)
        got = []
        for _ in range(samples):
            flush()
            torch.cuda.synchronize()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            g.replay()
            b.record()
            b.synchronize()
            got.append(a.elapsed_time(b) * 1000.0)
        return statistics.median(got)


def bits(value: torch.Tensor) -> torch.Tensor:
    return value.contiguous().view(torch.int16 if value.dtype == torch.bfloat16 else torch.int32)


def same_bits(a: dict, b: dict, names=None) -> bool:
    return all(torch.equal(bits(a[n]), bits(b[n])) for n in (names or a))


def digest(out: dict) -> str:
    h = hashlib.sha256()
    for name in sorted(out):
        h.update(bits(out[name]).cpu().numpy().tobytes())
    return h.hexdigest()


# ---- float64 oracle --------------------------------------------------------------------
def oracle_post(d: Data, rows) -> torch.Tensor:
    r, x = d.residual[rows].double(), d.x[rows].double()
    return torch.einsum("tij,tih->tjh", d.prev_comb[rows].double(), r) \
        + d.prev_post[rows].double().unsqueeze(-1) * x.unsqueeze(1)


def oracle_pre(d: Data, residual: torch.Tensor) -> dict:
    """ERNIE pre on BF16 streams ``residual`` [n,4,H]: eps outside the projection sqrt, 20 Sinkhorn steps."""
    r = residual.double()
    flat = r.flatten(1)
    rms_inv = 1.0 / (flat.square().mean(-1, keepdim=True).sqrt() + EPS)
    mixes = flat @ d.fn.double() * rms_inv
    scale, base = d.scale.double(), d.base.double()
    pre = torch.sigmoid(mixes[:, :4] * scale[0] + base[:4]) + EPS
    post = torch.sigmoid(mixes[:, 4:8] * scale[1] + base[4:8]) * POST_ALPHA
    comb = mixes[:, 8:].view(-1, 4, 4) * scale[2] + base[8:].view(1, 4, 4)
    comb = torch.softmax(comb, dim=-1) + EPS
    comb = comb / (comb.sum(dim=-2, keepdim=True) + EPS)
    for _ in range(SINKHORN - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + EPS)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + EPS)
    mixed = (pre.unsqueeze(-1) * r).sum(dim=1)
    y = mixed * torch.rsqrt(mixed.square().mean(-1, keepdim=True) + EPS) * d.norm.double()
    gram = torch.einsum("tih,tjh->tij", r, r)
    return dict(post=post, comb=comb, y=y, mixes=flat @ d.fn.double(), square=flat.square().sum(-1), gram=gram)


def oracle_head(d: Data, rows, collapsed=None) -> dict:
    r = d.residual[rows].double()
    flat = r.flatten(1)
    rms_inv = torch.rsqrt(flat.square().mean(-1, keepdim=True) + EPS)
    mix = flat @ d.fn_head.double() * rms_inv
    pre = torch.sigmoid(mix * d.scale_head.double() + d.base_head.double()) + EPS
    ref = (pre.unsqueeze(-1) * r).sum(dim=1)
    # The head writes BF16 before the final norm: the norm is checked on the stored values.
    kept = (ref.to(torch.bfloat16) if collapsed is None else collapsed).double()
    out = kept * torch.rsqrt(kept.square().mean(-1, keepdim=True) + EPS) * d.norm.double()
    return dict(collapsed=ref, head_out=out)


def oracle(d: Data, op: str, rows, got=None) -> dict:
    """float64 reference of ``op`` for the listed rows.

    A second stage that reads a stored BF16 result (pre after post, the head's final norm) is
    referenced on the stored values in ``got`` when given; those are checked against float64
    themselves, and a BF16 rounding tie in the first stage is not an error of the second.
    """
    if op == "post":
        return dict(residual_out=oracle_post(d, rows))
    if op == "head":
        return oracle_head(d, rows, None if got is None else got["collapsed"])
    if op == "pre":
        return oracle_pre(d, d.residual[rows])
    updated = oracle_post(d, rows)
    ref = oracle_pre(d, updated.to(torch.bfloat16) if got is None else got["residual_out"])
    ref["residual_out"] = updated
    return ref


# One BF16 ULP with an absolute FP32 reduction allowance at cancellation; FP32 outputs to FP32
# reduction error. These are the bars of the checkpoint qualification (qualify/ernie55_flash/mhc.py).
BF16_RTOL, BF16_ATOL_OF_MAX = 1 / 128, 2e-6
F32_RTOL, F32_ATOL = 3e-5, 3e-6


def check(actual: torch.Tensor, expected: torch.Tensor) -> dict:
    """Error of one output against the float64 oracle; ``ok`` when inside the fixed bars."""
    a, e = actual.double(), expected
    finite = bool(torch.isfinite(actual.float()).all())
    nonzero = float(torch.count_nonzero(actual)) / actual.numel()
    err = (a - e).abs()
    if actual.dtype == torch.bfloat16:
        bound = BF16_ATOL_OF_MAX * e.abs().max() + BF16_RTOL * e.abs()
        mismatch = float((actual != e.to(torch.bfloat16)).double().mean())
    else:
        bound = F32_ATOL + F32_RTOL * e.abs()
        mismatch = None
    return dict(ok=finite and nonzero > 0.99 and bool((err <= bound).all()), finite=finite, nonzero=nonzero,
                max_abs=float(err.max()), max_rel=float((err / e.abs().clamp_min(1e-30)).max()),
                worst_of_bound=float((err / bound).max()), bf16_mismatch=mismatch)


def check_partials(scratch: torch.Tensor, ref: dict) -> dict:
    """Summed FP32 partials (square sum, 24 mixes, 10 Gram pairs) against float64."""
    sums = scratch.double()[:, :32].sum(1)
    gram = scratch.double()[:, 32:, :10].sum(1)
    pairs = ((0, 0), (1, 1), (2, 2), (3, 3), (0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    gref = torch.stack([ref["gram"][:, a, b] for a, b in pairs], dim=1)
    mix_scale = ref["square"].sqrt().unsqueeze(-1) * 0.05 * 1.0   # |row| * fn std: the projection's natural size
    return dict(square_rel=float(((sums[:, 0] - ref["square"]).abs() / ref["square"]).max()),
                mix_err_of_scale=float(((sums[:, 1:] - ref["mixes"]).abs() / mix_scale).max()),
                gram_rel_of_diag=float(((gram - gref).abs() / ref["square"].unsqueeze(-1)).max()))


# ---- measurement -----------------------------------------------------------------------
def nvml_snapshot():
    try:
        import pynvml as nv

        nv.nvmlInit()
        uuid = str(torch.cuda.get_device_properties(0).uuid)
        h = nv.nvmlDeviceGetHandleByUUID(uuid if uuid.startswith("GPU-") else "GPU-" + uuid)

        def read(fn):
            try:
                return fn()
            except nv.NVMLError:
                return None

        return dict(uuid=uuid,
                    temperature_c=read(lambda: nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)),
                    power_w=read(lambda: nv.nvmlDeviceGetPowerUsage(h) / 1000),
                    power_limit_w=read(lambda: nv.nvmlDeviceGetEnforcedPowerLimit(h) / 1000),
                    sm_clock_mhz=read(lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)),
                    mem_clock_mhz=read(lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM)),
                    throttle_reasons=read(lambda: nv.nvmlDeviceGetCurrentClocksThrottleReasons(h)))
    except Exception as error:  # diagnostics only
        return dict(error=str(error))


def make_flush(megabytes: int = 768):
    """A pass over a buffer several times the L2 size: evicts every op input and weight."""
    a = torch.zeros(megabytes << 18, dtype=torch.int32, device="cuda")

    def flush():
        a.add_(1)

    return flush


def drive(roots: dict, output: Path, *, ops=OPS, row_sets=ROW_SETS, pairs: int = 7, target_ms: float = 25.0,
          cold_samples: int = 9, cache_root: str = "/tmp/duel8-cc"):
    """Interleaved table: per (op, rows), ``pairs`` rounds over every arm in rotating order, same inputs."""
    names = list(roots)
    ref = names[0]
    programs = {arm: load_programs(arm, roots[arm], f"{cache_root}/{arm}") for arm in names}
    data = Data(max(row_sets))
    arms = {arm: Arm(programs[arm], data) for arm in names}
    flush = make_flush()
    meta = dict(device=torch.cuda.get_device_name(0), roots=roots, pairs=pairs, target_ms=target_ms,
                cold_samples=cold_samples, gpu=nvml_snapshot(), nvml=[],
                fused={arm: arms[arm].fused for arm in names})
    results = []
    for op in ops:
        for rows in row_sets:
            before = nvml_snapshot()
            sha = {arm: digest(a.run(op, rows, graph=True)) for arm, a in arms.items()}
            iters = {arm: max(3, min(4000, int(target_ms * 1000 / max(a.time(op, rows, 2), 1.0))))
                     for arm, a in arms.items()}
            samples = {arm: [] for arm in names}
            cold = {arm: [] for arm in names}
            for pair in range(pairs):
                order = names[pair % len(names):] + names[:pair % len(names)]
                for arm in order:
                    samples[arm].append(arms[arm].time(op, rows, iters[arm]))
            for pair in range(3):
                order = names[pair % len(names):] + names[:pair % len(names)]
                for arm in order:
                    cold[arm].append(arms[arm].time_cold(op, rows, flush, cold_samples))
            row = dict(op=op, rows=rows)
            for arm in names:
                v = samples[arm]
                ratios = [b / x for b, x in zip(samples[ref], v)]
                row[arm] = dict(us=statistics.median(v), min=min(v), max=max(v),
                                speedup=statistics.median(ratios), speedup_min=min(ratios),
                                speedup_max=max(ratios), cold_us=statistics.median(cold[arm]),
                                cold_speedup=statistics.median(cold[ref]) / statistics.median(cold[arm]),
                                same_bits=sha[arm] == sha[ref], samples=v, cold_samples=cold[arm])
            results.append(row)
            meta["nvml"].append(dict(op=op, rows=rows, before=before, after=nvml_snapshot()))
            print("DUEL8 " + json.dumps({k: (dict(us=round(v["us"], 2), x=round(v["speedup"], 3),
                                                  cold_us=round(v["cold_us"], 1), cold_x=round(v["cold_speedup"], 3),
                                                  same_bits=v["same_bits"])
                                             if isinstance(v, dict) else v) for k, v in row.items()}), flush=True)
            output.write_text(json.dumps(dict(meta=meta, results=results), indent=1) + "\n")
    return results


# ---- offline resources -----------------------------------------------------------------
def inspect(compile_fn, directory: Path) -> list[dict]:
    """Resource usage and SASS opcode counts of an exported program, per kernel (cuobjdump; no launch)."""
    import collections
    import importlib.util
    import re

    from b12x.integration.cuteafd._common import exportable_compilation

    directory.mkdir(parents=True, exist_ok=True)
    with exportable_compilation():
        program = compile_fn()
        program.export_to_c(str(directory), "duel8", "duel8_native")
    tool = Path(os.environ.get("CUTEAFD_SOURCE_ROOT", "/workspace/cuteafd")) \
        / "scripts/qualify/deepseek_v41/inspect-cute-object.py"
    spec = importlib.util.spec_from_file_location("duel8_cuda_images", tool)
    inspector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inspector)
    kernels = []
    for index, (_, blob) in enumerate(inspector.cuda_images((directory / "duel8.o").read_bytes())):
        cubin = directory / f"duel8-{index}.cubin"
        cubin.write_bytes(blob)
        dump = "/usr/local/cuda/bin/cuobjdump"
        resources = subprocess.check_output([dump, "--dump-resource-usage", str(cubin)], text=True)
        sass = subprocess.check_output([dump, "--dump-sass", str(cubin)], text=True)
        (directory / f"duel8-{index}.sass").write_text(sass)
        usage, name = {}, None
        for line in resources.splitlines():
            found = re.search(r"Function (\S+?):", line)
            if found:
                name = found[1]
            fields = dict(re.findall(r"\b(REG|STACK|SHARED|LOCAL|CONSTANT\[\d+\]|TEXTURE|SURFACE|SAMPLER):(\d+)", line))
            if name and fields:
                usage[name] = {k: int(v) for k, v in fields.items()}
        name, counts, text = None, {}, {}
        for line in sass.splitlines():
            found = re.search(r"Function : (\S+)", line)
            if found:
                name = found[1]
                counts[name] = collections.Counter()
                text[name] = hashlib.sha256()
                continue
            found = re.match(r"\s*/\*[0-9a-f]{4,}\*/\s+(([A-Z][A-Z0-9_.]*).*?)\s*/\*", line)
            if name and found:
                counts[name][found[2].split(".")[0]] += 1
                text[name].update(found[1].encode())
        for fn, histogram in counts.items():
            kernels.append(dict(function=re.sub(r"_object_at_.*", "", fn)[-64:], resources=usage.get(fn),
                                instructions=sum(histogram.values()),
                                ldl=histogram.get("LDL", 0), stl=histogram.get("STL", 0),
                                opcodes=dict(histogram.most_common(30)),
                                sass_sha256=text[fn].hexdigest()[:16]))
    return kernels


def census_programs() -> dict:
    """Compile thunks: the ERNIE programs, and the shared mHC programs of V4 Pro (7168) and GLM5 Flash (5120)."""
    from b12x.integration.cuteafd import dsv4_mhc, ernie55_mhc, glmf
    from b12x.integration.cuteafd._common import FLASH, PRO

    out = {
        "ernie55_mhc_pre": ernie55_mhc.compile_ernie55_mhc_pre_aot,
        "ernie55_mhc_head": ernie55_mhc.compile_ernie55_mhc_head_aot,
        "ernie55_mhc_post(dsv4 flash)": lambda: dsv4_mhc.compile_dsv4_mhc_post_aot(FLASH),
    }
    if hasattr(ernie55_mhc, "compile_ernie55_mhc_post_pre_aot"):
        out["ernie55_mhc_post_pre"] = ernie55_mhc.compile_ernie55_mhc_post_pre_aot
    for label, g in (("v4pro7168", PRO), ("glm5flash5120", glmf.mhc_geometry())):
        out[f"{label}_mhc_pre"] = lambda g=g: dsv4_mhc.compile_dsv4_mhc_pre_aot(g)
        out[f"{label}_mhc_post"] = lambda g=g: dsv4_mhc.compile_dsv4_mhc_post_aot(g)
        out[f"{label}_mhc_post_pre_decode"] = lambda g=g: dsv4_mhc.compile_dsv4_mhc_post_pre_aot(g, max_rows=1)
        out[f"{label}_mhc_post_pre_block_m"] = lambda g=g: dsv4_mhc.compile_dsv4_mhc_post_pre_aot(g, max_rows=4096)
        out[f"{label}_mhc_head"] = lambda g=g: dsv4_mhc.compile_dsv4_mhc_head_aot(g)
    return out


def export(output: Path, *, target: int = 120, label: str = "arm"):
    """CPU-only: compile and export every program for ``target`` with resources and SASS."""
    from b12x._lib.aot_target import describe_target

    describe_target(target)
    report = {}
    for name, thunk in census_programs().items():
        stem = name.replace("(", "_").replace(")", "").replace(" ", "_")
        report[name] = inspect(thunk, output / f"{label}-sm{target}" / stem)
        print("DUEL8_EXPORT " + json.dumps(dict(arm=label, target=target, program=name, kernels=report[name])),
              flush=True)
    if torch.cuda.is_initialized():
        raise RuntimeError("offline export initialized CUDA")
    (output / f"{label}-sm{target}-programs.json").write_text(json.dumps(report, indent=1) + "\n")


SANITIZE_ROWS = (1, 5, 33, 80, 130)


def sanitize():
    """Small launches of every op (single rows, partial and several row blocks); outputs must be finite."""
    programs = build_programs()
    data = Data(max(SANITIZE_ROWS))
    arm = Arm(programs, data)
    for op in OPS:
        for rows in SANITIZE_ROWS:
            out = arm.run(op, rows)
            if not all(bool(torch.isfinite(v.float()).all()) for v in out.values()):
                raise SystemExit(f"non-finite output: {op} rows={rows}")
        print("DUEL8_SANITIZE " + json.dumps(dict(op=op, rows=SANITIZE_ROWS, fused=arm.fused)), flush=True)


def profile(ops, row_sets, launches: int, variant=None):
    """Direct launches of each cell for nsys (graph replays carry no per-kernel records)."""
    programs = build_programs(tuple(ops), variant)
    arm = Arm(programs, Data(max(row_sets)))
    for op in ops:
        for rows in row_sets:
            for _ in range(launches):
                arm.launch(op, rows)
            torch.cuda.synchronize()
            print("DUEL8_PROFILE " + json.dumps(dict(op=op, rows=rows, launches=launches, variant=variant,
                                                     graph_us=arm.time(op, rows, 200))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="role", required=True)
    d = sub.add_parser("drive")
    d.add_argument("--arm", action="append", required=True, help="name=source-root, the reference arm first")
    d.add_argument("--output", type=Path, required=True)
    d.add_argument("--pairs", type=int, default=7)
    d.add_argument("--ops", default=",".join(OPS))
    d.add_argument("--rows", default=",".join(str(r) for r in ROW_SETS))
    e = sub.add_parser("export")
    e.add_argument("--path", required=True, help="source root of the tree to export")
    e.add_argument("--output", type=Path, required=True)
    e.add_argument("--label", default="arm")
    e.add_argument("--target", type=int, default=120)
    z = sub.add_parser("sanitize")
    z.add_argument("--path", default=str(Path(__file__).resolve().parents[1]), help="source root to sanitize")
    p = sub.add_parser("profile")
    p.add_argument("--path", default=str(Path(__file__).resolve().parents[1]))
    p.add_argument("--ops", required=True)
    p.add_argument("--rows", required=True)
    p.add_argument("--launches", type=int, default=200)
    p.add_argument("--variant", default=None, help="candidate partial layout, e.g. lane:8:8:0")
    args = parser.parse_args()
    if args.role == "drive":
        drive(dict(a.split("=", 1) for a in args.arm), args.output, pairs=args.pairs,
              ops=tuple(args.ops.split(",")), row_sets=tuple(int(r) for r in args.rows.split(",")))
    elif args.role == "export":
        sys.path.insert(0, args.path)
        export(args.output, target=args.target, label=args.label)
    elif args.role == "sanitize":
        sys.path.insert(0, args.path)
        sanitize()
    else:
        sys.path.insert(0, args.path)
        variant = None if args.variant is None else tuple(int(t) if t.isdigit() else t for t in args.variant.split(":"))
        profile(args.ops.split(","), [int(r) for r in args.rows.split(",")], args.launches, variant)


if __name__ == "__main__":
    main()
