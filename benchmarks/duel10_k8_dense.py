"""Duel #10 harness: shared dense trellis linears (native ABI v1) at wide prefill rows.

The op is one ``trellis_linear`` core launch as the engine issues it between the H128 input
and output transforms: BF16 rotated activations [rows,K], a K8/K6 trellis payload, K128 block
scales, F32 output [rows,N].

Roles:
  drive     interleaved timing of several source trees (``--arm name=root``, reference first),
            warm CUDA graph replay and a cold replay after an L2 flush, with a bit comparison
  profile   repeated direct launches of the listed shapes and row counts, for nsys
  export    CPU-only compile + export for one SM target with resources and SASS opcodes
  sanitize  small launches of every route for a compute-sanitizer run of this process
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

import numpy as np
import torch

PREFILL_ROWS = (128, 256, 512, 1024, 2048, 2752, 4096)
DECODE_ROWS = (1, 2, 4, 8, 16, 32, 64, 80)
ROW_SETS = DECODE_ROWS + PREFILL_ROWS
MAX_ROWS = 4096

# (name, K, N, storage side); CuteAFD export_b12x_dense_trellis_k6_aot.ERNIE55F_SHAPES.
ERNIE = (
    ("ernie55f_q_a_group", 4096, 1024, 1),
    ("ernie55f_kv_comp", 4096, 512, 1),
    ("ernie55f_kv_a_stored", 4096, 640, 1),
    ("ernie55f_hca_q_up", 1024, 32768, 1),
    ("ernie55f_q_b_hca_tp2", 1024, 16384, 1),
    ("ernie55f_hca_gate", 1024, 8192, 1),
    ("ernie55f_hca_gate_tp2", 1024, 4096, 1),
    ("ernie55f_hca_o", 8192, 4096, 1),
    ("ernie55f_hca_o_tp2", 4096, 4096, 2),
    ("ernie55f_mla_o", 16384, 4096, 1),
    ("ernie55f_latent_in", 4096, 2048, 1),
    ("ernie55f_latent_out", 2048, 4096, 1),
    ("ernie55f_shared_down_tp2", 1024, 4096, 2),
    ("ernie55f_dense_up", 4096, 14336, 1),
    ("ernie55f_dense_down", 14336, 4096, 1),
    ("ernie55f_dense_up_tp2", 4096, 7168, 1),
    ("ernie55f_dense_down_tp2", 7168, 4096, 2),
)
# Shared families: (name, K, N, side, bits, codebook). The K4/E4M3 rows are the DeepSeek V4
# dense core (CuteAFD export_b12x_exlr8_dense_aot.NATIVE_TRELLIS_GEOMETRIES).
SHARED = (
    ("glmf_kda_qkv_tp2", 4096, 4096, 1, 8, "mcg"),
    ("glmf_q_a", 4096, 1536, 1, 8, "mcg"),
    ("glmf_q_b_tp2", 1536, 8192, 1, 8, "mcg"),
    ("glmf_o_tp2", 8192, 4096, 2, 8, "mcg"),
    ("glmf_dense_gate_up_tp2", 4096, 6144, 1, 8, "mcg"),
    ("glmf_dense_down_tp2", 6144, 4096, 2, 8, "mcg"),
    ("glmf_shared_gate_up", 4096, 2048, 1, 8, "mcg"),
    ("glmf_shared_down", 2048, 4096, 1, 8, "mcg"),
    ("kimi_kda_o_tp2", 6144, 7168, 2, 8, "mcg"),
    ("kimi_shared_gate_up_tp2", 7168, 3072, 1, 8, "mcg"),
    ("kimi_shared_down_tp2", 3072, 7168, 2, 8, "mcg"),
    ("kimi_latent_up", 3584, 7168, 1, 8, "mcg"),
    ("kimi_mla_q_a", 7168, 1536, 1, 8, "mcg"),
    ("kimi_mla_kv_a_padded", 7168, 640, 1, 8, "mcg"),
    ("kimi_mla_q_b_tp2", 1536, 9216, 1, 8, "mcg"),
    ("muse_q_tp2", 8192, 4096, 1, 8, "mcg"),
    ("muse_kv_tp2", 8192, 512, 1, 8, "mcg"),
    ("muse_o_tp2", 4096, 8192, 2, 8, "mcg"),
    ("muse_post_expert_tp2", 2048, 8192, 2, 8, "mcg"),
    ("glm_q_a", 6144, 2048, 1, 8, "mcg"),
    ("glm_dense_gate_up_tp2", 6144, 6144, 1, 8, "mcg"),
    ("k6_ernie55f_dense_up_tp2", 4096, 7168, 1, 6, "mul1"),
    ("k6_ernie55f_latent_in", 4096, 2048, 1, 6, "mul1"),
    ("k6_ernie55f_hca_gate", 1024, 8192, 1, 6, "mul1"),
    ("k6_kimi_latent_up", 3584, 7168, 1, 6, "mcg"),
    ("k6_kimi_shared_down_tp2", 3072, 7168, 2, 6, "mcg"),
    ("k6_glmf_dense_gate_up_tp2", 4096, 6144, 1, 6, "mcg"),
    ("k6_muse_q_tp2", 8192, 4096, 1, 6, "mcg"),
    ("k6_kimi_kda_o_tp2", 6144, 7168, 2, 6, "mcg"),
    ("k6_kimi_mla_q_a", 7168, 1536, 1, 6, "mcg"),
    ("k6_muse_o_tp2", 4096, 8192, 2, 6, "mcg"),
    ("k6_glm_dense_gate_up_tp2", 6144, 6144, 1, 6, "mcg"),
    ("dsv4_k4096_n6144_s1", 4096, 6144, 1, 4, "e4m3"),
    ("dsv4_k6144_n4096_s2", 6144, 4096, 2, 4, "e4m3"),
    ("dsv4_k1536_n8192_s1", 1536, 8192, 1, 4, "e4m3"),
)


def specs(which="all"):
    """Shape records by group name, family prefix or exact name."""
    table = [dict(name=n, k=k, n=o, side=s, bits=8, codebook="mul1", group="ernie") for n, k, o, s in ERNIE]
    table += [dict(name=n, k=k, n=o, side=s, bits=b, codebook=c, group="shared") for n, k, o, s, b, c in SHARED]
    if which == "all":
        return table
    keys = which.split(",")
    return [t for t in table if t["group"] in keys or t["name"] in keys or any(t["name"].startswith(k + "_") for k in keys)]


def build_program(spec, max_rows=MAX_ROWS):
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot

    return compile_trellis_linear_aot(
        input_features=spec["k"], output_features=spec["n"], bits=spec["bits"], codebook=spec["codebook"],
        sharded_side=spec["side"], rotation_count=1, max_rows=max_rows, input_dtype="bf16")


_ARM_ENV = set()


def enter_tree(arm: str, root: str, cache_dir: str):
    """Make ``root`` the importable b12x of this process (private compile cache per arm).

    ``root@KEY=VALUE;KEY=VALUE`` also sets experiment variables for that arm's import and compile.
    """
    for key in _ARM_ENV:
        os.environ.pop(key, None)
    _ARM_ENV.clear()
    root, _, extra = root.partition("@")
    for item in filter(None, extra.split(";")):
        key, _, value = item.partition("=")
        os.environ[key] = value
        _ARM_ENV.add(key)
    for name in [m for m in sys.modules if m == "b12x" or m.startswith("b12x.")]:
        del sys.modules[name]
    os.environ["B12X_COMPILE_CACHE_DIR"] = cache_dir
    if root in sys.path:
        sys.path.remove(root)
    sys.path.insert(0, root)
    import b12x

    found = Path(b12x.__file__).resolve().parents[1]
    if found != Path(root).resolve():
        raise RuntimeError(f"{arm}: b12x resolved to {found}, expected {root}")


class Data:
    """Inputs of one shape, shared by every arm."""

    def __init__(self, spec, max_rows=MAX_ROWS, seed=10, scale=0.1, device="cuda", unit_scales=False):
        k, n, bits = spec["k"], spec["n"], spec["bits"]
        rng = np.random.default_rng(seed)
        self.spec, self.max_rows = spec, max_rows
        self.raw = rng.integers(0, 256, k * n * bits // 8, dtype=np.uint8)
        self.payload = torch.tensor(self.raw, dtype=torch.uint8, device=device)
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.x = (torch.randn(max_rows, k, generator=g) * scale).to(torch.bfloat16).to(device)
        s = np.ones(k // 128) if unit_scales else rng.uniform(.5, 2, k // 128)
        self.scales = torch.tensor(s, dtype=torch.float16, device=device)
        self.inputs = torch.tensor([self.x.data_ptr()], dtype=torch.int64, device=device)

    def mutate(self, seed):
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.x.copy_((torch.randn(self.x.shape, generator=g) * 0.1).to(torch.bfloat16))


class Arm:
    """One tree's program on shared inputs with its own output and scratch."""

    GUARD = 64

    def __init__(self, program, data: Data, rows_cap=None):
        self.program, self.data = program, data
        spec = data.spec
        self.rows_cap = rows_cap or data.max_rows
        n, splits = spec["n"], (spec["k"] + 1023) // 1024
        dev = data.x.device
        words = self.rows_cap * splits * n
        assert program.scratch_bytes(self.rows_cap)["partial"] == 4 * words
        self._partial = torch.empty(words + self.GUARD, dtype=torch.float32, device=dev)
        self._output = torch.empty(self.rows_cap * n + self.GUARD, dtype=torch.float32, device=dev)
        self.partial = self._partial[:words]
        self.output = self._output[:self.rows_cap * n].view(self.rows_cap, n)
        self._graphs = {}
        self.poison(True)

    def poison(self, scratch=False):
        self._output.fill_(float("nan"))
        self._output[-self.GUARD:] = 17.0
        if scratch:
            self._partial.fill_(float("nan"))
            self._partial[-self.GUARD:] = 17.0

    def guard_intact(self) -> bool:
        return bool((self._output[-self.GUARD:] == 17.0).all() and (self._partial[-self.GUARD:] == 17.0).all())

    def launch(self, rows: int, limit=None):
        d = self.data
        if limit is None:
            limit = torch.cuda.get_device_properties(d.x.device).multi_processor_count * 4
        self.program.launch(d.inputs, d.payload, d.scales, self.partial, self.output.flatten(),
                            scalars=(rows, 0, limit))

    def graph(self, rows: int):
        if rows not in self._graphs:
            self.launch(rows)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self.launch(rows)
            self._graphs[rows] = g
        return self._graphs[rows]

    def run(self, rows: int, *, graph=False, limit=None) -> torch.Tensor:
        """Poison, launch, and return a clone of the live output rows."""
        self.poison()
        if graph:
            self.graph(rows).replay()
        else:
            self.launch(rows, limit)
        torch.cuda.synchronize()
        if rows < self.rows_cap:
            assert torch.isnan(self.output[rows:]).all(), f"output written past row {rows}"
        assert self.guard_intact(), "guard overwritten"
        return self.output[:rows].clone()

    def time(self, rows: int, iters: int) -> float:
        """Mean microseconds per warm graph replay."""
        g = self.graph(rows)
        g.replay()
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(iters):
            g.replay()
        b.record()
        b.synchronize()
        return a.elapsed_time(b) * 1000.0 / iters

    def time_cold(self, rows: int, flush, samples: int, touch_inputs=False) -> float:
        """Median microseconds of one replay that follows an L2 flush.

        ``touch_inputs`` reads the live activations back into L2 after the flush, leaving only
        the payload cold: the engine's state, where the input transform has just written the
        activations and every layer brings its own weights.
        """
        g = self.graph(rows)
        got = []
        for _ in range(samples):
            flush()
            if touch_inputs:
                torch.count_nonzero(self.data.x[:rows])
            torch.cuda.synchronize()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            g.replay()
            b.record()
            b.synchronize()
            got.append(a.elapsed_time(b) * 1000.0)
        return statistics.median(got)


def bits(value: torch.Tensor) -> torch.Tensor:
    return value.contiguous().view(torch.int32)


def digest(value: torch.Tensor) -> str:
    return hashlib.sha256(bits(value).cpu().numpy().tobytes()).hexdigest()[:16]


def make_flush(device="cuda", megabytes=768):
    junk = torch.empty(megabytes * 1024 * 1024 // 4, dtype=torch.float32, device=device)

    def flush():
        junk.add_(1.0)
    return flush


def reference_weight(spec, raw, blocks):
    """Independent decode (tests/_reference) of the listed N128 column blocks: F16 values [K, 128*len]."""
    from tests._reference.native_trellis import Reference

    ref = Reference(spec["codebook"])
    k, n, b, side = spec["k"], spec["n"], spec["bits"], spec["side"]
    out = []
    for nb in blocks:
        if side == 1:
            unit = raw.reshape(n // 128, -1)[nb]
            out.append(ref.decode_unit(unit.tobytes(), b, "gate", k))
        else:
            pieces = raw.reshape(k // 128, n // 128, 64 * 32 * b)[:, nb]
            out.append(np.concatenate([ref.decode_unit(u.tobytes(), b, "down", 128) for u in pieces]))
    return np.concatenate(out, axis=1)


def nvml_state():
    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        return dict(
            sm_mhz=pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM),
            power_w=pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0,
            cap_w=pynvml.nvmlDeviceGetPowerManagementLimit(h) / 1000.0,
            temp_c=pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU),
            throttle=int(pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(h)))
    except Exception as error:  # pragma: no cover - telemetry only
        return dict(error=type(error).__name__)


def iters_for(microseconds: float, budget_us=150_000.0) -> int:
    return int(max(3, min(2000, budget_us / max(microseconds, 1.0))))


def drive(args):
    arms = [a.split("=", 1) for a in args.arm]
    rows_list = [int(r) for r in args.rows.split(",")] if args.rows else list(ROW_SETS)
    flush = make_flush()
    out_path = Path(args.output)
    done = {}
    if out_path.exists():
        done = {(r["shape"], r["rows"]): r for r in map(json.loads, out_path.read_text().splitlines()) if "shape" in r}
    with out_path.open("a") as sink:
        for spec in specs(args.shapes):
            if all((spec["name"], r) in done for r in rows_list):
                continue
            torch.cuda.empty_cache()
            data = Data(spec, max_rows=max(rows_list))
            built = {}
            for arm, root in arms:
                enter_tree(arm, root, f"{args.cache}/{arm}")
                built[arm] = Arm(build_program(spec), data, rows_cap=max(rows_list))
                for rows in rows_list:
                    built[arm].graph(rows)
            ref_name = arms[0][0]
            for rows in rows_list:
                outs = {arm: built[arm].run(rows, graph=True) for arm, _ in arms}
                record = dict(shape=spec["name"], k=spec["k"], n=spec["n"], side=spec["side"], bits=spec["bits"],
                              codebook=spec["codebook"], rows=rows, digest=digest(outs[ref_name]),
                              finite=bool(torch.isfinite(outs[ref_name]).all()))
                probe = built[ref_name].time(rows, 3)
                iters = iters_for(probe)
                warm = {arm: [] for arm, _ in arms}
                cold = {arm: [] for arm, _ in arms}
                pcold = {arm: [] for arm, _ in arms}
                for pair in range(args.pairs):
                    order = arms if pair % 2 == 0 else arms[::-1]
                    for arm, _ in order:
                        warm[arm].append(built[arm].time(rows, iters))
                    for arm, _ in order:
                        cold[arm].append(built[arm].time_cold(rows, flush, args.cold_samples))
                    for arm, _ in order:
                        pcold[arm].append(built[arm].time_cold(rows, flush, args.cold_samples, True))
                for arm, _ in arms:
                    record[arm] = dict(warm_us=warm[arm], cold_us=cold[arm], payload_cold_us=pcold[arm],
                                       same_bits=bool(torch.equal(bits(outs[arm]), bits(outs[ref_name]))))
                record["iters"] = iters
                record["nvml"] = nvml_state()
                sink.write(json.dumps(record) + "\n")
                sink.flush()
                summary = " ".join(
                    f"{arm}={statistics.median(warm[arm]):.1f}us" + ("" if record[arm]["same_bits"] else "(BITS DIFFER)")
                    for arm, _ in arms)
                print(f"DUEL10 {spec['name']} rows={rows} {summary}", flush=True)
            del built, data


def profile(args):
    enter_tree("profile", args.path, f"{args.cache}/profile")
    rows_list = [int(r) for r in args.rows.split(",")]
    for spec in specs(args.shapes):
        torch.cuda.empty_cache()
        data = Data(spec, max_rows=max(rows_list))
        arm = Arm(build_program(spec), data, rows_cap=max(rows_list))
        for rows in rows_list:
            for _ in range(3):
                arm.launch(rows)
            torch.cuda.synchronize()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(args.launches):
                arm.launch(rows)
            b.record()
            b.synchronize()
            print("DUEL10_PROFILE " + json.dumps(dict(
                shape=spec["name"], k=spec["k"], n=spec["n"], side=spec["side"], bits=spec["bits"], rows=rows,
                launches=args.launches + 3, mean_us=a.elapsed_time(b) * 1000.0 / args.launches,
                graph_us=min(arm.time(rows, 20) for _ in range(3)))), flush=True)
        del arm, data


def sanitize(args):
    """Small launches through every wide route and the decode routes (run under compute-sanitizer)."""
    enter_tree("sanitize", args.path, f"{args.cache}/sanitize")
    rows_list = [int(r) for r in args.rows.split(",")]
    for spec in specs(args.shapes):
        data = Data(spec, max_rows=max(rows_list))
        arm = Arm(build_program(spec, max_rows=max(rows_list)), data, rows_cap=max(rows_list))
        for rows in rows_list:
            got = arm.run(rows)
            print(f"DUEL10_SANITIZE {spec['name']} rows={rows} finite={bool(torch.isfinite(got).all())} "
                  f"digest={digest(got)}", flush=True)
        del arm, data


def inspect(spec, directory: Path) -> list:
    """Resource usage and SASS opcode counts of one exported program, per kernel (cuobjdump; no launch)."""
    import collections
    import importlib.util
    import re

    from b12x.integration.cuteafd._common import exportable_compilation

    directory.mkdir(parents=True, exist_ok=True)
    with exportable_compilation():
        program = build_program(spec)
        program.export_to_c(str(directory), "duel10", "duel10_native")
    tool = Path(os.environ.get("CUTEAFD_SOURCE_ROOT", "/workspace/cuteafd")) \
        / "scripts/qualify/deepseek_v41/inspect-cute-object.py"
    loader = importlib.util.spec_from_file_location("duel10_cuda_images", tool)
    inspector = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(inspector)
    kernels = []
    for index, (_, blob) in enumerate(inspector.cuda_images((directory / "duel10.o").read_bytes())):
        cubin = directory / f"duel10-{index}.cubin"
        cubin.write_bytes(blob)
        dump = "/usr/local/cuda/bin/cuobjdump"
        resources = subprocess.check_output([dump, "--dump-resource-usage", str(cubin)], text=True)
        sass = subprocess.check_output([dump, "--dump-sass", str(cubin)], text=True)
        (directory / f"duel10-{index}.sass").write_text(sass)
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
            short = re.sub(r"_b12xgemmtrellis_linear.*", "", fn).replace("kernel_cutlass_", "")
            kernels.append(dict(function=short, resources=usage.get(fn),
                                instructions=sum(histogram.values()),
                                ldl=histogram.get("LDL", 0), stl=histogram.get("STL", 0),
                                opcodes=dict(histogram.most_common(30)),
                                sass_sha256=text[fn].hexdigest()[:16]))
    return kernels


def export(args):
    """CPU-only: compile and export every listed shape for one SM target with resources and SASS."""
    enter_tree(args.label, args.path, f"{args.cache}/{args.label}-sm{args.target}")
    from b12x._lib.aot_target import describe_target

    describe_target(args.target)
    output = Path(args.output)
    report = {}
    for spec in specs(args.shapes):
        stem = f"{spec['name']}_{spec['codebook']}_k{spec['bits']}"
        report[stem] = inspect(spec, output / f"{args.label}-sm{args.target}" / stem)
        print("DUEL10_EXPORT " + json.dumps(dict(arm=args.label, target=args.target, program=stem,
                                                 kernels=report[stem])), flush=True)
    if torch.cuda.is_initialized():
        raise RuntimeError("offline export initialized CUDA")
    (output / f"{args.label}-sm{args.target}-programs.json").write_text(json.dumps(report, indent=1) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="role", required=True)
    p = sub.add_parser("drive")
    p.add_argument("--arm", action="append", required=True)
    p.add_argument("--shapes", default="all")
    p.add_argument("--rows", default="")
    p.add_argument("--pairs", type=int, default=5)
    p.add_argument("--cold-samples", type=int, default=3)
    p.add_argument("--output", required=True)
    p.add_argument("--cache", default="/tmp/b12x-cc")
    p.set_defaults(run=drive)
    p = sub.add_parser("profile")
    p.add_argument("--path", required=True)
    p.add_argument("--shapes", default="ernie")
    p.add_argument("--rows", default="2752,1024,128,1")
    p.add_argument("--launches", type=int, default=50)
    p.add_argument("--cache", default="/tmp/b12x-cc")
    p.set_defaults(run=profile)
    p = sub.add_parser("sanitize")
    p.add_argument("--path", required=True)
    p.add_argument("--shapes", default="ernie")
    p.add_argument("--rows", default="1,5,33,80,129,130,200,300")
    p.add_argument("--cache", default="/tmp/b12x-cc")
    p.set_defaults(run=sanitize)
    p = sub.add_parser("export")
    p.add_argument("--label", required=True)
    p.add_argument("--path", required=True)
    p.add_argument("--shapes", default="all")
    p.add_argument("--target", type=int, required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--cache", default="/tmp/b12x-cc")
    p.set_defaults(run=export)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
