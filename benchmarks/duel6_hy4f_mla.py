"""Duel #6 harness: Hy4-flash dense MLA (DSA) and SWA-512 attention on i8 KV records.

Real exported programs (``compile_hy4_mla_attention_aot`` / ``compile_hy4_mla_dsa_partial_aot``)
on K1 packed ``i8:bf16`` / ``i8:i8`` records, TP1 and TP2 head counts, driven the way the
engine drives them: decode and verify bursts of at most 64 rows per launch with the engine's
startup split scalar, prefill through the extend program, everything timed as CUDA graph replay.

Roles:
  drive    interleaved timing of several source trees (``--arm name=root``, reference first)
  export   CPU-only compile + export of one tree's programs with resources and SASS opcodes
  sanitize small launches of every program for a compute-sanitizer run of this process

The oracle is independent of the kernels and of the repo unpacker: records are decoded from
raw bytes by the frozen layout offsets and attention runs in float64.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

import torch

KVS = ("i8:bf16", "i8:i8")
TPS = (1, 2)
CONTEXTS = (128, 512, 2048, 8192, 32768, 131072)
CONCURRENCY = (1, 2, 4, 8, 16)
VERIFY_ROWS = (1, 2, 4, 6, 8)
DECODE_ROWS = 64          # engine: decode/verify launches cover at most 64 rows
TOPK = 2048               # engine CANDIDATE_TOPK: DSA page-table width
WINDOW = 512
SMS = 188
KINDS = ("swa_decode", "dsa_decode", "swa_extend", "draft", "dsa_partial")
# (sequence length, rows in the launch, requests): single-request chunks and a chunked batch.
EXTEND_CELLS = ((512, 512, 1), (2048, 2048, 1), (8192, 4096, 1), (32768, 4096, 1), (131072, 4096, 1),
                (8192, 1024, 4), (131072, 256, 16))
DRAFT_CELLS = ((128, 64), (2054, 64), (2054, 384))


def wave_balanced_splits(chunks: int, tiles: int, sms: int, max_splits: int) -> int:
    """The engine's ``mla_wave_balanced_splits`` (rust/crates/cuteafd-daemon/src/shared/launch_grid.rs)."""
    chunks, sms = max(chunks, 1), max(sms, 1)
    best = (1 << 62, 1)
    for per_cta in range(1, chunks + 1):
        splits = -(-chunks // per_cta)
        active = max(tiles, 1) * splits
        if -(-active // sms) <= 3:
            best = min(best, ((sms - active % sms) % sms, splits))
    return min(best[1], max(max_splits, 1))


def heads_for(kind: str, tp: int) -> int:
    return (64 if kind.startswith("swa") else 32) // tp


def build_program(kind: str, kv: str, tp: int):
    from b12x.integration.cuteafd import hy4_mla as m

    if kind == "swa_decode":
        g = m.Hy4MlaGeometry(heads=64 // tp, window_size=512, kv_cache=kv)
        return m.compile_hy4_mla_attention_aot(g, max_rows=DECODE_ROWS, max_context=512, mode="decode", page_size=64)
    if kind == "swa_extend":
        g = m.Hy4MlaGeometry(heads=64 // tp, window_size=512, kv_cache=kv)
        return m.compile_hy4_mla_attention_aot(g, max_rows=4096, max_context=262144, mode="extend", page_size=64)
    if kind == "dsa_decode":
        g = m.Hy4MlaGeometry(heads=32 // tp, window_size=None, kv_cache=kv)
        return m.compile_hy4_mla_attention_aot(g, max_rows=4096, max_context=2048, mode="decode", page_size=1)
    if kind == "draft":
        g = m.Hy4MlaGeometry(heads=32 // tp, window_size=None, kv_cache=kv)
        return m.compile_hy4_mla_attention_aot(g, max_rows=6 * 64, max_context=2048 + 6, mode="decode", page_size=1)
    if kind == "dsa_partial":
        g = m.Hy4MlaGeometry(heads=32, window_size=None, kv_cache=kv)
        return m.compile_hy4_mla_dsa_partial_aot(g, max_rows=4096, head_begin=0, head_count=16, num_splits=16,
                                                 row_chunk_size=64)
    raise ValueError(kind)


def kinds_for(tp: int):
    return tuple(k for k in KINDS if k != "dsa_partial" or tp == 2)


def engine_splits(kind: str, program) -> int:
    geo = program.geometry
    if kind == "swa_decode":
        return wave_balanced_splits(WINDOW // 64 + 1, int(geo["heads"]) // 8, SMS, int(geo["num_splits"]))
    if kind == "dsa_decode":
        return wave_balanced_splits(TOPK // 64, int(geo["heads"]) // 8, SMS, int(geo["num_splits"]))
    if kind == "draft":
        return 1    # the engine's draft attention launch passes one split (hy4_flash/draft.rs)
    if kind == "dsa_partial":
        return max(2, wave_balanced_splits(TOPK // 2 // 64, 2, SMS, 16))
    return 1


# ---- independent record decode ---------------------------------------------------------
def decode_records(records: torch.Tensor, kv: str):
    """float64 (latent [n,512], rope [n,64]) from raw i8 record bytes, by the frozen K1 layout:
    512 u8 codes | rope (64 bf16 or 64 u8) | 8 f16 scales | [rope f32 scale, f32 offset] | 8 u8 zps."""
    n = records.shape[0]
    rec = records.contiguous()
    codes = rec[:, :512].double().reshape(n, 8, 64)
    if kv == "i8:bf16":
        rope = rec[:, 512:640].contiguous().view(torch.bfloat16).double()
        cursor = 640
    else:
        rope_codes = rec[:, 512:576].double()
        cursor = 576
    scales = rec[:, cursor:cursor + 16].contiguous().view(torch.float16).double()
    cursor += 16
    if kv == "i8:i8":
        cursor = (cursor + 7) // 8 * 8
        meta = rec[:, cursor:cursor + 8].contiguous().view(torch.float32).double()
        rope = rope_codes * meta[:, :1] + meta[:, 1:2]
        cursor += 8
    zps = rec[:, cursor:cursor + 8].double()
    latent = ((codes - zps[:, :, None]) * scales[:, :, None]).reshape(n, 512)
    return latent, rope


def attention_f64(q: torch.Tensor, latent: torch.Tensor, rope: torch.Tensor):
    """q [h,576] over the visible keys: (out [h,512], natural-log lse [h]) in float64."""
    scores = (q.double() @ torch.cat([latent, rope], dim=-1).T) * (256.0 ** -0.5)
    return torch.softmax(scores, dim=-1) @ latent, torch.logsumexp(scores, dim=-1)


# ---- workload --------------------------------------------------------------------------
class Work:
    """Inputs for one (kind, kv, tp, ctx): a record pool, page tables and queries for up to
    ``conc`` requests of ``q`` rows; ``launch`` issues the engine's launches for a (conc, q) cell."""

    def __init__(self, kind: str, kv: str, tp: int, ctx: int, *, conc: int = 16, q: int = 8,
                 program=None, shared: "Work | None" = None, seed: int = 6, q_std: float = 1.0,
                 page_base: int = 0, pool_pages: int | None = None):
        from b12x.attention._shared.kv_int_quant import pack_mla_record_torch, parse_mla_kv_cache

        self.kind, self.kv, self.tp, self.ctx, self.conc, self.q = kind, kv, tp, ctx, conc, q
        self.program = program if program is not None else build_program(kind, kv, tp)
        self.heads = 16 if kind == "dsa_partial" else heads_for(kind, tp)
        self.q_heads = 32 if kind == "dsa_partial" else self.heads
        self.splits = engine_splits(kind, self.program)
        self.lay = parse_mla_kv_cache(kv, latent_dim=512, rope_dim=64)
        self.rb = self.lay.record_bytes
        self.swa = kind.startswith("swa")
        self.rows_max = conc * q
        self._graphs = {}
        dev = torch.device("cuda")
        if shared is not None:
            for name in ("pool", "table", "query", "pool_tokens", "page_base", "ptw"):
                setattr(self, name, getattr(shared, name))
        else:
            gen = torch.Generator(device="cpu").manual_seed(seed + ctx)
            self.page_base = page_base
            self.query = (torch.randn(self.rows_max, self.q_heads, 576, generator=gen) * q_std).to(dev, torch.bfloat16)
            if self.swa:
                # Per request: the pages that any row's window can touch, at shuffled physical pages.
                first_token = max(0, ctx - q - WINDOW + 1) // 64 * 64
                live_pages = (ctx + 63) // 64 - first_token // 64
                total = conc * live_pages + 1
                self.pool = torch.empty((pool_pages or (page_base + total), 64, self.rb), dtype=torch.uint8, device=dev)
                self.pool[page_base].fill_(0xFF)     # logical pages outside every window: NaN scales
                phys = (torch.randperm(total - 1, generator=gen) + 1 + page_base).reshape(conc, live_pages)
                self.ptw = (ctx + 63) // 64
                self.table = torch.full((conc, self.ptw), page_base, dtype=torch.int32, device=dev)
                self.table[:, first_token // 64:] = phys.to(dev, torch.int32)
                self.pool_tokens = live_pages * 64
                for c in range(conc):
                    lat = (torch.randn(self.pool_tokens, 512, generator=gen) * 0.4).to(dev, torch.bfloat16)
                    rope = (torch.randn(self.pool_tokens, 64, generator=gen) * 0.4).to(dev, torch.bfloat16)
                    recs = pack_mla_record_torch(lat, rope, self.lay).reshape(live_pages, 64, self.rb)
                    self.pool[phys[c].to(dev)] = recs
            else:
                # Per request: a region of the token pool; every row selects its own slots from it.
                self.pool_tokens = min(ctx, 32768)
                base = page_base * 64
                self.pool = torch.empty(((pool_pages * 64) if pool_pages else base + conc * self.pool_tokens, self.rb),
                                        dtype=torch.uint8, device=dev)
                for c in range(conc):
                    for lo in range(0, self.pool_tokens, 8192):
                        n = min(8192, self.pool_tokens - lo)
                        lat = (torch.randn(n, 512, generator=gen) * 0.4).to(dev, torch.bfloat16)
                        rope = (torch.randn(n, 64, generator=gen) * 0.4).to(dev, torch.bfloat16)
                        at = base + c * self.pool_tokens + lo
                        self.pool[at:at + n] = pack_mla_record_torch(lat, rope, self.lay)
                self.ptw = 2054 if kind == "draft" else TOPK
                self.table = torch.full((self.rows_max, self.ptw), -1, dtype=torch.int32, device=dev)
                for r in range(self.rows_max):
                    c = r // (self.rows_max // conc)
                    take = min(self.pool_tokens, self.ptw)
                    pick = torch.randperm(self.pool_tokens, generator=gen)[:take] + base + c * self.pool_tokens
                    self.table[r, :take] = pick.to(dev, torch.int32)
        self.out = torch.empty(self.rows_max, self.heads, 512, dtype=torch.bfloat16, device=dev)
        self.lse = torch.empty(self.rows_max, self.heads, dtype=torch.float32, device=dev)
        scratch = max(1024, max(self.program.scratch_bytes(min(self.rows_max, 4096)).values(), default=0),
                      max(self.program.scratch_bytes(DECODE_ROWS).values(), default=0))
        self.scratch = torch.empty(scratch, dtype=torch.uint8, device=dev)
        self._args = {}

    # -- cell layout ---------------------------------------------------------------------
    def key_count(self, conc: int, q: int, row: int) -> int:
        """Keys visible to ``row`` of a (conc, q) cell."""
        local = row % q
        end = self.ctx - q + local + 1
        if self.swa:
            return min(end, WINDOW)
        limit = self.ptw // 2 if self.kind == "dsa_partial" else self.ptw
        return max(1, min(end, limit, self.pool_tokens))

    def _cell(self, conc: int, q: int):
        """Launch argument sets for a (conc, q) cell: bursts of at most ``DECODE_ROWS`` rows."""
        key = (conc, q)
        if key in self._args:
            return self._args[key]
        dev = self.pool.device
        cap = 4096 if self.kind == "swa_extend" else (384 if self.kind == "draft" else DECODE_ROWS)
        per = max(1, cap // q)
        launches = []
        for first in range(0, conc, per):
            n = min(per, conc - first)
            rows = n * q
            r0 = first * q
            if self.swa:
                table = self.table[first:first + n].contiguous()
                lens = torch.full((n,), self.ctx, dtype=torch.int32, device=dev)
                cu = torch.arange(0, rows + 1, q, dtype=torch.int32, device=dev)
                scalars = (rows, n, self.ptw, self.splits)
            else:
                # Row r of the cell is row (c * q_max + local) of the table, so cells share tables.
                stride = self.rows_max // self.conc
                index = torch.tensor([(first + i // q) * stride + i % q for i in range(rows)], device=dev)
                table = self.table[index].contiguous()
                lens = torch.tensor([self.key_count(conc, q, r0 + i) for i in range(rows)], dtype=torch.int32, device=dev)
                cu = torch.arange(rows + 1, dtype=torch.int32, device=dev)
                scalars = (rows, self.ptw, self.splits) if self.kind == "dsa_partial" else (rows, rows, self.ptw, self.splits)
            if self.swa:
                query = self.query[r0:r0 + rows]
            else:
                query = self.query[index].contiguous()
            launches.append(dict(query=query, table=table, lens=lens, cu=cu, scalars=scalars, r0=r0, rows=rows,
                                 index=None if self.swa else index))
        self._args[key] = launches
        return launches

    def launch(self, conc: int, q: int):
        for a in self._cell(conc, q):
            r0, rows = a["r0"], a["rows"]
            self.program.launch(a["query"], self.pool, a["table"], a["lens"], a["cu"], self.out[r0:r0 + rows],
                                self.lse[r0:r0 + rows], self.scratch, scalars=a["scalars"])

    def graph(self, conc: int, q: int):
        key = (conc, q)
        if key not in self._graphs:
            self.launch(conc, q)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self.launch(conc, q)
            self._graphs[key] = g
        return self._graphs[key]

    def time(self, conc: int, q: int, iters: int) -> float:
        """Mean microseconds per warm graph replay."""
        g = self.graph(conc, q)
        g.replay()
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(iters):
            g.replay()
        b.record()
        b.synchronize()
        return a.elapsed_time(b) * 1000.0 / iters

    def run(self, conc: int, q: int, *, graph: bool = False, natural: bool = True):
        rows = conc * q
        self.out.fill_(float("nan"))
        self.lse.fill_(float("nan"))
        if graph:
            self.graph(conc, q).replay()
        else:
            self.launch(conc, q)
        torch.cuda.synchronize()
        lse = self.lse[:rows].clone()
        if self.kind == "dsa_partial" and natural:
            lse = lse * math.log(2.0)   # ContextSplit partials carry base-2 LSE
        return self.out[:rows].clone(), lse

    def digest(self, conc: int, q: int) -> str:
        out, lse = self.run(conc, q, graph=True)
        h = hashlib.sha256(out.contiguous().view(torch.int16).cpu().numpy().tobytes())
        h.update(lse.contiguous().view(torch.int32).cpu().numpy().tobytes())
        return h.hexdigest()

    # -- oracle --------------------------------------------------------------------------
    def oracle(self, conc: int, q: int, rows=None):
        """float64 (out [rows,heads,512], natural-log lse [rows,heads]) for the listed rows of a cell."""
        outs, lses = [], []
        launches = self._cell(conc, q)
        for row in (range(conc * q) if rows is None else rows):
            a = next(x for x in launches if x["r0"] <= row < x["r0"] + x["rows"])
            local = row - a["r0"]
            if self.swa:
                request = local // q
                end = self.ctx - q + local % q + 1
                begin = max(0, end - WINDOW)
                tokens = torch.arange(begin, end, device=self.pool.device)
                pages = a["table"][request].long()[tokens // 64]
                records = self.pool[pages, tokens % 64]
                query = a["query"][local]
            else:
                n = int(a["lens"][local])
                records = self.pool[a["table"][local, :n].long()]
                query = a["query"][local]
                if self.kind == "dsa_partial":
                    query = query[:16]
            latent, rope = decode_records(records, self.kv)
            o, l = attention_f64(query, latent, rope)
            outs.append(o)
            lses.append(l)
        return torch.stack(outs), torch.stack(lses)


def compare(out: torch.Tensor, lse: torch.Tensor, ref_out: torch.Tensor, ref_lse: torch.Tensor) -> dict:
    o = out.double()
    cos = torch.nn.functional.cosine_similarity(o, ref_out, dim=-1).min().item()
    rel = ((o - ref_out).flatten(1).norm(dim=1) / ref_out.flatten(1).norm(dim=1).clamp_min(1e-12)).max().item()
    return dict(min_cos=cos, max_rel=rel, max_abs=(o - ref_out).abs().max().item(),
                max_lse_err=(lse.double() - ref_lse).abs().max().item())


# ---- arms ------------------------------------------------------------------------------
def load_programs(arm: str, root: str, cache_dir: str, keys) -> dict:
    """Compile one arm's programs from its own source tree in this process (private compile cache)."""
    for name in [m for m in sys.modules if m == "b12x" or m.startswith("b12x.")]:
        del sys.modules[name]
    os.environ["B12X_COMPILE_CACHE_DIR"] = cache_dir
    root, *knobs = root.split("@")          # "root@NAME=value": experiment knobs read at compile time
    saved = {k.split("=", 1)[0]: os.environ.get(k.split("=", 1)[0]) for k in knobs}
    os.environ.update(dict(k.split("=", 1) for k in knobs))
    sys.path.insert(0, root)
    try:
        import b12x

        found = Path(b12x.__file__).resolve().parents[1]
        if found != Path(root).resolve():
            raise RuntimeError(f"{arm}: b12x resolved to {found}, expected {root}")
        return {key: build_program(*key) for key in keys}
    finally:
        sys.path.remove(root)
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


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
                    throttle_reasons=read(lambda: nv.nvmlDeviceGetCurrentClocksThrottleReasons(h)))
    except Exception as error:  # diagnostics only
        return dict(error=str(error))


def cells_for(kind: str, contexts, concurrency, verify_rows):
    """(ctx, conc, q) cells of a program; prefill and draft cells get their own inputs."""
    if kind == "swa_extend":
        return [(seq, n, rows) for seq, rows, n in EXTEND_CELLS]
    if kind == "draft":
        return [(ctx, rows, 1) for ctx, rows in DRAFT_CELLS]
    if kind == "dsa_partial":
        return [(ctx, c, q) for ctx in contexts if ctx in (128, 2048, 131072) for c in (1, 16) for q in (1, 8)]
    return [(ctx, c, q) for ctx in contexts for c in concurrency for q in verify_rows]


def drive(roots: dict, output: Path, *, kvs=KVS, tps=TPS, kinds=KINDS, contexts=CONTEXTS, concurrency=CONCURRENCY,
          verify_rows=VERIFY_ROWS, pairs: int = 7, target_ms: float = 20.0, cache_root: str = "/tmp/duel6-cc"):
    """Interleaved table: per cell, ``pairs`` rounds over every arm in rotating order, same inputs."""
    arms = list(roots)
    ref = arms[0]
    keys = [(kind, kv, tp) for kv in kvs for tp in tps for kind in kinds_for(tp) if kind in kinds]
    programs = {arm: load_programs(arm, roots[arm], f"{cache_root}/{arm}", keys) for arm in arms}
    meta = dict(device=torch.cuda.get_device_name(0), roots=roots, pairs=pairs, target_ms=target_ms,
                gpu=nvml_snapshot(), nvml=[])
    results = []
    for key in keys:
        kind, kv, tp = key
        groups = {}
        own = kind in ("swa_extend", "draft")
        for ctx, conc, q in cells_for(kind, contexts, concurrency, verify_rows):
            groups.setdefault((ctx, conc, q) if own else (ctx,), []).append((conc, q))
        for (ctx, *_), cells in groups.items():
            conc_max = max(c for c, _ in cells)
            q_max = max(q for _, q in cells)
            data = Work(kind, kv, tp, ctx, conc=conc_max, q=q_max, program=programs[ref][key])
            works = {ref: data}
            for arm in arms[1:]:
                works[arm] = Work(kind, kv, tp, ctx, conc=conc_max, q=q_max, program=programs[arm][key], shared=data)
            before = nvml_snapshot()
            for conc, q in cells:
                sha = {arm: w.digest(conc, q) for arm, w in works.items()}
                iters = {arm: max(3, min(2000, int(target_ms * 1000 / max(w.time(conc, q, 2), 1.0))))
                         for arm, w in works.items()}
                samples = {arm: [] for arm in arms}
                for pair in range(pairs):
                    for arm in arms[pair % len(arms):] + arms[:pair % len(arms)]:
                        samples[arm].append(works[arm].time(conc, q, iters[arm]))
                row = dict(kind=kind, kv=kv, tp=tp, ctx=ctx, conc=conc, q=q, rows=conc * q, heads=data.heads,
                           keys=data.key_count(conc, q, conc * q - 1), launches=len(data._cell(conc, q)))
                for arm in arms:
                    v = samples[arm]
                    ratios = [b / x for b, x in zip(samples[ref], v)]
                    row[arm] = dict(us=statistics.median(v), min=min(v), max=max(v),
                                    speedup=statistics.median(ratios), speedup_min=min(ratios),
                                    speedup_max=max(ratios), same_bits=sha[arm] == sha[ref], samples=v)
                results.append(row)
                print("DUEL6 " + json.dumps({k: (dict(us=round(v["us"], 1), x=round(v["speedup"], 3))
                                                 if isinstance(v, dict) else v) for k, v in row.items()}), flush=True)
            meta["nvml"].append(dict(key=key, ctx=ctx, before=before, after=nvml_snapshot()))
            output.write_text(json.dumps(dict(meta=meta, results=results), indent=1) + "\n")
            del works, data
            torch.cuda.empty_cache()
    output.write_text(json.dumps(dict(meta=meta, results=results), indent=1) + "\n")
    return results


# ---- offline resources -----------------------------------------------------------------
def inspect(compile_fn, directory: Path, keep_sass: bool = True) -> list[dict]:
    """Resource usage and SASS opcode counts of an exported program, per kernel (cuobjdump; no launch)."""
    import collections
    import importlib.util
    import re

    from b12x.integration.cuteafd._common import exportable_compilation

    directory.mkdir(parents=True, exist_ok=True)
    with exportable_compilation():
        program = compile_fn()
        program.export_to_c(str(directory), "duel6", "duel6_native")
    tool = Path(os.environ.get("CUTEAFD_SOURCE_ROOT", "/workspace/cuteafd")) \
        / "scripts/qualify/deepseek_v41/inspect-cute-object.py"
    spec = importlib.util.spec_from_file_location("duel6_cuda_images", tool)
    inspector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inspector)
    kernels = []
    for index, (_, blob) in enumerate(inspector.cuda_images((directory / "duel6.o").read_bytes())):
        cubin = directory / f"duel6-{index}.cubin"
        cubin.write_bytes(blob)
        dump = "/usr/local/cuda/bin/cuobjdump"
        resources = subprocess.check_output([dump, "--dump-resource-usage", str(cubin)], text=True)
        sass = subprocess.check_output([dump, "--dump-sass", str(cubin)], text=True)
        if keep_sass:
            (directory / f"duel6-{index}.sass").write_text(sass)
        usage, name = {}, None
        for line in resources.splitlines():
            found = re.search(r"Function (\S+?):", line)
            if found:
                name = found[1]
            fields = dict(re.findall(r"\b(REG|STACK|SHARED|LOCAL|CONSTANT\[\d+\]|TEXTURE|SURFACE|SAMPLER):(\d+)", line))
            if name and fields:
                usage[name] = {k: int(v) for k, v in fields.items()}
        name, counts = None, {}
        for line in sass.splitlines():
            found = re.search(r"Function : (\S+)", line)
            if found:
                name = found[1]
                counts[name] = collections.Counter()
                continue
            found = re.match(r"\s*/\*[0-9a-f]{4,}\*/\s+([A-Z][A-Z0-9_.]*)", line)
            if name and found:
                counts[name][found[1].split(".")[0]] += 1
        for fn, histogram in counts.items():
            kernels.append(dict(function=fn[-56:], resources=usage.get(fn), instructions=sum(histogram.values()),
                                ldl=histogram.get("LDL", 0), stl=histogram.get("STL", 0),
                                opcodes=dict(histogram.most_common(30)),
                                sha256=hashlib.sha256(blob).hexdigest()[:16]))
    return kernels


def export(output: Path, *, kvs=KVS, tps=TPS, kinds=KINDS, target: int = 120, label: str = "arm"):
    """CPU-only: compile and export every program for ``target`` with resources and SASS."""
    from b12x._lib.aot_target import describe_target

    describe_target(target)
    report = {}
    for kv in kvs:
        for tp in tps:
            for kind in kinds_for(tp):
                if kind not in kinds:
                    continue
                name = f"{kind}-{kv.replace(':', '_')}-tp{tp}"
                report[name] = inspect(lambda: build_program(kind, kv, tp), output / label / name)
                print("DUEL6_EXPORT " + json.dumps(dict(arm=label, program=name, kernels=report[name])), flush=True)
    (output / f"{label}-programs.json").write_text(json.dumps(report, indent=1) + "\n")


def sanitize():
    """Small launches of every program for a compute-sanitizer run; outputs must be finite."""
    for kv in KVS:
        for tp in TPS:
            for kind in kinds_for(tp):
                cells = {"swa_extend": [(700, 1, 70)], "draft": [(300, 5, 1)]}.get(kind, [(700, 2, 1), (700, 2, 3), (40, 1, 2)])
                for ctx, conc, q in cells:
                    work = Work(kind, kv, tp, ctx, conc=conc, q=q)
                    out, lse = work.run(conc, q)
                    if not bool(torch.isfinite(out).all() and torch.isfinite(lse).all()):
                        raise SystemExit(f"non-finite output: {kind} {kv} tp{tp} ctx={ctx}")
                    del work
                print("DUEL6_SANITIZE " + json.dumps(dict(kind=kind, kv=kv, tp=tp)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="role", required=True)
    d = sub.add_parser("drive")
    d.add_argument("--arm", action="append", required=True, help="name=source-root, the reference arm first")
    d.add_argument("--output", type=Path, required=True)
    d.add_argument("--pairs", type=int, default=7)
    e = sub.add_parser("export")
    e.add_argument("--path", required=True, help="source root of the tree to export")
    e.add_argument("--output", type=Path, required=True)
    e.add_argument("--label", default="arm")
    e.add_argument("--target", type=int, default=120)
    e.add_argument("--kinds", default=",".join(KINDS))
    z = sub.add_parser("sanitize")
    z.add_argument("--path", default=str(Path(__file__).resolve().parents[1]), help="source root to sanitize")
    args = parser.parse_args()
    if args.role == "drive":
        drive(dict(a.split("=", 1) for a in args.arm), args.output, pairs=args.pairs)
    elif args.role == "export":
        sys.path.insert(0, args.path)
        export(args.output, target=args.target, label=args.label, kinds=tuple(args.kinds.split(",")))
    else:
        sys.path.insert(0, args.path)
        sanitize()


if __name__ == "__main__":
    main()
