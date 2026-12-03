#!/usr/bin/env python3
"""Duel #4: shared GQA/SWA i8-KV decode and speculative-verify attention.

Supports both 2-arm (``drive``) and multi-arm interleaved benchmarking
(``drive_multi``, e.g. ``base,neon_r1,fable_r1,neon_r2``) across Muse Spark,
Inkling 2 Small, Inkling 2 Mini, and dense Qwen 3.8 with K1 packed records.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import torch

FAMILIES = ("muse", "inkling2_small", "inkling2_mini", "qwen38_dense")
CONTEXTS = (8192, 32768, 65536, 131072)
WINDOWS = (512, 4096)
CONCURRENCY = (1, 4, 8, 16)
VERIFY_ROWS = (1, 2, 4, 8)
SWA_HISTORY = 8192
R1_MAX_SPLITS = 32
R1_SPLIT_CHUNK = 2048
R1_POLICY = (R1_MAX_SPLITS, R1_SPLIT_CHUNK)
R2_POLICY = {"muse": (32, 1024), "qwen38_dense": (32, 512)}
R3_POLICY = {"muse": (32, 1024), "qwen38_dense": (32, 512)}
QWEN_DECODE_ROWS = 64
SPLIT_ARMS = ("r1", "r2", "r3", "neon_r1", "fable_r1", "neon_r2", "fable_r2", "neon_r3")
DEPTH_ARMS = ("r2", "r3", "fable_r2", "neon_r3")
ALL_ARMS = ("base", "r1", "r2", "r3", "neon_r1", "fable_r1", "neon_r2", "fable_r2", "neon_r3")


def split_policy(family: str, arm: str) -> tuple[int, int]:
    """(max_splits, split_chunk) of split arms."""
    if arm in ("r1", "neon_r1", "fable_r1", "neon_r2"):
        override = json.loads(os.environ.get("B12X_DUEL4_R1", "{}"))
        return tuple(override.get(family, R1_POLICY))
    if arm == "fable_r2":
        override = json.loads(os.environ.get("B12X_DUEL4_R2", "{}"))
        return tuple(override.get(family, R2_POLICY.get(family, R1_POLICY)))
    override = json.loads(os.environ.get("B12X_DUEL4_R3", os.environ.get("B12X_DUEL4_R2", "{}")))
    return tuple(override.get(family, R3_POLICY.get(family, R1_POLICY)))


def r1_policy(family: str) -> tuple[int, int]:
    """(max_splits, split_chunk) of r1-style split arms."""
    return split_policy(family, "r1")


def ring_rows_for(window: int) -> int:
    """Return the engine's page-aligned SWA ring capacity."""
    return ((window + 64 + 63) // 64) * 64


def geometry(family: str):
    """Return static geometry parameters for the requested model family."""
    from b12x.integration.cuteafd._common import INKLING2_MINI, INKLING2_SMALL, QWEN38_27B

    if family == "muse":
        return dict(heads=128, kv_heads=16, head_dim=64, scale=1.0)
    if family == "inkling2_small":
        g = INKLING2_SMALL
    elif family == "inkling2_mini":
        g = INKLING2_MINI
    elif family == "qwen38_dense":
        g = QWEN38_27B
        return dict(heads=g.heads, kv_heads=g.kv_heads, head_dim=g.head_dim, scale=g.softmax_scale, g=g)
    else:
        raise ValueError(family)
    return dict(heads=g.heads, kv_heads=g.kv_heads, head_dim=g.head_dim, scale=g.softmax_scale, g=g)


def build_program(family: str, kind: str, window: int, *, arm: str, max_splits: int | None = None,
                  split_chunk: int | None = None, fmt: str = "i8"):
    """Build the family's native decode program for ``arm``."""
    policy = split_policy(family, arm)
    max_splits = policy[0] if max_splits is None else max_splits
    split_chunk = policy[1] if split_chunk is None else split_chunk
    split = (arm in SPLIT_ARMS) and max_splits > 1
    geo = geometry(family)
    if family == "muse":
        from b12x.integration.cuteafd._muse_attention import compile_attention_aot

        window = window if kind == "swa" else 2048
        extra = dict(max_splits=max_splits, split_chunk=split_chunk) if split else {}
        return compile_attention_aot(heads=geo["heads"], kind=kind, route="decode", max_rows=4096,
                                     ring_rows=ring_rows_for(window), window=window, kv_cache=fmt, **extra)
    if family.startswith("inkling2"):
        from b12x.integration.cuteafd.inkling2_attention import compile_inkling2_attention_aot

        g = geo["g"]
        if kind == "swa":
            g = replace(g, window=window, ring_rows=ring_rows_for(window))
        extra = {}
        if os.environ.get("B12X_DUEL4_INKLING_CHUNK") and arm in ("r2", "neon_r2"):
            extra["split_chunk"] = int(os.environ["B12X_DUEL4_INKLING_CHUNK"])
        return compile_inkling2_attention_aot(g, kind="global" if kind == "full" else "local",
                                              route="decode", max_rows=4096, kv_format="i8", **extra)
    from b12x.integration.cuteafd.qwen_dense import compile_qwen_dense_full_gqa_aot

    if split:
        return compile_qwen_dense_full_gqa_aot(geo["g"], max_rows=QWEN_DECODE_ROWS, max_splits=max_splits,
                                               kv_format="i8", split_chunk=split_chunk)
    return compile_qwen_dense_full_gqa_aot(geo["g"], max_rows=QWEN_DECODE_ROWS, max_splits=1, kv_format="i8")


class Case:
    """One ``(family, kind, window)`` program with K1 records for ``conc`` sequences."""

    def __init__(self, family: str, kind: str, *, ctx: int, conc: int, window: int = 0, arm: str = "base",
                 max_q: int = 8, seed: int = 20261202, page_bias: int = 0, shuffle_pages: bool = True,
                 max_splits: int | None = None, split_chunk: int | None = None, amplitude: float = 1.0,
                 fmt: str = "i8"):
        from b12x.attention._shared.gqa_int_cache import integer_record_layout
        from b12x.attention._shared.kv_int_quant import pack_gqa_record_torch, unpack_gqa_record_torch

        self.family, self.kind, self.ctx, self.conc, self.window, self.arm = family, kind, ctx, conc, window, arm
        self.fmt = fmt
        policy = split_policy(family, arm)
        max_splits = policy[0] if max_splits is None else max_splits
        split_chunk = policy[1] if split_chunk is None else split_chunk
        self.max_q, self.max_splits, self.split_chunk = max_q, max_splits, split_chunk
        geo = geometry(family)
        self.heads, self.kv_heads, self.dim, self.scale = geo["heads"], geo["kv_heads"], geo["head_dim"], geo["scale"]
        self.g = geo.get("g")
        self.group = self.heads // self.kv_heads
        dev = "cuda"
        gen = torch.Generator(device=dev).manual_seed(seed)
        self.layout = integer_record_layout(self.kv_heads, self.dim, self.dim, "i8", swa=kind == "swa")
        width = self.width = self.layout.record_bytes
        h, d = self.kv_heads, self.dim
        tokens = ctx if kind == "full" else SWA_HISTORY + max_q
        if kind == "full" and ctx < max_q:
            raise ValueError("context shorter than the verify burst")
        packed = torch.empty(tokens, width, dtype=torch.uint8, device=dev)
        for start in range(0, tokens, 16384):
            n = min(16384, tokens - start)
            k = (torch.randn(n, h, d, device=dev, generator=gen) * amplitude).bfloat16()
            v = (torch.randn(n, h, d, device=dev, generator=gen) * 0.5).bfloat16()
            k[::17] *= 4
            v[::13] *= 0.05
            packed[start:start + n] = pack_gqa_record_torch(k, v, self.layout)
        self.packed_i8 = packed
        if fmt == "bf16":
            kd, vd = unpack_gqa_record_torch(packed, self.layout)
            packed = torch.cat((kd.flatten(1), vd.flatten(1)), 1).contiguous()
            width = self.width = packed.shape[1]
        elif fmt != "i8":
            raise ValueError(fmt)
        self.packed = packed
        rows_max = conc * max_q
        self.q = (torch.randn(rows_max, self.heads, d, device=dev, generator=gen) * amplitude).bfloat16()
        self.out = torch.empty_like(self.q)
        self.rows_max = rows_max
        self.sms = torch.cuda.get_device_properties(0).multi_processor_count
        if kind == "full":
            pages = (ctx + 63) // 64
            self.pages = pages
            total = conc * pages
            perm = (torch.randperm(total, device=dev, generator=gen) if shuffle_pages
                    else torch.arange(total, device=dev))
            self.table = (perm.reshape(conc, pages) + page_bias).to(torch.int32).contiguous()
            self.cache = torch.empty((page_bias + total) * 64, width, dtype=packed.dtype, device=dev)
            if page_bias:
                self.cache[0].fill_(3)
            padded = torch.zeros(pages * 64, width, dtype=packed.dtype, device=dev)
            padded[:tokens] = packed
            padded = padded.reshape(pages, 64, width)
            body = self.cache[page_bias * 64:].reshape(total, 64, width)
            for c in range(conc):
                body[perm[c * pages:(c + 1) * pages]] = padded
            del padded
        else:
            ring_rows = self.ring_rows = ring_rows_for(window)
            self.ring_bias = page_bias
            self.ring = torch.zeros((page_bias + conc) * ring_rows, width, dtype=packed.dtype, device=dev)
            if page_bias:
                self.ring[0].fill_(3)
            prior = torch.arange(SWA_HISTORY - window, SWA_HISTORY, device=dev)
            for c in range(conc):
                self.ring[(page_bias + c) * ring_rows + prior % ring_rows] = packed[prior]
        if family.startswith("inkling2"):
            extent = self.extent = window if kind == "swa" else self.g.rel_extent
            self.rel = (torch.randn(rows_max, self.heads, extent, device=dev, generator=gen) * 0.5).bfloat16()
            self.sinks = torch.randn(rows_max, self.heads, device=dev, generator=gen)
        self.program = self._compile()
        self.cap = int(self.program.geometry.get("max_splits", 1)) if self.program.geometry.get("per_row_splits") else 1
        self.scratch = torch.empty(self._scratch_bytes(), dtype=torch.uint8, device=dev)
        self._layouts = {}
        self._graphs = {}

    def _split_arm(self) -> bool:
        return self.arm in SPLIT_ARMS

    def _compile(self):
        return build_program(self.family, self.kind, self.window, arm=self.arm, max_splits=self.max_splits,
                             split_chunk=self.split_chunk, fmt=self.fmt)

    def _scratch_bytes(self) -> int:
        cap = QWEN_DECODE_ROWS if self.family == "qwen38_dense" else max(self.rows_max, 64)
        return max(int(self.program.scratch_bytes(cap)["scratch"]), 1024)

    def rows_layout(self, conc: int, q: int, ctx=None):
        """Build cached row metadata tensors for ``conc`` x ``q`` rows."""
        ends = tuple(ctx) if isinstance(ctx, (tuple, list)) else (self.ctx if ctx is None else ctx,) * conc
        key = (conc, q, ends)
        if key in self._layouts:
            return self._layouts[key]
        dev = "cuda"
        rows = conc * q
        seq = torch.arange(conc, device=dev).repeat_interleave(q)
        step = torch.arange(q, device=dev).repeat(conc)
        if self.kind == "full":
            end = torch.tensor(ends, device=dev).repeat_interleave(q)
            positions = (end - q + step).to(torch.int64)
            layout = dict(rows=rows, positions=positions, table=self.table[:conc].contiguous(),
                          seq32=seq.to(torch.int32), first=(seq * q).to(torch.int32))
            layout["row_table"] = layout["table"].repeat_interleave(q, dim=0).contiguous()
        else:
            positions = (SWA_HISTORY + step).to(torch.int64)
            layout = dict(rows=rows, positions=positions,
                          slots=((self.ring_bias + seq) * self.ring_rows + positions % self.ring_rows).to(torch.int64),
                          first=(seq * q).to(torch.int32),
                          step=self.packed[SWA_HISTORY + step].contiguous())
        layout["tiles"] = torch.arange(rows, device=dev, dtype=torch.int32)
        layout["position_list"] = positions.tolist()
        self._layouts[key] = layout
        return layout

    def grid_depth(self, lay, start: int, stop: int) -> int:
        """Split grid depth the host passes for rows ``[start, stop)``."""
        if self.cap <= 1 or self.kind != "full":
            return 1
        if self.arm not in DEPTH_ARMS:
            return self.max_splits
        return max(self.row_splits(p + 1) for p in lay["position_list"][start:stop])

    def launch(self, conc: int, q: int, ctx=None, *, start: int = 0, stop: int | None = None,
               out: torch.Tensor | None = None, alone: bool = False, depth: int | None = None):
        """Launch rows ``[start, stop)`` of the ``(conc, q)`` layout."""
        lay = self.rows_layout(conc, q, ctx)
        stop = lay["rows"] if stop is None else stop
        out = self.out if out is None else out
        n = stop - start
        s = slice(start, stop)
        f, p = self.family, self.program
        if self.kind == "swa" and not alone and start % q:
            raise ValueError("an SWA slice starts at a sequence's first row")
        if alone and n != 1:
            raise ValueError("alone launches one row")
        first = lay.setdefault(("first", start, alone), torch.zeros(1, dtype=torch.int32, device="cuda") if alone
                               else lay["first"] if start == 0 else (lay["first"] - start).clamp_min(0))
        first = first if alone else first[s]
        if f == "muse":
            if self.kind == "full":
                p.launch(self.q[s], self.cache, lay["positions"][s], lay["row_table"][s], out[s], self.scratch,
                         scalars=[n, self.pages, self.grid_depth(lay, start, stop) if depth is None else depth])
            else:
                p.launch(self.q[s], lay["step"][s], self.ring, lay["positions"][s], lay["slots"][s], first,
                         out[s], self.scratch, scalars=[n])
        elif f.startswith("inkling2"):
            tiles = lay["tiles"][:n]
            if self.kind == "full":
                p.launch(self.q[s], self.cache, lay["positions"][s], lay["table"], lay["seq32"][s], first, tiles,
                         self.rel[s], self.sinks[s], out[s], self.scratch, scalars=[n, self.pages, n, self.sms])
            else:
                p.launch(self.q[s], lay["step"][s], self.ring, lay["positions"][s], lay["slots"][s], first, tiles,
                         self.rel[s], self.sinks[s], out[s], self.scratch, scalars=[n, n])
        else:
            for a in range(start, stop, QWEN_DECODE_ROWS):
                b = min(stop, a + QWEN_DECODE_ROWS)
                c = slice(a, b)
                p.launch(self.q[c], self.cache, lay["positions"][c], lay["row_table"][c], out[c], self.scratch,
                         scalars=[b - a, self.pages, self.grid_depth(lay, a, b) if depth is None else depth])

    def commit_ring(self, conc: int, q: int):
        """Write the burst records into each sequence's ring."""
        lay = self.rows_layout(conc, q)
        self.ring[lay["slots"]] = lay["step"]

    def graph(self, conc: int, q: int):
        """Return a captured CUDA graph for ``(conc, q)``."""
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
        """Mean microseconds per warm graph replay over ``iters`` replays."""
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

    def digest(self, conc: int, q: int) -> str:
        """Return SHA-256 hex digest of BF16 outputs for ``(conc, q)``."""
        self.out.fill_(float("nan"))
        self.graph(conc, q).replay()
        torch.cuda.synchronize()
        rows = conc * q
        data = self.out[:rows].contiguous().view(torch.int16).cpu().numpy().tobytes()
        return hashlib.sha256(data).hexdigest()

    def row_splits(self, keys: int) -> int:
        """Split count of a row with ``keys`` visible keys in this arm's program."""
        if self.family.startswith("inkling2"):
            if self.kind != "full":
                return 1
            from b12x.integration.cuteafd.inkling2_attention import DEFAULT_SPLIT_CHUNK, row_splits

            chunk = int(self.program.geometry.get("split_chunk", DEFAULT_SPLIT_CHUNK))
            return row_splits(keys, 32, chunk, self.sms)
        if self.cap <= 1:
            return 1
        return max(1, min(self.cap, (keys + self.split_chunk - 1) // self.split_chunk))

    def oracle(self, conc: int, q: int, ctx=None):
        """Independent FP64 attention over K1-dequantized records: ``(out, lse)`` per row."""
        from b12x.attention._shared.kv_int_quant import unpack_gqa_record_torch

        lay = self.rows_layout(conc, q, ctx)
        rows = lay["rows"]
        kd, vd = unpack_gqa_record_torch(self.packed_i8, self.layout)
        outs = torch.empty(rows, self.heads, self.dim, dtype=torch.float64, device="cuda")
        lses = torch.empty(rows, self.heads, dtype=torch.float64, device="cuda")
        for r in range(rows):
            pos = int(lay["positions"][r])
            lo = max(0, pos - self.window + 1) if self.kind == "swa" else 0
            o = torch.zeros(self.heads, self.dim, dtype=torch.float64, device="cuda")
            score_parts = []
            for a in range(lo, pos + 1, 8192):
                b = min(pos + 1, a + 8192)
                keys = kd[a:b].double().repeat_interleave(self.group, 1)
                s = torch.einsum("hd,khd->hk", self.q[r].double(), keys)
                if self.family == "muse":
                    s = (s.float().bfloat16().float() * 0.125).bfloat16().double()
                else:
                    s = s * self.scale
                if self.family.startswith("inkling2"):
                    dist = pos - torch.arange(a, b, device="cuda")
                    bias = self.rel[r].double()[:, dist.clamp_max(self.extent - 1)]
                    s = s + torch.where(dist[None] < self.extent, bias, torch.zeros_like(bias))
                score_parts.append(s)
            score = torch.cat(score_parts, 1)
            lse = torch.logsumexp(score, 1)
            if self.family.startswith("inkling2"):
                denom = torch.logsumexp(torch.cat((score, self.sinks[r, :, None].double()), 1), 1)
            else:
                denom = lse
            prob = (score - denom[:, None]).exp()
            col = 0
            for a in range(lo, pos + 1, 8192):
                b = min(pos + 1, a + 8192)
                values = vd[a:b].double().repeat_interleave(self.group, 1)
                o += torch.einsum("hk,khd->hd", prob[:, col:col + b - a], values)
                col += b - a
            outs[r], lses[r] = o, lse
        return outs, lses

    def lse_stride(self) -> int:
        """Splits per row in the program's LSE scratch table; 0 when it keeps none."""
        if self.family.startswith("inkling2"):
            return int(self.program.geometry.get("max_splits", 1)) if self.kind == "full" else 0
        return self.cap if self.cap > 1 else 0

    def lse_table(self, rows: int):
        """Raw FP32 LSE ``[rows, stride, heads]`` left in scratch by the last launch of ``rows`` rows."""
        stride = self.lse_stride()
        if not stride or stride == 1 or (self.family == "qwen38_dense" and rows > QWEN_DECODE_ROWS):
            return None
        base = (rows * stride * self.heads * self.dim * 4 + 1023) // 1024 * 1024
        return self.scratch[base:base + rows * stride * self.heads * 4].view(torch.float32).reshape(
            rows, stride, self.heads)

    def lse_splits(self, position: int) -> int:
        """Splits of this row that hold an LSE in ``lse_table``."""
        keys = position + 1
        if self.kind == "swa":
            keys = min(keys, self.window)
        return self.row_splits(keys)

    def partial_lse(self, conc: int, q: int, ctx=None, rows: int | None = None):
        """Return merged natural-log LSE over splits from split scratch, or ``None``."""
        if self.family.startswith("inkling2") or self.cap <= 1:
            return None
        lay = self.rows_layout(conc, q, ctx)
        rows = lay["rows"] if rows is None else rows
        lse = self.lse_table(rows)
        if lse is None:
            return None
        lse = lse.double()
        merged = torch.empty(rows, self.heads, dtype=torch.float64, device="cuda")
        for r in range(rows):
            merged[r] = torch.logsumexp(lse[r, :self.lse_splits(int(lay["positions"][r]))], 0)
        return merged


def inspect(compile_fn, directory: Path, keep_sass: bool = False) -> list[dict]:
    """Dump ``cuobjdump`` resource usage and opcode histogram for an exported program."""
    import collections
    import importlib.util
    import re

    from b12x.integration.cuteafd._common import exportable_compilation

    directory.mkdir(parents=True, exist_ok=True)
    with exportable_compilation():
        program = compile_fn()
        program.export_to_c(str(directory), "duel4", "duel4_native")
    tool = Path(os.environ.get("CUTEAFD_SOURCE_ROOT", "/workspace/cuteafd")) \
        / "scripts/qualify/deepseek_v41/inspect-cute-object.py"
    spec = importlib.util.spec_from_file_location("duel4_cuda_images", tool)
    inspector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inspector)
    kernels = []
    for index, (_, blob) in enumerate(inspector.cuda_images((directory / "duel4.o").read_bytes())):
        cubin = directory / f"duel4-{index}.cubin"
        cubin.write_bytes(blob)
        dump = "/usr/local/cuda/bin/cuobjdump"
        resources = subprocess.check_output([dump, "--dump-resource-usage", str(cubin)], text=True)
        sass = subprocess.check_output([dump, "--dump-sass", str(cubin)], text=True)
        if keep_sass:
            (directory / f"duel4-{index}.sass").write_text(sass)
        usage = {}
        name = None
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
            kernels.append(dict(function=fn[-48:], resources=usage.get(fn), instructions=sum(histogram.values()),
                                opcodes=dict(histogram.most_common(28)),
                                sha256=hashlib.sha256(blob).hexdigest()[:16]))
    return kernels


def compare(out: torch.Tensor, oracle: torch.Tensor):
    """Return ``(min cosine over heads, max relative L2 over rows)``."""
    o = out.double()
    cos = torch.nn.functional.cosine_similarity(o, oracle, dim=-1).min().item()
    rel = ((o - oracle).flatten(1).norm(dim=1) / oracle.flatten(1).norm(dim=1).clamp_min(1e-8)).max().item()
    return cos, rel


def worker(arm: str, expect_root: str | None):
    """Subprocess worker executing one isolated ``b12x`` worktree."""
    import b12x

    root = str(Path(b12x.__file__).resolve().parents[1])
    if expect_root and Path(expect_root).resolve() != Path(root):
        raise SystemExit(f"b12x resolved to {root}, expected {expect_root}")
    torch.backends.cuda.matmul.allow_tf32 = False
    case = None
    out = sys.stdout
    print(json.dumps(dict(ready=True, arm=arm, root=root, device=torch.cuda.get_device_name(0))), file=out, flush=True)
    for line in sys.stdin:
        cmd = json.loads(line)
        op = cmd["op"]
        try:
            if op == "build":
                case = None
                torch.cuda.empty_cache()
                case = Case(cmd["family"], cmd["kind"], ctx=cmd.get("ctx", 0), conc=cmd["conc"],
                            window=cmd.get("window", 0), arm=arm)
                reply = dict(ok=True)
            elif op == "time":
                reply = dict(ok=True, us=case.time(cmd["conc"], cmd["q"], cmd["iters"]))
            elif op == "digest":
                reply = dict(ok=True, sha=case.digest(cmd["conc"], cmd["q"]),
                             splits=case.row_splits(case.ctx if case.kind == "full" else min(case.window, SWA_HISTORY + 1)))
            elif op == "inspect":
                reply = dict(ok=True, kernels=inspect(case._compile, Path(cmd["directory"])))
            elif op == "quit":
                print(json.dumps(dict(ok=True)), file=out, flush=True)
                return
            else:
                reply = dict(ok=False, error=f"unknown op {op}")
        except Exception as error:
            import traceback

            reply = dict(ok=False, error=f"{type(error).__name__}: {error}", trace=traceback.format_exc()[-2000:])
        print(json.dumps(reply), file=out, flush=True)


class Arm:
    """IPC wrapper over an isolated ``duel4_gqa_swa_i8.py worker`` subprocess."""

    def __init__(self, arm: str, root: str, cache_dir: str):
        env = dict(os.environ)
        extra = [p for p in env.get("PYTHONPATH", "").split(":") if p and "transformers" in p]
        env["PYTHONPATH"] = ":".join([root, *extra])
        env["B12X_COMPILE_CACHE_DIR"] = cache_dir
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        self.arm = arm
        self.proc = subprocess.Popen([sys.executable, "-I", str(Path(__file__).resolve()), "worker", "--arm", arm,
                                      "--expect-root", root, "--path", root, *sum((["--path", p] for p in extra), [])],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        self.hello = self._read()

    def _read(self):
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"{self.arm} worker exited (rc={self.proc.poll()})")
            line = line.strip()
            if line.startswith("{"):
                return json.loads(line)

    def call(self, **cmd):
        self.proc.stdin.write(json.dumps(cmd) + "\n")
        self.proc.stdin.flush()
        reply = self._read()
        if not reply.get("ok"):
            raise RuntimeError(f"{self.arm} {cmd}: {reply.get('error')}\n{reply.get('trace', '')}")
        return reply

    def close(self):
        try:
            self.call(op="quit")
        finally:
            self.proc.wait(timeout=60)


def nvml_snapshot():
    """Capture GPU UUID, clocks, temperature, power, and throttle mask via NVML."""
    try:
        import pynvml as nv

        nv.nvmlInit()
        uuid_str = str(torch.cuda.get_device_properties(0).uuid)
        h = nv.nvmlDeviceGetHandleByUUID(uuid_str)

        def read(fn):
            try:
                return fn()
            except nv.NVMLError:
                return None

        return dict(uuid=uuid_str,
                    temperature_c=read(lambda: nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)),
                    power_w=read(lambda: nv.nvmlDeviceGetPowerUsage(h) / 1000),
                    power_limit_w=read(lambda: nv.nvmlDeviceGetEnforcedPowerLimit(h) / 1000),
                    sm_clock_mhz=read(lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)),
                    mem_clock_mhz=read(lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM)),
                    throttle_reasons=read(lambda: nv.nvmlDeviceGetCurrentClocksThrottleReasons(h)))
    except Exception as error:
        return dict(error=str(error))


def plan(families, contexts, windows):
    """Yield every benchmark ``(family, kind, ctx, window)`` case."""
    for family in families:
        for ctx in contexts:
            yield dict(family=family, kind="full", ctx=ctx, window=0)
        if family != "qwen38_dense":
            for window in windows:
                yield dict(family=family, kind="swa", ctx=0, window=window)


def drive(base_root: str, r1_root: str, output: Path, *, families=FAMILIES, contexts=CONTEXTS, windows=WINDOWS,
          concurrency=CONCURRENCY, verify_rows=VERIFY_ROWS, pairs: int = 7, target_ms: float = 20.0,
          cache_root: str = "/tmp/duel4-cc", inspect_programs: bool = True):
    """Interleaved 2-arm table comparing ``base`` against candidate ``r1``."""
    return drive_multi(
        {"base": base_root, "r1": r1_root},
        output,
        families=families,
        contexts=contexts,
        windows=windows,
        concurrency=concurrency,
        verify_rows=verify_rows,
        pairs=pairs,
        target_ms=target_ms,
        cache_root=cache_root,
        inspect_programs=inspect_programs,
    )


def drive_multi(arm_roots: dict[str, str], output: Path, *, families=FAMILIES, contexts=CONTEXTS, windows=WINDOWS,
                concurrency=CONCURRENCY, verify_rows=VERIFY_ROWS, pairs: int = 7, target_ms: float = 20.0,
                cache_root: str = "/tmp/duel4-cc", inspect_programs: bool = True):
    """Interleaved N-arm table rotating arm order across ``pairs`` on one GPU."""
    arm_names = list(arm_roots.keys())
    arms = {name: Arm(name, root, f"{cache_root}/{name}") for name, root in arm_roots.items()}
    meta = dict(
        device=torch.cuda.get_device_name(0),
        arms={name: arm.hello for name, arm in arms.items()},
        pairs=pairs,
        target_ms=target_ms,
        r1_policy={family: r1_policy(family) for family in ("muse", "qwen38_dense")},
        arm_policy={name: {family: split_policy(family, name) for family in ("muse", "qwen38_dense")}
                    for name in arm_names if name in SPLIT_ARMS},
        nvml=[],
        inspect={},
    )
    if "base" in arms and "r1" in arms and len(arms) == 2:
        meta["base"] = arms["base"].hello
        meta["r1"] = arms["r1"].hello
    results = []
    try:
        for group in plan(families, contexts, windows):
            conc_max = max(concurrency)
            for arm in arms.values():
                arm.call(op="build", conc=conc_max, **group)
            meta["nvml"].append(dict(group=group, before=nvml_snapshot()))
            for conc in concurrency:
                for q in verify_rows:
                    sha = {name: arm.call(op="digest", conc=conc, q=q) for name, arm in arms.items()}
                    probe = {name: arm.call(op="time", conc=conc, q=q, iters=2)["us"] for name, arm in arms.items()}
                    iters = {name: max(3, min(2000, int(target_ms * 1000 / max(us, 1.0))))
                             for name, us in probe.items()}
                    samples = {name: [] for name in arm_names}
                    for pair in range(pairs):
                        rot = pair % len(arm_names)
                        order = arm_names[rot:] + arm_names[:rot]
                        if pair % 2 == 1:
                            order = list(reversed(order))
                        for name in order:
                            samples[name].append(arms[name].call(op="time", conc=conc, q=q, iters=iters[name])["us"])
                    med = {name: statistics.median(v) for name, v in samples.items()}
                    row = dict(
                        **group,
                        conc=conc,
                        q=q,
                        rows=conc * q,
                        med_us=med,
                        min_us={name: min(v) for name, v in samples.items()},
                        max_us={name: max(v) for name, v in samples.items()},
                        splits={name: sha[name]["splits"] for name in arm_names},
                        shas={name: sha[name]["sha"] for name in arm_names},
                        iters=iters,
                        samples=samples,
                    )
                    if "base" in med:
                        base_med = med["base"]
                        row["base_us"] = base_med
                        for name in arm_names:
                            if name != "base":
                                row[f"{name}_us"] = med[name]
                                row[f"speedup_{name}_vs_base"] = base_med / max(med[name], 1e-6)
                        if "r1" in med and len(arm_names) == 2:
                            ratios = [b / r for b, r in zip(samples["base"], samples["r1"])]
                            row["speedup"] = statistics.median(ratios)
                            row["speedup_min"] = min(ratios)
                            row["speedup_max"] = max(ratios)
                            row["same_bits"] = sha["base"]["sha"] == sha["r1"]["sha"]
                            row["base_splits"] = sha["base"]["splits"]
                            row["r1_splits"] = sha["r1"]["splits"]
                    results.append(row)
                    brief = {k: v for k, v in row.items() if k not in ("samples", "shas", "min_us", "max_us")}
                    print("DUEL4 " + json.dumps(brief), flush=True)
                    output.parent.mkdir(parents=True, exist_ok=True)
                    output.write_text(json.dumps(dict(meta=meta, results=results), indent=1) + "\n")
            meta["nvml"][-1]["after"] = nvml_snapshot()
        for group in plan(families, contexts[:1], windows) if inspect_programs else ():
            label = f"{group['family']}-{group['kind']}{group['window'] or ''}"
            for name, arm in arms.items():
                try:
                    arm.call(op="build", conc=1, **group)
                    meta["inspect"][f"{label}/{name}"] = arm.call(
                        op="inspect", directory=f"{cache_root}/inspect/{name}/{label}")["kernels"]
                except RuntimeError as error:
                    meta["inspect"][f"{label}/{name}"] = dict(error=str(error)[-600:])
    finally:
        for arm in arms.values():
            arm.close()
    output.write_text(json.dumps(dict(meta=meta, results=results), indent=1) + "\n")
    return results


def export(arm: str, output: Path, families=FAMILIES, windows=WINDOWS, target: int = 120):
    """CPU-only: compile and export every program of one arm, with resources and SASS."""
    from b12x._lib.aot_target import describe_target

    describe_target(target)
    report = {}
    for group in plan(families, CONTEXTS[:1], windows):
        label = f"{group['family']}-{group['kind']}{group['window'] or ''}"
        report[label] = inspect(lambda: build_program(group["family"], group["kind"], group["window"], arm=arm),
                                output / arm / label, keep_sass=True)
        print("DUEL4_EXPORT " + json.dumps(dict(arm=arm, target=target, program=label, kernels=report[label])), flush=True)
    (output / f"{arm}-programs.json").write_text(json.dumps(report, indent=1) + "\n")


def sanitize():
    """Small launches of every r3 program for compute-sanitizer."""
    torch.backends.cuda.matmul.allow_tf32 = False
    for group in plan(FAMILIES, (3000,), WINDOWS):
        case = Case(group["family"], group["kind"], ctx=group["ctx"], conc=2, window=group["window"], arm="r3")
        ends = (3000, 1500) if group["kind"] == "full" else None
        for q in (1, 2, 8):
            case.out.fill_(float("nan"))
            case.launch(2, q, ends)
            torch.cuda.synchronize()
            if not bool(torch.isfinite(case.out[:2 * q]).all()):
                raise SystemExit(f"non-finite output: {group} q={q}")
        print("DUEL4_SANITIZE " + json.dumps(dict(**group, geometry_max_splits=case.program.geometry.get("max_splits"))),
              flush=True)
        del case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="role", required=True)
    w = sub.add_parser("worker")
    w.add_argument("--arm", choices=ALL_ARMS, required=True)
    w.add_argument("--expect-root")
    w.add_argument("--path", action="append", default=[])
    d = sub.add_parser("drive")
    d.add_argument("--base-root", required=True)
    d.add_argument("--r1-root", required=True)
    d.add_argument("--output", type=Path, required=True)
    d.add_argument("--pairs", type=int, default=7)
    dm = sub.add_parser("drive-multi")
    dm.add_argument("--arm-spec", action="append", required=True, help="NAME=PATH pair")
    dm.add_argument("--output", type=Path, required=True)
    dm.add_argument("--pairs", type=int, default=5)
    dm.add_argument("--families", nargs="+", default=list(FAMILIES))
    dm.add_argument("--contexts", nargs="+", type=int, default=list(CONTEXTS))
    dm.add_argument("--windows", nargs="+", type=int, default=list(WINDOWS))
    dm.add_argument("--concurrency", nargs="+", type=int, default=list(CONCURRENCY))
    dm.add_argument("--verify-rows", nargs="+", type=int, default=list(VERIFY_ROWS))
    dm.add_argument("--no-inspect", action="store_true")
    e = sub.add_parser("export")
    e.add_argument("--arm", choices=ALL_ARMS, required=True)
    e.add_argument("--path", action="append", default=[])
    e.add_argument("--output", type=Path, required=True)
    e.add_argument("--target", type=int, default=120, choices=(120, 121))
    e.add_argument("--families", nargs="+", default=list(FAMILIES))
    e.add_argument("--policy", help="JSON per-family (max_splits, split_chunk) override")
    sub.add_parser("sanitize")
    args = parser.parse_args()
    if args.role == "sanitize":
        sanitize()
    elif args.role == "export":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        if args.policy:
            os.environ["B12X_DUEL4_R3"] = args.policy
            os.environ["B12X_DUEL4_R2"] = args.policy
            os.environ["B12X_DUEL4_R1"] = args.policy
        sys.path[:0] = args.path
        export(args.arm, args.output, families=tuple(args.families), target=args.target)
    elif args.role == "worker":
        sys.path[:0] = args.path
        worker(args.arm, args.expect_root)
    elif args.role == "drive":
        drive(args.base_root, args.r1_root, args.output, pairs=args.pairs)
    else:
        arm_roots = {}
        for spec in args.arm_spec:
            name, path = spec.split("=", 1)
            arm_roots[name] = path
        drive_multi(
            arm_roots,
            args.output,
            families=tuple(args.families),
            contexts=tuple(args.contexts),
            windows=tuple(args.windows),
            concurrency=tuple(args.concurrency),
            verify_rows=tuple(args.verify_rows),
            pairs=args.pairs,
            inspect_programs=not args.no_inspect,
        )


if __name__ == "__main__":
    main()
