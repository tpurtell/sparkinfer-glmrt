#!/usr/bin/env python3
"""Duel #4: shared GQA/SWA i8-KV decode and speculative-verify attention.

* ``Case`` builds the native i8 programs of Muse Spark, Inkling 2 Small,
  Inkling 2 Mini and dense Qwen 3.8 with their real head geometries, K1 packed
  records (``pack_gqa_record_torch``), paged caches with shuffled physical
  pages, SWA rings and verify bursts (``Q`` consecutive rows per sequence).
* ``drive`` compiles every arm's programs from its own source tree into one
  process (one CUDA context), shares one set of inputs between them and times
  them case by case in rotating order.
* ``export`` (CPU only) exports an arm's programs for resource and SASS checks.
* ``sanitize`` launches every candidate program once, small, under compute-sanitizer.

Arms (``ARMS``): ``base`` and ``neon`` use the unchanged program ABIs; the
others ask for per-row splits with their own policy. Run inside the coordinator dev image under a GPU lease.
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
# Arms. ``policy`` maps family (``muse_swa`` for Muse sliding-window programs) to
# (max_splits, split_chunk): a row's split count is clamp(ceil(keys / split_chunk), 1,
# max_splits), keys from the row's position only. ``depth``: the host passes the launch's
# largest row split count as grid depth (else the cap). ``qwen_single_lse``: dense Qwen keeps
# an LSE for one-split rows.
_CHUNK_2048 = {"muse": (32, 2048), "muse_swa": (32, 2048), "qwen38_dense": (32, 2048)}
ARMS = {
    "base": dict(policy=None),
    "neon": dict(policy=None),
    "r1": dict(policy=_CHUNK_2048, depth=False),
    "neon2": dict(policy=_CHUNK_2048, depth=False),
    "r2": dict(policy={"muse": (32, 1024), "muse_swa": (32, 1024), "qwen38_dense": (32, 512)}, depth=True,
               qwen_single_lse=True),
    "r3": dict(policy={"muse": (32, 1024), "muse_swa": (32, 1024), "qwen38_dense": (32, 512)}, depth=True),
}
SPLIT_ARMS = tuple(arm for arm, spec in ARMS.items() if spec["policy"])
CANDIDATE = "r3"
QWEN_DECODE_ROWS = 64


def split_policy(family: str, arm: str, kind: str = "full") -> tuple[int, int]:
    """(max_splits, split_chunk) of a split arm; ``B12X_DUEL4_POLICY`` overrides the candidate for sweeps."""
    key = "muse_swa" if family == "muse" and kind == "swa" else family
    policy = dict(ARMS[arm]["policy"] or {})
    if arm == CANDIDATE:
        policy.update({k: tuple(v) for k, v in json.loads(os.environ.get("B12X_DUEL4_POLICY", "{}")).items()})
    return tuple(policy.get(key, (1, 0)))


def ring_rows_for(window: int) -> int:
    """The engine's ``swa_ring(window, 64, 64)``."""
    return ((window + 64 + 63) // 64) * 64


def geometry(family: str):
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
    """The family's native decode program; only split arms ask for per-row splits."""
    policy = split_policy(family, arm, kind)
    max_splits = policy[0] if max_splits is None else max_splits
    split_chunk = policy[1] if split_chunk is None else split_chunk
    split = arm in SPLIT_ARMS and max_splits > 1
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
        return compile_inkling2_attention_aot(g, kind="global" if kind == "full" else "local",
                                              route="decode", max_rows=4096, kv_format="i8")
    from b12x.integration.cuteafd.qwen_dense import compile_qwen_dense_full_gqa_aot

    if split:
        return compile_qwen_dense_full_gqa_aot(geo["g"], max_rows=QWEN_DECODE_ROWS, max_splits=max_splits,
                                               kv_format="i8", split_chunk=split_chunk)
    # The engine exports and launches the single-split program (qwen3_5/block.rs: splits == 1).
    return compile_qwen_dense_full_gqa_aot(geo["g"], max_rows=QWEN_DECODE_ROWS, max_splits=1, kv_format="i8")


class Case:
    """One (family, kind, window) program with data for ``conc`` sequences of ``ctx`` keys."""

    def __init__(self, family: str, kind: str, *, ctx: int, conc: int, window: int = 0, arm: str = "base",
                 max_q: int = 8, seed: int = 20261202, page_bias: int = 0, shuffle_pages: bool = True,
                 max_splits: int | None = None, split_chunk: int | None = None, amplitude: float = 1.0,
                 fmt: str = "i8", program=None, shared: "Case | None" = None, history: int = SWA_HISTORY):
        """``shared``: another arm's Case of the same group; its inputs are reused, not rebuilt."""
        from b12x.attention._shared.gqa_int_cache import integer_record_layout
        from b12x.attention._shared.kv_int_quant import pack_gqa_record_torch, unpack_gqa_record_torch

        self.family, self.kind, self.ctx, self.conc, self.window, self.arm = family, kind, ctx, conc, window, arm
        self.fmt = fmt
        policy = split_policy(family, arm, kind)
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
        # SWA bursts start at position ``history`` (the ring holds the window before it).
        self.history = history
        tokens = ctx if kind == "full" else history + max_q
        if kind == "full" and ctx < max_q:
            raise ValueError("context shorter than the verify burst")
        self.rows_max = conc * max_q
        self.sms = torch.cuda.get_device_properties(0).multi_processor_count
        if shared is not None:
            for name in ("packed", "packed_i8", "width", "q", "pages", "table", "cache", "ring_rows", "ring_bias",
                         "ring", "extent", "rel", "sinks", "_layouts"):
                if hasattr(shared, name):
                    setattr(self, name, getattr(shared, name))
            self.out = torch.empty_like(self.q)
            self._finish(program)
            return
        # One packed sequence, replicated into physically distinct regions per sequence.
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
            # The K1-dequantized records as native BF16 rows: every head's key, then every head's value.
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
            self.ring_bias = page_bias  # in ring units
            self.ring = torch.zeros((page_bias + conc) * ring_rows, width, dtype=packed.dtype, device=dev)
            if page_bias:
                self.ring[0].fill_(3)
            prior = torch.arange(history - window, history, device=dev)
            for c in range(conc):
                self.ring[(page_bias + c) * ring_rows + prior % ring_rows] = packed[prior]
        if family.startswith("inkling2"):
            extent = self.extent = window if kind == "swa" else self.g.rel_extent
            self.rel = (torch.randn(rows_max, self.heads, extent, device=dev, generator=gen) * 0.5).bfloat16()
            self.sinks = torch.randn(rows_max, self.heads, device=dev, generator=gen)
        self._layouts = {}
        self._finish(program)

    def _finish(self, program):
        self.program = self._compile() if program is None else program
        # The program's own split cap (an SWA window bounds it below the requested cap).
        self.cap = int(self.program.geometry.get("max_splits", 1)) if self.program.geometry.get("per_row_splits") else 1
        self.scratch = torch.empty(self._scratch_bytes(), dtype=torch.uint8, device="cuda")
        self._graphs = {}

    # ---- programs -----------------------------------------------------------------
    def _r1(self) -> bool:
        return self.arm in SPLIT_ARMS

    def _compile(self):
        return build_program(self.family, self.kind, self.window, arm=self.arm, max_splits=self.max_splits,
                             split_chunk=self.split_chunk, fmt=self.fmt)

    def _scratch_bytes(self) -> int:
        cap = QWEN_DECODE_ROWS if self.family == "qwen38_dense" else max(self.rows_max, 64)
        return max(int(self.program.scratch_bytes(cap)["scratch"]), 1024)

    # ---- launches -----------------------------------------------------------------
    def rows_layout(self, conc: int, q: int, ctx=None):
        """Row tensors for ``conc`` sequences x ``q`` verify rows.

        Full attention: sequence ``c`` ends at context ``ctx[c]`` (an int applies to all;
        default the built context). SWA: every burst starts at ``self.history``.
        """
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
            positions = (self.history + step).to(torch.int64)
            layout = dict(rows=rows, positions=positions,
                          slots=((self.ring_bias + seq) * self.ring_rows + positions % self.ring_rows).to(torch.int64),
                          first=(seq * q).to(torch.int32),
                          step=self.packed[self.history + step].contiguous())
        layout["tiles"] = torch.arange(rows, device=dev, dtype=torch.int32)
        layout["position_list"] = positions.tolist()
        self._layouts[key] = layout
        return layout

    def grid_depth(self, lay, start: int, stop: int) -> int:
        """Split grid depth the host passes for rows ``[start, stop)``.

        Depth arms take the largest row split count of the launch (the host knows every
        row's position); other split arms take their cap; unsplit programs one.
        """
        if self.cap <= 1 or self.kind != "full":
            return 1
        if not ARMS[self.arm].get("depth"):
            return self.max_splits
        return max(self.row_splits(p + 1) for p in lay["position_list"][start:stop])

    def launch(self, conc: int, q: int, ctx=None, *, start: int = 0, stop: int | None = None,
               out: torch.Tensor | None = None, alone: bool = False, depth: int | None = None):
        """Launch rows ``[start, stop)`` of the (conc, q) layout into ``out`` (default ``self.out``).

        A full-attention slice may start anywhere (the keys are in the paged cache). An SWA
        slice must start at a sequence's first row, unless ``alone``: then the single row
        ``start`` is launched as a decode step whose earlier burst keys are read from the ring
        (the caller has committed them).
        """
        lay = self.rows_layout(conc, q, ctx)
        stop = lay["rows"] if stop is None else stop
        out = self.out if out is None else out
        n = stop - start
        s = slice(start, stop)
        f, p = self.family, self.program
        # Row-index tensors relative to the slice; kept alive in the layout (a captured graph
        # holds their addresses) and built without any device-to-host read.
        if self.kind == "swa" and not alone and start % q:
            raise ValueError("an SWA slice starts at a sequence's first row")
        if alone and n != 1:
            raise ValueError("alone launches one row")
        first = lay.setdefault(("first", start, alone), torch.zeros(1, dtype=torch.int32, device="cuda") if alone
                               else lay["first"] if start == 0 else (lay["first"] - start).clamp_min(0))
        first = first if alone else first[s]
        if f == "muse":
            if self.kind == "full":
                # Per-row tables [rows, pages].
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
        """Write the burst's records into each sequence's ring (the engine's commit, by value)."""
        lay = self.rows_layout(conc, q)
        self.ring[lay["slots"]] = lay["step"]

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
        self.out.fill_(float("nan"))
        self.graph(conc, q).replay()
        torch.cuda.synchronize()
        rows = conc * q
        data = self.out[:rows].contiguous().view(torch.int16).cpu().numpy().tobytes()
        return hashlib.sha256(data).hexdigest()

    # ---- oracle -------------------------------------------------------------------
    def row_splits(self, keys: int) -> int:
        """Split count of a row with ``keys`` visible keys in this arm's program."""
        if self.family.startswith("inkling2"):
            if self.kind != "full":
                return 1
            from b12x.integration.cuteafd.inkling2_attention import DEFAULT_SPLIT_CHUNK, row_splits

            return row_splits(keys, 32, DEFAULT_SPLIT_CHUNK, self.sms)
        if self.cap <= 1:
            return 1
        return max(1, min(self.cap, (keys + self.split_chunk - 1) // self.split_chunk))

    def oracle(self, conc: int, q: int, ctx=None):
        """Independent FP64 attention over the K1-dequantized records: (out, lse) per row."""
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
            # Online over key chunks: bounded memory at 128K keys.
            score_parts = []
            for a in range(lo, pos + 1, 8192):
                b = min(pos + 1, a + 8192)
                keys = kd[a:b].double().repeat_interleave(self.group, 1)
                s = torch.einsum("hd,khd->hk", self.q[r].double(), keys)
                if self.family == "muse":
                    # Checkpoint boundaries: BF16 QK, BF16 after the 0.125 scale.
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

    def muse_tie_cosine(self, conc: int, q: int, ctx, row: int, head: int, got: torch.Tensor) -> float:
        """Best cosine of ``got`` against the FP64 oracle of one Muse (row, head) over the BF16
        roundings of its near-tie QK scores (within 1e-3 ulp of a rounding midpoint, the three
        most probable such keys)."""
        import itertools

        from b12x.attention._shared.kv_int_quant import unpack_gqa_record_torch

        lay = self.rows_layout(conc, q, ctx)
        pos = int(lay["positions"][row])
        lo = max(0, pos - self.window + 1) if self.kind == "swa" else 0
        kd, vd = unpack_gqa_record_torch(self.packed_i8[lo:pos + 1], self.layout)
        keys, values = kd[:, head // self.group].double(), vd[:, head // self.group].double()
        exact = keys @ self.q[row, head].double()
        near = exact.float().bfloat16().double()
        ulp = torch.exp2(torch.floor(torch.log2(near.abs().clamp_min(1e-30))) - 7)
        other = near + torch.where(exact >= near, ulp, -ulp)
        tie = ((exact - (near + other) / 2).abs() < 1e-3 * ulp).nonzero().flatten()
        prob = (near * 0.125).softmax(0)
        tie = tie[prob[tie].argsort(descending=True)][:3].tolist()
        best = -1.0
        for flips in itertools.product((False, True), repeat=len(tie)):
            score = near.clone()
            for index, flip in zip(tie, flips):
                if flip:
                    score[index] = other[index]
            out = (score * 0.125).softmax(0) @ values
            best = max(best, torch.nn.functional.cosine_similarity(got.double(), out, dim=0).item())
        return best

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
        """Splits of this row that hold an LSE (0: the row was written directly)."""
        keys = position + 1
        if self.kind == "swa":
            keys = min(keys, self.window)
        n = self.row_splits(keys)
        if n == 1 and not (self.family == "qwen38_dense" and ARMS[self.arm].get("qwen_single_lse")):
            return 0
        return n

    def partial_lse(self, conc: int, q: int, ctx=None, rows: int | None = None):
        """(merged natural-log LSE per (row, head), row mask) from the last launch, or None.

        The mask marks rows whose program kept an LSE (split rows; every dense Qwen r2 row).
        """
        lay = self.rows_layout(conc, q, ctx)
        rows = lay["rows"] if rows is None else rows
        table = self.lse_table(rows)
        if table is None:
            return None
        merged = torch.zeros(rows, self.heads, dtype=torch.float64, device="cuda")
        mask = torch.zeros(rows, dtype=torch.bool, device="cuda")
        for r in range(rows):
            n = self.lse_splits(int(lay["positions"][r]))
            if n:
                merged[r] = torch.logsumexp(table[r, :n].double(), 0)
                mask[r] = True
        return merged, mask


def inspect(compile_fn, directory: Path, keep_sass: bool = False) -> list[dict]:
    """Resource usage and SASS opcode counts of an exported program, per kernel.

    Offline diagnostic on the exact exported cubins (cuobjdump); nothing is launched.
    """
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
                                ldl=histogram.get("LDL", 0), stl=histogram.get("STL", 0),
                                opcodes=dict(histogram.most_common(28)),
                                sha256=hashlib.sha256(blob).hexdigest()[:16]))
    return kernels


def compare(out: torch.Tensor, oracle: torch.Tensor):
    """(min cosine over heads, max relative L2 over rows)."""
    o = out.double()
    cos = torch.nn.functional.cosine_similarity(o, oracle, dim=-1).min().item()
    rel = ((o - oracle).flatten(1).norm(dim=1) / oracle.flatten(1).norm(dim=1).clamp_min(1e-8)).max().item()
    return cos, rel


# ---- arms ------------------------------------------------------------------------------
def group_key(group) -> tuple:
    return (group["family"], group["kind"], group["window"])


def load_programs(arm: str, root: str, cache_dir: str, groups) -> dict:
    """Compile one arm's programs from its own source tree, in this process.

    Every ``b12x`` module is dropped and re-imported from ``root``; the compiled programs keep
    their own modules alive. The arm gets a private compile cache (cache keys carry no source
    identity).
    """
    for name in [m for m in sys.modules if m == "b12x" or m.startswith("b12x.")]:
        del sys.modules[name]
    os.environ["B12X_COMPILE_CACHE_DIR"] = cache_dir
    sys.path.insert(0, root)
    try:
        import b12x

        found = Path(b12x.__file__).resolve().parents[1]
        if found != Path(root).resolve():
            raise RuntimeError(f"{arm}: b12x resolved to {found}, expected {root}")
        return {group_key(g): build_program(g["family"], g["kind"], g["window"], arm=arm) for g in groups}
    finally:
        sys.path.remove(root)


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
    except Exception as error:
        return dict(error=str(error))


def plan(families, contexts, windows):
    for family in families:
        for ctx in contexts:
            yield dict(family=family, kind="full", ctx=ctx, window=0)
        if family != "qwen38_dense":  # dense Qwen has no sliding-window layers
            for window in windows:
                yield dict(family=family, kind="swa", ctx=0, window=window)


def drive(roots: dict, output: Path, *, families=FAMILIES, contexts=CONTEXTS, windows=WINDOWS,
          concurrency=CONCURRENCY, verify_rows=VERIFY_ROWS, pairs: int = 7, target_ms: float = 20.0,
          cache_root: str = "/tmp/duel4-cc"):
    """Interleaved table: per case, ``pairs`` rounds over every arm in rotating order.

    ``roots`` maps arm name to source tree, the reference arm first. All arms run in this
    process on the same inputs.
    """
    arms = list(roots)
    ref = arms[0]
    groups = list(plan(families, contexts, windows))
    programs = {arm: load_programs(arm, roots[arm], f"{cache_root}/{arm}", groups) for arm in arms}
    results = []
    meta = dict(device=torch.cuda.get_device_name(0), roots=roots, pairs=pairs, target_ms=target_ms,
                policy={arm: ARMS[arm]["policy"] for arm in arms if arm in SPLIT_ARMS},
                policy_override=os.environ.get("B12X_DUEL4_POLICY"),
                gpu=nvml_snapshot(), nvml=[])
    for group in groups:
        conc_max = max(concurrency)
        data = Case(group["family"], group["kind"], ctx=group["ctx"], conc=conc_max, window=group["window"],
                    arm=ref, program=programs[ref][group_key(group)])
        cases = {ref: data}
        for arm in arms[1:]:
            cases[arm] = Case(group["family"], group["kind"], ctx=group["ctx"], conc=conc_max,
                              window=group["window"], arm=arm, program=programs[arm][group_key(group)],
                              shared=data)
        meta["nvml"].append(dict(group=group, before=nvml_snapshot()))
        keys = group["ctx"] if group["kind"] == "full" else group["window"]
        for conc in concurrency:
            for q in verify_rows:
                sha = {arm: case.digest(conc, q) for arm, case in cases.items()}
                iters = {arm: max(3, min(2000, int(target_ms * 1000 / max(case.time(conc, q, 2), 1.0))))
                         for arm, case in cases.items()}
                samples = {arm: [] for arm in arms}
                for pair in range(pairs):
                    for arm in arms[pair % len(arms):] + arms[:pair % len(arms)]:
                        samples[arm].append(cases[arm].time(conc, q, iters[arm]))
                row = dict(**group, conc=conc, q=q, rows=conc * q)
                for arm in arms:
                    v = samples[arm]
                    ratios = [b / x for b, x in zip(samples[ref], v)]
                    row[arm] = dict(us=statistics.median(v), min=min(v), max=max(v),
                                    speedup=statistics.median(ratios), speedup_min=min(ratios),
                                    speedup_max=max(ratios), same_bits=sha[arm] == sha[ref],
                                    splits=cases[arm].row_splits(keys), samples=v)
                results.append(row)
                print("DUEL4 " + json.dumps({k: (v if not isinstance(v, dict) or k not in arms else
                                                 dict(us=round(v["us"], 1), x=round(v["speedup"], 3)))
                                             for k, v in row.items()}), flush=True)
                output.write_text(json.dumps(dict(meta=meta, results=results), indent=1) + "\n")
        meta["nvml"][-1]["after"] = nvml_snapshot()
        del cases, data
        torch.cuda.empty_cache()
    output.write_text(json.dumps(dict(meta=meta, results=results), indent=1) + "\n")
    return results


def export(arm: str, output: Path, families=FAMILIES, windows=WINDOWS, target: int = 120):
    """CPU-only: compile and export every program of one arm for ``target``, with resources and SASS."""
    from b12x._lib.aot_target import describe_target

    describe_target(target)
    report = {}
    for group in plan(families, CONTEXTS[:1], windows):
        label = f"{group['family']}-{group['kind']}{group['window'] or ''}"
        report[label] = inspect(lambda: build_program(group["family"], group["kind"], group["window"], arm=arm),
                                output / arm / label, keep_sass=True)
        print("DUEL4_EXPORT " + json.dumps(dict(arm=arm, program=label, kernels=report[label])), flush=True)
    (output / f"{arm}-programs.json").write_text(json.dumps(report, indent=1) + "\n")


def sanitize():
    """Small launches of every candidate program, for a compute-sanitizer run of this process.

    Two sequences with different split counts, bursts of 1, 2 and 8 rows; outputs must be finite.
    """
    torch.backends.cuda.matmul.allow_tf32 = False
    for group in plan(FAMILIES, (3000,), WINDOWS):
        # The SWA burst starts where the window's first key crosses a tile boundary mid-burst.
        case = Case(group["family"], group["kind"], ctx=group["ctx"], conc=2, window=group["window"], arm=CANDIDATE,
                    history=SWA_HISTORY + 60)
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
    d = sub.add_parser("drive")
    d.add_argument("--arm", action="append", required=True, help="name=source-root, the reference arm first")
    d.add_argument("--output", type=Path, required=True)
    d.add_argument("--pairs", type=int, default=7)
    e = sub.add_parser("export")
    e.add_argument("--arm", choices=tuple(ARMS), required=True)
    e.add_argument("--path", action="append", default=[])
    e.add_argument("--output", type=Path, required=True)
    e.add_argument("--target", type=int, choices=(120, 121), default=120)
    e.add_argument("--policy", help="JSON per-family (max_splits, split_chunk) override, as B12X_DUEL4_POLICY")
    sub.add_parser("sanitize")
    args = parser.parse_args()
    if args.role == "sanitize":
        sanitize()
    elif args.role == "export":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        if args.policy:
            os.environ["B12X_DUEL4_POLICY"] = args.policy
        # Isolated interpreter (-I): the source tree is selected explicitly, never by the cwd.
        sys.path[:0] = args.path
        export(args.arm, args.output, target=args.target)
    else:
        drive(dict(item.split("=", 1) for item in args.arm), args.output, pairs=args.pairs)


if __name__ == "__main__":
    main()
