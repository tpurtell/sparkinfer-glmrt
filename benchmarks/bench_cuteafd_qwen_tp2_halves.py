#!/usr/bin/env python3
"""Half-size Flash Next programs of a two-GPU head split (``qwen4_tp2_half``): are they right, how fast are they?

One GPU runs the whole programs and both ranks' halves over random weights.

  --mode check   Head-wise stages and output-side slices: both halves equal the whole bit for bit.
                 Input-side cuts (out projections, gated shared down) give FP32 halves: bf16(half 0 + half 1)
                 against an FP64 reference, every element within 2^-8 |sum| + 1e-5 |x||w| (one rounding)
                 and an RMS error of at most 1.1 times the whole's. Any failure exits 1.
  --mode sweep   Row tiles for the BF16 half shapes (each must keep prefill_config's bits).
  --mode time    Duration of every kernel (CUPTI) at each row count: L2 flushed by a read before each
                 program, whole and half in turn, two passes.

``--compile-only`` fills the disk compile cache without a GPU.
"""

import argparse
import json
import statistics
import sys
from functools import lru_cache
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROWS = (1, 8, 16, 64)
PREFILL = 4096
CONTEXT = 256  # decode: history tokens of every row (--context)
PLAN = 1  # decode attention's startup ``plan_rows`` (--plan): the engine passes 1 without drafts, drafts + 1 with
U = 2.0 ** -8  # BF16 unit roundoff
BF16, F32 = torch.bfloat16, torch.float32

_OUT = ((1, 4, 16, 32, 10, 64), (1, 2, 16, 16, 10, 64), (1, 1, 16, 16, 10, 64), (1, 2, 16, 32, 6, 128),
        (2, 2, 32, 32, 10, 64), (2, 2, 64, 64, 6, 64))
_WIDE = ((1, 2, 16, 32, 6, 128), (1, 4, 16, 64, 6, 64), (1, 1, 16, 32, 6, 64), (1, 1, 16, 16, 6, 128),
         (2, 2, 32, 32, 8, 64), (2, 2, 64, 64, 6, 64))
# [N, K] -> candidates (warp_m, warp_n, tile_m, tile_n, stages, tile_k): GDN in, attention in, out projections.
SWEEP = {(8240, 2560): _WIDE, (7296, 2560): _WIDE, (2560, 3072): _OUT}


def geometries():
    from b12x.integration.cuteafd._common import QWEN38_FLASH_NEXT, qwen4_tp2_half

    return QWEN38_FLASH_NEXT, qwen4_tp2_half()


@lru_cache(maxsize=None)
def program(kind, half, cap, live=False, kv="fp8"):
    from b12x.integration.cuteafd import qwen4, qwen4_attention as a, qwen4_gdn as gdn

    g = geometries()[int(half)]
    decode = cap <= 64
    route = "decode" if decode else "prefill"
    extra = {"live_rows": True} if live else {}
    partial = {"output_dtype": "float32"} if half else {}
    return {
        "gdn": lambda: gdn.compile_qwen4_gdn_aot(g, max_rows=cap, decode=decode, **partial, **extra),
        "gdn_commit": lambda: gdn.compile_qwen4_gdn_commit_aot(g),
        "attn_in": lambda: a.compile_qwen4_attn_projection_aot(g, max_rows=cap, **extra),
        "attn_post": lambda: a.compile_qwen4_attn_post_aot(g, max_rows=PREFILL, kv_format=kv, **extra),
        "expand": lambda: a.compile_qwen4_index_expand_aot(g),
        "gqa": lambda: a.compile_qwen4_sparse_gqa_aot(g, max_rows=cap, kv_format=kv, route=route, **extra),
        "attn_o": lambda: a.compile_qwen4_attn_o_aot(g, max_rows=cap, **partial, **extra),
        "shared": lambda: qwen4.compile_qwen4_shared_aot(g, **partial, **extra),
    }[kind]()


@lru_cache(maxsize=None)
def tile_program(n, k, tile):
    """One projection alone; ``tile`` None is prefill_config, the route every tile must match bit for bit."""
    import cutlass.cute as cute
    from cutlass import Int32
    from b12x.gemm.bf16_gemv._skinny import TmaBf16Projection
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program

    proj = TmaBf16Projection(n, k, tiles_by_rows=() if tile is None else ((64, *tile),))

    class Arm:
        @cute.jit
        def __call__(self, x: cute.Pointer, w: cute.Pointer, out: cute.Pointer, rows: Int32, stream):
            proj(x, w, out, rows, stream)

    return compile_program(Arm(), name="bench_qwen_tp2_tile", key=(n, k, tile) + proj.key(),
                           operands=(Operand("x", BF16, f"[rows,{k}]"), Operand("w", BF16, f"[{n},{k}]"),
                                     Operand("out", BF16, f"[rows,{n}]", "out")),
                           scalars=(Scalar("rows"),))


def compile_all():
    for half in (False, True):
        for cap in (64, PREFILL):
            for kind in ("gdn", "attn_in", "attn_post", "expand", "gqa", "attn_o", "shared"):
                program(kind, half, cap)
    # What tests/integration/test_cuteafd_qwen4_tp2_halves.py adds: live twins, BF16 KV and the state commit.
    program("gdn_commit", True, 64)
    for kv in ("fp8", "bf16"):
        program("attn_post", True, PREFILL, kv=kv), program("gqa", True, 64, kv=kv)
        for kind in ("gdn", "attn_in", "attn_post", "gqa", "attn_o"):
            program(kind, True, 64, live=True, kv=kv)
    program("shared", True, PREFILL, live=True)
    print("compiled programs", flush=True)
    for (n, k), tiles in SWEEP.items():
        for tile in (None, *tiles):
            tile_program(n, k, tile)
    print("compiled tiles", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------------------------------


class Rng:
    def __init__(self, seed):
        self.gen = torch.Generator("cuda").manual_seed(seed)

    def __call__(self, *shape, std=1.0, dtype=BF16):
        return (torch.randn(*shape, generator=self.gen, device="cuda") * std).to(dtype).contiguous()


def scratch(prog, rows):
    return torch.zeros(max(max(prog.scratch_bytes(rows).values(), default=256), 256) + 1024, dtype=torch.uint8,
                       device="cuda")


def align(value):
    return (value + 1023) // 1024 * 1024


def view(buf, offset, rows, width):
    return buf[offset:offset + rows * width * 2].view(BF16).view(rows, width)


def bits(t):
    return t.contiguous().view({1: torch.uint8, 2: torch.int16, 4: torch.int32}[t.element_size()])


def blocks(index_sizes, rank):
    """Rows of one rank: half of every block in ``index_sizes`` (a negative size stays whole)."""
    out, at = [], 0
    for size in index_sizes:
        whole, size = size < 0, abs(size)
        out.append(torch.arange(at, at + size) if whole else torch.arange(at + rank * size // 2, at + (rank + 1) * size // 2))
        at += size
    return torch.cat(out).cuda()


class Gdn:
    """One GDN layer: the whole and both ranks' weights, states and launches."""

    def __init__(self, rows, sequences=None, seed=863, spec=0):
        g, h = geometries()
        self.g, self.h, self.rows, self.spec = g, h, rows, spec
        self.cap = 64 if rows <= 64 else PREFILL
        r = Rng(seed + rows)
        k, v, n = g.gdn_key_width, g.gdn_value_width, g.gdn_value_heads
        self.x = r(rows, g.hidden, std=0.5)
        w_in = r(g.gdn_in_width, g.hidden, std=g.hidden ** -0.5)
        w_out = r(g.hidden, v, std=v ** -0.5)
        conv_w, a_log, dt = r(g.gdn_conv_width, 4, std=0.5, dtype=F32), r(n, std=0.5, dtype=F32), r(n, std=0.5, dtype=F32)
        self.norm_w = (1 + r(128, std=0.1, dtype=F32)).bfloat16()
        seqs = (rows if rows <= 64 else 1) if sequences is None else sequences
        each = rows // seqs
        self.slots = torch.arange(seqs, device="cuda", dtype=torch.int32).repeat_interleave(each)
        self.first = self.slots * each
        conv = r(seqs, 3, g.gdn_conv_width, std=0.5)
        state = r(seqs, n, 128, 128, std=0.05, dtype=F32)
        self.arms = {"whole": (g, w_in, conv_w, a_log, dt, w_out, conv, state)}
        self.cols = []
        for rank in (0, 1):
            rows_in = blocks((k, k, v, v, n, n), rank)
            chan, heads, val = blocks((k, k, v), rank), blocks((n,), rank), blocks((v,), rank)
            self.cols.append((rows_in, chan, heads, val))
            self.arms[f"half{rank}"] = tuple(t if i == 0 else t.contiguous() for i, t in enumerate(
                (h, w_in[rows_in], conv_w[chan], a_log[heads], dt[heads], w_out[:, val], conv[:, :, chan], state[:, heads])))
        self.out = {a: torch.empty(rows, g.hidden, dtype=BF16 if a == "whole" else F32, device="cuda") for a in self.arms}
        self.prog = {a: program("gdn", a != "whole", self.cap) for a in self.arms}
        self.scratch = {a: scratch(p, rows) for a, p in self.prog.items()}
        self.replay = {a: torch.zeros(max(int(p.geometry.get("replay_bytes") or 0) // 4, 4), device="cuda")
                       for a, p in self.prog.items()}

    def launch(self, arm):
        _, w_in, conv_w, a_log, dt, w_out, conv, state = self.arms[arm]
        prog = self.prog[arm]
        spec = any(op.name == "replay" for op in prog.operands)
        prog.launch(self.x, w_in, conv_w, a_log, dt, self.norm_w, w_out, conv, state, self.slots, self.first,
                    self.out[arm], *([self.replay[arm]] if spec else []), self.scratch[arm],
                    scalars=[self.rows] + [self.spec] * spec)

    def parts(self, arm):
        """(in projection rows, gated-norm rows) in the scratch."""
        g, rows = self.arms[arm][0], self.rows
        y = align(rows * g.gdn_in_width * 2) + align(rows * g.gdn_conv_width * 2) + align(rows * g.gdn_value_width * 2)
        return view(self.scratch[arm], 0, rows, g.gdn_in_width), view(self.scratch[arm], y, rows, g.gdn_value_width)

    def check(self, report):
        for arm in self.arms:
            self.launch(arm)
        proj, y = self.parts("whole")
        _, _, _, _, _, w_out, conv, state = self.arms["whole"]
        name = f"gdn rows {self.rows}"
        for rank, (rows_in, chan, heads, val) in enumerate(self.cols):
            p, q = self.parts(f"half{rank}")
            _, _, _, _, _, _, hconv, hstate = self.arms[f"half{rank}"]
            report.same(f"{name} in projection {rank}", p, proj[:, rows_in])
            report.same(f"{name} recurrence and norm {rank}", q, y[:, val])
            report.same(f"{name} conv state {rank}", hconv, conv[:, :, chan])
            report.same(f"{name} recurrent state {rank}", hstate, state[:, heads])
        report.summed(f"{name} out projection", self.out["whole"], self.out["half0"], self.out["half1"], y, w_out)


class Attention:
    """One full-attention layer; in decode every row its own sequence unless ``sequences`` says otherwise, one sequence
    in prefill; ``check`` reads FP8 KV records."""

    def __init__(self, rows, sequences=None, seed=8630, kv="fp8"):
        g, h = geometries()
        self.g, self.h, self.rows, self.kv = g, h, rows, kv
        self.cap = 64 if rows <= 64 else PREFILL
        r = Rng(seed + rows)
        d = g.head_dim
        self.x = r(rows, g.hidden, std=0.5)
        w_in, w_o = r(g.attn_in_width, g.hidden, std=g.hidden ** -0.5), r(g.hidden, g.heads * d, std=(g.heads * d) ** -0.5)
        self.norms = [r(w, std=0.1) for w in (d, d, 128, 128)]
        decode = rows <= 64
        history = CONTEXT if decode else PREFILL
        seqs = (sequences or rows) if decode else 1
        each = rows // seqs
        pages = -(-(history + each) // 64)
        order = torch.randperm(seqs * pages, generator=r.gen, device="cuda").view(seqs, pages)
        self.positions = history + torch.arange(rows, device="cuda") % each
        seq = torch.arange(rows, device="cuda") // each
        self.pages, self.table = pages, (order[seq] if decode else order).to(torch.int32).contiguous()  # decode: a table row per row
        slot = lambda s, p: order[s, p // 64] * 64 + p % 64  # noqa: E731
        self.kv_slots = slot(seq, self.positions)
        # A block's pooled key is written with its fourth token; the pool pages need no particular order here.
        pool = lambda s, p: torch.where(p % 4 == 3, s * pages * 16 + p // 4, torch.full_like(p, -1))  # noqa: E731
        self.pool_slots = pool(seq, self.positions)
        hist_seq = torch.arange(seqs, device="cuda").repeat_interleave(history)
        hist_pos = torch.arange(history, device="cuda").repeat(seqs)
        hist_x = r(seqs * history, g.hidden, std=0.5)
        # Past the dense limit a row reads 512 blocks: random ones, ascending, as the selection writes them.
        chosen = torch.full((rows, g.index_blocks), -1, dtype=torch.int32, device="cuda")
        if not decode:
            for i in range(0, rows, 256):
                p = self.positions[i:i + 256]
                score = torch.rand(len(p), (history + rows) // 4, generator=r.gen, device="cuda")
                score.masked_fill_(torch.arange(score.shape[1], device="cuda")[None] >= ((p + 1) // 4)[:, None], -1)
                chosen[i:i + 256] = score.topk(g.index_blocks, dim=1).indices.sort(dim=1).values.to(torch.int32)
        self.indices = torch.empty(rows, g.sparse_topk, dtype=torch.int32, device="cuda")
        program("expand", False, self.cap).launch(self.positions, chosen, self.indices,
                                                  torch.empty(rows, dtype=torch.int32, device="cuda"), scalars=[rows])
        e = lambda *s, dtype=BF16: torch.zeros(*s, dtype=dtype, device="cuda")  # noqa: E731
        self.arms, self.slices = {}, []
        for arm in ("whole", "half0", "half1"):
            q = g if arm == "whole" else h
            wi, wo = w_in, w_o
            if arm != "whole":
                rank = int(arm[-1])
                rows_in = blocks((2 * g.heads * d, g.kv_heads * d, g.kv_heads * d, -(g.index_heads + 1) * 128), rank)
                val = blocks((g.heads * d,), rank)
                self.slices.append((rows_in, val))
                wi, wo = w_in[rows_in].contiguous(), w_o[:, val].contiguous()
            s = dict(g=q, w_in=wi, w_o=wo, kv=e(seqs * pages, 64 * q.kv_record_bytes(kv), dtype=torch.uint8),
                     keys=e(seqs * pages * 64, 128), index=e(seqs * pages * 16 + 16, 128), query=e(rows, q.heads, d),
                     gate=e(rows, q.heads * d), index_q=e(rows, q.index_heads, 128), attn=e(rows, q.heads * d),
                     out=e(rows, g.hidden, dtype=BF16 if arm == "whole" else F32))
            for kind in ("attn_in", "gqa", "attn_o"):
                s["s_" + kind] = scratch(program(kind, arm != "whole", self.cap, kv=kv), rows)
            self.arms[arm] = s
            for i in range(0, seqs * history, PREFILL):
                part = slice(i, i + PREFILL)
                self._produce(arm, hist_x[part], hist_pos[part], slot(hist_seq[part], hist_pos[part]),
                              pool(hist_seq[part], hist_pos[part]), PREFILL)

    def _produce(self, arm, x, pos, kv_slots, pool_slots, cap):
        s, t = self.arms[arm], x.shape[0]
        half = arm != "whole"
        prog = program("attn_in", half, cap)
        own = x is self.x
        proj = s["s_attn_in"] if own else scratch(prog, t)
        q = s["g"]
        e = lambda *shape: torch.empty(*shape, dtype=BF16, device="cuda")  # noqa: E731
        query, gate, iq = (s["query"], s["gate"], s["index_q"]) if own else \
            (e(t, q.heads, q.head_dim), e(t, q.heads * q.head_dim), e(t, q.index_heads, 128))
        if own:
            rope, block_rope = self.rope
        else:
            rope = pos.to(torch.int32)[:, None].repeat(1, 3)
            block_rope = (pos - pos % 4).to(torch.int32)[:, None].repeat(1, 3)
        prog.launch(x, s["w_in"], proj, scalars=[t])
        program("attn_post", half, cap, kv=self.kv).launch(
            proj, *self.norms, rope, block_rope, kv_slots, pool_slots, s["kv"], s["keys"], s["index"], query, gate, iq,
            scalars=[t])

    @property
    def rope(self):
        if not hasattr(self, "_rope"):
            p = self.positions
            self._rope = (p.to(torch.int32)[:, None].repeat(1, 3), (p - p % 4).to(torch.int32)[:, None].repeat(1, 3))
        return self._rope

    def launch(self, arm):
        s, half, rows = self.arms[arm], arm != "whole", self.rows
        self._produce(arm, self.x, self.positions, self.kv_slots, self.pool_slots, self.cap)
        stride = self.pages if rows <= 64 else 0
        program("gqa", half, self.cap, kv=self.kv).launch(
            s["query"], s["kv"], self.positions, self.table, self.indices, s["attn"], s["s_gqa"],
            scalars=[rows, self.pages, stride, PLAN])
        program("attn_o", half, self.cap).launch(s["attn"], s["gate"], s["w_o"], s["out"], s["s_attn_o"],
                                                 scalars=[rows])

    def check(self, report):
        for arm in self.arms:
            self.launch(arm)
        w, name, d, rows = self.arms["whole"], f"attention rows {self.rows}", self.g.head_dim, self.rows
        proj = view(w["s_attn_in"], 0, rows, self.g.attn_in_width)
        gated = view(w["s_attn_o"], 0, rows, self.g.heads * d)
        for rank, (rows_in, val) in enumerate(self.slices):
            s = self.arms[f"half{rank}"]
            report.same(f"{name} in projection {rank}", view(s["s_attn_in"], 0, rows, self.h.attn_in_width), proj[:, rows_in])
            heads = slice(rank * self.h.heads, (rank + 1) * self.h.heads)
            report.same(f"{name} query {rank}", s["query"], w["query"][:, heads])
            # FP8 record: K bytes, V bytes [heads, 256], K scales, V scales [heads].
            whole, half = w["kv"].view(-1, self.g.kv_record_bytes("fp8")), s["kv"].view(-1, self.h.kv_record_bytes("fp8"))
            n = self.g.kv_heads
            take = torch.cat([torch.arange(a * d + rank * d, a * d + (rank + 1) * d) for a in (0, n)]
                             + [torch.arange(2 * n * d + (a + rank) * 4, 2 * n * d + (a + rank + 1) * 4) for a in (0, n)]).cuda()
            report.same(f"{name} KV records {rank}", half[:, :len(take)], whole[:, take])  # one head is padded to 528
            report.same(f"{name} index keys {rank}", s["index"], w["index"])
            report.same(f"{name} attention {rank}", s["attn"], w["attn"][:, val])
            report.same(f"{name} gate {rank}", view(s["s_attn_o"], 0, rows, self.h.heads * d), gated[:, val])
        report.summed(f"{name} out projection", w["out"], self.arms["half0"]["out"], self.arms["half1"]["out"], gated, w["w_o"])


class Shared:
    """The shared expert; each half folds the same BF16 shared-gate factor into its FP32 partial."""

    def __init__(self, rows, seed=8631):
        from b12x.integration.cuteafd.qwen4 import _shared_rows

        g, h = geometries()
        self.g, self.h, self.rows = g, h, rows
        r, i = Rng(seed + rows), g.shared_inter
        self.x = r(rows, g.hidden, std=0.5)
        full = torch.zeros(_shared_rows(g), g.hidden, dtype=BF16, device="cuda")
        full[:2 * i + 1] = r(2 * i + 1, g.hidden, std=g.hidden ** -0.5)
        down = r(g.hidden, i, std=i ** -0.5)
        self.n = {"whole": _shared_rows(g)}
        self.arms = {"whole": (full, down)}
        for rank in (0, 1):
            take = blocks((i, i, -1), rank)
            part = torch.zeros(_shared_rows(h), g.hidden, dtype=BF16, device="cuda")
            part[:i + 1] = full[take]
            self.arms[f"half{rank}"] = (part, down[:, blocks((i,), rank)].contiguous())
            self.n[f"half{rank}"] = _shared_rows(h)
        self.prog = {a: program("shared", a != "whole", PREFILL) for a in self.arms}
        self.scratch = {a: scratch(p, rows) for a, p in self.prog.items()}
        self.out = {a: torch.empty(rows, g.hidden, dtype=BF16 if a == "whole" else F32, device="cuda") for a in self.arms}

    def launch(self, arm):
        self.prog[arm].launch(self.x, *self.arms[arm], self.out[arm], self.scratch[arm], scalars=[self.rows])

    def parts(self, arm):
        """(shared-gate logits, SwiGLU rows) in the scratch."""
        i = (self.g if arm == "whole" else self.h).shared_inter
        return view(self.scratch[arm], 0, self.rows, self.n[arm])[:, 2 * i:2 * i + 1], \
            view(self.scratch[arm], align(self.rows * self.n[arm] * 2), self.rows, i)

    def check(self, report):
        for arm in self.arms:
            self.launch(arm)
        name, i = f"shared rows {self.rows}", self.g.shared_inter
        logit, hid = self.parts("whole")
        for rank in (0, 1):
            own, half = self.parts(f"half{rank}")
            report.same(f"{name} gate {rank}", own, logit)
            report.same(f"{name} SwiGLU {rank}", half, hid[:, rank * i // 2:(rank + 1) * i // 2])
        x, w, whole = hid.double(), self.arms["whole"][1].double(), self.out["whole"]
        down = x @ w.T
        # The whole program's BF16 gate, recovered from its rows: recomputing the sigmoid here could round the other way.
        gate = ((whole.double() * down).sum(1, keepdim=True) / down.square().sum(1, keepdim=True)).to(BF16).double()
        report.add(f"{name} gate is the sigmoid", (gate / torch.sigmoid(logit.double()) - 1).abs().max() <= 2 * U)
        report.bound(f"{name} down", whole, self.out["half0"], self.out["half1"], gate * down, gate * (x.abs() @ w.abs().T))


class Report:
    def __init__(self):
        self.lines, self.ok = [], True

    def add(self, text, ok, **measured):
        self.lines.append({"check": text, "ok": bool(ok), **measured})
        self.ok &= bool(ok)
        print(("ok    " if ok else "WRONG ") + text, flush=True)
        return bool(ok)

    def note(self, text):
        self.lines.append({"note": text})
        print("note  " + text, flush=True)

    def same(self, name, got, want, required=True):
        n = int((bits(got) != bits(want)).sum()) if got.shape == want.shape else -1
        live = bool((want != 0).any())
        if n == 0 and live:
            return self.add(f"{name}: bitwise equal", True)
        if not required and n > 0 and live:
            return False
        return self.add(f"{name}: {n} of {want.numel()} differ, nonzero {live}", False)

    def summed(self, name, whole, p0, p1, x, w):
        x, w = x.double(), w.double()
        self.bound(name, whole, p0, p1, x @ w.T, x.abs() @ w.abs().T)

    def bound(self, name, whole, p0, p1, exact, magnitude):
        total = (p0.float() + p1.float()).to(BF16)
        err = (total.double() - exact).abs()
        limit = U * exact.abs() * (1 + U) + 1e-5 * magnitude
        ratio = float(err.square().mean().sqrt() / (whole.double() - exact).square().mean().sqrt().clamp_min(1e-30))
        worst = float((err / limit.clamp_min(1e-30)).max())
        # The same bound for the whole kernel: above 1 the reference is wrong, except for the shared expert's two roundings.
        own = float(((whole.double() - exact).abs() / limit.clamp_min(1e-30)).max())
        ok = bool(torch.isfinite(total).all()) and worst <= 1 and ratio <= 1.1 and bool((whole != 0).any())
        self.add(f"{name}: worst {worst:.2f} of the bound (whole {own:.2f} of its own), RMS error {ratio:.2f}x the whole's", ok,
                 site=name, rms_ratio=ratio, worst_of_bound=worst)


# ---------------------------------------------------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------------------------------------------------


class Timer:
    def __init__(self):
        self.buf = torch.ones(384 << 18, dtype=F32, device="cuda")  # 384 MiB, three times the L2
        self.sink = torch.empty((), dtype=F32, device="cuda")

    def flush(self):
        torch.sum(self.buf, dim=0, out=self.sink)

    def measure(self, arms, reps):
        """{arm: [(kernel, median us)] in launch order}; ``arms`` maps a name to a launch callable."""
        from torch.profiler import ProfilerActivity, profile

        for fn in arms.values():  # warm-up, also brings the clocks up
            for _ in range(3):
                self.flush()
                fn()
        for _ in range(60):
            self.flush()
        torch.cuda.synchronize()
        order = []
        with profile(activities=[ProfilerActivity.CUDA], acc_events=True) as prof:
            names = list(arms)
            for i in range(reps):
                for name in names if i % 2 == 0 else names[::-1]:
                    self.flush()
                    arms[name]()
                    order.append(name)
            self.flush()
            torch.cuda.synchronize()
        kernels = sorted((e.start_ns(), e.duration_ns(), e.name()) for e in prof.profiler.kineto_results.events()
                         if "CUDA" in str(e.device_type()) and "Memcpy" not in e.name() and "Memset" not in e.name()
                         and "Event" not in e.name() and "Context" not in e.name() and "Wait" not in e.name())
        groups = []
        for start, dur, name in kernels:
            if "at::native" in name:
                groups.append([])
            elif groups:
                groups[-1].append((name, dur / 1e3, start / 1e3))
        groups = [g for g in groups if g]
        if len(groups) != len(order):
            raise RuntimeError(f"{len(groups)} kernel groups for {len(order)} launches")
        out = {}
        for name in arms:
            runs = [g for g, o in zip(groups, order) if o == name]
            if len({len(g) for g in runs}) != 1:
                raise RuntimeError(f"{name}: kernel counts {sorted({len(g) for g in runs})}")
            out[name] = [(runs[0][i][0], round(statistics.median(g[i][1] for g in runs), 3)) for i in range(len(runs[0]))]
            out[name].append(("span", round(statistics.median(g[-1][2] + g[-1][1] - g[0][2] for g in runs), 3)))
        return out


def telemetry():
    import subprocess

    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=uuid,clocks.sm,clocks.mem,temperature.gpu,power.draw,power.limit,"
                               "clocks_event_reasons.active", "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        return repr(exc)


def drafted(shapes):
    """Verify steps with drafts, ``(rows, sequences)``: the speculative replay record on, no state advance."""
    for rows, seqs in shapes:
        yield f"gdn/{rows}x{seqs}", lambda r=rows, s=seqs: Gdn(r, sequences=s, spec=1)
        yield f"attn/{rows}x{seqs}", lambda r=rows, s=seqs: Attention(r, sequences=s)
        yield f"shared/{rows}x{seqs}", lambda r=rows: Shared(r)


def cells(rows_list):
    """Every case of the check and timing modes, as (label, constructor)."""
    for rows in rows_list:
        yield f"gdn/{rows}", lambda r=rows: Gdn(r)
        yield f"attn/{rows}", lambda r=rows: Attention(r)
        yield f"shared/{rows}", lambda r=rows: Shared(r)
        if rows == 64:
            yield f"gdn8x8/{rows}", lambda r=rows: Gdn(r, sequences=8)


def run_host(reps):
    """Host time a kernel launch costs: batches short enough never to fill the launch queue, then a sync. Run it
    with and without a profiler; Python's share is the same in both, so the difference is the profiler's."""
    import time

    out = {}
    for label, case, kernels in (("gdn", Gdn(1), 6), ("shared", Shared(1), 4)):
        case.launch("whole")
        torch.cuda.synchronize()
        times = []
        for _ in range(reps * 10):
            start = time.perf_counter_ns()
            for _ in range(50):
                case.launch("whole")
            times.append((time.perf_counter_ns() - start) / 50 / 1e3)
            torch.cuda.synchronize()
        out[label] = {"kernels": kernels, "us_per_program": statistics.median(times)}
    per = (out["gdn"]["us_per_program"] - out["shared"]["us_per_program"]) / 2
    print(f"host {out}; per extra kernel {per:.2f} us", flush=True)
    return out


def run_sweep(reps):
    timer, result = Timer(), {}
    for (n, k), tiles in SWEEP.items():
        r = Rng(n + k)
        w = r(n, k, std=k ** -0.5)
        for rows in ROWS:
            x = r(rows, k, std=0.5)
            outs = {t: torch.full((rows, n), float("nan"), dtype=BF16, device="cuda")
                    for t in (None, *tiles)}
            arms = {str(t): (lambda t=t: tile_program(n, k, t).launch(x, w, outs[t], scalars=[rows])) for t in outs}
            times = timer.measure(arms, reps)
            same = {str(t): torch.equal(bits(o), bits(outs[None])) and bool(torch.isfinite(o).all()) for t, o in outs.items()}
            row = {t: (times[t][0][1], same[t]) for t in times}
            result[f"{n}x{k}/{rows}"] = row
            print(f"{n}x{k} rows {rows}: " + ", ".join(f"{t} {v}{'' if s else ' WRONG'}" for t, (v, s) in
                                                       sorted(row.items(), key=lambda z: z[1][0])), flush=True)
    return result


def main():
    global CONTEXT, PLAN
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("check", "sweep", "time", "host"), default="time")
    parser.add_argument("--rows", default=",".join(map(str, (*ROWS, PREFILL))))
    parser.add_argument("--reps", type=int, default=30)
    parser.add_argument("--only", default="", help="check and time: only this part (gdn, attn, shared)")
    parser.add_argument("--context", type=int, default=CONTEXT)
    parser.add_argument("--shapes", default="", help="check and time: verify steps with drafts instead, ROWSxSEQUENCES,...")
    parser.add_argument("--plan", type=int, default=PLAN)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    CONTEXT, PLAN = args.context, args.plan
    if args.compile_only:
        from b12x._lib.aot_target import describe_target

        describe_target(120)
        compile_all()
        return 0
    rows_list = [int(r) for r in args.rows.split(",")]
    shapes = [tuple(map(int, s.split("x"))) for s in args.shapes.split(",") if s]
    result, ok = {"mode": args.mode, "context": CONTEXT, "plan": PLAN, "torch": torch.__version__, "before": telemetry()}, True
    if args.mode == "check":
        report = Report()
        for label, build in drafted(shapes) if shapes else cells(rows_list):
            if args.only in ("", label.split("/")[0]):
                build().check(report)
                torch.cuda.empty_cache()
        result["checks"], ok = report.lines, report.ok
    elif args.mode == "host":
        result["host"] = run_host(args.reps)
    elif args.mode == "sweep":
        result["tiles"] = run_sweep(args.reps)
    else:
        timer = Timer()
        result["passes"] = []
        for number in (0, 1):
            out = {}
            for label, build in drafted(shapes) if shapes else cells(rows_list):
                if args.only not in ("", label.split("/")[0]):
                    continue
                case = build()
                out[label] = timer.measure({a: (lambda a=a: case.launch(a)) for a in ("whole", "half0")}, args.reps)
                spans = {a: v[-1][1] for a, v in out[label].items()}
                print(f"pass {number} {label}: whole {spans['whole']} us, half {spans['half0']} us", flush=True)
                del case
            result["passes"].append(out)
    result["after"] = telemetry()
    if args.json:
        args.json.write_text(json.dumps(result, indent=1) + "\n")
    print("ok" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
