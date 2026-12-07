#!/usr/bin/env python3
"""Real-checkpoint SM121 qualification of the Ergo EXL3-K4 MUL1 Spark kernels (#237).

Weights come only from the sealed #192 checkpoint wrldsuksgo2mars/Ergo-EXL3-K4-MC
(expert trellis/suh/svh/mul1, router, norms, token embeddings). No synthetic
weights. Programs covered are the SM121 ``ergo_exl3`` AOT family:
``ergo_exl3_rank_{512,640,768,1024,2048,4096}``, ``ergo_exl3_gather``,
``ergo_exl3_scatter`` and ``expert_partial_{bf16,fp8,nvfp4}`` (rotated=False).

Modes:
  oracle     independent decode + F64 oracle per stage, TP-sum vs F64 ideal,
             row/CTA invariance, large-row tails, routed TP6/TP4 pipeline with
             wire encoders, cross-T decode invariance, frozen CUDA graph.
  sanitizer  real-weight workload for compute-sanitizer (memcheck/synccheck/racecheck).
  probe      expert_partial row_map 0xFFFFFFFF sentinel (defense-in-depth probe).
  bench      warmed per-expert row curves and host-grouped TP6 rank layer curves.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from b12x.integration.cuteafd.ergo_exl3_rank import (  # noqa: E402
    BITS, HIDDEN, INTERMEDIATE, EXPERTS, TOPK, MUL1, WIDTHS, UNIT,
    compile_ergo_exl3_rank_aot, compile_ergo_exl3_route_rows_aot, packed_unit_spans,
)
from b12x.moe._shared.kernels.w4a16.expert_partial import (  # noqa: E402
    compile_expert_partial_aot, partial_row_bytes,
)
from tests._reference.native_trellis import Reference  # noqa: E402
from qualify_ergo_sm121 import (  # noqa: E402
    decode_wire_torch, encode_wire_torch, query_gpu_telemetry,
)

SNAP = ("/mnt/sparknest/hf-home/hub/models--wrldsuksgo2mars--Ergo-EXL3-K4-MC/"
        "snapshots/6e3bb570c8b09c54077ebc34bf1661b2cd6f3608")
BF16_SNAP = ("/mnt/sparknest/hf-home/hub/models--Amazon-FMR--Ergo-bf16/"
             "snapshots/f47e685ec4b5095a0880e05cc514a4026859f9ed")
EPS = 1e-12
ROUTED_SCALE = 2.8284271247461903
CAP = 4096
FORMATS = ("bf16", "fp8", "nvfp4")
UNITS = INTERMEDIATE // UNIT  # 32
# (layer, expert): first MoE layer incl. the #192 diagnostic expert 121, the
# #192 layer-4 expert-248 coverage-audit pair, and the last layer.
ORACLE_EXPERTS = ((1, 121), (1, 0), (4, 248), (4, 7), (63, 255), (63, 100))
WORLDS = (1, 2, 4, 6, 8)
LARGE_ROWS = (256, 1024, 2048, 2730, 2731, 2752, 4096)
PIPE_LAYER = 4
PIPE_TOKENS = (1, 17, 64, 512)
BENCH_ROWS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 2730, 2731, 2752, 4096)
LAYER_TOKENS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 2752, 4096)


class QualFail(RuntimeError):
    pass


def check(cond, msg):
    if not cond:
        raise QualFail(msg)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------------------
# Checkpoint access (sealed #192 snapshot)
# ---------------------------------------------------------------------------

class Ckpt:
    def __init__(self, snap: str):
        from safetensors import safe_open
        self.safe_open = safe_open
        self.snap = Path(snap)
        self.config = json.loads((self.snap / "config.json").read_text())
        q = self.config["quantization_config"]
        check(q["quant_method"] == "exl3" and q["bits"] == 4 and q["codebook"] == "mul1"
              and q["codebook_multiplier"] == MUL1, f"unexpected quantization_config {q}")
        check(self.config["hidden_size"] == HIDDEN and self.config["moe_intermediate_size"] == INTERMEDIATE
              and self.config["num_experts"] == EXPERTS and self.config["num_experts_per_tok"] == TOPK,
              "unexpected Ergo geometry")
        self.index = json.loads((self.snap / "model.safetensors.index.json").read_text())["weight_map"]
        self._handles = {}
        self.hashes = {}

    def _file(self, name):
        fn = self.index[name]
        if fn not in self._handles:
            self._handles[fn] = self.safe_open(self.snap / fn, framework="pt", device="cpu")
        return self._handles[fn]

    def get(self, name):
        return self._file(name).get_tensor(name)

    def rows(self, name, n):
        return self._file(name).get_slice(name)[:n].contiguous()

    def expert(self, layer, e):
        p = f"layers.{layer}.feed_forward.experts.{e}."
        t = {}
        for proj in ("up", "down"):
            for s in ("trellis", "suh", "svh", "mul1"):
                t[f"{proj}_{s}"] = self.get(f"{p}{proj}_proj.{s}")
            check(int(t[f"{proj}_mul1"]) & 0xFFFFFFFF == MUL1, f"L{layer}e{e} {proj} mul1 mismatch")
        check(tuple(t["up_trellis"].shape) == (HIDDEN // 16, INTERMEDIATE // 16, 64)
              and t["up_trellis"].dtype == torch.int16, "up trellis shape")
        check(tuple(t["down_trellis"].shape) == (INTERMEDIATE // 16, HIDDEN // 16, 64), "down trellis shape")
        check(t["up_suh"].dtype == torch.float16 and t["up_suh"].numel() == HIDDEN
              and t["up_svh"].numel() == INTERMEDIATE and t["down_suh"].numel() == INTERMEDIATE
              and t["down_svh"].numel() == HIDDEN, "suh/svh shapes")
        h = hashlib.sha256()
        for k in ("up_trellis", "up_suh", "up_svh", "down_trellis", "down_suh", "down_svh"):
            h.update(t[k].numpy().tobytes())
        self.hashes[f"L{layer}e{e}"] = h.hexdigest()
        return t

    def layer_dense(self, layer):
        p = f"layers.{layer}."
        return dict(ffn_norm=self.get(p + "ffn_norm.weight").float(),
                    gate_kernel=self.get(p + "feed_forward.gate_kernel").float(),
                    router_bias=self.get(p + "feed_forward.router_bias").float(),
                    out_norm=self.get(p + "feed_forward.expert_output_norm.scale").float())


def real_inputs(ck: Ckpt, layer: int, n: int = CAP):
    """Real token embeddings, RMS-normed with the layer's ffn_norm (BF16 expert input)."""
    emb = ck.rows("tok_embeddings.weight", n).float()
    d = ck.layer_dense(layer)
    x = F.rms_norm(emb, (HIDDEN,), weight=d["ffn_norm"], eps=EPS).bfloat16().contiguous()
    return x, d


def route(x, d):
    scores = (x.float() @ d["gate_kernel"]).sigmoid()
    ids = (scores + d["router_bias"]).topk(TOPK, dim=-1).indices
    g = scores.gather(1, ids)
    w = g / g.sum(-1, keepdim=True) * ROUTED_SCALE
    return ids.to(torch.int32).contiguous(), w.float().contiguous()


# ---------------------------------------------------------------------------
# Independent decode (Reference-anchored) and oracles
# ---------------------------------------------------------------------------

_PERM = None


def _perm(device):
    global _PERM
    if _PERM is None or _PERM[0].device != device:
        rows, cols = [], []
        for lane in range(32):
            r, c = 2 * (lane % 4), lane // 4
            for pr, pc in ((r, c), (r + 1, c), (r + 8, c), (r + 9, c),
                           (r, c + 8), (r + 1, c + 8), (r + 8, c + 8), (r + 9, c + 8)):
                rows.append(pr)
                cols.append(pc)
        _PERM = (torch.tensor(rows, device=device), torch.tensor(cols, device=device))
    return _PERM


def decode_tiles_gpu(raw: torch.Tensor) -> torch.Tensor:
    """MSB-first tail-biting MUL1 K4 decode of [n*128] uint8 (GPU) -> [n,16,16] F32.

    State i is the 16-bit big-endian window of the circular 1024-bit stream ending
    at bit 4i+3 (same law as Reference.codewords), read from two adjacent words.
    """
    dev = raw.device
    words_all = raw.view(torch.int32).reshape(-1, 32).to(torch.int64) & 0xFFFFFFFF
    n = words_all.shape[0]
    out = torch.empty((n, 16, 16), dtype=torch.float32, device=dev)
    start = (torch.arange(256, dtype=torch.int64, device=dev) * 4 - 12) % 1024
    w0, off = start // 32, start % 32
    w1 = (w0 + 1) % 32
    inv = torch.tensor([0x1EEE], dtype=torch.int16, device=dev).view(torch.float16).double()
    bias = torch.tensor([0xC931 - 65536], dtype=torch.int16, device=dev).view(torch.float16).double()
    pr, pc = _perm(dev)
    for s in range(0, n, 32768):
        words = words_all[s:s + 32768]
        combined = (words[:, w0] << 16) | (words[:, w1] >> 16)
        states = (combined >> (32 - off)) & 0xFFFF
        r = (states * MUL1) & 0xFFFFFFFF
        summed = (r & 255) + ((r >> 8) & 255) + ((r >> 16) & 255) + ((r >> 24) & 255)
        acc = (summed + 0x6400).to(torch.int32).to(torch.int16).view(torch.float16).double()
        vals = (acc * inv + bias).half().float()
        tiles = torch.empty((words.shape[0], 16, 16), dtype=torch.float32, device=dev)
        tiles[:, pr, pc] = vals
        out[s:s + 32768] = tiles
    return out


def dense_weights(t, dev, anchor_rng=None):
    """Directly decode checkpoint-layout trellis to dense [in, out] F32 (exact F16 values)."""
    res = {}
    for proj, (k, n) in (("up", (HIDDEN, INTERMEDIATE)), ("down", (INTERMEDIATE, HIDDEN))):
        tr = t[f"{proj}_trellis"]
        raw = tr.view(torch.uint8).reshape(-1).to(dev)
        tiles = decode_tiles_gpu(raw)
        if anchor_rng is not None:
            pick = anchor_rng.choice(tiles.shape[0], 48, replace=False)
            host = tr.numpy().reshape(-1, 64)
            ref = Reference("mul1").decode_tiles(host[pick].tobytes(), BITS)
            check(np.array_equal(tiles[torch.as_tensor(pick, device=dev)].cpu().numpy().view(np.int32),
                                 ref.view(np.int32)), f"GPU decoder != Reference on {proj}")
        res[proj] = tiles.reshape(k // 16, n // 16, 16, 16).permute(0, 2, 1, 3).reshape(k, n).contiguous()
    return res


def had128(x):
    """Exact natural-order F32 H128 butterfly matching _w4a8_had128_quad."""
    y = x.float().clone().reshape(*x.shape[:-1], -1, 128)
    for width in (1, 2, 4, 8, 16, 32, 64):
        z = y.reshape(*y.shape[:-1], -1, 2, width)
        a, b = z[..., 0, :].clone(), z[..., 1, :].clone()
        z[..., 0, :], z[..., 1, :] = a + b, a - b
    return (y * np.float32(0.088388347648)).reshape_as(x)


def had128_f64(x):
    y = x.double().clone().reshape(*x.shape[:-1], -1, 128)
    for width in (1, 2, 4, 8, 16, 32, 64):
        z = y.reshape(*y.shape[:-1], -1, 2, width)
        a, b = z[..., 0, :].clone(), z[..., 1, :].clone()
        z[..., 0, :], z[..., 1, :] = a + b, a - b
    return (y / np.sqrt(128.0)).reshape_as(x)


def ideal_f64(x, W, s):
    """EXL3 expert with no intermediate rounding: F64 throughout."""
    up = had128_f64(x.double() * s["up_suh"].double()) @ W["up"].double()
    lin = had128_f64(up) * s["up_svh"].double()
    act = lin.clamp_min(0) ** 2
    dn = had128_f64(act * s["down_suh"].double()) @ W["down"].double()
    return had128_f64(dn) * s["down_svh"].double()


def chain_f64(x, Wup, Wdn, up_suh, up_svh, dn_suh, dn_svh):
    """Kernel-semantics oracle (F16 rotated inputs, BF16 ReLU2 boundary), F64 matmuls."""
    up_rot = had128(x.float() * up_suh.float()).half()
    acc = (up_rot.double() @ Wup.double()).float()
    lin = (had128(acc) * up_svh.float()).bfloat16().float()
    act = (lin.clamp_min(0.0) ** 2).bfloat16()
    dn_rot = had128(act.float() * dn_suh.float()).half()
    dacc = (dn_rot.double() @ Wdn.double()).float()
    return had128(dacc) * dn_svh.float()


def metrics(a, b):
    a = a.double().reshape(-1, a.shape[-1])
    b = b.double().reshape(-1, b.shape[-1])
    nz = (a.norm(dim=-1) > 0) & (b.norm(dim=-1) > 0)
    cos_rows = F.cosine_similarity(a[nz], b[nz], dim=-1) if nz.any() else torch.ones(1)
    return dict(cos=round(float((a * b).sum() / (a.norm() * b.norm() + 1e-300)), 8),
                cos_min=round(float(cos_rows.min()), 8),
                rel_l2=float((a - b).norm() / (b.norm() + 1e-300)),
                max_abs=float((a - b).abs().max()),
                finite=bool(torch.isfinite(a).all()))


def bits_equal(a, b):
    if a.dtype in (torch.bfloat16, torch.float16):
        return torch.equal(a.view(torch.int16), b.view(torch.int16))
    if a.dtype == torch.float32:
        return torch.equal(a.view(torch.int32), b.view(torch.int32))
    return torch.equal(a, b)


# ---------------------------------------------------------------------------
# Packing and kernel launch helpers
# ---------------------------------------------------------------------------

def rank_units(world, rank, layer, expert):
    if UNITS % world == 0:
        per = UNITS // world
        return tuple(range(rank * per, (rank + 1) * per))
    # cuteafd-core tp_units.rs unit_owner(UnitRule::Rotated)
    return tuple(u for u in range(UNITS) if (UNITS * expert + u + layer) % world == rank)


def pack_rank(t, units, dev):
    spans = packed_unit_spans(units)
    out = {}
    for key, src, name in (("up_trellis", "up_trellis", "up"), ("down_trellis", "down_trellis", "down"),
                           ("up_svh", "up_svh", "up_svh"), ("down_suh", "down_suh", "down_suh")):
        raw = memoryview(t[src].numpy()).cast("B")
        buf = b"".join(raw[a:a + n] for a, n in spans[name])
        arr = torch.frombuffer(bytearray(buf), dtype=torch.uint8)
        out[key] = arr.to(dev) if "trellis" in key else arr.view(torch.float16).to(dev)
    out["up_suh"] = t["up_suh"].to(dev)
    out["down_svh"] = t["down_svh"].to(dev)
    cols = torch.cat([torch.arange(u * UNIT, (u + 1) * UNIT) for u in units]).to(dev)
    out["cols"] = cols
    return out


class Programs:
    def __init__(self, cap=CAP):
        self.cap = cap
        t0 = time.time()
        self.rank = {w: compile_ergo_exl3_rank_aot(width=w, max_rows=cap) for w in WIDTHS}
        self.gather = compile_ergo_exl3_route_rows_aot(ingress=True, max_rows=cap)
        self.scatter = compile_ergo_exl3_route_rows_aot(ingress=False, max_rows=cap)
        self.partial = {f: compile_expert_partial_aot(width=HIDDEN, topk=TOPK, format=f, rotated=False)
                        for f in FORMATS}
        log(f"compiled {len(self.rank) + 2 + len(self.partial)} SM121 programs in {time.time() - t0:.1f}s")
        self.cta = torch.cuda.get_device_properties(0).multi_processor_count * 4


def make_scratch(prog, width, rows, dev):
    stride = max(8 * width, ((width + 1023) // 1024) * HIDDEN)
    sc = dict(
        up_rotated=torch.empty((rows, HIDDEN), dtype=torch.float16, device=dev),
        down_rotated=torch.empty((rows, width), dtype=torch.float16, device=dev),
        rotation_table=torch.empty((2,), dtype=torch.int64, device=dev),
        up_scales=torch.empty((HIDDEN // 128,), dtype=torch.float16, device=dev),
        down_scales=torch.empty((width // 128,), dtype=torch.float16, device=dev),
        partial=torch.empty((rows, stride), dtype=torch.float32, device=dev),
        up_accum=torch.empty((rows, width), dtype=torch.float32, device=dev),
        activation=torch.empty((rows, width), dtype=torch.bfloat16, device=dev),
        down_accum=torch.empty((rows, HIDDEN), dtype=torch.float32, device=dev),
    )
    want = prog.scratch_bytes(rows)
    for k, v in sc.items():
        check(v.numel() * v.element_size() == want[k], f"scratch {k} size")
    return sc


class SharedScratch:
    """One scratch set at capacity, sliced per width (in-order stream reuse, as in the worker)."""

    def __init__(self, progs, rows, dev):
        self.dev, self.rows = dev, rows
        big = max(WIDTHS)
        stride = max(max(8 * w, ((w + 1023) // 1024) * HIDDEN) for w in WIDTHS)
        self.up_rotated = torch.empty((rows, HIDDEN), dtype=torch.float16, device=dev)
        self.down_rotated = torch.empty((rows * big,), dtype=torch.float16, device=dev)
        self.rotation_table = torch.empty((2,), dtype=torch.int64, device=dev)
        self.up_scales = torch.empty((HIDDEN // 128,), dtype=torch.float16, device=dev)
        self.down_scales = torch.empty((big // 128,), dtype=torch.float16, device=dev)
        self.partial = torch.empty((rows * stride,), dtype=torch.float32, device=dev)
        self.up_accum = torch.empty((rows * big,), dtype=torch.float32, device=dev)
        self.activation = torch.empty((rows * big,), dtype=torch.bfloat16, device=dev)
        self.down_accum = torch.empty((rows, HIDDEN), dtype=torch.float32, device=dev)

    def args(self):
        return (self.up_rotated, self.down_rotated, self.rotation_table, self.up_scales,
                self.down_scales, self.partial, self.up_accum, self.activation, self.down_accum)


def launch_rank(prog, x, P, sc, out, rows, cta):
    if isinstance(sc, dict):
        s = (sc["up_rotated"], sc["down_rotated"], sc["rotation_table"], sc["up_scales"],
             sc["down_scales"], sc["partial"], sc["up_accum"], sc["activation"], sc["down_accum"])
    else:
        s = sc.args()
    prog.launch(x, P["up_trellis"], P["up_suh"], P["up_svh"], P["down_trellis"], P["down_suh"],
                P["down_svh"], *s, out, scalars=(rows, cta))


def poison(sc):
    for t in sc.values():
        if t.is_floating_point():
            t.fill_(float("nan"))
        else:
            t.fill_(-1)


# ---------------------------------------------------------------------------
# Oracle mode
# ---------------------------------------------------------------------------

def per_rank_stage_oracle(progs, x, W, t, P, units, width, rows, dev, res, tag):
    prog = progs.rank[width]
    sc = make_scratch(prog, width, 64, dev)
    out = torch.full((64, HIDDEN), float("nan"), dtype=torch.float32, device=dev)
    poison(sc)
    launch_rank(prog, x[:64], P, sc, out, rows, progs.cta)
    torch.cuda.synchronize()
    cols = P["cols"]
    Wup, Wdn = W["up"][:, cols], W["down"][cols, :]
    up_svh, dn_suh = t["up_svh"].to(dev)[cols], t["down_suh"].to(dev)[cols]
    check(torch.equal(P["up_svh"], up_svh) and torch.equal(P["down_suh"], dn_suh), f"{tag} packed scales")
    xr = x[:rows]
    r = {}
    check(int(sc["rotation_table"][0]) == sc["up_rotated"].data_ptr()
          and int(sc["rotation_table"][1]) == sc["down_rotated"].data_ptr(), f"{tag} rotation table")
    exp_up_rot = had128(xr.float() * P["up_suh"].float()).half()
    check(bits_equal(sc["up_rotated"][:rows], exp_up_rot), f"{tag} up_rotated not bitwise")
    check(torch.equal(sc["up_scales"], torch.ones_like(sc["up_scales"])), f"{tag} up_scales")
    up_acc = sc["up_accum"][:rows]
    r["up_accum"] = metrics(up_acc, exp_up_rot.double() @ Wup.double())
    check(r["up_accum"]["rel_l2"] < 5e-4, f"{tag} up_accum rel_l2 {r['up_accum']}")
    lin = (had128(up_acc) * up_svh.float()).bfloat16().float()
    exp_act = (lin.clamp_min(0.0) ** 2).bfloat16()
    check(bits_equal(sc["activation"][:rows], exp_act), f"{tag} activation not bitwise")
    exp_dn_rot = had128(exp_act.float() * dn_suh.float()).half()
    check(bits_equal(sc["down_rotated"][:rows], exp_dn_rot), f"{tag} down_rotated not bitwise")
    dn_acc = sc["down_accum"][:rows]
    r["down_accum"] = metrics(dn_acc, exp_dn_rot.double() @ Wdn.double())
    check(r["down_accum"]["rel_l2"] < 5e-4, f"{tag} down_accum rel_l2 {r['down_accum']}")
    check(bits_equal(out[:rows], had128(dn_acc) * P["down_svh"].float()), f"{tag} down_out not bitwise")
    e2e = chain_f64(xr, Wup, Wdn, P["up_suh"], up_svh, dn_suh, P["down_svh"])
    r["e2e_chain"] = metrics(out[:rows], e2e)
    check(r["e2e_chain"]["cos"] > 0.99999 and r["e2e_chain"]["cos_min"] > 0.9999
          and r["e2e_chain"]["rel_l2"] < 5e-3, f"{tag} e2e {r['e2e_chain']}")
    for name in ("up_rotated", "up_accum", "activation", "down_rotated", "down_accum"):
        check(torch.isnan(sc[name][rows:].float()).all(), f"{tag} {name} tail touched")
    check(torch.isnan(out[rows:]).all(), f"{tag} output tail touched")
    res[tag] = r
    return out[:rows].clone()


def invariance(progs, x, P, width, ref_out, dev, tag):
    prog = progs.rank[width]
    sc = make_scratch(prog, width, 64, dev)
    out = torch.empty((64, HIDDEN), dtype=torch.float32, device=dev)
    n = 0
    for rows in (0, 1, 2, 7, 16, 17, 33, 64):
        for cta in (1, 17, progs.cta):
            poison(sc)
            out.fill_(float("nan"))
            xi = x[:64].clone()
            xi[rows:] = float("nan")
            launch_rank(prog, xi, P, sc, out, rows, cta)
            torch.cuda.synchronize()
            if rows:
                check(bits_equal(out[:rows], ref_out[:rows]), f"{tag} rows={rows} cta={cta} not bitwise invariant")
            check(torch.isnan(out[rows:]).all(), f"{tag} rows={rows} tail touched")
            n += 1
    return n


def large_rows(progs, x, W, t, P, width, ref64, dev, res, tag):
    prog = progs.rank[width]
    sc = make_scratch(prog, width, CAP, dev)
    out = torch.empty((CAP, HIDDEN), dtype=torch.float32, device=dev)
    cols = P["cols"]
    Wup, Wdn = W["up"][:, cols], W["down"][cols, :]
    up_svh, dn_suh = t["up_svh"].to(dev)[cols], t["down_suh"].to(dev)[cols]
    for m in LARGE_ROWS:
        out.fill_(float("nan"))
        launch_rank(prog, x, P, sc, out, m, progs.cta)
        torch.cuda.synchronize()
        check(bits_equal(out[:64], ref64), f"{tag} M={m} rows[:64] differ from M=64 run")
        sample = torch.unique(torch.cat([torch.arange(0, m, 97, device=dev), torch.tensor([m - 1], device=dev)]))
        e2e = chain_f64(x[sample], Wup, Wdn, P["up_suh"], up_svh, dn_suh, P["down_svh"])
        mm = metrics(out[sample], e2e)
        check(mm["cos"] > 0.99999 and mm["cos_min"] > 0.9999 and mm["finite"], f"{tag} M={m} sampled e2e {mm}")
        if m < CAP:
            check(torch.isnan(out[m:]).all(), f"{tag} M={m} tail touched")
        res[f"{tag}_M{m}"] = dict(sampled_rows=int(sample.numel()), **mm)


def run_oracle(ck, out_dir):
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    progs = Programs()
    res = dict(meta=dict(snapshot=str(ck.snap), gpu=query_gpu_telemetry(), torch=torch.__version__,
                         cta_limit=progs.cta, sm_count=progs.cta // 4), stage={}, tp_sum={}, source={},
               invariance={}, large={}, pipeline={}, graph={})
    rng = np.random.default_rng(237)
    x_by_layer = {}
    bf16_ok = Path(BF16_SNAP).is_dir()
    for layer, e in ORACLE_EXPERTS:
        if layer not in x_by_layer:
            x_by_layer[layer] = real_inputs(ck, layer)[0].to(dev)
        x = x_by_layer[layer]
        t = ck.expert(layer, e)
        W = dense_weights(t, dev, anchor_rng=rng)
        s = {k: t[k].to(dev) for k in ("up_suh", "up_svh", "down_suh", "down_svh")}
        ideal = ideal_f64(x[:64], W, s)
        tp1_out = None
        for world in WORLDS:
            total = torch.zeros((64, HIDDEN), dtype=torch.float64, device=dev)
            covered = []
            for rank in range(world):
                units = rank_units(world, rank, layer, e)
                covered += units
                width = len(units) * UNIT
                P = pack_rank(t, units, dev)
                # Packed unit 0 decodes (independent NumPy Reference) to the direct dense slice.
                if rank == 0:
                    g = progs.rank[width]
                    unit_bytes = HIDDEN * UNIT * BITS // 8
                    for proj, key in (("up", "up_trellis"), ("down", "down_trellis")):
                        u0 = Reference("mul1").decode_unit(P[key][:unit_bytes].cpu().numpy().tobytes(), BITS, proj, HIDDEN)
                        direct = (W["up"][:, units[0] * UNIT:(units[0] + 1) * UNIT] if proj == "up"
                                  else W["down"][units[0] * UNIT:(units[0] + 1) * UNIT, :])
                        check(np.array_equal(u0.view(np.int32), direct.cpu().numpy().view(np.int32)),
                              f"L{layer}e{e} world{world} packed {proj} unit != checkpoint tiles")
                tag = f"L{layer}e{e}_tp{world}r{rank}_w{width}"
                o = per_rank_stage_oracle(progs, x, W, t, P, units, width, 64, dev, res["stage"], tag)
                total += o.double()
                if layer == 4 and e == 248 and width not in res["invariance"]:
                    res["invariance"][width] = invariance(progs, x, P, width, o, dev, tag)
                    large_rows(progs, x, W, t, P, width, o, dev, res["large"], tag)
                if world == 1:
                    tp1_out = o
                del P
            check(sorted(covered) == list(range(UNITS)), f"world {world} units not a partition")
            m_ideal = metrics(total, ideal)
            m_tp1 = metrics(total, tp1_out)
            check(m_ideal["cos_min"] > 0.999 and m_ideal["rel_l2"] < 1e-2,
                  f"L{layer}e{e} TP{world} sum vs F64 ideal {m_ideal}")
            res["tp_sum"][f"L{layer}e{e}_tp{world}"] = dict(vs_f64_ideal=m_ideal, vs_tp1=m_tp1)
            log(f"L{layer} e{e} TP{world}: vs ideal cos_min={m_ideal['cos_min']} rel={m_ideal['rel_l2']:.3e}"
                f" vs TP1 rel={m_tp1['rel_l2']:.3e}")
        if bf16_ok:
            # Informational only (never a quant gate): EXL3 F64 ideal vs BF16 source expert.
            from safetensors import safe_open
            idx = json.loads((Path(BF16_SNAP) / "model.safetensors.index.json").read_text())["weight_map"]
            src = {}
            for proj in ("up_proj", "down_proj"):
                name = f"layers.{layer}.feed_forward.{proj}"
                with safe_open(Path(BF16_SNAP) / idx[name], framework="pt", device="cpu") as f:
                    src[proj] = f.get_slice(name)[e].to(dev)
            ref = ((x[:64].double() @ src["up_proj"].double()).clamp_min(0) ** 2) @ src["down_proj"].double()
            res["source"][f"L{layer}e{e}"] = metrics(ideal, ref)
        del W
        torch.cuda.empty_cache()
    res["checkpoint_tensor_sha256"] = dict(ck.hashes)
    run_pipeline(ck, progs, res, dev)
    (out_dir / "oracle.json").write_text(json.dumps(res, indent=1, default=str))
    if res.get("partial_mismatch"):
        raise QualFail(f"{len(res['partial_mismatch'])} expert_partial wire mismatches (see oracle.json)")
    log("ORACLE PASS")
    return res


def load_layer_experts(ck, layer, experts, dev):
    return {e: ck.expert(layer, e) for e in experts}


def pipeline_rank(progs, x, ids, experts_t, world, rank, layer, packs, sc, T, dev):
    """Spark worker host-grouped sequence: gather -> rank -> scatter per expert."""
    fc2 = torch.full((T, TOPK, HIDDEN), -17.5, dtype=torch.float32, device=dev)
    gathered = torch.empty((T * TOPK, HIDDEN), dtype=torch.bfloat16, device=dev)
    restored = torch.empty((T * TOPK, HIDDEN), dtype=torch.float32, device=dev)
    flat = ids.reshape(-1).cpu()
    slots_all = {}
    for e in torch.unique(flat).tolist():
        slots_all[e] = torch.nonzero(flat == e).reshape(-1).to(torch.int32).to(dev)
    calls = []
    for e, slots in sorted(slots_all.items()):
        key = (world, rank, e)
        if key not in packs:
            packs[key] = pack_rank(experts_t[e], rank_units(world, rank, layer, e), dev)
        P = packs[key]
        calls.append((e, slots, P, P["up_trellis"].numel() * 2 // HIDDEN))
    return fc2, gathered, restored, calls


def run_calls(progs, x, fc2, gathered, restored, calls, sc, T):
    for e, slots, P, width in calls:
        n = slots.numel()
        progs.gather.launch(x, slots, gathered, scalars=(n, T, progs.cta))
        launch_rank(progs.rank[width], gathered, P, sc, restored, n, progs.cta)
        progs.scatter.launch(restored, slots, fc2, scalars=(n, T, progs.cta))


def run_partial(progs, fmt, fc2, ids, T, dev, svh_dummy, emap):
    stride = partial_row_bytes(HIDDEN, fmt)
    out = (torch.empty((T, TOPK, HIDDEN), dtype=torch.bfloat16, device=dev) if fmt == "bf16"
           else torch.empty((T, TOPK, stride), dtype=torch.uint8, device=dev))
    row_map = torch.arange(T, dtype=torch.int32, device=dev)
    progs.partial[fmt].launch(fc2, svh_dummy, ids, emap, row_map, out, scalars=(T, T, EXPERTS, EXPERTS))
    return out


def encode_wire_exact(x, fmt):
    """encode_wire_torch with an IEEE div.rn NVFP4 scale quotient.

    PyTorch CUDA lowers ``tensor / python_scalar`` to a reciprocal multiply,
    which can land on an E4M3 tie (e.g. amax=0x40e3ffff: amax*(1/6) rounds to
    1.1875, div.rn gives 1.1874999 -> 1.125). Kernels use div_rn_f32.
    """
    if fmt != "nvfp4":
        return encode_wire_torch(x, fmt)
    xf = x.float().contiguous()
    width = xf.shape[-1]
    groups = xf.reshape(-1, width // 16, 16)
    amax = groups.abs().amax(dim=-1)
    q = amax / torch.full_like(amax, 6.0)
    codes = q.clamp(max=448.0).to(torch.float8_e4m3fn).view(torch.uint8)
    codes = torch.where(amax == 0, torch.zeros_like(codes), codes.clamp_min(1))
    scale = codes.view(torch.float8_e4m3fn).float()
    normed = groups / torch.where(scale == 0, torch.ones_like(scale), scale).unsqueeze(-1)
    mag = normed.abs()
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=xf.device)
    dist = (mag.clamp_max(6.0).unsqueeze(-1) - lut).abs()
    best = torch.zeros_like(mag, dtype=torch.int64)
    min_d = dist[..., 0]
    for i in range(1, 8):
        pick = (dist[..., i] < min_d) | ((dist[..., i] == min_d) & (i % 2 == 0) & (best % 2 == 1))
        best = torch.where(pick, i, best)
        min_d = torch.minimum(min_d, dist[..., i])
    nib = best.to(torch.uint8) | (torch.signbit(normed).to(torch.uint8) << 3)
    nib = torch.where((amax == 0).unsqueeze(-1), torch.zeros_like(nib), nib).reshape(-1, width)
    packed = nib[:, ::2] | (nib[:, 1::2] << 4)
    return torch.cat((packed, codes.reshape(-1, width // 16)), dim=-1).reshape(*xf.shape[:-1], width // 2 + width // 16)


def wire_mismatch(fc2, wire, exp, fmt):
    """Describe kernel-vs-independent wire differences per quantization group."""
    w8, e8 = wire.reshape(-1, wire.shape[-1]).view(torch.uint8), exp.reshape(-1, exp.shape[-1]).view(torch.uint8)
    src = fc2.reshape(-1, HIDDEN)
    bad = torch.nonzero(w8 != e8)
    groups = []
    if fmt == "bf16":
        for r, c in bad[:16].tolist():
            v = src[r, c // 2]
            groups.append(dict(route=r, col=c // 2, src_hex=hex(v.view(torch.int32).item()), src=float(v)))
        return dict(bytes=int(bad.shape[0]), groups=groups)
    g = 16 if fmt == "nvfp4" else 32
    pay = HIDDEN // 2 if fmt == "nvfp4" else HIDDEN
    seen = set()
    for r, c in bad.tolist():
        grp = (c * 2 // g) if (fmt == "nvfp4" and c < pay) else (c // g if c < pay else c - pay)
        if (r, grp) in seen:
            continue
        seen.add((r, grp))
        vals = src[r, grp * g:(grp + 1) * g]
        if fmt == "nvfp4":
            kb = w8[r, grp * 8:(grp + 1) * 8].tolist() + [w8[r, pay + grp].item()]
            eb = e8[r, grp * 8:(grp + 1) * 8].tolist() + [e8[r, pay + grp].item()]
        else:
            kb = w8[r, grp * 32:(grp + 1) * 32].tolist() + [w8[r, pay + grp].item()]
            eb = e8[r, grp * 32:(grp + 1) * 32].tolist() + [e8[r, pay + grp].item()]
        groups.append(dict(route=r, group=grp, amax=float(vals.abs().max()),
                           src_hex=[hex(v) for v in vals.view(torch.int32).tolist()],
                           kernel=kb, expected=eb))
        if len(groups) >= 16:
            break
    return dict(bytes=int(bad.shape[0]), groups=groups)


def run_pipeline(ck, progs, res, dev):
    layer = PIPE_LAYER
    x, d = real_inputs(ck, layer)
    x = x.to(dev)
    ids_full, w_full = route(x.float().cpu(), d)
    tmax = max(PIPE_TOKENS)
    needed = sorted(set(ids_full[:tmax].reshape(-1).tolist()))
    log(f"pipeline layer {layer}: loading {len(needed)} experts")
    experts_t = load_layer_experts(ck, layer, needed, dev)
    sc = SharedScratch(progs, tmax * TOPK, dev)
    svh_dummy = torch.zeros((EXPERTS, HIDDEN), dtype=torch.float16, device=dev)
    emap = torch.arange(EXPERTS, dtype=torch.int32, device=dev)
    out_norm = d["out_norm"].to(dev)
    first_token = {}
    for world in (6, 4):
        packs = {}
        for T in (PIPE_TOKENS if world == 6 else (64,)):
            ids = ids_full[:T].to(dev)
            sums = {f: torch.zeros((T, TOPK, HIDDEN), dtype=torch.float64, device=dev) for f in ("f32",) + FORMATS}
            for rank in range(world):
                fc2, gathered, restored, calls = pipeline_rank(progs, x[:T], ids, experts_t, world, rank, layer,
                                                               packs, sc, T, dev)
                run_calls(progs, x[:T], fc2, gathered, restored, calls, sc, T)
                torch.cuda.synchronize()
                check(not (fc2 == -17.5).all(dim=-1).any(), f"TP{world} T={T} r{rank} slot not written")
                fc2b = fc2.clone()
                run_calls(progs, x[:T], fc2, gathered, restored, calls, sc, T)
                torch.cuda.synchronize()
                check(bits_equal(fc2, fc2b), f"TP{world} T={T} r{rank} rerun not deterministic")
                sums["f32"] += fc2.double()
                for fmt in FORMATS:
                    wire = run_partial(progs, fmt, fc2, ids, T, dev, svh_dummy, emap)
                    torch.cuda.synchronize()
                    exp = encode_wire_exact(fc2, fmt)
                    ok = bits_equal(wire, exp) if fmt == "bf16" else torch.equal(wire, exp)
                    if fmt == "nvfp4":
                        legacy = torch.equal(wire, encode_wire_torch(fc2, fmt))
                        res.setdefault("nvfp4_scalar_div_encoder_diverged", 0)
                        res["nvfp4_scalar_div_encoder_diverged"] += int(not legacy)
                    if not ok:
                        mism = wire_mismatch(fc2, wire, exp, fmt)
                        res.setdefault("partial_mismatch", []).append(dict(world=world, T=T, rank=rank, fmt=fmt, **mism))
                        log(f"MISMATCH TP{world} T={T} r{rank} partial {fmt}: {mism['bytes']} bytes, groups {mism['groups'][:4]}")
                    sums[fmt] += decode_wire_torch(wire, fmt, HIDDEN).double()
                if world == 6:
                    first_token.setdefault(rank, []).append(fc2[0].clone())
            # F64 ideal per routed pair, expert-major.
            ideal = torch.zeros((T, TOPK, HIDDEN), dtype=torch.float64, device=dev)
            idc = ids.cpu()
            for e in sorted(set(idc.reshape(-1).tolist())):
                t = experts_t[e]
                W = dense_weights(t, dev)
                s = {k: t[k].to(dev) for k in ("up_suh", "up_svh", "down_suh", "down_svh")}
                rr, kk = torch.nonzero(idc == e, as_tuple=True)
                ideal[rr.to(dev), kk.to(dev)] = ideal_f64(x[rr.to(dev)], W, s)
                del W
            entry = {}
            for k, v in sums.items():
                entry[k] = metrics(v, ideal)
            check(entry["f32"]["cos_min"] > 0.999, f"TP{world} T={T} per-route sum vs ideal {entry['f32']}")
            # Coordinator-side math in torch (ergo_tp_combine is SM120 coordinator): per-expert RMS + weights.
            idd, ww = ids.long(), w_full[:T].to(dev).double()
            def combine(p):
                n = p * torch.rsqrt(p.pow(2).mean(-1, keepdim=True) + EPS) * out_norm[idd].double()
                return (n * ww.unsqueeze(-1)).sum(1)
            ref_layer = combine(ideal)
            for k, v in sums.items():
                entry[f"layer_{k}"] = metrics(combine(v), ref_layer)
            res["pipeline"][f"tp{world}_T{T}"] = entry
            log(f"pipeline TP{world} T={T}: f32 cos_min={entry['f32']['cos_min']} "
                f"layer_bf16 cos={entry['layer_bf16']['cos']} layer_nvfp4 cos={entry['layer_nvfp4']['cos']}")
        if world == 6:
            # Decode invariance across T: token 0's per-route partials must be bitwise identical.
            for rank, outs in first_token.items():
                for o in outs[1:]:
                    check(bits_equal(o, outs[0]), f"TP6 r{rank} token0 partial changes with T (spec!=decode)")
            res["pipeline"]["tp6_token0_bitwise_across_T"] = list(PIPE_TOKENS)
            run_graph(progs, x, ids_full, experts_t, packs, sc, layer, dev, res, svh_dummy, emap)
        del packs


def run_graph(progs, x, ids_full, experts_t, packs, sc, layer, dev, res, svh_dummy, emap):
    from b12x._lib.runtime_control import kernel_resolution_guard
    T = 17
    ids = ids_full[:T].to(dev)
    xin = x[:T].clone()
    stream = torch.cuda.Stream()
    fc2, gathered, restored, calls = pipeline_rank(progs, xin, ids, experts_t, 6, 0, layer, packs, sc, T, dev)
    row_map = torch.arange(T, dtype=torch.int32, device=dev)
    wire = torch.empty((T, TOPK, partial_row_bytes(HIDDEN, "nvfp4")), dtype=torch.uint8, device=dev)

    def body():
        run_calls(progs, xin, fc2, gathered, restored, calls, sc, T)
        progs.partial["nvfp4"].launch(fc2, svh_dummy, ids, emap, row_map, wire,
                                      scalars=(T, T, EXPERTS, EXPERTS))
    with torch.cuda.stream(stream):
        body()
    stream.synchronize()
    steps = 0
    with kernel_resolution_guard("ergo237_exl3_graph"):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            body()
        stream.synchronize()
        for step in range(4):
            xin.copy_(x[T * (step + 1):T * (step + 2)])
            fc2.fill_(-17.5)
            torch.cuda.synchronize()
            before = torch.cuda.memory_stats().get("allocation.all.allocated", 0)
            with torch.cuda.stream(stream):
                g.replay()
            stream.synchronize()
            check(torch.cuda.memory_stats().get("allocation.all.allocated", 0) == before, "graph replay allocated")
            gf, gw = fc2.clone(), wire.clone()
            fc2.fill_(-17.5)
            with torch.cuda.stream(stream):
                body()
            stream.synchronize()
            check(bits_equal(gf, fc2) and torch.equal(gw, wire), f"graph != eager step {step}")
            steps += 1
    res["graph"] = dict(T=T, experts=len(calls), replays=steps, bitwise_graph_eq_eager=True, replay_allocs=0)
    log(f"graph: {len(calls)} experts x 3 launches + partial, {steps} replays bitwise == eager, 0 allocs")


# ---------------------------------------------------------------------------
# Sanitizer and probe modes
# ---------------------------------------------------------------------------

def run_sanitizer(ck, tool):
    dev = torch.device("cuda")
    progs = Programs()
    layer = PIPE_LAYER
    x, d = real_inputs(ck, layer, 2752 if tool == "memcheck" else 64)
    x = x.to(dev)
    t = ck.expert(layer, 248)
    n_launch = 0
    for w in WIDTHS:
        P = pack_rank(t, tuple(range(w // UNIT)), dev)
        sc = make_scratch(progs.rank[w], w, 64, dev)
        out = torch.empty((64, HIDDEN), dtype=torch.float32, device=dev)
        for rows in (0, 1, 17, 64):
            for cta in (1, progs.cta):
                launch_rank(progs.rank[w], x[:64], P, sc, out, rows, cta)
                n_launch += 1
        if tool == "memcheck" and w in (640, 768):
            scl = make_scratch(progs.rank[w], w, 2752, dev)
            outl = torch.empty((2752, HIDDEN), dtype=torch.float32, device=dev)
            launch_rank(progs.rank[w], x, P, scl, outl, 2752, progs.cta)
            n_launch += 1
            del scl, outl
        del P, sc, out
    # gather/scatter with invalid and boundary slots
    T = 32
    src_b = x[:T].contiguous()
    src_f = torch.randn((T, HIDDEN), device=dev)
    slots = torch.tensor([0, -1, 15, 31, T * TOPK, 42, 7, 19, 63, 128, 255, 11, 23, 35, 47, 59, 71],
                         dtype=torch.int32, device=dev)
    og = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    os_ = torch.empty((T, TOPK, HIDDEN), dtype=torch.float32, device=dev)
    for rows in (0, 1, 7, 17):
        for cta in (1, progs.cta):
            progs.gather.launch(src_b, slots, og, scalars=(rows, T, cta))
            progs.scatter.launch(src_f, slots, os_, scalars=(rows, T, cta))
            n_launch += 2
    # routed TP6 ranks 0 and 1, T=17, real routing, all partial formats
    T = 17
    ids, _ = route(x[:T].float().cpu(), d)
    experts_t = load_layer_experts(ck, layer, sorted(set(ids.reshape(-1).tolist())), dev)
    sc = SharedScratch(progs, T * TOPK, dev)
    svh_dummy = torch.zeros((EXPERTS, HIDDEN), dtype=torch.float16, device=dev)
    emap = torch.arange(EXPERTS, dtype=torch.int32, device=dev)
    packs = {}
    idd = ids.to(dev)
    for rank in (0, 1):
        fc2, gathered, restored, calls = pipeline_rank(progs, x[:T], idd, experts_t, 6, rank, layer, packs, sc, T, dev)
        run_calls(progs, x[:T], fc2, gathered, restored, calls, sc, T)
        n_launch += 3 * len(calls)
        for fmt in FORMATS:
            run_partial(progs, fmt, fc2, idd, T, dev, svh_dummy, emap)
            n_launch += 1
    torch.cuda.synchronize()
    log(f"SANITIZER WORKLOAD DONE tool={tool} launches={n_launch}")


def run_probe():
    """expert_partial(rotated=False) with a 0xFFFFFFFF row_map entry.

    fc2 sits 1 MiB into one allocation whose leading pad holds 3.0. A region
    whose row_map entry is 0xFFFFFFFF must be written as zeros; a sign-extended
    Int64(-1) passing ``row < rows`` reads the pad (3.0) instead.
    """
    dev = torch.device("cuda")
    res = {}
    for fmt in FORMATS:
        prog = compile_expert_partial_aot(width=HIDDEN, topk=TOPK, format=fmt, rotated=False)
        T = 4
        # PROBE_NO_PAD=1 (with caching off) puts fc2 at its own cudaMalloc start:
        # a positive control that memcheck instruments these CuTe kernels.
        pad = 0 if os.environ.get("PROBE_NO_PAD") else (1 << 20) // 4
        pool = torch.full((pad + T * TOPK * HIDDEN,), 3.0, dtype=torch.float32, device=dev)
        fc2 = pool[pad:].view(T, TOPK, HIDDEN)
        fc2.fill_(1.0)
        svh = torch.zeros((EXPERTS, HIDDEN), dtype=torch.float16, device=dev)
        ids = torch.zeros((T, TOPK), dtype=torch.int32, device=dev)
        emap = torch.arange(EXPERTS, dtype=torch.int32, device=dev)
        row_map = torch.tensor([0, -1, 2, 3], dtype=torch.int32, device=dev)
        stride = partial_row_bytes(HIDDEN, fmt)
        out = (torch.full((T, TOPK, HIDDEN), 7.0, dtype=torch.bfloat16, device=dev) if fmt == "bf16"
               else torch.full((T, TOPK, stride), 0x55, dtype=torch.uint8, device=dev))
        prog.launch(fc2, svh, ids, emap, row_map, out, scalars=(T, T, EXPERTS, EXPERTS))
        torch.cuda.synchronize()
        dec = decode_wire_torch(out, fmt, HIDDEN)
        masked = dec[1]
        valid = dec[0]
        res[fmt] = dict(masked_region_max=float(masked.abs().max()), masked_region_mean=float(masked.mean()),
                        valid_region_mean=float(valid.mean()))
        log(f"probe {fmt}: region with row_map=0xFFFFFFFF -> max|v|={res[fmt]['masked_region_max']} "
            f"mean={res[fmt]['masked_region_mean']} (0 = guarded, 3.0 = OOB read of pad); "
            f"valid region mean={res[fmt]['valid_region_mean']}")
    return res


# ---------------------------------------------------------------------------
# Bench mode
# ---------------------------------------------------------------------------

def timed(fn, target_s=0.6, max_iters=200):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    fn()
    b.record()
    torch.cuda.synchronize()
    est = max(a.elapsed_time(b) / 1000.0, 1e-6)
    iters = int(max(5, min(max_iters, target_s / est)))
    st = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    en = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        st[i].record()
        fn()
        en[i].record()
    torch.cuda.synchronize()
    us = sorted(s.elapsed_time(e) * 1000.0 for s, e in zip(st, en))
    return dict(median_us=us[len(us) // 2], p10_us=us[len(us) // 10], p90_us=us[(9 * len(us)) // 10], iters=iters)


def run_bench(ck, out_dir):
    dev = torch.device("cuda")
    progs = Programs()
    layer = PIPE_LAYER
    x, d = real_inputs(ck, layer)
    x = x.to(dev)
    res = dict(meta=dict(gpu_start=query_gpu_telemetry(), cta_limit=progs.cta), rank_curves={}, layer_curves={})
    # Per-expert row curves: rotate through 16 distinct real experts so weights stream from DRAM.
    rot = list(range(0, 256, 16))
    experts_t = load_layer_experts(ck, layer, rot, dev)
    sc = SharedScratch(progs, CAP, dev)
    out = torch.empty((CAP, HIDDEN), dtype=torch.float32, device=dev)
    for w in WIDTHS:
        packs = [pack_rank(experts_t[e], tuple(range(w // UNIT)), dev) for e in rot]
        curve = []
        for m in BENCH_ROWS:
            k = len(packs) if m <= 512 else 4
            def fn():
                for P in packs[:k]:
                    launch_rank(progs.rank[w], x, P, sc, out, m, progs.cta)
            r = timed(fn)
            per = r["median_us"] / k
            flops = 2.0 * m * HIDDEN * w * 2
            wbytes = 2 * HIDDEN * w * BITS / 8
            tel = query_gpu_telemetry()
            curve.append(dict(rows=m, us=round(per, 2), us_per_row=round(per / m, 3),
                              tflops=round(flops / per / 1e6, 3), weight_gbps=round(wbytes / per / 1e3, 1),
                              p10=round(r["p10_us"] / k, 2), p90=round(r["p90_us"] / k, 2),
                              sm_mhz=tel.get("clocks.current.sm"), temp=tel.get("temperature.gpu"),
                              throttle=tel.get("clocks_event_reasons.active")))
            log(f"rank w={w} M={m}: {per:.1f} us ({per / m:.3f} us/row, {flops / per / 1e6:.2f} TF/s) "
                f"thr={tel.get('clocks_event_reasons.active')}")
        res["rank_curves"][w] = curve
        del packs
    del experts_t
    torch.cuda.empty_cache()
    # Host-grouped TP6 rank-0 layer curves: real routing, all experts, graph-captured.
    ids_full, _ = route(x.float().cpu(), d)
    experts_t = load_layer_experts(ck, layer, range(EXPERTS), dev)
    packs = {}
    svh_dummy = torch.zeros((EXPERTS, HIDDEN), dtype=torch.float16, device=dev)
    emap = torch.arange(EXPERTS, dtype=torch.int32, device=dev)
    for T in LAYER_TOKENS:
        ids = ids_full[:T].to(dev)
        lsc = sc
        fc2, gathered, restored, calls = pipeline_rank(progs, x[:T], ids, experts_t, 6, 0, layer, packs, lsc, T, dev)
        if max(c[1].numel() for c in calls) > CAP:
            raise QualFail("expert group exceeds capacity")
        stream = torch.cuda.Stream()
        row_map = torch.arange(T, dtype=torch.int32, device=dev)
        wire = torch.empty((T, TOPK, partial_row_bytes(HIDDEN, "fp8")), dtype=torch.uint8, device=dev)

        def body():
            run_calls(progs, x[:T], fc2, gathered, restored, calls, lsc, T)
            progs.partial["fp8"].launch(fc2, svh_dummy, ids, emap, row_map, wire,
                                        scalars=(T, T, EXPERTS, EXPERTS))
        with torch.cuda.stream(stream):
            body()
        stream.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            body()
        stream.synchronize()
        with torch.cuda.stream(stream):
            r = timed(g.replay)
        tel = query_gpu_telemetry()
        pairs = T * TOPK
        flops = sum(2.0 * c[1].numel() * HIDDEN * c[3] * 2 for c in calls)
        res["layer_curves"][T] = dict(experts=len(calls), pairs=pairs, us=round(r["median_us"], 1),
                                      us_per_token=round(r["median_us"] / T, 2),
                                      us_per_pair=round(r["median_us"] / pairs, 3),
                                      tflops=round(flops / r["median_us"] / 1e6, 3),
                                      p10=round(r["p10_us"], 1), p90=round(r["p90_us"], 1),
                                      sm_mhz=tel.get("clocks.current.sm"), temp=tel.get("temperature.gpu"),
                                      throttle=tel.get("clocks_event_reasons.active"))
        log(f"layer TP6 r0 T={T}: {len(calls)} experts {r['median_us']:.1f} us "
            f"({r['median_us'] / T:.2f} us/token) thr={tel.get('clocks_event_reasons.active')}")
        del g, fc2, gathered, restored, calls
        torch.cuda.empty_cache()
    res["meta"]["gpu_end"] = query_gpu_telemetry()
    (out_dir / "bench.json").write_text(json.dumps(res, indent=1, default=str))
    log("BENCH DONE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("oracle", "sanitizer", "probe", "bench"))
    ap.add_argument("--snap", default=os.environ.get("ERGO_EXL3_CHECKPOINT", SNAP))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sanitizer-tag", default="memcheck")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    check(torch.cuda.get_device_capability() == (12, 1), "requires SM121")
    if a.mode == "probe":
        (out / "probe.json").write_text(json.dumps(run_probe(), indent=1))
        return
    ck = Ckpt(a.snap)
    if a.mode == "oracle":
        run_oracle(ck, out)
    elif a.mode == "sanitizer":
        run_sanitizer(ck, a.sanitizer_tag)
    else:
        run_bench(ck, out)


if __name__ == "__main__":
    main()
