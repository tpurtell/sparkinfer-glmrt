"""Real-SM120 GPU qualification suite for LFM3-1.7B-NVFP4 native operators.

Covers:
1. Sealed Layer-0 ModelOpt W4A4 FFN control parity (TP1 & TP2).
2. Real-weight W4A4 FFN vs independent FP64 ModelOpt Torch oracle across
   M = 1, 2, 4, 8, 16, 32, 64, 128, 256, 1024, 2048, 4096 (TP1 & TP2).
3. Real-weight width-7 ShortConv (TP1 & TP2), tied Embedding, denom-128 RoPE.
4. Real-weight fused norms (lfm3_rms_norm, lfm3_post_norm_residual,
   lfm3_post_norm_residual_pre_norm), aliasing, M=0, and FP64 oracle parity.
5. Real-weight fused vs unfused Full GQA (all 5 KV formats: bf16, fp8, i8,
   i8:i4, i4; TP1 & TP2; multi-split; negative pos/slot; M=0) + FP64 oracle.
6. Real-weight fused vs unfused SWA (all 3 KV formats: bf16, fp8, i8; TP1 & TP2;
   ring wraparound; runtime ring_rows; rows > ring_rows; M=0) + FP64 oracle.
7. Big-PID 64-bit addressing tests past 2^31 / stride on real >2.2 GiB GPU pools
   for Full GQA (all 5 formats), SWA (all 3 formats), and ShortConv.
8. CUDA Graph capture/replay under frozen kernel resolution with zero replay
   allocations and bitwise decode/verify (spec == decode) invariance across
   M = 1, 4, 16, 64.
"""

from __future__ import annotations

import gc
import json
import os
from functools import lru_cache
from pathlib import Path

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.attention._shared.gqa_int_cache import GQA_INT_FORMATS, integer_record_layout
from b12x.attention._shared.kv_int_quant import pack_gqa_record_torch, unpack_gqa_record_torch
from b12x.integration.cuteafd import lfm3, media, pointwise, rope
from b12x.integration.cuteafd.fp8_moe import (
    GEOMETRIES,
    compile_fp8_moe_aot,
    fp8_moe_scratch_bytes,
)

from ..conftest import require_b12x

CHECKPOINT_DIR = Path(
    os.environ.get(
        "LFM3_CHECKPOINT_DIR",
        "/mnt/sparknest/hf-home/hub/models--LiquidAI--LFM3-1.7B-NVFP4/"
        "snapshots/cfe4b5eabe33e828256f760f72c0af600ceff0ad",
    )
)
CONTROL_DIR = Path(
    os.environ.get(
        "LFM3_CONTROL_DIR",
        str(
            Path.home()
            / ".cache/cuteafd/fidelity/private/lfm3/controls/"
            "43617342f55ae0557654e080100519476d08e31d77233c223c5d55abe64e99ab"
        ),
    )
)

E2M1_TABLE = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
E2M1_THRESHOLDS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
FULL_KV_FORMATS = ("bf16", "fp8", "i8", "i8:i4", "i4")
SWA_KV_FORMATS = ("bf16", "fp8", "i8")

_PROGRAMS: dict = {}


def _prog(key, fn):
    if key not in _PROGRAMS:
        _PROGRAMS[key] = fn()
    return _PROGRAMS[key]


@lru_cache(maxsize=1)
def _safetensors_path() -> Path:
    p = CHECKPOINT_DIR / "model.safetensors"
    if not p.is_file():
        pytest.skip(f"LFM3-1.7B-NVFP4 checkpoint not mounted at {p}")
    return p


@lru_cache(maxsize=64)
def _ckpt_tensor_cpu(name: str) -> torch.Tensor:
    from safetensors import safe_open

    with safe_open(str(_safetensors_path()), framework="pt", device="cpu") as f:
        return f.get_tensor(name).clone()


def ckpt_tensor(name: str, device: str = "cuda") -> torch.Tensor:
    return _ckpt_tensor_cpu(name).to(device).contiguous()


@lru_cache(maxsize=1)
def _control_data() -> tuple[dict, torch.Tensor, torch.Tensor]:
    if not (CONTROL_DIR / "input.bf16").is_file():
        pytest.skip(f"LFM3 ModelOpt control not mounted at {CONTROL_DIR}")
    meta = json.loads((CONTROL_DIR / "reference.json").read_text())
    raw_in = bytearray((CONTROL_DIR / "input.bf16").read_bytes())
    raw_out = bytearray((CONTROL_DIR / "output.bf16").read_bytes())
    inp = torch.frombuffer(raw_in, dtype=torch.bfloat16).reshape(meta["rows"], meta["width"]).clone()
    out = torch.frombuffer(raw_out, dtype=torch.bfloat16).reshape(meta["rows"], meta["width"]).clone()
    return meta, inp, out


def real_hidden_rows(rows: int, device: str = "cuda") -> torch.Tensor:
    """Real LFM3 activations derived from the sealed a00 token sequence and embed_tokens."""
    meta, ctrl_in, _ = _control_data()
    if rows <= ctrl_in.shape[0]:
        return ctrl_in[:rows].to(device).contiguous()
    # For M > 64, build real non-synthetic rows from embed_tokens on deterministic
    # real token IDs anchored by the a00 sequence plus layer-0 control prefix.
    toks = meta["token_ids"]
    embed = _ckpt_tensor_cpu("model.embed_tokens.weight")
    vocab = embed.shape[0]
    ids = torch.tensor(
        [(toks[i % len(toks)] + (i // len(toks)) * 997) % vocab for i in range(rows)],
        dtype=torch.long,
    )
    x = embed.index_select(0, ids).clone()
    x[: ctrl_in.shape[0]].copy_(ctrl_in)
    return x.to(device).contiguous()


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.double().flatten(), b.double().flatten()
    return float((af @ bf) / (af.norm() * bf.norm()).clamp_min(1e-30))


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.double().flatten(), b.double().flatten()
    return float((af - bf).norm() / bf.norm().clamp_min(1e-30))


def assert_bitwise(actual: torch.Tensor, expected: torch.Tensor, label: str) -> None:
    a = actual.contiguous().view(torch.uint8)
    e = expected.contiguous().view(torch.uint8)
    diff = int((a != e).sum().item())
    assert diff == 0, f"{label}: {diff}/{a.numel()} bytes differ"


# ---------------------------------------------------------------------------
# Independent Torch Oracles (FP64 / exact checkpoint semantics)
# ---------------------------------------------------------------------------


def _dequant_nvfp4_e2m1_e4m3(packed_u8: torch.Tensor, scale_f8: torch.Tensor) -> torch.Tensor:
    """Exact FP64 dequant of U8 [N, K/2] + E4M3 [N, K/16] (without global alpha)."""
    table = torch.tensor(E2M1_TABLE + tuple(-v for v in E2M1_TABLE), dtype=torch.float64)
    p = packed_u8.cpu()
    s = scale_f8.cpu().view(torch.float8_e4m3fn).to(torch.float64)
    codes = torch.stack([p & 0xF, p >> 4], dim=-1).flatten(-2).long()
    return table[codes] * s.repeat_interleave(16, dim=-1)


def _quantize_modelopt_nvfp4_e2m1_e4m3(x_bf16: torch.Tensor, input_scale: float) -> torch.Tensor:
    """Exact ModelOpt NVFP4QTensor activation quantization (returns FP64 e2m1*e4m3 without input_scale)."""
    x = x_bf16.cpu().float()
    gs = torch.tensor(float(input_scale), dtype=torch.float32)
    blocks = x.reshape(x.shape[0], -1, 16)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    scale = amax / (torch.tensor(6.0, dtype=torch.float32) * gs)
    scale = torch.where(scale == 0.0, torch.ones_like(scale), scale)
    scale = scale.clamp(min=2.0**-9, max=448.0)
    sf_f32 = scale.to(torch.float8_e4m3fn).float()
    decoder = sf_f32 * gs
    q = blocks / decoder
    q = torch.where(q == 0.0, torch.zeros_like(q), q)
    mag = q.abs()
    code = torch.zeros_like(mag)
    code = torch.where((mag > 0.25) & (mag < 0.75), 0.5, code)
    code = torch.where((mag >= 0.75) & (mag <= 1.25), 1.0, code)
    code = torch.where((mag > 1.25) & (mag < 1.75), 1.5, code)
    code = torch.where((mag >= 1.75) & (mag <= 2.5), 2.0, code)
    code = torch.where((mag > 2.5) & (mag < 3.5), 3.0, code)
    code = torch.where((mag >= 3.5) & (mag <= 5.0), 4.0, code)
    code = torch.where(mag > 5.0, 6.0, code)
    signed = torch.where(q < 0.0, -code, code)
    return (signed.double() * sf_f32.double()).reshape(x.shape)


def _pack_lfm3_ffn_weights(layer: int, world: int, rank: int, device: str = "cuda"):
    """Load and pack real LFM3 layer FFN NVFP4 weights for fp8_moe ABI."""
    prefix = f"model.layers.{layer}.feed_forward"
    w1 = _ckpt_tensor_cpu(f"{prefix}.w1.weight")
    ws1 = _ckpt_tensor_cpu(f"{prefix}.w1.weight_scale").view(torch.uint8)
    a1 = _ckpt_tensor_cpu(f"{prefix}.w1.weight_scale_2").reshape(1).float()
    i1 = _ckpt_tensor_cpu(f"{prefix}.w1.input_scale").reshape(1).float()

    w3 = _ckpt_tensor_cpu(f"{prefix}.w3.weight")
    ws3 = _ckpt_tensor_cpu(f"{prefix}.w3.weight_scale").view(torch.uint8)
    a3 = _ckpt_tensor_cpu(f"{prefix}.w3.weight_scale_2").reshape(1).float()
    i3 = _ckpt_tensor_cpu(f"{prefix}.w3.input_scale").reshape(1).float()

    w2 = _ckpt_tensor_cpu(f"{prefix}.w2.weight")
    ws2 = _ckpt_tensor_cpu(f"{prefix}.w2.weight_scale").view(torch.uint8)
    a2 = _ckpt_tensor_cpu(f"{prefix}.w2.weight_scale_2").reshape(1).float()
    i2 = _ckpt_tensor_cpu(f"{prefix}.w2.input_scale").reshape(1).float()

    inter = w1.shape[0]
    sl = inter // world
    r0, r1 = rank * sl, (rank + 1) * sl

    w1_s = w1[r0:r1].unsqueeze(0).contiguous()
    ws1_s = ws1[r0:r1].unsqueeze(0).contiguous()
    w3_s = w3[r0:r1].unsqueeze(0).contiguous()
    ws3_s = ws3[r0:r1].unsqueeze(0).contiguous()
    w2_s = w2[:, r0 // 2 : r1 // 2].unsqueeze(0).contiguous()
    ws2_s = ws2[:, r0 // 16 : r1 // 16].unsqueeze(0).contiguous()

    def pack_scale(ws, alpha, inscale):
        return torch.cat([ws.flatten(), alpha.view(torch.uint8), inscale.view(torch.uint8)]).contiguous()

    s1_s = pack_scale(ws1_s, a1, i1)
    s3_s = pack_scale(ws3_s, a3, i3)
    s2_s = pack_scale(ws2_s, a2, i2)
    return tuple(t.to(device).contiguous() for t in (w1_s, s1_s, w3_s, s3_s, w2_s, s2_s))


def _ffn_modelopt_oracle_cpu(layer: int, x_bf16: torch.Tensor) -> torch.Tensor:
    """Independent CPU FP64 ModelOpt W4A4 FFN oracle matching ModelOpt + BF16 boundaries."""
    prefix = f"model.layers.{layer}.feed_forward"
    w1 = _dequant_nvfp4_e2m1_e4m3(
        _ckpt_tensor_cpu(f"{prefix}.w1.weight"),
        _ckpt_tensor_cpu(f"{prefix}.w1.weight_scale"),
    )
    w3 = _dequant_nvfp4_e2m1_e4m3(
        _ckpt_tensor_cpu(f"{prefix}.w3.weight"),
        _ckpt_tensor_cpu(f"{prefix}.w3.weight_scale"),
    )
    w2 = _dequant_nvfp4_e2m1_e4m3(
        _ckpt_tensor_cpu(f"{prefix}.w2.weight"),
        _ckpt_tensor_cpu(f"{prefix}.w2.weight_scale"),
    )
    a1 = float(_ckpt_tensor_cpu(f"{prefix}.w1.weight_scale_2").item())
    i1 = float(_ckpt_tensor_cpu(f"{prefix}.w1.input_scale").item())
    a3 = float(_ckpt_tensor_cpu(f"{prefix}.w3.weight_scale_2").item())
    i3 = float(_ckpt_tensor_cpu(f"{prefix}.w3.input_scale").item())
    a2 = float(_ckpt_tensor_cpu(f"{prefix}.w2.weight_scale_2").item())
    i2 = float(_ckpt_tensor_cpu(f"{prefix}.w2.input_scale").item())

    xq1 = _quantize_modelopt_nvfp4_e2m1_e4m3(x_bf16, i1)
    xq3 = _quantize_modelopt_nvfp4_e2m1_e4m3(x_bf16, i3)
    f1 = torch.tensor(a1, dtype=torch.float32) * torch.tensor(i1, dtype=torch.float32)
    f3 = torch.tensor(a3, dtype=torch.float32) * torch.tensor(i3, dtype=torch.float32)
    f2 = torch.tensor(a2, dtype=torch.float32) * torch.tensor(i2, dtype=torch.float32)
    gate = ((xq1 @ w1.T).float() * f1).bfloat16()
    up = ((xq3 @ w3.T).float() * f3).bfloat16()
    silu = torch.nn.functional.silu(gate.float()).bfloat16()
    act = (silu.float() * up.float()).bfloat16()
    act_q = _quantize_modelopt_nvfp4_e2m1_e4m3(act, i2)
    out = ((act_q @ w2.T).float() * f2).bfloat16()
    return out


def _rms_norm_bf16_oracle(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.double()
    inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    return ((xf * inv).float().bfloat16().double() * w.double()).float().bfloat16()


def _rope_tables_ref(max_pos: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    idx = torch.arange(64, dtype=torch.float64)
    inv_freq = 1.0 / (theta ** ((2.0 * idx) / 128.0))
    angles = torch.arange(max_pos, dtype=torch.float64)[:, None] * inv_freq[None, :]
    return angles.cos().float().bfloat16(), angles.sin().float().bfloat16()


def _apply_rope_ref(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                    positions: torch.Tensor, active_pairs: int) -> torch.Tensor:
    out = x.clone()
    for r in range(x.shape[0]):
        pos = int(positions[r].item())
        if pos < 0:
            continue
        re = x[r, :, :active_pairs].float()
        im = x[r, :, 64 : 64 + active_pairs].float()
        c = cos[pos, :active_pairs].float()[None, :]
        s = sin[pos, :active_pairs].float()[None, :]
        out[r, :, :active_pairs] = (re * c - im * s).bfloat16()
        out[r, :, 64 : 64 + active_pairs] = (re * s + im * c).bfloat16()
    return out


def _unpack_cache_records(cache: torch.Tensor, slots: torch.Tensor, kv_heads: int, fmt: str):
    """Unpack selected KV slots into FP32 K, V of shape [len(slots), kv_heads, 128]."""
    idx = slots.cpu().long()
    rec_cpu = cache.cpu()
    if fmt == "bf16":
        rows = rec_cpu.index_select(0, idx).float()
        w = kv_heads * 128
        return rows[:, :w].reshape(-1, kv_heads, 128), rows[:, w:].reshape(-1, kv_heads, 128)
    if fmt == "fp8":
        rows = rec_cpu.index_select(0, idx)
        scale_off = 2 * kv_heads * 128
        payload = rows[:, :scale_off].view(torch.float8_e4m3fn).float().reshape(-1, 2, kv_heads, 128)
        scales = rows[:, scale_off : scale_off + 2 * kv_heads * 4].contiguous().view(torch.float32).reshape(-1, 2, kv_heads, 1)
        return payload[:, 0] * scales[:, 0], payload[:, 1] * scales[:, 1]
    layout = integer_record_layout(kv_heads, 128, 128, fmt)
    rows = rec_cpu.index_select(0, idx)
    dk, dv = unpack_gqa_record_torch(rows, layout)
    return dk.float(), dv.float()


def _gqa_fp64_oracle(q_bf16: torch.Tensor, k_f32: torch.Tensor, v_f32: torch.Tensor,
                     gate_bf16: torch.Tensor, positions: torch.Tensor,
                     window: int = 0) -> torch.Tensor:
    """Independent CPU FP64 causal / sliding-window GQA + headwise sigmoid gate oracle.

    Assumes single sequence where keys are indexed by position 0..max_pos.
    """
    rows, heads, dim = q_bf16.shape
    kv_heads = k_f32.shape[1]
    group = heads // kv_heads
    q = q_bf16.cpu().double()
    k = k_f32.cpu().double()
    v = v_f32.cpu().double()
    gate = torch.sigmoid(gate_bf16.cpu().float()).bfloat16().double()
    pos_list = positions.cpu().tolist()
    scale = dim ** -0.5
    out = torch.zeros((rows, heads, dim), dtype=torch.float64)
    for r, p in enumerate(pos_list):
        if p < 0:
            continue
        lo = max(0, p - (window - 1)) if window > 0 else 0
        hi = p + 1
        for h in range(heads):
            kh = h // group
            scores = (q[r, h] @ k[lo:hi, kh].T) * scale
            probs = torch.softmax(scores, dim=-1)
            attn = (probs @ v[lo:hi, kh]).float().bfloat16().double()
            out[r, h] = attn * gate[r, h]
    return out.float().bfloat16()


@pytest.fixture(scope="module", autouse=True)
def _setup():
    require_b12x()
    torch.backends.cuda.matmul.allow_tf32 = False


# ---------------------------------------------------------------------------
# 1. Sealed Layer-0 ModelOpt W4A4 Control Parity (TP1 & TP2)
# ---------------------------------------------------------------------------


def test_lfm3_sealed_layer0_modelopt_control():
    """Validate native lfm3_dense_nvfp4 (TP1 & TP2) against sealed layer-0 ModelOpt control."""
    meta, ctrl_in_cpu, ctrl_out_cpu = _control_data()
    rows = meta["rows"]
    x = ctrl_in_cpu.cuda().contiguous()
    ids = torch.zeros((rows, 1), dtype=torch.int32, device="cuda")
    wts = torch.ones((rows, 1), dtype=torch.float32, device="cuda")

    # 1. Verify our independent ModelOpt oracle against the sealed ModelOpt control.
    oracle = _ffn_modelopt_oracle_cpu(0, ctrl_in_cpu)
    oracle_mismatches = int((oracle.view(torch.int16) != ctrl_out_cpu.view(torch.int16)).sum().item())
    oracle_cos = cosine(oracle, ctrl_out_cpu)
    oracle_rel = rel_l2(oracle, ctrl_out_cpu)
    print(
        f"\n[L0 ModelOpt control vs CPU FP64 oracle] cos={oracle_cos:.9f} "
        f"rel_l2={oracle_rel:.3e} bf16_mismatch={oracle_mismatches}/{ctrl_out_cpu.numel()}"
    )
    assert oracle_cos >= 0.99999 and oracle_rel <= 5e-3

    # 2. TP1 native W4A4 kernel vs sealed ModelOpt control.
    g1 = GEOMETRIES["lfm3_dense_nvfp4"].with_tp(1)
    w1_ops = _pack_lfm3_ffn_weights(0, world=1, rank=0)
    prog1 = _prog(("ffn", 1, 64), lambda: compile_fp8_moe_aot(g1, route="stream", max_rows=64, wire=False))
    out1 = torch.empty_like(x)
    scratch1 = torch.empty(fp8_moe_scratch_bytes(g1, "stream", 64, False), dtype=torch.uint8, device="cuda")
    prog1.launch(x, ids, wts, *w1_ops, out1, scratch1, scalars=(rows,))
    torch.cuda.synchronize()

    out1_cpu = out1.cpu()
    tp1_cos = cosine(out1_cpu, ctrl_out_cpu)
    tp1_rel = rel_l2(out1_cpu, ctrl_out_cpu)
    tp1_mism = int((out1_cpu.view(torch.int16) != ctrl_out_cpu.view(torch.int16)).sum().item())
    tp1_max_abs = float((out1_cpu.float() - ctrl_out_cpu.float()).abs().max().item())
    print(
        f"[L0 ModelOpt control vs SM120 TP1] cos={tp1_cos:.9f} rel_l2={tp1_rel:.3e} "
        f"max_abs={tp1_max_abs:.4e} bf16_mismatch={tp1_mism}/{ctrl_out_cpu.numel()}"
    )
    assert torch.isfinite(out1).all() and torch.count_nonzero(out1) > 0
    assert tp1_cos >= 0.99999 and tp1_rel <= 5e-3

    # 3. TP2 sum of rank0 + rank1 vs sealed ModelOpt control.
    g2 = GEOMETRIES["lfm3_dense_nvfp4"].with_tp(2)
    prog2 = _prog(("ffn", 2, 64), lambda: compile_fp8_moe_aot(g2, route="stream", max_rows=64, wire=False))
    scratch2 = torch.empty(fp8_moe_scratch_bytes(g2, "stream", 64, False), dtype=torch.uint8, device="cuda")
    partials = []
    for rank in (0, 1):
        w2_ops = _pack_lfm3_ffn_weights(0, world=2, rank=rank)
        part = torch.empty_like(x)
        prog2.launch(x, ids, wts, *w2_ops, part, scratch2, scalars=(rows,))
        partials.append(part)
    torch.cuda.synchronize()
    tp2_sum = (partials[0].float() + partials[1].float()).bfloat16().cpu()
    tp2_cos = cosine(tp2_sum, ctrl_out_cpu)
    tp2_rel = rel_l2(tp2_sum, ctrl_out_cpu)
    tp2_mism = int((tp2_sum.view(torch.int16) != ctrl_out_cpu.view(torch.int16)).sum().item())
    print(
        f"[L0 ModelOpt control vs SM120 TP2] cos={tp2_cos:.9f} rel_l2={tp2_rel:.3e} "
        f"bf16_mismatch={tp2_mism}/{ctrl_out_cpu.numel()}"
    )
    assert tp2_cos >= 0.9999 and tp2_rel <= 1e-2


# ---------------------------------------------------------------------------
# 2. Real-Weight W4A4 FFN Sweep (M=1..4096, TP1 & TP2) + Fused==Unfused
# ---------------------------------------------------------------------------


FFN_SWEEP_ROWS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 1024, 2048, 4096]


@pytest.mark.parametrize("world", [1, 2])
@pytest.mark.parametrize("rows", FFN_SWEEP_ROWS)
def test_lfm3_ffn_real_weights_sweep(world, rows):
    """Validate real-weight LFM3 W4A4 FFN against CPU FP64 ModelOpt oracle across M=1..4096."""
    layer = 0 if world == 1 else 2
    cap = 64 if rows <= 64 else 4096
    g = GEOMETRIES["lfm3_dense_nvfp4"].with_tp(world)
    prog = _prog(("ffn", world, cap), lambda: compile_fp8_moe_aot(g, route="stream", max_rows=cap, wire=False))
    x = real_hidden_rows(rows)
    ids = torch.zeros((rows, 1), dtype=torch.int32, device="cuda")
    wts = torch.ones((rows, 1), dtype=torch.float32, device="cuda")
    scratch = torch.empty(fp8_moe_scratch_bytes(g, "stream", cap, False), dtype=torch.uint8, device="cuda")

    if world == 1:
        ops = _pack_lfm3_ffn_weights(layer, 1, 0)
        out = torch.empty_like(x)
        prog.launch(x, ids, wts, *ops, out, scratch, scalars=(rows,))
        torch.cuda.synchronize()
        actual = out.cpu()
    else:
        parts = []
        for rank in (0, 1):
            ops = _pack_lfm3_ffn_weights(layer, 2, rank)
            part = torch.empty_like(x)
            prog.launch(x, ids, wts, *ops, part, scratch, scalars=(rows,))
            parts.append(part)
        torch.cuda.synchronize()
        actual = (parts[0].float() + parts[1].float()).bfloat16().cpu()

    # Check a deterministic subset of rows against CPU FP64 oracle for large M to keep CPU oracle fast,
    # and all rows for M <= 256.
    if rows <= 256:
        check_idx = list(range(rows))
    else:
        check_idx = sorted(set(list(range(32)) + [rows // 2 - 1, rows // 2, rows - 16, rows - 1]))
    oracle_sub = _ffn_modelopt_oracle_cpu(layer, x.cpu()[check_idx])
    actual_sub = actual[check_idx]
    c = cosine(actual_sub, oracle_sub)
    rl2 = rel_l2(actual_sub, oracle_sub)
    print(f"[FFN L{layer} TP{world} cap={cap} M={rows}] cos={c:.8f} rel_l2={rl2:.3e}")
    assert torch.isfinite(actual).all() and torch.count_nonzero(actual) > 0
    assert c >= 0.9999 and rl2 <= 1.5e-2


def test_lfm3_ffn_fused_vs_separate_and_empty_route(monkeypatch):
    """Fused gate/up W4A4 FFN is bitwise identical to unfused separate GEMMs + ChunkSwiGLUA4; ids=-1 outputs zero."""
    g = GEOMETRIES["lfm3_dense_nvfp4"].with_tp(1)
    ops = _pack_lfm3_ffn_weights(0, 1, 0)
    rows = 64
    x = real_hidden_rows(rows)
    ids = torch.zeros((rows, 1), dtype=torch.int32, device="cuda")
    wts = torch.ones((rows, 1), dtype=torch.float32, device="cuda")

    outs = []
    for fused in ("1", "0"):
        monkeypatch.setenv("B12X_NVFP4_A4_FUSED", fused)
        p = compile_fp8_moe_aot(g, route="stream", max_rows=64, wire=False)
        out = torch.empty_like(x)
        sc = torch.empty(fp8_moe_scratch_bytes(g, "stream", 64, False), dtype=torch.uint8, device="cuda")
        p.launch(x, ids, wts, *ops, out, sc, scalars=(rows,))
        torch.cuda.synchronize()
        outs.append(out)
    assert_bitwise(outs[0], outs[1], "lfm3_dense_nvfp4 fused vs separate")

    # Empty route (all ids = -1) must produce exact zeros without OOB.
    monkeypatch.setenv("B12X_NVFP4_A4_FUSED", "1")
    p = _prog(("ffn", 1, 64), lambda: compile_fp8_moe_aot(g, route="stream", max_rows=64, wire=False))
    empty_ids = torch.full((rows, 1), -1, dtype=torch.int32, device="cuda")
    out_empty = torch.full_like(x, 7.0)
    sc = torch.empty(fp8_moe_scratch_bytes(g, "stream", 64, False), dtype=torch.uint8, device="cuda")
    p.launch(x, empty_ids, wts, *ops, out_empty, sc, scalars=(rows,))
    torch.cuda.synchronize()
    assert bool((out_empty == 0).all())


# ---------------------------------------------------------------------------
# 3. Real-Weight Width-7 ShortConv, Tied Embedding, and Denom-128 RoPE
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("world", [1, 2])
def test_lfm3_short_conv_real_weights(world):
    """Validate width-7 gated ShortConv (TP1 & TP2) on real Layer-0 weights (prefill + decode + multi-segment)."""
    channels = 2048 // world
    prog = _prog(("conv", world, 4096), lambda: lfm3.compile_short_conv(channels=channels, max_rows=4096))
    in_proj_w = ckpt_tensor("model.layers.0.conv.in_proj.weight")  # [6144, 2048]
    conv_w_full = ckpt_tensor("model.layers.0.conv.conv.weight").squeeze(1).contiguous()  # [2048, 7]
    out_proj_w = ckpt_tensor("model.layers.0.conv.out_proj.weight")  # [2048, 2048]

    # Packed 2-segment prefill (seq0 len=13, seq1 len=9, plus 1 inactive slot=-1 row) + 2 decode steps.
    x_prefill = real_hidden_rows(23)
    first_pre = torch.tensor([0] * 13 + [13] * 9 + [22], dtype=torch.int32, device="cuda")
    slots_pre = torch.tensor([2] * 13 + [5] * 9 + [-1], dtype=torch.int32, device="cuda")

    # Independent CPU FP64 oracle for full channels=2048 across prefill + 2 decode steps.
    proj_full_pre = (x_prefill.float() @ in_proj_w.float().T).bfloat16()
    hist_ref = torch.zeros((8, 7, 2048), dtype=torch.bfloat16)
    cw_ref = conv_w_full.cpu().float()

    def conv_step_ref(proj_bf16, first_cpu, slots_cpu, hist):
        p = proj_bf16.cpu()
        rows = p.shape[0]
        B, C, xv = p[:, :2048], p[:, 2048:4096], p[:, 4096:]
        bx = (B.float() * xv.float()).bfloat16()
        out_y = torch.zeros((rows, 2048), dtype=torch.bfloat16)
        hist_old = hist.clone()
        for r in range(rows):
            sl = int(slots_cpu[r].item())
            if sl < 0:
                continue
            bg = int(first_cpu[r].item())
            acc = torch.zeros(2048, dtype=torch.float32)
            for tap in range(7):
                src = r - (6 - tap)
                val = hist_old[sl, 7 + src - bg] if src < bg else bx[src]
                acc = acc + val.float() * cw_ref[:, tap]
            out_y[r] = (acc.bfloat16().float() * C[r].float()).bfloat16()
        for r in range(rows):
            sl = int(slots_cpu[r].item())
            is_last = (r + 1 == rows) or (first_cpu[r + 1] != first_cpu[r]) or (slots_cpu[r + 1] != sl)
            if sl >= 0 and is_last:
                bg = int(first_cpu[r].item())
                for tap in range(7):
                    src = r - (6 - tap)
                    val = hist_old[sl, 7 + src - bg] if src < bg else bx[src]
                    hist[sl, tap] = val
        return out_y

    y_ref_pre = conv_step_ref(proj_full_pre, first_pre.cpu(), slots_pre.cpu(), hist_ref)

    # Run kernel across TP ranks using the exact same canonical BF16 in_proj outputs and assemble.
    rank_outs_pre = []
    rank_histories = []
    for rank in range(world):
        r0, r1 = rank * channels, (rank + 1) * channels
        proj_r = torch.cat(
            [proj_full_pre[:, r0:r1], proj_full_pre[:, 2048 + r0 : 2048 + r1], proj_full_pre[:, 4096 + r0 : 4096 + r1]],
            dim=-1,
        ).contiguous()
        cw_r = conv_w_full[r0:r1].contiguous()
        hist_r = torch.zeros((8, 7, channels), dtype=torch.bfloat16, device="cuda")
        out_r = torch.full((23, channels), 9.0, dtype=torch.bfloat16, device="cuda")
        prog.launch(proj_r, cw_r, hist_r, first_pre, slots_pre, out_r, scalars=(23, 7 * channels))
        rank_outs_pre.append(out_r)
        rank_histories.append(hist_r)
    torch.cuda.synchronize()
    y_gpu_pre = torch.cat(rank_outs_pre, dim=-1).cpu()
    assert bool((y_gpu_pre[22] == 0).all()), "inactive slot=-1 must output zero"
    assert_bitwise(y_gpu_pre, y_ref_pre, f"short_conv prefill TP{world}")

    # Decode step continuing from updated history (2 sequences: slot 2 & slot 5).
    x_dec = real_hidden_rows(30)[23:25].contiguous()
    first_dec = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    slots_dec = torch.tensor([2, 5], dtype=torch.int32, device="cuda")
    proj_full_dec = (x_dec.float() @ in_proj_w.float().T).bfloat16()
    y_ref_dec = conv_step_ref(proj_full_dec, first_dec.cpu(), slots_dec.cpu(), hist_ref)
    rank_outs_dec = []
    for rank in range(world):
        r0, r1 = rank * channels, (rank + 1) * channels
        proj_r = torch.cat(
            [proj_full_dec[:, r0:r1], proj_full_dec[:, 2048 + r0 : 2048 + r1], proj_full_dec[:, 4096 + r0 : 4096 + r1]],
            dim=-1,
        ).contiguous()
        cw_r = conv_w_full[r0:r1].contiguous()
        out_r = torch.empty((2, channels), dtype=torch.bfloat16, device="cuda")
        prog.launch(proj_r, cw_r, rank_histories[rank], first_dec, slots_dec, out_r, scalars=(2, 7 * channels))
        rank_outs_dec.append(out_r)
    torch.cuda.synchronize()
    y_gpu_dec = torch.cat(rank_outs_dec, dim=-1).cpu()
    assert_bitwise(y_gpu_dec, y_ref_dec, f"short_conv decode TP{world}")
    # Also verify out_proj combination matches full out_proj.
    final_gpu = (y_gpu_dec.cuda().float() @ out_proj_w.float().T).bfloat16()
    assert torch.isfinite(final_gpu).all() and torch.count_nonzero(final_gpu) > 0


@pytest.mark.parametrize("world", [1, 2])
def test_lfm3_embedding_and_rope_real_weights(world):
    """Validate tied-vocab embedding (TP1/TP2) and denom-128 RoPE tables + standalone rotary."""
    meta, _, _ = _control_data()
    tok_ids = torch.tensor(meta["token_ids"], dtype=torch.int32, device="cuda")
    table_full = ckpt_tensor("model.embed_tokens.weight")
    vocab = 128000 // world
    emb_prog = _prog(("embed", world), lambda: lfm3.compile_embedding(vocab=vocab))

    acc = torch.zeros((len(tok_ids), 2048), dtype=torch.float32, device="cuda")
    for rank in range(world):
        start = rank * vocab
        part = torch.empty((len(tok_ids), 2048), dtype=torch.bfloat16, device="cuda")
        emb_prog.launch(table_full[start : start + vocab].contiguous(), tok_ids, part, scalars=(len(tok_ids), start))
        acc += part.float()
    torch.cuda.synchronize()
    ref_emb = table_full.index_select(0, tok_ids.long())
    assert_bitwise(acc.bfloat16(), ref_emb, f"lfm3_embedding TP{world}")

    # Denom-128 RoPE tables + standalone rotary for both full (active_pairs=32, 1e6) & SWA (64, 1e4).
    rope_tbl = _prog("rope_tables", lambda: rope.compile_rope_tables_aot(rotary_span=128))
    max_pos = 512
    for active_pairs, theta in ((32, 1_000_000.0), (64, 10_000.0)):
        cos_g = torch.empty((max_pos, 64), dtype=torch.bfloat16, device="cuda")
        sin_g = torch.empty((max_pos, 64), dtype=torch.bfloat16, device="cuda")
        rope_tbl.launch(cos_g, sin_g, scalars=(max_pos, theta, 1.0, 1.0, 1.0, 1.0))
        torch.cuda.synchronize()
        cos_ref, sin_ref = _rope_tables_ref(max_pos, theta)
        assert cosine(cos_g.cpu(), cos_ref) >= 0.999999
        assert cosine(sin_g.cpu(), sin_ref) >= 0.999999

        heads = 16 // world
        rot_prog = _prog(("rotary", heads, active_pairs), lambda: lfm3.compile_rotary(heads=heads, active_pairs=active_pairs))
        src = real_hidden_rows(8)[:, : heads * 128].reshape(8, heads, 128).contiguous()
        pos = torch.tensor([0, 1, -1, 17, 63, 128, 255, 511], dtype=torch.int64, device="cuda")
        out = torch.empty_like(src)
        rot_prog.launch(src, cos_g, sin_g, pos, out, scalars=(8,))
        torch.cuda.synchronize()
        ref_rot = _apply_rope_ref(src.cpu(), cos_g.cpu(), sin_g.cpu(), pos.cpu(), active_pairs)
        assert_bitwise(out.cpu(), ref_rot, f"lfm3_rotary h={heads} p={active_pairs}")


# ---------------------------------------------------------------------------
# 4. Real-Weight Fused Norms + Residual + Sandwich Transition
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rows", [0, 1, 4, 16, 17, 64, 256, 2048, 4096])
def test_lfm3_fused_norms_real_weights(rows):
    """Validate lfm3_rms_norm, lfm3_post_norm_residual, lfm3_post_norm_residual_pre_norm."""
    p_rms = _prog("lfm3_rms_norm", lambda: lfm3.compile_rms_norm(width=2048, eps=1e-5))
    p_post = _prog("lfm3_post_norm_residual", lambda: lfm3.compile_post_norm_residual(width=2048, eps=1e-5))
    p_sand = _prog("lfm3_sandwich", lambda: lfm3.compile_post_norm_residual_pre_norm(width=2048, eps=1e-5))
    p_res = _prog("media_res", lambda: media.compile_bf16_residual_add_aot(width=2048))
    p_leg = _prog(
        "legacy_rms",
        lambda: pointwise.compile_affine_norm_aot(
            width=2048, eps=1e-5, input_dtype=torch.bfloat16,
            parameter_dtype=torch.bfloat16, round_normalized_before_weight=True,
        ),
    )

    pw = ckpt_tensor("model.layers.2.post_operator_norm.weight")
    prew = ckpt_tensor("model.layers.2.ffn_norm.weight")
    alloc_rows = max(rows, 1)
    hidden = real_hidden_rows(alloc_rows)
    branch = (real_hidden_rows(alloc_rows).float() * 0.65 - 0.1).bfloat16().contiguous()

    # 1. Standalone lfm3_rms_norm (+ in-place aliasing + M=0 sentinel check)
    out_rms = torch.full_like(branch, 3.25)
    p_rms.launch(branch, pw, out_rms, scalars=(rows,))
    alias_rms = branch.clone()
    p_rms.launch(alias_rms, pw, alias_rms, scalars=(rows,))
    torch.cuda.synchronize()
    if rows == 0:
        assert bool((out_rms == 3.25).all()), "M=0 must not modify output"
        # Also verify post_norm_residual and sandwich M=0 safety
        h_out = torch.full_like(hidden, -2.5)
        n_out = torch.full_like(hidden, -2.5)
        p_post.launch(hidden, branch, pw, h_out, scalars=(0,))
        p_sand.launch(hidden, branch, pw, prew, h_out, n_out, scalars=(0,))
        torch.cuda.synchronize()
        assert bool((h_out == -2.5).all()) and bool((n_out == -2.5).all())
        return

    assert_bitwise(alias_rms, out_rms, f"lfm3_rms_norm inplace M={rows}")
    ref_rms = _rms_norm_bf16_oracle(branch.cpu(), pw.cpu())
    c_rms = cosine(out_rms.cpu(), ref_rms)
    rl2_rms = rel_l2(out_rms.cpu(), ref_rms)
    mism_rms = int((out_rms.cpu().view(torch.int16) != ref_rms.view(torch.int16)).sum().item())
    print(f"[Norm M={rows}] cos_fp64={c_rms:.9f} rel_l2={rl2_rms:.3e} bf16_mism={mism_rms}/{ref_rms.numel()}")
    assert c_rms >= 0.999999 and rl2_rms <= 1e-4, f"rms cos={c_rms} rel_l2={rl2_rms}"

    # Check against legacy 7-ptr AffineNorm
    dummy_pos = torch.zeros((rows,), dtype=torch.int64, device="cuda")
    leg_out = torch.empty_like(branch)
    p_leg.launch(branch, pw, pw, pw, pw, dummy_pos, leg_out, scalars=(rows,))
    torch.cuda.synchronize()
    assert cosine(out_rms.cpu(), leg_out.cpu()) >= 0.99999

    # 2. Fused post_norm_residual vs unfused (lfm3_rms_norm + residual_add) -> BITWISE!
    unfused_hidden = torch.empty_like(hidden)
    p_res.launch(hidden, out_rms, unfused_hidden, scalars=(rows,))
    fused_hidden = torch.empty_like(hidden)
    p_post.launch(hidden, branch, pw, fused_hidden, scalars=(rows,))
    alias_hidden = hidden.clone()
    p_post.launch(alias_hidden, branch, pw, alias_hidden, scalars=(rows,))
    torch.cuda.synchronize()
    assert_bitwise(fused_hidden, unfused_hidden, f"post_norm_residual vs unfused M={rows}")
    assert_bitwise(alias_hidden, fused_hidden, f"post_norm_residual inplace M={rows}")

    # 3. Fused 3-op sandwich vs unfused 3-op chain -> BITWISE!
    unfused_pre = torch.empty_like(hidden)
    p_rms.launch(unfused_hidden, prew, unfused_pre, scalars=(rows,))
    sand_hidden = torch.empty_like(hidden)
    sand_norm = torch.empty_like(hidden)
    p_sand.launch(hidden, branch, pw, prew, sand_hidden, sand_norm, scalars=(rows,))
    sand_alias = hidden.clone()
    sand_norm_alias = torch.empty_like(hidden)
    p_sand.launch(sand_alias, branch, pw, prew, sand_alias, sand_norm_alias, scalars=(rows,))
    torch.cuda.synchronize()
    assert_bitwise(sand_hidden, unfused_hidden, f"sandwich hidden vs unfused M={rows}")
    assert_bitwise(sand_norm, unfused_pre, f"sandwich norm vs unfused M={rows}")
    assert_bitwise(sand_alias, sand_hidden, f"sandwich hidden inplace M={rows}")
    assert_bitwise(sand_norm_alias, sand_norm, f"sandwich norm inplace M={rows}")


# ---------------------------------------------------------------------------
# 5. Real-Weight Fused vs Unfused Full GQA (ALL 5 KV formats, TP1 & TP2)
# ---------------------------------------------------------------------------


def _load_attn_layer_weights(layer: int, world: int, rank: int):
    pref = f"model.layers.{layer}.self_attn"
    kv_heads = 4 // world
    heads = 16 // world
    q_full = ckpt_tensor(f"{pref}.q_proj.weight")
    k_full = ckpt_tensor(f"{pref}.k_proj.weight")
    v_full = ckpt_tensor(f"{pref}.v_proj.weight")
    g_full = ckpt_tensor(f"{pref}.gate_proj.weight")
    o_full = ckpt_tensor(f"{pref}.o_proj.weight")
    qw = ckpt_tensor(f"{pref}.q_norm.weight")
    kw = ckpt_tensor(f"{pref}.k_norm.weight")
    q_w = q_full[rank * heads * 128 : (rank + 1) * heads * 128].contiguous()
    k_w = k_full[rank * kv_heads * 128 : (rank + 1) * kv_heads * 128].contiguous()
    v_w = v_full[rank * kv_heads * 128 : (rank + 1) * kv_heads * 128].contiguous()
    g_w = g_full[rank * heads : (rank + 1) * heads].contiguous()
    o_w = o_full[:, rank * heads * 128 : (rank + 1) * heads * 128].contiguous()
    qkvg_w = torch.cat([q_w, k_w, v_w, g_w], dim=0).contiguous()
    qkv_w = torch.cat([q_w, k_w, v_w], dim=0).contiguous()
    return dict(q_w=q_w, k_w=k_w, v_w=v_w, g_w=g_w, o_w=o_w, qkvg_w=qkvg_w, qkv_w=qkv_w, q_norm=qw, k_norm=kw)


@pytest.mark.parametrize("world", [1, 2])
@pytest.mark.parametrize("fmt", FULL_KV_FORMATS)
def test_lfm3_full_gqa_fused_vs_unfused_and_oracle(world, fmt):
    """Validate fused Full GQA (qkvg_proj + qkvg_post + gqa_gated) vs unfused baseline and FP64 oracle."""
    layer = 2  # full_attention: active_pairs=32, theta=1e6
    kv_heads = 4 // world
    heads = 16 // world
    rec_bytes = lfm3._gqa_record(kv_heads, fmt)
    cache_dtype = torch.bfloat16 if fmt == "bf16" else torch.uint8
    cache_cols = 2 * kv_heads * 128 if fmt == "bf16" else rec_bytes

    # Compile RoPE tables
    rope_tbl = _prog("rope_tables", lambda: rope.compile_rope_tables_aot(rotary_span=128))
    cos = torch.empty((512, 64), dtype=torch.bfloat16, device="cuda")
    sin = torch.empty((512, 64), dtype=torch.bfloat16, device="cuda")
    rope_tbl.launch(cos, sin, scalars=(512, 1_000_000.0, 1.0, 1.0, 1.0, 1.0))

    # Compile baseline unfused programs
    p_q_proj = _prog(("lin", 2048, heads * 128), lambda: pointwise.compile_bf16_projection_aot(width=2048, outputs=heads * 128))
    p_kv_proj = _prog(("lin", 2048, kv_heads * 128), lambda: pointwise.compile_bf16_projection_aot(width=2048, outputs=kv_heads * 128))
    p_g_proj = _prog(("lin", 2048, heads), lambda: pointwise.compile_bf16_projection_aot(width=2048, outputs=heads))
    p_qnorm = _prog(("anorm", heads), lambda: pointwise.compile_affine_norm_aot(width=128, heads=heads, eps=1e-5, input_dtype=torch.bfloat16, parameter_dtype=torch.bfloat16, round_normalized_before_weight=True))
    p_knorm = _prog(("anorm", kv_heads), lambda: pointwise.compile_affine_norm_aot(width=128, heads=kv_heads, eps=1e-5, input_dtype=torch.bfloat16, parameter_dtype=torch.bfloat16, round_normalized_before_weight=True))
    p_qrot = _prog(("rotary", heads, 32), lambda: lfm3.compile_rotary(heads=heads, active_pairs=32))
    p_krot = _prog(("rotary", kv_heads, 32), lambda: lfm3.compile_rotary(heads=kv_heads, active_pairs=32))
    p_pack = _prog(("pack", kv_heads, fmt), lambda: lfm3.compile_kv_pack(kv_heads=kv_heads, fmt=fmt))
    p_gqa = _prog(("gqa", kv_heads, fmt, 256), lambda: lfm3.compile_gqa(kv_heads=kv_heads, fmt=fmt, max_rows=256, sliding=False))
    p_gate = _prog(("hgate", heads), lambda: pointwise.compile_head_gate_aot(heads=heads, dim=128))

    # Compile new fused programs
    qkvg_out_dim = (heads + 2 * kv_heads) * 128 + heads
    p_qkvg_proj = _prog(("lin", 2048, qkvg_out_dim), lambda: pointwise.compile_bf16_projection_aot(width=2048, outputs=qkvg_out_dim))
    p_qkvg_post = _prog(("qkvg_post", kv_heads, fmt, 32, True), lambda: lfm3.compile_qkv_post(kv_heads=kv_heads, fmt=fmt, active_pairs=32, with_gate=True))
    p_qkv_post = _prog(("qkv_post", kv_heads, fmt, 32, False), lambda: lfm3.compile_qkv_post(kv_heads=kv_heads, fmt=fmt, active_pairs=32, with_gate=False))
    p_gqa_gated = _prog(("gqa_gated", kv_heads, fmt, 256), lambda: lfm3.compile_gqa_gated(kv_heads=kv_heads, fmt=fmt, max_rows=256, sliding=False))

    w = _load_attn_layer_weights(layer, world, rank=0)
    op_norm_w = ckpt_tensor(f"model.layers.{layer}.operator_norm.weight")
    p_rms = _prog("lfm3_rms_norm", lambda: lfm3.compile_rms_norm(width=2048, eps=1e-5))

    # Build a 140-token causal sequence across 3 non-contiguous physical pages [5, 1, 3] + 1 inactive row (pos=-1, slot=-1).
    seq_len = 140
    total_rows = seq_len + 1
    x_raw = real_hidden_rows(total_rows)
    x = torch.empty_like(x_raw)
    p_rms.launch(x_raw, op_norm_w, x, scalars=(total_rows,))

    page_ids = [5, 1, 3]  # 3 pages * 64 = 192 slots (>= 140)
    num_pages = 8
    positions = torch.tensor(list(range(seq_len)) + [-1], dtype=torch.int64, device="cuda")
    slots = torch.tensor(
        [page_ids[t // 64] * 64 + (t % 64) for t in range(seq_len)] + [-1],
        dtype=torch.int64,
        device="cuda",
    )
    pages = torch.tensor(page_ids, dtype=torch.int32, device="cuda").unsqueeze(0).expand(total_rows, -1).contiguous()

    # --- Unfused baseline path ---
    q_u = torch.empty((total_rows, heads * 128), dtype=torch.bfloat16, device="cuda")
    k_u = torch.empty((total_rows, kv_heads * 128), dtype=torch.bfloat16, device="cuda")
    v_u = torch.empty((total_rows, kv_heads * 128), dtype=torch.bfloat16, device="cuda")
    g_u = torch.empty((total_rows, heads), dtype=torch.bfloat16, device="cuda")
    p_q_proj.launch(x, w["q_w"], q_u, scalars=(total_rows,))
    p_kv_proj.launch(x, w["k_w"], k_u, scalars=(total_rows,))
    p_kv_proj.launch(x, w["v_w"], v_u, scalars=(total_rows,))
    p_g_proj.launch(x, w["g_w"], g_u, scalars=(total_rows,))

    qn_u = torch.empty((total_rows, heads, 128), dtype=torch.bfloat16, device="cuda")
    kn_u = torch.empty((total_rows, kv_heads, 128), dtype=torch.bfloat16, device="cuda")
    qr_u = torch.empty_like(qn_u)
    kr_u = torch.empty_like(kn_u)
    p_qnorm.launch(q_u, w["q_norm"], w["q_norm"], cos, sin, positions, qn_u, scalars=(total_rows,))
    p_knorm.launch(k_u, w["k_norm"], w["k_norm"], cos, sin, positions, kn_u, scalars=(total_rows,))
    p_qrot.launch(qn_u, cos, sin, positions, qr_u, scalars=(total_rows,))
    p_krot.launch(kn_u, cos, sin, positions, kr_u, scalars=(total_rows,))

    cache_u = torch.zeros((num_pages * 64, cache_cols), dtype=cache_dtype, device="cuda")
    p_pack.launch(kr_u, v_u, slots, cache_u, scalars=(total_rows,))

    # --- Fused path ---
    qkvg = torch.empty((total_rows, qkvg_out_dim), dtype=torch.bfloat16, device="cuda")
    p_qkvg_proj.launch(x, w["qkvg_w"], qkvg, scalars=(total_rows,))
    q_f = torch.empty((total_rows, heads, 128), dtype=torch.bfloat16, device="cuda")
    g_f = torch.empty((total_rows, heads), dtype=torch.bfloat16, device="cuda")
    cache_f = torch.zeros_like(cache_u)
    p_qkvg_post.launch(qkvg, w["q_norm"], w["k_norm"], cos, sin, positions, slots, q_f, cache_f, g_f, scalars=(total_rows,))

    # Also check with_gate=False variant (lfm3_qkv_post)
    qkv_only = qkvg[:, :-heads].contiguous()
    q_ng = torch.empty_like(q_f)
    cache_ng = torch.zeros_like(cache_u)
    p_qkv_post.launch(qkv_only, w["q_norm"], w["k_norm"], cos, sin, positions, slots, q_ng, cache_ng, scalars=(total_rows,))

    # Also check M=0 safety on fused kernels
    p_qkvg_post.launch(qkvg, w["q_norm"], w["k_norm"], cos, sin, positions, slots, q_f, cache_f, g_f, scalars=(0,))
    torch.cuda.synchronize()

    # Check exact bitwise parity of projection, Q, gate, and KV cache!
    assert_bitwise(qkvg[:, : heads * 128], q_u, f"qkvg_proj Q TP{world} {fmt}")
    assert_bitwise(g_f, g_u, f"qkvg_post gate TP{world} {fmt}")
    assert_bitwise(q_f, qr_u, f"qkvg_post query TP{world} {fmt}")
    assert_bitwise(q_ng, q_f, f"qkv_post query TP{world} {fmt}")
    assert_bitwise(cache_ng, cache_f, f"qkv_post cache TP{world} {fmt}")
    # Check KV cache bytes vs unfused pack:
    if fmt == "fp8":
        # Both compute identical E4M3 quantization; verify bitwise (or exact dequant if shuffle order differs)
        k_f_dec, v_f_dec = _unpack_cache_records(cache_f, slots[:seq_len], kv_heads, fmt)
        k_u_dec, v_u_dec = _unpack_cache_records(cache_u, slots[:seq_len], kv_heads, fmt)
        assert_bitwise(cache_f, cache_u, f"qkvg_post fp8 cache TP{world}")
        assert cosine(k_f_dec, kr_u[:seq_len].cpu()) >= 0.997
        assert cosine(v_f_dec, v_u[:seq_len].reshape(seq_len, kv_heads, 128).cpu()) >= 0.997
    else:
        assert_bitwise(cache_f, cache_u, f"qkvg_post {fmt} cache TP{world}")

    # --- Attention + Gate across splits=(1, 2, 4) ---
    scratch = torch.empty(p_gqa_gated.scratch_bytes(total_rows)["scratch"], dtype=torch.uint8, device="cuda")
    k_dec, v_dec = _unpack_cache_records(cache_f, slots[:seq_len], kv_heads, fmt)
    oracle = _gqa_fp64_oracle(q_f.cpu(), k_dec, v_dec, g_f.cpu(), positions.cpu(), window=0)

    for splits in (1, 2, 4):
        attn_u = torch.empty((total_rows, heads, 128), dtype=torch.bfloat16, device="cuda")
        out_u = torch.empty_like(attn_u)
        out_f = torch.empty_like(attn_u)
        p_gqa.launch(qr_u, cache_u, positions, pages, attn_u, scratch, scalars=(total_rows, 3, splits))
        p_gate.launch(attn_u, g_u, out_u, scalars=(total_rows,))
        p_gqa_gated.launch(q_f, cache_f, positions, pages, g_f, out_f, scratch, scalars=(total_rows, 3, splits))
        # Also verify M=0 safety
        p_gqa_gated.launch(q_f, cache_f, positions, pages, g_f, out_f, scratch, scalars=(0, 3, splits))
        torch.cuda.synchronize()

        assert bool((out_f[seq_len] == 0).all()), "pos=-1 row must output exact zero"
        assert_bitwise(out_f, out_u, f"gqa_gated vs unfused TP{world} {fmt} splits={splits}")
        c = cosine(out_f[:seq_len].cpu(), oracle[:seq_len])
        rl2 = rel_l2(out_f[:seq_len].cpu(), oracle[:seq_len])
        print(f"[Full GQA TP{world} {fmt} splits={splits}] bitwise_vs_unfused=EXACT cos_vs_fp64_oracle={c:.8f} rel_l2={rl2:.3e}")
        assert torch.isfinite(out_f).all() and torch.count_nonzero(out_f[:seq_len]) > 0
        assert c >= 0.9995 and rl2 <= 2e-2


# ---------------------------------------------------------------------------
# 6. Real-Weight Fused vs Unfused SWA (ALL 3 KV formats, TP1 & TP2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("world", [1, 2])
@pytest.mark.parametrize("fmt", SWA_KV_FORMATS)
def test_lfm3_swa_fused_vs_unfused_and_oracle(world, fmt):
    """Validate fused SWA (active_pairs=64, theta=1e4, window=256) with wraparound & rows > ring_rows."""
    layer = 4  # sliding_attention
    kv_heads = 4 // world
    heads = 16 // world
    rec_bytes = lfm3._gqa_record(kv_heads, fmt)
    cache_dtype = torch.bfloat16 if fmt == "bf16" else torch.uint8
    cache_cols = 2 * kv_heads * 128 if fmt == "bf16" else rec_bytes

    rope_tbl = _prog("rope_tables", lambda: rope.compile_rope_tables_aot(rotary_span=128))
    cos = torch.empty((1024, 64), dtype=torch.bfloat16, device="cuda")
    sin = torch.empty((1024, 64), dtype=torch.bfloat16, device="cuda")
    rope_tbl.launch(cos, sin, scalars=(1024, 10_000.0, 1.0, 1.0, 1.0, 1.0))

    qkvg_out_dim = (heads + 2 * kv_heads) * 128 + heads
    p_qkvg_proj = _prog(("lin", 2048, qkvg_out_dim), lambda: pointwise.compile_bf16_projection_aot(width=2048, outputs=qkvg_out_dim))
    p_qkvg_post = _prog(("qkvg_post", kv_heads, fmt, 64, True), lambda: lfm3.compile_qkv_post(kv_heads=kv_heads, fmt=fmt, active_pairs=64, with_gate=True))
    p_swa = _prog(("swa", kv_heads, fmt, 512), lambda: lfm3.compile_gqa(kv_heads=kv_heads, fmt=fmt, max_rows=512, sliding=True))
    p_swa_gated = _prog(("swa_gated", kv_heads, fmt, 512), lambda: lfm3.compile_gqa_gated(kv_heads=kv_heads, fmt=fmt, max_rows=512, sliding=True))
    p_gate = _prog(("hgate", heads), lambda: pointwise.compile_head_gate_aot(heads=heads, dim=128))
    p_rms = _prog("lfm3_rms_norm", lambda: lfm3.compile_rms_norm(width=2048, eps=1e-5))

    w = _load_attn_layer_weights(layer, world, rank=0)
    op_norm_w = ckpt_tensor(f"model.layers.{layer}.operator_norm.weight")

    # Step A: Prefill 300 tokens (exceeds window=256!) with ring_rows=320, then Step B: Decode 12 more tokens
    # wrapping past ring_rows=320 (positions 300..311 -> 300..311, then Step C: 20 more -> wraps across 320!).
    ring_rows = 320
    seq_slot_base = 2 * ring_rows  # non-zero ring slot base
    total_tokens = 340
    x_raw = real_hidden_rows(total_tokens)
    x_all = torch.empty_like(x_raw)
    p_rms.launch(x_raw, op_norm_w, x_all, scalars=(total_tokens,))

    ring_u = torch.zeros((4 * ring_rows, cache_cols), dtype=cache_dtype, device="cuda")
    ring_f = torch.zeros_like(ring_u)

    # Track full unpacked K/V history across all steps for independent FP64 SWA oracle.
    all_k_list, all_v_list = [], []
    step_ranges = [(0, 300), (300, 312), (312, 340)]
    for step_idx, (t0, t1) in enumerate(step_ranges):
        m = t1 - t0
        x_step = x_all[t0:t1].contiguous()
        qkvg = torch.empty((m, qkvg_out_dim), dtype=torch.bfloat16, device="cuda")
        p_qkvg_proj.launch(x_step, w["qkvg_w"], qkvg, scalars=(m,))
        q_step = torch.empty((m, heads, 128), dtype=torch.bfloat16, device="cuda")
        g_step = torch.empty((m, heads), dtype=torch.bfloat16, device="cuda")
        kv_step = torch.empty((m, cache_cols), dtype=cache_dtype, device="cuda")
        pos = torch.arange(t0, t1, dtype=torch.int64, device="cuda")
        step_slots = torch.arange(m, dtype=torch.int64, device="cuda")
        p_qkvg_post.launch(qkvg, w["q_norm"], w["k_norm"], cos, sin, pos, step_slots, q_step, kv_step, g_step, scalars=(m,))

        ring_slots = torch.tensor([seq_slot_base + (p % ring_rows) for p in range(t0, t1)], dtype=torch.int64, device="cuda")
        first = torch.zeros((m,), dtype=torch.int32, device="cuda")

        # Baseline unfused SWA + HeadGate
        attn_u = torch.empty_like(q_step)
        out_u = torch.empty_like(q_step)
        p_swa.launch(q_step, kv_step, ring_u, pos, ring_slots, first, attn_u, scalars=(m, ring_rows))
        p_gate.launch(attn_u, g_step, out_u, scalars=(m,))

        # Fused SWA gated
        out_f = torch.empty_like(q_step)
        p_swa_gated.launch(q_step, kv_step, ring_f, pos, ring_slots, first, g_step, out_f, scalars=(m, ring_rows))
        p_swa_gated.launch(q_step, kv_step, ring_f, pos, ring_slots, first, g_step, out_f, scalars=(0, ring_rows))
        torch.cuda.synchronize()

        assert_bitwise(out_f, out_u, f"swa_gated vs unfused TP{world} {fmt} step={step_idx}")
        assert_bitwise(ring_f, ring_u, f"swa_gated ring commit TP{world} {fmt} step={step_idx}")

        k_dec, v_dec = _unpack_cache_records(kv_step, step_slots, kv_heads, fmt)
        all_k_list.append(k_dec)
        all_v_list.append(v_dec)
        k_hist = torch.cat(all_k_list, dim=0)
        v_hist = torch.cat(all_v_list, dim=0)
        oracle = _gqa_fp64_oracle(q_step.cpu(), k_hist, v_hist, g_step.cpu(), pos.cpu(), window=256)
        c = cosine(out_f.cpu(), oracle)
        rl2 = rel_l2(out_f.cpu(), oracle)
        print(f"[SWA TP{world} {fmt} step={step_idx} pos={t0}..{t1-1}] bitwise_vs_unfused=EXACT cos_vs_fp64_oracle={c:.8f} rel_l2={rl2:.3e}")
        assert c >= 0.9995 and rl2 <= 2e-2

    # Step D: Verify runtime ring_rows overwrite-suppression when rows > ring_rows (m=400, ring_rows=320)
    # on fused lfm3_swa_gated!
    m_over = 400
    x_over = torch.empty((m_over, 2048), dtype=torch.bfloat16, device="cuda")
    p_rms.launch(real_hidden_rows(m_over), op_norm_w, x_over, scalars=(m_over,))
    qkvg = torch.empty((m_over, qkvg_out_dim), dtype=torch.bfloat16, device="cuda")
    p_qkvg_proj.launch(x_over, w["qkvg_w"], qkvg, scalars=(m_over,))
    q_over = torch.empty((m_over, heads, 128), dtype=torch.bfloat16, device="cuda")
    g_over = torch.empty((m_over, heads), dtype=torch.bfloat16, device="cuda")
    kv_over = torch.empty((m_over, cache_cols), dtype=cache_dtype, device="cuda")
    pos_over = torch.arange(m_over, dtype=torch.int64, device="cuda")
    step_slots_over = torch.arange(m_over, dtype=torch.int64, device="cuda")
    p_qkvg_post.launch(qkvg, w["q_norm"], w["k_norm"], cos, sin, pos_over, step_slots_over, q_over, kv_over, g_over, scalars=(m_over,))

    ring_over = torch.zeros((ring_rows, cache_cols), dtype=cache_dtype, device="cuda")
    ring_slots_over = torch.tensor([p % ring_rows for p in range(m_over)], dtype=torch.int64, device="cuda")
    first_over = torch.zeros((m_over,), dtype=torch.int32, device="cuda")
    out_over = torch.empty_like(q_over)
    p_swa_gated.launch(q_over, kv_over, ring_over, pos_over, ring_slots_over, first_over, g_over, out_over, scalars=(m_over, ring_rows))
    torch.cuda.synchronize()
    # Ring slots 0..79 must hold tokens 320..399 (NOT clobbered by tokens 0..79!)
    assert_bitwise(ring_over[: m_over - ring_rows], kv_over[ring_rows:m_over], f"swa_gated rows>ring_rows wrap TP{world} {fmt}")
    assert_bitwise(ring_over[m_over - ring_rows :], kv_over[m_over - ring_rows : ring_rows], f"swa_gated rows>ring_rows tail TP{world} {fmt}")


# ---------------------------------------------------------------------------
# 7. Big-PID 64-Bit Addressing Past 2^31 / stride (Real >2.2 GiB GPU Pools)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", FULL_KV_FORMATS)
def test_lfm3_big_pid_full_gqa(fmt):
    """Park live KV pages & slots past 2^31 / stride in a real >2.2 GiB pool; assert bitwise parity."""
    kv_heads = 4
    heads = 16
    rec_bytes = lfm3._gqa_record(kv_heads, fmt)
    page_rows = 64
    page_bytes = page_rows * rec_bytes
    # Place 2 live pages strictly past 2^31 bytes!
    min_pages = (2**31 // page_bytes) + 4
    big_p0 = min_pages - 3
    big_p1 = min_pages - 1
    assert big_p0 * page_bytes > 2**31 - 1

    cache_dtype = torch.bfloat16 if fmt == "bf16" else torch.uint8
    cache_cols = 2 * kv_heads * 128 if fmt == "bf16" else rec_bytes

    p_qkvg_post = _prog(("qkvg_post", kv_heads, fmt, 32, True), lambda: lfm3.compile_qkv_post(kv_heads=kv_heads, fmt=fmt, active_pairs=32, with_gate=True))
    p_gqa_gated = _prog(("gqa_gated", kv_heads, fmt, 256), lambda: lfm3.compile_gqa_gated(kv_heads=kv_heads, fmt=fmt, max_rows=256, sliding=False))
    p_qkvg_proj = _prog(("lin", 2048, 3088), lambda: pointwise.compile_bf16_projection_aot(width=2048, outputs=3088))
    rope_tbl = _prog("rope_tables", lambda: rope.compile_rope_tables_aot(rotary_span=128))

    cos = torch.empty((128, 64), dtype=torch.bfloat16, device="cuda")
    sin = torch.empty((128, 64), dtype=torch.bfloat16, device="cuda")
    rope_tbl.launch(cos, sin, scalars=(128, 1_000_000.0, 1.0, 1.0, 1.0, 1.0))

    w = _load_attn_layer_weights(2, 1, 0)
    rows = 80  # spans 2 pages
    x = real_hidden_rows(rows)
    qkvg = torch.empty((rows, 3088), dtype=torch.bfloat16, device="cuda")
    p_qkvg_proj.launch(x, w["qkvg_w"], qkvg, scalars=(rows,))
    pos = torch.arange(rows, dtype=torch.int64, device="cuda")

    # Low-PID reference run
    low_slots = torch.tensor([(0 if t < 64 else 1) * 64 + (t % 64) for t in range(rows)], dtype=torch.int64, device="cuda")
    low_pages = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda").expand(rows, -1).contiguous()
    low_cache = torch.empty((2 * 64, cache_cols), dtype=cache_dtype, device="cuda")
    q_low = torch.empty((rows, heads, 128), dtype=torch.bfloat16, device="cuda")
    g_low = torch.empty((rows, heads), dtype=torch.bfloat16, device="cuda")
    out_low = torch.empty_like(q_low)
    scratch = torch.empty(p_gqa_gated.scratch_bytes(rows)["scratch"], dtype=torch.uint8, device="cuda")
    p_qkvg_post.launch(qkvg, w["q_norm"], w["k_norm"], cos, sin, pos, low_slots, q_low, low_cache, g_low, scalars=(rows,))
    p_gqa_gated.launch(q_low, low_cache, pos, low_pages, g_low, out_low, scratch, scalars=(rows, 2, 2))

    # Big-PID run (>2.15 GiB uninitialized pool, live pages parked at tail past 2^31 bytes)
    big_cache = torch.empty((min_pages * 64, cache_cols), dtype=cache_dtype, device="cuda")
    try:
        big_slots = torch.tensor([(big_p0 if t < 64 else big_p1) * 64 + (t % 64) for t in range(rows)], dtype=torch.int64, device="cuda")
        big_pages = torch.tensor([[big_p0, big_p1]], dtype=torch.int32, device="cuda").expand(rows, -1).contiguous()
        q_big = torch.empty_like(q_low)
        g_big = torch.empty_like(g_low)
        out_big = torch.empty_like(out_low)
        p_qkvg_post.launch(qkvg, w["q_norm"], w["k_norm"], cos, sin, pos, big_slots, q_big, big_cache, g_big, scalars=(rows,))
        p_gqa_gated.launch(q_big, big_cache, pos, big_pages, g_big, out_big, scratch, scalars=(rows, 2, 2))
        torch.cuda.synchronize()
        assert_bitwise(out_big, out_low, f"big_pid full_gqa {fmt} (page={big_p0}, byte_off={big_p0*page_bytes})")
        print(f"[Big-PID Full GQA {fmt}] pool={min_pages*page_bytes/1e9:.2f}GB big_p0={big_p0} byte_off={big_p0*page_bytes} EXACT")
    finally:
        del big_cache
        gc.collect()
        torch.cuda.empty_cache()


@pytest.mark.parametrize("fmt", SWA_KV_FORMATS)
def test_lfm3_big_pid_swa(fmt):
    """Park SWA ring slots past 2^31 / record_bytes in a real >2.2 GiB pool; assert bitwise parity."""
    kv_heads = 4
    heads = 16
    rec_bytes = lfm3._gqa_record(kv_heads, fmt)
    ring_rows = 320
    # Ensure ring base byte offset > 2^31
    num_rings = (2**31 // (ring_rows * rec_bytes)) + 3
    big_base = (num_rings - 1) * ring_rows
    assert big_base * rec_bytes > 2**31 - 1

    cache_dtype = torch.bfloat16 if fmt == "bf16" else torch.uint8
    cache_cols = 2 * kv_heads * 128 if fmt == "bf16" else rec_bytes
    p_qkvg_post = _prog(("qkvg_post", kv_heads, fmt, 64, True), lambda: lfm3.compile_qkv_post(kv_heads=kv_heads, fmt=fmt, active_pairs=64, with_gate=True))
    p_swa_gated = _prog(("swa_gated", kv_heads, fmt, 512), lambda: lfm3.compile_gqa_gated(kv_heads=kv_heads, fmt=fmt, max_rows=512, sliding=True))
    p_qkvg_proj = _prog(("lin", 2048, 3088), lambda: pointwise.compile_bf16_projection_aot(width=2048, outputs=3088))
    rope_tbl = _prog("rope_tables", lambda: rope.compile_rope_tables_aot(rotary_span=128))

    cos = torch.empty((128, 64), dtype=torch.bfloat16, device="cuda")
    sin = torch.empty((128, 64), dtype=torch.bfloat16, device="cuda")
    rope_tbl.launch(cos, sin, scalars=(128, 10_000.0, 1.0, 1.0, 1.0, 1.0))

    w = _load_attn_layer_weights(4, 1, 0)
    x = real_hidden_rows(40)
    qkvg = torch.empty((40, 3088), dtype=torch.bfloat16, device="cuda")
    p_qkvg_proj.launch(x, w["qkvg_w"], qkvg, scalars=(40,))

    # Step 1 (prefill 32 tokens) commits into ring; Step 2 (decode 8 tokens) reads from ring past 2^31!
    q = torch.empty((40, heads, 128), dtype=torch.bfloat16, device="cuda")
    g = torch.empty((40, heads), dtype=torch.bfloat16, device="cuda")
    kv = torch.empty((40, cache_cols), dtype=cache_dtype, device="cuda")
    pos_all = torch.arange(40, dtype=torch.int64, device="cuda")
    step_slots = torch.arange(40, dtype=torch.int64, device="cuda")
    p_qkvg_post.launch(qkvg, w["q_norm"], w["k_norm"], cos, sin, pos_all, step_slots, q, kv, g, scalars=(40,))

    def run_swa(ring, base_slot):
        out1 = torch.empty((32, heads, 128), dtype=torch.bfloat16, device="cuda")
        out2 = torch.empty((8, heads, 128), dtype=torch.bfloat16, device="cuda")
        rs1 = torch.arange(base_slot, base_slot + 32, dtype=torch.int64, device="cuda")
        rs2 = torch.arange(base_slot + 32, base_slot + 40, dtype=torch.int64, device="cuda")
        f1 = torch.zeros((32,), dtype=torch.int32, device="cuda")
        f2 = torch.zeros((8,), dtype=torch.int32, device="cuda")
        p_swa_gated.launch(q[:32].contiguous(), kv[:32].contiguous(), ring, pos_all[:32].contiguous(), rs1, f1, g[:32].contiguous(), out1, scalars=(32, ring_rows))
        p_swa_gated.launch(q[32:].contiguous(), kv[32:].contiguous(), ring, pos_all[32:].contiguous(), rs2, f2, g[32:].contiguous(), out2, scalars=(8, ring_rows))
        return out2

    low_ring = torch.empty((ring_rows, cache_cols), dtype=cache_dtype, device="cuda")
    out_low = run_swa(low_ring, 0)

    big_ring = torch.empty((num_rings * ring_rows, cache_cols), dtype=cache_dtype, device="cuda")
    try:
        out_big = run_swa(big_ring, big_base)
        torch.cuda.synchronize()
        assert_bitwise(out_big, out_low, f"big_pid swa {fmt} (base_slot={big_base}, byte_off={big_base*rec_bytes})")
        print(f"[Big-PID SWA {fmt}] pool={num_rings*ring_rows*rec_bytes/1e9:.2f}GB big_base={big_base} byte_off={big_base*rec_bytes} EXACT")
    finally:
        del big_ring
        gc.collect()
        torch.cuda.empty_cache()


def test_lfm3_big_pid_short_conv():
    """Park ShortConv history slot past 2^31 bytes in a real >2.2 GiB pool; assert bitwise parity."""
    channels = 2048
    stride = 7 * channels  # BF16 elements = 14336 (28672 bytes)
    num_slots = (2**31 // (stride * 2)) + 16
    big_slot = num_slots - 3
    assert big_slot * stride * 2 > 2**31 - 1

    prog = _prog(("conv", 1, 4096), lambda: lfm3.compile_short_conv(channels=channels, max_rows=4096))
    in_proj_w = ckpt_tensor("model.layers.0.conv.in_proj.weight")
    cw = ckpt_tensor("model.layers.0.conv.conv.weight").squeeze(1).contiguous()
    x = real_hidden_rows(16)
    proj = (x.float() @ in_proj_w.float().T).bfloat16().contiguous()

    def run_conv(hist, slot_id):
        out1 = torch.empty((10, channels), dtype=torch.bfloat16, device="cuda")
        out2 = torch.empty((6, channels), dtype=torch.bfloat16, device="cuda")
        f1 = torch.zeros((10,), dtype=torch.int32, device="cuda")
        s1 = torch.full((10,), slot_id, dtype=torch.int32, device="cuda")
        f2 = torch.zeros((6,), dtype=torch.int32, device="cuda")
        s2 = torch.full((6,), slot_id, dtype=torch.int32, device="cuda")
        prog.launch(proj[:10].contiguous(), cw, hist, f1, s1, out1, scalars=(10, stride))
        prog.launch(proj[10:].contiguous(), cw, hist, f2, s2, out2, scalars=(6, stride))
        return out2

    low_hist = torch.zeros((4, 7, channels), dtype=torch.bfloat16, device="cuda")
    out_low = run_conv(low_hist, 1)

    big_hist = torch.empty((num_slots, 7, channels), dtype=torch.bfloat16, device="cuda")
    try:
        big_hist[big_slot].zero_()
        out_big = run_conv(big_hist, big_slot)
        torch.cuda.synchronize()
        assert_bitwise(out_big, out_low, f"big_pid short_conv (slot={big_slot}, byte_off={big_slot*stride*2})")
        print(f"[Big-PID ShortConv] pool={num_slots*stride*2/1e9:.2f}GB big_slot={big_slot} byte_off={big_slot*stride*2} EXACT")
    finally:
        del big_hist
        gc.collect()
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 8. CUDA Graph Capture/Replay, Frozen Resolution, Zero Alloc, spec==decode
# ---------------------------------------------------------------------------


def test_lfm3_cuda_graphs_frozen_resolution_and_spec_decode_invariance():
    """Prove CUDA graph capture/replay, zero recompiles, zero replay allocs, and bitwise M=1,4,16,64 invariance."""
    live_counts = (1, 4, 16, 64)
    # 1. Precompile every operator BEFORE freezing kernel resolution.
    g1 = GEOMETRIES["lfm3_dense_nvfp4"].with_tp(1)
    p_ffn = _prog(("ffn", 1, 64), lambda: compile_fp8_moe_aot(g1, route="stream", max_rows=64, wire=False))
    p_conv = _prog(("conv", 1, 64), lambda: lfm3.compile_short_conv(channels=2048, max_rows=64))
    p_rms = _prog("lfm3_rms_norm", lambda: lfm3.compile_rms_norm(width=2048, eps=1e-5))
    p_post = _prog("lfm3_post_norm_residual", lambda: lfm3.compile_post_norm_residual(width=2048, eps=1e-5))
    p_sand = _prog("lfm3_sandwich", lambda: lfm3.compile_post_norm_residual_pre_norm(width=2048, eps=1e-5))
    p_qkvg = _prog(("lin", 2048, 3088), lambda: pointwise.compile_bf16_projection_aot(width=2048, outputs=3088))
    p_rope = _prog("rope_tables", lambda: rope.compile_rope_tables_aot(rotary_span=128))
    p_qkvg_full = {f: _prog(("qkvg_post", 4, f, 32, True), lambda f=f: lfm3.compile_qkv_post(kv_heads=4, fmt=f, active_pairs=32, with_gate=True)) for f in FULL_KV_FORMATS}
    p_gqa_full = {f: _prog(("gqa_gated", 4, f, 64), lambda f=f: lfm3.compile_gqa_gated(kv_heads=4, fmt=f, max_rows=64, sliding=False)) for f in FULL_KV_FORMATS}
    p_qkvg_swa = {f: _prog(("qkvg_post", 4, f, 64, True), lambda f=f: lfm3.compile_qkv_post(kv_heads=4, fmt=f, active_pairs=64, with_gate=True)) for f in SWA_KV_FORMATS}
    p_swa = {f: _prog(("swa_gated", 4, f, 64), lambda f=f: lfm3.compile_gqa_gated(kv_heads=4, fmt=f, max_rows=64, sliding=True)) for f in SWA_KV_FORMATS}

    # Prepare static real weights & pre-allocated buffers.
    w_ffn = _pack_lfm3_ffn_weights(0, 1, 0)
    w_attn_full = _load_attn_layer_weights(2, 1, 0)
    w_attn_swa = _load_attn_layer_weights(4, 1, 0)
    pw = ckpt_tensor("model.layers.2.post_operator_norm.weight")
    prew = ckpt_tensor("model.layers.2.ffn_norm.weight")
    conv_w = ckpt_tensor("model.layers.0.conv.conv.weight").squeeze(1).contiguous()
    in_proj_w = ckpt_tensor("model.layers.0.conv.in_proj.weight")

    cos_full = torch.empty((256, 64), dtype=torch.bfloat16, device="cuda")
    sin_full = torch.empty((256, 64), dtype=torch.bfloat16, device="cuda")
    p_rope.launch(cos_full, sin_full, scalars=(256, 1_000_000.0, 1.0, 1.0, 1.0, 1.0))
    cos_swa = torch.empty((256, 64), dtype=torch.bfloat16, device="cuda")
    sin_swa = torch.empty((256, 64), dtype=torch.bfloat16, device="cuda")
    p_rope.launch(cos_swa, sin_swa, scalars=(256, 10_000.0, 1.0, 1.0, 1.0, 1.0))

    x_base = real_hidden_rows(64)
    x_mut = (x_base.float() * 0.8 + 0.05).bfloat16().contiguous()
    branch_base = (x_base.float() * 0.5 - 0.03).bfloat16().contiguous()
    branch_mut = (x_base.float() * -0.4 + 0.02).bfloat16().contiguous()
    proj_conv_base = (x_base.float() @ in_proj_w.float().T).bfloat16().contiguous()
    proj_conv_mut = (x_mut.float() @ in_proj_w.float().T).bfloat16().contiguous()

    # Pre-allocated fixed buffers (reused across all live counts & graph replays).
    x_buf = x_base.clone()
    branch_buf = branch_base.clone()
    ids_buf = torch.zeros((64, 1), dtype=torch.int32, device="cuda")
    wts_buf = torch.ones((64, 1), dtype=torch.float32, device="cuda")
    ffn_out = torch.empty_like(x_buf)
    ffn_sc = torch.empty(fp8_moe_scratch_bytes(g1, "stream", 64, False), dtype=torch.uint8, device="cuda")

    rms_out = torch.empty_like(x_buf)
    post_out = torch.empty_like(x_buf)
    sand_h_out = torch.empty_like(x_buf)
    sand_n_out = torch.empty_like(x_buf)

    conv_proj_buf = proj_conv_base.clone()
    conv_hist_init = torch.zeros((64, 7, 2048), dtype=torch.bfloat16, device="cuda")
    conv_hist = conv_hist_init.clone()
    conv_first = torch.arange(64, dtype=torch.int32, device="cuda")  # 64 independent decode seqs
    conv_slots = torch.arange(64, dtype=torch.int32, device="cuda")
    conv_out = torch.empty_like(x_buf)

    qkvg_buf = torch.empty((64, 3088), dtype=torch.bfloat16, device="cuda")
    q_buf = torch.empty((64, 16, 128), dtype=torch.bfloat16, device="cuda")
    g_buf = torch.empty((64, 16), dtype=torch.bfloat16, device="cuda")
    attn_out = torch.empty_like(q_buf)
    gqa_sc = torch.empty(p_gqa_full["bf16"].scratch_bytes(64)["scratch"], dtype=torch.uint8, device="cuda")

    # Pre-populate 16 tokens of KV prefix per format so every live row attends a real 17-token context!
    prefix_len = 16
    prefix_x = real_hidden_rows(prefix_len)
    prefix_qkvg = torch.empty((prefix_len, 3088), dtype=torch.bfloat16, device="cuda")
    prefix_pos = torch.arange(prefix_len, dtype=torch.int64, device="cuda")
    prefix_slots = torch.arange(prefix_len, dtype=torch.int64, device="cuda")

    full_caches = {}
    for fmt in FULL_KV_FORMATS:
        rec = lfm3._gqa_record(4, fmt)
        dt = torch.bfloat16 if fmt == "bf16" else torch.uint8
        cols = 2 * 4 * 128 if fmt == "bf16" else rec
        c = torch.zeros((256, cols), dtype=dt, device="cuda")
        p_qkvg.launch(prefix_x, w_attn_full["qkvg_w"], prefix_qkvg, scalars=(prefix_len,))
        p_qkvg_full[fmt].launch(prefix_qkvg, w_attn_full["q_norm"], w_attn_full["k_norm"], cos_full, sin_full, prefix_pos, prefix_slots, q_buf, c, g_buf, scalars=(prefix_len,))
        full_caches[fmt] = c

    swa_rings = {}
    swa_steps = {}
    ring_rows = 320
    for fmt in SWA_KV_FORMATS:
        rec = lfm3._gqa_record(4, fmt)
        dt = torch.bfloat16 if fmt == "bf16" else torch.uint8
        cols = 2 * 4 * 128 if fmt == "bf16" else rec
        ring = torch.zeros((ring_rows, cols), dtype=dt, device="cuda")
        step = torch.zeros((64, cols), dtype=dt, device="cuda")
        p_qkvg.launch(prefix_x, w_attn_swa["qkvg_w"], prefix_qkvg, scalars=(prefix_len,))
        p_qkvg_swa[fmt].launch(prefix_qkvg, w_attn_swa["q_norm"], w_attn_swa["k_norm"], cos_swa, sin_swa, prefix_pos, prefix_slots, q_buf, ring, g_buf, scalars=(prefix_len,))
        swa_rings[fmt] = ring
        swa_steps[fmt] = step

    # Verify positions: speculative verify rows 0..M-1 at positions 16..16+M-1 sharing page 0!
    ver_pos = torch.arange(prefix_len, prefix_len + 64, dtype=torch.int64, device="cuda")
    ver_slots = torch.arange(prefix_len, prefix_len + 64, dtype=torch.int64, device="cuda")
    ver_pages = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda").expand(64, -1).contiguous()
    ver_first = torch.zeros((64,), dtype=torch.int32, device="cuda")
    ver_step_slots = torch.arange(64, dtype=torch.int64, device="cuda")
    torch.cuda.synchronize()

    # 2. Freeze kernel resolution and verify graph capture/replay, zero allocs, and spec==decode!
    with kernel_resolution_guard("LFM3 SM120 graph replay and spec==decode"):
        # Reference outputs at M=64 (mutated inputs) for spec==decode prefix comparison.
        ref_at_64 = {}
        for m in reversed(live_counts):  # capture 64 first, then 16, 4, 1
            # --- FFN + Norms + ShortConv ---
            def run_core(rows=m):
                p_rms.launch(x_buf, pw, rms_out, scalars=(rows,))
                p_post.launch(x_buf, branch_buf, pw, post_out, scalars=(rows,))
                p_sand.launch(x_buf, branch_buf, pw, prew, sand_h_out, sand_n_out, scalars=(rows,))
                p_ffn.launch(x_buf, ids_buf, wts_buf, *w_ffn, ffn_out, ffn_sc, scalars=(rows,))
                p_conv.launch(conv_proj_buf, conv_w, conv_hist, conv_first, conv_slots, conv_out, scalars=(rows, 7 * 2048))

            # Warmup launch on current stream before capture
            conv_hist.copy_(conv_hist_init)
            run_core()
            torch.cuda.synchronize()

            g_core = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_core):
                run_core()

            # Mutate inputs, run eager vs graph replay, verify 0 replay allocs!
            x_buf.copy_(x_mut)
            branch_buf.copy_(branch_mut)
            conv_proj_buf.copy_(proj_conv_mut)
            conv_hist.copy_(conv_hist_init)
            run_core()
            torch.cuda.synchronize()
            eager_core = (
                rms_out[:m].clone(),
                post_out[:m].clone(),
                sand_h_out[:m].clone(),
                sand_n_out[:m].clone(),
                ffn_out[:m].clone(),
                conv_out[:m].clone(),
            )

            conv_hist.copy_(conv_hist_init)
            rms_out.zero_()
            post_out.zero_()
            sand_h_out.zero_()
            sand_n_out.zero_()
            ffn_out.zero_()
            conv_out.zero_()
            mem_before = torch.cuda.memory_allocated()
            g_core.replay()
            torch.cuda.synchronize()
            mem_after = torch.cuda.memory_allocated()
            assert mem_after == mem_before, f"replay allocated {mem_after - mem_before} bytes"

            replayed = (rms_out[:m], post_out[:m], sand_h_out[:m], sand_n_out[:m], ffn_out[:m], conv_out[:m])
            names = ("rms", "post_res", "sand_h", "sand_n", "ffn", "conv")
            for nm, rep, eag in zip(names, replayed, eager_core):
                assert_bitwise(rep, eag, f"graph==eager {nm} M={m}")
                if m == 64:
                    ref_at_64[nm] = rep.clone()
                else:
                    assert_bitwise(rep, ref_at_64[nm][:m], f"spec==decode {nm} M={m} vs M=64")

            # --- Full GQA (all 5 KV formats) ---
            for fmt in FULL_KV_FORMATS:
                cache = full_caches[fmt]

                def run_full(rows=m, f=fmt, c=cache):
                    p_qkvg.launch(x_buf, w_attn_full["qkvg_w"], qkvg_buf, scalars=(rows,))
                    p_qkvg_full[f].launch(qkvg_buf, w_attn_full["q_norm"], w_attn_full["k_norm"], cos_full, sin_full, ver_pos, ver_slots, q_buf, c, g_buf, scalars=(rows,))
                    p_gqa_full[f].launch(q_buf, c, ver_pos, ver_pages, g_buf, attn_out, gqa_sc, scalars=(rows, 2, 1))

                run_full()
                torch.cuda.synchronize()
                g_full = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_full):
                    run_full()

                x_buf.copy_(x_mut)
                run_full()
                torch.cuda.synchronize()
                eager_attn = attn_out[:m].clone()

                attn_out.zero_()
                mem_before = torch.cuda.memory_allocated()
                g_full.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_allocated() == mem_before
                assert_bitwise(attn_out[:m], eager_attn, f"graph==eager full_gqa_{fmt} M={m}")
                kname = f"full_{fmt}"
                if m == 64:
                    ref_at_64[kname] = attn_out[:m].clone()
                else:
                    assert_bitwise(attn_out[:m], ref_at_64[kname][:m], f"spec==decode full_gqa_{fmt} M={m} vs M=64")

            # --- SWA (all 3 KV formats) ---
            for fmt in SWA_KV_FORMATS:
                ring = swa_rings[fmt]
                step = swa_steps[fmt]
                ring_backup = ring.clone()

                def run_swa(rows=m, f=fmt, r=ring, s=step):
                    p_qkvg.launch(x_buf, w_attn_swa["qkvg_w"], qkvg_buf, scalars=(rows,))
                    p_qkvg_swa[f].launch(qkvg_buf, w_attn_swa["q_norm"], w_attn_swa["k_norm"], cos_swa, sin_swa, ver_pos, ver_step_slots, q_buf, s, g_buf, scalars=(rows,))
                    p_swa[f].launch(q_buf, s, r, ver_pos, ver_slots, ver_first, g_buf, attn_out, scalars=(rows, ring_rows))

                ring.copy_(ring_backup)
                run_swa()
                torch.cuda.synchronize()
                g_swa = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_swa):
                    run_swa()

                x_buf.copy_(x_mut)
                ring.copy_(ring_backup)
                run_swa()
                torch.cuda.synchronize()
                eager_swa = attn_out[:m].clone()

                ring.copy_(ring_backup)
                attn_out.zero_()
                mem_before = torch.cuda.memory_allocated()
                g_swa.replay()
                torch.cuda.synchronize()
                assert torch.cuda.memory_allocated() == mem_before
                assert_bitwise(attn_out[:m], eager_swa, f"graph==eager swa_{fmt} M={m}")
                kname = f"swa_{fmt}"
                if m == 64:
                    ref_at_64[kname] = attn_out[:m].clone()
                else:
                    assert_bitwise(attn_out[:m], ref_at_64[kname][:m], f"spec==decode swa_{fmt} M={m} vs M=64")
                ring.copy_(ring_backup)
    print("\n[CUDA Graphs + Frozen Resolution + spec==decode M=1,4,16,64] ALL PASS (0 recompiles, 0 replay allocs, bitwise exact)")
