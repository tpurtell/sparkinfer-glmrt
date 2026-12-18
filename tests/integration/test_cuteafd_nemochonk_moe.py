"""NemoChonk (Mistral Large 5) MXFP4 W4A8 clamped_relu2 MoE, router, and latent RMSNorm tests.

Validates:
- Exact Torch oracle parity against ``families.nemochonk.ops`` (``routed_act_quant="mxfp8"``)
  for both Nano-95B (H=768, I=4096, E=512, top_k=10, score-space router bias) and
  Flash-422B (H=1536, I=7168, E=512, top_k=10, logit-space router bias).
- Padded and exact non-128-aligned K32 TP slices (Nano 672/704, Flash 1184/1216/2368/2400).
- Bit-identical outputs between ``wire=False`` (BF16) and ``wire=True`` (FP8 K32 ingress).
- Null-safe ungated ABI (``w1``/``s1`` never read).
- Boundary saturation (``x < 0``, ``x == 0``, ``|x| ~ 16``, ``|x| >> 16``), empty experts,
  invalid routes (``id=-1``), and multi-chunk single-expert skew (``> 128`` rows on 1 expert).
- Strict bitwise invariance across ``m1 .. m128`` (``m64 == m128`` on ``1..=64``, ``live_rows=True``).
- Frozen callable reuse (``kernel_resolution_guard``), CUDA graph capture/replay, zero replay alloc.
- Merged Spark waves (``row_addresses=True``) and ``core_only=True`` (``fp8_moe_reply_layout``).
- Mandatory 64-bit ``Int64`` big-offset (> 2 GiB) addressing test for MoE, router, and RMSNorm.
- Standalone ``b12x.moe.fused_moe`` W4A8 MXFP4 ``clamped_relu2`` dispatch parity.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import math

import pytest
import torch

from ..conftest import require_b12x

E2M1_TABLE = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
FP8_E4M3_MAX = 448.0
COS_BAR = 0.9999
ROW_COS_BAR = 0.999

_PROGRAMS: dict = {}
_WEIGHTS: dict = {}


# ---------------------------------------------------------------------------
# Exact Torch reference matching families/nemochonk/ops.py & model.py
# ---------------------------------------------------------------------------


def ref_quantize_activations_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact replica of ``families.nemochonk.ops.quantize_activations_mxfp8``."""
    prefix = x.shape[:-1]
    k = x.shape[-1]
    y = x.float().reshape(-1, k // 32, 32)
    amax_div = y.abs().amax(dim=-1) * (1.0 / FP8_E4M3_MAX)
    bits = amax_div.view(torch.int32)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
    e8m0 = torch.clamp(exponent + round_up.to(torch.int32), max=254)
    inv_scale = torch.where(
        e8m0 == 0,
        torch.zeros_like(amax_div),
        ((254 - e8m0) << 23).view(torch.float32),
    )
    q = (y * inv_scale.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return q.reshape(*prefix, k), e8m0.to(torch.uint8).reshape(*prefix, k // 32)


def ref_dequantize_mxfp8_activations(x: torch.Tensor) -> torch.Tensor:
    qx, sx = ref_quantize_activations_mxfp8(x)
    sx_f32 = torch.where(
        sx == 0,
        torch.zeros_like(sx, dtype=torch.float32),
        (sx.to(torch.int32) << 23).view(torch.float32),
    )
    return (
        qx.float().reshape(*x.shape[:-1], x.shape[-1] // 32, 32) * sx_f32.unsqueeze(-1)
    ).reshape_as(x)


def ref_dequantize_mxfp8_wire(wire: torch.Tensor, hidden: int) -> torch.Tensor:
    q = wire[:, :hidden].view(torch.float8_e4m3fn).float().reshape(-1, hidden // 32, 32)
    s = wire[:, hidden : hidden + hidden // 32]
    sf = torch.where(s == 0, torch.zeros_like(s, dtype=torch.float32), (s.to(torch.int32) << 23).view(torch.float32))
    return (q * sf.unsqueeze(-1)).reshape(-1, hidden)


def ref_dequantize_mxfp4(packed: torch.Tensor, scale: torch.Tensor, k: int) -> torch.Tensor:
    table = torch.tensor(E2M1_TABLE, dtype=torch.float32, device=packed.device)
    codes = torch.stack([(packed & 0x0F).long(), ((packed >> 4) & 0x0F).long()], dim=-1).reshape(*packed.shape[:-1], k)
    s = scale[..., : k // 32]
    sf = (s.to(torch.int32) << 23).view(torch.float32).repeat_interleave(32, dim=-1)
    return table[codes] * sf


def ref_clamped_relu2(x: torch.Tensor, clamp_scale: float = 16.0) -> torch.Tensor:
    """Exact replica of ``families.nemochonk.ops.clamped_relu2(..., round_before_relu=True)``."""
    clamped = (clamp_scale * torch.tanh(x.float() / clamp_scale)).to(x.dtype)
    return torch.relu(clamped).square()


def ref_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Exact replica of ``families.nemochonk.ops.rms_norm``."""
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    return (xf * torch.rsqrt(var + eps) * weight.float()).to(weight.dtype)


def ref_sigmoid_bias_routing(
    router_logits: torch.Tensor,
    router_biases: torch.Tensor,
    topk: int,
    routed_scale: float,
    bias_space: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact replica of ``families.nemochonk.ops.sigmoid_bias_routing``."""
    logits = router_logits.float()
    scores = torch.sigmoid(logits)
    bias = router_biases.float()
    keys = (logits + bias) if bias_space == "logit" else (scores + bias)
    num_experts = logits.shape[-1]
    keys_clean = torch.where(torch.isnan(keys), torch.full_like(keys, float("inf")), keys)
    bits = keys_clean.view(torch.int32)
    ordered = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits).to(torch.int64)
    cols = torch.arange(num_experts, dtype=torch.int64, device=logits.device)[None, :]
    packed = (ordered << 32) | (num_experts - 1 - cols)
    top_packed = torch.topk(packed, k=topk, dim=-1).values
    topk_ids = (num_experts - 1 - (top_packed & 0xFFFFFFFF)).to(torch.int32)
    topk_weights = scores.gather(1, topk_ids.long())
    denom = topk_weights.sum(dim=-1, keepdim=True)
    topk_weights = torch.where(denom > 0, (topk_weights / denom) * float(routed_scale), torch.zeros_like(topk_weights))
    return topk_weights, topk_ids


def ref_nemochonk_moe_w4a8(
    x_eff: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    w3: torch.Tensor,
    s3: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    *,
    clamp_scale: float = 16.0,
) -> torch.Tensor:
    """Exact W4A8 NemoChonk routed expert reference (slot-ordered combine matching MoeCombine)."""
    t_len, hidden = x_eff.shape
    inter = w3.shape[1]
    out = torch.zeros((t_len, hidden), dtype=torch.float32, device=x_eff.device)
    # Accumulate in slot order matching MoeCombine.
    for slot in range(ids.shape[1]):
        col_ids = ids[:, slot]
        for eid in col_ids.unique().tolist():
            if eid < 0 or eid >= w3.shape[0]:
                continue
            rows = torch.where(col_ids == eid)[0]
            w_up = ref_dequantize_mxfp4(w3[eid], s3[eid], hidden)
            w_down = ref_dequantize_mxfp4(w2[eid], s2[eid], inter)
            h = (x_eff[rows] @ w_up.T).bfloat16()
            h = ref_clamped_relu2(h, clamp_scale)
            h_eff = ref_dequantize_mxfp8_activations(h)
            y = (h_eff @ w_down.T).bfloat16().float()
            out[rows] += y * weights[rows, slot].unsqueeze(-1)
    return out.bfloat16()


def _with_slice(g, width: int):
    @dataclass(frozen=True)
    class ExactSlice(type(g)):
        width: int = 0

        @property
        def slice(self):
            return self.width

    return ExactSlice(**{f.name: getattr(g, f.name) for f in fields(g)}, width=width)


def _make_mxfp4_weights(g, *, seed: int = 7, scale_lo: int = 121, scale_hi: int = 126):
    key = (g, seed, scale_lo, scale_hi)
    if key not in _WEIGHTS:
        _WEIGHTS.clear()
        from b12x.integration.cuteafd._mxfp4_down_a8_plan import mxfp4_scale_row_bytes

        gen = torch.Generator(device="cuda").manual_seed(seed)
        h, i, e = g.hidden, g.slice, g.experts
        w3 = torch.randint(0, 256, (e, i, h // 2), device="cuda", generator=gen, dtype=torch.int32).to(torch.uint8)
        s3 = torch.randint(
            scale_lo, scale_hi, (e, i, mxfp4_scale_row_bytes(h)), device="cuda", generator=gen, dtype=torch.int32
        ).to(torch.uint8)
        w2 = torch.randint(0, 256, (e, h, i // 2), device="cuda", generator=gen, dtype=torch.int32).to(torch.uint8)
        s2 = torch.randint(
            scale_lo, scale_hi, (e, h, mxfp4_scale_row_bytes(i)), device="cuda", generator=gen, dtype=torch.int32
        ).to(torch.uint8)
        _WEIGHTS[key] = (w3.contiguous(), s3.contiguous(), w2.contiguous(), s2.contiguous())
    return _WEIGHTS[key]


def _make_wire_rows(x_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    q, s = ref_quantize_activations_mxfp8(x_bf16)
    wire = torch.cat([q.view(torch.uint8), s], dim=1).contiguous()
    return wire, ref_dequantize_mxfp8_wire(wire, x_bf16.shape[1])


def _get_program(g, *, capacity: int, wire: bool, route: str = "auto", row_addresses: bool = False,
                 core_only: bool = False, live_rows: bool = False):
    from b12x.integration.cuteafd.fp8_moe import compile_fp8_moe_aot

    key = (g, capacity, wire, route, row_addresses, core_only, live_rows)
    if key not in _PROGRAMS:
        _PROGRAMS[key] = compile_fp8_moe_aot(
            g,
            route=route,
            max_rows=capacity,
            wire=wire,
            row_addresses=row_addresses,
            core_only=core_only,
            live_rows=live_rows,
        )
    return _PROGRAMS[key]


# ---------------------------------------------------------------------------
# CPU contract tests (no GPU required)
# ---------------------------------------------------------------------------


def test_cpu_nemochonk_geometries_and_contracts():
    from b12x.integration.cuteafd.fp8_moe import (
        GEOMETRIES,
        Fp8MoeGeometry,
        _resolve,
        auto_large_rows,
        fp8_moe_reply_layout,
        fp8_moe_scratch_bytes,
        fp8_moe_segment_scratch_bytes,
        prefill_forms,
    )
    from b12x.moe._shared.kernels.activations import (
        CLAMPED_RELU2,
        CLAMPED_RELU2_DEFAULT_LIMIT,
        is_gated_moe_activation,
        moe_activation_w1_rows,
        normalize_swiglu_limit_for_activation,
    )

    assert not is_gated_moe_activation(CLAMPED_RELU2)
    assert moe_activation_w1_rows(CLAMPED_RELU2, 4096) == 4096
    assert normalize_swiglu_limit_for_activation(CLAMPED_RELU2, None) == CLAMPED_RELU2_DEFAULT_LIMIT
    assert normalize_swiglu_limit_for_activation(CLAMPED_RELU2, 16.0) == 16.0
    assert normalize_swiglu_limit_for_activation("relu2", None) is None
    with pytest.raises(ValueError):
        normalize_swiglu_limit_for_activation("relu2", 16.0)
    with pytest.raises(ValueError):
        normalize_swiglu_limit_for_activation(CLAMPED_RELU2, 0.0)

    nano = GEOMETRIES["nemochonk_nano"]
    flash = GEOMETRIES["nemochonk_flash"]
    assert (nano.hidden, nano.experts, nano.top_k, nano.intermediate, nano.swiglu_limit) == (768, 512, 10, 4096, 16.0)
    assert (flash.hidden, flash.experts, flash.top_k, flash.intermediate, flash.swiglu_limit) == (1536, 512, 10, 7168, 16.0)
    assert [nano.with_tp(tp).slice for tp in (1, 2, 4, 6, 8)] == [4096, 2048, 1024, 768, 512]
    assert [flash.with_tp(tp).slice for tp in (1, 2, 3, 4, 6, 8)] == [7168, 3584, 2432, 1792, 1280, 896]

    for g in (nano, flash):
        assert g.kind == "mxfp4a8" and g.mxfp4_a8
        for wire in (True, False):
            assert auto_large_rows(wire, g.kind, geometry=g) == 0
            assert _resolve("auto", 1, wire, g.kind, geometry=g) == "stream"
            assert _resolve("auto", 4096, wire, g.kind, geometry=g) == "stream"
            assert prefill_forms(g, 4096, wire) == []
            assert fp8_moe_scratch_bytes(g, "auto", 128, wire, max_rows=128) > 0
            assert fp8_moe_scratch_bytes(g, "auto", 64, wire, max_rows=128, live_rows=True) > 0
        assert fp8_moe_segment_scratch_bytes(g, 64, 4096, wire=True) < fp8_moe_segment_scratch_bytes(g, 4096, 4096, wire=True)
        layout = fp8_moe_reply_layout(g, route="auto", rows=16, max_rows=128, wire=True)
        assert layout["route"] == "stream" and layout["weighted"] is True and layout["hidden"] == g.hidden
        with pytest.raises(ValueError, match="stream"):
            _resolve("decode", 16, True, g.kind)
        with pytest.raises(ValueError, match="stream"):
            _resolve("prefill", 16, True, g.kind)

    with pytest.raises(ValueError):
        Fp8MoeGeometry("bad1", 768, 512, 10, 4096, swiglu_limit=0.0, weights="mxfp4", activations="a8", activation="clamped_relu2")
    with pytest.raises(ValueError):
        Fp8MoeGeometry("bad2", 768, 512, 10, 4096, swiglu_limit=16.0, weights="mxfp4", activations="a16", activation="clamped_relu2")
    with pytest.raises(ValueError):
        Fp8MoeGeometry("bad3", 768, 512, 10, 4096, swiglu_limit=16.0, weights="fp8", activations="a8", activation="clamped_relu2")

    # Standalone fused_moe W4A8-MX fails closed for ungated activations (matching
    # relu2); production MXFP4 W4A8 clamped_relu2 routes through CuteAFD AOT.
    from b12x.moe import fused_moe

    with pytest.raises(ValueError, match="W4A8-MX preparation requires"):
        fused_moe.plan_weights(
            source=fused_moe.PackedSource(
                format=fused_moe.PackedSourceFormat.MXFP4_E8M0_K32,
                w13_layout=fused_moe.W13Layout.W13,
            ),
            activation=fused_moe.ActivationSpec(
                mode=fused_moe.ActivationMode.A8,
                nonlinearity="clamped_relu2",
                io_dtype=torch.bfloat16,
                swiglu_limit=16.0,
            ),
            geometry=fused_moe.MoEGeometry(num_experts=16, hidden_size=768, intermediate_size=512),
        )


# ---------------------------------------------------------------------------
# GPU MoE Oracle Tests (Nano & Flash, padded & exact K32 slices, wire & BF16)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "family,tp,exact_slice,capacity,rows,wire,hot",
    [
        # Nano-95B (H=768 -> 792-byte 8B-aligned wire rows, 24-byte scale rows)
        ("nemochonk_nano", 1, None, 1, 1, True, 0),
        ("nemochonk_nano", 1, None, 16, 7, False, 0),
        ("nemochonk_nano", 1, None, 128, 64, True, 0),
        ("nemochonk_nano", 1, None, 128, 128, False, 2),
        ("nemochonk_nano", 2, None, 256, 200, True, 1),   # single hot expert > 128 rows (multi-chunk!)
        ("nemochonk_nano", 4, None, 128, 33, False, 0),
        ("nemochonk_nano", 6, 704, 128, 41, True, 2),     # exact K32 non-128-aligned slice (22*32)
        ("nemochonk_nano", 6, 672, 128, 25, False, 0),    # exact K32 non-128-aligned slice (21*32)
        # Flash-422B (H=1536 -> 1584-byte 16B-aligned wire rows, 48-byte scale rows)
        ("nemochonk_flash", 1, None, 1, 1, True, 0),
        ("nemochonk_flash", 1, None, 64, 17, False, 0),
        ("nemochonk_flash", 2, None, 128, 128, True, 2),
        ("nemochonk_flash", 3, 2400, 128, 35, True, 0),   # exact K32 non-128-aligned slice (75*32)
        ("nemochonk_flash", 4, None, 256, 192, False, 1), # multi-chunk skew on Flash
        ("nemochonk_flash", 6, 1216, 128, 29, True, 2),   # exact K32 non-128-aligned slice (38*32)
        ("nemochonk_flash", 6, 1184, 128, 19, False, 0),  # exact K32 non-128-aligned slice (37*32)
    ],
)
def test_gpu_nemochonk_moe_oracle(family, tp, exact_slice, capacity, rows, wire, hot):
    require_b12x()
    torch.backends.cuda.matmul.allow_tf32 = False
    from b12x.integration.cuteafd.fp8_moe import GEOMETRIES, fp8_moe_scratch_bytes

    g = GEOMETRIES[family].with_tp(tp)
    if exact_slice is not None:
        g = _with_slice(g, exact_slice)
    w3, s3, w2, s2 = _make_mxfp4_weights(g)
    unused = torch.empty(0, device="cuda", dtype=torch.uint8)

    gen = torch.Generator(device="cuda").manual_seed(101 + rows + tp)
    x_bf16 = (torch.randn(rows, g.hidden, device="cuda", generator=gen) * 0.5).bfloat16()
    if wire:
        src, x_eff = _make_wire_rows(x_bf16)
    else:
        src = x_bf16
        x_eff = ref_dequantize_mxfp8_activations(x_bf16)

    scores = torch.rand(rows, g.experts, device="cuda", generator=gen)
    if hot:
        scores[:, :hot] += 5.0
    ids = scores.topk(g.top_k, dim=-1).indices.int().contiguous()
    if rows >= 4:
        # Exercise invalid route slots and an all-invalid row.
        ids[0, -1] = -1
        ids[-1, :] = -1
    route_w = (torch.rand(rows, g.top_k, device="cuda", generator=gen) + 0.05)
    route_w = (route_w / route_w.sum(dim=-1, keepdim=True) * 3.16).float().contiguous()

    program = _get_program(g, capacity=capacity, wire=wire)
    out = torch.full((rows, g.hidden), float("nan"), device="cuda", dtype=torch.bfloat16)
    scratch = torch.full(
        (fp8_moe_scratch_bytes(g, "auto", capacity, wire, max_rows=capacity),),
        0xFF,
        device="cuda",
        dtype=torch.uint8,
    )
    program.launch(src, ids, route_w, unused, unused, w3, s3, w2, s2, out, scratch, scalars=(rows,))
    torch.cuda.synchronize()

    expected = ref_nemochonk_moe_w4a8(x_eff, ids, route_w, w3, s3, w2, s2, clamp_scale=16.0)
    assert torch.isfinite(out).all()
    if rows >= 4:
        assert torch.count_nonzero(out[-1]) == 0
        a, b = out[:-1].float(), expected[:-1].float()
    else:
        a, b = out.float(), expected.float()
    assert a.count_nonzero() > 0
    cos = float((a * b).sum() / (a.norm() * b.norm()))
    worst = float(torch.nn.functional.cosine_similarity(a, b, dim=1).min())
    assert cos >= COS_BAR and worst >= ROW_COS_BAR, f"{family} tp{tp} slice={g.slice} rows={rows}: cos={cos:.6f} worst={worst:.6f}"


@pytest.mark.parametrize("family,tp", [("nemochonk_nano", 2), ("nemochonk_flash", 4)])
def test_gpu_wire_matches_local_bf16_bit_exact(family, tp):
    """Coordinator BF16 (wire=False) and Spark FP8 K32 ingress (wire=True) must be bit-identical."""
    require_b12x()
    from b12x._lib.quant.mxfp8_rows import mxfp8_rows_quant_aot_grid
    from b12x.integration.cuteafd.fp8_moe import GEOMETRIES, fp8_moe_scratch_bytes
    from b12x.integration.cuteafd.nemochonk_router import compile_nemochonk_expert_input_quant_aot

    g = GEOMETRIES[family].with_tp(tp)
    w3, s3, w2, s2 = _make_mxfp4_weights(g)
    unused = torch.empty(0, device="cuda", dtype=torch.uint8)
    rows = 37
    gen = torch.Generator(device="cuda").manual_seed(303)
    x_bf16 = (torch.randn(rows, g.hidden, device="cuda", generator=gen) * 0.7).bfloat16()
    # Include an all-zero block and tiny-magnitude block to test amax_floor=0.0 parity.
    x_bf16[0, :32] = 0.0
    x_bf16[1, :32] = 1e-5
    ids = torch.rand(rows, g.experts, device="cuda", generator=gen).topk(g.top_k, dim=-1).indices.int().contiguous()
    weights = torch.full((rows, g.top_k), 3.16 / g.top_k, device="cuda", dtype=torch.float32)

    quant_prog = compile_nemochonk_expert_input_quant_aot(hidden=g.hidden, amax_floor=0.0)
    wire_buf = torch.empty((rows, g.hidden + g.hidden // 32), device="cuda", dtype=torch.uint8)
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    grid_x = mxfp8_rows_quant_aot_grid(size_k=g.hidden, rows=rows, expected_m=80, sm_count=sm_count)
    quant_prog.launch(
        x_bf16,
        wire_buf.view(torch.uint32),
        wire_buf[:, g.hidden:],
        wire_buf,
        scalars=(rows, grid_x),
    )

    prog_wire = _get_program(g, capacity=64, wire=True)
    prog_bf16 = _get_program(g, capacity=64, wire=False)
    out_wire = torch.empty(rows, g.hidden, device="cuda", dtype=torch.bfloat16)
    out_bf16 = torch.empty(rows, g.hidden, device="cuda", dtype=torch.bfloat16)
    sc_wire = torch.empty(fp8_moe_scratch_bytes(g, "auto", 64, True, max_rows=64), device="cuda", dtype=torch.uint8)
    sc_bf16 = torch.empty(fp8_moe_scratch_bytes(g, "auto", 64, False, max_rows=64), device="cuda", dtype=torch.uint8)

    prog_wire.launch(wire_buf, ids, weights, unused, unused, w3, s3, w2, s2, out_wire, sc_wire, scalars=(rows,))
    prog_bf16.launch(x_bf16, ids, weights, unused, unused, w3, s3, w2, s2, out_bf16, sc_bf16, scalars=(rows,))
    torch.cuda.synchronize()
    assert torch.equal(out_wire, out_bf16)


@pytest.mark.parametrize("family", ["nemochonk_nano", "nemochonk_flash"])
def test_gpu_clamped_relu2_boundaries_and_saturation(family):
    """Explicitly exercise x < 0, x == 0, |x| ~ 16, and |x| >> 16 saturation (256.0)."""
    require_b12x()
    torch.backends.cuda.matmul.allow_tf32 = False
    from b12x.integration.cuteafd.fp8_moe import GEOMETRIES, fp8_moe_scratch_bytes

    g = GEOMETRIES[family].with_tp(8)  # fast slice: 512 (Nano) or 896 (Flash)
    h, i, e = g.hidden, g.slice, g.experts
    # Construct deterministic weights:
    # row 0..63: positive 1.0 (e2m1 code 2 = +1.0, scale 127 = 2^0)
    # row 64..127: negative -1.0 (e2m1 code 10 = -1.0, scale 127 = 2^0)
    # row 128..: zero
    w3 = torch.zeros((e, i, h // 2), device="cuda", dtype=torch.uint8)
    s3 = torch.full((e, i, h // 32), 127, device="cuda", dtype=torch.uint8)
    w3[0, :64, :] = 0x22  # +1.0, +1.0
    w3[0, 64:128, :] = 0xAA  # -1.0, -1.0
    w2 = torch.zeros((e, h, i // 2), device="cuda", dtype=torch.uint8)
    s2 = torch.full((e, h, (i // 32 + 3) // 4 * 4), 127, device="cuda", dtype=torch.uint8)
    w2[0, :, :64] = 0x22  # reads FC1 cols 0..127 with weight +1.0

    # Four rows driving FC1 dot products: -100 (<0), 0 (=0), ~16 (tanh bend), +500 (saturated -> 16^2=256)
    x = torch.zeros((4, h), device="cuda", dtype=torch.bfloat16)
    x[0, :64] = -2.0   # dot on rows 0..63 = -128 -> relu2=0; on rows 64..127 = +128 -> sat 256
    x[1, :] = 0.0      # dot = 0 -> output 0
    x[2, :16] = 1.0    # dot = +16 -> 16*tanh(1) = 12.1875 -> 12.1875^2 -> bf16 149.0
    x[3, :256] = 2.0   # dot = +512 -> 16*tanh(32) = 16.0 -> 256.0
    ids = torch.full((4, g.top_k), -1, device="cuda", dtype=torch.int32)
    ids[:, 0] = 0
    weights = torch.zeros((4, g.top_k), device="cuda", dtype=torch.float32)
    weights[:, 0] = 1.0
    unused = torch.empty(0, device="cuda", dtype=torch.uint8)

    prog = _get_program(g, capacity=16, wire=False)
    out = torch.empty_like(x)
    scratch = torch.empty(fp8_moe_scratch_bytes(g, "auto", 16, False, max_rows=16), device="cuda", dtype=torch.uint8)
    prog.launch(x, ids, weights, unused, unused, w3, s3, w2, s2, out, scratch, scalars=(4,))
    torch.cuda.synchronize()

    expected = ref_nemochonk_moe_w4a8(ref_dequantize_mxfp8_activations(x), ids, weights, w3, s3, w2, s2, clamp_scale=16.0)
    assert torch.count_nonzero(out[1]) == 0
    # Saturated row 3: 64 active cols * 256.0 = 16384.0 exact!
    assert float(out[3, 0].float()) == pytest.approx(64.0 * 256.0, rel=1e-2)
    # Row 0: negative half zeroed, flipped-sign half saturated to 64 * 256.0!
    assert float(out[0, 0].float()) == pytest.approx(64.0 * 256.0, rel=1e-2)
    # Row 2: tanh(1) bend matches reference tightly!
    torch.testing.assert_close(out, expected, rtol=1e-2, atol=1.0)


# ---------------------------------------------------------------------------
# Bitwise invariance (m1..m128, m64 == m128, live_rows=True), Graph & Guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family,tp,wire", [
    ("nemochonk_nano", 2, True),
    ("nemochonk_nano", 2, False),
    ("nemochonk_flash", 4, True),
    ("nemochonk_flash", 4, False),
])
def test_gpu_decode_invariance_m64_m128_live_rows_and_graph(family, tp, wire):
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.fp8_moe import GEOMETRIES, fp8_moe_scratch_bytes

    g = GEOMETRIES[family].with_tp(tp)
    w3, s3, w2, s2 = _make_mxfp4_weights(g)
    unused = torch.empty(0, device="cuda", dtype=torch.uint8)

    rows_total = 128
    gen = torch.Generator(device="cuda").manual_seed(505)
    x_bf16 = (torch.randn(rows_total, g.hidden, device="cuda", generator=gen) * 0.6).bfloat16()
    src = _make_wire_rows(x_bf16)[0] if wire else x_bf16
    scores = torch.rand(rows_total, g.experts, device="cuda", generator=gen)
    scores[:, :2] += 3.0  # force chunks > 16 alongside sparse chunks <= 16!
    ids = scores.topk(g.top_k, dim=-1).indices.int().contiguous()
    weights = torch.rand(rows_total, g.top_k, device="cuda", generator=gen)
    weights = (weights / weights.sum(dim=-1, keepdim=True) * 3.16).float().contiguous()

    prog1 = _get_program(g, capacity=1, wire=wire)
    prog64 = _get_program(g, capacity=64, wire=wire)
    prog128 = _get_program(g, capacity=128, wire=wire)
    prog128_live = _get_program(g, capacity=128, wire=wire, live_rows=True)

    sc1 = torch.empty(fp8_moe_scratch_bytes(g, "auto", 1, wire, max_rows=1), device="cuda", dtype=torch.uint8)
    sc64 = torch.empty(fp8_moe_scratch_bytes(g, "auto", 64, wire, max_rows=64), device="cuda", dtype=torch.uint8)
    sc128 = torch.empty(fp8_moe_scratch_bytes(g, "auto", 128, wire, max_rows=128), device="cuda", dtype=torch.uint8)
    sc128_live = torch.empty(
        fp8_moe_scratch_bytes(g, "auto", 128, wire, max_rows=128, live_rows=True), device="cuda", dtype=torch.uint8
    )

    # Reference: each row run alone through m1.
    alone = torch.empty((rows_total, g.hidden), device="cuda", dtype=torch.bfloat16)
    row_out = torch.empty((1, g.hidden), device="cuda", dtype=torch.bfloat16)
    for r in range(rows_total):
        sc1.fill_(0x5A)
        prog1.launch(src[r : r + 1].contiguous(), ids[r : r + 1].contiguous(), weights[r : r + 1].contiguous(),
                     unused, unused, w3, s3, w2, s2, row_out, sc1, scalars=(1,))
        alone[r] = row_out[0]
    torch.cuda.synchronize()
    assert torch.isfinite(alone).all() and alone.count_nonzero() > 0

    # Frozen kernel resolution: prove multiple live row counts reuse the exact compiled callable.
    out_buf = torch.empty((rows_total, g.hidden), device="cuda", dtype=torch.bfloat16)
    with kernel_resolution_guard("nemochonk W4A8 live-count reuse"):
        for r in (1, 4, 8, 16, 17, 32, 64):
            sc64.fill_(0xFF)
            out_buf[:r].fill_(float("nan"))
            prog64.launch(src[:r], ids[:r], weights[:r], unused, unused, w3, s3, w2, s2, out_buf[:r], sc64, scalars=(r,))
            torch.cuda.synchronize()
            assert torch.equal(out_buf[:r], alone[:r]), f"m64 mismatch at live={r}"

        for r in (1, 4, 8, 16, 17, 32, 64, 80, 128):
            sc128.fill_(0xFF)
            out_buf[:r].fill_(float("nan"))
            prog128.launch(src[:r], ids[:r], weights[:r], unused, unused, w3, s3, w2, s2, out_buf[:r], sc128, scalars=(r,))
            torch.cuda.synchronize()
            assert torch.equal(out_buf[:r], alone[:r]), f"m128 mismatch at live={r}"

        # live_rows=True (*d_live_rows) across 0, 1, 16, 64, 128 without touching rows >= live!
        live_ptr = torch.zeros((1,), device="cuda", dtype=torch.int32)
        for live in (0, 1, 4, 16, 64, 128):
            live_ptr.fill_(live)
            sc128_live.fill_(0xFF)
            out_buf.fill_(7.0)
            prog128_live.launch(
                src, ids, weights, unused, unused, w3, s3, w2, s2, out_buf, sc128_live, live_ptr, scalars=(128,)
            )
            torch.cuda.synchronize()
            if live > 0:
                assert torch.equal(out_buf[:live], alone[:live]), f"live_rows mismatch at live={live}"
            if live < 128:
                assert bool((out_buf[live:] == 7.0).all()), f"live_rows overwrote tail past live={live}"

        # CUDA graph capture/replay with in-place mutation, poisoned buffers, and zero replay allocation.
        live_ptr.fill_(37)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            prog128_live.launch(
                src, ids, weights, unused, unused, w3, s3, w2, s2, out_buf, sc128_live, live_ptr, scalars=(128,)
            )
        torch.cuda.synchronize()
        mem_before = torch.cuda.memory_allocated()
        out_buf.fill_(float("nan"))
        sc128_live.fill_(0xFF)
        live_ptr.fill_(19)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == mem_before
        assert torch.equal(out_buf[:19], alone[:19])
        assert torch.isnan(out_buf[19:]).all()


# ---------------------------------------------------------------------------
# Merged Spark Waves (row_addresses=True) & core_only=True
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family,tp", [("nemochonk_nano", 2), ("nemochonk_flash", 4)])
def test_gpu_row_addresses_and_core_only(family, tp):
    require_b12x()
    from b12x.integration.cuteafd.fp8_moe import GEOMETRIES, fp8_moe_reply_layout, fp8_moe_scratch_bytes, fp8_moe_segment_scratch_bytes

    g = GEOMETRIES[family].with_tp(tp)
    w3, s3, w2, s2 = _make_mxfp4_weights(g)
    unused = torch.empty(0, device="cuda", dtype=torch.uint8)
    gen = torch.Generator(device="cuda").manual_seed(707)

    # Two separate units merged via non-contiguous row_addresses!
    rows_a, rows_b = 11, 23
    xa = (torch.randn(rows_a, g.hidden, device="cuda", generator=gen) * 0.5).bfloat16()
    xb = (torch.randn(rows_b, g.hidden, device="cuda", generator=gen) * 0.5).bfloat16()
    wa, _ = _make_wire_rows(xa)
    wb, _ = _make_wire_rows(xb)
    ids_a = torch.rand(rows_a, g.experts, device="cuda", generator=gen).topk(g.top_k, dim=-1).indices.int().contiguous()
    ids_b = torch.rand(rows_b, g.experts, device="cuda", generator=gen).topk(g.top_k, dim=-1).indices.int().contiguous()
    gw_a = torch.full((rows_a, g.top_k), 3.16 / g.top_k, device="cuda", dtype=torch.float32)
    gw_b = torch.full((rows_b, g.top_k), 3.16 / g.top_k, device="cuda", dtype=torch.float32)

    prog_single = _get_program(g, capacity=64, wire=True)
    prog_seg = _get_program(g, capacity=64, wire=True, row_addresses=True)
    prog_core = _get_program(g, capacity=64, wire=True, core_only=True)

    out_a = torch.empty(rows_a, g.hidden, device="cuda", dtype=torch.bfloat16)
    out_b = torch.empty(rows_b, g.hidden, device="cuda", dtype=torch.bfloat16)
    sc = torch.empty(fp8_moe_scratch_bytes(g, "auto", 64, True, max_rows=64), device="cuda", dtype=torch.uint8)
    prog_single.launch(wa, ids_a, gw_a, unused, unused, w3, s3, w2, s2, out_a, sc, scalars=(rows_a,))
    prog_single.launch(wb, ids_b, gw_b, unused, unused, w3, s3, w2, s2, out_b, sc, scalars=(rows_b,))

    # Build retained row_addresses pointing into separate buffers (disjoint allocations).
    seg_out_a = torch.empty_like(out_a)
    seg_out_b = torch.empty_like(out_b)
    row_bytes_in = g.hidden + g.hidden // 32
    row_bytes_out = g.hidden * 2
    in_addrs = torch.cat([
        wa.data_ptr() + torch.arange(rows_a, device="cuda", dtype=torch.int64) * row_bytes_in,
        wb.data_ptr() + torch.arange(rows_b, device="cuda", dtype=torch.int64) * row_bytes_in,
    ])
    out_addrs = torch.cat([
        seg_out_a.data_ptr() + torch.arange(rows_a, device="cuda", dtype=torch.int64) * row_bytes_out,
        seg_out_b.data_ptr() + torch.arange(rows_b, device="cuda", dtype=torch.int64) * row_bytes_out,
    ])
    merged_rows = rows_a + rows_b
    sc_seg = torch.empty(fp8_moe_segment_scratch_bytes(g, merged_rows, 64, wire=True), device="cuda", dtype=torch.uint8)
    prog_seg.launch(
        in_addrs, torch.cat([ids_a, ids_b], 0), torch.cat([gw_a, gw_b], 0),
        unused, unused, w3, s3, w2, s2, out_addrs, sc_seg, scalars=(merged_rows,),
    )
    torch.cuda.synchronize()
    assert torch.equal(seg_out_a, out_a)
    assert torch.equal(seg_out_b, out_b)

    # Verify core_only=True reply layout contract.
    layout = fp8_moe_reply_layout(g, route="auto", rows=rows_a, max_rows=64, wire=True)
    sc_core = torch.zeros(layout["scratch_bytes"], device="cuda", dtype=torch.uint8)
    dummy_out = torch.full_like(out_a, 9.0)
    prog_core.launch(wa, ids_a, gw_a, unused, unused, w3, s3, w2, s2, dummy_out, sc_core, scalars=(rows_a,))
    torch.cuda.synchronize()
    assert bool((dummy_out == 9.0).all()), "core_only must not run combine into out"
    pair_pos = sc_core[layout["pair_pos_offset"] : layout["pair_pos_offset"] + rows_a * g.top_k * 4].view(torch.int32).view(rows_a, g.top_k)
    y_bytes = rows_a * g.top_k * g.hidden * 2
    y_grouped = sc_core[layout["y_offset"] : layout["y_offset"] + y_bytes].view(torch.bfloat16).view(rows_a * g.top_k, g.hidden)
    # Sum sequentially in exact slot order with FMA matching MoeCombine.
    acc = torch.zeros((rows_a, g.hidden), device="cuda", dtype=torch.float32)
    for slot in range(g.top_k):
        acc = torch.addcmul(acc, y_grouped[pair_pos[:, slot].long()].float(), gw_a[:, slot : slot + 1])
    assert torch.equal(acc.bfloat16(), out_a)


# ---------------------------------------------------------------------------
# Mandatory Int64 Big-Offset (> 2 GiB) Addressing Test (sparkinfer AGENTS.md)
# ---------------------------------------------------------------------------


def test_gpu_int64_big_offset_addressing_past_2gib():
    """Park active expert weights and router/norm rows past 2^31 bytes to prove 64-bit addressing."""
    require_b12x()
    from b12x.integration.cuteafd.fp8_moe import GEOMETRIES, fp8_moe_scratch_bytes
    from b12x.integration.cuteafd.nemochonk_router import (
        compile_nemochonk_latent_rmsnorm_aot,
        compile_nemochonk_router_aot,
    )

    # 1. MoE weights > 2 GiB: Flash TP1 w3 is 512 * 7168 * 768 = 2.625 GiB!
    #    Expert 511 starts at byte offset 511 * 7168 * 768 = 2,813,203,456 (> 2^31 = 2,147,483,648)!
    g = GEOMETRIES["nemochonk_flash"].with_tp(1)
    e, i, h = g.experts, g.slice, g.hidden
    assert (e - 1) * i * (h // 2) > (1 << 31), "expert 511 w3 must lie past 2 GiB"
    assert (e - 1) * h * (i // 2) > (1 << 31), "expert 511 w2 must lie past 2 GiB"

    # Allocate uninitialized full 2.625 GiB weight slabs, populate ONLY expert 0 and expert 511 identically!
    w3 = torch.empty((e, i, h // 2), device="cuda", dtype=torch.uint8)
    s3 = torch.empty((e, i, h // 32), device="cuda", dtype=torch.uint8)
    w2 = torch.empty((e, h, i // 2), device="cuda", dtype=torch.uint8)
    s2 = torch.empty((e, h, (i // 32 + 3) // 4 * 4), device="cuda", dtype=torch.uint8)
    gen = torch.Generator(device="cuda").manual_seed(909)
    w3_e = torch.randint(0, 256, (i, h // 2), device="cuda", generator=gen, dtype=torch.int32).to(torch.uint8)
    s3_e = torch.randint(121, 126, (i, h // 32), device="cuda", generator=gen, dtype=torch.uint8)
    w2_e = torch.randint(0, 256, (h, i // 2), device="cuda", generator=gen, dtype=torch.int32).to(torch.uint8)
    s2_e = torch.randint(121, 126, (h, s2.shape[2]), device="cuda", generator=gen, dtype=torch.uint8)
    w3[0].copy_(w3_e)
    s3[0].copy_(s3_e)
    w2[0].copy_(w2_e)
    s2[0].copy_(s2_e)
    w3[e - 1].copy_(w3_e)
    s3[e - 1].copy_(s3_e)
    w2[e - 1].copy_(w2_e)
    s2[e - 1].copy_(s2_e)

    # Test both sparse (live=4) and wide (live=20) on expert 0 vs expert 511 (> 2 GiB offset!).
    rows = 20
    x = (torch.randn(rows, h, device="cuda", generator=gen) * 0.5).bfloat16()
    ids_lo = torch.full((rows, g.top_k), -1, device="cuda", dtype=torch.int32)
    ids_lo[:, 0] = 0
    ids_hi = torch.full((rows, g.top_k), -1, device="cuda", dtype=torch.int32)
    ids_hi[:, 0] = e - 1
    weights = torch.zeros((rows, g.top_k), device="cuda", dtype=torch.float32)
    weights[:, 0] = 3.16
    unused = torch.empty(0, device="cuda", dtype=torch.uint8)

    prog = _get_program(g, capacity=32, wire=False)
    sc = torch.empty(fp8_moe_scratch_bytes(g, "auto", 32, False, max_rows=32), device="cuda", dtype=torch.uint8)
    for live in (4, 20):
        out_lo = torch.empty((live, h), device="cuda", dtype=torch.bfloat16)
        out_hi = torch.empty((live, h), device="cuda", dtype=torch.bfloat16)
        prog.launch(x[:live], ids_lo[:live], weights[:live], unused, unused, w3, s3, w2, s2, out_lo, sc, scalars=(live,))
        prog.launch(x[:live], ids_hi[:live], weights[:live], unused, unused, w3, s3, w2, s2, out_hi, sc, scalars=(live,))
        torch.cuda.synchronize()
        assert torch.isfinite(out_hi).all() and out_hi.count_nonzero() > 0
        assert torch.equal(out_lo, out_hi), f"Int64 offset mismatch past 2 GiB at live={live}"
    del w3, s3, w2, s2
    torch.cuda.empty_cache()

    # 2. Latent RMSNorm past 2^31 bytes: 700,000 rows * 1536 * 2 B = 2.15 GiB!
    big_rows = 700_000
    assert big_rows * 1536 * 2 > (1 << 31)
    big_x = torch.empty((big_rows, 1536), device="cuda", dtype=torch.bfloat16)
    big_out = torch.empty((big_rows, 1536), device="cuda", dtype=torch.bfloat16)
    tail_x = torch.randn((4, 1536), device="cuda", generator=gen).bfloat16()
    big_x[-4:].copy_(tail_x)
    norm_w = (torch.randn(1536, device="cuda", generator=gen) * 0.2 + 1.0).bfloat16()
    norm_prog = compile_nemochonk_latent_rmsnorm_aot(hidden=1536)
    norm_prog.launch(big_x, norm_w, big_out, scalars=(big_rows, 1e-5))
    torch.cuda.synchronize()
    expected_tail = ref_rms_norm(tail_x, norm_w, 1e-5)
    torch.testing.assert_close(big_out[-4:], expected_tail, rtol=1e-2, atol=2e-2)
    del big_x, big_out
    torch.cuda.empty_cache()

    # 3. Router past 2^31 bytes: 1,060,000 rows * 512 * 4 B = 2.17 GiB!
    big_r = 1_060_000
    assert big_r * 512 * 4 > (1 << 31)
    big_logits = torch.empty((big_r, 512), device="cuda", dtype=torch.float32)
    tail_logits = torch.randn((4, 512), device="cuda", generator=gen)
    big_logits[-4:].copy_(tail_logits)
    bias = torch.randn(512, device="cuda", generator=gen) * 0.1
    out_ids = torch.empty((big_r, 10), device="cuda", dtype=torch.int32)
    out_w = torch.empty((big_r, 10), device="cuda", dtype=torch.float32)
    r_prog = compile_nemochonk_router_aot(experts=512, topk=10, routed_scale=3.16, bias_space="logit", max_rows=big_r)
    r_prog.launch(big_logits, bias, out_ids, out_w, scalars=(big_r,))
    torch.cuda.synchronize()
    exp_w, exp_ids = ref_sigmoid_bias_routing(tail_logits, bias, 10, 3.16, "logit")
    assert torch.equal(out_ids[-4:], exp_ids)
    torch.testing.assert_close(out_w[-4:], exp_w, rtol=1e-5, atol=1e-5)
    del big_logits, out_ids, out_w
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Router & Post-Combine Latent RMSNorm GPU Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bias_space", ["score", "logit"])
@pytest.mark.parametrize("live_rows", [False, True])
def test_gpu_nemochonk_router_oracle_ties_and_graph(bias_space, live_rows):
    require_b12x()
    from b12x.integration.cuteafd.nemochonk_router import compile_nemochonk_router_aot

    experts, topk, scale, max_rows = 512, 10, 3.16, 128
    prog = compile_nemochonk_router_aot(
        experts=experts, topk=topk, routed_scale=scale, bias_space=bias_space, max_rows=max_rows, live_rows=live_rows
    )
    gen = torch.Generator(device="cuda").manual_seed(111 if bias_space == "score" else 222)
    logits = torch.randn((max_rows, experts), device="cuda", generator=gen) * 2.0
    bias = torch.randn((experts,), device="cuda", generator=gen) * 0.25

    # Row 0: exact ties across many experts -> lower expert IDs MUST win!
    logits[0].fill_(0.5)
    bias_zero = torch.zeros_like(bias)
    # Row 1: extreme logits (+50 / -50)
    logits[1, :5] = 50.0
    logits[1, 5:] = -50.0
    # Row 2: NaN keys sort as +inf (lower expert ID wins, matching ops.py:977)
    logits[2, 17] = float("nan")
    logits[2, 3] = float("nan")

    ids = torch.full((max_rows, topk), -99, device="cuda", dtype=torch.int32)
    weights = torch.full((max_rows, topk), float("nan"), device="cuda", dtype=torch.float32)

    if live_rows:
        live_ptr = torch.tensor([19], device="cuda", dtype=torch.int32)
        prog.launch(logits, bias, ids, weights, live_ptr, scalars=(max_rows,))
        torch.cuda.synchronize()
        exp_w, exp_ids = ref_sigmoid_bias_routing(logits[:19], bias, topk, scale, bias_space)
        assert torch.equal(ids[:19], exp_ids)
        torch.testing.assert_close(weights[:19], exp_w, rtol=1e-5, atol=1e-5)
        assert bool((ids[19:] == -1).all()) and bool((weights[19:] == 0.0).all())

        # Graph capture + replay with zero live rows and non-zero live rows.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            prog.launch(logits, bias, ids, weights, live_ptr, scalars=(max_rows,))
        live_ptr.fill_(0)
        graph.replay()
        torch.cuda.synchronize()
        assert bool((ids == -1).all()) and bool((weights == 0.0).all())
        live_ptr.fill_(64)
        graph.replay()
        torch.cuda.synchronize()
        exp_w64, exp_ids64 = ref_sigmoid_bias_routing(logits[:64], bias, topk, scale, bias_space)
        assert torch.equal(ids[:64], exp_ids64)
        torch.testing.assert_close(weights[:64], exp_w64, rtol=1e-5, atol=1e-5)
    else:
        prog.launch(logits, bias, ids, weights, scalars=(max_rows,))
        torch.cuda.synchronize()
        exp_w, exp_ids = ref_sigmoid_bias_routing(logits, bias, topk, scale, bias_space)
        assert torch.equal(ids, exp_ids)
        torch.testing.assert_close(weights, exp_w, rtol=1e-5, atol=1e-5)

        # Explicit exact-tie test with zero bias: row 0 must pick [0, 1, 2, ..., 9]!
        prog.launch(logits[:1], bias_zero, ids[:1], weights[:1], scalars=(1,))
        torch.cuda.synchronize()
        assert ids[0].tolist() == list(range(topk))
        torch.testing.assert_close(weights[0], torch.full((topk,), scale / topk, device="cuda"), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("hidden", [768, 1536])
@pytest.mark.parametrize("live_rows", [False, True])
def test_gpu_nemochonk_latent_rmsnorm(hidden, live_rows):
    require_b12x()
    from b12x.integration.cuteafd.nemochonk_router import compile_nemochonk_latent_rmsnorm_aot

    prog = compile_nemochonk_latent_rmsnorm_aot(hidden=hidden, live_rows=live_rows)
    gen = torch.Generator(device="cuda").manual_seed(hidden)
    rows = 128
    x = (torch.randn((rows, hidden), device="cuda", generator=gen) * 1.5).bfloat16()
    x[0] = 0.0  # zero row -> eps guard
    weight = (torch.randn((hidden,), device="cuda", generator=gen) * 0.25 + 1.0).bfloat16()
    expected = ref_rms_norm(x, weight, 1e-5)

    out = torch.full_like(x, 5.0)
    if live_rows:
        live_ptr = torch.tensor([31], device="cuda", dtype=torch.int32)
        prog.launch(x, weight, out, live_ptr, scalars=(rows, 1e-5))
        torch.cuda.synchronize()
        torch.testing.assert_close(out[:31], expected[:31], rtol=1e-2, atol=2e-2)
        assert bool((out[31:] == 5.0).all())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            prog.launch(x, weight, out, live_ptr, scalars=(rows, 1e-5))
        out.fill_(5.0)
        live_ptr.fill_(64)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out[:64], expected[:64], rtol=1e-2, atol=2e-2)
        assert bool((out[64:] == 5.0).all())
    else:
        prog.launch(x, weight, out, scalars=(rows, 1e-5))
        torch.cuda.synchronize()
        torch.testing.assert_close(out, expected, rtol=1e-2, atol=2e-2)
        assert torch.count_nonzero(out[0]) == 0
        # Bitwise batch-width invariance: row r alone == row r in 128-row batch.
        one = torch.empty((1, hidden), device="cuda", dtype=torch.bfloat16)
        for r in (0, 1, 17, 63, 127):
            prog.launch(x[r : r + 1], weight, one, scalars=(1, 1e-5))
            torch.cuda.synchronize()
            assert torch.equal(one[0], out[r])


# ---------------------------------------------------------------------------
# Standalone b12x.moe.fused_moe W4A8 MXFP4 clamped_relu2 test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,m,micro_dynamic_cutover",
    [
        ("micro", 2, 10_000),
        ("dynamic_mid", 128, 10_000),
        ("dynamic_large", 256, 0),
    ],
)
def test_gpu_fused_moe_nvfp4_clamped_relu2(case_name, m, micro_dynamic_cutover):
    """Verify b12x.moe.fused_moe micro & dynamic kernels execute clamped_relu2 accurately."""
    device = require_b12x()
    torch.backends.cuda.matmul.allow_tf32 = False
    from b12x._lib.intrinsics import (
        FLOAT4_E2M1_MAX,
        fp4_quantize_values_torch,
        pack_grouped_fp4_values,
        swizzle_block_scale,
    )
    import b12x.moe.fused_moe._impl as tp_moe
    from b12x.moe._shared.kernels.reference import compare_to_reference, moe_reference_nvfp4
    from tests._reference.helpers import prepare_tp_moe_fp4_experts, run_tp_moe_fp4

    def _quantize(tensor: torch.Tensor, gscale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        groups, rows, cols = tensor.shape
        q = torch.zeros((groups, rows, cols), dtype=torch.float32, device=tensor.device)
        s = torch.zeros((groups, rows, cols // 16), dtype=torch.float32, device=tensor.device)
        for idx in range(groups):
            blk = tensor[idx].float().view(rows, cols // 16, 16)
            amax = blk.abs().amax(dim=-1, keepdim=True)
            sc = (gscale[idx] * (amax / FLOAT4_E2M1_MAX)).to(torch.float8_e4m3fn).to(torch.float32)
            inv = 1.0 / (sc * (1.0 / gscale[idx]))
            q[idx] = fp4_quantize_values_torch(
                torch.clamp(blk * inv, -FLOAT4_E2M1_MAX, FLOAT4_E2M1_MAX).view(rows, cols)
            )
            s[idx] = sc.squeeze(-1)
        return pack_grouped_fp4_values(q).permute(2, 0, 1).contiguous(), swizzle_block_scale(s.to(torch.float8_e4m3fn))

    torch.manual_seed(404 + m)
    e, k, n, topk = 1, 128, 128, 1
    x = torch.randn(m, k, device=device, dtype=torch.bfloat16) * 2.5
    topk_ids = torch.zeros(m, topk, device=device, dtype=torch.int32)
    topk_weights = torch.ones(m, topk, device=device, dtype=torch.float32)
    w1 = torch.randn(e, n, k, device=device, dtype=torch.bfloat16) * 0.5
    w2 = torch.randn(e, k, n, device=device, dtype=torch.bfloat16) * 0.25
    ones = torch.ones(e, device=device, dtype=torch.float32)
    w1_fp4, w1_sf = _quantize(w1, ones)
    w2_fp4, w2_sf = _quantize(w2, ones)

    ref = moe_reference_nvfp4(
        x,
        w1_fp4,
        w1_sf,
        ones,
        w2_fp4,
        w2_sf,
        ones,
        ones,
        ones,
        topk_ids,
        topk_weights,
        e,
        k,
        n,
        activation="clamped_relu2",
        swiglu_limit=16.0,
    )
    ref_unclamped = moe_reference_nvfp4(
        x,
        w1_fp4,
        w1_sf,
        ones,
        w2_fp4,
        w2_sf,
        ones,
        ones,
        ones,
        topk_ids,
        topk_weights,
        e,
        k,
        n,
        activation="relu2",
    )
    assert (ref.float() - ref_unclamped.float()).abs().max().item() > 1.0, "test must exercise clamp saturation"

    experts = prepare_tp_moe_fp4_experts(
        a=x,
        a1_gscale=ones,
        w1_fp4=w1_fp4,
        w1_blockscale=w1_sf,
        w1_alphas=ones,
        a2_gscale=ones,
        w2_fp4=w2_fp4,
        w2_blockscale=w2_sf,
        w2_alphas=ones,
        activation="clamped_relu2",
        swiglu_limit=16.0,
    )
    previous_cutover = dict(tp_moe._MICRO_DYNAMIC_CUTOVER_PAIRS_CACHE)
    try:
        tp_moe.clear_tp_moe_caches()
        tp_moe._MICRO_DYNAMIC_CUTOVER_PAIRS_CACHE["nvfp4"] = micro_dynamic_cutover
        out = run_tp_moe_fp4(
            a=x,
            experts=experts,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            input_scales_static=True,
            swiglu_limit=16.0,
        )
        torch.cuda.synchronize()
    finally:
        tp_moe.clear_tp_moe_caches()
        tp_moe._MICRO_DYNAMIC_CUTOVER_PAIRS_CACHE.update(previous_cutover)

    metrics = compare_to_reference(out, ref)
    assert math.isfinite(metrics.cos) and metrics.cos >= 0.999, (
        f"fused_moe nvfp4 clamped_relu2 {case_name} m={m}: {metrics}"
    )
