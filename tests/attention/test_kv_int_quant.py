"""Bit-exact oracle, layout-freeze, Int64 big-PID, byte-identity, and CUDA-graph tests
for the shared asymmetric per-64 integer KV-cache primitive (``#2942 K1``)."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass import Float32, Int32, Int64, Uint32

import b12x.attention._shared.kv_int_quant as kvq
from b12x._lib.intrinsics import (
    fmax_f32,
    fmin_f32,
    get_ptr_as_int64,
    ld_global_nc_u32,
    st_global_u16,
    st_global_u8,
    st_global_v2_f32,
    st_global_v2_u32,
)
from b12x._lib.utils import current_cuda_stream
from b12x.attention._shared.kv_int_quant import (
    KV_FP16_MAX,
    KV_FP16_MIN_SUBNORMAL,
    KV_INT_GROUP_SIZE,
    KV_INT_MAX_ABS_INPUT,
    KV_RECORD_ALIGN,
    bf16_bits_to_f32,
    clear_kv_int_quant_caches,
    compile_gqa_int_pack,
    compile_gqa_int_unpack,
    compile_mla_int_pack,
    compile_mla_int_unpack,
    compute_asym_scale_zp,
    compute_rope_i8_scale_offset,
    cvt_f16_bits_to_f32,
    dequantize_group64_asym_torch,
    dequantize_group64_rope_i8_torch,
    f32_to_fp16_rp_torch,
    gqa_plane_layout,
    gqa_record_layout,
    kv_int_quant_cache_size,
    ld_global_nc_u16,
    mla_record_layout,
    pack_gqa_int_kv,
    pack_gqa_record_torch,
    pack_mla_int_kv,
    pack_mla_record_torch,
    quantize_group64_asym_torch,
    quantize_value_u8_rope,
    quantize_value_u_asym,
    sanitize_f32_for_kv_quant,
    slot_byte_offset,
    u8x4_asym_to_bf16x2x2,
    u8x4_rope_to_bf16x2x2,
    unpack_gqa_int_kv,
    unpack_gqa_record_torch,
    unpack_mla_int_kv,
    unpack_mla_record_torch,
)

from tests._reference.helpers import require_b12x


def _assert_disjoint_regions(regions: list[tuple[str, int, int]], total_bytes: int) -> None:
    non_empty = [(name, start, start + size) for name, start, size in regions if size > 0]
    non_empty.sort(key=lambda item: item[1])
    prev_end = 0
    for name, start, end in non_empty:
        assert start >= prev_end, f"region {name} [{start}, {end}) overlaps previous end {prev_end}"
        assert end <= total_bytes, f"region {name} [{start}, {end}) exceeds total {total_bytes}"
        prev_end = end


# =============================================================================
# 1. Binary Layout Spec & Alignment Contracts (CPU)
# =============================================================================


def test_mla_frozen_record_sizes_and_alignment() -> None:
    """Verify exact frozen M0/K1 MLA record sizes (512+64 and 512 NoPE) and 16 B payload alignment."""
    expected_with_rope = {
        ("bf16", "bf16"): 1152,
        ("bf16", "i8"): 1104,
        ("fp8", "bf16"): 656,
        ("fp8", "i8"): 608,
        ("i8", "bf16"): 672,
        ("i8", "i8"): 608,
        ("i4", "bf16"): 416,
        ("i4", "i8"): 352,
    }
    for (c_fmt, r_fmt), exp_bytes in expected_with_rope.items():
        lay = mla_record_layout(c_fmt, r_fmt, latent_dim=512, rope_dim=64)
        assert lay.record_bytes == exp_bytes, f"{c_fmt}:{r_fmt} got {lay.record_bytes} != {exp_bytes}"
        assert lay.record_bytes % KV_RECORD_ALIGN == 0
        assert lay.latent_payload_offset % KV_RECORD_ALIGN == 0
        assert lay.rope_payload_offset % KV_RECORD_ALIGN == 0
        if lay.rope_meta_bytes > 0:
            assert lay.rope_meta_offset % 8 == 0
        if lay.latent_scales_bytes > 0:
            align = 4 if c_fmt == "fp8" else 2
            assert lay.latent_scales_offset % align == 0
        _assert_disjoint_regions(
            [
                ("latent_payload", lay.latent_payload_offset, lay.latent_payload_bytes),
                ("rope_payload", lay.rope_payload_offset, lay.rope_payload_bytes),
                ("latent_scales", lay.latent_scales_offset, lay.latent_scales_bytes),
                ("rope_meta", lay.rope_meta_offset, lay.rope_meta_bytes),
                ("latent_zps", lay.latent_zps_offset, lay.latent_zps_bytes),
            ],
            lay.record_bytes,
        )

    expected_nope = {
        "bf16": 1024,
        "fp8": 528,
        "i8": 544,
        "i4": 288,
    }
    for c_fmt, exp_bytes in expected_nope.items():
        lay = mla_record_layout(c_fmt, None, latent_dim=512, rope_dim=0)
        assert lay.record_bytes == exp_bytes, f"NoPE {c_fmt} got {lay.record_bytes} != {exp_bytes}"
        assert lay.rope_dim == 0 and lay.rope_fmt is None
        assert lay.record_bytes % KV_RECORD_ALIGN == 0
        assert lay.latent_payload_offset % KV_RECORD_ALIGN == 0
        assert mla_record_layout(c_fmt, "bf16", latent_dim=512, rope_dim=0) == lay


@pytest.mark.parametrize("kv_heads", [1, 2, 4, 8])
@pytest.mark.parametrize(
    "k_dim,v_dim",
    [(64, 64), (128, 128), (192, 192), (256, 256), (192, 128), (128, 0)],
)
@pytest.mark.parametrize(
    "k_fmt,v_fmt",
    [("bf16", "bf16"), ("fp8_mimo_g64", "fp8_mimo_g64"), ("i8", "i8"), ("i8", "i4"), ("i4", "i4")],
)
def test_gqa_payload_first_alignment_and_disjointness(
    kv_heads: int, k_dim: int, v_dim: int, k_fmt: str, v_fmt: str
) -> None:
    """Every KV head's payload must stay 16 B-aligned for Uint128 loads & paged_staging_gather_kv."""
    lay = gqa_record_layout(kv_heads, k_dim, v_dim, k_fmt, v_fmt)
    assert lay.record_bytes % KV_RECORD_ALIGN == 0
    assert lay.k_payload_offset == 0
    assert lay.k_head_payload_bytes % KV_RECORD_ALIGN == 0
    assert lay.v_payload_offset % KV_RECORD_ALIGN == 0
    if v_dim > 0:
        assert lay.v_head_payload_bytes % KV_RECORD_ALIGN == 0
    if lay.k_scales_bytes > 0:
        assert lay.k_scales_offset % lay.k_scale_elem_bytes == 0
    if lay.v_scales_bytes > 0:
        assert lay.v_scales_offset % lay.v_scale_elem_bytes == 0
    for h in range(kv_heads):
        assert (lay.k_payload_offset + h * lay.k_head_payload_bytes) % KV_RECORD_ALIGN == 0
        if v_dim > 0:
            assert (lay.v_payload_offset + h * lay.v_head_payload_bytes) % KV_RECORD_ALIGN == 0

    _assert_disjoint_regions(
        [
            ("k_payload", lay.k_payload_offset, lay.k_payload_bytes),
            ("v_payload", lay.v_payload_offset, lay.v_payload_bytes),
            ("k_scales", lay.k_scales_offset, lay.k_scales_bytes),
            ("v_scales", lay.v_scales_offset, lay.v_scales_bytes),
            ("k_zps", lay.k_zps_offset, lay.k_zps_bytes),
            ("v_zps", lay.v_zps_offset, lay.v_zps_bytes),
        ],
        lay.record_bytes,
    )

    plane = gqa_plane_layout(kv_heads, k_dim, k_fmt)
    assert plane.record_bytes % KV_RECORD_ALIGN == 0
    assert plane.head_payload_bytes % KV_RECORD_ALIGN == 0
    if v_dim == 0:
        assert plane.record_bytes == lay.record_bytes

    # MiMo legacy FP8 g64 size parity check: 4 heads, K=192, V=128 -> 1360 B.
    if (kv_heads, k_dim, v_dim, k_fmt, v_fmt) == (4, 192, 128, "fp8_mimo_g64", "fp8_mimo_g64"):
        assert lay.record_bytes == 1360


def test_gqa_ambiguous_fp8_name_rejected() -> None:
    """Plain 'fp8' must be rejected in GQA layout helpers so MiMo g64 is never confused with Qwen/Muse per-head FP8."""
    with pytest.raises(ValueError, match="unsupported GQA plane format"):
        gqa_plane_layout(4, 128, "fp8")
    with pytest.raises(ValueError, match="unsupported GQA plane format"):
        gqa_record_layout(4, 192, 128, "fp8", "fp8")


def test_sub_mul_vs_naive_fma_precision_rationale() -> None:
    """Demonstrate why unpack uses ``sub magic_z + mul s`` rather than ``fma(2^23+q, s, -(2^23+z)*s)``.

    ``(2^23 + zp)`` occupies 24 FP32 mantissa bits, so pre-multiplying by an 11-bit FP16 scale
    rounds away up to 11 bits (~0.5 * scale error) and breaks exact zero preservation (q == zp).
    """
    q = torch.arange(256, dtype=torch.float32)
    zp = torch.tensor(127.0, dtype=torch.float32)
    scale = torch.tensor(1.5, dtype=torch.float16).float()

    exact = (q - zp) * scale
    magic = float(1 << 23)
    sub_mul = ((magic + q) - (magic + zp)) * scale
    naive_fma_bias = torch.tensor(-(magic + 127.0) * 1.5, dtype=torch.float32)
    naive_fma = (magic + q).double() * scale.double() + naive_fma_bias.double()
    naive_fma = naive_fma.float()

    assert torch.equal(sub_mul.view(torch.int32), exact.view(torch.int32))
    assert sub_mul[127].item() == 0.0
    # Naive FMA destroys exact zero preservation by 0.5 (33% of a quantization step).
    assert abs(naive_fma[127].item()) >= 0.25


# =============================================================================
# 2. Adversarial & Exhaustive Bit-Exact GPU vs Torch Oracle Tests
# =============================================================================


def _make_adversarial_groups(device: torch.device, num_groups: int) -> torch.Tensor:
    """Construct edge-case 64-element BF16 groups covering ties, zeros, subnormals, inf/NaN."""
    rows: list[torch.Tensor] = []
    # 0. All +0.0
    rows.append(torch.zeros(64, dtype=torch.bfloat16))
    # 1. Mixed +0.0 and -0.0
    g = torch.zeros(64, dtype=torch.bfloat16)
    g[1::2] = -0.0
    rows.append(g)
    # 2. Constant positive
    rows.append(torch.full((64,), 3.5, dtype=torch.bfloat16))
    # 3. Constant negative
    rows.append(torch.full((64,), -7.25, dtype=torch.bfloat16))
    # 4. Exact half-integer ties around 0, +/-0.5, +/-1.5, +/-2.5, ..., +/-15.5
    tie = torch.zeros(64, dtype=torch.bfloat16)
    tie[0] = -15.0
    tie[1] = 15.0
    for i in range(2, 64):
        tie[i] = float((i - 32) / 2.0)
    rows.append(tie)
    # 5. Tiny subnormal values below FP16 min subnormal (span << 2^-24)
    tiny = torch.linspace(-1e-9, 2e-9, 64, dtype=torch.float32).to(torch.bfloat16)
    rows.append(tiny)
    # 6. Values right at FP16 subnormal / normal boundary (2^-24 .. 2^-14)
    sub = torch.linspace(-KV_FP16_MIN_SUBNORMAL * 128, KV_FP16_MIN_SUBNORMAL * 512, 64).to(
        torch.bfloat16
    )
    rows.append(sub)
    # 7. Scale overflow > FP16_MAX (65504.0 * 255)
    huge = torch.linspace(-1e8, 2e8, 64, dtype=torch.float32).to(torch.bfloat16)
    rows.append(huge)
    # 8. Extreme BF16 finite range (+/-3.3895e38) where hi - lo would overflow FP32 without clamping
    ext = torch.zeros(64, dtype=torch.bfloat16)
    ext[0] = torch.finfo(torch.bfloat16).min
    ext[1] = torch.finfo(torch.bfloat16).max
    ext[2] = -KV_INT_MAX_ABS_INPUT
    ext[3] = KV_INT_MAX_ABS_INPUT
    ext[4] = 0.0
    ext[5] = 123.5
    rows.append(ext)
    # 9. Non-finite inputs: NaN, +inf, -inf mixed with finite values
    nonfin = torch.linspace(-4.0, 6.0, 64, dtype=torch.bfloat16)
    nonfin[0] = float("nan")
    nonfin[1] = float("inf")
    nonfin[2] = float("-inf")
    nonfin[3] = 0.0
    nonfin[63] = float("nan")
    rows.append(nonfin)
    # 10. All-NaN group (must sanitize cleanly to all-zero group)
    rows.append(torch.full((64,), float("nan"), dtype=torch.bfloat16))
    # 11. All-positive non-constant (tests zero-included range for i8/i4 and raw xmin for RoPE)
    rows.append(torch.linspace(10.0, 12.0, 64, dtype=torch.bfloat16))
    # 12. All-negative non-constant
    rows.append(torch.linspace(-25.0, -20.0, 64, dtype=torch.bfloat16))
    # 13. Exact zero preservation with asymmetric skew
    skew = torch.linspace(-0.25, 19.75, 64, dtype=torch.bfloat16)
    skew[17] = 0.0
    skew[42] = -0.0
    rows.append(skew)

    gen = torch.Generator(device="cpu").manual_seed(20261129)
    while len(rows) < num_groups:
        scale = float(torch.empty(()).uniform_(0.05, 50.0, generator=gen).item())
        shift = float(torch.empty(()).uniform_(-10.0, 10.0, generator=gen).item())
        rows.append((torch.randn(64, generator=gen) * scale + shift).to(torch.bfloat16))
    return torch.stack(rows[:num_groups], dim=0).to(device=device)


@torch.inference_mode()
@pytest.mark.parametrize(
    "content_fmt,rope_fmt,rope_dim",
    [
        ("i8", "bf16", 64),
        ("i8", "i8", 64),
        ("i4", "bf16", 64),
        ("i4", "i8", 64),
        ("i8", None, 0),
        ("i4", None, 0),
    ],
)
def test_mla_pack_unpack_bit_exact_oracle_and_edge_cases(
    content_fmt: str, rope_fmt: str | None, rope_dim: int
) -> None:
    """MLA pack + prmt-unpack must be 100% bit-exact against the Torch oracle across edge cases."""
    device = require_b12x()
    layout = mla_record_layout(content_fmt, rope_fmt, latent_dim=512, rope_dim=rope_dim)
    num_tokens = 12
    page_size = 4
    num_pages = 6

    # Build tokens with adversarial 64-dim groups packed into 512-dim latents + 64-dim RoPE.
    adv = _make_adversarial_groups(device, num_tokens * 8)
    latent = adv.reshape(num_tokens, 512).contiguous()
    rope = _make_adversarial_groups(device, num_tokens).contiguous() if rope_dim > 0 else None

    # Poison cache with 0xCC so trailing pad bytes & skipped slots are verified.
    kv_cache = torch.full(
        (num_pages, page_size, layout.record_bytes), 0xCC, dtype=torch.uint8, device=device
    )
    # Include non-sequential slots and negative skip sentinels.
    slot_list = [19, -1, 0, 11, 5, -1, 22, 3, 14, 8, 23, 1]
    slots = torch.tensor(slot_list, dtype=torch.int32, device=device)

    pack_mla_int_kv(latent, rope, kv_cache, slots, layout)
    torch.cuda.synchronize(device)

    ref_records = pack_mla_record_torch(latent, rope, layout)
    ref_lat, ref_rope = unpack_mla_record_torch(ref_records, layout)

    # Check every active slot matches Torch oracle byte-for-byte, including zeroed pad bytes.
    used_slots = set()
    for t, s in enumerate(slot_list):
        if s < 0:
            continue
        used_slots.add(s)
        p, o = divmod(s, page_size)
        got = kv_cache[p, o]
        assert torch.equal(got, ref_records[t]), (
            f"MLA {content_fmt}:{rope_fmt} packed bytes mismatch at token={t} slot={s}"
        )
        if layout.pad_bytes > 0:
            assert int(got[layout.unaligned_bytes :].sum().item()) == 0

    # Verify untouched slots still hold 0xCC poison.
    for s in range(num_pages * page_size):
        if s not in used_slots:
            p, o = divmod(s, page_size)
            assert bool((kv_cache[p, o] == 0xCC).all().item())

    # Unpack active & skipped tokens; poison outputs first so skipped slots stay poisoned.
    poison_bf16 = torch.tensor(0x1234, dtype=torch.uint16).view(torch.bfloat16).item()
    lat_out = torch.full_like(latent, poison_bf16)
    rope_out = torch.full_like(rope, poison_bf16) if rope is not None else None

    unpack_mla_int_kv(kv_cache, slots, lat_out, rope_out, layout)
    torch.cuda.synchronize(device)

    for t, s in enumerate(slot_list):
        if s < 0:
            assert torch.equal(
                lat_out[t].view(torch.uint16),
                torch.full((512,), 0x1234, dtype=torch.uint16, device=device),
            )
            if rope_out is not None:
                assert torch.equal(
                    rope_out[t].view(torch.uint16),
                    torch.full((64,), 0x1234, dtype=torch.uint16, device=device),
                )
        else:
            assert torch.equal(lat_out[t].view(torch.uint16), ref_lat[t].view(torch.uint16)), (
                f"MLA {content_fmt}:{rope_fmt} unpacked latent bits mismatch at token={t}"
            )
            if rope_out is not None and ref_rope is not None:
                assert torch.equal(rope_out[t].view(torch.uint16), ref_rope[t].view(torch.uint16)), (
                    f"MLA {content_fmt}:{rope_fmt} unpacked rope bits mismatch at token={t}"
                )

    # Explicitly assert exact bitwise zero preservation (0x0000) on active token 0:
    # - Group 0 (dims 0:64): all +0.0
    # - Group 1 (dims 64:128): mixed +0.0 / -0.0
    # - Group 4 (dims 256:320): tie group containing 0.0 at index 32
    assert bool((lat_out[0, 0:128].view(torch.uint16) == 0).all().item())
    assert int(lat_out[0, 256 + 32].view(torch.uint16).item()) == 0
    # Explicitly assert RoPE constant positive/negative exact reconstruction on rope_fmt == "i8".
    if rope_fmt == "i8" and rope_out is not None:
        # Token 0 = all +0.0; Token 2 = constant positive 3.5; Token 3 = constant negative -7.25.
        assert bool((rope_out[0].view(torch.uint16) == 0).all().item())
        assert bool((rope_out[2] == 3.5).all().item())
        assert bool((rope_out[3] == -7.25).all().item())


@torch.inference_mode()
@pytest.mark.parametrize("bits,content_fmt", [(8, "i8"), (4, "i4")])
def test_exhaustive_all_65536_bf16_bit_patterns(bits: int, content_fmt: str) -> None:
    """Sweep EVERY single 16-bit BF16 pattern (0x0000..0xFFFF) through pack + prmt-unpack."""
    device = require_b12x()
    all_u16 = torch.arange(65536, dtype=torch.int32, device=device).to(torch.uint16)
    all_bf16 = all_u16.view(torch.bfloat16)
    # 65536 = 128 tokens * 512 dims (also permute so every group mixes normals, subnormals, NaN, inf).
    gen = torch.Generator(device="cpu").manual_seed(42)
    perm = torch.randperm(65536, generator=gen).to(device=device)
    latent = torch.cat([all_bf16.reshape(128, 512), all_bf16[perm].reshape(128, 512)], dim=0)
    # Also test all 65536 patterns through MLA RoPE i8 (1024 tokens * 64 dims -> take 256 tokens = 16384 patterns,
    # and run a second pass for the remaining 49152 patterns so every BF16 bit pattern hits RoPE i8 too).
    layout = mla_record_layout(content_fmt, "i8", latent_dim=512, rope_dim=64)
    num_tokens = latent.shape[0]
    page_size = 16
    num_pages = (num_tokens + page_size - 1) // page_size
    kv_cache = torch.full(
        (num_pages, page_size, layout.record_bytes), 0x5A, dtype=torch.uint8, device=device
    )
    slots = torch.arange(num_tokens, dtype=torch.int32, device=device)

    for chunk in range(4):
        rope_chunk = all_bf16[chunk * 16384 : (chunk + 1) * 16384].reshape(256, 64).contiguous()
        pack_mla_int_kv(latent, rope_chunk, kv_cache, slots, layout)
        lat_out = torch.empty_like(latent)
        rope_out = torch.empty_like(rope_chunk)
        unpack_mla_int_kv(kv_cache, slots, lat_out, rope_out, layout)
        torch.cuda.synchronize(device)

        ref_rec = pack_mla_record_torch(latent, rope_chunk, layout)
        ref_lat, ref_rope = unpack_mla_record_torch(ref_rec, layout)
        got_rec = kv_cache.reshape(-1, layout.record_bytes)[:num_tokens]
        assert torch.equal(got_rec, ref_rec), f"bits={bits} chunk={chunk} packed mismatch"
        assert torch.equal(lat_out.view(torch.uint16), ref_lat.view(torch.uint16))
        assert ref_rope is not None
        assert torch.equal(rope_out.view(torch.uint16), ref_rope.view(torch.uint16))


@torch.inference_mode()
@pytest.mark.parametrize(
    "kv_heads,k_dim,v_dim,k_fmt,v_fmt",
    [
        (4, 64, 64, "i8", "i8"),
        (4, 64, 64, "i4", "i4"),
        (4, 128, 128, "i8", "i8"),
        (4, 128, 128, "i8", "i4"),
        (4, 128, 128, "i4", "i4"),
        (4, 192, 128, "i8", "i8"),
        (4, 192, 128, "i8", "i4"),
        (4, 192, 128, "i4", "i4"),
        (2, 256, 256, "i8", "i4"),
        (3, 192, 0, "i4", "i4"),
        (2, 128, 128, "bf16", "i8"),
    ],
)
def test_gqa_pack_unpack_bit_exact_oracle(
    kv_heads: int, k_dim: int, v_dim: int, k_fmt: str, v_fmt: str
) -> None:
    """GQA/SWA pack + prmt-unpack must match Torch oracle bit-for-bit across all D=64..256 and odd/even G."""
    device = require_b12x()
    layout = gqa_record_layout(kv_heads, k_dim, v_dim, k_fmt, v_fmt)
    num_tokens = 7
    page_size = 4
    num_pages = 3

    k_groups = num_tokens * kv_heads * (k_dim // KV_INT_GROUP_SIZE)
    k = _make_adversarial_groups(device, k_groups).reshape(num_tokens, kv_heads, k_dim).contiguous()
    if v_dim > 0:
        v_groups = num_tokens * kv_heads * (v_dim // KV_INT_GROUP_SIZE)
        v = _make_adversarial_groups(device, v_groups).reshape(num_tokens, kv_heads, v_dim).contiguous()
    else:
        v = None

    kv_cache = torch.full(
        (num_pages, page_size, layout.record_bytes), 0xEE, dtype=torch.uint8, device=device
    )
    slots = torch.tensor([10, 2, -1, 7, 0, 11, 5], dtype=torch.int32, device=device)

    pack_gqa_int_kv(k, v, kv_cache, slots, layout)
    k_out = torch.empty_like(k)
    v_out = torch.empty_like(v) if v is not None else None
    unpack_gqa_int_kv(kv_cache, slots, k_out, v_out, layout)
    torch.cuda.synchronize(device)

    ref_rec = pack_gqa_record_torch(k, v, layout)
    ref_k, ref_v = unpack_gqa_record_torch(ref_rec, layout)

    for t, s in enumerate(slots.tolist()):
        if s < 0:
            continue
        p, o = divmod(s, page_size)
        got = kv_cache[p, o]
        assert torch.equal(got, ref_rec[t])
        if layout.pad_bytes > 0:
            assert int(got[layout.unaligned_bytes :].sum().item()) == 0
        # For odd-G i4 planes (D=64 -> G=1, D=192 -> G=3), verify unused high nibble of last ZP byte is 0.
        if k_fmt == "i4" and layout.k_groups_per_head % 2 == 1:
            zps = got[layout.k_zps_offset : layout.k_zps_offset + layout.k_zps_bytes].reshape(
                kv_heads, layout.k_zp_bytes_per_head
            )
            assert bool(((zps[:, -1] >> 4) == 0).all().item())
        assert torch.equal(k_out[t].view(torch.uint16), ref_k[t].view(torch.uint16))
        if v_out is not None and ref_v is not None:
            assert torch.equal(v_out[t].view(torch.uint16), ref_v[t].view(torch.uint16))


@torch.inference_mode()
def test_u8x4_and_u8x4_rope_dsl_ops_bit_exact() -> None:
    """Directly verify the 4-code prmt-widen helpers (u8x4_asym and u8x4_rope) against Torch oracle."""
    device = require_b12x()

    class _ProbeKernel:
        @cute.jit
        def __call__(
            self,
            codes_u8: cute.Tensor,
            out_asym_u8: cute.Tensor,
            out_rope_u8: cute.Tensor,
            scale_f16_bits: Uint32,
            zp: Uint32,
            rope_scale: Float32,
            rope_offset: Float32,
            stream: cuda.CUstream,
        ):
            self.kernel(
                codes_u8, out_asym_u8, out_rope_u8, scale_f16_bits, zp, rope_scale, rope_offset
            ).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

        @cute.kernel
        def kernel(
            self,
            codes_u8: cute.Tensor,
            out_asym_u8: cute.Tensor,
            out_rope_u8: cute.Tensor,
            scale_f16_bits: Uint32,
            zp: Uint32,
            rope_scale: Float32,
            rope_offset: Float32,
        ):
            tidx = Int32(cute.arch.thread_idx()[0])
            w = ld_global_nc_u32(get_ptr_as_int64(codes_u8, tidx.to(Int64) * Int64(4)))
            a0, a1 = u8x4_asym_to_bf16x2x2(w, cvt_f16_bits_to_f32(scale_f16_bits), zp)
            st_global_v2_u32(get_ptr_as_int64(out_asym_u8, tidx.to(Int64) * Int64(8)), a0, a1)
            r0, r1 = u8x4_rope_to_bf16x2x2(w, rope_scale, rope_offset)
            st_global_v2_u32(get_ptr_as_int64(out_rope_u8, tidx.to(Int64) * Int64(8)), r0, r1)

    codes = torch.arange(256, dtype=torch.uint8, device=device)
    out_asym = torch.empty(256, dtype=torch.bfloat16, device=device)
    out_rope = torch.empty(256, dtype=torch.bfloat16, device=device)
    s_f16 = torch.tensor(0.03125 + 0.001, dtype=torch.float16, device=device)
    s_bits = int(s_f16.view(torch.uint16).item())
    zp_val = 123
    r_scale = 0.017319241
    r_offset = -2.3418753

    probe = _ProbeKernel()
    compiled = cute.compile(
        probe,
        kvq._to_cute_1d(kvq._byte_base_pointer(codes), cutlass.Uint8, align=16),
        kvq._to_cute_1d(kvq._byte_base_pointer(out_asym), cutlass.Uint8, align=16),
        kvq._to_cute_1d(kvq._byte_base_pointer(out_rope), cutlass.Uint8, align=16),
        Uint32(s_bits),
        Uint32(zp_val),
        Float32(r_scale),
        Float32(r_offset),
        current_cuda_stream(),
    )
    compiled(
        kvq._to_cute_1d(kvq._byte_base_pointer(codes), cutlass.Uint8, align=16),
        kvq._to_cute_1d(kvq._byte_base_pointer(out_asym), cutlass.Uint8, align=16),
        kvq._to_cute_1d(kvq._byte_base_pointer(out_rope), cutlass.Uint8, align=16),
        Uint32(s_bits),
        Uint32(zp_val),
        Float32(r_scale),
        Float32(r_offset),
        current_cuda_stream(),
    )
    torch.cuda.synchronize(device)

    ref_asym = dequantize_group64_asym_torch(
        codes.reshape(1, 4, 64),
        s_f16.expand(1, 4),
        torch.full((1, 4), zp_val, dtype=torch.uint8, device=device),
    ).reshape(256)
    ref_rope = dequantize_group64_rope_i8_torch(
        codes.reshape(4, 64),
        torch.full((4,), r_scale, dtype=torch.float32, device=device),
        torch.full((4,), r_offset, dtype=torch.float32, device=device),
    ).reshape(256)

    assert torch.equal(out_asym.view(torch.uint16), ref_asym.view(torch.uint16))
    assert out_asym[zp_val].item() == 0.0
    assert torch.equal(out_rope.view(torch.uint16), ref_rope.view(torch.uint16))


# =============================================================================
# 3. Prefill / Decode / Verify & Lane-Layout Byte-Identity Tests
# =============================================================================


@torch.inference_mode()
@pytest.mark.parametrize("content_fmt,rope_fmt", [("i8", "bf16"), ("i8", "i8"), ("i4", "bf16"), ("i4", "i8")])
def test_mla_prefill_decode_verify_byte_identity(content_fmt: str, rope_fmt: str) -> None:
    """Identical inputs must produce byte-identical MLA KV records across decode (T=1),
    verify (T=4), prefill (multi-token CTA), and strided-32 lane-mapping writers."""
    device = require_b12x()
    layout = mla_record_layout(content_fmt, rope_fmt, latent_dim=512, rope_dim=64)
    num_tokens = 12
    page_size = 4
    num_pages = 4

    latent = _make_adversarial_groups(device, num_tokens * 8).reshape(num_tokens, 512).contiguous()
    rope = _make_adversarial_groups(device, num_tokens).contiguous()
    slots = torch.arange(num_tokens, dtype=torch.int32, device=device)

    def _new_pool(poison: int) -> torch.Tensor:
        return torch.full(
            (num_pages, page_size, layout.record_bytes), poison, dtype=torch.uint8, device=device
        )

    pool_decode = _new_pool(0x11)
    for t in range(num_tokens):
        pack_mla_int_kv(
            latent[t : t + 1], rope[t : t + 1], pool_decode, slots[t : t + 1], layout, tokens_per_cta=1
        )

    pool_verify = _new_pool(0x22)
    for start in range(0, num_tokens, 4):
        pack_mla_int_kv(
            latent[start : start + 4],
            rope[start : start + 4],
            pool_verify,
            slots[start : start + 4],
            layout,
            tokens_per_cta=1,
        )

    pool_prefill = _new_pool(0x33)
    pack_mla_int_kv(latent, rope, pool_prefill, slots, layout, tokens_per_cta=4)

    pool_strided = _new_pool(0x44)
    pack_mla_int_kv(
        latent, rope, pool_strided, slots, layout, tokens_per_cta=1, strided32_lanes=True
    )
    torch.cuda.synchronize(device)

    dec_bytes = pool_decode.reshape(-1, layout.record_bytes)[:num_tokens]
    ver_bytes = pool_verify.reshape(-1, layout.record_bytes)[:num_tokens]
    pre_bytes = pool_prefill.reshape(-1, layout.record_bytes)[:num_tokens]
    str_bytes = pool_strided.reshape(-1, layout.record_bytes)[:num_tokens]

    assert torch.equal(dec_bytes, ver_bytes)
    assert torch.equal(dec_bytes, pre_bytes)
    assert torch.equal(dec_bytes, str_bytes)


@torch.inference_mode()
@pytest.mark.parametrize(
    "k_dim,v_dim,k_fmt,v_fmt",
    [(64, 64, "i8", "i8"), (192, 128, "i8", "i4"), (192, 128, "i4", "i4"), (256, 256, "i8", "i8")],
)
def test_gqa_prefill_decode_verify_byte_identity(
    k_dim: int, v_dim: int, k_fmt: str, v_fmt: str
) -> None:
    """Identical inputs must produce byte-identical GQA KV records across decode/verify/prefill/strided32."""
    device = require_b12x()
    kv_heads = 4
    layout = gqa_record_layout(kv_heads, k_dim, v_dim, k_fmt, v_fmt)
    num_tokens = 8
    page_size = 4
    num_pages = 2

    k = _make_adversarial_groups(device, num_tokens * kv_heads * (k_dim // 64)).reshape(
        num_tokens, kv_heads, k_dim
    ).contiguous()
    v = _make_adversarial_groups(device, num_tokens * kv_heads * (v_dim // 64)).reshape(
        num_tokens, kv_heads, v_dim
    ).contiguous()
    slots = torch.arange(num_tokens, dtype=torch.int32, device=device)

    def _new_pool(poison: int) -> torch.Tensor:
        return torch.full(
            (num_pages, page_size, layout.record_bytes), poison, dtype=torch.uint8, device=device
        )

    pool_dec = _new_pool(0x11)
    for t in range(num_tokens):
        pack_gqa_int_kv(k[t : t + 1], v[t : t + 1], pool_dec, slots[t : t + 1], layout, tokens_per_cta=1)

    pool_ver = _new_pool(0x22)
    for start in range(0, num_tokens, 4):
        pack_gqa_int_kv(
            k[start : start + 4], v[start : start + 4], pool_ver, slots[start : start + 4], layout
        )

    pool_pre = _new_pool(0x33)
    pack_gqa_int_kv(k, v, pool_pre, slots, layout, tokens_per_cta=4)

    pool_str = _new_pool(0x44)
    pack_gqa_int_kv(k, v, pool_str, slots, layout, tokens_per_cta=1, strided32_lanes=True)
    torch.cuda.synchronize(device)

    dec_b = pool_dec.reshape(-1, layout.record_bytes)[:num_tokens]
    assert torch.equal(dec_b, pool_ver.reshape(-1, layout.record_bytes)[:num_tokens])
    assert torch.equal(dec_b, pool_pre.reshape(-1, layout.record_bytes)[:num_tokens])
    assert torch.equal(dec_b, pool_str.reshape(-1, layout.record_bytes)[:num_tokens])


# =============================================================================
# 4. Mandatory Int64 Big-PID Pool-Offset Tests (> 2^31 Byte Boundary)
# =============================================================================


@torch.inference_mode()
@pytest.mark.parametrize("padded_page_tail", [0, 256])
def test_mla_int64_big_pid_pool_offsets(padded_page_tail: int) -> None:
    """Pack and unpack MLA i8:i8 and i4:bf16 records parked strictly past the 2^31 byte line."""
    device = require_b12x()
    for content_fmt, rope_fmt in (("i8", "i8"), ("i4", "bf16")):
        layout = mla_record_layout(content_fmt, rope_fmt, latent_dim=512, rope_dim=64)
        page_size = 64
        page_payload_bytes = page_size * layout.record_bytes
        page_stride_bytes = page_payload_bytes + padded_page_tail
        high_page_id = torch.iinfo(torch.int32).max // page_stride_bytes + 3
        live_pages = 2
        num_pages = high_page_id + live_pages

        # Allocate large mostly-uninitialized pool whose tail exceeds 2^31 bytes.
        raw_pool = torch.empty((num_pages, page_stride_bytes), dtype=torch.uint8, device=device)
        try:
            kv_cache = raw_pool[:, :page_payload_bytes].view(num_pages, page_size, layout.record_bytes)
            assert high_page_id * kv_cache.stride(0) > torch.iinfo(torch.int32).max

            # Poison low pages (where truncated 32-bit offsets might alias) and live tail pages.
            kv_cache[:4].fill_(0xA5)
            kv_cache[high_page_id:].fill_(0x5A)

            num_tokens = 8
            latent = _make_adversarial_groups(device, num_tokens * 8).reshape(num_tokens, 512).contiguous()
            rope = _make_adversarial_groups(device, num_tokens).contiguous()
            live_slots = [
                high_page_id * page_size + 0,
                high_page_id * page_size + 17,
                high_page_id * page_size + 63,
                (high_page_id + 1) * page_size + 0,
                (high_page_id + 1) * page_size + 31,
                (high_page_id + 1) * page_size + 62,
                (high_page_id + 1) * page_size + 63,
                high_page_id * page_size + 5,
            ]
            # Deliberately use int32 slots (mirrors production slot_mapping) to catch 32-bit scaling bugs!
            slots = torch.tensor(live_slots, dtype=torch.int32, device=device)
            for s in live_slots:
                assert slot_byte_offset(
                    s,
                    page_size=page_size,
                    page_stride_bytes=page_stride_bytes,
                    record_bytes=layout.record_bytes,
                ) > torch.iinfo(torch.int32).max

            pack_mla_int_kv(latent, rope, kv_cache, slots, layout)
            lat_out = torch.empty_like(latent)
            rope_out = torch.empty_like(rope)
            unpack_mla_int_kv(kv_cache, slots, lat_out, rope_out, layout)
            torch.cuda.synchronize(device)

            # Low pages must be completely untouched.
            assert bool((kv_cache[:4] == 0xA5).all().item())

            ref_rec = pack_mla_record_torch(latent, rope, layout)
            ref_lat, ref_rope = unpack_mla_record_torch(ref_rec, layout)
            for t, s in enumerate(live_slots):
                p, o = divmod(s, page_size)
                assert torch.equal(kv_cache[p, o], ref_rec[t])
            assert torch.equal(lat_out.view(torch.uint16), ref_lat.view(torch.uint16))
            assert ref_rope is not None
            assert torch.equal(rope_out.view(torch.uint16), ref_rope.view(torch.uint16))
        finally:
            del raw_pool
            torch.cuda.empty_cache()


@torch.inference_mode()
def test_gqa_int64_big_pid_pool_offsets() -> None:
    """Pack and unpack MiMo-shape GQA (192/128, i8:i4) records strictly past the 2^31 byte line."""
    device = require_b12x()
    layout = gqa_record_layout(4, 192, 128, "i8", "i4")
    page_size = 64
    page_stride_bytes = page_size * layout.record_bytes
    high_page_id = torch.iinfo(torch.int32).max // page_stride_bytes + 3
    num_pages = high_page_id + 2

    kv_cache = torch.empty(
        (num_pages, page_size, layout.record_bytes), dtype=torch.uint8, device=device
    )
    try:
        assert high_page_id * kv_cache.stride(0) > torch.iinfo(torch.int32).max
        kv_cache[:4].fill_(0xA5)
        kv_cache[high_page_id:].fill_(0x5A)

        num_tokens = 6
        k = _make_adversarial_groups(device, num_tokens * 4 * 3).reshape(num_tokens, 4, 192).contiguous()
        v = _make_adversarial_groups(device, num_tokens * 4 * 2).reshape(num_tokens, 4, 128).contiguous()
        live_slots = [
            high_page_id * page_size + 0,
            high_page_id * page_size + 19,
            high_page_id * page_size + 63,
            (high_page_id + 1) * page_size + 1,
            (high_page_id + 1) * page_size + 44,
            (high_page_id + 1) * page_size + 63,
        ]
        slots = torch.tensor(live_slots, dtype=torch.int32, device=device)

        pack_gqa_int_kv(k, v, kv_cache, slots, layout)
        k_out = torch.empty_like(k)
        v_out = torch.empty_like(v)
        unpack_gqa_int_kv(kv_cache, slots, k_out, v_out, layout)
        torch.cuda.synchronize(device)

        assert bool((kv_cache[:4] == 0xA5).all().item())
        ref_rec = pack_gqa_record_torch(k, v, layout)
        ref_k, ref_v = unpack_gqa_record_torch(ref_rec, layout)
        for t, s in enumerate(live_slots):
            p, o = divmod(s, page_size)
            assert torch.equal(kv_cache[p, o], ref_rec[t])
        assert torch.equal(k_out.view(torch.uint16), ref_k.view(torch.uint16))
        assert ref_v is not None
        assert torch.equal(v_out.view(torch.uint16), ref_v.view(torch.uint16))
    finally:
        del kv_cache
        torch.cuda.empty_cache()


# =============================================================================
# 5. Frozen Kernel-Resolution Reuse & CUDA Graph Capture/Replay Stability
# =============================================================================


@torch.inference_mode()
def test_frozen_kernel_resolution_reuses_compiled_callable_across_live_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live token counts, pool page counts, and page strides must never trigger recompile."""
    device = require_b12x()
    clear_kv_int_quant_caches()

    mla_lay = mla_record_layout("i8", "i8", latent_dim=512, rope_dim=64)
    gqa_lay = gqa_record_layout(4, 192, 128, "i8", "i4")

    # Warm / precompile exactly 4 callables (MLA pack/unpack + GQA pack/unpack).
    mla_pool = torch.empty((4, 16, mla_lay.record_bytes), dtype=torch.uint8, device=device)
    gqa_pool = torch.empty((4, 16, gqa_lay.record_bytes), dtype=torch.uint8, device=device)
    lat0 = torch.randn((2, 512), dtype=torch.bfloat16, device=device)
    rope0 = torch.randn((2, 64), dtype=torch.bfloat16, device=device)
    k0 = torch.randn((2, 4, 192), dtype=torch.bfloat16, device=device)
    v0 = torch.randn((2, 4, 128), dtype=torch.bfloat16, device=device)
    slots0 = torch.tensor([0, 1], dtype=torch.int32, device=device)

    compile_mla_int_pack(lat0, rope0, mla_pool, slots0, mla_lay)
    compile_mla_int_unpack(mla_pool, slots0, torch.empty_like(lat0), torch.empty_like(rope0), mla_lay)
    compile_gqa_int_pack(k0, v0, gqa_pool, slots0, gqa_lay)
    compile_gqa_int_unpack(gqa_pool, slots0, torch.empty_like(k0), torch.empty_like(v0), gqa_lay)
    assert kv_int_quant_cache_size() == 4

    # Freeze compilation completely: any compile miss now fails loudly.
    def _forbid_compile(*_args, **_kwargs):
        raise AssertionError("compile_cute must not be invoked when only live request counts change")

    monkeypatch.setattr(kvq, "compile_cute", _forbid_compile)

    # Sweep diverse live token counts, pool page counts, and padded page strides.
    for live_tokens, num_pages, page_size, tail_pad in (
        (1, 2, 8, 0),
        (3, 5, 16, 64),
        (7, 3, 32, 0),
        (17, 4, 64, 128),
        (64, 6, 32, 0),
    ):
        mla_raw = torch.empty(
            (num_pages, page_size * mla_lay.record_bytes + tail_pad),
            dtype=torch.uint8,
            device=device,
        )
        mla_view = mla_raw[:, : page_size * mla_lay.record_bytes].view(
            num_pages, page_size, mla_lay.record_bytes
        )
        lat = torch.randn((live_tokens, 512), dtype=torch.bfloat16, device=device)
        rope = torch.randn((live_tokens, 64), dtype=torch.bfloat16, device=device)
        slots = torch.arange(live_tokens, dtype=torch.int32, device=device)
        pack_mla_int_kv(lat, rope, mla_view, slots, mla_lay)
        lat_out = torch.empty_like(lat)
        rope_out = torch.empty_like(rope)
        unpack_mla_int_kv(mla_view, slots, lat_out, rope_out, mla_lay)

        gqa_raw = torch.empty(
            (num_pages, page_size * gqa_lay.record_bytes + tail_pad),
            dtype=torch.uint8,
            device=device,
        )
        gqa_view = gqa_raw[:, : page_size * gqa_lay.record_bytes].view(
            num_pages, page_size, gqa_lay.record_bytes
        )
        k = torch.randn((live_tokens, 4, 192), dtype=torch.bfloat16, device=device)
        v = torch.randn((live_tokens, 4, 128), dtype=torch.bfloat16, device=device)
        pack_gqa_int_kv(k, v, gqa_view, slots, gqa_lay)
        k_out = torch.empty_like(k)
        v_out = torch.empty_like(v)
        unpack_gqa_int_kv(gqa_view, slots, k_out, v_out, gqa_lay)
        torch.cuda.synchronize(device)

        ref_lat, ref_rope = unpack_mla_record_torch(pack_mla_record_torch(lat, rope, mla_lay), mla_lay)
        assert torch.equal(lat_out.view(torch.uint16), ref_lat.view(torch.uint16))
        assert ref_rope is not None
        assert torch.equal(rope_out.view(torch.uint16), ref_rope.view(torch.uint16))

        ref_k, ref_v = unpack_gqa_record_torch(pack_gqa_record_torch(k, v, gqa_lay), gqa_lay)
        assert torch.equal(k_out.view(torch.uint16), ref_k.view(torch.uint16))
        assert ref_v is not None
        assert torch.equal(v_out.view(torch.uint16), ref_v.view(torch.uint16))

    assert kv_int_quant_cache_size() == 4


@torch.inference_mode()
def test_cuda_graph_capture_and_replay_stability() -> None:
    """Verify CUDA graph capture/replay with stable addresses, varying active slots, and fail-closed miss."""
    device = require_b12x()
    clear_kv_int_quant_caches()

    mla_lay = mla_record_layout("i4", "i8", latent_dim=512, rope_dim=64)
    gqa_lay = gqa_record_layout(4, 192, 128, "i8", "i4")
    cap_tokens = 8
    page_size = 8
    num_pages = 4

    mla_pool = torch.zeros((num_pages, page_size, mla_lay.record_bytes), dtype=torch.uint8, device=device)
    gqa_pool = torch.zeros((num_pages, page_size, gqa_lay.record_bytes), dtype=torch.uint8, device=device)
    lat = torch.randn((cap_tokens, 512), dtype=torch.bfloat16, device=device)
    rope = torch.randn((cap_tokens, 64), dtype=torch.bfloat16, device=device)
    lat_out = torch.empty_like(lat)
    rope_out = torch.empty_like(rope)
    k = torch.randn((cap_tokens, 4, 192), dtype=torch.bfloat16, device=device)
    v = torch.randn((cap_tokens, 4, 128), dtype=torch.bfloat16, device=device)
    k_out = torch.empty_like(k)
    v_out = torch.empty_like(v)
    slots = torch.arange(cap_tokens, dtype=torch.int32, device=device)

    # Verify fail-closed compile miss during CUDA graph capture on uncompiled shape.
    uncompiled_lay = mla_record_layout("i8", None, latent_dim=512, rope_dim=0)
    uncompiled_pool = torch.zeros(
        (2, page_size, uncompiled_lay.record_bytes), dtype=torch.uint8, device=device
    )
    bad_graph = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="compile miss during CUDA graph capture"):
        with torch.cuda.graph(bad_graph):
            pack_mla_int_kv(lat, None, uncompiled_pool, slots, uncompiled_lay)
    del bad_graph

    # Precompile exact specializations before graph capture.
    compile_mla_int_pack(lat, rope, mla_pool, slots, mla_lay)
    compile_mla_int_unpack(mla_pool, slots, lat_out, rope_out, mla_lay)
    compile_gqa_int_pack(k, v, gqa_pool, slots, gqa_lay)
    compile_gqa_int_unpack(gqa_pool, slots, k_out, v_out, gqa_lay)
    torch.cuda.synchronize(device)

    addresses = (
        mla_pool.data_ptr(),
        gqa_pool.data_ptr(),
        lat_out.data_ptr(),
        rope_out.data_ptr(),
        k_out.data_ptr(),
        v_out.data_ptr(),
    )

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        pack_mla_int_kv(lat, rope, mla_pool, slots, mla_lay)
        unpack_mla_int_kv(mla_pool, slots, lat_out, rope_out, mla_lay)
        pack_gqa_int_kv(k, v, gqa_pool, slots, gqa_lay)
        unpack_gqa_int_kv(gqa_pool, slots, k_out, v_out, gqa_lay)

    # Replay across varying active slot counts (using -1 skip sentinels for inactive capacity slots).
    slot_schedules = [
        [0, -1, -1, -1, -1, -1, -1, -1],
        [3, 9, 15, -1, -1, -1, -1, -1],
        [31, 24, 17, 10, 5, 2, -1, -1],
        [7, 6, 5, 4, 3, 2, 1, 0],
    ]
    for step, sched in enumerate(slot_schedules):
        torch.manual_seed(1000 + step)
        lat.copy_(torch.randn((cap_tokens, 512), dtype=torch.bfloat16, device=device) * (step + 1))
        rope.copy_(torch.randn((cap_tokens, 64), dtype=torch.bfloat16, device=device) * (step + 1))
        k.copy_(torch.randn((cap_tokens, 4, 192), dtype=torch.bfloat16, device=device) * (step + 1))
        v.copy_(torch.randn((cap_tokens, 4, 128), dtype=torch.bfloat16, device=device) * (step + 1))
        slots.copy_(torch.tensor(sched, dtype=torch.int32, device=device))
        lat_out.fill_(float("nan"))
        rope_out.fill_(float("nan"))
        k_out.fill_(float("nan"))
        v_out.fill_(float("nan"))

        graph.replay()
        torch.cuda.synchronize(device)

        assert (
            mla_pool.data_ptr(),
            gqa_pool.data_ptr(),
            lat_out.data_ptr(),
            rope_out.data_ptr(),
            k_out.data_ptr(),
            v_out.data_ptr(),
        ) == addresses

        ref_lat, ref_rope = unpack_mla_record_torch(pack_mla_record_torch(lat, rope, mla_lay), mla_lay)
        ref_k, ref_v = unpack_gqa_record_torch(pack_gqa_record_torch(k, v, gqa_lay), gqa_lay)
        for t, s in enumerate(sched):
            if s < 0:
                continue
            assert torch.equal(lat_out[t].view(torch.uint16), ref_lat[t].view(torch.uint16))
            assert ref_rope is not None
            assert torch.equal(rope_out[t].view(torch.uint16), ref_rope[t].view(torch.uint16))
            assert torch.equal(k_out[t].view(torch.uint16), ref_k[t].view(torch.uint16))
            assert ref_v is not None
            assert torch.equal(v_out[t].view(torch.uint16), ref_v[t].view(torch.uint16))
    del graph


# =============================================================================
# 6. Independent Round-Trip Accuracy, Subnormal cvt.rp, Exact Zero & M0 Tie Check
# =============================================================================


def _bf16_half_ulp(x: torch.Tensor) -> torch.Tensor:
    """Upper bound on BF16 rounding error (0.5 ULP of BF16, 7 mantissa bits -> 2^-8 * |x| + min_subnormal)."""
    return x.abs().double() * (2.0**-7) + (2.0**-133)


@torch.inference_mode()
def test_independent_roundtrip_accuracy_subnormal_rp_and_exact_zero() -> None:
    """Independent accuracy anchor (no shared oracle helpers): verifies |x - x_hat| <= 0.5*s + bf16_eps
    for normal & subnormal FP16 scales, MiMo-V +-1e-4 non-clipping via cvt.rp, bitwise exact zero,
    and standalone naive float64 round-trip cosine/sign parity."""
    device = require_b12x()
    gen = torch.Generator(device="cpu").manual_seed(20261130)

    # --- A. MLA i8:i8 & i4:bf16 normal scales + subnormal +-1e-4 MiMo-V case + exact zeros ---
    for content_fmt, rope_fmt, qmax in (("i8", "i8", 255), ("i4", "bf16", 15)):
        layout = mla_record_layout(content_fmt, rope_fmt, latent_dim=512, rope_dim=64)
        num_tokens = 8
        # Build realistic mixed-magnitude + skewed groups with explicit +0.0 / -0.0 entries.
        lat_cpu = torch.randn((num_tokens, 8, 64), generator=gen, dtype=torch.float32) * 3.0
        lat_cpu[0, 0] = torch.linspace(-1e-4, 1e-4, 64)  # Review #13 MiMo-V subnormal case!
        lat_cpu[0, 1] = torch.linspace(-5e-5, 5e-5, 64)  # Deeper subnormal FP16 scale
        lat_cpu[0, 2] = torch.linspace(-2e-3, 3e-3, 64)  # Subnormal i8 / normal i4 boundary
        lat_cpu[0, 3] = torch.linspace(-0.25, 19.75, 64)  # Strongly skewed positive
        lat_cpu[0, 4] = torch.linspace(-30.0, 0.5, 64)  # Strongly skewed negative
        # Inject explicit +0.0 and -0.0 into every group to verify bitwise exact zero preservation.
        lat_cpu[:, :, 7] = 0.0
        lat_cpu[:, :, 39] = -0.0
        latent = lat_cpu.reshape(num_tokens, 512).to(dtype=torch.bfloat16, device=device).contiguous()

        rope_cpu = torch.randn((num_tokens, 64), generator=gen, dtype=torch.float32) * 2.5
        rope_cpu[0] = torch.linspace(0.0, 4.0, 64)  # xmin == 0.0 -> index 0 must reconstruct exact 0.0
        rope_cpu[1] = 0.0  # all-zero RoPE group
        rope = rope_cpu.to(dtype=torch.bfloat16, device=device).contiguous()

        pool = torch.zeros((2, 4, layout.record_bytes), dtype=torch.uint8, device=device)
        slots = torch.arange(num_tokens, dtype=torch.int32, device=device)
        pack_mla_int_kv(latent, rope, pool, slots, layout)
        lat_out = torch.empty_like(latent)
        rope_out = torch.empty_like(rope)
        unpack_mla_int_kv(pool, slots, lat_out, rope_out, layout)
        torch.cuda.synchronize(device)

        # Read raw FP16 scales directly from GPU cache bytes (independent of oracle code).
        flat_pool = pool.reshape(num_tokens, layout.record_bytes)
        raw_scales = (
            flat_pool[:, layout.latent_scales_offset : layout.latent_scales_offset + layout.latent_scales_bytes]
            .contiguous()
            .view(torch.float16)
            .reshape(num_tokens, 8)
            .double()
        )
        # Verify cvt.rp guarantees stored scale >= (hi - lo) / qmax on every group (zero clipping!).
        x_g = latent.double().reshape(num_tokens, 8, 64)
        lo_g = x_g.amin(dim=-1).clamp_max(0.0)
        hi_g = x_g.amax(dim=-1).clamp_min(0.0)
        ideal_scale = (hi_g - lo_g) / float(qmax)
        assert bool((raw_scales >= ideal_scale - 1e-12).all().item())

        # Explicitly check Review #13's exact MiMo-V +-1e-4 i8 group: scale must be 14*2^-24 (not RN 13*2^-24).
        if content_fmt == "i8":
            got_mimo_s = float(raw_scales[0, 0].item())
            assert got_mimo_s == pytest.approx(14.0 * (2.0**-24), rel=0, abs=1e-12)

        # Every element across BOTH normal and subnormal scales must satisfy |x - x_hat| <= 0.5*s + bf16_eps!
        xhat_g = lat_out.double().reshape(num_tokens, 8, 64)
        err = (x_g - xhat_g).abs()
        bound = 0.5 * raw_scales.unsqueeze(-1) + _bf16_half_ulp(xhat_g)
        assert bool((err <= bound).all().item()), (
            f"MLA {content_fmt} exceeded 0.5*scale bound: max excess={(err - bound).max().item()}"
        )

        # Independent sign/cosine check against raw input (catches any shared sign/zp bug!).
        cos = torch.nn.functional.cosine_similarity(
            latent.float().reshape(-1), lat_out.float().reshape(-1), dim=0
        ).item()
        assert cos > (0.9999 if content_fmt == "i8" else 0.99), f"unexpected cosine={cos}"

        # Exact bitwise zero preservation (0x0000) on ALL injected +0.0 and -0.0 entries!
        z_bits = lat_out.reshape(num_tokens, 8, 64)[:, :, [7, 39]].view(torch.uint16)
        assert bool((z_bits == 0).all().item()), f"MLA {content_fmt} broke exact zero preservation"

        # Independent RoPE i8 round-trip bound + exact zero check.
        if rope_fmt == "i8":
            r_meta = (
                flat_pool[:, layout.rope_meta_offset : layout.rope_meta_offset + 8]
                .contiguous()
                .view(torch.float32)
            )
            r_scale = r_meta[:, 0].double().unsqueeze(-1)
            r_err = (rope.double() - rope_out.double()).abs()
            r_bound = 0.5 * r_scale + _bf16_half_ulp(rope_out.double()) + 1e-6
            assert bool((r_err <= r_bound).all().item())
            assert int(rope_out[0, 0].view(torch.uint16).item()) == 0
            assert bool((rope_out[1].view(torch.uint16) == 0).all().item())
            r_cos = torch.nn.functional.cosine_similarity(
                rope.float().reshape(-1), rope_out.float().reshape(-1), dim=0
            ).item()
            assert r_cos > 0.9999

    # --- B. GQA 192/128 i8:i4 independent accuracy, subnormal non-clipping, & exact zero ---
    gqa_lay = gqa_record_layout(4, 192, 128, "i8", "i4")
    num_tokens = 6
    k_cpu = torch.randn((num_tokens, 4, 3, 64), generator=gen, dtype=torch.float32) * 4.0
    v_cpu = torch.randn((num_tokens, 4, 2, 64), generator=gen, dtype=torch.float32) * 2.0
    k_cpu[0, 0, 0] = torch.linspace(-1e-4, 1e-4, 64)
    v_cpu[0, 0, 0] = torch.linspace(-1e-4, 1e-4, 64)
    k_cpu[:, :, :, 11] = 0.0
    k_cpu[:, :, :, 53] = -0.0
    v_cpu[:, :, :, 5] = 0.0
    v_cpu[:, :, :, 61] = -0.0
    k = k_cpu.reshape(num_tokens, 4, 192).to(dtype=torch.bfloat16, device=device).contiguous()
    v = v_cpu.reshape(num_tokens, 4, 128).to(dtype=torch.bfloat16, device=device).contiguous()

    gqa_pool = torch.zeros((2, 4, gqa_lay.record_bytes), dtype=torch.uint8, device=device)
    slots = torch.arange(num_tokens, dtype=torch.int32, device=device)
    pack_gqa_int_kv(k, v, gqa_pool, slots, gqa_lay)
    k_out = torch.empty_like(k)
    v_out = torch.empty_like(v)
    unpack_gqa_int_kv(gqa_pool, slots, k_out, v_out, gqa_lay)
    torch.cuda.synchronize(device)

    flat_gqa = gqa_pool.reshape(-1, gqa_lay.record_bytes)[:num_tokens]
    ks = (
        flat_gqa[:, gqa_lay.k_scales_offset : gqa_lay.k_scales_offset + gqa_lay.k_scales_bytes]
        .contiguous()
        .view(torch.float16)
        .reshape(num_tokens, 4, 3)
        .double()
    )
    vs = (
        flat_gqa[:, gqa_lay.v_scales_offset : gqa_lay.v_scales_offset + gqa_lay.v_scales_bytes]
        .contiguous()
        .view(torch.float16)
        .reshape(num_tokens, 4, 2)
        .double()
    )
    k_err = (k.double().reshape(num_tokens, 4, 3, 64) - k_out.double().reshape(num_tokens, 4, 3, 64)).abs()
    v_err = (v.double().reshape(num_tokens, 4, 2, 64) - v_out.double().reshape(num_tokens, 4, 2, 64)).abs()
    assert bool((k_err <= 0.5 * ks.unsqueeze(-1) + _bf16_half_ulp(k_out.double().reshape(num_tokens, 4, 3, 64))).all().item())
    assert bool((v_err <= 0.5 * vs.unsqueeze(-1) + _bf16_half_ulp(v_out.double().reshape(num_tokens, 4, 2, 64))).all().item())
    assert bool((k_out.reshape(num_tokens, 4, 3, 64)[:, :, :, [11, 53]].view(torch.uint16) == 0).all().item())
    assert bool((v_out.reshape(num_tokens, 4, 2, 64)[:, :, :, [5, 61]].view(torch.uint16) == 0).all().item())
    assert torch.nn.functional.cosine_similarity(k.float().reshape(-1), k_out.float().reshape(-1), dim=0).item() > 0.9999
    assert torch.nn.functional.cosine_similarity(v.float().reshape(-1), v_out.float().reshape(-1), dim=0).item() > 0.99


def test_tie_rounding_vs_m0_rni_x_over_s_plus_zp() -> None:
    """Reconcile K1's frozen ``clamp(rni(x/s) + zp, 0, qmax)`` vs M0's ``clamp(rni(x/s + zp), 0, qmax)``.

    Both preserve exact zero and satisfy ``|x - x_hat| <= 0.5*s + bf16_eps``; they differ only by
    <= 1 code on exact half-integer ties with odd ``zp`` (~0.03-0.04% on normal data, up to
    ~0.41% on tiny-group data).
    """
    gen = torch.Generator(device="cpu").manual_seed(777)
    x = (torch.randn((2048, 64), generator=gen) * 3.5 + 0.4).to(torch.bfloat16)

    for bits in (8, 4):
        qmax = (1 << bits) - 1
        q_k1, s_f16, zp_u8 = quantize_group64_asym_torch(x, bits=bits)
        s = s_f16.float().unsqueeze(-1)
        zp_f = zp_u8.float().unsqueeze(-1)
        xf = x.float().reshape(2048, 1, 64)
        q_m0 = torch.round(xf / s + zp_f).clamp(0.0, float(qmax)).to(torch.uint8)

        diff = (q_k1.to(torch.int32) - q_m0.to(torch.int32)).abs()
        assert int(diff.max().item()) <= 1
        frac_diff = float((diff > 0).float().mean().item())
        assert frac_diff < 0.002, f"bits={bits} unexpected disagreement rate {frac_diff}"

        # Both formulas satisfy the exact 0.5*scale + bf16_eps reconstruction bound.
        xhat_k1 = dequantize_group64_asym_torch(q_k1, s_f16, zp_u8).reshape(2048, 64)
        xhat_m0 = dequantize_group64_asym_torch(q_m0, s_f16, zp_u8).reshape(2048, 64)
        s_flat = s_f16.double()
        assert bool(((x.double() - xhat_k1.double()).abs() <= 0.5 * s_flat + _bf16_half_ulp(xhat_k1.double())).all().item())
        assert bool(((x.double() - xhat_m0.double()).abs() <= 0.5 * s_flat + _bf16_half_ulp(xhat_m0.double())).all().item())


# =============================================================================
# 7. Non-512 Latent Internal Gap Zeroing, Thread-Layout Helper & Alignment Checks
# =============================================================================


@torch.inference_mode()
@pytest.mark.parametrize("content_fmt", ["i8", "i4"])
def test_mla_non512_latent_internal_gap_zeroed(content_fmt: str) -> None:
    """Non-512 latent widths (e.g. latent_dim=192, G=3) have a 2 B internal gap before 8 B-aligned
    RoPE metadata; pack must zero that gap so stale pool bytes never leak."""
    device = require_b12x()
    layout = mla_record_layout(content_fmt, "i8", latent_dim=192, rope_dim=64)
    assert layout.rope_meta_gap_bytes == 2
    assert layout.rope_meta_offset % 8 == 0

    num_tokens = 4
    latent = _make_adversarial_groups(device, num_tokens * 3).reshape(num_tokens, 192).contiguous()
    rope = _make_adversarial_groups(device, num_tokens).contiguous()
    pool = torch.full((1, 4, layout.record_bytes), 0xCC, dtype=torch.uint8, device=device)
    slots = torch.arange(num_tokens, dtype=torch.int32, device=device)

    pack_mla_int_kv(latent, rope, pool, slots, layout)
    lat_out = torch.empty_like(latent)
    rope_out = torch.empty_like(rope)
    unpack_mla_int_kv(pool, slots, lat_out, rope_out, layout)
    torch.cuda.synchronize(device)

    ref_rec = pack_mla_record_torch(latent, rope, layout)
    ref_lat, ref_rope = unpack_mla_record_torch(ref_rec, layout)
    got_rec = pool.reshape(num_tokens, layout.record_bytes)

    gap = got_rec[:, layout.rope_meta_gap_offset : layout.rope_meta_gap_offset + layout.rope_meta_gap_bytes]
    assert int(gap.sum().item()) == 0, "internal alignment gap before rope_meta was not zeroed"
    assert torch.equal(got_rec, ref_rec)
    assert torch.equal(lat_out.view(torch.uint16), ref_lat.view(torch.uint16))
    assert ref_rope is not None
    assert torch.equal(rope_out.view(torch.uint16), ref_rope.view(torch.uint16))


@torch.inference_mode()
def test_thread_layout_agnostic_scale_zp_helpers_bit_exact() -> None:
    """A 1-thread-per-group writer calling compute_asym_scale_zp + quantize_value_u_asym and
    compute_rope_i8_scale_offset + quantize_value_u8_rope must match the 32-lane warp kernel byte-for-byte."""
    device = require_b12x()

    class _SingleThreadPerGroupPack:
        @cute.jit
        def __call__(
            self,
            lat_u8: cute.Tensor,
            rope_u8: cute.Tensor,
            out_lat_q: cute.Tensor,
            out_lat_s: cute.Tensor,
            out_lat_z: cute.Tensor,
            out_rope_q: cute.Tensor,
            out_rope_meta: cute.Tensor,
            stream: cuda.CUstream,
        ):
            self.kernel(
                lat_u8, rope_u8, out_lat_q, out_lat_s, out_lat_z, out_rope_q, out_rope_meta
            ).launch(grid=(1, 1, 1), block=(8, 1, 1), stream=stream)

        @cute.kernel
        def kernel(
            self,
            lat_u8: cute.Tensor,
            rope_u8: cute.Tensor,
            out_lat_q: cute.Tensor,
            out_lat_s: cute.Tensor,
            out_lat_z: cute.Tensor,
            out_rope_q: cute.Tensor,
            out_rope_meta: cute.Tensor,
        ):
            g = Int32(cute.arch.thread_idx()[0])
            src = get_ptr_as_int64(lat_u8, g.to(Int64) * Int64(128))
            lo = Float32(0.0)
            hi = Float32(0.0)
            for i in range(64):
                v = sanitize_f32_for_kv_quant(
                    bf16_bits_to_f32(ld_global_nc_u16(src + Int64(i) * Int64(2)))
                )
                lo = fmin_f32(lo, v)
                hi = fmax_f32(hi, v)
            s_bits, scale, zp = compute_asym_scale_zp(lo, hi, 255)
            st_global_u16(get_ptr_as_int64(out_lat_s, g.to(Int64) * Int64(2)), s_bits)
            st_global_u8(get_ptr_as_int64(out_lat_z, g.to(Int64)), cutlass.Uint8(zp & Int32(0xFF)))
            for i in range(64):
                v = sanitize_f32_for_kv_quant(
                    bf16_bits_to_f32(ld_global_nc_u16(src + Int64(i) * Int64(2)))
                )
                q = Int32(0)
                if scale > Float32(0.0):
                    q = quantize_value_u_asym(v, scale, zp, 255)
                st_global_u8(
                    get_ptr_as_int64(out_lat_q, g.to(Int64) * Int64(64) + Int64(i)),
                    cutlass.Uint8(q & Int32(0xFF)),
                )
            if g == Int32(0):
                rsrc = get_ptr_as_int64(rope_u8, Int64(0))
                v0 = sanitize_f32_for_kv_quant(bf16_bits_to_f32(ld_global_nc_u16(rsrc)))
                xmin = v0
                xmax = v0
                for i in range(1, 64):
                    v = sanitize_f32_for_kv_quant(
                        bf16_bits_to_f32(ld_global_nc_u16(rsrc + Int64(i) * Int64(2)))
                    )
                    xmin = fmin_f32(xmin, v)
                    xmax = fmax_f32(xmax, v)
                rs, ro = compute_rope_i8_scale_offset(xmin, xmax)
                st_global_v2_f32(get_ptr_as_int64(out_rope_meta, Int64(0)), rs, ro)
                for i in range(64):
                    v = sanitize_f32_for_kv_quant(
                        bf16_bits_to_f32(ld_global_nc_u16(rsrc + Int64(i) * Int64(2)))
                    )
                    q = Int32(0)
                    if rs > Float32(0.0):
                        q = quantize_value_u8_rope(v, rs, ro)
                    st_global_u8(
                        get_ptr_as_int64(out_rope_q, Int64(i)), cutlass.Uint8(q & Int32(0xFF))
                    )

    layout = mla_record_layout("i8", "i8", latent_dim=512, rope_dim=64)
    latent = _make_adversarial_groups(device, 8).reshape(1, 512).contiguous()
    rope = _make_adversarial_groups(device, 1).contiguous()
    out_lat_q = torch.empty(512, dtype=torch.uint8, device=device)
    out_lat_s = torch.empty(8, dtype=torch.float16, device=device)
    out_lat_z = torch.empty(8, dtype=torch.uint8, device=device)
    out_rope_q = torch.empty(64, dtype=torch.uint8, device=device)
    out_rope_meta = torch.empty(2, dtype=torch.float32, device=device)

    probe = _SingleThreadPerGroupPack()
    compiled = cute.compile(
        probe,
        kvq._to_cute_1d(kvq._byte_base_pointer(latent), cutlass.Uint8, align=16),
        kvq._to_cute_1d(kvq._byte_base_pointer(rope), cutlass.Uint8, align=16),
        kvq._to_cute_1d(kvq._byte_base_pointer(out_lat_q), cutlass.Uint8, align=16),
        kvq._to_cute_1d(kvq._byte_base_pointer(out_lat_s), cutlass.Uint8, align=16),
        kvq._to_cute_1d(kvq._byte_base_pointer(out_lat_z), cutlass.Uint8, align=16),
        kvq._to_cute_1d(kvq._byte_base_pointer(out_rope_q), cutlass.Uint8, align=16),
        kvq._to_cute_1d(kvq._byte_base_pointer(out_rope_meta), cutlass.Uint8, align=16),
        current_cuda_stream(),
    )
    compiled(
        kvq._to_cute_1d(kvq._byte_base_pointer(latent), cutlass.Uint8, align=16),
        kvq._to_cute_1d(kvq._byte_base_pointer(rope), cutlass.Uint8, align=16),
        kvq._to_cute_1d(kvq._byte_base_pointer(out_lat_q), cutlass.Uint8, align=16),
        kvq._to_cute_1d(kvq._byte_base_pointer(out_lat_s), cutlass.Uint8, align=16),
        kvq._to_cute_1d(kvq._byte_base_pointer(out_lat_z), cutlass.Uint8, align=16),
        kvq._to_cute_1d(kvq._byte_base_pointer(out_rope_q), cutlass.Uint8, align=16),
        kvq._to_cute_1d(kvq._byte_base_pointer(out_rope_meta), cutlass.Uint8, align=16),
        current_cuda_stream(),
    )

    pool = torch.zeros((1, 1, layout.record_bytes), dtype=torch.uint8, device=device)
    slots = torch.tensor([0], dtype=torch.int32, device=device)
    pack_mla_int_kv(latent, rope, pool, slots, layout)
    torch.cuda.synchronize(device)

    warp_rec = pool[0, 0]
    assert torch.equal(out_lat_q, warp_rec[layout.latent_payload_offset : layout.latent_payload_offset + 512])
    assert torch.equal(
        out_lat_s.view(torch.uint8),
        warp_rec[layout.latent_scales_offset : layout.latent_scales_offset + 16],
    )
    assert torch.equal(out_lat_z, warp_rec[layout.latent_zps_offset : layout.latent_zps_offset + 8])
    assert torch.equal(out_rope_q, warp_rec[layout.rope_payload_offset : layout.rope_payload_offset + 64])
    assert torch.equal(
        out_rope_meta.view(torch.uint8),
        warp_rec[layout.rope_meta_offset : layout.rope_meta_offset + 8],
    )


@torch.inference_mode()
def test_launcher_rejects_misaligned_pointers_and_strides() -> None:
    """Launchers must fail closed with ValueError on misaligned base pointers or strides."""
    device = require_b12x()
    mla_lay = mla_record_layout("i8", "i8", latent_dim=512, rope_dim=64)
    lat = torch.zeros((2, 512), dtype=torch.bfloat16, device=device)
    rope = torch.zeros((2, 64), dtype=torch.bfloat16, device=device)
    slots = torch.tensor([0, 1], dtype=torch.int32, device=device)
    good_pool = torch.zeros((2, 4, mla_lay.record_bytes), dtype=torch.uint8, device=device)

    # 1. Misaligned kv_cache base pointer (+4 bytes)
    raw = torch.zeros(2 * 4 * mla_lay.record_bytes + 16, dtype=torch.uint8, device=device)
    bad_base_pool = raw[4 : 4 + 2 * 4 * mla_lay.record_bytes].view(2, 4, mla_lay.record_bytes)
    with pytest.raises(ValueError, match="base pointer"):
        pack_mla_int_kv(lat, rope, bad_base_pool, slots, mla_lay)

    # 2. Misaligned kv_cache page stride (tail_pad = 4 bytes)
    raw_stride = torch.zeros((2, 4 * mla_lay.record_bytes + 4), dtype=torch.uint8, device=device)
    bad_stride_pool = raw_stride[:, : 4 * mla_lay.record_bytes].view(2, 4, mla_lay.record_bytes)
    with pytest.raises(ValueError, match="page stride"):
        pack_mla_int_kv(lat, rope, bad_stride_pool, slots, mla_lay)

    # 3. Misaligned BF16 input base pointer (+2 bytes)
    raw_bf16 = torch.zeros(2 * 512 + 8, dtype=torch.bfloat16, device=device)
    bad_lat_base = raw_bf16[1 : 1 + 2 * 512].view(2, 512)
    with pytest.raises(ValueError, match="base pointer"):
        pack_mla_int_kv(bad_lat_base, rope, good_pool, slots, mla_lay)

    # 4. Misaligned BF16 row byte stride (row_stride = 513 BF16 = 1026 bytes, not multiple of 16)
    bad_lat_stride = torch.zeros((2, 513), dtype=torch.bfloat16, device=device)[:, :512]
    with pytest.raises(ValueError, match="row byte stride"):
        pack_mla_int_kv(bad_lat_stride, rope, good_pool, slots, mla_lay)
