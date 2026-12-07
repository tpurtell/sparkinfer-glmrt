"""Comprehensive tests for GQA Block-Mean-Subtract (BMS) sealkv_i4 (#403 / RFC #402 R3).

Covers all acceptance gates G1-G7:
  - CPU golden-vector bit-exact parity against RFC #402 R3 / #411 (SHA-256 + layouts + zero-overflow mean)
  - Pre-AOT SMEM guard for selected-position BMS kernels
  - G1: CuTe writer, 64-tok sealer, and unpack bit-exact vs Torch oracle across D={64,128,192,256},
        kv_heads={1,2,4,8}, MiMo K192/V128, i4m & i8:i4m, single-plane & combined-row, adversarial inputs
  - G2: Prefill direct-rows seal == decode staging seal byte-for-byte on identical BF16 rows
  - G3: All-open i4m / i8:i4m attention bitwise identical to K1 i4 / i8:i4 on forward_extend_generic
        (decode, prefill extend, MSA) and _selected_forward (D256 combined + D192 planar)
  - G4: Sealed + mixed open/sealed attention oracle + exact spec == decode bitwise invariance (rows 1..64)
  - G5: Big-pid Int64 (page_id * page_stride > 2^32) across writer, sealer, unpack, and both attention kernels
  - G6: Poisoned 0xFF pool header-zero invariant (sanitizer targets also reuse these paths)
  - G7: CUDA graph capture/replay across 1-3 page boundaries bitwise identical to eager +
        frozen kernel resolution across varying live token/row/seal counts
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import struct

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import pytest
import torch
import torch.nn.functional as F
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32

from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.compiler import run_compiled
from b12x._lib.intrinsics import (
    fabs_f32,
    fmax_f32,
    get_ptr_as_int64,
    ld_global_nc_u32,
    st_global_u8,
    st_global_u16,
)
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x._lib.utils import current_cuda_stream, make_ptr
from b12x.attention._shared.gqa_int_cache import (
    GQA_BMS_FORMATS,
    GQA_INT_FORMATS,
    integer_bms_channels,
    integer_page_layout,
    integer_record_layout,
)
from b12x.attention._shared.kv_int_quant import (
    KV_BMS_BLOCK_ROWS,
    KV_BMS_PAGE_VERSION,
    KV_BMS_SEAL_ROWS,
    KV_SEALKV_I4_QMAX,
    allocate_bms_kv_cache,
    bms_header_byte_offset,
    bms_mean16_pairwise_f32,
    bms_mean16_torch,
    bms_page_layout,
    compile_gqa_bms_open_pack,
    compile_gqa_bms_seal,
    compile_gqa_bms_seal_from_kv,
    compile_gqa_int_pack,
    compile_gqa_int_unpack,
    compute_sealkv_i4_scale,
    cvt_f16_bits_to_f32,
    dequantize_sealkv_i4_header_torch,
    dequantize_sealkv_i4_scalar,
    gqa_bms_page_layout,
    gqa_record_layout,
    ld_global_nc_u16,
    mla_bms_page_layout,
    mla_record_layout,
    pack_gqa_bms_open_kv,
    pack_gqa_int_kv,
    pack_gqa_record_torch,
    pack_sealkv_i4_plane_torch,
    quantize_sealkv_i4_header_torch,
    quantize_value_sealkv_i4,
    sanitize_f32_for_kv_quant,
    seal_bms_page_torch,
    seal_gqa_bms_page_torch,
    seal_gqa_bms_pages,
    seal_gqa_bms_pages_from_kv,
    sealkv_i4_gqa_header_layout,
    sealkv_i4_mla_header_layout,
    sealkv_i4_pack_pair,
    sealkv_i4_plane_layout,
    sealkv_i4x8_to_f32x8,
    slot_to_bms_header_ptr,
    unpack_gqa_bms_page_torch,
    unpack_gqa_int_kv,
    unpack_sealkv_i4_plane_torch,
    warp_max_f32,
)
from b12x.attention.paged._selected_forward import (
    _MAX_SELECTED_FORWARD_SMEM_BYTES,
    _SparseGqaMergeKernel,
)
from b12x.attention.paged.forward_extend_generic import PagedForwardKernel
from b12x.attention.paged.traits import PagedForwardTraits

from ..conftest import require_b12x


# ---------------------------------------------------------------------------
# CPU / Contract / Golden Vector Tests (RFC #402 R3 + #411)
# ---------------------------------------------------------------------------

_GOLDEN_4X64_SHA256 = "9fbfae0a10abae16b265b19ee0b53b62a76e137dbb301ca2f39d4012f76616a9"
_GOLDEN_4X64_SCALES = [0x3400, 0x7BFF, 0x31F2, 0x0003]


def _f32_scalar(v: float) -> float:
    return struct.unpack("<f", struct.pack("<f", v))[0]


def test_sealkv_i4_golden_plane_vector_sha256() -> None:
    """Bit-exact cross-repo parity against RFC #402 R3 / #411 golden 4x64 plane vector."""
    assert KV_BMS_BLOCK_ROWS == 16
    assert KV_BMS_SEAL_ROWS == 64
    assert KV_BMS_PAGE_VERSION == 1
    assert KV_SEALKV_I4_QMAX == 7

    f32_max = struct.unpack("<f", struct.pack("<I", 0x7F7FFFFF))[0]
    heads = []
    for h in range(4):
        row = []
        for d in range(64):
            if h == 0:
                v = ((d * 37) % 29 - 14) / 8.0
            elif h == 1:
                v = ((d * 37 + 11) % 29 - 14) / 8.0
            elif h == 2:
                v = _f32_scalar(((d * 13) % 27 - 13) * 0.1)
            else:
                v = _f32_scalar(((d * 7) % 23 - 11) * 1e-7)
            row.append(v)
        heads.append(row)
    heads[0][5] = float("nan")
    heads[0][6] = -0.0
    heads[1][7] = f32_max
    heads[1][9] = float("-inf")

    mu = torch.tensor(heads, dtype=torch.float32)
    plane = sealkv_i4_plane_layout(4, 64)
    assert plane.header_bytes == 144
    rec = pack_sealkv_i4_plane_torch(mu, plane)
    raw = bytes(rec.tolist())
    assert len(raw) == 144
    scales = [struct.unpack_from("<H", raw, 128 + 2 * h)[0] for h in range(4)]
    assert scales == _GOLDEN_4X64_SCALES
    assert hashlib.sha256(raw).hexdigest() == _GOLDEN_4X64_SHA256

    # All-zero header must decode to exact IEEE +0.0 (0x00000000) everywhere.
    plane8 = sealkv_i4_plane_layout(8, 128)
    assert plane8.header_bytes == 528
    zero_dec = unpack_sealkv_i4_plane_torch(torch.zeros((plane8.header_bytes,), dtype=torch.uint8), plane8)
    assert (zero_dec.view(torch.int32) == 0).all()


def test_bms_page_layout_table_rfc402() -> None:
    """Verify exact RFC #402 R3 page strides, record sizes, and header offsets."""
    # GQA i4m 8x128: R=1104, H=1056, stride=74880
    p_i4m = integer_page_layout(8, 128, 128, "i4m")
    assert (p_i4m.record_bytes, p_i4m.header_bytes, p_i4m.page_stride_bytes) == (1104, 1056, 74880)
    assert p_i4m.headers_offset == 64 * 1104
    assert [bms_header_byte_offset(0, b, p_i4m) for b in range(4)] == [
        64 * 1104 + b * 1056 for b in range(4)
    ]

    # GQA i8:i4m 8x128: R=1632, H=528, stride=106560
    p_i8i4m = integer_page_layout(8, 128, 128, "i8:i4m")
    assert (p_i8i4m.record_bytes, p_i8i4m.header_bytes, p_i8i4m.page_stride_bytes) == (
        1632,
        528,
        106560,
    )

    # GQA single-plane 8x128: R=560, H=528, stride=37952
    rec_plane = gqa_record_layout(8, 128, 0, "i4m")
    p_plane = gqa_bms_page_layout(rec_plane)
    assert (p_plane.record_bytes, p_plane.header_bytes, p_plane.page_stride_bytes) == (
        560,
        528,
        37952,
    )

    # Head-count header table + MiMo 4x(192|128) + MLA 1x512
    assert integer_page_layout(1, 128, 128, "i4m").header_bytes == 160
    assert integer_page_layout(2, 128, 128, "i4m").header_bytes == 288
    assert integer_page_layout(4, 128, 128, "i4m").header_bytes == 544
    mimo = integer_page_layout(4, 192, 128, "i4m")
    assert mimo.header_bytes == 672  # 400 + 272
    assert integer_bms_channels(integer_record_layout(4, 192, 128, "i4m")) == 4 * (192 + 128)
    assert integer_bms_channels(integer_record_layout(4, 192, 128, "i8:i4m")) == 4 * 128

    mla_p = mla_bms_page_layout(mla_record_layout("i4m", "bf16"))
    assert mla_p.header_bytes == 272


def test_bms_mean16_zero_overflow_adversarial() -> None:
    """Zero-overflow pre-scaled pairwise tree mean handles +-2^126, NaN, -0.0, and pairing order."""
    clamp = 2.0 ** 126
    cases = [
        ([clamp] * 16, clamp),
        ([float("-inf")] * 16, -clamp),
        ([clamp] * 8 + [-clamp] * 8, 0.0),
        ([-0.0] * 16, 0.0),
        ([float("nan") if t % 2 else float(t) for t in range(16)], sum(range(0, 16, 2)) / 16.0),
        ([2.0 ** 28, 16.0, 16.0] + [0.0] * 13, 2.0 ** 24),
        ([2.0 ** 28, 0.0, 16.0, 16.0] + [0.0] * 12, 2.0 ** 24 + 2.0),
    ]
    for rows, expected in cases:
        x = torch.tensor(rows, dtype=torch.bfloat16).reshape(16, 1, 1)
        got = bms_mean16_torch(x, dim=0).item()
        got_bits = struct.unpack("<I", struct.pack("<f", got))[0]
        exp_bits = struct.unpack("<I", struct.pack("<f", expected))[0]
        assert got_bits == exp_bits, f"got {got} ({got_bits:#x}) != expected {expected} ({exp_bits:#x})"


@pytest.mark.parametrize("kv_format", GQA_BMS_FORMATS)
@pytest.mark.parametrize("planar", (False, True))
def test_selected_forward_bms_smem_guard(kv_format: str, planar: bool) -> None:
    """Selected-position BMS enforces pre-AOT SMEM limit and preserves exact byte accounting."""
    page_size = 64

    def _build(q_heads: int, kv_heads: int, head_dim: int, sel_w: int, groups: int, kv_warps: int):
        if planar:
            k_fmt, _, v_fmt = kv_format.partition(":")
            k_lay = gqa_record_layout(kv_heads, head_dim, 0, k_fmt)
            v_lay = gqa_record_layout(kv_heads, head_dim, 0, v_fmt or k_fmt)
            kp = gqa_bms_page_layout(k_lay, page_rows=page_size)
            vp = gqa_bms_page_layout(v_lay, page_rows=page_size)
            return PagedForwardKernel.selected_positions(
                q_heads=q_heads,
                kv_heads=kv_heads,
                kv_is_fp8=False,
                direct_output=True,
                kv_warps=kv_warps,
                page_size=page_size,
                key_strides=(kp.page_stride_bytes, k_lay.record_bytes, 0),
                value_strides=(vp.page_stride_bytes, v_lay.record_bytes, 0),
                selection_width=sel_w,
                head_dim=head_dim,
                selection_groups=groups,
                int_layout=k_lay,
                int_value_layout=v_lay,
            )
        lay = integer_record_layout(kv_heads, head_dim, head_dim, kv_format)
        pl = gqa_bms_page_layout(lay, page_rows=page_size)
        strides = (pl.page_stride_bytes, lay.record_bytes, 0)
        return PagedForwardKernel.selected_positions(
            q_heads=q_heads,
            kv_heads=kv_heads,
            kv_is_fp8=False,
            direct_output=True,
            kv_warps=kv_warps,
            page_size=page_size,
            key_strides=strides,
            value_strides=strides,
            selection_width=sel_w,
            head_dim=head_dim,
            selection_groups=groups,
            int_layout=lay,
        )

    # D256 kv_warps=4 fails closed pre-AOT; kv_warps=2 fits cleanly with FP32 pre-decoded / overlaid-raw BMS headers (~23.5 KB margin).
    with pytest.raises(ValueError, match=str(_MAX_SELECTED_FORWARD_SMEM_BYTES)):
        _build(24, 2, 256, 2112, 1, 4)
    k256 = _build(24, 2, 256, 2112, 1, 2)
    assert k256.static_smem_bytes() <= _MAX_SELECTED_FORWARD_SMEM_BYTES
    if not planar:
        expected = 77_872 if kv_format == "i4m" else 74_000
        assert k256.static_smem_bytes() == expected

    # D192 fits cleanly for both kv_warps=2 and kv_warps=4.
    for w in (2, 4):
        k192 = _build(64, 4, 192, 4104, 4, w)
        assert k192.static_smem_bytes() <= _MAX_SELECTED_FORWARD_SMEM_BYTES
        if w == 2 and planar:
            assert k192.static_smem_bytes() <= 54_000


# ---------------------------------------------------------------------------
# Helpers for GPU Tests (G1-G7)
# ---------------------------------------------------------------------------


def _make_bms_test_kv(
    num_tokens: int,
    kv_heads: int,
    k_dim: int,
    v_dim: int,
    *,
    device: torch.device,
    seed: int = 1234,
    include_adversarial: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Generate realistic BF16 KV with strong per-channel means (+ optional adversarial blocks)."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    def _gen_plane(dim: int, shift: float) -> torch.Tensor:
        # Realistic LLM KV: large persistent channel bias + smaller token residual.
        mu = torch.randn((1, kv_heads, dim), generator=gen, device=device, dtype=torch.float32) * 2.5 + shift
        res = torch.randn((num_tokens, kv_heads, dim), generator=gen, device=device, dtype=torch.float32) * 0.25
        # Add block-varying mean drift so each 16-tok block has a distinct non-trivial sealkv_i4 header.
        num_blk = (num_tokens + 15) // 16
        blk_drift = torch.randn((num_blk, 1, kv_heads, dim), generator=gen, device=device, dtype=torch.float32) * 0.8
        blk_drift = blk_drift.expand(num_blk, 16, kv_heads, dim).reshape(num_blk * 16, kv_heads, dim)[:num_tokens]
        x = (mu + blk_drift + res).to(torch.bfloat16)
        if include_adversarial and num_tokens >= 64:
            # Block 1 (rows 16..31): adversarial edge cases
            x[16, 0, 0] = float("nan")
            x[17, 0, 1] = float("inf")
            x[18, 0, 2] = float("-inf")
            x[19, 0, 3] = -0.0
            x[16:32, 0, 4] = torch.tensor(2.0 ** 126, dtype=torch.bfloat16, device=device)
            x[16:32, 0, 5] = torch.tensor(-(2.0 ** 126), dtype=torch.bfloat16, device=device)
            # Single +4.2 outlier in an otherwise constant block
            x[16:32, -1, :] = torch.tensor(0.5, dtype=torch.bfloat16, device=device)
            x[23, -1, 7] = torch.tensor(4.2, dtype=torch.bfloat16, device=device)
            # Block 2 (rows 32..47): exact all-zero block
            x[32:48].zero_()
            # Block 3 (rows 48..63): tiny subnormals + constant head
            x[48:64, 0, :] = torch.tensor(1e-6, dtype=torch.bfloat16, device=device)
            if kv_heads > 1:
                x[48:64, 1, :] = torch.tensor(-3.25, dtype=torch.bfloat16, device=device)
        return x.contiguous()

    k = _gen_plane(k_dim, 0.3)
    v = _gen_plane(v_dim, -0.2) if v_dim > 0 else None
    return k, v


def _make_d128_extend_traits(*, raw_decode: bool) -> PagedForwardTraits:
    if raw_decode:
        return PagedForwardTraits(
            cta_tile_q=16,
            cta_tile_kv=64,
            num_mma_q=1,
            num_mma_kv=1,
            num_mma_d_qk=8,
            num_mma_d_vo=8,
            num_warps_q=1,
            num_warps_kv=4,
            num_threads=128,
            head_dim_qk=128,
            head_dim_vo=128,
            upcast_stride_q=16,
            upcast_stride_k=16,
            upcast_stride_v=16,
            upcast_stride_o=16,
            q_dtype=torch.bfloat16,
            kv_dtype=torch.bfloat16,
            o_dtype=torch.bfloat16,
            q_smem_bytes=16 * 256,
            shared_storage_bytes=65536,
            max_smem_per_sm=102400,
            num_ctas_per_sm=1,
            max_smem_per_threadblock=101376,
        )
    return PagedForwardTraits(
        cta_tile_q=64,
        cta_tile_kv=64,
        num_mma_q=1,
        num_mma_kv=4,
        num_mma_d_qk=8,
        num_mma_d_vo=8,
        num_warps_q=4,
        num_warps_kv=1,
        num_threads=128,
        head_dim_qk=128,
        head_dim_vo=128,
        upcast_stride_q=16,
        upcast_stride_k=16,
        upcast_stride_v=16,
        upcast_stride_o=16,
        q_dtype=torch.bfloat16,
        kv_dtype=torch.bfloat16,
        o_dtype=torch.bfloat16,
        q_smem_bytes=64 * 256,
        shared_storage_bytes=65536,
        max_smem_per_sm=102400,
        num_ctas_per_sm=1,
        max_smem_per_threadblock=101376,
    )


class _PagedExtendIntRunner:
    """Thin CuTe runner for PagedForwardKernel over integer / BMS D128 caches (zero live compile keys)."""

    def __init__(
        self,
        *,
        q_heads: int,
        kv_heads: int,
        k_layout,
        v_layout,
        k_page_stride: int,
        v_page_stride: int,
        raw_decode: bool,
        msa_block_sparse: bool = False,
        page_size: int = 64,
    ):
        self.q_heads = int(q_heads)
        self.kv_heads = int(kv_heads)
        self.k_layout = k_layout
        self.v_layout = v_layout
        self.k_page_stride = int(k_page_stride)
        self.v_page_stride = int(v_page_stride)
        self.page_size = int(page_size)
        self.msa_block_sparse = bool(msa_block_sparse)
        self.traits = _make_d128_extend_traits(raw_decode=raw_decode)
        self.fwd = PagedForwardKernel(
            cutlass.BFloat16,
            cutlass.BFloat16,
            cutlass.BFloat16,
            cutlass.BFloat16,
            traits=self.traits,
            msa_block_sparse=self.msa_block_sparse,
            msa_union_tile=False,
            page_size=self.page_size,
            int_plane_layouts=(k_layout, v_layout),
        )

    @cute.jit
    def __call__(
        self,
        q_ptr: cute.Pointer,
        k_ptr: cute.Pointer,
        v_ptr: cute.Pointer,
        page_table_ptr: cute.Pointer,
        cache_seqlens_ptr: cute.Pointer,
        cu_seqlens_q_ptr: cute.Pointer,
        req_idx_ptr: cute.Pointer,
        qo_tile_ptr: cute.Pointer,
        kv_tile_ptr: cute.Pointer,
        o_indptr_ptr: cute.Pointer,
        kv_chunk_ptr: cute.Pointer,
        kv_win_ptr: cute.Pointer,
        valid_mask_ptr: cute.Pointer,
        q2k_ptr: cute.Pointer | None,
        dummy_f32_ptr: cute.Pointer,
        dummy_i64_ptr: cute.Pointer,
        o_ptr: cute.Pointer,
        lse_ptr: cute.Pointer,
        total_q: Int32,
        batch: Int32,
        table_width: Int32,
        num_work: Int32,
        num_pages: Int64,
        q2k_rows: Int32,
        stream: cuda.CUstream,
    ):
        def _t(ptr, shape, stride):
            return cute.make_tensor(ptr, cute.make_layout(shape, stride=stride))

        mQ = _t(q_ptr, (total_q, self.q_heads, 128), (self.q_heads * 128, 128, 1))
        mK = cute.recast_tensor(
            _t(
                k_ptr,
                (Int32(num_pages), self.page_size, self.kv_heads, 128),
                (self.k_page_stride, self.k_layout.record_bytes, 0, 1),
            ),
            cutlass.Uint8,
        )
        mV = cute.recast_tensor(
            _t(
                v_ptr,
                (Int32(num_pages), self.page_size, self.kv_heads, 128),
                (self.v_page_stride, self.v_layout.record_bytes, 0, 1),
            ),
            cutlass.Uint8,
        )
        mPT = _t(page_table_ptr, (batch, table_width), (Int64(table_width), 1))
        mCS = _t(cache_seqlens_ptr, (batch,), (1,))
        mCuQ = _t(cu_seqlens_q_ptr, (batch + 1,), (1,))
        mReq = _t(req_idx_ptr, (num_work,), (1,))
        mQoT = _t(qo_tile_ptr, (num_work,), (1,))
        mKvT = _t(kv_tile_ptr, (num_work,), (1,))
        mOInd = _t(o_indptr_ptr, (batch + 1,), (1,))
        mChunk = _t(kv_chunk_ptr, (1,), (1,))
        mWin = _t(kv_win_ptr, (batch,), (1,))
        mValid = _t(valid_mask_ptr, (num_work,), (1,))
        mQ2K = (
            _t(q2k_ptr, (self.kv_heads, q2k_rows, 16), (q2k_rows * 16, 16, 1))
            if cutlass.const_expr(self.msa_block_sparse)
            else None
        )
        mSink = _t(dummy_f32_ptr, (1,), (1,))
        mDesc = _t(dummy_i64_ptr, (1,), (1,))
        mO = _t(o_ptr, (total_q, self.q_heads, 128), (self.q_heads * 128, 128, 1))
        mLSE = _t(lse_ptr, (self.q_heads, total_q), (1, self.q_heads))
        self.fwd(
            mQ,
            mK,
            mV,
            mPT,
            mCS,
            mCuQ,
            mReq,
            mQoT,
            mKvT,
            mOInd,
            mChunk,
            mWin,
            mValid,
            mQ2K,
            None,
            None,
            None,
            mSink,
            None,
            mO,
            mLSE,
            None,
            None,
            mDesc,
            mDesc,
            stream,
        )


_EXTEND_RUNNER_CACHE: dict[tuple, tuple[_PagedExtendIntRunner, object]] = {}


def _get_extend_runner(
    *,
    q_heads: int,
    kv_heads: int,
    k_layout,
    v_layout,
    k_page_stride: int,
    v_page_stride: int,
    raw_decode: bool,
    msa_block_sparse: bool = False,
    page_size: int = 64,
    device: torch.device,
) -> tuple[_PagedExtendIntRunner, object]:
    key = (
        device.index,
        q_heads,
        kv_heads,
        k_layout,
        v_layout,
        k_page_stride,
        v_page_stride,
        raw_decode,
        msa_block_sparse,
        page_size,
    )
    if key in _EXTEND_RUNNER_CACHE:
        return _EXTEND_RUNNER_CACHE[key]
    runner = _PagedExtendIntRunner(
        q_heads=q_heads,
        kv_heads=kv_heads,
        k_layout=k_layout,
        v_layout=v_layout,
        k_page_stride=k_page_stride,
        v_page_stride=v_page_stride,
        raw_decode=raw_decode,
        msa_block_sparse=msa_block_sparse,
        page_size=page_size,
    )
    def _fp(dtype):
        return make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=max(1, dtype.width // 8))

    compiled = b12x_compile(
        runner,
        _fp(BFloat16),
        _fp(Uint8),
        _fp(Uint8),
        _fp(Int32),
        _fp(Int32),
        _fp(Int32),
        _fp(Int32),
        _fp(Int32),
        _fp(Int32),
        _fp(Int32),
        _fp(Int32),
        _fp(Int32),
        _fp(Int32),
        _fp(Int32) if msa_block_sparse else None,
        _fp(Float32),
        _fp(Int64),
        _fp(BFloat16),
        _fp(Float32),
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(1),
        Int64(1),
        Int32(1),
        current_cuda_stream(),
    )
    _EXTEND_RUNNER_CACHE[key] = (runner, compiled)
    return runner, compiled


def _launch_extend(
    compiled,
    runner: _PagedExtendIntRunner,
    *,
    q: torch.Tensor,
    k_pool_raw: torch.Tensor,
    v_pool_raw: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    work_bufs: dict[str, torch.Tensor] | None = None,
    q2k_indices: torch.Tensor | None = None,
) -> None:
    device = q.device
    total_q = int(q.shape[0])
    batch = int(cache_seqlens.shape[0])
    table_width = int(page_table.shape[1])
    num_pages = int(k_pool_raw.shape[0])
    group_size = runner.q_heads // runner.kv_heads
    cta_q = runner.traits.cta_tile_q

    if work_bufs is None:
        req_list = []
        tile_list = []
        cu_list = cu_seqlens_q.tolist()
        for r in range(batch):
            qlen = cu_list[r + 1] - cu_list[r]
            packed = qlen * group_size
            ntiles = (packed + cta_q - 1) // cta_q
            for t in range(ntiles):
                req_list.append(r)
                tile_list.append(t)
        num_work = len(req_list)
        req_idx = torch.tensor(req_list, dtype=torch.int32, device=device)
        qo_tile = torch.tensor(tile_list, dtype=torch.int32, device=device)
        kv_tile = torch.zeros((num_work,), dtype=torch.int32, device=device)
        o_indptr = torch.zeros((batch + 1,), dtype=torch.int32, device=device)
        kv_chunk = torch.zeros((1,), dtype=torch.int32, device=device)
        kv_win = torch.zeros((batch,), dtype=torch.int32, device=device)
        valid_mask = torch.ones((num_work,), dtype=torch.int32, device=device)
        dummy_f32 = torch.zeros((1,), dtype=torch.float32, device=device)
        dummy_i64 = torch.zeros((1,), dtype=torch.int64, device=device)
    else:
        req_idx = work_bufs["req_idx"]
        qo_tile = work_bufs["qo_tile"]
        kv_tile = work_bufs["kv_tile"]
        o_indptr = work_bufs["o_indptr"]
        kv_chunk = work_bufs["kv_chunk"]
        kv_win = work_bufs["kv_win"]
        valid_mask = work_bufs["valid_mask"]
        dummy_f32 = work_bufs["dummy_f32"]
        dummy_i64 = work_bufs["dummy_i64"]
        num_work = int(req_idx.shape[0])

    def _p(t: torch.Tensor, dtype):
        return make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=max(1, dtype.width // 8))

    q2k_rows = int(q2k_indices.shape[1]) if q2k_indices is not None else 1
    args = (
        _p(q, BFloat16),
        _p(k_pool_raw, Uint8),
        _p(v_pool_raw, Uint8),
        _p(page_table, Int32),
        _p(cache_seqlens, Int32),
        _p(cu_seqlens_q, Int32),
        _p(req_idx, Int32),
        _p(qo_tile, Int32),
        _p(kv_tile, Int32),
        _p(o_indptr, Int32),
        _p(kv_chunk, Int32),
        _p(kv_win, Int32),
        _p(valid_mask, Int32),
        _p(q2k_indices, Int32) if q2k_indices is not None else None,
        _p(dummy_f32, Float32),
        _p(dummy_i64, Int64),
        _p(out, BFloat16),
        _p(lse, Float32),
        Int32(total_q),
        Int32(batch),
        Int32(table_width),
        Int32(num_work),
        Int64(num_pages),
        Int32(q2k_rows),
        current_cuda_stream(),
    )
    run_compiled(compiled, args)


_SELECTED_RUNNER_CACHE: dict[tuple, tuple[object, object | None]] = {}


def _get_selected_compiled(
    *,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    selection_width: int,
    selection_groups: int,
    direct_output: bool,
    kv_warps: int,
    k_layout,
    v_layout,
    k_page_stride: int,
    v_page_stride: int,
    device: torch.device,
):
    key = (
        device.index,
        q_heads,
        kv_heads,
        head_dim,
        selection_width,
        selection_groups,
        direct_output,
        kv_warps,
        k_layout,
        v_layout,
        k_page_stride,
        v_page_stride,
    )
    if key in _SELECTED_RUNNER_CACHE:
        return _SELECTED_RUNNER_CACHE[key]
    v_rec = (v_layout if v_layout is not None else k_layout).record_bytes
    kern = PagedForwardKernel.selected_positions(
        q_heads=q_heads,
        kv_heads=kv_heads,
        kv_is_fp8=False,
        direct_output=direct_output,
        kv_warps=kv_warps,
        page_size=64,
        key_strides=(k_page_stride, k_layout.record_bytes, 0),
        value_strides=(v_page_stride, v_rec, 0),
        selection_width=selection_width,
        head_dim=head_dim,
        selection_groups=selection_groups,
        int_layout=k_layout,
        int_value_layout=v_layout,
    )

    def _fp(dtype):
        return make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=max(1, dtype.width // 8))

    compiled = b12x_compile(
        kern,
        _fp(BFloat16),
        _fp(Uint8),
        _fp(Uint8),
        _fp(Float32),
        _fp(Float32),
        _fp(Int32),
        _fp(Int32),
        _fp(Int32),
        _fp(Int64),
        _fp(Float32),
        _fp(Float32),
        _fp(BFloat16),
        Int64(1),
        Int64(1),
        Int64(1),
        Float32(1.0),
        Int32(1),
        Int32(1),
        current_cuda_stream(),
    )
    merge_compiled = None
    if not direct_output:
        merge_k = _SparseGqaMergeKernel(q_heads=q_heads, head_dim=head_dim)
        merge_compiled = b12x_compile(
            merge_k,
            _fp(Float32),
            _fp(Float32),
            _fp(BFloat16),
            Int32(1),
            Int32(1),
            current_cuda_stream(),
        )
    _SELECTED_RUNNER_CACHE[key] = (compiled, merge_compiled)
    return compiled, merge_compiled


def _launch_selected(
    compiled,
    merge_compiled,
    *,
    q: torch.Tensor,
    k_pool_raw: torch.Tensor,
    v_pool_raw: torch.Tensor,
    block_table: torch.Tensor,
    request_ids: torch.Tensor,
    selected_positions: torch.Tensor,
    query_positions: torch.Tensor,
    out: torch.Tensor,
    splits: int = 1,
    partial_out: torch.Tensor | None = None,
    partial_lse: torch.Tensor | None = None,
    dummy_scale: torch.Tensor | None = None,
) -> None:
    device = q.device
    rows, q_heads, head_dim = map(int, q.shape)
    num_pages = int(k_pool_raw.shape[0])
    table_batch, table_width = map(int, block_table.shape)
    if dummy_scale is None:
        dummy_scale = torch.ones((1,), dtype=torch.float32, device=device)
    if partial_out is None:
        partial_out = torch.empty((rows, splits, q_heads, head_dim), dtype=torch.float32, device=device)
    if partial_lse is None:
        partial_lse = torch.empty((rows, splits, q_heads), dtype=torch.float32, device=device)

    def _p(t: torch.Tensor, dtype):
        return make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=max(1, dtype.width // 8))

    scale = 1.0 / math.sqrt(head_dim)
    run_compiled(
        compiled,
        (
            _p(q, BFloat16),
            _p(k_pool_raw, Uint8),
            _p(v_pool_raw, Uint8),
            _p(dummy_scale, Float32),
            _p(dummy_scale, Float32),
            _p(block_table, Int32),
            _p(request_ids, Int32),
            _p(selected_positions, Int32),
            _p(query_positions, Int64),
            _p(partial_out, Float32),
            _p(partial_lse, Float32),
            _p(out, BFloat16),
            Int64(num_pages),
            Int64(table_batch),
            Int64(table_width),
            Float32(scale),
            Int32(rows),
            Int32(splits),
            current_cuda_stream(),
        ),
    )
    if merge_compiled is not None:
        run_compiled(
            merge_compiled,
            (
                _p(partial_out, Float32),
                _p(partial_lse, Float32),
                _p(out, BFloat16),
                Int32(rows),
                Int32(splits),
                current_cuda_stream(),
            ),
        )


def _ref_causal_gqa_attention(
    q: torch.Tensor,
    k_deq: torch.Tensor,
    v_deq: torch.Tensor,
    *,
    cache_len: int,
) -> torch.Tensor:
    """Exact FP32 GQA causal attention for a single request (q: [qo, Hq, D], k/v: [cache_len, Hkv, D])."""
    qo, hq, d = q.shape
    hkv = k_deq.shape[1]
    g = hq // hkv
    qf = q.float()
    kf = k_deq[:cache_len].float().repeat_interleave(g, dim=1)  # [S, Hq, D]
    vf = v_deq[:cache_len].float().repeat_interleave(g, dim=1)
    scale = 1.0 / math.sqrt(d)
    scores = torch.einsum("qhd,khd->hqk", qf, kf) * scale  # [Hq, qo, S]
    q_pos = torch.arange(cache_len - qo, cache_len, device=q.device).unsqueeze(1)
    k_pos = torch.arange(cache_len, device=q.device).unsqueeze(0)
    mask = k_pos > q_pos
    scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = torch.einsum("hqk,khd->qhd", probs, vf)
    return out


def _ref_selected_gqa_attention(
    q: torch.Tensor,
    k_deq: torch.Tensor,
    v_deq: torch.Tensor,
    selected_positions: torch.Tensor,
    query_positions: torch.Tensor,
) -> torch.Tensor:
    """Exact FP32 selected-position GQA attention for single request."""
    rows, hq, d = q.shape
    hkv = k_deq.shape[1]
    sel_groups = selected_positions.shape[1]
    scale = 1.0 / math.sqrt(d)
    out = torch.zeros((rows, hq, d), dtype=torch.float32, device=q.device)
    kv_per_group = hkv // sel_groups
    q_per_kv = hq // hkv
    for r in range(rows):
        qpos = int(query_positions[r].item())
        for kv_h in range(hkv):
            sg = kv_h // kv_per_group
            pos = selected_positions[r, sg]
            valid = (pos >= 0) & (pos <= qpos)
            safe_pos = pos.clamp(0, k_deq.shape[0] - 1)
            k_sel = k_deq[safe_pos, kv_h].float()  # [W, D]
            v_sel = v_deq[safe_pos, kv_h].float()
            for q_sub in range(q_per_kv):
                qh = kv_h * q_per_kv + q_sub
                sc = (q[r, qh].float() @ k_sel.T) * scale
                sc = sc.masked_fill(~valid, float("-inf"))
                p = torch.softmax(sc, dim=-1)
                p = torch.where(valid, p, torch.zeros_like(p))
                out[r, qh] = p @ v_sel
    return out


def _assert_attention_close(got: torch.Tensor, ref: torch.Tensor, *, min_cos: float = 0.9999, max_rmse: float = 0.015) -> None:
    g = got.float().reshape(-1)
    r = ref.float().reshape(-1)
    assert torch.isfinite(g).all(), "attention output contains non-finite values"
    cos = F.cosine_similarity(g.unsqueeze(0), r.unsqueeze(0)).item()
    rmse = torch.sqrt(torch.mean((g - r) ** 2)).item()
    rel = rmse / max(torch.sqrt(torch.mean(r ** 2)).item(), 1e-6)
    assert cos >= min_cos, f"cosine {cos:.6f} < {min_cos} (rmse={rmse:.6f}, rel={rel:.6f})"
    assert rel <= max_rmse, f"rel_rmse {rel:.6f} > {max_rmse} (cos={cos:.6f}, rmse={rmse:.6f})"


# ---------------------------------------------------------------------------
# G1: Writer, Sealer, Unpack Bit-Exact vs Torch Oracle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kv_heads", "k_dim", "v_dim", "fmt"),
    [
        (1, 64, 64, "i4m"),
        (2, 128, 128, "i4m"),
        (4, 192, 192, "i4m"),
        (2, 256, 256, "i4m"),
        (8, 128, 128, "i4m"),
        (8, 128, 128, "i8:i4m"),
        (4, 192, 128, "i4m"),
        (4, 192, 128, "i8:i4m"),
        (8, 128, 0, "i4m"),
        (4, 192, 0, "i4m"),
    ],
)
def test_g1_gqa_bms_writer_sealer_unpack_bit_exact(
    kv_heads: int, k_dim: int, v_dim: int, fmt: str
) -> None:
    """G1: Open-page writer, 64-tok sealer, and unpack match Torch oracles bit-for-bit."""
    device = require_b12x()
    k_fmt, _, v_fmt = fmt.partition(":")
    layout = gqa_record_layout(kv_heads, k_dim, v_dim, k_fmt, v_fmt or k_fmt)
    page_layout = gqa_bms_page_layout(layout, page_rows=64)
    channels = integer_bms_channels(layout)

    k, v = _make_bms_test_kv(64, kv_heads, k_dim, v_dim, device=device, seed=403, include_adversarial=True)
    # Poison initial pool with 0xFF to prove row-0 header zeroing + pad zeroing!
    raw_pool, kv_cache = allocate_bms_kv_cache(2, page_layout, device=device, fill=0xFF)
    staging = torch.empty((2, 64, channels), dtype=torch.bfloat16, device=device)
    staging.fill_(float("nan"))

    slots = torch.arange(64, dtype=torch.int32, device=device)
    staging_slots = torch.zeros((64,), dtype=torch.int32, device=device)
    pack_gqa_bms_open_kv(k, v, kv_cache, staging, slots, staging_slots, layout)
    torch.cuda.synchronize()

    # 1. Open-page records match K1 Torch oracle; headers are exact 0x00; page 1 untouched (0xFF).
    expected_open_rec = pack_gqa_record_torch(k, v, layout)
    assert torch.equal(raw_pool[0, : page_layout.headers_offset].reshape(64, layout.record_bytes), expected_open_rec)
    assert (raw_pool[0, page_layout.headers_offset :] == 0).all()
    assert (raw_pool[1] == 0xFF).all()

    # 2. Unpack open page matches Torch oracle bitwise.
    ko = torch.empty_like(k)
    vo = torch.empty_like(v) if v is not None else None
    unpack_gqa_int_kv(kv_cache, slots, ko, vo, layout)
    torch.cuda.synchronize()
    ek_open, ev_open = unpack_gqa_bms_page_torch(raw_pool[0], layout)
    assert torch.equal(ko.view(torch.uint16), ek_open.view(torch.uint16))
    if v is not None and vo is not None and ev_open is not None:
        assert torch.equal(vo.view(torch.uint16), ev_open.view(torch.uint16))

    # 3. Seal 64-tok page from staging -> byte-for-byte identical to seal_gqa_bms_page_torch!
    seal_gqa_bms_pages(
        staging,
        kv_cache,
        torch.tensor([0], dtype=torch.int32, device=device),
        torch.tensor([0], dtype=torch.int32, device=device),
        layout,
    )
    torch.cuda.synchronize()
    expected_sealed = seal_gqa_bms_page_torch(k, v, layout, page_rows=64)
    assert torch.equal(raw_pool[0], expected_sealed)
    assert (raw_pool[1] == 0xFF).all()

    # 4. Unpack sealed page matches Torch oracle bitwise.
    unpack_gqa_int_kv(kv_cache, slots, ko, vo, layout)
    torch.cuda.synchronize()
    ek_sealed, ev_sealed = unpack_gqa_bms_page_torch(raw_pool[0], layout)
    assert torch.equal(ko.view(torch.uint16), ek_sealed.view(torch.uint16))
    if v is not None and vo is not None and ev_sealed is not None:
        assert torch.equal(vo.view(torch.uint16), ev_sealed.view(torch.uint16))


def test_negative_bms_page_size_not_64_and_non_bms_consumers_refuse() -> None:
    """Negative contract checks: page_size != 64, non-zero head stride, and non-BMS consumer refusal."""
    from b12x.attention.dense_mla._forward import DenseMlaForwardKernel
    from b12x.attention.dense_mla._layout import make_smem_layout
    from b12x.integration.cuteafd._mimo_kernels import MimoGqaAttention, MimoQkvRope
    from b12x.integration.cuteafd import _muse_attention
    from b12x.integration.cuteafd.inkling2_glue import _PackInt

    # 1. Non-BMS consumers must explicitly refuse i4m / i8:i4m, and BMS-capable MiMo kernels
    #    must still refuse rotated (+RHT_128), non-64 page_rows, and SWA BMS formats.
    for fmt in GQA_BMS_FORMATS:
        with pytest.raises(ValueError, match="page_rows == 64"):
            MimoQkvRope(heads=32, kv_heads=4, v_scale=1.0, head=192, v_head=128, kv_int=fmt, page_rows=32)
        with pytest.raises(ValueError, match="page_rows == 64"):
            MimoGqaAttention(
                heads=32, kv_heads=4, tokens=1, window=0, paged=True,
                sink=False, direct=True, head=192, v_head=128,
                softmax_scale=1.0, kv_int=fmt, page_rows=32,
            )
        with pytest.raises(ValueError):
            MimoGqaAttention(
                heads=32, kv_heads=4, tokens=1, window=128, paged=False,
                sink=True, direct=True, head=192, v_head=128,
                softmax_scale=1.0, kv_int=fmt,
            )
        with pytest.raises(ValueError):
            MimoGqaAttention(
                heads=32, kv_heads=4, tokens=1, window=0, paged=True,
                sink=True, direct=True, head=192, v_head=128,
                softmax_scale=1.0, kv_int=fmt,
            )
        with pytest.raises(ValueError):
            _muse_attention._record_bytes(8, "swa", fmt)
        with pytest.raises(ValueError):
            _PackInt(8, 128, fmt)
    for rot_fmt in ("i4mr", "i8:i4mr"):
        with pytest.raises(ValueError, match="RHT_128"):
            MimoQkvRope(heads=32, kv_heads=4, v_scale=1.0, head=192, v_head=128, kv_int=rot_fmt)
        with pytest.raises(ValueError, match="RHT_128"):
            MimoGqaAttention(
                heads=32, kv_heads=4, tokens=1, window=0, paged=True,
                sink=False, direct=True, head=192, v_head=128,
                softmax_scale=1.0, kv_int=rot_fmt,
            )

    mla_bms = mla_record_layout("i4m", "bf16")
    with pytest.raises(ValueError, match="BMS"):
        DenseMlaForwardKernel(
            layout=make_smem_layout(query_tile=1, fp8=False),
            page_size=64,
            num_heads=16,
            num_splits=1,
            chunks_per_split=1,
            query_tile=1,
            fp8=False,
            qk_dim=576,
            value_dim=512,
            window_size=None,
            kv_record_layout=mla_bms,
        )

    # 2. PagedForwardKernel and _SelectedPositionPagedForwardKernel refuse page_size != 64 for BMS.
    for fmt in GQA_BMS_FORMATS:
        lay = integer_record_layout(8, 128, 128, fmt)
        with pytest.raises(ValueError, match="page_size=64"):
            PagedForwardKernel(
                cutlass.BFloat16,
                cutlass.BFloat16,
                cutlass.BFloat16,
                cutlass.BFloat16,
                traits=_make_d128_extend_traits(raw_decode=True),
                page_size=128,
                int_plane_layouts=(lay, lay),
            )
        lay256 = integer_record_layout(2, 256, 256, fmt)
        pl128 = gqa_bms_page_layout(lay256, page_rows=128)
        strides128 = (pl128.page_stride_bytes, lay256.record_bytes, 0)
        with pytest.raises(ValueError, match="page_size=64"):
            PagedForwardKernel.selected_positions(
                q_heads=24,
                kv_heads=2,
                kv_is_fp8=False,
                direct_output=True,
                kv_warps=2,
                page_size=128,
                key_strides=strides128,
                value_strides=strides128,
                selection_width=128,
                head_dim=256,
                int_layout=lay256,
            )

    # 3. GQA BMS writers, sealers, and unpackers refuse page_size != 64 (e.g. 128 and 32)
    # and seal_row_offsets != None, and PagedForwardKernel refuses head_stride_bytes != 0.
    device = require_b12x()
    layout = integer_record_layout(4, 128, 128, "i4m")
    channels = integer_bms_channels(layout)
    for bad_page_rows in (128, 32):
        raw_bad = torch.zeros(
            (1, bad_page_rows * layout.record_bytes + 8 * 1056), dtype=torch.uint8, device=device
        )
        kv_bad = torch.as_strided(
            raw_bad,
            size=(1, bad_page_rows, layout.record_bytes),
            stride=(raw_bad.shape[1], layout.record_bytes, 1),
        )
        k = torch.zeros((64, 4, 128), dtype=torch.bfloat16, device=device)
        v = torch.zeros((64, 4, 128), dtype=torch.bfloat16, device=device)
        staging = torch.zeros((1, 64, channels), dtype=torch.bfloat16, device=device)
        slots = torch.arange(64, dtype=torch.int32, device=device)
        st_slots = torch.zeros((64,), dtype=torch.int32, device=device)
        s_idx = torch.tensor([0], dtype=torch.int32, device=device)
        with pytest.raises(ValueError, match="page_size == 64"):
            pack_gqa_int_kv(k, v, kv_bad, slots, layout)
        with pytest.raises(ValueError, match="page_size == 64"):
            pack_gqa_bms_open_kv(k, v, kv_bad, staging, slots, st_slots, layout)
        with pytest.raises(ValueError, match="page_size == 64"):
            seal_gqa_bms_pages(staging, kv_bad, s_idx, s_idx, layout)
        with pytest.raises(ValueError, match="page_size == 64"):
            seal_gqa_bms_pages_from_kv(k, v, kv_bad, s_idx, s_idx, layout)
        with pytest.raises(ValueError, match="page_size == 64"):
            unpack_gqa_int_kv(kv_bad, slots, k, v, layout)

    # seal_row_offsets != None fails closed even on valid 64-row pages.
    pl64 = gqa_bms_page_layout(layout, page_rows=64)
    _, kv64 = allocate_bms_kv_cache(1, pl64, device=device, fill=0)
    k64 = torch.zeros((64, 4, 128), dtype=torch.bfloat16, device=device)
    v64 = torch.zeros((64, 4, 128), dtype=torch.bfloat16, device=device)
    st64 = torch.zeros((1, 64, channels), dtype=torch.bfloat16, device=device)
    z1 = torch.tensor([0], dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match="seal_row_offsets"):
        seal_gqa_bms_pages(st64, kv64, z1, z1, layout, seal_row_offsets=z1)
    with pytest.raises(ValueError, match="seal_row_offsets"):
        seal_gqa_bms_pages_from_kv(k64, v64, kv64, z1, z1, layout, seal_row_offsets=z1)

    # Non-zero static head_stride_bytes (stride[2] != 0) must fail closed in PagedForwardKernel.
    class _BadHeadStrideRunner:
        def __init__(self, lay, stride):
            self.lay = lay
            self.stride = stride
            self.fwd = PagedForwardKernel(
                cutlass.BFloat16,
                cutlass.BFloat16,
                cutlass.BFloat16,
                cutlass.BFloat16,
                traits=_make_d128_extend_traits(raw_decode=False),
                page_size=64,
                int_plane_layouts=(lay, lay),
            )

        @cute.jit
        def __call__(
            self,
            q_ptr: cute.Pointer,
            k_ptr: cute.Pointer,
            v_ptr: cute.Pointer,
            pt_ptr: cute.Pointer,
            cs_ptr: cute.Pointer,
            cuq_ptr: cute.Pointer,
            i32_ptr: cute.Pointer,
            f32_ptr: cute.Pointer,
            i64_ptr: cute.Pointer,
            o_ptr: cute.Pointer,
            lse_ptr: cute.Pointer,
            stream: cuda.CUstream,
        ):
            def _t(ptr, shape, stride):
                return cute.make_tensor(ptr, cute.make_layout(shape, stride=stride))

            mQ = _t(q_ptr, (1, 16, 128), (16 * 128, 128, 1))
            mK = cute.recast_tensor(
                _t(k_ptr, (1, 64, 4, 128), (self.stride, self.lay.record_bytes, 16, 1)),
                cutlass.Uint8,
            )
            mV = cute.recast_tensor(
                _t(v_ptr, (1, 64, 4, 128), (self.stride, self.lay.record_bytes, 16, 1)),
                cutlass.Uint8,
            )
            mPT = _t(pt_ptr, (1, 1), (Int64(1), 1))
            mCS = _t(cs_ptr, (1,), (1,))
            mCuQ = _t(cuq_ptr, (2,), (1,))
            mI32 = _t(i32_ptr, (2,), (1,))
            mSink = _t(f32_ptr, (1,), (1,))
            mDesc = _t(i64_ptr, (1,), (1,))
            mO = _t(o_ptr, (1, 16, 128), (16 * 128, 128, 1))
            mLSE = _t(lse_ptr, (16, 1), (1, 16))
            self.fwd(
                mQ, mK, mV, mPT, mCS, mCuQ, mI32, mI32, mI32, mI32, mI32, mI32, mI32,
                None, None, None, None, mSink, None, mO, mLSE, None, None, mDesc, mDesc, stream,
            )

    bad_runner = _BadHeadStrideRunner(layout, pl64.page_stride_bytes)
    q1 = torch.zeros((1, 16, 128), dtype=torch.bfloat16, device=device)
    o1 = torch.empty_like(q1)
    lse1 = torch.empty((1, 16), dtype=torch.float32, device=device)
    i32_2 = torch.zeros((2,), dtype=torch.int32, device=device)
    f32_1 = torch.zeros((1,), dtype=torch.float32, device=device)
    i64_1 = torch.zeros((1,), dtype=torch.int64, device=device)
    with pytest.raises((ValueError, Exception), match="head stride"):
        b12x_compile(
            bad_runner,
            make_ptr(BFloat16, q1.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, kv64.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Uint8, kv64.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Int32, i32_2.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, i32_2.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, i32_2.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, i32_2.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, f32_1.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int64, i64_1.data_ptr(), cute.AddressSpace.gmem, assumed_align=8),
            make_ptr(BFloat16, o1.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
            make_ptr(Float32, lse1.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
            current_cuda_stream(),
        )


# ---------------------------------------------------------------------------
# G2: Prefill Direct-Rows Seal == Decode Staging Seal Byte-for-Byte
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kv_heads", "k_dim", "v_dim", "fmt"),
    [
        (8, 128, 128, "i4m"),
        (8, 128, 128, "i8:i4m"),
        (4, 192, 128, "i4m"),
        (2, 256, 256, "i4m"),
        (8, 128, 0, "i4m"),
    ],
)
def test_g2_prefill_direct_vs_decode_staging_byte_exact(
    kv_heads: int, k_dim: int, v_dim: int, fmt: str
) -> None:
    """G2: Decode staging seal and prefill direct-rows seal produce byte-for-byte identical pages."""
    device = require_b12x()
    k_fmt, _, v_fmt = fmt.partition(":")
    layout = gqa_record_layout(kv_heads, k_dim, v_dim, k_fmt, v_fmt or k_fmt)
    page_layout = gqa_bms_page_layout(layout, page_rows=64)
    channels = integer_bms_channels(layout)
    num_pages = 3
    total_tokens = num_pages * 64
    k, v = _make_bms_test_kv(total_tokens, kv_heads, k_dim, v_dim, device=device, seed=2026, include_adversarial=True)

    # Route A: Decode staging (append tokens in irregular chunks, seal each 64-tok page from staging).
    raw_dec, cache_dec = allocate_bms_kv_cache(num_pages, page_layout, device=device, fill=0xCC)
    staging = torch.empty((num_pages, 64, channels), dtype=torch.bfloat16, device=device)
    cursor = 0
    for step in (1, 7, 15, 41, 64, 19, 45):
        end = min(cursor + step, total_tokens)
        if cursor >= end:
            break
        sl = torch.arange(cursor, end, dtype=torch.int32, device=device)
        st_sl = sl // 64
        pack_gqa_bms_open_kv(
            k[cursor:end],
            None if v is None else v[cursor:end],
            cache_dec,
            staging,
            sl,
            st_sl,
            layout,
        )
        cursor = end
    seal_gqa_bms_pages(
        staging,
        cache_dec,
        torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
        torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
        layout,
    )

    # Route B: Prefill direct rows (for i8:i4m non-BMS K plane written via pack_gqa_int_kv first).
    raw_pre, cache_pre = allocate_bms_kv_cache(num_pages, page_layout, device=device, fill=0x33)
    if k_fmt == "i8":
        all_slots = torch.arange(total_tokens, dtype=torch.int32, device=device)
        pack_gqa_int_kv(k, v, cache_pre, all_slots, layout)
    seal_gqa_bms_pages_from_kv(
        k,
        v,
        cache_pre,
        torch.tensor([0, 64, 128], dtype=torch.int32, device=device),
        torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
        layout,
    )
    torch.cuda.synchronize()

    assert torch.equal(raw_dec, raw_pre), "G2 violation: decode staging seal != prefill direct-rows seal"
    for p in range(num_pages):
        exp = seal_gqa_bms_page_torch(
            k[p * 64 : (p + 1) * 64],
            None if v is None else v[p * 64 : (p + 1) * 64],
            layout,
        )
        assert torch.equal(raw_pre[p], exp)


# ---------------------------------------------------------------------------
# G3: All-Open BMS Attention Bitwise Identical to K1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt_pair", (("i4", "i4m"), ("i8:i4", "i8:i4m")))
@pytest.mark.parametrize("planar", (False, True))
@pytest.mark.parametrize("mode", ("decode", "prefill", "msa"))
def test_g3_open_bms_bitwise_eq_k1_forward_extend(
    fmt_pair: tuple[str, str], planar: bool, mode: str
) -> None:
    """G3: All-open i4m/i8:i4m cache is bitwise identical to K1 i4/i8:i4 on forward_extend_generic."""
    device = require_b12x()
    k1_fmt, bms_fmt = fmt_pair
    q_heads, kv_heads, head_dim = 16, 4, 128
    cache_len = 155  # 2 full open pages + 27-tok tail page
    num_pages = 4  # MSA uses 128-tok blocks (2 pages/block -> 2 blocks = 4 pages)
    qo_len = 1 if mode == "decode" else (32 if mode == "prefill" else 1)

    k, v = _make_bms_test_kv(cache_len, kv_heads, head_dim, head_dim, device=device, seed=303)
    gen = torch.Generator(device=device).manual_seed(304)
    q = torch.randn((qo_len, q_heads, head_dim), generator=gen, device=device, dtype=torch.bfloat16)

    def _run_one(fmt: str) -> tuple[torch.Tensor, torch.Tensor]:
        kf, _, vf = fmt.partition(":")
        vf = vf or kf
        if planar:
            k_lay = gqa_record_layout(kv_heads, head_dim, 0, kf)
            v_lay = gqa_record_layout(kv_heads, head_dim, 0, vf)
            kp = gqa_bms_page_layout(k_lay, page_rows=64)
            vp = gqa_bms_page_layout(v_lay, page_rows=64)
            raw_k, view_k = allocate_bms_kv_cache(num_pages, kp, device=device, fill=0xFF)
            raw_v, view_v = allocate_bms_kv_cache(num_pages, vp, device=device, fill=0xFF)
            sl = torch.arange(cache_len, dtype=torch.int32, device=device)
            pack_gqa_int_kv(k, None, view_k, sl, k_lay)
            pack_gqa_int_kv(v, None, view_v, sl, v_lay)
            k_stride, v_stride = kp.page_stride_bytes, vp.page_stride_bytes
        else:
            lay = integer_record_layout(kv_heads, head_dim, head_dim, fmt)
            pl = gqa_bms_page_layout(lay, page_rows=64)
            raw_k, view_k = allocate_bms_kv_cache(num_pages, pl, device=device, fill=0xFF)
            sl = torch.arange(cache_len, dtype=torch.int32, device=device)
            pack_gqa_int_kv(k, v, view_k, sl, lay)
            raw_v = raw_k
            k_lay = v_lay = lay
            k_stride = v_stride = pl.page_stride_bytes

        runner, compiled = _get_extend_runner(
            q_heads=q_heads,
            kv_heads=kv_heads,
            k_layout=k_lay,
            v_layout=v_lay,
            k_page_stride=k_stride,
            v_page_stride=v_stride,
            raw_decode=(mode != "prefill"),
            msa_block_sparse=(mode == "msa"),
            device=device,
        )
        page_table = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)
        cache_seqlens = torch.tensor([cache_len], dtype=torch.int32, device=device)
        cu_seqlens_q = torch.tensor([0, qo_len], dtype=torch.int32, device=device)
        q2k = None
        if mode == "msa":
            q2k = torch.full((kv_heads, qo_len, 16), -1, dtype=torch.int32, device=device)
            q2k[:, :, 0] = 0
            q2k[:, :, 1] = 1
        out = torch.empty((qo_len, q_heads, head_dim), dtype=torch.bfloat16, device=device)
        lse = torch.empty((qo_len, q_heads), dtype=torch.float32, device=device)
        _launch_extend(
            compiled,
            runner,
            q=q,
            k_pool_raw=raw_k,
            v_pool_raw=raw_v,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            out=out,
            lse=lse,
            q2k_indices=q2k,
        )
        torch.cuda.synchronize()
        return out, lse

    o_k1, lse_k1 = _run_one(k1_fmt)
    o_bms, lse_bms = _run_one(bms_fmt)
    assert torch.equal(o_bms.view(torch.uint16), o_k1.view(torch.uint16)), (
        f"G3 mismatch on forward_extend ({fmt_pair}, planar={planar}, mode={mode})"
    )
    assert torch.equal(lse_bms.view(torch.uint32), lse_k1.view(torch.uint32))


@pytest.mark.parametrize("fmt_pair", (("i4", "i4m"), ("i8:i4", "i8:i4m")))
@pytest.mark.parametrize(
    ("q_heads", "kv_heads", "head_dim", "planar", "sel_groups", "direct_output"),
    [
        (24, 2, 256, False, 1, True),
        (24, 2, 256, False, 1, False),
        (32, 4, 192, True, 4, True),
    ],
)
def test_g3_open_bms_bitwise_eq_k1_selected_forward(
    fmt_pair: tuple[str, str],
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    planar: bool,
    sel_groups: int,
    direct_output: bool,
) -> None:
    """G3: All-open i4m/i8:i4m cache is bitwise identical to K1 on _selected_forward."""
    device = require_b12x()
    k1_fmt, bms_fmt = fmt_pair
    cache_len = 155
    num_pages = 3
    rows = 2
    sel_w = 128

    k, v = _make_bms_test_kv(cache_len, kv_heads, head_dim, head_dim, device=device, seed=313)
    gen = torch.Generator(device=device).manual_seed(314)
    q = torch.randn((rows, q_heads, head_dim), generator=gen, device=device, dtype=torch.bfloat16)
    block_table = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)
    request_ids = torch.zeros((rows,), dtype=torch.int32, device=device)
    query_positions = torch.tensor([cache_len - 2, cache_len - 1], dtype=torch.int64, device=device)
    selected_positions = torch.full((rows, sel_groups, sel_w), -1, dtype=torch.int32, device=device)
    idx = torch.arange(0, sel_w, dtype=torch.int32, device=device)
    selected_positions[:, :, :sel_w] = (idx * 7) % cache_len
    selected_positions[0, :, -10:] = -1

    def _run_one(fmt: str) -> torch.Tensor:
        kf, _, vf = fmt.partition(":")
        vf = vf or kf
        if planar:
            k_lay = gqa_record_layout(kv_heads, head_dim, 0, kf)
            v_lay = gqa_record_layout(kv_heads, head_dim, 0, vf)
            kp = gqa_bms_page_layout(k_lay, page_rows=64)
            vp = gqa_bms_page_layout(v_lay, page_rows=64)
            raw_k, view_k = allocate_bms_kv_cache(num_pages, kp, device=device, fill=0xFF)
            raw_v, view_v = allocate_bms_kv_cache(num_pages, vp, device=device, fill=0xFF)
            sl = torch.arange(cache_len, dtype=torch.int32, device=device)
            pack_gqa_int_kv(k, None, view_k, sl, k_lay)
            pack_gqa_int_kv(v, None, view_v, sl, v_lay)
            k_stride, v_stride = kp.page_stride_bytes, vp.page_stride_bytes
            v_arg = v_lay
        else:
            lay = integer_record_layout(kv_heads, head_dim, head_dim, fmt)
            pl = gqa_bms_page_layout(lay, page_rows=64)
            raw_k, view_k = allocate_bms_kv_cache(num_pages, pl, device=device, fill=0xFF)
            sl = torch.arange(cache_len, dtype=torch.int32, device=device)
            pack_gqa_int_kv(k, v, view_k, sl, lay)
            raw_v = raw_k
            k_lay = lay
            v_arg = None
            k_stride = v_stride = pl.page_stride_bytes

        compiled, merge_c = _get_selected_compiled(
            q_heads=q_heads,
            kv_heads=kv_heads,
            head_dim=head_dim,
            selection_width=sel_w,
            selection_groups=sel_groups,
            direct_output=direct_output,
            kv_warps=2,
            k_layout=k_lay,
            v_layout=v_arg,
            k_page_stride=k_stride,
            v_page_stride=v_stride,
            device=device,
        )
        out = torch.empty((rows, q_heads, head_dim), dtype=torch.bfloat16, device=device)
        _launch_selected(
            compiled,
            merge_c,
            q=q,
            k_pool_raw=raw_k,
            v_pool_raw=raw_v,
            block_table=block_table,
            request_ids=request_ids,
            selected_positions=selected_positions,
            query_positions=query_positions,
            out=out,
            splits=1 if direct_output else 2,
        )
        torch.cuda.synchronize()
        return out

    o_k1 = _run_one(k1_fmt)
    o_bms = _run_one(bms_fmt)
    assert torch.equal(o_bms.view(torch.uint16), o_k1.view(torch.uint16))


# ---------------------------------------------------------------------------
# G4: Sealed + Mixed Open/Sealed Attention Oracle + Spec == Decode Invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", GQA_BMS_FORMATS)
@pytest.mark.parametrize("planar", (False, True))
def test_g4_forward_extend_bms_oracle_and_spec_invariance(fmt: str, planar: bool) -> None:
    """G4: Sealed + open BMS attention matches FP32 oracle & keeps strict spec == decode bitwise invariance."""
    device = require_b12x()
    q_heads, kv_heads, head_dim = 16, 4, 128
    # 3 sealed pages (0..191) + 1 open page (192..218) = 219 tokens (plus page 3 holds up to 256 for MSA 2 blocks)
    cache_len = 219
    num_pages = 4
    k, v = _make_bms_test_kv(cache_len, kv_heads, head_dim, head_dim, device=device, seed=404)

    kf, _, vf = fmt.partition(":")
    vf = vf or kf
    if planar:
        k_lay = gqa_record_layout(kv_heads, head_dim, 0, kf)
        v_lay = gqa_record_layout(kv_heads, head_dim, 0, vf)
        kp = gqa_bms_page_layout(k_lay, page_rows=64)
        vp = gqa_bms_page_layout(v_lay, page_rows=64)
        raw_k, view_k = allocate_bms_kv_cache(num_pages, kp, device=device, fill=0xFF)
        raw_v, view_v = allocate_bms_kv_cache(num_pages, vp, device=device, fill=0xFF)
        sl = torch.arange(cache_len, dtype=torch.int32, device=device)
        pack_gqa_int_kv(k, None, view_k, sl, k_lay)
        pack_gqa_int_kv(v, None, view_v, sl, v_lay)
        sealed_pages = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
        starts = torch.tensor([0, 64, 128], dtype=torch.int32, device=device)
        if kf == "i4m":
            seal_gqa_bms_pages_from_kv(k, None, view_k, starts, sealed_pages, k_lay)
        if vf == "i4m":
            seal_gqa_bms_pages_from_kv(v, None, view_v, starts, sealed_pages, v_lay)
        k_stride, v_stride = kp.page_stride_bytes, vp.page_stride_bytes
        # Build exact dequantized K/V from Torch oracle
        k_deq_pages = [unpack_gqa_bms_page_torch(raw_k[p], k_lay)[0] for p in range(num_pages)]
        v_deq_pages = [unpack_gqa_bms_page_torch(raw_v[p], v_lay)[0] for p in range(num_pages)]
        k_deq = torch.cat(k_deq_pages, dim=0)[:cache_len]
        v_deq = torch.cat(v_deq_pages, dim=0)[:cache_len]
    else:
        lay = integer_record_layout(kv_heads, head_dim, head_dim, fmt)
        pl = gqa_bms_page_layout(lay, page_rows=64)
        raw_k, view_k = allocate_bms_kv_cache(num_pages, pl, device=device, fill=0xFF)
        sl = torch.arange(cache_len, dtype=torch.int32, device=device)
        pack_gqa_int_kv(k, v, view_k, sl, lay)
        seal_gqa_bms_pages_from_kv(
            k,
            v,
            view_k,
            torch.tensor([0, 64, 128], dtype=torch.int32, device=device),
            torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
            lay,
        )
        raw_v = raw_k
        k_lay = v_lay = lay
        k_stride = v_stride = pl.page_stride_bytes
        pairs = [unpack_gqa_bms_page_torch(raw_k[p], lay) for p in range(num_pages)]
        k_deq = torch.cat([p[0] for p in pairs], dim=0)[:cache_len]
        v_deq = torch.cat([p[1] for p in pairs], dim=0)[:cache_len]
    torch.cuda.synchronize()

    page_table = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)
    gen = torch.Generator(device=device).manual_seed(405)
    q_all = torch.randn((96, q_heads, head_dim), generator=gen, device=device, dtype=torch.bfloat16)

    # 1. Raw decode/verify path (qo_len = 1..64) + exact spec == decode bitwise invariance!
    dec_runner, dec_compiled = _get_extend_runner(
        q_heads=q_heads,
        kv_heads=kv_heads,
        k_layout=k_lay,
        v_layout=v_lay,
        k_page_stride=k_stride,
        v_page_stride=v_stride,
        raw_decode=True,
        msa_block_sparse=False,
        device=device,
    )
    # Run decode at every position in [cache_len - 64 .. cache_len - 1] (crosses sealed/open boundary 191->192!)
    q64 = q_all[:64].contiguous()
    single_outs = []
    for i in range(64):
        cl = cache_len - 64 + i + 1
        out1 = torch.empty((1, q_heads, head_dim), dtype=torch.bfloat16, device=device)
        lse1 = torch.empty((1, q_heads), dtype=torch.float32, device=device)
        _launch_extend(
            dec_compiled,
            dec_runner,
            q=q64[i : i + 1],
            k_pool_raw=raw_k,
            v_pool_raw=raw_v,
            page_table=page_table,
            cache_seqlens=torch.tensor([cl], dtype=torch.int32, device=device),
            cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32, device=device),
            out=out1,
            lse=lse1,
        )
        single_outs.append(out1)
    torch.cuda.synchronize()
    dec_ref_rows = torch.cat(single_outs, dim=0)  # [64, Hq, D]

    # Check oracle accuracy on the 64 decoded rows vs exact FP32 attention over dequantized BMS cache!
    fp32_ref_64 = _ref_causal_gqa_attention(q64, k_deq, v_deq, cache_len=cache_len)
    _assert_attention_close(dec_ref_rows, fp32_ref_64, min_cos=0.9999, max_rmse=0.015)

    # Assert exact spec == decode bitwise invariance for verify widths 2, 4, 8, 16, 32, 64!
    for verify_rows in (2, 4, 8, 16, 32, 64):
        qv = q64[64 - verify_rows :].contiguous()
        outv = torch.empty((verify_rows, q_heads, head_dim), dtype=torch.bfloat16, device=device)
        lsev = torch.empty((verify_rows, q_heads), dtype=torch.float32, device=device)
        _launch_extend(
            dec_compiled,
            dec_runner,
            q=qv,
            k_pool_raw=raw_k,
            v_pool_raw=raw_v,
            page_table=page_table,
            cache_seqlens=torch.tensor([cache_len], dtype=torch.int32, device=device),
            cu_seqlens_q=torch.tensor([0, verify_rows], dtype=torch.int32, device=device),
            out=outv,
            lse=lsev,
        )
        torch.cuda.synchronize()
        assert torch.equal(
            outv.view(torch.uint16), dec_ref_rows[64 - verify_rows :].view(torch.uint16)
        ), f"spec == decode bitwise invariance failed for verify_rows={verify_rows} ({fmt}, planar={planar})"

    # 2. Prefill extend path (use_int_raw_decode=False, qo_len = 96)
    pre_runner, pre_compiled = _get_extend_runner(
        q_heads=q_heads,
        kv_heads=kv_heads,
        k_layout=k_lay,
        v_layout=v_lay,
        k_page_stride=k_stride,
        v_page_stride=v_stride,
        raw_decode=False,
        msa_block_sparse=False,
        device=device,
    )
    out_pre = torch.empty((96, q_heads, head_dim), dtype=torch.bfloat16, device=device)
    lse_pre = torch.empty((96, q_heads), dtype=torch.float32, device=device)
    _launch_extend(
        pre_compiled,
        pre_runner,
        q=q_all,
        k_pool_raw=raw_k,
        v_pool_raw=raw_v,
        page_table=page_table,
        cache_seqlens=torch.tensor([cache_len], dtype=torch.int32, device=device),
        cu_seqlens_q=torch.tensor([0, 96], dtype=torch.int32, device=device),
        out=out_pre,
        lse=lse_pre,
    )
    torch.cuda.synchronize()
    fp32_ref_96 = _ref_causal_gqa_attention(q_all, k_deq, v_deq, cache_len=cache_len)
    _assert_attention_close(out_pre, fp32_ref_96, min_cos=0.9999, max_rmse=0.015)

    # 3. MSA block-sparse decode path (2 blocks = 4 pages: block 0 fully sealed, block 1 half sealed + open!)
    msa_runner, msa_compiled = _get_extend_runner(
        q_heads=q_heads,
        kv_heads=kv_heads,
        k_layout=k_lay,
        v_layout=v_lay,
        k_page_stride=k_stride,
        v_page_stride=v_stride,
        raw_decode=True,
        msa_block_sparse=True,
        device=device,
    )
    q2k = torch.full((kv_heads, 1, 16), -1, dtype=torch.int32, device=device)
    q2k[:, :, 0] = 0
    q2k[:, :, 1] = 1
    out_msa = torch.empty((1, q_heads, head_dim), dtype=torch.bfloat16, device=device)
    lse_msa = torch.empty((1, q_heads), dtype=torch.float32, device=device)
    _launch_extend(
        msa_compiled,
        msa_runner,
        q=q64[-1:],
        k_pool_raw=raw_k,
        v_pool_raw=raw_v,
        page_table=page_table,
        cache_seqlens=torch.tensor([cache_len], dtype=torch.int32, device=device),
        cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32, device=device),
        out=out_msa,
        lse=lse_msa,
        q2k_indices=q2k,
    )
    torch.cuda.synchronize()
    # Both blocks selected -> matches dense decode at position cache_len - 1!
    _assert_attention_close(out_msa, fp32_ref_64[-1:], min_cos=0.9999, max_rmse=0.015)


@pytest.mark.parametrize("fmt", GQA_BMS_FORMATS)
@pytest.mark.parametrize(
    ("q_heads", "kv_heads", "head_dim", "planar", "sel_groups", "direct_output"),
    [
        (24, 2, 256, False, 1, True),
        (24, 2, 256, False, 1, False),
        (32, 4, 192, True, 4, True),
    ],
)
def test_g4_selected_forward_bms_oracle(
    fmt: str,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    planar: bool,
    sel_groups: int,
    direct_output: bool,
) -> None:
    """G4: Selected-position GQA attention over mixed sealed + open BMS cache matches FP32 oracle."""
    device = require_b12x()
    cache_len = 219
    num_pages = 4
    rows = 3
    sel_w = 160

    k, v = _make_bms_test_kv(cache_len, kv_heads, head_dim, head_dim, device=device, seed=414)
    gen = torch.Generator(device=device).manual_seed(415)
    q = torch.randn((rows, q_heads, head_dim), generator=gen, device=device, dtype=torch.bfloat16)

    kf, _, vf = fmt.partition(":")
    vf = vf or kf
    if planar:
        k_lay = gqa_record_layout(kv_heads, head_dim, 0, kf)
        v_lay = gqa_record_layout(kv_heads, head_dim, 0, vf)
        kp = gqa_bms_page_layout(k_lay, page_rows=64)
        vp = gqa_bms_page_layout(v_lay, page_rows=64)
        raw_k, view_k = allocate_bms_kv_cache(num_pages, kp, device=device, fill=0xFF)
        raw_v, view_v = allocate_bms_kv_cache(num_pages, vp, device=device, fill=0xFF)
        sl = torch.arange(cache_len, dtype=torch.int32, device=device)
        pack_gqa_int_kv(k, None, view_k, sl, k_lay)
        pack_gqa_int_kv(v, None, view_v, sl, v_lay)
        starts = torch.tensor([0, 64, 128], dtype=torch.int32, device=device)
        pages = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
        if kf == "i4m":
            seal_gqa_bms_pages_from_kv(k, None, view_k, starts, pages, k_lay)
        if vf == "i4m":
            seal_gqa_bms_pages_from_kv(v, None, view_v, starts, pages, v_lay)
        k_stride, v_stride = kp.page_stride_bytes, vp.page_stride_bytes
        v_arg = v_lay
        k_deq = torch.cat([unpack_gqa_bms_page_torch(raw_k[p], k_lay)[0] for p in range(num_pages)], dim=0)[:cache_len]
        v_deq = torch.cat([unpack_gqa_bms_page_torch(raw_v[p], v_lay)[0] for p in range(num_pages)], dim=0)[:cache_len]
    else:
        lay = integer_record_layout(kv_heads, head_dim, head_dim, fmt)
        pl = gqa_bms_page_layout(lay, page_rows=64)
        raw_k, view_k = allocate_bms_kv_cache(num_pages, pl, device=device, fill=0xFF)
        sl = torch.arange(cache_len, dtype=torch.int32, device=device)
        pack_gqa_int_kv(k, v, view_k, sl, lay)
        seal_gqa_bms_pages_from_kv(
            k,
            v,
            view_k,
            torch.tensor([0, 64, 128], dtype=torch.int32, device=device),
            torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
            lay,
        )
        raw_v = raw_k
        k_lay = lay
        v_arg = None
        k_stride = v_stride = pl.page_stride_bytes
        pairs = [unpack_gqa_bms_page_torch(raw_k[p], lay) for p in range(num_pages)]
        k_deq = torch.cat([p[0] for p in pairs], dim=0)[:cache_len]
        v_deq = torch.cat([p[1] for p in pairs], dim=0)[:cache_len]

    compiled, merge_c = _get_selected_compiled(
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        selection_width=sel_w,
        selection_groups=sel_groups,
        direct_output=direct_output,
        kv_warps=2,
        k_layout=k_lay,
        v_layout=v_arg,
        k_page_stride=k_stride,
        v_page_stride=v_stride,
        device=device,
    )
    block_table = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)
    request_ids = torch.zeros((rows,), dtype=torch.int32, device=device)
    query_positions = torch.tensor([cache_len - 3, cache_len - 2, cache_len - 1], dtype=torch.int64, device=device)
    # Non-contiguous selections spanning sealed pages (0,1,2) AND open page (3) + masked (-1) slots!
    selected_positions = torch.full((rows, sel_groups, sel_w), -1, dtype=torch.int32, device=device)
    for r in range(rows):
        for sg in range(sel_groups):
            vals = ((torch.arange(sel_w, dtype=torch.int32, device=device) * (5 + sg) + r * 11) % cache_len)
            selected_positions[r, sg] = vals
            selected_positions[r, sg, -13:] = -1

    out = torch.empty((rows, q_heads, head_dim), dtype=torch.bfloat16, device=device)
    _launch_selected(
        compiled,
        merge_c,
        q=q,
        k_pool_raw=raw_k,
        v_pool_raw=raw_v,
        block_table=block_table,
        request_ids=request_ids,
        selected_positions=selected_positions,
        query_positions=query_positions,
        out=out,
        splits=1 if direct_output else 2,
    )
    torch.cuda.synchronize()
    ref = _ref_selected_gqa_attention(q, k_deq, v_deq, selected_positions, query_positions)
    _assert_attention_close(out, ref, min_cos=0.9999, max_rmse=0.015)


# ---------------------------------------------------------------------------
# G5: Big-PID Int64 Past 2^32 Byte Offset Line Across All BMS Kernels
# ---------------------------------------------------------------------------


def test_g5_big_pid_int64_all_bms_kernels() -> None:
    """G5: Writer, sealer (staging + direct), unpack, forward_extend, and _selected_forward work past 2^32 B."""
    device = require_b12x()

    # Part A: D128 combined i4m (writer, sealer, unpack, forward_extend raw decode + prefill extend)
    q_heads, kv_heads, head_dim = 16, 4, 128
    lay = integer_record_layout(kv_heads, head_dim, head_dim, "i4m")
    pl = gqa_bms_page_layout(lay, page_rows=64)
    # Place high pages strictly past 2^32 bytes (catches BOTH Int32 and Uint32 overflow!)
    high_page = (1 << 32) // pl.page_stride_bytes + 4
    num_pages = high_page + 2
    assert high_page * pl.page_stride_bytes > (1 << 32)

    raw_big = torch.empty((num_pages, pl.page_stride_bytes), dtype=torch.uint8, device=device)
    view_big = torch.as_strided(
        raw_big,
        size=(num_pages, 64, lay.record_bytes),
        stride=(pl.page_stride_bytes, lay.record_bytes, 1),
    )
    # Poison page 0 (canary: must stay untouched!) and high pages
    raw_big[0].fill_(0x5A)
    raw_big[high_page : high_page + 2].fill_(0xFF)

    # Small low-pid reference pool (pages 0, 1)
    raw_low, view_low = allocate_bms_kv_cache(2, pl, device=device, fill=0xFF)

    k, v = _make_bms_test_kv(91, kv_heads, head_dim, head_dim, device=device, seed=505)
    channels = integer_bms_channels(lay)
    staging = torch.empty((1, 64, channels), dtype=torch.bfloat16, device=device)

    # 1. Open-page writer at high_page (64 tokens sealed) and high_page+1 (27 tokens open)
    slots_hi = torch.arange(91, dtype=torch.int64, device=device) + high_page * 64
    slots_lo = torch.arange(91, dtype=torch.int64, device=device)
    st_slots = torch.cat(
        [
            torch.zeros((64,), dtype=torch.int32, device=device),
            torch.full((27,), -1, dtype=torch.int32, device=device),
        ]
    )
    pack_gqa_bms_open_kv(k, v, view_big, staging, slots_hi, st_slots, lay)
    seal_gqa_bms_pages(
        staging,
        view_big,
        torch.tensor([0], dtype=torch.int32, device=device),
        torch.tensor([high_page], dtype=torch.int64, device=device),
        lay,
    )
    # Also test prefill direct-rows seal into low pool for exact comparison
    pack_gqa_int_kv(k, v, view_low, slots_lo, lay)
    seal_gqa_bms_pages_from_kv(
        k,
        v,
        view_low,
        torch.tensor([0], dtype=torch.int32, device=device),
        torch.tensor([0], dtype=torch.int32, device=device),
        lay,
    )
    torch.cuda.synchronize()
    assert (raw_big[0] == 0x5A).all(), "Big-pid write corrupted page 0!"
    assert torch.equal(raw_big[high_page], raw_low[0])
    assert torch.equal(raw_big[high_page + 1], raw_low[1])

    # 2. Unpack at high_page
    ko_hi, vo_hi = torch.empty_like(k), torch.empty_like(v)
    ko_lo, vo_lo = torch.empty_like(k), torch.empty_like(v)
    unpack_gqa_int_kv(view_big, slots_hi, ko_hi, vo_hi, lay)
    unpack_gqa_int_kv(view_low, slots_lo, ko_lo, vo_lo, lay)
    torch.cuda.synchronize()
    assert torch.equal(ko_hi.view(torch.uint16), ko_lo.view(torch.uint16))
    assert torch.equal(vo_hi.view(torch.uint16), vo_lo.view(torch.uint16))

    # 3. forward_extend_generic (both raw decode AND prefill extend) at high_page
    gen = torch.Generator(device=device).manual_seed(506)
    q_dec = torch.randn((1, q_heads, head_dim), generator=gen, device=device, dtype=torch.bfloat16)
    q_pre = torch.randn((16, q_heads, head_dim), generator=gen, device=device, dtype=torch.bfloat16)
    pt_hi = torch.tensor([[high_page, high_page + 1]], dtype=torch.int32, device=device)
    pt_lo = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
    cs = torch.tensor([91], dtype=torch.int32, device=device)

    for raw_decode, q in ((True, q_dec), (False, q_pre)):
        runner, compiled = _get_extend_runner(
            q_heads=q_heads,
            kv_heads=kv_heads,
            k_layout=lay,
            v_layout=lay,
            k_page_stride=pl.page_stride_bytes,
            v_page_stride=pl.page_stride_bytes,
            raw_decode=raw_decode,
            device=device,
        )
        cuq = torch.tensor([0, q.shape[0]], dtype=torch.int32, device=device)
        o_hi = torch.empty_like(q)
        o_lo = torch.empty_like(q)
        lse_hi = torch.empty((q.shape[0], q_heads), dtype=torch.float32, device=device)
        lse_lo = torch.empty((q.shape[0], q_heads), dtype=torch.float32, device=device)
        _launch_extend(
            compiled, runner, q=q, k_pool_raw=raw_big, v_pool_raw=raw_big,
            page_table=pt_hi, cache_seqlens=cs, cu_seqlens_q=cuq, out=o_hi, lse=lse_hi,
        )
        _launch_extend(
            compiled, runner, q=q, k_pool_raw=raw_low, v_pool_raw=raw_low,
            page_table=pt_lo, cache_seqlens=cs, cu_seqlens_q=cuq, out=o_lo, lse=lse_lo,
        )
        torch.cuda.synchronize()
        assert torch.equal(o_hi.view(torch.uint16), o_lo.view(torch.uint16))

    del raw_big, view_big
    torch.cuda.empty_cache()

    # Part B: _selected_forward D256 combined i4m at big-pid > 2^32 B
    lay256 = integer_record_layout(2, 256, 256, "i4m")
    pl256 = gqa_bms_page_layout(lay256, page_rows=64)
    hp256 = (1 << 32) // pl256.page_stride_bytes + 4
    assert hp256 * pl256.page_stride_bytes > (1 << 32)
    raw256_big = torch.empty((hp256 + 2, pl256.page_stride_bytes), dtype=torch.uint8, device=device)
    view256_big = torch.as_strided(
        raw256_big,
        size=(hp256 + 2, 64, lay256.record_bytes),
        stride=(pl256.page_stride_bytes, lay256.record_bytes, 1),
    )
    raw256_big[0].fill_(0x5A)
    raw256_big[hp256 : hp256 + 2].fill_(0xFF)
    raw256_low, view256_low = allocate_bms_kv_cache(2, pl256, device=device, fill=0xFF)

    k256, v256 = _make_bms_test_kv(91, 2, 256, 256, device=device, seed=507)
    sl_hi = torch.arange(91, dtype=torch.int64, device=device) + hp256 * 64
    sl_lo = torch.arange(91, dtype=torch.int64, device=device)
    pack_gqa_int_kv(k256, v256, view256_big, sl_hi, lay256)
    seal_gqa_bms_pages_from_kv(
        k256, v256, view256_big,
        torch.tensor([0], dtype=torch.int32, device=device),
        torch.tensor([hp256], dtype=torch.int64, device=device),
        lay256,
    )
    pack_gqa_int_kv(k256, v256, view256_low, sl_lo, lay256)
    seal_gqa_bms_pages_from_kv(
        k256, v256, view256_low,
        torch.tensor([0], dtype=torch.int32, device=device),
        torch.tensor([0], dtype=torch.int32, device=device),
        lay256,
    )
    compiled_sel, _ = _get_selected_compiled(
        q_heads=24, kv_heads=2, head_dim=256, selection_width=96, selection_groups=1,
        direct_output=True, kv_warps=2, k_layout=lay256, v_layout=None,
        k_page_stride=pl256.page_stride_bytes, v_page_stride=pl256.page_stride_bytes,
        device=device,
    )
    q256 = torch.randn((1, 24, 256), generator=gen, device=device, dtype=torch.bfloat16)
    sel_pos = torch.arange(96, dtype=torch.int32, device=device).reshape(1, 1, 96)
    sel_pos[0, 0, 91:] = -1
    req_ids = torch.zeros((1,), dtype=torch.int32, device=device)
    qpos = torch.tensor([90], dtype=torch.int64, device=device)
    o256_hi = torch.empty_like(q256)
    o256_lo = torch.empty_like(q256)
    _launch_selected(
        compiled_sel, None, q=q256, k_pool_raw=raw256_big, v_pool_raw=raw256_big,
        block_table=torch.tensor([[hp256, hp256 + 1]], dtype=torch.int32, device=device),
        request_ids=req_ids, selected_positions=sel_pos, query_positions=qpos, out=o256_hi,
    )
    _launch_selected(
        compiled_sel, None, q=q256, k_pool_raw=raw256_low, v_pool_raw=raw256_low,
        block_table=torch.tensor([[0, 1]], dtype=torch.int32, device=device),
        request_ids=req_ids, selected_positions=sel_pos, query_positions=qpos, out=o256_lo,
    )
    torch.cuda.synchronize()
    assert (raw256_big[0] == 0x5A).all()
    assert torch.equal(o256_hi.view(torch.uint16), o256_lo.view(torch.uint16))


# ---------------------------------------------------------------------------
# G6: Poisoned 0xFF Pool Header-Zero Invariant
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fmt", GQA_BMS_FORMATS)
def test_g6_poisoned_pool_header_zero_invariant(fmt: str) -> None:
    """G6: Writing row 0 into an 0xFF-poisoned pool zeroes all 4 block headers so attention stays clean."""
    device = require_b12x()
    lay = integer_record_layout(8, 128, 128, fmt)
    pl = gqa_bms_page_layout(lay, page_rows=64)
    raw_pool, kv_cache = allocate_bms_kv_cache(2, pl, device=device, fill=0xFF)
    staging = torch.empty((1, 64, integer_bms_channels(lay)), dtype=torch.bfloat16, device=device)

    k, v = _make_bms_test_kv(23, 8, 128, 128, device=device, seed=606)
    slots = torch.arange(23, dtype=torch.int32, device=device)
    st_slots = torch.zeros((23,), dtype=torch.int32, device=device)
    pack_gqa_bms_open_kv(k, v, kv_cache, staging, slots, st_slots, lay)
    torch.cuda.synchronize()

    # All 4 block headers of page 0 must be exact 0x00 (including empty blocks 2 and 3!)
    assert (raw_pool[0, pl.headers_offset :] == 0).all()
    assert (raw_pool[1] == 0xFF).all()

    # Attention over poisoned-then-written open page 0 must be finite and match clean K1 oracle!
    runner, compiled = _get_extend_runner(
        q_heads=16, kv_heads=8, k_layout=lay, v_layout=lay,
        k_page_stride=pl.page_stride_bytes, v_page_stride=pl.page_stride_bytes,
        raw_decode=True, device=device,
    )
    gen = torch.Generator(device=device).manual_seed(607)
    q = torch.randn((1, 16, 128), generator=gen, device=device, dtype=torch.bfloat16)
    out = torch.empty_like(q)
    lse = torch.empty((1, 16), dtype=torch.float32, device=device)
    _launch_extend(
        compiled, runner, q=q, k_pool_raw=raw_pool, v_pool_raw=raw_pool,
        page_table=torch.tensor([[0]], dtype=torch.int32, device=device),
        cache_seqlens=torch.tensor([23], dtype=torch.int32, device=device),
        cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32, device=device),
        out=out, lse=lse,
    )
    torch.cuda.synchronize()
    k_deq, v_deq = unpack_gqa_bms_page_torch(raw_pool[0], lay)
    ref = _ref_causal_gqa_attention(q, k_deq[:23], v_deq[:23], cache_len=23)
    _assert_attention_close(out, ref, min_cos=0.9999, max_rmse=0.015)


# ---------------------------------------------------------------------------
# G7: CUDA Graph Replay Across 1-3 Page Boundaries + Frozen Kernel Resolution
# ---------------------------------------------------------------------------


def test_g7_cuda_graph_replay_and_frozen_kernel_resolution() -> None:
    """G7: Precompile before freeze; replay decode graph across 3 page seals bitwise == eager."""
    device = require_b12x()
    q_heads, kv_heads, head_dim = 16, 4, 128
    lay = integer_record_layout(kv_heads, head_dim, head_dim, "i4m")
    pl = gqa_bms_page_layout(lay, page_rows=64)
    channels = integer_bms_channels(lay)
    max_pages = 4
    total_steps = 150  # crosses 64 (seal p0) and 128 (seal p1) and stays open on p2 (22 tokens)

    # Fixed graph buffers
    raw_g, view_g = allocate_bms_kv_cache(max_pages, pl, device=device, fill=0xFF)
    raw_e, view_e = allocate_bms_kv_cache(max_pages, pl, device=device, fill=0xFF)
    staging_g = torch.zeros((2, 64, channels), dtype=torch.bfloat16, device=device)
    staging_e = torch.zeros((2, 64, channels), dtype=torch.bfloat16, device=device)

    k_all, v_all = _make_bms_test_kv(total_steps, kv_heads, head_dim, head_dim, device=device, seed=707)
    gen = torch.Generator(device=device).manual_seed(708)
    q_all = torch.randn((total_steps, q_heads, head_dim), generator=gen, device=device, dtype=torch.bfloat16)

    q_buf = torch.empty((1, q_heads, head_dim), dtype=torch.bfloat16, device=device)
    k_buf = torch.empty((1, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    v_buf = torch.empty((1, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    slot_buf = torch.zeros((1,), dtype=torch.int32, device=device)
    st_slot_buf = torch.zeros((1,), dtype=torch.int32, device=device)
    pt_buf = torch.arange(max_pages, dtype=torch.int32, device=device).unsqueeze(0)
    cs_buf = torch.ones((1,), dtype=torch.int32, device=device)
    cuq_buf = torch.tensor([0, 1], dtype=torch.int32, device=device)
    out_buf = torch.empty((1, q_heads, head_dim), dtype=torch.bfloat16, device=device)
    lse_buf = torch.empty((1, q_heads), dtype=torch.float32, device=device)
    work_bufs = {
        "req_idx": torch.zeros((1,), dtype=torch.int32, device=device),
        "qo_tile": torch.zeros((1,), dtype=torch.int32, device=device),
        "kv_tile": torch.zeros((1,), dtype=torch.int32, device=device),
        "o_indptr": torch.zeros((2,), dtype=torch.int32, device=device),
        "kv_chunk": torch.zeros((1,), dtype=torch.int32, device=device),
        "kv_win": torch.zeros((1,), dtype=torch.int32, device=device),
        "valid_mask": torch.ones((1,), dtype=torch.int32, device=device),
        "dummy_f32": torch.zeros((1,), dtype=torch.float32, device=device),
        "dummy_i64": torch.zeros((1,), dtype=torch.int64, device=device),
    }

    # Precompile ALL kernels BEFORE freezing resolution (zero live counts in compile keys!).
    compile_gqa_bms_open_pack(k_buf, v_buf, view_g, staging_g, slot_buf, st_slot_buf, lay)
    seal_s_dummy = torch.zeros((1,), dtype=torch.int32, device=device)
    seal_p_dummy = torch.zeros((1,), dtype=torch.int32, device=device)
    compile_gqa_bms_seal(staging_g, view_g, seal_s_dummy, seal_p_dummy, lay)
    compile_gqa_bms_seal_from_kv(k_all[:64], v_all[:64], view_g, seal_s_dummy, seal_p_dummy, lay)
    compile_gqa_int_unpack(view_g, slot_buf, k_buf, v_buf, lay)
    dec_runner, dec_compiled = _get_extend_runner(
        q_heads=q_heads, kv_heads=kv_heads, k_layout=lay, v_layout=lay,
        k_page_stride=pl.page_stride_bytes, v_page_stride=pl.page_stride_bytes,
        raw_decode=True, device=device,
    )

    # Also precompile _selected_forward D256 BMS
    lay256 = integer_record_layout(2, 256, 256, "i4m")
    pl256 = gqa_bms_page_layout(lay256, page_rows=64)
    sel_compiled, _ = _get_selected_compiled(
        q_heads=24, kv_heads=2, head_dim=256, selection_width=128, selection_groups=1,
        direct_output=True, kv_warps=2, k_layout=lay256, v_layout=None,
        k_page_stride=pl256.page_stride_bytes, v_page_stride=pl256.page_stride_bytes,
        device=device,
    )
    torch.cuda.synchronize()

    # Enter frozen kernel resolution! Any compile miss raises KernelResolutionFrozenError.
    with kernel_resolution_guard("test_g7_bms_frozen"):
        # 1. Prove multiple live counts reuse the exact same compiled writer/sealer/unpack callables.
        raw_tmp, view_tmp = allocate_bms_kv_cache(3, pl, device=device, fill=0xFF)
        st_tmp = torch.zeros((3, 64, channels), dtype=torch.bfloat16, device=device)
        for live_n in (1, 7, 16, 64):
            sl = torch.arange(live_n, dtype=torch.int32, device=device)
            pack_gqa_bms_open_kv(
                k_all[:live_n], v_all[:live_n], view_tmp, st_tmp, sl,
                torch.zeros((live_n,), dtype=torch.int32, device=device), lay,
            )
            ko_t = torch.empty((live_n, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
            vo_t = torch.empty((live_n, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
            unpack_gqa_int_kv(view_tmp, sl, ko_t, vo_t, lay)
        for num_seals in (1, 2, 3):
            seal_gqa_bms_pages(
                st_tmp, view_tmp,
                torch.zeros((num_seals,), dtype=torch.int32, device=device),
                torch.arange(num_seals, dtype=torch.int32, device=device),
                lay,
            )
        torch.cuda.synchronize()

        # 2. Capture CUDA graph for one decode step (write open token + decode attention).
        # Warmup on side stream before capture
        s = torch.cuda.Stream(device=device)
        s.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(s):
            k_buf.copy_(k_all[0:1])
            v_buf.copy_(v_all[0:1])
            q_buf.copy_(q_all[0:1])
            slot_buf.fill_(0)
            st_slot_buf.fill_(0)
            cs_buf.fill_(1)
            pack_gqa_bms_open_kv(k_buf, v_buf, view_g, staging_g, slot_buf, st_slot_buf, lay)
            _launch_extend(
                dec_compiled, dec_runner, q=q_buf, k_pool_raw=raw_g, v_pool_raw=raw_g,
                page_table=pt_buf, cache_seqlens=cs_buf, cu_seqlens_q=cuq_buf,
                out=out_buf, lse=lse_buf, work_bufs=work_bufs,
            )
        torch.cuda.current_stream(device).wait_stream(s)
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            pack_gqa_bms_open_kv(k_buf, v_buf, view_g, staging_g, slot_buf, st_slot_buf, lay)
            _launch_extend(
                dec_compiled, dec_runner, q=q_buf, k_pool_raw=raw_g, v_pool_raw=raw_g,
                page_table=pt_buf, cache_seqlens=cs_buf, cu_seqlens_q=cuq_buf,
                out=out_buf, lse=lse_buf, work_bufs=work_bufs,
            )

        # Reset caches and step through all 150 tokens across 2 page seals (64 and 128),
        # running seal_gqa_bms_pages directly outside the graph per RFC #402 C5!
        raw_g.fill_(0xFF)
        raw_e.fill_(0xFF)
        staging_g.zero_()
        staging_e.zero_()
        out_eager = torch.empty_like(out_buf)
        lse_eager = torch.empty_like(lse_buf)

        # Check key boundary steps + regular steps across pages 0, 1, 2
        check_steps = {0, 15, 16, 62, 63, 64, 65, 126, 127, 128, 129, 149}
        for step in range(total_steps):
            page_id = step // 64
            k_buf.copy_(k_all[step : step + 1])
            v_buf.copy_(v_all[step : step + 1])
            q_buf.copy_(q_all[step : step + 1])
            slot_buf.fill_(step)
            st_slot_buf.fill_(page_id & 1)
            cs_buf.fill_(step + 1)

            # Graph replay
            g.replay()
            # Eager reference
            pack_gqa_bms_open_kv(k_buf, v_buf, view_e, staging_e, slot_buf, st_slot_buf, lay)
            _launch_extend(
                dec_compiled, dec_runner, q=q_buf, k_pool_raw=raw_e, v_pool_raw=raw_e,
                page_table=pt_buf, cache_seqlens=cs_buf, cu_seqlens_q=cuq_buf,
                out=out_eager, lse=lse_eager, work_bufs=work_bufs,
            )
            if step in check_steps:
                torch.cuda.synchronize()
                assert torch.equal(out_buf.view(torch.uint16), out_eager.view(torch.uint16)), (
                    f"G7 graph replay != eager at step {step}"
                )
            # Seal completed 64-token page directly outside graph (RFC C5)!
            if (step + 1) % 64 == 0:
                sp = torch.tensor([page_id], dtype=torch.int32, device=device)
                ss = torch.tensor([page_id & 1], dtype=torch.int32, device=device)
                seal_gqa_bms_pages(staging_g, view_g, ss, sp, lay)
                seal_gqa_bms_pages(staging_e, view_e, ss, sp, lay)

        torch.cuda.synchronize()
        assert torch.equal(raw_g, raw_e)

        # 3. Also verify _selected_forward CUDA graph replay under frozen resolution!
        raw256, view256 = allocate_bms_kv_cache(3, pl256, device=device, fill=0xFF)
        k256, v256 = _make_bms_test_kv(150, 2, 256, 256, device=device, seed=709)
        # Note: pack/seal on lay256 was not precompiled above, so build via Torch oracle -> copy into raw256
        for p in (0, 1):
            raw256[p].copy_(seal_gqa_bms_page_torch(k256[p * 64 : (p + 1) * 64], v256[p * 64 : (p + 1) * 64], lay256))
        raw256[2].zero_()
        raw256[2, : 22 * lay256.record_bytes].copy_(
            pack_gqa_record_torch(k256[128:150], v256[128:150], lay256).reshape(-1)
        )
        q256_buf = torch.randn((1, 24, 256), generator=gen, device=device, dtype=torch.bfloat16)
        bt256 = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=device)
        rid256 = torch.zeros((1,), dtype=torch.int32, device=device)
        sel256 = torch.arange(128, dtype=torch.int32, device=device).reshape(1, 1, 128)
        qpos256 = torch.tensor([149], dtype=torch.int64, device=device)
        o256_g = torch.empty_like(q256_buf)
        o256_e = torch.empty_like(q256_buf)
        dummy_s = torch.ones((1,), dtype=torch.float32, device=device)
        po256 = torch.empty((1, 1, 24, 256), dtype=torch.float32, device=device)
        plse256 = torch.empty((1, 1, 24), dtype=torch.float32, device=device)

        with torch.cuda.stream(s):
            _launch_selected(
                sel_compiled, None, q=q256_buf, k_pool_raw=raw256, v_pool_raw=raw256,
                block_table=bt256, request_ids=rid256, selected_positions=sel256,
                query_positions=qpos256, out=o256_g, partial_out=po256, partial_lse=plse256,
                dummy_scale=dummy_s,
            )
        torch.cuda.current_stream(device).wait_stream(s)
        torch.cuda.synchronize()
        g_sel = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_sel, stream=s):
            _launch_selected(
                sel_compiled, None, q=q256_buf, k_pool_raw=raw256, v_pool_raw=raw256,
                block_table=bt256, request_ids=rid256, selected_positions=sel256,
                query_positions=qpos256, out=o256_g, partial_out=po256, partial_lse=plse256,
                dummy_scale=dummy_s,
            )
        # Replay with updated selected positions crossing sealed (pages 0,1) + open (page 2)
        sel256.copy_((torch.arange(128, dtype=torch.int32, device=device) + 22).reshape(1, 1, 128))
        g_sel.replay()
        _launch_selected(
            sel_compiled, None, q=q256_buf, k_pool_raw=raw256, v_pool_raw=raw256,
            block_table=bt256, request_ids=rid256, selected_positions=sel256,
            query_positions=qpos256, out=o256_e, partial_out=po256, partial_lse=plse256,
            dummy_scale=dummy_s,
        )
        torch.cuda.synchronize()
        assert torch.equal(o256_g.view(torch.uint16), o256_e.view(torch.uint16))


# ---------------------------------------------------------------------------
# Review #1145 I2: Committed #411 Shared Vectors Verified on Device
# ---------------------------------------------------------------------------

_VECTORS_411_PATH = pathlib.Path(__file__).resolve().parent / "fixtures" / "bms-sealkv-i4-vectors.json"
_VECTORS_411_SHA256 = "21c30653335efbc87e2c18a029149f2a40798d8cedc8b63c0f30e8d207141679"


class _DeviceBmsMean16Kernel:
    """CuTe DSL device harness evaluating bms_mean16_pairwise_f32 over [N, 16] BF16 rows."""

    @cute.jit
    def __call__(
        self,
        rows_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        n_cases: Int32,
        stream: cuda.CUstream,
    ):
        rows_bf16 = cute.make_tensor(rows_ptr, cute.make_layout((n_cases * Int32(16),), stride=(1,)))
        out_f32 = cute.make_tensor(out_ptr, cute.make_layout((n_cases,), stride=(1,)))
        self.kernel(rows_bf16, out_f32, n_cases).launch(
            grid=(1, 1, 1), block=(32, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, rows_bf16: cute.Tensor, out_f32: cute.Tensor, n_cases: Int32):
        tid = Int32(cute.arch.thread_idx()[0])
        if tid < n_cases:
            base = tid * Int32(16)
            out_f32[tid] = bms_mean16_pairwise_f32(
                Float32(rows_bf16[base + Int32(0)]),
                Float32(rows_bf16[base + Int32(1)]),
                Float32(rows_bf16[base + Int32(2)]),
                Float32(rows_bf16[base + Int32(3)]),
                Float32(rows_bf16[base + Int32(4)]),
                Float32(rows_bf16[base + Int32(5)]),
                Float32(rows_bf16[base + Int32(6)]),
                Float32(rows_bf16[base + Int32(7)]),
                Float32(rows_bf16[base + Int32(8)]),
                Float32(rows_bf16[base + Int32(9)]),
                Float32(rows_bf16[base + Int32(10)]),
                Float32(rows_bf16[base + Int32(11)]),
                Float32(rows_bf16[base + Int32(12)]),
                Float32(rows_bf16[base + Int32(13)]),
                Float32(rows_bf16[base + Int32(14)]),
                Float32(rows_bf16[base + Int32(15)]),
            )


class _DeviceSealkvI4EncodeKernel:
    """CuTe DSL device harness packing a sealkv_i4 header plane and writing scalar-decoded FP32."""

    def __init__(self, kv_heads: int, head_dim: int):
        self.kv_heads = int(kv_heads)
        self.head_dim = int(head_dim)
        self.plane = sealkv_i4_plane_layout(self.kv_heads, self.head_dim)
        self.threads = 128

    @cute.jit
    def __call__(
        self,
        means_ptr: cute.Pointer,
        hdr_ptr: cute.Pointer,
        dec_scalar_ptr: cute.Pointer,
        stream: cuda.CUstream,
    ):
        n_elems = self.kv_heads * self.head_dim
        means_f32 = cute.make_tensor(means_ptr, cute.make_layout((n_elems,), stride=(1,)))
        hdr_bytes = cute.make_tensor(
            hdr_ptr, cute.make_layout((self.plane.header_bytes,), stride=(1,))
        )
        dec_scalar_f32 = cute.make_tensor(dec_scalar_ptr, cute.make_layout((n_elems,), stride=(1,)))
        self.kernel(means_f32, hdr_bytes, dec_scalar_f32).launch(
            grid=(self.kv_heads, 1, 1), block=(self.threads, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        means_f32: cute.Tensor,
        hdr_bytes: cute.Tensor,
        dec_scalar_f32: cute.Tensor,
    ):
        head = Int32(cute.arch.block_idx()[0])
        tidx = Int32(cute.arch.thread_idx()[0])
        warp_id = tidx // Int32(32)
        lane = tidx % Int32(32)
        allocator = cutlass.utils.SmemAllocator()
        s_mu = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((self.head_dim,), stride=(1,)),
            byte_alignment=16,
        )
        s_q = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.head_dim,), stride=(1,)),
            byte_alignment=16,
        )
        s_wmax = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((4,), stride=(1,)),
            byte_alignment=16,
        )

        # 1. Sanitize inputs and compute head-wide max_abs.
        local_max = Float32(0.0)
        head_base = head * Int32(self.head_dim)
        for it in cutlass.range_constexpr((self.head_dim + 127) // 128):
            d = Int32(it * 128) + tidx
            if d < Int32(self.head_dim):
                v = sanitize_f32_for_kv_quant(means_f32[head_base + d])
                s_mu[d] = v
                local_max = fmax_f32(local_max, fabs_f32(v))
        wmax = warp_max_f32(local_max)
        if lane == Int32(0):
            s_wmax[warp_id] = wmax
        cute.arch.sync_threads()
        max_abs = fmax_f32(
            fmax_f32(s_wmax[Int32(0)], s_wmax[Int32(1)]),
            fmax_f32(s_wmax[Int32(2)], s_wmax[Int32(3)]),
        )

        # 2. Quantize sealkv_i4 codes + scale and write exact header bytes.
        scale_bits, scale_f32 = compute_sealkv_i4_scale(max_abs)
        for it in cutlass.range_constexpr((self.head_dim + 127) // 128):
            d = Int32(it * 128) + tidx
            if d < Int32(self.head_dim):
                q = quantize_value_sealkv_i4(s_mu[d], scale_f32)
                s_q[d] = q
                dec_scalar_f32[head_base + d] = dequantize_sealkv_i4_scalar(q, scale_f32)
        cute.arch.sync_threads()

        hdr_base = get_ptr_as_int64(hdr_bytes, Int64(0))
        head_payload = self.plane.head_payload_bytes
        for it in cutlass.range_constexpr((head_payload + 127) // 128):
            bi = Int32(it * 128) + tidx
            if bi < Int32(head_payload):
                packed = sealkv_i4_pack_pair(s_q[bi * Int32(2)], s_q[bi * Int32(2) + Int32(1)])
                st_global_u8(
                    hdr_base + head.to(Int64) * Int64(head_payload) + bi.to(Int64),
                    packed,
                )
        if tidx == Int32(0):
            st_global_u16(
                hdr_base + Int64(self.plane.scales_offset) + head.to(Int64) * Int64(2),
                scale_bits,
            )
        if cutlass.const_expr(self.plane.pad_bytes > 0):
            if head == Int32(0) and tidx < Int32(self.plane.pad_bytes):
                st_global_u8(
                    hdr_base + Int64(self.plane.unaligned_bytes) + tidx.to(Int64),
                    Uint8(0),
                )


class _DeviceSealkvI4DecodeKernel:
    """Separate-launch CuTe DSL device decoder via sealkv_i4x8_to_f32x8 (stream-coherent ld.global.nc)."""

    def __init__(self, kv_heads: int, head_dim: int):
        self.kv_heads = int(kv_heads)
        self.head_dim = int(head_dim)
        self.plane = sealkv_i4_plane_layout(self.kv_heads, self.head_dim)
        self.threads = 128

    @cute.jit
    def __call__(
        self,
        hdr_ptr: cute.Pointer,
        dec_vec_ptr: cute.Pointer,
        stream: cuda.CUstream,
    ):
        n_elems = self.kv_heads * self.head_dim
        hdr_bytes = cute.make_tensor(
            hdr_ptr, cute.make_layout((self.plane.header_bytes,), stride=(1,))
        )
        dec_vec_f32 = cute.make_tensor(dec_vec_ptr, cute.make_layout((n_elems,), stride=(1,)))
        self.kernel(hdr_bytes, dec_vec_f32).launch(
            grid=(self.kv_heads, 1, 1), block=(self.threads, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(self, hdr_bytes: cute.Tensor, dec_vec_f32: cute.Tensor):
        head = Int32(cute.arch.block_idx()[0])
        tidx = Int32(cute.arch.thread_idx()[0])
        hdr_base = get_ptr_as_int64(hdr_bytes, Int64(0))
        head_base = head * Int32(self.head_dim)
        head_payload = self.plane.head_payload_bytes
        scale_read = cvt_f16_bits_to_f32(
            ld_global_nc_u16(
                hdr_base + Int64(self.plane.scales_offset) + head.to(Int64) * Int64(2)
            )
        )
        words_per_head = self.head_dim // 8
        for it in cutlass.range_constexpr((words_per_head + 127) // 128):
            wi = Int32(it * 128) + tidx
            if wi < Int32(words_per_head):
                w = ld_global_nc_u32(
                    hdr_base + head.to(Int64) * Int64(head_payload) + wi.to(Int64) * Int64(4)
                )
                f0, f1, f2, f3, f4, f5, f6, f7 = sealkv_i4x8_to_f32x8(w, scale_read)
                dbase = head_base + wi * Int32(8)
                dec_vec_f32[dbase + Int32(0)] = f0
                dec_vec_f32[dbase + Int32(1)] = f1
                dec_vec_f32[dbase + Int32(2)] = f2
                dec_vec_f32[dbase + Int32(3)] = f3
                dec_vec_f32[dbase + Int32(4)] = f4
                dec_vec_f32[dbase + Int32(5)] = f5
                dec_vec_f32[dbase + Int32(6)] = f6
                dec_vec_f32[dbase + Int32(7)] = f7


class _DeviceBmsHeaderOffsetKernel:
    """CuTe DSL device harness checking slot_to_bms_header_ptr across all 40 page layouts."""

    @cute.jit
    def __call__(
        self,
        slots_ptr: cute.Pointer,
        page_rows_ptr: cute.Pointer,
        strides_ptr: cute.Pointer,
        hdr_offs_ptr: cute.Pointer,
        hdr_bytes_ptr: cute.Pointer,
        out_ptrs_ptr: cute.Pointer,
        n_cases: Int32,
        stream: cuda.CUstream,
    ):
        slots_i64 = cute.make_tensor(slots_ptr, cute.make_layout((n_cases,), stride=(1,)))
        page_rows_i64 = cute.make_tensor(page_rows_ptr, cute.make_layout((n_cases,), stride=(1,)))
        strides_i64 = cute.make_tensor(strides_ptr, cute.make_layout((n_cases,), stride=(1,)))
        hdr_offs_i64 = cute.make_tensor(hdr_offs_ptr, cute.make_layout((n_cases,), stride=(1,)))
        hdr_bytes_i64 = cute.make_tensor(hdr_bytes_ptr, cute.make_layout((n_cases,), stride=(1,)))
        out_ptrs_i64 = cute.make_tensor(out_ptrs_ptr, cute.make_layout((n_cases,), stride=(1,)))
        self.kernel(
            slots_i64, page_rows_i64, strides_i64, hdr_offs_i64, hdr_bytes_i64, out_ptrs_i64, n_cases
        ).launch(grid=((n_cases + Int32(127)) // Int32(128), 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        slots_i64: cute.Tensor,
        page_rows_i64: cute.Tensor,
        strides_i64: cute.Tensor,
        hdr_offs_i64: cute.Tensor,
        hdr_bytes_i64: cute.Tensor,
        out_ptrs_i64: cute.Tensor,
        n_cases: Int32,
    ):
        idx = Int32(cute.arch.block_idx()[0]) * Int32(128) + Int32(cute.arch.thread_idx()[0])
        if idx < n_cases:
            out_ptrs_i64[idx] = slot_to_bms_header_ptr(
                Int64(0),
                slots_i64[idx],
                page_rows_i64[idx],
                strides_i64[idx],
                hdr_offs_i64[idx],
                hdr_bytes_i64[idx],
            )


def _hex_f32_to_tensor(hex_list: list[str], device: torch.device) -> torch.Tensor:
    u32 = torch.tensor([int(h, 16) for h in hex_list], dtype=torch.uint32, device=device)
    return u32.view(torch.float32)


def test_shared_411_vectors_on_device() -> None:
    """Committed device test loading #411 shared vectors (17 planes, 40 pages, 13 means, 6 headers)."""
    assert _VECTORS_411_PATH.is_file(), f"missing fixture {_VECTORS_411_PATH}"
    raw_json = _VECTORS_411_PATH.read_bytes()
    assert hashlib.sha256(raw_json).hexdigest() == _VECTORS_411_SHA256
    vec = json.loads(raw_json.decode("utf-8"))
    assert vec["page_version"] == KV_BMS_PAGE_VERSION
    assert vec["page_rows"] == KV_BMS_SEAL_ROWS
    assert len(vec["planes"]) == 17
    assert len(vec["pages"]) == 40
    assert len(vec["block_means"]) == 13
    assert len(vec["headers"]) == 6

    device = require_b12x()

    # 1. All 17 plane layouts.
    for entry in vec["planes"]:
        pl = sealkv_i4_plane_layout(entry["kv_heads"], entry["head_dim"])
        assert [pl.payload_offset, pl.payload_bytes] == entry["codes"]
        assert [pl.scales_offset, pl.scales_bytes] == entry["scales"]
        assert pl.header_bytes == entry["bytes"]

    # 2. All 40 page layouts (host + Int64 device slot_to_bms_header_ptr at page 0 and > 2^32 B).
    dev_slots: list[int] = []
    dev_page_rows: list[int] = []
    dev_strides: list[int] = []
    dev_hdr_offs: list[int] = []
    dev_hdr_bytes: list[int] = []
    expected_dev_ptrs: list[int] = []

    for entry in vec["pages"]:
        kind = entry["kind"]
        kv_heads = int(entry["kv_heads"])
        k_dim = int(entry["k_dim"])
        v_dim = int(entry["v_dim"])
        if kind == "gqa_rows":
            rec = integer_record_layout(kv_heads, k_dim, v_dim, entry["layout"])
            page = gqa_bms_page_layout(rec, page_rows=64)
            hdr = sealkv_i4_gqa_header_layout(rec)
            actual_planes = []
            if hdr.k_plane is not None:
                actual_planes.append(
                    ("K", hdr.k_header_offset, kv_heads, k_dim, hdr.k_plane.header_bytes)
                )
            if hdr.v_plane is not None:
                actual_planes.append(
                    ("V", hdr.v_header_offset, kv_heads, v_dim, hdr.v_plane.header_bytes)
                )
        elif kind == "gqa_plane":
            rec = gqa_record_layout(kv_heads, k_dim, 0, "i4m")
            page = gqa_bms_page_layout(rec, page_rows=64)
            hdr = sealkv_i4_gqa_header_layout(rec)
            assert hdr.k_plane is not None
            actual_planes = [("plane", 0, kv_heads, k_dim, hdr.k_plane.header_bytes)]
        elif kind == "mla":
            rec = mla_record_layout("i4m", entry["rope"], latent_dim=k_dim, rope_dim=(64 if entry["rope"] else 0))
            page = mla_bms_page_layout(rec, page_rows=64)
            mla_hdr = sealkv_i4_mla_header_layout(rec)
            assert mla_hdr is not None
            actual_planes = [("latent", 0, 1, k_dim, mla_hdr.header_bytes)]
        else:
            raise AssertionError(f"unexpected page kind {kind!r}")

        assert page.record_bytes == entry["record_bytes"], entry["name"]
        assert page.header_bytes == entry["header_bytes"], entry["name"]
        assert page.page_stride_bytes == entry["stride"], entry["name"]
        assert page.bytes_per_token == entry["bytes_per_token"], entry["name"]
        assert [bms_header_byte_offset(0, b, page) for b in range(4)] == entry["header_offsets"]
        assert len(actual_planes) == len(entry["planes"])
        for got_p, exp_p in zip(actual_planes, entry["planes"]):
            assert got_p[1] == exp_p["offset"]
            assert got_p[2] == exp_p["kv_heads"]
            assert got_p[3] == exp_p["head_dim"]
            assert got_p[4] == exp_p["bytes"]

        big_pid = (1 << 32) // page.page_stride_bytes + 7
        for pid in (0, big_pid):
            for b in range(4):
                dev_slots.append(pid * 64 + b * 16 + (b * 3 + 1))
                dev_page_rows.append(64)
                dev_strides.append(page.page_stride_bytes)
                dev_hdr_offs.append(page.headers_offset)
                dev_hdr_bytes.append(page.header_bytes)
                expected_dev_ptrs.append(pid * page.page_stride_bytes + entry["header_offsets"][b])

    n_off = len(dev_slots)
    t_slots = torch.tensor(dev_slots, dtype=torch.int64, device=device)
    t_prows = torch.tensor(dev_page_rows, dtype=torch.int64, device=device)
    t_strides = torch.tensor(dev_strides, dtype=torch.int64, device=device)
    t_hoffs = torch.tensor(dev_hdr_offs, dtype=torch.int64, device=device)
    t_hbytes = torch.tensor(dev_hdr_bytes, dtype=torch.int64, device=device)
    t_out = torch.empty((n_off,), dtype=torch.int64, device=device)
    off_kernel = _DeviceBmsHeaderOffsetKernel()

    def _u1d(t: torch.Tensor, dt, align: int):
        return make_ptr(dt, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)

    off_args = (
        _u1d(t_slots, Int64, 8),
        _u1d(t_prows, Int64, 8),
        _u1d(t_strides, Int64, 8),
        _u1d(t_hoffs, Int64, 8),
        _u1d(t_hbytes, Int64, 8),
        _u1d(t_out, Int64, 8),
        Int32(n_off),
        current_cuda_stream(),
    )
    run_compiled(b12x_compile(off_kernel, *off_args), off_args)
    torch.cuda.synchronize()
    assert t_out.tolist() == expected_dev_ptrs

    # 3. All 13 block means on device (bms_mean16_pairwise_f32 + production GQA sealer).
    mean_rows_bf16 = torch.stack(
        [_hex_f32_to_tensor(m["rows_f32_bits"], device).to(torch.bfloat16) for m in vec["block_means"]],
        dim=0,
    ).contiguous()  # [13, 16]
    expected_mean_bits = [int(m["mean_f32_bits"], 16) for m in vec["block_means"]]
    out_means = torch.empty((13,), dtype=torch.float32, device=device)
    mean_kernel = _DeviceBmsMean16Kernel()
    mean_args = (
        _u1d(mean_rows_bf16.reshape(-1), BFloat16, 16),
        _u1d(out_means, Float32, 16),
        Int32(13),
        current_cuda_stream(),
    )
    run_compiled(b12x_compile(mean_kernel, *mean_args), mean_args)
    torch.cuda.synchronize()
    got_mean_bits = out_means.view(torch.uint32).tolist()
    assert got_mean_bits == expected_mean_bits, [
        (vec["block_means"][i]["name"], hex(got_mean_bits[i]), hex(expected_mean_bits[i]))
        for i in range(13)
        if got_mean_bits[i] != expected_mean_bits[i]
    ]

    # Also push all 13 block_means rows through the production GQA sealer (1 head x 64 dims).
    seal_lay = gqa_record_layout(1, 64, 0, "i4m")
    seal_page_lay = gqa_bms_page_layout(seal_lay, page_rows=64)
    raw_seal, view_seal = allocate_bms_kv_cache(1, seal_page_lay, device=device, fill=0xAA)
    k_page = torch.zeros((64, 1, 64), dtype=torch.bfloat16, device=device)
    k_page[:16, 0, :13] = mean_rows_bf16.transpose(0, 1)
    seal_gqa_bms_pages_from_kv(
        k_page,
        None,
        view_seal,
        torch.tensor([0], dtype=torch.int32, device=device),
        torch.tensor([0], dtype=torch.int32, device=device),
        seal_lay,
    )
    torch.cuda.synchronize()
    exp_seal_page = seal_gqa_bms_page_torch(k_page, None, seal_lay)
    assert torch.equal(raw_seal[0], exp_seal_page)

    # 4. All 6 header planes (bytes + decoded FP32 bits) on device.
    for h_entry in vec["headers"]:
        kv_heads = int(h_entry["kv_heads"])
        head_dim = int(h_entry["head_dim"])
        means_f32 = _hex_f32_to_tensor(h_entry["means_f32_bits"], device).reshape(kv_heads, head_dim).contiguous()
        exp_bytes = torch.tensor(list(bytes.fromhex(h_entry["bytes_hex"])), dtype=torch.uint8, device=device)
        exp_dec_bits = [int(x, 16) for x in h_entry["decoded_f32_bits"]]

        # Torch oracle sanity
        plane = sealkv_i4_plane_layout(kv_heads, head_dim)
        torch_hdr = pack_sealkv_i4_plane_torch(means_f32, plane)
        assert torch.equal(torch_hdr, exp_bytes), f"Torch oracle bytes mismatch on {h_entry['name']}"

        # CuTe DSL device encode + separate-launch PTX vector decode (sealkv_i4x8_to_f32x8) + scalar decode
        dev_hdr = torch.full((plane.header_bytes,), 0xCD, dtype=torch.uint8, device=device)
        dev_dec_vec = torch.empty((kv_heads * head_dim,), dtype=torch.float32, device=device)
        dev_dec_scalar = torch.empty((kv_heads * head_dim,), dtype=torch.float32, device=device)
        enc_k = _DeviceSealkvI4EncodeKernel(kv_heads, head_dim)
        enc_args = (
            _u1d(means_f32.reshape(-1), Float32, 16),
            _u1d(dev_hdr, Uint8, 16),
            _u1d(dev_dec_scalar, Float32, 16),
            current_cuda_stream(),
        )
        run_compiled(b12x_compile(enc_k, *enc_args), enc_args)
        dec_k = _DeviceSealkvI4DecodeKernel(kv_heads, head_dim)
        dec_args = (
            _u1d(dev_hdr, Uint8, 16),
            _u1d(dev_dec_vec, Float32, 16),
            current_cuda_stream(),
        )
        run_compiled(b12x_compile(dec_k, *dec_args), dec_args)
        torch.cuda.synchronize()

        assert torch.equal(dev_hdr, exp_bytes), f"device header bytes mismatch on {h_entry['name']}"
        assert dev_dec_vec.view(torch.uint32).tolist() == exp_dec_bits, (
            f"device sealkv_i4x8_to_f32x8 decoded bits mismatch on {h_entry['name']}"
        )
        assert dev_dec_scalar.view(torch.uint32).tolist() == exp_dec_bits, (
            f"device dequantize_sealkv_i4_scalar decoded bits mismatch on {h_entry['name']}"
        )


# ---------------------------------------------------------------------------
# Review #1145 I3: Single Realization for BMS Decode/Verify (Fail-Closed)
# ---------------------------------------------------------------------------


def test_i3_single_realization_bms_decode_verify_fail_closed() -> None:
    """RFC C1 / Review I3: non-raw BMS decode/verify traits fail closed; widths 1..64 share one kernel."""
    lay = integer_record_layout(8, 128, 128, "i4m")
    lay_i8 = integer_record_layout(8, 128, 128, "i8:i4m")

    def _custom_traits(
        *, cta_tile_q: int, cta_tile_kv: int, num_warps_q: int, num_warps_kv: int, num_mma_q: int = 1
    ) -> PagedForwardTraits:
        return PagedForwardTraits(
            cta_tile_q=cta_tile_q,
            cta_tile_kv=cta_tile_kv,
            num_mma_q=num_mma_q,
            num_mma_kv=max(1, cta_tile_kv // (16 * num_warps_kv)),
            num_mma_d_qk=8,
            num_mma_d_vo=8,
            num_warps_q=num_warps_q,
            num_warps_kv=num_warps_kv,
            num_threads=32 * num_warps_q * num_warps_kv,
            head_dim_qk=128,
            head_dim_vo=128,
            upcast_stride_q=16,
            upcast_stride_k=16,
            upcast_stride_v=16,
            upcast_stride_o=16,
            q_dtype=torch.bfloat16,
            kv_dtype=torch.bfloat16,
            o_dtype=torch.bfloat16,
            q_smem_bytes=cta_tile_q * 256,
            shared_storage_bytes=65536,
            max_smem_per_sm=102400,
            num_ctas_per_sm=1,
            max_smem_per_threadblock=101376,
        )

    # 1. Invalid / non-raw decode/verify BMS configurations MUST fail closed.
    bad_configs = [
        # Mismatched cta_tile_kv on decode tile
        dict(
            traits=_custom_traits(cta_tile_q=16, cta_tile_kv=32, num_warps_q=1, num_warps_kv=4),
            window_left=-1,
            msa_union_tile=False,
        ),
        # Mismatched warp split on decode tile
        dict(
            traits=_custom_traits(cta_tile_q=16, cta_tile_kv=64, num_warps_q=1, num_warps_kv=2),
            window_left=-1,
            msa_union_tile=False,
        ),
        dict(
            traits=_custom_traits(cta_tile_q=16, cta_tile_kv=64, num_warps_q=2, num_warps_kv=2),
            window_left=-1,
            msa_union_tile=False,
        ),
        # msa_union_tile=True on cta_tile_q=16 decode tile
        dict(
            traits=_custom_traits(cta_tile_q=16, cta_tile_kv=64, num_warps_q=1, num_warps_kv=4),
            window_left=-1,
            msa_union_tile=True,
        ),
        # Sliding-window attention (SWA) forbidden for BMS on both decode and extend tiles
        dict(
            traits=_make_d128_extend_traits(raw_decode=True),
            window_left=128,
            msa_union_tile=False,
        ),
        dict(
            traits=_make_d128_extend_traits(raw_decode=False),
            window_left=128,
            msa_union_tile=False,
        ),
    ]
    for cfg in bad_configs:
        for test_lay in (lay, lay_i8):
            with pytest.raises(ValueError):
                PagedForwardKernel(
                    cutlass.BFloat16,
                    cutlass.BFloat16,
                    cutlass.BFloat16,
                    cutlass.BFloat16,
                    traits=cfg["traits"],
                    window_left=cfg["window_left"],
                    msa_union_tile=cfg["msa_union_tile"],
                    page_size=64,
                    int_plane_layouts=(test_lay, test_lay),
                )

    # 2. Valid decode/verify traits always take the single raw decode fold realization;
    # explicit multi-Q-warp prefill/extend (dense + MSA union-tile) construct cleanly.
    for test_lay in (lay, lay_i8):
        for msa in (False, True):
            k_dec = PagedForwardKernel(
                cutlass.BFloat16,
                cutlass.BFloat16,
                cutlass.BFloat16,
                cutlass.BFloat16,
                traits=_make_d128_extend_traits(raw_decode=True),
                msa_block_sparse=msa,
                page_size=64,
                int_plane_layouts=(test_lay, test_lay),
            )
            assert k_dec.use_int_raw_decode is True

        k_pre = PagedForwardKernel(
            cutlass.BFloat16,
            cutlass.BFloat16,
            cutlass.BFloat16,
            cutlass.BFloat16,
            traits=_make_d128_extend_traits(raw_decode=False),
            page_size=64,
            int_plane_layouts=(test_lay, test_lay),
        )
        assert k_pre.use_int_raw_decode is False

        k_msa_ext = PagedForwardKernel(
            cutlass.BFloat16,
            cutlass.BFloat16,
            cutlass.BFloat16,
            cutlass.BFloat16,
            traits=_custom_traits(
                cta_tile_q=128, cta_tile_kv=32, num_warps_q=4, num_warps_kv=1, num_mma_q=2
            ),
            msa_block_sparse=True,
            msa_union_tile=True,
            page_size=64,
            int_plane_layouts=(test_lay, test_lay),
        )
        assert k_msa_ext.use_int_raw_decode is False

    # 3. On device, prove widths 1..64 (including non-power-of-two 3, 17, 63) reuse the exact
    # same single compiled raw-decode-fold kernel under frozen resolution and match bitwise.
    device = require_b12x()
    q_heads, kv_heads, head_dim = 32, 8, 128
    pl = gqa_bms_page_layout(lay, page_rows=64)
    cache_len = 220  # 3 sealed pages + 28 open rows
    k_all, v_all = _make_bms_test_kv(cache_len, kv_heads, head_dim, head_dim, device=device, seed=1145)
    raw_pool, _ = allocate_bms_kv_cache(4, pl, device=device, fill=0xFF)
    for p in range(3):
        raw_pool[p].copy_(
            seal_gqa_bms_page_torch(k_all[p * 64 : (p + 1) * 64], v_all[p * 64 : (p + 1) * 64], lay)
        )
    raw_pool[3].zero_()
    raw_pool[3, : 28 * lay.record_bytes].copy_(
        pack_gqa_record_torch(k_all[192:cache_len], v_all[192:cache_len], lay).reshape(-1)
    )
    page_table = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=device)
    gen = torch.Generator(device=device).manual_seed(11450)
    q64 = torch.randn((64, q_heads, head_dim), generator=gen, device=device, dtype=torch.bfloat16)

    dec_runner, dec_compiled = _get_extend_runner(
        q_heads=q_heads,
        kv_heads=kv_heads,
        k_layout=lay,
        v_layout=lay,
        k_page_stride=pl.page_stride_bytes,
        v_page_stride=pl.page_stride_bytes,
        raw_decode=True,
        msa_block_sparse=False,
        device=device,
    )
    assert dec_runner.fwd.use_int_raw_decode is True

    with kernel_resolution_guard("i3_single_realization_decode_verify"):
        single_outs = []
        for i in range(64):
            out1 = torch.empty((1, q_heads, head_dim), dtype=torch.bfloat16, device=device)
            lse1 = torch.empty((1, q_heads), dtype=torch.float32, device=device)
            _launch_extend(
                dec_compiled,
                dec_runner,
                q=q64[i : i + 1],
                k_pool_raw=raw_pool,
                v_pool_raw=raw_pool,
                page_table=page_table,
                cache_seqlens=torch.tensor([cache_len - 64 + i + 1], dtype=torch.int32, device=device),
                cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32, device=device),
                out=out1,
                lse=lse1,
            )
            single_outs.append(out1)
        torch.cuda.synchronize()
        dec_ref = torch.cat(single_outs, dim=0)

        for width in (1, 2, 3, 7, 16, 17, 32, 63, 64):
            qv = q64[64 - width :].contiguous()
            outv = torch.empty((width, q_heads, head_dim), dtype=torch.bfloat16, device=device)
            lsev = torch.empty((width, q_heads), dtype=torch.float32, device=device)
            _launch_extend(
                dec_compiled,
                dec_runner,
                q=qv,
                k_pool_raw=raw_pool,
                v_pool_raw=raw_pool,
                page_table=page_table,
                cache_seqlens=torch.tensor([cache_len], dtype=torch.int32, device=device),
                cu_seqlens_q=torch.tensor([0, width], dtype=torch.int32, device=device),
                out=outv,
                lse=lsev,
            )
            torch.cuda.synchronize()
            assert torch.equal(
                outv.view(torch.uint16), dec_ref[64 - width :].view(torch.uint16)
            ), f"I3 single-realization spec == decode mismatch at width={width}"


# ---------------------------------------------------------------------------
# Review #1168 B1 / I1 / I2: Sealed-Page Bitwise Parity & 128K V-Mean Precision
# ---------------------------------------------------------------------------


_SELECTED_BF16_RUNNER_CACHE: dict[tuple, tuple[object, object | None]] = {}


def _get_selected_bf16_compiled(
    *,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    selection_width: int,
    selection_groups: int,
    direct_output: bool,
    kv_warps: int,
    device: torch.device,
):
    key = (
        device.index,
        q_heads,
        kv_heads,
        head_dim,
        selection_width,
        selection_groups,
        direct_output,
        kv_warps,
    )
    if key in _SELECTED_BF16_RUNNER_CACHE:
        return _SELECTED_BF16_RUNNER_CACHE[key]
    strides = (64 * kv_heads * head_dim, kv_heads * head_dim, head_dim)
    kern = PagedForwardKernel.selected_positions(
        q_heads=q_heads,
        kv_heads=kv_heads,
        kv_is_fp8=False,
        direct_output=direct_output,
        kv_warps=kv_warps,
        page_size=64,
        key_strides=strides,
        value_strides=strides,
        selection_width=selection_width,
        head_dim=head_dim,
        selection_groups=selection_groups,
        int_layout=None,
        int_value_layout=None,
    )

    def _fp(dtype):
        return make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=max(1, dtype.width // 8))

    compiled = b12x_compile(
        kern,
        _fp(BFloat16),
        _fp(BFloat16),
        _fp(BFloat16),
        _fp(Float32),
        _fp(Float32),
        _fp(Int32),
        _fp(Int32),
        _fp(Int32),
        _fp(Int64),
        _fp(Float32),
        _fp(Float32),
        _fp(BFloat16),
        Int64(1),
        Int64(1),
        Int64(1),
        Float32(1.0),
        Int32(1),
        Int32(1),
        current_cuda_stream(),
    )
    merge_compiled = None
    if not direct_output:
        merge_k = _SparseGqaMergeKernel(q_heads=q_heads, head_dim=head_dim)
        merge_compiled = b12x_compile(
            merge_k,
            _fp(Float32),
            _fp(Float32),
            _fp(BFloat16),
            Int32(1),
            Int32(1),
            current_cuda_stream(),
        )
    _SELECTED_BF16_RUNNER_CACHE[key] = (compiled, merge_compiled)
    return compiled, merge_compiled


@pytest.mark.parametrize("fmt", GQA_BMS_FORMATS)
@pytest.mark.parametrize(
    ("q_heads", "kv_heads", "head_dim", "planar", "sel_groups", "kv_warps", "direct_output"),
    [
        (24, 2, 256, False, 1, 2, True),
        (24, 2, 256, False, 1, 2, False),
        (32, 4, 192, True, 4, 2, True),
        (32, 4, 192, True, 4, 4, True),
    ],
)
def test_i2_selected_forward_sealed_bitwise_parity_vs_torch_unpack(
    fmt: str,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    planar: bool,
    sel_groups: int,
    kv_warps: int,
    direct_output: bool,
) -> None:
    """Review #1168 B1/I2: sealed-page _selected_forward is exact bitwise torch.equal to unpack_gqa_bms_page_torch."""
    device = require_b12x()
    num_pages = 20
    cache_len = num_pages * 64  # 1,280 all-sealed tokens (enough for stride17 > 32 uniq blocks/tile!)
    rows = 2
    sel_w = 256

    k, v = _make_bms_test_kv(cache_len, kv_heads, head_dim, head_dim, device=device, seed=1168)
    # Inject small FP16-subnormal-regime means on page 2 to stress exact single-rounding FMA!
    k[128:192] = (k[128:192].float() * 1e-4).to(torch.bfloat16)
    v[128:192] = (v[128:192].float() * 1e-4).to(torch.bfloat16)

    gen = torch.Generator(device=device).manual_seed(11680)
    q = torch.randn((rows, q_heads, head_dim), generator=gen, device=device, dtype=torch.bfloat16)

    kf, _, vf = fmt.partition(":")
    vf = vf or kf
    starts = torch.arange(num_pages, dtype=torch.int32, device=device) * 64
    pages = torch.arange(num_pages, dtype=torch.int32, device=device)
    sl = torch.arange(cache_len, dtype=torch.int32, device=device)
    if planar:
        k_lay = gqa_record_layout(kv_heads, head_dim, 0, kf)
        v_lay = gqa_record_layout(kv_heads, head_dim, 0, vf)
        kp = gqa_bms_page_layout(k_lay, page_rows=64)
        vp = gqa_bms_page_layout(v_lay, page_rows=64)
        raw_k, view_k = allocate_bms_kv_cache(num_pages, kp, device=device, fill=0xFF)
        raw_v, view_v = allocate_bms_kv_cache(num_pages, vp, device=device, fill=0xFF)
        pack_gqa_int_kv(k, None, view_k, sl, k_lay)
        pack_gqa_int_kv(v, None, view_v, sl, v_lay)
        if kf == "i4m":
            seal_gqa_bms_pages_from_kv(k, None, view_k, starts, pages, k_lay)
        if vf == "i4m":
            seal_gqa_bms_pages_from_kv(v, None, view_v, starts, pages, v_lay)
        k_stride, v_stride = kp.page_stride_bytes, vp.page_stride_bytes
        v_arg = v_lay
        k_deq = torch.stack([unpack_gqa_bms_page_torch(raw_k[p], k_lay)[0] for p in range(num_pages)], dim=0)
        v_deq = torch.stack([unpack_gqa_bms_page_torch(raw_v[p], v_lay)[0] for p in range(num_pages)], dim=0)
    else:
        lay = integer_record_layout(kv_heads, head_dim, head_dim, fmt)
        pl = gqa_bms_page_layout(lay, page_rows=64)
        raw_k, view_k = allocate_bms_kv_cache(num_pages, pl, device=device, fill=0xFF)
        pack_gqa_int_kv(k, v, view_k, sl, lay)
        seal_gqa_bms_pages_from_kv(k, v, view_k, starts, pages, lay)
        raw_v = raw_k
        k_lay = lay
        v_arg = None
        k_stride = v_stride = pl.page_stride_bytes
        pairs = [unpack_gqa_bms_page_torch(raw_k[p], lay) for p in range(num_pages)]
        k_deq = torch.stack([p[0] for p in pairs], dim=0)
        v_deq = torch.stack([p[1] for p in pairs], dim=0)
    k_deq = k_deq.contiguous()  # [num_pages, 64, kv_heads, head_dim] BF16
    v_deq = v_deq.contiguous()
    torch.cuda.synchronize()

    bms_compiled, bms_merge = _get_selected_compiled(
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        selection_width=sel_w,
        selection_groups=sel_groups,
        direct_output=direct_output,
        kv_warps=kv_warps,
        k_layout=k_lay,
        v_layout=v_arg,
        k_page_stride=k_stride,
        v_page_stride=v_stride,
        device=device,
    )
    bf16_compiled, bf16_merge = _get_selected_bf16_compiled(
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        selection_width=sel_w,
        selection_groups=sel_groups,
        direct_output=direct_output,
        kv_warps=kv_warps,
        device=device,
    )

    block_table = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)
    request_ids = torch.zeros((rows,), dtype=torch.int32, device=device)
    query_positions = torch.tensor([cache_len - 2, cache_len - 1], dtype=torch.int64, device=device)
    dummy_s = torch.ones((1,), dtype=torch.float32, device=device)
    splits = 1 if direct_output else 2

    def _p(t: torch.Tensor, dtype):
        return make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=max(1, dtype.width // 8))

    # Check contig, stride3, AND stride17 (forces >32 unique headers/tile on kv_warps=4 fallback path!)
    for pat_name, stride in (("contig", 1), ("stride3", 3), ("stride17", 17)):
        sel_pos = torch.empty((rows, sel_groups, sel_w), dtype=torch.int32, device=device)
        for r in range(rows):
            for sg in range(sel_groups):
                vals = (torch.arange(sel_w, dtype=torch.int32, device=device) * stride + r * 7 + sg * 5) % cache_len
                sel_pos[r, sg] = vals
                if pat_name != "stride17":
                    sel_pos[r, sg, -9:] = -1

        out_bms = torch.empty((rows, q_heads, head_dim), dtype=torch.bfloat16, device=device)
        out_bf16 = torch.empty((rows, q_heads, head_dim), dtype=torch.bfloat16, device=device)
        po_bms = torch.empty((rows, splits, q_heads, head_dim), dtype=torch.float32, device=device)
        plse_bms = torch.empty((rows, splits, q_heads), dtype=torch.float32, device=device)
        po_bf16 = torch.empty((rows, splits, q_heads, head_dim), dtype=torch.float32, device=device)
        plse_bf16 = torch.empty((rows, splits, q_heads), dtype=torch.float32, device=device)

        _launch_selected(
            bms_compiled,
            bms_merge,
            q=q,
            k_pool_raw=raw_k,
            v_pool_raw=raw_v,
            block_table=block_table,
            request_ids=request_ids,
            selected_positions=sel_pos,
            query_positions=query_positions,
            out=out_bms,
            splits=splits,
            partial_out=po_bms,
            partial_lse=plse_bms,
            dummy_scale=dummy_s,
        )
        run_compiled(
            bf16_compiled,
            (
                _p(q, BFloat16),
                _p(k_deq, BFloat16),
                _p(v_deq, BFloat16),
                _p(dummy_s, Float32),
                _p(dummy_s, Float32),
                _p(block_table, Int32),
                _p(request_ids, Int32),
                _p(sel_pos, Int32),
                _p(query_positions, Int64),
                _p(po_bf16, Float32),
                _p(plse_bf16, Float32),
                _p(out_bf16, BFloat16),
                Int64(num_pages),
                Int64(1),
                Int64(num_pages),
                Float32(1.0 / math.sqrt(head_dim)),
                Int32(rows),
                Int32(splits),
                current_cuda_stream(),
            ),
        )
        if bf16_merge is not None:
            run_compiled(
                bf16_merge,
                (
                    _p(po_bf16, Float32),
                    _p(plse_bf16, Float32),
                    _p(out_bf16, BFloat16),
                    Int32(rows),
                    Int32(splits),
                    current_cuda_stream(),
                ),
            )
        torch.cuda.synchronize()
        assert torch.equal(out_bms.view(torch.uint16), out_bf16.view(torch.uint16)), (
            f"Sealed-page _selected_forward bitwise mismatch vs unpack_gqa_bms_page_torch "
            f"(fmt={fmt}, D={head_dim}, planar={planar}, kv_warps={kv_warps}, direct={direct_output}, pat={pat_name})"
        )
        if not direct_output:
            assert torch.equal(po_bms.view(torch.uint32), po_bf16.view(torch.uint32))
            assert torch.equal(plse_bms.view(torch.uint32), plse_bf16.view(torch.uint32))


@pytest.mark.parametrize("fmt", GQA_BMS_FORMATS)
def test_i2_extend_decode_128k_long_context_v_mean_precision(fmt: str) -> None:
    """Review #1168 I1/I2: 128K (131,072 tok = 2,048 sealed pages) V-mean precision without d - d_prev cancellation.

    Head 0 drives per-warp running softmax denominator d to 16,384 (ulp(d) = 2^-9) on pages 0..1023
    with V = 0, then feeds 1,024 sealed pages with per-block p_sum ~ 4.7e-4 < 0.25 * ulp(d) and strong
    sealed mu_V: naive d - d_prev loses 100% of p_sum (O == 0, cos == 0), while exact per-tile FP32
    rowsum + FP32 w_mu preserves cos >= 0.999999.
    Head 1 exercises diffuse early pages + monotonic 16-tile logit ramps (stressing repeated scale_term
    rescaling of w_mu) + peaked late tokens on page 2047.
    """
    device = require_b12x()
    seq_len = 131_072
    num_pages = seq_len // 64  # 2,048 sealed pages
    q_heads, kv_heads, head_dim = 8, 2, 128
    half_seq = seq_len // 2

    lay = integer_record_layout(kv_heads, head_dim, head_dim, fmt)
    pl = gqa_bms_page_layout(lay, page_rows=64)
    raw_pool, view_pool = allocate_bms_kv_cache(num_pages, pl, device=device, fill=0xFF)

    gen = torch.Generator(device=device).manual_seed(131072)
    q = torch.randn((1, q_heads, head_dim), generator=gen, device=device, dtype=torch.bfloat16)
    # KV head 0 (Q heads 0..3): unit query so q.k is exact and controllable.
    q[:, :4, :] = 1.0

    k = torch.empty((seq_len, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    v = torch.empty((seq_len, kv_heads, head_dim), dtype=torch.bfloat16, device=device)

    # --- KV head 0: catastrophic cancellation torture test ---
    # Pages 0..1023: K=0 -> q.k=0 -> exp2(0)=1 -> per-warp d = 1024 * 16 = 16384.0 (ulp = 2^-9), V=0.
    k[:half_seq, 0, :].zero_()
    v[:half_seq, 0, :].zero_()
    # Pages 1024..2047: K = -0.921875 (-118/128) -> q.k = -118 -> p ~ 2^-15.05 -> p_sum ~ 4.72e-4 < 0.25*ulp(16384).
    k[half_seq:, 0, :].fill_(-0.921875)
    # Pure sealed mu_V on exact sealkv_i4 grid (q_mu in [-7..+7] * 40.0 -> zero residual, 100% V-mean fold!).
    dim_codes = ((torch.arange(head_dim, device=device) % 15) - 7).to(torch.float32)  # [-7..+7]
    mu_v0 = (dim_codes * 40.0).to(torch.bfloat16)
    v[half_seq:, 0, :] = mu_v0.unsqueeze(0)

    # --- KV head 1: diffuse early + 16-tile monotonic logit ramp + peaked late page 2047 ---
    # Construct K1 with block-varying mean + small residual and monotonic 16-tile ramp along dim 0.
    q[:, 4:, :] = q[:, 4:, :] * 0.5
    q[:, 4:, 0] = 2.0
    num_blks = seq_len // 16
    blk_k_mu = torch.randn((num_blks, head_dim), generator=gen, device=device, dtype=torch.float32) * 0.4
    # Within every 16-page window (64 blocks = 16 tiles/warp), ramp K[:, 1, 0] to trigger repeated scale_term rescales.
    tile_idx_per_blk = (torch.arange(num_blks, device=device) // 4) % 16
    blk_k_mu[:, 0] = -1.5 + tile_idx_per_blk.float() * 0.25
    k_res1 = torch.randn((seq_len, head_dim), generator=gen, device=device, dtype=torch.float32) * 0.15
    k[:, 1, :] = (blk_k_mu.repeat_interleave(16, dim=0) + k_res1).to(torch.bfloat16)
    # Peaked late tokens on final sealed page 2047 (strong logit boost so final softmax combines early + late).
    k[-64:, 1, :] = (q[0, 4, :].float() * 0.45).unsqueeze(0).to(torch.bfloat16)

    blk_v_mu = torch.randn((num_blks, head_dim), generator=gen, device=device, dtype=torch.float32) * 3.0 + 1.5
    v_res1 = torch.randn((seq_len, head_dim), generator=gen, device=device, dtype=torch.float32) * 0.2
    v[:, 1, :] = (blk_v_mu.repeat_interleave(16, dim=0) + v_res1).to(torch.bfloat16)
    v[-64:, 1, :] = (-2.5 * dim_codes / 7.0).unsqueeze(0).to(torch.bfloat16)

    # Pack and seal all 2,048 pages on GPU.
    sl = torch.arange(seq_len, dtype=torch.int32, device=device)
    pack_gqa_int_kv(k, v, view_pool, sl, lay)
    starts = torch.arange(num_pages, dtype=torch.int32, device=device) * 64
    pages = torch.arange(num_pages, dtype=torch.int32, device=device)
    seal_gqa_bms_pages_from_kv(k, v, view_pool, starts, pages, lay)
    torch.cuda.synchronize()

    # Spot-check GPU unpack == Torch unpack on pages 0, 1024, 2047 before streaming FP32 oracle.
    for sample_p in (0, 1024, num_pages - 1):
        tk, tv = unpack_gqa_bms_page_torch(raw_pool[sample_p], lay)
        gk = torch.empty((64, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
        gv = torch.empty((64, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
        unpack_gqa_int_kv(
            view_pool,
            torch.arange(sample_p * 64, (sample_p + 1) * 64, dtype=torch.int32, device=device),
            gk,
            gv,
            lay,
        )
        torch.cuda.synchronize()
        assert torch.equal(gk.view(torch.uint16), tk.view(torch.uint16))
        assert torch.equal(gv.view(torch.uint16), tv.view(torch.uint16))

    # Streaming exact FP64/FP32 Torch oracle over all 131,072 unpacked BMS tokens.
    scale = 1.0 / math.sqrt(head_dim)
    qf = q[0].to(torch.float64)  # [Hq, D]
    g = q_heads // kv_heads
    m_run = torch.full((q_heads,), float("-inf"), dtype=torch.float64, device=device)
    d_run = torch.zeros((q_heads,), dtype=torch.float64, device=device)
    o_run = torch.zeros((q_heads, head_dim), dtype=torch.float64, device=device)
    chunk_toks = 16_384
    gk_buf = torch.empty((chunk_toks, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    gv_buf = torch.empty((chunk_toks, kv_heads, head_dim), dtype=torch.bfloat16, device=device)
    for start in range(0, seq_len, chunk_toks):
        c_slots = torch.arange(start, start + chunk_toks, dtype=torch.int32, device=device)
        unpack_gqa_int_kv(view_pool, c_slots, gk_buf, gv_buf, lay)
        kf = gk_buf.to(torch.float64).repeat_interleave(g, dim=1)  # [C, Hq, D]
        vf = gv_buf.to(torch.float64).repeat_interleave(g, dim=1)
        scores = torch.einsum("hd,chd->hc", qf, kf) * scale  # [Hq, C]
        c_max = scores.max(dim=-1).values
        m_new = torch.maximum(m_run, c_max)
        alpha = torch.exp(m_run - m_new)
        p_c = torch.exp(scores - m_new.unsqueeze(-1))
        d_run = d_run * alpha + p_c.sum(dim=-1)
        o_run = o_run * alpha.unsqueeze(-1) + torch.einsum("hc,chd->hd", p_c, vf)
        m_run = m_new
    ref = (o_run / d_run.unsqueeze(-1)).unsqueeze(0).to(torch.float32)  # [1, Hq, D]

    # Verify the old d - d_prev bug WOULD fail Head 0 catastrophically!
    d_sim = torch.tensor(16384.0, dtype=torch.float32)
    p_tok_sim = torch.tensor(math.exp(-118.0 * scale), dtype=torch.bfloat16).float()
    p_blk_sim = p_tok_sim * 16.0
    d_next_sim = d_sim + p_blk_sim
    assert float(d_next_sim - d_sim) == 0.0, "128K Head 0 must trigger exact d - d_prev cancellation!"
    assert ref[0, 0].abs().max().item() > 5e-3, "Head 0 reference signal must be cleanly nonzero!"

    # Run production forward_extend_generic raw decode at seq_len = 131,072.
    runner, compiled = _get_extend_runner(
        q_heads=q_heads,
        kv_heads=kv_heads,
        k_layout=lay,
        v_layout=lay,
        k_page_stride=pl.page_stride_bytes,
        v_page_stride=pl.page_stride_bytes,
        raw_decode=True,
        device=device,
    )
    page_table = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)
    out = torch.empty((1, q_heads, head_dim), dtype=torch.bfloat16, device=device)
    lse = torch.empty((1, q_heads), dtype=torch.float32, device=device)
    _launch_extend(
        compiled,
        runner,
        q=q,
        k_pool_raw=raw_pool,
        v_pool_raw=raw_pool,
        page_table=page_table,
        cache_seqlens=torch.tensor([seq_len], dtype=torch.int32, device=device),
        cu_seqlens_q=torch.tensor([0, 1], dtype=torch.int32, device=device),
        out=out,
        lse=lse,
    )
    torch.cuda.synchronize()
    out_f = out.float()
    assert torch.isfinite(out_f).all()

    # Head group 0 (cancellation torture): tight max_abs_err (<= 1.0e-4, ~0.5 BF16 ULP) & cos >= 0.999995.
    # (BF16 output rounding floor on ~8e-3 values is ~0.5 ULP = 3.05e-5 -> cos ~ 0.999998-0.999999.)
    ref_bf16 = ref.to(torch.bfloat16).float()
    cos_h0 = F.cosine_similarity(out_f[:, :4].double().reshape(-1), ref[:, :4].double().reshape(-1), dim=0).item()
    cos_h0_floor = F.cosine_similarity(
        ref_bf16[:, :4].double().reshape(-1), ref[:, :4].double().reshape(-1), dim=0
    ).item()
    max_err_h0 = (out_f[:, :4] - ref[:, :4]).abs().max().item()
    assert cos_h0 >= 0.999995 and cos_h0 >= cos_h0_floor - 3e-6, (
        f"128K Head 0 cancellation test failed ({fmt}): cos={cos_h0:.7f}, bf16_floor={cos_h0_floor:.7f}, max_err={max_err_h0:.6e}"
    )
    assert max_err_h0 <= 1.0e-4, f"128K Head 0 max_abs_err too large ({fmt}): {max_err_h0:.6e}"

    # Head group 1 (diffuse + monotonic ramp + peaked late): matches FP64 oracle to ~0.5 BF16 ULP
    # and matches BF16-rounded FP64 oracle to cos >= 0.999999!
    cos_h1 = F.cosine_similarity(out_f[:, 4:].double().reshape(-1), ref[:, 4:].double().reshape(-1), dim=0).item()
    cos_h1_bf16 = F.cosine_similarity(
        out_f[:, 4:].double().reshape(-1), ref_bf16[:, 4:].double().reshape(-1), dim=0
    ).item()
    max_err_h1 = (out_f[:, 4:] - ref[:, 4:]).abs().max().item()
    assert cos_h1 >= 0.999998, (
        f"128K Head 1 long-context V test failed ({fmt}): cos={cos_h1:.7f}, max_err={max_err_h1:.6e}"
    )
    assert cos_h1_bf16 >= 0.999999, (
        f"128K Head 1 vs BF16-rounded oracle failed ({fmt}): cos_bf16={cos_h1_bf16:.7f}, max_err={max_err_h1:.6e}"
    )
    assert max_err_h1 <= 5e-3, f"128K Head 1 max_abs_err too large ({fmt}): {max_err_h1:.6e}"
