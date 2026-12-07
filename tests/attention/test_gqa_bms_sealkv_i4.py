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
import math
import struct

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import pytest
import torch
import torch.nn.functional as F
from cutlass import BFloat16, Float32, Int32, Int64, Uint8

from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.compiler import run_compiled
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
    bms_mean16_torch,
    bms_page_layout,
    compile_gqa_bms_open_pack,
    compile_gqa_bms_seal,
    compile_gqa_bms_seal_from_kv,
    compile_gqa_int_pack,
    compile_gqa_int_unpack,
    dequantize_sealkv_i4_header_torch,
    gqa_bms_page_layout,
    gqa_record_layout,
    mla_bms_page_layout,
    mla_record_layout,
    pack_gqa_bms_open_kv,
    pack_gqa_int_kv,
    pack_gqa_record_torch,
    pack_sealkv_i4_plane_torch,
    quantize_sealkv_i4_header_torch,
    seal_bms_page_torch,
    seal_gqa_bms_page_torch,
    seal_gqa_bms_pages,
    seal_gqa_bms_pages_from_kv,
    sealkv_i4_gqa_header_layout,
    sealkv_i4_plane_layout,
    unpack_gqa_bms_page_torch,
    unpack_gqa_int_kv,
    unpack_sealkv_i4_plane_torch,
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

    # D256 kv_warps=4 fails closed pre-AOT; kv_warps=2 fits cleanly (+512 B for key_hdr_bases).
    with pytest.raises(ValueError, match=str(_MAX_SELECTED_FORWARD_SMEM_BYTES)):
        _build(24, 2, 256, 2112, 1, 4)
    k256 = _build(24, 2, 256, 2112, 1, 2)
    assert k256.static_smem_bytes() <= _MAX_SELECTED_FORWARD_SMEM_BYTES
    if not planar:
        expected = 62_656 if kv_format == "i4m" else 66_752
        assert k256.static_smem_bytes() == expected

    # D192 fits for both kv_warps=2 and kv_warps=4.
    for w in (2, 4):
        k192 = _build(64, 4, 192, 4104, 4, w)
        assert k192.static_smem_bytes() <= _MAX_SELECTED_FORWARD_SMEM_BYTES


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


def test_g1_page_rows_128_seal_row_offsets() -> None:
    """G1 extension: sealing two 64-row halves of a 128-row page via seal_row_offsets matches oracle."""
    device = require_b12x()
    layout = integer_record_layout(4, 128, 128, "i4m")
    page_layout = gqa_bms_page_layout(layout, page_rows=128)
    k, v = _make_bms_test_kv(128, 4, 128, 128, device=device, seed=1280, include_adversarial=True)
    raw_pool, kv_cache = allocate_bms_kv_cache(1, page_layout, device=device, fill=0xEE)

    seal_gqa_bms_pages_from_kv(
        k,
        v,
        kv_cache,
        torch.tensor([0, 64], dtype=torch.int32, device=device),
        torch.tensor([0, 0], dtype=torch.int32, device=device),
        layout,
        seal_row_offsets=torch.tensor([0, 64], dtype=torch.int32, device=device),
    )
    torch.cuda.synchronize()
    expected = seal_bms_page_torch(k, v, layout, page_rows=128)
    assert torch.equal(raw_pool[0], expected)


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
