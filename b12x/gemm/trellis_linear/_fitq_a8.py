"""Explicit opt-in INT8 IMMA (A8) prefill engine for FITQ 2.0 dense projections.

100% CuTe DSL (zero Triton compute kernels). Never replaces the default exact
A16 route: callers must explicitly request this path.

Zero-weight-quantization-error mapping onto ``mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32``:
- ``fitq_plain8``: native byte ``u`` maps via ``u ^ 0x80`` to exact ``s8`` ``u - 128 in [-128, 127]``.
- ``fitq_t4``: decoded ``q in [0, 57]`` maps via ``((2*q) + 71) ^ 0x80`` to exact ``s8`` ``2*q - 57 in [-57, 57]``.
- Planar 4.5 uses the same signed fragment as T4. Planar 5 and 5.5 store
  ``q - floor(centre)`` as signed bytes. Twice the product minus one row sum
  recovers the exact integer product with ``2*q - 2*centre``. The quantizer
  stores twice the activation scale and the corresponding negative row sum.
- ``fitq_q4k6``: decoded ``q in [0, 240]`` maps via ``(q + 8) ^ 0x80`` to exact ``s8`` ``q - 120 in [-120, 120]``;
  no row bias.

A row's last FP32 bits may depend on the batch row count: a launch with too few tiles to fill the GPU splits the
K sum over several CTAs and adds the parts in another order. Use this route for prefill only, never for decode or
verify, whose bits must not move with the row count.

Activations are dynamically quantized per ``(row, K128 block)`` (after H128 rotation,
where activations are near-Gaussian) into natural k order: a FITQ 2.0 step word is a whole
``m16n8k32`` B register (tile ``ti`` -> ``b0``, ``ti + 1`` -> ``b1``, option C), so the GEMM
streams ``A_q`` directly with ``cp.async`` and ``ldmatrix.x4`` at half the BF16
activation bandwidth and 2x peak Blackwell tensor-core throughput. The rotated BF16 input
is in the A16 producer order (``FITQ2_A16_K_PERM`` per 16-wide chunk); the quantizer's byte
shuffle ``(0,1,8,9, 2,3,10,11, 4,5,12,13, 6,7,14,15)`` is its inverse, so ``A_q`` is natural.
The fused H128 quantizers read natural ``x`` and store natural bytes. Each lane's
accumulators of an n16 tile are physical outputs ``4c .. 4c+3`` (one 16-byte store per row; plain8, whose
re-tile keeps MC's n order, MC's 8-byte pairs).
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    f16x2_to_f32x2,
    ld_global_nc_f32,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_u32,
    st_global_v2_u32,
    st_shared_f32,
    u32_as_f32,
)
from b12x._lib.smem import check_mbarriers_clear_of_data
from b12x.moe._shared.kernels.w4a16.exlr8 import _side_value
from b12x.moe._shared.kernels.w4a8_trellis_decode import _w4a8_had128_quad
from b12x.moe._shared.kernels.w4a16.ws_a8 import (
    A8_MAGIC_BITS,
    a8_rescale,
    f32x4_to_s8x4,
    imma_m16n8k32_s8,
    prmt_b32,
)

from ._fitq_srow import load_srow_pair, load_srow_quad
from ._fitq import (
    FITQ_BITS, FITQ_PLANAR, fitq_tile_bytes,
    dense_unit_bits,
    FITQ_PLAIN8,
    FITQ_Q4K6,
    FITQ_T4,
    fitq_plain8_to_s8x4x2,
)
from ._fitq2 import (
    fitq2_lane_consts,
    fitq2_lane_word_offsets,
    fitq2_lane_xchg_offset,
    fitq2_native_s8,
    fitq2_split_decode,
    fitq2_split_decode_xchg,
)
from ._native import (
    _WS_CONSUMER_THREADS,
    _WS_PRODUCER_THREADS,
    _cp_async4_x2_commit,
    _cp_async4_x4_commit,
    _cp_async_wait_n,
    _fence_mbar_init,
    _ld_global_nc_v2_u32_offset,
    _ld_ring_v4_u32_offset,
    _mbar_arrive,
    _mbar_init,
    _mbar_wait_ticks,
    _st_global_cs_v2_f32_offset,
    _st_global_v2_f32_offset,
    _st_shared_v4_u32_offset,
    _swizzle_m_nb,
    _swizzle_tile,
    ld_global_v2_f32,
    ldmatrix_m8n8x4_b16_offset,
)
from ._prefill_wide import _p64_task_tile

_A8_P128_STAGES = 4
_A8_P128_A_STAGE_BYTES = 128 * 64  # 8192 B (128 rows x 64 int8)
_A8_P128_B_STAGE_BYTES = 64 * 128  # 8192 B (2 k32 x 8 N16 x 512 B)
_A8_P128_STAGE_BYTES = _A8_P128_A_STAGE_BYTES + _A8_P128_B_STAGE_BYTES  # 16384 B
_A8_P128_BAR_OFF = _A8_P128_STAGES * _A8_P128_STAGE_BYTES  # 65536 B
_A8_P128_SMEM_BYTES = _A8_P128_BAR_OFF + 128  # 65664 B <= 101376 B
_A8_P128_PRODUCER_REGS = 72
_A8_P128_CONSUMER_REGS = 216

_A8_P64_STAGES = 4
_A8_P64_A_STAGE_BYTES = 64 * 64  # 4096 B
_A8_P64_B_STAGE_BYTES = 64 * 64  # 4096 B (2 k32 x 4 N16 x 512 B)
_A8_P64_STAGE_BYTES = _A8_P64_A_STAGE_BYTES + _A8_P64_B_STAGE_BYTES  # 8192 B
_A8_P64_BAR_OFF = _A8_P64_STAGES * _A8_P64_STAGE_BYTES  # 32768 B
_A8_P64_SMEM_BYTES = _A8_P64_BAR_OFF + 128  # 32896 B (2 CTAs/SM = 65792 B)
_A8_P64_PRODUCER_REGS = 96
_A8_P64_CONSUMER_REGS = 160
# Each ring is [stages x (A + B)][full + empty mbarriers][pad]; the epilogue writes global memory
# only, so no data range reaches the mbarriers (CuteAFD #589).
check_mbarriers_clear_of_data(
    "FITQ A8 P128", [("full+empty", _A8_P128_BAR_OFF, _A8_P128_BAR_OFF + 16 * _A8_P128_STAGES)],
    [("stage ring", 0, _A8_P128_STAGES * _A8_P128_STAGE_BYTES)], total=_A8_P128_SMEM_BYTES,
)
check_mbarriers_clear_of_data(
    "FITQ A8 P64", [("full+empty", _A8_P64_BAR_OFF, _A8_P64_BAR_OFF + 16 * _A8_P64_STAGES)],
    [("stage ring", 0, _A8_P64_STAGES * _A8_P64_STAGE_BYTES)], total=_A8_P64_SMEM_BYTES,
)


@dsl_user_op
def _bf16x2_to_f32x2(u: Uint32, *, loc=None, ip=None):
    """Exact bit-shift unpack of bf16x2 ``u`` to two Float32 values (2 integer ops)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(u).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 lo, hi; shl.b32 lo, $2, 16; and.b32 hi, $2, 0xffff0000; mov.b32 $0, lo; mov.b32 $1, hi; }",
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _dp4a_s8_ones(u: Uint32, acc: Int32, *, loc=None, ip=None) -> Int32:
    """Exact signed sum of 4 int8 bytes in ``u`` added to ``acc`` (1 SASS IDP instruction)."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(u).ir_value(loc=loc, ip=ip), Int32(acc).ir_value(loc=loc, ip=ip)],
            "dp4a.s32.s32 $0, $1, 0x01010101, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fmax_abs_f32(acc: Float32, v: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(acc).ir_value(loc=loc, ip=ip), Float32(v).ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 av; abs.f32 av, $2; max.f32 $0, $1, av; }",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fmax_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "max.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_shared_f32(addr: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.f32 $0, [$1];",
            "=f,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _a8_fitq_n_words(fitq: str) -> int:
    """Words a lane keeps per staged tile: fq6 ``(c0, c1, f0, f1)``; fq4 its lane pair's shared load (even lanes the
    coarse pair, odd lanes the fine pair, swapped at decode: the producer's 72-register cap holds MC's word count);
    plain8 ``(u0, u1)``; planar codes the two decoded INT8 registers."""
    return 4 if fitq == FITQ_Q4K6 else 2


def _a8_fitq_lane_byte(lane: Int32, fitq: str):
    """``(first, fine_delta)``: byte offset of the lane's first 8-byte load in a staged FITQ 2.0 tile and the distance
    to its fine pair (split codes; planar codes address the tile base)."""
    if fitq in FITQ_PLANAR:
        return Int32(0), Int64(0)
    if fitq == FITQ_PLAIN8:
        return lane * Int32(8), Int64(0)
    if fitq == FITQ_T4:
        return fitq2_lane_xchg_offset(lane, fitq), Int64(0)
    first, second = fitq2_lane_word_offsets(lane, fitq)
    return first, (second - first).to(Int64)


def _a8_fitq_lane_consts(lane: Int32, fitq: str):
    """Hoisted split-decode constants (``None`` for plain8 and the planar codes)."""
    if fitq == FITQ_PLAIN8 or fitq in FITQ_PLANAR:
        return None
    return fitq2_lane_consts(lane, fitq)


def _a8_fitq_load_words(ptr: Int64, offset: int, fine_delta: Int64, fitq: str, lane: Int32):
    """The lane's ``_a8_fitq_n_words`` words of the tile at byte ``offset`` (``ptr`` includes the lane's first)."""
    if fitq in FITQ_PLANAR:
        # Decode while prefetching. Each lane then holds exactly two packed IMMA words.
        return fitq2_native_s8(ptr + Int64(offset), lane, fitq, global_tile=True)
    if fitq != FITQ_Q4K6:
        return _ld_global_nc_v2_u32_offset(ptr, offset)
    c0, c1 = _ld_global_nc_v2_u32_offset(ptr, offset)
    f0, f1 = _ld_global_nc_v2_u32_offset(ptr + fine_delta, offset)
    return c0, c1, f0, f1


def _a8_fitq_fill(buf, ptr: Int64, offsets, fine_delta: Int64, fitq: str, lane: Int32):
    """``buf[t, :]`` = the lane's words of the tile at byte ``offsets[t]``."""
    for t, offset in enumerate(offsets):
        ws = _a8_fitq_load_words(ptr, offset, fine_delta, fitq, lane)
        for wi in range(len(ws)):
            buf[t, wi] = ws[wi]


def _a8_fitq_copy(dst, src, tiles: int, fitq: str):
    for t in range(tiles):
        for wi in range(_a8_fitq_n_words(fitq)):
            dst[t, wi] = src[t, wi]


def _a8_fitq_decode_s8(words, consts, fitq: str):
    """The two INT8 B registers ``(half 0, half 1)`` of one tile (split decode: one shuffle, all lanes call)."""
    if fitq in FITQ_PLANAR:
        return words[0], words[1]
    if fitq == FITQ_PLAIN8:
        return fitq_plain8_to_s8x4x2(words[0], words[1])
    if fitq == FITQ_T4:
        return fitq2_split_decode_xchg(words[0], words[1], consts, fitq, "s8")
    return fitq2_split_decode(words[0], words[1], words[2], words[3], consts, fitq, "s8")


def _a8_fitq_tile_decode_s8(buf, t: int, consts, fitq: str):
    return _a8_fitq_decode_s8([buf[t, wi] for wi in range(_a8_fitq_n_words(fitq))], consts, fitq)


@dsl_user_op
def _st_global_cs_v4_f32_offset(base_ptr: Int64, offset: int, v0: Float32, v1: Float32, v2: Float32, v3: Float32,
                                *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)] + [Float32(v).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3)],
        f"st.global.cs.v4.f32 [$0 + {int(offset)}], {{$1, $2, $3, $4}};",
        "l,f,f,f,f", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


@dsl_user_op
def _st_global_v4_f32_offset(base_ptr: Int64, offset: int, v0: Float32, v1: Float32, v2: Float32, v3: Float32,
                             *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)] + [Float32(v).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3)],
        f"st.global.v4.f32 [$0 + {int(offset)}], {{$1, $2, $3, $4}};",
        "l,f,f,f,f", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)


_A8_SK_MAX_TILES = 160


def _a8_sk_splits(k: int) -> int:
    num_kb = k // 128
    if num_kb >= 8:
        return 4
    if num_kb >= 4:
        return 2
    return 1


def fitq_a8_scratch_bytes(max_rows: int, k: int) -> int:
    """Scratch buffer size in bytes for ``FitqPrefillA8`` (A_q + A_scale + row_bias + split-K partials)."""
    aq_bytes = ((max_rows * k + 255) // 256) * 256
    asc_bytes = ((max_rows * (k // 128) * 4 + 255) // 256) * 256
    bias_bytes = ((max_rows * 4 + 255) // 256) * 256
    sk = _a8_sk_splits(k)
    part_bytes = _A8_SK_MAX_TILES * sk * 64 * 64 * 4 if sk > 1 else 0
    return aq_bytes + asc_bytes + bias_bytes + part_bytes


class FitqPrefillA8:
    """Opt-in CuTe DSL INT8 IMMA prefill engine for FITQ 2.0 tiles (split, planar and plain8)."""

    def __init__(self, k: int, n: int, codebook: str, sharded_side: int = 1, max_rows: int = 4096,
                 fitq_srow_bytes: int = 2):
        if codebook not in FITQ_BITS:
            raise ValueError(f"FitqPrefillA8 requires a FITQ codebook, got {codebook!r}")
        self.k = int(k)
        self.n = int(n)
        self.bits = int(FITQ_BITS[codebook])
        self.fitq = str(codebook)
        # Columns per lane in an n16 tile: option C quads (4c), plain8 MC pairs (2c; loader re-tile keeps MC's n order).
        self.lane_cols = 2 if self.fitq == FITQ_PLAIN8 else 4
        # Wide half-integer centres need 2 * (q - floor(centre)) - 1.
        self.row_bias = self.fitq in ("fitq_q3k5", "fitq_q3k5p5")
        self.input_units = int(sharded_side) == 2
        self.max_rows = int(max_rows)
        self.sk_splits = _a8_sk_splits(self.k)
        self.fitq_srow_bytes = fitq_srow_bytes
        self.tile_bytes = fitq_tile_bytes(self.fitq)
        self.row_scale_offset = self.k * self.n // 256 * self.tile_bytes
        self.output_unit_bits = dense_unit_bits(self.fitq)
        self.aq_off = 0
        self.asc_off = ((self.max_rows * self.k + 255) // 256) * 256
        self.bias_off = self.asc_off + ((self.max_rows * (self.k // 128) * 4 + 255) // 256) * 256
        self.part_off = self.bias_off + ((self.max_rows * 4 + 255) // 256) * 256
        from ._sm120_decode import resolve_target_cc
        self.is_sm120 = resolve_target_cc() == (12, 0)
        if self.is_sm120 and self.fitq not in FITQ_PLANAR:
            from ._sm120_a8 import Sm120PrefillA8
            self.sm120_a8 = Sm120PrefillA8(self)
        else:
            self.sm120_a8 = None

    def _quant_storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "bias": cute.struct.Align[cute.struct.MemRange[Float32, 16], 16],
        }
        return cute.struct(Storage)

    def _p128_storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, _A8_P128_SMEM_BYTES], 1024],
        }
        return cute.struct(Storage)

    def _p64_storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, _A8_P64_SMEM_BYTES], 1024],
        }
        return cute.struct(Storage)

    # ------------------------------------------------------------------ #
    # 1. Dynamic per-(row, K128) BF16 -> natural-order INT8 quantizer
    # ------------------------------------------------------------------ #

    @cute.kernel
    def quantize_a8_k128(
        self, inputs: cute.Tensor, scales: cute.Tensor, scratch: cute.Tensor,
        rows: Int32, rotation_id: Int32,
    ):
        """Quantize producer-ordered BF16 X[rows, K] to per-(row, K128) natural-order INT8 + scales (+ row bias)."""
        tid = Int32(cute.arch.thread_idx()[0])
        row = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        hw = tid >> Int32(4)
        l16 = tid & Int32(15)
        odd = l16 & Int32(1)
        x_ptr = inputs[rotation_id]
        scales_ptr = scales.iterator.toint()
        sc_base = scratch.iterator.toint()
        aq_ptr = sc_base + Int64(self.aq_off)
        asc_ptr = sc_base + Int64(self.asc_off)
        bias_ptr = sc_base + Int64(self.bias_off)
        num_kb = Int32(self.k // 128)

        if cutlass.const_expr(self.row_bias):
            smem = cutlass_utils.SmemAllocator()
            storage = smem.allocate(self._quant_storage())
            sb = shared_ptr_to_u32(storage.bias.data_ptr())

        while row < rows:
            bias_acc = Float32(0.0)
            x_row = x_ptr + row.to(Int64) * Int64(self.k * 2)
            aq_row = aq_ptr + row.to(Int64) * Int64(self.k)
            odd_hw = (tid >> Int32(4)) & Int32(1)
            kb_base0 = (tid >> Int32(5)) * Int32(2)
            for kb_iter in cutlass.range((self.k // 128 + 7) // 8, unroll=1):
                kb = kb_base0 + kb_iter * Int32(8) + odd_hw
                valid_kb = kb < num_kb
                f0 = Float32(0.0)
                f1 = Float32(0.0)
                f2 = Float32(0.0)
                f3 = Float32(0.0)
                f4 = Float32(0.0)
                f5 = Float32(0.0)
                f6 = Float32(0.0)
                f7 = Float32(0.0)
                if valid_kb:
                    v0, v1, v2, v3 = ld_global_nc_v4_u32(
                        x_row + (kb * Int32(128) + l16 * Int32(8)).to(Int64) * Int64(2)
                    )
                    f0, f1 = _bf16x2_to_f32x2(v0)
                    f2, f3 = _bf16x2_to_f32x2(v1)
                    f4, f5 = _bf16x2_to_f32x2(v2)
                    f6, f7 = _bf16x2_to_f32x2(v3)
                amax = _fmax_abs_f32(Float32(0.0), f0)
                amax = _fmax_abs_f32(amax, f1)
                amax = _fmax_abs_f32(amax, f2)
                amax = _fmax_abs_f32(amax, f3)
                amax = _fmax_abs_f32(amax, f4)
                amax = _fmax_abs_f32(amax, f5)
                amax = _fmax_abs_f32(amax, f6)
                amax = _fmax_abs_f32(amax, f7)
                for si in cutlass.range_constexpr(4):
                    amax = _fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << si))
                inv = Float32(0.0)
                if amax > Float32(0.0):
                    inv = Float32(127.0) / amax
                lo = f32x4_to_s8x4(f0, f1, f2, f3, inv)
                hi = f32x4_to_s8x4(f4, f5, f6, f7, inv)

                # Byte j of each K16 chunk takes element (0,1,8,9, 2,3,10,11, 4,5,12,13, 6,7,14,15)[j]: the inverse of
                # the producer order FITQ2_A16_K_PERM, so the stored INT8 is in natural k order.
                send = cutlass.select_(odd != Int32(0), lo, hi)
                recv = cute.arch.shuffle_sync_bfly(send, offset=1)
                p_a = cutlass.select_(odd != Int32(0), recv, lo)
                p_b = cutlass.select_(odd != Int32(0), hi, recv)
                w0 = prmt_b32(p_a, p_b, 0x5410)
                w1 = prmt_b32(p_a, p_b, 0x7632)
                if valid_kb:
                    st_global_v2_u32(aq_row + (kb * Int32(128) + l16 * Int32(8)).to(Int64), w0, w1)

                if cutlass.const_expr(self.row_bias):
                    s_sum = _dp4a_s8_ones(lo, _dp4a_s8_ones(hi, Int32(0)))
                    for si in cutlass.range_constexpr(4):
                        s_sum = s_sum + cute.arch.shuffle_sync_bfly(s_sum, offset=1 << si)
                    if valid_kb and l16 == Int32(0):
                        k_scale = _side_value(scales_ptr, kb)
                        a_scale = (amax * Float32(1.0 / 127.0)) * k_scale
                        st_global_f32(
                            asc_ptr + (kb.to(Int64) * rows.to(Int64) + row.to(Int64)) * Int64(4),
                            a_scale * Float32(2.0),
                        )
                        bias_acc = bias_acc - Float32(s_sum) * a_scale
                else:
                    if valid_kb and l16 == Int32(0):
                        k_scale = _side_value(scales_ptr, kb)
                        a_scale = (amax * Float32(1.0 / 127.0)) * k_scale
                        st_global_f32(
                            asc_ptr + (kb.to(Int64) * rows.to(Int64) + row.to(Int64)) * Int64(4),
                            a_scale,
                        )

            if cutlass.const_expr(self.row_bias):
                if l16 == Int32(0):
                    st_shared_f32(sb + hw * Int32(4), bias_acc)
                cute.arch.sync_threads()
                if tid == Int32(0):
                    tot_b = Float32(0.0)
                    for i in cutlass.range_constexpr(8):
                        tot_b = tot_b + _ld_shared_f32(sb + Int32(i * 4))
                    st_global_f32(bias_ptr + row.to(Int64) * Int64(4), tot_b)
                if row + step < rows:
                    cute.arch.sync_threads()
            row += step

    @cute.kernel
    def h128_quantize_a8_k128(
        self, x: cute.Tensor, suh: cute.Tensor, scratch: cute.Tensor,
        rows: Int32,
    ):
        """Fused H128(F32(x) * F32(suh)) -> natural-order INT8 + A_scale (+ row_bias).

        Replaces standalone ``trellis_input`` (BF16 write) + ``quantize_a8_k128``
        (BF16 read -> INT8 write), eliminating the rotated-BF16 DRAM round-trip
        completely (3*m*K bytes total vs 6*m*K for unfused H128 + quantize).
        1 warp (32 lanes x 4 elems) owns one K128 block; 4 warps/CTA stride across K.
        """
        tid = Int32(cute.arch.thread_idx()[0])
        row = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        warp = tid >> Int32(5)
        lane = tid & Int32(31)
        x_ptr = x.iterator.toint()
        suh_ptr = suh.iterator.toint()
        sc_base = scratch.iterator.toint()
        aq_ptr = sc_base + Int64(self.aq_off)
        asc_ptr = sc_base + Int64(self.asc_off)
        bias_ptr = sc_base + Int64(self.bias_off)
        num_kb = Int32(self.k // 128)

        if cutlass.const_expr(self.row_bias):
            smem = cutlass_utils.SmemAllocator()
            storage = smem.allocate(self._quant_storage())
            sb = shared_ptr_to_u32(storage.bias.data_ptr())

        while row < rows:
            bias_acc = Float32(0.0)
            x_row = x_ptr + row.to(Int64) * Int64(self.k * 2)
            aq_row = aq_ptr + row.to(Int64) * Int64(self.k)
            kb = warp
            while kb < num_kb:
                col = kb * Int32(128) + lane * Int32(4)
                col_b2 = col.to(Int64) * Int64(2)
                x01, x23 = ld_global_nc_v2_u32(x_row + col_b2)
                s01, s23 = ld_global_nc_v2_u32(suh_ptr + col_b2)
                f0, f1 = _bf16x2_to_f32x2(x01)
                f2, f3 = _bf16x2_to_f32x2(x23)
                s0, s1 = f16x2_to_f32x2(s01)
                s2, s3 = f16x2_to_f32x2(s23)
                h0, h1, h2, h3 = _w4a8_had128_quad(f0 * s0, f1 * s1, f2 * s2, f3 * s3, lane)

                amax = _fmax_abs_f32(Float32(0.0), h0)
                amax = _fmax_abs_f32(amax, h1)
                amax = _fmax_abs_f32(amax, h2)
                amax = _fmax_abs_f32(amax, h3)
                for si in cutlass.range_constexpr(5):
                    amax = _fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << si))
                inv = Float32(0.0)
                if amax > Float32(0.0):
                    inv = Float32(127.0) / amax
                natural = f32x4_to_s8x4(h0, h1, h2, h3, inv)
                # FITQ 2.0 IMMA consumers read natural k order.
                st_global_u32(aq_row + col.to(Int64), natural)

                if cutlass.const_expr(self.row_bias):
                    s_sum = _dp4a_s8_ones(natural, Int32(0))
                    for si in cutlass.range_constexpr(5):
                        s_sum = s_sum + cute.arch.shuffle_sync_bfly(s_sum, offset=1 << si)
                    if lane == Int32(0):
                        a_scale = amax * Float32(1.0 / 127.0)
                        st_global_f32(
                            asc_ptr + (kb.to(Int64) * rows.to(Int64) + row.to(Int64)) * Int64(4),
                            a_scale * Float32(2.0),
                        )
                        bias_acc = bias_acc - Float32(s_sum) * a_scale
                else:
                    if lane == Int32(0):
                        a_scale = amax * Float32(1.0 / 127.0)
                        st_global_f32(
                            asc_ptr + (kb.to(Int64) * rows.to(Int64) + row.to(Int64)) * Int64(4),
                            a_scale,
                        )
                kb += Int32(4)

            if cutlass.const_expr(self.row_bias):
                if lane == Int32(0):
                    st_shared_f32(sb + warp * Int32(4), bias_acc)
                cute.arch.sync_threads()
                if tid == Int32(0):
                    tot_b = (
                        (_ld_shared_f32(sb) + _ld_shared_f32(sb + Int32(4)))
                        + (_ld_shared_f32(sb + Int32(8)) + _ld_shared_f32(sb + Int32(12)))
                    )
                    st_global_f32(bias_ptr + row.to(Int64) * Int64(4), tot_b)
                if row + step < rows:
                    cute.arch.sync_threads()
            row += step

    # ------------------------------------------------------------------ #
    # 2. BM=128, BN=128, BK=64 IMMA WS GEMM (1 CTA/SM, 4 stages = 2 K128)
    # ------------------------------------------------------------------ #

    @cute.jit
    def _produce_128_a8_tile(
        self, m_block: Int32, nb: Int32, aq_ptr: Int64, payload_ptr: Int64,
        rows: Int32, pw: Int32, lane: Int32, r_p: Int32, c_p: Int32,
        smem_a_base: Int32, prod_b_base: Int32, bar_full: Int32, bar_empty: Int32,
        step_k128: Int32, started: Int32,
    ):
        m_row0 = m_block * Int32(128) + r_p
        x0 = aq_ptr + m_row0.to(Int64) * Int64(self.k) + (c_p * Int32(16)).to(Int64)
        sz0 = (m_row0 < rows).to(Int32) * Int32(16)
        sz1 = ((m_row0 + Int32(32)) < rows).to(Int32) * Int32(16)
        sz2 = ((m_row0 + Int32(64)) < rows).to(Int32) * Int32(16)
        sz3 = ((m_row0 + Int32(96)) < rows).to(Int32) * Int32(16)
        tile_bytes = self.tile_bytes
        kb_byte_stride = Int64((self.n // 2 if self.input_units else 64) * tile_bytes)
        base_unit_tile = (
            nb * Int32(64)
            if cutlass.const_expr(self.input_units)
            else nb * Int32(self.k // 16 * 8)
        )
        lane_byte, fine_delta = _a8_fitq_lane_byte(lane, self.fitq)
        consts = _a8_fitq_lane_consts(lane, self.fitq)
        p0 = payload_ptr + (base_unit_tile + pw * Int32(2)).to(Int64) * Int64(tile_bytes) + lane_byte.to(Int64)
        if cutlass.const_expr(self.fitq in FITQ_PLANAR):
            # Decode two neighbouring K16 tiles per IMMA store. The split-trellis
            # pipeline below would keep two full sets of planar windows live.
            for kb in cutlass.range(self.k // 128, unroll=1):
                parity = ((step_k128 >> Int32(1)) & Int32(1)) ^ Int32(1)
                for sub in cutlass.range_constexpr(2):
                    stage = (step_k128 & Int32(1)) * Int32(2) + Int32(sub)
                    s_off = stage * Int32(_A8_P128_STAGE_BYTES)
                    _mbar_wait_ticks(bar_empty + stage * Int32(8), parity)
                    _cp_async4_x4_commit(
                        smem_a_base + s_off, 0,
                        x0, x0 + Int64(32 * self.k), x0 + Int64(64 * self.k), x0 + Int64(96 * self.k),
                        sub * 64, sz0, sz1, sz2, sz3,
                    )
                    for t in cutlass.range(4, unroll=1):
                        k32, j = t >> Int32(1), t & Int32(1)
                        tile = Int32(sub * 32) + k32 * Int32(16) + j
                        ptr = p0 + tile.to(Int64) * Int64(tile_bytes)
                        a, b = fitq2_native_s8(ptr, lane, self.fitq, global_tile=True)
                        c, d = fitq2_native_s8(ptr + Int64(8 * tile_bytes), lane, self.fitq, global_tile=True)
                        dst = prod_b_base + s_off + k32 * Int32(4096) + j * Int32(512)
                        _st_shared_v4_u32_offset(dst, 0, a, c, b, d)
                    if started > Int32(0):
                        _cp_async_wait_n(1)
                        _mbar_arrive(bar_full + ((stage + Int32(3)) & Int32(3)) * Int32(8))
                    started = Int32(1)
                x0 = x0 + Int64(128)
                p0 = p0 + kb_byte_stride
                step_k128 += Int32(1)
            return step_k128, started
        n_words = _a8_fitq_n_words(self.fitq)
        raw_w = cute.make_rmem_tensor((4, n_words), Uint32)
        cur_w = cute.make_rmem_tensor((4, n_words), Uint32)
        # Prefetch first K32 (dk=0,1 x j=0,1)
        _a8_fitq_fill(raw_w, p0, [(t // 2 * 8 + t % 2) * tile_bytes for t in range(4)], fine_delta, self.fitq, lane)
        num_kb = Int32(self.k // 128)
        for kb in cutlass.range(self.k // 128, unroll=1):
            pair_idx = step_k128 & Int32(1)
            prod_parity = ((step_k128 >> Int32(1)) & Int32(1)) ^ Int32(1)
            for sub in cutlass.range_constexpr(2):
                stage = pair_idx * Int32(2) + Int32(sub)
                s_off = stage * Int32(_A8_P128_STAGE_BYTES)
                # Copy k32=0 raw -> cur, prefetch k32=1
                _a8_fitq_copy(cur_w, raw_w, 4, self.fitq)
                _a8_fitq_fill(
                    raw_w, p0, [((4 * sub + 2 + t // 2) * 8 + t % 2) * tile_bytes for t in range(4)],
                    fine_delta, self.fitq, lane,
                )
                _mbar_wait_ticks(bar_empty + stage * Int32(8), prod_parity)
                _cp_async4_x4_commit(
                    smem_a_base + s_off, 0,
                    x0, x0 + Int64(32 * self.k), x0 + Int64(64 * self.k), x0 + Int64(96 * self.k),
                    sub * 64, sz0, sz1, sz2, sz3,
                )
                # Decode k32=0 (dk=0,1) for j=0,1 and pack (w0_h0, w1_h0, w0_h1, w1_h1)
                for j in cutlass.range_constexpr(2):
                    w0_h0, w0_h1 = _a8_fitq_tile_decode_s8(cur_w, j, consts, self.fitq)
                    w1_h0, w1_h1 = _a8_fitq_tile_decode_s8(cur_w, 2 + j, consts, self.fitq)
                    _st_shared_v4_u32_offset(prod_b_base + s_off, j * 512, w0_h0, w1_h0, w0_h1, w1_h1)
                # Copy k32=1 raw -> cur, prefetch next stage's k32=0
                _a8_fitq_copy(cur_w, raw_w, 4, self.fitq)
                if cutlass.const_expr(sub == 0):
                    _a8_fitq_fill(
                        raw_w, p0, [((4 + t // 2) * 8 + t % 2) * tile_bytes for t in range(4)],
                        fine_delta, self.fitq, lane,
                    )
                else:
                    p0 = p0 + kb_byte_stride
                    if kb + Int32(1) < num_kb:
                        _a8_fitq_fill(
                            raw_w, p0, [(t // 2 * 8 + t % 2) * tile_bytes for t in range(4)], fine_delta, self.fitq, lane,
                        )
                # Decode k32=1 (dk=2,3) for j=0,1
                for j in cutlass.range_constexpr(2):
                    w0_h0, w0_h1 = _a8_fitq_tile_decode_s8(cur_w, j, consts, self.fitq)
                    w1_h0, w1_h1 = _a8_fitq_tile_decode_s8(cur_w, 2 + j, consts, self.fitq)
                    _st_shared_v4_u32_offset(
                        prod_b_base + s_off, 4096 + j * 512, w0_h0, w1_h0, w0_h1, w1_h1
                    )
                prev_stage = (stage + Int32(3)) & Int32(3)
                if cutlass.const_expr(sub == 0):
                    if started > Int32(0):
                        _cp_async_wait_n(1)
                        _mbar_arrive(bar_full + prev_stage * Int32(8))
                    started = Int32(1)
                else:
                    _cp_async_wait_n(1)
                    _mbar_arrive(bar_full + prev_stage * Int32(8))
            x0 = x0 + Int64(128)
            step_k128 += Int32(1)
        return step_k128, started

    @cute.jit
    def _imma_128_half_j(
        self, iacc: cute.Tensor, a_frag: cute.Tensor,
        b0: Uint32, b1: Uint32, b2: Uint32, b3: Uint32,
        j: cutlass.Constexpr,
        load_next_a: cutlass.Constexpr, a_next_base: Int32, a_next_off: Int32,
    ):
        n0, n1 = 2 * j, 2 * j + 1
        for m_local in cutlass.range_constexpr(4):
            a0, a1, a2, a3 = a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3]
            d0, d1, d2, d3 = imma_m16n8k32_s8(
                iacc[m_local, n0, 0], iacc[m_local, n0, 1], iacc[m_local, n0, 2], iacc[m_local, n0, 3],
                a0, a1, a2, a3, b0, b1,
            )
            iacc[m_local, n0, 0], iacc[m_local, n0, 1], iacc[m_local, n0, 2], iacc[m_local, n0, 3] = d0, d1, d2, d3
            d0, d1, d2, d3 = imma_m16n8k32_s8(
                iacc[m_local, n1, 0], iacc[m_local, n1, 1], iacc[m_local, n1, 2], iacc[m_local, n1, 3],
                a0, a1, a2, a3, b2, b3,
            )
            iacc[m_local, n1, 0], iacc[m_local, n1, 1], iacc[m_local, n1, 2], iacc[m_local, n1, 3] = d0, d1, d2, d3
            if cutlass.const_expr(load_next_a):
                na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(a_next_base + a_next_off, m_local * 1024)
                a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3] = na0, na1, na2, na3

    @cute.jit
    def _imma_128_last_j1_rescaled(
        self, total: cute.Tensor, iacc: cute.Tensor, a_frag: cute.Tensor,
        b0: Uint32, b1: Uint32, b2: Uint32, b3: Uint32,
        asc_kb: Int64, row_base: Int32, r_max: Int32,
    ):
        for m_local in cutlass.range_constexpr(4):
            r0 = min(row_base + Int32(m_local * 16), r_max)
            r1 = min(row_base + Int32(m_local * 16 + 8), r_max)
            s0 = ld_global_nc_f32(asc_kb + r0.to(Int64) * Int64(4))
            s1 = ld_global_nc_f32(asc_kb + r1.to(Int64) * Int64(4))
            a0, a1, a2, a3 = a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3]
            d0, d1, d2, d3 = imma_m16n8k32_s8(
                iacc[m_local, 2, 0], iacc[m_local, 2, 1], iacc[m_local, 2, 2], iacc[m_local, 2, 3],
                a0, a1, a2, a3, b0, b1,
            )
            iacc[m_local, 2, 0], iacc[m_local, 2, 1], iacc[m_local, 2, 2], iacc[m_local, 2, 3] = d0, d1, d2, d3
            for n in cutlass.range_constexpr(2):
                total[m_local, n, 0] = a8_rescale(total[m_local, n, 0], iacc[m_local, n, 0], s0)
                total[m_local, n, 1] = a8_rescale(total[m_local, n, 1], iacc[m_local, n, 1], s0)
                total[m_local, n, 2] = a8_rescale(total[m_local, n, 2], iacc[m_local, n, 2], s1)
                total[m_local, n, 3] = a8_rescale(total[m_local, n, 3], iacc[m_local, n, 3], s1)
            d0, d1, d2, d3 = imma_m16n8k32_s8(
                iacc[m_local, 3, 0], iacc[m_local, 3, 1], iacc[m_local, 3, 2], iacc[m_local, 3, 3],
                a0, a1, a2, a3, b2, b3,
            )
            iacc[m_local, 3, 0], iacc[m_local, 3, 1], iacc[m_local, 3, 2], iacc[m_local, 3, 3] = d0, d1, d2, d3
            for n_rel in cutlass.range_constexpr(2):
                n = 2 + n_rel
                total[m_local, n, 0] = a8_rescale(total[m_local, n, 0], iacc[m_local, n, 0], s0)
                total[m_local, n, 1] = a8_rescale(total[m_local, n, 1], iacc[m_local, n, 1], s0)
                total[m_local, n, 2] = a8_rescale(total[m_local, n, 2], iacc[m_local, n, 2], s1)
                total[m_local, n, 3] = a8_rescale(total[m_local, n, 3], iacc[m_local, n, 3], s1)

    @cute.jit
    def _consume_128_a8_tile(
        self, total: cute.Tensor, m_block: Int32, nb: Int32,
        scratch_t: cute.Tensor, payload_t: cute.Tensor, output_t: cute.Tensor,
        rows: Int32, ring: Int32, cons_a_base0: Int32, cons_a_base1: Int32, cons_b_base: Int32,
        step_k128: Int32,
    ) -> Int32:
        a_frag = cute.make_rmem_tensor((4, 4), Uint32)
        iacc = cute.make_rmem_tensor((4, 4, 4), Uint32)
        num_kb = Int32(self.k // 128)
        bar_full = ring + Int32(_A8_P128_BAR_OFF)
        bar_empty = bar_full + Int32(8 * _A8_P128_STAGES)
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        row_base = m_block * Int32(128) + (cw >> Int32(2)) * Int32(64) + (lane >> Int32(2))
        r_max = rows - Int32(1)

        total.fill(Float32(0.0))
        magic = Uint32(A8_MAGIC_BITS)
        init_stage = (step_k128 & Int32(1)) * Int32(2)
        init_s_off = init_stage * Int32(_A8_P128_STAGE_BYTES)
        _mbar_wait_ticks(bar_full + init_stage * Int32(8), (step_k128 >> Int32(1)) & Int32(1))
        for m_local in cutlass.range_constexpr(4):
            a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3] = (
                ldmatrix_m8n8x4_b16_offset(cons_a_base0 + init_s_off, m_local * 1024)
            )
        bj0_0, bj0_1, bj0_2, bj0_3 = _ld_ring_v4_u32_offset(cons_b_base + init_s_off, 0)

        for kb in cutlass.range(self.k // 128, unroll=1):
            pair_idx = step_k128 & Int32(1)
            cons_parity = (step_k128 >> Int32(1)) & Int32(1)
            iacc.fill(magic)
            for sub in cutlass.range_constexpr(2):
                stage = pair_idx * Int32(2) + Int32(sub)
                s_off = stage * Int32(_A8_P128_STAGE_BYTES)
                bj1_0, bj1_1, bj1_2, bj1_3 = _ld_ring_v4_u32_offset(cons_b_base + s_off, 512)
                self._imma_128_half_j(iacc, a_frag, bj0_0, bj0_1, bj0_2, bj0_3, 0, False, cons_a_base1, Int32(0))
                bj0_0, bj0_1, bj0_2, bj0_3 = _ld_ring_v4_u32_offset(cons_b_base + s_off, 4096)
                self._imma_128_half_j(iacc, a_frag, bj1_0, bj1_1, bj1_2, bj1_3, 1, True, cons_a_base1, s_off)
                if cutlass.const_expr(sub == 0):
                    n_stage = stage + Int32(1)
                    ns_off = n_stage * Int32(_A8_P128_STAGE_BYTES)
                    _mbar_wait_ticks(bar_full + n_stage * Int32(8), cons_parity)
                    bj1_0, bj1_1, bj1_2, bj1_3 = _ld_ring_v4_u32_offset(cons_b_base + s_off, 4608)
                    self._imma_128_half_j(iacc, a_frag, bj0_0, bj0_1, bj0_2, bj0_3, 0, False, cons_a_base0, Int32(0))
                    bj0_0, bj0_1, bj0_2, bj0_3 = _ld_ring_v4_u32_offset(cons_b_base + ns_off, 0)
                    self._imma_128_half_j(iacc, a_frag, bj1_0, bj1_1, bj1_2, bj1_3, 1, True, cons_a_base0, ns_off)
                    _mbar_arrive(bar_empty + stage * Int32(8))
                else:
                    bj1_0, bj1_1, bj1_2, bj1_3 = _ld_ring_v4_u32_offset(cons_b_base + s_off, 4608)
                    self._imma_128_half_j(iacc, a_frag, bj0_0, bj0_1, bj0_2, bj0_3, 0, False, cons_a_base0, Int32(0))
                    if cutlass.const_expr(self.is_sm120):
                        asc_kb = scratch_t.iterator.toint() + Int64(self.asc_off) + (kb.to(Int64) * rows.to(Int64)) * Int64(4)
                        self._imma_128_last_j1_rescaled(total, iacc, a_frag, bj1_0, bj1_1, bj1_2, bj1_3, asc_kb, row_base, r_max)
                    else:
                        self._imma_128_half_j(iacc, a_frag, bj1_0, bj1_1, bj1_2, bj1_3, 1, False, cons_a_base0, Int32(0))
                    _mbar_arrive(bar_empty + stage * Int32(8))
                    step_k128 += Int32(1)
            if cutlass.const_expr(self.is_sm120):
                if kb + Int32(1) < num_kb:
                    n_stage = (step_k128 & Int32(1)) * Int32(2)
                    ns_off = n_stage * Int32(_A8_P128_STAGE_BYTES)
                    _mbar_wait_ticks(bar_full + n_stage * Int32(8), (step_k128 >> Int32(1)) & Int32(1))
                    for m_local in cutlass.range_constexpr(4):
                        a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3] = (
                            ldmatrix_m8n8x4_b16_offset(cons_a_base0 + ns_off, m_local * 1024)
                        )
                    bj0_0, bj0_1, bj0_2, bj0_3 = _ld_ring_v4_u32_offset(cons_b_base + ns_off, 0)
            else:
                asc_kb = scratch_t.iterator.toint() + Int64(self.asc_off) + (kb.to(Int64) * rows.to(Int64)) * Int64(4)
                for m_local in cutlass.range_constexpr(4):
                    r0 = min(row_base + Int32(m_local * 16), r_max)
                    r1 = min(row_base + Int32(m_local * 16 + 8), r_max)
                    s0 = ld_global_nc_f32(asc_kb + r0.to(Int64) * Int64(4))
                    s1 = ld_global_nc_f32(asc_kb + r1.to(Int64) * Int64(4))
                    for n in cutlass.range_constexpr(4):
                        total[m_local, n, 0] = a8_rescale(total[m_local, n, 0], iacc[m_local, n, 0], s0)
                        total[m_local, n, 1] = a8_rescale(total[m_local, n, 1], iacc[m_local, n, 1], s0)
                        total[m_local, n, 2] = a8_rescale(total[m_local, n, 2], iacc[m_local, n, 2], s1)
                        total[m_local, n, 3] = a8_rescale(total[m_local, n, 3], iacc[m_local, n, 3], s1)
                if kb + Int32(1) < num_kb:
                    n_stage = (step_k128 & Int32(1)) * Int32(2)
                    ns_off = n_stage * Int32(_A8_P128_STAGE_BYTES)
                    _mbar_wait_ticks(bar_full + n_stage * Int32(8), (step_k128 >> Int32(1)) & Int32(1))
                    for m_local in cutlass.range_constexpr(4):
                        a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3] = (
                            ldmatrix_m8n8x4_b16_offset(cons_a_base0 + ns_off, m_local * 1024)
                        )
                    bj0_0, bj0_1, bj0_2, bj0_3 = _ld_ring_v4_u32_offset(cons_b_base + ns_off, 0)

        tid_e = Int32(cute.arch.thread_idx()[0])
        lane_e = tid_e & Int32(31)
        cw_e = tid_e >> Int32(5)
        # Option C: n16 tile j of the warp is MMAs n = 2j (half 0) and 2j + 1 (half 1); a lane's outputs are
        # 16j + 4c .. 16j + 4c + 3, stored as (h0 v0, h1 v0, h0 v1, h1 v1) (plain8: MC's pairs, :meth:`_st4`).
        col_q = nb * Int32(128) + (cw_e & Int32(3)) * Int32(32) + (lane_e & Int32(3)) * Int32(self.lane_cols)
        bias_ptr = scratch_t.iterator.toint() + Int64(self.bias_off)
        sc = self._scale_quads(payload_t.iterator.toint(), col_q)
        out_col_base = output_t.iterator.toint() + col_q.to(Int64) * Int64(4)
        for m_local in cutlass.range_constexpr(4):
            row0 = row_base + Int32(m_local * 16)
            row1 = row0 + Int32(8)
            if row0 < rows:
                rb0 = ld_global_nc_f32(bias_ptr + row0.to(Int64) * Int64(4)) if cutlass.const_expr(self.row_bias) else Float32(0.0)
                r0_addr = out_col_base + row0.to(Int64) * Int64(self.n * 4)
                for j in cutlass.range_constexpr(2):
                    self._st4(
                        r0_addr, j * 64,
                        (total[m_local, 2 * j, 0] + rb0) * sc[j, 0],
                        (total[m_local, 2 * j + 1, 0] + rb0) * sc[j, 1],
                        (total[m_local, 2 * j, 1] + rb0) * sc[j, 2],
                        (total[m_local, 2 * j + 1, 1] + rb0) * sc[j, 3],
                    )
            if row1 < rows:
                rb1 = ld_global_nc_f32(bias_ptr + row1.to(Int64) * Int64(4)) if cutlass.const_expr(self.row_bias) else Float32(0.0)
                r1_addr = out_col_base + row1.to(Int64) * Int64(self.n * 4)
                for j in cutlass.range_constexpr(2):
                    self._st4(
                        r1_addr, j * 64,
                        (total[m_local, 2 * j, 2] + rb1) * sc[j, 0],
                        (total[m_local, 2 * j + 1, 2] + rb1) * sc[j, 1],
                        (total[m_local, 2 * j, 3] + rb1) * sc[j, 2],
                        (total[m_local, 2 * j + 1, 3] + rb1) * sc[j, 3],
                    )
        return step_k128

    @cute.jit
    def _scale_quads(self, payload_ptr: Int64, col_q: Int32):
        """``[j, e]``: the lane's output factors of n16 tile ``j`` in :meth:`_st4` order (``fp32(srow) * unit``;
        plain8 ``srow``): outputs ``col_q + 16j + e``, plain8 (MC n order) ``col_q + 16j + (0, 8, 1, 9)[e]``."""
        srow_ptr = payload_ptr + Int64(self.row_scale_offset)
        unit = u32_as_f32(Uint32(self.output_unit_bits))
        sc = cute.make_rmem_tensor((2, 4), Float32)
        for j in cutlass.range_constexpr(2):
            if cutlass.const_expr(self.fitq == FITQ_PLAIN8):
                sc[j, 0], sc[j, 2] = load_srow_pair(srow_ptr, col_q + Int32(16 * j), self.fitq_srow_bytes)
                sc[j, 1], sc[j, 3] = load_srow_pair(srow_ptr, col_q + Int32(16 * j + 8), self.fitq_srow_bytes)
            else:
                rs = load_srow_quad(srow_ptr, col_q + Int32(16 * j), self.fitq_srow_bytes)
                for e in cutlass.range_constexpr(4):
                    sc[j, e] = rs[e] * unit
        return sc

    def _st4(self, addr: Int64, offset: int, h0v0, h1v0, h0v1, h1v1, cs: bool = True):
        """One row of a lane's n16 tile at its lane column: a 16-byte quad (option C), or for plain8 (MC n order)
        the pairs ``(h0 v0, h0 v1)`` at ``offset`` and ``(h1 v0, h1 v1)`` at ``offset + 32``."""
        if self.fitq == FITQ_PLAIN8:
            st2 = _st_global_cs_v2_f32_offset if cs else _st_global_v2_f32_offset
            st2(addr, offset, h0v0, h0v1)
            st2(addr, offset + 32, h1v0, h1v1)
        else:
            (_st_global_cs_v4_f32_offset if cs else _st_global_v4_f32_offset)(addr, offset, h0v0, h1v0, h0v1, h1v1)

    @cute.kernel
    def prefill_128_a8(
        self, scratch: cute.Tensor, payload: cute.Tensor, output: cute.Tensor,
        rows: Int32, m_tiles_lim: Int32, task_limit: Int32, swizzle_cfg: Int32,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._p128_storage())
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        bar_full = ring + Int32(_A8_P128_BAR_OFF)
        bar_empty = bar_full + Int32(8 * _A8_P128_STAGES)
        tid = Int32(cute.arch.thread_idx()[0])
        if tid == Int32(0):
            for s in cutlass.range_constexpr(_A8_P128_STAGES):
                _mbar_init(bar_full + Int32(8 * s), Int32(_WS_PRODUCER_THREADS))
                _mbar_init(bar_empty + Int32(8 * s), Int32(_WS_CONSUMER_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()
        n128 = Int32(self.n // 128)
        sc_base = scratch.iterator.toint()
        aq_ptr = sc_base + Int64(self.aq_off)
        step = Int32(cute.arch.grid_dim()[0])
        if tid >= Int32(_WS_CONSUMER_THREADS):
            cute.arch.warpgroup_reg_dealloc(_A8_P128_PRODUCER_REGS)
            ptid = tid - Int32(_WS_CONSUMER_THREADS)
            pw = ptid >> Int32(5)
            lane = ptid & Int32(31)
            r_p = ptid >> Int32(2)
            c_p = ptid & Int32(3)
            smem_a_base = ring + r_p * Int32(64) + (c_p ^ ((r_p >> Int32(1)) & Int32(3))) * Int32(16)
            prod_b_base = ring + Int32(_A8_P128_A_STAGE_BYTES) + pw * Int32(1024) + lane * Int32(16)
            payload_ptr = payload.iterator.toint()
            p_task = Int32(cute.arch.block_idx()[0])
            step_k128 = Int32(0)
            started = Int32(0)
            while p_task < task_limit:
                m_block, nb = _swizzle_tile(p_task, m_tiles_lim, n128, swizzle_cfg)
                step_k128, started = self._produce_128_a8_tile(
                    m_block, nb, aq_ptr, payload_ptr, rows, pw, lane, r_p, c_p,
                    smem_a_base, prod_b_base, bar_full, bar_empty, step_k128, started,
                )
                p_task += step
            if started > Int32(0):
                _cp_async_wait_n(0)
                last_stage = ((step_k128 - Int32(1)) & Int32(1)) * Int32(2) + Int32(1)
                _mbar_arrive(bar_full + last_stage * Int32(8))
        else:
            cute.arch.warpgroup_reg_alloc(_A8_P128_CONSUMER_REGS)
            lane = tid & Int32(31)
            cw = tid >> Int32(5)
            m_warp = cw >> Int32(2)
            n_warp = cw & Int32(3)
            r_m = lane & Int32(15)
            c_half = lane >> Int32(4)
            cons_a_base0 = ring + m_warp * Int32(4096) + r_m * Int32(64) + (c_half ^ ((r_m >> Int32(1)) & Int32(3))) * Int32(16)
            cons_a_base1 = cons_a_base0 ^ Int32(32)
            cons_b_base = ring + Int32(_A8_P128_A_STAGE_BYTES) + n_warp * Int32(1024) + lane * Int32(16)
            total = cute.make_rmem_tensor((4, 4, 4), Float32)
            c_task = Int32(cute.arch.block_idx()[0])
            step_k128 = Int32(0)
            while c_task < task_limit:
                m_block, nb = _swizzle_tile(c_task, m_tiles_lim, n128, swizzle_cfg)
                step_k128 = self._consume_128_a8_tile(
                    total, m_block, nb, scratch, payload, output, rows, ring,
                    cons_a_base0, cons_a_base1, cons_b_base, step_k128,
                )
                c_task += step

    # ------------------------------------------------------------------ #
    # 3. BM=64, BN=64, BK=64 IMMA WS GEMM (2 CTAs/SM for narrow/small-M)
    # ------------------------------------------------------------------ #

    @cute.jit
    def _produce_64_a8_tile(
        self, m_block: Int32, nb64: Int32, kb_start: Int32, kb_end: Int32,
        aq_ptr: Int64, payload_ptr: Int64,
        rows: Int32, pw: Int32, lane: Int32, r_p: Int32, c_p: Int32,
        smem_a_base: Int32, prod_b_base: Int32, bar_full: Int32, bar_empty: Int32,
        step_k128: Int32, started: Int32,
    ):
        m_row0 = m_block * Int32(64) + r_p
        x0 = aq_ptr + m_row0.to(Int64) * Int64(self.k) + (kb_start * Int32(128) + c_p * Int32(16)).to(Int64)
        x1 = x0 + Int64(32 * self.k)
        sz0 = (m_row0 < rows).to(Int32) * Int32(16)
        sz1 = ((m_row0 + Int32(32)) < rows).to(Int32) * Int32(16)
        tile_bytes = self.tile_bytes
        kb_byte_stride = Int64((self.n // 2 if self.input_units else 64) * tile_bytes)
        nb128 = nb64 >> Int32(1)
        half_n = nb64 & Int32(1)
        unit_stride = 64 if self.input_units else (self.k // 16 * 8)
        lane_byte, fine_delta = _a8_fitq_lane_byte(lane, self.fitq)
        consts = _a8_fitq_lane_consts(lane, self.fitq)
        p0 = (
            payload_ptr
            + (nb128.to(Int64) * Int64(unit_stride) + (half_n * Int32(4) + pw).to(Int64)) * Int64(tile_bytes)
            + lane_byte.to(Int64)
            + kb_start.to(Int64) * kb_byte_stride
        )
        n_words = _a8_fitq_n_words(self.fitq)
        w_w = cute.make_rmem_tensor((4, n_words), Uint32)
        cur_w = cute.make_rmem_tensor((4, n_words), Uint32)
        if kb_start < kb_end:
            _a8_fitq_fill(w_w, p0, [dk * 8 * tile_bytes for dk in range(4)], fine_delta, self.fitq, lane)
        kb = kb_start
        while kb < kb_end:
            pair_idx = step_k128 & Int32(1)
            prod_parity = ((step_k128 >> Int32(1)) & Int32(1)) ^ Int32(1)
            for sub in cutlass.range_constexpr(2):
                stage = pair_idx * Int32(2) + Int32(sub)
                s_off = stage * Int32(_A8_P64_STAGE_BYTES)
                _a8_fitq_copy(cur_w, w_w, 4, self.fitq)
                if cutlass.const_expr(sub == 0):
                    _a8_fitq_fill(w_w, p0, [(4 + dk) * 8 * tile_bytes for dk in range(4)], fine_delta, self.fitq, lane)
                else:
                    p0 = p0 + kb_byte_stride
                    if kb + Int32(1) < kb_end:
                        _a8_fitq_fill(w_w, p0, [dk * 8 * tile_bytes for dk in range(4)], fine_delta, self.fitq, lane)
                _mbar_wait_ticks(bar_empty + stage * Int32(8), prod_parity)
                _cp_async4_x2_commit(smem_a_base + s_off, 0, x0, x1, sub * 64, sz0, sz1)
                for k32 in cutlass.range_constexpr(2):
                    w0_h0, w0_h1 = _a8_fitq_tile_decode_s8(cur_w, 2 * k32, consts, self.fitq)
                    w1_h0, w1_h1 = _a8_fitq_tile_decode_s8(cur_w, 2 * k32 + 1, consts, self.fitq)
                    _st_shared_v4_u32_offset(
                        prod_b_base + s_off, k32 * 2048, w0_h0, w1_h0, w0_h1, w1_h1
                    )
                prev_stage = (stage + Int32(3)) & Int32(3)
                if cutlass.const_expr(sub == 0):
                    if started > Int32(0):
                        _cp_async_wait_n(1)
                        _mbar_arrive(bar_full + prev_stage * Int32(8))
                    started = Int32(1)
                else:
                    _cp_async_wait_n(1)
                    _mbar_arrive(bar_full + prev_stage * Int32(8))
            x0 = x0 + Int64(128)
            x1 = x1 + Int64(128)
            step_k128 += Int32(1)
            kb += Int32(1)
        return step_k128, started

    @cute.jit
    def _consume_64_a8_tile(
        self, total: cute.Tensor, tid: Int32, m_block: Int32, nb64: Int32,
        kb_start: Int32, kb_end: Int32, to_partial: cutlass.Constexpr,
        tile_id: Int32, split_idx: Int32,
        asc_ptr: Int64, bias_ptr: Int64, payload_t: cute.Tensor, dst_ptr: Int64,
        rows: Int32, cons_a_base0: Int32, cons_a_base1: Int32, cons_b_base: Int32,
        bar_full: Int32, bar_empty: Int32, step_k128: Int32,
    ) -> Int32:
        a_frag = cute.make_rmem_tensor((2, 4), Uint32)
        b0 = cute.make_rmem_tensor((2, 4), Uint32)
        b1 = cute.make_rmem_tensor((2, 4), Uint32)
        iacc = cute.make_rmem_tensor((2, 4, 4), Uint32)
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        row_base = m_block * Int32(64) + (cw >> Int32(1)) * Int32(32) + (lane >> Int32(2))
        col_q = nb64 * Int32(64) + (cw & Int32(1)) * Int32(32) + (lane & Int32(3)) * Int32(self.lane_cols)
        r_max = rows - Int32(1)
        r0_c = cute.make_rmem_tensor(2, Int32)
        r1_c = cute.make_rmem_tensor(2, Int32)
        for m_local in cutlass.range_constexpr(2):
            r0_c[m_local] = min(row_base + Int32(m_local * 16), r_max)
            r1_c[m_local] = min(row_base + Int32(m_local * 16 + 8), r_max)

        total.fill(Float32(0.0))
        magic = Uint32(A8_MAGIC_BITS)
        init_stage = (step_k128 & Int32(1)) * Int32(2)
        init_s_off = init_stage * Int32(_A8_P64_STAGE_BYTES)
        _mbar_wait_ticks(bar_full + init_stage * Int32(8), (step_k128 >> Int32(1)) & Int32(1))
        for m_local in cutlass.range_constexpr(2):
            a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3] = (
                ldmatrix_m8n8x4_b16_offset(cons_a_base0 + init_s_off, m_local * 1024)
            )
        b0[0, 0], b0[0, 1], b0[0, 2], b0[0, 3] = _ld_ring_v4_u32_offset(cons_b_base + init_s_off, 0)
        b0[1, 0], b0[1, 1], b0[1, 2], b0[1, 3] = _ld_ring_v4_u32_offset(cons_b_base + init_s_off, 512)

        kb = kb_start
        while kb < kb_end:
            pair_idx = step_k128 & Int32(1)
            cons_parity = (step_k128 >> Int32(1)) & Int32(1)
            iacc.fill(magic)
            for sub in cutlass.range_constexpr(2):
                stage = pair_idx * Int32(2) + Int32(sub)
                s_off = stage * Int32(_A8_P64_STAGE_BYTES)
                b1[0, 0], b1[0, 1], b1[0, 2], b1[0, 3] = _ld_ring_v4_u32_offset(cons_b_base + s_off, 2048)
                b1[1, 0], b1[1, 1], b1[1, 2], b1[1, 3] = _ld_ring_v4_u32_offset(cons_b_base + s_off, 2560)
                for m_local in cutlass.range_constexpr(2):
                    a0, a1, a2, a3 = a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3]
                    for j in cutlass.range_constexpr(2):
                        n0, n1 = 2 * j, 2 * j + 1
                        d0, d1, d2, d3 = imma_m16n8k32_s8(
                            iacc[m_local, n0, 0], iacc[m_local, n0, 1], iacc[m_local, n0, 2], iacc[m_local, n0, 3],
                            a0, a1, a2, a3, b0[j, 0], b0[j, 1],
                        )
                        iacc[m_local, n0, 0], iacc[m_local, n0, 1], iacc[m_local, n0, 2], iacc[m_local, n0, 3] = d0, d1, d2, d3
                        d0, d1, d2, d3 = imma_m16n8k32_s8(
                            iacc[m_local, n1, 0], iacc[m_local, n1, 1], iacc[m_local, n1, 2], iacc[m_local, n1, 3],
                            a0, a1, a2, a3, b0[j, 2], b0[j, 3],
                        )
                        iacc[m_local, n1, 0], iacc[m_local, n1, 1], iacc[m_local, n1, 2], iacc[m_local, n1, 3] = d0, d1, d2, d3
                    na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(cons_a_base1 + s_off, m_local * 1024)
                    a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3] = na0, na1, na2, na3
                if cutlass.const_expr(sub == 0):
                    n_stage = stage + Int32(1)
                    ns_off = n_stage * Int32(_A8_P64_STAGE_BYTES)
                    _mbar_wait_ticks(bar_full + n_stage * Int32(8), cons_parity)
                    b0[0, 0], b0[0, 1], b0[0, 2], b0[0, 3] = _ld_ring_v4_u32_offset(cons_b_base + ns_off, 0)
                    b0[1, 0], b0[1, 1], b0[1, 2], b0[1, 3] = _ld_ring_v4_u32_offset(cons_b_base + ns_off, 512)
                    for m_local in cutlass.range_constexpr(2):
                        a0, a1, a2, a3 = a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3]
                        for j in cutlass.range_constexpr(2):
                            n0, n1 = 2 * j, 2 * j + 1
                            d0, d1, d2, d3 = imma_m16n8k32_s8(
                                iacc[m_local, n0, 0], iacc[m_local, n0, 1], iacc[m_local, n0, 2], iacc[m_local, n0, 3],
                                a0, a1, a2, a3, b1[j, 0], b1[j, 1],
                            )
                            iacc[m_local, n0, 0], iacc[m_local, n0, 1], iacc[m_local, n0, 2], iacc[m_local, n0, 3] = d0, d1, d2, d3
                            d0, d1, d2, d3 = imma_m16n8k32_s8(
                                iacc[m_local, n1, 0], iacc[m_local, n1, 1], iacc[m_local, n1, 2], iacc[m_local, n1, 3],
                                a0, a1, a2, a3, b1[j, 2], b1[j, 3],
                            )
                            iacc[m_local, n1, 0], iacc[m_local, n1, 1], iacc[m_local, n1, 2], iacc[m_local, n1, 3] = d0, d1, d2, d3
                        na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(cons_a_base0 + ns_off, m_local * 1024)
                        a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3] = na0, na1, na2, na3
                    _mbar_arrive(bar_empty + stage * Int32(8))
                else:
                    if cutlass.const_expr(self.is_sm120):
                        asc_kb = asc_ptr + (kb.to(Int64) * rows.to(Int64)) * Int64(4)
                        sc_m = cute.make_rmem_tensor((2, 2), Float32)
                        for m_local in cutlass.range_constexpr(2):
                            sc_m[m_local, 0] = ld_global_nc_f32(asc_kb + r0_c[m_local].to(Int64) * Int64(4))
                            sc_m[m_local, 1] = ld_global_nc_f32(asc_kb + r1_c[m_local].to(Int64) * Int64(4))
                        for m_local in cutlass.range_constexpr(2):
                            a0, a1, a2, a3 = a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3]
                            d0, d1, d2, d3 = imma_m16n8k32_s8(
                                iacc[m_local, 0, 0], iacc[m_local, 0, 1], iacc[m_local, 0, 2], iacc[m_local, 0, 3],
                                a0, a1, a2, a3, b1[0, 0], b1[0, 1],
                            )
                            iacc[m_local, 0, 0], iacc[m_local, 0, 1], iacc[m_local, 0, 2], iacc[m_local, 0, 3] = d0, d1, d2, d3
                            d0, d1, d2, d3 = imma_m16n8k32_s8(
                                iacc[m_local, 1, 0], iacc[m_local, 1, 1], iacc[m_local, 1, 2], iacc[m_local, 1, 3],
                                a0, a1, a2, a3, b1[0, 2], b1[0, 3],
                            )
                            iacc[m_local, 1, 0], iacc[m_local, 1, 1], iacc[m_local, 1, 2], iacc[m_local, 1, 3] = d0, d1, d2, d3
                            d0, d1, d2, d3 = imma_m16n8k32_s8(
                                iacc[m_local, 2, 0], iacc[m_local, 2, 1], iacc[m_local, 2, 2], iacc[m_local, 2, 3],
                                a0, a1, a2, a3, b1[1, 0], b1[1, 1],
                            )
                            iacc[m_local, 2, 0], iacc[m_local, 2, 1], iacc[m_local, 2, 2], iacc[m_local, 2, 3] = d0, d1, d2, d3
                            s0, s1 = sc_m[m_local, 0], sc_m[m_local, 1]
                            for n in cutlass.range_constexpr(2):
                                total[m_local, n, 0] = a8_rescale(total[m_local, n, 0], iacc[m_local, n, 0], s0)
                                total[m_local, n, 1] = a8_rescale(total[m_local, n, 1], iacc[m_local, n, 1], s0)
                                total[m_local, n, 2] = a8_rescale(total[m_local, n, 2], iacc[m_local, n, 2], s1)
                                total[m_local, n, 3] = a8_rescale(total[m_local, n, 3], iacc[m_local, n, 3], s1)
                            d0, d1, d2, d3 = imma_m16n8k32_s8(
                                iacc[m_local, 3, 0], iacc[m_local, 3, 1], iacc[m_local, 3, 2], iacc[m_local, 3, 3],
                                a0, a1, a2, a3, b1[1, 2], b1[1, 3],
                            )
                            iacc[m_local, 3, 0], iacc[m_local, 3, 1], iacc[m_local, 3, 2], iacc[m_local, 3, 3] = d0, d1, d2, d3
                        _mbar_arrive(bar_empty + stage * Int32(8))
                        step_k128 += Int32(1)
                        if kb + Int32(1) < kb_end:
                            n_stage = (step_k128 & Int32(1)) * Int32(2)
                            ns_off = n_stage * Int32(_A8_P64_STAGE_BYTES)
                            _mbar_wait_ticks(bar_full + n_stage * Int32(8), (step_k128 >> Int32(1)) & Int32(1))
                            b0[0, 0], b0[0, 1], b0[0, 2], b0[0, 3] = _ld_ring_v4_u32_offset(cons_b_base + ns_off, 0)
                            b0[1, 0], b0[1, 1], b0[1, 2], b0[1, 3] = _ld_ring_v4_u32_offset(cons_b_base + ns_off, 512)
                            for m_local in cutlass.range_constexpr(2):
                                a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3] = (
                                    ldmatrix_m8n8x4_b16_offset(cons_a_base0 + ns_off, m_local * 1024)
                                )
                        for m_local in cutlass.range_constexpr(2):
                            s0, s1 = sc_m[m_local, 0], sc_m[m_local, 1]
                            for n_rel in cutlass.range_constexpr(2):
                                n = 2 + n_rel
                                total[m_local, n, 0] = a8_rescale(total[m_local, n, 0], iacc[m_local, n, 0], s0)
                                total[m_local, n, 1] = a8_rescale(total[m_local, n, 1], iacc[m_local, n, 1], s0)
                                total[m_local, n, 2] = a8_rescale(total[m_local, n, 2], iacc[m_local, n, 2], s1)
                                total[m_local, n, 3] = a8_rescale(total[m_local, n, 3], iacc[m_local, n, 3], s1)
                    else:
                        for m_local in cutlass.range_constexpr(2):
                            a0, a1, a2, a3 = a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3]
                            for j in cutlass.range_constexpr(2):
                                n0, n1 = 2 * j, 2 * j + 1
                                d0, d1, d2, d3 = imma_m16n8k32_s8(
                                    iacc[m_local, n0, 0], iacc[m_local, n0, 1], iacc[m_local, n0, 2], iacc[m_local, n0, 3],
                                    a0, a1, a2, a3, b1[j, 0], b1[j, 1],
                                )
                                iacc[m_local, n0, 0], iacc[m_local, n0, 1], iacc[m_local, n0, 2], iacc[m_local, n0, 3] = d0, d1, d2, d3
                                d0, d1, d2, d3 = imma_m16n8k32_s8(
                                    iacc[m_local, n1, 0], iacc[m_local, n1, 1], iacc[m_local, n1, 2], iacc[m_local, n1, 3],
                                    a0, a1, a2, a3, b1[j, 2], b1[j, 3],
                                )
                                iacc[m_local, n1, 0], iacc[m_local, n1, 1], iacc[m_local, n1, 2], iacc[m_local, n1, 3] = d0, d1, d2, d3
                        _mbar_arrive(bar_empty + stage * Int32(8))
                        step_k128 += Int32(1)
                        if kb + Int32(1) < kb_end:
                            n_stage = (step_k128 & Int32(1)) * Int32(2)
                            ns_off = n_stage * Int32(_A8_P64_STAGE_BYTES)
                            _mbar_wait_ticks(bar_full + n_stage * Int32(8), (step_k128 >> Int32(1)) & Int32(1))
                            b0[0, 0], b0[0, 1], b0[0, 2], b0[0, 3] = _ld_ring_v4_u32_offset(cons_b_base + ns_off, 0)
                            b0[1, 0], b0[1, 1], b0[1, 2], b0[1, 3] = _ld_ring_v4_u32_offset(cons_b_base + ns_off, 512)
                            for m_local in cutlass.range_constexpr(2):
                                a_frag[m_local, 0], a_frag[m_local, 1], a_frag[m_local, 2], a_frag[m_local, 3] = (
                                    ldmatrix_m8n8x4_b16_offset(cons_a_base0 + ns_off, m_local * 1024)
                                )
            if cutlass.const_expr(not self.is_sm120):
                asc_kb = asc_ptr + (kb.to(Int64) * rows.to(Int64)) * Int64(4)
                for m_local in cutlass.range_constexpr(2):
                    s0 = ld_global_nc_f32(asc_kb + r0_c[m_local].to(Int64) * Int64(4))
                    s1 = ld_global_nc_f32(asc_kb + r1_c[m_local].to(Int64) * Int64(4))
                    for n in cutlass.range_constexpr(4):
                        total[m_local, n, 0] = a8_rescale(total[m_local, n, 0], iacc[m_local, n, 0], s0)
                        total[m_local, n, 1] = a8_rescale(total[m_local, n, 1], iacc[m_local, n, 1], s0)
                        total[m_local, n, 2] = a8_rescale(total[m_local, n, 2], iacc[m_local, n, 2], s1)
                        total[m_local, n, 3] = a8_rescale(total[m_local, n, 3], iacc[m_local, n, 3], s1)
            kb += Int32(1)

        if cutlass.const_expr(to_partial):
            # Tile-indexed partial [tile_id, split_idx, 64, 64] FP32 (stride = 16384 B per split)
            # Physical columns: quad (h0 v0, h1 v0, h0 v1, h1 v1) of n16 tile j at 16j + 4c (plain8: MC's pairs).
            r_in = (cw >> Int32(1)) * Int32(32) + (lane >> Int32(2))
            c_in = (cw & Int32(1)) * Int32(32) + (lane & Int32(3)) * Int32(self.lane_cols)
            tile_base = (
                dst_ptr
                + ((tile_id * Int32(self.sk_splits) + split_idx).to(Int64) * Int64(64 * 64) + c_in.to(Int64)) * Int64(4)
            )
            for m_local in cutlass.range_constexpr(2):
                r0_l = r_in + Int32(m_local * 16)
                r1_l = r0_l + Int32(8)
                a0 = tile_base + r0_l.to(Int64) * Int64(64 * 4)
                a1 = tile_base + r1_l.to(Int64) * Int64(64 * 4)
                for j in cutlass.range_constexpr(2):
                    self._st4(a0, j * 64, total[m_local, 2 * j, 0], total[m_local, 2 * j + 1, 0],
                              total[m_local, 2 * j, 1], total[m_local, 2 * j + 1, 1], cs=False)
                    self._st4(a1, j * 64, total[m_local, 2 * j, 2], total[m_local, 2 * j + 1, 2],
                              total[m_local, 2 * j, 3], total[m_local, 2 * j + 1, 3], cs=False)
        else:
            sc = self._scale_quads(payload_t.iterator.toint(), col_q)
            out_col_base = dst_ptr + col_q.to(Int64) * Int64(4)
            for m_local in cutlass.range_constexpr(2):
                row0 = row_base + Int32(m_local * 16)
                row1 = row0 + Int32(8)
                if row0 < rows:
                    rb0 = ld_global_nc_f32(bias_ptr + row0.to(Int64) * Int64(4)) if cutlass.const_expr(self.row_bias) else Float32(0.0)
                    r0_addr = out_col_base + row0.to(Int64) * Int64(self.n * 4)
                    for j in cutlass.range_constexpr(2):
                        self._st4(
                            r0_addr, j * 64,
                            (total[m_local, 2 * j, 0] + rb0) * sc[j, 0],
                            (total[m_local, 2 * j + 1, 0] + rb0) * sc[j, 1],
                            (total[m_local, 2 * j, 1] + rb0) * sc[j, 2],
                            (total[m_local, 2 * j + 1, 1] + rb0) * sc[j, 3],
                        )
                if row1 < rows:
                    rb1 = ld_global_nc_f32(bias_ptr + row1.to(Int64) * Int64(4)) if cutlass.const_expr(self.row_bias) else Float32(0.0)
                    r1_addr = out_col_base + row1.to(Int64) * Int64(self.n * 4)
                    for j in cutlass.range_constexpr(2):
                        self._st4(
                            r1_addr, j * 64,
                            (total[m_local, 2 * j, 2] + rb1) * sc[j, 0],
                            (total[m_local, 2 * j + 1, 2] + rb1) * sc[j, 1],
                            (total[m_local, 2 * j, 3] + rb1) * sc[j, 2],
                            (total[m_local, 2 * j + 1, 3] + rb1) * sc[j, 3],
                        )
        return step_k128

    @cute.kernel
    def prefill_64_a8(
        self, scratch: cute.Tensor, payload: cute.Tensor, output: cute.Tensor,
        rows: Int32, group_m: Int32, prefix_128: Int32, m_main: Int32, swizzle_128: Int32,
        total_tasks: Int32,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._p64_storage())
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        bar_full = ring + Int32(_A8_P64_BAR_OFF)
        bar_empty = bar_full + Int32(8 * _A8_P64_STAGES)
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        if tid == Int32(0):
            for s in cutlass.range_constexpr(_A8_P64_STAGES):
                _mbar_init(bar_full + Int32(8 * s), Int32(128))
                _mbar_init(bar_empty + Int32(8 * s), Int32(128))
            _fence_mbar_init()
        cute.arch.sync_threads()
        m_tiles = (rows + Int32(63)) // Int32(64)
        n64 = Int32(self.n // 64)
        num_kb = Int32(self.k // 128)
        sc_base = scratch.iterator.toint()
        aq_ptr = sc_base + Int64(self.aq_off)
        asc_ptr = sc_base + Int64(self.asc_off)
        bias_ptr = sc_base + Int64(self.bias_off)
        step_k128 = Int32(0)
        if tid >= Int32(128):
            cute.arch.warpgroup_reg_dealloc(_A8_P64_PRODUCER_REGS)
            ptid = tid - Int32(128)
            pw = ptid >> Int32(5)
            lane = ptid & Int32(31)
            r_p = ptid >> Int32(2)
            c_p = ptid & Int32(3)
            smem_a_base = ring + r_p * Int32(64) + (c_p ^ ((r_p >> Int32(1)) & Int32(3))) * Int32(16)
            prod_b_base = ring + Int32(_A8_P64_A_STAGE_BYTES) + pw * Int32(512) + lane * Int32(16)
            payload_ptr = payload.iterator.toint()
            started = Int32(0)
            while task < total_tasks:
                m_block, nb64 = _p64_task_tile(
                    task, m_tiles, n64, group_m, prefix_128, m_main, swizzle_128,
                )
                step_k128, started = self._produce_64_a8_tile(
                    m_block, nb64, Int32(0), num_kb, aq_ptr, payload_ptr, rows, pw, lane, r_p, c_p,
                    smem_a_base, prod_b_base, bar_full, bar_empty, step_k128, started,
                )
                task += step
            if started > Int32(0):
                _cp_async_wait_n(0)
                last_stage = ((step_k128 - Int32(1)) & Int32(1)) * Int32(2) + Int32(1)
                _mbar_arrive(bar_full + last_stage * Int32(8))
        else:
            cute.arch.warpgroup_reg_alloc(_A8_P64_CONSUMER_REGS)
            lane = tid & Int32(31)
            cw = tid >> Int32(5)
            m_warp = cw >> Int32(1)
            n_warp = cw & Int32(1)
            r_m = lane & Int32(15)
            c_half = lane >> Int32(4)
            cons_a_base0 = ring + m_warp * Int32(2048) + r_m * Int32(64) + (c_half ^ ((r_m >> Int32(1)) & Int32(3))) * Int32(16)
            cons_a_base1 = cons_a_base0 ^ Int32(32)
            cons_b_base = ring + Int32(_A8_P64_A_STAGE_BYTES) + n_warp * Int32(1024) + lane * Int32(16)
            total = cute.make_rmem_tensor((2, 4, 4), Float32)
            output_ptr = output.iterator.toint()
            while task < total_tasks:
                m_block, nb64 = _p64_task_tile(
                    task, m_tiles, n64, group_m, prefix_128, m_main, swizzle_128,
                )
                step_k128 = self._consume_64_a8_tile(
                    total, tid, m_block, nb64, Int32(0), num_kb, False, Int32(0), Int32(0),
                    asc_ptr, bias_ptr, payload, output_ptr, rows,
                    cons_a_base0, cons_a_base1, cons_b_base, bar_full, bar_empty, step_k128,
                )
                task += step

    @cute.kernel
    def prefill_64_a8_splitk(
        self, scratch: cute.Tensor, payload: cute.Tensor,
        rows: Int32, group_m: Int32, prefix_128: Int32, m_main: Int32, swizzle_128: Int32,
        tile_count: Int32,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._p64_storage())
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        bar_full = ring + Int32(_A8_P64_BAR_OFF)
        bar_empty = bar_full + Int32(8 * _A8_P64_STAGES)
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        if tid == Int32(0):
            for s in cutlass.range_constexpr(_A8_P64_STAGES):
                _mbar_init(bar_full + Int32(8 * s), Int32(128))
                _mbar_init(bar_empty + Int32(8 * s), Int32(128))
            _fence_mbar_init()
        cute.arch.sync_threads()
        m_tiles = (rows + Int32(63)) // Int32(64)
        n64 = Int32(self.n // 64)
        num_kb = Int32(self.k // 128)
        total_tasks = tile_count * Int32(self.sk_splits)
        sc_base = scratch.iterator.toint()
        aq_ptr = sc_base + Int64(self.aq_off)
        asc_ptr = sc_base + Int64(self.asc_off)
        bias_ptr = sc_base + Int64(self.bias_off)
        part_ptr = sc_base + Int64(self.part_off)
        step_k128 = Int32(0)
        if tid >= Int32(128):
            cute.arch.warpgroup_reg_dealloc(_A8_P64_PRODUCER_REGS)
            ptid = tid - Int32(128)
            pw = ptid >> Int32(5)
            lane = ptid & Int32(31)
            r_p = ptid >> Int32(2)
            c_p = ptid & Int32(3)
            smem_a_base = ring + r_p * Int32(64) + (c_p ^ ((r_p >> Int32(1)) & Int32(3))) * Int32(16)
            prod_b_base = ring + Int32(_A8_P64_A_STAGE_BYTES) + pw * Int32(512) + lane * Int32(16)
            payload_ptr = payload.iterator.toint()
            started = Int32(0)
            while task < total_tasks:
                split_idx = task // tile_count
                tile_id = task - split_idx * tile_count
                kb_lo = (split_idx * num_kb) // Int32(self.sk_splits)
                kb_hi = ((split_idx + Int32(1)) * num_kb) // Int32(self.sk_splits)
                m_block, nb64 = _p64_task_tile(
                    tile_id, m_tiles, n64, group_m, prefix_128, m_main, swizzle_128,
                )
                step_k128, started = self._produce_64_a8_tile(
                    m_block, nb64, kb_lo, kb_hi, aq_ptr, payload_ptr, rows, pw, lane, r_p, c_p,
                    smem_a_base, prod_b_base, bar_full, bar_empty, step_k128, started,
                )
                task += step
            if started > Int32(0):
                _cp_async_wait_n(0)
                last_stage = ((step_k128 - Int32(1)) & Int32(1)) * Int32(2) + Int32(1)
                _mbar_arrive(bar_full + last_stage * Int32(8))
        else:
            cute.arch.warpgroup_reg_alloc(_A8_P64_CONSUMER_REGS)
            lane = tid & Int32(31)
            cw = tid >> Int32(5)
            m_warp = cw >> Int32(1)
            n_warp = cw & Int32(1)
            r_m = lane & Int32(15)
            c_half = lane >> Int32(4)
            cons_a_base0 = ring + m_warp * Int32(2048) + r_m * Int32(64) + (c_half ^ ((r_m >> Int32(1)) & Int32(3))) * Int32(16)
            cons_a_base1 = cons_a_base0 ^ Int32(32)
            cons_b_base = ring + Int32(_A8_P64_A_STAGE_BYTES) + n_warp * Int32(1024) + lane * Int32(16)
            total = cute.make_rmem_tensor((2, 4, 4), Float32)
            while task < total_tasks:
                split_idx = task // tile_count
                tile_id = task - split_idx * tile_count
                kb_lo = (split_idx * num_kb) // Int32(self.sk_splits)
                kb_hi = ((split_idx + Int32(1)) * num_kb) // Int32(self.sk_splits)
                m_block, nb64 = _p64_task_tile(
                    tile_id, m_tiles, n64, group_m, prefix_128, m_main, swizzle_128,
                )
                step_k128 = self._consume_64_a8_tile(
                    total, tid, m_block, nb64, kb_lo, kb_hi, True, tile_id, split_idx,
                    asc_ptr, bias_ptr, payload, part_ptr, rows,
                    cons_a_base0, cons_a_base1, cons_b_base, bar_full, bar_empty, step_k128,
                )
                task += step

    @cute.kernel
    def reduce_a8_splitk(
        self, scratch: cute.Tensor, payload: cute.Tensor, output: cute.Tensor,
        rows: Int32, group_m: Int32, prefix_128: Int32, m_main: Int32, swizzle_128: Int32,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        tile_id = Int32(cute.arch.block_idx()[0])
        m_tiles = (rows + Int32(63)) // Int32(64)
        n64 = Int32(self.n // 64)
        m_block, nb64 = _p64_task_tile(
            tile_id, m_tiles, n64, group_m, prefix_128, m_main, swizzle_128,
        )
        col_pair = tid & Int32(31)
        row_grp = tid >> Int32(5)
        col = nb64 * Int32(64) + col_pair * Int32(2)
        srow_ptr = payload.iterator.toint() + Int64(self.row_scale_offset)
        rs0, rs1 = load_srow_pair(srow_ptr, col, self.fitq_srow_bytes)
        unit = u32_as_f32(Uint32(self.output_unit_bits))
        sc0 = rs0 if cutlass.const_expr(self.fitq == FITQ_PLAIN8) else rs0 * unit
        sc1 = rs1 if cutlass.const_expr(self.fitq == FITQ_PLAIN8) else rs1 * unit
        sc_base = scratch.iterator.toint()
        bias_ptr = sc_base + Int64(self.bias_off)
        part_base = sc_base + Int64(self.part_off) + (tile_id * Int32(self.sk_splits)).to(Int64) * Int64(64 * 64 * 4)
        out_ptr = output.iterator.toint() + col.to(Int64) * Int64(4)
        for r_step in cutlass.range_constexpr(8):
            r_in = row_grp + Int32(r_step * 8)
            row = m_block * Int32(64) + r_in
            if row < rows:
                p_off = (r_in * Int32(64) + col_pair * Int32(2)).to(Int64) * Int64(4)
                acc0 = Float32(0.0)
                acc1 = Float32(0.0)
                for s in cutlass.range_constexpr(self.sk_splits):
                    v0, v1 = ld_global_v2_f32(part_base + Int64(s * 64 * 64 * 4) + p_off)
                    acc0 = acc0 + v0
                    acc1 = acc1 + v1
                rb = ld_global_nc_f32(bias_ptr + row.to(Int64) * Int64(4)) if cutlass.const_expr(self.row_bias) else Float32(0.0)
                _st_global_cs_v2_f32_offset(
                    out_ptr + row.to(Int64) * Int64(self.n * 4), 0,
                    (acc0 + rb) * sc0, (acc1 + rb) * sc1,
                )

    @cute.jit
    def _launch_gemm(
        self, payload: cute.Tensor, scratch: cute.Tensor, output: cute.Tensor,
        rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        if cutlass.const_expr(self.sm120_a8 is not None):
            self.sm120_a8.launch_gemm(payload, scratch, output, rows, cta_limit, stream)
        else:
            self._launch_gemm_portable(payload, scratch, output, rows, cta_limit, stream)

    @cute.jit
    def _launch_gemm_portable(
        self, payload: cute.Tensor, scratch: cute.Tensor, output: cute.Tensor,
        rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        sms = max(Int32(1), cta_limit // Int32(4))
        m128 = (rows + Int32(127)) // Int32(128)
        m_main = rows // Int32(128)
        m64 = (rows + Int32(63)) // Int32(64)
        n128 = Int32(self.n // 128)
        n64 = Int32(self.n // 64)
        tiles128 = m128 * n128
        tiles64 = m64 * n64
        gm64 = min(m64, Int32(8))
        use_sk_full = Int32(0)
        if cutlass.const_expr(self.sk_splits > 1):
            if sms > Int32(64):
                if tiles128 < sms and tiles64 < sms and tiles64 <= Int32(_A8_SK_MAX_TILES):
                    use_sk_full = Int32(1)
            else:
                if tiles128 < sms and tiles64 <= min(sms, Int32(_A8_SK_MAX_TILES)):
                    use_sk_full = Int32(1)
        if use_sk_full > Int32(0):
            self.prefill_64_a8_splitk(
                scratch, payload, rows, gm64, Int32(0), Int32(0), Int32(1), tiles64,
            ).launch(
                grid=(min(tiles64 * Int32(self.sk_splits), min(sms * Int32(2), cta_limit)), 1, 1),
                block=(256, 1, 1), min_blocks_per_mp=2, stream=stream,
            )
            self.reduce_a8_splitk(
                scratch, payload, output, rows, gm64, Int32(0), Int32(0), Int32(1),
            ).launch(
                grid=(tiles64, 1, 1), block=(256, 1, 1), stream=stream,
            )
        elif tiles128 < sms and tiles64 <= sms * Int32(2):
            self.prefill_64_a8(
                scratch, payload, output, rows, gm64, Int32(0), Int32(0), Int32(1), tiles64,
            ).launch(
                grid=(min(tiles64, min(sms * Int32(2), cta_limit)), 1, 1),
                block=(256, 1, 1), min_blocks_per_mp=2, stream=stream,
            )
        else:
            full_tiles = m_main * n128
            prefix_128 = (full_tiles // sms) * sms
            rem_full = full_tiles - prefix_128
            m_tail64 = m64 - m_main * Int32(2)
            need_q = rem_full * Int32(4) + m_tail64 * n64
            if (
                cutlass.const_expr(self.sk_splits > 1)
                and sms > Int32(64)
                and prefix_128 > Int32(0)
                and need_q > Int32(0)
                and need_q <= min(sms, Int32(_A8_SK_MAX_TILES))
            ):
                sw = Int32(4) if m_main >= Int32(4) else m_main
                self.prefill_128_a8(scratch, payload, output, rows, m_main, prefix_128, sw).launch(
                    grid=(min(prefix_128, min(sms, cta_limit)), 1, 1),
                    block=(_WS_CONSUMER_THREADS + _WS_PRODUCER_THREADS, 1, 1),
                    min_blocks_per_mp=1, stream=stream,
                )
                self.prefill_64_a8_splitk(
                    scratch, payload, rows, Int32(1), prefix_128, m_main, sw, need_q,
                ).launch(
                    grid=(min(need_q * Int32(self.sk_splits), min(sms * Int32(2), cta_limit)), 1, 1),
                    block=(256, 1, 1), min_blocks_per_mp=2, stream=stream,
                )
                self.reduce_a8_splitk(
                    scratch, payload, output, rows, Int32(1), prefix_128, m_main, sw,
                ).launch(
                    grid=(need_q, 1, 1), block=(256, 1, 1), stream=stream,
                )
            elif (
                prefix_128 > Int32(0)
                and need_q > Int32(0)
                and need_q <= sms * Int32(2)
                and rem_full * Int32(2) <= sms
            ):
                sw = Int32(4) if m_main >= Int32(4) else m_main
                self.prefill_128_a8(scratch, payload, output, rows, m_main, prefix_128, sw).launch(
                    grid=(min(prefix_128, min(sms, cta_limit)), 1, 1),
                    block=(_WS_CONSUMER_THREADS + _WS_PRODUCER_THREADS, 1, 1),
                    min_blocks_per_mp=1, stream=stream,
                )
                self.prefill_64_a8(
                    scratch, payload, output, rows, Int32(1), prefix_128, m_main, sw, need_q,
                ).launch(
                    grid=(min(need_q, min(sms * Int32(2), cta_limit)), 1, 1),
                    block=(256, 1, 1), min_blocks_per_mp=2, stream=stream,
                )
            else:
                sw = Int32(4) if m128 >= Int32(4) else m128
                self.prefill_128_a8(scratch, payload, output, rows, m128, tiles128, sw).launch(
                    grid=(min(tiles128, min(sms, cta_limit)), 1, 1),
                    block=(_WS_CONSUMER_THREADS + _WS_PRODUCER_THREADS, 1, 1),
                    min_blocks_per_mp=1, stream=stream,
                )

    @cute.jit
    def __call__(
        self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor,
        scratch: cute.Tensor, output: cute.Tensor,
        rows: Int32, rotation_id: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        if rows > Int32(0) and rows <= Int32(self.max_rows) and cta_limit > Int32(0):
            if cutlass.const_expr(self.sm120_a8 is not None):
                self.sm120_a8.launch_quantize(inputs, scales, scratch, rows, rotation_id, cta_limit, stream)
            else:
                sms = max(Int32(1), cta_limit // Int32(4))
                self.quantize_a8_k128(inputs, scales, scratch, rows, rotation_id).launch(
                    grid=(min(rows, sms * Int32(8)), 1, 1), block=(128, 1, 1), stream=stream,
                )
            self._launch_gemm(payload, scratch, output, rows, cta_limit, stream)

    @cute.jit
    def call_h128(
        self, x: cute.Tensor, suh: cute.Tensor, payload: cute.Tensor,
        scratch: cute.Tensor, output: cute.Tensor,
        rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        """Fused H128(x * suh) -> INT8 quantize + A8 IMMA GEMM (zero BF16 rotated round-trip)."""
        if rows > Int32(0) and rows <= Int32(self.max_rows) and cta_limit > Int32(0):
            if cutlass.const_expr(self.sm120_a8 is not None):
                self.sm120_a8.launch_h128_quantize(x, suh, scratch, rows, cta_limit, stream)
            else:
                sms = max(Int32(1), cta_limit // Int32(4))
                self.h128_quantize_a8_k128(x, suh, scratch, rows).launch(
                    grid=(min(rows, sms * Int32(8)), 1, 1), block=(128, 1, 1), stream=stream,
                )
            self._launch_gemm(payload, scratch, output, rows, cta_limit, stream)

    @cute.jit
    def call_h128_ingress(
        self, x: cute.Tensor, suh: cute.Tensor, scratch: cute.Tensor,
        rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        """Standalone fused H128(x * suh) -> INT8 quantize into shared A8 scratch."""
        if rows > Int32(0) and rows <= Int32(self.max_rows) and cta_limit > Int32(0):
            if cutlass.const_expr(self.sm120_a8 is not None):
                self.sm120_a8.launch_h128_quantize(x, suh, scratch, rows, cta_limit, stream)
            else:
                sms = max(Int32(1), cta_limit // Int32(4))
                self.h128_quantize_a8_k128(x, suh, scratch, rows).launch(
                    grid=(min(rows, sms * Int32(8)), 1, 1), block=(128, 1, 1), stream=stream,
                )

    @cute.jit
    def call_prequant(
        self, payload: cute.Tensor, scratch: cute.Tensor, output: cute.Tensor,
        rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        """A8 IMMA GEMM consuming pre-quantized scratch from ``call_h128_ingress``."""
        if rows > Int32(0) and rows <= Int32(self.max_rows) and cta_limit > Int32(0):
            self._launch_gemm(payload, scratch, output, rows, cta_limit, stream)
