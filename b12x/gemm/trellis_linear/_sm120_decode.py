"""Unified SM120 (RTX PRO 6000) high-roofline dense trellis decode engine.

Covers BF16 standalone projections (``N >= 512``, ``groups == 1``, non-compact-head)
across all three codebooks (``mcg``, ``mul1``, and FITQ 2.0 ``fitq_t4`` / ``fitq_q4k6`` /
``fitq_plain8``, read in the 2.0 tile order of :mod:`._fitq2`: option-C lanes, each lane's outputs
``4c .. 4c+3`` of an N16 tile stored as one quad; plain8's re-tile keeps contiguous n-halves and epilogues) and all three
compact bit-widths (``K4``, ``K6``, ``K8``) for both
exact and ``*d_live_rows`` decode (``rows = 1..64``).

Strictly gated on SM120 (``cc == (12, 0)``) via :func:`resolve_target_cc` so SM121
compiled objects and cubins remain 100% SHA256 byte-identical.

Architecture (Round 2):
- ``decode_n16_par``: single-barrier, all-warp parallel-reduction fused-split N16
  engine (``b_sub in (1, 2, 4)``) for ``M <= 8`` across ``splits <= 4`` (and
  ``wide_8k`` K6/K8), ``M16`` on ``qwen4_o`` / ``qwen4_qkv``, and M16-tiled
  ``M1..M64`` on ``qwen4_shared_gu``. Zero ``partial``/``reduce``, zero stack spills.
- ``decode_smem_m8``: double-buffered 4.5 KiB SMEM-A N64/CTA (``4 warps x N16``,
  1 barrier/K128, ``min_blocks_per_mp=4``, 16 warps/SM, 8-tile K128 prefetch,
  coalesced 128-bit A loads, optional ``serial_splits`` fusion for ``qwen_head``).
- ``decode_smem``: SMEM-A N64/N128 split-K decode (double-buffered 1 barrier/K128 for
  ``M16``/``M32`` at 4 CTAs/SM; double-buffered FITQ Q4K6 N64 split-K and otherwise
  single-buffered for ``M48``/``M64``) with top-level zero-inner-branch ``*d_live_rows`` dispatch and
  ``serial_splits`` fused mode for ``qwen_head`` (eliminating 64--256 MB ``partial``
  DRAM traffic and ``reduce`` launches).
- ``reduce_128`` / ``reduce_512``: vectorized 128-bit ascending split-K reduction with
  fused FITQ ``srow * unit`` epilogue.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    _f16x2_to_bf16x2,
    bf16_mma_m16n8k16_f32,
    ld_global_nc_v4_u32,
    ld_shared_u32,
    packed_dequant_trellis_mul1_k4_bw_aw_to_half2x4,
    packed_dequant_trellis_mul1_k5_v1_to_half2x4,
    packed_dequant_trellis_mul1_k5_v2_to_half2x4,
    packed_dequant_trellis_mul1_to_half2x4,
    packed_dequant_trellis_stream_to_half2x4,
    packed_dequant_trellis_to_half2x4,
    shared_ptr_to_u32,
    st_global_v2_f32,
    st_global_v4_f32,
    st_shared_v4_u32,
    u32_as_f32,
    weight_stream_policy,
)
from b12x.moe._shared.kernels.w4a16._helpers import _side_value

from ._fitq_srow import load_srow_pair, load_srow_quad
from ._fitq import (
    FITQ_BITS, FITQ_Q4K6,
    FITQ_OUTPUT_UNIT_BITS,
    FITQ_PLAIN8,
    FITQ_T4,
    fitq_plain8_to_bf16x2x4,
    is_fitq,
)
from ._fitq2 import (
    fitq2_lane_consts,
    fitq2_lane_word_offsets,
    fitq2_lane_xchg_offset,
    fitq2_split_decode,
    fitq2_split_decode_xchg,
)
from ._fitq_decode import _ld_l2_u32_off_pf
from ._native import (
    _dequant_k8_words_to_half2x4,
    _k6_align_shfl,
    _k8_shfl_prev_pure,
    _kernel_rows,
    _ld_l2_v2_off_pf,
    _ld_l2_v4_off_pf,
    add_rn_f32,
    fma_rn_f32,
    ld_global_nc_u32_offset,
    ld_shared_v2_f32_offset,
    st_shared_v2_f32_offset,
)
from ._prefill_wide import _k4_shfl_wb


def resolve_target_cc() -> tuple[int, int]:
    """Return active AOT or CUDA ``(major, minor)`` without initializing CUDA during CPU export."""
    from b12x._lib.aot_target import active_target

    target = active_target()
    if target is not None:
        return (int(target.major), int(target.minor))
    import torch

    if torch.cuda.is_available():
        return tuple(int(x) for x in torch.cuda.get_device_capability(torch.cuda.current_device()))
    return (12, 0)


def supports_sm120_decode(g: dict) -> bool:
    """True when ``g`` should use :class:`Sm120Decode` on SM120."""
    if resolve_target_cc() != (12, 0):
        return False
    if g.get("groups", 1) != 1:
        return False
    if g.get("input_dtype", "f16") != "bf16":
        return False
    if g.get("compact_head_shard", False):
        return False
    k = int(g["input_features"])
    n = int(g["output_features"])
    bits = int(g["bits"])
    cb = g["codebook"]
    if (
        k == 4608
        and n == 201088
        and bits in (6, 8)
        and cb == "mcg"
        and int(g["sharded_side"]) == 1
    ):
        return False
    if bits not in (4, 6, 8) and not (bits == 5 and cb == "mul1"):
        return False
    if cb not in ("mcg", "mul1", FITQ_T4, FITQ_Q4K6, FITQ_PLAIN8):
        return False
    if is_fitq(cb) and bits != FITQ_BITS[cb]:
        return False
    if n < 512 or n % 128 != 0 or k < 128 or k % 128 != 0:
        return False
    return True


@dsl_user_op
def _ld_l1_u32_off_pf(
    addr: Int64, offset: cutlass.Constexpr, policy: Uint64, *, loc=None, ip=None
) -> Uint32:
    """32-bit L1-cached global load with L2 cache hint and 256B prefetch.

    Used by K5 ``v1`` in SMEM-A / unfused decode kernels where L1 is free to
    coalesce adjacent lanes' overlapping 4-byte ring words without extra L2 traffic.
    """
    off = int(offset)
    addr_op = f"[$1 + {off}]" if off else "[$1]"
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip), Uint64(policy).ir_value(loc=loc, ip=ip)],
            f"ld.global.nc.L2::cache_hint.L2::256B.u32 $0, {addr_op}, $2;",
            "=r,l,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_l2_v2_off_pf_pred(
    addr: Int64, offset: cutlass.Constexpr, policy: Uint64, pred: Int32, *, loc=None, ip=None
):
    """Predicated 64-bit L1-bypass global load with L2 256B prefetch (zero when pred == 0)."""
    off = int(offset)
    addr_op = f"[$2 + {off}]" if off else "[$2]"
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint64(policy).ir_value(loc=loc, ip=ip),
            Int32(pred).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred p; "
        "mov.u32 $0, 0; mov.u32 $1, 0; "
        "setp.ne.s32 p, $4, 0; "
        f"@p ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {{$0, $1}}, {addr_op}, $3; }}",
        "=&r,=&r,l,l,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


def _sm120_route_for_shape(k: int, n: int, splits: int, bits: int, is_fitq_cb: bool):
    """Return 5 route specs for decode buckets ``(M8, M16, M32, M48, M64)`` on SM120 (188 SMs).

    Route descriptors:
      ("n16_par", b_sub, tile_m16)                  - Fused-split N16/CTA, 1-barrier all-warp reduce
      ("n16_unfused", b_sub)                        - Unfused N16/CTA direct-L1 + reduce
      ("smem_m8", n_warps, n16_pw, serial_splits)   - Double-buffered 4.5 KiB SMEM-A N64 for M <= 8
      ("smem", n_warps, n16_pw, serial_splits)      - SMEM-A N64/N128 for M 9..64
    """
    if splits == 1:
        r = ("n16_par", 4, True)
        return (r, r, r, r, r)

    if splits == 2:
        if n <= 1536:
            # qwen4_shared_gu (2048x1024): M16-tiled fused N16 (8 warps/CTA, 1 barrier).
            r = ("n16_par", 4, True)
            return (r, r, r, r, r)
        if n <= 6144:
            # qwen4_qkv (2048x6144): fused N16 (b_sub=4, 1 barrier) at M8/M16, SMEM N64 at M32..M64.
            return (
                ("n16_par", 4, False),
                ("n16_par", 4, True),
                ("smem", 4, 1, False),
                ("smem", 4, 1, False),
                ("smem", 4, 1, False),
            )
        if n <= 12288:
            # qwen4_gdn_8k (512 tiles), qwen4_qkv_9k (576 tiles), qwen4_gdn_in (640 tiles):
            # Single-wave fused N16 (b_sub=2, 4 warps/CTA -> 752 CTAs/wave, 1 barrier, 0 reduce)
            # at M8 (and M16 for non-FITQ); FITQ M16 uses double-buffered SMEM N64 to avoid
            # FITQ register-pressure occupancy drops on 640-tile M16 fused waves.
            m16_route = ("smem", 4, 1, False) if is_fitq_cb else ("n16_par", 2, True)
            return (
                ("n16_par", 2, False),
                m16_route,
                ("smem", 4, 1, False),
                ("smem", 4, 1, False),
                ("smem", 4, 1, False),
            )
        # Huge N (qwen_head 2048x248320, 3880 N64 tiles): serial-split fused N64 (0 partial/reduce!).
        return (
            ("smem_m8", 4, 1, True),
            ("smem", 4, 1, True),
            ("smem", 4, 1, True),
            ("smem", 4, 1, True),
            ("smem", 4, 1, True),
        )

    if splits <= 4:
        fitq_k6 = is_fitq_cb and bits == 6
        if n <= 1536:
            # FITQ K6: 16 warps/CTA take 10-25% less time than 8 at M1..M16, and at most 2.5% more at M64.
            r = ("n16_par", 4 if fitq_k6 else 2, True)
            return (r, r, r, r, r)
        # qwen4_o (4096x2048, splits=4): 16 warps/CTA fused N16 (b_sub=4, 1 barrier) at M8/M16
        # (12-16 us, beating Base & Astra), SMEM N64 at M32..M64 (18-25 us, zero spill).
        # FITQ K6 from N=4096: SMEM N64 already at M16, as at splits=2 (15-33% less time at M9..M16).
        return (
            ("n16_par", 4, False),
            ("smem", 4, 1, False) if fitq_k6 and n >= 4096 else ("n16_par", 4, True),
            ("smem", 4, 1, False),
            ("smem", 4, 1, False),
            ("smem", 4, 1, False),
        )

    if bits == 5 and not is_fitq_cb and splits == 5 and n <= 4096:
        # V4.1 K=5120 (splits=5) MUL1 dense projections: fused 10-warp N16 (b_sub=2, zero reduce)
        # wins across M1..M8 for N > 512 (and M16..M32/M64 on narrower N), while N=512 uses
        # unfused N16 at M1..M8 for 5x SM occupancy (160 vs 32 CTAs).
        if n <= 512:
            r_hi = ("n16_par", 2, True)
            return (("n16_unfused", 2), r_hi, r_hi, r_hi, r_hi)
        if n <= 1536:
            return (
                ("n16_par", 2, False),
                ("n16_par", 2, True),
                ("n16_par", 2, True),
                ("smem", 4, 1, False),
                ("smem", 4, 1, False),
            )
        if n <= 2560:
            return (
                ("n16_par", 2, False),
                ("n16_par", 2, True),
                ("smem", 4, 1, False),
                ("smem", 4, 1, False),
                ("smem", 4, 1, False),
            )
        return (
            ("n16_par", 2, False),
            ("smem", 4, 1, False),
            ("smem", 4, 1, False),
            ("smem", 4, 1, False),
            ("smem", 4, 1, False),
        )

    # Wide MC shapes (splits >= 5: step5_tp2_o, ergo_width, wide_6k, kimi_7k6k, wide_6k12k, wide_8k, step_12k):
    # - M8:
    #   * step5_tp2_o (256 N16, splits=6) & ergo_width (256 N16, splits=8): single-wave fused N16
    #     (b_sub=1, 6-8 warps/CTA, 256 <= 376 CTAs/wave, zero reduce).
    #   * step_12k (768 N64 > 752), wide_8k (1024 > 752), wide_6k12k (1152 > 752): double-buffered
    #     SMEM-A N128 (n16_pw=2, 384/512/576 <= 752 CTAs/wave at 4 CTAs/SM -> single wave!).
    #   * wide_6k (576 <= 752), kimi_7k6k (672 <= 752): double-buffered SMEM-A N64 (1 wave).
    # - M16/M32: N128/CTA (4 warps x N32) only when n128_tiles in [280, 544] (wide_6k=288,
    #   step_12k=384, wide_8k=512); excludes ergo_width=256 (1.36-wave cliff) and MUL1 K5
    #   (N64 L1-coalesced v1 wins 3-10% over N128 on 8192->5120).
    n64_tiles = (n // 64) * splits
    n128_tiles = (n // 128) * splits
    mid_n16_pw = 2 if (280 <= n128_tiles <= 544 and not (bits == 5 and not is_fitq_cb)) else 1
    if n64_tiles > 752 and not (bits == 6 and not is_fitq_cb):
        m8_route = ("smem_m8", 4, 2, False)
    elif n64_tiles >= 384:
        m8_route = ("smem_m8", 4, 1, False)
    else:
        m8_route = ("n16_unfused", 2 if splits <= 8 else 1)
    return (
        m8_route,
        ("smem", 4, mid_n16_pw, False),
        ("smem", 4, mid_n16_pw, False),
        ("smem", 4, 1, False),
        ("smem", 4, 1, False),
    )


class Sm120Decode:
    """Unified SM120 high-roofline decode kernels for MCG, MUL1 (K4/K5/K6/K8), and FITQ 2.0."""

    def __init__(self, g: dict, routes=None, *, k6_v2: bool | None = None, k5_v2: bool | None = None):
        self.k = int(g["input_features"])
        self.n = int(g["output_features"])
        self.bits = int(g["bits"])
        self.codebook = str(g["codebook"])
        self.mul1 = self.codebook == "mul1"
        self.fitq = self.codebook if is_fitq(self.codebook) else None
        self.splits = int(g["splits"])
        self.input_units = int(g["sharded_side"]) == 2
        self.tile_bytes = 32 * self.bits
        self.k16_byte_stride = 8 * self.tile_bytes
        self.row_scale_offset = self.k * self.n * self.bits // 8
        self.output_unit_bits = FITQ_OUTPUT_UNIT_BITS[self.fitq] if self.fitq is not None else 0
        self.needs_u1 = not (self.bits == 4 and self.fitq is None)
        # FITQ 2.0 split codes: a lane's tile words are (c0, c1) from ``_load_tile_words`` plus the fine pair
        # (f0, f1) from ``_load_fine_words`` (FITQ only; MCG/MUL1 keep their (u0, u1) words).
        self.fitq_split = self.fitq in (FITQ_T4, FITQ_Q4K6)
        # FITQ 2.0 quad epilogue (fq4 / fq6): the lane's outputs 4c .. 4c+3. plain8's loader re-tile keeps contiguous
        # n-halves (byte 8l + 4h + v is output 8h + g), so plain8 uses paired epilogues and split reduces.
        self.fitq_quad = self.fitq_split
        # FITQ 2.0 fq6 tiles: lane pairs share their four words (one 8-byte load each, even lanes the coarse pair,
        # odd lanes the fine pair, swapped by two shuffles at decode), so the word buffers hold two words per lane.
        self.fitq_fine_buf = False
        # fq4 (loader word order [C2g, C2g+1, F2g, F2g+1] per lane group): one 16-byte load per lane gives all four
        # words, no exchange; four registers per buffered tile.
        self.fitq_chunk = self.fitq == FITQ_T4
        if self.fitq_chunk:
            self.fitq_fine_buf = True
        # Auto: True for MCG/MUL1 K6 on N16/N64 (24-lane LDG.E.64 wins 7-18%) and
        # MUL1 K5 in decode_n16_par (20-lane LDG.E.64, except active==0 & warps>=12);
        # False for K5 SMEM-A / unfused kernels (N64/N128/N16-unfused) and N128; never for FITQ (2.0 tiles
        # have no shuffle-redistributed K6 staging).
        if k6_v2 and self.fitq is not None:
            raise ValueError(f"k6_v2 staging does not apply to FITQ 2.0 tiles ({self.codebook})")
        self.k6_v2_override = k6_v2
        self.k5_v2_override = k5_v2
        self.routes = (
            tuple(routes)
            if routes is not None
            else _sm120_route_for_shape(self.k, self.n, self.splits, self.bits, self.fitq is not None)
        )

    def _use_k6_v2(self, n16_pw: int = 1) -> bool:
        if self.bits != 6 or self.fitq is not None:
            return False
        if self.k6_v2_override is not None:
            return bool(self.k6_v2_override)
        return n16_pw == 1

    def _use_k5_v2(self, *, is_n16_par: bool, active: int = 1, warps: int = 4) -> bool:
        """Select 20-lane ``LDG.E.64`` (v2) vs L1-coalesced 32-lane ``2x LDG.E.32`` (v1) for MUL1 K5.

        ``decode_n16_par`` reads activations directly from L1, so ``v2`` (``L1::no_allocate``)
        avoids L1 thrash and wins 11-29% except when ``active == 0 and warps >= 12`` (where
        ``v1`` drops REG 96->80 and doubles occupancy to 2 CTAs/SM). SMEM-A and unfused kernels
        stage activations in SMEM, leaving L1 free to coalesce ``v1`` with 3x fewer shuffles.
        """
        if self.bits != 5:
            return False
        if self.k5_v2_override is not None:
            return bool(self.k5_v2_override)
        if is_n16_par:
            return not (active == 0 and warps >= 12)
        return False

    def _smem_f32_storage(self, num_f32: int):
        class Storage:
            pass

        Storage.__annotations__ = {
            "smem": cute.struct.Align[cute.struct.MemRange[Float32, max(16, num_f32)], 16],
        }
        return cute.struct(Storage)

    def _a_storage(self, m_rows: int, stages: int = 1, extra_f32: int = 0, min_x_u32: int = 0):
        class Storage:
            pass

        x_u32 = max(stages * 16 * (m_rows + 1) * 4, min_x_u32)
        ann = {
            "x": cute.struct.Align[cute.struct.MemRange[Uint32, x_u32], 16],
        }
        if extra_f32 > 0:
            ann["grand"] = cute.struct.Align[cute.struct.MemRange[Float32, extra_f32], 16]
        Storage.__annotations__ = ann
        return cute.struct(Storage)

    @cute.jit
    def _lane_w_bases(self, payload_ptr: Int64, lane: Int32, use_k6_v2: cutlass.Constexpr):
        if cutlass.const_expr(use_k6_v2):
            b = payload_ptr + lane.to(Int64) * Int64(8)
            return b, b
        if cutlass.const_expr(self.fitq is not None):
            # FITQ 2.0 staged tile: plain8 lane bytes; fq4 the lane's 16-byte chunk; fq6 the lane pair's shared
            # 8-byte load.
            if cutlass.const_expr(self.fitq != FITQ_PLAIN8 and not self.fitq_fine_buf):
                b = payload_ptr + fitq2_lane_xchg_offset(lane, self.fitq).to(Int64)
                return b, b
            b = payload_ptr + fitq2_lane_word_offsets(lane, self.fitq)[0].to(Int64)
            return b, b
        if cutlass.const_expr(self.bits == 4):
            b = payload_ptr + lane.to(Int64) * Int64(4)
            return b, b
        if cutlass.const_expr(self.bits == 5):
            b = payload_ptr + ((lane + (lane >> Int32(2))) * Int32(4)).to(Int64)
            return b, b + Int64(4)
        if cutlass.const_expr(self.bits == 6):
            b = payload_ptr + (((lane >> Int32(1)) * Int32(3) + (lane & Int32(1))) * Int32(4)).to(Int64)
            return b, b + Int64(4)
        b = payload_ptr + lane.to(Int64) * Int64(8)
        return b, b

    @cute.jit
    def _load_tile_words(
        self, w_kb: Int64, w_kb_f: Int64, byte_off: cutlass.Constexpr, policy: Uint64,
        lane_lt24: Int32, use_k6_v2: cutlass.Constexpr,
    ):
        if cutlass.const_expr(use_k6_v2):
            return _ld_l2_v2_off_pf_pred(w_kb, byte_off, policy, lane_lt24)
        if cutlass.const_expr(not self.needs_u1):
            return _ld_l2_u32_off_pf(w_kb, byte_off, policy), Uint32(0)
        if cutlass.const_expr(self.fitq_chunk):
            # fq4: (c0, c1, f0, f1), one 16-byte load (``_load_fine_words`` passes the fine pair on).
            return _ld_l2_v4_off_pf(w_kb, byte_off, policy)
        if cutlass.const_expr(self.bits == 8 or self.fitq_split):
            # FITQ split codes: the coarse pair (c0, c1); the fine pair comes from ``_load_fine_words``.
            return _ld_l2_v2_off_pf(w_kb, byte_off, policy)
        if cutlass.const_expr(self.bits == 5):
            return (
                _ld_l1_u32_off_pf(w_kb, byte_off, policy),
                _ld_l1_u32_off_pf(w_kb_f, byte_off, policy),
            )
        return (
            _ld_l2_u32_off_pf(w_kb, byte_off, policy),
            _ld_l2_u32_off_pf(w_kb_f, byte_off, policy),
        )

    @cute.jit
    def _load_fine_words(self, w_kb_f: Int64, byte_off: cutlass.Constexpr, policy: Uint64, words=None):
        """FITQ 2.0 split codes: the lane's fine pair ``(f0, f1)`` of one tile (one 8-byte load; fq4: from the
        ``_load_tile_words`` result ``words``)."""
        if cutlass.const_expr(self.fitq_chunk):
            return words[2], words[3]
        return _ld_l2_v2_off_pf(w_kb_f, byte_off, policy)

    @cute.jit
    def _lane_consts(self, lane: Int32, use_k6_v2: cutlass.Constexpr):
        if cutlass.const_expr(self.bits == 5):
            prev_lane = (lane + Int32(31)) & Int32(31)
            lane_r = lane & Int32(3)
            shift = (Int32(3) - lane_r) << Int32(3)
            k0_0 = k1_0 = k0_1 = k1_1 = Uint32(0)
            sh0 = sh1 = fsh = Int32(0)
            lane_lt24 = (lane < Int32(20)).to(Int32)
            p_mod3_eq0 = idx_c = Int32(0)
            if cutlass.const_expr(use_k6_v2):
                q = lane >> Int32(2)
                idx_mid = q * Int32(5) + lane_r
                idx_lo = idx_mid + Int32(1)
                sel_bit = idx_mid & Int32(1)
                q_odd = q & Int32(1)
                idx_a = cutlass.select_(sel_bit != Int32(0), idx_lo, idx_mid) >> Int32(1)
                idx_b = cutlass.select_(sel_bit != Int32(0), idx_mid, idx_lo) >> Int32(1)
                sel_flag = (q_odd << Int32(1)) | sel_bit
            else:
                idx_a = idx_b = Int32(0)
                sel_flag = (lane_r == Int32(0)).to(Int32)
            return (
                prev_lane, shift, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
                lane_lt24, p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag,
            )
        prev_lane = (lane + Int32(31)) & Int32(31)
        shift = ((lane & Int32(1)) ^ Int32(1)) << Int32(4)
        if cutlass.const_expr(self.fitq_split):
            # FITQ 2.0 consts (prev_lane, k0, k1, sck, sh, fsh) in the shared slots: k0_0 = k0, k1_0 = k1,
            # k0_1 = sck (fq6 only), sh0 = sh (see ``_fitq2_consts``).
            prev_lane, k0_0, k1_0, sck, sh0, fsh = fitq2_lane_consts(lane, self.fitq)
            k0_1 = sck if cutlass.const_expr(self.fitq == FITQ_Q4K6) else Uint32(0)
            k1_1 = Uint32(0)
            sh1 = Int32(0)
        else:
            k0_0 = k1_0 = k0_1 = k1_1 = Uint32(0)
            sh0 = sh1 = fsh = Int32(0)
        lane_lt24 = (lane < Int32(24)).to(Int32)
        if cutlass.const_expr(use_k6_v2):
            k4 = lane >> Int32(2)
            r4 = lane & Int32(3)
            p_mod3_eq0 = Int32(0)
            idx_a = k4 * Int32(3) + cutlass.select_(
                r4 == Int32(0), Int32(0), cutlass.select_(r4 == Int32(1), Int32(1), Int32(2))
            )
            idx_b = k4 * Int32(3) + cutlass.select_(
                r4 <= Int32(1), Int32(0), cutlass.select_(r4 == Int32(2), Int32(1), Int32(2))
            )
            idx_c = Int32(0)
            sel_flag = (r4 == Int32(1) or r4 == Int32(2)).to(Int32)
        else:
            p_mod3_eq0 = idx_a = idx_b = idx_c = sel_flag = Int32(0)
        return (
            prev_lane, shift, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
            lane_lt24, p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag,
        )

    @cute.jit
    def _decode_words_bf16(
        self, u0: Uint32, u1: Uint32, prev_lane: Int32, shift: Int32,
        k0_0: Uint32, k1_0: Uint32, k0_1: Uint32, k1_1: Uint32, sh0: Int32, sh1: Int32, fsh: Int32,
        p_mod3_eq0: Int32, idx_a: Int32, idx_b: Int32, idx_c: Int32, sel_flag: Int32,
        use_k6_v2: cutlass.Constexpr, fine=None,
    ):
        """BF16 B pairs ``(half 0 b0, half 0 b1, half 1 b0, half 1 b1)`` of one tile. FITQ split codes take
        ``u0, u1`` = the coarse pair and ``fine`` = the fine pair ``(f0, f1)`` (2.0 order, n-half ``h`` column
        ``j`` = output ``2j + h``)."""
        if cutlass.const_expr(self.fitq is not None):
            if cutlass.const_expr(self.fitq == FITQ_PLAIN8):
                return fitq_plain8_to_bf16x2x4(u0, u1)
            consts = self._fitq2_consts(prev_lane, k0_0, k1_0, k0_1, sh0, fsh)
            if cutlass.const_expr(not self.fitq_fine_buf):
                return fitq2_split_decode_xchg(u0, u1, consts, self.fitq, "bf16")
            return fitq2_split_decode(u0, u1, fine[0], fine[1], consts, self.fitq, "bf16")
        if cutlass.const_expr(self.bits == 4):
            if cutlass.const_expr(self.mul1):
                aw = _k8_shfl_prev_pure(u0, prev_lane)
                h0, h1, h2, h3 = packed_dequant_trellis_mul1_k4_bw_aw_to_half2x4(u0, aw)
            else:
                wb = _k4_shfl_wb(u0, prev_lane)
                h0, h1, h2, h3 = packed_dequant_trellis_to_half2x4(u0, wb, 4)
        elif cutlass.const_expr(self.bits == 5):
            if cutlass.const_expr(use_k6_v2):
                h0, h1, h2, h3 = packed_dequant_trellis_mul1_k5_v2_to_half2x4(
                    u0, u1, idx_a, idx_b, prev_lane, shift, sel_flag
                )
            else:
                h0, h1, h2, h3 = packed_dequant_trellis_mul1_k5_v1_to_half2x4(
                    u0, u1, prev_lane, shift, sel_flag
                )
        elif cutlass.const_expr(self.bits == 6):
            if cutlass.const_expr(use_k6_v2):
                ev = _k8_shfl_prev_pure(u0, idx_a)
                od = _k8_shfl_prev_pure(u1, idx_b)
                w0 = cutlass.select_(sel_flag != Int32(0), od, ev)
                w1 = cutlass.select_(sel_flag != Int32(0), ev, od)
                lo, hi = _k6_align_shfl(w0, w1, prev_lane, shift)
            else:
                lo, hi = _k6_align_shfl(u0, u1, prev_lane, shift)
            if cutlass.const_expr(self.mul1):
                h0, h1, h2, h3 = packed_dequant_trellis_mul1_to_half2x4(lo, hi, 6)
            else:
                h0, h1, h2, h3 = packed_dequant_trellis_stream_to_half2x4(lo, hi, 6)
        else:
            z0 = _k8_shfl_prev_pure(u1, prev_lane)
            h0, h1, h2, h3 = _dequant_k8_words_to_half2x4(z0, u0, u1, self.mul1)
        return (
            _f16x2_to_bf16x2(h0),
            _f16x2_to_bf16x2(h1),
            _f16x2_to_bf16x2(h2),
            _f16x2_to_bf16x2(h3),
        )

    def _fitq2_consts(self, prev_lane, k0_0, k1_0, k0_1, sh0, fsh):
        """The ``fitq2_lane_consts`` tuple from the slots ``_lane_consts`` stored it in."""
        return prev_lane, k0_0, k1_0, (k0_1 if self.fitq == FITQ_Q4K6 else None), sh0, fsh

    @cute.jit
    def _load_srow_pair(self, payload_ptr: Int64, col_base: Int32):
        sc = cute.make_rmem_tensor((2, 2), Float32)
        if cutlass.const_expr(self.fitq is not None):
            srow_ptr = payload_ptr + Int64(self.row_scale_offset)
            unit = u32_as_f32(Uint32(self.output_unit_bits))
            for n in cutlass.range_constexpr(2):
                rs0, rs1 = load_srow_pair(srow_ptr, (col_base + Int32(n * 8)))
                sc[n, 0], sc[n, 1] = (
                    (rs0, rs1)
                    if cutlass.const_expr(self.fitq == FITQ_PLAIN8)
                    else (rs0 * unit, rs1 * unit)
                )
        return sc

    @cute.jit
    def _scale_quad(self, payload_ptr: Int64, col: Int32):
        """FITQ output factors of physical outputs ``col .. col+3``: ``fp32(srow) * unit`` (plain8: ``fp32(srow)``)."""
        rs = load_srow_quad(payload_ptr + Int64(self.row_scale_offset), col)
        if cutlass.const_expr(self.fitq == FITQ_PLAIN8):
            return rs
        unit = u32_as_f32(Uint32(self.output_unit_bits))
        return rs[0] * unit, rs[1] * unit, rs[2] * unit, rs[3] * unit

    # ------------------------------------------------------------------ #
    # 1. Single-barrier all-warp parallel-reduce fused-split N16 engine
    # ------------------------------------------------------------------ #

    @cute.jit
    def _n16_par_reduce_m8(
        self, tid: Int32, warps: cutlass.Constexpr, stride: cutlass.Constexpr,
        blocks_per_sub: cutlass.Constexpr, n16_global: Int32, rows: Int32,
        smem_base: Int32, scales_ptr: Int64, payload_ptr: Int64, output_ptr: Int64,
    ):
        if cutlass.const_expr(self.fitq_quad):
            self._n16_par_reduce_fitq2(
                tid, warps, stride, blocks_per_sub, n16_global, Int32(0), rows,
                smem_base, scales_ptr, payload_ptr, output_ptr, 32, 512,
            )
        else:
            srow_ptr = payload_ptr + Int64(self.row_scale_offset)
            unit = u32_as_f32(Uint32(self.output_unit_bits))
            pair = tid
            while pair < Int32(64):
                n_half = pair >> Int32(5)
                p_lane = pair & Int32(31)
                r = p_lane >> Int32(2)
                if r < rows:
                    col = n16_global * Int32(16) + n_half * Int32(8) + (p_lane & Int32(3)) * Int32(2)
                    src = smem_base + pair * Int32(8)
                    s0, s1 = Float32(0.0), Float32(0.0)
                    for sp in cutlass.range_constexpr(self.splits):
                        v0, v1 = ld_shared_v2_f32_offset(src, sp * stride * 512)
                        if cutlass.const_expr(stride > 1):
                            for j in cutlass.range_constexpr(blocks_per_sub, 8):
                                if cutlass.const_expr(sp * 8 + j < self.k // 128):
                                    f0, f1 = ld_shared_v2_f32_offset(src, (sp * stride + j) * 512)
                                    sc_j = _side_value(scales_ptr, Int32(sp * 8 + j))
                                    v0 = fma_rn_f32(f0, sc_j, v0)
                                    v1 = fma_rn_f32(f1, sc_j, v1)
                        s0 = add_rn_f32(s0, v0)
                        s1 = add_rn_f32(s1, v1)
                    if cutlass.const_expr(self.fitq is not None):
                        rs0, rs1 = load_srow_pair(srow_ptr, col)
                        if cutlass.const_expr(self.fitq != FITQ_PLAIN8):
                            rs0, rs1 = rs0 * unit, rs1 * unit
                        s0, s1 = s0 * rs0, s1 * rs1
                    st_global_v2_f32(output_ptr + (r.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(4), s0, s1)
                pair += Int32(32 * warps)

    @cute.jit
    def _n16_par_reduce_m16(
        self, tid: Int32, warps: cutlass.Constexpr, stride: cutlass.Constexpr,
        blocks_per_sub: cutlass.Constexpr, n16_global: Int32, mb_row_base: Int32, rows: Int32,
        smem_base: Int32, scales_ptr: Int64, payload_ptr: Int64, output_ptr: Int64,
    ):
        if cutlass.const_expr(self.fitq_quad):
            self._n16_par_reduce_fitq2(
                tid, warps, stride, blocks_per_sub, n16_global, mb_row_base, rows,
                smem_base, scales_ptr, payload_ptr, output_ptr, 64, 1024,
            )
        else:
            srow_ptr = payload_ptr + Int64(self.row_scale_offset)
            unit = u32_as_f32(Uint32(self.output_unit_bits))
            pair = tid
            while pair < Int32(128):
                off = pair >> Int32(5)
                p_lane = pair & Int32(31)
                r = mb_row_base + (off >> Int32(1)) * Int32(8) + (p_lane >> Int32(2))
                if r < rows:
                    col = n16_global * Int32(16) + (off & Int32(1)) * Int32(8) + (p_lane & Int32(3)) * Int32(2)
                    src = smem_base + pair * Int32(8)
                    s0, s1 = Float32(0.0), Float32(0.0)
                    for sp in cutlass.range_constexpr(self.splits):
                        v0, v1 = ld_shared_v2_f32_offset(src, sp * stride * 1024)
                        if cutlass.const_expr(stride > 1):
                            for j in cutlass.range_constexpr(blocks_per_sub, 8):
                                if cutlass.const_expr(sp * 8 + j < self.k // 128):
                                    f0, f1 = ld_shared_v2_f32_offset(src, (sp * stride + j) * 1024)
                                    sc_j = _side_value(scales_ptr, Int32(sp * 8 + j))
                                    v0 = fma_rn_f32(f0, sc_j, v0)
                                    v1 = fma_rn_f32(f1, sc_j, v1)
                        s0 = add_rn_f32(s0, v0)
                        s1 = add_rn_f32(s1, v1)
                    if cutlass.const_expr(self.fitq is not None):
                        rs0, rs1 = load_srow_pair(srow_ptr, col)
                        if cutlass.const_expr(self.fitq != FITQ_PLAIN8):
                            rs0, rs1 = rs0 * unit, rs1 * unit
                        s0, s1 = s0 * rs0, s1 * rs1
                    st_global_v2_f32(output_ptr + (r.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(4), s0, s1)
                pair += Int32(32 * warps)

    @cute.jit
    def _n16_par_reduce_fitq2(
        self, tid: Int32, warps: cutlass.Constexpr, stride: cutlass.Constexpr,
        blocks_per_sub: cutlass.Constexpr, n16_global: Int32, mb_row_base: Int32, rows: Int32,
        smem_base: Int32, scales_ptr: Int64, payload_ptr: Int64, output_ptr: Int64,
        n_quads: cutlass.Constexpr, slot_bytes: cutlass.Constexpr,
    ):
        """FITQ 2.0 split reduce: one item per lane quad (rows ``g`` / ``g + 8`` x ``c``), reading both n-halves'
        slots (``+ h * 256``) and storing physical outputs ``4c .. 4c+3`` as ``(h0 v, h1 v, h0 v+1, h1 v+1)``.
        Per-value FP32 order as the pair reduce; ``n_quads`` 32 (M8 slots of 512 B) or 64 (M16, 1024 B)."""
        quad = tid
        while quad < Int32(n_quads):
            r_half = quad >> Int32(5)
            q_lane = quad & Int32(31)
            r = mb_row_base + r_half * Int32(8) + (q_lane >> Int32(2))
            if r < rows:
                col = n16_global * Int32(16) + (q_lane & Int32(3)) * Int32(4)
                src = smem_base + q_lane * Int32(8) + r_half * Int32(512)
                acc = cute.make_rmem_tensor((2, 2), Float32)
                acc.fill(Float32(0.0))
                for sp in cutlass.range_constexpr(self.splits):
                    for h in cutlass.range_constexpr(2):
                        v0, v1 = ld_shared_v2_f32_offset(src, sp * stride * slot_bytes + h * 256)
                        if cutlass.const_expr(stride > 1):
                            for j in cutlass.range_constexpr(blocks_per_sub, 8):
                                if cutlass.const_expr(sp * 8 + j < self.k // 128):
                                    f0, f1 = ld_shared_v2_f32_offset(src, (sp * stride + j) * slot_bytes + h * 256)
                                    sc_j = _side_value(scales_ptr, Int32(sp * 8 + j))
                                    v0 = fma_rn_f32(f0, sc_j, v0)
                                    v1 = fma_rn_f32(f1, sc_j, v1)
                        acc[h, 0] = add_rn_f32(acc[h, 0], v0)
                        acc[h, 1] = add_rn_f32(acc[h, 1], v1)
                sc = self._scale_quad(payload_ptr, col)
                st_global_v4_f32(
                    output_ptr + (r.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(4),
                    acc[0, 0] * sc[0], acc[1, 0] * sc[1], acc[0, 1] * sc[2], acc[1, 1] * sc[3],
                )
            quad += Int32(32 * warps)

    @cute.jit
    def _n16_par_m8_loop(
        self, task: Int32, step: Int32, tiles: Int32,
        tid: Int32, lane: Int32, split_local: Int32, sub: Int32,
        b_sub: cutlass.Constexpr, warps: cutlass.Constexpr,
        smem_base: Int32, x: Int64, payload_ptr: Int64, w_base: Int64, w_base_f: Int64,
        scales_ptr: Int64, output_ptr: Int64, rows: Int32, policy: Uint64,
        prev_lane: Int32, shift: Int32, k0_0: Uint32, k1_0: Uint32, k0_1: Uint32, k1_1: Uint32,
        sh0: Int32, sh1: Int32, fsh: Int32, lane_lt24: Int32, p_mod3_eq0: Int32,
        idx_a: Int32, idx_b: Int32, idx_c: Int32, sel_flag: Int32,
        use_k6_v2: cutlass.Constexpr,
    ):
        blocks_per_sub = 8 // b_sub
        stride = 1 if b_sub == 1 else 8
        smem_lane = smem_base + lane * Int32(8)
        row0 = lane >> Int32(2)
        r0c = min(row0, rows - Int32(1))
        x0_row = x + (r0c.to(Int64) * Int64(self.k) + ((lane & Int32(3)) * Int32(2)).to(Int64)) * Int64(2)

        while task < tiles:
            n16_global = task
            nb = n16_global >> Int32(3)
            n16_sub = n16_global & Int32(7)

            total = cute.make_rmem_tensor((2, 2), Float32)
            total.fill(Float32(0.0))

            for b_local in cutlass.range(blocks_per_sub, unroll=1):
                block = sub * Int32(blocks_per_sub) + b_local
                kb = split_local * Int32(8) + block
                if kb < Int32(self.k // 128):
                    acc = cute.make_rmem_tensor((2, 2), Float32)
                    acc.fill(Float32(0.0))
                    x0_kb = x0_row + kb.to(Int64) * Int64(256)
                    if cutlass.const_expr(self.input_units):
                        tile_kb = kb.to(Int64) * Int64(self.n // 16 * 8) + nb.to(Int64) * Int64(64) + n16_sub.to(Int64)
                    else:
                        tile_kb = nb.to(Int64) * Int64(self.k // 16 * 8) + kb.to(Int64) * Int64(64) + n16_sub.to(Int64)
                    kb_off = tile_kb * Int64(self.tile_bytes)
                    w_kb = w_base + kb_off
                    w_kb_f = w_base_f + kb_off

                    u0_buf = cute.make_rmem_tensor((8,), Uint32)
                    if cutlass.const_expr(self.needs_u1):
                        u1_buf = cute.make_rmem_tensor((8,), Uint32)
                    if cutlass.const_expr(self.fitq_fine_buf):
                        f_buf = cute.make_rmem_tensor((8, 2), Uint32)
                    for k16 in cutlass.range_constexpr(8):
                        ws = self._load_tile_words(
                            w_kb, w_kb_f, k16 * self.k16_byte_stride, policy, lane_lt24, use_k6_v2
                        )
                        u0, u1 = ws[0], ws[1]
                        u0_buf[k16] = u0
                        if cutlass.const_expr(self.needs_u1):
                            u1_buf[k16] = u1
                        if cutlass.const_expr(self.fitq_fine_buf):
                            f_buf[k16, 0], f_buf[k16, 1] = self._load_fine_words(
                                w_kb_f, k16 * self.k16_byte_stride, policy, ws
                            )
                    for k16 in cutlass.range_constexpr(8):
                        a0 = ld_global_nc_u32_offset(x0_kb, k16 * 32)
                        a2 = ld_global_nc_u32_offset(x0_kb, k16 * 32 + 16)
                        u1_val = u1_buf[k16] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                        fw = (
                            (f_buf[k16, 0], f_buf[k16, 1]) if cutlass.const_expr(self.fitq_fine_buf) else None
                        )
                        b0, b1, b2, b3 = self._decode_words_bf16(
                            u0_buf[k16], u1_val, prev_lane, shift,
                            k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
                            p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag, use_k6_v2, fine=fw,
                        )
                        d0, d1, _, _ = bf16_mma_m16n8k16_f32(
                            acc[0, 0], acc[0, 1], Float32(0.0), Float32(0.0),
                            a0, Uint32(0), a2, Uint32(0), b0, b1,
                        )
                        acc[0, 0], acc[0, 1] = d0, d1
                        d0, d1, _, _ = bf16_mma_m16n8k16_f32(
                            acc[1, 0], acc[1, 1], Float32(0.0), Float32(0.0),
                            a0, Uint32(0), a2, Uint32(0), b2, b3,
                        )
                        acc[1, 0], acc[1, 1] = d0, d1

                    if cutlass.const_expr(b_sub == 1):
                        scale = _side_value(scales_ptr, kb)
                        for n in cutlass.range_constexpr(2):
                            total[n, 0] = fma_rn_f32(acc[n, 0], scale, total[n, 0])
                            total[n, 1] = fma_rn_f32(acc[n, 1], scale, total[n, 1])
                    else:
                        if sub == Int32(0):
                            scale = _side_value(scales_ptr, kb)
                            for n in cutlass.range_constexpr(2):
                                total[n, 0] = fma_rn_f32(acc[n, 0], scale, total[n, 0])
                                total[n, 1] = fma_rn_f32(acc[n, 1], scale, total[n, 1])
                        else:
                            slot_addr = smem_lane + (split_local * Int32(stride) + block) * Int32(512)
                            for n in cutlass.range_constexpr(2):
                                st_shared_v2_f32_offset(slot_addr, n * 256, acc[n, 0], acc[n, 1])

            if cutlass.const_expr(b_sub == 1):
                slot_addr = smem_lane + split_local * Int32(512)
                for n in cutlass.range_constexpr(2):
                    st_shared_v2_f32_offset(slot_addr, n * 256, total[n, 0], total[n, 1])
            else:
                if sub == Int32(0):
                    slot_addr = smem_lane + split_local * Int32(stride * 512)
                    for n in cutlass.range_constexpr(2):
                        st_shared_v2_f32_offset(slot_addr, n * 256, total[n, 0], total[n, 1])

            cute.arch.sync_threads()
            self._n16_par_reduce_m8(
                tid, warps, stride, blocks_per_sub, n16_global, rows,
                smem_base, scales_ptr, payload_ptr, output_ptr,
            )
            if task + step < tiles:
                cute.arch.sync_threads()
            task += step

    @cute.jit
    def _n16_par_m16_tiled_loop(
        self, task: Int32, step: Int32,
        tid: Int32, lane: Int32, split_local: Int32, sub: Int32,
        b_sub: cutlass.Constexpr, warps: cutlass.Constexpr,
        smem_base: Int32, x: Int64, payload_ptr: Int64, w_base: Int64, w_base_f: Int64,
        scales_ptr: Int64, output_ptr: Int64, rows: Int32, policy: Uint64,
        prev_lane: Int32, shift: Int32, k0_0: Uint32, k1_0: Uint32, k0_1: Uint32, k1_1: Uint32,
        sh0: Int32, sh1: Int32, fsh: Int32, lane_lt24: Int32, p_mod3_eq0: Int32,
        idx_a: Int32, idx_b: Int32, idx_c: Int32, sel_flag: Int32,
        use_k6_v2: cutlass.Constexpr,
    ):
        blocks_per_sub = 8 // b_sub
        stride = 1 if b_sub == 1 else 8
        smem_lane = smem_base + lane * Int32(8)
        lane_r = lane >> Int32(2)
        lane_k_bytes = ((lane & Int32(3)) * Int32(2)).to(Int64) * Int64(2)
        row_bytes = Int64(self.k * 2)
        n_tiles = Int32(self.n // 16)
        m_blocks_live = (rows + Int32(15)) >> Int32(4)
        live_tiles = n_tiles * m_blocks_live

        while task < live_tiles:
            mb = task % m_blocks_live
            n16_global = task // m_blocks_live
            nb = n16_global >> Int32(3)
            n16_sub = n16_global & Int32(7)

            row0 = mb * Int32(16) + lane_r
            r0c = min(row0, rows - Int32(1))
            r1c = min(row0 + Int32(8), rows - Int32(1))
            x0_row = x + r0c.to(Int64) * row_bytes + lane_k_bytes
            x1_row = x + r1c.to(Int64) * row_bytes + lane_k_bytes

            total = cute.make_rmem_tensor((2, 4), Float32)
            total.fill(Float32(0.0))

            for b_local in cutlass.range(blocks_per_sub, unroll=1):
                block = sub * Int32(blocks_per_sub) + b_local
                kb = split_local * Int32(8) + block
                if kb < Int32(self.k // 128):
                    acc = cute.make_rmem_tensor((2, 4), Float32)
                    acc.fill(Float32(0.0))
                    kb_bytes = kb.to(Int64) * Int64(256)
                    x0_kb = x0_row + kb_bytes
                    x1_kb = x1_row + kb_bytes
                    if cutlass.const_expr(self.input_units):
                        tile_kb = kb.to(Int64) * Int64(self.n // 16 * 8) + nb.to(Int64) * Int64(64) + n16_sub.to(Int64)
                    else:
                        tile_kb = nb.to(Int64) * Int64(self.k // 16 * 8) + kb.to(Int64) * Int64(64) + n16_sub.to(Int64)
                    kb_off = tile_kb * Int64(self.tile_bytes)
                    w_kb = w_base + kb_off
                    w_kb_f = w_base_f + kb_off

                    u0_buf = cute.make_rmem_tensor((8,), Uint32)
                    if cutlass.const_expr(self.needs_u1):
                        u1_buf = cute.make_rmem_tensor((8,), Uint32)
                    if cutlass.const_expr(self.fitq_fine_buf):
                        f_buf = cute.make_rmem_tensor((8, 2), Uint32)
                    for k16 in cutlass.range_constexpr(8):
                        ws = self._load_tile_words(
                            w_kb, w_kb_f, k16 * self.k16_byte_stride, policy, lane_lt24, use_k6_v2
                        )
                        u0, u1 = ws[0], ws[1]
                        u0_buf[k16] = u0
                        if cutlass.const_expr(self.needs_u1):
                            u1_buf[k16] = u1
                        if cutlass.const_expr(self.fitq_fine_buf):
                            f_buf[k16, 0], f_buf[k16, 1] = self._load_fine_words(
                                w_kb_f, k16 * self.k16_byte_stride, policy, ws
                            )
                    for k16 in cutlass.range_constexpr(8):
                        a0 = ld_global_nc_u32_offset(x0_kb, k16 * 32)
                        a2 = ld_global_nc_u32_offset(x0_kb, k16 * 32 + 16)
                        a1 = ld_global_nc_u32_offset(x1_kb, k16 * 32)
                        a3 = ld_global_nc_u32_offset(x1_kb, k16 * 32 + 16)
                        u1_val = u1_buf[k16] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                        fw = (
                            (f_buf[k16, 0], f_buf[k16, 1]) if cutlass.const_expr(self.fitq_fine_buf) else None
                        )
                        b0, b1, b2, b3 = self._decode_words_bf16(
                            u0_buf[k16], u1_val, prev_lane, shift,
                            k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
                            p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag, use_k6_v2, fine=fw,
                        )
                        d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                            acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3],
                            a0, a1, a2, a3, b0, b1,
                        )
                        acc[0, 0], acc[0, 1], acc[0, 2], acc[0, 3] = d0, d1, d2, d3
                        d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                            acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3],
                            a0, a1, a2, a3, b2, b3,
                        )
                        acc[1, 0], acc[1, 1], acc[1, 2], acc[1, 3] = d0, d1, d2, d3

                    if cutlass.const_expr(b_sub == 1):
                        scale = _side_value(scales_ptr, kb)
                        for n in cutlass.range_constexpr(2):
                            for v in cutlass.range_constexpr(4):
                                total[n, v] = fma_rn_f32(acc[n, v], scale, total[n, v])
                    else:
                        if sub == Int32(0):
                            scale = _side_value(scales_ptr, kb)
                            for n in cutlass.range_constexpr(2):
                                for v in cutlass.range_constexpr(4):
                                    total[n, v] = fma_rn_f32(acc[n, v], scale, total[n, v])
                        else:
                            slot_addr = smem_lane + (split_local * Int32(stride) + block) * Int32(1024)
                            for n in cutlass.range_constexpr(2):
                                st_shared_v2_f32_offset(slot_addr, n * 256, acc[n, 0], acc[n, 1])
                                st_shared_v2_f32_offset(slot_addr, (2 + n) * 256, acc[n, 2], acc[n, 3])

            if cutlass.const_expr(b_sub == 1):
                slot_addr = smem_lane + split_local * Int32(1024)
                for n in cutlass.range_constexpr(2):
                    st_shared_v2_f32_offset(slot_addr, n * 256, total[n, 0], total[n, 1])
                    st_shared_v2_f32_offset(slot_addr, (2 + n) * 256, total[n, 2], total[n, 3])
            else:
                if sub == Int32(0):
                    slot_addr = smem_lane + split_local * Int32(stride * 1024)
                    for n in cutlass.range_constexpr(2):
                        st_shared_v2_f32_offset(slot_addr, n * 256, total[n, 0], total[n, 1])
                        st_shared_v2_f32_offset(slot_addr, (2 + n) * 256, total[n, 2], total[n, 3])

            cute.arch.sync_threads()
            self._n16_par_reduce_m16(
                tid, warps, stride, blocks_per_sub, n16_global, mb * Int32(16), rows,
                smem_base, scales_ptr, payload_ptr, output_ptr,
            )
            if task + step < live_tiles:
                cute.arch.sync_threads()
            task += step

    @cute.kernel
    def decode_n16_par(
        self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor,
        output: cute.Tensor, rows: Int32, rotation_id: Int32,
        active: cutlass.Constexpr, b_sub: cutlass.Constexpr, tile_m16: cutlass.Constexpr,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)
        sub = warp % Int32(b_sub) if cutlass.const_expr(b_sub > 1) else Int32(0)
        split_local = warp // Int32(b_sub) if cutlass.const_expr(b_sub > 1) else warp
        warps = self.splits * b_sub

        stride = 1 if b_sub == 1 else 8
        slot_f32 = 128 if (active == 0) else 256
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._smem_f32_storage(self.splits * stride * slot_f32))
        smem_base = shared_ptr_to_u32(storage.smem.data_ptr())

        use_k6_v2 = (
            self._use_k5_v2(is_n16_par=True, active=active, warps=warps)
            if self.bits == 5
            else (self._use_k6_v2(1) and not (self.splits >= 8))
        )
        x = inputs[rotation_id]
        payload_ptr = payload.iterator.toint()
        scales_ptr = scales.iterator.toint()
        output_ptr = output.iterator.toint()
        w_base, w_base_f = self._lane_w_bases(payload_ptr, lane, use_k6_v2)
        (
            prev_lane, shift, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
            lane_lt24, p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag,
        ) = self._lane_consts(lane, use_k6_v2)
        policy = weight_stream_policy(Int32(1))

        tiles = Int32(self.n // 16)
        if rows > Int32(0):
            if cutlass.const_expr(active == 0):
                self._n16_par_m8_loop(
                    task, step, tiles, tid, lane, split_local, sub, b_sub, warps,
                    smem_base, x, payload_ptr, w_base, w_base_f, scales_ptr, output_ptr,
                    rows, policy, prev_lane, shift, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
                    lane_lt24, p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag, use_k6_v2,
                )
            else:
                self._n16_par_m16_tiled_loop(
                    task, step, tid, lane, split_local, sub, b_sub, warps,
                    smem_base, x, payload_ptr, w_base, w_base_f, scales_ptr, output_ptr,
                    rows, policy, prev_lane, shift, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
                    lane_lt24, p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag, use_k6_v2,
                )

    # ------------------------------------------------------------------ #
    # 2. Unfused N16-per-CTA direct-L1 decode (fallback for narrow splits >= 5)
    # ------------------------------------------------------------------ #

    @cute.kernel
    def decode_n16_unfused(
        self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor,
        partial: cute.Tensor, output: cute.Tensor, rows: Int32, rotation_id: Int32,
        b_sub: cutlass.Constexpr, live_rows_ptr: cute.Pointer | None = None,
    ):
        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)
        sub = warp % Int32(b_sub) if cutlass.const_expr(b_sub > 1) else Int32(0)

        blocks_per_sub = 8 // b_sub
        phase_a_slots = (8 - blocks_per_sub) if b_sub > 1 else 0
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._smem_f32_storage(phase_a_slots * 128))
        smem_lane = shared_ptr_to_u32(storage.smem.data_ptr()) + lane * Int32(8)

        use_k6_v2 = self._use_k5_v2(is_n16_par=False) if self.bits == 5 else self._use_k6_v2(1)
        x = inputs[rotation_id]
        payload_ptr = payload.iterator.toint()
        w_base, w_base_f = self._lane_w_bases(payload_ptr, lane, use_k6_v2)
        (
            prev_lane, shift, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
            lane_lt24, p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag,
        ) = self._lane_consts(lane, use_k6_v2)
        policy = weight_stream_policy(Int32(1))

        row0 = lane >> Int32(2)
        n_tiles = self.n // 16
        tiles = Int32(n_tiles * self.splits)

        if rows > Int32(0):
            r0c = min(row0, rows - Int32(1))
            x0_row = x + (r0c.to(Int64) * Int64(self.k) + ((lane & Int32(3)) * Int32(2)).to(Int64)) * Int64(2)

            while task < tiles:
                if cutlass.const_expr(self.input_units):
                    n16_global = task % Int32(n_tiles)
                    split = task // Int32(n_tiles)
                else:
                    split = task % Int32(self.splits)
                    n16_global = task // Int32(self.splits)

                nb = n16_global >> Int32(3)
                n16_sub = n16_global & Int32(7)

                total = cute.make_rmem_tensor((2, 2), Float32)
                total.fill(Float32(0.0))

                for b_local in cutlass.range(blocks_per_sub, unroll=1):
                    block = Int32(sub * blocks_per_sub) + b_local
                    kb = split * Int32(8) + block
                    if kb < Int32(self.k // 128):
                        acc = cute.make_rmem_tensor((2, 2), Float32)
                        acc.fill(Float32(0.0))
                        x0_kb = x0_row + kb.to(Int64) * Int64(256)
                        if cutlass.const_expr(self.input_units):
                            tile_kb = kb.to(Int64) * Int64(self.n // 16 * 8) + nb.to(Int64) * Int64(64) + n16_sub.to(Int64)
                        else:
                            tile_kb = nb.to(Int64) * Int64(self.k // 16 * 8) + kb.to(Int64) * Int64(64) + n16_sub.to(Int64)
                        kb_off = tile_kb * Int64(self.tile_bytes)
                        w_kb = w_base + kb_off
                        w_kb_f = w_base_f + kb_off

                        u0_buf = cute.make_rmem_tensor((8,), Uint32)
                        if cutlass.const_expr(self.needs_u1):
                            u1_buf = cute.make_rmem_tensor((8,), Uint32)
                        if cutlass.const_expr(self.fitq_fine_buf):
                            f_buf = cute.make_rmem_tensor((8, 2), Uint32)
                        for k16 in cutlass.range_constexpr(8):
                            ws = self._load_tile_words(
                                w_kb, w_kb_f, k16 * self.k16_byte_stride, policy, lane_lt24, use_k6_v2
                            )
                            u0, u1 = ws[0], ws[1]
                            u0_buf[k16] = u0
                            if cutlass.const_expr(self.needs_u1):
                                u1_buf[k16] = u1
                            if cutlass.const_expr(self.fitq_fine_buf):
                                f_buf[k16, 0], f_buf[k16, 1] = self._load_fine_words(
                                    w_kb_f, k16 * self.k16_byte_stride, policy, ws
                                )
                        for k16 in cutlass.range_constexpr(8):
                            a0 = ld_global_nc_u32_offset(x0_kb, k16 * 32)
                            a2 = ld_global_nc_u32_offset(x0_kb, k16 * 32 + 16)
                            u1_val = u1_buf[k16] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                            fw = (
                                (f_buf[k16, 0], f_buf[k16, 1]) if cutlass.const_expr(self.fitq_fine_buf) else None
                            )
                            b0, b1, b2, b3 = self._decode_words_bf16(
                                u0_buf[k16], u1_val, prev_lane, shift,
                                k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
                                p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag, use_k6_v2, fine=fw,
                            )
                            d0, d1, _, _ = bf16_mma_m16n8k16_f32(
                                acc[0, 0], acc[0, 1], Float32(0.0), Float32(0.0),
                                a0, Uint32(0), a2, Uint32(0), b0, b1,
                            )
                            acc[0, 0], acc[0, 1] = d0, d1
                            d0, d1, _, _ = bf16_mma_m16n8k16_f32(
                                acc[1, 0], acc[1, 1], Float32(0.0), Float32(0.0),
                                a0, Uint32(0), a2, Uint32(0), b2, b3,
                            )
                            acc[1, 0], acc[1, 1] = d0, d1

                        if cutlass.const_expr(b_sub == 1):
                            scale = _side_value(scales.iterator.toint(), kb)
                            for n in cutlass.range_constexpr(2):
                                total[n, 0] = fma_rn_f32(acc[n, 0], scale, total[n, 0])
                                total[n, 1] = fma_rn_f32(acc[n, 1], scale, total[n, 1])
                        else:
                            if sub == Int32(0):
                                scale = _side_value(scales.iterator.toint(), kb)
                                for n in cutlass.range_constexpr(2):
                                    total[n, 0] = fma_rn_f32(acc[n, 0], scale, total[n, 0])
                                    total[n, 1] = fma_rn_f32(acc[n, 1], scale, total[n, 1])
                            else:
                                b_rem_dyn = (sub - Int32(1)) * Int32(blocks_per_sub) + b_local
                                slot_addr = smem_lane + b_rem_dyn * Int32(512)
                                for n in cutlass.range_constexpr(2):
                                    st_shared_v2_f32_offset(slot_addr, n * 256, acc[n, 0], acc[n, 1])

                if cutlass.const_expr(b_sub > 1):
                    cute.arch.sync_threads()
                    if sub == Int32(0):
                        for b_rem in cutlass.range_constexpr(8 - blocks_per_sub):
                            kb_rem = split * Int32(8) + Int32(blocks_per_sub + b_rem)
                            if kb_rem < Int32(self.k // 128):
                                scale_rem = _side_value(scales.iterator.toint(), kb_rem)
                                for n in cutlass.range_constexpr(2):
                                    t0, t1 = ld_shared_v2_f32_offset(smem_lane, b_rem * 512 + n * 256)
                                    total[n, 0] = fma_rn_f32(t0, scale_rem, total[n, 0])
                                    total[n, 1] = fma_rn_f32(t1, scale_rem, total[n, 1])

                if cutlass.const_expr(self.fitq_quad):
                    # FITQ 2.0: n-half h column j is output 2j + h, so the lane's outputs are 4c .. 4c+3.
                    col_base = n16_global * Int32(16) + (lane & Int32(3)) * Int32(4)
                else:
                    col_base = n16_global * Int32(16) + (lane & Int32(3)) * Int32(2)
                if sub == Int32(0) and row0 < rows:
                    p_addr = partial.iterator.toint() + (
                        (row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n)
                        + col_base.to(Int64)
                    ) * Int64(4)
                    if cutlass.const_expr(self.fitq_quad):
                        st_global_v4_f32(p_addr, total[0, 0], total[1, 0], total[0, 1], total[1, 1])
                    else:
                        for n in cutlass.range_constexpr(2):
                            st_global_v2_f32(p_addr + Int64(n * 32), total[n, 0], total[n, 1])

                if cutlass.const_expr(b_sub > 1):
                    if task + step < tiles:
                        cute.arch.sync_threads()
                task += step

    # ------------------------------------------------------------------ #
    # 3. Double-buffered 4.5 KiB SMEM-A M8 decode (1 barrier/K128, 16 warps/SM)
    # ------------------------------------------------------------------ #

    @cute.jit
    def _smem_m8_loop(
        self, task: Int32, step: Int32, tiles: Int32, n_tiles: cutlass.Constexpr,
        n_warps: cutlass.Constexpr, n16_pw: cutlass.Constexpr, serial_splits: cutlass.Constexpr,
        stages: cutlass.Constexpr, stage_bytes: cutlass.Constexpr,
        warp: Int32, lane: Int32, c: Int32, r_grp: Int32,
        sx_store: Int32, sx_read: Int32, m_pad: cutlass.Constexpr,
        x: Int64, payload_ptr: Int64, w_base: Int64, w_base_f: Int64,
        scales_ptr: Int64, partial_ptr: Int64, output_ptr: Int64,
        rows: Int32, policy: Uint64,
        prev_lane: Int32, shift: Int32, k0_0: Uint32, k1_0: Uint32, k0_1: Uint32, k1_1: Uint32,
        sh0: Int32, sh1: Int32, fsh: Int32, lane_lt24: Int32, p_mod3_eq0: Int32,
        idx_a: Int32, idx_b: Int32, idx_c: Int32, sel_flag: Int32,
        use_k6_v2: cutlass.Constexpr,
    ):
        row_step = 2 * n_warps
        load_iters = 8 // row_step
        row0 = lane >> Int32(2)

        while task < tiles:
            if cutlass.const_expr(serial_splits):
                tile_n = task
                split_arg = Int32(0)
            elif cutlass.const_expr(self.input_units):
                tile_n = task % Int32(n_tiles)
                split_arg = task // Int32(n_tiles)
            else:
                split_arg = task % Int32(self.splits)
                tile_n = task // Int32(self.splits)

            n16_base = (tile_n * Int32(n_warps) + warp) * Int32(n16_pw)
            if cutlass.const_expr(serial_splits):
                grand = cute.make_rmem_tensor((2 * n16_pw, 2), Float32)
                grand.fill(Float32(0.0))

            n_sp = self.splits if serial_splits else 1
            for sp_i in cutlass.range_constexpr(n_sp):
                split = Int32(sp_i) if cutlass.const_expr(serial_splits) else split_arg
                total = cute.make_rmem_tensor((2 * n16_pw, 2), Float32)
                total.fill(Float32(0.0))

                for block in cutlass.range(8, unroll=1):
                    kb = split * Int32(8) + block
                    if kb < Int32(self.k // 128):
                        stage_off = (block & Int32(1)) * Int32(stage_bytes) if cutlass.const_expr(stages == 2) else Int32(0)
                        sx_st = sx_store + stage_off
                        sx_rd = sx_read + stage_off

                        # Prefetch K16 tiles BEFORE staging A + sync_threads (4 tiles when n16_pw==2
                        # keeps REG <= 112 so 4 CTAs/SM = 752 CTAs/wave always fit!).
                        prefetch_k16 = 8 if n16_pw == 1 else 4
                        u0_buf = cute.make_rmem_tensor((n16_pw, prefetch_k16), Uint32)
                        if cutlass.const_expr(self.needs_u1):
                            u1_buf = cute.make_rmem_tensor((n16_pw, prefetch_k16), Uint32)
                        if cutlass.const_expr(self.fitq_fine_buf):
                            f_buf = cute.make_rmem_tensor((n16_pw, prefetch_k16, 2), Uint32)
                        for ni in cutlass.range_constexpr(n16_pw):
                            n16_g = n16_base + Int32(ni)
                            nb = n16_g >> Int32(3)
                            n16_sub = n16_g & Int32(7)
                            if cutlass.const_expr(self.input_units):
                                tile_kb = kb.to(Int64) * Int64(self.n // 16 * 8) + nb.to(Int64) * Int64(64) + n16_sub.to(Int64)
                            else:
                                tile_kb = nb.to(Int64) * Int64(self.k // 16 * 8) + kb.to(Int64) * Int64(64) + n16_sub.to(Int64)
                            kb_off = tile_kb * Int64(self.tile_bytes)
                            w_kb = w_base + kb_off
                            w_kb_f = w_base_f + kb_off
                            for ki in cutlass.range_constexpr(prefetch_k16):
                                ws = self._load_tile_words(
                                    w_kb, w_kb_f, ki * self.k16_byte_stride, policy, lane_lt24, use_k6_v2
                                )
                                u0, u1 = ws[0], ws[1]
                                u0_buf[ni, ki] = u0
                                if cutlass.const_expr(self.needs_u1):
                                    u1_buf[ni, ki] = u1
                                if cutlass.const_expr(self.fitq_fine_buf):
                                    f_buf[ni, ki, 0], f_buf[ni, ki, 1] = self._load_fine_words(
                                        w_kb_f, ki * self.k16_byte_stride, policy, ws
                                    )

                        k_col = kb * Int32(128) + c * Int32(8)
                        for s in cutlass.range_constexpr(load_iters):
                            row = r_grp + Int32(s * row_step)
                            v0, v1, v2, v3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                            if row < rows:
                                v0, v1, v2, v3 = ld_global_nc_v4_u32(
                                    x + (row.to(Int64) * Int64(self.k) + k_col.to(Int64)) * Int64(2)
                                )
                            st_shared_v4_u32(sx_st + Int32(s * row_step * 16), v0, v1, v2, v3)
                        cute.arch.sync_threads()

                        acc = cute.make_rmem_tensor((2 * n16_pw, 2), Float32)
                        acc.fill(Float32(0.0))
                        for ko in cutlass.range_constexpr(8 // prefetch_k16):
                            k_base = ko * prefetch_k16
                            if cutlass.const_expr(ko > 0):
                                for ni in cutlass.range_constexpr(n16_pw):
                                    n16_g = n16_base + Int32(ni)
                                    nb = n16_g >> Int32(3)
                                    n16_sub = n16_g & Int32(7)
                                    if cutlass.const_expr(self.input_units):
                                        tile_kb = kb.to(Int64) * Int64(self.n // 16 * 8) + nb.to(Int64) * Int64(64) + n16_sub.to(Int64)
                                    else:
                                        tile_kb = nb.to(Int64) * Int64(self.k // 16 * 8) + kb.to(Int64) * Int64(64) + n16_sub.to(Int64)
                                    kb_off = tile_kb * Int64(self.tile_bytes)
                                    w_kb = w_base + kb_off
                                    w_kb_f = w_base_f + kb_off
                                    for ki in cutlass.range_constexpr(prefetch_k16):
                                        ws = self._load_tile_words(
                                            w_kb, w_kb_f, (k_base + ki) * self.k16_byte_stride, policy, lane_lt24, use_k6_v2
                                        )
                                        u0, u1 = ws[0], ws[1]
                                        u0_buf[ni, ki] = u0
                                        if cutlass.const_expr(self.needs_u1):
                                            u1_buf[ni, ki] = u1
                                        if cutlass.const_expr(self.fitq_fine_buf):
                                            f_buf[ni, ki, 0], f_buf[ni, ki, 1] = self._load_fine_words(
                                                w_kb_f, (k_base + ki) * self.k16_byte_stride, policy, ws
                                            )
                            for ki in cutlass.range_constexpr(prefetch_k16):
                                k16 = k_base + ki
                                a0 = ld_shared_u32(sx_rd + Int32((2 * k16) * m_pad * 16))
                                a2 = ld_shared_u32(sx_rd + Int32((2 * k16 + 1) * m_pad * 16))
                                for ni in cutlass.range_constexpr(n16_pw):
                                    u1_val = u1_buf[ni, ki] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                                    fw = (
                                        (f_buf[ni, ki, 0], f_buf[ni, ki, 1]) if cutlass.const_expr(self.fitq_fine_buf) else None
                                    )
                                    b0, b1, b2, b3 = self._decode_words_bf16(
                                        u0_buf[ni, ki], u1_val, prev_lane, shift,
                                        k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
                                        p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag, use_k6_v2, fine=fw,
                                    )
                                    d0, d1, _, _ = bf16_mma_m16n8k16_f32(
                                        acc[2 * ni, 0], acc[2 * ni, 1], Float32(0.0), Float32(0.0),
                                        a0, Uint32(0), a2, Uint32(0), b0, b1,
                                    )
                                    acc[2 * ni, 0], acc[2 * ni, 1] = d0, d1
                                    d0, d1, _, _ = bf16_mma_m16n8k16_f32(
                                        acc[2 * ni + 1, 0], acc[2 * ni + 1, 1], Float32(0.0), Float32(0.0),
                                        a0, Uint32(0), a2, Uint32(0), b2, b3,
                                    )
                                    acc[2 * ni + 1, 0], acc[2 * ni + 1, 1] = d0, d1
                        scale = _side_value(scales_ptr, kb)
                        for n in cutlass.range_constexpr(2 * n16_pw):
                            total[n, 0] = fma_rn_f32(acc[n, 0], scale, total[n, 0])
                            total[n, 1] = fma_rn_f32(acc[n, 1], scale, total[n, 1])
                        if cutlass.const_expr(stages == 1):
                            cute.arch.sync_threads()

                if cutlass.const_expr(stages == 2 and (self.k % 1024 != 0)):
                    cute.arch.sync_threads()

                if cutlass.const_expr(serial_splits):
                    for n in cutlass.range_constexpr(2 * n16_pw):
                        grand[n, 0] = add_rn_f32(grand[n, 0], total[n, 0])
                        grand[n, 1] = add_rn_f32(grand[n, 1], total[n, 1])

            if cutlass.const_expr(self.fitq_quad):
                # FITQ 2.0: the lane's accumulators (half h, v) of N16 tile ni are outputs ni*16 + 4c + 2v + h.
                col_q = n16_base * Int32(16) + (lane & Int32(3)) * Int32(4)
                if row0 < rows:
                    if cutlass.const_expr(serial_splits or self.splits == 1):
                        o_addr = output_ptr + (row0.to(Int64) * Int64(self.n) + col_q.to(Int64)) * Int64(4)
                        for ni in cutlass.range_constexpr(n16_pw):
                            sc = self._scale_quad(payload_ptr, col_q + Int32(ni * 16))
                            vals = cute.make_rmem_tensor((2, 2), Float32)
                            for n in cutlass.range_constexpr(2):
                                if cutlass.const_expr(serial_splits):
                                    vals[n, 0], vals[n, 1] = grand[2 * ni + n, 0], grand[2 * ni + n, 1]
                                else:
                                    vals[n, 0] = add_rn_f32(Float32(0.0), total[2 * ni + n, 0])
                                    vals[n, 1] = add_rn_f32(Float32(0.0), total[2 * ni + n, 1])
                            st_global_v4_f32(
                                o_addr + Int64(ni * 64),
                                vals[0, 0] * sc[0], vals[1, 0] * sc[1], vals[0, 1] * sc[2], vals[1, 1] * sc[3],
                            )
                    else:
                        p_addr = partial_ptr + (
                            (row0.to(Int64) * Int64(self.splits) + split_arg.to(Int64)) * Int64(self.n)
                            + col_q.to(Int64)
                        ) * Int64(4)
                        for ni in cutlass.range_constexpr(n16_pw):
                            st_global_v4_f32(
                                p_addr + Int64(ni * 64),
                                total[2 * ni, 0], total[2 * ni + 1, 0], total[2 * ni, 1], total[2 * ni + 1, 1],
                            )
            else:
                col_base = n16_base * Int32(16) + (lane & Int32(3)) * Int32(2)
                if row0 < rows:
                    if cutlass.const_expr(serial_splits or self.splits == 1):
                        o_addr = output_ptr + (row0.to(Int64) * Int64(self.n) + col_base.to(Int64)) * Int64(4)
                        for ni in cutlass.range_constexpr(n16_pw):
                            sc = self._load_srow_pair(payload_ptr, col_base + Int32(ni * 16))
                            for n in cutlass.range_constexpr(2):
                                if cutlass.const_expr(serial_splits):
                                    v0, v1 = grand[2 * ni + n, 0], grand[2 * ni + n, 1]
                                else:
                                    v0 = add_rn_f32(Float32(0.0), total[2 * ni + n, 0])
                                    v1 = add_rn_f32(Float32(0.0), total[2 * ni + n, 1])
                                if cutlass.const_expr(self.fitq is not None):
                                    v0, v1 = v0 * sc[n, 0], v1 * sc[n, 1]
                                st_global_v2_f32(o_addr + Int64((2 * ni + n) * 32), v0, v1)
                    else:
                        p_addr = partial_ptr + (
                            (row0.to(Int64) * Int64(self.splits) + split_arg.to(Int64)) * Int64(self.n)
                            + col_base.to(Int64)
                        ) * Int64(4)
                        for n in cutlass.range_constexpr(2 * n16_pw):
                            st_global_v2_f32(p_addr + Int64(n * 32), total[n, 0], total[n, 1])
            task += step

    @cute.kernel
    def decode_smem_m8(
        self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor,
        partial: cute.Tensor, output: cute.Tensor, rows: Int32, rotation_id: Int32,
        n_warps: cutlass.Constexpr, n16_pw: cutlass.Constexpr, serial_splits: cutlass.Constexpr,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)
        c, r_grp = tid & Int32(15), tid >> Int32(4)

        M = 8
        M_PAD = 9
        stages = 2
        stage_bytes = 16 * M_PAD * 16
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._a_storage(M, stages=stages))
        sx = shared_ptr_to_u32(storage.x.data_ptr())
        sx_store = sx + (c * Int32(M_PAD) + r_grp) * Int32(16)
        sx_read = sx + lane * Int32(4)

        use_k6_v2 = self._use_k5_v2(is_n16_par=False) if self.bits == 5 else self._use_k6_v2(n16_pw)
        x = inputs[rotation_id]
        payload_ptr = payload.iterator.toint()
        w_base, w_base_f = self._lane_w_bases(payload_ptr, lane, use_k6_v2)
        (
            prev_lane, shift, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
            lane_lt24, p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag,
        ) = self._lane_consts(lane, use_k6_v2)
        policy = weight_stream_policy(Int32(1))

        n_tiles = self.n // (16 * n_warps * n16_pw)
        tiles = Int32(n_tiles) if cutlass.const_expr(serial_splits) else Int32(n_tiles * self.splits)
        if rows > Int32(0):
            self._smem_m8_loop(
                task, step, tiles, n_tiles, n_warps, n16_pw, serial_splits,
                stages, stage_bytes,
                warp, lane, c, r_grp, sx_store, sx_read, M_PAD,
                x, payload_ptr, w_base, w_base_f,
                scales.iterator.toint(), partial.iterator.toint(), output.iterator.toint(),
                rows, policy,
                prev_lane, shift, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
                lane_lt24, p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag, use_k6_v2,
            )

    # ------------------------------------------------------------------ #
    # 4. SMEM-A N64/N128 decode for M = 9..64 (zero-inner-branch live_rows)
    # ------------------------------------------------------------------ #

    @cute.jit
    def _smem_active_loop(
        self, task: Int32, step: Int32, tiles: Int32, n_tiles: cutlass.Constexpr,
        eff_active: cutlass.Constexpr, n_warps: cutlass.Constexpr, n16_pw: cutlass.Constexpr,
        is_live: cutlass.Constexpr, serial_splits: cutlass.Constexpr,
        stages: cutlass.Constexpr, stage_bytes: cutlass.Constexpr,
        grand_smem_warp: Int32, grand_m_start: cutlass.Constexpr,
        warp: Int32, lane: Int32, c: Int32, r_grp: Int32,
        sx_store: Int32, sx_read: Int32, m_pad: cutlass.Constexpr,
        x: Int64, payload_ptr: Int64, w_base: Int64, w_base_f: Int64,
        scales_ptr: Int64, partial_ptr: Int64, output_ptr: Int64,
        rows: Int32, policy: Uint64,
        prev_lane: Int32, shift: Int32, k0_0: Uint32, k1_0: Uint32, k0_1: Uint32, k1_1: Uint32,
        sh0: Int32, sh1: Int32, fsh: Int32, lane_lt24: Int32, p_mod3_eq0: Int32,
        idx_a: Int32, idx_b: Int32, idx_c: Int32, sel_flag: Int32,
        use_k6_v2: cutlass.Constexpr,
    ):
        row_step = 2 * n_warps
        load_iters = (16 * eff_active) // row_step
        guarantee_iters = (16 * (eff_active - 1)) // row_step if (not is_live) else 0
        prefetch_k16 = (
            8
            if (
                eff_active * n16_pw <= 2
                or (
                    self.fitq == FITQ_Q4K6
                    and eff_active == 4
                    and n16_pw == 1
                    and not serial_splits
                )
            )
            else 4
        )
        lane_r = lane >> Int32(2)
        g_reg_m = min(eff_active, grand_m_start) if serial_splits else 1

        while task < tiles:
            if cutlass.const_expr(serial_splits):
                tile_n = task
                split_arg = Int32(0)
            elif cutlass.const_expr(self.input_units):
                tile_n = task % Int32(n_tiles)
                split_arg = task // Int32(n_tiles)
            else:
                split_arg = task % Int32(self.splits)
                tile_n = task // Int32(self.splits)

            n16_base = (tile_n * Int32(n_warps) + warp) * Int32(n16_pw)
            if cutlass.const_expr(serial_splits and g_reg_m > 0):
                grand = cute.make_rmem_tensor((g_reg_m, 2 * n16_pw, 4), Float32)
                grand.fill(Float32(0.0))

            n_sp = self.splits if serial_splits else 1
            for sp_i in cutlass.range_constexpr(n_sp):
                split = Int32(sp_i) if cutlass.const_expr(serial_splits) else split_arg
                total = cute.make_rmem_tensor((eff_active, 2 * n16_pw, 4), Float32)
                total.fill(Float32(0.0))

                for block in cutlass.range(8, unroll=1):
                    kb = split * Int32(8) + block
                    if kb < Int32(self.k // 128):
                        stage_off = (block & Int32(1)) * Int32(stage_bytes) if cutlass.const_expr(stages == 2) else Int32(0)
                        sx_st = sx_store + stage_off
                        sx_rd = sx_read + stage_off

                        # Prefetch weights BEFORE staging A + sync_threads to hide DRAM latency.
                        u0_buf = cute.make_rmem_tensor((n16_pw, prefetch_k16), Uint32)
                        if cutlass.const_expr(self.needs_u1):
                            u1_buf = cute.make_rmem_tensor((n16_pw, prefetch_k16), Uint32)
                        if cutlass.const_expr(self.fitq_fine_buf):
                            f_buf = cute.make_rmem_tensor((n16_pw, prefetch_k16, 2), Uint32)
                        w_kb_0 = Int64(0)
                        w_kb_f0 = Int64(0)
                        for ni in cutlass.range_constexpr(n16_pw):
                            n16_g = n16_base + Int32(ni)
                            nb = n16_g >> Int32(3)
                            n16_sub = n16_g & Int32(7)
                            if cutlass.const_expr(self.input_units):
                                tile_kb = kb.to(Int64) * Int64(self.n // 16 * 8) + nb.to(Int64) * Int64(64) + n16_sub.to(Int64)
                            else:
                                tile_kb = nb.to(Int64) * Int64(self.k // 16 * 8) + kb.to(Int64) * Int64(64) + n16_sub.to(Int64)
                            kb_off = tile_kb * Int64(self.tile_bytes)
                            w_kb = w_base + kb_off
                            w_kb_f = w_base_f + kb_off
                            if cutlass.const_expr(ni == 0):
                                w_kb_0 = w_kb
                                w_kb_f0 = w_kb_f
                            for ki in cutlass.range_constexpr(prefetch_k16):
                                ws = self._load_tile_words(
                                    w_kb, w_kb_f, ki * self.k16_byte_stride, policy, lane_lt24, use_k6_v2
                                )
                                u0, u1 = ws[0], ws[1]
                                u0_buf[ni, ki] = u0
                                if cutlass.const_expr(self.needs_u1):
                                    u1_buf[ni, ki] = u1
                                if cutlass.const_expr(self.fitq_fine_buf):
                                    f_buf[ni, ki, 0], f_buf[ni, ki, 1] = self._load_fine_words(
                                        w_kb_f, ki * self.k16_byte_stride, policy, ws
                                    )

                        k_col = kb * Int32(128) + c * Int32(8)
                        for s in cutlass.range_constexpr(load_iters):
                            row = r_grp + Int32(s * row_step)
                            v0, v1, v2, v3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                            if cutlass.const_expr(s < guarantee_iters):
                                v0, v1, v2, v3 = ld_global_nc_v4_u32(
                                    x + (row.to(Int64) * Int64(self.k) + k_col.to(Int64)) * Int64(2)
                                )
                            else:
                                if row < rows:
                                    v0, v1, v2, v3 = ld_global_nc_v4_u32(
                                        x + (row.to(Int64) * Int64(self.k) + k_col.to(Int64)) * Int64(2)
                                    )
                            st_shared_v4_u32(sx_st + Int32(s * row_step * 16), v0, v1, v2, v3)
                        cute.arch.sync_threads()

                        acc = cute.make_rmem_tensor((eff_active, 2 * n16_pw, 4), Float32)
                        acc.fill(Float32(0.0))
                        for ko in cutlass.range_constexpr(8 // prefetch_k16):
                            k_base = ko * prefetch_k16
                            if cutlass.const_expr(ko > 0):
                                if cutlass.const_expr(n16_pw == 1):
                                    for ki in cutlass.range_constexpr(prefetch_k16):
                                        ws = self._load_tile_words(
                                            w_kb_0, w_kb_f0, (k_base + ki) * self.k16_byte_stride, policy, lane_lt24, use_k6_v2
                                        )
                                        u0, u1 = ws[0], ws[1]
                                        u0_buf[0, ki] = u0
                                        if cutlass.const_expr(self.needs_u1):
                                            u1_buf[0, ki] = u1
                                        if cutlass.const_expr(self.fitq_fine_buf):
                                            f_buf[0, ki, 0], f_buf[0, ki, 1] = self._load_fine_words(
                                                w_kb_f0, (k_base + ki) * self.k16_byte_stride, policy, ws
                                            )
                                else:
                                    for ni in cutlass.range_constexpr(n16_pw):
                                        n16_g = n16_base + Int32(ni)
                                        nb = n16_g >> Int32(3)
                                        n16_sub = n16_g & Int32(7)
                                        if cutlass.const_expr(self.input_units):
                                            tile_kb = kb.to(Int64) * Int64(self.n // 16 * 8) + nb.to(Int64) * Int64(64) + n16_sub.to(Int64)
                                        else:
                                            tile_kb = nb.to(Int64) * Int64(self.k // 16 * 8) + kb.to(Int64) * Int64(64) + n16_sub.to(Int64)
                                        kb_off = tile_kb * Int64(self.tile_bytes)
                                        w_kb = w_base + kb_off
                                        w_kb_f = w_base_f + kb_off
                                        for ki in cutlass.range_constexpr(prefetch_k16):
                                            ws = self._load_tile_words(
                                                w_kb, w_kb_f, (k_base + ki) * self.k16_byte_stride, policy, lane_lt24, use_k6_v2
                                            )
                                            u0, u1 = ws[0], ws[1]
                                            u0_buf[ni, ki] = u0
                                            if cutlass.const_expr(self.needs_u1):
                                                u1_buf[ni, ki] = u1
                                            if cutlass.const_expr(self.fitq_fine_buf):
                                                f_buf[ni, ki, 0], f_buf[ni, ki, 1] = self._load_fine_words(
                                                    w_kb_f, (k_base + ki) * self.k16_byte_stride, policy, ws
                                                )
                            for ki in cutlass.range_constexpr(prefetch_k16):
                                k16 = k_base + ki
                                if cutlass.const_expr(n16_pw == 1):
                                    u1_val = u1_buf[0, ki] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                                    fw = (
                                        (f_buf[0, ki, 0], f_buf[0, ki, 1]) if cutlass.const_expr(self.fitq_fine_buf) else None
                                    )
                                    b0, b1, b2, b3 = self._decode_words_bf16(
                                        u0_buf[0, ki], u1_val, prev_lane, shift,
                                        k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
                                        p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag, use_k6_v2, fine=fw,
                                    )
                                    for mb in cutlass.range_constexpr(eff_active):
                                        a0 = ld_shared_u32(sx_rd + Int32(((2 * k16) * m_pad + mb * 16) * 16))
                                        a1 = ld_shared_u32(sx_rd + Int32(((2 * k16) * m_pad + mb * 16 + 8) * 16))
                                        a2 = ld_shared_u32(sx_rd + Int32(((2 * k16 + 1) * m_pad + mb * 16) * 16))
                                        a3 = ld_shared_u32(sx_rd + Int32(((2 * k16 + 1) * m_pad + mb * 16 + 8) * 16))
                                        d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                            acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3],
                                            a0, a1, a2, a3, b0, b1,
                                        )
                                        acc[mb, 0, 0], acc[mb, 0, 1], acc[mb, 0, 2], acc[mb, 0, 3] = d0, d1, d2, d3
                                        d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                            acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3],
                                            a0, a1, a2, a3, b2, b3,
                                        )
                                        acc[mb, 1, 0], acc[mb, 1, 1], acc[mb, 1, 2], acc[mb, 1, 3] = d0, d1, d2, d3
                                else:
                                    a_buf = cute.make_rmem_tensor((eff_active, 4), Uint32)
                                    for mb in cutlass.range_constexpr(eff_active):
                                        a_buf[mb, 0] = ld_shared_u32(sx_rd + Int32(((2 * k16) * m_pad + mb * 16) * 16))
                                        a_buf[mb, 1] = ld_shared_u32(sx_rd + Int32(((2 * k16) * m_pad + mb * 16 + 8) * 16))
                                        a_buf[mb, 2] = ld_shared_u32(sx_rd + Int32(((2 * k16 + 1) * m_pad + mb * 16) * 16))
                                        a_buf[mb, 3] = ld_shared_u32(sx_rd + Int32(((2 * k16 + 1) * m_pad + mb * 16 + 8) * 16))
                                    for ni in cutlass.range_constexpr(n16_pw):
                                        u1_val = u1_buf[ni, ki] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                                        fw = (
                                            (f_buf[ni, ki, 0], f_buf[ni, ki, 1]) if cutlass.const_expr(self.fitq_fine_buf) else None
                                        )
                                        b0, b1, b2, b3 = self._decode_words_bf16(
                                            u0_buf[ni, ki], u1_val, prev_lane, shift,
                                            k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
                                            p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag, use_k6_v2, fine=fw,
                                        )
                                        for mb in cutlass.range_constexpr(eff_active):
                                            a0, a1, a2, a3 = a_buf[mb, 0], a_buf[mb, 1], a_buf[mb, 2], a_buf[mb, 3]
                                            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                                acc[mb, 2 * ni, 0], acc[mb, 2 * ni, 1], acc[mb, 2 * ni, 2], acc[mb, 2 * ni, 3],
                                                a0, a1, a2, a3, b0, b1,
                                            )
                                            acc[mb, 2 * ni, 0], acc[mb, 2 * ni, 1], acc[mb, 2 * ni, 2], acc[mb, 2 * ni, 3] = d0, d1, d2, d3
                                            d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                                acc[mb, 2 * ni + 1, 0], acc[mb, 2 * ni + 1, 1], acc[mb, 2 * ni + 1, 2], acc[mb, 2 * ni + 1, 3],
                                                a0, a1, a2, a3, b2, b3,
                                            )
                                            acc[mb, 2 * ni + 1, 0], acc[mb, 2 * ni + 1, 1], acc[mb, 2 * ni + 1, 2], acc[mb, 2 * ni + 1, 3] = d0, d1, d2, d3

                        scale = _side_value(scales_ptr, kb)
                        for mb in cutlass.range_constexpr(eff_active):
                            for n in cutlass.range_constexpr(2 * n16_pw):
                                for v in cutlass.range_constexpr(4):
                                    total[mb, n, v] = fma_rn_f32(acc[mb, n, v], scale, total[mb, n, v])
                        if cutlass.const_expr(stages == 1):
                            cute.arch.sync_threads()

                if cutlass.const_expr(stages == 2 and (self.k % 1024 != 0)):
                    cute.arch.sync_threads()

                if cutlass.const_expr(serial_splits):
                    for mb in cutlass.range_constexpr(g_reg_m):
                        for n in cutlass.range_constexpr(2 * n16_pw):
                            for v in cutlass.range_constexpr(4):
                                grand[mb, n, v] = add_rn_f32(grand[mb, n, v], total[mb, n, v])
                    if cutlass.const_expr(g_reg_m < eff_active):
                        if cutlass.const_expr(sp_i == 0):
                            for mb in cutlass.range_constexpr(g_reg_m, eff_active):
                                for n in cutlass.range_constexpr(2 * n16_pw):
                                    off = ((mb - g_reg_m) * (2 * n16_pw) + n) * 512
                                    st_shared_v2_f32_offset(grand_smem_warp, off, add_rn_f32(Float32(0.0), total[mb, n, 0]), add_rn_f32(Float32(0.0), total[mb, n, 1]))
                                    st_shared_v2_f32_offset(grand_smem_warp, off + 256, add_rn_f32(Float32(0.0), total[mb, n, 2]), add_rn_f32(Float32(0.0), total[mb, n, 3]))
                        elif cutlass.const_expr(sp_i + 1 < n_sp):
                            for mb in cutlass.range_constexpr(g_reg_m, eff_active):
                                for n in cutlass.range_constexpr(2 * n16_pw):
                                    off = ((mb - g_reg_m) * (2 * n16_pw) + n) * 512
                                    g0, g1 = ld_shared_v2_f32_offset(grand_smem_warp, off)
                                    g2, g3 = ld_shared_v2_f32_offset(grand_smem_warp, off + 256)
                                    st_shared_v2_f32_offset(grand_smem_warp, off, add_rn_f32(g0, total[mb, n, 0]), add_rn_f32(g1, total[mb, n, 1]))
                                    st_shared_v2_f32_offset(grand_smem_warp, off + 256, add_rn_f32(g2, total[mb, n, 2]), add_rn_f32(g3, total[mb, n, 3]))
                        else:
                            for mb in cutlass.range_constexpr(g_reg_m, eff_active):
                                for n in cutlass.range_constexpr(2 * n16_pw):
                                    off = ((mb - g_reg_m) * (2 * n16_pw) + n) * 512
                                    g0, g1 = ld_shared_v2_f32_offset(grand_smem_warp, off)
                                    g2, g3 = ld_shared_v2_f32_offset(grand_smem_warp, off + 256)
                                    total[mb, n, 0] = add_rn_f32(g0, total[mb, n, 0])
                                    total[mb, n, 1] = add_rn_f32(g1, total[mb, n, 1])
                                    total[mb, n, 2] = add_rn_f32(g2, total[mb, n, 2])
                                    total[mb, n, 3] = add_rn_f32(g3, total[mb, n, 3])

            if cutlass.const_expr(self.fitq_quad):
                # FITQ 2.0: the lane's accumulators (half h, v) of N16 tile ni are outputs ni*16 + 4c + 2(v & 1) + h,
                # stored per row as the quad (h0 v, h1 v, h0 v+1, h1 v+1) (v = 0 row g, v = 2 row g + 8).
                col_q = n16_base * Int32(16) + (lane & Int32(3)) * Int32(4)
            else:
                col_base = n16_base * Int32(16) + (lane & Int32(3)) * Int32(2)
            if cutlass.const_expr((serial_splits or self.splits == 1) and self.fitq_quad):
                for ni in cutlass.range_constexpr(n16_pw):
                    sc = self._scale_quad(payload_ptr, col_q + Int32(ni * 16))
                    for mb in cutlass.range_constexpr(eff_active):
                        row0 = lane_r + Int32(mb * 16)
                        o_addr = output_ptr + (
                            row0.to(Int64) * Int64(self.n) + (col_q + Int32(ni * 16)).to(Int64)
                        ) * Int64(4)
                        for r_half in cutlass.range_constexpr(2):
                            if row0 + Int32(8 * r_half) < rows:
                                vals = cute.make_rmem_tensor((2, 2), Float32)
                                for n in cutlass.range_constexpr(2):
                                    for e in cutlass.range_constexpr(2):
                                        v = 2 * r_half + e
                                        if cutlass.const_expr(serial_splits and mb < g_reg_m):
                                            vals[n, e] = grand[mb, 2 * ni + n, v]
                                        elif cutlass.const_expr(serial_splits):
                                            vals[n, e] = total[mb, 2 * ni + n, v]
                                        else:
                                            vals[n, e] = add_rn_f32(Float32(0.0), total[mb, 2 * ni + n, v])
                                st_global_v4_f32(
                                    o_addr + Int64(r_half * 8 * self.n * 4),
                                    vals[0, 0] * sc[0], vals[1, 0] * sc[1], vals[0, 1] * sc[2], vals[1, 1] * sc[3],
                                )
            elif cutlass.const_expr(serial_splits or self.splits == 1):
                for ni in cutlass.range_constexpr(n16_pw):
                    sc = self._load_srow_pair(payload_ptr, col_base + Int32(ni * 16))
                    for mb in cutlass.range_constexpr(eff_active):
                        row0 = lane_r + Int32(mb * 16)
                        row1 = row0 + Int32(8)
                        o_addr = output_ptr + (
                            row0.to(Int64) * Int64(self.n) + (col_base + Int32(ni * 16)).to(Int64)
                        ) * Int64(4)
                        if row0 < rows:
                            for n in cutlass.range_constexpr(2):
                                if cutlass.const_expr(serial_splits and mb < g_reg_m):
                                    v0, v1 = grand[mb, 2 * ni + n, 0], grand[mb, 2 * ni + n, 1]
                                elif cutlass.const_expr(serial_splits):
                                    v0, v1 = total[mb, 2 * ni + n, 0], total[mb, 2 * ni + n, 1]
                                else:
                                    v0 = add_rn_f32(Float32(0.0), total[mb, 2 * ni + n, 0])
                                    v1 = add_rn_f32(Float32(0.0), total[mb, 2 * ni + n, 1])
                                if cutlass.const_expr(self.fitq is not None):
                                    v0, v1 = v0 * sc[n, 0], v1 * sc[n, 1]
                                st_global_v2_f32(o_addr + Int64(n * 32), v0, v1)
                        if row1 < rows:
                            o_addr1 = o_addr + Int64(8 * self.n * 4)
                            for n in cutlass.range_constexpr(2):
                                if cutlass.const_expr(serial_splits and mb < g_reg_m):
                                    v2, v3 = grand[mb, 2 * ni + n, 2], grand[mb, 2 * ni + n, 3]
                                elif cutlass.const_expr(serial_splits):
                                    v2, v3 = total[mb, 2 * ni + n, 2], total[mb, 2 * ni + n, 3]
                                else:
                                    v2 = add_rn_f32(Float32(0.0), total[mb, 2 * ni + n, 2])
                                    v3 = add_rn_f32(Float32(0.0), total[mb, 2 * ni + n, 3])
                                if cutlass.const_expr(self.fitq is not None):
                                    v2, v3 = v2 * sc[n, 0], v3 * sc[n, 1]
                                st_global_v2_f32(o_addr1 + Int64(n * 32), v2, v3)
            elif cutlass.const_expr(self.fitq_quad):
                for mb in cutlass.range_constexpr(eff_active):
                    row0 = lane_r + Int32(mb * 16)
                    row1 = row0 + Int32(8)
                    p_addr = partial_ptr + (
                        (row0.to(Int64) * Int64(self.splits) + split_arg.to(Int64)) * Int64(self.n)
                        + col_q.to(Int64)
                    ) * Int64(4)
                    if row0 < rows:
                        for ni in cutlass.range_constexpr(n16_pw):
                            st_global_v4_f32(p_addr + Int64(ni * 64), total[mb, 2 * ni, 0], total[mb, 2 * ni + 1, 0],
                                             total[mb, 2 * ni, 1], total[mb, 2 * ni + 1, 1])
                    if row1 < rows:
                        p_addr1 = p_addr + Int64(8 * self.splits * self.n * 4)
                        for ni in cutlass.range_constexpr(n16_pw):
                            st_global_v4_f32(p_addr1 + Int64(ni * 64), total[mb, 2 * ni, 2], total[mb, 2 * ni + 1, 2],
                                             total[mb, 2 * ni, 3], total[mb, 2 * ni + 1, 3])
            else:
                for mb in cutlass.range_constexpr(eff_active):
                    row0 = lane_r + Int32(mb * 16)
                    row1 = row0 + Int32(8)
                    p_addr = partial_ptr + (
                        (row0.to(Int64) * Int64(self.splits) + split_arg.to(Int64)) * Int64(self.n)
                        + col_base.to(Int64)
                    ) * Int64(4)
                    if row0 < rows:
                        for n in cutlass.range_constexpr(2 * n16_pw):
                            st_global_v2_f32(p_addr + Int64(n * 32), total[mb, n, 0], total[mb, n, 1])
                    if row1 < rows:
                        p_addr1 = p_addr + Int64(8 * self.splits * self.n * 4)
                        for n in cutlass.range_constexpr(2 * n16_pw):
                            st_global_v2_f32(p_addr1 + Int64(n * 32), total[mb, n, 2], total[mb, n, 3])
            task += step

    @cute.kernel
    def decode_smem(
        self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor,
        partial: cute.Tensor, output: cute.Tensor, rows: Int32, rotation_id: Int32,
        active: cutlass.Constexpr, n_warps: cutlass.Constexpr, n16_pw: cutlass.Constexpr,
        serial_splits: cutlass.Constexpr, live_rows_ptr: cute.Pointer | None = None,
    ):
        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        tid = Int32(tid)
        lane, warp = tid & Int32(31), tid >> Int32(5)
        c, r_grp = tid & Int32(15), tid >> Int32(4)

        M = 16 * active
        M_PAD = M + 1
        # Keep grand SMEM <= 4 KiB (only spills mb == 3) so even serial_splits M64
        # (qwen_head) fits 4 CTAs/SM (21.9 KiB/CTA * 4 = 87.6 KiB <= 99 KiB)!
        grand_m_start = 3 if (serial_splits and active == 4) else active
        use_grand_smem = serial_splits and (grand_m_start < active)
        # Alternate activation tiles to drop the post-MMA barrier per K128.
        # Including the 1 KiB driver reserve per CTA, 100 KiB of shared
        # memory fits at most two M64 CTAs (34,304 B each) or three M48.
        # Keep the existing fence for partial K1024 splits.
        dual_fitq = self.fitq == FITQ_Q4K6 and n16_pw == 1 and not serial_splits
        stages = 2 if ((active <= 2 or dual_fitq) and not use_grand_smem) else 1
        stage_bytes = 16 * M_PAD * 16
        is_live = live_rows_ptr is not None
        # Ensure live_rows fast paths (<=8, <=16, <=32) ALWAYS have room for 2-stage double-buffering!
        min_x_u32 = (2 * 16 * 33 * 4) if (is_live and active >= 3) else 0
        extra_f32 = (n_warps * (active - grand_m_start) * 2 * n16_pw * 128) if use_grand_smem else 0

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._a_storage(M, stages=stages, extra_f32=extra_f32, min_x_u32=min_x_u32))
        sx = shared_ptr_to_u32(storage.x.data_ptr())
        sx_store = sx + (c * Int32(M_PAD) + r_grp) * Int32(16)
        sx_read = sx + lane * Int32(4)
        if cutlass.const_expr(use_grand_smem):
            grand_smem_warp = (
                shared_ptr_to_u32(storage.grand.data_ptr())
                + warp * Int32((active - grand_m_start) * 2 * n16_pw * 512)
                + lane * Int32(8)
            )
        else:
            grand_smem_warp = Int32(0)

        use_k6_v2 = self._use_k5_v2(is_n16_par=False) if self.bits == 5 else self._use_k6_v2(n16_pw)
        x = inputs[rotation_id]
        payload_ptr = payload.iterator.toint()
        w_base, w_base_f = self._lane_w_bases(payload_ptr, lane, use_k6_v2)
        (
            prev_lane, shift, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
            lane_lt24, p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag,
        ) = self._lane_consts(lane, use_k6_v2)
        policy = weight_stream_policy(Int32(1))

        n_tiles = self.n // (16 * n_warps * n16_pw)
        tiles = Int32(n_tiles) if cutlass.const_expr(serial_splits) else Int32(n_tiles * self.splits)
        scales_ptr = scales.iterator.toint()
        partial_ptr = partial.iterator.toint()
        output_ptr = output.iterator.toint()

        if rows > Int32(0):
            if cutlass.const_expr(is_live):
                # Branch ONCE outside K-loop: zero branches inside for k16!
                # Reuse storage.x with 2-stage double-buffering (1 barrier/K128) for smaller live rows.
                if rows <= Int32(8):
                    sx_st_m8 = sx + (c * Int32(9) + r_grp) * Int32(16)
                    self._smem_m8_loop(
                        task, step, tiles, n_tiles, n_warps, n16_pw, serial_splits,
                        2, 16 * 9 * 16,
                        warp, lane, c, r_grp, sx_st_m8, sx_read, 9,
                        x, payload_ptr, w_base, w_base_f,
                        scales_ptr, partial_ptr, output_ptr, rows, policy,
                        prev_lane, shift, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
                        lane_lt24, p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag, use_k6_v2,
                    )
                elif cutlass.const_expr(active >= 2):
                    if rows <= Int32(16):
                        sx_st_16 = sx + (c * Int32(17) + r_grp) * Int32(16)
                        self._smem_active_loop(
                            task, step, tiles, n_tiles, 1, n_warps, n16_pw, True, serial_splits,
                            2, 16 * 17 * 16, grand_smem_warp, 1,
                            warp, lane, c, r_grp, sx_st_16, sx_read, 17,
                            x, payload_ptr, w_base, w_base_f, scales_ptr, partial_ptr, output_ptr,
                            rows, policy,
                            prev_lane, shift, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
                            lane_lt24, p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag, use_k6_v2,
                        )
                    elif cutlass.const_expr(active >= 3):
                        if rows <= Int32(32):
                            sx_st_32 = sx + (c * Int32(33) + r_grp) * Int32(16)
                            self._smem_active_loop(
                                task, step, tiles, n_tiles, 2, n_warps, n16_pw, True, serial_splits,
                                2, 16 * 33 * 16, grand_smem_warp, 2,
                                warp, lane, c, r_grp, sx_st_32, sx_read, 33,
                                x, payload_ptr, w_base, w_base_f, scales_ptr, partial_ptr, output_ptr,
                                rows, policy,
                                prev_lane, shift, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
                                lane_lt24, p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag, use_k6_v2,
                            )
                        else:
                            self._smem_active_loop(
                                task, step, tiles, n_tiles, active, n_warps, n16_pw, True, serial_splits,
                                stages, stage_bytes, grand_smem_warp, grand_m_start,
                                warp, lane, c, r_grp, sx_store, sx_read, M_PAD,
                                x, payload_ptr, w_base, w_base_f, scales_ptr, partial_ptr, output_ptr,
                                rows, policy,
                                prev_lane, shift, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
                                lane_lt24, p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag, use_k6_v2,
                            )
                    else:
                        self._smem_active_loop(
                            task, step, tiles, n_tiles, active, n_warps, n16_pw, True, serial_splits,
                            stages, stage_bytes, grand_smem_warp, grand_m_start,
                            warp, lane, c, r_grp, sx_store, sx_read, M_PAD,
                            x, payload_ptr, w_base, w_base_f, scales_ptr, partial_ptr, output_ptr,
                            rows, policy,
                            prev_lane, shift, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
                            lane_lt24, p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag, use_k6_v2,
                        )
                else:
                    self._smem_active_loop(
                        task, step, tiles, n_tiles, active, n_warps, n16_pw, True, serial_splits,
                        stages, stage_bytes, grand_smem_warp, grand_m_start,
                        warp, lane, c, r_grp, sx_store, sx_read, M_PAD,
                        x, payload_ptr, w_base, w_base_f, scales_ptr, partial_ptr, output_ptr,
                        rows, policy,
                        prev_lane, shift, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
                        lane_lt24, p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag, use_k6_v2,
                    )
            else:
                self._smem_active_loop(
                    task, step, tiles, n_tiles, active, n_warps, n16_pw, False, serial_splits,
                    stages, stage_bytes, grand_smem_warp, grand_m_start,
                    warp, lane, c, r_grp, sx_store, sx_read, M_PAD,
                    x, payload_ptr, w_base, w_base_f, scales_ptr, partial_ptr, output_ptr,
                    rows, policy,
                    prev_lane, shift, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
                    lane_lt24, p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag, use_k6_v2,
                )

    # ------------------------------------------------------------------ #
    # 5. Vectorized split-K reduce (MCG/MUL1 and FITQ fused srow)
    # ------------------------------------------------------------------ #

    @cute.kernel
    def reduce_128(
        self, partial: cute.Tensor, payload: cute.Tensor, output: cute.Tensor,
        rows: Int32, live_rows_ptr: cute.Pointer | None = None,
    ):
        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        n_blocks = Int32(self.n // 128)
        p_ptr = partial.iterator.toint()
        o_ptr = output.iterator.toint()
        srow_ptr = payload.iterator.toint() + Int64(self.row_scale_offset)
        unit = u32_as_f32(Uint32(self.output_unit_bits))
        while task < rows * n_blocks:
            row = task // n_blocks
            col = (task % n_blocks) * Int32(128) + Int32(tid) * Int32(4)
            t0, t1, t2, t3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            row_base = p_ptr + (row.to(Int64) * Int64(self.splits * self.n) + col.to(Int64)) * Int64(4)
            for split in cutlass.range_constexpr(self.splits):
                v0, v1, v2, v3 = ld_global_nc_v4_u32(row_base + Int64(split * self.n * 4))
                t0 = add_rn_f32(t0, u32_as_f32(v0))
                t1 = add_rn_f32(t1, u32_as_f32(v1))
                t2 = add_rn_f32(t2, u32_as_f32(v2))
                t3 = add_rn_f32(t3, u32_as_f32(v3))
            out_addr = o_ptr + (row.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(4)
            if cutlass.const_expr(self.fitq is not None):
                rs0, rs1, rs2, rs3 = load_srow_quad(srow_ptr, col)
                if cutlass.const_expr(self.fitq == FITQ_PLAIN8):
                    st_global_v4_f32(out_addr, t0 * rs0, t1 * rs1, t2 * rs2, t3 * rs3)
                else:
                    st_global_v4_f32(
                        out_addr,
                        t0 * (rs0 * unit), t1 * (rs1 * unit), t2 * (rs2 * unit), t3 * (rs3 * unit),
                    )
            else:
                st_global_v4_f32(out_addr, t0, t1, t2, t3)
            task += step

    @cute.kernel
    def reduce_512(
        self, partial: cute.Tensor, payload: cute.Tensor, output: cute.Tensor,
        rows: Int32, live_rows_ptr: cute.Pointer | None = None,
    ):
        rows = _kernel_rows(rows, live_rows_ptr)
        tid, _, _ = cute.arch.thread_idx()
        task, _, _ = cute.arch.block_idx()
        step, _, _ = cute.arch.grid_dim()
        n_blocks = Int32(self.n // 512)
        p_ptr = partial.iterator.toint()
        o_ptr = output.iterator.toint()
        srow_ptr = payload.iterator.toint() + Int64(self.row_scale_offset)
        unit = u32_as_f32(Uint32(self.output_unit_bits))
        while task < rows * n_blocks:
            row = task // n_blocks
            col = (task % n_blocks) * Int32(512) + Int32(tid) * Int32(4)
            t0, t1, t2, t3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            row_base = p_ptr + (row.to(Int64) * Int64(self.splits * self.n) + col.to(Int64)) * Int64(4)
            for split in cutlass.range_constexpr(self.splits):
                v0, v1, v2, v3 = ld_global_nc_v4_u32(row_base + Int64(split * self.n * 4))
                t0 = add_rn_f32(t0, u32_as_f32(v0))
                t1 = add_rn_f32(t1, u32_as_f32(v1))
                t2 = add_rn_f32(t2, u32_as_f32(v2))
                t3 = add_rn_f32(t3, u32_as_f32(v3))
            out_addr = o_ptr + (row.to(Int64) * Int64(self.n) + col.to(Int64)) * Int64(4)
            if cutlass.const_expr(self.fitq is not None):
                rs0, rs1, rs2, rs3 = load_srow_quad(srow_ptr, col)
                if cutlass.const_expr(self.fitq == FITQ_PLAIN8):
                    st_global_v4_f32(out_addr, t0 * rs0, t1 * rs1, t2 * rs2, t3 * rs3)
                else:
                    st_global_v4_f32(
                        out_addr,
                        t0 * (rs0 * unit), t1 * (rs1 * unit), t2 * (rs2 * unit), t3 * (rs3 * unit),
                    )
            else:
                st_global_v4_f32(out_addr, t0, t1, t2, t3)
            task += step

    @cute.jit
    def launch_reduce(
        self, partial: cute.Tensor, payload: cute.Tensor, output: cute.Tensor,
        rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        blocks_128 = rows * Int32(self.n // 128)
        if cutlass.const_expr(self.n % 512 == 0):
            if blocks_128 <= cta_limit:
                self.reduce_128(partial, payload, output, rows, live_rows_ptr).launch(
                    grid=(blocks_128, 1, 1), block=(32, 1, 1), stream=stream
                )
            else:
                blocks_512 = rows * Int32(self.n // 512)
                self.reduce_512(partial, payload, output, rows, live_rows_ptr).launch(
                    grid=(min(blocks_512, cta_limit), 1, 1), block=(128, 1, 1), stream=stream
                )
        else:
            self.reduce_128(partial, payload, output, rows, live_rows_ptr).launch(
                grid=(min(blocks_128, cta_limit), 1, 1), block=(32, 1, 1), stream=stream
            )

    @cute.jit
    def _launch_bucket(
        self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor,
        partial: cute.Tensor, output: cute.Tensor, rows: Int32, rotation_id: Int32,
        cta_limit: Int32, stream: cuda.CUstream,
        active: cutlass.Constexpr, route: cutlass.Constexpr,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        kind = route[0]
        if cutlass.const_expr(kind == "n16_par"):
            b_sub, tile_m16 = route[1], route[2]
            n_tiles = Int32(self.n // 16)
            if cutlass.const_expr(tile_m16 and active > 0):
                tiles = n_tiles * ((rows + Int32(15)) >> Int32(4))
            else:
                tiles = n_tiles
            warps = self.splits * b_sub
            if cutlass.const_expr(warps <= 4):
                min_bmp = 4 if (active <= 1) else 2
            elif cutlass.const_expr(warps <= 8):
                min_bmp = 2
            else:
                min_bmp = 1
            self.decode_n16_par(
                inputs, payload, scales, output, rows, rotation_id,
                active, b_sub, tile_m16, live_rows_ptr,
            ).launch(
                grid=(min(tiles, cta_limit), 1, 1), block=(32 * warps, 1, 1),
                min_blocks_per_mp=min_bmp, stream=stream,
            )
        elif cutlass.const_expr(kind == "n16_unfused"):
            b_sub = route[1]
            tiles = Int32((self.n // 16) * self.splits)
            min_bmp = 4 if b_sub == 1 else 2
            self.decode_n16_unfused(
                inputs, payload, scales, partial, output, rows, rotation_id, b_sub, live_rows_ptr
            ).launch(
                grid=(min(tiles, cta_limit), 1, 1), block=(32 * b_sub, 1, 1),
                min_blocks_per_mp=min_bmp, stream=stream,
            )
            if cutlass.const_expr(self.splits > 1):
                self.launch_reduce(partial, payload, output, rows, cta_limit, stream, live_rows_ptr)
        elif cutlass.const_expr(kind == "smem_m8"):
            n_warps, n16_pw, serial_splits = route[1], route[2], route[3]
            n_tiles = self.n // (16 * n_warps * n16_pw)
            tiles = Int32(n_tiles) if cutlass.const_expr(serial_splits) else Int32(n_tiles * self.splits)
            min_bmp = 4 if (n_warps == 4) else 2
            self.decode_smem_m8(
                inputs, payload, scales, partial, output, rows, rotation_id,
                n_warps, n16_pw, serial_splits, live_rows_ptr,
            ).launch(
                grid=(min(tiles, cta_limit), 1, 1), block=(32 * n_warps, 1, 1),
                min_blocks_per_mp=min_bmp, stream=stream,
            )
            if cutlass.const_expr((not serial_splits) and self.splits > 1):
                self.launch_reduce(partial, payload, output, rows, cta_limit, stream, live_rows_ptr)
        elif cutlass.const_expr(kind == "smem"):
            n_warps, n16_pw, serial_splits = route[1], route[2], route[3]
            n_tiles = self.n // (16 * n_warps * n16_pw)
            tiles = Int32(n_tiles) if cutlass.const_expr(serial_splits) else Int32(n_tiles * self.splits)
            if cutlass.const_expr(n_warps == 4 and n16_pw == 1):
                if cutlass.const_expr(active <= 1 or (active == 2 and self.fitq not in (FITQ_T4, FITQ_Q4K6))):
                    min_bmp = 4
                else:
                    # active >= 3 (M48/M64) and T4/Q4K6 active >= 2 need >128 regs: avoid
                    # forcing maxrregcount=128 (eliminates all live64 stack spills and keeps
                    # natural 3-4 CTAs/SM load-latency hiding).
                    min_bmp = 2
            else:
                min_bmp = 2
            self.decode_smem(
                inputs, payload, scales, partial, output, rows, rotation_id,
                active, n_warps, n16_pw, serial_splits, live_rows_ptr,
            ).launch(
                grid=(min(tiles, cta_limit), 1, 1), block=(32 * n_warps, 1, 1),
                min_blocks_per_mp=min_bmp, stream=stream,
            )
            if cutlass.const_expr((not serial_splits) and self.splits > 1):
                self.launch_reduce(partial, payload, output, rows, cta_limit, stream, live_rows_ptr)

    @cute.jit
    def __call__(
        self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor,
        partial: cute.Tensor, output: cute.Tensor, rows: Int32, rotation_id: Int32,
        cta_limit: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(
            self.routes[1][0] == "n16_par"
            and self.routes[1][2]  # tile_m16 == True -> single cubin for M9..M64
            and self.routes[1] == self.routes[2] == self.routes[3] == self.routes[4]
        ):
            if rows <= Int32(8):
                self._launch_bucket(
                    inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                    0, self.routes[0], live_rows_ptr,
                )
            else:
                self._launch_bucket(
                    inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                    1, self.routes[1], live_rows_ptr,
                )
        else:
            if rows <= Int32(8):
                self._launch_bucket(
                    inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                    0, self.routes[0], live_rows_ptr,
                )
            elif rows <= Int32(16):
                self._launch_bucket(
                    inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                    1, self.routes[1], live_rows_ptr,
                )
            elif rows <= Int32(32):
                self._launch_bucket(
                    inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                    2, self.routes[2], live_rows_ptr,
                )
            elif rows <= Int32(48):
                self._launch_bucket(
                    inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                    3, self.routes[3], live_rows_ptr,
                )
            else:
                self._launch_bucket(
                    inputs, payload, scales, partial, output, rows, rotation_id, cta_limit, stream,
                    4, self.routes[4], live_rows_ptr,
                )
