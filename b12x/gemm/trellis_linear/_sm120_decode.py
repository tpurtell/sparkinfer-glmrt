"""Unified SM120 (RTX PRO 6000) high-roofline dense trellis decode engine.

Covers BF16 standalone projections (``N >= 512``, ``groups == 1``, non-compact-head)
across all three codebooks (``mcg``, ``mul1``, and MC-FITQ ``fitq_t4`` / ``fitq_t6`` /
``fitq_plain8``) and all three compact bit-widths (``K4``, ``K6``, ``K8``) for both
exact and ``*d_live_rows`` decode (``rows = 1..64``).

Strictly gated on SM120 (``cc == (12, 0)``) via :func:`resolve_target_cc` so SM121
compiled objects and cubins remain 100% SHA256 byte-identical.

Architecture:
- ``decode_n16_m8``: direct-L1 N16-per-CTA fused split-K for narrow/medium ``M <= 8``.
- ``decode_n16_m16_tiled``: single-cubin M16-tiled fused-split N16 for small-N shapes
  (``qwen4_shared_gu`` M16..M64, ``qwen4_qkv`` M16) at ~110 regs, zero ``partial``/``reduce``,
  and zero-overhead live-row CTA exit.
- ``decode_smem_m8``: 2 KiB SMEM-A N64/CTA (``4 warps x N16``, ``min_blocks_per_mp=4``,
  16 warps/SM, 8-tile K128 prefetch) for wide shapes at ``M = 1..8``, eliminating the
  direct-L1 4x activation re-read and 1-CTA/SM occupancy wall.
- ``decode_smem``: SMEM-A N32/N64/N128 split-K decode for ``M = 9..64`` with top-level
  (zero-inner-branch) ``*d_live_rows`` dispatch so bucket-64 with small live rows runs the
  exact M8/M16/M32 loop with full 8-tile prefetch and zero dynamic branches inside K16.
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
    f16x2_to_f32x2,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_shared_u32,
    packed_dequant_trellis_mul1_k4_bw_aw_to_half2x4,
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
from b12x.moe._shared.kernels.w4a16.exlr8 import _side_value

from ._fitq import (
    FITQ_BITS,
    FITQ_OUTPUT_UNIT_BITS,
    FITQ_PLAIN8,
    FITQ_T4,
    FITQ_T6,
    fitq_cf_to_bf16x2x4_hoisted,
    fitq_lane_decode_consts,
    fitq_plain8_to_bf16x2x4,
    fitq_split_to_bf16x2x4_hoisted,
    is_fitq,
)
from ._fitq_decode import _ld_l2_u32_off_pf
from ._native import (
    _dequant_k8_words_to_half2x4,
    _k6_align_shfl,
    _k8_shfl_prev_pure,
    _kernel_rows,
    _ld_l2_v2_off_pf,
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
    if bits not in (4, 6, 8):
        return False
    if cb not in ("mcg", "mul1", FITQ_T4, FITQ_T6, FITQ_PLAIN8):
        return False
    if is_fitq(cb) and bits != FITQ_BITS[cb]:
        return False
    if n < 512 or n % 128 != 0 or k < 128 or k % 128 != 0:
        return False
    return True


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
      ("n16_m8", fuse, b_sub)           - N16/CTA direct-L1 for rows <= 8
      ("n16_m16", fuse, b_sub)          - M16-tiled N16/CTA direct-L1 for rows 9..64 (1 cubin)
      ("smem_m8", n_warps, n16_pw)      - 2 KiB SMEM-A N64/CTA split-K for wide M <= 8
      ("smem", n_warps, n16_pw, fuse)   - SMEM-A N64/N128 split-K decode for rows 9..64
    """
    if splits == 1:
        return (
            ("n16_m8", True, 4),
            ("n16_m16", True, 4),
            ("n16_m16", True, 4),
            ("n16_m16", True, 4),
            ("n16_m16", True, 4),
        )
    if splits == 2:
        if n <= 1536:
            # qwen4_shared_gu (2048x1024, 1-2 MiB): M16-tiled fused N16 hits 2.0-2.75x speedup.
            return (
                ("n16_m8", True, 4),
                ("n16_m16", True, 4),
                ("n16_m16", True, 4),
                ("n16_m16", True, 4),
                ("n16_m16", True, 4),
            )
        if n <= 6144:
            # qwen4_qkv (2048x6144): fused N16 at M8/M16, SMEM N64 split-K at M32..M64.
            return (
                ("n16_m8", True, 2),
                ("n16_m16", True, 2),
                ("smem", 4, 1, False),
                ("smem", 4, 1, False),
                ("smem", 4, 1, False),
            )
        # qwen4_gdn_in (2048x10240): 2 KiB SMEM-A N64 at M8 (320 CTAs), SMEM N64 at M16..M64.
        return (
            ("smem_m8", 4, 1),
            ("smem", 4, 1, False),
            ("smem", 4, 1, False),
            ("smem", 4, 1, False),
            ("smem", 4, 1, False),
        )
    if splits <= 4:
        if n <= 1536:
            return (
                ("n16_m8", True, 2),
                ("n16_m16", True, 2),
                ("n16_m16", True, 2),
                ("n16_m16", True, 2),
                ("n16_m16", True, 2),
            )
        # qwen4_o (4096x2048, splits=4): N16 fused at M8, SMEM N64 split-K at M16..M64.
        return (
            ("n16_m8", True, 2),
            ("smem", 4, 1, False),
            ("smem", 4, 1, False),
            ("smem", 4, 1, False),
            ("smem", 4, 1, False),
        )
    # Wide MC shapes (splits >= 5: wide_6k, wide_6k12k, wide_8k):
    # - M8: fused N16 (8 warps, zero reduce) hits 87-92% DRAM peak when splits >= 8 and K6/K8
    #   (512 CTAs on wide_8k); 2 KiB SMEM-A N64 (16 warps/SM, 8-tile prefetch) wins elsewhere.
    # - M16/M32: N128/CTA (4 warps x N32) eliminates 576-CTA (3*188+12) wave tails and >752
    #   persistent 2-vs-1 CTA imbalance whenever (n // 128) * splits in [240, 544] (wide_6k=288,
    #   wide_8k=512), hitting 1150+ GB/s at M32; N64/CTA wins on wide_6k12k and M48/M64.
    n128_tiles = (n // 128) * splits
    mid_n16_pw = 2 if (240 <= n128_tiles <= 544) else 1
    if splits >= 8 and n <= 8192 and bits >= 6:
        m8_route = ("n16_m8", True, 1)
    elif (n // 64) * splits >= 384:
        m8_route = ("smem_m8", 4, 1)
    else:
        m8_route = ("n16_m8", False, 2 if splits <= 8 else 1)
    return (
        m8_route,
        ("smem", 4, mid_n16_pw, False),
        ("smem", 4, mid_n16_pw, False),
        ("smem", 4, 1, False),
        ("smem", 4, 1, False),
    )


class Sm120Decode:
    """Unified SM120 high-roofline decode kernels for MCG, MUL1, and MC-FITQ (K4/K6/K8)."""

    def __init__(self, g: dict, routes=None, *, k6_v2: bool | None = None):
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
        # None = auto (True for K6 on N16/N64 where 24-lane LDG.E.64 wins 7-18%, False on N128).
        self.k6_v2_override = k6_v2
        self.routes = (
            tuple(routes)
            if routes is not None
            else _sm120_route_for_shape(self.k, self.n, self.splits, self.bits, self.fitq is not None)
        )

    def _use_k6_v2(self, n16_pw: int = 1) -> bool:
        if self.bits != 6:
            return False
        if self.k6_v2_override is not None:
            return bool(self.k6_v2_override)
        return n16_pw == 1

    def _smem_f32_storage(self, num_f32: int):
        class Storage:
            pass

        Storage.__annotations__ = {
            "smem": cute.struct.Align[cute.struct.MemRange[Float32, max(16, num_f32)], 16],
        }
        return cute.struct(Storage)

    def _a_storage(self, m_rows: int):
        class Storage:
            pass

        Storage.__annotations__ = {
            "x": cute.struct.Align[cute.struct.MemRange[Uint32, 16 * (m_rows + 1) * 4], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def _lane_w_bases(self, payload_ptr: Int64, lane: Int32, use_k6_v2: cutlass.Constexpr):
        if cutlass.const_expr(use_k6_v2):
            b = payload_ptr + lane.to(Int64) * Int64(8)
            return b, b
        if cutlass.const_expr(self.fitq is not None):
            if cutlass.const_expr(self.fitq == FITQ_PLAIN8):
                b = payload_ptr + lane.to(Int64) * Int64(8)
                return b, b
            if cutlass.const_expr(self.fitq == FITQ_T4):
                b = payload_ptr + (lane & Int32(30)).to(Int64) * Int64(4)
                return b, b
            b = payload_ptr + ((lane >> Int32(1)) * Int32(12)).to(Int64)
            bf = b + (Int32(1) + (lane & Int32(1))).to(Int64) * Int64(4)
            return b, bf
        if cutlass.const_expr(self.bits == 4):
            b = payload_ptr + lane.to(Int64) * Int64(4)
            return b, b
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
        if cutlass.const_expr(self.bits == 8 or self.fitq == FITQ_T4):
            return _ld_l2_v2_off_pf(w_kb, byte_off, policy)
        return (
            _ld_l2_u32_off_pf(w_kb, byte_off, policy),
            _ld_l2_u32_off_pf(w_kb_f, byte_off, policy),
        )

    @cute.jit
    def _lane_consts(self, lane: Int32, use_k6_v2: cutlass.Constexpr):
        prev_lane = (lane + Int32(31)) & Int32(31)
        shift = ((lane & Int32(1)) ^ Int32(1)) << Int32(4)
        if cutlass.const_expr(self.fitq in (FITQ_T4, FITQ_T6)):
            prev_lane, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh = fitq_lane_decode_consts(lane)
        else:
            k0_0 = k1_0 = k0_1 = k1_1 = Uint32(0)
            sh0 = sh1 = fsh = Int32(0)
        lane_lt24 = (lane < Int32(24)).to(Int32)
        if cutlass.const_expr(use_k6_v2):
            if cutlass.const_expr(self.fitq == FITQ_T6):
                g = lane >> Int32(1)
                pg = (g + Int32(15)) & Int32(15)
                p_mod3_eq0 = (lane % Int32(3) == Int32(0)).to(Int32)
                idx_a = (g >> Int32(1)) * Int32(3) + (g & Int32(1))
                idx_b = (pg >> Int32(1)) * Int32(3) + (pg & Int32(1))
                r3 = lane & Int32(3)
                idx_c = (g >> Int32(1)) * Int32(3) + cutlass.select_(r3 == Int32(3), Int32(2), r3)
                sel_flag = (r3 == Int32(3)).to(Int32)
            else:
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
        use_k6_v2: cutlass.Constexpr,
    ):
        if cutlass.const_expr(self.fitq is not None):
            if cutlass.const_expr(self.fitq == FITQ_PLAIN8):
                return fitq_plain8_to_bf16x2x4(u0, u1)
            if cutlass.const_expr(use_k6_v2):
                c_src = cutlass.select_(p_mod3_eq0 != Int32(0), u0, u1)
                f_src = cutlass.select_(p_mod3_eq0 != Int32(0), u1, u0)
                coarse = _k8_shfl_prev_pure(c_src, idx_a)
                prev = _k8_shfl_prev_pure(c_src, idx_b)
                fa = _k8_shfl_prev_pure(f_src, idx_c)
                fb = _k8_shfl_prev_pure(u1, idx_c)
                fine = cutlass.select_(sel_flag != Int32(0), fb, fa)
                return fitq_split_to_bf16x2x4_hoisted(
                    coarse, prev, fine, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh, self.fitq
                )
            return fitq_cf_to_bf16x2x4_hoisted(
                u0, u1, prev_lane, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh, self.fitq
            )
        if cutlass.const_expr(self.bits == 4):
            if cutlass.const_expr(self.mul1):
                aw = _k8_shfl_prev_pure(u0, prev_lane)
                h0, h1, h2, h3 = packed_dequant_trellis_mul1_k4_bw_aw_to_half2x4(u0, aw)
            else:
                wb = _k4_shfl_wb(u0, prev_lane)
                h0, h1, h2, h3 = packed_dequant_trellis_to_half2x4(u0, wb, 4)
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

    @cute.jit
    def _load_srow_pair(self, payload_ptr: Int64, col_base: Int32):
        sc = cute.make_rmem_tensor((2, 2), Float32)
        if cutlass.const_expr(self.fitq is not None):
            srow_ptr = payload_ptr + Int64(self.row_scale_offset)
            unit = u32_as_f32(Uint32(self.output_unit_bits))
            for n in cutlass.range_constexpr(2):
                rs0, rs1 = f16x2_to_f32x2(
                    ld_global_nc_u32(srow_ptr + (col_base + Int32(n * 8)).to(Int64) * Int64(2))
                )
                sc[n, 0], sc[n, 1] = (
                    (rs0, rs1)
                    if cutlass.const_expr(self.fitq == FITQ_PLAIN8)
                    else (rs0 * unit, rs1 * unit)
                )
        return sc

    # ------------------------------------------------------------------ #
    # 1. N16-per-CTA direct-L1 decode for rows <= 8
    # ------------------------------------------------------------------ #

    @cute.kernel
    def decode_n16_m8(
        self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor,
        partial: cute.Tensor, output: cute.Tensor, rows: Int32, rotation_id: Int32,
        fuse_splits: cutlass.Constexpr, b_sub: cutlass.Constexpr,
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

        blocks_per_sub = 8 // b_sub
        n_groups = self.splits if fuse_splits else 1
        phase_a_slots = n_groups * (8 - blocks_per_sub) if b_sub > 1 else 0
        phase_b_slots = (self.splits - 1) if (fuse_splits and self.splits > 1) else 0
        total_f32 = (phase_a_slots + phase_b_slots) * 128
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._smem_f32_storage(total_f32))
        smem_lane = shared_ptr_to_u32(storage.smem.data_ptr()) + lane * Int32(8)

        use_k6_v2 = self._use_k6_v2(1) and not (fuse_splits and self.splits >= 8)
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
        tiles = Int32(n_tiles) if cutlass.const_expr(fuse_splits) else Int32(n_tiles * self.splits)

        if rows > Int32(0):
            r0c = min(row0, rows - Int32(1))
            x0_row = x + (r0c.to(Int64) * Int64(self.k) + ((lane & Int32(3)) * Int32(2)).to(Int64)) * Int64(2)

            while task < tiles:
                if cutlass.const_expr(fuse_splits):
                    n16_global = task
                    split = split_local
                else:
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
                        for k16 in cutlass.range_constexpr(8):
                            u0, u1 = self._load_tile_words(
                                w_kb, w_kb_f, k16 * self.k16_byte_stride, policy, lane_lt24, use_k6_v2
                            )
                            u0_buf[k16] = u0
                            if cutlass.const_expr(self.needs_u1):
                                u1_buf[k16] = u1
                        for k16 in cutlass.range_constexpr(8):
                            a0 = ld_global_nc_u32_offset(x0_kb, k16 * 32)
                            a2 = ld_global_nc_u32_offset(x0_kb, k16 * 32 + 16)
                            u1_val = u1_buf[k16] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                            b0, b1, b2, b3 = self._decode_words_bf16(
                                u0_buf[k16], u1_val, prev_lane, shift,
                                k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
                                p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag, use_k6_v2,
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
                                for v in cutlass.range_constexpr(2):
                                    total[n, v] = fma_rn_f32(acc[n, v], scale, total[n, v])
                        else:
                            if sub == Int32(0):
                                scale = _side_value(scales.iterator.toint(), kb)
                                for n in cutlass.range_constexpr(2):
                                    for v in cutlass.range_constexpr(2):
                                        total[n, v] = fma_rn_f32(acc[n, v], scale, total[n, v])
                            else:
                                b_rem_dyn = (sub - Int32(1)) * Int32(blocks_per_sub) + b_local
                                slot_addr = smem_lane + (
                                    split_local * Int32(8 - blocks_per_sub) + b_rem_dyn
                                ) * Int32(512)
                                for n in cutlass.range_constexpr(2):
                                    st_shared_v2_f32_offset(slot_addr, n * 256, acc[n, 0], acc[n, 1])

                if cutlass.const_expr(b_sub > 1):
                    cute.arch.sync_threads()
                    if sub == Int32(0):
                        group_base = smem_lane + split_local * Int32((8 - blocks_per_sub) * 512)
                        for b_rem in cutlass.range_constexpr(8 - blocks_per_sub):
                            kb_rem = split * Int32(8) + Int32(blocks_per_sub + b_rem)
                            if cutlass.const_expr(self.k % 1024 == 0):
                                scale_rem = _side_value(scales.iterator.toint(), kb_rem)
                                for n in cutlass.range_constexpr(2):
                                    t0, t1 = ld_shared_v2_f32_offset(group_base, b_rem * 512 + n * 256)
                                    total[n, 0] = fma_rn_f32(t0, scale_rem, total[n, 0])
                                    total[n, 1] = fma_rn_f32(t1, scale_rem, total[n, 1])
                            else:
                                if kb_rem < Int32(self.k // 128):
                                    scale_rem = _side_value(scales.iterator.toint(), kb_rem)
                                    for n in cutlass.range_constexpr(2):
                                        t0, t1 = ld_shared_v2_f32_offset(group_base, b_rem * 512 + n * 256)
                                        total[n, 0] = fma_rn_f32(t0, scale_rem, total[n, 0])
                                        total[n, 1] = fma_rn_f32(t1, scale_rem, total[n, 1])

                col_base = n16_global * Int32(16) + (lane & Int32(3)) * Int32(2)
                if cutlass.const_expr(not fuse_splits):
                    if sub == Int32(0) and row0 < rows:
                        p_addr = partial.iterator.toint() + (
                            (row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n)
                            + col_base.to(Int64)
                        ) * Int64(4)
                        for n in cutlass.range_constexpr(2):
                            st_global_v2_f32(p_addr + Int64(n * 32), total[n, 0], total[n, 1])
                elif cutlass.const_expr(self.splits == 1):
                    if sub == Int32(0) and row0 < rows:
                        o_addr = output.iterator.toint() + (
                            row0.to(Int64) * Int64(self.n) + col_base.to(Int64)
                        ) * Int64(4)
                        sc = self._load_srow_pair(payload_ptr, col_base)
                        for n in cutlass.range_constexpr(2):
                            v0 = add_rn_f32(Float32(0.0), total[n, 0])
                            v1 = add_rn_f32(Float32(0.0), total[n, 1])
                            if cutlass.const_expr(self.fitq is not None):
                                v0, v1 = v0 * sc[n, 0], v1 * sc[n, 1]
                            st_global_v2_f32(o_addr + Int64(n * 32), v0, v1)
                else:
                    if sub == Int32(0) and split_local > Int32(0):
                        pb_addr = smem_lane + Int32(phase_a_slots * 512) + (split_local - Int32(1)) * Int32(512)
                        for n in cutlass.range_constexpr(2):
                            st_shared_v2_f32_offset(pb_addr, n * 256, total[n, 0], total[n, 1])
                    cute.arch.sync_threads()
                    if sub == Int32(0) and split_local == Int32(0) and row0 < rows:
                        pb_base = smem_lane + Int32(phase_a_slots * 512)
                        o_addr = output.iterator.toint() + (
                            row0.to(Int64) * Int64(self.n) + col_base.to(Int64)
                        ) * Int64(4)
                        sc = self._load_srow_pair(payload_ptr, col_base)
                        for n in cutlass.range_constexpr(2):
                            s0 = add_rn_f32(Float32(0.0), total[n, 0])
                            s1 = add_rn_f32(Float32(0.0), total[n, 1])
                            for sp in cutlass.range_constexpr(self.splits - 1):
                                p0, p1 = ld_shared_v2_f32_offset(pb_base, sp * 512 + n * 256)
                                s0 = add_rn_f32(s0, p0)
                                s1 = add_rn_f32(s1, p1)
                            if cutlass.const_expr(self.fitq is not None):
                                s0, s1 = s0 * sc[n, 0], s1 * sc[n, 1]
                            st_global_v2_f32(o_addr + Int64(n * 32), s0, s1)

                if task + step < tiles:
                    cute.arch.sync_threads()
                task += step

    # ------------------------------------------------------------------ #
    # 2. M16-tiled N16-per-CTA direct-L1 decode for rows = 9..64 (1 cubin!)
    # ------------------------------------------------------------------ #

    @cute.kernel
    def decode_n16_m16_tiled(
        self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor,
        partial: cute.Tensor, output: cute.Tensor, rows: Int32, rotation_id: Int32,
        fuse_splits: cutlass.Constexpr, b_sub: cutlass.Constexpr,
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

        blocks_per_sub = 8 // b_sub
        n_groups = self.splits if fuse_splits else 1
        phase_a_slots = n_groups * (8 - blocks_per_sub) if b_sub > 1 else 0
        phase_b_slots = (self.splits - 1) if (fuse_splits and self.splits > 1) else 0
        total_f32 = (phase_a_slots + phase_b_slots) * 256
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._smem_f32_storage(total_f32))
        smem_lane = shared_ptr_to_u32(storage.smem.data_ptr()) + lane * Int32(8)

        use_k6_v2 = self._use_k6_v2(1)
        x = inputs[rotation_id]
        payload_ptr = payload.iterator.toint()
        w_base, w_base_f = self._lane_w_bases(payload_ptr, lane, use_k6_v2)
        (
            prev_lane, shift, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
            lane_lt24, p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag,
        ) = self._lane_consts(lane, use_k6_v2)
        policy = weight_stream_policy(Int32(1))

        lane_r = lane >> Int32(2)
        lane_k_bytes = ((lane & Int32(3)) * Int32(2)).to(Int64) * Int64(2)
        row_bytes = Int64(self.k * 2)
        n_tiles = self.n // 16
        base_tiles = Int32(n_tiles) if cutlass.const_expr(fuse_splits) else Int32(n_tiles * self.splits)

        if rows > Int32(0):
            m_blocks_live = (rows + Int32(15)) >> Int32(4)
            live_tiles = base_tiles * m_blocks_live

            while task < live_tiles:
                mb = task % m_blocks_live
                wt = task // m_blocks_live
                if cutlass.const_expr(fuse_splits):
                    n16_global = wt
                    split = split_local
                else:
                    if cutlass.const_expr(self.input_units):
                        n16_global = wt % Int32(n_tiles)
                        split = wt // Int32(n_tiles)
                    else:
                        split = wt % Int32(self.splits)
                        n16_global = wt // Int32(self.splits)

                row0 = mb * Int32(16) + lane_r
                row1 = row0 + Int32(8)
                r0c = min(row0, rows - Int32(1))
                r1c = min(row1, rows - Int32(1))
                x0_row = x + r0c.to(Int64) * row_bytes + lane_k_bytes
                x1_row = x + r1c.to(Int64) * row_bytes + lane_k_bytes

                nb = n16_global >> Int32(3)
                n16_sub = n16_global & Int32(7)

                total = cute.make_rmem_tensor((2, 4), Float32)
                total.fill(Float32(0.0))

                for b_local in cutlass.range(blocks_per_sub, unroll=1):
                    block = Int32(sub * blocks_per_sub) + b_local
                    kb = split * Int32(8) + block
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
                        for k16 in cutlass.range_constexpr(8):
                            u0, u1 = self._load_tile_words(
                                w_kb, w_kb_f, k16 * self.k16_byte_stride, policy, lane_lt24, use_k6_v2
                            )
                            u0_buf[k16] = u0
                            if cutlass.const_expr(self.needs_u1):
                                u1_buf[k16] = u1
                        for k16 in cutlass.range_constexpr(8):
                            a0 = ld_global_nc_u32_offset(x0_kb, k16 * 32)
                            a2 = ld_global_nc_u32_offset(x0_kb, k16 * 32 + 16)
                            a1 = ld_global_nc_u32_offset(x1_kb, k16 * 32)
                            a3 = ld_global_nc_u32_offset(x1_kb, k16 * 32 + 16)
                            u1_val = u1_buf[k16] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                            b0, b1, b2, b3 = self._decode_words_bf16(
                                u0_buf[k16], u1_val, prev_lane, shift,
                                k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
                                p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag, use_k6_v2,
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
                            scale = _side_value(scales.iterator.toint(), kb)
                            for n in cutlass.range_constexpr(2):
                                for v in cutlass.range_constexpr(4):
                                    total[n, v] = fma_rn_f32(acc[n, v], scale, total[n, v])
                        else:
                            if sub == Int32(0):
                                scale = _side_value(scales.iterator.toint(), kb)
                                for n in cutlass.range_constexpr(2):
                                    for v in cutlass.range_constexpr(4):
                                        total[n, v] = fma_rn_f32(acc[n, v], scale, total[n, v])
                            else:
                                b_rem_dyn = (sub - Int32(1)) * Int32(blocks_per_sub) + b_local
                                slot_addr = smem_lane + (
                                    split_local * Int32(8 - blocks_per_sub) + b_rem_dyn
                                ) * Int32(1024)
                                for n in cutlass.range_constexpr(2):
                                    st_shared_v2_f32_offset(slot_addr, n * 256, acc[n, 0], acc[n, 1])
                                    st_shared_v2_f32_offset(slot_addr, n * 256 + 512, acc[n, 2], acc[n, 3])

                if cutlass.const_expr(b_sub > 1):
                    cute.arch.sync_threads()
                    if sub == Int32(0):
                        group_base = smem_lane + split_local * Int32((8 - blocks_per_sub) * 1024)
                        for b_rem in cutlass.range_constexpr(8 - blocks_per_sub):
                            kb_rem = split * Int32(8) + Int32(blocks_per_sub + b_rem)
                            if cutlass.const_expr(self.k % 1024 == 0):
                                scale_rem = _side_value(scales.iterator.toint(), kb_rem)
                                for n in cutlass.range_constexpr(2):
                                    off = b_rem * 1024 + n * 256
                                    t0, t1 = ld_shared_v2_f32_offset(group_base, off)
                                    t2, t3 = ld_shared_v2_f32_offset(group_base, off + 512)
                                    total[n, 0] = fma_rn_f32(t0, scale_rem, total[n, 0])
                                    total[n, 1] = fma_rn_f32(t1, scale_rem, total[n, 1])
                                    total[n, 2] = fma_rn_f32(t2, scale_rem, total[n, 2])
                                    total[n, 3] = fma_rn_f32(t3, scale_rem, total[n, 3])
                            else:
                                if kb_rem < Int32(self.k // 128):
                                    scale_rem = _side_value(scales.iterator.toint(), kb_rem)
                                    for n in cutlass.range_constexpr(2):
                                        off = b_rem * 1024 + n * 256
                                        t0, t1 = ld_shared_v2_f32_offset(group_base, off)
                                        t2, t3 = ld_shared_v2_f32_offset(group_base, off + 512)
                                        total[n, 0] = fma_rn_f32(t0, scale_rem, total[n, 0])
                                        total[n, 1] = fma_rn_f32(t1, scale_rem, total[n, 1])
                                        total[n, 2] = fma_rn_f32(t2, scale_rem, total[n, 2])
                                        total[n, 3] = fma_rn_f32(t3, scale_rem, total[n, 3])

                col_base = n16_global * Int32(16) + (lane & Int32(3)) * Int32(2)
                if cutlass.const_expr(not fuse_splits):
                    if sub == Int32(0):
                        p_addr = partial.iterator.toint() + (
                            (row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n)
                            + col_base.to(Int64)
                        ) * Int64(4)
                        if row0 < rows:
                            for n in cutlass.range_constexpr(2):
                                st_global_v2_f32(p_addr + Int64(n * 32), total[n, 0], total[n, 1])
                        if row1 < rows:
                            p_addr1 = p_addr + Int64(8 * self.splits * self.n * 4)
                            for n in cutlass.range_constexpr(2):
                                st_global_v2_f32(p_addr1 + Int64(n * 32), total[n, 2], total[n, 3])
                elif cutlass.const_expr(self.splits == 1):
                    if sub == Int32(0):
                        o_addr = output.iterator.toint() + (
                            row0.to(Int64) * Int64(self.n) + col_base.to(Int64)
                        ) * Int64(4)
                        sc = self._load_srow_pair(payload_ptr, col_base)
                        if row0 < rows:
                            for n in cutlass.range_constexpr(2):
                                v0 = add_rn_f32(Float32(0.0), total[n, 0])
                                v1 = add_rn_f32(Float32(0.0), total[n, 1])
                                if cutlass.const_expr(self.fitq is not None):
                                    v0, v1 = v0 * sc[n, 0], v1 * sc[n, 1]
                                st_global_v2_f32(o_addr + Int64(n * 32), v0, v1)
                        if row1 < rows:
                            o_addr1 = o_addr + Int64(8 * self.n * 4)
                            for n in cutlass.range_constexpr(2):
                                v2 = add_rn_f32(Float32(0.0), total[n, 2])
                                v3 = add_rn_f32(Float32(0.0), total[n, 3])
                                if cutlass.const_expr(self.fitq is not None):
                                    v2, v3 = v2 * sc[n, 0], v3 * sc[n, 1]
                                st_global_v2_f32(o_addr1 + Int64(n * 32), v2, v3)
                else:
                    if sub == Int32(0) and split_local > Int32(0):
                        pb_addr = smem_lane + Int32(phase_a_slots * 1024) + (
                            split_local - Int32(1)
                        ) * Int32(1024)
                        for n in cutlass.range_constexpr(2):
                            st_shared_v2_f32_offset(pb_addr, n * 256, total[n, 0], total[n, 1])
                            st_shared_v2_f32_offset(pb_addr, n * 256 + 512, total[n, 2], total[n, 3])
                    cute.arch.sync_threads()
                    if sub == Int32(0) and split_local == Int32(0):
                        pb_base = smem_lane + Int32(phase_a_slots * 1024)
                        o_addr = output.iterator.toint() + (
                            row0.to(Int64) * Int64(self.n) + col_base.to(Int64)
                        ) * Int64(4)
                        sc = self._load_srow_pair(payload_ptr, col_base)
                        if row0 < rows:
                            for n in cutlass.range_constexpr(2):
                                s0 = add_rn_f32(Float32(0.0), total[n, 0])
                                s1 = add_rn_f32(Float32(0.0), total[n, 1])
                                for sp in cutlass.range_constexpr(self.splits - 1):
                                    p0, p1 = ld_shared_v2_f32_offset(pb_base, sp * 1024 + n * 256)
                                    s0 = add_rn_f32(s0, p0)
                                    s1 = add_rn_f32(s1, p1)
                                if cutlass.const_expr(self.fitq is not None):
                                    s0, s1 = s0 * sc[n, 0], s1 * sc[n, 1]
                                st_global_v2_f32(o_addr + Int64(n * 32), s0, s1)
                        if row1 < rows:
                            o_addr1 = o_addr + Int64(8 * self.n * 4)
                            for n in cutlass.range_constexpr(2):
                                s2 = add_rn_f32(Float32(0.0), total[n, 2])
                                s3 = add_rn_f32(Float32(0.0), total[n, 3])
                                for sp in cutlass.range_constexpr(self.splits - 1):
                                    p2, p3 = ld_shared_v2_f32_offset(pb_base, sp * 1024 + n * 256 + 512)
                                    s2 = add_rn_f32(s2, p2)
                                    s3 = add_rn_f32(s3, p3)
                                if cutlass.const_expr(self.fitq is not None):
                                    s2, s3 = s2 * sc[n, 0], s3 * sc[n, 1]
                                st_global_v2_f32(o_addr1 + Int64(n * 32), s2, s3)

                if task + step < live_tiles:
                    cute.arch.sync_threads()
                task += step

    # ------------------------------------------------------------------ #
    # 3. 2 KiB SMEM-A M8 decode (4 warps x N16, 16 warps/SM, wide M <= 8)
    # ------------------------------------------------------------------ #

    @cute.jit
    def _smem_m8_loop(
        self, task: Int32, step: Int32, tiles: Int32, n_tiles: cutlass.Constexpr,
        n_warps: cutlass.Constexpr, n16_pw: cutlass.Constexpr,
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
            if cutlass.const_expr(self.input_units):
                tile_n = task % Int32(n_tiles)
                split = task // Int32(n_tiles)
            else:
                split = task % Int32(self.splits)
                tile_n = task // Int32(self.splits)

            n16_base = (tile_n * Int32(n_warps) + warp) * Int32(n16_pw)
            total = cute.make_rmem_tensor((2 * n16_pw, 2), Float32)
            total.fill(Float32(0.0))

            for block in cutlass.range(8, unroll=1):
                kb = split * Int32(8) + block
                if kb < Int32(self.k // 128):
                    # Prefetch ALL 8 K16 tiles BEFORE staging A + sync_threads!
                    u0_buf = cute.make_rmem_tensor((n16_pw, 8), Uint32)
                    if cutlass.const_expr(self.needs_u1):
                        u1_buf = cute.make_rmem_tensor((n16_pw, 8), Uint32)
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
                        for ki in cutlass.range_constexpr(8):
                            u0, u1 = self._load_tile_words(
                                w_kb, w_kb_f, ki * self.k16_byte_stride, policy, lane_lt24, use_k6_v2
                            )
                            u0_buf[ni, ki] = u0
                            if cutlass.const_expr(self.needs_u1):
                                u1_buf[ni, ki] = u1

                    k_col = kb * Int32(128) + c * Int32(8)
                    for s in cutlass.range_constexpr(load_iters):
                        row = r_grp + Int32(s * row_step)
                        v0, v1, v2, v3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                        if row < rows:
                            v0, v1, v2, v3 = ld_global_nc_v4_u32(
                                x + (row.to(Int64) * Int64(self.k) + k_col.to(Int64)) * Int64(2)
                            )
                        st_shared_v4_u32(sx_store + Int32(s * row_step * 16), v0, v1, v2, v3)
                    cute.arch.sync_threads()

                    acc = cute.make_rmem_tensor((2 * n16_pw, 2), Float32)
                    acc.fill(Float32(0.0))
                    for k16 in cutlass.range_constexpr(8):
                        a0 = ld_shared_u32(sx_read + Int32((2 * k16) * m_pad * 16))
                        a2 = ld_shared_u32(sx_read + Int32((2 * k16 + 1) * m_pad * 16))
                        for ni in cutlass.range_constexpr(n16_pw):
                            u1_val = u1_buf[ni, k16] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                            b0, b1, b2, b3 = self._decode_words_bf16(
                                u0_buf[ni, k16], u1_val, prev_lane, shift,
                                k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
                                p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag, use_k6_v2,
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
                        for v in cutlass.range_constexpr(2):
                            total[n, v] = fma_rn_f32(acc[n, v], scale, total[n, v])
                    cute.arch.sync_threads()

            col_base = n16_base * Int32(16) + (lane & Int32(3)) * Int32(2)
            if row0 < rows:
                if cutlass.const_expr(self.splits == 1):
                    o_addr = output_ptr + (row0.to(Int64) * Int64(self.n) + col_base.to(Int64)) * Int64(4)
                    for ni in cutlass.range_constexpr(n16_pw):
                        sc = self._load_srow_pair(payload_ptr, col_base + Int32(ni * 16))
                        for n in cutlass.range_constexpr(2):
                            v0 = add_rn_f32(Float32(0.0), total[2 * ni + n, 0])
                            v1 = add_rn_f32(Float32(0.0), total[2 * ni + n, 1])
                            if cutlass.const_expr(self.fitq is not None):
                                v0, v1 = v0 * sc[n, 0], v1 * sc[n, 1]
                            st_global_v2_f32(o_addr + Int64((2 * ni + n) * 32), v0, v1)
                else:
                    p_addr = partial_ptr + (
                        (row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n)
                        + col_base.to(Int64)
                    ) * Int64(4)
                    for n in cutlass.range_constexpr(2 * n16_pw):
                        st_global_v2_f32(p_addr + Int64(n * 32), total[n, 0], total[n, 1])
            task += step

    @cute.kernel
    def decode_smem_m8(
        self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor,
        partial: cute.Tensor, output: cute.Tensor, rows: Int32, rotation_id: Int32,
        n_warps: cutlass.Constexpr, n16_pw: cutlass.Constexpr,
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
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._a_storage(M))
        sx = shared_ptr_to_u32(storage.x.data_ptr())
        sx_store = sx + (c * Int32(M_PAD) + r_grp) * Int32(16)
        sx_read = sx + lane * Int32(4)

        use_k6_v2 = self._use_k6_v2(n16_pw)
        x = inputs[rotation_id]
        payload_ptr = payload.iterator.toint()
        w_base, w_base_f = self._lane_w_bases(payload_ptr, lane, use_k6_v2)
        (
            prev_lane, shift, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
            lane_lt24, p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag,
        ) = self._lane_consts(lane, use_k6_v2)
        policy = weight_stream_policy(Int32(1))

        n_tiles = self.n // (16 * n_warps * n16_pw)
        tiles = Int32(n_tiles * self.splits)
        if rows > Int32(0):
            self._smem_m8_loop(
                task, step, tiles, n_tiles, n_warps, n16_pw,
                warp, lane, c, r_grp, sx_store, sx_read, M_PAD,
                x, payload_ptr, w_base, w_base_f,
                scales.iterator.toint(), partial.iterator.toint(), output.iterator.toint(),
                rows, policy,
                prev_lane, shift, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
                lane_lt24, p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag, use_k6_v2,
            )

    # ------------------------------------------------------------------ #
    # 4. SMEM-A N32/N64/N128 split-K decode for M = 9..64 (zero-inner-branch live_rows!)
    # ------------------------------------------------------------------ #

    @cute.jit
    def _smem_active_loop(
        self, task: Int32, step: Int32, tiles: Int32, n_tiles: cutlass.Constexpr,
        eff_active: cutlass.Constexpr, n_warps: cutlass.Constexpr, n16_pw: cutlass.Constexpr,
        is_live: cutlass.Constexpr,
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
        prefetch_k16 = 8 if (eff_active * n16_pw <= 2) else 4
        lane_r = lane >> Int32(2)

        while task < tiles:
            if cutlass.const_expr(self.input_units):
                tile_n = task % Int32(n_tiles)
                split = task // Int32(n_tiles)
            else:
                split = task % Int32(self.splits)
                tile_n = task // Int32(self.splits)

            n16_base = (tile_n * Int32(n_warps) + warp) * Int32(n16_pw)
            total = cute.make_rmem_tensor((eff_active, 2 * n16_pw, 4), Float32)
            total.fill(Float32(0.0))

            for block in cutlass.range(8, unroll=1):
                kb = split * Int32(8) + block
                if kb < Int32(self.k // 128):
                    # Prefetch weights BEFORE staging A + sync_threads to hide DRAM latency.
                    u0_buf = cute.make_rmem_tensor((n16_pw, prefetch_k16), Uint32)
                    if cutlass.const_expr(self.needs_u1):
                        u1_buf = cute.make_rmem_tensor((n16_pw, prefetch_k16), Uint32)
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
                            u0, u1 = self._load_tile_words(
                                w_kb, w_kb_f, ki * self.k16_byte_stride, policy, lane_lt24, use_k6_v2
                            )
                            u0_buf[ni, ki] = u0
                            if cutlass.const_expr(self.needs_u1):
                                u1_buf[ni, ki] = u1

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
                        st_shared_v4_u32(sx_store + Int32(s * row_step * 16), v0, v1, v2, v3)
                    cute.arch.sync_threads()

                    acc = cute.make_rmem_tensor((eff_active, 2 * n16_pw, 4), Float32)
                    acc.fill(Float32(0.0))
                    for ko in cutlass.range_constexpr(8 // prefetch_k16):
                        k_base = ko * prefetch_k16
                        if cutlass.const_expr(ko > 0):
                            if cutlass.const_expr(n16_pw == 1):
                                for ki in cutlass.range_constexpr(prefetch_k16):
                                    u0, u1 = self._load_tile_words(
                                        w_kb_0, w_kb_f0, (k_base + ki) * self.k16_byte_stride, policy, lane_lt24, use_k6_v2
                                    )
                                    u0_buf[0, ki] = u0
                                    if cutlass.const_expr(self.needs_u1):
                                        u1_buf[0, ki] = u1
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
                                        u0, u1 = self._load_tile_words(
                                            w_kb, w_kb_f, (k_base + ki) * self.k16_byte_stride, policy, lane_lt24, use_k6_v2
                                        )
                                        u0_buf[ni, ki] = u0
                                        if cutlass.const_expr(self.needs_u1):
                                            u1_buf[ni, ki] = u1
                        for ki in cutlass.range_constexpr(prefetch_k16):
                            k16 = k_base + ki
                            if cutlass.const_expr(n16_pw == 1):
                                u1_val = u1_buf[0, ki] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                                b0, b1, b2, b3 = self._decode_words_bf16(
                                    u0_buf[0, ki], u1_val, prev_lane, shift,
                                    k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
                                    p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag, use_k6_v2,
                                )
                                for mb in cutlass.range_constexpr(eff_active):
                                    a0 = ld_shared_u32(sx_read + Int32(((2 * k16) * m_pad + mb * 16) * 16))
                                    a1 = ld_shared_u32(sx_read + Int32(((2 * k16) * m_pad + mb * 16 + 8) * 16))
                                    a2 = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * m_pad + mb * 16) * 16))
                                    a3 = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * m_pad + mb * 16 + 8) * 16))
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
                                    a_buf[mb, 0] = ld_shared_u32(sx_read + Int32(((2 * k16) * m_pad + mb * 16) * 16))
                                    a_buf[mb, 1] = ld_shared_u32(sx_read + Int32(((2 * k16) * m_pad + mb * 16 + 8) * 16))
                                    a_buf[mb, 2] = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * m_pad + mb * 16) * 16))
                                    a_buf[mb, 3] = ld_shared_u32(sx_read + Int32(((2 * k16 + 1) * m_pad + mb * 16 + 8) * 16))
                                for ni in cutlass.range_constexpr(n16_pw):
                                    u1_val = u1_buf[ni, ki] if cutlass.const_expr(self.needs_u1) else Uint32(0)
                                    b0, b1, b2, b3 = self._decode_words_bf16(
                                        u0_buf[ni, ki], u1_val, prev_lane, shift,
                                        k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
                                        p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag, use_k6_v2,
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
                    cute.arch.sync_threads()

            col_base = n16_base * Int32(16) + (lane & Int32(3)) * Int32(2)
            if cutlass.const_expr(self.splits == 1):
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
                                v0 = add_rn_f32(Float32(0.0), total[mb, 2 * ni + n, 0])
                                v1 = add_rn_f32(Float32(0.0), total[mb, 2 * ni + n, 1])
                                if cutlass.const_expr(self.fitq is not None):
                                    v0, v1 = v0 * sc[n, 0], v1 * sc[n, 1]
                                st_global_v2_f32(o_addr + Int64(n * 32), v0, v1)
                        if row1 < rows:
                            o_addr1 = o_addr + Int64(8 * self.n * 4)
                            for n in cutlass.range_constexpr(2):
                                v2 = add_rn_f32(Float32(0.0), total[mb, 2 * ni + n, 2])
                                v3 = add_rn_f32(Float32(0.0), total[mb, 2 * ni + n, 3])
                                if cutlass.const_expr(self.fitq is not None):
                                    v2, v3 = v2 * sc[n, 0], v3 * sc[n, 1]
                                st_global_v2_f32(o_addr1 + Int64(n * 32), v2, v3)
            else:
                for mb in cutlass.range_constexpr(eff_active):
                    row0 = lane_r + Int32(mb * 16)
                    row1 = row0 + Int32(8)
                    p_addr = partial_ptr + (
                        (row0.to(Int64) * Int64(self.splits) + split.to(Int64)) * Int64(self.n)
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
        live_rows_ptr: cute.Pointer | None = None,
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
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._a_storage(M))
        sx = shared_ptr_to_u32(storage.x.data_ptr())
        sx_store = sx + (c * Int32(M_PAD) + r_grp) * Int32(16)
        sx_read = sx + lane * Int32(4)

        use_k6_v2 = self._use_k6_v2(n16_pw)
        x = inputs[rotation_id]
        payload_ptr = payload.iterator.toint()
        w_base, w_base_f = self._lane_w_bases(payload_ptr, lane, use_k6_v2)
        (
            prev_lane, shift, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
            lane_lt24, p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag,
        ) = self._lane_consts(lane, use_k6_v2)
        policy = weight_stream_policy(Int32(1))

        n_tiles = self.n // (16 * n_warps * n16_pw)
        tiles = Int32(n_tiles * self.splits)
        scales_ptr = scales.iterator.toint()
        partial_ptr = partial.iterator.toint()
        output_ptr = output.iterator.toint()
        is_live = live_rows_ptr is not None

        if rows > Int32(0):
            if cutlass.const_expr(is_live and active >= 2):
                # Branch ONCE outside the K-loop: zero branches inside for k16!
                if rows <= Int32(8):
                    self._smem_m8_loop(
                        task, step, tiles, n_tiles, n_warps, n16_pw,
                        warp, lane, c, r_grp, sx_store, sx_read, M_PAD,
                        x, payload_ptr, w_base, w_base_f, scales_ptr, partial_ptr, output_ptr,
                        rows, policy,
                        prev_lane, shift, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
                        lane_lt24, p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag, use_k6_v2,
                    )
                elif rows <= Int32(16):
                    self._smem_active_loop(
                        task, step, tiles, n_tiles, 1, n_warps, n16_pw, True,
                        warp, lane, c, r_grp, sx_store, sx_read, M_PAD,
                        x, payload_ptr, w_base, w_base_f, scales_ptr, partial_ptr, output_ptr,
                        rows, policy,
                        prev_lane, shift, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
                        lane_lt24, p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag, use_k6_v2,
                    )
                elif cutlass.const_expr(active >= 3):
                    if rows <= Int32(32):
                        self._smem_active_loop(
                            task, step, tiles, n_tiles, 2, n_warps, n16_pw, True,
                            warp, lane, c, r_grp, sx_store, sx_read, M_PAD,
                            x, payload_ptr, w_base, w_base_f, scales_ptr, partial_ptr, output_ptr,
                            rows, policy,
                            prev_lane, shift, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
                            lane_lt24, p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag, use_k6_v2,
                        )
                    else:
                        self._smem_active_loop(
                            task, step, tiles, n_tiles, active, n_warps, n16_pw, True,
                            warp, lane, c, r_grp, sx_store, sx_read, M_PAD,
                            x, payload_ptr, w_base, w_base_f, scales_ptr, partial_ptr, output_ptr,
                            rows, policy,
                            prev_lane, shift, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
                            lane_lt24, p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag, use_k6_v2,
                        )
                else:
                    self._smem_active_loop(
                        task, step, tiles, n_tiles, active, n_warps, n16_pw, True,
                        warp, lane, c, r_grp, sx_store, sx_read, M_PAD,
                        x, payload_ptr, w_base, w_base_f, scales_ptr, partial_ptr, output_ptr,
                        rows, policy,
                        prev_lane, shift, k0_0, k1_0, k0_1, k1_1, sh0, sh1, fsh,
                        lane_lt24, p_mod3_eq0, idx_a, idx_b, idx_c, sel_flag, use_k6_v2,
                    )
            else:
                self._smem_active_loop(
                    task, step, tiles, n_tiles, active, n_warps, n16_pw, is_live,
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
                sr01, sr23 = ld_global_nc_v2_u32(srow_ptr + col.to(Int64) * Int64(2))
                rs0, rs1 = f16x2_to_f32x2(sr01)
                rs2, rs3 = f16x2_to_f32x2(sr23)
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
                sr01, sr23 = ld_global_nc_v2_u32(srow_ptr + col.to(Int64) * Int64(2))
                rs0, rs1 = f16x2_to_f32x2(sr01)
                rs2, rs3 = f16x2_to_f32x2(sr23)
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
        if cutlass.const_expr(kind == "n16_m8"):
            fuse, b_sub = route[1], route[2]
            n_tiles = self.n // 16
            tiles = Int32(n_tiles) if cutlass.const_expr(fuse) else Int32(n_tiles * self.splits)
            warps = (self.splits if fuse else 1) * b_sub
            min_bmp = 2 if warps <= 4 else 1
            self.decode_n16_m8(
                inputs, payload, scales, partial, output, rows, rotation_id, fuse, b_sub, live_rows_ptr
            ).launch(
                grid=(min(tiles, cta_limit), 1, 1), block=(32 * warps, 1, 1),
                min_blocks_per_mp=min_bmp, stream=stream,
            )
            if cutlass.const_expr((not fuse) and self.splits > 1):
                self.launch_reduce(partial, payload, output, rows, cta_limit, stream, live_rows_ptr)
        elif cutlass.const_expr(kind == "n16_m16"):
            fuse, b_sub = route[1], route[2]
            n_tiles = self.n // 16
            base_tiles = Int32(n_tiles) if cutlass.const_expr(fuse) else Int32(n_tiles * self.splits)
            tiles = base_tiles * ((rows + Int32(15)) >> Int32(4))
            warps = (self.splits if fuse else 1) * b_sub
            min_bmp = 2 if warps <= 4 else 1
            self.decode_n16_m16_tiled(
                inputs, payload, scales, partial, output, rows, rotation_id, fuse, b_sub, live_rows_ptr
            ).launch(
                grid=(min(tiles, cta_limit), 1, 1), block=(32 * warps, 1, 1),
                min_blocks_per_mp=min_bmp, stream=stream,
            )
            if cutlass.const_expr((not fuse) and self.splits > 1):
                self.launch_reduce(partial, payload, output, rows, cta_limit, stream, live_rows_ptr)
        elif cutlass.const_expr(kind == "smem_m8"):
            n_warps, n16_pw = route[1], route[2]
            n_tiles = self.n // (16 * n_warps * n16_pw)
            tiles = Int32(n_tiles * self.splits)
            min_bmp = 4 if (n_warps == 4 and n16_pw == 1) else 2
            self.decode_smem_m8(
                inputs, payload, scales, partial, output, rows, rotation_id,
                n_warps, n16_pw, live_rows_ptr,
            ).launch(
                grid=(min(tiles, cta_limit), 1, 1), block=(32 * n_warps, 1, 1),
                min_blocks_per_mp=min_bmp, stream=stream,
            )
            if cutlass.const_expr(self.splits > 1):
                self.launch_reduce(partial, payload, output, rows, cta_limit, stream, live_rows_ptr)
        elif cutlass.const_expr(kind == "smem"):
            n_warps, n16_pw = route[1], route[2]
            n_tiles = self.n // (16 * n_warps * n16_pw)
            tiles = Int32(n_tiles * self.splits)
            min_bmp = 2
            self.decode_smem(
                inputs, payload, scales, partial, output, rows, rotation_id,
                active, n_warps, n16_pw, live_rows_ptr,
            ).launch(
                grid=(min(tiles, cta_limit), 1, 1), block=(32 * n_warps, 1, 1),
                min_blocks_per_mp=min_bmp, stream=stream,
            )
            if cutlass.const_expr(self.splits > 1):
                self.launch_reduce(partial, payload, output, rows, cta_limit, stream, live_rows_ptr)

    @cute.jit
    def __call__(
        self, inputs: cute.Tensor, payload: cute.Tensor, scales: cute.Tensor,
        partial: cute.Tensor, output: cute.Tensor, rows: Int32, rotation_id: Int32,
        cta_limit: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(
            self.routes[1][0] == "n16_m16"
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
