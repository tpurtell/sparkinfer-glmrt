"""SM120 M=128 shared-weight-decode FITQ/SyAv A8 prefill kernels.

Shares one decoded weight tile (cached in 32 registers ``b_reg[4, 4, 2]`` across K=128)
across two consecutive 64-row route blocks of the same expert (M=128 logical tiles)
with graceful single-block (M=64) fallback for odd/tail blocks:

- **FC1**: ``1-CTA/SM`` warp-specialized ``M=128, N=256`` (``256`` consumer = 8 warps
  ``1M x 8N`` @ ``232`` regs + ``128`` producer = 4 warps @ ``40`` regs via ``setmaxnreg``,
  ``REG == 168, STACK == 0, LOCAL == 0``). Preserves ``N=256`` (identical activation traffic
  to Base), uses async TMA ``bc_k64`` + ``a32`` rings (``a_stages=3/4, bc_stages=3`` via
  in-place gate-slice reuse with zero dedicated ``up_tmp`` SMEM) and cross-tile producer
  overlap, unconditional dynamic claiming with middle-zone adaptive tail unpairing + 2-pass
  LPT, ``iacc[16]`` + software-pipelined ``LDSM`` + ``b_reg[32]`` (halving weight loads &
  decode ALU), and keeps gate in SMEM (XOR-swizzled FP16 for SyAv K2/K3, exact per-32-col
  s10 for FITQ K4/K6).
- **FC2**: ``2-CTA/SM`` cooperative ``M=128, N=128`` (4 warps/CTA = 8 compute warps/SM,
  ``REG <= 255, STACK == 0, LOCAL == 0``) with unconditional dynamic claiming, ``2 x a64 +
  2 x B_k128``, software-pipelined ``LDSM``, overlaid 64-row FP32 epilogue, and paired H128
  direct-reduce (also supports ``N=256`` 1-CTA/SM via override).
- 100% bitwise identical to Base M=64 kernels, with exact 64-bit (``Int64``) addressing.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Float32, Int32, Int64, T, Uint32, dsl_user_op

from b12x._lib.intrinsics import (
    cp_async4_shared_global,
    cp_async_bulk_g2s_mbar,
    cp_async_bulk_g2s_mbar_l2hint,
    create_l2_evict_first_policy,
    f16x2_to_f32x2,
    fmax_f32,
    get_ptr_as_int64,
    ld_global_nc_f32,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_shared_f32,
    ld_shared_i32_relaxed,
    ld_shared_u32,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x4_b16,
    pack_f32x2_to_f16x2,
    shared_ptr_to_u32,
    st_shared_i32,
    u32_as_f32,
)
from b12x._lib.smem import check_mbarriers_clear_of_data
from b12x.gemm.trellis_linear._fitq import (
    FITQ_K0,
    FITQ_K1,
    FITQ_Q4K6,
    FITQ_Q4K6_CENTRE,
    FITQ_T2,
    FITQ_T3,
    FITQ_T4,
    FITQ_T6,
    _q4k6_step_ptx,
    _split_decode_step_ptx,
    fitq_lane_decode_consts,
    fitq_lane_words,
    fitq_q_lane_consts,
    fitq_q_lane_words,
    fitq_q_to_s8x4x2,
    fitq_split_to_s8x4x2_hoisted,
    fitq_syav_lane_keys,
    fitq_syav_lane_layout,
    fitq_syav_windows,
    fitq_syav_windows_to_s8x4x2_pair,
)
from b12x.moe._shared.kernels.activations import (
    SITU_DEFAULT_BETA,
    SITU_DEFAULT_LINEAR_BETA,
)

from .kernel import _lane_bit_sign_f32
from .mixed_trellis_k4 import _cp_async4_l2hint
from .mixed_trellis_ws import (
    _BARRIER_BYTES,
    _PRODUCER_THREADS,
    _atom_add_acq_rel_gpu,
    _atom_add_relaxed_gpu,
    _consumer_bar_sync,
    _cp_async_mbar_arrive_noinc,
    _cp_async_u32_pred,
    _fence_mbar_init,
    _fence_proxy_async_shared_cta,
    _mbar_arrive,
    _mbar_arrive_expect_tx,
    _mbar_init,
    _mbar_wait,
    _producer_bar_sync,
    _st_relaxed_gpu_u32,
)
from .ws_a8 import (
    A8_MAGIC_BITS,
    imma_m16n8k32_s8,
    prmt_b32,
    st_shared_v2_u32_a8,
)

# Optional ablation override for matched SM120 M=128 A/B benchmarking.
_SM120_M128_A8_OVERRIDE: ContextVar[dict[str, Any] | None] = ContextVar(
    "b12x_sm120_m128_a8_override", default=None
)

_INV_511 = 1.0 / 511.0
_M128_TILE_STAGES = 2
_WS_M128_PROD_REGS = 40
_WS_M128_CONS_REGS = 232  # 128 * 40 + 256 * 232 = 64512 <= 65536


@contextmanager
def sm120_m128_a8_override(cfg: dict[str, Any] | None) -> Iterator[None]:
    tok = _SM120_M128_A8_OVERRIDE.set(dict(cfg) if cfg is not None else None)
    try:
        yield
    finally:
        _SM120_M128_A8_OVERRIDE.reset(tok)


@dsl_user_op
def _stmatrix_m8n8x4_b16(
    addr: Int32,
    w0: Uint32,
    w1: Uint32,
    w2: Uint32,
    w3: Uint32,
    *,
    loc=None,
    ip=None,
):
    """Store 4 packed m8n8 FP16 MMA fragments to SMEM."""
    llvm.inline_asm(
        None,
        [
            Int32(addr).ir_value(loc=loc, ip=ip),
            Uint32(w0).ir_value(loc=loc, ip=ip),
            Uint32(w1).ir_value(loc=loc, ip=ip),
            Uint32(w2).ir_value(loc=loc, ip=ip),
            Uint32(w3).ir_value(loc=loc, ip=ip),
        ],
        "stmatrix.sync.aligned.m8n8.x4.shared.b16 [$0], {$1,$2,$3,$4};",
        "r,r,r,r,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _tid_x_barrier(*, loc=None, ip=None) -> Int32:
    """Read %tid.x with has_side_effects=True to block PTXAS cross-phase LICM register hoarding."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [],
            "mov.u32 $0, %tid.x;",
            "=r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_shared_u32_m128(addr: Int32, val: Uint32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.shared.u32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fitq_split_to_s8x4x2_compact(
    coarse: Uint32,
    previous: Uint32,
    fine: Uint32,
    odd_i32: Int32,
    kind: str,
    *,
    loc=None,
    ip=None,
):
    """Exact bit-identical split-trellis decode using immediate constants (zero hoisted GPRs)."""
    t4 = kind == FITQ_T4
    lines = [
        "{ .reg .b32 x, A, B, t, c, f, r, fb, k0, k1, sh;",
        ".reg .pred p;",
        "setp.ne.s32 p, $5, 0;",
    ]
    if t4:
        lines += [
            "selp.u32 sh, 4, 0, p;",
            "shr.u32 fb, $4, sh;",
        ]
    step_consts = (
        (FITQ_K0[2], FITQ_K0[0], FITQ_K1[2], FITQ_K1[0], 8, 24),
        (FITQ_K0[3], FITQ_K0[1], FITQ_K1[3], FITQ_K1[1], 0, 16),
    )
    for step, (k0_odd, k0_even, k1_odd, k1_even, sh_odd, sh_even) in enumerate(step_consts):
        lines += [
            f"selp.u32 k0, {k0_odd}, {k0_even}, p;",
            f"selp.u32 k1, {k1_odd}, {k1_even}, p;",
            f"selp.u32 sh, {sh_odd}, {sh_even}, p;",
        ]
        if kind == FITQ_Q4K6:
            lines += _q4k6_step_ptx(step, 128 - FITQ_Q4K6_CENTRE, "k0", "k1", "sh", "$2", "$3", "$4", True)
            lines.append(f"xor.b32 ${step}, r, 0x80808080;")
            continue
        lines += _split_decode_step_ptx(step, t4, "k0", "k1", "sh", "$2", "$3", "$4")
        if t4:
            lines += [
                "shl.b32 r, r, 1;",
                "add.u32 r, r, 0x47474747;",
                f"xor.b32 ${step}, r, 0x80808080;",
            ]
        else:
            lines += [
                "add.u32 r, r, 0x10101010;",
                f"xor.b32 ${step}, r, 0x80808080;",
            ]
    asm_inputs = [
        Uint32(coarse).ir_value(loc=loc, ip=ip),
        Uint32(previous).ir_value(loc=loc, ip=ip),
        Uint32(fine).ir_value(loc=loc, ip=ip),
        Int32(odd_i32).ir_value(loc=loc, ip=ip),
    ]
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        asm_inputs,
        "\n".join(lines + ["}"]),
        "=&r,=&r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


def _align128(n: int) -> int:
    return ((n + 127) // 128) * 128


def compute_sm120_m128_fc1_layout(
    *,
    block_m: int,
    tile_n: int,
    max_bits: int,
    use_fp16_gate: bool,
    max_shared_mem: int,
) -> dict[str, int] | None:
    """Compute static SMEM & thread geometry for 1-CTA/SM WS M=128, N=256 FC1."""
    if block_m != 64 or tile_n != 256:
        return None
    eff_m = 128
    consumer_warps = 8
    consumer_threads = 256
    threads = consumer_threads + _PRODUCER_THREADS  # 384
    ctas_per_sm = 1
    cta_budget = int(max_shared_mem) - 1024  # 100352 B on SM120

    a32_slot = 32 * 136  # 32 * 128B swizzled INT8 + 32 * 8B meta = 4352 B
    bc_slot = 4 * (tile_n // 16) * 32 * max_bits  # K64 x N256 = 2048 * max_bits B

    if use_fp16_gate:
        # 128 x 256 FP16 XOR-swizzled = 65536 B; epilogue pre-loads 2 gate rows/thread
        # into 4 regs and writes each 8-row up slab in-place into the consumed gate slice
        # (0 B dedicated up_tmp -> upgrades a_stages 2 -> 3 with bc_stages == 3!).
        gate_bytes = eff_m * tile_n * 2  # 65536 B
        gate_hi_bytes = gate_bytes
        gate_lo_bytes = 0
        gate_sc_bytes = 0
    else:
        # Exact per-32-col s10: 128*256 hi + 128*64 lo + 128*16 sc = 43008 B;
        # epilogue pre-loads 4 gate_hi words/thread per 16-row mb and reuses that 4096 B
        # gate_hi slice in-place for both 8-row up slabs (0 B dedicated up_tmp ->
        # upgrades a_stages 2 -> 4 with bc_stages == 3!).
        gate_hi_bytes = eff_m * tile_n  # 32768 B
        gate_lo_bytes = eff_m * (tile_n // 32) * 8  # 8192 B
        gate_sc_bytes = eff_m * (tile_n // 32) * 2  # 2048 B
        gate_bytes = gate_hi_bytes + gate_lo_bytes + gate_sc_bytes  # 43008 B
    up_bufs = 0
    up_bytes = 0

    # Tile slot: header (64 B = 16 i32) + routes[128] (512 B) = 576 B -> 640 B aligned.
    tile_slot = _align128(64 + eff_m * 4)  # 640 B
    # Consumer-private zr[128] (512 B) + wt[128] (512 B) = 1024 B.
    cons_meta_bytes = 2 * eff_m * 4  # 1024 B

    chosen_a = 0
    chosen_bc = 0
    best = None
    # Prefer bc_stages >= 3 so TMA never blocks ptid==0 before kb+1 a32 loads
    # (NCU proved bc_stages=2 doubles barrier stalls 0.07 -> 0.16), then maximize a_stages!
    for cand_a in (6, 5, 4, 3, 2):
        for cand_bc in (4, 3):
            a_off = 0
            bc_off = _align128(a_off + cand_a * a32_slot)
            gate_off = _align128(bc_off + cand_bc * bc_slot)
            up_off = _align128(gate_off + gate_bytes)
            tile_off = _align128(up_off + up_bytes)
            cons_off = _align128(tile_off + _M128_TILE_STAGES * tile_slot)
            bar_base = _align128(cons_off + cons_meta_bytes)
            bar_a_full = bar_base
            bar_a_empty = bar_a_full + cand_a * _BARRIER_BYTES
            bar_bc_full = bar_a_empty + cand_a * _BARRIER_BYTES
            bar_bc_empty = bar_bc_full + cand_bc * _BARRIER_BYTES
            bar_t_full = bar_bc_empty + cand_bc * _BARRIER_BYTES
            bar_t_empty = bar_t_full + _M128_TILE_STAGES * _BARRIER_BYTES
            bar_end = bar_t_empty + _M128_TILE_STAGES * _BARRIER_BYTES
            tot = _align128(bar_end)
            if tot <= cta_budget:
                chosen_a = cand_a
                chosen_bc = cand_bc
                best = (
                    a_off, bc_off, gate_off, up_off, tile_off, cons_off,
                    bar_a_full, bar_a_empty, bar_bc_full, bar_bc_empty,
                    bar_t_full, bar_t_empty, bar_end, tot,
                )
                break
        if best is not None:
            break
    if best is None:
        for cand_a in (4, 3, 2):
            cand_bc = 2
            a_off = 0
            bc_off = _align128(a_off + cand_a * a32_slot)
            gate_off = _align128(bc_off + cand_bc * bc_slot)
            up_off = _align128(gate_off + gate_bytes)
            tile_off = _align128(up_off + up_bytes)
            cons_off = _align128(tile_off + _M128_TILE_STAGES * tile_slot)
            bar_base = _align128(cons_off + cons_meta_bytes)
            bar_a_full = bar_base
            bar_a_empty = bar_a_full + cand_a * _BARRIER_BYTES
            bar_bc_full = bar_a_empty + cand_a * _BARRIER_BYTES
            bar_bc_empty = bar_bc_full + cand_bc * _BARRIER_BYTES
            bar_t_full = bar_bc_empty + cand_bc * _BARRIER_BYTES
            bar_t_empty = bar_t_full + _M128_TILE_STAGES * _BARRIER_BYTES
            bar_end = bar_t_empty + _M128_TILE_STAGES * _BARRIER_BYTES
            tot = _align128(bar_end)
            if tot <= cta_budget:
                chosen_a = cand_a
                chosen_bc = cand_bc
                best = (
                    a_off, bc_off, gate_off, up_off, tile_off, cons_off,
                    bar_a_full, bar_a_empty, bar_bc_full, bar_bc_empty,
                    bar_t_full, bar_t_empty, bar_end, tot,
                )
                break
    if best is None:
        return None

    (
        a_off, bc_off, gate_off, up_off, tile_off, cons_off,
        bar_a_full, bar_a_empty, bar_bc_full, bar_bc_empty,
        bar_t_full, bar_t_empty, bar_end, total_bytes,
    ) = best

    check_mbarriers_clear_of_data(
        "SM120 WS M128 FC1 A8",
        [("all", bar_a_full, bar_end)],
        [("rings + gate + up + tiles + cons", 0, bar_a_full)],
        total=total_bytes,
    )

    return {
        "eff_m": eff_m,
        "tile_n": tile_n,
        "n16": tile_n // 16,
        "warps": consumer_warps,
        "consumer_threads": consumer_threads,
        "threads": threads,
        "ctas_per_sm": ctas_per_sm,
        "a32_slot": a32_slot,
        "a_stages": chosen_a,
        "bc_slot": bc_slot,
        "bc_stages": chosen_bc,
        "a_off": a_off,
        "bc_off": bc_off,
        "gate_off": gate_off,
        "gate_hi_off": gate_off,
        "gate_lo_off": gate_off + gate_hi_bytes,
        "gate_sc_off": gate_off + gate_hi_bytes + gate_lo_bytes,
        "use_fp16_gate": 1 if use_fp16_gate else 0,
        "up_off": up_off,
        "up_bufs": up_bufs,
        "tile_off": tile_off,
        "tile_slot": tile_slot,
        "zr_off": cons_off,
        "wt_off": cons_off + eff_m * 4,
        "bar_a_full": bar_a_full,
        "bar_a_empty": bar_a_empty,
        "bar_bc_full": bar_bc_full,
        "bar_bc_empty": bar_bc_empty,
        "bar_t_full": bar_t_full,
        "bar_t_empty": bar_t_empty,
        "smem_bytes": total_bytes,
        "shared_words": (total_bytes + 3) // 4,
    }


def compute_sm120_m128_fc2_layout(
    *,
    block_m: int,
    tile_n: int,
    max_bits: int,
    max_shared_mem: int,
) -> dict[str, int] | None:
    """Compute static SMEM & thread geometry for cooperative M=128 FC2 (N=128 2-CTA or N=256 1-CTA)."""
    if block_m != 64 or tile_n not in (128, 256):
        return None
    eff_m = 128
    warps = tile_n // 32  # 4 for N=128, 8 for N=256
    threads = tile_n  # 128 for N=128, 256 for N=256
    ctas_per_sm = 256 // tile_n  # 2 for N=128, 1 for N=256
    cta_budget = (
        int(max_shared_mem) - 1024
        if ctas_per_sm == 1
        else min(int(max_shared_mem), (int(max_shared_mem) + 1024) // ctas_per_sm - 1024)
    )

    a64_slot = 64 * 136  # 8704 B
    b_slot = 8 * (tile_n // 16) * 32 * max_bits
    a_off = 0
    b_off = 2 * a64_slot  # 17408 B
    ring_bytes = b_off + 2 * b_slot

    ep_pad = 32 if tile_n == 128 else 64
    ep_row_bytes = tile_n * 4 + ep_pad
    meta_bytes = _align128(64 + 4 * eff_m * 4)  # 2176 B (header + routes + wt + emax + zr)

    ep_rows = 32
    for cand_ep in (64, 32):
        r_b = max(ring_bytes, cand_ep * ep_row_bytes)
        m_off = _align128(r_b)
        tot = _align128(m_off + meta_bytes)
        if tot <= cta_budget:
            ep_rows = cand_ep
            ring_bytes = r_b
            meta_off = m_off
            total_bytes = tot
            break
    else:
        return None

    return {
        "eff_m": eff_m,
        "tile_n": tile_n,
        "n16": tile_n // 16,
        "warps": warps,
        "threads": threads,
        "ctas_per_sm": ctas_per_sm,
        "a64_slot": a64_slot,
        "b_slot": b_slot,
        "a_off": a_off,
        "b_off": b_off,
        "ring_bytes": ring_bytes,
        "ep_row_bytes": ep_row_bytes,
        "ep_rows": ep_rows,
        "meta_off": meta_off,
        "routes_off": meta_off + 64,
        "wt_off": meta_off + 64 + eff_m * 4,
        "emax_off": meta_off + 64 + 2 * eff_m * 4,
        "zr_off": meta_off + 64 + 3 * eff_m * 4,
        "smem_bytes": total_bytes,
        "shared_words": (total_bytes + 3) // 4,
    }


class CoopSM120M128A8Mixin:
    """Mixin adding WS M=128 N=256 FC1 and 2-CTA/SM M=128 N=128 FC2 A8 kernels for SM120."""

    # ------------------------------------------------------------------
    # Shared helpers: pairing claims, A/B loaders, weight decode
    # ------------------------------------------------------------------

    @cute.jit
    def _m128_last_block(
        self,
        block_expert_ids: cute.Tensor,
        rb_last: Int32,
        route_blocks: Int32,
    ) -> Int32:
        nxt = rb_last + Int32(1)
        is_last = Int32(1)
        if nxt < route_blocks:
            cur_e = block_expert_ids[rb_last].to(Int32)
            nxt_e = block_expert_ids[nxt].to(Int32)
            if cur_e == nxt_e:
                is_last = Int32(0)
        return is_last

    @cute.jit
    def _m128_claim_one(
        self,
        is_fc1: cutlass.Constexpr,
        cta: Int32,
        grid: Int32,
        route_blocks: Int32,
        n_tiles: Int32,
        counter_addr: Int64,
        claim_idx: Int32,
        block_expert_ids: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_p0_experts: Int32,
        tier1_p0_experts: Int32,
        tier0_p1_experts: Int32,
        tier1_p1_experts: Int32,
    ):
        """Single-thread (tid==0 / ptid==0) paired-block dynamic/static tile claimer."""
        total_tiles = route_blocks * n_tiles
        total_exp = tier0_num_experts + tier1_num_experts

        c_rb0 = Int32(-1)
        c_rb1 = Int32(-1)
        c_nt = Int32(0)
        c_comb = Int32(0)
        c_t0 = Int32(-1)
        c_l0 = Int32(0)
        c_t1 = Int32(-1)
        c_l1 = Int32(0)
        found = Int32(0)
        k_cur = claim_idx

        # M=128 tiles have heterogeneous cost (2x pairs, 1x singletons, 0x skipped tails),
        # so both FC1 and FC2 ALWAYS use dynamic claiming (with clean counter reset at exit).
        # FC1 adds middle-zone adaptive tail unpairing + 2-pass LPT claiming:
        #   - On high-N-tile shapes (n_tiles >= 4, e.g. GLM Flash) natural singletons are rare,
        #     so ~1 wave of blocks in the *middle* [mid_lo, mid_hi) stays unpaired M=64 to break
        #     5-pair straggler waves while keeping BOTH L2-hot ends [0, mid_lo) and [mid_hi, R)
        #     paired in bidirectional pass 0.
        #   - On low-N-tile shapes (n_tiles < 4, e.g. Qwen4) natural singletons already cover
        #     >1 wave, so tail_rbs=0 preserves maximum M=128 pairing and L2 hits while 2-pass
        #     LPT runs all natural singletons last.
        #   - Dynamic FC2 has 16+ N-tiles/block (already fine-grained) and stays single-pass
        #     for minimal atomic overhead and best L2 reuse.
        use_lpt = is_fc1
        if cutlass.const_expr(use_lpt):
            tail_rbs = cutlass.select_(n_tiles >= Int32(4), grid // n_tiles, Int32(0))
            tail_rbs = cutlass.select_(tail_rbs < route_blocks, tail_rbs, route_blocks)
            mid_lo = (route_blocks - tail_rbs) >> Int32(1)
            mid_hi = mid_lo + tail_rbs
            total_work = total_tiles + total_tiles
        else:
            mid_lo = route_blocks
            mid_hi = route_blocks
            total_work = total_tiles
        while found == Int32(0):
            raw_k = _atom_add_relaxed_gpu(counter_addr, Int32(1))
            if raw_k >= total_work:
                found = Int32(1)
            else:
                if cutlass.const_expr(use_lpt):
                    want_single = (raw_k >= total_tiles).to(Int32)
                    k_in_pass = cutlass.select_(want_single != Int32(0), raw_k - total_tiles, raw_k)
                else:
                    want_single = Int32(-1)
                    k_in_pass = raw_k
                raw_rb = k_in_pass // n_tiles
                nt_try = k_in_pass - raw_rb * n_tiles
                half_rb = raw_rb >> Int32(1)
                rb_try = cutlass.select_(
                    (raw_rb & Int32(1)) == Int32(0),
                    half_rb,
                    route_blocks - Int32(1) - half_rb,
                )
                comb = block_expert_ids[rb_try].to(Int32)

                is_head = Int32(1)
                rb1_try = Int32(-1)
                if cutlass.const_expr(use_lpt):
                    if rb_try < mid_lo:
                        # Front paired zone [0, mid_lo)
                        p = rb_try
                        scanning = Int32(1)
                        while scanning != Int32(0):
                            if p > Int32(0):
                                if block_expert_ids[p - Int32(1)].to(Int32) == comb:
                                    p = p - Int32(1)
                                else:
                                    scanning = Int32(0)
                            else:
                                scanning = Int32(0)
                        pos_in_run = rb_try - p
                        is_head = ((pos_in_run & Int32(1)) == Int32(0)).to(Int32)
                        if is_head != Int32(0):
                            if rb_try + Int32(1) < mid_lo:
                                if block_expert_ids[rb_try + Int32(1)].to(Int32) == comb:
                                    rb1_try = rb_try + Int32(1)
                    elif rb_try >= mid_hi:
                        # Back paired zone [mid_hi, route_blocks) — stays L2-hot from prerotate!
                        p = rb_try
                        scanning = Int32(1)
                        while scanning != Int32(0):
                            if p > mid_hi:
                                if block_expert_ids[p - Int32(1)].to(Int32) == comb:
                                    p = p - Int32(1)
                                else:
                                    scanning = Int32(0)
                            else:
                                scanning = Int32(0)
                        pos_in_run = rb_try - p
                        is_head = ((pos_in_run & Int32(1)) == Int32(0)).to(Int32)
                        if is_head != Int32(0):
                            if rb_try + Int32(1) < route_blocks:
                                if block_expert_ids[rb_try + Int32(1)].to(Int32) == comb:
                                    rb1_try = rb_try + Int32(1)
                else:
                    p = rb_try
                    scanning = Int32(1)
                    while scanning != Int32(0):
                        if p > Int32(0):
                            if block_expert_ids[p - Int32(1)].to(Int32) == comb:
                                p = p - Int32(1)
                            else:
                                scanning = Int32(0)
                        else:
                            scanning = Int32(0)
                    pos_in_run = rb_try - p
                    is_head = ((pos_in_run & Int32(1)) == Int32(0)).to(Int32)
                    if is_head != Int32(0):
                        if rb_try + Int32(1) < route_blocks:
                            if block_expert_ids[rb_try + Int32(1)].to(Int32) == comb:
                                rb1_try = rb_try + Int32(1)

                if is_head != Int32(0):
                    if cutlass.const_expr(use_lpt):
                        is_single = (rb1_try < Int32(0)).to(Int32)
                        pass_ok = (is_single == want_single).to(Int32)
                    else:
                        pass_ok = Int32(1)
                    if pass_ok != Int32(0):
                        if cutlass.const_expr(is_fc1):
                            gt, gl = self._ws_proj_tier(
                                comb, Int32(0), tier0_p0_experts, tier1_p0_experts,
                                descriptor_map, total_exp,
                            )
                            ut, ul = self._ws_proj_tier(
                                comb, Int32(1), tier0_p1_experts, tier1_p1_experts,
                                descriptor_map, total_exp,
                            )
                            valid_t = (gt >= Int32(0) and ut >= Int32(0)).to(Int32)
                        else:
                            gt, gl = self._ws_proj_tier(
                                comb, Int32(2), tier0_p0_experts, tier1_p0_experts,
                                descriptor_map, total_exp,
                            )
                            ut, ul = Int32(0), Int32(0)
                            valid_t = (gt >= Int32(0)).to(Int32)

                        if valid_t != Int32(0):
                            c_rb0 = rb_try
                            c_rb1 = rb1_try
                            c_nt = nt_try
                            c_comb = comb
                            c_t0 = gt
                            c_l0 = gl
                            c_t1 = ut
                            c_l1 = ul
                            found = Int32(1)
        return k_cur, c_rb0, c_rb1, c_nt, c_comb, c_t0, c_l0, c_t1, c_l1

    @cute.jit
    def _m128_accum_zr_q32(
        self,
        bits: cutlass.Constexpr,
        a_meta_base: Int32,
        zr_q_base: Int32,
        tid: Int32,
    ):
        """Accumulate SyAv ZP (bits 2/3) or fitq_t6 row bias for 32 rows into SMEM."""
        from .fitq_ws_a8 import _f32_as_u32, _s32_bits_to_f32_rn

        if cutlass.const_expr(bits in (2, 3) and not self.ws_q):  # Q codes have no zero point
            if tid < Int32(32):
                su_z, ru_z = ld_shared_v2_u32(a_meta_base + tid * Int32(8))
                prev_z = u32_as_f32(Uint32(ld_shared_i32_relaxed(zr_q_base + tid * Int32(4))))
                st_shared_i32(
                    zr_q_base + tid * Int32(4),
                    Int32(_f32_as_u32(prev_z + _s32_bits_to_f32_rn(ru_z) * u32_as_f32(su_z))),
                )
        elif cutlass.const_expr(self.fitq_code_of(bits) == FITQ_T6):
            if tid < Int32(32):
                _su_z, bu_z = ld_shared_v2_u32(a_meta_base + tid * Int32(8))
                prev_z = u32_as_f32(Uint32(ld_shared_i32_relaxed(zr_q_base + tid * Int32(4))))
                st_shared_i32(
                    zr_q_base + tid * Int32(4),
                    Int32(_f32_as_u32(prev_z + u32_as_f32(bu_z))),
                )

    @cute.jit
    def _m128_q_unit(self, tier: Int32, t0_table: cute.Tensor, t1_table: cute.Tensor) -> Float32:
        """A Q code tier's row factor unit: ``fp32(unit) / 2`` from the four bytes before the bound
        row-scale table's first row."""
        return ld_global_nc_f32(
            cutlass.select_(
                tier == Int32(1),
                get_ptr_as_int64(t1_table, Int64(0)),
                get_ptr_as_int64(t0_table, Int64(0)),
            ) - Int64(4)
        )

    @cute.jit
    def _m128_load_syav_pair(
        self,
        cross,
        row_addr0: Int32,
        row_addr1: Int32,
        t_off: Int32,
        w0_b: Int32,
        w1_b: Int32,
        w2_b: Int32,
    ):
        t0 = row_addr0 + t_off
        a0 = ld_shared_u32(t0 + w0_b)
        b0 = ld_shared_u32(t0 + w1_b)
        c0 = b0
        if cutlass.const_expr(cross is not None):
            c0 = ld_shared_u32(t0 + w2_b)
        t1 = row_addr1 + t_off
        a1 = ld_shared_u32(t1 + w0_b)
        b1 = ld_shared_u32(t1 + w1_b)
        c1 = b1
        if cutlass.const_expr(cross is not None):
            c1 = ld_shared_u32(t1 + w2_b)
        return a0, b0, c0, a1, b1, c1

    @cute.jit
    def _m128_fold_zr_facc(
        self,
        bits: cutlass.Constexpr,
        facc: cute.Tensor,
        zr_smem: Int32,
        lane: Int32,
        has_hi0: Int32,
        has_blk1: Int32,
        has_hi1: Int32,
    ):
        """Fold SyAv zero point (bits 2/3) or fitq_t6 row bias into ``facc[8,4,4]``."""
        from .fitq_ws_a8 import FITQ_WS_A8_SYAV_ZERO_POINT

        if cutlass.const_expr((bits in (2, 3) and not self.ws_q) or self.fitq_code_of(bits) == FITQ_T6):
            zp = Float32(FITQ_WS_A8_SYAV_ZERO_POINT)
            for mb in cutlass.range_constexpr(8):
                do_mb = Int32(1)
                if cutlass.const_expr(mb in (2, 3)):
                    do_mb = has_hi0
                elif cutlass.const_expr(mb in (4, 5)):
                    do_mb = has_blk1
                elif cutlass.const_expr(mb in (6, 7)):
                    do_mb = (has_blk1 != Int32(0) and has_hi1 != Int32(0)).to(Int32)
                if cutlass.const_expr(mb < 2) or do_mb != Int32(0):
                    r0_z = Int32(16 * mb) + (lane >> Int32(2))
                    z0 = u32_as_f32(Uint32(ld_shared_i32_relaxed(zr_smem + r0_z * Int32(4))))
                    z1 = u32_as_f32(
                        Uint32(ld_shared_i32_relaxed(zr_smem + (r0_z + Int32(8)) * Int32(4)))
                    )
                    if cutlass.const_expr(bits in (2, 3)):
                        z0 = z0 * zp
                        z1 = z1 * zp
                        for n in cutlass.range_constexpr(4):
                            facc[mb, n, 0] = facc[mb, n, 0] + z0
                            facc[mb, n, 1] = facc[mb, n, 1] + z0
                            facc[mb, n, 2] = facc[mb, n, 2] + z1
                            facc[mb, n, 3] = facc[mb, n, 3] + z1
                    else:
                        for n in cutlass.range_constexpr(4):
                            facc[mb, n, 0] = facc[mb, n, 0] * Float32(2.0) + z0
                            facc[mb, n, 1] = facc[mb, n, 1] * Float32(2.0) + z0
                            facc[mb, n, 2] = facc[mb, n, 2] * Float32(2.0) + z1
                            facc[mb, n, 3] = facc[mb, n, 3] * Float32(2.0) + z1

    # ------------------------------------------------------------------
    # Warp-Specialized M=128, N=256 FC1 (Producer + Consumer)
    # ------------------------------------------------------------------

    @cute.jit
    def _ws_m128_issue_a32_fc1(
        self,
        k_size: cutlass.Constexpr,
        a_dst: Int32,
        bar_a_full: Int32,
        r_base: Int32,
        kb: Int32,
        proj: Int32,
        ptid: Int32,
        a_src: cute.Tensor,
        a_meta_src: cute.Tensor,
        routes_smem: Int32,
    ):
        """Producer (128 threads): issue 32 rows x K128 INT8 + meta into a32 slot via cp.async."""
        from .fitq_ws_a8 import _cp_async8_zfill, _cp_async16_zfill

        a_src_base = get_ptr_as_int64(a_src, Int64(0))
        row_stride_b = Int64(2 * k_size)
        proj_off = Int64(proj) * Int64(k_size)
        c = ptid & Int32(7)
        r0 = ptid >> Int32(3)
        kb_off = proj_off + Int64(kb) * Int64(128) + Int64(c) * Int64(16)

        for p_i in cutlass.range_constexpr(2):
            r_loc = r0 + Int32(16 * p_i)
            r_full = r_base + r_loc
            rid = ld_shared_i32_relaxed(routes_smem + r_full * Int32(4))
            ok = (rid >= Int32(0)).to(Int32)
            safe_rid = cutlass.select_(ok != Int32(0), rid, Int32(0))
            if cutlass.const_expr(self.broadcast_suh):
                if cutlass.const_expr((self.top_k & (self.top_k - 1)) == 0):
                    row_id = safe_rid >> Int32(int(math.log2(self.top_k)))
                else:
                    row_id = safe_rid // Int32(self.top_k)
            else:
                row_id = safe_rid
            _cp_async16_zfill(
                a_dst + r_loc * Int32(128) + ((c ^ r_loc) & Int32(7)) * Int32(16),
                a_src_base + Int64(row_id) * row_stride_b + kb_off,
                ok * Int32(16),
            )

        if ptid < Int32(32):
            rid_m = ld_shared_i32_relaxed(routes_smem + (r_base + ptid) * Int32(4))
            ok_m = (rid_m >= Int32(0)).to(Int32)
            safe_rm = cutlass.select_(ok_m != Int32(0), rid_m, Int32(0))
            if cutlass.const_expr(self.broadcast_suh):
                if cutlass.const_expr((self.top_k & (self.top_k - 1)) == 0):
                    row_m = safe_rm >> Int32(int(math.log2(self.top_k)))
                else:
                    row_m = safe_rm // Int32(self.top_k)
            else:
                row_m = safe_rm
            meta_base = get_ptr_as_int64(a_meta_src, Int64(0))
            meta_row_b = Int64(2 * (k_size // 16))
            meta_src_addr = (
                meta_base
                + Int64(row_m) * meta_row_b
                + Int64(proj) * Int64(k_size // 16)
                + Int64(kb) * Int64(8)
            )
            _cp_async8_zfill(
                a_dst + Int32(32 * 128) + ptid * Int32(8),
                meta_src_addr,
                ok_m * Int32(8),
            )
        _cp_async_mbar_arrive_noinc(bar_a_full)

    @cute.jit
    def _ws_m128_issue_bc_tma(
        self,
        lay: cutlass.Constexpr,
        base: Int32,
        slot: Int32,
        unit: Int32,
        wrow0: Int64,
        wstride: Int64,
        row_bytes: Int32,
        evict_b: Int32,
    ):
        """Producer (ptid==0): issue 4 K16 rows (= K64 x N256) via hardware 1D TMA."""
        bar = base + Int32(lay["bar_bc_full"]) + slot * Int32(_BARRIER_BYTES)
        dst = base + Int32(lay["bc_off"]) + slot * Int32(lay["bc_slot"])
        _mbar_arrive_expect_tx(bar, row_bytes * Int32(4))
        if evict_b != Int32(0):
            policy = create_l2_evict_first_policy()
            for q in cutlass.range_constexpr(4):
                k16 = unit * Int32(4) + Int32(q)
                cp_async_bulk_g2s_mbar_l2hint(
                    dst + Int32(q) * row_bytes, wrow0 + Int64(k16) * wstride, row_bytes, bar, policy
                )
        else:
            for q in cutlass.range_constexpr(4):
                k16 = unit * Int32(4) + Int32(q)
                cp_async_bulk_g2s_mbar(
                    dst + Int32(q) * row_bytes, wrow0 + Int64(k16) * wstride, row_bytes, bar
                )

    @cute.jit
    def _ws_m128_produce_fc1_proj(
        self,
        lay: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        inter_size: cutlass.Constexpr,
        base: Int32,
        ptid: Int32,
        a_src: cute.Tensor,
        a_meta_src: cute.Tensor,
        routes_smem: Int32,
        proj: Int32,
        tier: Int32,
        local: Int32,
        nt: Int32,
        t0_w13: cute.Tensor,
        t1_w13: cute.Tensor,
        tier0_gate_experts: Int32,
        tier1_gate_experts: Int32,
        evict_b: Int32,
        has_hi0: Int32,
        has_blk1: Int32,
        has_hi1: Int32,
        a_step: Int32,
        bc_step: Int32,
    ):
        """Stream all K128 slabs of one FC1 projection into a32 + bc_k64 rings."""
        na = lay["a_stages"]
        nc = lay["bc_stages"]
        a32_slot = lay["a32_slot"]
        a_off = lay["a_off"]
        bar_a_full = lay["bar_a_full"]
        bar_a_empty = lay["bar_a_empty"]
        bar_bc_empty = lay["bar_bc_empty"]
        n_kblocks = k_size // 128

        wrow0 = Int64(0)
        wstride = Int64(0)
        row_bytes = Int32(0)
        if ptid == Int32(0):
            bits_p = Int32(self.ws_bits[0])
            wbase = get_ptr_as_int64(t0_w13, Int64(0))
            gcnt = tier0_gate_experts
            if tier == Int32(1):
                bits_p = Int32(self.ws_bits[1])
                wbase = get_ptr_as_int64(t1_w13, Int64(0))
                gcnt = tier1_gate_experts
            tu_p = Int64(8) * bits_p.to(Int64)
            half_n16 = Int64(inter_size // 16)
            exp_u32 = Int64(k_size // 16) * half_n16 * tu_p
            first_u32 = (
                Int64(proj) * Int64(gcnt) * exp_u32
                + Int64(local) * exp_u32
                + Int64(nt) * Int64(lay["n16"]) * tu_p
            )
            wrow0 = wbase + first_u32 * Int64(4)
            wstride = half_n16 * tu_p * Int64(4)
            row_bytes = Int32(lay["n16"] * 32) * bits_p

        for kb in cutlass.range(n_kblocks, unroll=1):
            # Issue B K64 halves first (ptid==0 hardware TMA) so DRAM loads lead A.
            if ptid == Int32(0):
                for bh in cutlass.range_constexpr(2):
                    bslot = bc_step % Int32(nc)
                    if bc_step >= Int32(nc):
                        _mbar_wait(
                            base + Int32(bar_bc_empty) + bslot * Int32(_BARRIER_BYTES),
                            ((bc_step // Int32(nc)) - Int32(1)) & Int32(1),
                        )
                    self._ws_m128_issue_bc_tma(
                        lay, base, bslot, kb * Int32(2) + Int32(bh),
                        wrow0, wstride, row_bytes, evict_b,
                    )
                    bc_step += Int32(1)
            else:
                bc_step += Int32(2)

            # Quarter 0 (always active for valid tile)
            as0 = a_step % Int32(na)
            if a_step >= Int32(na):
                _mbar_wait(
                    base + Int32(bar_a_empty) + as0 * Int32(_BARRIER_BYTES),
                    ((a_step // Int32(na)) - Int32(1)) & Int32(1),
                )
            self._ws_m128_issue_a32_fc1(
                k_size, base + Int32(a_off) + as0 * Int32(a32_slot),
                base + Int32(bar_a_full) + as0 * Int32(_BARRIER_BYTES),
                Int32(0), kb, proj, ptid, a_src, a_meta_src, routes_smem,
            )
            a_step += Int32(1)

            # Quarter 1 (rows 32..63)
            if has_hi0 != Int32(0):
                as1 = a_step % Int32(na)
                if a_step >= Int32(na):
                    _mbar_wait(
                        base + Int32(bar_a_empty) + as1 * Int32(_BARRIER_BYTES),
                        ((a_step // Int32(na)) - Int32(1)) & Int32(1),
                    )
                self._ws_m128_issue_a32_fc1(
                    k_size, base + Int32(a_off) + as1 * Int32(a32_slot),
                    base + Int32(bar_a_full) + as1 * Int32(_BARRIER_BYTES),
                    Int32(32), kb, proj, ptid, a_src, a_meta_src, routes_smem,
                )
                a_step += Int32(1)

            # Quarters 2 & 3 (Block 1: rows 64..127)
            if has_blk1 != Int32(0):
                as2 = a_step % Int32(na)
                if a_step >= Int32(na):
                    _mbar_wait(
                        base + Int32(bar_a_empty) + as2 * Int32(_BARRIER_BYTES),
                        ((a_step // Int32(na)) - Int32(1)) & Int32(1),
                    )
                self._ws_m128_issue_a32_fc1(
                    k_size, base + Int32(a_off) + as2 * Int32(a32_slot),
                    base + Int32(bar_a_full) + as2 * Int32(_BARRIER_BYTES),
                    Int32(64), kb, proj, ptid, a_src, a_meta_src, routes_smem,
                )
                a_step += Int32(1)

                if has_hi1 != Int32(0):
                    as3 = a_step % Int32(na)
                    if a_step >= Int32(na):
                        _mbar_wait(
                            base + Int32(bar_a_empty) + as3 * Int32(_BARRIER_BYTES),
                            ((a_step // Int32(na)) - Int32(1)) & Int32(1),
                        )
                    self._ws_m128_issue_a32_fc1(
                        k_size, base + Int32(a_off) + as3 * Int32(a32_slot),
                        base + Int32(bar_a_full) + as3 * Int32(_BARRIER_BYTES),
                        Int32(96), kb, proj, ptid, a_src, a_meta_src, routes_smem,
                    )
                    a_step += Int32(1)

        return a_step, bc_step

    @cute.jit
    def _ws_m128_consume_mb_cached(
        self,
        mb_c: cutlass.Constexpr,
        row_off_c: cutlass.Constexpr,
        facc: cute.Tensor,
        b_reg: cute.Tensor,
        a_base: Int32,
        meta_q: Int32,
        lane: Int32,
    ):
        """Compute one 16-row M-block using local ``iacc[4,4]`` + software-pipelined ``ar``/``nr`` LDSM."""
        from .fitq_ws_a8_syav_sm120 import _a8_rescale_x4

        iacc = cute.make_rmem_tensor((4, 4), Uint32)
        lrow = lane & Int32(15)
        lchunk = lane >> Int32(4)
        magic = Uint32(A8_MAGIC_BITS)
        row = Int32(row_off_c) + lrow

        ar0, ar1, ar2, ar3 = ldmatrix_m8n8x4_b16(
            a_base + row * Int32(128) + ((lchunk ^ row) & Int32(7)) * Int32(16)
        )
        c1 = Int32(2) + lchunk
        nr0, nr1, nr2, nr3 = ldmatrix_m8n8x4_b16(
            a_base + row * Int32(128) + ((c1 ^ row) & Int32(7)) * Int32(16)
        )

        for n in cutlass.range_constexpr(4):
            d0, d1, d2, d3 = imma_m16n8k32_s8(
                magic, magic, magic, magic, ar0, ar1, ar2, ar3, b_reg[0, n, 0], b_reg[0, n, 1]
            )
            iacc[n, 0], iacc[n, 1], iacc[n, 2], iacc[n, 3] = d0, d1, d2, d3
        c2 = Int32(4) + lchunk
        ar0, ar1, ar2, ar3 = ldmatrix_m8n8x4_b16(
            a_base + row * Int32(128) + ((c2 ^ row) & Int32(7)) * Int32(16)
        )

        for n in cutlass.range_constexpr(4):
            d0, d1, d2, d3 = imma_m16n8k32_s8(
                iacc[n, 0], iacc[n, 1], iacc[n, 2], iacc[n, 3],
                nr0, nr1, nr2, nr3, b_reg[1, n, 0], b_reg[1, n, 1],
            )
            iacc[n, 0], iacc[n, 1], iacc[n, 2], iacc[n, 3] = d0, d1, d2, d3
        c3 = Int32(6) + lchunk
        nr0, nr1, nr2, nr3 = ldmatrix_m8n8x4_b16(
            a_base + row * Int32(128) + ((c3 ^ row) & Int32(7)) * Int32(16)
        )

        rs_r = Int32(row_off_c) + (lane >> Int32(2))
        s0 = u32_as_f32(ld_shared_u32(meta_q + rs_r * Int32(8)))
        s1 = u32_as_f32(ld_shared_u32(meta_q + (rs_r + Int32(8)) * Int32(8)))

        for n in cutlass.range_constexpr(4):
            d0, d1, d2, d3 = imma_m16n8k32_s8(
                iacc[n, 0], iacc[n, 1], iacc[n, 2], iacc[n, 3],
                ar0, ar1, ar2, ar3, b_reg[2, n, 0], b_reg[2, n, 1],
            )
            iacc[n, 0], iacc[n, 1], iacc[n, 2], iacc[n, 3] = d0, d1, d2, d3

        for n in cutlass.range_constexpr(4):
            d0, d1, d2, d3 = imma_m16n8k32_s8(
                iacc[n, 0], iacc[n, 1], iacc[n, 2], iacc[n, 3],
                nr0, nr1, nr2, nr3, b_reg[3, n, 0], b_reg[3, n, 1],
            )
            iacc[n, 0], iacc[n, 1], iacc[n, 2], iacc[n, 3] = d0, d1, d2, d3
        for n in cutlass.range_constexpr(4):
            facc[mb_c, n, 0], facc[mb_c, n, 1], facc[mb_c, n, 2], facc[mb_c, n, 3] = _a8_rescale_x4(
                facc[mb_c, n, 0], facc[mb_c, n, 1], facc[mb_c, n, 2], facc[mb_c, n, 3],
                iacc[n, 0], iacc[n, 1], iacc[n, 2], iacc[n, 3], s0, s1,
            )

    @cute.jit
    def _ws_m128_consume_mb0_decode(
        self,
        bits: cutlass.Constexpr,
        lay: cutlass.Constexpr,
        facc: cute.Tensor,
        b_reg: cute.Tensor,
        base: Int32,
        a_base: Int32,
        bc0: Int32,
        bc1: Int32,
        slot0: Int32,
        slot1: Int32,
        bc_step: Int32,
        w_n: Int32,
        lane: Int32,
    ):
        """Consumer: compute mb=0 (using local 16-reg ``iacc[4,4]``) while decoding bc0/bc1 into ``b_reg[4,4,2]``."""
        from .fitq_ws_a8_syav_sm120 import _a8_rescale_x4

        iacc = cute.make_rmem_tensor((4, 4), Uint32)
        nc = lay["bc_stages"]
        bar_bc_full = lay["bar_bc_full"]
        bar_bc_empty = lay["bar_bc_empty"]
        tile_bytes = 32 * bits
        b_row_bytes = lay["n16"] * tile_bytes
        lrow = lane & Int32(15)
        lchunk = lane >> Int32(4)
        magic = Uint32(A8_MAGIC_BITS)
        t_off0 = (w_n * Int32(2)) * Int32(tile_bytes)
        t_off1 = t_off0 + Int32(tile_bytes)
        meta_q = a_base + Int32(32 * 128)

        if cutlass.const_expr(bits in (2, 3)):
            if cutlass.const_expr(self.ws_q):
                # Q codes: w0_b / w1_b / w2_b are the lane's previous-coarse / coarse / fine words; the
                # INT8 fragments are the exact 2q - 2*centre (no zero point).
                kind = self.ws_q_kinds[self.ws_bits.index(bits)]
                wp, wc, wf = fitq_q_lane_words(lane, kind)
                w0_b, w1_b = wp * Int32(4), wc * Int32(4)
                w2_b = w1_b if wf is None else wf * Int32(4)
                cross = None if wf is None else True
                qc = fitq_q_lane_consts(lane, kind, lean=True)
            else:
                kind = FITQ_T2 if cutlass.const_expr(bits == 2) else FITQ_T3
                w0, w1, w2, o0, o1, cross = fitq_syav_lane_layout(lane, kind)
                w0_b, w1_b, w2_b = w0 * Int32(4), w1 * Int32(4), w2 * Int32(4)
                k0, k1 = fitq_syav_lane_keys(lane)
            a0, b0, c0, a1, b1, c1 = self._m128_load_syav_pair(
                cross, bc0, bc0 + Int32(b_row_bytes), t_off0, w0_b, w1_b, w2_b
            )
            for ks in cutlass.range_constexpr(4):
                q0 = 2 * ks
                ra0 = (bc0 if cutlass.const_expr(q0 < 4) else bc1) + Int32((q0 % 4) * b_row_bytes)
                ra1 = ra0 + Int32(b_row_bytes)
                c_k = Int32(2 * ks) + lchunk
                ar0, ar1, ar2, ar3 = ldmatrix_m8n8x4_b16(
                    a_base + lrow * Int32(128) + ((c_k ^ lrow) & Int32(7)) * Int32(16)
                )

                if cutlass.const_expr(self.ws_q):
                    b0_0, b1_0 = fitq_q_to_s8x4x2(a0, b0, c0, qc, kind)
                    b0_1, b1_1 = fitq_q_to_s8x4x2(a1, b1, c1, qc, kind)
                else:
                    x0_0, x1_0 = fitq_syav_windows(a0, b0, c0, o0, o1, cross, kind)
                    x0_1, x1_1 = fitq_syav_windows(a1, b1, c1, o0, o1, cross, kind)
                    b0_0, b1_0, b0_1, b1_1 = fitq_syav_windows_to_s8x4x2_pair(
                        x0_0, x1_0, x0_1, x1_1, k0, k1
                    )
                b_reg[ks, 0, 0], b_reg[ks, 0, 1] = b0_0, b0_1
                b_reg[ks, 1, 0], b_reg[ks, 1, 1] = b1_0, b1_1

                a0, b0, c0, a1, b1, c1 = self._m128_load_syav_pair(
                    cross, ra0, ra1, t_off1, w0_b, w1_b, w2_b
                )

                for h in cutlass.range_constexpr(2):
                    if cutlass.const_expr(ks == 0):
                        ic0, ic1, ic2, ic3 = magic, magic, magic, magic
                    else:
                        ic0, ic1, ic2, ic3 = iacc[h, 0], iacc[h, 1], iacc[h, 2], iacc[h, 3]
                    bw0 = b0_0 if cutlass.const_expr(h == 0) else b1_0
                    bw1 = b0_1 if cutlass.const_expr(h == 0) else b1_1
                    d0, d1, d2, d3 = imma_m16n8k32_s8(
                        ic0, ic1, ic2, ic3, ar0, ar1, ar2, ar3, bw0, bw1
                    )
                    iacc[h, 0], iacc[h, 1], iacc[h, 2], iacc[h, 3] = d0, d1, d2, d3

                if cutlass.const_expr(self.ws_q):
                    c0_0, c1_0 = fitq_q_to_s8x4x2(a0, b0, c0, qc, kind)
                    c0_1, c1_1 = fitq_q_to_s8x4x2(a1, b1, c1, qc, kind)
                else:
                    x0_0, x1_0 = fitq_syav_windows(a0, b0, c0, o0, o1, cross, kind)
                    x0_1, x1_1 = fitq_syav_windows(a1, b1, c1, o0, o1, cross, kind)
                    c0_0, c1_0, c0_1, c1_1 = fitq_syav_windows_to_s8x4x2_pair(
                        x0_0, x1_0, x0_1, x1_1, k0, k1
                    )
                b_reg[ks, 2, 0], b_reg[ks, 2, 1] = c0_0, c0_1
                b_reg[ks, 3, 0], b_reg[ks, 3, 1] = c1_0, c1_1

                if cutlass.const_expr(ks == 1):
                    _fence_proxy_async_shared_cta()
                    _mbar_arrive(base + Int32(bar_bc_empty) + slot0 * Int32(_BARRIER_BYTES))
                    _mbar_wait(
                        base + Int32(bar_bc_full) + slot1 * Int32(_BARRIER_BYTES),
                        ((bc_step + Int32(1)) // Int32(nc)) & Int32(1),
                    )
                if cutlass.const_expr(ks < 3):
                    nq0 = 2 * (ks + 1)
                    nra0 = (bc0 if cutlass.const_expr(nq0 < 4) else bc1) + Int32((nq0 % 4) * b_row_bytes)
                    a0, b0, c0, a1, b1, c1 = self._m128_load_syav_pair(
                        cross, nra0, nra0 + Int32(b_row_bytes), t_off0, w0_b, w1_b, w2_b
                    )
                else:
                    _fence_proxy_async_shared_cta()
                    _mbar_arrive(base + Int32(bar_bc_empty) + slot1 * Int32(_BARRIER_BYTES))

                for h in cutlass.range_constexpr(2):
                    n = 2 + h
                    if cutlass.const_expr(ks == 0):
                        ic0, ic1, ic2, ic3 = magic, magic, magic, magic
                    else:
                        ic0, ic1, ic2, ic3 = iacc[n, 0], iacc[n, 1], iacc[n, 2], iacc[n, 3]
                    bw0 = c0_0 if cutlass.const_expr(h == 0) else c1_0
                    bw1 = c0_1 if cutlass.const_expr(h == 0) else c1_1
                    d0, d1, d2, d3 = imma_m16n8k32_s8(
                        ic0, ic1, ic2, ic3, ar0, ar1, ar2, ar3, bw0, bw1
                    )
                    iacc[n, 0], iacc[n, 1], iacc[n, 2], iacc[n, 3] = d0, d1, d2, d3
        else:
            kind = self.fitq_code_of(bits)
            ci, pi, fi = fitq_lane_words(lane, kind)
            ci_b, pi_b, fi_b = ci * Int32(4), pi * Int32(4), fi * Int32(4)
            odd_i32 = lane & Int32(1)
            p0, c0, f0, p1, c1, f1 = self._ws_load_fitq_pair(
                bits, bc0, bc0 + Int32(b_row_bytes), t_off0, ci_b, pi_b, fi_b
            )
            for ks in cutlass.range_constexpr(4):
                q0 = 2 * ks
                ra0 = (bc0 if cutlass.const_expr(q0 < 4) else bc1) + Int32((q0 % 4) * b_row_bytes)
                ra1 = ra0 + Int32(b_row_bytes)
                c_k = Int32(2 * ks) + lchunk
                ar0, ar1, ar2, ar3 = ldmatrix_m8n8x4_b16(
                    a_base + lrow * Int32(128) + ((c_k ^ lrow) & Int32(7)) * Int32(16)
                )

                b0_0, b1_0 = _fitq_split_to_s8x4x2_compact(c0, p0, f0, odd_i32, kind)
                b0_1, b1_1 = _fitq_split_to_s8x4x2_compact(c1, p1, f1, odd_i32, kind)
                b_reg[ks, 0, 0], b_reg[ks, 0, 1] = b0_0, b0_1
                b_reg[ks, 1, 0], b_reg[ks, 1, 1] = b1_0, b1_1

                p0, c0, f0, p1, c1, f1 = self._ws_load_fitq_pair(
                    bits, ra0, ra1, t_off1, ci_b, pi_b, fi_b
                )

                for h in cutlass.range_constexpr(2):
                    if cutlass.const_expr(ks == 0):
                        ic0, ic1, ic2, ic3 = magic, magic, magic, magic
                    else:
                        ic0, ic1, ic2, ic3 = iacc[h, 0], iacc[h, 1], iacc[h, 2], iacc[h, 3]
                    bw0 = b0_0 if cutlass.const_expr(h == 0) else b1_0
                    bw1 = b0_1 if cutlass.const_expr(h == 0) else b1_1
                    d0, d1, d2, d3 = imma_m16n8k32_s8(
                        ic0, ic1, ic2, ic3, ar0, ar1, ar2, ar3, bw0, bw1
                    )
                    iacc[h, 0], iacc[h, 1], iacc[h, 2], iacc[h, 3] = d0, d1, d2, d3

                c0_0, c1_0 = _fitq_split_to_s8x4x2_compact(c0, p0, f0, odd_i32, kind)
                c0_1, c1_1 = _fitq_split_to_s8x4x2_compact(c1, p1, f1, odd_i32, kind)
                b_reg[ks, 2, 0], b_reg[ks, 2, 1] = c0_0, c0_1
                b_reg[ks, 3, 0], b_reg[ks, 3, 1] = c1_0, c1_1

                if cutlass.const_expr(ks == 1):
                    _fence_proxy_async_shared_cta()
                    _mbar_arrive(base + Int32(bar_bc_empty) + slot0 * Int32(_BARRIER_BYTES))
                    _mbar_wait(
                        base + Int32(bar_bc_full) + slot1 * Int32(_BARRIER_BYTES),
                        ((bc_step + Int32(1)) // Int32(nc)) & Int32(1),
                    )
                if cutlass.const_expr(ks < 3):
                    nq0 = 2 * (ks + 1)
                    nra0 = (bc0 if cutlass.const_expr(nq0 < 4) else bc1) + Int32((nq0 % 4) * b_row_bytes)
                    p0, c0, f0, p1, c1, f1 = self._ws_load_fitq_pair(
                        bits, nra0, nra0 + Int32(b_row_bytes), t_off0, ci_b, pi_b, fi_b
                    )
                else:
                    _fence_proxy_async_shared_cta()
                    _mbar_arrive(base + Int32(bar_bc_empty) + slot1 * Int32(_BARRIER_BYTES))

                for h in cutlass.range_constexpr(2):
                    n = 2 + h
                    if cutlass.const_expr(ks == 0):
                        ic0, ic1, ic2, ic3 = magic, magic, magic, magic
                    else:
                        ic0, ic1, ic2, ic3 = iacc[n, 0], iacc[n, 1], iacc[n, 2], iacc[n, 3]
                    bw0 = c0_0 if cutlass.const_expr(h == 0) else c1_0
                    bw1 = c0_1 if cutlass.const_expr(h == 0) else c1_1
                    d0, d1, d2, d3 = imma_m16n8k32_s8(
                        ic0, ic1, ic2, ic3, ar0, ar1, ar2, ar3, bw0, bw1
                    )
                    iacc[n, 0], iacc[n, 1], iacc[n, 2], iacc[n, 3] = d0, d1, d2, d3

        rs_a = lane >> Int32(2)
        s0_a = u32_as_f32(ld_shared_u32(meta_q + rs_a * Int32(8)))
        s1_a = u32_as_f32(ld_shared_u32(meta_q + (rs_a + Int32(8)) * Int32(8)))
        for n in cutlass.range_constexpr(4):
            facc[0, n, 0], facc[0, n, 1], facc[0, n, 2], facc[0, n, 3] = _a8_rescale_x4(
                facc[0, n, 0], facc[0, n, 1], facc[0, n, 2], facc[0, n, 3],
                iacc[n, 0], iacc[n, 1], iacc[n, 2], iacc[n, 3], s0_a, s1_a,
            )

    @cute.jit
    def _ws_m128_consume_fc1_proj(
        self,
        bits: cutlass.Constexpr,
        lay: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        facc: cute.Tensor,
        base: Int32,
        hdr: Int32,
        tid: Int32,
        w_n: Int32,
        lane: Int32,
        a_step: Int32,
        bc_step_start: Int32,
    ):
        """Consumer: run one FC1 projection (M=128 or M=64) from async a32 + bc_k64 rings."""
        b_reg = cute.make_rmem_tensor((4, 4, 2), Uint32)
        na = lay["a_stages"]
        nc = lay["bc_stages"]
        a32_slot = lay["a32_slot"]
        bc_slot = lay["bc_slot"]
        a_off = lay["a_off"]
        bc_off = lay["bc_off"]
        bar_a_full = lay["bar_a_full"]
        bar_a_empty = lay["bar_a_empty"]
        bar_bc_full = lay["bar_bc_full"]
        zr_smem = base + Int32(lay["zr_off"])
        n_kblocks = k_size // 128
        has_hi0 = ld_shared_i32_relaxed(hdr + Int32(32))
        has_blk1 = ld_shared_i32_relaxed(hdr + Int32(36))
        has_hi1 = ld_shared_i32_relaxed(hdr + Int32(40))

        for mb in cutlass.range_constexpr(8):
            for n in cutlass.range_constexpr(4):
                for e in cutlass.range_constexpr(4):
                    facc[mb, n, e] = Float32(0.0)
        if cutlass.const_expr(bits in (2, 3, 6)):
            if tid < Int32(128):
                st_shared_i32(zr_smem + tid * Int32(4), Int32(0))
            _consumer_bar_sync()

        bc_step = bc_step_start
        for _kb in cutlass.range(n_kblocks, unroll=1):
            slot0 = bc_step % Int32(nc)
            slot1 = (bc_step + Int32(1)) % Int32(nc)
            as0 = a_step % Int32(na)
            _mbar_wait(
                base + Int32(bar_bc_full) + slot0 * Int32(_BARRIER_BYTES),
                (bc_step // Int32(nc)) & Int32(1),
            )
            _mbar_wait(
                base + Int32(bar_a_full) + as0 * Int32(_BARRIER_BYTES),
                (a_step // Int32(na)) & Int32(1),
            )
            a0_base = base + Int32(a_off) + as0 * Int32(a32_slot)
            bc0 = base + Int32(bc_off) + slot0 * Int32(bc_slot)
            bc1 = base + Int32(bc_off) + slot1 * Int32(bc_slot)

            self._m128_accum_zr_q32(bits, a0_base + Int32(32 * 128), zr_smem, tid)
            self._ws_m128_consume_mb0_decode(
                bits, lay, facc, b_reg, base, a0_base, bc0, bc1, slot0, slot1, bc_step, w_n, lane
            )
            self._ws_m128_consume_mb_cached(
                1, 16, facc, b_reg, a0_base, a0_base + Int32(32 * 128), lane
            )
            _mbar_arrive(base + Int32(bar_a_empty) + as0 * Int32(_BARRIER_BYTES))
            a_step += Int32(1)
            bc_step += Int32(2)

            if has_hi0 != Int32(0):
                as1 = a_step % Int32(na)
                _mbar_wait(
                    base + Int32(bar_a_full) + as1 * Int32(_BARRIER_BYTES),
                    (a_step // Int32(na)) & Int32(1),
                )
                a1_base = base + Int32(a_off) + as1 * Int32(a32_slot)
                self._m128_accum_zr_q32(bits, a1_base + Int32(32 * 128), zr_smem + Int32(32 * 4), tid)
                self._ws_m128_consume_mb_cached(
                    2, 0, facc, b_reg, a1_base, a1_base + Int32(32 * 128), lane
                )
                self._ws_m128_consume_mb_cached(
                    3, 16, facc, b_reg, a1_base, a1_base + Int32(32 * 128), lane
                )
                _mbar_arrive(base + Int32(bar_a_empty) + as1 * Int32(_BARRIER_BYTES))
                a_step += Int32(1)

            if has_blk1 != Int32(0):
                as2 = a_step % Int32(na)
                _mbar_wait(
                    base + Int32(bar_a_full) + as2 * Int32(_BARRIER_BYTES),
                    (a_step // Int32(na)) & Int32(1),
                )
                a2_base = base + Int32(a_off) + as2 * Int32(a32_slot)
                self._m128_accum_zr_q32(bits, a2_base + Int32(32 * 128), zr_smem + Int32(64 * 4), tid)
                self._ws_m128_consume_mb_cached(
                    4, 0, facc, b_reg, a2_base, a2_base + Int32(32 * 128), lane
                )
                self._ws_m128_consume_mb_cached(
                    5, 16, facc, b_reg, a2_base, a2_base + Int32(32 * 128), lane
                )
                _mbar_arrive(base + Int32(bar_a_empty) + as2 * Int32(_BARRIER_BYTES))
                a_step += Int32(1)

                if has_hi1 != Int32(0):
                    as3 = a_step % Int32(na)
                    _mbar_wait(
                        base + Int32(bar_a_full) + as3 * Int32(_BARRIER_BYTES),
                        (a_step // Int32(na)) & Int32(1),
                    )
                    a3_base = base + Int32(a_off) + as3 * Int32(a32_slot)
                    self._m128_accum_zr_q32(bits, a3_base + Int32(32 * 128), zr_smem + Int32(96 * 4), tid)
                    self._ws_m128_consume_mb_cached(
                        6, 0, facc, b_reg, a3_base, a3_base + Int32(32 * 128), lane
                    )
                    self._ws_m128_consume_mb_cached(
                        7, 16, facc, b_reg, a3_base, a3_base + Int32(32 * 128), lane
                    )
                    _mbar_arrive(base + Int32(bar_a_empty) + as3 * Int32(_BARRIER_BYTES))
                    a_step += Int32(1)

        if cutlass.const_expr(bits in (2, 3, 6)):
            _consumer_bar_sync()
        self._m128_fold_zr_facc(bits, facc, zr_smem, lane, has_hi0, has_blk1, has_hi1)
        return a_step

    @cute.jit
    def _ws_m128_store_gate_smem(
        self,
        lay: cutlass.Constexpr,
        facc: cute.Tensor,
        w_n: Int32,
        lane: Int32,
        base: Int32,
        has_hi0: Int32,
        has_blk1: Int32,
        has_hi1: Int32,
        gscale: Float32,
        gate_row_scales: Int64,
    ):
        """Consumer: store M=128, N=256 gate into SMEM (XOR-swizzled FP16 or per-32-col s10)."""
        from .fitq_ws_a8 import (
            _f32_to_bf16_ceil,
            _f32x4_to_s10x4,
            _fmax_abs_f32,
            _rcp_approx_div_f32,
            _st_shared_u16,
        )

        q = lane & Int32(3)
        if cutlass.const_expr(bool(lay["use_fp16_gate"])):
            sc_col = w_n * Int32(32) + Int32(2) * q
            gsc_u32 = [
                ld_global_nc_u32(gate_row_scales + (sc_col + Int32(8 * n)).to(Int64) * Int64(2))
                for n in range(4)
            ]
            r_stm = lane & Int32(7)
            c16_swz = (w_n * Int32(4) + (lane >> Int32(3))) ^ r_stm
            gate_base = base + Int32(lay["gate_off"]) + c16_swz * Int32(16)
            for mb in cutlass.range_constexpr(8):
                do_mb = Int32(1)
                if cutlass.const_expr(mb in (2, 3)):
                    do_mb = has_hi0
                elif cutlass.const_expr(mb in (4, 5)):
                    do_mb = has_blk1
                elif cutlass.const_expr(mb in (6, 7)):
                    do_mb = (has_blk1 != Int32(0) and has_hi1 != Int32(0)).to(Int32)
                if cutlass.const_expr(mb < 2) or do_mb != Int32(0):
                    for rh in cutlass.range_constexpr(2):
                        g0s0, g0s1 = f16x2_to_f32x2(gsc_u32[0])
                        g1s0, g1s1 = f16x2_to_f32x2(gsc_u32[1])
                        g2s0, g2s1 = f16x2_to_f32x2(gsc_u32[2])
                        g3s0, g3s1 = f16x2_to_f32x2(gsc_u32[3])
                        w0 = pack_f32x2_to_f16x2(
                            facc[mb, 0, 2 * rh] * (g0s0 * gscale), facc[mb, 0, 2 * rh + 1] * (g0s1 * gscale)
                        )
                        w1 = pack_f32x2_to_f16x2(
                            facc[mb, 1, 2 * rh] * (g1s0 * gscale), facc[mb, 1, 2 * rh + 1] * (g1s1 * gscale)
                        )
                        w2 = pack_f32x2_to_f16x2(
                            facc[mb, 2, 2 * rh] * (g2s0 * gscale), facc[mb, 2, 2 * rh + 1] * (g2s1 * gscale)
                        )
                        w3 = pack_f32x2_to_f16x2(
                            facc[mb, 3, 2 * rh] * (g3s0 * gscale), facc[mb, 3, 2 * rh + 1] * (g3s1 * gscale)
                        )
                        r_row = Int32(16 * mb + 8 * rh) + r_stm
                        _stmatrix_m8n8x4_b16(gate_base + r_row * Int32(512), w0, w1, w2, w3)
        else:
            b0 = q & Int32(1)
            b1 = q >> Int32(1)
            row_in_8 = lane >> Int32(2)
            hi_base = base + Int32(lay["gate_hi_off"]) + w_n * Int32(32) + q * Int32(8)
            lo_base = base + Int32(lay["gate_lo_off"])
            sc_base = base + Int32(lay["gate_sc_off"])
            for mb in cutlass.range_constexpr(8):
                do_mb = Int32(1)
                if cutlass.const_expr(mb in (2, 3)):
                    do_mb = has_hi0
                elif cutlass.const_expr(mb in (4, 5)):
                    do_mb = has_blk1
                elif cutlass.const_expr(mb in (6, 7)):
                    do_mb = (has_blk1 != Int32(0) and has_hi1 != Int32(0)).to(Int32)
                if cutlass.const_expr(mb < 2) or do_mb != Int32(0):
                    for rh in cutlass.range_constexpr(2):
                        row = Int32(16 * mb + 8 * rh) + row_in_8
                        x0, x1 = facc[mb, 0, 2 * rh], facc[mb, 0, 2 * rh + 1]
                        x2, x3 = facc[mb, 1, 2 * rh], facc[mb, 1, 2 * rh + 1]
                        x4, x5 = facc[mb, 2, 2 * rh], facc[mb, 2, 2 * rh + 1]
                        x6, x7 = facc[mb, 3, 2 * rh], facc[mb, 3, 2 * rh + 1]
                        amax = _fmax_abs_f32(Float32(0.0), x0)
                        amax = _fmax_abs_f32(amax, x1)
                        amax = _fmax_abs_f32(amax, x2)
                        amax = _fmax_abs_f32(amax, x3)
                        amax = _fmax_abs_f32(amax, x4)
                        amax = _fmax_abs_f32(amax, x5)
                        amax = _fmax_abs_f32(amax, x6)
                        amax = _fmax_abs_f32(amax, x7)
                        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1))
                        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=2))
                        sc_u16, sc_f32 = _f32_to_bf16_ceil(amax * Float32(_INV_511))
                        inv = _rcp_approx_div_f32(Float32(0.999996), sc_f32)
                        p0, lo0 = _f32x4_to_s10x4(x0, x1, x2, x3, inv)
                        p1, lo1 = _f32x4_to_s10x4(x4, x5, x6, x7, inv)
                        send1 = cutlass.select_(b1 != Int32(0), p0, p1)
                        recv1 = cute.arch.shuffle_sync_bfly(send1, offset=2)
                        u0 = cutlass.select_(b1 != Int32(0), recv1, p0)
                        u1 = cutlass.select_(b1 != Int32(0), p1, recv1)
                        even_h = prmt_b32(u0, u1, 0x5410)
                        odd_h = prmt_b32(u0, u1, 0x7632)
                        send2 = cutlass.select_(b0 != Int32(0), even_h, odd_h)
                        recv2 = cute.arch.shuffle_sync_bfly(send2, offset=1)
                        pa = cutlass.select_(b0 != Int32(0), recv2, even_h)
                        pb = cutlass.select_(b0 != Int32(0), odd_h, recv2)
                        hi0 = prmt_b32(pa, pb, 0x5410)
                        hi1 = prmt_b32(pa, pb, 0x7632)
                        qsh = Uint32(q * Int32(4))
                        lo0_w = lo0 << qsh
                        lo0_w = lo0_w | cute.arch.shuffle_sync_bfly(lo0_w, offset=1)
                        lo0_w = lo0_w | cute.arch.shuffle_sync_bfly(lo0_w, offset=2)
                        lo1_w = lo1 << qsh
                        lo1_w = lo1_w | cute.arch.shuffle_sync_bfly(lo1_w, offset=1)
                        lo1_w = lo1_w | cute.arch.shuffle_sync_bfly(lo1_w, offset=2)
                        st_shared_v2_u32_a8(hi_base + row * Int32(256), hi0, hi1)
                        if q == Int32(0):
                            g_idx = row * Int32(8) + w_n
                            st_shared_v2_u32_a8(lo_base + g_idx * Int32(8), lo0_w, lo1_w)
                            _st_shared_u16(sc_base + g_idx * Int32(2), sc_u16)

    @cute.jit
    def _ws_m128_act_store_smem(
        self,
        lay: cutlass.Constexpr,
        facc: cute.Tensor,
        tid: Int32,
        w_n: Int32,
        lane: Int32,
        base: Int32,
        hdr: Int32,
        nt: Int32,
        expert: Int32,
        gscale: Float32,
        gate_row_scales: Int64,
        uscale: Float32,
        up_row_scales: Int64,
        c_out: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        topk_weights: cute.Tensor,
        workspace: cute.Tensor,
    ):
        """Consumer: fuse in-SMEM gate + ping-pong stmatrix up -> SwiGLU/SiTU -> H128 -> INT8."""
        from .fitq_ws_a8 import (
            _fast_sigmoid_f32,
            _had128_quad_unscaled_branchless,
            _ld_shared_bf16_as_f32,
            _s10x4_scaled_to_f32x4,
            _warp_all_i32,
        )

        q = lane & Int32(3)
        odd = lane & Int32(1)
        src_lane = (lane & Int32(-4)) | ((lane & Int32(3)) >> Int32(1))
        half_idx = w_n >> Int32(2)
        w_in_half = w_n & Int32(3)
        routes_smem = hdr + Int32(64)

        # Pack ALL 128 FP32 facc[8,4,4] -> 64 packed FP16x2 Uint32 up_f16[8,2,4] UP FRONT!
        # Frees 69 live GPRs (128 -> 64 + 5 scale regs) before H128/s10/quantize_and_store,
        # guarantees STACK == 0 on both K2/K3 and K4/K6, and computes u*uscale ONCE instead of 16x!
        sc_col = w_n * Int32(32) + Int32(2) * q
        u0s0, u0s1 = f16x2_to_f32x2(ld_global_nc_u32(up_row_scales + Int64(sc_col) * Int64(2)))
        u1s0, u1s1 = f16x2_to_f32x2(ld_global_nc_u32(up_row_scales + Int64(sc_col + Int32(8)) * Int64(2)))
        u2s0, u2s1 = f16x2_to_f32x2(ld_global_nc_u32(up_row_scales + Int64(sc_col + Int32(16)) * Int64(2)))
        u3s0, u3s1 = f16x2_to_f32x2(ld_global_nc_u32(up_row_scales + Int64(sc_col + Int32(24)) * Int64(2)))
        u0s0, u0s1 = u0s0 * uscale, u0s1 * uscale
        u1s0, u1s1 = u1s0 * uscale, u1s1 * uscale
        u2s0, u2s1 = u2s0 * uscale, u2s1 * uscale
        u3s0, u3s1 = u3s0 * uscale, u3s1 * uscale
        up_f16 = cute.make_rmem_tensor((8, 2, 4), Uint32)
        for mb in cutlass.range_constexpr(8):
            for rh in cutlass.range_constexpr(2):
                up_f16[mb, rh, 0] = pack_f32x2_to_f16x2(
                    facc[mb, 0, 2 * rh] * u0s0, facc[mb, 0, 2 * rh + 1] * u0s1
                )
                up_f16[mb, rh, 1] = pack_f32x2_to_f16x2(
                    facc[mb, 1, 2 * rh] * u1s0, facc[mb, 1, 2 * rh + 1] * u1s1
                )
                up_f16[mb, rh, 2] = pack_f32x2_to_f16x2(
                    facc[mb, 2, 2 * rh] * u2s0, facc[mb, 2, 2 * rh + 1] * u2s1
                )
                up_f16[mb, rh, 3] = pack_f32x2_to_f16x2(
                    facc[mb, 3, 2 * rh] * u3s0, facc[mb, 3, 2 * rh + 1] * u3s1
                )

        if tid < Int32(128):
            topk_w_ptr = get_ptr_as_int64(topk_weights, Int64(0))
            rt_w = ld_shared_i32_relaxed(routes_smem + tid * Int32(4))
            if rt_w >= Int32(0):
                _st_shared_u32_m128(
                    base + Int32(lay["wt_off"]) + tid * Int32(4),
                    ld_global_nc_u32(topk_w_ptr + Int64(rt_w) * Int64(4)),
                )
            else:
                _st_shared_u32_m128(base + Int32(lay["wt_off"]) + tid * Int32(4), Uint32(0))

        act_col0 = nt * Int32(256) + half_idx * Int32(128) + lane * Int32(4)
        act_kb = nt * Int32(2) + half_idx
        isz_i64 = Int64(self.intermediate_size)
        rot_row = Int64(3 * self.intermediate_size)
        s_base = Int64(expert) * rot_row + Int64(act_col0)
        svg_01, svg_23 = ld_global_nc_v2_u32(get_ptr_as_int64(intermediate_rotations, s_base))
        svu_01, svu_23 = ld_global_nc_v2_u32(
            get_ptr_as_int64(intermediate_rotations, s_base + isz_i64)
        )
        sd_01, sd_23 = ld_global_nc_v2_u32(
            get_ptr_as_int64(intermediate_rotations, s_base + isz_i64 + isz_i64)
        )
        sg0 = _lane_bit_sign_f32(lane, Int32(1))
        sg1 = _lane_bit_sign_f32(lane, Int32(2))
        sg2 = _lane_bit_sign_f32(lane, Int32(4))
        sg3 = _lane_bit_sign_f32(lane, Int32(8))
        sg4 = _lane_bit_sign_f32(lane, Int32(16))
        if cutlass.const_expr(self.driver.activation_is_situ):
            beta = Float32(SITU_DEFAULT_BETA)
            linear_beta = Float32(SITU_DEFAULT_LINEAR_BETA)
            inv_beta = Float32(1.0 / SITU_DEFAULT_BETA)

        act_row_stride_c = (self.intermediate_size + self.intermediate_size // 16 + 15) & ~15
        act_base_ptr = get_ptr_as_int64(c_out, Int64(0))
        act_col_ptr = act_base_ptr + Int64(act_col0)
        act_meta_ptr = act_base_ptr + isz_i64 + Int64(act_kb) * Int64(8)
        tok_exp_base = get_ptr_as_int64(workspace, Int64(0)) + Int64(self.ws_tok_exp_off)

        r_stm = lane & Int32(7)
        up_c16 = (w_n * Int32(4) + (lane >> Int32(3))) ^ r_stm
        lane_c16 = half_idx * Int32(16) + (lane >> Int32(1))
        lane_sub8 = (lane & Int32(1)) * Int32(8)

        if cutlass.const_expr(not bool(lay["use_fp16_gate"])):
            gate_hi_col = half_idx * Int32(128) + lane * Int32(4)
            grs01, grs23 = ld_global_nc_v2_u32(gate_row_scales + Int64(gate_hi_col) * Int64(2))
            gs0_s, gs1_s = f16x2_to_f32x2(grs01)
            gs2_s, gs3_s = f16x2_to_f32x2(grs23)
            gs0_s, gs1_s = gs0_s * gscale, gs1_s * gscale
            gs2_s, gs3_s = gs2_s * gscale, gs3_s * gscale

        has_hi0 = ld_shared_i32_relaxed(hdr + Int32(32))
        has_blk1 = ld_shared_i32_relaxed(hdr + Int32(36))
        has_hi1 = ld_shared_i32_relaxed(hdr + Int32(40))
        for mb in cutlass.range_constexpr(8):
            do_mb = Int32(1)
            if cutlass.const_expr(mb in (2, 3)):
                do_mb = has_hi0
            elif cutlass.const_expr(mb in (4, 5)):
                do_mb = has_blk1
            elif cutlass.const_expr(mb in (6, 7)):
                do_mb = (has_blk1 != Int32(0) and has_hi1 != Int32(0)).to(Int32)
            if cutlass.const_expr(mb < 2) or do_mb != Int32(0):
                if cutlass.const_expr(not bool(lay["use_fp16_gate"])):
                    mb_buf = base + Int32(lay["gate_hi_off"] + 16 * mb * 256)
                    ghi_00 = ld_shared_u32(mb_buf + gate_hi_col + w_in_half * Int32(256))
                    ghi_01 = ld_shared_u32(mb_buf + gate_hi_col + (w_in_half + Int32(4)) * Int32(256))
                    ghi_10 = ld_shared_u32(mb_buf + gate_hi_col + (w_in_half + Int32(8)) * Int32(256))
                    ghi_11 = ld_shared_u32(mb_buf + gate_hi_col + (w_in_half + Int32(12)) * Int32(256))
                    _consumer_bar_sync()
                for rh in cutlass.range_constexpr(2):
                    if cutlass.const_expr(bool(lay["use_fp16_gate"])):
                        up_buf = base + Int32(lay["gate_off"] + (16 * mb + 8 * rh) * 512)
                        r0_8 = w_in_half
                        r1_8 = w_in_half + Int32(4)
                        g0_01, g0_23 = ld_shared_v2_u32(
                            up_buf + r0_8 * Int32(512) + (lane_c16 ^ r0_8) * Int32(16) + lane_sub8
                        )
                        g1_01, g1_23 = ld_shared_v2_u32(
                            up_buf + r1_8 * Int32(512) + (lane_c16 ^ r1_8) * Int32(16) + lane_sub8
                        )
                        _consumer_bar_sync()
                    else:
                        up_buf = mb_buf
                        if cutlass.const_expr(rh == 1):
                            _consumer_bar_sync()
                    _stmatrix_m8n8x4_b16(
                        up_buf + r_stm * Int32(512) + up_c16 * Int32(16),
                        up_f16[mb, rh, 0], up_f16[mb, rh, 1], up_f16[mb, rh, 2], up_f16[mb, rh, 3],
                    )
                    _consumer_bar_sync()
                    for rr in cutlass.range_constexpr(2):
                        r_in_8 = w_in_half + Int32(rr * 4)
                        r_full = Int32(16 * mb + 8 * rh) + r_in_8
                        route = ld_shared_i32_relaxed(routes_smem + r_full * Int32(4))
                        if _warp_all_i32((route >= Int32(0)).to(Int32)) != Int32(0):
                            swz_off = (lane_c16 ^ r_in_8) * Int32(16) + lane_sub8
                            if cutlass.const_expr(bool(lay["use_fp16_gate"])):
                                gp01 = g0_01 if cutlass.const_expr(rr == 0) else g1_01
                                gp23 = g0_23 if cutlass.const_expr(rr == 0) else g1_23
                                g0, g1 = f16x2_to_f32x2(gp01)
                                g2, g3 = f16x2_to_f32x2(gp23)
                            else:
                                g_hi = (
                                    (ghi_00 if cutlass.const_expr(rr == 0) else ghi_01)
                                    if cutlass.const_expr(rh == 0)
                                    else (ghi_10 if cutlass.const_expr(rr == 0) else ghi_11)
                                )
                                g_idx = r_full * Int32(8) + half_idx * Int32(4) + (lane >> Int32(3))
                                g_lo_w = ld_shared_u32(
                                    base + Int32(lay["gate_lo_off"]) + g_idx * Int32(8) + ((lane >> Int32(2)) & Int32(1)) * Int32(4)
                                )
                                g_sc = _ld_shared_bf16_as_f32(base + Int32(lay["gate_sc_off"]) + g_idx * Int32(2))
                                g_lo8 = (g_lo_w >> Uint32((lane & Int32(3)) * Int32(8))) & Uint32(0xFF)
                                g0, g1, g2, g3 = _s10x4_scaled_to_f32x4(g_hi, g_lo8, g_sc)
                                g0, g1 = g0 * gs0_s, g1 * gs1_s
                                g2, g3 = g2 * gs2_s, g3 * gs3_s
                            up01, up23 = ld_shared_v2_u32(
                                up_buf + r_in_8 * Int32(512) + swz_off
                            )
                            u0, u1 = f16x2_to_f32x2(up01)
                            u2, u3 = f16x2_to_f32x2(up23)
                            gh0, gh1, gh2, gh3, uh0, uh1, uh2, uh3 = (
                                self.driver._had128_quad_pair_branchless(
                                    g0, g1, g2, g3, u0, u1, u2, u3,
                                    sg0, sg1, sg2, sg3, sg4,
                                )
                            )
                            svg0, svg1 = f16x2_to_f32x2(svg_01)
                            svg2, svg3 = f16x2_to_f32x2(svg_23)
                            svu0, svu1 = f16x2_to_f32x2(svu_01)
                            svu2, svu3 = f16x2_to_f32x2(svu_23)
                            sd0, sd1 = f16x2_to_f32x2(sd_01)
                            sd2, sd3 = f16x2_to_f32x2(sd_23)
                            ig0, ig1, ig2, ig3 = gh0 * svg0, gh1 * svg1, gh2 * svg2, gh3 * svg3
                            iu0, iu1, iu2, iu3 = uh0 * svu0, uh1 * svu1, uh2 * svu2, uh3 * svu3
                            if cutlass.const_expr(self.driver.activation_is_situ):
                                a0 = beta * cute.math.tanh(ig0 * inv_beta, fastmath=self.driver.fast_math) * _fast_sigmoid_f32(ig0) * linear_beta * cute.math.tanh(iu0 / linear_beta, fastmath=self.driver.fast_math) * sd0
                                a1 = beta * cute.math.tanh(ig1 * inv_beta, fastmath=self.driver.fast_math) * _fast_sigmoid_f32(ig1) * linear_beta * cute.math.tanh(iu1 / linear_beta, fastmath=self.driver.fast_math) * sd1
                                a2 = beta * cute.math.tanh(ig2 * inv_beta, fastmath=self.driver.fast_math) * _fast_sigmoid_f32(ig2) * linear_beta * cute.math.tanh(iu2 / linear_beta, fastmath=self.driver.fast_math) * sd2
                                a3 = beta * cute.math.tanh(ig3 * inv_beta, fastmath=self.driver.fast_math) * _fast_sigmoid_f32(ig3) * linear_beta * cute.math.tanh(iu3 / linear_beta, fastmath=self.driver.fast_math) * sd3
                            else:
                                ig0, iu0 = self.driver._clamp_swiglu_inputs(ig0, iu0)
                                ig1, iu1 = self.driver._clamp_swiglu_inputs(ig1, iu1)
                                ig2, iu2 = self.driver._clamp_swiglu_inputs(ig2, iu2)
                                ig3, iu3 = self.driver._clamp_swiglu_inputs(ig3, iu3)
                                g0_act = ig0 * _fast_sigmoid_f32(ig0)
                                g1_act = ig1 * _fast_sigmoid_f32(ig1)
                                g2_act = ig2 * _fast_sigmoid_f32(ig2)
                                g3_act = ig3 * _fast_sigmoid_f32(ig3)
                                if cutlass.const_expr(self.driver.activation_is_post_clamp):
                                    lim = Float32(self.driver.swiglu_limit)
                                    g0_act = cutlass.select_(g0_act > lim, lim, g0_act)
                                    g1_act = cutlass.select_(g1_act > lim, lim, g1_act)
                                    g2_act = cutlass.select_(g2_act > lim, lim, g2_act)
                                    g3_act = cutlass.select_(g3_act > lim, lim, g3_act)
                                a0, a1, a2, a3 = g0_act * iu0 * sd0, g1_act * iu1 * sd1, g2_act * iu2 * sd2, g3_act * iu3 * sd3
                            ho0, ho1, ho2, ho3 = _had128_quad_unscaled_branchless(
                                a0, a1, a2, a3, sg0, sg1, sg2, sg3, sg4
                            )
                            row_off = Int64(route) * Int64(act_row_stride_c)
                            route_wt = ld_shared_u32(base + Int32(lay["wt_off"]) + r_full * Int32(4))
                            self._quantize_and_store_a8_warp(
                                ho0, ho1, ho2, ho3, lane, odd, src_lane,
                                act_col_ptr + row_off, act_meta_ptr + row_off,
                                route, Int64(0), tok_exp_base,
                                self.ws_stream_store, route_wt,
                            )
                    if cutlass.const_expr(lay["up_bufs"] == 1 and mb == 0 and rh == 0):
                        # Retire all reads of gate[0..7] once before slab 1 reuses gate[0..7].
                        _consumer_bar_sync()

    @cute.kernel
    def m128_fc1_act_a8_kernel(
        self,
        a_src: cute.Tensor,
        a_meta_src: cute.Tensor,
        t0_w13: cute.Tensor,
        t1_w13: cute.Tensor,
        t0_w13_global: cute.Tensor,
        t1_w13_global: cute.Tensor,
        c_out: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        topk_weights: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_gate_experts: Int32,
        tier1_gate_experts: Int32,
        tier0_up_experts: Int32,
        tier1_up_experts: Int32,
        active_m: Int32,
        workspace: cute.Tensor,
    ):
        from .fitq_ws_a8 import _warp_all_i32

        lay = self._m128_fc1_layout
        tile_n = lay["tile_n"]
        na = lay["a_stages"]
        nc = lay["bc_stages"]
        tile_off = lay["tile_off"]
        tile_slot = lay["tile_slot"]
        bar_a_full = lay["bar_a_full"]
        bar_a_empty = lay["bar_a_empty"]
        bar_bc_full = lay["bar_bc_full"]
        bar_bc_empty = lay["bar_bc_empty"]
        bar_t_full = lay["bar_t_full"]
        bar_t_empty = lay["bar_t_empty"]
        k_size = self.hidden_size
        inter_size = self.intermediate_size

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        cta = Int32(bidx)
        grid = Int32(gdim)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, lay["shared_words"]], 128
            ]

        storage = smem.allocate(Storage)
        base = shared_ptr_to_u32(storage.words.data_ptr())

        if tid == Int32(0):
            for s in cutlass.range_constexpr(na):
                _mbar_init(base + Int32(bar_a_full + s * _BARRIER_BYTES), Int32(_PRODUCER_THREADS))
                _mbar_init(base + Int32(bar_a_empty + s * _BARRIER_BYTES), Int32(256))
            for s in cutlass.range_constexpr(nc):
                _mbar_init(base + Int32(bar_bc_full + s * _BARRIER_BYTES), Int32(1))
                _mbar_init(base + Int32(bar_bc_empty + s * _BARRIER_BYTES), Int32(256))
            for s in cutlass.range_constexpr(_M128_TILE_STAGES):
                _mbar_init(base + Int32(bar_t_full + s * _BARRIER_BYTES), Int32(_PRODUCER_THREADS))
                _mbar_init(base + Int32(bar_t_empty + s * _BARRIER_BYTES), Int32(256))
            _fence_mbar_init()
        cute.arch.sync_threads()

        route_blocks = packed_route_count[Int32(0)].to(Int32) // Int32(64)
        n_tiles = Int32(inter_size // tile_n)
        live = active_m * Int32(self.top_k)

        if tid >= Int32(256):
            # ---------------- PRODUCER (128 threads @ 56 regs) ----------------
            cute.arch.warpgroup_reg_dealloc(_WS_M128_PROD_REGS)
            ptid = tid - Int32(256)
            plane = ptid & Int32(31)
            ws_base_p = get_ptr_as_int64(workspace, Int64(0))
            claim_idx = Int32(0)
            ti = Int32(0)
            a_step = Int32(0)
            bc_step = Int32(0)
            done = Int32(0)

            while done == Int32(0):
                ts = ti & Int32(1)
                if ti >= Int32(_M128_TILE_STAGES):
                    _mbar_wait(
                        base + Int32(bar_t_empty) + ts * Int32(_BARRIER_BYTES),
                        ((ti >> Int32(1)) - Int32(1)) & Int32(1),
                    )
                hdr = base + Int32(tile_off) + ts * Int32(tile_slot)
                routes_smem = hdr + Int32(64)

                # Claim until we hit a non-empty tile or exhaust all tiles.
                published = Int32(0)
                while published == Int32(0):
                    if ptid == Int32(0):
                        claim_idx, rb0, rb1, nt, comb, gt, gl, ut, ul = self._m128_claim_one(
                            True, cta, grid, route_blocks, n_tiles, ws_base_p, claim_idx,
                            block_expert_ids, descriptor_map,
                            tier0_num_experts, tier1_num_experts,
                            tier0_gate_experts, tier1_gate_experts,
                            tier0_up_experts, tier1_up_experts,
                        )
                        st_shared_i32(hdr + Int32(0), rb0)
                        st_shared_i32(hdr + Int32(4), rb1)
                        st_shared_i32(hdr + Int32(8), nt)
                        st_shared_i32(hdr + Int32(12), comb)
                        st_shared_i32(hdr + Int32(16), gt)
                        st_shared_i32(hdr + Int32(20), gl)
                        st_shared_i32(hdr + Int32(24), ut)
                        st_shared_i32(hdr + Int32(28), ul)
                    _producer_bar_sync()
                    rb0_p = ld_shared_i32_relaxed(hdr + Int32(0))
                    if rb0_p < Int32(0):
                        # Publish sentinel and exit producer loop.
                        _mbar_arrive(base + Int32(bar_t_full) + ts * Int32(_BARRIER_BYTES))
                        published = Int32(1)
                        done = Int32(1)
                    else:
                        rb1_p = ld_shared_i32_relaxed(hdr + Int32(4))
                        rv = Int32(-1)
                        if ptid < Int32(64):
                            rv = packed_route_indices[Int64(rb0_p) * Int64(64) + Int64(ptid)].to(Int32)
                        elif rb1_p >= Int32(0):
                            rv = packed_route_indices[Int64(rb1_p) * Int64(64) + Int64(ptid - Int32(64))].to(Int32)
                        if rv >= live:
                            rv = Int32(-1)
                        st_shared_i32(routes_smem + ptid * Int32(4), rv)
                        _producer_bar_sync()

                        r_c0 = ld_shared_i32_relaxed(routes_smem + plane * Int32(4))
                        r_c1 = ld_shared_i32_relaxed(routes_smem + (plane + Int32(32)) * Int32(4))
                        r_c2 = ld_shared_i32_relaxed(routes_smem + (plane + Int32(64)) * Int32(4))
                        r_c3 = ld_shared_i32_relaxed(routes_smem + (plane + Int32(96)) * Int32(4))
                        has_lo0 = (_warp_all_i32((r_c0 < Int32(0)).to(Int32)) == Int32(0)).to(Int32)
                        has_hi0 = (_warp_all_i32((r_c1 < Int32(0)).to(Int32)) == Int32(0)).to(Int32)
                        has_lo1 = (_warp_all_i32((r_c2 < Int32(0)).to(Int32)) == Int32(0)).to(Int32)
                        has_hi1 = (_warp_all_i32((r_c3 < Int32(0)).to(Int32)) == Int32(0)).to(Int32)
                        has_blk1 = (rb1_p >= Int32(0) and (has_lo1 != Int32(0) or has_hi1 != Int32(0))).to(Int32)
                        has_any = (has_lo0 != Int32(0) or has_hi0 != Int32(0)).to(Int32)
                        if has_any != Int32(0):
                            if ptid == Int32(0):
                                st_shared_i32(hdr + Int32(32), has_hi0)
                                st_shared_i32(hdr + Int32(36), has_blk1)
                                st_shared_i32(hdr + Int32(40), has_hi1)
                            _producer_bar_sync()
                            _mbar_arrive(base + Int32(bar_t_full) + ts * Int32(_BARRIER_BYTES))
                            nt_p = ld_shared_i32_relaxed(hdr + Int32(8))
                            gt_p = ld_shared_i32_relaxed(hdr + Int32(16))
                            gl_p = ld_shared_i32_relaxed(hdr + Int32(20))
                            ut_p = ld_shared_i32_relaxed(hdr + Int32(24))
                            ul_p = ld_shared_i32_relaxed(hdr + Int32(28))
                            rb_last = cutlass.select_(rb1_p >= Int32(0), rb1_p, rb0_p)
                            evict_b = self._m128_last_block(block_expert_ids, rb_last, route_blocks)

                            a_step, bc_step = self._ws_m128_produce_fc1_proj(
                                lay, k_size, inter_size, base, ptid, a_src, a_meta_src, routes_smem,
                                Int32(0), gt_p, gl_p, nt_p, t0_w13, t1_w13,
                                tier0_gate_experts, tier1_gate_experts,
                                evict_b, has_hi0, has_blk1, has_hi1, a_step, bc_step,
                            )
                            a_step, bc_step = self._ws_m128_produce_fc1_proj(
                                lay, k_size, inter_size, base, ptid, a_src, a_meta_src, routes_smem,
                                Int32(1), ut_p, ul_p, nt_p, t0_w13, t1_w13,
                                tier0_gate_experts, tier1_gate_experts,
                                evict_b, has_hi0, has_blk1, has_hi1, a_step, bc_step,
                            )
                            ti += Int32(1)
                            published = Int32(1)
                        else:
                            _producer_bar_sync()

            # Wait for consumer to receive sentinel & finish all prior tiles before resetting dynamic counter.
            ts_end = ti & Int32(1)
            _mbar_wait(
                base + Int32(bar_t_empty) + ts_end * Int32(_BARRIER_BYTES),
                (ti >> Int32(1)) & Int32(1),
            )
            if ptid == Int32(0):
                done_addr = ws_base_p + Int64(4)
                if _atom_add_acq_rel_gpu(done_addr, Int32(1)) == grid - Int32(1):
                    _st_relaxed_gpu_u32(ws_base_p, Int32(0))
                    _st_relaxed_gpu_u32(done_addr, Int32(0))
        else:
            # ---------------- CONSUMER (256 threads @ 232 regs) ----------------
            cute.arch.warpgroup_reg_alloc(_WS_M128_CONS_REGS)

            facc = cute.make_rmem_tensor((8, 4, 4), Float32)

            inter_i64 = Int64(inter_size)
            bc_per_proj = Int32(2 * (k_size // 128))
            c_ti = Int32(0)
            a_step = Int32(0)
            c_done = Int32(0)

            while c_done == Int32(0):
                ts = c_ti & Int32(1)
                _mbar_wait(
                    base + Int32(bar_t_full) + ts * Int32(_BARRIER_BYTES),
                    (c_ti >> Int32(1)) & Int32(1),
                )
                hdr = base + Int32(tile_off) + ts * Int32(tile_slot)
                if ld_shared_i32_relaxed(hdr + Int32(0)) >= Int32(0):
                    tid_c0 = _tid_x_barrier()
                    bc_base0 = c_ti * (bc_per_proj + bc_per_proj)
                    gt_c = ld_shared_i32_relaxed(hdr + Int32(16))
                    if gt_c == Int32(0):
                        a_step = self._ws_m128_consume_fc1_proj(
                            self.ws_bits[0], lay, k_size, facc,
                            base, hdr, tid_c0, tid_c0 >> Int32(5), tid_c0 & Int32(31), a_step, bc_base0,
                        )
                    else:
                        a_step = self._ws_m128_consume_fc1_proj(
                            self.ws_bits[1], lay, k_size, facc,
                            base, hdr, tid_c0, tid_c0 >> Int32(5), tid_c0 & Int32(31), a_step, bc_base0,
                        )

                    tid_cg = _tid_x_barrier()
                    nt_g = ld_shared_i32_relaxed(hdr + Int32(8))
                    gt_g = ld_shared_i32_relaxed(hdr + Int32(16))
                    gl_g = ld_shared_i32_relaxed(hdr + Int32(20))
                    if cutlass.const_expr(self.ws_q):
                        gscale = self._m128_q_unit(gt_g, t0_w13_global, t1_w13_global)
                    else:
                        gscale = cutlass.select_(
                            gt_g == Int32(1),
                            Float32(self.tier1.fc1.fitq_output_unit),
                            Float32(self.tier0.fc1.fitq_output_unit),
                        )
                    gate_rs = cutlass.select_(
                        gt_g == Int32(1),
                        get_ptr_as_int64(t1_w13_global, Int64(0)) + (Int64(gl_g) * inter_i64 + Int64(nt_g) * Int64(tile_n)) * Int64(2),
                        get_ptr_as_int64(t0_w13_global, Int64(0)) + (Int64(gl_g) * inter_i64 + Int64(nt_g) * Int64(tile_n)) * Int64(2),
                    )
                    self._ws_m128_store_gate_smem(
                        lay, facc, tid_cg >> Int32(5), tid_cg & Int32(31), base,
                        ld_shared_i32_relaxed(hdr + Int32(32)),
                        ld_shared_i32_relaxed(hdr + Int32(36)),
                        ld_shared_i32_relaxed(hdr + Int32(40)),
                        gscale, gate_rs,
                    )
                    _consumer_bar_sync()

                    tid_c1 = _tid_x_barrier()
                    bc_base1 = c_ti * (bc_per_proj + bc_per_proj) + bc_per_proj
                    ut_c = ld_shared_i32_relaxed(hdr + Int32(24))
                    if ut_c == Int32(0):
                        a_step = self._ws_m128_consume_fc1_proj(
                            self.ws_bits[0], lay, k_size, facc,
                            base, hdr, tid_c1, tid_c1 >> Int32(5), tid_c1 & Int32(31), a_step, bc_base1,
                        )
                    else:
                        a_step = self._ws_m128_consume_fc1_proj(
                            self.ws_bits[1], lay, k_size, facc,
                            base, hdr, tid_c1, tid_c1 >> Int32(5), tid_c1 & Int32(31), a_step, bc_base1,
                        )

                    tid_ce = _tid_x_barrier()
                    nt_e = ld_shared_i32_relaxed(hdr + Int32(8))
                    comb_e = ld_shared_i32_relaxed(hdr + Int32(12))
                    ut_e = ld_shared_i32_relaxed(hdr + Int32(24))
                    ul_e = ld_shared_i32_relaxed(hdr + Int32(28))
                    if cutlass.const_expr(bool(lay["use_fp16_gate"])):
                        gscale_e = Float32(1.0)
                        gate_rs_e = Int64(0)
                    else:
                        gt_e = ld_shared_i32_relaxed(hdr + Int32(16))
                        gl_e = ld_shared_i32_relaxed(hdr + Int32(20))
                        if cutlass.const_expr(self.ws_q):
                            gscale_e = self._m128_q_unit(gt_e, t0_w13_global, t1_w13_global)
                        else:
                            gscale_e = cutlass.select_(
                                gt_e == Int32(1),
                                Float32(self.tier1.fc1.fitq_output_unit),
                                Float32(self.tier0.fc1.fitq_output_unit),
                            )
                        gate_rs_e = cutlass.select_(
                            gt_e == Int32(1),
                            get_ptr_as_int64(t1_w13_global, Int64(0)) + (Int64(gl_e) * inter_i64 + Int64(nt_e) * Int64(tile_n)) * Int64(2),
                            get_ptr_as_int64(t0_w13_global, Int64(0)) + (Int64(gl_e) * inter_i64 + Int64(nt_e) * Int64(tile_n)) * Int64(2),
                        )
                    if cutlass.const_expr(self.ws_q):
                        uscale = self._m128_q_unit(ut_e, t0_w13_global, t1_w13_global)
                    else:
                        uscale = cutlass.select_(
                            ut_e == Int32(1),
                            Float32(self.tier1.fc1.fitq_output_unit),
                            Float32(self.tier0.fc1.fitq_output_unit),
                        )
                    t0_gplane = Int64(cute.size(t0_w13_global)) // Int64(2)
                    t1_gplane = Int64(cute.size(t1_w13_global)) // Int64(2)
                    up_rs = cutlass.select_(
                        ut_e == Int32(1),
                        get_ptr_as_int64(t1_w13_global, Int64(0)) + (t1_gplane + Int64(ul_e) * inter_i64 + Int64(nt_e) * Int64(tile_n)) * Int64(2),
                        get_ptr_as_int64(t0_w13_global, Int64(0)) + (t0_gplane + Int64(ul_e) * inter_i64 + Int64(nt_e) * Int64(tile_n)) * Int64(2),
                    )
                    self._ws_m128_act_store_smem(
                        lay, facc, tid_ce, tid_ce >> Int32(5), tid_ce & Int32(31), base, hdr, nt_e, comb_e,
                        gscale_e, gate_rs_e, uscale, up_rs,
                        c_out, intermediate_rotations, topk_weights, workspace,
                    )
                    _consumer_bar_sync()
                c_done = (ld_shared_i32_relaxed(hdr + Int32(0)) < Int32(0)).to(Int32)
                _mbar_arrive(base + Int32(bar_t_empty) + ts * Int32(_BARRIER_BYTES))
                c_ti += Int32(1)

    # ------------------------------------------------------------------
    # Cooperative 2-CTA/SM M=128 FC2 (proven winner on K3/K4/K6!)
    # ------------------------------------------------------------------

    @cute.jit
    def _m128_claim_tile_fc2(
        self,
        lay: cutlass.Constexpr,
        tid: Int32,
        cta: Int32,
        grid: Int32,
        route_blocks: Int32,
        n_tiles: Int32,
        base: Int32,
        counter_addr: Int64,
        claim_idx: Int32,
        block_expert_ids: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_fc2_experts: Int32,
        tier1_fc2_experts: Int32,
    ):
        meta_off = lay["meta_off"]
        if tid == Int32(0):
            k_cur, rb0, rb1, nt, comb, dt, dl, _u0, _u1 = self._m128_claim_one(
                False, cta, grid, route_blocks, n_tiles, counter_addr, claim_idx,
                block_expert_ids, descriptor_map,
                tier0_num_experts, tier1_num_experts,
                tier0_fc2_experts, tier1_fc2_experts,
                tier0_fc2_experts, tier1_fc2_experts,
            )
            st_shared_i32(base + Int32(meta_off + 0), rb0)
            st_shared_i32(base + Int32(meta_off + 4), rb1)
            st_shared_i32(base + Int32(meta_off + 8), nt)
            st_shared_i32(base + Int32(meta_off + 12), comb)
            st_shared_i32(base + Int32(meta_off + 16), dt)
            st_shared_i32(base + Int32(meta_off + 20), dl)
        cute.arch.sync_threads()
        rb0 = ld_shared_i32_relaxed(base + Int32(meta_off + 0))
        rb1 = ld_shared_i32_relaxed(base + Int32(meta_off + 4))
        nt = ld_shared_i32_relaxed(base + Int32(meta_off + 8))
        comb = ld_shared_i32_relaxed(base + Int32(meta_off + 12))
        dt = ld_shared_i32_relaxed(base + Int32(meta_off + 16))
        dl = ld_shared_i32_relaxed(base + Int32(meta_off + 20))
        return claim_idx, rb0, rb1, nt, comb, dt, dl

    @cute.jit
    def _m128_issue_a64_fc2(
        self,
        threads: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        a_dst: Int32,
        r_base: Int32,
        kb: Int32,
        tid: Int32,
        a_src: cute.Tensor,
        routes_smem: Int32,
    ):
        from .fitq_ws_a8 import _cp_async8_zfill, _cp_async16_zfill

        a_src_base = get_ptr_as_int64(a_src, Int64(0))
        row_stride_b = Int64((k_size + k_size // 16 + 15) & ~15)
        c = tid & Int32(7)
        r0 = tid >> Int32(3)
        r_step = threads // 8
        a_iters = 64 // r_step
        kb_off = Int64(kb) * Int64(128) + Int64(c) * Int64(16)

        for p_i in cutlass.range_constexpr(a_iters):
            r_loc = r0 + Int32(r_step * p_i)
            r_full = r_base + r_loc
            rid = ld_shared_i32_relaxed(routes_smem + r_full * Int32(4))
            ok = (rid >= Int32(0)).to(Int32)
            safe_rid = cutlass.select_(ok != Int32(0), rid, Int32(0))
            _cp_async16_zfill(
                a_dst + r_loc * Int32(128) + ((c ^ r_loc) & Int32(7)) * Int32(16),
                a_src_base + Int64(safe_rid) * row_stride_b + kb_off,
                ok * Int32(16),
            )

        if tid < Int32(64):
            rid_m = ld_shared_i32_relaxed(routes_smem + (r_base + tid) * Int32(4))
            ok_m = (rid_m >= Int32(0)).to(Int32)
            safe_rm = cutlass.select_(ok_m != Int32(0), rid_m, Int32(0))
            meta_src_addr = (
                a_src_base
                + Int64(safe_rm) * row_stride_b
                + Int64(k_size)
                + Int64(kb) * Int64(8)
            )
            _cp_async8_zfill(
                a_dst + Int32(64 * 128) + tid * Int32(8),
                meta_src_addr,
                ok_m * Int32(8),
            )

    @cute.jit
    def _m128_issue_b_k128(
        self,
        bits: cutlass.Constexpr,
        tile_n: cutlass.Constexpr,
        threads: cutlass.Constexpr,
        b_dst: Int32,
        kb: Int32,
        tid: Int32,
        b_row0: Int64,
        b_k16_stride_c: cutlass.Constexpr,
        evict_b: Int32,
    ):
        b_row_chunks = ((tile_n // 16) * 32 * bits) // 16
        b_chunks_per_slab = 8 * b_row_chunks
        b_passes = b_chunks_per_slab // threads
        b_slab_base = b_row0 + Int64(kb) * Int64(8 * b_k16_stride_c)
        for pi in cutlass.range_constexpr(b_passes):
            idx = tid + Int32(pi * threads)
            if cutlass.const_expr((b_row_chunks & (b_row_chunks - 1)) == 0):
                sh = int(math.log2(b_row_chunks))
                k16_i = idx >> Int32(sh)
                c_i = idx & Int32(b_row_chunks - 1)
            else:
                k16_i = idx // Int32(b_row_chunks)
                c_i = idx - k16_i * Int32(b_row_chunks)
            b_off_i = Int64(k16_i) * Int64(b_k16_stride_c) + Int64(c_i * 16)
            b_dst_i = b_dst + idx * Int32(16)
            if evict_b != Int32(0):
                b_policy = create_l2_evict_first_policy()
                _cp_async4_l2hint(b_dst_i, b_slab_base + b_off_i, b_policy)
            else:
                cp_async4_shared_global(b_dst_i, b_slab_base + b_off_i)

    @cute.jit
    def _m128_compute_q0_decode(
        self,
        bits: cutlass.Constexpr,
        n16: cutlass.Constexpr,
        a_meta_off: cutlass.Constexpr,
        facc: cute.Tensor,
        b_reg: cute.Tensor,
        iacc: cute.Tensor,
        a_base: Int32,
        b_base: Int32,
        zr_smem: Int32,
        tid: Int32,
        w_n: Int32,
        lane: Int32,
    ):
        from .fitq_ws_a8_syav_sm120 import _a8_rescale_x4

        tile_bytes = 32 * bits
        b_row_bytes = n16 * tile_bytes
        lrow = lane & Int32(15)
        lchunk = lane >> Int32(4)
        magic = Uint32(A8_MAGIC_BITS)
        t_off0 = (w_n * Int32(2)) * Int32(tile_bytes)
        t_off1 = t_off0 + Int32(tile_bytes)
        meta_base = a_base + Int32(a_meta_off)

        self._m128_accum_zr_q32(bits, meta_base, zr_smem, tid)

        if cutlass.const_expr(bits in (2, 3)):
            if cutlass.const_expr(self.ws_q):
                # Q codes: w0_b / w1_b / w2_b are the lane's previous-coarse / coarse / fine words; the
                # INT8 fragments are the exact 2q - 2*centre (no zero point).
                kind = self.ws_q_kinds[self.ws_bits.index(bits)]
                wp, wc, wf = fitq_q_lane_words(lane, kind)
                w0_b, w1_b = wp * Int32(4), wc * Int32(4)
                w2_b = w1_b if wf is None else wf * Int32(4)
                cross = None if wf is None else True
                qc = fitq_q_lane_consts(lane, kind, lean=True)
            else:
                kind = FITQ_T2 if cutlass.const_expr(bits == 2) else FITQ_T3
                w0, w1, w2, o0, o1, cross = fitq_syav_lane_layout(lane, kind)
                w0_b, w1_b, w2_b = w0 * Int32(4), w1 * Int32(4), w2 * Int32(4)
                k0, k1 = fitq_syav_lane_keys(lane)
            a0, b0, c0, a1, b1, c1 = self._m128_load_syav_pair(
                cross, b_base, b_base + Int32(b_row_bytes), t_off0, w0_b, w1_b, w2_b
            )
            for ks in cutlass.range_constexpr(4):
                ra0 = b_base + Int32((2 * ks) * b_row_bytes)
                ra1 = ra0 + Int32(b_row_bytes)
                c_k = Int32(2 * ks) + lchunk
                ar0_0, ar0_1, ar0_2, ar0_3 = ldmatrix_m8n8x4_b16(
                    a_base + lrow * Int32(128) + ((c_k ^ lrow) & Int32(7)) * Int32(16)
                )
                row1 = Int32(16) + lrow
                ar1_0, ar1_1, ar1_2, ar1_3 = ldmatrix_m8n8x4_b16(
                    a_base + row1 * Int32(128) + ((c_k ^ row1) & Int32(7)) * Int32(16)
                )

                if cutlass.const_expr(self.ws_q):
                    b0_0, b1_0 = fitq_q_to_s8x4x2(a0, b0, c0, qc, kind)
                    b0_1, b1_1 = fitq_q_to_s8x4x2(a1, b1, c1, qc, kind)
                else:
                    x0_0, x1_0 = fitq_syav_windows(a0, b0, c0, o0, o1, cross, kind)
                    x0_1, x1_1 = fitq_syav_windows(a1, b1, c1, o0, o1, cross, kind)
                    b0_0, b1_0, b0_1, b1_1 = fitq_syav_windows_to_s8x4x2_pair(
                        x0_0, x1_0, x0_1, x1_1, k0, k1
                    )
                b_reg[ks, 0, 0], b_reg[ks, 0, 1] = b0_0, b0_1
                b_reg[ks, 1, 0], b_reg[ks, 1, 1] = b1_0, b1_1

                a0, b0, c0, a1, b1, c1 = self._m128_load_syav_pair(
                    cross, ra0, ra1, t_off1, w0_b, w1_b, w2_b
                )

                for m_loc in cutlass.range_constexpr(2):
                    ax0 = ar0_0 if cutlass.const_expr(m_loc == 0) else ar1_0
                    ax1 = ar0_1 if cutlass.const_expr(m_loc == 0) else ar1_1
                    ax2 = ar0_2 if cutlass.const_expr(m_loc == 0) else ar1_2
                    ax3 = ar0_3 if cutlass.const_expr(m_loc == 0) else ar1_3
                    for h in cutlass.range_constexpr(2):
                        if cutlass.const_expr(ks == 0):
                            ic0, ic1, ic2, ic3 = magic, magic, magic, magic
                        else:
                            ic0, ic1, ic2, ic3 = iacc[m_loc, h, 0], iacc[m_loc, h, 1], iacc[m_loc, h, 2], iacc[m_loc, h, 3]
                        bw0 = b0_0 if cutlass.const_expr(h == 0) else b1_0
                        bw1 = b0_1 if cutlass.const_expr(h == 0) else b1_1
                        d0, d1, d2, d3 = imma_m16n8k32_s8(
                            ic0, ic1, ic2, ic3, ax0, ax1, ax2, ax3, bw0, bw1
                        )
                        iacc[m_loc, h, 0], iacc[m_loc, h, 1], iacc[m_loc, h, 2], iacc[m_loc, h, 3] = d0, d1, d2, d3

                if cutlass.const_expr(self.ws_q):
                    c0_0, c1_0 = fitq_q_to_s8x4x2(a0, b0, c0, qc, kind)
                    c0_1, c1_1 = fitq_q_to_s8x4x2(a1, b1, c1, qc, kind)
                else:
                    x0_0, x1_0 = fitq_syav_windows(a0, b0, c0, o0, o1, cross, kind)
                    x0_1, x1_1 = fitq_syav_windows(a1, b1, c1, o0, o1, cross, kind)
                    c0_0, c1_0, c0_1, c1_1 = fitq_syav_windows_to_s8x4x2_pair(
                        x0_0, x1_0, x0_1, x1_1, k0, k1
                    )
                b_reg[ks, 2, 0], b_reg[ks, 2, 1] = c0_0, c0_1
                b_reg[ks, 3, 0], b_reg[ks, 3, 1] = c1_0, c1_1

                if cutlass.const_expr(ks < 3):
                    nra0 = b_base + Int32((2 * (ks + 1)) * b_row_bytes)
                    a0, b0, c0, a1, b1, c1 = self._m128_load_syav_pair(
                        cross, nra0, nra0 + Int32(b_row_bytes), t_off0, w0_b, w1_b, w2_b
                    )

                if cutlass.const_expr(ks == 3):
                    r0_s = lane >> Int32(2)
                    r1_s = Int32(16) + r0_s
                    s0_0 = u32_as_f32(ld_shared_u32(meta_base + r0_s * Int32(8)))
                    s1_0 = u32_as_f32(ld_shared_u32(meta_base + (r0_s + Int32(8)) * Int32(8)))
                    s0_1 = u32_as_f32(ld_shared_u32(meta_base + r1_s * Int32(8)))
                    s1_1 = u32_as_f32(ld_shared_u32(meta_base + (r1_s + Int32(8)) * Int32(8)))
                    for h in cutlass.range_constexpr(2):
                        n = 2 + h
                        bw0 = c0_0 if cutlass.const_expr(h == 0) else c1_0
                        bw1 = c0_1 if cutlass.const_expr(h == 0) else c1_1
                        d0, d1, d2, d3 = imma_m16n8k32_s8(
                            iacc[0, n, 0], iacc[0, n, 1], iacc[0, n, 2], iacc[0, n, 3],
                            ar0_0, ar0_1, ar0_2, ar0_3, bw0, bw1,
                        )
                        iacc[0, n, 0], iacc[0, n, 1], iacc[0, n, 2], iacc[0, n, 3] = d0, d1, d2, d3
                    for h in cutlass.range_constexpr(2):
                        n = 2 + h
                        bw0 = c0_0 if cutlass.const_expr(h == 0) else c1_0
                        bw1 = c0_1 if cutlass.const_expr(h == 0) else c1_1
                        d0, d1, d2, d3 = imma_m16n8k32_s8(
                            iacc[1, n, 0], iacc[1, n, 1], iacc[1, n, 2], iacc[1, n, 3],
                            ar1_0, ar1_1, ar1_2, ar1_3, bw0, bw1,
                        )
                        iacc[1, n, 0], iacc[1, n, 1], iacc[1, n, 2], iacc[1, n, 3] = d0, d1, d2, d3
                        facc[0, h, 0], facc[0, h, 1], facc[0, h, 2], facc[0, h, 3] = _a8_rescale_x4(
                            facc[0, h, 0], facc[0, h, 1], facc[0, h, 2], facc[0, h, 3],
                            iacc[0, h, 0], iacc[0, h, 1], iacc[0, h, 2], iacc[0, h, 3],
                            s0_0, s1_0,
                        )
                    for h in cutlass.range_constexpr(2):
                        n = 2 + h
                        facc[0, n, 0], facc[0, n, 1], facc[0, n, 2], facc[0, n, 3] = _a8_rescale_x4(
                            facc[0, n, 0], facc[0, n, 1], facc[0, n, 2], facc[0, n, 3],
                            iacc[0, n, 0], iacc[0, n, 1], iacc[0, n, 2], iacc[0, n, 3],
                            s0_0, s1_0,
                        )
                    for n in cutlass.range_constexpr(4):
                        facc[1, n, 0], facc[1, n, 1], facc[1, n, 2], facc[1, n, 3] = _a8_rescale_x4(
                            facc[1, n, 0], facc[1, n, 1], facc[1, n, 2], facc[1, n, 3],
                            iacc[1, n, 0], iacc[1, n, 1], iacc[1, n, 2], iacc[1, n, 3],
                            s0_1, s1_1,
                        )
                else:
                    for m_loc in cutlass.range_constexpr(2):
                        ax0 = ar0_0 if cutlass.const_expr(m_loc == 0) else ar1_0
                        ax1 = ar0_1 if cutlass.const_expr(m_loc == 0) else ar1_1
                        ax2 = ar0_2 if cutlass.const_expr(m_loc == 0) else ar1_2
                        ax3 = ar0_3 if cutlass.const_expr(m_loc == 0) else ar1_3
                        for h in cutlass.range_constexpr(2):
                            n = 2 + h
                            if cutlass.const_expr(ks == 0):
                                ic0, ic1, ic2, ic3 = magic, magic, magic, magic
                            else:
                                ic0, ic1, ic2, ic3 = iacc[m_loc, n, 0], iacc[m_loc, n, 1], iacc[m_loc, n, 2], iacc[m_loc, n, 3]
                            bw0 = c0_0 if cutlass.const_expr(h == 0) else c1_0
                            bw1 = c0_1 if cutlass.const_expr(h == 0) else c1_1
                            d0, d1, d2, d3 = imma_m16n8k32_s8(
                                ic0, ic1, ic2, ic3, ax0, ax1, ax2, ax3, bw0, bw1
                            )
                            iacc[m_loc, n, 0], iacc[m_loc, n, 1], iacc[m_loc, n, 2], iacc[m_loc, n, 3] = d0, d1, d2, d3
        else:
            kind = self.fitq_code_of(bits)
            ci, pi, fi = fitq_lane_words(lane, kind)
            ci_b, pi_b, fi_b = ci * Int32(4), pi * Int32(4), fi * Int32(4)
            _, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh = fitq_lane_decode_consts(lane)
            p0, c0, f0, p1, c1, f1 = self._ws_load_fitq_pair(
                bits, b_base, b_base + Int32(b_row_bytes), t_off0, ci_b, pi_b, fi_b
            )
            for ks in cutlass.range_constexpr(4):
                ra0 = b_base + Int32((2 * ks) * b_row_bytes)
                ra1 = ra0 + Int32(b_row_bytes)
                c_k = Int32(2 * ks) + lchunk
                ar0_0, ar0_1, ar0_2, ar0_3 = ldmatrix_m8n8x4_b16(
                    a_base + lrow * Int32(128) + ((c_k ^ lrow) & Int32(7)) * Int32(16)
                )
                row1 = Int32(16) + lrow
                ar1_0, ar1_1, ar1_2, ar1_3 = ldmatrix_m8n8x4_b16(
                    a_base + row1 * Int32(128) + ((c_k ^ row1) & Int32(7)) * Int32(16)
                )

                b0_0, b1_0 = fitq_split_to_s8x4x2_hoisted(
                    c0, p0, f0, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh, kind
                )
                b0_1, b1_1 = fitq_split_to_s8x4x2_hoisted(
                    c1, p1, f1, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh, kind
                )
                b_reg[ks, 0, 0], b_reg[ks, 0, 1] = b0_0, b0_1
                b_reg[ks, 1, 0], b_reg[ks, 1, 1] = b1_0, b1_1

                p0, c0, f0, p1, c1, f1 = self._ws_load_fitq_pair(
                    bits, ra0, ra1, t_off1, ci_b, pi_b, fi_b
                )

                for m_loc in cutlass.range_constexpr(2):
                    ax0 = ar0_0 if cutlass.const_expr(m_loc == 0) else ar1_0
                    ax1 = ar0_1 if cutlass.const_expr(m_loc == 0) else ar1_1
                    ax2 = ar0_2 if cutlass.const_expr(m_loc == 0) else ar1_2
                    ax3 = ar0_3 if cutlass.const_expr(m_loc == 0) else ar1_3
                    for h in cutlass.range_constexpr(2):
                        if cutlass.const_expr(ks == 0):
                            ic0, ic1, ic2, ic3 = magic, magic, magic, magic
                        else:
                            ic0, ic1, ic2, ic3 = iacc[m_loc, h, 0], iacc[m_loc, h, 1], iacc[m_loc, h, 2], iacc[m_loc, h, 3]
                        bw0 = b0_0 if cutlass.const_expr(h == 0) else b1_0
                        bw1 = b0_1 if cutlass.const_expr(h == 0) else b1_1
                        d0, d1, d2, d3 = imma_m16n8k32_s8(
                            ic0, ic1, ic2, ic3, ax0, ax1, ax2, ax3, bw0, bw1
                        )
                        iacc[m_loc, h, 0], iacc[m_loc, h, 1], iacc[m_loc, h, 2], iacc[m_loc, h, 3] = d0, d1, d2, d3

                c0_0, c1_0 = fitq_split_to_s8x4x2_hoisted(
                    c0, p0, f0, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh, kind
                )
                c0_1, c1_1 = fitq_split_to_s8x4x2_hoisted(
                    c1, p1, f1, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh, kind
                )
                b_reg[ks, 2, 0], b_reg[ks, 2, 1] = c0_0, c0_1
                b_reg[ks, 3, 0], b_reg[ks, 3, 1] = c1_0, c1_1

                if cutlass.const_expr(ks < 3):
                    nra0 = b_base + Int32((2 * (ks + 1)) * b_row_bytes)
                    p0, c0, f0, p1, c1, f1 = self._ws_load_fitq_pair(
                        bits, nra0, nra0 + Int32(b_row_bytes), t_off0, ci_b, pi_b, fi_b
                    )

                if cutlass.const_expr(ks == 3):
                    r0_s = lane >> Int32(2)
                    r1_s = Int32(16) + r0_s
                    s0_0 = ld_shared_f32(meta_base + r0_s * Int32(8))
                    s1_0 = ld_shared_f32(meta_base + (r0_s + Int32(8)) * Int32(8))
                    s0_1 = ld_shared_f32(meta_base + r1_s * Int32(8))
                    s1_1 = ld_shared_f32(meta_base + (r1_s + Int32(8)) * Int32(8))
                    for h in cutlass.range_constexpr(2):
                        n = 2 + h
                        bw0 = c0_0 if cutlass.const_expr(h == 0) else c1_0
                        bw1 = c0_1 if cutlass.const_expr(h == 0) else c1_1
                        d0, d1, d2, d3 = imma_m16n8k32_s8(
                            iacc[0, n, 0], iacc[0, n, 1], iacc[0, n, 2], iacc[0, n, 3],
                            ar0_0, ar0_1, ar0_2, ar0_3, bw0, bw1,
                        )
                        iacc[0, n, 0], iacc[0, n, 1], iacc[0, n, 2], iacc[0, n, 3] = d0, d1, d2, d3
                    for h in cutlass.range_constexpr(2):
                        n = 2 + h
                        bw0 = c0_0 if cutlass.const_expr(h == 0) else c1_0
                        bw1 = c0_1 if cutlass.const_expr(h == 0) else c1_1
                        d0, d1, d2, d3 = imma_m16n8k32_s8(
                            iacc[1, n, 0], iacc[1, n, 1], iacc[1, n, 2], iacc[1, n, 3],
                            ar1_0, ar1_1, ar1_2, ar1_3, bw0, bw1,
                        )
                        iacc[1, n, 0], iacc[1, n, 1], iacc[1, n, 2], iacc[1, n, 3] = d0, d1, d2, d3
                        facc[0, h, 0], facc[0, h, 1], facc[0, h, 2], facc[0, h, 3] = _a8_rescale_x4(
                            facc[0, h, 0], facc[0, h, 1], facc[0, h, 2], facc[0, h, 3],
                            iacc[0, h, 0], iacc[0, h, 1], iacc[0, h, 2], iacc[0, h, 3],
                            s0_0, s1_0,
                        )
                    for h in cutlass.range_constexpr(2):
                        n = 2 + h
                        facc[0, n, 0], facc[0, n, 1], facc[0, n, 2], facc[0, n, 3] = _a8_rescale_x4(
                            facc[0, n, 0], facc[0, n, 1], facc[0, n, 2], facc[0, n, 3],
                            iacc[0, n, 0], iacc[0, n, 1], iacc[0, n, 2], iacc[0, n, 3],
                            s0_0, s1_0,
                        )
                    for n in cutlass.range_constexpr(4):
                        facc[1, n, 0], facc[1, n, 1], facc[1, n, 2], facc[1, n, 3] = _a8_rescale_x4(
                            facc[1, n, 0], facc[1, n, 1], facc[1, n, 2], facc[1, n, 3],
                            iacc[1, n, 0], iacc[1, n, 1], iacc[1, n, 2], iacc[1, n, 3],
                            s0_1, s1_1,
                        )
                else:
                    for m_loc in cutlass.range_constexpr(2):
                        ax0 = ar0_0 if cutlass.const_expr(m_loc == 0) else ar1_0
                        ax1 = ar0_1 if cutlass.const_expr(m_loc == 0) else ar1_1
                        ax2 = ar0_2 if cutlass.const_expr(m_loc == 0) else ar1_2
                        ax3 = ar0_3 if cutlass.const_expr(m_loc == 0) else ar1_3
                        for h in cutlass.range_constexpr(2):
                            n = 2 + h
                            if cutlass.const_expr(ks == 0):
                                ic0, ic1, ic2, ic3 = magic, magic, magic, magic
                            else:
                                ic0, ic1, ic2, ic3 = iacc[m_loc, n, 0], iacc[m_loc, n, 1], iacc[m_loc, n, 2], iacc[m_loc, n, 3]
                            bw0 = c0_0 if cutlass.const_expr(h == 0) else c1_0
                            bw1 = c0_1 if cutlass.const_expr(h == 0) else c1_1
                            d0, d1, d2, d3 = imma_m16n8k32_s8(
                                ic0, ic1, ic2, ic3, ax0, ax1, ax2, ax3, bw0, bw1
                            )
                            iacc[m_loc, n, 0], iacc[m_loc, n, 1], iacc[m_loc, n, 2], iacc[m_loc, n, 3] = d0, d1, d2, d3

    @cute.jit
    def _m128_compute_q_cached(
        self,
        bits: cutlass.Constexpr,
        mb0_c: cutlass.Constexpr,
        a_row_off_c: cutlass.Constexpr,
        a_meta_off_c: cutlass.Constexpr,
        zr_row0_c: cutlass.Constexpr,
        facc: cute.Tensor,
        b_reg: cute.Tensor,
        iacc: cute.Tensor,
        a_base: Int32,
        zr_smem: Int32,
        tid: Int32,
        lane: Int32,
    ):
        from .fitq_ws_a8_syav_sm120 import _a8_rescale_x4

        lrow = lane & Int32(15)
        lchunk = lane >> Int32(4)
        magic = Uint32(A8_MAGIC_BITS)
        meta_q = a_base + Int32(a_meta_off_c + a_row_off_c * 8)

        row0 = Int32(a_row_off_c) + lrow
        row1 = Int32(a_row_off_c + 16) + lrow
        ar0, ar1, ar2, ar3 = ldmatrix_m8n8x4_b16(
            a_base + row0 * Int32(128) + ((lchunk ^ row0) & Int32(7)) * Int32(16)
        )
        br0, br1, br2, br3 = ldmatrix_m8n8x4_b16(
            a_base + row1 * Int32(128) + ((lchunk ^ row1) & Int32(7)) * Int32(16)
        )
        self._m128_accum_zr_q32(bits, meta_q, zr_smem + Int32(zr_row0_c * 4), tid)

        r0_s = lane >> Int32(2)
        r1_s = Int32(16) + r0_s
        s0_0 = Float32(0.0)
        s1_0 = Float32(0.0)
        s0_1 = Float32(0.0)
        s1_1 = Float32(0.0)

        for ks in cutlass.range_constexpr(4):
            if cutlass.const_expr(ks == 3):
                s0_0 = u32_as_f32(ld_shared_u32(meta_q + r0_s * Int32(8)))
                s1_0 = u32_as_f32(ld_shared_u32(meta_q + (r0_s + Int32(8)) * Int32(8)))
                s0_1 = u32_as_f32(ld_shared_u32(meta_q + r1_s * Int32(8)))
                s1_1 = u32_as_f32(ld_shared_u32(meta_q + (r1_s + Int32(8)) * Int32(8)))

            for n in cutlass.range_constexpr(4):
                if cutlass.const_expr(ks == 0):
                    ic0, ic1, ic2, ic3 = magic, magic, magic, magic
                else:
                    ic0, ic1, ic2, ic3 = iacc[0, n, 0], iacc[0, n, 1], iacc[0, n, 2], iacc[0, n, 3]
                d0, d1, d2, d3 = imma_m16n8k32_s8(
                    ic0, ic1, ic2, ic3, ar0, ar1, ar2, ar3, b_reg[ks, n, 0], b_reg[ks, n, 1]
                )
                iacc[0, n, 0], iacc[0, n, 1], iacc[0, n, 2], iacc[0, n, 3] = d0, d1, d2, d3

            if cutlass.const_expr(ks < 3):
                c_kn = Int32(2 * (ks + 1)) + lchunk
                ar0, ar1, ar2, ar3 = ldmatrix_m8n8x4_b16(
                    a_base + row0 * Int32(128) + ((c_kn ^ row0) & Int32(7)) * Int32(16)
                )

            for n in cutlass.range_constexpr(4):
                if cutlass.const_expr(ks == 0):
                    ic0, ic1, ic2, ic3 = magic, magic, magic, magic
                else:
                    ic0, ic1, ic2, ic3 = iacc[1, n, 0], iacc[1, n, 1], iacc[1, n, 2], iacc[1, n, 3]
                d0, d1, d2, d3 = imma_m16n8k32_s8(
                    ic0, ic1, ic2, ic3, br0, br1, br2, br3, b_reg[ks, n, 0], b_reg[ks, n, 1]
                )
                iacc[1, n, 0], iacc[1, n, 1], iacc[1, n, 2], iacc[1, n, 3] = d0, d1, d2, d3
                if cutlass.const_expr(ks == 3):
                    (
                        facc[mb0_c, n, 0], facc[mb0_c, n, 1], facc[mb0_c, n, 2], facc[mb0_c, n, 3]
                    ) = _a8_rescale_x4(
                        facc[mb0_c, n, 0], facc[mb0_c, n, 1], facc[mb0_c, n, 2], facc[mb0_c, n, 3],
                        iacc[0, n, 0], iacc[0, n, 1], iacc[0, n, 2], iacc[0, n, 3],
                        s0_0, s1_0,
                    )

            if cutlass.const_expr(ks < 3):
                c_kn = Int32(2 * (ks + 1)) + lchunk
                br0, br1, br2, br3 = ldmatrix_m8n8x4_b16(
                    a_base + row1 * Int32(128) + ((c_kn ^ row1) & Int32(7)) * Int32(16)
                )

        for n in cutlass.range_constexpr(4):
            (
                facc[mb0_c + 1, n, 0],
                facc[mb0_c + 1, n, 1],
                facc[mb0_c + 1, n, 2],
                facc[mb0_c + 1, n, 3],
            ) = _a8_rescale_x4(
                facc[mb0_c + 1, n, 0],
                facc[mb0_c + 1, n, 1],
                facc[mb0_c + 1, n, 2],
                facc[mb0_c + 1, n, 3],
                iacc[1, n, 0],
                iacc[1, n, 1],
                iacc[1, n, 2],
                iacc[1, n, 3],
                s0_1,
                s1_1,
            )

    @cute.jit
    def _m128_fc2_fold_meta(
        self,
        wt_smem_p: Int32,
        emax_smem_p: Int32,
        tid: Int32,
        wt_bits: Uint32,
        em_bits: Uint32,
        accum_shift: Int32,
    ):
        from .fitq_ws_a8 import _f32_as_u32, _fabs_f32, _tok_exp_to_int_scales

        wt_f = u32_as_f32(wt_bits)
        s0_p, _s1_p, q0_p, q1_p = _tok_exp_to_int_scales(em_bits, accum_shift)
        if (
            cutlass.const_expr(self.ws_accum_bits == 32)
            and em_bits != Uint32(0)
            and wt_f != Float32(0.0)
            and q1_p == Int32(0)
            and (q0_p <= Int32(0) or _fabs_f32(wt_f) <= Float32(1.0))
        ):
            st_shared_i32(wt_smem_p + tid * Int32(4), Int32(_f32_as_u32(wt_f * s0_p)))
            st_shared_i32(emax_smem_p + tid * Int32(4), Int32(-2147483648))
        else:
            st_shared_i32(wt_smem_p + tid * Int32(4), Int32(wt_bits))
            st_shared_i32(emax_smem_p + tid * Int32(4), Int32(em_bits))

    @cute.jit
    def _m128_fc2_emit_row(
        self,
        h0: Float32, h1: Float32, h2: Float32, h3: Float32,
        sv0: Float32, sv1: Float32, sv2: Float32, sv3: Float32,
        wt: Float32,
        e_max: Uint32,
        tok: Int32,
        accum_slot_base: Int64,
        tok_stride_b: Int64,
        sub_step: Int64,
        accum_shift: Int32,
    ):
        from .fitq_ws_a8 import (
            _f32_to_s32_rni,
            _f32_to_s64_rni,
            _fabs_f32,
            _red_add_s32,
            _red_add_s64,
            _tok_exp_to_int_scales,
        )

        if cutlass.const_expr(self.ws_accum_bits == 32):
            if (e_max & Uint32(0x80000000)) != Uint32(0):
                a_ptr = accum_slot_base + Int64(tok) * tok_stride_b
                _red_add_s32(a_ptr, _f32_to_s32_rni((h0 * wt) * sv0))
                _red_add_s32(a_ptr + sub_step, _f32_to_s32_rni((h1 * wt) * sv1))
                _red_add_s32(a_ptr + Int64(2) * sub_step, _f32_to_s32_rni((h2 * wt) * sv2))
                _red_add_s32(a_ptr + Int64(3) * sub_step, _f32_to_s32_rni((h3 * wt) * sv3))
            else:
                s0, s1, q0_s, q1_s = _tok_exp_to_int_scales(e_max, accum_shift)
                if e_max != Uint32(0) and wt != Float32(0.0):
                    y0 = Float32(0.0)
                    y1 = Float32(0.0)
                    y2 = Float32(0.0)
                    y3 = Float32(0.0)
                    if q1_s == Int32(0) and (q0_s <= Int32(0) or _fabs_f32(wt) <= Float32(1.0)):
                        eff_sc = wt * s0
                        y0 = (h0 * eff_sc) * sv0
                        y1 = (h1 * eff_sc) * sv1
                        y2 = (h2 * eff_sc) * sv2
                        y3 = (h3 * eff_sc) * sv3
                    elif q1_s == Int32(0):
                        y0 = ((h0 * s0) * sv0) * wt
                        y1 = ((h1 * s0) * sv1) * wt
                        y2 = ((h2 * s0) * sv2) * wt
                        y3 = ((h3 * s0) * sv3) * wt
                    else:
                        eff_wt = wt * s1
                        y0 = ((h0 * s0) * eff_wt) * sv0
                        y1 = ((h1 * s0) * eff_wt) * sv1
                        y2 = ((h2 * s0) * eff_wt) * sv2
                        y3 = ((h3 * s0) * eff_wt) * sv3
                    a_ptr = accum_slot_base + Int64(tok) * tok_stride_b
                    _red_add_s32(a_ptr, _f32_to_s32_rni(y0))
                    _red_add_s32(a_ptr + sub_step, _f32_to_s32_rni(y1))
                    _red_add_s32(a_ptr + Int64(2) * sub_step, _f32_to_s32_rni(y2))
                    _red_add_s32(a_ptr + Int64(3) * sub_step, _f32_to_s32_rni(y3))
        else:
            s0, s1, q0_s, q1_s = _tok_exp_to_int_scales(e_max, accum_shift)
            if e_max != Uint32(0) and wt != Float32(0.0):
                y0 = Float32(0.0)
                y1 = Float32(0.0)
                y2 = Float32(0.0)
                y3 = Float32(0.0)
                if q1_s == Int32(0) and (q0_s <= Int32(0) or _fabs_f32(wt) <= Float32(1.0)):
                    eff_sc = wt * s0
                    y0 = (h0 * eff_sc) * sv0
                    y1 = (h1 * eff_sc) * sv1
                    y2 = (h2 * eff_sc) * sv2
                    y3 = (h3 * eff_sc) * sv3
                elif q1_s == Int32(0):
                    y0 = ((h0 * s0) * sv0) * wt
                    y1 = ((h1 * s0) * sv1) * wt
                    y2 = ((h2 * s0) * sv2) * wt
                    y3 = ((h3 * s0) * sv3) * wt
                else:
                    eff_wt = wt * s1
                    y0 = ((h0 * s0) * eff_wt) * sv0
                    y1 = ((h1 * s0) * eff_wt) * sv1
                    y2 = ((h2 * s0) * eff_wt) * sv2
                    y3 = ((h3 * s0) * eff_wt) * sv3
                y0 = cutlass.select_(sv0 != Float32(0.0), y0, Float32(0.0))
                y1 = cutlass.select_(sv1 != Float32(0.0), y1, Float32(0.0))
                y2 = cutlass.select_(sv2 != Float32(0.0), y2, Float32(0.0))
                y3 = cutlass.select_(sv3 != Float32(0.0), y3, Float32(0.0))
                a_ptr = accum_slot_base + Int64(tok) * tok_stride_b
                _red_add_s64(a_ptr, _f32_to_s64_rni(y0))
                _red_add_s64(a_ptr + sub_step, _f32_to_s64_rni(y1))
                _red_add_s64(a_ptr + Int64(2) * sub_step, _f32_to_s64_rni(y2))
                _red_add_s64(a_ptr + Int64(3) * sub_step, _f32_to_s64_rni(y3))

    @cute.jit
    def _m128_kloop_fc2_a8(
        self,
        bits: cutlass.Constexpr,
        lay: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        n_total: cutlass.Constexpr,
        facc: cute.Tensor,
        b_reg: cute.Tensor,
        iacc: cute.Tensor,
        base: Int32,
        tid: Int32,
        w_n: Int32,
        lane: Int32,
        a_src: cute.Tensor,
        b_row0: Int64,
        has_blk1: Int32,
        accum_shift: Int32,
    ):
        tile_n = lay["tile_n"]
        n16 = lay["n16"]
        threads = lay["threads"]
        a64_slot = lay["a64_slot"]
        b_slot = lay["b_slot"]
        meta_off = lay["meta_off"]
        a0 = base + Int32(lay["a_off"])
        a1 = a0 + Int32(a64_slot)
        b0_base = base + Int32(lay["b_off"])
        routes_smem = base + Int32(lay["routes_off"])
        wt_smem = base + Int32(lay["wt_off"])
        emax_smem = base + Int32(lay["emax_off"])
        zr_smem = base + Int32(lay["zr_off"])
        b_k16_stride_c = (n_total // 16) * (8 * bits) * 4
        n_kblocks = k_size // 128

        for mb in cutlass.range_constexpr(8):
            for n in cutlass.range_constexpr(4):
                for e in cutlass.range_constexpr(4):
                    facc[mb, n, e] = Float32(0.0)
        if cutlass.const_expr(bits in (2, 3, 6)):
            if tid < Int32(128):
                st_shared_i32(zr_smem + tid * Int32(4), Int32(0))

        ev_p = ld_shared_i32_relaxed(base + Int32(meta_off + 44))
        if has_blk1 != Int32(0):
            self._m128_issue_a64_fc2(threads, k_size, a0, Int32(0), Int32(0), tid, a_src, routes_smem)
            self._m128_issue_b_k128(bits, tile_n, threads, b0_base, Int32(0), tid, b_row0, b_k16_stride_c, ev_p)
            cute.arch.cp_async_commit_group()
            self._m128_issue_a64_fc2(threads, k_size, a1, Int32(64), Int32(0), tid, a_src, routes_smem)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(1)
            if cutlass.const_expr(self.ws_gather_routes):
                if tid < Int32(128):
                    self._m128_fc2_fold_meta(
                        wt_smem, emax_smem, tid,
                        ld_shared_u32(wt_smem + tid * Int32(4)),
                        ld_shared_u32(emax_smem + tid * Int32(4)),
                        accum_shift,
                    )
            cute.arch.sync_threads()

            for kb in cutlass.range(n_kblocks, unroll=1):
                has_nxt = (kb + Int32(1) < Int32(n_kblocks)).to(Int32)
                b_cur = b0_base + (kb & Int32(1)) * Int32(b_slot)
                b_nxt = b0_base + ((kb + Int32(1)) & Int32(1)) * Int32(b_slot)
                if has_nxt != Int32(0):
                    ev_k = ld_shared_i32_relaxed(base + Int32(meta_off + 44))
                    self._m128_issue_b_k128(
                        bits, tile_n, threads, b_nxt, kb + Int32(1), tid, b_row0, b_k16_stride_c, ev_k
                    )
                    cute.arch.cp_async_commit_group()

                self._m128_compute_q0_decode(
                    bits, n16, 64 * 128, facc, b_reg, iacc, a0, b_cur, zr_smem, tid, w_n, lane
                )
                if ld_shared_i32_relaxed(base + Int32(meta_off + 32)) != Int32(0):
                    self._m128_compute_q_cached(
                        bits, 2, 32, 64 * 128, 32, facc, b_reg, iacc, a0, zr_smem, tid, lane
                    )
                if has_nxt != Int32(0):
                    cute.arch.cp_async_wait_group(1)
                else:
                    cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()

                if has_nxt != Int32(0):
                    self._m128_issue_a64_fc2(threads, k_size, a0, Int32(0), kb + Int32(1), tid, a_src, routes_smem)
                    cute.arch.cp_async_commit_group()

                self._m128_compute_q_cached(
                    bits, 4, 0, 64 * 128, 64, facc, b_reg, iacc, a1, zr_smem, tid, lane
                )
                if ld_shared_i32_relaxed(base + Int32(meta_off + 40)) != Int32(0):
                    self._m128_compute_q_cached(
                        bits, 6, 32, 64 * 128, 96, facc, b_reg, iacc, a1, zr_smem, tid, lane
                    )
                if has_nxt != Int32(0):
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()
                    self._m128_issue_a64_fc2(threads, k_size, a1, Int32(64), kb + Int32(1), tid, a_src, routes_smem)
                    cute.arch.cp_async_commit_group()
        else:
            self._m128_issue_a64_fc2(threads, k_size, a0, Int32(0), Int32(0), tid, a_src, routes_smem)
            self._m128_issue_b_k128(bits, tile_n, threads, b0_base, Int32(0), tid, b_row0, b_k16_stride_c, ev_p)
            cute.arch.cp_async_commit_group()
            if cutlass.const_expr(n_kblocks > 1):
                self._m128_issue_a64_fc2(threads, k_size, a1, Int32(0), Int32(1), tid, a_src, routes_smem)
                self._m128_issue_b_k128(
                    bits, tile_n, threads, b0_base + Int32(b_slot), Int32(1), tid, b_row0, b_k16_stride_c, ev_p
                )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(1)
            else:
                cute.arch.cp_async_wait_group(0)
            if cutlass.const_expr(self.ws_gather_routes):
                if tid < Int32(128):
                    self._m128_fc2_fold_meta(
                        wt_smem, emax_smem, tid,
                        ld_shared_u32(wt_smem + tid * Int32(4)),
                        ld_shared_u32(emax_smem + tid * Int32(4)),
                        accum_shift,
                    )
            cute.arch.sync_threads()

            for kb in cutlass.range(n_kblocks, unroll=1):
                st = kb & Int32(1)
                a_cur = a0 + st * Int32(a64_slot)
                b_cur = b0_base + st * Int32(b_slot)
                self._m128_compute_q0_decode(
                    bits, n16, 64 * 128, facc, b_reg, iacc, a_cur, b_cur, zr_smem, tid, w_n, lane
                )
                if ld_shared_i32_relaxed(base + Int32(meta_off + 32)) != Int32(0):
                    self._m128_compute_q_cached(
                        bits, 2, 32, 64 * 128, 32, facc, b_reg, iacc, a_cur, zr_smem, tid, lane
                    )
                if kb + Int32(1) < Int32(n_kblocks):
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()
                    if kb + Int32(2) < Int32(n_kblocks):
                        ev_k = ld_shared_i32_relaxed(base + Int32(meta_off + 44))
                        self._m128_issue_a64_fc2(threads, k_size, a_cur, Int32(0), kb + Int32(2), tid, a_src, routes_smem)
                        self._m128_issue_b_k128(
                            bits, tile_n, threads, b_cur, kb + Int32(2), tid, b_row0, b_k16_stride_c, ev_k
                        )
                        cute.arch.cp_async_commit_group()

        if cutlass.const_expr(bits in (2, 3, 6)):
            cute.arch.sync_threads()
        self._m128_fold_zr_facc(
            bits, facc, zr_smem, lane,
            ld_shared_i32_relaxed(base + Int32(meta_off + 32)),
            has_blk1,
            ld_shared_i32_relaxed(base + Int32(meta_off + 40)),
        )

    @cute.kernel
    def m128_fc2_a8_kernel(
        self,
        a_src: cute.Tensor,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        t0_global: cute.Tensor,
        t1_global: cute.Tensor,
        down_svh: cute.Tensor,
        topk_weights: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_fc2_experts: Int32,
        tier1_fc2_experts: Int32,
        active_m: Int32,
        workspace: cute.Tensor,
        accum_shift: Int32,
    ):
        from .fitq_ws_a8 import (
            _RS_H128,
            _f32_as_u32,
            _had128_quad_unscaled_branchless,
            _warp_all_i32,
        )
        from .fitq_ws_a8_syav_sm120 import _had128_quad_pair_unscaled_branchless

        lay = self._m128_fc2_layout
        tile_n = lay["tile_n"]
        n16 = lay["n16"]
        ep_row_bytes = lay["ep_row_bytes"]
        ep_rows = lay["ep_rows"]
        meta_off = lay["meta_off"]
        k_size = self.intermediate_size
        n_total = self.hidden_size

        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        cta = Int32(bidx)
        grid = Int32(gdim)
        lane = tid & Int32(31)
        w_n = tid >> Int32(5)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, lay["shared_words"]], 128
            ]

        storage = smem.allocate(Storage)
        base = shared_ptr_to_u32(storage.words.data_ptr())

        route_blocks = packed_route_count[Int32(0)].to(Int32) // Int32(64)
        n_tiles = Int32(n_total // tile_n)
        live = active_m * Int32(self.top_k)

        facc = cute.make_rmem_tensor((8, 4, 4), Float32)
        b_reg = cute.make_rmem_tensor((4, 4, 2), Uint32)
        iacc = cute.make_rmem_tensor((2, 4, 4), Uint32)

        n16_total_i64 = Int64(n_total // 16)
        k16_total_i64 = Int64(k_size // 16)
        h_i64 = Int64(n_total)
        routes_smem = base + Int32(lay["routes_off"])
        wt_smem = base + Int32(lay["wt_off"])
        emax_smem = base + Int32(lay["emax_off"])

        claim_idx = Int32(0)
        rb0 = Int32(0)
        while rb0 >= Int32(0):
            ws_base_c = get_ptr_as_int64(workspace, Int64(0))
            claim_idx, rb0, rb1, nt, comb, dt, dl = self._m128_claim_tile_fc2(
                lay, tid, cta, grid, route_blocks, n_tiles, base, ws_base_c, claim_idx,
                block_expert_ids, descriptor_map,
                tier0_num_experts, tier1_num_experts,
                tier0_fc2_experts, tier1_fc2_experts,
            )
            if rb0 >= Int32(0):
                if tid < Int32(128):
                    r_val = Int32(-1)
                    if tid < Int32(64):
                        r_val = packed_route_indices[Int64(rb0) * Int64(64) + Int64(tid)].to(Int32)
                    elif rb1 >= Int32(0):
                        r_val = packed_route_indices[Int64(rb1) * Int64(64) + Int64(tid - Int32(64))].to(Int32)
                    if r_val >= live:
                        r_val = Int32(-1)
                    st_shared_i32(routes_smem + tid * Int32(4), r_val)
                    if r_val >= Int32(0):
                        tok_p = (
                            r_val >> Int32(int(math.log2(self.top_k)))
                            if cutlass.const_expr((self.top_k & (self.top_k - 1)) == 0)
                            else r_val // Int32(self.top_k)
                        )
                        if cutlass.const_expr(self.ws_gather_routes):
                            _cp_async_u32_pred(
                                wt_smem + tid * Int32(4),
                                get_ptr_as_int64(topk_weights, Int64(r_val)),
                                Int32(1),
                            )
                            _cp_async_u32_pred(
                                emax_smem + tid * Int32(4),
                                ws_base_c + Int64(self.ws_tok_exp_off) + Int64(tok_p) * Int64(4),
                                Int32(1),
                            )
                        else:
                            wt_bits = ld_global_nc_u32(
                                get_ptr_as_int64(topk_weights, Int64(0)) + Int64(r_val) * Int64(4)
                            )
                            em_bits = ld_global_nc_u32(
                                ws_base_c + Int64(self.ws_tok_exp_off) + Int64(tok_p) * Int64(4)
                            )
                            self._m128_fc2_fold_meta(wt_smem, emax_smem, tid, wt_bits, em_bits, accum_shift)
                    else:
                        st_shared_i32(wt_smem + tid * Int32(4), Int32(0))
                        st_shared_i32(emax_smem + tid * Int32(4), Int32(0))
                cute.arch.sync_threads()

                r_c0 = ld_shared_i32_relaxed(routes_smem + lane * Int32(4))
                r_c1 = ld_shared_i32_relaxed(routes_smem + (lane + Int32(32)) * Int32(4))
                r_c2 = ld_shared_i32_relaxed(routes_smem + (lane + Int32(64)) * Int32(4))
                r_c3 = ld_shared_i32_relaxed(routes_smem + (lane + Int32(96)) * Int32(4))
                has_lo0 = (_warp_all_i32((r_c0 < Int32(0)).to(Int32)) == Int32(0)).to(Int32)
                has_hi0 = (_warp_all_i32((r_c1 < Int32(0)).to(Int32)) == Int32(0)).to(Int32)
                has_lo1 = (_warp_all_i32((r_c2 < Int32(0)).to(Int32)) == Int32(0)).to(Int32)
                has_hi1 = (_warp_all_i32((r_c3 < Int32(0)).to(Int32)) == Int32(0)).to(Int32)
                has_blk1 = (rb1 >= Int32(0) and (has_lo1 != Int32(0) or has_hi1 != Int32(0))).to(Int32)
                has_any = (has_lo0 != Int32(0) or has_hi0 != Int32(0)).to(Int32)

                if has_any != Int32(0):
                    rb_last = cutlass.select_(rb1 >= Int32(0), rb1, rb0)
                    evict_b = self._m128_last_block(block_expert_ids, rb_last, route_blocks)
                    if tid == Int32(0):
                        st_shared_i32(base + Int32(meta_off + 32), has_hi0)
                        st_shared_i32(base + Int32(meta_off + 36), has_blk1)
                        st_shared_i32(base + Int32(meta_off + 40), has_hi1)
                        st_shared_i32(base + Int32(meta_off + 44), evict_b)
                    cute.arch.sync_threads()

                    if dt == Int32(0):
                        bits_d0 = self.ws_bits[0]
                        tu_d0 = Int64(8 * bits_d0)
                        b_row0_d0 = get_ptr_as_int64(t0_w, Int64(0)) + (
                            Int64(dl) * k16_total_i64 * n16_total_i64 * tu_d0
                            + Int64(nt) * Int64(n16) * tu_d0
                        ) * Int64(4)
                        self._m128_kloop_fc2_a8(
                            bits_d0, lay, k_size, n_total, facc, b_reg, iacc, base,
                            tid, w_n, lane, a_src, b_row0_d0, has_blk1, accum_shift,
                        )
                    else:
                        bits_d1 = self.ws_bits[1]
                        tu_d1 = Int64(8 * bits_d1)
                        b_row0_d1 = get_ptr_as_int64(t1_w, Int64(0)) + (
                            Int64(dl) * k16_total_i64 * n16_total_i64 * tu_d1
                            + Int64(nt) * Int64(n16) * tu_d1
                        ) * Int64(4)
                        self._m128_kloop_fc2_a8(
                            bits_d1, lay, k_size, n_total, facc, b_reg, iacc, base,
                            tid, w_n, lane, a_src, b_row0_d1, has_blk1, accum_shift,
                        )

                    cute.arch.sync_threads()

                    nt_e = ld_shared_i32_relaxed(base + Int32(meta_off + 8))
                    comb_e = ld_shared_i32_relaxed(base + Int32(meta_off + 12))
                    dt_e = ld_shared_i32_relaxed(base + Int32(meta_off + 16))
                    dl_e = ld_shared_i32_relaxed(base + Int32(meta_off + 20))
                    has_hi0_e = ld_shared_i32_relaxed(base + Int32(meta_off + 32))
                    has_blk1_e = ld_shared_i32_relaxed(base + Int32(meta_off + 36))
                    has_hi1_e = ld_shared_i32_relaxed(base + Int32(meta_off + 40))

                    q = lane & Int32(3)
                    row_in_8 = lane >> Int32(2)
                    half_idx = (w_n >> Int32(2)) if cutlass.const_expr(tile_n == 256) else Int32(0)
                    w_in_half = w_n & Int32(3)
                    ep_st_base = base + w_n * Int32(128) + q * Int32(8)
                    if cutlass.const_expr(self.ws_q):
                        dscale = self._m128_q_unit(dt_e, t0_global, t1_global)
                    else:
                        dscale = cutlass.select_(
                            dt_e == Int32(1),
                            Float32(self.tier1.fc2.fitq_output_unit),
                            Float32(self.tier0.fc2.fitq_output_unit),
                        )
                    drs_base = cutlass.select_(
                        dt_e == Int32(1),
                        get_ptr_as_int64(t1_global, Int64(0)) + (Int64(dl_e) * h_i64 + Int64(nt_e) * Int64(tile_n)) * Int64(2),
                        get_ptr_as_int64(t0_global, Int64(0)) + (Int64(dl_e) * h_i64 + Int64(nt_e) * Int64(tile_n)) * Int64(2),
                    )
                    sc_col = w_n * Int32(32) + Int32(2) * q
                    dsc = cute.make_rmem_tensor((4, 2), Float32)
                    for wi in cutlass.range_constexpr(4):
                        rs0_i, rs1_i = f16x2_to_f32x2(
                            ld_global_nc_u32(drs_base + (sc_col + Int32(8 * wi)).to(Int64) * Int64(2))
                        )
                        dsc[wi, 0], dsc[wi, 1] = rs0_i * dscale, rs1_i * dscale

                    ws_base_e = get_ptr_as_int64(workspace, Int64(0))
                    elem_b = 8 if self.ws_accum_bits == 64 else 4
                    half_stride_b = Int64(128 * elem_b)
                    tok_stride_b = Int64(self.ws_fc2_slice_halves) * half_stride_b
                    sub_step = Int64(32 * elem_b)
                    rs = Float32(_RS_H128)
                    ep_ld_base = base + half_idx * Int32(512) + lane * Int32(16)
                    expert_svh = Int32(0) if cutlass.const_expr(self.broadcast_svh) else comb_e
                    nt_half = nt_e * Int32(tile_n // 128) + half_idx
                    svh_col = nt_half * Int32(128) + lane * Int32(4)
                    sv01, sv23 = ld_global_nc_v2_u32(
                        get_ptr_as_int64(down_svh, Int64(expert_svh) * h_i64 + Int64(svh_col))
                    )
                    accum_slot_base = (
                        ws_base_e
                        + Int64(self.WS_ACCUM_BASE_OFF)
                        + Int64(nt_half) * half_stride_b
                        + Int64(lane) * Int64(elem_b)
                    )
                    sv0, sv1 = f16x2_to_f32x2(sv01)
                    sv2, sv3 = f16x2_to_f32x2(sv23)
                    sv0, sv1, sv2, sv3 = sv0 * rs, sv1 * rs, sv2 * rs, sv3 * rs
                    sg0 = _lane_bit_sign_f32(lane, Int32(1))
                    sg1 = _lane_bit_sign_f32(lane, Int32(2))
                    sg2 = _lane_bit_sign_f32(lane, Int32(4))
                    sg3 = _lane_bit_sign_f32(lane, Int32(8))
                    sg4 = _lane_bit_sign_f32(lane, Int32(16))

                    n_ep_passes = 128 // ep_rows
                    mb_per_ep = ep_rows // 16
                    pairs_per_w = (ep_rows // 4) // 2
                    for epass in cutlass.range_constexpr(n_ep_passes):
                        do_ep = Int32(1)
                        if cutlass.const_expr(n_ep_passes == 2):
                            if cutlass.const_expr(epass == 1):
                                do_ep = has_blk1_e
                        else:
                            if cutlass.const_expr(epass == 1):
                                do_ep = has_hi0_e
                            elif cutlass.const_expr(epass == 2):
                                do_ep = has_blk1_e
                            elif cutlass.const_expr(epass == 3):
                                do_ep = (has_blk1_e != Int32(0) and has_hi1_e != Int32(0)).to(Int32)
                        if cutlass.const_expr(epass == 0) or do_ep != Int32(0):
                            mb_lo = epass * mb_per_ep
                            for mb_loc in cutlass.range_constexpr(mb_per_ep):
                                mb = mb_lo + mb_loc
                                do_mb = Int32(1)
                                if cutlass.const_expr(n_ep_passes == 2 and mb_loc >= 2):
                                    do_mb = has_hi0_e if cutlass.const_expr(epass == 0) else has_hi1_e
                                if cutlass.const_expr(n_ep_passes == 4 or mb_loc < 2) or do_mb != Int32(0):
                                    for rh in cutlass.range_constexpr(2):
                                        row_loc = Int32(16 * mb_loc + 8 * rh) + row_in_8
                                        row_off = row_loc * Int32(ep_row_bytes)
                                        for n in cutlass.range_constexpr(4):
                                            st_shared_v2_u32_a8(
                                                ep_st_base + row_off + Int32(32 * n),
                                                _f32_as_u32(facc[mb, n, 2 * rh] * dsc[n, 0]),
                                                _f32_as_u32(facc[mb, n, 2 * rh + 1] * dsc[n, 1]),
                                            )
                            cute.arch.sync_threads()

                            for pr in cutlass.range_constexpr(pairs_per_w):
                                do_pr = Int32(1)
                                if cutlass.const_expr(n_ep_passes == 2 and pr >= 4):
                                    do_pr = has_hi0_e if cutlass.const_expr(epass == 0) else has_hi1_e
                                if cutlass.const_expr(n_ep_passes == 4 or pr < 4) or do_pr != Int32(0):
                                    r_loc_a = Int32(2 * pr * 4) + w_in_half
                                    r_loc_b = r_loc_a + Int32(4)
                                    r_full_a = Int32(epass * ep_rows) + r_loc_a
                                    r_full_b = Int32(epass * ep_rows) + r_loc_b
                                    rt_a = ld_shared_i32_relaxed(routes_smem + r_full_a * Int32(4))
                                    rt_b = ld_shared_i32_relaxed(routes_smem + r_full_b * Int32(4))
                                    do_a = (rt_a >= Int32(0)).to(Int32)
                                    do_b = (rt_b >= Int32(0)).to(Int32)
                                    if do_a != Int32(0) and do_b != Int32(0):
                                        ua0, ua1, ua2, ua3 = ld_shared_v4_u32(
                                            ep_ld_base + r_loc_a * Int32(ep_row_bytes)
                                        )
                                        ub0, ub1, ub2, ub3 = ld_shared_v4_u32(
                                            ep_ld_base + r_loc_b * Int32(ep_row_bytes)
                                        )
                                        tok_a = (
                                            rt_a >> Int32(int(math.log2(self.top_k)))
                                            if cutlass.const_expr((self.top_k & (self.top_k - 1)) == 0)
                                            else rt_a // Int32(self.top_k)
                                        )
                                        tok_b = (
                                            rt_b >> Int32(int(math.log2(self.top_k)))
                                            if cutlass.const_expr((self.top_k & (self.top_k - 1)) == 0)
                                            else rt_b // Int32(self.top_k)
                                        )
                                        wt_a = u32_as_f32(Uint32(ld_shared_i32_relaxed(wt_smem + r_full_a * Int32(4))))
                                        wt_b = u32_as_f32(Uint32(ld_shared_i32_relaxed(wt_smem + r_full_b * Int32(4))))
                                        emax_a = Uint32(ld_shared_i32_relaxed(emax_smem + r_full_a * Int32(4)))
                                        emax_b = Uint32(ld_shared_i32_relaxed(emax_smem + r_full_b * Int32(4)))
                                        ha0, ha1, ha2, ha3, hb0, hb1, hb2, hb3 = (
                                            _had128_quad_pair_unscaled_branchless(
                                                u32_as_f32(ua0), u32_as_f32(ua1), u32_as_f32(ua2), u32_as_f32(ua3),
                                                u32_as_f32(ub0), u32_as_f32(ub1), u32_as_f32(ub2), u32_as_f32(ub3),
                                                sg0, sg1, sg2, sg3, sg4,
                                            )
                                        )
                                        self._m128_fc2_emit_row(
                                            ha0, ha1, ha2, ha3, sv0, sv1, sv2, sv3, wt_a, emax_a, tok_a,
                                            accum_slot_base, tok_stride_b, sub_step, accum_shift,
                                        )
                                        self._m128_fc2_emit_row(
                                            hb0, hb1, hb2, hb3, sv0, sv1, sv2, sv3, wt_b, emax_b, tok_b,
                                            accum_slot_base, tok_stride_b, sub_step, accum_shift,
                                        )
                                    else:
                                        if do_a != Int32(0):
                                            ua0, ua1, ua2, ua3 = ld_shared_v4_u32(
                                                ep_ld_base + r_loc_a * Int32(ep_row_bytes)
                                            )
                                            tok_a = (
                                                rt_a >> Int32(int(math.log2(self.top_k)))
                                                if cutlass.const_expr((self.top_k & (self.top_k - 1)) == 0)
                                                else rt_a // Int32(self.top_k)
                                            )
                                            wt_a = u32_as_f32(Uint32(ld_shared_i32_relaxed(wt_smem + r_full_a * Int32(4))))
                                            emax_a = Uint32(ld_shared_i32_relaxed(emax_smem + r_full_a * Int32(4)))
                                            ha0, ha1, ha2, ha3 = _had128_quad_unscaled_branchless(
                                                u32_as_f32(ua0), u32_as_f32(ua1), u32_as_f32(ua2), u32_as_f32(ua3),
                                                sg0, sg1, sg2, sg3, sg4,
                                            )
                                            self._m128_fc2_emit_row(
                                                ha0, ha1, ha2, ha3, sv0, sv1, sv2, sv3, wt_a, emax_a, tok_a,
                                                accum_slot_base, tok_stride_b, sub_step, accum_shift,
                                            )
                                        if do_b != Int32(0):
                                            ub0, ub1, ub2, ub3 = ld_shared_v4_u32(
                                                ep_ld_base + r_loc_b * Int32(ep_row_bytes)
                                            )
                                            tok_b = (
                                                rt_b >> Int32(int(math.log2(self.top_k)))
                                                if cutlass.const_expr((self.top_k & (self.top_k - 1)) == 0)
                                                else rt_b // Int32(self.top_k)
                                            )
                                            wt_b = u32_as_f32(Uint32(ld_shared_i32_relaxed(wt_smem + r_full_b * Int32(4))))
                                            emax_b = Uint32(ld_shared_i32_relaxed(emax_smem + r_full_b * Int32(4)))
                                            hb0, hb1, hb2, hb3 = _had128_quad_unscaled_branchless(
                                                u32_as_f32(ub0), u32_as_f32(ub1), u32_as_f32(ub2), u32_as_f32(ub3),
                                                sg0, sg1, sg2, sg3, sg4,
                                            )
                                            self._m128_fc2_emit_row(
                                                hb0, hb1, hb2, hb3, sv0, sv1, sv2, sv3, wt_b, emax_b, tok_b,
                                                accum_slot_base, tok_stride_b, sub_step, accum_shift,
                                            )
                            if cutlass.const_expr(epass + 1 < n_ep_passes):
                                cute.arch.sync_threads()
                elif cutlass.const_expr(self.ws_gather_routes):
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()

        if tid == Int32(0):
            ws_base_f = get_ptr_as_int64(workspace, Int64(0))
            done_addr = ws_base_f + Int64(4)
            if _atom_add_acq_rel_gpu(done_addr, Int32(1)) == grid - Int32(1):
                _st_relaxed_gpu_u32(ws_base_f, Int32(0))
                _st_relaxed_gpu_u32(done_addr, Int32(0))
