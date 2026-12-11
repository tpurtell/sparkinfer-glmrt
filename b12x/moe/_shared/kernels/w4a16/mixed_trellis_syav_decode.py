"""SM121 (GB10) FITQ SyAv (t2/t3) small-M non-cooperative decode/verify kernel.

Extends ``W4A16MixedTrellisK4Decode`` strictly for FITQ SyAv (2-bit/3-bit) tiers
so all existing K4/K6/MCG/MUL1 cubins remain 100% byte-identical.

Key SM121 SyAv specializations (bit-identical to ``W4A16MixedTrellisKernel``
and the ``#619`` SyAv oracle):
1. ``max_bits <= 3`` shrinks B stages by 2x vs K6, fitting ``stages = 4`` at
   **4 resident CTAs/SM (192 CTAs = 16 warps/SM)** for BOTH ``m=1`` (15.4 KB)
   and ``m=2..16`` (22.6 KB <= 24.5 KB) in ``persistent_smallm_kernel``, and
   automatically pinning all 4 FC2 A slabs for ``I <= 512`` across multi-tile
   chunks.
2. Hoisted zero-division 16-byte ``cp.async.cg`` B-slab loaders:
   - K2 ``tile_n=64, cta=128``: 1 unconditional ``cp.async.cg`` per thread.
   - K2 ``tile_n=128, cta=128``: 2 unconditional ``cp.async.cg`` per thread.
   - K3 ``tile_n=64, cta=128``: 1 unconditional + 1 predicated (``tid < 64``),
     hoisted byte offsets (zero divisions inside K-loop).
   - K3 ``tile_n=128, cta=128``: 3 unconditional ``cp.async.cg`` per thread,
     hoisted byte offsets (zero divisions inside K-loop).
3. Pipelined SyAv consume (``_consume_slab_syav``) with predicated K3 third-word
   LDS (only ``cross`` lanes = 25% load ``w2``), 2-register per-warp exact
   zero-point MMA (folded before ``warp_row`` SMEM reduction -> bitwise exact),
   and chunk-hoisted zero-point reuse in ``persistent_smallm_kernel`` (only
   ``c_idx == 0`` executes ZP MMAs; ``c_idx >= 1`` reuses the exact row sums).
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32, Int64, Uint32, Uint64

from b12x._lib.intrinsics import (
    cp_async4_shared_global,
    cp_async4_shared_global_pred,
    f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32,
    ld_shared_u32,
    ldmatrix_m8n8x2_b16,
)
from b12x.gemm.trellis_linear._fitq import (
    FITQ_SYAV_ZERO_POINT,
    FITQ_T2,
    FITQ_T3,
    fitq_syav_lane_keys,
    fitq_syav_lane_layout,
    fitq_syav_windows,
    fitq_syav_windows_to_half2x4,
)
from b12x.moe._shared.trellis_codebooks import FITQ

from .kernel import W4A16FusedMoeKernel
from .mixed_trellis import W4A16MixedTrellisKernel
from .mixed_trellis_k4 import (
    _A_SLAB_BYTES_FULL,
    _A_SLAB_BYTES_M1,
    _FC1_SLAB_STAGES,
    _FC2_SLAB_STAGES,
    _K4_SMALLM_MAX_ROWS,
    _PERSISTENT_CTAS_PER_SM,
    W4A16MixedTrellisK4Decode,
    _cp_async4_l2hint,
    _cp_async4_pred_l2hint,
    _k4_persistent_smem_layout,
    _k4_smem_layout,
    _ld_global_acquire_gpu_i32,
    _nanosleep,
)


@cute.jit
def _load_syav_words(
    tb: Int32,
    w0_b: Int32,
    w1_b: Int32,
    w2_b: Int32,
    cross,
):
    t0 = ld_shared_u32(tb + w0_b)
    t1 = ld_shared_u32(tb + w1_b)
    t2 = t1
    if cutlass.const_expr(cross is not None):
        if cross:
            t2 = ld_shared_u32(tb + w2_b)
    return t0, t1, t2


@cute.jit
def _consume_slab_syav(
    bits: cutlass.Constexpr[int],
    tile_n: cutlass.Constexpr[int],
    n_frags: cutlass.Constexpr[int],
    b_stage_base: Int32,
    a_rd_stage0: Int32,
    a_rd_stage1: Int32,
    a_sub_stride: Int32,
    warp_row: Int32,
    w_n: Int32,
    w0_b: Int32,
    w1_b: Int32,
    w2_b: Int32,
    o0: Int32,
    o1: Int32,
    cross,
    k0: Uint32,
    k1: Uint32,
    acc,
    zacc,
    compute_zp,
):
    """Consume one K128 SMEM slab of FITQ SyAv K2/K3 tiles with pipelined LDS + exact 2-reg ZP."""
    cta_n_blocks = tile_n // 16
    tile_bytes = 32 * bits
    k16_bytes = cta_n_blocks * tile_bytes
    kind = FITQ_T2 if bits == 2 else FITQ_T3
    zp = Uint32(FITQ_SYAV_ZERO_POINT * 0x10001)

    b_warp_base = (
        b_stage_base
        + warp_row * Int32(2 * k16_bytes)
        + w_n * Int32(n_frags * tile_bytes)
    )

    if cutlass.const_expr(n_frags <= 2):
        sub_steps = ((0, 0), (0, 1), (1, 0), (1, 1))
        a0_cur, a1_cur = ldmatrix_m8n8x2_b16(a_rd_stage0)
        t0_cur = []
        t1_cur = []
        t2_cur = []
        for jj in cutlass.range_constexpr(n_frags):
            u0, u1, u2 = _load_syav_words(
                b_warp_base + Int32(jj * tile_bytes), w0_b, w1_b, w2_b, cross
            )
            t0_cur.append(u0)
            t1_cur.append(u1)
            t2_cur.append(u2)
        for s_idx in cutlass.range_constexpr(4):
            x0_0, x1_0 = fitq_syav_windows(
                t0_cur[0], t1_cur[0], t2_cur[0], o0, o1, cross, kind
            )
            o0_0, o1_0, o2_0, o3_0 = fitq_syav_windows_to_half2x4(x0_0, x1_0, k0, k1)
            if cutlass.const_expr(s_idx + 1 < 4):
                nxt_sub, nxt_kk = sub_steps[s_idx + 1]
                nxt_sub_off = Int32(0) if cutlass.const_expr(nxt_sub == 0) else a_sub_stride
                nxt_a_addr = (
                    a_rd_stage0 if cutlass.const_expr(nxt_kk == 0) else a_rd_stage1
                ) + nxt_sub_off
                a0_nxt, a1_nxt = ldmatrix_m8n8x2_b16(nxt_a_addr)
                nxt_b_base = b_warp_base + Int32((nxt_sub * 4 + nxt_kk) * k16_bytes)
                t0_nxt = []
                t1_nxt = []
                t2_nxt = []
                for jj in cutlass.range_constexpr(n_frags):
                    u0, u1, u2 = _load_syav_words(
                        nxt_b_base + Int32(jj * tile_bytes), w0_b, w1_b, w2_b, cross
                    )
                    t0_nxt.append(u0)
                    t1_nxt.append(u1)
                    t2_nxt.append(u2)
            d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                acc[0][0], acc[1][0], acc[2][0], acc[3][0],
                o0_0, o2_0, o1_0, o3_0, a0_cur, a1_cur,
            )
            acc[0][0], acc[1][0], acc[2][0], acc[3][0] = d0, d1, d2, d3
            for jj in cutlass.range_constexpr(1, n_frags):
                x0, x1 = fitq_syav_windows(
                    t0_cur[jj], t1_cur[jj], t2_cur[jj], o0, o1, cross, kind
                )
                o0_j, o1_j, o2_j, o3_j = fitq_syav_windows_to_half2x4(x0, x1, k0, k1)
                d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                    acc[jj * 4 + 0][0], acc[jj * 4 + 1][0], acc[jj * 4 + 2][0], acc[jj * 4 + 3][0],
                    o0_j, o2_j, o1_j, o3_j, a0_cur, a1_cur,
                )
                acc[jj * 4 + 0][0] = d0
                acc[jj * 4 + 1][0] = d1
                acc[jj * 4 + 2][0] = d2
                acc[jj * 4 + 3][0] = d3
            if compute_zp != Int32(0):
                zd0, zd1, _zd2, _zd3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                    zacc[0][0], zacc[1][0], zacc[0][0], zacc[1][0],
                    zp, zp, zp, zp, a0_cur, a1_cur,
                )
                zacc[0][0] = zd0
                zacc[1][0] = zd1
            if cutlass.const_expr(s_idx + 1 < 4):
                a0_cur, a1_cur = a0_nxt, a1_nxt
                t0_cur, t1_cur, t2_cur = t0_nxt, t1_nxt, t2_nxt
    else:
        # Wide tiles (n_frags == 4): double-buffered across K16 steps.
        # The next K16's A fragment and every stream word (unpredicated: no
        # per-lane branch) load before this K16's MMAs issue.
        sub_steps = ((0, 0), (0, 1), (1, 0), (1, 1))
        a0_cur, a1_cur = ldmatrix_m8n8x2_b16(a_rd_stage0)
        t0_cur = []
        t1_cur = []
        t2_cur = []
        for jj in cutlass.range_constexpr(n_frags):
            tb = b_warp_base + Int32(jj * tile_bytes)
            t0_cur.append(ld_shared_u32(tb + w0_b))
            t1_cur.append(ld_shared_u32(tb + w1_b))
            if cutlass.const_expr(bits == 3):
                t2_cur.append(ld_shared_u32(tb + w2_b))
            else:
                t2_cur.append(t1_cur[jj])
        for s_idx in cutlass.range_constexpr(4):
            if cutlass.const_expr(s_idx + 1 < 4):
                nxt_sub, nxt_kk = sub_steps[s_idx + 1]
                nxt_sub_off = Int32(0) if cutlass.const_expr(nxt_sub == 0) else a_sub_stride
                nxt_a_addr = (
                    a_rd_stage0 if cutlass.const_expr(nxt_kk == 0) else a_rd_stage1
                ) + nxt_sub_off
                a0_nxt, a1_nxt = ldmatrix_m8n8x2_b16(nxt_a_addr)
                nxt_b_base = b_warp_base + Int32((nxt_sub * 4 + nxt_kk) * k16_bytes)
                t0_nxt = []
                t1_nxt = []
                t2_nxt = []
                for jj in cutlass.range_constexpr(n_frags):
                    tb = nxt_b_base + Int32(jj * tile_bytes)
                    t0_nxt.append(ld_shared_u32(tb + w0_b))
                    t1_nxt.append(ld_shared_u32(tb + w1_b))
                    if cutlass.const_expr(bits == 3):
                        t2_nxt.append(ld_shared_u32(tb + w2_b))
                    else:
                        t2_nxt.append(t1_nxt[jj])
            for jj in cutlass.range_constexpr(n_frags):
                x0, x1 = fitq_syav_windows(
                    t0_cur[jj], t1_cur[jj], t2_cur[jj], o0, o1, cross, kind
                )
                o0_j, o1_j, o2_j, o3_j = fitq_syav_windows_to_half2x4(x0, x1, k0, k1)
                d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                    acc[jj * 4 + 0][0], acc[jj * 4 + 1][0], acc[jj * 4 + 2][0], acc[jj * 4 + 3][0],
                    o0_j, o2_j, o1_j, o3_j, a0_cur, a1_cur,
                )
                acc[jj * 4 + 0][0], acc[jj * 4 + 1][0], acc[jj * 4 + 2][0], acc[jj * 4 + 3][0] = d0, d1, d2, d3
            if compute_zp != Int32(0):
                zd0, zd1, _zd2, _zd3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                    zacc[0][0], zacc[1][0], zacc[0][0], zacc[1][0],
                    zp, zp, zp, zp, a0_cur, a1_cur,
                )
                zacc[0][0] = zd0
                zacc[1][0] = zd1
            if cutlass.const_expr(s_idx + 1 < 4):
                a0_cur, a1_cur = a0_nxt, a1_nxt
                t0_cur, t1_cur, t2_cur = t0_nxt, t1_nxt, t2_nxt


class W4A16MixedTrellisSyAvDecode(W4A16MixedTrellisK4Decode):
    """SM121 (GB10) non-cooperative FITQ SyAv (t2/t3) decode/verify kernel."""

    SYAV_DECODE_VERSION = 2

    def __init__(
        self,
        *,
        driver: W4A16FusedMoeKernel,
        tier0: W4A16FusedMoeKernel,
        tier1: W4A16FusedMoeKernel,
        descriptor_bits: int = 9,
        compact_weights: bool = False,
        persistent_stages_m1: int | None = None,
        persistent_stages_smallm: int | None = None,
        medm_fc1_stages: int | None = None,
        rot_splits_m1: int | None = None,
        rot_splits_other: int | None = None,
    ):
        W4A16MixedTrellisKernel.__init__(
            self,
            driver=driver,
            tier0=tier0,
            tier1=tier1,
            descriptor_bits=descriptor_bits,
            paired_boundary=None,
            compact_weights=compact_weights,
            token_major_rotation=False,
        )
        if (
            self.tier0.trellis_codebook != FITQ
            or self.tier0.trellis_bits not in (2, 3)
            or self.tier1.trellis_bits not in (2, 3)
            or self.compact_weights
            or self.driver.moe_block_size != 8
            or self.driver.fc2.moe_block_size != 8
            or self.driver.fc2.schedule_route_block_factor != 1
            or self.driver.direct_topk_routes
            or self.driver.fused_input_rotation
            or self.driver.broadcast_suh
            or self.driver.coupled_hadamard
            or self.driver.rotation_input_dtype != "bf16"
            or self.driver.fc1.tile_k != 64
            or self.driver.fc2.tile_k != 64
            or self.hidden_size % 128 != 0
            or self.intermediate_size % 128 != 0
        ):
            raise ValueError(
                "W4A16MixedTrellisSyAvDecode requires SM121 FITQ SyAv (t2/t3) non-compact m8 geometry"
            )
        self.is_fitq = True
        # This class carries its own SyAv consume and zero-point fold; the
        # K4-decode kernel's SyAv branches stay off.
        self.is_fitq_syav = False
        self.acc_extra_slots = 0
        self.t0_fitq_unit = float(self.tier0.fc1.fitq_output_unit)
        self.t1_fitq_unit = float(self.tier1.fc1.fitq_output_unit)
        self.max_bits = max(int(self.tier0.trellis_bits), int(self.tier1.trellis_bits))
        self.is_m1_bucket = int(self.size_m) == 1
        self.decode_policy_profile = "fitq_syav_sm121"
        self.ernie_sm121 = False
        self.use_bw_aw_decode = False
        self.use_branchless_rot = True
        self.use_act_l2_evict = True
        self.sync_before_poll_and_epilogue = True
        # Static capacity/device dispatch guarantees strict spec == decode invariance.
        self.static_persistent_dispatch = True
        self.keep_l2_small_m1 = False

        # At max_bits <= 3, stages=4 fits <= 24576 B (4 CTAs/SM = 192 CTAs) for
        # BOTH m=1 (15.4 KB) and m=2..16 (22.6 KB), and auto-pins FC2 A for I <= 512.
        self.persistent_stages = (
            int(persistent_stages_m1) if (self.is_m1_bucket and persistent_stages_m1 is not None)
            else int(persistent_stages_smallm) if ((not self.is_m1_bucket) and persistent_stages_smallm is not None)
            else 4
        )
        self.persistent_a_slab_bytes = (
            _A_SLAB_BYTES_M1 if self.is_m1_bucket else _A_SLAB_BYTES_FULL
        )
        self.smallm_fc1_tile_n = 64
        self.medm_fc1_tile_n = 128
        self.fc2_tile_n = 128
        self.has_medm_arm = int(self.size_m) > _K4_SMALLM_MAX_ROWS
        self.wait_nanosleep = 16
        rot_nblk = self.hidden_size // 128
        if self.is_m1_bucket:
            if rot_splits_m1 is not None:
                self.rot_splits = int(rot_splits_m1)
            elif rot_nblk >= 8 and rot_nblk % 4 == 0:
                self.rot_splits = 4
            elif rot_nblk == 12:
                self.rot_splits = 3
            else:
                self.rot_splits = 1
        else:
            if rot_splits_other is not None:
                self.rot_splits = int(rot_splits_other)
            elif rot_nblk >= 4 and rot_nblk % 2 == 0:
                self.rot_splits = 2
            else:
                self.rot_splits = 1
        self.preserve_parent_shared_words = False
        self.medm_fc1_stages = _FC1_SLAB_STAGES if medm_fc1_stages is None else int(medm_fc1_stages)

        _, _, _, _, _, persistent_words = _k4_persistent_smem_layout(
            self.max_bits,
            self.persistent_stages,
            self.persistent_a_slab_bytes,
        )
        self.persistent_ctas_per_sm = (
            4 if (persistent_words * 4 <= 24576) else _PERSISTENT_CTAS_PER_SM
        )
        max_words = persistent_words
        specs = [
            (self.smallm_fc1_tile_n, _FC1_SLAB_STAGES),
            (self.fc2_tile_n, _FC2_SLAB_STAGES),
        ]
        if self.has_medm_arm:
            specs.append((self.medm_fc1_tile_n, self.medm_fc1_stages))
        for tile_n, stages in specs:
            _, _, _, words = _k4_smem_layout(tile_n, self.max_bits, stages)
            if words > max_words:
                max_words = words
        self.shared_words = max_words

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return super().__cache_key__ + (
            ("sm121_fitq_syav_decode", self.SYAV_DECODE_VERSION),
        )

    @cute.jit
    def _hoist_syav_b_offsets(
        self,
        bits: cutlass.Constexpr[int],
        tile_n: cutlass.Constexpr[int],
        cta_threads: cutlass.Constexpr[int],
        b_k16_stride_u32: Int64,
        tid: Int32,
    ):
        """Precompute per-thread byte offsets inside one K128 B-slab (zero divisions in K-loop)."""
        cta_n_blocks = tile_n // 16
        chunks_per_k16 = cta_n_blocks * 2 * bits
        total_chunks = 8 * chunks_per_k16
        iters = (total_chunks + cta_threads - 1) // cta_threads
        offs = []
        valids = []
        for i in cutlass.range_constexpr(iters):
            if cutlass.const_expr((i + 1) * cta_threads <= total_chunks):
                chunk = Int32(i * cta_threads) + tid
                valid = Int32(1)
            else:
                rem = total_chunks - i * cta_threads
                chunk = Int32(i * cta_threads) + cutlass.select_(
                    tid < Int32(rem), tid, Int32(0)
                )
                valid = (tid < Int32(rem)).to(Int32)
            if cutlass.const_expr((chunks_per_k16 & (chunks_per_k16 - 1)) == 0):
                sh = chunks_per_k16.bit_length() - 1
                k16 = chunk >> Int32(sh)
                in_k16 = chunk & Int32(chunks_per_k16 - 1)
            else:
                k16 = chunk // Int32(chunks_per_k16)
                in_k16 = chunk - k16 * Int32(chunks_per_k16)
            off_b = (Int64(k16) * b_k16_stride_u32 + Int64(in_k16 * 4)) * Int64(4)
            offs.append(off_b)
            valids.append(valid)
        return offs, valids

    @cute.jit
    def _fetch_b_slab_syav(
        self,
        bits: cutlass.Constexpr[int],
        tile_n: cutlass.Constexpr[int],
        cta_threads: cutlass.Constexpr[int],
        b_stage_base: Int32,
        b_slab_base_addr: Int64,
        b_offs,
        b_valids,
        tid: Int32,
        lane: Int32,
        use_evict_first: Int32,
        b_l2_policy: Uint64,
    ):
        cta_n_blocks = tile_n // 16
        total_chunks = 8 * cta_n_blocks * 2 * bits
        iters = (total_chunks + cta_threads - 1) // cta_threads
        b_dst_tid = cute.arch.shuffle_sync(b_stage_base + tid * Int32(16), lane)
        if use_evict_first != Int32(0):
            for i in cutlass.range_constexpr(iters):
                dst = b_dst_tid + Int32(i * cta_threads * 16)
                src = b_slab_base_addr + b_offs[i]
                if cutlass.const_expr((i + 1) * cta_threads <= total_chunks):
                    _cp_async4_l2hint(dst, src, b_l2_policy)
                else:
                    _cp_async4_pred_l2hint(dst, src, b_valids[i], b_l2_policy)
        else:
            for i in cutlass.range_constexpr(iters):
                dst = b_dst_tid + Int32(i * cta_threads * 16)
                src = b_slab_base_addr + b_offs[i]
                if cutlass.const_expr((i + 1) * cta_threads <= total_chunks):
                    cp_async4_shared_global(dst, src)
                else:
                    cp_async4_shared_global_pred(dst, src, b_valids[i])

    @cute.jit
    def _run_gemm_kloop(
        self,
        bits: cutlass.Constexpr[int],
        tile_n: cutlass.Constexpr[int],
        cta_threads: cutlass.Constexpr[int],
        n_frags: cutlass.Constexpr[int],
        stages: cutlass.Constexpr[int],
        a_slab_bytes: cutlass.Constexpr[int],
        fused_rot: cutlass.Constexpr[bool],
        pdl_wait: cutlass.Constexpr[bool],
        pdl_signal_after_wait: cutlass.Constexpr[bool],
        enable_rot_wait: cutlass.Constexpr[bool],
        b_stage_bytes: cutlass.Constexpr[int],
        a_off: cutlass.Constexpr[int],
        zero16_off: cutlass.Constexpr[int],
        a_stride_bytes: Int32,
        x_input: cute.Tensor,
        suh_ptr_base: Int64,
        a_tensor_base: Int64,
        b_tensor_base: Int64,
        b_tile_base_u32: Int64,
        b_k16_stride_u32: Int64,
        k_slabs: Int32,
        route_lane: Int32,
        tok_lane: Int32,
        valid_rows: Int32,
        smem_base: Int32,
        tid: Int32,
        warp_id: Int32,
        warp_row: Int32,
        w_n: Int32,
        lane: Int32,
        use_evict_first: Int32,
        b_l2_policy: Uint64,
        wait_rot: Int32,
        ws_state_addr: Int64,
        acc,
    ):
        a_base = smem_base + Int32(a_off)
        zero16_addr = smem_base + Int32(zero16_off)
        l16 = lane & Int32(15)
        r_ldm = l16 & Int32(7)
        c0_ldm = l16 >> Int32(3)
        k_base = (warp_row << Int32(2)) + c0_ldm

        a_rd_base0 = zero16_addr
        a_rd_base1 = zero16_addr
        a_stage_stride = Int32(0)
        a_sub_stride = Int32(0)
        if cutlass.const_expr(a_slab_bytes == _A_SLAB_BYTES_M1):
            if r_ldm == Int32(0) and valid_rows > Int32(0):
                a_rd_base0 = a_base + (k_base << Int32(4))
                a_rd_base1 = a_base + ((k_base + Int32(2)) << Int32(4))
                a_stage_stride = Int32(a_slab_bytes)
                a_sub_stride = Int32(128)
        else:
            if r_ldm < valid_rows:
                a_rd_base0 = a_base + (
                    ((r_ldm << Int32(4)) + (k_base ^ r_ldm)) << Int32(4)
                )
                a_rd_base1 = a_base + (
                    ((r_ldm << Int32(4)) + ((k_base + Int32(2)) ^ r_ldm)) << Int32(4)
                )
                a_stage_stride = Int32(a_slab_bytes)
                a_sub_stride = Int32(128)

        # Hoist SyAv decode constants and zero-division B offsets outside K-loop.
        kind = FITQ_T2 if bits == 2 else FITQ_T3
        w0, w1, w2, o0, o1, cross = fitq_syav_lane_layout(lane, kind)
        w0_b = w0 * Int32(4)
        w1_b = w1 * Int32(4)
        w2_b = w2 * Int32(4)
        k0, k1 = fitq_syav_lane_keys(lane)

        b_tile_base_addr = b_tensor_base + b_tile_base_u32 * Int64(4)
        b_slab_step_bytes = Int64(8) * b_k16_stride_u32 * Int64(4)
        b_offs, b_valids = self._hoist_syav_b_offsets(
            bits, tile_n, cta_threads, b_k16_stride_u32, tid
        )

        # Hoist pre-rotated A addressing out of the K-loop.
        a_row_base0 = Int64(0)
        a_swz_off0 = Int32(0)
        a_valid0 = Int32(0)
        a_row_base1 = Int64(0)
        a_swz_off1 = Int32(0)
        a_valid1 = Int32(0)
        if cutlass.const_expr(not fused_rot):
            row0 = tid >> Int32(4)
            c0 = tid & Int32(15)
            route0 = cute.arch.shuffle_sync(route_lane, row0)
            if cutlass.const_expr(a_slab_bytes == _A_SLAB_BYTES_M1):
                a_swz_off0 = c0 << Int32(4)
                a_valid0 = (row0 == Int32(0) and valid_rows > Int32(0)).to(Int32)
            else:
                a_swz_off0 = ((row0 << Int32(4)) + (c0 ^ row0)) << Int32(4)
                a_valid0 = (row0 < valid_rows).to(Int32)
            a_row_base0 = (
                a_tensor_base
                + Int64(route0) * Int64(a_stride_bytes)
                + Int64(c0 << Int32(4))
            )
            if cutlass.const_expr(cta_threads == 64):
                idx1 = tid + Int32(64)
                row1 = idx1 >> Int32(4)
                c1 = idx1 & Int32(15)
                route1 = cute.arch.shuffle_sync(route_lane, row1)
                a_swz_off1 = ((row1 << Int32(4)) + (c1 ^ row1)) << Int32(4)
                a_row_base1 = (
                    a_tensor_base
                    + Int64(route1) * Int64(a_stride_bytes)
                    + Int64(c1 << Int32(4))
                )
                a_valid1 = (row1 < valid_rows).to(Int32)

        zacc = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(2)]
        zacc[0].fill(0.0)
        zacc[1].fill(0.0)

        # Prologue
        if cutlass.const_expr(pdl_wait):
            self._fetch_b_slab_syav(
                bits, tile_n, cta_threads, smem_base, b_tile_base_addr,
                b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy,
            )
            cute.arch.cp_async_commit_group()
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(pdl_signal_after_wait):
                cute.arch.griddepcontrol_launch_dependents()
            self._fetch_a_prerot_slab(
                cta_threads, a_base, a_row_base0, a_swz_off0, a_valid0,
                a_row_base1, a_swz_off1, a_valid1, Int32(0),
            )
            cute.arch.cp_async_commit_group()
            if k_slabs > Int32(1):
                self._fetch_b_slab_syav(
                    bits, tile_n, cta_threads,
                    smem_base + Int32(b_stage_bytes),
                    b_tile_base_addr + b_slab_step_bytes,
                    b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy,
                )
                self._fetch_a_prerot_slab(
                    cta_threads, a_base + Int32(a_slab_bytes),
                    a_row_base0, a_swz_off0, a_valid0,
                    a_row_base1, a_swz_off1, a_valid1, Int32(1),
                )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(1)
            else:
                cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
        else:
            self._fetch_b_slab_syav(
                bits, tile_n, cta_threads, smem_base, b_tile_base_addr,
                b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy,
            )
            if cutlass.const_expr(not fused_rot):
                self._fetch_a_prerot_slab(
                    cta_threads, a_base, a_row_base0, a_swz_off0, a_valid0,
                    a_row_base1, a_swz_off1, a_valid1, Int32(0),
                )
            cute.arch.cp_async_commit_group()
            if k_slabs > Int32(1):
                self._fetch_b_slab_syav(
                    bits, tile_n, cta_threads,
                    smem_base + Int32(b_stage_bytes),
                    b_tile_base_addr + b_slab_step_bytes,
                    b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy,
                )
                if cutlass.const_expr(not fused_rot):
                    self._fetch_a_prerot_slab(
                        cta_threads, a_base + Int32(a_slab_bytes),
                        a_row_base0, a_swz_off0, a_valid0,
                        a_row_base1, a_swz_off1, a_valid1, Int32(1),
                    )
                cute.arch.cp_async_commit_group()
            if cutlass.const_expr(fused_rot):
                self._rotate_a_fused_slab(
                    cta_threads, x_input, suh_ptr_base, a_base,
                    tok_lane, valid_rows, Int32(0), warp_id, lane,
                )
                if k_slabs > Int32(1):
                    self._rotate_a_fused_slab(
                        cta_threads, x_input, suh_ptr_base,
                        a_base + Int32(a_slab_bytes),
                        tok_lane, valid_rows, Int32(1), warp_id, lane,
                    )
            if k_slabs > Int32(1):
                cute.arch.cp_async_wait_group(1)
            else:
                cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

        # Main K-loop
        if cutlass.const_expr(stages == 2):
            stage = Int32(0)
            s = Int32(0)
            while s < k_slabs:
                a_stage_off = stage * a_stage_stride
                _consume_slab_syav(
                    bits, tile_n, n_frags,
                    smem_base + stage * Int32(b_stage_bytes),
                    a_rd_base0 + a_stage_off, a_rd_base1 + a_stage_off,
                    a_sub_stride, warp_row, w_n,
                    w0_b, w1_b, w2_b, o0, o1, cross, k0, k1,
                    acc, zacc, Int32(1),
                )
                next2 = s + Int32(2)
                if next2 < k_slabs:
                    cute.arch.sync_threads()
                    self._fetch_b_slab_syav(
                        bits, tile_n, cta_threads,
                        smem_base + stage * Int32(b_stage_bytes),
                        b_tile_base_addr + Int64(next2) * b_slab_step_bytes,
                        b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy,
                    )
                    if cutlass.const_expr(not fused_rot):
                        self._fetch_a_prerot_slab(
                            cta_threads, a_base + stage * Int32(a_slab_bytes),
                            a_row_base0, a_swz_off0, a_valid0,
                            a_row_base1, a_swz_off1, a_valid1, next2,
                        )
                    cute.arch.cp_async_commit_group()
                    if cutlass.const_expr(fused_rot):
                        self._rotate_a_fused_slab(
                            cta_threads, x_input, suh_ptr_base,
                            a_base + stage * Int32(a_slab_bytes),
                            tok_lane, valid_rows, next2, warp_id, lane,
                        )
                    cute.arch.cp_async_wait_group(1)
                    cute.arch.sync_threads()
                elif s + Int32(1) < k_slabs:
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()
                stage = stage ^ Int32(1)
                s += Int32(1)
        elif cutlass.const_expr(stages == 4):
            stage = Int32(0)
            s = Int32(0)
            while s < k_slabs:
                wr_stage = (stage + Int32(3)) & Int32(3)
                next3 = s + Int32(3)
                if next3 < k_slabs:
                    self._fetch_b_slab_syav(
                        bits, tile_n, cta_threads,
                        smem_base + wr_stage * Int32(b_stage_bytes),
                        b_tile_base_addr + Int64(next3) * b_slab_step_bytes,
                        b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy,
                    )
                    self._fetch_a_prerot_slab(
                        cta_threads, a_base + wr_stage * Int32(a_slab_bytes),
                        a_row_base0, a_swz_off0, a_valid0,
                        a_row_base1, a_swz_off1, a_valid1, next3,
                    )
                    cute.arch.cp_async_commit_group()
                a_stage_off = stage * a_stage_stride
                _consume_slab_syav(
                    bits, tile_n, n_frags,
                    smem_base + stage * Int32(b_stage_bytes),
                    a_rd_base0 + a_stage_off, a_rd_base1 + a_stage_off,
                    a_sub_stride, warp_row, w_n,
                    w0_b, w1_b, w2_b, o0, o1, cross, k0, k1,
                    acc, zacc, Int32(1),
                )
                if next3 < k_slabs:
                    cute.arch.cp_async_wait_group(2)
                    cute.arch.sync_threads()
                elif s + Int32(2) < k_slabs:
                    cute.arch.cp_async_wait_group(1)
                    cute.arch.sync_threads()
                elif s + Int32(1) < k_slabs:
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()
                stage = (stage + Int32(1)) & Int32(3)
                s += Int32(1)
        else:
            stage = Int32(0)
            s = Int32(0)
            while s < k_slabs:
                wr_stage = stage + Int32(2)
                if wr_stage >= Int32(3):
                    wr_stage -= Int32(3)
                next2 = s + Int32(2)
                if next2 < k_slabs:
                    self._fetch_b_slab_syav(
                        bits, tile_n, cta_threads,
                        smem_base + wr_stage * Int32(b_stage_bytes),
                        b_tile_base_addr + Int64(next2) * b_slab_step_bytes,
                        b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy,
                    )
                    if cutlass.const_expr(not fused_rot):
                        self._fetch_a_prerot_slab(
                            cta_threads, a_base + wr_stage * Int32(a_slab_bytes),
                            a_row_base0, a_swz_off0, a_valid0,
                            a_row_base1, a_swz_off1, a_valid1, next2,
                        )
                    cute.arch.cp_async_commit_group()
                    if cutlass.const_expr(fused_rot):
                        self._rotate_a_fused_slab(
                            cta_threads, x_input, suh_ptr_base,
                            a_base + wr_stage * Int32(a_slab_bytes),
                            tok_lane, valid_rows, next2, warp_id, lane,
                        )
                a_stage_off = stage * a_stage_stride
                _consume_slab_syav(
                    bits, tile_n, n_frags,
                    smem_base + stage * Int32(b_stage_bytes),
                    a_rd_base0 + a_stage_off, a_rd_base1 + a_stage_off,
                    a_sub_stride, warp_row, w_n,
                    w0_b, w1_b, w2_b, o0, o1, cross, k0, k1,
                    acc, zacc, Int32(1),
                )
                if next2 < k_slabs:
                    cute.arch.cp_async_wait_group(1)
                    cute.arch.sync_threads()
                elif s + Int32(1) < k_slabs:
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()
                stage += Int32(1)
                if stage == Int32(3):
                    stage = Int32(0)
                s += Int32(1)

        # Fold each warp_row's exact zero-point row sums BEFORE cross-warp fold.
        z0 = zacc[0][0]
        z1 = zacc[1][0]
        for jj in cutlass.range_constexpr(n_frags):
            acc[jj * 4 + 0][0] = acc[jj * 4 + 0][0] + z0
            acc[jj * 4 + 1][0] = acc[jj * 4 + 1][0] + z1
            acc[jj * 4 + 2][0] = acc[jj * 4 + 2][0] + z0
            acc[jj * 4 + 3][0] = acc[jj * 4 + 3][0] + z1

    @cute.jit
    def _run_gemm_chunk_persistent(
        self,
        bits: cutlass.Constexpr[int],
        stages: cutlass.Constexpr[int],
        a_slab_bytes: cutlass.Constexpr[int],
        b_stage_bytes: cutlass.Constexpr[int],
        a_off: cutlass.Constexpr[int],
        fold_off: cutlass.Constexpr[int],
        zero16_off: cutlass.Constexpr[int],
        a_stride_bytes: Int32,
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        global_scale_f32: cutlass.Float32,
        output_n_tile_start: Int32,
        n_chunk: Int32,
        a_tensor_base: Int64,
        b_tensor_base: Int64,
        b_tile_base_u32: Int64,
        b_k16_stride_u32: Int64,
        k_slabs: Int32,
        route_lane: Int32,
        valid_rows: Int32,
        smem_base: Int32,
        tid: Int32,
        warp_row: Int32,
        w_n: Int32,
        lane: Int32,
        use_evict_first: Int32,
        b_l2_policy: Uint64,
        wait_dep: Int32,
        ws_state_addr: Int64,
        dep_mask: Int32,
        dep_val: Int32,
        row_scales_addr: Int64 = Int64(0),
    ):
        """Continuously pipelined multi-tile N64 SyAv GEMM chunk with A pinning and ZP reuse."""
        tile_n = 64
        cta_threads = 128
        n_frags = 2
        cta_n_blocks = 4
        tile_u32 = 8 * bits
        pref = stages - 1
        b_tile_step_u32 = Int64(cta_n_blocks * tile_u32)
        b_tile_step_bytes = b_tile_step_u32 * Int64(4)
        b_tile_base_addr = b_tensor_base + b_tile_base_u32 * Int64(4)
        b_slab_step_bytes = Int64(8) * b_k16_stride_u32 * Int64(4)

        a_base = smem_base + Int32(a_off)
        zero16_addr = smem_base + Int32(zero16_off)
        l16 = lane & Int32(15)
        r_ldm = l16 & Int32(7)
        c0_ldm = l16 >> Int32(3)
        k_base = (warp_row << Int32(2)) + c0_ldm

        a_rd_base0 = zero16_addr
        a_rd_base1 = zero16_addr
        a_stage_stride = Int32(0)
        a_sub_stride = Int32(0)
        if cutlass.const_expr(a_slab_bytes == _A_SLAB_BYTES_M1):
            if r_ldm == Int32(0) and valid_rows > Int32(0):
                a_rd_base0 = a_base + (k_base << Int32(4))
                a_rd_base1 = a_base + ((k_base + Int32(2)) << Int32(4))
                a_stage_stride = Int32(a_slab_bytes)
                a_sub_stride = Int32(128)
        else:
            if r_ldm < valid_rows:
                a_rd_base0 = a_base + (
                    ((r_ldm << Int32(4)) + (k_base ^ r_ldm)) << Int32(4)
                )
                a_rd_base1 = a_base + (
                    ((r_ldm << Int32(4)) + ((k_base + Int32(2)) ^ r_ldm)) << Int32(4)
                )
                a_stage_stride = Int32(a_slab_bytes)
                a_sub_stride = Int32(128)

        kind = FITQ_T2 if bits == 2 else FITQ_T3
        w0, w1, w2, o0, o1, cross = fitq_syav_lane_layout(lane, kind)
        w0_b = w0 * Int32(4)
        w1_b = w1 * Int32(4)
        w2_b = w2 * Int32(4)
        k0, k1 = fitq_syav_lane_keys(lane)
        b_offs, b_valids = self._hoist_syav_b_offsets(
            bits, tile_n, cta_threads, b_k16_stride_u32, tid
        )

        row0 = tid >> Int32(4)
        c0_a = tid & Int32(15)
        route0 = cute.arch.shuffle_sync(route_lane, row0)
        if cutlass.const_expr(a_slab_bytes == _A_SLAB_BYTES_M1):
            a_swz_off0 = c0_a << Int32(4)
            a_valid0 = (row0 == Int32(0) and valid_rows > Int32(0)).to(Int32)
        else:
            a_swz_off0 = ((row0 << Int32(4)) + (c0_a ^ row0)) << Int32(4)
            a_valid0 = (row0 < valid_rows).to(Int32)
        a_row_base0 = (
            a_tensor_base
            + Int64(route0) * Int64(a_stride_bytes)
            + Int64(c0_a << Int32(4))
        )

        total_steps = n_chunk * k_slabs
        pin_a = (k_slabs <= Int32(stages)).to(Int32)

        c1_p = Int32(0)
        s1_p = Int32(1)
        if k_slabs == Int32(1):
            c1_p = Int32(1)
            s1_p = Int32(0)

        c2_p = c1_p
        s2_p = s1_p + Int32(1)
        if s2_p == k_slabs:
            s2_p = Int32(0)
            c2_p += Int32(1)

        if wait_dep != Int32(0):
            self._fetch_b_slab_syav(
                bits, tile_n, cta_threads, smem_base, b_tile_base_addr,
                b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy,
            )
            if total_steps > Int32(1):
                self._fetch_b_slab_syav(
                    bits, tile_n, cta_threads,
                    smem_base + Int32(b_stage_bytes),
                    b_tile_base_addr
                    + Int64(c1_p) * b_tile_step_bytes
                    + Int64(s1_p) * b_slab_step_bytes,
                    b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy,
                )
            if cutlass.const_expr(stages == 4):
                if total_steps > Int32(2):
                    self._fetch_b_slab_syav(
                        bits, tile_n, cta_threads,
                        smem_base + Int32(2 * b_stage_bytes),
                        b_tile_base_addr
                        + Int64(c2_p) * b_tile_step_bytes
                        + Int64(s2_p) * b_slab_step_bytes,
                        b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy,
                    )
            cute.arch.cp_async_commit_group()

            if tid == Int32(0):
                st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
                while (st_v & dep_mask) != dep_val:
                    _nanosleep(Int32(self.wait_nanosleep))
                    st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
            cute.arch.sync_threads()

            self._fetch_a_prerot_slab(
                cta_threads, a_base, a_row_base0, a_swz_off0, a_valid0,
                Int64(0), Int32(0), Int32(0), Int32(0),
            )
            cute.arch.cp_async_commit_group()
            if total_steps > Int32(1):
                if pin_a == Int32(0) or c1_p == Int32(0):
                    self._fetch_a_prerot_slab(
                        cta_threads, a_base + Int32(a_slab_bytes),
                        a_row_base0, a_swz_off0, a_valid0,
                        Int64(0), Int32(0), Int32(0), s1_p,
                    )
                cute.arch.cp_async_commit_group()
                if cutlass.const_expr(stages == 4):
                    if total_steps > Int32(2):
                        if pin_a == Int32(0) or c2_p == Int32(0):
                            self._fetch_a_prerot_slab(
                                cta_threads, a_base + Int32(2 * a_slab_bytes),
                                a_row_base0, a_swz_off0, a_valid0,
                                Int64(0), Int32(0), Int32(0), s2_p,
                            )
                        cute.arch.cp_async_commit_group()
                        cute.arch.cp_async_wait_group(2)
                    else:
                        cute.arch.cp_async_wait_group(1)
                else:
                    cute.arch.cp_async_wait_group(1)
            else:
                cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
        else:
            self._fetch_b_slab_syav(
                bits, tile_n, cta_threads, smem_base, b_tile_base_addr,
                b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy,
            )
            self._fetch_a_prerot_slab(
                cta_threads, a_base, a_row_base0, a_swz_off0, a_valid0,
                Int64(0), Int32(0), Int32(0), Int32(0),
            )
            cute.arch.cp_async_commit_group()
            if total_steps > Int32(1):
                self._fetch_b_slab_syav(
                    bits, tile_n, cta_threads,
                    smem_base + Int32(b_stage_bytes),
                    b_tile_base_addr
                    + Int64(c1_p) * b_tile_step_bytes
                    + Int64(s1_p) * b_slab_step_bytes,
                    b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy,
                )
                if pin_a == Int32(0) or c1_p == Int32(0):
                    self._fetch_a_prerot_slab(
                        cta_threads, a_base + Int32(a_slab_bytes),
                        a_row_base0, a_swz_off0, a_valid0,
                        Int64(0), Int32(0), Int32(0), s1_p,
                    )
                cute.arch.cp_async_commit_group()
                if cutlass.const_expr(stages == 4):
                    if total_steps > Int32(2):
                        self._fetch_b_slab_syav(
                            bits, tile_n, cta_threads,
                            smem_base + Int32(2 * b_stage_bytes),
                            b_tile_base_addr
                            + Int64(c2_p) * b_tile_step_bytes
                            + Int64(s2_p) * b_slab_step_bytes,
                            b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy,
                        )
                        if pin_a == Int32(0) or c2_p == Int32(0):
                            self._fetch_a_prerot_slab(
                                cta_threads, a_base + Int32(2 * a_slab_bytes),
                                a_row_base0, a_swz_off0, a_valid0,
                                Int64(0), Int32(0), Int32(0), s2_p,
                            )
                        cute.arch.cp_async_commit_group()
                        cute.arch.cp_async_wait_group(2)
                    else:
                        cute.arch.cp_async_wait_group(1)
                else:
                    cute.arch.cp_async_wait_group(1)
            else:
                cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

        b_stage = Int32(0)
        g = Int32(0)
        next_g = Int32(pref)
        if cutlass.const_expr(stages == 4):
            next_c = c2_p
            next_s = s2_p + Int32(1)
            if next_s == k_slabs:
                next_s = Int32(0)
                next_c += Int32(1)
        else:
            next_c = c1_p
            next_s = s1_p + Int32(1)
            if next_s == k_slabs:
                next_s = Int32(0)
                next_c += Int32(1)

        acc = [
            cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(4 * n_frags)
        ]
        # Computed once on c_idx == 0 and reused verbatim for all tiles in the chunk.
        zacc = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(2)]
        zacc[0].fill(0.0)
        zacc[1].fill(0.0)

        c_idx = Int32(0)
        while c_idx < n_chunk:
            for idx in cutlass.range_constexpr(4 * n_frags):
                acc[idx].fill(0.0)
            compute_zp = (c_idx == Int32(0)).to(Int32)

            s = Int32(0)
            while s < k_slabs:
                if cutlass.const_expr(stages == 4):
                    wr_b_stage = (b_stage + Int32(3)) & Int32(3)
                else:
                    wr_b_stage = b_stage + Int32(2)
                    if wr_b_stage >= Int32(3):
                        wr_b_stage -= Int32(3)

                issued = (next_g < total_steps).to(Int32)
                if issued != Int32(0):
                    self._fetch_b_slab_syav(
                        bits, tile_n, cta_threads,
                        smem_base + wr_b_stage * Int32(b_stage_bytes),
                        b_tile_base_addr
                        + Int64(next_c) * b_tile_step_bytes
                        + Int64(next_s) * b_slab_step_bytes,
                        b_offs, b_valids, tid, lane, use_evict_first, b_l2_policy,
                    )
                    if pin_a == Int32(0) or next_c == Int32(0):
                        self._fetch_a_prerot_slab(
                            cta_threads, a_base + wr_b_stage * Int32(a_slab_bytes),
                            a_row_base0, a_swz_off0, a_valid0,
                            Int64(0), Int32(0), Int32(0), next_s,
                        )
                    cute.arch.cp_async_commit_group()
                    next_g += Int32(1)
                    next_s += Int32(1)
                    if next_s == k_slabs:
                        next_s = Int32(0)
                        next_c += Int32(1)

                a_st = b_stage
                if pin_a != Int32(0):
                    a_st = s
                a_stage_off = a_st * a_stage_stride
                _consume_slab_syav(
                    bits, tile_n, n_frags,
                    smem_base + b_stage * Int32(b_stage_bytes),
                    a_rd_base0 + a_stage_off, a_rd_base1 + a_stage_off,
                    a_sub_stride, warp_row, w_n,
                    w0_b, w1_b, w2_b, o0, o1, cross, k0, k1,
                    acc, zacc, compute_zp,
                )

                if cutlass.const_expr(stages == 4):
                    b_stage = (b_stage + Int32(1)) & Int32(3)
                else:
                    b_stage += Int32(1)
                    if b_stage == Int32(3):
                        b_stage = Int32(0)

                if s + Int32(1) < k_slabs:
                    if issued != Int32(0):
                        cute.arch.cp_async_wait_group(pref - 1)
                        cute.arch.sync_threads()
                    elif cutlass.const_expr(stages == 4):
                        if g + Int32(2) < total_steps:
                            cute.arch.cp_async_wait_group(1)
                            cute.arch.sync_threads()
                        else:
                            cute.arch.cp_async_wait_group(0)
                            cute.arch.sync_threads()
                    else:
                        cute.arch.cp_async_wait_group(0)
                        cute.arch.sync_threads()
                else:
                    z0 = zacc[0][0]
                    z1 = zacc[1][0]
                    for jj in cutlass.range_constexpr(n_frags):
                        acc[jj * 4 + 0][0] = acc[jj * 4 + 0][0] + z0
                        acc[jj * 4 + 1][0] = acc[jj * 4 + 1][0] + z1
                        acc[jj * 4 + 2][0] = acc[jj * 4 + 2][0] + z0
                        acc[jj * 4 + 3][0] = acc[jj * 4 + 3][0] + z1
                    self._epilogue_store_disjoint(
                        fold_off,
                        c_tensor_base,
                        c_stride_elem,
                        acc,
                        global_scale_f32,
                        output_n_tile_start + c_idx,
                        route_lane,
                        valid_rows,
                        smem_base,
                        tid,
                        warp_row,
                        w_n,
                        lane,
                        row_scales_addr + Int64(c_idx) * Int64(128),
                    )
                    if c_idx + Int32(1) < n_chunk:
                        if issued != Int32(0):
                            cute.arch.cp_async_wait_group(pref - 1)
                            cute.arch.sync_threads()
                        elif cutlass.const_expr(stages == 4):
                            if g + Int32(2) < total_steps:
                                cute.arch.cp_async_wait_group(1)
                                cute.arch.sync_threads()
                            else:
                                cute.arch.cp_async_wait_group(0)
                                cute.arch.sync_threads()
                        else:
                            cute.arch.cp_async_wait_group(0)
                            cute.arch.sync_threads()

                g += Int32(1)
                s += Int32(1)
            c_idx += Int32(1)
