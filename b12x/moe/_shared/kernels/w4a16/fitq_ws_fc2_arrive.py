"""Arrive-finalize FC2 for the warp-specialized routed-MoE kernels: the exact
top-k weighted sum runs inside FC2 instead of a separate top-k sum kernel.

Every FC2 tile stores its FP16 rows (the oracle's materialization, kept in L2)
and then counts one arrival per (token, N tile) at a workspace counter that FC1
set to ``top_k - valid routes``. The tile that brings a counter to ``top_k``
holds the token's last route for that N tile: its consumer warps run the exact
``r = 0..top_k-1`` FP32 sum of ``(H128(fc2[r]) * svh[e_r]) * wt[r]`` (the
oracle's order and operations, invalid routes adding zero terms) and write the
output, while the producer keeps streaming the next tiles' weights. Tiles are
claimed column-slice-major so the live FP16 rows of one slice stay in L2 next
to ``activated``; nothing waits grid-wide. Release/acquire: the tile's stores
precede a CTA barrier, the arriving thread's ``fence.acq_rel.gpu`` and an
``acq_rel`` atomic; the finalizing warps read the rows with coherent
``ld.relaxed.gpu`` loads after the acquiring atomic and a CTA barrier, and drop
their L2 lines afterwards (no DRAM write-back of dead rows).
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Float32, Int32, Int64, T, Uint32, dsl_user_op

from b12x._lib.intrinsics import (
    atomic_add_shared_i32,
    create_l2_evict_first_policy,
    f16x2_to_f32x2,
    get_ptr_as_int64,
    ld_global_nc_u32,
    ld_shared_f32,
    ld_shared_i32_relaxed,
    pack_f32x2_to_f16x2,
    st_global_v2_u32_l2hint,
    st_global_v4_u32,
    st_shared_i32,
)

from .exlr8 import _popc_u32
from .fitq_ws_a8 import _st_global_v4_f32_l2hint
from .kernel import (
    _lane_bit_sign_f32,
    _ld_global_nc_i32_pred,
    _ld_global_nc_v2_u32_pred,
    _pack_f32x2_to_bf16x2_exact,
    _vote_ballot_u32,
)
from .mixed_trellis_ws import (
    _BARRIER_BYTES,
    _CLAIM_SLOTS,
    _TILE_STAGES,
    _atom_add_acq_rel_gpu,
    _atom_add_relaxed_gpu,
    _consumer_bar_sync,
    _consumer_bar_sync_128,
    _mbar_arrive,
    _mbar_wait,
    _producer_bar_sync,
    _st_relaxed_gpu_u32,
    _TILE_HEADER_WORDS,
)

# Workspace words of the arrive-finalize FC2 (ws_fc1 uses words 0..1): the FC2
# tile claim counter, then one arrival counter per (token, FC2 N tile).
_WS_FC2_CLAIM_OFF = 8
_WS_FC2_ARRIVE_OFF = 64
_WS_FC2_MAX_SLICES = 16


def fc2_arrive_workspace_words(size_m: int, hidden_size: int, tile_fc2: int) -> int:
    """Workspace words the arrive-finalize FC2 needs at capacity ``size_m``."""
    return _WS_FC2_ARRIVE_OFF + int(size_m) * (int(hidden_size) // int(tile_fc2))


@dsl_user_op
def _fence_acq_rel_gpu(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "fence.acq_rel.gpu;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_relaxed_gpu_v2_u32_l2hint_pred(
    addr: Int64, pred: Int32, policy: Int64, *, loc=None, ip=None
) -> tuple[Uint32, Uint32]:
    """Coherent (L2) 64-bit load of data other CTAs wrote in this launch; 0 when ``pred`` is 0."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Int32(pred).ir_value(loc=loc, ip=ip),
            Int64(policy).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .pred p;
            setp.ne.s32 p, $3, 0;
            @p ld.relaxed.gpu.global.L2::cache_hint.v2.u32 {$0, $1}, [$2], $4;
            @!p mov.b32 $0, 0;
            @!p mov.b32 $1, 0;
        }
        """,
        "=r,=r,l,r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _lane_id_volatile(*, loc=None, ip=None) -> Int32:
    """``%laneid`` read the compiler may not hoist: values derived from it are
    recomputed where used instead of staying live across the GEMM loop."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [],
            "mov.u32 $0, %laneid;",
            "=r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _discard_l2_line_pred(addr: Int64, pred: Int32, *, loc=None, ip=None):
    """Drop a dead 128-byte L2 line without writing it back to DRAM."""
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .pred p;
            setp.ne.s32 p, $1, 0;
            @p discard.global.L2 [$0], 128;
        }
        """,
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class FitqWSFc2ArriveMixin:
    """Arrive-finalize FC2 pieces shared by the FITQ warp-specialized A16 kernels.

    The kernel class provides ``ws_tiles``, ``ws_m``, ``ws_n``, ``ws_dynamic``,
    ``top_k``, ``hidden_size``, ``driver`` (its ``_had128_quad_branchless``),
    ``broadcast_svh`` and ``full_rotation_output_bf16``.
    """

    # L2 bytes the FC2 may keep live (activated + one column slice of FP16
    # rows) on GB10's 24 MiB L2.
    AF_L2_BUDGET = 20 * 1024 * 1024
    # Drop each finalized FP16 row's L2 lines (no DRAM write-back of dead rows).
    AF_DISCARD = True
    # Routes whose loads the finalize keeps in flight together (the largest of
    # this, 2 and 1 that divides top_k).
    AF_LOAD_BATCH = 4

    def _ws_af_configure(self, size_m: int, max_shared_mem: int, smem_bytes: int) -> None:
        """Enable the arrive-finalize FC2 when it fits; ``smem_bytes`` is the FC2
        layout the completion lists follow."""
        driver_size_m = int(size_m)
        tile_fc2 = int(self.ws_tiles[1])
        hidden = int(self.hidden_size)
        inter = int(self.intermediate_size)
        cap_routes = driver_size_m * int(self.top_k)
        fc2_n_tiles = hidden // tile_fc2 if (tile_fc2 > 0 and hidden % tile_fc2 == 0) else 0
        slice_bytes_per_nt = cap_routes * tile_fc2 * 2
        act_bytes = cap_routes * inter * 2
        l2_budget = self.AF_L2_BUDGET
        self.ws_fc2_in_kernel_finalize = False
        self.ws_fc2_nt_group = fc2_n_tiles
        self.ws_fc2_n_slices = 1
        self.ws_fc2_arrive_words = 0
        self._ws_af_list_off = 0
        self._ws_af_smem_bytes = 0
        # The largest route batch (AF_LOAD_BATCH, 2, 1) that divides top_k.
        self._ws_af_batch = next(
            b for b in (self.AF_LOAD_BATCH, 2, 1) if int(self.top_k) % b == 0
        )
        if (
            self.ws_dynamic
            and not self.row_addresses
            and not self.compact_weights
            and int(self.top_k) <= 16
            and tile_fc2 in (128, 256)
            and 1 <= fc2_n_tiles <= _WS_FC2_MAX_SLICES
            and act_bytes + slice_bytes_per_nt <= l2_budget
        ):
            nt_group = max(1, min(fc2_n_tiles, (l2_budget - act_bytes) // max(1, slice_bytes_per_nt)))
            while fc2_n_tiles % nt_group != 0:
                nt_group -= 1
            list_off = (int(smem_bytes) + 15) & ~15
            list_bytes = 4 * (2 + 2 * int(self.ws_m))
            if list_off + list_bytes + 1024 <= int(max_shared_mem):
                self.ws_fc2_in_kernel_finalize = True
                self.ws_fc2_nt_group = nt_group
                self.ws_fc2_n_slices = fc2_n_tiles // nt_group
                self.ws_fc2_arrive_words = fc2_arrive_workspace_words(driver_size_m, hidden, tile_fc2)
                self._ws_af_list_off = list_off
                self._ws_af_smem_bytes = list_off + list_bytes

    def _ws_af_cache_key(self) -> tuple[object, ...]:
        return (
            "fitq_ws_fc2_arrive_v1",
            self.ws_fc2_in_kernel_finalize,
            self.ws_fc2_nt_group,
            self.ws_fc2_arrive_words,
            self.AF_DISCARD,
            self._ws_af_batch,
        )

    @cute.jit
    def _fc2_arrive_init(
        self,
        workspace: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        global_to_combined: cute.Tensor,
        output_flat: cute.Tensor,
        route_num_experts: Int32,
        weight_num_experts: Int32,
        active_m: Int32,
        bidx: Int32,
        tid: Int32,
        gdim: Int32,
        cta_threads: cutlass.Constexpr[int],
    ):
        """Ready the arrive-finalize FC2 of this launch (runs before it, in FC1).

        Clears the FC2 tile claim counter and sets every (token, N tile) arrival
        counter to ``top_k - valid routes``, so the tile bringing it to ``top_k``
        is the token's last. Valid is the top-k sum's own route test. A token
        with no valid route never arrives: its output row is written as zeros
        here (what the sum over ``top_k`` zero terms gives).
        """
        if cutlass.const_expr(self.ws_fc2_in_kernel_finalize):
            if bidx == Int32(0) and tid == Int32(0):
                _st_relaxed_gpu_u32(get_ptr_as_int64(workspace, Int64(_WS_FC2_CLAIM_OFF)), Int32(0))
            topk = self.top_k
            tk = 8 if topk <= 8 else 16
            groups_per_warp = 32 // tk
            n_nt = self.hidden_size // self.ws_tiles[1]
            out_bytes = self.hidden_size * (2 if self.full_rotation_output_bf16 else 4)
            lane = tid & Int32(31)
            r = lane & Int32(tk - 1)
            g = lane // Int32(tk)
            warps = gdim * Int32(cta_threads // 32)
            tok0 = (bidx * Int32(cta_threads // 32) + (tid >> Int32(5))) * Int32(groups_per_warp)
            while tok0 < active_m:
                token = tok0 + g
                live = (token < active_m).to(Int32)
                valid = Int32(0)
                if live != Int32(0) and r < Int32(topk):
                    raw_ex = raw_topk_ids[Int64(token) * Int64(topk) + Int64(r)].to(Int32)
                    in_map = (raw_ex >= Int32(0) and raw_ex < route_num_experts).to(Int32)
                    safe_raw = cutlass.select_(in_map != Int32(0), raw_ex, Int32(0))
                    ex = _ld_global_nc_i32_pred(
                        get_ptr_as_int64(global_to_combined, Int64(safe_raw)), in_map
                    )
                    if in_map != Int32(0) and ex >= Int32(0) and ex < weight_num_experts:
                        valid = Int32(1)
                mask = _vote_ballot_u32(valid)
                n_valid = _popc_u32((mask >> Uint32(g * Int32(tk))) & Uint32((1 << tk) - 1))
                if live != Int32(0):
                    nt = r
                    while nt < Int32(n_nt):
                        _st_relaxed_gpu_u32(
                            get_ptr_as_int64(
                                workspace,
                                Int64(_WS_FC2_ARRIVE_OFF) + Int64(token) * Int64(n_nt) + Int64(nt),
                            ),
                            Int32(topk) - n_valid,
                        )
                        nt += Int32(tk)
                    if n_valid == Int32(0):
                        row = Int64(token) * Int64(out_bytes)
                        c = r
                        while c < Int32(out_bytes // 16):
                            st_global_v4_u32(
                                get_ptr_as_int64(output_flat, Int64(0)) + row + Int64(c) * Int64(16),
                                Uint32(0), Uint32(0), Uint32(0), Uint32(0),
                            )
                            c += Int32(tk)
                tok0 += warps * Int32(groups_per_warp)

    @cute.jit
    def _ws_consumer_bar(self):
        if cutlass.const_expr(self.ws_consumer_threads == 256):
            _consumer_bar_sync()
        else:
            _consumer_bar_sync_128()

    @cute.jit
    def _ws_fc2_arrive(
        self,
        base: Int32,
        hdr: Int32,
        tid: Int32,
        ti: Int32,
        valid: Int32,
        nt: Int32,
        workspace: cute.Tensor,
    ) -> Int32:
        """Count this tile's rows as arrived at their (token, ``nt``) counters
        and list the tokens whose last route this tile was. Returns the list
        length; the list is ``list_base(ti)``."""
        topk = self.top_k
        n_nt = self.hidden_size // self.ws_n
        lst = base + Int32(self._ws_af_list_off)
        par = ti & Int32(1)
        cnt_addr = lst + par * Int32(4)
        list_base = lst + Int32(8) + par * Int32(4 * self.ws_m)
        # Every consumer thread's FP16 stores of the tile precede the releasing
        # fence + atomic below (CTA barrier, then fence.acq_rel.gpu in the
        # arriving thread: cumulative release).
        self._ws_consumer_bar()
        if tid < valid:
            route = ld_shared_i32_relaxed(hdr + Int32(4 * _TILE_HEADER_WORDS) + tid * Int32(4))
            if route >= Int32(0):
                token = route // Int32(topk)
                _fence_acq_rel_gpu()
                old = _atom_add_acq_rel_gpu(
                    get_ptr_as_int64(
                        workspace, Int64(_WS_FC2_ARRIVE_OFF) + Int64(token) * Int64(n_nt) + Int64(nt)
                    ),
                    Int32(1),
                )
                if old == Int32(topk - 1):
                    idx = atomic_add_shared_i32(cnt_addr, Int32(1))
                    st_shared_i32(list_base + idx * Int32(4), token)
        self._ws_consumer_bar()
        n_done = ld_shared_i32_relaxed(cnt_addr)
        if tid == Int32(0):
            # The other parity's list was last read before this tile's first barrier.
            st_shared_i32(lst + (par ^ Int32(1)) * Int32(4), Int32(0))
        return n_done

    @cute.jit
    def _ws_fc2_finalize_unit(
        self,
        token: Int32,
        h128: Int32,
        fc2_buf: cute.Tensor,
        output_flat: cute.Tensor,
        topk_weights: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        global_to_combined: cute.Tensor,
        down_svh: cute.Tensor,
        weight_num_experts: Int32,
        route_num_experts: Int32,
    ):
        """One warp: the exact top-k sum of ``token`` over H128 block ``h128``,
        sum over r = 0..top_k-1 of (H128(fc2[r]) * svh[e_r]) * wt[r], in FP32 in
        route order (the oracle's order and ops; invalid routes add zero terms)."""
        topk = self.top_k
        hidden = self.hidden_size
        # Lane constants are rebuilt per unit so none stays live across the GEMM.
        lane = _lane_id_volatile()
        evict_pol = create_l2_evict_first_policy()
        sg0 = _lane_bit_sign_f32(lane, Int32(1))
        sg1 = _lane_bit_sign_f32(lane, Int32(2))
        sg2 = _lane_bit_sign_f32(lane, Int32(4))
        sg3 = _lane_bit_sign_f32(lane, Int32(8))
        sg4 = _lane_bit_sign_f32(lane, Int32(16))
        col0 = h128 * Int32(128) + lane * Int32(4)
        my_valid = Int32(0)
        my_expert = Int32(0)
        my_weight = Float32(0.0)
        if lane < Int32(topk):
            row_l = Int64(token) * Int64(topk) + Int64(lane)
            raw_ex = raw_topk_ids[row_l].to(Int32)
            in_map = (raw_ex >= Int32(0) and raw_ex < route_num_experts).to(Int32)
            safe_raw = cutlass.select_(in_map != Int32(0), raw_ex, Int32(0))
            ex = _ld_global_nc_i32_pred(
                get_ptr_as_int64(global_to_combined, Int64(safe_raw)), in_map
            )
            if in_map == Int32(0):
                ex = Int32(-1)
            if ex >= Int32(0) and ex < weight_num_experts:
                my_valid = Int32(1)
                my_expert = ex
                my_weight = topk_weights[row_l].to(Float32)
        valid_mask = _vote_ballot_u32(my_valid)

        # Routes go in order, ``batch`` at a time: a batch's loads are issued
        # together (one L2 latency per batch) and then added in route order. The
        # batch loop stays a loop so the unit's registers fit beside the GEMM's.
        acc0 = Float32(0.0)
        acc1 = Float32(0.0)
        acc2 = Float32(0.0)
        acc3 = Float32(0.0)
        batch = self._ws_af_batch
        r0 = Int32(0)
        while r0 < Int32(topk):
            rows = []
            for i in cutlass.range_constexpr(batch):
                r = r0 + Int32(i)
                v_r = Int32((valid_mask >> Uint32(r)) & Uint32(1))
                row_r = (Int64(token) * Int64(topk) + Int64(r)) * Int64(hidden) + Int64(col0)
                p01, p23 = _ld_relaxed_gpu_v2_u32_l2hint_pred(
                    get_ptr_as_int64(fc2_buf, row_r), v_r, evict_pol
                )
                if cutlass.const_expr(self.broadcast_svh):
                    s_r = Int64(col0)
                else:
                    ex_r = cute.arch.shuffle_sync(my_expert, r)
                    s_r = Int64(ex_r) * Int64(hidden) + Int64(col0)
                sp01, sp23 = _ld_global_nc_v2_u32_pred(get_ptr_as_int64(down_svh, s_r), v_r)
                w_r = cute.arch.shuffle_sync(my_weight, r)
                rows.append((p01, p23, sp01, sp23, w_r))
            for p01, p23, sp01, sp23, w_r in rows:
                v0, v1 = f16x2_to_f32x2(p01)
                v2, v3 = f16x2_to_f32x2(p23)
                h0, h1, h2, h3 = self.driver._had128_quad_branchless(
                    v0, v1, v2, v3, sg0, sg1, sg2, sg3, sg4
                )
                s0, s1 = f16x2_to_f32x2(sp01)
                s2, s3 = f16x2_to_f32x2(sp23)
                acc0 = acc0 + (h0 * s0) * w_r
                acc1 = acc1 + (h1 * s1) * w_r
                acc2 = acc2 + (h2 * s2) * w_r
                acc3 = acc3 + (h3 * s3) * w_r
            r0 += Int32(batch)

        if cutlass.const_expr(self.AF_DISCARD):
            # The FP16 rows of this unit are dead (every lane's loads were consumed
            # by the H128 shuffles above): drop their L2 lines without write-back.
            # Every line offset is a multiple of 128 bytes (H128 blocks of FP16
            # rows whose length is a multiple of 128), so the lines are whole
            # 128-byte lines exactly when the buffer is 128-byte aligned; any other
            # buffer keeps its lines (discard.global.L2 needs aligned addresses, and
            # a rounded-down line could hold live rows).
            fc2_aligned = (
                (get_ptr_as_int64(fc2_buf, Int64(0)) & Int64(127)) == Int64(0)
            ).to(Int32)
            for i in cutlass.range_constexpr((2 * topk + 31) // 32):
                li = lane + Int32(32 * i)
                r_d = li >> Int32(1)
                v_d = Int32(0)
                if li < Int32(2 * topk):
                    v_d = Int32((valid_mask >> Uint32(r_d)) & Uint32(1)) & fc2_aligned
                line = (
                    (Int64(token) * Int64(topk) + Int64(r_d)) * Int64(hidden)
                    + Int64(h128 * Int32(128))
                    + Int64((li & Int32(1)) * Int32(64))
                )
                _discard_l2_line_pred(get_ptr_as_int64(fc2_buf, line), v_d)

        out_base = Int64(token) * Int64(hidden) + Int64(col0)
        if cutlass.const_expr(self.full_rotation_output_bf16):
            st_global_v2_u32_l2hint(
                get_ptr_as_int64(output_flat, out_base),
                _pack_f32x2_to_bf16x2_exact(acc0, acc1),
                _pack_f32x2_to_bf16x2_exact(acc2, acc3),
                evict_pol,
            )
        else:
            _st_global_v4_f32_l2hint(
                get_ptr_as_int64(output_flat, out_base),
                acc0, acc1, acc2, acc3,
                evict_pol,
            )

    @cute.jit
    def _ws_fc2_finalize_list(
        self,
        n_done: Int32,
        list_ti: Int32,
        nt: Int32,
        base: Int32,
        tid: Int32,
        fc2_buf: cute.Tensor,
        output_flat: cute.Tensor,
        topk_weights: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        global_to_combined: cute.Tensor,
        down_svh: cute.Tensor,
        weight_num_experts: Int32,
        route_num_experts: Int32,
    ):
        """The consumer warps split the listed tokens' H128 units of N tile ``nt``."""
        per = self.ws_n // 128
        list_base = (
            base + Int32(self._ws_af_list_off + 8) + (list_ti & Int32(1)) * Int32(4 * self.ws_m)
        )
        u = tid >> Int32(5)
        while u < n_done * Int32(per):
            tok_i = u // Int32(per)
            token = ld_shared_i32_relaxed(list_base + tok_i * Int32(4))
            self._ws_fc2_finalize_unit(
                token, nt * Int32(per) + (u - tok_i * Int32(per)),
                fc2_buf, output_flat, topk_weights, raw_topk_ids, global_to_combined,
                down_svh, weight_num_experts, route_num_experts,
            )
            u += Int32(self.ws_consumer_warps)

    @cute.jit
    def _ws_next_claim_fc2_af(
        self,
        j: Int32,
        nclaimed: Int32,
        route_blocks: Int32,
        nt_group: cutlass.Constexpr[int],
        n_tiles_full: Int32,
        claim_base: Int32,
        counter_addr: Int64,
        ptid: Int32,
        block_expert_ids: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_fc2_experts: Int32,
        tier1_fc2_experts: Int32,
    ):
        """Claim the next FC2 tile in column-slice-major order: slice ``s`` covers
        N tiles ``s * nt_group ..``; inside a slice, route blocks alternate from
        both ends (bidirectional claims) with the slice's N tiles adjacent.
        Returns the tile index ``rb * n_tiles + nt`` (``route_blocks * n_tiles``
        when done)."""
        meta = (
            n_tiles_full, block_expert_ids, descriptor_map,
            tier0_num_experts, tier1_num_experts,
            tier0_fc2_experts, tier1_fc2_experts,
            tier0_fc2_experts, tier1_fc2_experts,
        )
        slice_total = route_blocks * Int32(nt_group)
        claim_total = route_blocks * n_tiles_full
        slot = claim_base + (j % Int32(_CLAIM_SLOTS)) * Int32(4)
        if j >= nclaimed:
            if ptid == Int32(0):
                c = claim_total
                found = Int32(0)
                raw_k = _atom_add_relaxed_gpu(counter_addr, Int32(1))
                while found == Int32(0):
                    if raw_k >= claim_total:
                        c = claim_total
                        found = Int32(1)
                    else:
                        s_idx = raw_k // slice_total
                        rem = raw_k - s_idx * slice_total
                        if cutlass.const_expr(self.ws_bidir_claim):
                            raw_rb = rem // Int32(nt_group)
                            c_nt_loc = rem - raw_rb * Int32(nt_group)
                            half_rb = raw_rb >> Int32(1)
                            c_rb = cutlass.select_(
                                (raw_rb & Int32(1)) == Int32(0),
                                half_rb,
                                route_blocks - Int32(1) - half_rb,
                            )
                        else:
                            c_rb = rem // Int32(nt_group)
                            c_nt_loc = rem - c_rb * Int32(nt_group)
                        c_full = c_rb * n_tiles_full + s_idx * Int32(nt_group) + c_nt_loc
                        _rb, _nt, _comb, c_tier, _loc = self._ws_tile_meta(False, c_full, *meta)
                        if c_tier >= Int32(0):
                            c = c_full
                            found = Int32(1)
                        else:
                            raw_k = _atom_add_relaxed_gpu(counter_addr, Int32(1))
                st_shared_i32(slot, c)
            _producer_bar_sync()
            nclaimed = j + Int32(1)
        t_full = ld_shared_i32_relaxed(slot)
        j += Int32(1)
        rb = Int32(0)
        nt = Int32(0)
        combined = Int32(0)
        tier = Int32(-1)
        local = Int32(0)
        if t_full < claim_total:
            rb, nt, combined, tier, local = self._ws_tile_meta(False, t_full, *meta)
        return j, nclaimed, t_full, rb, nt, combined, tier, local

    @cute.jit
    def _ws_transpose_4_f16x2(self, w, b0: Int32, b1: Int32):
        t0 = cute.arch.shuffle_sync_bfly(cutlass.select_(b1 != Int32(0), w[0], w[2]), offset=2)
        t1 = cute.arch.shuffle_sync_bfly(cutlass.select_(b1 != Int32(0), w[1], w[3]), offset=2)
        w[2] = cutlass.select_(b1 != Int32(0), w[2], t0)
        w[3] = cutlass.select_(b1 != Int32(0), w[3], t1)
        w[0] = cutlass.select_(b1 != Int32(0), t0, w[0])
        w[1] = cutlass.select_(b1 != Int32(0), t1, w[1])
        t0 = cute.arch.shuffle_sync_bfly(cutlass.select_(b0 != Int32(0), w[0], w[1]), offset=1)
        t1 = cute.arch.shuffle_sync_bfly(cutlass.select_(b0 != Int32(0), w[2], w[3]), offset=1)
        w[1] = cutlass.select_(b0 != Int32(0), w[1], t0)
        w[3] = cutlass.select_(b0 != Int32(0), w[3], t1)
        w[0] = cutlass.select_(b0 != Int32(0), t0, w[0])
        w[2] = cutlass.select_(b0 != Int32(0), t1, w[2])
        return w

    @cute.jit
    def _ws_store_fc2_rows(
        self,
        active: cutlass.Constexpr,
        acc,
        tid: Int32,
        hdr: Int32,
        nt: Int32,
        valid: Int32,
        scale: Float32,
        fc2_buf: cute.Tensor,
        row_scales: Int64,
    ):
        """Exact FP16 store of the tile's rows to ``fc2[route, nt * N + col]`` (kept in L2)."""
        # The lane is re-read per tile so the row-scale offsets are not hoisted
        # out of the tile loop (they would stay live across the K loop).
        lane = _lane_id_volatile()
        cw = tid >> Int32(5)
        q = lane & Int32(3)
        b0 = q & Int32(1)
        b1 = q >> Int32(1)
        mb_count = self.ws_mb
        col = nt * Int32(self.ws_n) + cw * Int32(32) + Int32(8) * q
        sc_base = cw * Int32(32) + Int32(2) * q
        fitq_sc = []
        for w_idx in cutlass.range_constexpr(4):
            rs0, rs1 = f16x2_to_f32x2(
                ld_global_nc_u32(row_scales + (sc_base + Int32(8 * w_idx)).to(Int64) * Int64(2))
            )
            fitq_sc.append((rs0 * scale, rs1 * scale))
        for mb in cutlass.range_constexpr(active):
            for rh in cutlass.range_constexpr(2):
                if cutlass.const_expr(rh == 0) or Int32(16 * mb + 8 * rh) < valid:
                    row = Int32(16 * mb + 8 * rh) + (lane >> Int32(2))
                    w = []
                    for jj in cutlass.range_constexpr(2):
                        for h in cutlass.range_constexpr(2):
                            o0 = (((0 * mb_count + mb) * 2 + jj) * 2 + h) * 4 + 2 * rh
                            o1 = (((1 * mb_count + mb) * 2 + jj) * 2 + h) * 4 + 2 * rh
                            v0 = acc[o0][0] + acc[o1][0]
                            v1 = acc[o0 + 1][0] + acc[o1 + 1][0]
                            sc0, sc1 = fitq_sc[2 * jj + h]
                            w.append(Int32(pack_f32x2_to_f16x2(v0 * sc0, v1 * sc1)))
                    w = self._ws_transpose_4_f16x2(w, b0, b1)
                    if row < valid:
                        route = ld_shared_i32_relaxed(
                            hdr + Int32(4 * _TILE_HEADER_WORDS) + row * Int32(4)
                        )
                        out_ptr = get_ptr_as_int64(
                            fc2_buf, Int64(route) * Int64(self.hidden_size) + Int64(col)
                        )
                        st_global_v4_u32(
                            out_ptr, Uint32(w[0]), Uint32(w[1]), Uint32(w[2]), Uint32(w[3])
                        )

    @cute.jit
    def _ws_consumer_fc2_af(
        self,
        base: Int32,
        tid: Int32,
        lut_addr: Int64,
        fc2_buf: cute.Tensor,
        output_flat: cute.Tensor,
        topk_weights: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        global_to_combined: cute.Tensor,
        down_svh: cute.Tensor,
        weight_num_experts: Int32,
        route_num_experts: Int32,
        workspace: cute.Tensor,
    ):
        """Per tile: the K loop (``_ws_af_kloop``), the FP16 row stores, the
        tile's arrivals, the slot release (the producer refills it while the
        warps finalize), then the tokens this tile completed."""
        n_acc = 2 * self.ws_mb * 2 * 2 * 4
        acc = [cute.make_rmem_tensor((1,), Float32) for _ in range(n_acc)]
        zacc = None
        if cutlass.const_expr(self.ws_syav):
            z_regs = 2 if self.ws_consumer_warps >= 2 * self.ws_mb else 4
            zacc = [cute.make_rmem_tensor((1,), Float32) for _ in range(z_regs)]
        step = Int32(0)
        blk = Int32(0)
        ti = Int32(0)
        done = Int32(0)
        while done == Int32(0):
            slot = ti % Int32(_TILE_STAGES)
            _mbar_wait(
                base + Int32(self.ws_bar_t_full) + slot * Int32(_BARRIER_BYTES),
                (ti // Int32(_TILE_STAGES)) & Int32(1),
            )
            hdr = base + Int32(self.ws_tile_off) + slot * Int32(self.ws_tile_slot)
            valid = ld_shared_i32_relaxed(hdr)
            if valid < Int32(0):
                done = Int32(1)
            else:
                nt = ld_shared_i32_relaxed(hdr + Int32(8))
                tier = ld_shared_i32_relaxed(hdr + Int32(12))
                scale = ld_shared_f32(hdr + Int32(16))
                row_scales = self._ws_header_row_scales(hdr)
                for i in cutlass.range_constexpr(n_acc):
                    acc[i][0] = Float32(0.0)
                occupied = (valid + Int32(15)) // Int32(16)
                if occupied < Int32(1):
                    occupied = Int32(1)
                if occupied > Int32(self.ws_mb):
                    occupied = Int32(self.ws_mb)
                for active in cutlass.range_constexpr(1, self.ws_mb + 1):
                    if occupied == Int32(active):
                        if tier == Int32(0):
                            step, blk = self._ws_af_kloop(
                                0, active, acc, zacc, base, lut_addr, tid, step, blk, ti
                            )
                        else:
                            step, blk = self._ws_af_kloop(
                                1, active, acc, zacc, base, lut_addr, tid, step, blk, ti
                            )
                        self._ws_store_fc2_rows(
                            active, acc, tid, hdr, nt, valid, scale, fc2_buf, row_scales,
                        )
                n_done = self._ws_fc2_arrive(base, hdr, tid, ti, valid, nt, workspace)
                _mbar_arrive(base + Int32(self.ws_bar_t_empty) + slot * Int32(_BARRIER_BYTES))
                self._ws_fc2_finalize_list(
                    n_done, ti, nt, base, tid, fc2_buf, output_flat, topk_weights,
                    raw_topk_ids, global_to_combined, down_svh, weight_num_experts,
                    route_num_experts,
                )
                ti += Int32(1)
