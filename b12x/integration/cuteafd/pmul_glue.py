"""E=896-safe device-driven grouping fused with FP8 K32 hidden-side ingress for
native Kimi EXLR8-v4 PMUL1x-F16 K1.5.

Launches 256 threads (8 warps) per CTA, NEVER 1024 threads. CTA 0 builds stable
ascending-expert / ascending-route groups via a cooperative strided scan over
``expert_domain = 1024`` (``s_counts[8, 1024]`` = 32 KiB + ``prefix[1024]`` =
4 KiB + ``s_warp_bad[8]`` + ``valid[1]`` = ~36 KiB << 99 KiB SMEM). All other
CTAs decode FP8 E4M3 + UE8M0-K32 input rows and apply ``signs_in`` + Sylvester
H128 once per token into rotated FP16 ``activation[rows, 3584]``. When launched
with ``cta_limit == 1`` (single-CTA grid ``gridDimX == 1``), CTA 0 completes
packing, executes ``sync_threads()``, and then runs ingress with a 1-CTA stride.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Int32, Int64, Uint32
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm
from cuda.bindings import driver as cuda

from ._common import Operand, Scalar, compile_program
from .exlr8_glue import (
    _e4m3x4_scaled,
    _f32x2_to_f16x2,
)
from .pmul_contract import (
    EXPERTS,
    EXPERT_DOMAIN,
    GROUP_THREADS,
    HIDDEN,
    INGRESS_WARPS,
    INPUT_ROW_BYTES,
    K_BLOCKS,
    TOP_K,
    Role,
    Schedule,
    geometry as contract_geometry,
    operand_specs,
    programs as contract_programs,
    scalars as contract_scalars,
)
from b12x._lib.intrinsics import ld_global_nc_u32, shared_ptr_to_u32, st_global_v2_u32
from b12x.moe._shared.kernels.w4a8_trellis_decode import _w4a8_had128_quad
from b12x.moe._shared.kernels.w4a16.exlr8 import signed_byte
from b12x.moe._shared.kernels.w4a16.exlr8_grouped import ballot_sync_u32


@dsl_user_op
def _warp_match_count_rank_leader(val: Int32, *, loc=None, ip=None):
    """Return ``(count, rank, leader_lane)`` for matching ``val`` across the warp."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32()]),
        [Int32(val).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 mask, lane, lower, rev;
            mov.u32 lane, %laneid;
            shl.b32 lower, 1, lane;
            sub.u32 lower, lower, 1;
            match.any.sync.b32 mask, $3, 0xffffffff;
            popc.b32 $0, mask;
            and.b32 lower, mask, lower;
            popc.b32 $1, lower;
            brev.b32 rev, mask;
            clz.b32 $2, rev;
        }
        """,
        "=r,=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
    )


@dsl_user_op
def _atomic_add_shared_i32(smem_addr: Int32, val: Int32, *, loc=None, ip=None) -> Int32:
    """Atomic fetch-add on a 32-bit shared-memory slot (returns old value)."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(smem_addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
            "atom.shared.add.u32 $0, [$1], $2;",
            "=r,r,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_shared_v4_zero(smem_addr: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 z; mov.b32 z, 0; st.shared.v4.b32 [$0], {z, z, z, z}; }",
        "r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_v4_i32(smem_addr: Int32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_shared_v4_i32(
    smem_addr: Int32, v0: Int32, v1: Int32, v2: Int32, v3: Int32, *, loc=None, ip=None
):
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int32(v0).ir_value(loc=loc, ip=ip),
            Int32(v1).ir_value(loc=loc, ip=ip),
            Int32(v2).ir_value(loc=loc, ip=ip),
            Int32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_v4_neg1(gmem_addr: Int64, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(gmem_addr).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 m; mov.b32 m, 0xffffffff; st.global.v4.b32 [$0], {m, m, m, m}; }",
        "l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _shfl_up_i32(val: Int32, delta: cutlass.Constexpr, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(val).ir_value(loc=loc, ip=ip)],
            f"shfl.sync.up.b32 $0, $1, {int(delta)}, 0x0, 0xffffffff;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_xor_i32(val: Int32, mask: cutlass.Constexpr, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(val).ir_value(loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {int(mask)}, 0x1f, 0xffffffff;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _popc_u32(val: Uint32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(val).ir_value(loc=loc, ip=ip)],
            "popc.b32 $0, $1;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _clz_u32(val: Uint32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(val).ir_value(loc=loc, ip=ip)],
            "clz.b32 $0, $1;",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ctz_u32(val: Uint32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(val).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 rev; brev.b32 rev, $1; clz.b32 $0, rev; }",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )

_TORCH_DTYPE = {
    "uint8": torch.uint8,
    "int8": torch.int8,
    "int32": torch.int32,
    "int64": torch.int64,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


class _PmulGroup:
    """E=896-safe 8-warp grouping + FP8 K32 -> rotated F16 ingress."""

    CODE_VERSION = 6

    def __init__(self, role: Role | str, schedule: Schedule | str):
        self.role = Role(role)
        self.schedule = Schedule(schedule)
        g = contract_geometry(self.role, self.schedule)
        self.experts = int(g["experts"])
        self.expert_domain = EXPERT_DOMAIN  # 1024
        self.scan_steps = self.expert_domain.bit_length() - 1  # 10
        self.top_k = int(g["top_k"])
        self.max_rows = int(g["max_rows"])
        self.max_groups = int(g["max_groups"])
        self.group_rows = int(g["group_rows"])
        self.hidden = int(g["hidden"])
        self.blocks = K_BLOCKS
        self.row_bytes = INPUT_ROW_BYTES
        self.row_addresses = bool(g["row_addresses"])

    @cute.jit
    def __call__(
        self,
        ids: cute.Pointer,
        x: cute.Pointer,
        signs_in: cute.Pointer,
        group_expert: cute.Pointer,
        route_slots: cute.Pointer,
        group_count: cute.Pointer,
        activation: cute.Pointer,
        rows: Int32,
        cta_limit: Int32,
        stream: cuda.CUstream,
    ):
        if rows > Int32(0) and rows <= Int32(self.max_rows) and cta_limit > Int32(0):
            ingress = (
                rows * Int32(self.blocks) + Int32(INGRESS_WARPS - 1)
            ) // Int32(INGRESS_WARPS)
            grid_x = min(Int32(1) + ingress, cta_limit)
            self.kernel(
                ids, x, signs_in, group_expert, route_slots, group_count, activation, rows
            ).launch(
                grid=(grid_x, 1, 1),
                block=(GROUP_THREADS, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        ids: cute.Pointer,
        x: cute.Pointer,
        signs_in: cute.Pointer,
        group_expert: cute.Pointer,
        route_slots: cute.Pointer,
        group_count: cute.Pointer,
        activation: cute.Pointer,
        rows: Int32,
    ):
        smem = utils.SmemAllocator()
        # 32 KiB s_counts + 128 B small scratch (32.1 KiB -> fits 3 CTAs/SM on SM121!)
        s_counts = smem.allocate_tensor(
            Int32, cute.make_layout(8 * self.expert_domain), byte_alignment=16
        )
        s_warp_tot = smem.allocate_tensor(Int32, cute.make_layout(8), byte_alignment=16)
        s_warp_bad = smem.allocate_tensor(Int32, cute.make_layout(8), byte_alignment=16)
        s_small = smem.allocate_tensor(Int32, cute.make_layout(64), byte_alignment=16)
        bid = Int32(cute.arch.block_idx()[0])
        gdim = Int32(cute.arch.grid_dim()[0])
        if bid == Int32(0):
            self.pack(
                ids, group_expert, route_slots, group_count,
                s_counts, s_warp_tot, s_warp_bad, s_small, rows,
            )
            if gdim == Int32(1):
                cute.arch.sync_threads()
        if bid > Int32(0) or gdim == Int32(1):
            ingress_bid = bid - Int32(1) if bid > Int32(0) else Int32(0)
            ingress_grid = gdim - Int32(1) if gdim > Int32(1) else Int32(1)
            self.ingress(x, signs_in, activation, rows, ingress_bid, ingress_grid)

    @cute.jit
    def ingress(
        self,
        x: cute.Pointer,
        signs_in: cute.Pointer,
        activation: cute.Pointer,
        rows: Int32,
        ingress_bid: Int32,
        ingress_grid: Int32,
    ):
        """activation[row, block] = F16(H128(dequant_fp8k32(x[row, block]) * signs_in))."""
        thread = Int32(cute.arch.thread_idx()[0])
        lane, warp = thread & Int32(31), thread >> Int32(5)
        task = ingress_bid * Int32(INGRESS_WARPS) + warp
        step = ingress_grid * Int32(INGRESS_WARPS)
        source = Int64(x.toint())
        out = Int64(activation.toint())
        signs_addr = Int64(signs_in.toint())
        while task < rows * Int32(self.blocks):
            row, block = task // Int32(self.blocks), task % Int32(self.blocks)
            col = block * Int32(128) + lane * Int32(4)
            row_base = source + row.to(Int64) * Int64(self.row_bytes)
            if cutlass.const_expr(self.row_addresses):
                row_base = cute.make_ptr(
                    Int64, source, cute.AddressSpace.gmem, assumed_align=8
                )[row]
            packed = ld_global_nc_u32(row_base + col.to(Int64))
            scales = ld_global_nc_u32(
                row_base + Int64(HIDDEN) + (block * Int32(4)).to(Int64)
            )
            s = (
                (scales >> ((lane >> Int32(3)) * Int32(8)).to(Uint32)) & Uint32(0xFF)
            ).to(Int32)
            bits = Uint32(s) << Uint32(23)
            if s == Int32(0):
                bits = Uint32(0x00400000)
            if s == Int32(255):
                bits = Uint32(0x7FFFFFFF)
            v0, v1, v2, v3 = _e4m3x4_scaled(packed, bits)
            signs = ld_global_nc_u32(signs_addr + col.to(Int64))
            h0, h1, h2, h3 = _w4a8_had128_quad(
                v0 * signed_byte(signs, 0),
                v1 * signed_byte(signs, 1),
                v2 * signed_byte(signs, 2),
                v3 * signed_byte(signs, 3),
                lane,
            )
            st_global_v2_u32(
                out + (row.to(Int64) * Int64(HIDDEN) + col.to(Int64)) * Int64(2),
                _f32x2_to_f16x2(h0, h1),
                _f32x2_to_f16x2(h2, h3),
            )
            task += step

    @cute.jit
    def _pack_small_warp(
        self,
        ids: cute.Pointer,
        group_expert: cute.Pointer,
        route_slots: cute.Pointer,
        group_count: cute.Pointer,
        s_small: cute.Tensor,
        s_warp_tot: cute.Tensor,
        routes: Int32,
        tid: Int32,
        lane: Int32,
        warp: Int32,
    ):
        """Zero-waste single-warp register bitonic sort for routes <= min(32, group_rows).

        Guarantees every distinct expert has cnt <= group_rows (exactly 1 group per
        expert), avoids 32 KiB SMEM zeroing and 1024-expert scanning, and emits
        coalesced route_slots writes in a single pass with 1 CTA barrier.
        """
        if warp == Int32(0):
            bad = Int32(0)
            key = Int32(0x7FFFFFFF)
            if lane < routes:
                eid = ids[lane]
                if eid < Int32(0) or eid >= Int32(EXPERTS):
                    bad = Int32(1)
                else:
                    key = (eid << Int32(5)) | lane
            if ballot_sync_u32(bad) != Uint32(0):
                if lane == Int32(0):
                    group_count[0] = Int32(-1)
                    s_warp_tot[0] = Int32(-1)
            else:
                # 32-lane stable ascending bitonic sort on key = (eid << 5) | orig_r.
                for stage in cutlass.range_constexpr(5):
                    k = 1 << (stage + 1)
                    asc = ((lane & Int32(k)) == Int32(0)).to(Int32)
                    for step_i in cutlass.range_constexpr(stage + 1):
                        j = 1 << (stage - step_i)
                        partner = _shfl_xor_i32(key, j)
                        upper = ((lane & Int32(j)) != Int32(0)).to(Int32)
                        lo_v = key if key < partner else partner
                        hi_v = key if key > partner else partner
                        key = lo_v if asc != upper else hi_v

                e_cur = key >> Int32(5)
                orig_r = key & Int32(31)
                e_prev = _shfl_up_i32(e_cur, 1)
                is_head = Int32(0)
                if lane < routes:
                    if lane == Int32(0) or e_cur != e_prev:
                        is_head = Int32(1)
                head_mask = ballot_sync_u32(is_head)
                total = _popc_u32(head_mask)
                if lane == Int32(0):
                    group_count[0] = total
                    s_warp_tot[0] = total
                if lane < routes:
                    s_small[Int32(32) + lane] = orig_r
                if is_head != Int32(0):
                    lo_mask = Uint32(0xFFFFFFFF) >> (Int32(31) - lane).to(Uint32)
                    incl = head_mask & lo_mask
                    g = _popc_u32(incl) - Int32(1)
                    upper_mask = head_mask & (Uint32(0xFFFFFFFF) ^ lo_mask)
                    next_h = _ctz_u32(upper_mask) if upper_mask != Uint32(0) else routes
                    glen = next_h - lane
                    group_expert[g] = e_cur
                    s_small[g] = (lane << Int32(16)) | glen
        cute.arch.sync_threads()

        total = s_warp_tot[0]
        if total > Int32(0):
            n_slots = total * Int32(self.group_rows)
            idx = tid
            while idx < n_slots:
                g = idx // Int32(self.group_rows)
                p = idx % Int32(self.group_rows)
                meta = s_small[g]
                start = meta >> Int32(16)
                glen = meta & Int32(0xFFFF)
                route_slots[idx] = s_small[Int32(32) + start + p] if p < glen else Int32(-1)
                idx += Int32(GROUP_THREADS)

    @cute.jit
    def pack(
        self,
        ids: cute.Pointer,
        group_expert: cute.Pointer,
        route_slots: cute.Pointer,
        group_count: cute.Pointer,
        s_counts: cute.Tensor,
        s_warp_tot: cute.Tensor,
        s_warp_bad: cute.Tensor,
        s_small: cute.Tensor,
        rows: Int32,
    ):
        """Race-free 8-warp cooperative grouping over E=896 (domain 1024)."""
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        routes = rows * Int32(TOP_K)
        small_limit = 16 if self.group_rows == 16 else 32

        if routes <= Int32(small_limit):
            self._pack_small_warp(
                ids, group_expert, route_slots, group_count, s_small, s_warp_tot,
                routes, tid, lane, warp,
            )
        else:
            s_counts_addr = shared_ptr_to_u32(s_counts.iterator)
            ids_addr = Int64(ids.toint())
            rs_addr = Int64(route_slots.toint())

            # Phase 1: vectorized 16B zero of s_counts[8, 1024] (8 stores/thread).
            for i in cutlass.range_constexpr(8):
                _st_shared_v4_zero(s_counts_addr + (Int32(i * GROUP_THREADS) + tid) * Int32(16))
            if tid < Int32(8):
                s_warp_bad[tid] = Int32(0)
            cute.arch.sync_threads()

            # Phase 2: warp-private histogram (4x unrolled ids prefetch, zero SMEM atomics!).
            # Each warp exclusively owns s_counts[warp, 0..1023], and rank==0 guarantees
            # pairwise-distinct eids across active lanes within the warp -> 100% race-free.
            vec32_total = (routes + Int32(31)) >> Int32(5)
            vec32_per_warp = (vec32_total + Int32(7)) >> Int32(3)
            r_start = warp * (vec32_per_warp << Int32(5))
            r_end = min(routes, r_start + (vec32_per_warp << Int32(5)))
            w_row_off = warp * Int32(EXPERT_DOMAIN)

            bad = Int32(0)
            r_base = r_start
            while r_base + Int32(128) <= r_end:
                e0 = ld_global_nc_u32(ids_addr + (r_base + lane).to(Int64) * Int64(4)).to(Int32)
                e1 = ld_global_nc_u32(ids_addr + (r_base + Int32(32) + lane).to(Int64) * Int64(4)).to(Int32)
                e2 = ld_global_nc_u32(ids_addr + (r_base + Int32(64) + lane).to(Int64) * Int64(4)).to(Int32)
                e3 = ld_global_nc_u32(ids_addr + (r_base + Int32(96) + lane).to(Int64) * Int64(4)).to(Int32)
                if e0 < Int32(0) or e0 >= Int32(EXPERTS):
                    bad = Int32(1)
                    e0 = Int32(-1)
                if e1 < Int32(0) or e1 >= Int32(EXPERTS):
                    bad = Int32(1)
                    e1 = Int32(-1)
                if e2 < Int32(0) or e2 >= Int32(EXPERTS):
                    bad = Int32(1)
                    e2 = Int32(-1)
                if e3 < Int32(0) or e3 >= Int32(EXPERTS):
                    bad = Int32(1)
                    e3 = Int32(-1)
                c0, rk0, _ = _warp_match_count_rank_leader(e0)
                if e0 >= Int32(0) and rk0 == Int32(0):
                    s_counts[w_row_off + e0] = s_counts[w_row_off + e0] + c0
                cute.arch.sync_warp()
                c1, rk1, _ = _warp_match_count_rank_leader(e1)
                if e1 >= Int32(0) and rk1 == Int32(0):
                    s_counts[w_row_off + e1] = s_counts[w_row_off + e1] + c1
                cute.arch.sync_warp()
                c2, rk2, _ = _warp_match_count_rank_leader(e2)
                if e2 >= Int32(0) and rk2 == Int32(0):
                    s_counts[w_row_off + e2] = s_counts[w_row_off + e2] + c2
                cute.arch.sync_warp()
                c3, rk3, _ = _warp_match_count_rank_leader(e3)
                if e3 >= Int32(0) and rk3 == Int32(0):
                    s_counts[w_row_off + e3] = s_counts[w_row_off + e3] + c3
                cute.arch.sync_warp()
                r_base += Int32(128)

            while r_base < r_end:
                r = r_base + lane
                eid = Int32(-1)
                if r < r_end:
                    eid = ld_global_nc_u32(ids_addr + r.to(Int64) * Int64(4)).to(Int32)
                    if eid < Int32(0) or eid >= Int32(EXPERTS):
                        bad = Int32(1)
                        eid = Int32(-1)
                cnt, rank, _ = _warp_match_count_rank_leader(eid)
                if eid >= Int32(0) and rank == Int32(0):
                    s_counts[w_row_off + eid] = s_counts[w_row_off + eid] + cnt
                cute.arch.sync_warp()
                r_base += Int32(32)

            warp_bad = (ballot_sync_u32(bad) != Uint32(0)).to(Int32)
            if lane == Int32(0):
                s_warp_bad[warp] = warp_bad
            cute.arch.sync_threads()

            # Phase 3: 1-barrier warp-shuffle scan over expert_domain=1024
            # (4 contiguous experts per thread loaded via 128-bit ld.shared.v4).
            e_base = tid * Int32(4)
            sum0 = Int32(0)
            sum1 = Int32(0)
            sum2 = Int32(0)
            sum3 = Int32(0)
            if e_base < Int32(EXPERTS):
                for w in cutlass.range_constexpr(8):
                    v0, v1, v2, v3 = _ld_shared_v4_i32(
                        s_counts_addr + (Int32(w * EXPERT_DOMAIN) + e_base) * Int32(4)
                    )
                    sum0 += v0
                    sum1 += v1
                    sum2 += v2
                    sum3 += v3
            g0 = ((sum0 + Int32(self.group_rows - 1)) // Int32(self.group_rows)) if (e_base < Int32(EXPERTS)) else Int32(0)
            g1 = ((sum1 + Int32(self.group_rows - 1)) // Int32(self.group_rows)) if (e_base + Int32(1) < Int32(EXPERTS)) else Int32(0)
            g2 = ((sum2 + Int32(self.group_rows - 1)) // Int32(self.group_rows)) if (e_base + Int32(2) < Int32(EXPERTS)) else Int32(0)
            g3 = ((sum3 + Int32(self.group_rows - 1)) // Int32(self.group_rows)) if (e_base + Int32(3) < Int32(EXPERTS)) else Int32(0)

            t_sum = g0 + g1 + g2 + g3
            w_scan = t_sum
            for sh in cutlass.range_constexpr(5):
                up = _shfl_up_i32(w_scan, 1 << sh)
                if lane >= Int32(1 << sh):
                    w_scan = w_scan + up
            if lane == Int32(31):
                s_warp_tot[warp] = w_scan
            cute.arch.sync_threads()

            # Compute warp exclusive offset & total across all 8 warps (0 extra barriers!).
            w_off = Int32(0)
            total = Int32(0)
            for w in cutlass.range_constexpr(8):
                wt = s_warp_tot[w]
                if Int32(w) < warp:
                    w_off += wt
                total += wt

            any_bad = (
                s_warp_bad[0] | s_warp_bad[1] | s_warp_bad[2] | s_warp_bad[3]
                | s_warp_bad[4] | s_warp_bad[5] | s_warp_bad[6] | s_warp_bad[7]
            )
            ok = ((any_bad == Int32(0)) & (total <= Int32(self.max_groups))).to(Int32)
            if tid == Int32(0):
                group_count[0] = total if ok != Int32(0) else Int32(-1)

            if ok != Int32(0):
                # Phase 4: convert per-warp counts to disjoint per-warp write offsets
                # via vectorized 128-bit SMEM accesses, fill group_expert, and
                # vectorized-init route_slots = -1.
                f0 = w_off + (w_scan - t_sum)
                f1 = f0 + g0
                f2 = f1 + g1
                f3 = f2 + g2
                if e_base < Int32(EXPERTS):
                    run0 = f0 * Int32(self.group_rows)
                    run1 = f1 * Int32(self.group_rows)
                    run2 = f2 * Int32(self.group_rows)
                    run3 = f3 * Int32(self.group_rows)
                    for w in cutlass.range_constexpr(8):
                        addr_w = s_counts_addr + (Int32(w * EXPERT_DOMAIN) + e_base) * Int32(4)
                        c0, c1, c2, c3 = _ld_shared_v4_i32(addr_w)
                        _st_shared_v4_i32(addr_w, run0, run1, run2, run3)
                        run0 += c0
                        run1 += c1
                        run2 += c2
                        run3 += c3
                    for loc0 in cutlass.range(g0):
                        group_expert[f0 + loc0] = e_base
                    for loc1 in cutlass.range(g1):
                        group_expert[f1 + loc1] = e_base + Int32(1)
                    for loc2 in cutlass.range(g2):
                        group_expert[f2 + loc2] = e_base + Int32(2)
                    for loc3 in cutlass.range(g3):
                        group_expert[f3 + loc3] = e_base + Int32(3)

                # Vectorized 16B fill of route_slots = -1 (total * group_rows is always 16B-aligned).
                n_vec4 = (total * Int32(self.group_rows)) >> Int32(2)
                v_idx = tid
                while v_idx < n_vec4:
                    _st_global_v4_neg1(rs_addr + v_idx.to(Int64) * Int64(16))
                    v_idx += Int32(GROUP_THREADS)
                cute.arch.sync_threads()

                # Phase 5: 4x unrolled warp-interval scatter of route_slots in ascending order.
                r_base = r_start
                while r_base + Int32(128) <= r_end:
                    e0 = ld_global_nc_u32(ids_addr + (r_base + lane).to(Int64) * Int64(4)).to(Int32)
                    e1 = ld_global_nc_u32(ids_addr + (r_base + Int32(32) + lane).to(Int64) * Int64(4)).to(Int32)
                    e2 = ld_global_nc_u32(ids_addr + (r_base + Int32(64) + lane).to(Int64) * Int64(4)).to(Int32)
                    e3 = ld_global_nc_u32(ids_addr + (r_base + Int32(96) + lane).to(Int64) * Int64(4)).to(Int32)

                    c0, rk0, ld0 = _warp_match_count_rank_leader(e0)
                    o0 = Int32(0)
                    if rk0 == Int32(0):
                        o0 = s_counts[w_row_off + e0]
                        s_counts[w_row_off + e0] = o0 + c0
                    cute.arch.sync_warp()
                    b0 = cute.arch.shuffle_sync(o0, ld0)
                    route_slots[b0 + rk0] = r_base + lane

                    c1, rk1, ld1 = _warp_match_count_rank_leader(e1)
                    o1 = Int32(0)
                    if rk1 == Int32(0):
                        o1 = s_counts[w_row_off + e1]
                        s_counts[w_row_off + e1] = o1 + c1
                    cute.arch.sync_warp()
                    b1 = cute.arch.shuffle_sync(o1, ld1)
                    route_slots[b1 + rk1] = r_base + Int32(32) + lane

                    c2, rk2, ld2 = _warp_match_count_rank_leader(e2)
                    o2 = Int32(0)
                    if rk2 == Int32(0):
                        o2 = s_counts[w_row_off + e2]
                        s_counts[w_row_off + e2] = o2 + c2
                    cute.arch.sync_warp()
                    b2 = cute.arch.shuffle_sync(o2, ld2)
                    route_slots[b2 + rk2] = r_base + Int32(64) + lane

                    c3, rk3, ld3 = _warp_match_count_rank_leader(e3)
                    o3 = Int32(0)
                    if rk3 == Int32(0):
                        o3 = s_counts[w_row_off + e3]
                        s_counts[w_row_off + e3] = o3 + c3
                    cute.arch.sync_warp()
                    b3 = cute.arch.shuffle_sync(o3, ld3)
                    route_slots[b3 + rk3] = r_base + Int32(96) + lane

                    r_base += Int32(128)

                while r_base < r_end:
                    r = r_base + lane
                    eid = Int32(-1)
                    if r < r_end:
                        eid = ld_global_nc_u32(ids_addr + r.to(Int64) * Int64(4)).to(Int32)
                    cnt, rank, leader = _warp_match_count_rank_leader(eid)
                    old = Int32(0)
                    if eid >= Int32(0) and rank == Int32(0):
                        old = s_counts[w_row_off + eid]
                        s_counts[w_row_off + eid] = old + cnt
                    cute.arch.sync_warp()
                    base_val = cute.arch.shuffle_sync(old, leader)
                    if eid >= Int32(0):
                        route_slots[base_val + rank] = r
                    r_base += Int32(32)


class _PmulGroupSegments(_PmulGroup):
    """Segment wrapper exposing the exact ``input_rows`` C header parameter name."""

    @cute.jit
    def __call__(
        self,
        ids: cute.Pointer,
        input_rows: cute.Pointer,
        signs_in: cute.Pointer,
        group_expert: cute.Pointer,
        route_slots: cute.Pointer,
        group_count: cute.Pointer,
        activation: cute.Pointer,
        rows: Int32,
        cta_limit: Int32,
        stream: cuda.CUstream,
    ):
        if rows > Int32(0) and rows <= Int32(self.max_rows) and cta_limit > Int32(0):
            ingress = (
                rows * Int32(self.blocks) + Int32(INGRESS_WARPS - 1)
            ) // Int32(INGRESS_WARPS)
            grid_x = min(Int32(1) + ingress, cta_limit)
            self.kernel(
                ids, input_rows, signs_in, group_expert, route_slots,
                group_count, activation, rows,
            ).launch(
                grid=(grid_x, 1, 1),
                block=(GROUP_THREADS, 1, 1),
                stream=stream,
            )


def compile_pmul_group_aot(role: Role | str, schedule: Schedule | str):
    """Compile the frozen Kimi PMUL1x K1.5 grouping + FP8 K32 ingress program."""
    role, schedule = Role(role), Schedule(schedule)
    g = contract_geometry(role, schedule)
    group_name, _ = contract_programs(role, schedule)
    group_ops, _ = operand_specs(role, schedule)
    group_sc, _ = contract_scalars(schedule)
    operands = tuple(
        Operand(o.name, _TORCH_DTYPE[o.dtype], o.shape, o.role, o.align, o.note)
        for o in group_ops
    )
    scalars = tuple(Scalar(s.name, s.ctype, s.note) for s in group_sc)
    wrapper_cls = _PmulGroupSegments if schedule is Schedule.SEGMENTS else _PmulGroup
    return compile_program(
        wrapper_cls(role, schedule),
        name=group_name,
        operands=operands,
        scalars=scalars,
        key=(
            "kimi_pmul1x_k1p5_group",
            _PmulGroup.CODE_VERSION,
            g["abi_version"],
            role.value,
            schedule.value,
            g["sm"],
            g["max_rows"],
            g["max_groups"],
            g["group_rows"],
            g["row_addresses"],
        ),
        geometry=g,
        scratch={},
        doc=__doc__,
    )
