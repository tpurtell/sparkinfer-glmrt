"""E=896-safe device-driven grouping fused with FP8 K32 hidden-side ingress for
native Kimi EXLR8-v4 PMUL1x-F16 K1.5.

Launches 256 threads (8 warps) per CTA, NEVER 1024 threads. CTA 0 builds stable
ascending-expert / ascending-route groups via a cooperative strided scan over
``expert_domain = 1024`` (``s_counts[8, 1024]`` = 32 KiB + ``prefix[1024]`` =
4 KiB + ``s_warp_bad[8]`` + ``valid[1]`` = ~36 KiB << 99 KiB SMEM). All other
CTAs decode FP8 E4M3 + UE8M0-K32 input rows and apply ``signs_in`` + Sylvester
H128 once per token into rotated FP16 ``activation[rows, 3584]``.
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
            "=r,r,r",
            has_side_effects=True,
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

    CODE_VERSION = 2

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
            self.kernel(
                ids, x, signs_in, group_expert, route_slots, group_count, activation, rows
            ).launch(
                grid=(Int32(1) + min(ingress, cta_limit), 1, 1),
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
        s_counts = smem.allocate_tensor(
            Int32, cute.make_layout(8 * self.expert_domain), byte_alignment=16
        )
        prefix = smem.allocate_tensor(
            Int32, cute.make_layout(self.expert_domain), byte_alignment=16
        )
        s_warp_bad = smem.allocate_tensor(Int32, cute.make_layout(8), byte_alignment=16)
        valid = smem.allocate_tensor(Int32, cute.make_layout(1), byte_alignment=16)
        if Int32(cute.arch.block_idx()[0]) == Int32(0):
            self.pack(
                ids, group_expert, route_slots, group_count,
                s_counts, prefix, s_warp_bad, valid, rows,
            )
        else:
            self.ingress(x, signs_in, activation, rows)

    @cute.jit
    def ingress(
        self,
        x: cute.Pointer,
        signs_in: cute.Pointer,
        activation: cute.Pointer,
        rows: Int32,
    ):
        """activation[row, block] = F16(H128(dequant_fp8k32(x[row, block]) * signs_in))."""
        thread = Int32(cute.arch.thread_idx()[0])
        lane, warp = thread & Int32(31), thread >> Int32(5)
        task = (Int32(cute.arch.block_idx()[0]) - Int32(1)) * Int32(INGRESS_WARPS) + warp
        step = (Int32(cute.arch.grid_dim()[0]) - Int32(1)) * Int32(INGRESS_WARPS)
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
    def pack(
        self,
        ids: cute.Pointer,
        group_expert: cute.Pointer,
        route_slots: cute.Pointer,
        group_count: cute.Pointer,
        s_counts: cute.Tensor,
        prefix: cute.Tensor,
        s_warp_bad: cute.Tensor,
        valid: cute.Tensor,
        rows: Int32,
    ):
        """Race-free 8-warp cooperative strided grouping over E=896 (domain 1024)."""
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid & Int32(31), tid >> Int32(5)
        routes = rows * Int32(TOP_K)
        s_counts_addr = shared_ptr_to_u32(s_counts.iterator)

        # Phase 1: zero s_counts[8, 1024] (32 stores/thread across 256 threads).
        for i in cutlass.range_constexpr(32):
            s_counts[Int32(i * GROUP_THREADS) + tid] = Int32(0)
        if tid < Int32(8):
            s_warp_bad[tid] = Int32(0)
        cute.arch.sync_threads()

        # Phase 2: warp-interval histogram (ascending route order per warp).
        vec32_total = (routes + Int32(31)) >> Int32(5)
        vec32_per_warp = (vec32_total + Int32(7)) >> Int32(3)
        r_start = warp * (vec32_per_warp << Int32(5))
        r_end = min(routes, r_start + (vec32_per_warp << Int32(5)))

        bad = Int32(0)
        r_base = r_start
        while r_base < r_end:
            r = r_base + lane
            eid = Int32(-1)
            if r < r_end:
                eid = ids[r]
                if eid < Int32(0) or eid >= Int32(EXPERTS):
                    bad = Int32(1)
                    eid = Int32(-1)
            cnt, rank, _ = _warp_match_count_rank_leader(eid)
            if eid >= Int32(0) and rank == Int32(0):
                idx = warp * Int32(EXPERT_DOMAIN) + eid
                _atomic_add_shared_i32(s_counts_addr + (idx << Int32(2)), cnt)
            r_base += Int32(32)

        warp_bad = (ballot_sync_u32(bad) != Uint32(0)).to(Int32)
        if lane == Int32(0):
            s_warp_bad[warp] = warp_bad
        cute.arch.sync_threads()

        # Phase 3: cooperative strided expert reduction + 10-step inclusive scan
        # over expert_domain=1024 (4 experts per thread at stride 256).
        for q in cutlass.range_constexpr(4):
            e = tid + Int32(q * GROUP_THREADS)
            cnt = Int32(0)
            if e < Int32(EXPERTS):
                cnt = (
                    s_counts[e]
                    + s_counts[Int32(1 * EXPERT_DOMAIN) + e]
                    + s_counts[Int32(2 * EXPERT_DOMAIN) + e]
                    + s_counts[Int32(3 * EXPERT_DOMAIN) + e]
                    + s_counts[Int32(4 * EXPERT_DOMAIN) + e]
                    + s_counts[Int32(5 * EXPERT_DOMAIN) + e]
                    + s_counts[Int32(6 * EXPERT_DOMAIN) + e]
                    + s_counts[Int32(7 * EXPERT_DOMAIN) + e]
                )
            prefix[e] = (cnt + Int32(self.group_rows - 1)) // Int32(self.group_rows)
        cute.arch.sync_threads()

        add = cute.make_rmem_tensor(4, Int32)
        for step in cutlass.range_constexpr(self.scan_steps):
            dist = Int32(1 << step)
            for q in cutlass.range_constexpr(4):
                e = tid + Int32(q * GROUP_THREADS)
                val = Int32(0)
                if e >= dist:
                    val = prefix[e - dist]
                add[q] = val
            cute.arch.sync_threads()
            for q in cutlass.range_constexpr(4):
                e = tid + Int32(q * GROUP_THREADS)
                prefix[e] = prefix[e] + add[q]
            cute.arch.sync_threads()

        # Phase 4: validate total groups & invalid-expert flags; set group_count.
        total = prefix[Int32(EXPERT_DOMAIN - 1)]
        if tid == Int32(0):
            any_bad = (
                s_warp_bad[0] | s_warp_bad[1] | s_warp_bad[2] | s_warp_bad[3]
                | s_warp_bad[4] | s_warp_bad[5] | s_warp_bad[6] | s_warp_bad[7]
            )
            ok = ((any_bad == Int32(0)) & (total <= Int32(self.max_groups))).to(Int32)
            valid[0] = ok
            group_count[0] = total if ok != Int32(0) else Int32(-1)
        cute.arch.sync_threads()

        if valid[0] != Int32(0):
            # Convert per-warp counts to disjoint per-warp write offsets & fill group_expert.
            for q in cutlass.range_constexpr(4):
                e = tid + Int32(q * GROUP_THREADS)
                if e < Int32(EXPERTS):
                    c0 = s_counts[e]
                    c1 = s_counts[Int32(1 * EXPERT_DOMAIN) + e]
                    c2 = s_counts[Int32(2 * EXPERT_DOMAIN) + e]
                    c3 = s_counts[Int32(3 * EXPERT_DOMAIN) + e]
                    c4 = s_counts[Int32(4 * EXPERT_DOMAIN) + e]
                    c5 = s_counts[Int32(5 * EXPERT_DOMAIN) + e]
                    c6 = s_counts[Int32(6 * EXPERT_DOMAIN) + e]
                    c7 = s_counts[Int32(7 * EXPERT_DOMAIN) + e]
                    cnt = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7
                    grps = (cnt + Int32(self.group_rows - 1)) // Int32(self.group_rows)
                    first = prefix[e] - grps
                    base_slot = first * Int32(self.group_rows)
                    s_counts[e] = base_slot
                    s_counts[Int32(1 * EXPERT_DOMAIN) + e] = base_slot + c0
                    s_counts[Int32(2 * EXPERT_DOMAIN) + e] = base_slot + c0 + c1
                    s_counts[Int32(3 * EXPERT_DOMAIN) + e] = base_slot + c0 + c1 + c2
                    s_counts[Int32(4 * EXPERT_DOMAIN) + e] = base_slot + c0 + c1 + c2 + c3
                    s_counts[Int32(5 * EXPERT_DOMAIN) + e] = base_slot + c0 + c1 + c2 + c3 + c4
                    s_counts[Int32(6 * EXPERT_DOMAIN) + e] = base_slot + c0 + c1 + c2 + c3 + c4 + c5
                    s_counts[Int32(7 * EXPERT_DOMAIN) + e] = base_slot + c0 + c1 + c2 + c3 + c4 + c5 + c6
                    for local in cutlass.range(grps):
                        group_expert[first + local] = e
            for idx in cutlass.range(tid, total * Int32(self.group_rows), GROUP_THREADS):
                route_slots[idx] = Int32(-1)
            cute.arch.sync_threads()

            # Phase 5: warp-interval scatter of route_slots in ascending route order.
            r_base = r_start
            while r_base < r_end:
                r = r_base + lane
                eid = Int32(-1)
                if r < r_end:
                    eid = ids[r]
                cnt, rank, leader = _warp_match_count_rank_leader(eid)
                old = Int32(0)
                if eid >= Int32(0) and rank == Int32(0):
                    idx = warp * Int32(EXPERT_DOMAIN) + eid
                    old = _atomic_add_shared_i32(s_counts_addr + (idx << Int32(2)), cnt)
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
            self.kernel(
                ids, input_rows, signs_in, group_expert, route_slots,
                group_count, activation, rows,
            ).launch(
                grid=(Int32(1) + min(ingress, cta_limit), 1, 1),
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
