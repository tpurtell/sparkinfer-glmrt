"""Qwen4-MoE routed experts with native E4M3 operands and F32 K128 scales."""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32

from b12x._lib.intrinsics import (
    cvt_f32x4_to_e4m3x4,
    div_rn_f32,
    fabs_f32,
    fmax_f32,
    ld_global_nc_u32,
    mma_m16n8k32_f32_e4m3,
)
from b12x.attention.dense_mla._forward import _exit_thread
from ._common import Operand, Scalar, compile_program
from ._fp8_moe_kernels import META_HEAD, MoePrep, _round_bf16, meta_words
from ._live_rows import exit_thread, load_live_rows, with_live_rows
from ._qwen4moe_topology import (
    ALL_WORLDS,
    CAPACITIES,
    EXPERTS,
    GROUP,
    HIDDEN,
    LAYERS,
    REPRESENTATIVE_SHAPES,
    WIDE_SPARK_WORLDS,
    first_unit_digest,
    program_inventory,
    rank_binding,
    rank_layer_layout,
    rank_unit_fingerprint,
    topology_bindings,
)

TOP_K = 8
TILE_M = 16
# Largest decode/verify program capacity (DECODE_ROWS is at most 128); larger capacities are prefill.
DECODE_CAPACITY_MAX = 128


def _max_tiles(rows: int) -> int:
    pairs = rows * TOP_K
    # At most one partial last tile per nonempty expert.
    return (pairs + (TILE_M - 1) * min(pairs, EXPERTS)) // TILE_M


@dataclass(frozen=True)
class ExpertPlan:
    max_rows: int
    units_per_expert: int
    owned_units: int

    def __post_init__(self):
        if not 1 <= self.max_rows <= 8192:
            raise ValueError("row capacity must be in 1..8192")
        if self.units_per_expert not in (1, 2, 4):
            raise ValueError("each present expert needs 1, 2 or 4 consecutive I128 units")
        if not (
            self.units_per_expert <= self.owned_units <= EXPERTS * self.units_per_expert
            and self.owned_units % self.units_per_expert == 0
        ):
            raise ValueError("physical unit count must comprise whole local expert slices")

    @property
    def width(self) -> int:
        return self.units_per_expert * GROUP

    def regions(self) -> dict[str, tuple[int, int]]:
        """Byte offsets and sizes of the single graph-stable workspace allocation."""
        pairs = self.max_rows * TOP_K
        sizes = {
            "local_ids": pairs * 4,
            "sorted_slots": pairs,
            "meta": meta_words(EXPERTS, _max_tiles(self.max_rows)) * 4,
            "pair_row": pairs * 4,
            "pair_pos": pairs * 4,
            "x8": self.max_rows * HIDDEN,
            "x_scales": self.max_rows * (HIDDEN // GROUP) * 4,
            "gate_up": pairs * 2 * self.width * 2,
            "act8": pairs * self.width,
            "act_scales": pairs * self.units_per_expert * 4,
            "down_out": pairs * HIDDEN * 2,
        }
        offset = 0
        result = {}
        for name, size in sizes.items():
            offset = (offset + 15) & ~15
            result[name] = offset, size
            offset += size
        return result

    @property
    def scratch_bytes(self) -> int:
        offset, size = self.regions()["down_out"]
        return offset + size


@dataclass(frozen=True)
class ProjectTiles:
    """One routed projection's CTA shape: ``warps_n`` m16n8 column tiles, each split into ``splits``
    K slices on their own warps (``warps_n * splits`` warps a CTA)."""

    warps_n: int = 4
    splits: int = 1

    def check(self, k_blocks: int):
        if self.warps_n not in (1, 2, 4, 8) or self.splits not in (1, 2, 4, 8):
            raise ValueError("warps_n and splits must be 1, 2, 4 or 8")
        if self.warps_n * self.splits > 16 or k_blocks % self.splits:
            raise ValueError(f"{self} does not tile {k_blocks} K128 blocks in at most 16 warps")


# Measured on RTX PRO 6000 (one MoE layer, L2-cold, rows 1/4/8/16/64): 31.65/74.98/130.3/229.8/440.8 us
# with four column tiles and no split for both, 31.10/70.33/125.95/225.0/438.0 us with these.
DECODE_FC1 = ProjectTiles(warps_n=1, splits=4)
DECODE_FC2 = ProjectTiles(warps_n=2, splits=1)


class _Experts:
    def __init__(self, plan: ExpertPlan, fc1: ProjectTiles = ProjectTiles(), fc2: ProjectTiles = ProjectTiles()):
        fc1.check(HIDDEN // GROUP)
        fc2.check(plan.units_per_expert)
        self.fc1, self.fc2 = fc1, fc2
        self.width = plan.width
        self.units = plan.units_per_expert
        self.capacity = plan.max_rows
        self.owned_units = plan.owned_units
        self.offsets = {k: v[0] for k, v in plan.regions().items()}
        self.prep = MoePrep(
            experts=EXPERTS,
            top_k=TOP_K,
            pad=1,
            max_tiles=_max_tiles(self.capacity),
            tile_rows=TILE_M,
            chunked=True,
        )

    @cute.jit
    def _launch(
        self,
        x: cute.Pointer,
        ids: cute.Pointer,
        weights: cute.Pointer,
        first_unit: cute.Pointer,
        gate: cute.Pointer,
        gate_scale: cute.Pointer,
        up: cute.Pointer,
        up_scale: cute.Pointer,
        down: cute.Pointer,
        down_scale: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        base = Int64(scratch.toint())

        def ptr(t, name):
            return cute.make_ptr(
                t, base + Int64(self.offsets[name]), cute.AddressSpace.gmem, assumed_align=16
            )

        local_ids = ptr(Int32, "local_ids")
        slots = ptr(Uint8, "sorted_slots")
        meta = ptr(Int32, "meta")
        pair_row, pair_pos = ptr(Int32, "pair_row"), ptr(Int32, "pair_pos")
        x8, xs = ptr(Uint32, "x8"), ptr(Float32, "x_scales")
        gu = ptr(BFloat16, "gate_up")
        act8, act_s = ptr(Uint32, "act8"), ptr(Float32, "act_scales")
        y = ptr(BFloat16, "down_out")
        if rows > Int32(0) and rows <= Int32(self.capacity):
            pairs = rows * Int32(TOP_K)
            tiles = (pairs + Int32(TILE_M - 1) * cutlass.min(pairs, Int32(EXPERTS))) // Int32(TILE_M)
            if cutlass.const_expr(live_rows_ptr is None):
                self.routes(ids, first_unit, local_ids, slots).launch(
                    grid=(rows, 1, 1), block=(32, 1, 1), stream=stream
                )
                self.prep(local_ids, meta, pair_row, pair_pos, rows, pairs, stream)
                self.quantize(x, x8, xs, meta, False).launch(
                    grid=(rows, HIDDEN // GROUP, 1), block=(32, 1, 1), stream=stream
                )
            else:
                self.routes(ids, first_unit, local_ids, slots, rows, live_rows_ptr).launch(
                    grid=(rows, 1, 1), block=(32, 1, 1), stream=stream
                )
                self.prep._launch(local_ids, meta, pair_row, pair_pos, rows, pairs, stream,
                                  live_rows_ptr=live_rows_ptr)
                self.quantize(x, x8, xs, meta, False, rows, live_rows_ptr).launch(
                    grid=(rows, HIDDEN // GROUP, 1), block=(32, 1, 1), stream=stream
                )
            # min_blocks_per_mp=1 lifts ptxas's default 40-register occupancy
            # target, so each K128 block's operand loads issue together before
            # its four MMAs (one memory round trip per block, not one per K32
            # step). Same MMA/scale instruction sequence: results are unchanged.
            self.project(
                x8, xs, gate, gate_scale, up, up_scale, first_unit, meta, pair_row, gu, False
            ).launch(grid=(tiles, 2 * self.width // (8 * self.fc1.warps_n), 1),
                     block=(32 * self.fc1.warps_n * self.fc1.splits, 1, 1), stream=stream,
                     min_blocks_per_mp=1)
            self.quantize(gu, act8, act_s, meta, True).launch(
                grid=(pairs, self.units, 1), block=(32, 1, 1), stream=stream
            )
            self.project(
                act8, act_s, down, down_scale, down, down_scale, first_unit, meta, pair_row, y, True
            ).launch(grid=(tiles, HIDDEN // (8 * self.fc2.warps_n), 1),
                     block=(32 * self.fc2.warps_n * self.fc2.splits, 1, 1), stream=stream,
                     min_blocks_per_mp=1)
            if cutlass.const_expr(live_rows_ptr is None):
                self.combine(y, weights, slots, pair_pos, out).launch(
                    grid=(rows, HIDDEN // 128, 1), block=(128, 1, 1), stream=stream
                )
            else:
                self.combine(y, weights, slots, pair_pos, out, rows, live_rows_ptr).launch(
                    grid=(rows, HIDDEN // 128, 1), block=(128, 1, 1), stream=stream
                )

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        ids: cute.Pointer,
        weights: cute.Pointer,
        first_unit: cute.Pointer,
        gate: cute.Pointer,
        gate_scale: cute.Pointer,
        up: cute.Pointer,
        up_scale: cute.Pointer,
        down: cute.Pointer,
        down_scale: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(
            x, ids, weights, first_unit, gate, gate_scale, up, up_scale, down, down_scale,
            out, scratch, rows, stream,
        )

    @cute.kernel
    def routes(
        self, ids: cute.Pointer, first_unit: cute.Pointer, local_ids: cute.Pointer, slots: cute.Pointer,
        rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None,
    ):
        row = Int32(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if row >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        k = Int32(cute.arch.thread_idx()[0])
        if k < Int32(TOP_K):
            start = row * Int32(TOP_K)
            expert = Int32(ids[start + k])
            local = Int32(-1)
            if expert >= Int32(0) and expert < Int32(EXPERTS):
                first = Int32(first_unit[expert])
                if first >= Int32(0) and first + Int32(self.units) <= Int32(self.owned_units):
                    local = expert
            local_ids[start + k] = local
            # Torch visits expert_hit in increasing global expert ID.
            rank = Int32(0)
            for j in cutlass.range_constexpr(TOP_K):
                other = Int32(ids[start + Int32(j)])
                rank += Int32(other < expert or (other == expert and Int32(j) < k))
            slots[start + rank] = Uint8(k)

    @cute.kernel
    def quantize(
        self,
        src: cute.Pointer,
        q: cute.Pointer,
        scales: cute.Pointer,
        meta: cute.Pointer,
        swiglu: cutlass.Constexpr,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        row, group, _ = cute.arch.block_idx()
        lane = Int32(cute.arch.thread_idx()[0])
        width: cutlass.Constexpr = self.width if swiglu else HIDDEN
        if cutlass.const_expr(swiglu):
            if Int32(row) >= Int32(meta[2]):
                _exit_thread()
        elif cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        column = Int32(group) * Int32(GROUP) + lane * Int32(4)
        stride: cutlass.Constexpr = 2 * width if swiglu else width
        start = Int64(row) * Int64(stride) + Int64(column)
        v = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        amax = Float32(0)
        for i in cutlass.range_constexpr(4):
            x = Float32(src[start + Int64(i)])
            if cutlass.const_expr(swiglu):
                up = Float32(src[start + Int64(width + i)])
                silu = _round_bf16(div_rn_f32(x, Float32(1) + cute.math.exp(-x, fastmath=False)))
                x = _round_bf16(silu * up)
            v[i] = x
            amax = fmax_f32(amax, fabs_f32(x))
        for i in cutlass.range_constexpr(5):
            amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << i))
        s = div_rn_f32(amax, Float32(448))
        denominator = fmax_f32(s, Float32(1e-12))
        for i in cutlass.range_constexpr(4):
            v[i] = div_rn_f32(v[i], denominator)
        word = cvt_f32x4_to_e4m3x4(v[0], v[1], v[2], v[3])
        q[Int64(row) * Int64(width // 4) + Int64(column // 4)] = word
        if lane == Int32(0):
            scales[Int64(row) * Int64(width // GROUP) + Int64(group)] = s

    @cute.kernel
    def project(
        self,
        a: cute.Pointer,
        scales_a: cute.Pointer,
        weight: cute.Pointer,
        scales_w: cute.Pointer,
        up: cute.Pointer,
        scales_up: cute.Pointer,
        first_unit: cute.Pointer,
        meta: cute.Pointer,
        pair_row: cute.Pointer,
        out: cute.Pointer,
        fc2: cutlass.Constexpr,
    ):
        """A warp computes one m16n8 tile over its K slice, zeroing inactive A lanes before each MMA."""
        cfg: cutlass.Constexpr = self.fc2 if fc2 else self.fc1
        warps_n: cutlass.Constexpr = cfg.warps_n
        splits: cutlass.Constexpr = cfg.splits
        tile, block_n, _ = cute.arch.block_idx()
        if Int32(tile) >= Int32(meta[1]):
            _exit_thread()
        code = Int32(meta[META_HEAD + 3 * EXPERTS + Int32(tile)])
        expert = code & Int32(65535)
        group_offset = Int32(meta[META_HEAD + EXPERTS + expert])
        begin = (code >> Int32(16)) * Int32(TILE_M)
        live = Int32(meta[META_HEAD + expert]) - begin
        group_start = group_offset + begin
        first = Int64(first_unit[expert])
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid % Int32(32)
        warp = tid // Int32(32)
        wn = warp % Int32(warps_n)
        ks = warp // Int32(warps_n)
        g = lane // Int32(4)
        k4 = (lane % Int32(4)) * Int32(4)
        n0 = Int32(block_n) * Int32(8 * warps_n) + wn * Int32(8)
        weight_base = Int64(weight.toint())
        scale_base = scales_w
        out_n = n0
        if cutlass.const_expr(not fc2):
            if n0 >= Int32(self.width):
                weight_base = Int64(up.toint())
                scale_base = scales_up
                n0 -= Int32(self.width)
        arow0 = group_start + g
        arow1 = arow0 + Int32(8)
        if cutlass.const_expr(not fc2):
            if g < live:
                arow0 = Int32(pair_row[arow0])
            if g + Int32(8) < live:
                arow1 = Int32(pair_row[arow1])
        kdim: cutlass.Constexpr = self.width if fc2 else HIDDEN
        outdim: cutlass.Constexpr = HIDDEN if fc2 else 2 * self.width
        per: cutlass.Constexpr = kdim // GROUP // splits
        k_first = ks * Int32(per)
        accum = cute.make_rmem_tensor(cute.make_layout(4), Float32)
        accum.fill(Float32(0))
        # Software pipeline over the slice's K128 blocks: pass j loads block j's operands (weights from
        # DRAM, activation words, the three scales) into registers, then runs block j - 1's MMAs on the
        # operands the previous pass loaded. Blocks accumulate in increasing K. The extra last pass
        # re-reads the slice's last block (a cache hit).
        nxt_w = cute.make_rmem_tensor(cute.make_layout(8), Uint32)
        nxt_a = cute.make_rmem_tensor(cute.make_layout(16), Uint32)
        nxt_s = cute.make_rmem_tensor(cute.make_layout(3), Float32)
        cur_w = cute.make_rmem_tensor(cute.make_layout(8), Uint32)
        cur_a = cute.make_rmem_tensor(cute.make_layout(16), Uint32)
        cur_s = cute.make_rmem_tensor(cute.make_layout(3), Float32)
        for j in cutlass.range(per + 1, unroll=1):
            for i in cutlass.range_constexpr(8):
                cur_w[i] = nxt_w[i]
            for i in cutlass.range_constexpr(16):
                cur_a[i] = nxt_a[i]
            for i in cutlass.range_constexpr(3):
                cur_s[i] = nxt_s[i]
            block_k = k_first + cutlass.min(Int32(j), Int32(per - 1))
            as0, as1 = Float32(0), Float32(0)
            if g < live:
                as0 = Float32(scales_a[Int64(arow0) * Int64(kdim // GROUP) + Int64(block_k)])
            if g + Int32(8) < live:
                as1 = Float32(scales_a[Int64(arow1) * Int64(kdim // GROUP) + Int64(block_k)])
            if cutlass.const_expr(fc2):
                unit = first + Int64(block_k)
                wrow = (unit * Int64(HIDDEN) + Int64(n0 + g)) * Int64(GROUP)
                ws = Float32(scale_base[unit * Int64(HIDDEN // GROUP) + Int64(n0 // GROUP)])
            else:
                wrow = (first * Int64(GROUP) + Int64(n0 + g)) * Int64(HIDDEN) + Int64(block_k * GROUP)
                ws = Float32(
                    scale_base[(first + Int64(n0 // GROUP)) * Int64(HIDDEN // GROUP) + Int64(block_k)]
                )
            nxt_s[0], nxt_s[1], nxt_s[2] = as0, as1, ws
            for step in cutlass.range_constexpr(GROUP // 32):
                kk = Int32(step * 32) + k4
                ai = (Int32(block_k) * Int32(GROUP) + kk) // Int32(4)
                a0, a1, a2, a3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if g < live:
                    ap = Int64(arow0) * Int64(kdim // 4) + Int64(ai)
                    a0, a2 = Uint32(a[ap]), Uint32(a[ap + Int64(4)])
                if g + Int32(8) < live:
                    ap = Int64(arow1) * Int64(kdim // 4) + Int64(ai)
                    a1, a3 = Uint32(a[ap]), Uint32(a[ap + Int64(4)])
                nxt_a[4 * step], nxt_a[4 * step + 1] = a0, a1
                nxt_a[4 * step + 2], nxt_a[4 * step + 3] = a2, a3
                bp = weight_base + wrow + Int64(kk)
                nxt_w[2 * step] = ld_global_nc_u32(bp)
                nxt_w[2 * step + 1] = ld_global_nc_u32(bp + Int64(16))
            if j > Int32(0):
                part = cute.make_rmem_tensor(cute.make_layout(4), Float32)
                part.fill(Float32(0))
                for step in cutlass.range_constexpr(GROUP // 32):
                    part[0], part[1], part[2], part[3] = mma_m16n8k32_f32_e4m3(
                        part[0], part[1], part[2], part[3],
                        cur_a[4 * step], cur_a[4 * step + 1], cur_a[4 * step + 2], cur_a[4 * step + 3],
                        cur_w[2 * step], cur_w[2 * step + 1],
                    )
                for i in cutlass.range_constexpr(4):
                    ascale = cur_s[0] if cutlass.const_expr(i < 2) else cur_s[1]
                    accum[i] = accum[i] + (part[i] * ascale) * cur_s[2]
        if cutlass.const_expr(splits > 1):
            # K slices meet in shared memory and slice 0 adds them in increasing K order: a fixed
            # order per output element, independent of the live row count.
            red = cutlass.utils.SmemAllocator().allocate_tensor(
                Float32, cute.make_layout(((splits - 1) * warps_n * 128,)), 16
            )
            if ks > Int32(0):
                base = ((ks - Int32(1)) * Int32(warps_n) + wn) * Int32(128) + lane * Int32(4)
                for i in cutlass.range_constexpr(4):
                    red[base + Int32(i)] = accum[i]
            cute.arch.sync_threads()
            if ks == Int32(0):
                for s in cutlass.range_constexpr(splits - 1):
                    base = (Int32(s * warps_n) + wn) * Int32(128) + lane * Int32(4)
                    for i in cutlass.range_constexpr(4):
                        accum[i] = accum[i] + Float32(red[base + Int32(i)])
        if ks == Int32(0):
            col = out_n + (lane % Int32(4)) * Int32(2)
            for hi in cutlass.range_constexpr(2):
                if g + Int32(8 * hi) < live:
                    dst = Int64(group_start + g + Int32(8 * hi)) * Int64(outdim) + Int64(col)
                    out[dst] = accum[2 * hi].to(BFloat16)
                    out[dst + Int64(1)] = accum[2 * hi + 1].to(BFloat16)

    @cute.kernel
    def combine(
        self,
        y: cute.Pointer,
        weights: cute.Pointer,
        slots: cute.Pointer,
        pair_pos: cute.Pointer,
        out: cute.Pointer,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        row, tile, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        col = Int32(tile) * Int32(128) + Int32(cute.arch.thread_idx()[0])
        value = Float32(0)
        for rank in cutlass.range_constexpr(TOP_K):
            slot = Int32(slots[Int32(row) * Int32(TOP_K) + Int32(rank)])
            p = Int32(row) * Int32(TOP_K) + slot
            grouped = Int32(pair_pos[p])
            if grouped >= Int32(0):
                down = Float32(y[Int64(grouped) * Int64(HIDDEN) + Int64(col)])
                value += _round_bf16(down * Float32(weights[p]))
        out[Int64(row) * Int64(HIDDEN) + Int64(col)] = value.to(BFloat16)


class _ExpertsLive:
    def __init__(self, inner: _Experts):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        ids: cute.Pointer,
        weights: cute.Pointer,
        first_unit: cute.Pointer,
        gate: cute.Pointer,
        gate_scale: cute.Pointer,
        up: cute.Pointer,
        up_scale: cute.Pointer,
        down: cute.Pointer,
        down_scale: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            x, ids, weights, first_unit, gate, gate_scale, up, up_scale, down, down_scale,
            out, scratch, rows, stream, live_rows_ptr=live_rows_ptr,
        )


def project_tiles(max_rows: int) -> tuple[ProjectTiles, ProjectTiles]:
    """The gate|up and down CTA shapes of a program capacity. Decode and verify capacities (at most
    ``DECODE_CAPACITY_MAX`` rows) split gate|up's K=2048 into four slices on one column tile per CTA, and
    run down (K = 512) on two column tiles per CTA. The choice depends only on the static capacity,
    never on the live row count. Prefill capacities keep four column tiles and no K split."""
    if max_rows <= DECODE_CAPACITY_MAX:
        return DECODE_FC1, DECODE_FC2
    return ProjectTiles(), ProjectTiles()


def compile_qwen4moe_w8a8_aot(*, max_rows: int, units_per_expert: int, owned_units: int,
                              live_rows: bool = False):
    """Compile one attested local slice; both target and MTP use the same ABI."""
    plan = ExpertPlan(max_rows, units_per_expert, owned_units)
    fc1, fc2 = project_tiles(max_rows)
    program = _Experts(plan, fc1, fc2)
    program_launch = _ExpertsLive(program) if live_rows else program
    fp8, f32, bf = torch.float8_e4m3fn, torch.float32, torch.bfloat16
    operands = with_live_rows((
        Operand("x", bf, "[rows,2048]"),
        Operand("ids", torch.int32, "[rows,8]", align=4),
        Operand("weights", bf, "[rows,8]", align=2),
        Operand("first_unit", torch.int16, "[256]", align=2),
        Operand("gate", fp8, f"[{owned_units},128,2048]"),
        Operand("gate_scale", f32, f"[{owned_units},1,16]", align=4),
        Operand("up", fp8, f"[{owned_units},128,2048]"),
        Operand("up_scale", f32, f"[{owned_units},1,16]", align=4),
        Operand("down", fp8, f"[{owned_units},2048,128]"),
        Operand("down_scale", f32, f"[{owned_units},16,1]", align=4),
        Operand("out", bf, "[rows,2048]", "out"),
        Operand("scratch", torch.uint8, "[scratch_bytes]", "scratch"),
    ), live_rows)
    return compile_program(
        program_launch,
        name=f"qwen4moe_w8a8_h2048_i512_u{units_per_expert}",
        operands=operands,
        scalars=(Scalar("rows"),),
        key=(max_rows, units_per_expert, owned_units) + (("live_rows",) if live_rows else ()),
        geometry={
            "recipe": "qwen4moe:fp8",
            "hidden": HIDDEN,
            "intermediate": 512,
            "experts": EXPERTS,
            "top_k": TOP_K,
            "units_per_expert": units_per_expert,
            "owned_units": owned_units,
            "max_rows": max_rows,
            "unit_order": "ascending_expert_then_logical_unit",
            "activation": "dynamic_e4m3_f32_k128",
            "weight_scale": "f32_128x128",
            "wire": "bf16",
            "tile_m": TILE_M,
            "fc1_tiles": [fc1.warps_n, fc1.splits],
            "fc2_tiles": [fc2.warps_n, fc2.splits],
            "scratch_regions": plan.regions(),
            **({"live_rows": True} if live_rows else {}),
        },
        scratch={"scratch": lambda rows: plan.scratch_bytes},
    )
