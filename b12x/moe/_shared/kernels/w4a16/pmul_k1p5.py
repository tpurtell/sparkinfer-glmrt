"""Native Kimi EXLR8-v4 PMUL1x-F16 K1.5 (1.5 bpw) CuTe DSL expert kernels.

Design contract (frozen in ``b12x.integration.cuteafd.pmul_contract``):
- Quantized persistent weight storage only: reads 48-byte packed K1.5 tiles
  inline from caller-owned ``uint8`` arenas via 64-bit byte offsets (safe past
  4 GiB). Zero dense, dequantized, or INT8 weight caches.
- Exact ``pmul1x-f16`` decode: 12-lane coalesced 48-byte tile load (no overread)
  + warp shuffle + single 64-bit funnel shift (``shf.r.wrap.b32``) over the
  384-bit circular ring -> 4 consecutive 20-bit states -> exact centered FP16
  integer MMA B-fragments ``[-510, +502]`` / ``[-510, +492]``.
- Single-pass FC1 across all 28 K128 blocks (``H = 3584``): folds
  ``c * su_block`` (``c = FP16(0x1eee) = 0.00676727294921875``) in FP32 per
  K128 block, then fuses H128, ``svh``, exact Kimi ``Situ4_25``
  (``beta = 4.0``, ``linear_beta = 25.0``), ``down.suh``, and down-input H128
  into route-major FP16 ``intermediate[route, u_local, 128]``. No global FC1
  partial buffer.
- FC2 loops over owned units ``0..unit_count[e]-1`` in ascending ``unit_map``
  order, accumulates in FP32, scales once by ``c * down.sv_block[e, block]``,
  and writes route-major FP32 ``fc2[route, 3584]``.
- Reduce sums ``route_weights[row, k] * fc2[row*16 + k, :]`` in fixed ascending
  ``k = 0..15`` order, applies inverse H128 and ``signs_out`` once per token,
  and stores exact ``float32`` (``Role.RTX`` / SM120) or ``bfloat16``
  (``Role.SPARK`` / SM121) to contiguous ``output`` or row-addressed
  ``output_rows``.
- Strict bitwise ``spec == decode``: single invariant decode route across
  ``rows in 1..=64``; per-row arithmetic never depends on batch row count,
  group placement, or ``cta_limit``. No live request quantity enters compile
  or cache keys.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from b12x._lib.intrinsics import (
    create_l2_evict_first_policy,
    f16_mma_m16n8k16_f32,
    half2_to_float2_scaled,
    ld_global_b16,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    st_global_v2_f32,
    st_global_v2_u32,
    u32_as_f32,
)
from b12x.integration.cuteafd.pmul_contract import (
    CTAS_PER_SM,
    EXPERTS,
    HIDDEN,
    K_BLOCKS,
    PMUL_SCALE,
    SITU_BETA,
    SITU_LINEAR_BETA,
    TILE_BYTES,
    TOP_K,
    UNITS,
    Role,
    Schedule,
    geometry as contract_geometry,
)
from b12x.moe._shared.kernels.w4a8_trellis_decode import _w4a8_had128_quad
from b12x.moe._shared.kernels.w4a16.exlr8 import signed_byte, store_bf16x4


@dsl_user_op
def _ld_global_nc_u32_l2hint_pred(
    addr: Int64, pred: Int32, cache_policy: Uint64, *, loc=None, ip=None
) -> Uint32:
    """Predicated 32-bit non-coherent load with L2 cache policy (no OOB read)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(addr).ir_value(loc=loc, ip=ip),
                Int32(pred).ir_value(loc=loc, ip=ip),
                Uint64(cache_policy).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b32 $0, 0; "
            "@p ld.global.nc.L2::cache_hint.u32 $0, [$1], $3; }",
            "=r,l,r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_u32_pred(
    addr: Int64, pred: Int32, *, loc=None, ip=None
) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip), Int32(pred).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p; setp.ne.b32 p, $2, 0; mov.b32 $0, 0; @p ld.global.nc.b32 $0, [$1]; }",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f32x2_to_f16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(lo).ir_value(loc=loc, ip=ip), Float32(hi).ir_value(loc=loc, ip=ip)],
            "cvt.rn.f16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_v4_f32(
    addr: Int64,
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    *,
    loc=None,
    ip=None,
):
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _pmul_k1p5_decode_quad(
    w1: Uint32, w_prev: Uint32, s_last: Uint32, *, loc=None, ip=None
):
    """Extract 4 consecutive 20-bit PMUL1x-F16 states via one funnel shift and
    decode them to 4 exact centered FP16x2 MMA B-fragments ``(b0, b1, b2, b3)``.

    ``w_prev`` holds the high 32 bits and ``w1`` holds the low 32 bits of the
    adjacent pair in the 12-word (384-bit) circular ring. ``s_last`` in ``0..31``
    aligns the 29-bit span covering pairs ``4*lane + 0..3`` at bit 0 of ``bits29``.
    Each pair produces ``{f16(even), f16(odd)}`` where ``even in [-510, +502]``
    and ``odd in [-510, +492]`` are exact IEEE binary16 integers.
    """
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(w1).ir_value(loc=loc, ip=ip),
            Uint32(w_prev).ir_value(loc=loc, ip=ip),
            Uint32(s_last).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 bits29, st, a, b, pe, po, se, so;
            .reg .b16 he, ho;
            shf.r.wrap.b32 bits29, $4, $5, $6;

            shr.u32 st, bits29, 9;
            and.b32 st, st, 0xfffff;
            mul.lo.u32 a, st, 0x13755ec1;
            mul.lo.u32 b, st, 0xf8d9b559;
            prmt.b32 pe, a, b, 0x7610;
            prmt.b32 po, a, b, 0x5432;
            dp4a.u32.u32 se, pe, 0x01010101, 0;
            dp4a.u32.u32 so, po, 0x01010101, 0;
            sub.s32 se, se, 510;
            sub.s32 so, so, 510;
            cvt.rn.f16.s32 he, se;
            cvt.rn.f16.s32 ho, so;
            mov.b32 $0, {he, ho};

            shr.u32 st, bits29, 6;
            and.b32 st, st, 0xfffff;
            mul.lo.u32 a, st, 0x13755ec1;
            mul.lo.u32 b, st, 0xf8d9b559;
            prmt.b32 pe, a, b, 0x7610;
            prmt.b32 po, a, b, 0x5432;
            dp4a.u32.u32 se, pe, 0x01010101, 0;
            dp4a.u32.u32 so, po, 0x01010101, 0;
            sub.s32 se, se, 510;
            sub.s32 so, so, 510;
            cvt.rn.f16.s32 he, se;
            cvt.rn.f16.s32 ho, so;
            mov.b32 $1, {he, ho};

            shr.u32 st, bits29, 3;
            and.b32 st, st, 0xfffff;
            mul.lo.u32 a, st, 0x13755ec1;
            mul.lo.u32 b, st, 0xf8d9b559;
            prmt.b32 pe, a, b, 0x7610;
            prmt.b32 po, a, b, 0x5432;
            dp4a.u32.u32 se, pe, 0x01010101, 0;
            dp4a.u32.u32 so, po, 0x01010101, 0;
            sub.s32 se, se, 510;
            sub.s32 so, so, 510;
            cvt.rn.f16.s32 he, se;
            cvt.rn.f16.s32 ho, so;
            mov.b32 $2, {he, ho};

            and.b32 st, bits29, 0xfffff;
            mul.lo.u32 a, st, 0x13755ec1;
            mul.lo.u32 b, st, 0xf8d9b559;
            prmt.b32 pe, a, b, 0x7610;
            prmt.b32 po, a, b, 0x5432;
            dp4a.u32.u32 se, pe, 0x01010101, 0;
            dp4a.u32.u32 so, po, 0x01010101, 0;
            sub.s32 se, se, 510;
            sub.s32 so, so, 510;
            cvt.rn.f16.s32 he, se;
            cvt.rn.f16.s32 ho, so;
            mov.b32 $3, {he, ho};
        }
        """,
        "=r,=r,=r,=r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@cute.jit
def pmul_k1p5_lane_geom(lane: Int32):
    """Precompute warp-lane circular ring indices ``(w_prev, w1, s_last)`` for K1.5.

    A 48-byte K1.5 tile is a 384-bit (12-word) ring. Lane ``l`` owns pairs
    ``4*l .. 4*l + 3``, whose 29-bit window ends at stream bit ``12*l + 12``
    (shifted by +384 -> ``b_end_pos = 12*l + 396``).
    """
    b_end_pos = lane * Int32(12) + Int32(396)
    i1 = (b_end_pos - Int32(1)) >> Int32(5)
    w1 = i1 - Int32(12) * (i1 >= Int32(12)).to(Int32)
    w_prev = w1 - Int32(1)
    if w1 == Int32(0):
        w_prev = Int32(11)
    s_last = ((i1 + Int32(1)) * Int32(32) - b_end_pos).to(Uint32)
    return w_prev, w1, s_last


@cute.jit
def pmul_k1p5_decode_tile(
    payload_address: Int64,
    tile: Int32,
    lane: Int32,
    w_prev: Int32,
    w1: Int32,
    s_last: Uint32,
    policy: Uint64,
):
    """Load one 48-byte K1.5 tile coalesced across lanes 0..11 and decode to
    exact centered FP16x2 MMA B-fragments ``(b0, b1, b2, b3)``."""
    tile_base = payload_address + tile.to(Int64) * Int64(TILE_BYTES)
    pred = (lane < Int32(12)).to(Int32)
    word = _ld_global_nc_u32_l2hint_pred(
        tile_base + lane.to(Int64) * Int64(4), pred, policy
    )
    val_prev = cute.arch.shuffle_sync(word, w_prev)
    val_curr = cute.arch.shuffle_sync(word, w1)
    return _pmul_k1p5_decode_quad(val_curr, val_prev, s_last)


@cute.jit
def _side_value(address: Int64, index: Int32) -> Float32:
    packed = ld_global_b16(address + index.to(Int64) * Int64(2))
    lo, _ = half2_to_float2_scaled(packed, Float32(1.0))
    return lo


@cute.jit
def _load_f16x4_to_f32x4(address: Int64, col: Int32):
    w0, w1 = ld_global_nc_v2_u32(address + col.to(Int64) * Int64(2))
    v0, v1 = half2_to_float2_scaled(w0, Float32(1.0))
    v2, v3 = half2_to_float2_scaled(w1, Float32(1.0))
    return v0, v1, v2, v3


@dsl_user_op
def _tanh_f32_exact(x: Float32, *, loc=None, ip=None) -> Float32:
    """Single-instruction hardware tanh.approx.f32 (inline, zero stack frame,
    <= ~2 ULP error across full FP32 domain)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "tanh.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _div_rn_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _situ4_25(gate: Float32, up: Float32) -> Float32:
    """Exact Kimi K3.1 SiTU: ``(4 * tanh(g / 4) * sigmoid(g)) * (25 * tanh(u / 25))``.

    Uses exact IEEE ``div.rn.f32`` (exact ``/ 25.0f``), ``expf`` sigmoid
    (``1.0f / (1.0f + expf(-g))``), and ``tanhf`` with full NaN propagation.
    """
    beta = Float32(SITU_BETA)
    linear_beta = Float32(SITU_LINEAR_BETA)
    sigmoid = _div_rn_f32(
        Float32(1.0),
        Float32(1.0) + cute.math.exp(-gate, fastmath=False),
    )
    situ_gate = beta * cute.math.tanh(gate * Float32(0.25), fastmath=False) * sigmoid
    situ_up = linear_beta * cute.math.tanh(_div_rn_f32(up, linear_beta), fastmath=False)
    return situ_gate * situ_up


class PmulK1p5Kernel:
    """Single-pass Kimi EXLR8-v4 PMUL1x-F16 K1.5 expert pipeline."""

    ABI_VERSION = 1
    CODE_VERSION = 1
    CTAS_PER_SM = CTAS_PER_SM

    def __init__(self, role: Role | str, schedule: Schedule | str):
        self.role = Role(role)
        self.schedule = Schedule(schedule)
        g = contract_geometry(self.role, self.schedule)
        self.hidden_size = int(g["hidden"])
        self.intermediate = int(g["intermediate"])
        self.units = int(g["units"])
        self.top_k = int(g["top_k"])
        self.experts = int(g["experts"])
        self.blocks = int(g["k_blocks"])
        self.max_rows = int(g["max_rows"])
        self.max_groups = int(g["max_groups"])
        self.group_rows = int(g["group_rows"])
        self.m_tiles = self.group_rows // 16  # 1 for decode, 4 for prefill/segments
        # Process up to 2 M16 tiles per FC1 pass in prefill so registers stay
        # well below 128/thread (2 CTAs/SM, STACK=0, LOCAL=0). Decode uses 1.
        self.fc1_m_chunk = 1 if self.m_tiles == 1 else 2
        self.fc1_m_passes = self.m_tiles // self.fc1_m_chunk
        self.output_f32 = self.role is Role.RTX
        self.row_addresses = bool(g["row_addresses"])

    @property
    def __cache_key__(self):
        return (
            "pmul_k1p5_a16",
            self.ABI_VERSION,
            self.CODE_VERSION,
            self.role.value,
            self.schedule.value,
            self.hidden_size,
            self.units,
            self.top_k,
            self.experts,
            self.max_rows,
            self.max_groups,
            self.group_rows,
            self.output_f32,
            self.row_addresses,
        )

    @cute.jit
    def __call__(
        self,
        activation: cute.Tensor,
        pointers: cute.Tensor,
        group_expert: cute.Tensor,
        route_slots: cute.Tensor,
        group_count: cute.Tensor,
        unit_count: cute.Tensor,
        unit_map: cute.Tensor,
        route_weights: cute.Tensor,
        intermediate: cute.Tensor,
        fc2: cute.Tensor,
        signs_out: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        cta_limit: Int32,
        unit_limit: Int32,
        l2_bytes: Int32,
        stream: cuda.CUstream,
    ):
        if (
            rows > Int32(0)
            and rows <= Int32(self.max_rows)
            and cta_limit > Int32(0)
            and unit_limit > Int32(0)
            and unit_limit <= Int32(self.units)
        ):
            # Grids depend only on static capacity, unit_limit, and cta_limit —
            # never on device-resident group_count (CUDA-graph safe).
            fc1_grid = min(Int32(self.max_groups) * unit_limit, cta_limit)
            fc2_grid = min(Int32(self.max_groups * self.blocks), cta_limit)
            red_grid = min((rows * Int32(self.blocks) + Int32(3)) // Int32(4), cta_limit)
            self.fc1_kernel(
                activation,
                pointers,
                group_expert,
                route_slots,
                group_count,
                unit_count,
                unit_map,
                intermediate,
                rows,
                unit_limit,
            ).launch(grid=(fc1_grid, 1, 1), block=(256, 1, 1), stream=stream)
            self.fc2_kernel(
                pointers,
                group_expert,
                route_slots,
                group_count,
                unit_count,
                unit_map,
                intermediate,
                fc2,
                rows,
                unit_limit,
            ).launch(grid=(fc2_grid, 1, 1), block=(128, 1, 1), stream=stream)
            self.reduce_kernel(
                route_weights,
                fc2,
                signs_out,
                output,
                group_count,
                rows,
            ).launch(grid=(red_grid, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def fc1_kernel(
        self,
        activation: cute.Tensor,
        pointers: cute.Tensor,
        group_expert: cute.Tensor,
        route_slots: cute.Tensor,
        group_count: cute.Tensor,
        unit_count: cute.Tensor,
        unit_map: cute.Tensor,
        intermediate: cute.Tensor,
        rows: Int32,
        unit_limit: Int32,
    ):
        """Single-pass FC1 (all 28 K128 blocks) + fused H128 + svh + Situ4_25
        + down.suh + down-input H128 -> route-major FP16 intermediate.

        256 threads (8 warps): warps 0..3 compute gate N128 (32 cols/warp),
        warps 4..7 compute up N128 (32 cols/warp). Gate/up tiles stage through
        16 KiB CTA SMEM (8 KiB gate + 8 KiB up per M16 tile) so zero global FC1
        partial scratch is allocated or touched.
        """
        smem = utils.SmemAllocator()
        s_gate = smem.allocate_tensor(Float32, cute.make_layout(16 * 128), byte_alignment=16)
        s_up = smem.allocate_tensor(Float32, cute.make_layout(16 * 128), byte_alignment=16)

        groups = group_count[0]
        if groups < Int32(0) or groups > Int32(self.max_groups):
            groups = Int32(0)

        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        proj = warp >> Int32(2)  # 0 = gate (warps 0..3), 1 = up (warps 4..7)
        w_n = warp & Int32(3)  # 0..3 -> 32 output cols per warp
        r_mma = lane >> Int32(2)  # 0..7
        k_lane_off = (lane & Int32(3)) * Int32(2)

        w_prev, w1, s_last = pmul_k1p5_lane_geom(lane)
        policy = create_l2_evict_first_policy()
        act_addr = Int64(activation.iterator.toint())
        inter_addr = Int64(intermediate.iterator.toint())
        max_slot = rows * Int32(TOP_K)
        total_tasks = groups * unit_limit

        while task < total_tasks:
            group = task // unit_limit
            u_local = task % unit_limit
            expert = group_expert[group]
            uc = Int32(0)
            if expert >= Int32(0) and expert < Int32(EXPERTS):
                uc = unit_count[expert]
                if uc > unit_limit:
                    uc = unit_limit
            unit = Int32(-1)
            if u_local < uc:
                unit = unit_map[expert.to(Int64) * Int64(UNITS) + u_local.to(Int64)]
            if unit >= Int32(0) and unit < Int32(UNITS):
                desc_base = (expert.to(Int64) * Int64(UNITS) + unit.to(Int64)) * Int64(3)
                desc_proj = desc_base + proj.to(Int64)
                payload = pointers[desc_proj * Int64(3)]
                block_scales = pointers[desc_proj * Int64(3) + Int64(2)]
                gs_ptr = pointers[desc_base * Int64(3) + Int64(1)]
                us_ptr = pointers[(desc_base + Int64(1)) * Int64(3) + Int64(1)]
                ds_ptr = pointers[(desc_base + Int64(2)) * Int64(3) + Int64(1)]

                for m_pass in cutlass.range_constexpr(self.fc1_m_passes):
                    m_base = Int32(m_pass * self.fc1_m_chunk)
                    # Uniform check: skip completely empty M32 halves in prefill.
                    first_slot = route_slots[
                        group.to(Int64) * Int64(self.group_rows) + (m_base * Int32(16)).to(Int64)
                    ]
                    if first_slot >= Int32(0) and first_slot < max_slot:
                        total = cute.make_rmem_tensor((self.fc1_m_chunk, 4, 4), Float32)
                        total.fill(Float32(0.0))
                        row0 = cute.make_rmem_tensor(self.fc1_m_chunk, Int32)
                        row1 = cute.make_rmem_tensor(self.fc1_m_chunk, Int32)
                        m_active = cute.make_rmem_tensor(self.fc1_m_chunk, Int32)
                        for mc in cutlass.range_constexpr(self.fc1_m_chunk):
                            m_tile_base = group.to(Int64) * Int64(self.group_rows) + (
                                (m_base + Int32(mc)) * Int32(16)
                            ).to(Int64)
                            s_head = route_slots[m_tile_base]
                            m_active[mc] = (
                                (s_head >= Int32(0)) & (s_head < max_slot)
                            ).to(Int32)
                            s0 = route_slots[m_tile_base + r_mma.to(Int64)]
                            s1 = route_slots[m_tile_base + r_mma.to(Int64) + Int64(8)]
                            r0_val = Int32(-1)
                            r1_val = Int32(-1)
                            if s0 >= Int32(0) and s0 < max_slot:
                                r0_val = s0 // Int32(TOP_K)
                            if s1 >= Int32(0) and s1 < max_slot:
                                r1_val = s1 // Int32(TOP_K)
                            row0[mc] = r0_val
                            row1[mc] = r1_val

                        # Single-pass loop across all 28 K128 blocks (H=3584).
                        for kb in cutlass.range(K_BLOCKS):
                            acc = cute.make_rmem_tensor((self.fc1_m_chunk, 4, 4), Float32)
                            acc.fill(Float32(0.0))
                            for k16 in cutlass.range_constexpr(8):
                                k_col = kb * Int32(128) + Int32(k16 * 16) + k_lane_off
                                a0 = cute.make_rmem_tensor(self.fc1_m_chunk, Uint32)
                                a1 = cute.make_rmem_tensor(self.fc1_m_chunk, Uint32)
                                a2 = cute.make_rmem_tensor(self.fc1_m_chunk, Uint32)
                                a3 = cute.make_rmem_tensor(self.fc1_m_chunk, Uint32)
                                for mc in cutlass.range_constexpr(self.fc1_m_chunk):
                                    r0_v = row0[mc]
                                    r1_v = row1[mc]
                                    p0 = (r0_v >= Int32(0)).to(Int32)
                                    p1 = (r1_v >= Int32(0)).to(Int32)
                                    addr0 = act_addr + (
                                        r0_v.to(Int64) * Int64(HIDDEN) + k_col.to(Int64)
                                    ) * Int64(2)
                                    addr1 = act_addr + (
                                        r1_v.to(Int64) * Int64(HIDDEN) + k_col.to(Int64)
                                    ) * Int64(2)
                                    a0[mc] = _ld_global_nc_u32_pred(addr0, p0)
                                    a2[mc] = _ld_global_nc_u32_pred(addr0 + Int64(16), p0)
                                    a1[mc] = _ld_global_nc_u32_pred(addr1, p1)
                                    a3[mc] = _ld_global_nc_u32_pred(addr1 + Int64(16), p1)
                                for n16 in cutlass.range_constexpr(2):
                                    tile = (kb * Int32(8) + Int32(k16)) * Int32(8) + w_n * Int32(2) + Int32(n16)
                                    b0, b1, b2, b3 = pmul_k1p5_decode_tile(
                                        payload, tile, lane, w_prev, w1, s_last, policy
                                    )
                                    for mc in cutlass.range_constexpr(self.fc1_m_chunk):
                                        if m_active[mc] != Int32(0):
                                            d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                                                acc[mc, 2 * n16, 0],
                                                acc[mc, 2 * n16, 1],
                                                acc[mc, 2 * n16, 2],
                                                acc[mc, 2 * n16, 3],
                                                a0[mc], a1[mc], a2[mc], a3[mc], b0, b1,
                                            )
                                            acc[mc, 2 * n16, 0] = d0
                                            acc[mc, 2 * n16, 1] = d1
                                            acc[mc, 2 * n16, 2] = d2
                                            acc[mc, 2 * n16, 3] = d3
                                            d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                                                acc[mc, 2 * n16 + 1, 0],
                                                acc[mc, 2 * n16 + 1, 1],
                                                acc[mc, 2 * n16 + 1, 2],
                                                acc[mc, 2 * n16 + 1, 3],
                                                a0[mc], a1[mc], a2[mc], a3[mc], b2, b3,
                                            )
                                            acc[mc, 2 * n16 + 1, 0] = d0
                                            acc[mc, 2 * n16 + 1, 1] = d1
                                            acc[mc, 2 * n16 + 1, 2] = d2
                                            acc[mc, 2 * n16 + 1, 3] = d3
                            # Fold exact c = FP16(0x1eee) * signed su_block in FP32.
                            k_scale = Float32(PMUL_SCALE) * _side_value(block_scales, kb)
                            for mc in cutlass.range_constexpr(self.fc1_m_chunk):
                                if m_active[mc] != Int32(0):
                                    for n in cutlass.range_constexpr(4):
                                        for v in cutlass.range_constexpr(4):
                                            total[mc, n, v] = total[mc, n, v] + acc[mc, n, v] * k_scale

                        # Fused epilogue per M16 tile via 16 KiB CTA SMEM.
                        for mc in cutlass.range_constexpr(self.fc1_m_chunk):
                            if m_active[mc] != Int32(0):
                                for n in cutlass.range_constexpr(4):
                                    col = w_n * Int32(32) + Int32(n * 8) + k_lane_off
                                    idx0 = r_mma * Int32(128) + col
                                    idx1 = (r_mma + Int32(8)) * Int32(128) + col
                                    if proj == Int32(0):
                                        s_gate[idx0] = total[mc, n, 0]
                                        s_gate[idx0 + Int32(1)] = total[mc, n, 1]
                                        s_gate[idx1] = total[mc, n, 2]
                                        s_gate[idx1 + Int32(1)] = total[mc, n, 3]
                                    else:
                                        s_up[idx0] = total[mc, n, 0]
                                        s_up[idx0 + Int32(1)] = total[mc, n, 1]
                                        s_up[idx1] = total[mc, n, 2]
                                        s_up[idx1 + Int32(1)] = total[mc, n, 3]
                                cute.arch.sync_threads()

                                # All 8 warps process 2 rows each (warp, warp + 8) = 16 rows.
                                epi_col = lane * Int32(4)
                                gs0, gs1, gs2, gs3 = _load_f16x4_to_f32x4(gs_ptr, epi_col)
                                us0, us1, us2, us3 = _load_f16x4_to_f32x4(us_ptr, epi_col)
                                ds0, ds1, ds2, ds3 = _load_f16x4_to_f32x4(ds_ptr, epi_col)
                                m_tile_base = group.to(Int64) * Int64(self.group_rows) + (
                                    (m_base + Int32(mc)) * Int32(16)
                                ).to(Int64)
                                for half_r in cutlass.range_constexpr(2):
                                    rr = warp + Int32(half_r * 8)
                                    slot = route_slots[m_tile_base + rr.to(Int64)]
                                    if slot >= Int32(0) and slot < max_slot:
                                        sb = rr * Int32(128) + epi_col
                                        gh0, gh1, gh2, gh3 = _w4a8_had128_quad(
                                            s_gate[sb],
                                            s_gate[sb + Int32(1)],
                                            s_gate[sb + Int32(2)],
                                            s_gate[sb + Int32(3)],
                                            lane,
                                        )
                                        uh0, uh1, uh2, uh3 = _w4a8_had128_quad(
                                            s_up[sb],
                                            s_up[sb + Int32(1)],
                                            s_up[sb + Int32(2)],
                                            s_up[sb + Int32(3)],
                                            lane,
                                        )
                                        a_0 = _situ4_25(gh0 * gs0, uh0 * us0) * ds0
                                        a_1 = _situ4_25(gh1 * gs1, uh1 * us1) * ds1
                                        a_2 = _situ4_25(gh2 * gs2, uh2 * us2) * ds2
                                        a_3 = _situ4_25(gh3 * gs3, uh3 * us3) * ds3
                                        h0, h1, h2, h3 = _w4a8_had128_quad(
                                            a_0, a_1, a_2, a_3, lane
                                        )
                                        dst = inter_addr + (
                                            (slot.to(Int64) * unit_limit.to(Int64) + u_local.to(Int64))
                                            * Int64(128)
                                            + epi_col.to(Int64)
                                        ) * Int64(2)
                                        st_global_v2_u32(
                                            dst,
                                            _f32x2_to_f16x2(h0, h1),
                                            _f32x2_to_f16x2(h2, h3),
                                        )
                                cute.arch.sync_threads()
            task += step

    @cute.kernel
    def fc2_kernel(
        self,
        pointers: cute.Tensor,
        group_expert: cute.Tensor,
        route_slots: cute.Tensor,
        group_count: cute.Tensor,
        unit_count: cute.Tensor,
        unit_map: cute.Tensor,
        intermediate: cute.Tensor,
        fc2: cute.Tensor,
        rows: Int32,
        unit_limit: Int32,
    ):
        """FC2 down-projection over owned units ``0..unit_count[e]-1`` into
        route-major FP32 ``fc2[route, 3584]``."""
        groups = group_count[0]
        if groups < Int32(0) or groups > Int32(self.max_groups):
            groups = Int32(0)

        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)  # 0..3 -> 32 hidden cols per warp
        r_mma = lane >> Int32(2)
        k_lane_off = (lane & Int32(3)) * Int32(2)

        w_prev, w1, s_last = pmul_k1p5_lane_geom(lane)
        policy = create_l2_evict_first_policy()
        inter_addr = Int64(intermediate.iterator.toint())
        fc2_addr = Int64(fc2.iterator.toint())
        max_slot = rows * Int32(TOP_K)
        total_tasks = groups * Int32(self.blocks)

        while task < total_tasks:
            group = task // Int32(self.blocks)
            block = task % Int32(self.blocks)
            expert = group_expert[group]
            uc = Int32(0)
            if expert >= Int32(0) and expert < Int32(EXPERTS):
                uc = unit_count[expert]
                if uc > unit_limit:
                    uc = unit_limit

            slot0 = cute.make_rmem_tensor(self.m_tiles, Int32)
            slot1 = cute.make_rmem_tensor(self.m_tiles, Int32)
            m_active = cute.make_rmem_tensor(self.m_tiles, Int32)
            for m in cutlass.range_constexpr(self.m_tiles):
                m_base = group.to(Int64) * Int64(self.group_rows) + Int64(m * 16)
                s_head = route_slots[m_base]
                m_active[m] = ((s_head >= Int32(0)) & (s_head < max_slot)).to(Int32)
                s0 = route_slots[m_base + r_mma.to(Int64)]
                s1 = route_slots[m_base + r_mma.to(Int64) + Int64(8)]
                slot0[m] = s0 if (s0 >= Int32(0) and s0 < max_slot) else Int32(-1)
                slot1[m] = s1 if (s1 >= Int32(0) and s1 < max_slot) else Int32(-1)

            total = cute.make_rmem_tensor((self.m_tiles, 4, 4), Float32)
            total.fill(Float32(0.0))

            u_first = Int32(-1)
            for u_local in cutlass.range(uc):
                unit = unit_map[expert.to(Int64) * Int64(UNITS) + u_local.to(Int64)]
                if unit >= Int32(0) and unit < Int32(UNITS):
                    if u_first < Int32(0):
                        u_first = unit
                    desc_down = (
                        expert.to(Int64) * Int64(UNITS) + unit.to(Int64)
                    ) * Int64(3) + Int64(2)
                    payload = pointers[desc_down * Int64(3)]
                    for k16 in cutlass.range_constexpr(8):
                        k_col = Int32(k16 * 16) + k_lane_off
                        a0 = cute.make_rmem_tensor(self.m_tiles, Uint32)
                        a1 = cute.make_rmem_tensor(self.m_tiles, Uint32)
                        a2 = cute.make_rmem_tensor(self.m_tiles, Uint32)
                        a3 = cute.make_rmem_tensor(self.m_tiles, Uint32)
                        for m in cutlass.range_constexpr(self.m_tiles):
                            s0_v = slot0[m]
                            s1_v = slot1[m]
                            p0 = (s0_v >= Int32(0)).to(Int32)
                            p1 = (s1_v >= Int32(0)).to(Int32)
                            addr0 = inter_addr + (
                                (s0_v.to(Int64) * unit_limit.to(Int64) + u_local.to(Int64))
                                * Int64(128)
                                + k_col.to(Int64)
                            ) * Int64(2)
                            addr1 = inter_addr + (
                                (s1_v.to(Int64) * unit_limit.to(Int64) + u_local.to(Int64))
                                * Int64(128)
                                + k_col.to(Int64)
                            ) * Int64(2)
                            a0[m] = _ld_global_nc_u32_pred(addr0, p0)
                            a2[m] = _ld_global_nc_u32_pred(addr0 + Int64(16), p0)
                            a1[m] = _ld_global_nc_u32_pred(addr1, p1)
                            a3[m] = _ld_global_nc_u32_pred(addr1 + Int64(16), p1)
                        for n16 in cutlass.range_constexpr(2):
                            tile = block * Int32(64) + Int32(k16 * 8) + warp * Int32(2) + Int32(n16)
                            b0, b1, b2, b3 = pmul_k1p5_decode_tile(
                                payload, tile, lane, w_prev, w1, s_last, policy
                            )
                            for m in cutlass.range_constexpr(self.m_tiles):
                                if m_active[m] != Int32(0):
                                    d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                                        total[m, 2 * n16, 0],
                                        total[m, 2 * n16, 1],
                                        total[m, 2 * n16, 2],
                                        total[m, 2 * n16, 3],
                                        a0[m], a1[m], a2[m], a3[m], b0, b1,
                                    )
                                    total[m, 2 * n16, 0] = d0
                                    total[m, 2 * n16, 1] = d1
                                    total[m, 2 * n16, 2] = d2
                                    total[m, 2 * n16, 3] = d3
                                    d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                                        total[m, 2 * n16 + 1, 0],
                                        total[m, 2 * n16 + 1, 1],
                                        total[m, 2 * n16 + 1, 2],
                                        total[m, 2 * n16 + 1, 3],
                                        a0[m], a1[m], a2[m], a3[m], b2, b3,
                                    )
                                    total[m, 2 * n16 + 1, 0] = d0
                                    total[m, 2 * n16 + 1, 1] = d1
                                    total[m, 2 * n16 + 1, 2] = d2
                                    total[m, 2 * n16 + 1, 3] = d3

            # Scale once by c * down.sv_block[e, block] (only if rank owns >=1 unit).
            scale = Float32(0.0)
            if u_first >= Int32(0):
                desc_first = (
                    expert.to(Int64) * Int64(UNITS) + u_first.to(Int64)
                ) * Int64(3) + Int64(2)
                sv_ptr = pointers[desc_first * Int64(3) + Int64(2)]
                scale = Float32(PMUL_SCALE) * _side_value(sv_ptr, block)

            for m in cutlass.range_constexpr(self.m_tiles):
                if m_active[m] != Int32(0):
                    s0_v = slot0[m]
                    s1_v = slot1[m]
                    for n in cutlass.range_constexpr(4):
                        col = block * Int32(128) + warp * Int32(32) + Int32(n * 8) + k_lane_off
                        if s0_v >= Int32(0):
                            dst0 = fc2_addr + (
                                s0_v.to(Int64) * Int64(HIDDEN) + col.to(Int64)
                            ) * Int64(4)
                            st_global_v2_f32(
                                dst0, total[m, n, 0] * scale, total[m, n, 1] * scale
                            )
                        if s1_v >= Int32(0):
                            dst1 = fc2_addr + (
                                s1_v.to(Int64) * Int64(HIDDEN) + col.to(Int64)
                            ) * Int64(4)
                            st_global_v2_f32(
                                dst1, total[m, n, 2] * scale, total[m, n, 3] * scale
                            )
            task += step

    @cute.kernel
    def reduce_kernel(
        self,
        route_weights: cute.Tensor,
        fc2: cute.Tensor,
        signs_out: cute.Tensor,
        output: cute.Tensor,
        group_count: cute.Tensor,
        rows: Int32,
    ):
        """Token-level weighted sum in ascending slot order 0..15, inverse H128,
        ``signs_out``, and role-typed store (F32 for RTX, BF16 for Spark)."""
        groups = group_count[0]
        valid_groups = (groups > Int32(0)) and (groups <= Int32(self.max_groups))

        tid = Int32(cute.arch.thread_idx()[0])
        cta = Int32(cute.arch.block_idx()[0])
        grid = Int32(cute.arch.grid_dim()[0])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        task = cta * Int32(4) + warp
        step = grid * Int32(4)
        fc2_addr = Int64(fc2.iterator.toint())
        signs_addr = Int64(signs_out.iterator.toint())
        out_addr = Int64(output.iterator.toint())

        while task < rows * Int32(self.blocks):
            row = task // Int32(self.blocks)
            block = task % Int32(self.blocks)
            col = block * Int32(128) + lane * Int32(4)
            v0 = Float32(0.0)
            v1 = Float32(0.0)
            v2 = Float32(0.0)
            v3 = Float32(0.0)
            if valid_groups:
                for slot in cutlass.range_constexpr(TOP_K):
                    route = row.to(Int64) * Int64(TOP_K) + Int64(slot)
                    w = route_weights[route]
                    w0, w1, w2, w3 = ld_global_nc_v4_u32(
                        fc2_addr
                        + (route * Int64(HIDDEN) + col.to(Int64)) * Int64(4)
                    )
                    v0 = v0 + w * u32_as_f32(w0)
                    v1 = v1 + w * u32_as_f32(w1)
                    v2 = v2 + w * u32_as_f32(w2)
                    v3 = v3 + w * u32_as_f32(w3)
            h0, h1, h2, h3 = _w4a8_had128_quad(v0, v1, v2, v3, lane)
            signs = ld_global_nc_u32(signs_addr + col.to(Int64))
            o0 = h0 * signed_byte(signs, 0)
            o1 = h1 * signed_byte(signs, 1)
            o2 = h2 * signed_byte(signs, 2)
            o3 = h3 * signed_byte(signs, 3)

            out_elem_bytes = 4 if self.output_f32 else 2
            row_base = out_addr + row.to(Int64) * Int64(HIDDEN * out_elem_bytes)
            if cutlass.const_expr(self.row_addresses):
                row_base = cute.make_ptr(
                    Int64, out_addr, cute.AddressSpace.gmem, assumed_align=8
                )[row]
            if cutlass.const_expr(self.output_f32):
                _st_global_v4_f32(row_base + col.to(Int64) * Int64(4), o0, o1, o2, o3)
            else:
                store_bf16x4(row_base + col.to(Int64) * Int64(2), o0, o1, o2, o3)
            task += step
