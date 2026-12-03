"""K3-specific tensor-core math for the standalone dense MLA kernel.

The score fragment is deliberately transposed: a warp places sixteen cache
records in the hardware-M dimension and one tile of K3 query heads in
hardware-N.  With the default eight-head tile four warps cover one 64-record
window without padding away half of an MMA tile; a sixteen-head tile instead
keeps all sixteen PV rows live (no half-empty value MMA) and halves the number
of KV streams, at the cost of two output fragments per lane.  The output
fragment is converted back to ordinary head-row ownership before the PV
epilogue.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    atomic_max_shared_f32,
    bfloat2_habs2,
    bfloat2_hmax2,
    bfloat2_hmax_to_f32,
    byte_perm,
    cp_async4_shared_global,
    cvt_f32_to_e4m3,
    fabs_f32,
    fmax_f32,
    fmin_f32,
    fp8_e4m3_to_f32,
    get_ptr_as_int64,
    ld_shared_f32,
    ld_shared_u32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x2_b16,
    ldmatrix_m8n8x4_b16,
    mma_m16n8k16_f32_bf16,
    mma_m16n8k32_f32_e4m3,
    st_global_v4_u32,
    st_shared_bf16_from_f32,
    st_shared_f32,
    st_shared_u8,
)

from ._layout import (
    CANDIDATES_PER_CHUNK,
    HEADS_PER_TILE,
    MATH_WARPS_PER_QUERY,
)

_FP8_MAX = 448.0
_MASK = -1.0e30


@dsl_user_op
def exp2_approx(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def log2_approx(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "lg2.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _load_shared_u16(addr: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.u16 $0, [$1];",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def stage_absorbed_query(
    q_bytes: cute.Tensor,
    q_smem_addr: Int32,
    q_start: Int32,
    head_base: Int32,
    total_q: Int32,
    math_tid: Int32,
    q_stride_row_bytes: Int64,
    q_stride_head_bytes: Int64,
    *,
    num_heads: cutlass.Constexpr,
    query_tile: cutlass.Constexpr,
    heads_per_tile: cutlass.Constexpr,
    record_bytes: cutlass.Constexpr,
    record_stride_bytes: cutlass.Constexpr,
    math_threads: cutlass.Constexpr,
):
    """Asynchronously stage every absorbed query record exactly once."""
    segments_per_record = record_bytes // 16
    total_segments = query_tile * heads_per_tile * segments_per_record
    segment = math_tid
    while segment < Int32(total_segments):
        record = segment // Int32(segments_per_record)
        byte_in_record = (segment - record * Int32(segments_per_record)) * Int32(16)
        query_slot = record // Int32(heads_per_tile)
        local_head = record - query_slot * Int32(heads_per_tile)
        query_row = q_start + query_slot
        safe_row = query_row
        if query_row >= total_q:
            safe_row = Int32(0)
        safe_head = head_base + local_head
        if safe_head >= Int32(num_heads):
            safe_head = head_base
        source_offset = (
            safe_row.to(Int64) * q_stride_row_bytes
            + safe_head.to(Int64) * q_stride_head_bytes
            + byte_in_record.to(Int64)
        )
        destination = q_smem_addr + record * Int32(record_stride_bytes) + byte_in_record
        cp_async4_shared_global(
            destination,
            get_ptr_as_int64(q_bytes, source_offset),
        )
        segment += Int32(math_threads)
    cute.arch.cp_async_commit_group()
    cute.arch.cp_async_wait_group(0)
    cute.arch.barrier(barrier_id=1, number_of_threads=math_threads)


@cute.jit
def qk_fp8(
    qk,
    q_smem_addr: Int32,
    kv_smem_addr: Int32,
    local_warp: Int32,
    lane: Int32,
    *,
    record_stride_bytes: cutlass.Constexpr,
    qk_dim: cutlass.Constexpr,
):
    """Raw E4M3 K-by-Q MMA for one 16-candidate warp tile."""
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(16)
    b_row = lane & Int32(7)
    b_col = ((lane >> Int32(3)) & Int32(1)) * Int32(16)
    first_candidate = local_warp * Int32(16)

    for ks in cutlass.range_constexpr(qk_dim // 32):
        ko = Int32(ks * 32)
        a_addr = (
            kv_smem_addr
            + (first_candidate + a_row) * Int32(record_stride_bytes)
            + ko
            + a_col
        )
        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(a_addr)
        b_addr = q_smem_addr + b_row * Int32(record_stride_bytes) + ko + b_col
        b0, b1 = ldmatrix_m8n8x2_b16(b_addr)
        qk[0], qk[1], qk[2], qk[3] = mma_m16n8k32_f32_e4m3(
            qk[0],
            qk[1],
            qk[2],
            qk[3],
            a0,
            a1,
            a2,
            a3,
            b0,
            b1,
        )
    return qk


@cute.jit
def qk_bf16(
    qk,
    q_smem_addr: Int32,
    kv_smem_addr: Int32,
    local_warp: Int32,
    lane: Int32,
    *,
    record_stride_bytes: cutlass.Constexpr,
    qk_dim: cutlass.Constexpr,
    heads_per_tile: cutlass.Constexpr,
):
    """Raw BF16 K-by-Q MMA for one 16-candidate warp tile.

    Register ``qk`` holds ``heads_per_tile // 8`` stacked m16n8k16 fragments:
    per tile the four accumulators are (row gid, col 2tid), (row gid, col
    2tid+1), (row gid+8, col 2tid), (row gid+8, col 2tid+1), where gid selects
    a cache record and the column pair selects two query heads.
    """
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)
    first_candidate = local_warp * Int32(16)
    head_tiles = heads_per_tile // 8

    for ks in cutlass.range_constexpr(qk_dim // 16):
        ko = Int32(ks * 16)
        a_addr = (
            kv_smem_addr
            + (first_candidate + a_row) * Int32(record_stride_bytes)
            + (ko + a_col) * Int32(2)
        )
        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(a_addr)
        for tile in cutlass.range_constexpr(head_tiles):
            q_row_addr = (
                q_smem_addr
                + (gid + Int32(tile * 8)) * Int32(record_stride_bytes)
                + ko * Int32(2)
            )
            b0 = ld_shared_u32(q_row_addr + tid * Int32(4))
            b1 = ld_shared_u32(q_row_addr + (tid * Int32(2) + Int32(8)) * Int32(2))
            qk[tile * 4], qk[tile * 4 + 1], qk[tile * 4 + 2], qk[tile * 4 + 3] = (
                mma_m16n8k16_f32_bf16(
                    qk[tile * 4],
                    qk[tile * 4 + 1],
                    qk[tile * 4 + 2],
                    qk[tile * 4 + 3],
                    a0,
                    a1,
                    a2,
                    a3,
                    b0,
                    b1,
                )
            )
    return qk


@cute.jit
def mask_and_scale(
    qk,
    chunk_begin: Int32,
    visible_begin: Int32,
    visible_end: Int32,
    scale_log2: Float32,
    local_warp: Int32,
    lane: Int32,
    *,
    heads_per_tile: cutlass.Constexpr,
):
    """Apply K3 causal bounds and convert scores to the base-2 domain."""
    gid = lane >> Int32(2)
    candidate0 = chunk_begin + local_warp * Int32(16) + gid
    candidate1 = candidate0 + Int32(8)
    head_tiles = heads_per_tile // 8
    for tile in cutlass.range_constexpr(head_tiles):
        if candidate0 < visible_begin or candidate0 >= visible_end:
            qk[tile * 4] = Float32(_MASK)
            qk[tile * 4 + 1] = Float32(_MASK)
        if candidate1 < visible_begin or candidate1 >= visible_end:
            qk[tile * 4 + 2] = Float32(_MASK)
            qk[tile * 4 + 3] = Float32(_MASK)
    for idx in cutlass.range_constexpr(2 * head_tiles):
        qk[idx * 2] = qk[idx * 2] * scale_log2
        qk[idx * 2 + 1] = qk[idx * 2 + 1] * scale_log2
    return qk


@cute.jit
def online_softmax(
    qk,
    p,
    acc,
    global_max,
    global_sum,
    reduce_max_addr: Int32,
    reduce_sum_addr: Int32,
    local_warp: Int32,
    lane: Int32,
    local_tid: Int32,
    *,
    barrier_id: cutlass.Constexpr,
    value_dim: cutlass.Constexpr,
    heads_per_tile: cutlass.Constexpr,
    math_warps_per_query: cutlass.Constexpr,
    barrier_threads: cutlass.Constexpr,
):
    """Update a base-2 online softmax and rescale persistent PV registers.

    ``pairs = heads_per_tile // 4`` is the number of (row half, head pair)
    softmax lanes a thread owns: register ``(pair // 2) * 4 + pair % 2`` and
    the register two above it hold the two candidate halves of one head.
    """
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    pairs = heads_per_tile // 4
    head_tiles = heads_per_tile // 8
    value_slots = (value_dim // (16 * math_warps_per_query)) * 2

    local_max = []
    for pair in cutlass.range_constexpr(pairs):
        reg = (pair // 2) * 4 + pair % 2
        value = fmax_f32(qk[reg], qk[reg + 2])
        for offset in (4, 8, 16):
            value = fmax_f32(
                value,
                cute.arch.shuffle_sync_bfly(value, offset=offset),
            )
        local_max.append(value)

    local_sum = []
    for pair in cutlass.range_constexpr(pairs):
        reg = (pair // 2) * 4 + pair % 2
        p[reg] = exp2_approx(qk[reg] - local_max[pair])
        p[reg + 2] = exp2_approx(qk[reg + 2] - local_max[pair])
        local_sum.append(p[reg] + p[reg + 2])
    for offset in (4, 8, 16):
        for pair in cutlass.range_constexpr(pairs):
            local_sum[pair] = local_sum[pair] + cute.arch.shuffle_sync_bfly(
                local_sum[pair], offset=offset
            )

    if gid == Int32(0):
        for pair in cutlass.range_constexpr(pairs):
            head = (
                Int32((pair // 2) * 8)
                + tid * Int32(2)
                + Int32(pair % 2)
            )
            st_shared_f32(
                reduce_max_addr
                + (local_warp * Int32(heads_per_tile) + head) * Int32(4),
                local_max[pair],
            )
            st_shared_f32(
                reduce_sum_addr
                + (local_warp * Int32(heads_per_tile) + head) * Int32(4),
                local_sum[pair],
            )
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=barrier_threads)

    if local_tid < Int32(heads_per_tile):
        head = local_tid
        block_max = Float32(_MASK)
        for warp in cutlass.range_constexpr(math_warps_per_query):
            block_max = fmax_f32(
                block_max,
                ld_shared_f32(
                    reduce_max_addr + (Int32(warp * heads_per_tile) + head) * Int32(4)
                ),
            )
        block_sum = Float32(0.0)
        for warp in cutlass.range_constexpr(math_warps_per_query):
            warp_max = ld_shared_f32(
                reduce_max_addr + (Int32(warp * heads_per_tile) + head) * Int32(4)
            )
            warp_sum = ld_shared_f32(
                reduce_sum_addr + (Int32(warp * heads_per_tile) + head) * Int32(4)
            )
            block_sum = block_sum + warp_sum * exp2_approx(warp_max - block_max)
        st_shared_f32(reduce_max_addr + head * Int32(4), block_max)
        st_shared_f32(reduce_sum_addr + head * Int32(4), block_sum)
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=barrier_threads)

    block_max = []
    block_sum = []
    new_max = []
    alpha = []
    block_scale = []
    warp_scale = []
    for pair in cutlass.range_constexpr(pairs):
        head = Int32((pair // 2) * 8) + tid * Int32(2) + Int32(pair % 2)
        pair_max = ld_shared_f32(reduce_max_addr + head * Int32(4))
        pair_sum = ld_shared_f32(reduce_sum_addr + head * Int32(4))
        updated_max = fmax_f32(global_max[pair], pair_max)
        rescale = Float32(0.0)
        if global_sum[pair] > Float32(0.0):
            rescale = exp2_approx(global_max[pair] - updated_max)
        block_max.append(pair_max)
        block_sum.append(pair_sum)
        new_max.append(updated_max)
        alpha.append(rescale)
        block_scale.append(exp2_approx(pair_max - updated_max))
        warp_scale.append(exp2_approx(local_max[pair] - updated_max))

    pair_lane = gid >> Int32(1)
    for tile in cutlass.range_constexpr(head_tiles):
        alpha0 = cute.arch.shuffle_sync(alpha[tile * 2], pair_lane)
        alpha1 = cute.arch.shuffle_sync(alpha[tile * 2 + 1], pair_lane)
        row_alpha = alpha0
        if (gid & Int32(1)) != Int32(0):
            row_alpha = alpha1
        for slot in cutlass.range_constexpr(value_slots):
            acc[slot * (2 * head_tiles) + 2 * tile] = (
                acc[slot * (2 * head_tiles) + 2 * tile] * row_alpha
            )
            acc[slot * (2 * head_tiles) + 2 * tile + 1] = (
                acc[slot * (2 * head_tiles) + 2 * tile + 1] * row_alpha
            )

    for pair in cutlass.range_constexpr(pairs):
        global_sum[pair] = (
            global_sum[pair] * alpha[pair] + block_sum[pair] * block_scale[pair]
        )
        global_max[pair] = new_max[pair]
    return p, warp_scale


@cute.jit
def _quantized_probability(value: Float32):
    bounded = fmax_f32(Float32(-_FP8_MAX), fmin_f32(Float32(_FP8_MAX), value))
    high = cvt_f32_to_e4m3(bounded) & Uint32(0xFF)
    residual = bounded - fp8_e4m3_to_f32(high)
    residual = fmax_f32(
        Float32(-_FP8_MAX),
        fmin_f32(Float32(_FP8_MAX), residual),
    )
    low = cvt_f32_to_e4m3(residual) & Uint32(0xFF)
    return high, low


@cute.jit
def _direct_b_fp8(
    kv_smem_addr: Int32,
    entry_base: Int32,
    dim: Int32,
    lane: Int32,
    *,
    record_stride_bytes: cutlass.Constexpr,
):
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    dimension = dim + gid
    dimension_base = dimension & ~Int32(3)
    dimension_select = dimension & Int32(3)
    selector = ((Int32(4) + dimension_select) << Int32(4)) | dimension_select

    r0 = ld_shared_u32(
        kv_smem_addr
        + (entry_base + tid * Int32(4)) * Int32(record_stride_bytes)
        + dimension_base
    )
    r1 = ld_shared_u32(
        kv_smem_addr
        + (entry_base + tid * Int32(4) + Int32(1)) * Int32(record_stride_bytes)
        + dimension_base
    )
    r2 = ld_shared_u32(
        kv_smem_addr
        + (entry_base + tid * Int32(4) + Int32(2)) * Int32(record_stride_bytes)
        + dimension_base
    )
    r3 = ld_shared_u32(
        kv_smem_addr
        + (entry_base + tid * Int32(4) + Int32(3)) * Int32(record_stride_bytes)
        + dimension_base
    )
    t01 = byte_perm(r0, r1, selector)
    t23 = byte_perm(r2, r3, selector)
    b0 = byte_perm(t01, t23, Int32(0x5410))

    r0 = ld_shared_u32(
        kv_smem_addr
        + (entry_base + Int32(16) + tid * Int32(4)) * Int32(record_stride_bytes)
        + dimension_base
    )
    r1 = ld_shared_u32(
        kv_smem_addr
        + (entry_base + Int32(16) + tid * Int32(4) + Int32(1))
        * Int32(record_stride_bytes)
        + dimension_base
    )
    r2 = ld_shared_u32(
        kv_smem_addr
        + (entry_base + Int32(16) + tid * Int32(4) + Int32(2))
        * Int32(record_stride_bytes)
        + dimension_base
    )
    r3 = ld_shared_u32(
        kv_smem_addr
        + (entry_base + Int32(16) + tid * Int32(4) + Int32(3))
        * Int32(record_stride_bytes)
        + dimension_base
    )
    t01 = byte_perm(r0, r1, selector)
    t23 = byte_perm(r2, r3, selector)
    b1 = byte_perm(t01, t23, Int32(0x5410))
    return b0, b1


@cute.jit
def pv_fp8(
    weights,
    acc,
    kv_smem_addr: Int32,
    weight_scale_addr: Int32,
    weight_addr: Int32,
    local_warp: Int32,
    lane: Int32,
    local_tid: Int32,
    *,
    record_stride_bytes: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    value_dim: cutlass.Constexpr,
    barrier_threads: cutlass.Constexpr,
):
    """HIGH/LOW E4M3 probability MMA against the raw K3 value prefix."""
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    head0 = tid * Int32(2)
    head1 = head0 + Int32(1)
    candidate0 = local_warp * Int32(16) + gid
    candidate1 = candidate0 + Int32(8)
    weight_stride = CANDIDATES_PER_CHUNK + 16

    if local_tid < Int32(16):
        st_shared_f32(
            weight_scale_addr + local_tid * Int32(4),
            Float32(0.0),
        )
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=barrier_threads)

    atomic_max_shared_f32(
        weight_scale_addr + head0 * Int32(4),
        fmax_f32(fabs_f32(weights[0]), fabs_f32(weights[2])),
    )
    atomic_max_shared_f32(
        weight_scale_addr + head1 * Int32(4),
        fmax_f32(fabs_f32(weights[1]), fabs_f32(weights[3])),
    )
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=barrier_threads)

    if local_tid < Int32(HEADS_PER_TILE):
        maximum = fmax_f32(
            ld_shared_f32(weight_scale_addr + local_tid * Int32(4)),
            Float32(1.0e-10),
        )
        scale = maximum * Float32(1.0 / _FP8_MAX)
        st_shared_f32(weight_scale_addr + local_tid * Int32(4), scale)
        st_shared_f32(
            weight_scale_addr + (local_tid + Int32(HEADS_PER_TILE)) * Int32(4),
            Float32(1.0) / scale,
        )
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=barrier_threads)

    inv0 = ld_shared_f32(weight_scale_addr + (head0 + Int32(HEADS_PER_TILE)) * Int32(4))
    inv1 = ld_shared_f32(weight_scale_addr + (head1 + Int32(HEADS_PER_TILE)) * Int32(4))
    h00, l00 = _quantized_probability(weights[0] * inv0)
    h01, l01 = _quantized_probability(weights[1] * inv1)
    h10, l10 = _quantized_probability(weights[2] * inv0)
    h11, l11 = _quantized_probability(weights[3] * inv1)
    st_shared_u8(
        weight_addr + head0 * Int32(weight_stride) + candidate0,
        h00.to(cutlass.Uint8),
    )
    st_shared_u8(
        weight_addr + head1 * Int32(weight_stride) + candidate0,
        h01.to(cutlass.Uint8),
    )
    st_shared_u8(
        weight_addr + head0 * Int32(weight_stride) + candidate1,
        h10.to(cutlass.Uint8),
    )
    st_shared_u8(
        weight_addr + head1 * Int32(weight_stride) + candidate1,
        h11.to(cutlass.Uint8),
    )
    st_shared_u8(
        weight_addr
        + (head0 + Int32(HEADS_PER_TILE)) * Int32(weight_stride)
        + candidate0,
        l00.to(cutlass.Uint8),
    )
    st_shared_u8(
        weight_addr
        + (head1 + Int32(HEADS_PER_TILE)) * Int32(weight_stride)
        + candidate0,
        l01.to(cutlass.Uint8),
    )
    st_shared_u8(
        weight_addr
        + (head0 + Int32(HEADS_PER_TILE)) * Int32(weight_stride)
        + candidate1,
        l10.to(cutlass.Uint8),
    )
    st_shared_u8(
        weight_addr
        + (head1 + Int32(HEADS_PER_TILE)) * Int32(weight_stride)
        + candidate1,
        l11.to(cutlass.Uint8),
    )
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=barrier_threads)

    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(16)
    row_scale = ld_shared_f32(weight_scale_addr + gid * Int32(4))
    for value_chunk in cutlass.range_constexpr(value_dim // 64):
        for n_tile in cutlass.range_constexpr(2):
            dimension = Int32(value_chunk * 64) + (
                Int32(n_tile * MATH_WARPS_PER_QUERY) + local_warp
            ) * Int32(8)
            x0 = Float32(0.0)
            x1 = Float32(0.0)
            x2 = Float32(0.0)
            x3 = Float32(0.0)
            for k_step in cutlass.range_constexpr(2):
                ko = Int32(k_step * 32)
                a_addr = weight_addr + a_row * Int32(weight_stride) + ko + a_col
                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(a_addr)
                b0, b1 = _direct_b_fp8(
                    kv_smem_addr,
                    ko,
                    dimension,
                    lane,
                    record_stride_bytes=record_stride_bytes,
                )
                x0, x1, x2, x3 = mma_m16n8k32_f32_e4m3(
                    x0,
                    x1,
                    x2,
                    x3,
                    a0,
                    a1,
                    a2,
                    a3,
                    b0,
                    b1,
                )
            tile = value_chunk * 2 + n_tile
            acc[tile * 2] = acc[tile * 2] + (x0 + x2) * row_scale
            acc[tile * 2 + 1] = acc[tile * 2 + 1] + (x1 + x3) * row_scale
    return acc


@cute.jit
def pv_bf16(
    weights,
    acc,
    kv_smem_addr: Int32,
    weight_addr: Int32,
    local_warp: Int32,
    lane: Int32,
    *,
    record_stride_bytes: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    value_dim: cutlass.Constexpr,
    heads_per_tile: cutlass.Constexpr,
    candidates_per_chunk: cutlass.Constexpr,
    math_warps_per_query: cutlass.Constexpr,
    barrier_threads: cutlass.Constexpr,
):
    """BF16 probability/value MMA for the K3 value prefix.

    Probability rows are staged padded by eight elements so that consecutive
    head rows land on distinct bank groups during the A-operand ldmatrix.
    """
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    candidate0 = local_warp * Int32(16) + gid
    candidate1 = candidate0 + Int32(8)
    weight_stride = candidates_per_chunk + 8
    head_tiles = heads_per_tile // 8

    for tile in cutlass.range_constexpr(head_tiles):
        for half in cutlass.range_constexpr(2):
            head = Int32(tile * 8) + tid * Int32(2) + Int32(half)
            reg = tile * 4 + half
            st_shared_bf16_from_f32(
                weight_addr + (head * Int32(weight_stride) + candidate0) * Int32(2),
                weights[reg],
            )
            st_shared_bf16_from_f32(
                weight_addr + (head * Int32(weight_stride) + candidate1) * Int32(2),
                weights[reg + 2],
            )
    if cutlass.const_expr(heads_per_tile < 16):
        # The upper rows are not part of K3 H8, but zeroing them prevents
        # uninitialized values from entering the otherwise-unused MMA fragment.
        for pad in cutlass.range_constexpr(16 - heads_per_tile):
            pad_row = Int32(heads_per_tile + pad)
            st_shared_bf16_from_f32(
                weight_addr + (pad_row * Int32(weight_stride) + candidate0) * Int32(2),
                Float32(0.0),
            )
            st_shared_bf16_from_f32(
                weight_addr + (pad_row * Int32(weight_stride) + candidate1) * Int32(2),
                Float32(0.0),
            )
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=barrier_threads)

    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)
    value_tiles = value_dim // (16 * math_warps_per_query)
    for value_chunk in cutlass.range_constexpr(value_tiles):
        for n_tile in cutlass.range_constexpr(2):
            column = (
                Int32(value_chunk * 16 * math_warps_per_query)
                + (Int32(n_tile * math_warps_per_query) + local_warp) * Int32(8)
                + gid
            )
            x0 = Float32(0.0)
            x1 = Float32(0.0)
            x2 = Float32(0.0)
            x3 = Float32(0.0)
            for k_step in cutlass.range_constexpr(candidates_per_chunk // 16):
                k_base = Int32(k_step * 16)
                a_addr = weight_addr + (
                    a_row * Int32(weight_stride) + k_base + a_col
                ) * Int32(2)
                a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(a_addr)
                entry = k_base + tid * Int32(2)
                v0 = _load_shared_u16(
                    kv_smem_addr
                    + entry * Int32(record_stride_bytes)
                    + column * Int32(2)
                )
                v1 = _load_shared_u16(
                    kv_smem_addr
                    + (entry + Int32(1)) * Int32(record_stride_bytes)
                    + column * Int32(2)
                )
                v8 = _load_shared_u16(
                    kv_smem_addr
                    + (entry + Int32(8)) * Int32(record_stride_bytes)
                    + column * Int32(2)
                )
                v9 = _load_shared_u16(
                    kv_smem_addr
                    + (entry + Int32(9)) * Int32(record_stride_bytes)
                    + column * Int32(2)
                )
                b0 = v0 | (v1 << Uint32(16))
                b1 = v8 | (v9 << Uint32(16))
                x0, x1, x2, x3 = mma_m16n8k16_f32_bf16(
                    x0,
                    x1,
                    x2,
                    x3,
                    a0,
                    a1,
                    a2,
                    a3,
                    b0,
                    b1,
                )
            slot = value_chunk * 2 + n_tile
            base = slot * (2 * head_tiles)
            acc[base] = acc[base] + x0
            acc[base + 1] = acc[base + 1] + x1
            if cutlass.const_expr(head_tiles > 1):
                acc[base + 2] = acc[base + 2] + x2
                acc[base + 3] = acc[base + 3] + x3
    return acc


@cute.jit
def write_partial_or_final(
    acc,
    global_max,
    global_sum,
    output: cute.Tensor,
    output_lse: cute.Tensor,
    query_row: Int32,
    head_base: Int32,
    split: Int32,
    local_warp: Int32,
    lane: Int32,
    value_scale: Float32,
    query_valid: Int32,
    *,
    num_heads: cutlass.Constexpr,
    has_splits: cutlass.Constexpr,
    fp8: cutlass.Constexpr,
    ln2: cutlass.Constexpr,
    value_dim: cutlass.Constexpr,
    heads_per_tile: cutlass.Constexpr,
    math_warps_per_query: cutlass.Constexpr,
):
    """Write a normalized split partial, or the final one-split result."""
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    head_tiles = heads_per_tile // 8
    pair_lane = gid >> Int32(1)
    value_tiles = value_dim // (16 * math_warps_per_query)

    row_max = []
    row_sum = []
    for tile in cutlass.range_constexpr(head_tiles):
        max0 = cute.arch.shuffle_sync(global_max[tile * 2], pair_lane)
        max1 = cute.arch.shuffle_sync(global_max[tile * 2 + 1], pair_lane)
        sum0 = cute.arch.shuffle_sync(global_sum[tile * 2], pair_lane)
        sum1 = cute.arch.shuffle_sync(global_sum[tile * 2 + 1], pair_lane)
        head_max = max0
        head_sum = sum0
        if (gid & Int32(1)) != Int32(0):
            head_max = max1
            head_sum = sum1
        row_max.append(head_max)
        row_sum.append(head_sum)

    for tile in cutlass.range_constexpr(head_tiles):
        head = head_base + Int32(tile * 8) + gid
        if query_valid != Int32(0) and head < Int32(num_heads):
            inverse = Float32(0.0)
            if row_sum[tile] > Float32(0.0):
                inverse = Float32(1.0) / row_sum[tile]
            scale = inverse
            if cutlass.const_expr(fp8):
                scale = scale * value_scale
            for value_chunk in cutlass.range_constexpr(value_tiles):
                for n_tile in cutlass.range_constexpr(2):
                    slot = value_chunk * 2 + n_tile
                    base = slot * (2 * head_tiles) + 2 * tile
                    dimension = (
                        Int32(value_chunk * 16 * math_warps_per_query)
                        + (Int32(n_tile * math_warps_per_query) + local_warp)
                        * Int32(8)
                        + tid * Int32(2)
                    )
                    if cutlass.const_expr(has_splits):
                        output[
                            query_row,
                            head,
                            split,
                            dimension,
                        ] = (acc[base] * scale).to(output.element_type)
                        output[
                            query_row,
                            head,
                            split,
                            dimension + Int32(1),
                        ] = (acc[base + 1] * scale).to(output.element_type)
                    else:
                        output[
                            query_row,
                            head,
                            dimension,
                        ] = (acc[base] * scale).to(output.element_type)
                        output[
                            query_row,
                            head,
                            dimension + Int32(1),
                        ] = (acc[base + 1] * scale).to(output.element_type)

            if local_warp == Int32(0) and tid == Int32(0):
                lse = Float32(-Float32.inf)
                if row_sum[tile] > Float32(0.0):
                    lse = log2_approx(row_sum[tile]) + row_max[tile]
                    if cutlass.const_expr(not has_splits):
                        lse = lse * Float32(ln2)
                if cutlass.const_expr(has_splits):
                    output_lse[
                        query_row,
                        head,
                        split,
                    ] = lse
                else:
                    output_lse[query_row, head] = lse


from b12x._lib.intrinsics import ldmatrix_m8n8x4_trans_b16


@cute.jit
def qk_bf16_pipelined(
    qk,
    kv_smem_addr: Int32,
    local_warp: Int32,
    lane: Int32,
    q_frag,
    *,
    record_stride_bytes: cutlass.Constexpr,
    qk_dim: cutlass.Constexpr,
):
    """Pipelined BF16 K-by-Q MMA for the 32-candidate 16-head draft Context tile."""
    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)
    first_candidate = (local_warp & Int32(1)) * Int32(16)
    a_lane_base = (
        kv_smem_addr
        + (first_candidate + a_row) * Int32(record_stride_bytes)
        + a_col * Int32(2)
    )
    k_quads = qk_dim // 64
    a0_0, a0_1, a0_2, a0_3 = ldmatrix_m8n8x4_b16(a_lane_base)
    a1_0, a1_1, a1_2, a1_3 = ldmatrix_m8n8x4_b16(a_lane_base + Int32(32))
    c1_0 = Float32(0.0)
    c1_1 = Float32(0.0)
    c1_2 = Float32(0.0)
    c1_3 = Float32(0.0)
    c2_0 = Float32(0.0)
    c2_1 = Float32(0.0)
    c2_2 = Float32(0.0)
    c2_3 = Float32(0.0)
    c3_0 = Float32(0.0)
    c3_1 = Float32(0.0)
    c3_2 = Float32(0.0)
    c3_3 = Float32(0.0)
    for kq in cutlass.range_constexpr(k_quads):
        ko2 = Int32((4 * kq + 2) * 32)
        ko3 = Int32((4 * kq + 3) * 32)
        a2_0, a2_1, a2_2, a2_3 = ldmatrix_m8n8x4_b16(a_lane_base + ko2)
        a3_0, a3_1, a3_2, a3_3 = ldmatrix_m8n8x4_b16(a_lane_base + ko3)
        qk[0], qk[1], qk[2], qk[3] = mma_m16n8k16_f32_bf16(
            qk[0],
            qk[1],
            qk[2],
            qk[3],
            a0_0,
            a0_1,
            a0_2,
            a0_3,
            q_frag[(2 * kq) * 4 + 0],
            q_frag[(2 * kq) * 4 + 1],
        )
        c1_0, c1_1, c1_2, c1_3 = mma_m16n8k16_f32_bf16(
            c1_0,
            c1_1,
            c1_2,
            c1_3,
            a1_0,
            a1_1,
            a1_2,
            a1_3,
            q_frag[(2 * kq) * 4 + 2],
            q_frag[(2 * kq) * 4 + 3],
        )
        if cutlass.const_expr(kq + 1 < k_quads):
            nko0 = Int32((4 * kq + 4) * 32)
            nko1 = Int32((4 * kq + 5) * 32)
            a0_0, a0_1, a0_2, a0_3 = ldmatrix_m8n8x4_b16(a_lane_base + nko0)
            a1_0, a1_1, a1_2, a1_3 = ldmatrix_m8n8x4_b16(a_lane_base + nko1)
        c2_0, c2_1, c2_2, c2_3 = mma_m16n8k16_f32_bf16(
            c2_0,
            c2_1,
            c2_2,
            c2_3,
            a2_0,
            a2_1,
            a2_2,
            a2_3,
            q_frag[(2 * kq + 1) * 4 + 0],
            q_frag[(2 * kq + 1) * 4 + 1],
        )
        c3_0, c3_1, c3_2, c3_3 = mma_m16n8k16_f32_bf16(
            c3_0,
            c3_1,
            c3_2,
            c3_3,
            a3_0,
            a3_1,
            a3_2,
            a3_3,
            q_frag[(2 * kq + 1) * 4 + 2],
            q_frag[(2 * kq + 1) * 4 + 3],
        )
    qk[0] = (qk[0] + c2_0) + (c1_0 + c3_0)
    qk[1] = (qk[1] + c2_1) + (c1_1 + c3_1)
    qk[2] = (qk[2] + c2_2) + (c1_2 + c3_2)
    qk[3] = (qk[3] + c2_3) + (c1_3 + c3_3)
    return qk


@cute.jit
def mask_and_scale_pipelined(
    qk,
    chunk_begin: Int32,
    visible_begin: Int32,
    visible_end: Int32,
    scale_log2: Float32,
    local_warp: Int32,
    lane: Int32,
):
    """Apply K3 causal bounds and base-2 scale to one 16x8 score sub-tile."""
    gid = lane >> Int32(2)
    candidate0 = chunk_begin + (local_warp & Int32(1)) * Int32(16) + gid
    candidate1 = candidate0 + Int32(8)
    if candidate0 < visible_begin or candidate0 >= visible_end:
        qk[0] = Float32(_MASK)
        qk[1] = Float32(_MASK)
    if candidate1 < visible_begin or candidate1 >= visible_end:
        qk[2] = Float32(_MASK)
        qk[3] = Float32(_MASK)
    qk[0] = qk[0] * scale_log2
    qk[1] = qk[1] * scale_log2
    qk[2] = qk[2] * scale_log2
    qk[3] = qk[3] * scale_log2
    return qk


@cute.jit
def online_softmax_pipelined(
    qk,
    p,
    acc,
    global_max,
    global_sum,
    reduce_max_addr: Int32,
    reduce_sum_addr: Int32,
    local_warp: Int32,
    lane: Int32,
    local_tid: Int32,
    *,
    barrier_id: cutlass.Constexpr,
    value_dim: cutlass.Constexpr,
    heads_per_tile: cutlass.Constexpr,
    math_warps_per_query: cutlass.Constexpr,
    barrier_threads: cutlass.Constexpr,
):
    """Base-2 online softmax for 32-candidate 2x2-warp (cand_tile x head_subtile) tiles."""
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    pairs = heads_per_tile // 4
    head_tiles = heads_per_tile // 8
    value_slots = (value_dim // (16 * math_warps_per_query)) * 2
    cand_tile = local_warp & Int32(1)
    head_subtile = local_warp >> Int32(1)

    local_max = []
    for h_sub in cutlass.range_constexpr(2):
        value = fmax_f32(qk[h_sub], qk[h_sub + 2])
        for offset in (4, 8, 16):
            value = fmax_f32(
                value,
                cute.arch.shuffle_sync_bfly(value, offset=offset),
            )
        local_max.append(value)

    local_sum = []
    for h_sub in cutlass.range_constexpr(2):
        p[h_sub] = exp2_approx(qk[h_sub] - local_max[h_sub])
        p[h_sub + 2] = exp2_approx(qk[h_sub + 2] - local_max[h_sub])
        local_sum.append(p[h_sub] + p[h_sub + 2])
    for offset in (4, 8, 16):
        for h_sub in cutlass.range_constexpr(2):
            local_sum[h_sub] = local_sum[h_sub] + cute.arch.shuffle_sync_bfly(
                local_sum[h_sub], offset=offset
            )

    if gid == Int32(0):
        for h_sub in cutlass.range_constexpr(2):
            head = head_subtile * Int32(8) + tid * Int32(2) + Int32(h_sub)
            st_shared_f32(
                reduce_max_addr
                + (cand_tile * Int32(heads_per_tile) + head) * Int32(4),
                local_max[h_sub],
            )
            st_shared_f32(
                reduce_sum_addr
                + (cand_tile * Int32(heads_per_tile) + head) * Int32(4),
                local_sum[h_sub],
            )
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=barrier_threads)

    if local_tid < Int32(heads_per_tile):
        head = local_tid
        m0 = ld_shared_f32(reduce_max_addr + head * Int32(4))
        m1 = ld_shared_f32(
            reduce_max_addr + (Int32(heads_per_tile) + head) * Int32(4)
        )
        block_max_val = fmax_f32(m0, m1)
        s0 = ld_shared_f32(reduce_sum_addr + head * Int32(4))
        s1 = ld_shared_f32(
            reduce_sum_addr + (Int32(heads_per_tile) + head) * Int32(4)
        )
        block_sum_val = s0 * exp2_approx(m0 - block_max_val) + s1 * exp2_approx(
            m1 - block_max_val
        )
        st_shared_f32(reduce_max_addr + head * Int32(4), block_max_val)
        st_shared_f32(reduce_sum_addr + head * Int32(4), block_sum_val)
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=barrier_threads)

    block_max = []
    block_sum = []
    new_max = []
    alpha = []
    block_scale = []
    for pair in cutlass.range_constexpr(pairs):
        head = Int32((pair // 2) * 8) + tid * Int32(2) + Int32(pair % 2)
        pair_max = ld_shared_f32(reduce_max_addr + head * Int32(4))
        pair_sum = ld_shared_f32(reduce_sum_addr + head * Int32(4))
        updated_max = fmax_f32(global_max[pair], pair_max)
        rescale = Float32(0.0)
        if global_sum[pair] > Float32(0.0):
            rescale = exp2_approx(global_max[pair] - updated_max)
        block_max.append(pair_max)
        block_sum.append(pair_sum)
        new_max.append(updated_max)
        alpha.append(rescale)
        block_scale.append(exp2_approx(pair_max - updated_max))

    u_max0 = new_max[0]
    u_max1 = new_max[1]
    if head_subtile != Int32(0):
        u_max0 = new_max[2]
        u_max1 = new_max[3]
    warp_scale = [
        exp2_approx(local_max[0] - u_max0),
        exp2_approx(local_max[1] - u_max1),
    ]

    pair_lane = gid >> Int32(1)
    for tile in cutlass.range_constexpr(head_tiles):
        alpha0 = cute.arch.shuffle_sync(alpha[tile * 2], pair_lane)
        alpha1 = cute.arch.shuffle_sync(alpha[tile * 2 + 1], pair_lane)
        row_alpha = alpha0
        if (gid & Int32(1)) != Int32(0):
            row_alpha = alpha1
        for slot in cutlass.range_constexpr(value_slots):
            acc[slot * (2 * head_tiles) + 2 * tile] = (
                acc[slot * (2 * head_tiles) + 2 * tile] * row_alpha
            )
            acc[slot * (2 * head_tiles) + 2 * tile + 1] = (
                acc[slot * (2 * head_tiles) + 2 * tile + 1] * row_alpha
            )

    for pair in cutlass.range_constexpr(pairs):
        global_sum[pair] = (
            global_sum[pair] * alpha[pair] + block_sum[pair] * block_scale[pair]
        )
        global_max[pair] = new_max[pair]
    return p, warp_scale


@cute.jit
def pv_bf16_pipelined(
    weights,
    acc,
    kv_smem_addr: Int32,
    weight_addr: Int32,
    local_warp: Int32,
    lane: Int32,
    *,
    record_stride_bytes: cutlass.Constexpr,
    barrier_id: cutlass.Constexpr,
    value_dim: cutlass.Constexpr,
    heads_per_tile: cutlass.Constexpr,
    candidates_per_chunk: cutlass.Constexpr,
    math_warps_per_query: cutlass.Constexpr,
    barrier_threads: cutlass.Constexpr,
):
    """Pipelined BF16 probability/value MMA for the 32-candidate 16-head draft Context tile."""
    gid = lane >> Int32(2)
    tid = lane & Int32(3)
    cand_tile = local_warp & Int32(1)
    head_subtile = local_warp >> Int32(1)
    candidate0 = cand_tile * Int32(16) + gid
    candidate1 = candidate0 + Int32(8)
    weight_stride = candidates_per_chunk + 8

    for half in cutlass.range_constexpr(2):
        head = head_subtile * Int32(8) + tid * Int32(2) + Int32(half)
        st_shared_bf16_from_f32(
            weight_addr + (head * Int32(weight_stride) + candidate0) * Int32(2),
            weights[half],
        )
        st_shared_bf16_from_f32(
            weight_addr + (head * Int32(weight_stride) + candidate1) * Int32(2),
            weights[half + 2],
        )
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=barrier_threads)

    a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
    a_col = (lane >> Int32(4)) * Int32(8)
    value_tiles = value_dim // (16 * math_warps_per_query)
    a_lane_base = (
        weight_addr
        + (a_row * Int32(weight_stride) + a_col) * Int32(2)
    )
    p0_0, p0_1, p0_2, p0_3 = ldmatrix_m8n8x4_b16(a_lane_base)
    p1_0, p1_1, p1_2, p1_3 = ldmatrix_m8n8x4_b16(a_lane_base + Int32(32))

    v_lane_base = (
        kv_smem_addr
        + lane * Int32(record_stride_bytes)
        + local_warp * Int32(16)
    )
    slot_stride = math_warps_per_query * 16
    groups = (2 * value_tiles) // 4
    v0_0, v0_1, v0_2, v0_3 = ldmatrix_m8n8x4_trans_b16(v_lane_base)
    v1_0, v1_1, v1_2, v1_3 = ldmatrix_m8n8x4_trans_b16(
        v_lane_base + Int32(slot_stride)
    )
    v2_0, v2_1, v2_2, v2_3 = ldmatrix_m8n8x4_trans_b16(
        v_lane_base + Int32(2 * slot_stride)
    )
    v3_0, v3_1, v3_2, v3_3 = ldmatrix_m8n8x4_trans_b16(
        v_lane_base + Int32(3 * slot_stride)
    )
    for g_idx in cutlass.range_constexpr(groups):
        if cutlass.const_expr(g_idx + 1 < groups):
            ng_off = Int32((g_idx + 1) * 4 * slot_stride)
            nv0_0, nv0_1, nv0_2, nv0_3 = ldmatrix_m8n8x4_trans_b16(
                v_lane_base + ng_off
            )
            nv1_0, nv1_1, nv1_2, nv1_3 = ldmatrix_m8n8x4_trans_b16(
                v_lane_base + ng_off + Int32(slot_stride)
            )
            nv2_0, nv2_1, nv2_2, nv2_3 = ldmatrix_m8n8x4_trans_b16(
                v_lane_base + ng_off + Int32(2 * slot_stride)
            )
            nv3_0, nv3_1, nv3_2, nv3_3 = ldmatrix_m8n8x4_trans_b16(
                v_lane_base + ng_off + Int32(3 * slot_stride)
            )
        b0 = (g_idx * 4 + 0) * 4
        b1 = (g_idx * 4 + 1) * 4
        b2 = (g_idx * 4 + 2) * 4
        b3 = (g_idx * 4 + 3) * 4

        acc[b0], acc[b0 + 1], acc[b0 + 2], acc[b0 + 3] = mma_m16n8k16_f32_bf16(
            acc[b0],
            acc[b0 + 1],
            acc[b0 + 2],
            acc[b0 + 3],
            p0_0,
            p0_1,
            p0_2,
            p0_3,
            v0_0,
            v0_1,
        )
        acc[b1], acc[b1 + 1], acc[b1 + 2], acc[b1 + 3] = mma_m16n8k16_f32_bf16(
            acc[b1],
            acc[b1 + 1],
            acc[b1 + 2],
            acc[b1 + 3],
            p0_0,
            p0_1,
            p0_2,
            p0_3,
            v1_0,
            v1_1,
        )
        acc[b2], acc[b2 + 1], acc[b2 + 2], acc[b2 + 3] = mma_m16n8k16_f32_bf16(
            acc[b2],
            acc[b2 + 1],
            acc[b2 + 2],
            acc[b2 + 3],
            p0_0,
            p0_1,
            p0_2,
            p0_3,
            v2_0,
            v2_1,
        )
        acc[b3], acc[b3 + 1], acc[b3 + 2], acc[b3 + 3] = mma_m16n8k16_f32_bf16(
            acc[b3],
            acc[b3 + 1],
            acc[b3 + 2],
            acc[b3 + 3],
            p0_0,
            p0_1,
            p0_2,
            p0_3,
            v3_0,
            v3_1,
        )

        acc[b0], acc[b0 + 1], acc[b0 + 2], acc[b0 + 3] = mma_m16n8k16_f32_bf16(
            acc[b0],
            acc[b0 + 1],
            acc[b0 + 2],
            acc[b0 + 3],
            p1_0,
            p1_1,
            p1_2,
            p1_3,
            v0_2,
            v0_3,
        )
        acc[b1], acc[b1 + 1], acc[b1 + 2], acc[b1 + 3] = mma_m16n8k16_f32_bf16(
            acc[b1],
            acc[b1 + 1],
            acc[b1 + 2],
            acc[b1 + 3],
            p1_0,
            p1_1,
            p1_2,
            p1_3,
            v1_2,
            v1_3,
        )
        acc[b2], acc[b2 + 1], acc[b2 + 2], acc[b2 + 3] = mma_m16n8k16_f32_bf16(
            acc[b2],
            acc[b2 + 1],
            acc[b2 + 2],
            acc[b2 + 3],
            p1_0,
            p1_1,
            p1_2,
            p1_3,
            v2_2,
            v2_3,
        )
        acc[b3], acc[b3 + 1], acc[b3 + 2], acc[b3 + 3] = mma_m16n8k16_f32_bf16(
            acc[b3],
            acc[b3 + 1],
            acc[b3 + 2],
            acc[b3 + 3],
            p1_0,
            p1_1,
            p1_2,
            p1_3,
            v3_2,
            v3_3,
        )

        if cutlass.const_expr(g_idx + 1 < groups):
            v0_0, v0_1, v0_2, v0_3 = nv0_0, nv0_1, nv0_2, nv0_3
            v1_0, v1_1, v1_2, v1_3 = nv1_0, nv1_1, nv1_2, nv1_3
            v2_0, v2_1, v2_2, v2_3 = nv2_0, nv2_1, nv2_2, nv2_3
            v3_0, v3_1, v3_2, v3_3 = nv3_0, nv3_1, nv3_2, nv3_3
    return acc


@dsl_user_op
def cp_async4_cg_shared_global_sz(
    smem_addr: Int32,
    gmem_addr: Int64,
    src_size: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """16-byte L1-bypassing `cp.async.cg.shared.global` with hardware zero-fill on `src_size=0`."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(src_size).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global [$0], [$1], 16, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def pack_two_f16_scaled_to_half2(
    pab_h2: Uint32,
    w0: Uint32,
    w1: Uint32,
    is_hi: int,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """Multiply packed FP16 pair ``pab_h2`` by lane-matched FP16 scales from ``w0, w1``."""
    sel = "0x7632" if int(is_hi) else "0x5410"
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(pab_h2).ir_value(loc=loc, ip=ip),
                Uint32(w0).ir_value(loc=loc, ip=ip),
                Uint32(w1).ir_value(loc=loc, ip=ip),
            ],
            f"""
            {{
                .reg .b32 gs;
                prmt.b32 gs, $2, $3, {sel};
                mul.rn.f16x2 $0, $1, gs;
            }}
            """,
            "=r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def u8_zp_word_to_neg_half2(
    zp_word: Uint32,
    grp_idx: cutlass.Constexpr,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """Broadcast one byte from ``zp_word`` into ``half2(-(1024 + zp), -(1024 + zp))``."""
    sel = 0x5050 + int(grp_idx) * 0x0101
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(zp_word).ir_value(loc=loc, ip=ip)],
            f"{{ .reg .b32 m; mov.b32 m, 0x0000E400; prmt.b32 $0, $1, m, {sel:#x}; }}",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def u8_zps_to_neg_half2x2(
    z0: Uint32,
    z1: Uint32,
    z2: Uint32,
    z3: Uint32,
    *,
    loc=None,
    ip=None,
) -> tuple[Uint32, Uint32]:
    """Pack 4 scalar ``u8`` zero points into two ``half2(-(1024 + zp))`` registers."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(z0).ir_value(loc=loc, ip=ip),
            Uint32(z1).ir_value(loc=loc, ip=ip),
            Uint32(z2).ir_value(loc=loc, ip=ip),
            Uint32(z3).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 m, p01, p23;
            mov.b32 m, 0x0000E400;
            prmt.b32 p01, $2, $3, 0x0040;
            prmt.b32 $0, p01, m, 0x5150;
            prmt.b32 p23, $4, $5, 0x0040;
            prmt.b32 $1, p23, m, 0x5150;
        }
        """,
        "=&r,=r,r,r,r,r",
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


@dsl_user_op
def u8x4_zps_word_to_neg_half2x2(
    zp_word: Uint32,
    *,
    loc=None,
    ip=None,
) -> tuple[Uint32, Uint32]:
    """Pack 4 byte zero points from ``zp_word`` into ``half2(-(1024 + zp))`` pairs."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(zp_word).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 m;
            mov.b32 m, 0x0000E400;
            prmt.b32 $0, $2, m, 0x5150;
            prmt.b32 $1, $2, m, 0x5352;
        }
        """,
        "=&r,=r,r",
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


@dsl_user_op
def u8x4_to_half2x2(
    word: Uint32,
    neg01: Uint32,
    neg23: Uint32,
    *,
    loc=None,
    ip=None,
) -> tuple[Uint32, Uint32]:
    """Exact ``(u8 - zp) * B_scale`` to ``half2x2`` using per-key exponent embedded in ``neg01/neg23``.

    Normal keys carry ``neg = 0xE400 | zp`` (``B_scale = 1``); tiny-scale keys carry
    ``neg = 0xAC00 | zp`` (``B_scale = 2^-14``). Clearing bit 15 and the low byte of ``neg``
    yields the matching positive bias (``0x6400`` or ``0x2C00``) with zero extra arguments.
    """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Uint32(neg01).ir_value(loc=loc, ip=ip),
            Uint32(neg23).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 m, h01, h23;
            mov.b32 m, 0x7F007F00;
            prmt.b32 h01, $2, m, 0x4140;
            prmt.b32 h23, $2, m, 0x4342;
            lop3.b32 h01, h01, $3, m, 0xF8;
            lop3.b32 h23, h23, $4, m, 0xF8;
            add.f16x2 $0, h01, $3;
            add.f16x2 $1, h23, $4;
        }
        """,
        "=&r,=r,r,r,r",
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


@dsl_user_op
def prescale_f16_pair_and_neg(
    sc_h2: Uint32,
    neg_h2: Uint32,
    *,
    loc=None,
    ip=None,
) -> tuple[Uint32, Uint32]:
    """Per-key exact power-of-two balance for small FP16 KV scales (``0 < s < 1.0``).

    For each half of ``sc_h2`` with ``1 <= bits < 0x3C00`` (covering every subnormal down to
    ``2^-24``), multiplies the scale by ``2^14`` (into ``[2^-10, 16376]``) and shifts the
    matching half of ``neg_h2`` from ``0xE400|zp`` to ``0xAC00|zp`` (scaling ``code - zp`` by
    ``2^-14`` in ``u8x4_to_half2x2``). Prevents ``prob * scale`` underflow to zero with exact
    cancellation ``2^14 * 2^-14 == 1`` in the MMA product.
    """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(sc_h2).ir_value(loc=loc, ip=ip),
            Uint32(neg_h2).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 slo, shi, mlo, mhi, mul_h2, nlo, nhi, nsub;
            .reg .pred plo, phi;
            and.b32 slo, $2, 0xFFFF;
            shr.b32 shi, $2, 16;
            sub.u32 slo, slo, 1;
            sub.u32 shi, shi, 1;
            setp.lt.u32 plo, slo, 0x3BFF;
            setp.lt.u32 phi, shi, 0x3BFF;
            selp.b32 mlo, 0x7400, 0x3C00, plo;
            selp.b32 mhi, 0x74000000, 0x3C000000, phi;
            or.b32 mul_h2, mlo, mhi;
            selp.b32 nlo, 0x3800, 0, plo;
            selp.b32 nhi, 0x38000000, 0, phi;
            or.b32 nsub, nlo, nhi;
            mul.rn.f16x2 $0, $2, mul_h2;
            sub.u32 $1, $3, nsub;
        }
        """,
        "=&r,=r,r,r",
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


@cute.jit
def bf16x16_reduce_amax(
    u0: Uint32,
    u1: Uint32,
    u2: Uint32,
    u3: Uint32,
    u4: Uint32,
    u5: Uint32,
    u6: Uint32,
    u7: Uint32,
    *,
    width: cutlass.Constexpr = 16,
) -> Float32:
    """Tree-reduce absolute maximum of 8 packed ``bf16x2`` registers across ``width`` lanes."""
    m0 = bfloat2_hmax2(bfloat2_habs2(u0), bfloat2_habs2(u1))
    m1 = bfloat2_hmax2(bfloat2_habs2(u2), bfloat2_habs2(u3))
    m2 = bfloat2_hmax2(bfloat2_habs2(u4), bfloat2_habs2(u5))
    m3 = bfloat2_hmax2(bfloat2_habs2(u6), bfloat2_habs2(u7))
    m_pair = bfloat2_hmax2(bfloat2_hmax2(m0, m1), bfloat2_hmax2(m2, m3))
    if cutlass.const_expr(width >= 32):
        m_pair = bfloat2_hmax2(m_pair, Uint32(cute.arch.shuffle_sync_bfly(m_pair, offset=16)))
    if cutlass.const_expr(width >= 16):
        m_pair = bfloat2_hmax2(m_pair, Uint32(cute.arch.shuffle_sync_bfly(m_pair, offset=8)))
    for off in cutlass.range_constexpr(3):
        m_pair = bfloat2_hmax2(m_pair, Uint32(cute.arch.shuffle_sync_bfly(m_pair, offset=(1 << off))))
    return bfloat2_hmax_to_f32(m_pair)


@dsl_user_op
def imma_m16n8k32_u8(
    c0: Int32,
    c1: Int32,
    c2: Int32,
    c3: Int32,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b0: Uint32,
    b1: Uint32,
    *,
    loc=None,
    ip=None,
) -> tuple[Int32, Int32, Int32, Int32]:
    """Warp IMMA ``mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32``."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(a0).ir_value(loc=loc, ip=ip),
            Uint32(a1).ir_value(loc=loc, ip=ip),
            Uint32(a2).ir_value(loc=loc, ip=ip),
            Uint32(a3).ir_value(loc=loc, ip=ip),
            Uint32(b0).ir_value(loc=loc, ip=ip),
            Uint32(b1).ir_value(loc=loc, ip=ip),
            Int32(c0).ir_value(loc=loc, ip=ip),
            Int32(c1).ir_value(loc=loc, ip=ip),
            Int32(c2).ir_value(loc=loc, ip=ip),
            Int32(c3).ir_value(loc=loc, ip=ip),
        ],
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=r,=r,=r,=r,r,r,r,r,r,r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), result, [2], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), result, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def imma_m16n8k32_s8_u8(
    c0: Int32,
    c1: Int32,
    c2: Int32,
    c3: Int32,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b0: Uint32,
    b1: Uint32,
    *,
    loc=None,
    ip=None,
) -> tuple[Int32, Int32, Int32, Int32]:
    """Warp IMMA ``mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32``."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(a0).ir_value(loc=loc, ip=ip),
            Uint32(a1).ir_value(loc=loc, ip=ip),
            Uint32(a2).ir_value(loc=loc, ip=ip),
            Uint32(a3).ir_value(loc=loc, ip=ip),
            Uint32(b0).ir_value(loc=loc, ip=ip),
            Uint32(b1).ir_value(loc=loc, ip=ip),
            Int32(c0).ir_value(loc=loc, ip=ip),
            Int32(c1).ir_value(loc=loc, ip=ip),
            Int32(c2).ir_value(loc=loc, ip=ip),
            Int32(c3).ir_value(loc=loc, ip=ip),
        ],
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=r,=r,=r,=r,r,r,r,r,r,r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), result, [2], loc=loc, ip=ip)),
        Int32(llvm.extractvalue(T.i32(), result, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def dp4a_u32(a: Uint32, b: Uint32, c: Int32, *, loc=None, ip=None) -> Int32:
    """Unsigned 4-way byte dot-product accumulate ``dp4a.u32.u32``."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(a).ir_value(loc=loc, ip=ip),
                Uint32(b).ir_value(loc=loc, ip=ip),
                Int32(c).ir_value(loc=loc, ip=ip),
            ],
            "dp4a.u32.u32 $0, $1, $2, $3;",
            "=r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def dp4a_s32(a: Uint32, b: Uint32, c: Int32, *, loc=None, ip=None) -> Int32:
    """Signed 4-way byte dot-product accumulate ``dp4a.s32.s32``."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(a).ir_value(loc=loc, ip=ip),
                Uint32(b).ir_value(loc=loc, ip=ip),
                Int32(c).ir_value(loc=loc, ip=ip),
            ],
            "dp4a.s32.s32 $0, $1, $2, $3;",
            "=r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def f32x4_to_u8x4(
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    inv_scale: Float32,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """Pack 4 non-negative floats scaled by ``inv_scale`` (<= 255) into ``u8x4``."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(v0).ir_value(loc=loc, ip=ip),
                Float32(v1).ir_value(loc=loc, ip=ip),
                Float32(v2).ir_value(loc=loc, ip=ip),
                Float32(v3).ir_value(loc=loc, ip=ip),
                Float32(inv_scale).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .f32 f0, f1, f2, f3;
                .reg .b32 m, p, q;
                mov.b32 m, 0x4B000000;
                fma.rn.f32 f0, $1, $5, m;
                fma.rn.f32 f1, $2, $5, m;
                fma.rn.f32 f2, $3, $5, m;
                fma.rn.f32 f3, $4, $5, m;
                prmt.b32 p, f0, f1, 0x0040;
                prmt.b32 q, f2, f3, 0x0040;
                prmt.b32 $0, p, q, 0x5410;
            }
            """,
            "=r,f,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def bf16x2_pair_to_2i8_s8x4(
    w0: Uint32,
    w1: Uint32,
    inv_scale: Float32,
    *,
    loc=None,
    ip=None,
) -> tuple[Uint32, Uint32]:
    """Quantize 4 BF16 values into residual-split ``(hi_s8x4, lo_s8x4)`` where ``128*hi + lo = round(x*inv_scale)``."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(w0).ir_value(loc=loc, ip=ip),
            Uint32(w1).ir_value(loc=loc, ip=ip),
            Float32(inv_scale).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 m, b0, b1, b2, b3, ph01, ph23, pl01, pl23;
            .reg .f32 f0, f1, f2, f3;
            .reg .s32 q0, q1, q2, q3, h0, h1, h2, h3, l0, l1, l2, l3;
            mov.b32 m, 0x00000000;
            prmt.b32 b0, $2, m, 0x1044;
            prmt.b32 b1, $2, m, 0x3244;
            prmt.b32 b2, $3, m, 0x1044;
            prmt.b32 b3, $3, m, 0x3244;
            mov.b32 f0, b0;
            mov.b32 f1, b1;
            mov.b32 f2, b2;
            mov.b32 f3, b3;
            fma.rn.f32 f0, f0, $4, 0f4B400000;
            fma.rn.f32 f1, f1, $4, 0f4B400000;
            fma.rn.f32 f2, f2, $4, 0f4B400000;
            fma.rn.f32 f3, f3, $4, 0f4B400000;
            mov.b32 q0, f0; sub.s32 q0, q0, 0x4B400000;
            mov.b32 q1, f1; sub.s32 q1, q1, 0x4B400000;
            mov.b32 q2, f2; sub.s32 q2, q2, 0x4B400000;
            mov.b32 q3, f3; sub.s32 q3, q3, 0x4B400000;
            add.s32 h0, q0, 64; shr.s32 h0, h0, 7;
            add.s32 h1, q1, 64; shr.s32 h1, h1, 7;
            add.s32 h2, q2, 64; shr.s32 h2, h2, 7;
            add.s32 h3, q3, 64; shr.s32 h3, h3, 7;
            shl.b32 l0, h0, 7; sub.s32 l0, q0, l0;
            shl.b32 l1, h1, 7; sub.s32 l1, q1, l1;
            shl.b32 l2, h2, 7; sub.s32 l2, q2, l2;
            shl.b32 l3, h3, 7; sub.s32 l3, q3, l3;
            prmt.b32 ph01, h0, h1, 0x0040;
            prmt.b32 ph23, h2, h3, 0x0040;
            prmt.b32 $0, ph01, ph23, 0x5410;
            prmt.b32 pl01, l0, l1, 0x0040;
            prmt.b32 pl23, l2, l3, 0x0040;
            prmt.b32 $1, pl01, pl23, 0x5410;
        }
        """,
        "=r,=r,r,r,f",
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


@cute.jit
def coalesced_emit_16x512_u16_from_smem(
    kv_base_addr: Int32,
    dst_head0_ptr: Int64,
    dst_head_stride: Int64,
    w_in_wg: Int32,
    lane: Int32,
    *,
    barrier_id: cutlass.Constexpr = 3,
):
    """Barrier on staged 16x512 XOR-swizzled u16 SMEM and emit coalesced 128-bit stores."""
    cute.arch.barrier(barrier_id=barrier_id, number_of_threads=256)
    h_idx0 = w_in_wg * Int32(2)
    for h_delta in cutlass.range_constexpr(2):
        h_loc = h_idx0 + Int32(h_delta)
        h_xor = h_loc & Int32(7)
        sm_h = kv_base_addr + h_loc * Int32(1024)
        dst_h = dst_head0_ptr + Int64(h_loc) * dst_head_stride
        for half_i in cutlass.range_constexpr(2):
            swiz_c = (Int32(half_i * 32) + lane) ^ h_xor
            v0, v1, v2, v3 = ld_shared_v4_u32(sm_h + swiz_c * Int32(16))
            st_global_v4_u32(dst_h + Int64(half_i * 512 + lane * 16), v0, v1, v2, v3)


@dsl_user_op
def ld_shared_u64(smem_addr: Int32, *, loc=None, ip=None) -> Uint64:
    """Load 64 bits (uint64) from shared memory. smem_addr is a u32 shared-memory address."""
    res = llvm.inline_asm(
        T.i64(),
        [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.u64 $0, [$1];",
        "=l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint64(res)


__all__ = [
    "bf16x16_reduce_amax",
    "bf16x2_pair_to_2i8_s8x4",
    "coalesced_emit_16x512_u16_from_smem",
    "cp_async4_cg_shared_global_sz",
    "dp4a_s32",
    "dp4a_u32",
    "exp2_approx",
    "f32x4_to_u8x4",
    "imma_m16n8k32_s8_u8",
    "imma_m16n8k32_u8",
    "ld_shared_u64",
    "log2_approx",
    "mask_and_scale",
    "mask_and_scale_pipelined",
    "online_softmax",
    "online_softmax_pipelined",
    "pack_two_f16_scaled_to_half2",
    "prescale_f16_pair_and_neg",
    "pv_bf16",
    "pv_bf16_pipelined",
    "pv_fp8",
    "qk_bf16",
    "qk_bf16_pipelined",
    "qk_fp8",
    "stage_absorbed_query",
    "u8_zp_word_to_neg_half2",
    "u8_zps_to_neg_half2x2",
    "u8x4_zps_word_to_neg_half2x2",
    "u8x4_to_half2x2",
    "write_partial_or_final",
]
