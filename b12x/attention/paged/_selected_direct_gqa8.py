"""Dedicated 8-warp (256-thread) direct selected-position paged GQA kernel for D256 GQA8.

Targets Qwen4-MoE (``head_dim=256``, ``heads_per_kv=8``, ``direct_output=True``,
``int_layout=None``) across SM120 and SM121 with:

1. **Zero-SMEM query register residency**: with ``heads_per_kv == 8``, rows 8..15 of
   ``m16n8k16`` are compile-time zero, holding the entire ``8 x 256`` BF16 query in
   only 32 ``Uint32`` registers per thread (and the ``8 x 256`` FP32 output accumulator
   distributed across 8 warps in only 8 ``Float32`` registers per thread).
2. **8-warp N-parallel QK + 8-warp D-parallel PV on ``tile_n = 64``**: halves tile count
   (33 tiles vs 65 for 2051 selected positions), puts all 8 warps on both QK and PV MMAs
   (16 MMAs/warp each) and on 256-thread ``cp.async`` global KV fetches.
3. **2-stage double-buffered Direct-FP8-in-SMEM**: eliminates both 16 KB/32 KB BF16 K/V
   staging buffers and the entire ``_widen_fp8_plane`` pass. Raw E4M3 K/V bytes stream
   into XOR-swizzled 2-stage SMEM via ``cp.async`` and widen directly into MMA operands
   via SM120/SM121 native ``cvt.rn.bf16x2.e4m3x2`` (exact, zero rounding loss).
4. **Post-QK-MMA ``k_scale`` + post-Softmax ``v_scale`` folding**: folds per-token inline
   FP32 scales once per KV token on scalar scores/probabilities instead of across 256
   elements in registers/SMEM.
5. **Implicit row page tables (``implicit_row_tables=True``)**: eliminates the separate
   ``Qwen4RowTables`` kernel launch while keeping 64-bit ``Int64`` Big-PID addressing and
   strict lossless ``spec == decode`` bitwise invariance (0-bit diff across ``Q = 1..64``
   and between exact and ``live_rows=True`` CUDA-graph twins).
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import (
    BFloat16,
    Float32,
    Int32,
    Int64,
    Uint8,
    Uint32,
    const_expr,
)
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x.attention._shared.cute.ops import fmax
from b12x._lib.intrinsics import (
    bf16_mma_m16n8k16_f32,
    fp8x4_e4m3_to_bfloat2x2_native_sm120,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_shared_f32,
    ld_shared_u32,
    ldmatrix_m8n8x4_b16,
    ldmatrix_m8n8x4_trans_b16,
    pack_f32x2_to_bfloat2,
    shared_ptr_to_u32,
    st_global_u32,
    st_shared_u32,
)
from b12x._lib.live_rows import exit_thread, load_live_rows

from ._selected_forward import (
    _LOG2_E,
    _MAX_SELECTED_FORWARD_SMEM_BYTES,
    _cp_async_load_32b_zfill,
    _cp_async_load_128b_zfill,
    _exp2_approx,
    _pointer_as_int64,
    _popc_u32,
    _vote_ballot_sync,
)


@dsl_user_op
def _shfl_xor_f32(value: Float32, mask: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(value).ir_value(loc=loc, ip=ip), Int32(mask).ir_value(loc=loc, ip=ip)],
            "shfl.sync.bfly.b32 $0, $1, $2, 31, 0xffffffff;",
            "=f,f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ldmatrix_m16n16x2_trans_b8(
    smem_addr: Int32, *, loc=None, ip=None
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """Load two transposed 16x16 byte matrices (32 d-cols x 16 tokens) via Blackwell LDSM.8.MT1616.2."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m16n16.x2.trans.shared::cta.b8 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [3], loc=loc, ip=ip)),
    )


class _SelectedPositionDirectGqa8Kernel:
    """8-warp direct selected-position GQA kernel for ``head_dim=256, heads_per_kv=8``."""

    tile_n = 64
    prob_stride = 72  # 144 B/row -> zero 8-way bank conflicts across h_local=0..7
    warps = 8
    threads = 256
    head_dim = 256
    heads_per_kv = 8

    def __init__(
        self,
        *,
        q_heads: int,
        kv_heads: int,
        kv_is_fp8: bool,
        page_size: int,
        key_strides: tuple[int, int, int],
        value_strides: tuple[int, int, int],
        selection_width: int = 2051,
        selection_groups: int = 1,
        inline_scale_offsets: tuple[int, int] | None = None,
        implicit_row_tables: bool = True,
    ) -> None:
        self.q_heads = int(q_heads)
        self.kv_heads = int(kv_heads)
        if self.q_heads != self.kv_heads * self.heads_per_kv:
            raise ValueError("direct GQA8 requires q_heads == 8 * kv_heads")
        self.kv_is_fp8 = bool(kv_is_fp8)
        self.page_size = int(page_size)
        self.page_is_pow2 = self.page_size > 0 and (self.page_size & (self.page_size - 1)) == 0
        self.page_shift = self.page_size.bit_length() - 1 if self.page_is_pow2 else 0
        self.page_mask = self.page_size - 1 if self.page_is_pow2 else 0
        self.selection_width = int(selection_width)
        self.selection_groups = int(selection_groups)
        self.inline_scale_offsets = inline_scale_offsets
        self.implicit_row_tables = bool(implicit_row_tables)
        self.key_page_stride, self.key_token_stride, self.key_head_stride = map(int, key_strides)
        self.value_page_stride, self.value_token_stride, self.value_head_stride = map(int, value_strides)
        self.shared_cache_strides = tuple(map(int, key_strides)) == tuple(map(int, value_strides))
        self.tile_count = (self.selection_width + self.tile_n - 1) // self.tile_n
        self.kv_stages = 2 if self.kv_is_fp8 else 1
        self.base_stages = 2
        self._validate_static_smem_budget()

    def static_smem_bytes(self) -> int:
        offset = 0

        def _alloc(nbytes: int, align: int = 1) -> None:
            nonlocal offset
            offset = ((offset + align - 1) // align) * align + nbytes

        if self.kv_is_fp8:
            # 2-stage K raw + 2-stage V raw (16 KB each = 64 KB total)
            _alloc(self.kv_stages * self.tile_n * self.head_dim, 128)
            _alloc(self.kv_stages * self.tile_n * self.head_dim, 128)
            if self.inline_scale_offsets is not None:
                _alloc(self.kv_stages * self.tile_n * 4, 16)
                _alloc(self.kv_stages * self.tile_n * 4, 16)
        else:
            # 1-stage BF16 K + 1-stage BF16 V (32 KB each = 64 KB total)
            _alloc(self.tile_n * self.head_dim * 2, 128)
            _alloc(self.tile_n * self.head_dim * 2, 128)
        _alloc(self.heads_per_kv * self.prob_stride * 2, 128)  # s_prob [8, 72] BF16 (bank-conflict-free)
        _alloc(self.warps * self.heads_per_kv * 4, 16)    # s_warp_max [8, 8] F32
        _alloc(self.warps * self.heads_per_kv * 4, 16)    # s_warp_sum [8, 8] F32
        _alloc(self.base_stages * self.tile_n * 8, 16)    # s_k_bases [2, 64] I64
        if not self.shared_cache_strides:
            _alloc(self.base_stages * self.tile_n * 8, 16)  # s_v_bases [2, 64] I64
        _alloc(self.tile_count * 4, 4)                    # tile_flags
        _alloc(self.tile_count * 4, 4)                    # active_tiles
        _alloc(4, 4)                                      # shared_num_extra
        return offset

    def _validate_static_smem_budget(self) -> None:
        smem_bytes = self.static_smem_bytes()
        if smem_bytes > _MAX_SELECTED_FORWARD_SMEM_BYTES:
            raise ValueError(
                f"direct GQA8 selected-position kernel requires {smem_bytes} B static SMEM "
                f"(exceeds {_MAX_SELECTED_FORWARD_SMEM_BYTES} B limit)"
            )

    @cute.jit
    def _resolve_bases_64(
        self,
        tile: Int32,
        stage: Int32,
        kv_head: Int32,
        position_base: Int64,
        table_row_base: Int64,
        request_valid,
        query_position: Int64,
        block_table: cute.Pointer,
        selected_positions: cute.Pointer,
        key_bases: cute.Tensor,
        value_bases: cute.Tensor | None,
        num_cache_pages: Int64,
        table_width: Int64,
        token: Int32,
    ) -> None:
        """Resolve one token's 64-bit KV cache base offset (threads 0..63 in parallel)."""
        selected_column = tile * Int32(self.tile_n) + token
        key_base = Int64(-1)
        val_base = Int64(-1)
        if request_valid & (selected_column < Int32(self.selection_width)):
            logical_position = selected_positions[position_base + selected_column.to(Int64)].to(Int64)
            if (logical_position >= Int64(0)) & (logical_position <= query_position):
                if const_expr(self.page_is_pow2):
                    logical_page = logical_position >> Int64(self.page_shift)
                    in_page = logical_position & Int64(self.page_mask)
                else:
                    logical_page = logical_position // Int64(self.page_size)
                    in_page = logical_position - logical_page * Int64(self.page_size)
                if logical_page < table_width:
                    page_id = block_table[table_row_base + logical_page].to(Int64)
                    if (page_id >= Int64(0)) & (page_id < num_cache_pages):
                        key_base = (
                            page_id * Int64(self.key_page_stride)
                            + in_page * Int64(self.key_token_stride)
                            + kv_head.to(Int64) * Int64(self.key_head_stride)
                        )
                        if const_expr(not self.shared_cache_strides):
                            val_base = (
                                page_id * Int64(self.value_page_stride)
                                + in_page * Int64(self.value_token_stride)
                                + kv_head.to(Int64) * Int64(self.value_head_stride)
                            )
        key_bases[stage, token] = key_base
        if const_expr(not self.shared_cache_strides):
            value_bases[stage, token] = val_base

    @cute.jit
    def _issue_fp8_kv_stage(
        self,
        stage: Int32,
        kv_head: Int32,
        key_cache: cute.Pointer,
        value_cache: cute.Pointer,
        key_bases: cute.Tensor,
        value_bases: cute.Tensor | None,
        s_k_raw_base: Int32,
        s_v_raw_base: Int32,
        s_k_scale_base: Int32,
        s_v_scale_base: Int32,
        thread: Int32,
    ) -> None:
        """Issue 256-thread swizzled 16B cp.async for 64 tokens of FP8 K + V + inline scales."""
        # 64 tokens * 16 chunks/token = 1024 chunks / 256 threads = 4 chunks per thread.
        # Map consecutive threads across the 16 chunks of a token so all 16 threads in a
        # half-warp share the SAME token's base address and coalesce 256B per token!
        chunk16 = thread & Int32(15)
        tok_in_group = thread >> Int32(4)  # 0..15 -> 16 tokens per iteration x 4 iters = 64 tokens!
        k_stage_addr = s_k_raw_base + stage * Int32(self.tile_n * self.head_dim)
        v_stage_addr = s_v_raw_base + stage * Int32(self.tile_n * self.head_dim)
        dim_off = (chunk16 << Int32(4)).to(Int64)

        for it in cutlass.range_constexpr(4):
            tok = tok_in_group + Int32(it * 16)
            swiz_c = chunk16 ^ (tok & Int32(15))
            smem_off = tok * Int32(256) + (swiz_c << Int32(4))

            k_base = Int64(key_bases[stage, tok])
            k_valid = k_base >= Int64(0)
            k_safe = Int64(cutlass.select_(k_valid, k_base, Int64(0)))
            k_bytes = cutlass.select_(k_valid, Int32(16), Int32(0))
            _cp_async_load_128b_zfill(
                k_stage_addr + smem_off,
                _pointer_as_int64(key_cache, k_safe + dim_off),
                k_bytes,
            )

            if const_expr(self.shared_cache_strides):
                v_valid = k_valid
                v_safe = k_safe
                v_bytes = k_bytes
            else:
                v_base = Int64(value_bases[stage, tok])
                v_valid = v_base >= Int64(0)
                v_safe = Int64(cutlass.select_(v_valid, v_base, Int64(0)))
                v_bytes = cutlass.select_(v_valid, Int32(16), Int32(0))
            _cp_async_load_128b_zfill(
                v_stage_addr + smem_off,
                _pointer_as_int64(value_cache, v_safe + dim_off),
                v_bytes,
            )

        if const_expr(self.inline_scale_offsets is not None):
            # Threads 0..63 load K inline scales; threads 64..127 load V inline scales!
            if thread < Int32(64):
                tok_k = thread
                ks_off = Int64(key_bases[stage, tok_k])
                ks_valid = ks_off >= Int64(0)
                ks_safe = Int64(cutlass.select_(ks_valid, ks_off, Int64(0)))
                valid_k_addr = (
                    _pointer_as_int64(key_cache, ks_safe)
                    - kv_head.to(Int64) * Int64(self.key_head_stride)
                    + Int64(self.inline_scale_offsets[0])
                    + kv_head.to(Int64) * Int64(4)
                )
                fallback_k = _pointer_as_int64(key_cache, Int64(0))
                _cp_async_load_32b_zfill(
                    s_k_scale_base + (stage * Int32(self.tile_n) + tok_k) * Int32(4),
                    Int64(cutlass.select_(ks_valid, valid_k_addr, fallback_k)),
                    cutlass.select_(ks_valid, Int32(4), Int32(0)),
                )
            elif thread < Int32(128):
                tok_v = thread - Int32(64)
                vs_off = (
                    Int64(key_bases[stage, tok_v])
                    if const_expr(self.shared_cache_strides)
                    else Int64(value_bases[stage, tok_v])
                )
                vs_valid = vs_off >= Int64(0)
                vs_safe = Int64(cutlass.select_(vs_valid, vs_off, Int64(0)))
                valid_v_addr = (
                    _pointer_as_int64(value_cache, vs_safe)
                    - kv_head.to(Int64) * Int64(self.value_head_stride)
                    + Int64(self.inline_scale_offsets[1])
                    + kv_head.to(Int64) * Int64(4)
                )
                fallback_v = _pointer_as_int64(value_cache, Int64(0))
                _cp_async_load_32b_zfill(
                    s_v_scale_base + (stage * Int32(self.tile_n) + tok_v) * Int32(4),
                    Int64(cutlass.select_(vs_valid, valid_v_addr, fallback_v)),
                    cutlass.select_(vs_valid, Int32(4), Int32(0)),
                )
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _issue_bf16_plane(
        self,
        base_stage: Int32,
        source: cute.Pointer,
        bases: cute.Tensor,
        s_plane_addr: Int32,
        thread: Int32,
    ) -> None:
        """Issue 256-thread swizzled 16B cp.async for 64 tokens of BF16 K or V (32 KB)."""
        # 64 tokens * 32 chunks16B/token = 2048 chunks / 256 threads = 8 chunks per thread.
        # Map 32 threads (1 warp) across the 32 chunks of 1 token -> 8 warps = 8 tokens/iter x 8 iters!
        chunk16 = thread & Int32(31)
        tok_in_group = thread >> Int32(5)  # 0..7
        elem_off = (chunk16 << Int32(3)).to(Int64)  # 8 BF16 elements per 16B chunk
        for it in cutlass.range_constexpr(8):
            tok = tok_in_group + Int32(it * 8)
            swiz_c = chunk16 ^ (tok & Int32(7))
            smem_off = tok * Int32(512) + (swiz_c << Int32(4))
            base = Int64(bases[base_stage, tok])
            valid = base >= Int64(0)
            safe = Int64(cutlass.select_(valid, base, Int64(0)))
            nbytes = cutlass.select_(valid, Int32(16), Int32(0))
            _cp_async_load_128b_zfill(
                s_plane_addr + smem_off,
                _pointer_as_int64(source, safe + elem_off),
                nbytes,
            )
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _launch(
        self,
        query: cute.Pointer,
        key_cache: cute.Pointer,
        value_cache: cute.Pointer,
        k_descale: cute.Pointer,
        v_descale: cute.Pointer,
        block_table: cute.Pointer,
        request_ids: cute.Pointer,
        selected_positions: cute.Pointer,
        query_positions: cute.Pointer,
        partial_output: cute.Pointer,
        partial_lse: cute.Pointer,
        output: cute.Pointer,
        num_cache_pages: Int64,
        table_batch: Int64,
        table_width: Int64,
        softmax_scale: Float32,
        rows: Int32,
        splits: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
        rht_v_signs: cute.Pointer | None = None,
    ) -> None:
        if rows > Int32(0):
            if const_expr(live_rows_ptr is None):
                self.kernel(
                    query,
                    key_cache,
                    value_cache,
                    k_descale,
                    v_descale,
                    block_table,
                    request_ids,
                    selected_positions,
                    query_positions,
                    output,
                    num_cache_pages,
                    table_batch,
                    table_width,
                    softmax_scale,
                    rows,
                ).launch(
                    grid=(rows, self.kv_heads, 1),
                    block=(self.threads, 1, 1),
                    cluster=(1, 1, 1),
                    stream=stream,
                )
            else:
                self.kernel(
                    query,
                    key_cache,
                    value_cache,
                    k_descale,
                    v_descale,
                    block_table,
                    request_ids,
                    selected_positions,
                    query_positions,
                    output,
                    num_cache_pages,
                    table_batch,
                    table_width,
                    softmax_scale,
                    rows,
                    live_rows_ptr,
                ).launch(
                    grid=(rows, self.kv_heads, 1),
                    block=(self.threads, 1, 1),
                    cluster=(1, 1, 1),
                    stream=stream,
                )

    @cute.kernel
    def kernel(
        self,
        query: cute.Pointer,
        key_cache: cute.Pointer,
        value_cache: cute.Pointer,
        k_descale: cute.Pointer,
        v_descale: cute.Pointer,
        block_table: cute.Pointer,
        request_ids: cute.Pointer,
        selected_positions: cute.Pointer,
        query_positions: cute.Pointer,
        output: cute.Pointer,
        num_cache_pages: Int64,
        table_batch: Int64,
        table_width: Int64,
        softmax_scale: Float32,
        rows: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ) -> None:
        row_idx, kv_head_idx, _ = cute.arch.block_idx()
        row = Int32(row_idx)
        if const_expr(live_rows_ptr is not None):
            if row >= load_live_rows(rows, live_rows_ptr):
                exit_thread()

        tidx, _, _ = cute.arch.thread_idx()
        thread = Int32(tidx)
        warp_id = thread >> Int32(5)
        lane = thread & Int32(31)
        h_local = lane >> Int32(2)      # 0..7 (exact query head index within KV group!)
        tg = lane & Int32(3)            # 0..3
        kv_head = Int32(kv_head_idx)
        selection_group = kv_head // Int32(self.kv_heads // self.selection_groups)
        first_query_head = kv_head * Int32(self.heads_per_kv)

        if const_expr(self.implicit_row_tables):
            request_id = cutlass.select_(table_batch == Int64(1), Int64(0), row.to(Int64))
        else:
            request_id = request_ids[row].to(Int64)
        query_position = query_positions[row].to(Int64)
        request_valid = (request_id >= Int64(0)) & (request_id < table_batch)
        position_base = (
            row.to(Int64) * Int64(self.selection_groups) + selection_group.to(Int64)
        ) * Int64(self.selection_width)
        table_row_base = request_id * table_width

        k_descale_scalar = Float32(1.0)
        v_descale_scalar = Float32(1.0)
        if const_expr(self.kv_is_fp8 and self.inline_scale_offsets is None):
            k_descale_scalar = Float32(k_descale[0])
            v_descale_scalar = Float32(v_descale[0])
        score_scale = Float32(softmax_scale * Float32(_LOG2_E)) * k_descale_scalar

        allocator = cutlass.utils.SmemAllocator()
        s_k_raw_addr = Int32(0)
        s_v_raw_addr = Int32(0)
        s_k_scale_addr = Int32(0)
        s_v_scale_addr = Int32(0)
        if const_expr(self.kv_is_fp8):
            s_k_raw = allocator.allocate_tensor(
                element_type=Uint8,
                layout=cute.make_layout((self.kv_stages * self.tile_n * self.head_dim,), stride=(1,)),
                byte_alignment=128,
            )
            s_v_raw = allocator.allocate_tensor(
                element_type=Uint8,
                layout=cute.make_layout((self.kv_stages * self.tile_n * self.head_dim,), stride=(1,)),
                byte_alignment=128,
            )
            s_k_raw_addr = shared_ptr_to_u32(s_k_raw.iterator)
            s_v_raw_addr = shared_ptr_to_u32(s_v_raw.iterator)
            if const_expr(self.inline_scale_offsets is not None):
                s_k_scale = allocator.allocate_tensor(
                    element_type=Float32,
                    layout=cute.make_layout((self.kv_stages * self.tile_n,), stride=(1,)),
                    byte_alignment=16,
                )
                s_v_scale = allocator.allocate_tensor(
                    element_type=Float32,
                    layout=cute.make_layout((self.kv_stages * self.tile_n,), stride=(1,)),
                    byte_alignment=16,
                )
                s_k_scale_addr = shared_ptr_to_u32(s_k_scale.iterator)
                s_v_scale_addr = shared_ptr_to_u32(s_v_scale.iterator)
        else:
            s_k_bf16 = allocator.allocate_tensor(
                element_type=Uint8,
                layout=cute.make_layout((self.tile_n * self.head_dim * 2,), stride=(1,)),
                byte_alignment=128,
            )
            s_v_bf16 = allocator.allocate_tensor(
                element_type=Uint8,
                layout=cute.make_layout((self.tile_n * self.head_dim * 2,), stride=(1,)),
                byte_alignment=128,
            )
            s_k_raw_addr = shared_ptr_to_u32(s_k_bf16.iterator)
            s_v_raw_addr = shared_ptr_to_u32(s_v_bf16.iterator)

        s_prob = allocator.allocate_tensor(
            element_type=BFloat16,
            layout=cute.make_layout((self.heads_per_kv, self.prob_stride), stride=(self.prob_stride, 1)),
            byte_alignment=128,
        )
        s_prob_addr = shared_ptr_to_u32(s_prob.iterator)
        s_warp_max = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((self.warps, self.heads_per_kv), stride=(self.heads_per_kv, 1)),
            byte_alignment=16,
        )
        s_warp_sum = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((self.warps, self.heads_per_kv), stride=(self.heads_per_kv, 1)),
            byte_alignment=16,
        )
        key_bases = allocator.allocate_tensor(
            element_type=Int64,
            layout=cute.make_layout((self.base_stages, self.tile_n), stride=(self.tile_n, 1)),
            byte_alignment=16,
        )
        value_bases = None
        if const_expr(not self.shared_cache_strides):
            value_bases = allocator.allocate_tensor(
                element_type=Int64,
                layout=cute.make_layout((self.base_stages, self.tile_n), stride=(self.tile_n, 1)),
                byte_alignment=16,
            )
        tile_flags = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.tile_count,), stride=(1,)),
            byte_alignment=4,
        )
        active_tiles = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.tile_count,), stride=(1,)),
            byte_alignment=4,
        )
        shared_num_extra = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((1,), stride=(1,)),
            byte_alignment=4,
        )

        # Resolve tile 0 bases in parallel across threads 0..63.
        if thread == Int32(0):
            shared_num_extra[0] = Int32(0)
        if thread < Int32(self.tile_n):
            self._resolve_bases_64(
                Int32(0),
                Int32(0),
                kv_head,
                position_base,
                table_row_base,
                request_valid,
                query_position,
                block_table,
                selected_positions,
                key_bases,
                value_bases,
                num_cache_pages,
                table_width,
                thread,
            )

        # Load query [8, 256] BF16 straight into 32 Uint32 registers per thread (zero SMEM!).
        # FP8 matches ldmatrix_m8n8x4_b16's natural 4-elem/lane ordering with 16 coalesced 64-bit loads.
        q_a0 = cute.make_rmem_tensor(cute.make_layout((16,), stride=(1,)), Uint32)
        q_a2 = cute.make_rmem_tensor(cute.make_layout((16,), stride=(1,)), Uint32)
        q_row_base = (
            (row.to(Int64) * Int64(self.q_heads) + (first_query_head + h_local).to(Int64))
            * Int64(self.head_dim)
        )
        q_ptr_base = Int64(query.toint()) + q_row_base * Int64(2)
        if const_expr(self.kv_is_fp8):
            for k16 in cutlass.range_constexpr(16):
                q_col0 = Int64(k16 * 16) + (tg << Int32(2)).to(Int64)
                qa0, qa2 = ld_global_nc_v2_u32(q_ptr_base + q_col0 * Int64(2))
                q_a0[k16] = qa0
                q_a2[k16] = qa2
        else:
            for k16 in cutlass.range_constexpr(16):
                q_col0 = Int64(k16 * 16) + (tg << Int32(1)).to(Int64)
                q_a0[k16] = ld_global_nc_u32(q_ptr_base + q_col0 * Int64(2))
                q_a2[k16] = ld_global_nc_u32(q_ptr_base + (q_col0 + Int64(8)) * Int64(2))

        cute.arch.sync_threads()

        # Issue tile 0 KV fetch immediately so it overlaps with extra-tile flag scan & compaction!
        if const_expr(self.kv_is_fp8):
            self._issue_fp8_kv_stage(
                Int32(0),
                kv_head,
                key_cache,
                value_cache,
                key_bases,
                value_bases,
                s_k_raw_addr,
                s_v_raw_addr,
                s_k_scale_addr,
                s_v_scale_addr,
                thread,
            )
        else:
            self._issue_bf16_plane(Int32(0), key_cache, key_bases, s_k_raw_addr, thread)
            v_bases_0 = key_bases if const_expr(self.shared_cache_strides) else value_bases
            self._issue_bf16_plane(Int32(0), value_cache, v_bases_0, s_v_raw_addr, thread)

        # Scan extra tiles (1..tile_count-1): each warp owns one tile per iter,
        # checks 2 elements per lane, reduces with ballot, and lane 0 writes tile_flags once
        # (zero cross-warp WAW hazards under racecheck).
        extra_tiles = self.tile_count - 1
        if const_expr(extra_tiles > 0):
            for scan_iter in cutlass.range_constexpr((extra_tiles + self.warps - 1) // self.warps):
                local_tile = Int32(1 + scan_iter * self.warps) + warp_id
                if local_tile < Int32(self.tile_count):
                    hit_lane = Int32(0)
                    col0 = (local_tile << Int32(6)) + lane
                    if request_valid & (col0 < Int32(self.selection_width)):
                        lp0 = selected_positions[position_base + col0.to(Int64)].to(Int64)
                        if (lp0 >= Int64(0)) & (lp0 <= query_position):
                            hit_lane = Int32(1)
                    col1 = col0 + Int32(32)
                    if request_valid & (col1 < Int32(self.selection_width)):
                        lp1 = selected_positions[position_base + col1.to(Int64)].to(Int64)
                        if (lp1 >= Int64(0)) & (lp1 <= query_position):
                            hit_lane = Int32(1)
                    any_hit = _vote_ballot_sync(hit_lane) != Uint32(0)
                    if lane == Int32(0):
                        tile_flags[local_tile] = cutlass.select_(any_hit, Int32(1), Int32(0))
            cute.arch.sync_threads()

            # Compact active extra tiles in Warp 0 via ballot + popc.
            if warp_id == Int32(0):
                num_extra_w = Int32(0)
                lane_mask = (Uint32(1) << Uint32(lane)) - Uint32(1)
                for chunk in cutlass.range_constexpr((extra_tiles + 31) // 32):
                    local_tile = Int32(1 + chunk * 32) + lane
                    hit = Int32(0)
                    if local_tile < Int32(self.tile_count):
                        if tile_flags[local_tile] != Int32(0):
                            hit = Int32(1)
                    ballot = _vote_ballot_sync(hit)
                    if hit != Int32(0):
                        active_tiles[num_extra_w + _popc_u32(ballot & lane_mask)] = local_tile
                    num_extra_w += _popc_u32(ballot)
                if lane == Int32(0):
                    shared_num_extra[0] = num_extra_w
            cute.arch.sync_threads()

            num_extra = Int32(shared_num_extra[0])
            if num_extra > Int32(0):
                if thread < Int32(self.tile_n):
                    self._resolve_bases_64(
                        Int32(active_tiles[0]),
                        Int32(1),
                        kv_head,
                        position_base,
                        table_row_base,
                        request_valid,
                        query_position,
                        block_table,
                        selected_positions,
                        key_bases,
                        value_bases,
                        num_cache_pages,
                        table_width,
                        thread,
                    )
        else:
            num_extra = Int32(0)

        # Wait for tile 0 KV load (for BF16, keep V[0] in flight while QK runs on K[0]).
        if const_expr(self.kv_is_fp8):
            cute.arch.cp_async_wait_group(0)
        else:
            cute.arch.cp_async_wait_group(1)
        cute.arch.sync_threads()

        # Persistent per-thread state: 8 output accumulators + 1 row_max + 1 row_sum = 10 F32 regs!
        o_d0 = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Float32)
        o_d1 = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Float32)
        for n8 in cutlass.range_constexpr(4):
            o_d0[n8] = Float32(0.0)
            o_d1[n8] = Float32(0.0)
        row_max = -Float32.inf
        row_sum = Float32(0.0)

        # Precompute thread-invariant indices for LDSM QK and PV MMAs.
        qk_tok_ldm = (warp_id << Int32(3)) + (lane & Int32(7))
        qk_mat_idx = lane >> Int32(3)  # 0..3
        qk_tok0 = (warp_id << Int32(3)) + (tg << Int32(1))
        qk_tok1 = qk_tok0 + Int32(1)

        # FP8 PV: Blackwell LDSM.8.MT1616.2 row permutation (lands directly in m16n8k16 B layout).
        l16 = lane & Int32(15)
        pv_fp8_v_row = (
            (l16 & Int32(1))
            | ((l16 & Int32(4)) >> Int32(1))
            | ((l16 & Int32(8)) >> Int32(1))
            | ((l16 & Int32(2)) << Int32(2))
        )
        pv_fp8_chunk_base = (warp_id << Int32(1)) + (lane >> Int32(4))

        # BF16 PV: LDSM.16.MT88.4 row and chunk indices (2 hardware transposes cover all 4 n8 tiles).
        pv_bf16_t_off = (lane & Int32(7)) + (((lane >> Int32(3)) & Int32(1)) << Int32(3))
        pv_bf16_c_off = lane >> Int32(4)

        total_tiles = num_extra + Int32(1)
        for step in cutlass.range(total_tiles, unroll=1):
            cur = step & Int32(1)
            nxt = cur ^ Int32(1)
            has_next = (step + Int32(1)) < total_tiles

            if const_expr(self.kv_is_fp8):
                # 1. Immediately issue next tile's K+V+scales into nxt stage (100% overlapped with QK+Softmax+PV!).
                if has_next:
                    self._issue_fp8_kv_stage(
                        nxt,
                        kv_head,
                        key_cache,
                        value_cache,
                        key_bases,
                        value_bases,
                        s_k_raw_addr,
                        s_v_raw_addr,
                        s_k_scale_addr,
                        s_v_scale_addr,
                        thread,
                    )

            # 2. All 8 warps compute QK MMA via hardware LDSM (4 LDSM FP8 / 8 LDSM BF16).
            c0 = Float32(0.0)
            c1 = Float32(0.0)
            if const_expr(self.kv_is_fp8):
                k_row_base = (
                    s_k_raw_addr
                    + cur * Int32(self.tile_n * self.head_dim)
                    + qk_tok_ldm * Int32(256)
                )
                qk_swiz_mask = qk_tok_ldm & Int32(15)
                for slab in cutlass.range_constexpr(4):
                    swiz_c = (Int32(slab * 4) + qk_mat_idx) ^ qk_swiz_mask
                    k0, k1, k2, k3 = ldmatrix_m8n8x4_b16(k_row_base + (swiz_c << Int32(4)))
                    kregs = (k0, k1, k2, k3)
                    for blk in cutlass.range_constexpr(4):
                        k16 = slab * 4 + blk
                        b0, b1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(kregs[blk])
                        c0, c1, _, _ = bf16_mma_m16n8k16_f32(
                            c0, c1, Float32(0.0), Float32(0.0),
                            q_a0[k16], Uint32(0), q_a2[k16], Uint32(0),
                            b0, b1,
                        )
                if const_expr(self.inline_scale_offsets is not None):
                    ks_stage = s_k_scale_addr + cur * Int32(self.tile_n * 4)
                    c0 = c0 * ld_shared_f32(ks_stage + qk_tok0 * Int32(4))
                    c1 = c1 * ld_shared_f32(ks_stage + qk_tok1 * Int32(4))
            else:
                k_row_base = s_k_raw_addr + qk_tok_ldm * Int32(512)
                qk_swiz_mask = qk_tok_ldm & Int32(7)
                for slab in cutlass.range_constexpr(8):
                    swiz_c = (Int32(slab * 4) + qk_mat_idx) ^ qk_swiz_mask
                    r0, r1, r2, r3 = ldmatrix_m8n8x4_b16(k_row_base + (swiz_c << Int32(4)))
                    k16_a = slab * 2
                    c0, c1, _, _ = bf16_mma_m16n8k16_f32(
                        c0, c1, Float32(0.0), Float32(0.0),
                        q_a0[k16_a], Uint32(0), q_a2[k16_a], Uint32(0),
                        r0, r1,
                    )
                    k16_b = slab * 2 + 1
                    c0, c1, _, _ = bf16_mma_m16n8k16_f32(
                        c0, c1, Float32(0.0), Float32(0.0),
                        q_a0[k16_b], Uint32(0), q_a2[k16_b], Uint32(0),
                        r2, r3,
                    )

            valid0 = Int64(key_bases[cur, qk_tok0]) >= Int64(0)
            valid1 = Int64(key_bases[cur, qk_tok1]) >= Int64(0)
            s0 = cutlass.select_(valid0, c0 * score_scale, -Float32.inf)
            s1 = cutlass.select_(valid1, c1 * score_scale, -Float32.inf)

            m_loc = fmax(s0, s1)
            m_loc = fmax(m_loc, _shfl_xor_f32(m_loc, Int32(1)))
            m_loc = fmax(m_loc, _shfl_xor_f32(m_loc, Int32(2)))
            if tg == Int32(0):
                s_warp_max[warp_id, h_local] = m_loc

            # Barrier 1: s_warp_max visible, key_bases[cur] dead, (and BF16 s_k dead).
            cute.arch.sync_threads()

            if const_expr(not self.kv_is_fp8):
                # For BF16 1-stage, K[step] is dead; immediately issue K[step+1]!
                if has_next:
                    self._issue_bf16_plane(nxt, key_cache, key_bases, s_k_raw_addr, thread)

            # 3. Online softmax across all 8 warps (deterministic order).
            m01 = fmax(Float32(s_warp_max[0, h_local]), Float32(s_warp_max[1, h_local]))
            m23 = fmax(Float32(s_warp_max[2, h_local]), Float32(s_warp_max[3, h_local]))
            m45 = fmax(Float32(s_warp_max[4, h_local]), Float32(s_warp_max[5, h_local]))
            m67 = fmax(Float32(s_warp_max[6, h_local]), Float32(s_warp_max[7, h_local]))
            tile_max = fmax(fmax(m01, m23), fmax(m45, m67))
            new_max = fmax(row_max, tile_max)

            rescale = Float32(1.0)
            p0 = Float32(0.0)
            p1 = Float32(0.0)
            if new_max != -Float32.inf:
                rescale = cutlass.select_(
                    row_max == -Float32.inf, Float32(0.0), _exp2_approx(row_max - new_max)
                )
                p0 = cutlass.select_(s0 == -Float32.inf, Float32(0.0), _exp2_approx(s0 - new_max))
                p1 = cutlass.select_(s1 == -Float32.inf, Float32(0.0), _exp2_approx(s1 - new_max))
                row_max = new_max

            ps = p0 + p1
            ps = ps + _shfl_xor_f32(ps, Int32(1))
            ps = ps + _shfl_xor_f32(ps, Int32(2))
            if tg == Int32(0):
                s_warp_sum[warp_id, h_local] = ps

            if const_expr(self.kv_is_fp8 and self.inline_scale_offsets is not None):
                vs_stage = s_v_scale_addr + cur * Int32(self.tile_n * 4)
                p0 = p0 * ld_shared_f32(vs_stage + qk_tok0 * Int32(4))
                p1 = p1 * ld_shared_f32(vs_stage + qk_tok1 * Int32(4))
            st_shared_u32(
                s_prob_addr + (h_local * Int32(self.prob_stride) + qk_tok0) * Int32(2),
                pack_f32x2_to_bfloat2(p0, p1),
            )

            # Resolve step + 2 bases into now-dead key_bases[cur] (overlapped with softmax!).
            if (step + Int32(2)) < total_tiles:
                if thread < Int32(self.tile_n):
                    self._resolve_bases_64(
                        Int32(active_tiles[step + Int32(1)]),
                        cur,
                        kv_head,
                        position_base,
                        table_row_base,
                        request_valid,
                        query_position,
                        block_table,
                        selected_positions,
                        key_bases,
                        value_bases,
                        num_cache_pages,
                        table_width,
                        thread,
                    )

            if const_expr(not self.kv_is_fp8):
                # Wait for V[step], keeping K[step+1] in flight if issued.
                if has_next:
                    cute.arch.cp_async_wait_group(1)
                else:
                    cute.arch.cp_async_wait_group(0)

            # Barrier 2: s_prob, s_warp_sum, (BF16 V[step]), and key_bases[cur] visible.
            cute.arch.sync_threads()

            # 4. Rescale accumulators & run 8-warp PV MMA (each warp owns 32 output dims = 4 N8 tiles!).
            s01 = Float32(s_warp_sum[0, h_local]) + Float32(s_warp_sum[1, h_local])
            s23 = Float32(s_warp_sum[2, h_local]) + Float32(s_warp_sum[3, h_local])
            s45 = Float32(s_warp_sum[4, h_local]) + Float32(s_warp_sum[5, h_local])
            s67 = Float32(s_warp_sum[6, h_local]) + Float32(s_warp_sum[7, h_local])
            row_sum = row_sum * rescale + ((s01 + s23) + (s45 + s67))
            for n8 in cutlass.range_constexpr(4):
                o_d0[n8] = o_d0[n8] * rescale
                o_d1[n8] = o_d1[n8] * rescale

            if const_expr(self.kv_is_fp8):
                v_stage_base = s_v_raw_addr + cur * Int32(self.tile_n * self.head_dim)
                for k16 in cutlass.range_constexpr(4):
                    t_base = Int32(k16 * 16)
                    p_addr = s_prob_addr + (h_local * Int32(self.prob_stride) + t_base + (tg << Int32(1))) * Int32(2)
                    p_a0 = ld_shared_u32(p_addr)
                    p_a2 = ld_shared_u32(p_addr + Int32(16))
                    t_load = t_base + pv_fp8_v_row
                    swiz_c = pv_fp8_chunk_base ^ (t_load & Int32(15))
                    f0, f1, f2, f3 = _ldmatrix_m16n16x2_trans_b8(
                        v_stage_base + t_load * Int32(256) + (swiz_c << Int32(4))
                    )
                    fregs = (f0, f1, f2, f3)
                    for n8 in cutlass.range_constexpr(4):
                        b0, b1 = fp8x4_e4m3_to_bfloat2x2_native_sm120(fregs[n8])
                        d0, d1, _, _ = bf16_mma_m16n8k16_f32(
                            o_d0[n8], o_d1[n8], Float32(0.0), Float32(0.0),
                            p_a0, Uint32(0), p_a2, Uint32(0),
                            b0, b1,
                        )
                        o_d0[n8] = d0
                        o_d1[n8] = d1
                # Wait for nxt stage K+V+scales (overlapped across QK + Softmax + PV!).
                if has_next:
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()
            else:
                for k16 in cutlass.range_constexpr(4):
                    t_base = Int32(k16 * 16)
                    p_addr = s_prob_addr + (h_local * Int32(self.prob_stride) + t_base + (tg << Int32(1))) * Int32(2)
                    p_a0 = ld_shared_u32(p_addr)
                    p_a2 = ld_shared_u32(p_addr + Int32(16))
                    t_load = t_base + pv_bf16_t_off
                    t_row_addr = s_v_raw_addr + t_load * Int32(512)
                    t_swiz = t_load & Int32(7)
                    for pair in cutlass.range_constexpr(2):
                        chunk16 = (warp_id << Int32(2)) + Int32(pair * 2) + pv_bf16_c_off
                        r0, r1, r2, r3 = ldmatrix_m8n8x4_trans_b16(
                            t_row_addr + ((chunk16 ^ t_swiz) << Int32(4))
                        )
                        n8_a = pair * 2
                        d0, d1, _, _ = bf16_mma_m16n8k16_f32(
                            o_d0[n8_a], o_d1[n8_a], Float32(0.0), Float32(0.0),
                            p_a0, Uint32(0), p_a2, Uint32(0),
                            r0, r1,
                        )
                        o_d0[n8_a] = d0
                        o_d1[n8_a] = d1
                        n8_b = pair * 2 + 1
                        d2, d3, _, _ = bf16_mma_m16n8k16_f32(
                            o_d0[n8_b], o_d1[n8_b], Float32(0.0), Float32(0.0),
                            p_a0, Uint32(0), p_a2, Uint32(0),
                            r2, r3,
                        )
                        o_d0[n8_b] = d2
                        o_d1[n8_b] = d3
                if has_next:
                    # Barrier 3: s_v dead -> issue V[step+1], wait for K[step+1], Barrier 4!
                    cute.arch.sync_threads()
                    v_bases_n = key_bases if const_expr(self.shared_cache_strides) else value_bases
                    self._issue_bf16_plane(nxt, value_cache, v_bases_n, s_v_raw_addr, thread)
                    cute.arch.cp_async_wait_group(1)
                    cute.arch.sync_threads()

        # Final normalization + coalesced 32-bit packed BF16x2 stores.
        inv_sum = cutlass.select_(
            (row_sum > Float32(0.0)) & (row_max != -Float32.inf),
            Float32(1.0) / row_sum,
            Float32(0.0),
        ) * v_descale_scalar
        out_row_base = (
            Int64(output.toint())
            + (
                (row.to(Int64) * Int64(self.q_heads) + (first_query_head + h_local).to(Int64))
                * Int64(self.head_dim)
            )
            * Int64(2)
        )
        d_warp_base = (warp_id << Int32(5)) + (tg << Int32(1))
        for n8 in cutlass.range_constexpr(4):
            col = (d_warp_base + Int32(n8 * 8)).to(Int64)
            st_global_u32(
                out_row_base + col * Int64(2),
                pack_f32x2_to_bfloat2(o_d0[n8] * inv_sum, o_d1[n8] * inv_sum),
            )
