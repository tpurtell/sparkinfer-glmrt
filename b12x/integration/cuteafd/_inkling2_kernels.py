"""Inkling 2 relative-position GQA attention on MiMo's online GQA structure.

Arithmetic follows the cuteafd Inkling 2 reference (``python/reference/
families/inkling2/model.py::relative_attention``, #1915; the same rule as the
pinned vLLM ``d664cd1e`` ``tests/models/inkling2/test_attention.py::
_ref_attention``):

    scores[q, k] = (q . k + bias[q, head, q_pos - k_pos] / scale) * scale
    p = exp(scores - M) / (sum_k exp(scores - M) + exp(sink[q, head] - M))
    out = p @ v

with ``scale = head_dim ** -0.5``, the bias defined for distances ``0 <= d <
extent`` and zero beyond, keys masked to ``k_pos <= q_pos`` and, on sliding-
window layers, ``k_pos > q_pos - window`` (``extent == window`` there; global
layers use the checkpoint's ``rel_extent``). The sink is one unscaled logit
per (token, head). The output gate (``sigmoid(gate) * out``), the L2 clips and
the per-token log-scaling of q and r run outside this tile.

What changes against :class:`MimoGqaAttention`: head dims 128/128; a bias
gathered per (M row, key column) from ``rel`` (BF16 ``[rows, heads, extent]``)
and added to the raw FP32 accumulator as ``bias / scale`` before the online
softmax applies ``scale``; the sink read per (row, head) from an F32 ``[rows,
heads]`` tensor instead of per head. The split merge reads the same per-row
sink. Ring/paged key addressing, cp.async staging, the MMA shapes and the
base-2 FP32 online softmax with BF16 probabilities into the PV MMA are
MiMo's, inherited unchanged (``_resolve``, ``_layouts``, ``_tiled_mma_*``).
Prefill double-buffers K, V and the staged bias slice across the full QK/PV
compute step (aliasing ``s_q`` onto the second K stage once ``r_q`` is loaded
into registers), splits ``(K + rel)`` and ``V`` into separate ``cp.async``
commit groups, and specializes interior unmasked tiles with immediate-offset
shared-memory bias loads.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import warp
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    ld_global_nc_f32,
    ld_global_nc_u8,
    ld_global_nc_v4_u32,
    ld_shared_bf16_to_f32,
    ld_shared_f32,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    pack_f32x2_to_bfloat2,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_v2_f32,
    st_global_v2_u32,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x.attention._shared.gqa_int_cache import (
    GQA_INT_FORMATS,
    decode_packed_int_group_scale_f16_bias,
    load_staged_int_group_scale_f16_bias,
    stage_int_head_meta_async,
)
from b12x.attention._shared.kv_int_quant import (
    cvt_f16_bits_to_f32,
    ld_global_nc_u16,
    shfl_idx_f32,
    u8x8_asym_f16_1024_fma_to_bf16x2x4,
)
from b12x.attention._shared.contiguous import layout_utils
from b12x.attention._shared.contiguous.forward import warp_mma_gemm
from b12x.attention._shared.contiguous.softmax import Softmax
from b12x.attention.paged._selected_forward import _cp_async_load_128b_zfill

from ._gqa_warp_verify import (
    finalize_scale_warp,
    load_q_regs_slice,
    online_softmax_pack_warp,
    pv_bf16_rs_swiz_warp,
    qk_bf16_swiz_warp,
    rcp_approx_ftz_f32,
)
from ._mimo_kernels import LOG2_E, MAX_SPLITS, MimoGqaAttention, MimoSplitMerge, _ceil
from ._fp8_weights import _e4m3x8_scaled_bf16

__all__ = ["DEFAULT_SPLIT_CHUNK", "InklingGqaAttention", "InklingSplitMerge"]

DEFAULT_SPLIT_CHUNK = 512


@dsl_user_op
def _cp_async_load_32b_zfill(
    smem_addr: Int32,
    gmem_addr: Int64,
    src_bytes: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """4-byte ``cp.async.ca`` copy with zero-fill past ``src_bytes``."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global [$0], [$1], 4, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_bf16_f32_off(addr: Int32, byte_offset: int = 0, *, loc=None, ip=None) -> Float32:
    """Load one BF16 from shared memory at ``addr + byte_offset`` and widen to FP32."""
    offset = int(byte_offset)
    address = f"[$1+{offset}]" if offset else "[$1]"
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int32(addr).ir_value(loc=loc, ip=ip)],
            f"{{ .reg .b16 tmp; ld.shared.b16 tmp, {address}; cvt.f32.bf16 $0, tmp; }}",
            "=f,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_bf16_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    """Load one global BF16 via ``.nc`` and convert to FP32."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 tmp; ld.global.nc.u16 tmp, [$1]; cvt.f32.bf16 $0, tmp; }",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class InklingGqaAttention(MimoGqaAttention):
    """MiMo's GQA tile with Inkling's distance bias and per-(token, head) sinks.

    ``extent`` is the bias table's last axis (local layers: the window; global
    layers: ``rel_extent``). The kernel entry takes ``rel`` (BF16 ``[rows,
    heads, extent]``) and ``sinks`` (F32 ``[rows, heads]``) where MiMo takes
    its per-head sink pointer; both are indexed by the live row (``row0 +
    token``) and the global head id. ``direct`` writes BF16 output with the
    sink in the denominator; otherwise normalized FP32 split partials and LSE
    without the sink, which :class:`InklingSplitMerge` adds once.
    """

    allow_scalar_page_tile = False

    def __init__(self, *, heads: int, kv_heads: int, tokens: int, window: int, paged: bool, extent: int,
                 softmax_scale: float, direct: bool = True, page_rows: int = 64, ring_rows: int = 2048,
                 kv_warps: int = 4, kv_format: str = "bf16", per_row_splits: bool = False,
                 split_chunk: int = DEFAULT_SPLIT_CHUNK):
        super().__init__(heads=heads, kv_heads=kv_heads, tokens=tokens, window=window, paged=paged, sink=True,
                         direct=direct, softmax_scale=softmax_scale, page_rows=page_rows, ring_rows=ring_rows,
                         head=128, v_head=128, kv_warps=kv_warps,
                         kv_int=kv_format if kv_format in GQA_INT_FORMATS else None)
        # Inkling's kernel allocates full (2, tile_n) key_pos and _qk_bias_softmax always
        # consumes key_pos[buf, col] on boundary/partial tiles, so _resolve must populate it.
        self.scalar_key_bounds = False
        self.kv_format = kv_format
        if kv_format not in (("bf16", "fp8", *GQA_INT_FORMATS) if paged else ("bf16", "i8")):
            raise ValueError("unsupported Inkling global/local KV format")
        self.per_row_splits = bool(per_row_splits)
        self.split_chunk = int(split_chunk)
        if self.split_chunk <= 0:
            raise ValueError("split_chunk must be positive")
        if self.per_row_splits and (self.tokens != 1 or not self.paged or self.direct):
            raise ValueError("per_row_splits requires paged single-row non-direct decode")
        if kv_format == "fp8":
            self.record_bytes = self.record + self.kv_heads * 8
        self.scale_offset = self.record if kv_format == "fp8" else 0
        self.extent = int(extent)
        if self.extent <= 0:
            raise ValueError("the relative bias extent must be positive")
        if self.window > 0 and self.extent != self.window:
            raise ValueError("a sliding-window layer's bias extent is its window")
        # The online softmax multiplies the raw accumulator by scale, so the
        # bias enters the accumulator as bias / scale (the reference's order).
        self.bias_scale = 1.0 / float(softmax_scale)
        # Bias staging per M row: the tile's tile_n distances start at an 8-aligned
        # distance, so up to tile_n + 7 elements, rounded to whole 16-byte vectors.
        self.rel_stage = _ceil(self.tile_n + 7, 8) * 8
        self.rel_vectors = self.rel_stage // 8
        if self.extent % 8:
            raise ValueError("the bias extent must be a multiple of 8 (16-byte staging vectors)")
        # Prefill (tile_m == tile_n == 64) already runs at 1 CTA/SM and aliases s_q onto s_k1
        # once r_q is preloaded, fitting full 2-stage K/V/rel pipelining in 92.3 KiB SMEM.
        # Decode (tile_m == 16) keeps V raw unaliased across all integer formats in <= 49.5 KiB SMEM
        # (2 CTAs/SM), allowing Warps 1-3 to widen V in parallel with Warp 0's QK/softmax while
        # overlapping next (K+rel, V) cp.async with PV.
        self.pipe_kv = self.tile_m == self.tile_n
        self.dec_k_unaliased = (not self.pipe_kv and self.int_layout is not None and self.int_layout.k_fmt == "i4")
        self.dec_v_unaliased = (not self.pipe_kv and self.int_layout is not None)
        self.dec_v_raw_i8_in_sq = (
            self.dec_v_unaliased and not self.dec_k_unaliased and self.int_layout.v_fmt == "i8"
        )
        self.dec_k_row_strided = (
            not self.pipe_kv
            and self.int_layout is not None
            and not self.dec_k_unaliased
            and self.head == 128
            and self.tile_n == 64
            and self.threads == 128
        )
        self.use_m_row0_only = (
            not self.pipe_kv
            and self.int_layout is not None
            and self.tokens * self.group <= 8
            and self.tile_m == 16
        )
        # Global (paged) decode only: a local window is a few tiles, where the single-row
        # kernel's overlapped steps win at Q=1.
        self.use_verify_i8 = (
            self.paged
            and (not self.pipe_kv)
            and (self.int_layout is not None)
            and (self.int_layout.k_fmt == "i8")
            and (self.int_layout.v_fmt == "i8")
            and (self.tokens == 1)
            and (self.head == 128)
            and (self.v_head == 128)
        )

    def key(self) -> tuple:
        return (*super().key(), "inkling2_cache_v17", self.extent, self.kv_format, self.per_row_splits, self.split_chunk)

    def _int_plane_unaliased(self, is_k: cutlass.Constexpr) -> bool:
        if self.pipe_kv or self.int_layout is None:
            return False
        return self.dec_k_unaliased if is_k else self.dec_v_unaliased

    @cute.jit
    def __call__(self, q: cute.Pointer, cache: cute.Pointer, kv_step: cute.Pointer, positions: cute.Pointer,
                 page_table: cute.Pointer, table_indices: cute.Pointer, tile_rows: cute.Pointer, ring_slots: cute.Pointer, seq_first: cute.Pointer,
                 rel: cute.Pointer, sinks: cute.Pointer, out: cute.Pointer, partial_out: cute.Pointer,
                 partial_lse: cute.Pointer, rows: Int32, table_stride: Int32, tiles: Int32, splits: Int32, stream: cuda.CUstream):
        if const_expr(self.use_verify_i8):
            if (tiles > Int32(0)) & (rows > Int32(0)):
                self.verify_i8_kernel(
                    q, cache, kv_step, positions, page_table, table_indices, tile_rows, ring_slots,
                    seq_first, rel, sinks, out, partial_out, partial_lse, rows, table_stride, tiles, splits,
                ).launch(grid=(tiles, self.kv_heads, splits), block=(128, 1, 1), stream=stream)
        else:
            q_layout, k_layout, v_layout, p_layout = self._layouts()
            if const_expr(self.pipe_kv):
                q_layout = k_layout
            self.kernel(q, cache, kv_step, positions, page_table, table_indices, tile_rows, ring_slots, seq_first, rel, sinks, out, partial_out,
                        partial_lse, rows, table_stride, tiles, splits, q_layout, k_layout, v_layout, p_layout,
                        self._tiled_mma_qk(), self._tiled_mma_pv()).launch(
                grid=(tiles, self.kv_heads, splits),
                block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def _row_splits_count(self, p_val: Int64, max_splits: Int32) -> Int32:
        """Per-row split count bounded to ``[1, max_splits]``."""
        if cutlass.const_expr(not self.per_row_splits):
            return max_splits
        n64 = (p_val + Int64(self.split_chunk)) // Int64(self.split_chunk)
        n64 = cutlass.select_(n64 < Int64(1), Int64(1), n64)
        n64 = cutlass.select_(n64 > Int64(max_splits), Int64(max_splits), n64)
        return Int32(n64)

    @cute.jit
    def _pair_mergeable_inkling(
        self,
        blk: Int32,
        rows: Int32,
        splits: Int32,
        pos_t: cute.Tensor,
        tile_t: cute.Tensor,
        first_t: cute.Tensor,
        ti_t: cute.Tensor,
        ring_t: cute.Tensor,
        max_chunk_tokens: cutlass.Constexpr,
    ) -> Int32:
        """Sequence-local verify coalescing predicate: zero batch-composition dependence."""
        can = Int32(0)
        if blk > Int32(0):
            r = Int64(tile_t[Int64(blk)])
            rp = Int64(tile_t[Int64(blk - Int32(1))])
            if (r > Int64(0)) & (r < Int64(rows)) & (r == rp + Int64(1)):
                if Int32(first_t[r]) == Int32(first_t[rp]):
                    p_cur = Int64(pos_t[r])
                    p_prev = Int64(pos_t[rp])
                    aligned_ok = (
                        ((p_cur & Int64(7)) != Int64(0))
                        if cutlass.const_expr(max_chunk_tokens == 8)
                        else ((p_cur % Int64(max_chunk_tokens)) != Int64(0))
                    )
                    if (p_cur >= Int64(0)) & (p_cur == p_prev + Int64(1)) & aligned_ok:
                        if cutlass.const_expr(self.paged):
                            if Int32(ti_t[r]) == Int32(ti_t[rp]):
                                if self._row_splits_count(p_cur, splits) == self._row_splits_count(p_prev, splits):
                                    can = Int32(1)
                        else:
                            rb_cur = Int64(ring_t[r]) - (p_cur % Int64(self.ring_rows))
                            rb_prev = Int64(ring_t[rp]) - (p_prev % Int64(self.ring_rows))
                            if rb_cur == rb_prev:
                                can = Int32(1)
        return can

    @cute.jit
    def _stage_i8_d128_group1_cpasync(
        self,
        tile: Int32,
        lo_0: Int64,
        lo_tile: Int64,
        hi_max: Int64,
        p_self: Int64,
        row0: Int64,
        chunk_tokens: Int32,
        kv_head: Int32,
        cache: cute.Pointer,
        kv_step: cute.Pointer,
        rel: cute.Pointer,
        pt_t: cute.Tensor,
        table_base: Int64,
        seq_start: Int64,
        step_first: Int64,
        ring_base: Int64,
        s_k_base: Int32,
        s_rel_base: Int32,
        s_k_meta_base: Int32,
        s_v_meta_base: Int32,
        thread: Int32,
        rel_m_cap: cutlass.Constexpr,
    ):
        """Stage Group 1 via ``cp.async``: K_i8 into token-disjoint slots in ``sK``, meta, and ``s_rel``."""
        L = self.int_layout
        fallback = Int64(cache.toint())
        k0 = lo_tile + Int64(tile) * Int64(64)
        tok = thread >> Int32(1)
        half = thread & Int32(1)
        kp = k0 + Int64(tok)
        rec = Int64(-1)
        if cutlass.const_expr(self.paged):
            page = Int64(pt_t[table_base + Int64(tile)])
            if (page >= Int64(0)) & (kp <= hi_max):
                rec = Int64(cache.toint()) + (page * Int64(self.page_rows) + Int64(tok)) * Int64(self.record_bytes)
        else:
            if (kp >= lo_0) & (kp <= hi_max):
                if kp >= seq_start:
                    rec = Int64(kv_step.toint()) + (step_first + kp - seq_start) * Int64(self.record_bytes)
                else:
                    k0_mod = k0 % Int64(self.ring_rows)
                    r_mod = k0_mod + Int64(tok)
                    kp_mod = cutlass.select_(r_mod >= Int64(self.ring_rows), r_mod - Int64(self.ring_rows), r_mod)
                    rec = Int64(cache.toint()) + (ring_base + kp_mod) * Int64(self.record_bytes)

        valid_k = rec >= Int64(0)
        k_pay_base = Int64(L.k_payload_offset) + Int64(kv_head * L.k_head_payload_bytes)
        row_dst = s_k_base + tok * Int32(256)
        row_swiz = tok & Int32(7)
        half_stripe = half * Int32(4)
        src_bytes = cutlass.select_(valid_k, Int32(16), Int32(0))
        for s in cutlass.range_constexpr(4):
            stripe = half_stripe + Int32(s)
            raw_slot = stripe ^ row_swiz
            _cp_async_load_128b_zfill(
                row_dst + raw_slot * Int32(16),
                cutlass.select_(valid_k, rec + k_pay_base + Int64(stripe * 16), fallback),
                src_bytes,
            )

        if half == Int32(0):
            stage_int_head_meta_async(
                rec,
                fallback,
                kv_head,
                s_k_meta_base + tok * Int32(self.int_meta_bytes),
                L,
                True,
                meta_bytes=self.int_meta_bytes,
            )
        else:
            stage_int_head_meta_async(
                rec,
                fallback,
                kv_head,
                s_v_meta_base + tok * Int32(self.int_meta_bytes),
                L,
                False,
                meta_bytes=self.int_meta_bytes,
            )

        need_rel = Int32(1)
        if cutlass.const_expr(self.window == 0):
            need_rel = Int32((k0 + Int64(63)) > (p_self - Int64(self.extent)))
        if need_rel != Int32(0):
            rel_fallback = Int64(rel.toint())
            total_rel_vecs = chunk_tokens * Int32(self.group) * Int32(9)
            rel_iters = (total_rel_vecs + Int32(127)) // Int32(128)
            for it_r in cutlass.range(rel_iters, unroll=1):
                lr = thread + it_r * Int32(128)
                if lr < total_rel_vecs:
                    m = lr // Int32(9)
                    vec = lr % Int32(9)
                    t_l = m // Int32(self.group)
                    h = kv_head * Int32(self.group) + (m % Int32(self.group))
                    p_m = p_self + Int64(t_l)
                    base_d = (Int32(p_m - k0) - Int32(63)) & ~Int32(7)
                    dist = base_d + vec * Int32(8)
                    ok_r = (p_self >= Int64(0)) & (dist >= Int32(0)) & (dist < Int32(self.extent))
                    src_r = rel_fallback + (
                        (((row0 + Int64(t_l)) * Int64(self.heads) + Int64(h)) * Int64(self.extent)) + Int64(dist)
                    ) * Int64(2)
                    _cp_async_load_128b_zfill(
                        s_rel_base + (m * Int32(72) + vec * Int32(8)) * Int32(2),
                        cutlass.select_(ok_r, src_r, rel_fallback),
                        cutlass.select_(ok_r, Int32(16), Int32(0)),
                    )
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _stage_i8_d128_group2_v_cpasync(
        self,
        tile: Int32,
        lo_0: Int64,
        lo_tile: Int64,
        hi_max: Int64,
        kv_head: Int32,
        cache: cute.Pointer,
        kv_step: cute.Pointer,
        pt_t: cute.Tensor,
        table_base: Int64,
        seq_start: Int64,
        step_first: Int64,
        ring_base: Int64,
        s_v_raw_base: Int32,
        w_tid: Int32,
        active_threads: cutlass.Constexpr,
    ):
        """Stage Group 2 via ``cp.async``: raw V_i8 into unaliased ``s_v_raw``."""
        L = self.int_layout
        fallback = Int64(cache.toint())
        k0 = lo_tile + Int64(tile) * Int64(64)
        v_pay_base = Int64(L.v_payload_offset) + Int64(kv_head * L.v_head_payload_bytes)
        page_rec_base = Int64(-1)
        k0_mod = Int64(0)
        if cutlass.const_expr(self.paged):
            page = Int64(pt_t[table_base + Int64(tile)])
            if page >= Int64(0):
                page_rec_base = Int64(cache.toint()) + page * Int64(self.page_rows) * Int64(self.record_bytes)
        else:
            k0_mod = k0 % Int64(self.ring_rows)

        for it in cutlass.range_constexpr(_ceil(512, active_threads)):
            linear = w_tid + Int32(it * active_threads)
            if cutlass.const_expr(512 % active_threads == 0) or linear < Int32(512):
                tok = linear >> Int32(3)
                stripe = linear & Int32(7)
                kp = k0 + Int64(tok)
                rec = Int64(-1)
                if cutlass.const_expr(self.paged):
                    if (page_rec_base >= Int64(0)) & (kp <= hi_max):
                        rec = page_rec_base + Int64(tok) * Int64(self.record_bytes)
                else:
                    if (kp >= lo_0) & (kp <= hi_max):
                        if kp >= seq_start:
                            rec = Int64(kv_step.toint()) + (step_first + kp - seq_start) * Int64(self.record_bytes)
                        else:
                            r_mod = k0_mod + Int64(tok)
                            kp_mod = cutlass.select_(
                                r_mod >= Int64(self.ring_rows), r_mod - Int64(self.ring_rows), r_mod
                            )
                            rec = Int64(cache.toint()) + (ring_base + kp_mod) * Int64(self.record_bytes)
                valid_v = rec >= Int64(0)
                _cp_async_load_128b_zfill(
                    s_v_raw_base + linear * Int32(16),
                    cutlass.select_(valid_v, rec + v_pay_base + Int64(stripe * 16), fallback),
                    cutlass.select_(valid_v, Int32(16), Int32(0)),
                )
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _widen_i8_d128_k_inplace(
        self,
        kv_head: Int32,
        s_k_base: Int32,
        s_k_meta_base: Int32,
        thread: Int32,
    ):
        """Widen token-disjoint raw ``K_i8`` in ``sK`` back into Swizzle<3,3,3> BF16 ``sK`` via ``sync_warp``."""
        L = self.int_layout
        tok = thread >> Int32(1)
        half = thread & Int32(1)
        row_base = s_k_base + tok * Int32(256)
        row_swiz = tok & Int32(7)
        half_stripe = half * Int32(4)

        k0, k1, k2, k3 = ld_shared_v4_u32(row_base + ((half_stripe + Int32(0)) ^ row_swiz) * Int32(16))
        k4, k5, k6, k7 = ld_shared_v4_u32(row_base + ((half_stripe + Int32(1)) ^ row_swiz) * Int32(16))
        k8, k9, k10, k11 = ld_shared_v4_u32(row_base + ((half_stripe + Int32(2)) ^ row_swiz) * Int32(16))
        k12, k13, k14, k15 = ld_shared_v4_u32(row_base + ((half_stripe + Int32(3)) ^ row_swiz) * Int32(16))

        meta_k = s_k_meta_base + tok * Int32(self.int_meta_bytes)
        if cutlass.const_expr(self.int_meta_bytes == 8):
            sw, zw = ld_shared_v2_u32(meta_k)
            ks, kb = decode_packed_int_group_scale_f16_bias(sw, zw, kv_head, half, L, True)
        else:
            ks, kb = load_staged_int_group_scale_f16_bias(
                meta_k, kv_head, half, L, True, meta_bytes=self.int_meta_bytes
            )

        cute.arch.sync_warp()

        hi_bit = half * Int32(8)
        for s in cutlass.range_constexpr(4):
            a = k0 if cutlass.const_expr(s == 0) else (k4 if cutlass.const_expr(s == 1) else (k8 if cutlass.const_expr(s == 2) else k12))
            b = k1 if cutlass.const_expr(s == 0) else (k5 if cutlass.const_expr(s == 1) else (k9 if cutlass.const_expr(s == 2) else k13))
            c = k2 if cutlass.const_expr(s == 0) else (k6 if cutlass.const_expr(s == 1) else (k10 if cutlass.const_expr(s == 2) else k14))
            d = k3 if cutlass.const_expr(s == 0) else (k7 if cutlass.const_expr(s == 1) else (k11 if cutlass.const_expr(s == 2) else k15))
            w0, w1, w2, w3 = u8x8_asym_f16_1024_fma_to_bf16x2x4(a, b, ks, kb)
            w4, w5, w6, w7 = u8x8_asym_f16_1024_fma_to_bf16x2x4(c, d, ks, kb)
            c0 = hi_bit | (Int32(s * 2) ^ row_swiz)
            c1 = hi_bit | (Int32(s * 2 + 1) ^ row_swiz)
            st_shared_v4_u32(row_base + c0 * Int32(16), w0, w1, w2, w3)
            st_shared_v4_u32(row_base + c1 * Int32(16), w4, w5, w6, w7)

    @cute.jit
    def _widen_i8_d128_v(
        self,
        kv_head: Int32,
        s_v_raw_base: Int32,
        s_v_base: Int32,
        s_v_meta_base: Int32,
        w_tid: Int32,
        active_threads: cutlass.Constexpr,
    ):
        """Widen raw ``V_i8`` from ``s_v_raw`` into Swizzle<3,3,3> BF16 ``sV``."""
        L = self.int_layout
        for it in cutlass.range(Int32(_ceil(512, active_threads)), unroll=1):
            linear = w_tid + it * Int32(active_threads)
            if cutlass.const_expr(512 % active_threads == 0) or linear < Int32(512):
                tok = linear >> Int32(3)
                stripe = linear & Int32(7)
                grp = stripe >> Int32(2)
                a, b, c, d = ld_shared_v4_u32(s_v_raw_base + linear * Int32(16))
                meta_v = s_v_meta_base + tok * Int32(self.int_meta_bytes)
                if cutlass.const_expr(self.int_meta_bytes == 8):
                    sw, zw = ld_shared_v2_u32(meta_v)
                    vs, vb = decode_packed_int_group_scale_f16_bias(sw, zw, kv_head, grp, L, False)
                else:
                    vs, vb = load_staged_int_group_scale_f16_bias(
                        meta_v, kv_head, grp, L, False, meta_bytes=self.int_meta_bytes
                    )
                w0, w1, w2, w3 = u8x8_asym_f16_1024_fma_to_bf16x2x4(a, b, vs, vb)
                w4, w5, w6, w7 = u8x8_asym_f16_1024_fma_to_bf16x2x4(c, d, vs, vb)
                row_swiz = tok & Int32(7)
                hi_bit = grp * Int32(8)
                sub_s = stripe & Int32(3)
                c0 = hi_bit | ((sub_s * Int32(2)) ^ row_swiz)
                c1 = hi_bit | ((sub_s * Int32(2) + Int32(1)) ^ row_swiz)
                dst_row = s_v_base + tok * Int32(256)
                st_shared_v4_u32(dst_row + c0 * Int32(16), w0, w1, w2, w3)
                st_shared_v4_u32(dst_row + c1 * Int32(16), w4, w5, w6, w7)

    @cute.kernel
    def verify_i8_kernel(
        self,
        q: cute.Pointer,
        cache: cute.Pointer,
        kv_step: cute.Pointer,
        positions: cute.Pointer,
        page_table: cute.Pointer,
        table_indices: cute.Pointer,
        tile_rows: cute.Pointer,
        ring_slots: cute.Pointer,
        seq_first: cute.Pointer,
        rel: cute.Pointer,
        sinks: cute.Pointer,
        out: cute.Pointer,
        partial_out: cute.Pointer,
        partial_lse: cute.Pointer,
        rows: Int32,
        table_stride: Int32,
        tiles: Int32,
        splits: Int32,
    ):
        block, kv_head_idx, split_idx = cute.arch.block_idx()
        thread = Int32(cute.arch.thread_idx()[0])
        kv_head = Int32(kv_head_idx)
        split = Int32(split_idx)

        max_chunk_tokens: cutlass.Constexpr = 8 if self.group <= 6 else (48 // self.group)
        rel_m_cap: cutlass.Constexpr = max_chunk_tokens * self.group

        pos_t = cute.make_tensor(positions, cute.make_layout((Int64(rows),)))
        tile_t = cute.make_tensor(tile_rows, cute.make_layout((Int64(tiles),)))
        first_t = cute.make_tensor(seq_first, cute.make_layout((Int64(rows),)))
        ti_t = cute.make_tensor(table_indices, cute.make_layout((Int64(rows),)))
        ring_t = cute.make_tensor(ring_slots, cute.make_layout((Int64(rows),)))
        pt_t = cute.make_tensor(page_table, cute.make_layout((Int64(1) << Int64(50),)))

        non_leader = self._pair_mergeable_inkling(
            Int32(block), rows, splits, pos_t, tile_t, first_t, ti_t, ring_t, max_chunk_tokens
        )
        if non_leader == Int32(0):
            row0 = Int64(tile_t[Int64(block)])
            p_self = Int64(pos_t[row0])
            row_splits = self._row_splits_count(cutlass.select_(p_self >= Int64(0), p_self, Int64(0)), splits)
            if split < row_splits:
                rem_chunk = (
                    (Int64(8) - (p_self & Int64(7)))
                    if cutlass.const_expr(max_chunk_tokens == 8)
                    else (Int64(max_chunk_tokens) - (p_self % Int64(max_chunk_tokens)))
                )
                rem_tiles = Int64(tiles) - Int64(block)
                max_cand = Int32(cutlass.select_(rem_chunk < rem_tiles, rem_chunk, rem_tiles))
                if p_self < Int64(0):
                    max_cand = Int32(1)
                chunk_tokens = Int32(1)
                keep_going = Int32(1)
                for off in cutlass.range(Int32(1), max_cand, unroll=1):
                    if keep_going != Int32(0):
                        if (
                            self._pair_mergeable_inkling(
                                Int32(block) + off,
                                rows,
                                splits,
                                pos_t,
                                tile_t,
                                first_t,
                                ti_t,
                                ring_t,
                                max_chunk_tokens,
                            )
                            != Int32(0)
                        ):
                            chunk_tokens = off + Int32(1)
                        else:
                            keep_going = Int32(0)

                allocator = cutlass.utils.SmemAllocator()
                s_k = allocator.allocate_tensor(
                    element_type=BFloat16, layout=cute.make_layout((64 * 128,)), byte_alignment=1024
                )
                s_v = allocator.allocate_tensor(
                    element_type=BFloat16, layout=cute.make_layout((64 * 128,)), byte_alignment=1024
                )
                s_v_raw = allocator.allocate_tensor(
                    element_type=cutlass.Uint8, layout=cute.make_layout((64 * 128,)), byte_alignment=128
                )
                s_rel = allocator.allocate_tensor(
                    element_type=BFloat16, layout=cute.make_layout((rel_m_cap * 72,)), byte_alignment=16
                )
                s_k_meta = allocator.allocate_tensor(
                    element_type=cutlass.Uint8,
                    layout=cute.make_layout((64 * self.int_meta_bytes,)),
                    byte_alignment=16,
                )
                s_v_meta = allocator.allocate_tensor(
                    element_type=cutlass.Uint8,
                    layout=cute.make_layout((64 * self.int_meta_bytes,)),
                    byte_alignment=16,
                )
                s_k_base = shared_ptr_to_u32(s_k.iterator)
                s_v_base = shared_ptr_to_u32(s_v.iterator)
                s_v_raw_base = shared_ptr_to_u32(s_v_raw.iterator)
                s_rel_base = shared_ptr_to_u32(s_rel.iterator)
                s_k_meta_base = shared_ptr_to_u32(s_k_meta.iterator)
                s_v_meta_base = shared_ptr_to_u32(s_v_meta.iterator)

                hi_max = cutlass.select_(p_self >= Int64(0), p_self + Int64(chunk_tokens - Int32(1)), Int64(-1))
                lo_0 = Int64(0)
                lo_tile = Int64(0)
                table_base = Int64(0)
                seq_start = Int64(0)
                step_first = Int64(0)
                ring_base = Int64(0)
                if cutlass.const_expr(self.paged):
                    table_base = Int64(ti_t[row0]) * Int64(table_stride)
                else:
                    if p_self >= Int64(0):
                        lo_0 = p_self - Int64(self.window - 1)
                        if lo_0 < Int64(0):
                            lo_0 = Int64(0)
                        lo_tile = (lo_0 // Int64(64)) * Int64(64)
                    step_first = Int64(first_t[row0])
                    seq_start = Int64(pos_t[step_first])
                    ring_base = Int64(ring_t[row0]) - (p_self % Int64(self.ring_rows))

                tile_count = Int32(0)
                if p_self >= Int64(0):
                    tile_count = Int32((hi_max - lo_tile + Int64(64)) // Int64(64))
                my_tiles = (tile_count - split + row_splits - Int32(1)) // row_splits

                warp_id = thread >> Int32(5)
                lane = thread & Int32(31)
                group_id = lane >> Int32(2)
                tid_in_group = lane & Int32(3)
                b_row = lane & Int32(7)
                b_chunk = lane >> Int32(3)
                v_row = lane & Int32(15)
                v_row_lo = lane & Int32(7)
                v_chunk = lane >> Int32(4)

                m0 = warp_id * Int32(16) + group_id
                m1 = m0 + Int32(8)
                t_local0 = m0 // Int32(self.group)
                t_local1 = m1 // Int32(self.group)
                head0 = kv_head * Int32(self.group) + (m0 % Int32(self.group))
                head1 = kv_head * Int32(self.group) + (m1 % Int32(self.group))
                valid0 = Int32(t_local0 < chunk_tokens)
                valid1 = Int32(t_local1 < chunk_tokens)
                warp_active = Int32((warp_id * Int32(16)) // Int32(self.group) < chunk_tokens)
                is_one_warp = (chunk_tokens * Int32(self.group)) <= Int32(16)

                r_q0 = cute.make_rmem_tensor(cute.make_layout((8,)), Uint32)
                r_q1 = cute.make_rmem_tensor(cute.make_layout((8,)), Uint32)
                r_q2 = cute.make_rmem_tensor(cute.make_layout((8,)), Uint32)
                r_q3 = cute.make_rmem_tensor(cute.make_layout((8,)), Uint32)
                if warp_active != Int32(0):
                    load_q_regs_slice(
                        Int64(q.toint()),
                        row0,
                        t_local0,
                        t_local1,
                        head0,
                        head1,
                        valid0,
                        valid1,
                        tid_in_group,
                        r_q0,
                        r_q1,
                        r_q2,
                        r_q3,
                        self.heads,
                        128,
                        128,
                        0,
                    )

                acc_o = cute.make_rmem_tensor(cute.make_layout((64,)), Float32)
                acc_o.fill(0.0)
                m0_max = Float32(-Float32.inf)
                m1_max = Float32(-Float32.inf)
                l0_sum = Float32(0.0)
                l1_sum = Float32(0.0)

                bias_scale = Float32(self.bias_scale)
                scale_log2 = Float32(self.softmax_scale * LOG2_E)

                if my_tiles > Int32(0):
                    self._stage_i8_d128_group1_cpasync(
                        split,
                        lo_0,
                        lo_tile,
                        hi_max,
                        p_self,
                        row0,
                        chunk_tokens,
                        kv_head,
                        cache,
                        kv_step,
                        rel,
                        pt_t,
                        table_base,
                        seq_start,
                        step_first,
                        ring_base,
                        s_k_base,
                        s_rel_base,
                        s_k_meta_base,
                        s_v_meta_base,
                        thread,
                        rel_m_cap,
                    )
                    if thread >= Int32(32):
                        self._stage_i8_d128_group2_v_cpasync(
                            split,
                            lo_0,
                            lo_tile,
                            hi_max,
                            kv_head,
                            cache,
                            kv_step,
                            pt_t,
                            table_base,
                            seq_start,
                            step_first,
                            ring_base,
                            s_v_raw_base,
                            thread - Int32(32),
                            96,
                        )
                    if thread < Int32(32):
                        cute.arch.cp_async_wait_group(0)
                    else:
                        cute.arch.cp_async_wait_group(1)
                    cute.arch.sync_threads()

                    for local_idx in cutlass.range(my_tiles, unroll=1):
                        self._widen_i8_d128_k_inplace(kv_head, s_k_base, s_k_meta_base, thread)
                        cute.arch.sync_threads()

                        cur_tile = split + local_idx * row_splits
                        next_tile = cur_tile + row_splits
                        has_next = (local_idx + Int32(1)) < my_tiles
                        k0 = lo_tile + Int64(cur_tile) * Int64(64)
                        p_u32 = cute.make_rmem_tensor(cute.make_layout((16,)), Uint32)

                        if warp_active != Int32(0):
                            acc_s = cute.make_rmem_tensor(cute.make_layout((32,)), Float32)
                            qk_bf16_swiz_warp(r_q0, r_q1, r_q2, r_q3, acc_s, s_k_base, b_row, b_chunk, 128)
                            pos0 = cutlass.select_(
                                (valid0 != Int32(0)) & (p_self >= Int64(0)), p_self + Int64(t_local0), Int64(-1)
                            )
                            pos1 = cutlass.select_(
                                (valid1 != Int32(0)) & (p_self >= Int64(0)), p_self + Int64(t_local1), Int64(-1)
                            )
                            need_rel = Int32(1)
                            if cutlass.const_expr(self.window == 0):
                                need_rel = Int32((k0 + Int64(63)) > (p_self - Int64(self.extent)))

                            if need_rel != Int32(0):
                                rem0 = (Int32(pos0 - k0) - Int32(63)) & Int32(7)
                                row_addr0 = s_rel_base + (
                                    m0 * Int32(72) + rem0 + Int32(6) - tid_in_group * Int32(2)
                                ) * Int32(2)
                                rem1 = (Int32(pos1 - k0) - Int32(63)) & Int32(7)
                                row_addr1 = s_rel_base + (
                                    m1 * Int32(72) + rem1 + Int32(6) - tid_in_group * Int32(2)
                                ) * Int32(2)
                                if valid0 != Int32(0):
                                    for nt in cutlass.range_constexpr(8):
                                        acc_s[nt * 4 + 0] = (
                                            acc_s[nt * 4 + 0]
                                            + _ld_shared_bf16_f32_off(row_addr0, (7 - nt) * 16 + 2) * bias_scale
                                        )
                                        acc_s[nt * 4 + 1] = (
                                            acc_s[nt * 4 + 1]
                                            + _ld_shared_bf16_f32_off(row_addr0, (7 - nt) * 16) * bias_scale
                                        )
                                if valid1 != Int32(0):
                                    for nt in cutlass.range_constexpr(8):
                                        acc_s[nt * 4 + 2] = (
                                            acc_s[nt * 4 + 2]
                                            + _ld_shared_bf16_f32_off(row_addr1, (7 - nt) * 16 + 2) * bias_scale
                                        )
                                        acc_s[nt * 4 + 3] = (
                                            acc_s[nt * 4 + 3]
                                            + _ld_shared_bf16_f32_off(row_addr1, (7 - nt) * 16) * bias_scale
                                        )

                            lo0 = Int64(0)
                            lo1 = Int64(0)
                            if cutlass.const_expr(self.window > 0):
                                lo0 = cutlass.select_(
                                    pos0 - Int64(self.window - 1) > Int64(0),
                                    pos0 - Int64(self.window - 1),
                                    Int64(0),
                                )
                                lo1 = cutlass.select_(
                                    pos1 - Int64(self.window - 1) > Int64(0),
                                    pos1 - Int64(self.window - 1),
                                    Int64(0),
                                )

                            for nt in cutlass.range_constexpr(8):
                                kc0 = k0 + Int64(nt * 8) + Int64(tid_in_group * Int32(2))
                                kc1 = kc0 + Int64(1)
                                m_row0_bad0 = (valid0 == Int32(0)) | (kc0 > pos0) | (kc0 < lo0)
                                m_row0_bad1 = (valid0 == Int32(0)) | (kc1 > pos0) | (kc1 < lo0)
                                m_row1_bad0 = (valid1 == Int32(0)) | (kc0 > pos1) | (kc0 < lo1)
                                m_row1_bad1 = (valid1 == Int32(0)) | (kc1 > pos1) | (kc1 < lo1)
                                if m_row0_bad0:
                                    acc_s[nt * 4 + 0] = -Float32.inf
                                if m_row0_bad1:
                                    acc_s[nt * 4 + 1] = -Float32.inf
                                if m_row1_bad0:
                                    acc_s[nt * 4 + 2] = -Float32.inf
                                if m_row1_bad1:
                                    acc_s[nt * 4 + 3] = -Float32.inf

                            m0_max, m1_max, l0_sum, l1_sum = online_softmax_pack_warp(
                                acc_s, acc_o, p_u32, m0_max, m1_max, l0_sum, l1_sum, scale_log2, 16
                            )
                        elif is_one_warp:
                            cute.arch.cp_async_wait_group(0)
                            self._widen_i8_d128_v(
                                kv_head, s_v_raw_base, s_v_base, s_v_meta_base, thread - Int32(32), 96
                            )

                        if not is_one_warp:
                            if thread >= Int32(32):
                                cute.arch.cp_async_wait_group(0)
                            cute.arch.sync_threads()
                            self._widen_i8_d128_v(
                                kv_head, s_v_raw_base, s_v_base, s_v_meta_base, thread, 128
                            )
                        cute.arch.sync_threads()

                        if has_next:
                            self._stage_i8_d128_group1_cpasync(
                                next_tile,
                                lo_0,
                                lo_tile,
                                hi_max,
                                p_self,
                                row0,
                                chunk_tokens,
                                kv_head,
                                cache,
                                kv_step,
                                rel,
                                pt_t,
                                table_base,
                                seq_start,
                                step_first,
                                ring_base,
                                s_k_base,
                                s_rel_base,
                                s_k_meta_base,
                                s_v_meta_base,
                                thread,
                                rel_m_cap,
                            )
                            if thread >= Int32(32):
                                self._stage_i8_d128_group2_v_cpasync(
                                    next_tile,
                                    lo_0,
                                    lo_tile,
                                    hi_max,
                                    kv_head,
                                    cache,
                                    kv_step,
                                    pt_t,
                                    table_base,
                                    seq_start,
                                    step_first,
                                    ring_base,
                                    s_v_raw_base,
                                    thread - Int32(32),
                                    96,
                                )

                        if warp_active != Int32(0):
                            pv_bf16_rs_swiz_warp(p_u32, acc_o, s_v_base, v_row, v_row_lo, v_chunk, 128)
                            if m0_max == -Float32.inf:
                                for nt in cutlass.range_constexpr(16):
                                    acc_o[nt * 4 + 0] = Float32(0.0)
                                    acc_o[nt * 4 + 1] = Float32(0.0)
                            if m1_max == -Float32.inf:
                                for nt in cutlass.range_constexpr(16):
                                    acc_o[nt * 4 + 2] = Float32(0.0)
                                    acc_o[nt * 4 + 3] = Float32(0.0)

                        if has_next:
                            if thread < Int32(32):
                                cute.arch.cp_async_wait_group(0)
                            else:
                                cute.arch.cp_async_wait_group(1)
                            cute.arch.sync_threads()

                if warp_active != Int32(0):
                    is_direct = Int32(1) if const_expr(self.direct) else (
                        cutlass.select_(row_splits == Int32(1), Int32(1), Int32(0))
                        if const_expr(self.per_row_splits)
                        else Int32(0)
                    )
                    sink0_log2 = Float32(0.0)
                    sink1_log2 = Float32(0.0)
                    if (is_direct != Int32(0)) & (my_tiles > Int32(0)):
                        sink_ptr = Int64(sinks.toint())
                        if valid0 != Int32(0):
                            sink0_log2 = ld_global_nc_f32(
                                sink_ptr + ((row0 + Int64(t_local0)) * Int64(self.heads) + Int64(head0)) * Int64(4)
                            ) * Float32(LOG2_E)
                        if valid1 != Int32(0):
                            sink1_log2 = ld_global_nc_f32(
                                sink_ptr + ((row0 + Int64(t_local1)) * Int64(self.heads) + Int64(head1)) * Int64(4)
                            ) * Float32(LOG2_E)

                    inv0 = Float32(0.0)
                    inv1 = Float32(0.0)
                    lse0 = -Float32.inf
                    lse1 = -Float32.inf
                    if my_tiles > Int32(0):
                        if is_direct != Int32(0):
                            inv0, inv1, lse0, lse1 = finalize_scale_warp(
                                m0_max, m1_max, l0_sum, l1_sum, valid0, valid1, sink0_log2, sink1_log2, True
                            )
                        else:
                            inv0, inv1, lse0, lse1 = finalize_scale_warp(
                                m0_max, m1_max, l0_sum, l1_sum, valid0, valid1, Float32(0.0), Float32(0.0), False
                            )

                    col_off = Int64(tid_in_group * Int32(2))
                    if is_direct != Int32(0):
                        out_ptr = Int64(out.toint())
                        if valid0 != Int32(0):
                            ob0 = out_ptr + (((row0 + Int64(t_local0)) * Int64(self.heads) + Int64(head0)) * Int64(128) + col_off) * Int64(2)
                            for nt in cutlass.range_constexpr(16):
                                st_global_u32(
                                    ob0 + Int64(nt * 16),
                                    pack_f32x2_to_bfloat2(acc_o[nt * 4 + 0] * inv0, acc_o[nt * 4 + 1] * inv0),
                                )
                        if valid1 != Int32(0):
                            ob1 = out_ptr + (((row0 + Int64(t_local1)) * Int64(self.heads) + Int64(head1)) * Int64(128) + col_off) * Int64(2)
                            for nt in cutlass.range_constexpr(16):
                                st_global_u32(
                                    ob1 + Int64(nt * 16),
                                    pack_f32x2_to_bfloat2(acc_o[nt * 4 + 2] * inv1, acc_o[nt * 4 + 3] * inv1),
                                )
                    else:
                        po_ptr = Int64(partial_out.toint())
                        if valid0 != Int32(0):
                            row_s0 = (row0 + Int64(t_local0)) * Int64(splits) + Int64(split)
                            if tid_in_group == Int32(0):
                                cute.make_tensor(
                                    partial_lse, cute.make_layout((Int64(1) << Int64(40),))
                                )[row_s0 * Int64(self.heads) + Int64(head0)] = lse0
                            pb0 = po_ptr + ((row_s0 * Int64(self.heads) + Int64(head0)) * Int64(128) + col_off) * Int64(4)
                            for nt in cutlass.range_constexpr(16):
                                st_global_v2_f32(
                                    pb0 + Int64(nt * 32), acc_o[nt * 4 + 0] * inv0, acc_o[nt * 4 + 1] * inv0
                                )
                        if valid1 != Int32(0):
                            row_s1 = (row0 + Int64(t_local1)) * Int64(splits) + Int64(split)
                            if tid_in_group == Int32(0):
                                cute.make_tensor(
                                    partial_lse, cute.make_layout((Int64(1) << Int64(40),))
                                )[row_s1 * Int64(self.heads) + Int64(head1)] = lse1
                            pb1 = po_ptr + ((row_s1 * Int64(self.heads) + Int64(head1)) * Int64(128) + col_off) * Int64(4)
                            for nt in cutlass.range_constexpr(16):
                                st_global_v2_f32(
                                    pb1 + Int64(nt * 32), acc_o[nt * 4 + 2] * inv1, acc_o[nt * 4 + 3] * inv1
                                )

    @cute.jit
    def _stage_k_rel(self, tile: Int32, buf: Int32, lo: Int64, p_min: Int64, row0: Int64, kv_head: Int32,
                     cache: cute.Pointer, rel: cute.Pointer, live: Int32, token_pos: cute.Tensor,
                     key_addr: cute.Tensor, s_k: cute.Tensor, s_rel: cute.Tensor, s_k_sc: cute.Tensor,
                     thread: Int32, s_extra_meta: cute.Tensor = None):
        """Issue one ``cp.async`` commit group for ``K`` (raw FP8 + scales or BF16) and ``rel``."""
        k_vectors = self.head // 8
        cache_fallback = Int64(cache.toint())
        if const_expr(self.kv_format == "fp8"):
            self._stage_fp8_plane_async(key_addr, buf, kv_head, cache_fallback, s_k, s_k_sc, thread, False)
        elif const_expr(self.int_layout is not None):
            self._stage_int_plane_async(
                key_addr, buf, kv_head, cache, s_k, s_k_sc, thread, True, s_extra_meta=s_extra_meta,
            )
        else:
            for it_k in cutlass.range_constexpr(self.tile_n * k_vectors // self.threads):
                linear_k = thread + Int32(it_k * self.threads)
                token = linear_k // Int32(k_vectors)
                dim = (linear_k % Int32(k_vectors)) * Int32(8)
                base_addr = Int64(key_addr[buf, token])
                valid_k = base_addr >= Int64(0)
                src_k = cutlass.select_(
                    valid_k, base_addr + (Int64(kv_head) * Int64(self.head) + Int64(dim)) * Int64(2), cache_fallback
                )
                _cp_async_load_128b_zfill(
                    shared_ptr_to_u32(s_k.iterator + cute.crd2idx((token, dim), s_k.layout)),
                    src_k,
                    cutlass.select_(valid_k, Int32(16), Int32(0)),
                )
        k0 = lo + Int64(tile) * Int64(self.tile_n)
        skip_rel = Int32(0)
        if const_expr(self.window == 0):
            skip_rel = cutlass.select_(
                (live > Int32(0)) & (k0 >= Int64(0))
                & (k0 + Int64(self.tile_n - 1) <= p_min - Int64(self.extent)),
                Int32(1),
                Int32(0),
            )
        if skip_rel == Int32(0):
            rel_fallback = Int64(rel.toint())
            s_rel_base = shared_ptr_to_u32(s_rel.iterator)
            for it_r in cutlass.range_constexpr(_ceil(self.tile_m * self.rel_vectors, self.threads)):
                linear_r = thread + Int32(it_r * self.threads)
                if linear_r < Int32(self.tile_m * self.rel_vectors):
                    m = linear_r // Int32(self.rel_vectors)
                    vec = linear_r % Int32(self.rel_vectors)
                    t_local = m // Int32(self.group)
                    head = Int64(kv_head * Int32(self.group) + m % Int32(self.group))
                    valid_rel = (t_local < live) & (m < Int32(self.tokens * self.group))
                    p = Int64(0)
                    if valid_rel:
                        p = Int64(token_pos[t_local])
                    base_d = (Int32(p - k0) - Int32(self.tile_n - 1)) & ~Int32(7)
                    distance = base_d + vec * Int32(8)
                    valid_rel = valid_rel & (distance >= Int32(0)) & (distance < Int32(self.extent))
                    src_rel = rel_fallback + (
                        (((row0 + Int64(t_local)) * Int64(self.heads) + head) * Int64(self.extent))
                        + Int64(distance)
                    ) * Int64(2)
                    src_rel = cutlass.select_(valid_rel, src_rel, rel_fallback)
                    _cp_async_load_128b_zfill(
                        s_rel_base + (m * Int32(self.rel_stage) + vec * Int32(8)) * Int32(2),
                        src_rel,
                        cutlass.select_(valid_rel, Int32(16), Int32(0)),
                    )
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _stage_v(self, buf: Int32, kv_head: Int32, cache: cute.Pointer, key_addr: cute.Tensor,
                 s_v: cute.Tensor, s_v_sc: cute.Tensor, thread: Int32,
                 stage_threads: cutlass.Constexpr = 0, stage_meta: cutlass.Constexpr = True):
        """Issue one ``cp.async`` commit group for ``V`` (raw FP8 + scales or BF16)."""
        v_vectors = self.v_head // 8
        v0 = self.kv_heads * self.head
        cache_fallback = Int64(cache.toint())
        if const_expr(self.kv_format == "fp8"):
            self._stage_fp8_plane_async(key_addr, buf, kv_head, cache_fallback, s_v, s_v_sc, thread, True)
        elif const_expr(self.int_layout is not None):
            self._stage_int_plane_async(
                key_addr, buf, kv_head, cache, s_v, s_v_sc, thread, False,
                stage_threads=stage_threads, stage_meta=stage_meta,
            )
        else:
            for it_v in cutlass.range_constexpr(self.tile_n * v_vectors // self.threads):
                linear_v = thread + Int32(it_v * self.threads)
                token_v = linear_v // Int32(v_vectors)
                dim_v = (linear_v % Int32(v_vectors)) * Int32(8)
                base_addr_v = Int64(key_addr[buf, token_v])
                valid_v = base_addr_v >= Int64(0)
                src_v = cutlass.select_(
                    valid_v,
                    base_addr_v + (Int64(v0) + Int64(kv_head) * Int64(self.v_head) + Int64(dim_v)) * Int64(2),
                    cache_fallback,
                )
                _cp_async_load_128b_zfill(
                    shared_ptr_to_u32(s_v.iterator + cute.crd2idx((token_v, dim_v), s_v.layout)),
                    src_v,
                    cutlass.select_(valid_v, Int32(16), Int32(0)),
                )
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _stage_tile(self, tile: Int32, buf: Int32, lo: Int64, p_min: Int64, row0: Int64, kv_head: Int32,
                    cache: cute.Pointer, rel: cute.Pointer, live: Int32, token_pos: cute.Tensor,
                    key_addr: cute.Tensor, s_k: cute.Tensor, s_v: cute.Tensor, s_rel: cute.Tensor,
                    s_k_sc: cute.Tensor, s_v_sc: cute.Tensor, thread: Int32):
        """Issue ``cp.async`` commit groups for ``tile`` from ``key_addr[buf]``:
        group 1 stages ``K``, ``rel`` (and ``s_v_sc`` on decode int); group 2 stages ``V``."""
        if const_expr(not self.pipe_kv and self.int_layout is not None):
            self._stage_k_rel(tile, buf, lo, p_min, row0, kv_head, cache, rel, live, token_pos,
                              key_addr, s_k, s_rel, s_k_sc, thread, s_extra_meta=s_v_sc)
            qk_threads: cutlass.Constexpr = self.qk_warps * 32
            if thread >= Int32(qk_threads):
                self._stage_v(
                    buf, kv_head, cache, key_addr, s_v, s_v_sc,
                    thread - Int32(qk_threads),
                    stage_threads=self.threads - qk_threads,
                    stage_meta=False,
                )
        else:
            self._stage_k_rel(tile, buf, lo, p_min, row0, kv_head, cache, rel, live, token_pos,
                              key_addr, s_k, s_rel, s_k_sc, thread)
            self._stage_v(buf, kv_head, cache, key_addr, s_v, s_v_sc, thread)

    @cute.jit
    def _stage_fp8_plane_async(self, key_addr: cute.Tensor, buf: Int32, kv_head: Int32, cache_fallback: Int64,
                               shared: cute.Tensor, s_plane_scale: cute.Tensor, thread: Int32,
                               value: cutlass.Constexpr):
        """Stage one raw FP8 K or V plane (16-byte ``cp.async.cg``) into the first half of
        ``shared`` and its per-token FP32 descales (4-byte ``cp.async.ca``) into ``s_plane_scale``."""
        plane = self.kv_heads if value else 0
        payload_off = (Int64(plane) + Int64(kv_head)) * Int64(128)
        scale_off = Int64(self.scale_offset) + (Int64(plane) + Int64(kv_head)) * Int64(4)
        dst_base = shared_ptr_to_u32(shared.iterator)
        total_chunks = self.tile_n * 8
        for it in cutlass.range_constexpr(_ceil(total_chunks, self.threads)):
            linear = thread + Int32(it * self.threads)
            if const_expr(total_chunks % self.threads == 0) or linear < Int32(total_chunks):
                token = linear // Int32(8)
                stripe = linear % Int32(8)
                base = Int64(key_addr[buf, token])
                valid = base >= Int64(0)
                src = cutlass.select_(valid, base + payload_off + Int64(stripe * Int32(16)), cache_fallback)
                _cp_async_load_128b_zfill(
                    dst_base + linear * Int32(16),
                    src,
                    cutlass.select_(valid, Int32(16), Int32(0)),
                )
        if thread < Int32(self.tile_n):
            base = Int64(key_addr[buf, thread])
            valid = base >= Int64(0)
            src_s = cutlass.select_(valid, base + scale_off, cache_fallback)
            _cp_async_load_32b_zfill(
                shared_ptr_to_u32(s_plane_scale.iterator) + thread * Int32(4),
                src_s,
                cutlass.select_(valid, Int32(4), Int32(0)),
            )

    @cute.jit
    def _widen_fp8_plane(self, shared: cute.Tensor, s_plane_scale: cute.Tensor, thread: Int32):
        """Widen raw FP8 bytes staged in the first half of ``shared`` with ``s_plane_scale`` into
        the swizzled BF16 layout of ``shared`` (bit-identical to ``_e4m3x8_scaled_bf16``)."""
        total_chunks = self.tile_n * 8
        iters = _ceil(total_chunks, self.threads)
        src_base = shared_ptr_to_u32(shared.iterator)
        scale_base = shared_ptr_to_u32(s_plane_scale.iterator)
        words = cute.make_rmem_tensor(cute.make_layout((iters, 4)), cutlass.Uint32)
        scales = cute.make_rmem_tensor(cute.make_layout((iters,)), Float32)
        for it in cutlass.range_constexpr(iters):
            linear = thread + Int32(it * self.threads)
            if const_expr(total_chunks % self.threads == 0) or linear < Int32(total_chunks):
                token = linear // Int32(8)
                a, b, c, d = ld_shared_v4_u32(src_base + linear * Int32(16))
                words[it, 0], words[it, 1], words[it, 2], words[it, 3] = a, b, c, d
                scales[it] = ld_shared_f32(scale_base + token * Int32(4))
        # Raw payload aliases the first half of the BF16 tile; finish every raw read before overwriting.
        cute.arch.sync_threads()
        for it in cutlass.range_constexpr(iters):
            linear = thread + Int32(it * self.threads)
            if const_expr(total_chunks % self.threads == 0) or linear < Int32(total_chunks):
                token = linear // Int32(8)
                dim = (linear % Int32(8)) * Int32(16)
                s = scales[it]
                w0, w1, w2, w3 = _e4m3x8_scaled_bf16(words[it, 0], words[it, 1], s)
                st_shared_v4_u32(
                    shared_ptr_to_u32(shared.iterator + cute.crd2idx((token, dim), shared.layout)),
                    w0, w1, w2, w3,
                )
                w4, w5, w6, w7 = _e4m3x8_scaled_bf16(words[it, 2], words[it, 3], s)
                st_shared_v4_u32(
                    shared_ptr_to_u32(shared.iterator + cute.crd2idx((token, dim + Int32(8)), shared.layout)),
                    w4, w5, w6, w7,
                )
        cute.arch.sync_threads()

    @cute.jit
    def _qk_bias_softmax(self, buf: Int32, k0: Int64, p_min: Int64, p_max: Int64, live: Int32,
                         token_pos: cute.Tensor, key_pos: cute.Tensor, s_p: cute.Tensor, s_scale: cute.Tensor,
                         s_rel: cute.Tensor, thread: Int32, tiled_mma_qk: cute.TiledMma, r_q: cute.Tensor,
                         r_k: cute.Tensor, c_q: cute.TiledCopy, c_k: cute.TiledCopy, cs_q: cute.Tensor,
                         cs_k: cute.Tensor, softmax: Softmax, is_first: cutlass.Constexpr):
        """QK MMA (from register-resident ``r_q``), relative-position bias, causal/window mask, and
        online softmax into ``s_p`` / ``s_scale``."""
        if thread < Int32(self.qk_warps * 32):
            thr_qk = tiled_mma_qk.get_slice(thread)
            acc_s = cute.make_rmem_tensor(thr_qk.partition_shape_C((self.tile_m, self.tile_n)), Float32)
            acc_s.fill(0.0)
            warp_mma_gemm(tiled_mma_qk, acc_s, r_q, r_k, cs_q, cs_k, c_q, c_k, A_in_regs=True)
            s_mn = layout_utils.reshape_acc_to_mn(acc_s)
            ident = cute.make_identity_tensor((self.tile_m, self.tile_n))
            coords = layout_utils.reshape_acc_to_mn(thr_qk.partition_C(ident))
            t0_coords = layout_utils.reshape_acc_to_mn(tiled_mma_qk.get_slice(0).partition_C(ident))
            thr_col_offset = Int32(coords[0, 0][1])
            s_rel_base = shared_ptr_to_u32(s_rel.iterator)
            bias_scale = Float32(self.bias_scale)

            # By two's-complement identity, d0 - ((d0 - (tile_n - 1)) & ~7) == (tile_n - 1) + rem
            # with rem = (d0 - (tile_n - 1)) & 7 in [0, 7], so slot = (tile_n - 1) - col + rem is
            # unconditionally in [0, tile_n + 6] subset [0, rel_stage) for every column col.
            use_imm = all(
                isinstance(t0_coords[0, j][1], int) and not isinstance(t0_coords[0, j][1], bool)
                for j in range(cute.size(s_mn.shape[1]))
            )
            max_t0_col = (
                max(int(t0_coords[0, j][1]) for j in range(cute.size(s_mn.shape[1])))
                if use_imm
                else 0
            )
            max_thr_col = (self.tile_n - 1) - max_t0_col

            m_rows: cutlass.Constexpr = 1 if self.use_m_row0_only else cute.size(s_mn.shape[0])
            full_biased = (
                (live > Int32(0))
                & (k0 >= Int64(0))
                & (k0 + Int64(self.tile_n - 1) <= p_min)
                & (p_max - k0 < Int64(self.extent))
            )
            if full_biased:
                for m in cutlass.range_constexpr(m_rows):
                    m_row = Int32(coords[m, 0][0])
                    t_local = m_row // Int32(self.group)
                    if (t_local < live) & (m_row < Int32(self.tokens * self.group)):
                        p = Int64(token_pos[t_local])
                        d0 = Int32(p - k0)
                        rem = (d0 - Int32(self.tile_n - 1)) & Int32(7)
                        if const_expr(use_imm):
                            row_addr = s_rel_base + (
                                m_row * Int32(self.rel_stage) + rem + Int32(max_thr_col) - thr_col_offset
                            ) * Int32(2)
                            for n in cutlass.range_constexpr(cute.size(s_mn.shape[1])):
                                bias = (
                                    _ld_shared_bf16_f32_off(row_addr, 2 * (max_t0_col - int(t0_coords[0, n][1])))
                                    * bias_scale
                                )
                                s_mn[m, n] = s_mn[m, n] + bias
                        else:
                            row_addr = s_rel_base + (
                                m_row * Int32(self.rel_stage) + Int32(self.tile_n - 1) + rem - thr_col_offset
                            ) * Int32(2)
                            for n in cutlass.range_constexpr(cute.size(s_mn.shape[1])):
                                bias = (
                                    ld_shared_bf16_to_f32(row_addr - Int32(2) * Int32(t0_coords[0, n][1]))
                                    * bias_scale
                                )
                                s_mn[m, n] = s_mn[m, n] + bias
                    else:
                        for n in cutlass.range_constexpr(cute.size(s_mn.shape[1])):
                            s_mn[m, n] = -Float32.inf
            else:
                is_zero_bias = Int32(0)
                if const_expr(self.window == 0):
                    is_zero_bias = cutlass.select_(
                        (live > Int32(0))
                        & (k0 >= Int64(0))
                        & (k0 + Int64(self.tile_n - 1) <= p_min - Int64(self.extent)),
                        Int32(1),
                        Int32(0),
                    )
                if is_zero_bias != Int32(0):
                    for m in cutlass.range_constexpr(m_rows):
                        m_row = Int32(coords[m, 0][0])
                        t_local = m_row // Int32(self.group)
                        if (t_local >= live) | (m_row >= Int32(self.tokens * self.group)):
                            for n in cutlass.range_constexpr(cute.size(s_mn.shape[1])):
                                s_mn[m, n] = -Float32.inf
                else:
                    for m in cutlass.range_constexpr(m_rows):
                        m_row = Int32(coords[m, 0][0])
                        t_local = m_row // Int32(self.group)
                        p = Int64(-1)
                        if (t_local < live) & (m_row < Int32(self.tokens * self.group)):
                            p = Int64(token_pos[t_local])
                        if p >= Int64(0):
                            d0 = Int32(p - k0)
                            rem = (d0 - Int32(self.tile_n - 1)) & Int32(7)
                            if const_expr(use_imm):
                                row_addr = s_rel_base + (
                                    m_row * Int32(self.rel_stage) + rem + Int32(max_thr_col) - thr_col_offset
                                ) * Int32(2)
                                for n in cutlass.range_constexpr(cute.size(s_mn.shape[1])):
                                    col = Int32(coords[m, n][1])
                                    kp = Int64(key_pos[buf, col])
                                    masked = (kp < Int64(0)) | (kp > p)
                                    if const_expr(self.window > 0):
                                        masked = masked | (kp <= p - Int64(self.window))
                                    distance = d0 - col
                                    biased = (distance >= Int32(0)) & (distance < Int32(self.extent))
                                    bias = (
                                        _ld_shared_bf16_f32_off(
                                            row_addr, 2 * (max_t0_col - int(t0_coords[0, n][1]))
                                        )
                                        * bias_scale
                                    )
                                    val = s_mn[m, n] + cutlass.select_(biased, bias, Float32(0.0))
                                    s_mn[m, n] = cutlass.select_(masked, -Float32.inf, val)
                            else:
                                row_addr = s_rel_base + (
                                    m_row * Int32(self.rel_stage) + Int32(self.tile_n - 1) + rem - thr_col_offset
                                ) * Int32(2)
                                for n in cutlass.range_constexpr(cute.size(s_mn.shape[1])):
                                    col = Int32(coords[m, n][1])
                                    kp = Int64(key_pos[buf, col])
                                    masked = (kp < Int64(0)) | (kp > p)
                                    if const_expr(self.window > 0):
                                        masked = masked | (kp <= p - Int64(self.window))
                                    distance = d0 - col
                                    biased = (distance >= Int32(0)) & (distance < Int32(self.extent))
                                    bias = (
                                        ld_shared_bf16_to_f32(row_addr - Int32(2) * Int32(t0_coords[0, n][1]))
                                        * bias_scale
                                    )
                                    val = s_mn[m, n] + cutlass.select_(biased, bias, Float32(0.0))
                                    s_mn[m, n] = cutlass.select_(masked, -Float32.inf, val)
                        else:
                            for n in cutlass.range_constexpr(cute.size(s_mn.shape[1])):
                                s_mn[m, n] = -Float32.inf

            row_scale = softmax.online_softmax(acc_s, is_first=is_first, check_inf=True)
            for m in cutlass.range_constexpr(m_rows):
                for n in cutlass.range_constexpr(cute.size(s_mn.shape[1])):
                    c = coords[m, n]
                    s_p[c[0], c[1]] = BFloat16(s_mn[m, n])
                if coords[m, 0][1] == Int32(0):
                    s_scale[coords[m, 0][0]] = row_scale[m]

    @cute.jit
    def _pv_step(self, s_scale: cute.Tensor, thread: Int32, tiled_mma_pv: cute.TiledMma, r_p: cute.Tensor,
                 r_v: cute.Tensor, c_p: cute.TiledCopy, c_v: cute.TiledCopy, cs_p: cute.Tensor,
                 cs_v: cute.Tensor, acc_o: cute.Tensor, is_first: cutlass.Constexpr):
        o_mn = layout_utils.reshape_acc_to_mn(acc_o)
        o_coords = layout_utils.reshape_acc_to_mn(
            tiled_mma_pv.get_slice(thread).partition_C(cute.make_identity_tensor((self.tile_m, self.v_head))))
        if const_expr(not is_first):
            o_rows: cutlass.Constexpr = 1 if self.use_m_row0_only else cute.size(o_mn.shape[0])
            for m in cutlass.range_constexpr(o_rows):
                scale = Float32(s_scale[o_coords[m, 0][0]])
                o_mn[m, None].store(o_mn[m, None].load() * scale)
        warp_mma_gemm(tiled_mma_pv, acc_o, r_p, r_v, cs_p, cs_v, c_p, c_v)

    @cute.jit
    def _pipe_step(self, idx: Int32, my_tiles: Int32, split: Int32, splits: Int32, lo: Int64, hi: Int64,
                   p_min: Int64, p_max: Int64, row0: Int64, kv_head: Int32, cache: cute.Pointer,
                   kv_step: cute.Pointer, page_table: cute.Pointer, table_base: Int64, seq_start: Int64,
                   step_first: Int64, ring_base: Int64, rel: cute.Pointer, live: Int32, token_pos: cute.Tensor,
                   key_addr: cute.Tensor, key_pos: cute.Tensor, s_k_next: cute.Tensor, s_v_next: cute.Tensor,
                   s_rel_next: cute.Tensor, s_k_sc_next: cute.Tensor, s_v_sc_next: cute.Tensor,
                   s_v_cur: cute.Tensor, s_v_sc_cur: cute.Tensor, s_p: cute.Tensor, s_scale: cute.Tensor,
                   s_rel_cur: cute.Tensor, thread: Int32, tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma,
                   r_q: cute.Tensor, r_k: cute.Tensor, r_p: cute.Tensor, r_v: cute.Tensor, c_q: cute.TiledCopy,
                   c_k: cute.TiledCopy, c_p: cute.TiledCopy, c_v: cute.TiledCopy, cs_q: cute.Tensor,
                   cs_k_cur: cute.Tensor, cs_p: cute.Tensor, cs_v_cur: cute.Tensor, acc_o: cute.Tensor,
                   softmax: Softmax, cur_buf: cutlass.Constexpr, is_first: cutlass.Constexpr):
        """One 2-stage pipelined tile step: issue ``(K+rel, V)`` of ``idx + 1`` before ``QK_idx``,
        drain (and for FP8 widen) ``V_idx`` before ``PV_idx``, resolve ``idx + 2`` during ``PV_idx``,
        and drain (and for FP8 widen) ``(K+rel)_{idx+1}`` after ``PV_idx``."""
        next_buf = 1 - cur_buf
        has_next = (idx + Int32(1)) < my_tiles
        has_next2 = (idx + Int32(2)) < my_tiles
        tile_cur = split + idx * splits
        if has_next:
            self._stage_tile(tile_cur + splits, Int32(next_buf), lo, p_min, row0, kv_head, cache, rel, live,
                             token_pos, key_addr, s_k_next, s_v_next, s_rel_next, s_k_sc_next, s_v_sc_next, thread)
        k0 = lo + Int64(tile_cur) * Int64(self.tile_n)
        self._qk_bias_softmax(Int32(cur_buf), k0, p_min, p_max, live, token_pos, key_pos, s_p, s_scale,
                              s_rel_cur, thread, tiled_mma_qk, r_q, r_k, c_q, c_k, cs_q, cs_k_cur, softmax,
                              is_first)
        if has_next:
            cute.arch.cp_async_wait_group(2)
        else:
            cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        if const_expr(self.kv_format == "fp8"):
            self._widen_fp8_plane(s_v_cur, s_v_sc_cur, thread)
        elif const_expr(self.int_layout is not None):
            self._widen_int_plane(kv_head, s_v_cur, s_v_cur, s_v_sc_cur, thread, False)
        if has_next2:
            self._resolve(tile_cur + Int32(2) * splits, Int32(cur_buf), lo, hi, cache, kv_step, page_table,
                          table_base, seq_start, step_first, ring_base, key_addr, key_pos, thread)
        self._pv_step(s_scale, thread, tiled_mma_pv, r_p, r_v, c_p, c_v, cs_p, cs_v_cur, acc_o, is_first)
        if has_next:
            cute.arch.cp_async_wait_group(1)
        cute.arch.sync_threads()
        if has_next:
            if const_expr(self.kv_format == "fp8"):
                self._widen_fp8_plane(s_k_next, s_k_sc_next, thread)
            elif const_expr(self.int_layout is not None):
                self._widen_int_plane(kv_head, s_k_next, s_k_next, s_k_sc_next, thread, True)

    @cute.jit
    def _single_step(self, idx: Int32, my_tiles: Int32, split: Int32, splits: Int32, buf: Int32, lo: Int64,
                     hi: Int64, p_min: Int64, p_max: Int64, row0: Int64, kv_head: Int32, cache: cute.Pointer,
                     kv_step: cute.Pointer, page_table: cute.Pointer, table_base: Int64, seq_start: Int64,
                     step_first: Int64, ring_base: Int64, rel: cute.Pointer, live: Int32, token_pos: cute.Tensor,
                     key_addr: cute.Tensor, key_pos: cute.Tensor, s_k: cute.Tensor, s_v: cute.Tensor,
                     s_k_raw: cute.Tensor, s_v_raw: cute.Tensor,
                     s_p: cute.Tensor, s_scale: cute.Tensor, s_rel: cute.Tensor, s_k_sc: cute.Tensor,
                     s_v_sc: cute.Tensor, thread: Int32, tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma,
                     r_q: cute.Tensor, r_k: cute.Tensor, r_p: cute.Tensor, r_v: cute.Tensor, c_q: cute.TiledCopy,
                     c_k: cute.TiledCopy, c_p: cute.TiledCopy, c_v: cute.TiledCopy, cs_q: cute.Tensor,
                     cs_k: cute.Tensor, cs_p: cute.Tensor, cs_v: cute.Tensor, acc_o: cute.Tensor,
                     softmax: Softmax, is_first: cutlass.Constexpr):
        """Decode single-stage K/V/rel step: overlap ``V_idx`` transfer with ``QK_idx`` and
        overlap ``(K+rel)_{idx+1}`` transfer with ``PV_idx`` using the idle ``s_k``/``s_rel`` slots."""
        tile_cur = split + idx * splits
        has_next = (idx + Int32(1)) < my_tiles
        if const_expr(self.int_layout is not None):
            self._widen_int_plane(
                kv_head, s_k_raw, s_k, s_k_sc, thread, True, unaliased=self.dec_k_unaliased, sync=False,
            )
            cute.arch.sync_threads()
            k0 = lo + Int64(tile_cur) * Int64(self.tile_n)
            if thread < Int32(self.qk_warps * 32):
                self._qk_bias_softmax(
                    buf, k0, p_min, p_max, live, token_pos, key_pos, s_p, s_scale, s_rel, thread,
                    tiled_mma_qk, r_q, r_k, c_q, c_k, cs_q, cs_k, softmax, is_first,
                )
            else:
                w_tid = thread - Int32(self.qk_warps * 32)
                if has_next:
                    self._resolve(tile_cur + splits, Int32(1) - buf, lo, hi, cache, kv_step, page_table,
                                  table_base, seq_start, step_first, ring_base, key_addr, key_pos, w_tid)
                # Warps 1-3 exclusively own V payload cp.async (`16B` chunk-matched for both
                # `i8` and `i4`) and s_v_sc came in Group 1, so no mid-CTA barrier is needed.
                cute.arch.cp_async_wait_group(0)
                self._widen_int_plane(
                    kv_head, s_v_raw, s_v, s_v_sc, w_tid, False, unaliased=True, sync=False,
                    widen_threads=self.threads - self.qk_warps * 32,
                )
            cute.arch.sync_threads()
            if has_next:
                self._stage_tile(
                    tile_cur + splits, Int32(1) - buf, lo, p_min, row0, kv_head, cache, rel, live,
                    token_pos, key_addr, s_k_raw, s_v_raw, s_rel, s_k_sc, s_v_sc, thread,
                )
            self._pv_step(s_scale, thread, tiled_mma_pv, r_p, r_v, c_p, c_v, cs_p, cs_v, acc_o, is_first)
            if has_next:
                if thread < Int32(self.qk_warps * 32):
                    cute.arch.cp_async_wait_group(0)
                else:
                    cute.arch.cp_async_wait_group(1)
                cute.arch.sync_threads()
        else:
            if const_expr(self.kv_format == "fp8"):
                self._widen_fp8_plane(s_k, s_k_sc, thread)
            k0 = lo + Int64(tile_cur) * Int64(self.tile_n)
            self._qk_bias_softmax(buf, k0, p_min, p_max, live, token_pos, key_pos, s_p, s_scale, s_rel, thread,
                                  tiled_mma_qk, r_q, r_k, c_q, c_k, cs_q, cs_k, softmax, is_first)
            if has_next:
                self._resolve(tile_cur + splits, Int32(1) - buf, lo, hi, cache, kv_step, page_table, table_base,
                              seq_start, step_first, ring_base, key_addr, key_pos, thread)
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()
            if const_expr(self.kv_format == "fp8"):
                self._widen_fp8_plane(s_v, s_v_sc, thread)
            if has_next:
                self._stage_k_rel(tile_cur + splits, Int32(1) - buf, lo, p_min, row0, kv_head, cache, rel, live,
                                  token_pos, key_addr, s_k_raw, s_rel, s_k_sc, thread)
            self._pv_step(s_scale, thread, tiled_mma_pv, r_p, r_v, c_p, c_v, cs_p, cs_v, acc_o, is_first)
            cute.arch.sync_threads()
            if has_next:
                self._stage_v(Int32(1) - buf, kv_head, cache, key_addr, s_v_raw, s_v_sc, thread)
                cute.arch.cp_async_wait_group(1)
                cute.arch.sync_threads()

    @cute.jit
    def _run_cta(self, q: cute.Pointer, cache: cute.Pointer, kv_step: cute.Pointer, positions: cute.Pointer,
                 page_table: cute.Pointer, table_indices: cute.Pointer, ring_slots: cute.Pointer,
                 seq_first: cute.Pointer, rel: cute.Pointer, sinks: cute.Pointer, out: cute.Pointer,
                 partial_out: cute.Pointer, partial_lse: cute.Pointer, rows: Int32, table_stride: Int32,
                 splits: Int32, row_splits: Int32, row0: Int64, live: Int32, kv_head: Int32, split: Int32,
                 thread: Int32, pos_t: cute.Tensor, s_k0: cute.Tensor, s_v0: cute.Tensor, s_k1: cute.Tensor,
                 s_v1: cute.Tensor, s_k_raw: cute.Tensor, s_v_raw: cute.Tensor, s_q: cute.Tensor, s_p: cute.Tensor,
                 s_rel0: cute.Tensor, s_rel1: cute.Tensor,
                 s_scale: cute.Tensor, s_k_sc0: cute.Tensor, s_v_sc0: cute.Tensor, s_k_sc1: cute.Tensor,
                 s_v_sc1: cute.Tensor, key_addr: cute.Tensor, key_pos: cute.Tensor, token_pos: cute.Tensor,
                 tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma):
        if thread < Int32(self.tokens):
            p = Int64(-1)
            if thread < live:
                p = Int64(pos_t[row0 + Int64(thread)])
            token_pos[thread] = p
        # Query tile: M row m = (token m / group, head kv_head * group + m % group).
        for it in cutlass.range_constexpr(_ceil(self.tile_m * self.head // 8, self.threads)):
            linear = thread + Int32(it * self.threads)
            if linear < Int32(self.tile_m * self.head // 8):
                m = linear // Int32(self.head // 8)
                dim = (linear % Int32(self.head // 8)) * Int32(8)
                t_local = m // Int32(self.group)
                valid = (t_local < live) & (m < Int32(self.tokens * self.group))
                source = Int64(q.toint()) + (((row0 + Int64(t_local)) * Int64(self.heads) + Int64(
                    kv_head * Int32(self.group) + m % Int32(self.group))) * Int64(self.head) + Int64(dim)) * Int64(2)
                source = cutlass.select_(valid, source, Int64(q.toint()))
                _cp_async_load_128b_zfill(shared_ptr_to_u32(s_q.iterator + cute.crd2idx((m, dim), s_q.layout)),
                                          source, cutlass.select_(valid, Int32(16), Int32(0)))
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        # Key range and addressing bases of this CTA's sequence.
        p_first = Int64(token_pos[0])
        p_last = p_first
        p_min = p_first
        p_max = p_first
        for t in cutlass.range_constexpr(self.tokens):
            if Int32(t) < live:
                pt = Int64(token_pos[t])
                p_last = pt
                p_min = cutlass.select_(pt < p_min, pt, p_min)
                p_max = cutlass.select_(pt > p_max, pt, p_max)
        hi = p_last
        lo = Int64(0)
        if const_expr(self.window > 0):
            lo = p_first - Int64(self.window - 1)
            if lo < Int64(0):
                lo = Int64(0)
        table_base = Int64(0)
        seq_start = Int64(0)
        step_first = Int64(0)
        ring_base = Int64(0)
        if const_expr(self.paged):
            table_base = Int64(table_indices[row0]) * Int64(table_stride)
        else:
            first_t = cute.make_tensor(seq_first, cute.make_layout((Int64(rows),)))
            ring_t = cute.make_tensor(ring_slots, cute.make_layout((Int64(rows),)))
            step_first = Int64(first_t[row0])
            seq_start = Int64(pos_t[step_first])
            ring_base = Int64(ring_t[row0]) - p_first % Int64(self.ring_rows)

        qk_thread = thread % Int32(self.qk_warps * 32)
        thr_qk = tiled_mma_qk.get_slice(qk_thread)
        thr_pv = tiled_mma_pv.get_slice(thread)
        r_q = thr_qk.make_fragment_A(thr_qk.partition_A(s_q))
        r_k = thr_qk.make_fragment_B(thr_qk.partition_B(s_k0))
        s_vt0 = layout_utils.transpose_view(s_v0)
        r_p = thr_pv.make_fragment_A(thr_pv.partition_A(s_p))
        r_v = thr_pv.make_fragment_B(thr_pv.partition_B(s_vt0))
        atom_qk = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), BFloat16)
        atom_v = cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4), BFloat16)
        c_q = cute.make_tiled_copy_A(atom_qk, tiled_mma_qk).get_slice(qk_thread)
        c_k = cute.make_tiled_copy_B(atom_qk, tiled_mma_qk).get_slice(qk_thread)
        c_p = cute.make_tiled_copy_A(atom_qk, tiled_mma_pv).get_slice(thread)
        c_v = cute.make_tiled_copy_B(atom_v, tiled_mma_pv).get_slice(thread)
        cs_q = c_q.partition_S(s_q)
        cs_k0 = c_k.partition_S(s_k0)
        cs_p = c_p.partition_S(s_p)
        cs_v0 = c_v.partition_S(s_vt0)
        cs_k1, cs_v1 = cs_k0, cs_v0
        if const_expr(self.pipe_kv):
            cs_k1 = c_k.partition_S(s_k1)
            cs_v1 = c_v.partition_S(layout_utils.transpose_view(s_v1))
        acc_o = cute.make_rmem_tensor(thr_pv.partition_shape_C((self.tile_m, self.v_head)), Float32)
        acc_o.fill(0.0)
        s_layout = layout_utils.convert_layout_acc_mn(
            thr_qk.partition_C(cute.make_identity_tensor((self.tile_m, self.tile_n))).layout)
        sm_rows: cutlass.Constexpr = 1 if self.use_m_row0_only else cute.size(s_layout.shape[0])
        softmax = Softmax.create(Float32(self.softmax_scale * LOG2_E), sm_rows, arch=120)
        softmax.reset()

        tile_count = Int32((hi - lo + Int64(self.tile_n)) // Int64(self.tile_n))
        if live <= Int32(0):
            tile_count = Int32(0)
        my_tiles = (tile_count - split + row_splits - Int32(1)) // row_splits

        # Preload r_q from s_q and resolve tile 0 concurrently; the barrier frees s_q (= s_k1).
        if const_expr(self.use_m_row0_only):
            for it_p in cutlass.range_constexpr(_ceil(self.tile_m * self.tile_n // 8, self.threads)):
                linear_p = thread + Int32(it_p * self.threads)
                if const_expr((self.tile_m * self.tile_n // 8) % self.threads == 0) or linear_p < Int32(self.tile_m * self.tile_n // 8):
                    st_shared_v4_u32(
                        shared_ptr_to_u32(s_p.iterator) + linear_p * Int32(16),
                        Uint32(0), Uint32(0), Uint32(0), Uint32(0),
                    )
        if thread < Int32(self.qk_warps * 32):
            r_q_copy = c_q.retile(r_q)
            for k in cutlass.range_constexpr(cute.size(cs_q.shape[2])):
                cute.copy(c_q, cs_q[None, None, k], r_q_copy[None, None, k])
        if my_tiles > Int32(0):
            self._resolve(split, Int32(0), lo, hi, cache, kv_step, page_table, table_base, seq_start, step_first,
                          ring_base, key_addr, key_pos, thread)
        cute.arch.sync_threads()

        if const_expr(self.pipe_kv):
            if my_tiles > Int32(0):
                self._stage_tile(split, Int32(0), lo, p_min, row0, kv_head, cache, rel, live, token_pos,
                                 key_addr, s_k0, s_v0, s_rel0, s_k_sc0, s_v_sc0, thread)
                if my_tiles > Int32(1):
                    self._resolve(split + row_splits, Int32(1), lo, hi, cache, kv_step, page_table, table_base,
                                  seq_start, step_first, ring_base, key_addr, key_pos, thread)
                cute.arch.cp_async_wait_group(1)
                cute.arch.sync_threads()
                if const_expr(self.kv_format == "fp8"):
                    self._widen_fp8_plane(s_k0, s_k_sc0, thread)
                elif const_expr(self.int_layout is not None):
                    self._widen_int_plane(kv_head, s_k0, s_k0, s_k_sc0, thread, True)

                self._pipe_step(Int32(0), my_tiles, split, row_splits, lo, hi, p_min, p_max, row0, kv_head, cache,
                                kv_step, page_table, table_base, seq_start, step_first, ring_base, rel, live,
                                token_pos, key_addr, key_pos, s_k1, s_v1, s_rel1, s_k_sc1, s_v_sc1, s_v0, s_v_sc0,
                                s_p, s_scale, s_rel0, thread, tiled_mma_qk, tiled_mma_pv, r_q, r_k, r_p, r_v,
                                c_q, c_k, c_p, c_v, cs_q, cs_k0, cs_p, cs_v0, acc_o, softmax, cur_buf=0, is_first=True)
                pairs = (my_tiles - Int32(1)) // Int32(2)
                for pair in cutlass.range(pairs, unroll=1):
                    idx1 = Int32(1) + Int32(pair) * Int32(2)
                    self._pipe_step(idx1, my_tiles, split, row_splits, lo, hi, p_min, p_max, row0, kv_head, cache,
                                    kv_step, page_table, table_base, seq_start, step_first, ring_base, rel, live,
                                    token_pos, key_addr, key_pos, s_k0, s_v0, s_rel0, s_k_sc0, s_v_sc0, s_v1, s_v_sc1,
                                    s_p, s_scale, s_rel1, thread, tiled_mma_qk, tiled_mma_pv, r_q, r_k, r_p, r_v,
                                    c_q, c_k, c_p, c_v, cs_q, cs_k1, cs_p, cs_v1, acc_o, softmax, cur_buf=1,
                                    is_first=False)
                    self._pipe_step(idx1 + Int32(1), my_tiles, split, row_splits, lo, hi, p_min, p_max, row0, kv_head,
                                    cache, kv_step, page_table, table_base, seq_start, step_first, ring_base, rel,
                                    live, token_pos, key_addr, key_pos, s_k1, s_v1, s_rel1, s_k_sc1, s_v_sc1, s_v0,
                                    s_v_sc0, s_p, s_scale, s_rel0, thread, tiled_mma_qk, tiled_mma_pv, r_q, r_k, r_p,
                                    r_v, c_q, c_k, c_p, c_v, cs_q, cs_k0, cs_p, cs_v0, acc_o, softmax, cur_buf=0,
                                    is_first=False)
                if (my_tiles - Int32(1)) % Int32(2) != Int32(0):
                    self._pipe_step(my_tiles - Int32(1), my_tiles, split, row_splits, lo, hi, p_min, p_max, row0,
                                    kv_head, cache, kv_step, page_table, table_base, seq_start, step_first,
                                    ring_base, rel, live, token_pos, key_addr, key_pos, s_k0, s_v0, s_rel0, s_k_sc0,
                                    s_v_sc0, s_v1, s_v_sc1, s_p, s_scale, s_rel1, thread, tiled_mma_qk, tiled_mma_pv,
                                    r_q, r_k, r_p, r_v, c_q, c_k, c_p, c_v, cs_q, cs_k1, cs_p, cs_v1, acc_o, softmax,
                                    cur_buf=1, is_first=False)
        else:
            if my_tiles > Int32(0):
                self._stage_tile(split, Int32(0), lo, p_min, row0, kv_head, cache, rel, live, token_pos,
                                 key_addr, s_k_raw, s_v_raw, s_rel0, s_k_sc0, s_v_sc0, thread)
                if const_expr(self.int_layout is not None):
                    if thread < Int32(self.qk_warps * 32):
                        cute.arch.cp_async_wait_group(0)
                    else:
                        cute.arch.cp_async_wait_group(1)
                else:
                    cute.arch.cp_async_wait_group(1)
                cute.arch.sync_threads()
                self._single_step(Int32(0), my_tiles, split, row_splits, Int32(0), lo, hi, p_min, p_max, row0, kv_head,
                                  cache, kv_step, page_table, table_base, seq_start, step_first, ring_base, rel,
                                  live, token_pos, key_addr, key_pos, s_k0, s_v0, s_k_raw, s_v_raw, s_p, s_scale,
                                  s_rel0, s_k_sc0, s_v_sc0, thread, tiled_mma_qk, tiled_mma_pv, r_q, r_k, r_p, r_v,
                                  c_q, c_k, c_p, c_v, cs_q, cs_k0, cs_p, cs_v0, acc_o, softmax, is_first=True)
                for local in cutlass.range(my_tiles - Int32(1), unroll=1):
                    idx = Int32(local) + Int32(1)
                    self._single_step(idx, my_tiles, split, row_splits, idx % Int32(2), lo, hi, p_min, p_max, row0,
                                      kv_head, cache, kv_step, page_table, table_base, seq_start, step_first,
                                      ring_base, rel, live, token_pos, key_addr, key_pos, s_k0, s_v0, s_k_raw,
                                      s_v_raw, s_p, s_scale, s_rel0, s_k_sc0, s_v_sc0, thread, tiled_mma_qk,
                                      tiled_mma_pv, r_q, r_k, r_p, r_v, c_q, c_k, c_p, c_v, cs_q, cs_k0, cs_p,
                                      cs_v0, acc_o, softmax, is_first=False)

        # Final scale per M row with its (row, head) sink (direct), or the LSE for split partials.
        if my_tiles > Int32(1):
            cute.arch.sync_threads()
        if thread < Int32(self.qk_warps * 32):
            coords = layout_utils.reshape_acc_to_mn(
                thr_qk.partition_C(cute.make_identity_tensor((self.tile_m, self.tile_n))))
            if const_expr(self.direct):
                sink_t = cute.make_tensor(sinks, cute.make_layout((Int64(rows) * Int64(self.heads),)))
                sink_vals = cute.make_rmem_tensor(sm_rows, Float32)
                for m in cutlass.range_constexpr(sm_rows):
                    sink_m = coords[m, 0][0]
                    sink_t_local = sink_m // Int32(self.group)
                    sink_head = Int64(kv_head * Int32(self.group) + sink_m % Int32(self.group))
                    sink_valid = (sink_t_local < live) & (sink_m < Int32(self.tokens * self.group))
                    sink_row = cutlass.select_(
                        sink_valid, (row0 + Int64(sink_t_local)) * Int64(self.heads) + sink_head, Int64(0))
                    sink_vals[m] = Float32(sink_t[sink_row])
                scale = softmax.finalize(sink_val=sink_vals)
                if my_tiles <= Int32(0):
                    for m in cutlass.range_constexpr(sm_rows):
                        scale[m] = Float32(0.0)
                        softmax.row_sum[m] = -Float32.inf
                if coords[0, 0][1] == Int32(0):
                    for m in cutlass.range_constexpr(cute.size(softmax.row_sum)):
                        s_scale[coords[m, 0][0]] = scale[m]
            elif const_expr(self.per_row_splits):
                if row_splits == Int32(1):
                    sink_t = cute.make_tensor(sinks, cute.make_layout((Int64(rows) * Int64(self.heads),)))
                    sink_vals = cute.make_rmem_tensor(sm_rows, Float32)
                    for m in cutlass.range_constexpr(sm_rows):
                        sink_m = coords[m, 0][0]
                        sink_t_local = sink_m // Int32(self.group)
                        sink_head = Int64(kv_head * Int32(self.group) + sink_m % Int32(self.group))
                        sink_valid = (sink_t_local < live) & (sink_m < Int32(self.tokens * self.group))
                        sink_row = cutlass.select_(
                            sink_valid, (row0 + Int64(sink_t_local)) * Int64(self.heads) + sink_head, Int64(0))
                        sink_vals[m] = Float32(sink_t[sink_row])
                    scale = softmax.finalize(sink_val=sink_vals)
                    if my_tiles <= Int32(0):
                        for m in cutlass.range_constexpr(sm_rows):
                            scale[m] = Float32(0.0)
                            softmax.row_sum[m] = -Float32.inf
                    if coords[0, 0][1] == Int32(0):
                        for m in cutlass.range_constexpr(cute.size(softmax.row_sum)):
                            s_scale[coords[m, 0][0]] = scale[m]
                else:
                    scale = softmax.finalize()
                    if my_tiles <= Int32(0):
                        for m in cutlass.range_constexpr(sm_rows):
                            scale[m] = Float32(0.0)
                            softmax.row_sum[m] = -Float32.inf
                    if coords[0, 0][1] == Int32(0):
                        for m in cutlass.range_constexpr(cute.size(softmax.row_sum)):
                            m_row = coords[m, 0][0]
                            s_scale[m_row] = scale[m]
                            lse_token = m_row // Int32(self.group)
                            if (lse_token < live) & (m_row < Int32(self.tokens * self.group)):
                                lse_head = kv_head * Int32(self.group) + m_row % Int32(self.group)
                                lse_t = cute.make_tensor(partial_lse, cute.make_layout((Int64(rows) * Int64(
                                    MAX_SPLITS * self.heads),)))
                                lse_t[((row0 + Int64(lse_token)) * Int64(splits) + Int64(split)) * Int64(self.heads)
                                      + Int64(lse_head)] = Float32(softmax.row_sum[m])
            else:
                scale = softmax.finalize()
                if my_tiles <= Int32(0):
                    for m in cutlass.range_constexpr(sm_rows):
                        scale[m] = Float32(0.0)
                        softmax.row_sum[m] = -Float32.inf
                if coords[0, 0][1] == Int32(0):
                    for m in cutlass.range_constexpr(cute.size(softmax.row_sum)):
                        m_row = coords[m, 0][0]
                        s_scale[m_row] = scale[m]
                        lse_token = m_row // Int32(self.group)
                        if (lse_token < live) & (m_row < Int32(self.tokens * self.group)):
                            lse_head = kv_head * Int32(self.group) + m_row % Int32(self.group)
                            lse_t = cute.make_tensor(partial_lse, cute.make_layout((Int64(rows) * Int64(
                                MAX_SPLITS * self.heads),)))
                            lse_t[((row0 + Int64(lse_token)) * Int64(splits) + Int64(split)) * Int64(self.heads)
                                  + Int64(lse_head)] = Float32(softmax.row_sum[m])
        cute.arch.sync_threads()

        o_mn = layout_utils.reshape_acc_to_mn(acc_o)
        o_coords = layout_utils.reshape_acc_to_mn(
            thr_pv.partition_C(cute.make_identity_tensor((self.tile_m, self.v_head))))
        o_rows: cutlass.Constexpr = 1 if self.use_m_row0_only else cute.size(o_mn.shape[0])
        for m in cutlass.range_constexpr(o_rows):
            o_row = o_coords[m, 0][0]
            o_scale = Float32(s_scale[o_row])
            o_token = o_row // Int32(self.group)
            if (o_token < live) & (o_row < Int32(self.tokens * self.group)):
                o_head = Int64(kv_head * Int32(self.group) + o_row % Int32(self.group))
                row = row0 + Int64(o_token)
                if const_expr(self.direct):
                    o_t = cute.make_tensor(out, cute.make_layout((Int64(rows) * Int64(self.heads * self.v_head),)))
                    for n in cutlass.range_constexpr(cute.size(o_mn.shape[1])):
                        dim = Int64(o_coords[m, n][1])
                        o_t[(row * Int64(self.heads) + o_head) * Int64(self.v_head) + dim] = BFloat16(
                            Float32(o_mn[m, n]) * o_scale
                        )
                elif const_expr(self.per_row_splits):
                    if row_splits == Int32(1):
                        o_t = cute.make_tensor(out, cute.make_layout((Int64(rows) * Int64(self.heads * self.v_head),)))
                        for n in cutlass.range_constexpr(cute.size(o_mn.shape[1])):
                            dim = Int64(o_coords[m, n][1])
                            o_t[(row * Int64(self.heads) + o_head) * Int64(self.v_head) + dim] = BFloat16(
                                Float32(o_mn[m, n]) * o_scale
                            )
                    else:
                        po = cute.make_tensor(partial_out, cute.make_layout((Int64(rows) * Int64(
                            MAX_SPLITS * self.heads * self.v_head),)))
                        for n in cutlass.range_constexpr(cute.size(o_mn.shape[1])):
                            dim = Int64(o_coords[m, n][1])
                            po[((row * Int64(splits) + Int64(split)) * Int64(self.heads) + o_head)
                               * Int64(self.v_head) + dim] = Float32(o_mn[m, n]) * o_scale
                else:
                    po = cute.make_tensor(partial_out, cute.make_layout((Int64(rows) * Int64(
                        MAX_SPLITS * self.heads * self.v_head),)))
                    for n in cutlass.range_constexpr(cute.size(o_mn.shape[1])):
                        dim = Int64(o_coords[m, n][1])
                        po[((row * Int64(splits) + Int64(split)) * Int64(self.heads) + o_head)
                           * Int64(self.v_head) + dim] = Float32(o_mn[m, n]) * o_scale

    @cute.kernel
    def kernel(self, q: cute.Pointer, cache: cute.Pointer, kv_step: cute.Pointer, positions: cute.Pointer,
               page_table: cute.Pointer, table_indices: cute.Pointer, tile_rows: cute.Pointer, ring_slots: cute.Pointer, seq_first: cute.Pointer, rel: cute.Pointer,
               sinks: cute.Pointer, out: cute.Pointer, partial_out: cute.Pointer, partial_lse: cute.Pointer,
               rows: Int32, table_stride: Int32, tiles: Int32, splits: Int32, q_layout: cute.ComposedLayout,
               k_layout: cute.ComposedLayout, v_layout: cute.ComposedLayout, p_layout: cute.ComposedLayout,
               tiled_mma_qk: cute.TiledMma, tiled_mma_pv: cute.TiledMma):
        block, kv_head_idx, split_idx = cute.arch.block_idx()
        thread = Int32(cute.arch.thread_idx()[0])
        kv_head = Int32(kv_head_idx)
        split = Int32(split_idx)
        row0 = Int64(tile_rows[Int64(block)])
        live = Int32(rows) - Int32(row0)
        if live > Int32(self.tokens):
            live = Int32(self.tokens)
        # Segment starts are absolute packed-row indices, not logical positions.
        for t in cutlass.range_constexpr(1, self.tokens):
            if Int32(t) < live:
                if seq_first[row0 + Int64(t)] != seq_first[row0]:
                    live = Int32(t)

        allocator = cutlass.utils.SmemAllocator()
        s_k0 = allocator.allocate_tensor(element_type=BFloat16, layout=k_layout, byte_alignment=1024)
        s_v0 = allocator.allocate_tensor(element_type=BFloat16, layout=v_layout, byte_alignment=1024)
        if const_expr(self.pipe_kv):
            s_k1 = allocator.allocate_tensor(element_type=BFloat16, layout=k_layout, byte_alignment=1024)
            s_v1 = allocator.allocate_tensor(element_type=BFloat16, layout=v_layout, byte_alignment=1024)
            s_q = s_k1
            s_v_raw = s_v0
        elif const_expr(self.dec_v_raw_i8_in_sq):
            s_k1 = s_k0
            s_v1 = s_v0
            # Reuse dead s_q (first 4 KiB) + one 4 KiB tail as contiguous 8 KiB unaliased V_i8 raw staging.
            s_v_raw = allocator.allocate_tensor(
                element_type=cutlass.Uint8,
                layout=cute.make_layout((self.tile_n * self.int_layout.v_head_payload_bytes,)),
                byte_alignment=1024,
            )
            s_q = cute.make_tensor(cute.recast_ptr(s_v_raw.iterator, dtype=BFloat16), q_layout)
        else:
            s_k1 = s_k0
            s_v1 = s_v0
            s_v_raw = s_v0
            s_q = allocator.allocate_tensor(element_type=BFloat16, layout=q_layout, byte_alignment=1024)
        s_p = allocator.allocate_tensor(element_type=BFloat16, layout=p_layout, byte_alignment=1024)
        rel_layout = cute.make_layout((self.tile_m, self.rel_stage), stride=(self.rel_stage, 1))
        s_rel0 = allocator.allocate_tensor(element_type=BFloat16, layout=rel_layout, byte_alignment=16)
        s_rel1 = s_rel0
        if const_expr(self.pipe_kv):
            s_rel1 = allocator.allocate_tensor(element_type=BFloat16, layout=rel_layout, byte_alignment=16)
        s_scale = allocator.allocate_tensor(element_type=Float32, layout=cute.make_layout((self.tile_m,)),
                                            byte_alignment=16)
        if const_expr(self.kv_format == "fp8"):
            fp8_scale_layout = cute.make_layout((self.tile_n,))
            s_k_sc0 = allocator.allocate_tensor(element_type=Float32, layout=fp8_scale_layout, byte_alignment=16)
            s_v_sc0 = allocator.allocate_tensor(element_type=Float32, layout=fp8_scale_layout, byte_alignment=16)
            if const_expr(self.pipe_kv):
                s_k_sc1 = allocator.allocate_tensor(element_type=Float32, layout=fp8_scale_layout, byte_alignment=16)
                s_v_sc1 = allocator.allocate_tensor(element_type=Float32, layout=fp8_scale_layout, byte_alignment=16)
            else:
                s_k_sc1, s_v_sc1 = s_k_sc0, s_v_sc0
        elif const_expr(self.int_layout is not None):
            int_meta_layout = cute.make_layout((self.tile_n * (self.int_meta_bytes // 4),))
            s_k_sc0 = allocator.allocate_tensor(element_type=Float32, layout=int_meta_layout, byte_alignment=16)
            s_v_sc0 = allocator.allocate_tensor(element_type=Float32, layout=int_meta_layout, byte_alignment=16)
            if const_expr(self.pipe_kv):
                s_k_sc1 = allocator.allocate_tensor(element_type=Float32, layout=int_meta_layout, byte_alignment=16)
                s_v_sc1 = allocator.allocate_tensor(element_type=Float32, layout=int_meta_layout, byte_alignment=16)
            else:
                s_k_sc1, s_v_sc1 = s_k_sc0, s_v_sc0
        else:
            s_k_sc0 = s_v_sc0 = s_k_sc1 = s_v_sc1 = s_scale
        key_addr = allocator.allocate_tensor(element_type=Int64, layout=cute.make_layout(
            (2, self.tile_n), stride=(self.tile_n, 1)), byte_alignment=16)
        key_pos = allocator.allocate_tensor(element_type=Int64, layout=cute.make_layout(
            (2, self.tile_n), stride=(self.tile_n, 1)), byte_alignment=16)
        token_pos = allocator.allocate_tensor(element_type=Int64, layout=cute.make_layout((self.tokens,)),
                                              byte_alignment=16)
        s_k_raw = s_k0
        if const_expr(self.dec_k_unaliased):
            s_k_raw = s_q
        if const_expr(self.dec_v_unaliased and not self.dec_v_raw_i8_in_sq):
            if const_expr(self.dec_k_unaliased):
                s_v_raw = allocator.allocate_tensor(
                    element_type=cutlass.Uint8,
                    layout=cute.make_layout((self.tile_n * self.int_layout.v_head_payload_bytes,)),
                    byte_alignment=128,
                )
            else:
                s_v_raw = s_q

        pos_t = cute.make_tensor(positions, cute.make_layout((Int64(rows),)))
        if const_expr(self.per_row_splits):
            p_row = Int64(0)
            if live > Int32(0):
                p_row = Int64(pos_t[row0])
            n64 = (p_row + Int64(self.split_chunk)) // Int64(self.split_chunk)
            n64 = cutlass.select_(n64 < Int64(1), Int64(1), n64)
            n64 = cutlass.select_(n64 > Int64(splits), Int64(splits), n64)
            row_splits = Int32(n64)
            if split < row_splits:
                self._run_cta(
                    q, cache, kv_step, positions, page_table, table_indices, ring_slots, seq_first, rel, sinks,
                    out, partial_out, partial_lse, rows, table_stride, splits, row_splits, row0, live, kv_head,
                    split, thread, pos_t, s_k0, s_v0, s_k1, s_v1, s_k_raw, s_v_raw, s_q, s_p, s_rel0, s_rel1,
                    s_scale, s_k_sc0, s_v_sc0, s_k_sc1, s_v_sc1, key_addr, key_pos, token_pos, tiled_mma_qk,
                    tiled_mma_pv,
                )
        else:
            self._run_cta(
                q, cache, kv_step, positions, page_table, table_indices, ring_slots, seq_first, rel, sinks,
                out, partial_out, partial_lse, rows, table_stride, splits, splits, row0, live, kv_head,
                split, thread, pos_t, s_k0, s_v0, s_k1, s_v1, s_k_raw, s_v_raw, s_q, s_p, s_rel0, s_rel1,
                s_scale, s_k_sc0, s_v_sc0, s_k_sc1, s_v_sc1, key_addr, key_pos, token_pos, tiled_mma_qk,
                tiled_mma_pv,
            )


class InklingSplitMerge(MimoSplitMerge):
    """MiMo's split merge with the sink read per (row, head) from F32 ``[rows, heads]``.

    ``out = sum_s w_s o_s / (sum_s w_s + exp(sink - M))``, ``w_s = exp(lse_s -
    M)``, ``M`` the max over the live splits and the sink. One CTA per (head,
    row), one thread per value dim. When ``per_row_splits`` is set, each row
    derives its own split count ``n = clamp(ceil((positions[row] + 1) /
    split_chunk), 1, max_splits)``; rows with ``n == 1`` were already written
    directly by :class:`InklingGqaAttention` and exit immediately.
    """

    def __init__(self, *, heads: int, v_head: int = 128, per_row_splits: bool = False,
                 split_chunk: int = DEFAULT_SPLIT_CHUNK):
        super().__init__(heads=heads, v_head=v_head, sink=True, empty_rows_zero=False)
        self.per_row_splits = bool(per_row_splits)
        self.split_chunk = int(split_chunk)
        if self.split_chunk <= 0:
            raise ValueError("split_chunk must be positive")

    def key(self) -> tuple:
        return ("inkling2_split_merge_v2", self.heads, self.v_head, self.per_row_splits, self.split_chunk)

    @cute.jit
    def _merge_row(self, partial_out: cute.Pointer, partial_lse: cute.Pointer, sinks: cute.Pointer,
                   out: cute.Pointer, head: Int64, row: Int64, lane: Int32, max_splits: Int32,
                   row_splits: Int32):
        sink_t = cute.make_tensor(sinks, cute.make_layout((Int64(1) << Int64(40),)))
        lse_ptr = Int64(partial_lse.toint())
        po_ptr = Int64(partial_out.toint())
        sink = Float32(sink_t[row * Int64(self.heads) + head])

        # Compute global max across row_splits in 32-split warp passes.
        local_top = sink
        lse_base = row * Int64(max_splits) * Int64(self.heads) + head
        lse_step = Int64(self.heads) * Int64(4)
        for p in cutlass.range((row_splits + Int32(31)) // Int32(32), unroll=1):
            s = p * Int32(32) + lane
            if s < row_splits:
                v = ld_global_nc_f32(lse_ptr + (lse_base * Int64(4)) + Int64(s) * lse_step)
                if v > local_top:
                    local_top = v
        top = local_top
        for off in cutlass.range_constexpr(5):
            other = Float32(cute.arch.shuffle_sync_bfly(top, offset=1 << off))
            if other > top:
                top = other

        # Compute split weights, reduce total denom, and accumulate vectorized 4-dim chunks per lane.
        dim_base = Int64(lane * Int32(4))
        acc0, acc1, acc2, acc3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        total = cute.math.exp2((sink - top) * Float32(LOG2_E), fastmath=False)
        for p in cutlass.range((row_splits + Int32(31)) // Int32(32), unroll=1):
            s_lane = p * Int32(32) + lane
            w_lane = Float32(0.0)
            if s_lane < row_splits:
                v = ld_global_nc_f32(lse_ptr + (lse_base * Int64(4)) + Int64(s_lane) * lse_step)
                if v > -Float32.inf:
                    w_lane = cute.math.exp2((v - top) * Float32(LOG2_E), fastmath=False)
            w_sum = w_lane
            for off in cutlass.range_constexpr(5):
                w_sum = w_sum + Float32(cute.arch.shuffle_sync_bfly(w_sum, offset=1 << off))
            total = total + w_sum
            valid_in_pass = row_splits - p * Int32(32)
            if valid_in_pass > Int32(32):
                valid_in_pass = Int32(32)
            for s_off in cutlass.range(valid_in_pass, unroll=1):
                w = shfl_idx_f32(w_lane, s_off)
                if w > Float32(0.0):
                    s_cur = Int64(p * Int32(32) + s_off)
                    src = po_ptr + (((row * Int64(max_splits) + s_cur) * Int64(self.heads) + head) * Int64(self.v_head) + dim_base) * Int64(4)
                    u0, u1, u2, u3 = ld_global_nc_v4_u32(src)
                    acc0 = acc0 + w * u32_as_f32(u0)
                    acc1 = acc1 + w * u32_as_f32(u1)
                    acc2 = acc2 + w * u32_as_f32(u2)
                    acc3 = acc3 + w * u32_as_f32(u3)

        inv_total = cutlass.select_(total > Float32(0.0), rcp_approx_ftz_f32(total), Float32(0.0))
        lo_word = pack_f32x2_to_bfloat2(acc0 * inv_total, acc1 * inv_total)
        hi_word = pack_f32x2_to_bfloat2(acc2 * inv_total, acc3 * inv_total)
        dst = Int64(out.toint()) + ((row * Int64(self.heads) + head) * Int64(self.v_head) + dim_base) * Int64(2)
        st_global_v2_u32(dst, lo_word, hi_word)

    @cute.jit
    def __call__(self, partial_out: cute.Pointer, partial_lse: cute.Pointer, positions: cute.Pointer,
                 sinks: cute.Pointer, out: cute.Pointer, rows: Int32, max_splits: Int32,
                 stream: cuda.CUstream):
        if const_expr(self.v_head == 128):
            if (rows > Int32(0)) & (max_splits > Int32(0)):
                self.kernel(partial_out, partial_lse, positions, sinks, out, rows, max_splits).launch(
                    grid=(self.heads, rows, 1), block=(32, 1, 1), stream=stream)
        else:
            self.kernel(partial_out, partial_lse, positions, sinks, out, rows, max_splits).launch(
                grid=(self.heads, rows, 1), block=(self.v_head, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, partial_out: cute.Pointer, partial_lse: cute.Pointer, positions: cute.Pointer,
               sinks: cute.Pointer, out: cute.Pointer, rows: Int32, max_splits: Int32):
        head_i, row_i, _ = cute.arch.block_idx()
        lane = Int32(cute.arch.thread_idx()[0])
        head, row = Int64(head_i), Int64(row_i)
        if const_expr(self.per_row_splits):
            pos_t = cute.make_tensor(positions, cute.make_layout((Int64(rows),)))
            p = Int64(pos_t[row])
            n64 = (p + Int64(self.split_chunk)) // Int64(self.split_chunk)
            n64 = cutlass.select_(n64 < Int64(1), Int64(1), n64)
            n64 = cutlass.select_(n64 > Int64(max_splits), Int64(max_splits), n64)
            row_splits = Int32(n64)
            if row_splits > Int32(1):
                self._merge_row(partial_out, partial_lse, sinks, out, head, row, lane, max_splits, row_splits)
        else:
            self._merge_row(partial_out, partial_lse, sinks, out, head, row, lane, max_splits, max_splits)
