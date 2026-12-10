"""MSA paged GQA pointer ABI: FP8, BF16, or K3 integer planar KV, D128, 16 Q heads per KV head.

Selections retain a fixed [kv_heads,max_rows,16] allocation. pool_pages must fit
signed Int32; physical page offsets use Int64. Cache pages contain 64
rows; each selected 128-token block addresses two logical pages. FP8 records store
E4M3 payloads and inline FP32 descales per KV head; BF16 stores [pages,64,kv_heads,128]
native planes; K3 integers use K1 planar records. Output LSE is base 2, as in
PagedForwardKernel.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64, const_expr

from ._common import Operand, Scalar, compile_program
from ._live_rows import load_live_rows, with_live_rows


def _validate_live_rows(live_rows: object) -> bool:
    if not isinstance(live_rows, bool):
        raise ValueError(f"live_rows must be a bool, got {type(live_rows).__name__}")
    return live_rows


def _layout(max_rows, max_batch, mode, query_heads=64, kv_heads=4):
    if mode not in ("decode", "extend") or min(max_rows, max_batch) <= 0:
        raise ValueError("positive capacities and decode/extend mode required")
    if type(kv_heads) is not int or kv_heads not in (2, 4) or type(query_heads) is not int or query_heads != 16 * kv_heads:
        raise ValueError("MiniMax attention requires 32 Q / 2 KV or 64 Q / 4 KV heads")
    work = max_rows if mode == "decode" else (max_rows + 7) // 8 + max_batch
    sizes = dict(requests=work * 4, tiles=work * 4, zeros=max(work, max_batch + 1) * 4,
                 valid=work * 4, union_blocks=work * kv_heads * 128 * 4,
                 union_masks=work * kv_heads * 128 * 4, union_counts=work * kv_heads * 4)
    if mode == "decode":
        sizes.update(union_blocks=0, union_masks=0, union_counts=0)
    offsets, cursor = {}, 0
    for key, size in sizes.items():
        offsets[key] = cursor
        cursor += (size + 255) // 256 * 256
    return work, offsets, cursor


def minimax_attention_scratch_bytes(*, max_rows, max_batch, mode="decode", query_heads=64, kv_heads=4):
    return _layout(int(max_rows), int(max_batch), mode, query_heads, kv_heads)[2]


class _Attention:
    def __init__(self, max_rows, max_batch, mode, query_heads=64, kv_heads=4, kv_format="fp8"):
        from b12x.attention.paged.forward_extend_generic import PagedForwardKernel
        from b12x.attention.paged.traits import PagedForwardTraits

        self.rows, self.batch, self.mode = max_rows, max_batch, mode
        from .pointwise import fp8_kv_plane_bytes
        self.query_heads, self.kv_heads = query_heads, kv_heads
        from b12x.attention._shared.gqa_int_cache import GQA_ALL_INT_FORMATS, GQA_BMS_FORMATS
        from b12x.attention._shared.kv_int_quant import (
            KV_BMS_SEAL_ROWS, gqa_bms_page_layout, gqa_record_layout,
        )
        if kv_format == "i8:i4mr":
            raise ValueError(
                f"rotated BMS KV format {kv_format!r} (+RHT_128) is not supported in MiniMax attention"
            )
        self.kv_format = kv_format
        self.is_rht = kv_format == "i4mr"
        base_fmt = "i4m" if self.is_rht else kv_format
        self.is_bms = base_fmt in GQA_BMS_FORMATS
        self.int_layouts = None
        self.key_header_bytes = 0
        self.value_header_bytes = 0
        if base_fmt == "fp8":
            self.record_bytes = self.value_record_bytes = fp8_kv_plane_bytes(kv_heads, 128)
            self.key_page_stride_bytes = self.value_page_stride_bytes = 64 * self.record_bytes
        elif base_fmt == "bf16":
            self.record_bytes = self.value_record_bytes = kv_heads * 256
            self.key_page_stride_bytes = self.value_page_stride_bytes = 64 * self.record_bytes
        elif base_fmt in GQA_ALL_INT_FORMATS:
            kfmt, _, vfmt = base_fmt.partition(":")
            self.int_layouts = (gqa_record_layout(kv_heads, 128, 0, kfmt),
                                gqa_record_layout(kv_heads, 128, 0, vfmt or kfmt))
            self.record_bytes, self.value_record_bytes = (l.record_bytes for l in self.int_layouts)
            if self.is_bms:
                k_page = gqa_bms_page_layout(self.int_layouts[0], page_rows=KV_BMS_SEAL_ROWS)
                v_page = gqa_bms_page_layout(self.int_layouts[1], page_rows=KV_BMS_SEAL_ROWS)
                self.key_page_stride_bytes = k_page.page_stride_bytes
                self.value_page_stride_bytes = v_page.page_stride_bytes
                self.key_header_bytes = k_page.header_bytes
                self.value_header_bytes = v_page.header_bytes
            else:
                self.key_page_stride_bytes = 64 * self.record_bytes
                self.value_page_stride_bytes = 64 * self.value_record_bytes
        else:
            raise ValueError(f"unsupported MiniMax KV format {kv_format!r}")
        bf16 = kv_format == "bf16"
        integer = self.int_layouts is not None
        native16 = integer or bf16
        self.work, self.offsets, self.nbytes = _layout(max_rows, max_batch, mode, query_heads, kv_heads)
        union = mode == "extend"
        self.tokens = 8 if union else 1
        # Static D128 tiles fit every supported SM120/SM121 device.
        traits = PagedForwardTraits(
            cta_tile_q=128 if union else 16, cta_tile_kv=32 if union else 64,
            num_mma_q=2 if union else 1, num_mma_kv=2 if union else 1,
            num_mma_d_qk=8, num_mma_d_vo=8, num_warps_q=4 if union else 1,
            num_warps_kv=1 if union else 4, num_threads=128,
            head_dim_qk=128, head_dim_vo=128, upcast_stride_q=16,
            upcast_stride_k=16 if native16 else 8, upcast_stride_v=16 if native16 else 8, upcast_stride_o=16,
            q_dtype=torch.bfloat16, kv_dtype=torch.bfloat16 if native16 else torch.float8_e4m3fn, o_dtype=torch.bfloat16,
            q_smem_bytes=(128 if union else 16) * 256, shared_storage_bytes=65536,
            max_smem_per_sm=102400, num_ctas_per_sm=1, max_smem_per_threadblock=101376)
        self.forward = PagedForwardKernel(cutlass.BFloat16,
            cutlass.BFloat16 if native16 else cutlass.Float8E4M3FN,
            cutlass.BFloat16 if native16 else cutlass.Uint8, cutlass.BFloat16, traits=traits,
            msa_block_sparse=True, msa_union_tile=union, page_size=64,
            inline_scale_offsets=None if native16 else (64 * kv_heads * 128, 64 * kv_heads * 128),
            inline_scale_stride=None if native16 else self.record_bytes - kv_heads * 128,
            int_plane_layouts=self.int_layouts)

    @cute.jit
    def _tensor(self, ptr, shape, strides):
        return cute.make_tensor(ptr, cute.make_layout(shape, stride=strides))

    @cute.jit
    def _scratch(self, scratch, offset: cutlass.Constexpr):
        return cute.recast_ptr(scratch + offset, dtype=Int32)

    @cute.jit
    def _launch(self, query: cute.Pointer, key_cache: cute.Pointer, value_cache: cute.Pointer,
                page_table: cute.Pointer,
                cache_lengths: cute.Pointer, cu_seqlens_q: cute.Pointer,
                q2k_indices: cute.Pointer, output: cute.Pointer, lse: cute.Pointer,
                scratch: cute.Pointer, rows: Int32, batch: Int32, table_stride: Int32,
                pool_pages: Int64, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None,
                rht_k_signs: cute.Pointer | None = None,
                rht_v_signs: cute.Pointer | None = None):
        work = rows if const_expr(self.mode == "decode") else (rows + 7) // 8 + batch
        requests = self._scratch(scratch, self.offsets["requests"])
        tiles = self._scratch(scratch, self.offsets["tiles"])
        zeros = self._scratch(scratch, self.offsets["zeros"])
        valid = self._scratch(scratch, self.offsets["valid"])
        blocks = self._scratch(scratch, self.offsets["union_blocks"])
        masks = self._scratch(scratch, self.offsets["union_masks"])
        counts = self._scratch(scratch, self.offsets["union_counts"])
        if const_expr(live_rows_ptr is None):
            self.metadata(cu_seqlens_q, requests, tiles, zeros, valid, work, batch).launch(
                grid=((work + batch + 128) // 128, 1, 1), block=(128, 1, 1), stream=stream)
        else:
            self.metadata(cu_seqlens_q, requests, tiles, zeros, valid, work, batch,
                          live_rows_ptr).launch(
                grid=((work + batch + 128) // 128, 1, 1), block=(128, 1, 1), stream=stream)
        union_blocks, union_masks, union_counts = None, None, None
        if const_expr(self.mode == "extend"):
            self.union(q2k_indices, cache_lengths, cu_seqlens_q, requests, tiles, valid,
                       blocks, masks, counts, work).launch(
                grid=(work, self.kv_heads, 1), block=(32, 1, 1), stream=stream)
            union_blocks = self._tensor(blocks, (work, self.kv_heads, 128), (self.kv_heads * 128, 128, 1))
            union_masks = self._tensor(masks, (work, self.kv_heads, 128), (self.kv_heads * 128, 128, 1))
            union_counts = self._tensor(counts, (work, self.kv_heads), (self.kv_heads, 1))
        if const_expr(self.int_layouts is not None):
            # Logical head shape over physical record bases. The tile loader owns
            # head/payload/metadata addressing, hence the zero head stride.
            kl = cute.make_layout((Int32(pool_pages), 64, self.kv_heads, 128),
                                  stride=(self.key_page_stride_bytes, self.record_bytes, 0, 1))
            vl = cute.make_layout((Int32(pool_pages), 64, self.kv_heads, 128),
                                  stride=(self.value_page_stride_bytes, self.value_record_bytes, 0, 1))
            k = cute.recast_tensor(cute.make_tensor(key_cache, kl), cutlass.Uint8)
            v = cute.recast_tensor(cute.make_tensor(value_cache, vl), cutlass.Uint8)
        elif const_expr(self.kv_format == "bf16"):
            kl = cute.make_layout((Int32(pool_pages), 64, self.kv_heads, 128),
                                  stride=(64 * self.kv_heads * 128, self.kv_heads * 128, 128, 1))
            k = cute.make_tensor(key_cache, kl)
            v = cute.make_tensor(value_cache, kl)
        else:
            kl = cute.make_layout((Int32(pool_pages), 64, self.kv_heads, 128),
                                  stride=(64 * self.record_bytes, self.kv_heads * 128, 128, 1))
            # Raw-pointer lowering erases byte signedness; restore it at the adapter boundary.
            k = cute.recast_tensor(cute.make_tensor(key_cache, kl), cutlass.Uint8)
            v = cute.recast_tensor(cute.make_tensor(value_cache, kl), cutlass.Uint8)
        dummy_float = self._tensor(cute.recast_ptr(zeros, dtype=cutlass.Float32), (1,), (1,))
        dummy_desc = self._tensor(cute.recast_ptr(zeros, dtype=Int64), (1,), (1,))
        if const_expr(rht_k_signs is not None or rht_v_signs is not None):
            self.forward(
                self._tensor(query, (rows, self.query_heads, 128), (self.query_heads * 128, 128, 1)), k, v,
                self._tensor(page_table, (batch, table_stride), (Int64(table_stride), 1)),
                self._tensor(cache_lengths, (batch,), (1,)),
                self._tensor(cu_seqlens_q, (batch + 1,), (1,)),
                self._tensor(requests, (work,), (1,)), self._tensor(tiles, (work,), (1,)),
                self._tensor(zeros, (work,), (1,)), self._tensor(zeros, (batch + 1,), (1,)),
                self._tensor(zeros, (1,), (1,)), self._tensor(zeros, (batch,), (1,)),
                self._tensor(valid, (work,), (1,)),
                self._tensor(q2k_indices, (self.kv_heads, self.rows, 16), (self.rows * 16, 16, 1)),
                union_blocks, union_masks, union_counts, dummy_float, None,
                self._tensor(output, (rows, self.query_heads, 128), (self.query_heads * 128, 128, 1)),
                # The kernel indexes LSE as [head, row]; the ABI stores [rows,heads].
                self._tensor(lse, (self.query_heads, rows), (1, self.query_heads)),
                None, None, dummy_desc, dummy_desc, stream,
                rht_k_signs=rht_k_signs, rht_v_signs=rht_v_signs)
        else:
            self.forward(
                self._tensor(query, (rows, self.query_heads, 128), (self.query_heads * 128, 128, 1)), k, v,
                self._tensor(page_table, (batch, table_stride), (Int64(table_stride), 1)),
                self._tensor(cache_lengths, (batch,), (1,)),
                self._tensor(cu_seqlens_q, (batch + 1,), (1,)),
                self._tensor(requests, (work,), (1,)), self._tensor(tiles, (work,), (1,)),
                self._tensor(zeros, (work,), (1,)), self._tensor(zeros, (batch + 1,), (1,)),
                self._tensor(zeros, (1,), (1,)), self._tensor(zeros, (batch,), (1,)),
                self._tensor(valid, (work,), (1,)),
                self._tensor(q2k_indices, (self.kv_heads, self.rows, 16), (self.rows * 16, 16, 1)),
                union_blocks, union_masks, union_counts, dummy_float, None,
                self._tensor(output, (rows, self.query_heads, 128), (self.query_heads * 128, 128, 1)),
                # The kernel indexes LSE as [head, row]; the ABI stores [rows,heads].
                self._tensor(lse, (self.query_heads, rows), (1, self.query_heads)),
                None, None, dummy_desc, dummy_desc, stream)

    @cute.jit
    def __call__(self, query: cute.Pointer, key_cache: cute.Pointer, value_cache: cute.Pointer,
                 page_table: cute.Pointer,
                 cache_lengths: cute.Pointer, cu_seqlens_q: cute.Pointer,
                 q2k_indices: cute.Pointer, output: cute.Pointer, lse: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, batch: Int32, table_stride: Int32,
                 pool_pages: Int64, stream: cuda.CUstream):
        work = rows if const_expr(self.mode == "decode") else (rows + 7) // 8 + batch
        requests = self._scratch(scratch, self.offsets["requests"])
        tiles = self._scratch(scratch, self.offsets["tiles"])
        zeros = self._scratch(scratch, self.offsets["zeros"])
        valid = self._scratch(scratch, self.offsets["valid"])
        blocks = self._scratch(scratch, self.offsets["union_blocks"])
        masks = self._scratch(scratch, self.offsets["union_masks"])
        counts = self._scratch(scratch, self.offsets["union_counts"])
        self.metadata(cu_seqlens_q, requests, tiles, zeros, valid, work, batch).launch(
            grid=((work + batch + 128) // 128, 1, 1), block=(128, 1, 1), stream=stream)
        union_blocks, union_masks, union_counts = None, None, None
        if const_expr(self.mode == "extend"):
            self.union(q2k_indices, cache_lengths, cu_seqlens_q, requests, tiles, valid,
                       blocks, masks, counts, work).launch(
                grid=(work, self.kv_heads, 1), block=(32, 1, 1), stream=stream)
            union_blocks = self._tensor(blocks, (work, self.kv_heads, 128), (self.kv_heads * 128, 128, 1))
            union_masks = self._tensor(masks, (work, self.kv_heads, 128), (self.kv_heads * 128, 128, 1))
            union_counts = self._tensor(counts, (work, self.kv_heads), (self.kv_heads, 1))
        if const_expr(self.int_layouts is not None):
            # Logical head shape over physical record bases. The tile loader owns
            # head/payload/metadata addressing, hence the zero head stride.
            kl = cute.make_layout((Int32(pool_pages), 64, self.kv_heads, 128),
                                  stride=(self.key_page_stride_bytes, self.record_bytes, 0, 1))
            vl = cute.make_layout((Int32(pool_pages), 64, self.kv_heads, 128),
                                  stride=(self.value_page_stride_bytes, self.value_record_bytes, 0, 1))
            k = cute.recast_tensor(cute.make_tensor(key_cache, kl), cutlass.Uint8)
            v = cute.recast_tensor(cute.make_tensor(value_cache, vl), cutlass.Uint8)
        elif const_expr(self.kv_format == "bf16"):
            kl = cute.make_layout((Int32(pool_pages), 64, self.kv_heads, 128),
                                  stride=(64 * self.kv_heads * 128, self.kv_heads * 128, 128, 1))
            k = cute.make_tensor(key_cache, kl)
            v = cute.make_tensor(value_cache, kl)
        else:
            kl = cute.make_layout((Int32(pool_pages), 64, self.kv_heads, 128),
                                  stride=(64 * self.record_bytes, self.kv_heads * 128, 128, 1))
            # Raw-pointer lowering erases byte signedness; restore it at the adapter boundary.
            k = cute.recast_tensor(cute.make_tensor(key_cache, kl), cutlass.Uint8)
            v = cute.recast_tensor(cute.make_tensor(value_cache, kl), cutlass.Uint8)
        dummy_float = self._tensor(cute.recast_ptr(zeros, dtype=cutlass.Float32), (1,), (1,))
        dummy_desc = self._tensor(cute.recast_ptr(zeros, dtype=Int64), (1,), (1,))
        self.forward(
            self._tensor(query, (rows, self.query_heads, 128), (self.query_heads * 128, 128, 1)), k, v,
            self._tensor(page_table, (batch, table_stride), (Int64(table_stride), 1)),
            self._tensor(cache_lengths, (batch,), (1,)),
            self._tensor(cu_seqlens_q, (batch + 1,), (1,)),
            self._tensor(requests, (work,), (1,)), self._tensor(tiles, (work,), (1,)),
            self._tensor(zeros, (work,), (1,)), self._tensor(zeros, (batch + 1,), (1,)),
            self._tensor(zeros, (1,), (1,)), self._tensor(zeros, (batch,), (1,)),
            self._tensor(valid, (work,), (1,)),
            self._tensor(q2k_indices, (self.kv_heads, self.rows, 16), (self.rows * 16, 16, 1)),
            union_blocks, union_masks, union_counts, dummy_float, None,
            self._tensor(output, (rows, self.query_heads, 128), (self.query_heads * 128, 128, 1)),
            # The kernel indexes LSE as [head, row]; the ABI stores [rows,heads].
            self._tensor(lse, (self.query_heads, rows), (1, self.query_heads)),
            None, None, dummy_desc, dummy_desc, stream)

    @cute.kernel
    def metadata(self, cu, requests, tiles, zeros, valid, work: Int32, batch: Int32,
                 live_rows_ptr: cute.Pointer | None = None):
        tx, _, _ = cute.arch.thread_idx()
        bx, _, _ = cute.arch.block_idx()
        idx = bx * 128 + tx
        if idx < work or idx <= batch:
            zeros[idx] = Int32(0)
        if idx < work:
            if const_expr(live_rows_ptr is None):
                req, base, searching = Int32(0), Int32(0), Int32(1)
                while req < batch and searching != 0:
                    n = (cu[req + 1] - cu[req] + self.tokens - 1) // self.tokens
                    if idx < base + n:
                        searching = Int32(0)
                    else:
                        base += n
                        req += 1
                valid[idx] = Int32(req < batch)
                requests[idx] = req if req < batch else Int32(0)
                tiles[idx] = idx - base if req < batch else Int32(0)
            else:
                live_rows = load_live_rows(work, live_rows_ptr)
                if idx < live_rows:
                    req_limit = cutlass.min(batch, live_rows)
                    req, base, searching = Int32(0), Int32(0), Int32(1)
                    while req < req_limit and searching != 0:
                        n = (cu[req + 1] - cu[req] + self.tokens - 1) // self.tokens
                        if idx < base + n:
                            searching = Int32(0)
                        else:
                            base += n
                            req += 1
                    valid[idx] = Int32(req < req_limit)
                    requests[idx] = req if req < req_limit else Int32(0)
                    tiles[idx] = idx - base if req < req_limit else Int32(0)
                else:
                    valid[idx] = Int32(0)
                    requests[idx] = Int32(0)
                    tiles[idx] = Int32(0)

    @cute.kernel
    def union(self, selections, lengths, cu, requests, tiles, valid,
              blocks, masks, counts, work: Int32):
        tx, _, _ = cute.arch.thread_idx()
        wi, head, _ = cute.arch.block_idx()
        if tx == 0:
            count = Int32(0)
            base = (Int64(wi) * self.kv_heads + head) * 128
            if valid[wi] != 0:
                req = requests[wi]
                start, end = cu[req], cu[req + 1]
                first = tiles[wi] * 8
                for token in cutlass.range_constexpr(8):
                    row = start + first + token
                    if row < end:
                        visible = lengths[req] - (end - start) + first + token + 1
                        for slot in cutlass.range_constexpr(16):
                            block = selections[(Int64(head) * self.rows + row) * 16 + slot]
                            if block >= 0 and Int64(block) * 128 < visible:
                                found = Int32(-1)
                                probe = Int32(0)
                                while probe < count:
                                    if blocks[base + probe] == block:
                                        found = probe
                                    probe += 1
                                if found < 0:
                                    insert, moving = count, Int32(1)
                                    while insert > 0 and moving != 0:
                                        if blocks[base + insert - 1] <= block:
                                            moving = Int32(0)
                                        else:
                                            blocks[base + insert] = blocks[base + insert - 1]
                                            masks[base + insert] = masks[base + insert - 1]
                                            insert -= 1
                                    blocks[base + insert] = block
                                    masks[base + insert] = Int32(1 << token)
                                    count += 1
                                else:
                                    masks[base + found] = masks[base + found] | Int32(1 << token)
            if count == Int32(0):
                blocks[base] = Int32(-1)
                masks[base] = Int32(0)
            counts[Int64(wi) * self.kv_heads + head] = count


class _AttentionRht:
    def __init__(self, inner: _Attention):
        self.inner = inner

    @cute.jit
    def __call__(self, query: cute.Pointer, key_cache: cute.Pointer, value_cache: cute.Pointer,
                 page_table: cute.Pointer, cache_lengths: cute.Pointer, cu_seqlens_q: cute.Pointer,
                 q2k_indices: cute.Pointer, output: cute.Pointer, lse: cute.Pointer,
                 scratch: cute.Pointer, k_signs: cute.Pointer, v_signs: cute.Pointer,
                 rows: Int32, batch: Int32, table_stride: Int32, pool_pages: Int64,
                 stream: cuda.CUstream):
        if (rows > Int32(0)) & (batch > Int32(0)):
            self.inner._launch(query, key_cache, value_cache, page_table, cache_lengths,
                               cu_seqlens_q, q2k_indices, output, lse, scratch, rows, batch,
                               table_stride, pool_pages, stream,
                               rht_k_signs=k_signs, rht_v_signs=v_signs)


class _AttentionLive:
    def __init__(self, inner: _Attention):
        self.inner = inner

    @cute.jit
    def __call__(self, query: cute.Pointer, key_cache: cute.Pointer, value_cache: cute.Pointer,
                 page_table: cute.Pointer, cache_lengths: cute.Pointer, cu_seqlens_q: cute.Pointer,
                 q2k_indices: cute.Pointer, output: cute.Pointer, lse: cute.Pointer,
                 scratch: cute.Pointer, live_rows_ptr: cute.Pointer, rows: Int32, batch: Int32,
                 table_stride: Int32, pool_pages: Int64, stream: cuda.CUstream):
        self.inner._launch(query, key_cache, value_cache, page_table, cache_lengths,
                           cu_seqlens_q, q2k_indices, output, lse, scratch, rows, batch,
                           table_stride, pool_pages, stream, live_rows_ptr=live_rows_ptr)


def compile_minimax_attention_aot(*, max_rows, max_batch, mode="decode", query_heads=64, kv_heads=4,
                                  kv_format="fp8", live_rows: bool = False):
    _validate_live_rows(live_rows)
    if kv_format == "i8:i4mr":
        raise ValueError(
            f"rotated BMS KV format {kv_format!r} (+RHT_128) is not supported in MiniMax attention"
        )
    is_rht = kv_format == "i4mr"
    if is_rht and live_rows:
        raise ValueError("rotated BMS KV format 'i4mr' (+RHT_128) requires live_rows=False in MiniMax attention")
    if live_rows and mode != "decode":
        raise ValueError("live_rows is supported only for mode='decode'")
    from b12x.attention._shared.gqa_int_cache import GQA_BMS_FORMATS
    from b12x.attention._shared.kv_int_quant import KV_BMS_PAGE_VERSION

    launch = _Attention(int(max_rows), int(max_batch), mode, query_heads, kv_heads, kv_format)
    base_fmt = "i4m" if is_rht else kv_format
    legacy = kv_format == "fp8"
    bf16 = kv_format == "bf16"
    is_bms = base_fmt in GQA_BMS_FORMATS
    if legacy:
        record_bytes = value_bytes = (kv_heads * 132 + 15) // 16 * 16
    elif bf16:
        record_bytes = value_bytes = kv_heads * 256
    else:
        record_bytes, value_bytes = launch.record_bytes, launch.value_record_bytes
    cache_dtype = torch.bfloat16 if bf16 else torch.uint8
    if is_bms:
        key_shape = f"[pool_pages,{launch.key_page_stride_bytes}] BMS pages"
        value_shape = f"[pool_pages,{launch.value_page_stride_bytes}] BMS pages"
    else:
        key_shape = (f"[pool_pages,64,{kv_heads},128]" if bf16 else
                     f"[pool_pages,64,{record_bytes}]" + (" scaled E4M3 records" if legacy else ""))
        value_shape = (f"[pool_pages,64,{kv_heads},128]" if bf16 else
                       f"[pool_pages,64,{value_bytes}]" + (" scaled E4M3 records" if legacy else ""))
    operands = (
        Operand("query", torch.bfloat16, f"[rows,{query_heads},128]"),
        Operand("key_cache", cache_dtype, key_shape),
        Operand("value_cache", cache_dtype, value_shape),
        Operand("page_table", torch.int32, "[batch,table_stride]", align=4),
        Operand("cache_lengths", torch.int32, "[batch] including appended queries", align=4),
        Operand("cu_seqlens_q", torch.int32, "[batch+1] packed query offsets; decode arange", align=4),
        Operand("q2k_indices", torch.int32, f"[{kv_heads},{max_rows},16]", align=4),
        Operand("output", torch.bfloat16, f"[rows,{query_heads},128]", "out"),
        Operand("lse", torch.float32, f"[rows,{query_heads}] base-2", "out"),
        Operand("scratch", torch.uint8, f"[{launch.nbytes}]", "scratch"))
    nbytes = launch.nbytes
    bms_geometry = (
        dict(
            key_header_bytes=launch.key_header_bytes,
            value_header_bytes=launch.value_header_bytes,
            key_page_stride_bytes=launch.key_page_stride_bytes,
            value_page_stride_bytes=launch.value_page_stride_bytes,
            bms_version=KV_BMS_PAGE_VERSION,
            kv_bms_page_version=KV_BMS_PAGE_VERSION,
        )
        if is_bms
        else {}
    )
    rht_geometry = {}
    rht_key = ()
    if is_rht:
        from b12x.attention._shared.rht128 import RHT_BLOCK, RHT_LAYOUT_VERSION

        launch = _AttentionRht(launch)
        operands += (
            Operand("k_signs", torch.int32, "[4]", align=4),
            Operand("v_signs", torch.int32, "[4]", align=4),
        )
        rht_geometry = dict(
            base_layout=base_fmt,
            rht_layout_version=RHT_LAYOUT_VERSION,
            rht_block=RHT_BLOCK,
            q_rotation_fused=True,
            inverse_fused=True,
        )
        rht_key = (RHT_LAYOUT_VERSION, "rht_fused_q_v")
    if live_rows:
        launch = _AttentionLive(launch)
        operands = with_live_rows(operands, True)
    return compile_program(launch, name=f"minimax_attention_{mode}", operands=operands,
        scalars=(Scalar("rows"), Scalar("batch"), Scalar("table_stride"), Scalar("pool_pages", "int64", "must fit signed int32 page extent")),
        key=(int(max_rows), int(max_batch), mode) + ((query_heads, kv_heads) if kv_heads != 4 else ())
            + (() if legacy else (kv_format,)) + rht_key + (("live_rows",) if live_rows else ()),
        scratch={"scratch": lambda rows: nbytes}, version=3,
        geometry=dict(max_rows=int(max_rows), max_batch=int(max_batch), page_rows=64,
                      query_heads=query_heads, kv_heads=kv_heads, head_dim=128, block_tokens=128,
                      topk=16, mode=mode, softmax_scale=128 ** -0.5,
                      record_bytes=record_bytes,
                      **(dict(scale_offset=64 * kv_heads * 128, scale_stride=record_bytes - kv_heads * 128)
                         if legacy else dict(kv_format=kv_format, value_record_bytes=value_bytes)),
                      **bms_geometry,
                      **rht_geometry,
                      **({"live_rows": True} if live_rows else {})), doc=__doc__)
