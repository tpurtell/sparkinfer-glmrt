"""Qwen 3.8 Flash Next / Qwen4 35B: the compact index cache.

``qwen4_attn_post`` keeps every token's raw index key (256 bytes per token and full-attention
layer), which only the row completing a 4-token block ever reads. ``qwen4_attn_post_c`` keeps the
pooled block keys and a tail of at most three raw keys per sequence and layer instead
(``IndexTailRows``, shared with GLM Flash). Query, gate, index query, K/V records and block keys
are ``qwen4_attn_post``'s bit for bit.

A step's raw keys are read from ``proj``, so the block keys need no second launch. With ``spec`` != 0 they also go to the layer's ``replay``
record and the tails stay as they were; ``qwen4_index_commit`` then advances every layer's tails by
the rows each sequence keeps.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64

from b12x.attention._shared.gqa_bms_rht128 import rotated_bms_base_format, rotated_bms_rotates_k
from b12x.attention._shared.gqa_int_cache import GQA_BMS_FORMATS
from b12x.attention._shared.kv_int_quant import KV_BMS_PAGE_VERSION
from b12x.attention._shared.rht128 import RHT_LAYOUT_VERSION

from ._common import QWEN38_FLASH_NEXT, AotProgram, Operand, Qwen4Geometry, Scalar, compile_program, qwen_core_name
from ._glmf_kernels import REPLAY_ROWS, TAIL_HEADER, GlmfIndexTailCommit, IndexTailRows
from ._live_rows import exit_thread, load_live_rows, with_live_rows
from ._qwen4_attention_kernels import Qwen4AttnPost
from .gqa_bms_seal import validate_launch_rows_stride, validate_staging_slot_stride

__all__ = ["compile_qwen4_attn_post_c_aot", "compile_qwen4_index_commit_aot", "index_tail_bytes"]


def index_tail_bytes(g: Qwen4Geometry = QWEN38_FLASH_NEXT) -> int:
    """Bytes of one sequence's raw-key tail in one full-attention layer."""
    return TAIL_HEADER + (g.index_block - 1) * 2 * g.index_head_dim


class _BlockKeys(IndexTailRows):
    """``Qwen4PoolKeys`` over the step's raw keys in ``proj`` and the sequences' tails, which then
    advance. One warp per row, four channels per lane; rows with a negative state slot do nothing.
    """

    def __init__(self, g: Qwen4Geometry, post: Qwen4AttnPost, max_rows: int):
        super().__init__(kpool=g.index_block, row_bytes=2 * g.index_head_dim, step_bytes=2 * g.attn_in_width,
                         threads=32, lane_step=4, part_step=1, max_rows=max_rows)
        self.post = post

    @cute.jit
    def _raw(self, address: Int64) -> cute.Tensor:
        return cute.make_tensor(cute.make_ptr(BFloat16, address, cute.AddressSpace.gmem, assumed_align=16),
                                cute.make_layout((self.row_elems,)))

    @cute.jit
    def row(self, token: Int64, lane: Int32, live: Int32, proj: cute.Pointer, positions: cute.Tensor,
            block_rope_positions: cute.Tensor, pool_slots: cute.Tensor, state_slots: cute.Tensor,
            seq_first: cute.Tensor, ik_norm: cute.Pointer, tails: cute.Pointer, replay: cute.Pointer,
            index_cache: cute.Pointer, spec: Int32):
        slot = Int64(state_slots[token])
        if slot >= Int64(0):
            pool = Int64(pool_slots[token])
            first = Int64(seq_first[token])
            start = Int64(positions[first])
            held = start % Int64(self.kpool)
            tail = Int64(tails.toint()) + slot * Int64(self.tail_bytes)
            step = Int64(proj.toint()) + Int64(2 * self.post.ik_off)
            if pool >= Int64(0):
                raw = cute.make_rmem_tensor(cute.make_layout((self.kpool, self.parts), stride=(self.parts, 1)), Float32)
                for t in cutlass.range_constexpr(self.kpool):
                    at = token - Int64(self.kpool - 1 - t)
                    address = step + at * Int64(self.step_bytes)
                    if at < first:
                        # Rows of the block before the step sit in the tail at their offset in the block.
                        address = tail + Int64(TAIL_HEADER + t * self.row_bytes)
                    values = self._raw(address)
                    for part in cutlass.range_constexpr(self.parts):
                        raw[t, part] = Float32(values[Int32(self.lane_step) * lane + Int32(part)])
                key = self._raw(Int64(index_cache.toint()) + pool * Int64(self.row_bytes))
                # Mean into the destination row first (BF16), then norm + RoPE in place (same warp).
                for part in cutlass.range_constexpr(self.parts):
                    total = (raw[0, part] + raw[1, part]) + (raw[2, part] + raw[3, part])
                    key[Int32(self.lane_step) * lane + Int32(part)] = (total * Float32(0.25)).to(BFloat16)
                cute.arch.sync_warp()
                self.post._head128(key, ik_norm, block_rope_positions[token, None], lane, key, True)
            if spec == Int32(0):
                self._advance(tail, step, seq_first, positions, token, first, start, held, live, lane)
            else:
                own = self._raw(step + token * Int64(self.step_bytes))
                record = self._raw(Int64(replay.toint()) + token * Int64(self.row_bytes))
                for part in cutlass.range_constexpr(self.parts):
                    d = Int32(self.lane_step) * lane + Int32(part)
                    record[d] = own[d]


class _Writer:
    """One launch of one warp per (row, item): ``Qwen4AttnPost``'s items without the raw key, then
    the row's block key and tail. The last item reads ``proj`` and its own sequence's tail only, so
    it needs nothing the others write."""

    def __init__(self, g: Qwen4Geometry, layout: str, max_rows: int):
        self.post = Qwen4AttnPost(g, layout, raw_keys=False)
        self.blocks = _BlockKeys(g, self.post, max_rows)

    @cute.jit
    def _launch(self, proj: cute.Pointer, q_norm: cute.Pointer, k_norm: cute.Pointer, iq_norm: cute.Pointer,
                ik_norm: cute.Pointer, rope_positions: cute.Pointer, block_rope_positions: cute.Pointer,
                positions: cute.Pointer, kv_slots: cute.Pointer, pool_slots: cute.Pointer, state_slots: cute.Pointer,
                seq_first: cute.Pointer, kv_cache: cute.Pointer, tails: cute.Pointer, replay: cute.Pointer,
                index_cache: cute.Pointer, query: cute.Pointer, gate: cute.Pointer, index_q: cute.Pointer,
                rows: Int32, spec: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None,
                staging: cute.Pointer | None = None, staging_slots: cute.Pointer | None = None,
                launch_rows: cute.Pointer | None = None, staging_slot_stride: Int64 | None = None,
                launch_rows_stride: Int64 | None = None, k_signs: cute.Pointer | None = None,
                v_signs: cute.Pointer | None = None):
        if rows > Int32(0):
            m = Int64(rows)
            self.kernel(
                proj, q_norm, k_norm, iq_norm, ik_norm, rope_positions,
                cute.make_tensor(block_rope_positions, cute.make_layout((m, 3), stride=(3, 1))),
                cute.make_tensor(positions, cute.make_layout((m,))), kv_slots,
                cute.make_tensor(pool_slots, cute.make_layout((m,))),
                cute.make_tensor(state_slots, cute.make_layout((m,))),
                cute.make_tensor(seq_first, cute.make_layout((m,))),
                kv_cache, tails, replay, index_cache, query, gate, index_q, rows, spec, live_rows_ptr, staging,
                staging_slots, launch_rows, staging_slot_stride, launch_rows_stride, k_signs, v_signs,
            ).launch(grid=(rows, self.post.items + 1, 1), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, proj: cute.Pointer, q_norm: cute.Pointer, k_norm: cute.Pointer, iq_norm: cute.Pointer,
               ik_norm: cute.Pointer, rope_positions: cute.Pointer, block_rope_positions: cute.Tensor,
               positions: cute.Tensor, kv_slots: cute.Pointer, pool_slots: cute.Tensor, state_slots: cute.Tensor,
               seq_first: cute.Tensor, kv_cache: cute.Pointer, tails: cute.Pointer, replay: cute.Pointer,
               index_cache: cute.Pointer, query: cute.Pointer, gate: cute.Pointer, index_q: cute.Pointer, rows: Int32,
               spec: Int32, live_rows_ptr: cute.Pointer | None = None, staging: cute.Pointer | None = None,
               staging_slots: cute.Pointer | None = None, launch_rows: cute.Pointer | None = None,
               staging_slot_stride: Int64 | None = None, launch_rows_stride: Int64 | None = None,
               k_signs: cute.Pointer | None = None, v_signs: cute.Pointer | None = None):
        if Int32(cute.arch.block_idx()[1]) < Int32(self.post.items):
            self.post._body(proj, q_norm, k_norm, iq_norm, ik_norm, rope_positions, kv_slots, kv_cache, None, query,
                            gate, index_q, staging=staging, staging_slots=staging_slots, launch_rows=launch_rows,
                            staging_slot_stride=staging_slot_stride, launch_rows_stride=launch_rows_stride,
                            rows=rows, live_rows_ptr=live_rows_ptr, rht_k_signs=k_signs, rht_v_signs=v_signs)
        else:
            token = Int64(cute.arch.block_idx()[0])
            live = rows
            if cutlass.const_expr(live_rows_ptr is not None):
                live = load_live_rows(rows, live_rows_ptr)
                if token >= Int64(live):
                    exit_thread()
            self.blocks.row(token, Int32(cute.arch.thread_idx()[0]), live, proj, positions, block_rope_positions,
                            pool_slots, state_slots, seq_first, ik_norm, tails, replay, index_cache, spec)


class _Plain(_Writer):
    @cute.jit
    def __call__(self, proj: cute.Pointer, q_norm: cute.Pointer, k_norm: cute.Pointer, iq_norm: cute.Pointer,
                 ik_norm: cute.Pointer, rope_positions: cute.Pointer, block_rope_positions: cute.Pointer,
                 positions: cute.Pointer, kv_slots: cute.Pointer, pool_slots: cute.Pointer, state_slots: cute.Pointer,
                 seq_first: cute.Pointer, kv_cache: cute.Pointer, tails: cute.Pointer, replay: cute.Pointer,
                 index_cache: cute.Pointer, query: cute.Pointer, gate: cute.Pointer, index_q: cute.Pointer,
                 rows: Int32, spec: Int32, stream: cuda.CUstream):
        self._launch(proj, q_norm, k_norm, iq_norm, ik_norm, rope_positions, block_rope_positions, positions, kv_slots,
                     pool_slots, state_slots, seq_first, kv_cache, tails, replay, index_cache, query, gate, index_q,
                     rows, spec, stream)


class _Live(_Writer):
    @cute.jit
    def __call__(self, proj: cute.Pointer, q_norm: cute.Pointer, k_norm: cute.Pointer, iq_norm: cute.Pointer,
                 ik_norm: cute.Pointer, rope_positions: cute.Pointer, block_rope_positions: cute.Pointer,
                 positions: cute.Pointer, kv_slots: cute.Pointer, pool_slots: cute.Pointer, state_slots: cute.Pointer,
                 seq_first: cute.Pointer, kv_cache: cute.Pointer, tails: cute.Pointer, replay: cute.Pointer,
                 index_cache: cute.Pointer, query: cute.Pointer, gate: cute.Pointer, index_q: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, spec: Int32, stream: cuda.CUstream):
        self._launch(proj, q_norm, k_norm, iq_norm, ik_norm, rope_positions, block_rope_positions, positions, kv_slots,
                     pool_slots, state_slots, seq_first, kv_cache, tails, replay, index_cache, query, gate, index_q,
                     rows, spec, stream, live_rows_ptr=live_rows_ptr)


class _Bms(_Writer):
    """BMS formats: the open page's staging rows and the prefill launch rows ride along."""

    @cute.jit
    def __call__(self, proj: cute.Pointer, q_norm: cute.Pointer, k_norm: cute.Pointer, iq_norm: cute.Pointer,
                 ik_norm: cute.Pointer, rope_positions: cute.Pointer, block_rope_positions: cute.Pointer,
                 positions: cute.Pointer, kv_slots: cute.Pointer, pool_slots: cute.Pointer, state_slots: cute.Pointer,
                 seq_first: cute.Pointer, kv_cache: cute.Pointer, tails: cute.Pointer, replay: cute.Pointer,
                 index_cache: cute.Pointer, query: cute.Pointer, gate: cute.Pointer, index_q: cute.Pointer,
                 staging: cute.Pointer, staging_slots: cute.Pointer, launch_rows: cute.Pointer, rows: Int32,
                 spec: Int32, staging_slot_stride: Int64, launch_rows_stride: Int64, stream: cuda.CUstream):
        self._launch(proj, q_norm, k_norm, iq_norm, ik_norm, rope_positions, block_rope_positions, positions, kv_slots,
                     pool_slots, state_slots, seq_first, kv_cache, tails, replay, index_cache, query, gate, index_q,
                     rows, spec, stream, staging=staging, staging_slots=staging_slots, launch_rows=launch_rows,
                     staging_slot_stride=staging_slot_stride, launch_rows_stride=launch_rows_stride)


class _Rotated(_Writer):
    """``i4mr``: BMS with rotated queries, keys and values."""

    @cute.jit
    def __call__(self, proj: cute.Pointer, q_norm: cute.Pointer, k_norm: cute.Pointer, iq_norm: cute.Pointer,
                 ik_norm: cute.Pointer, rope_positions: cute.Pointer, block_rope_positions: cute.Pointer,
                 positions: cute.Pointer, kv_slots: cute.Pointer, pool_slots: cute.Pointer, state_slots: cute.Pointer,
                 seq_first: cute.Pointer, kv_cache: cute.Pointer, tails: cute.Pointer, replay: cute.Pointer,
                 index_cache: cute.Pointer, query: cute.Pointer, gate: cute.Pointer, index_q: cute.Pointer,
                 staging: cute.Pointer, staging_slots: cute.Pointer, launch_rows: cute.Pointer,
                 k_signs: cute.Pointer, v_signs: cute.Pointer, rows: Int32, spec: Int32, staging_slot_stride: Int64,
                 launch_rows_stride: Int64, stream: cuda.CUstream):
        self._launch(proj, q_norm, k_norm, iq_norm, ik_norm, rope_positions, block_rope_positions, positions, kv_slots,
                     pool_slots, state_slots, seq_first, kv_cache, tails, replay, index_cache, query, gate, index_q,
                     rows, spec, stream, staging=staging, staging_slots=staging_slots, launch_rows=launch_rows,
                     staging_slot_stride=staging_slot_stride, launch_rows_stride=launch_rows_stride,
                     k_signs=k_signs, v_signs=v_signs)


def compile_qwen4_attn_post_c_aot(g: Qwen4Geometry = QWEN38_FLASH_NEXT, *, max_rows: int, kv_format: str = "bf16",
                                  live_rows: bool = False) -> AotProgram:
    """``qwen4_attn_post`` over the compact index cache (module docstring).

    Operands are ``qwen4_attn_post``'s without ``token_keys``, plus ``positions`` i64 [rows],
    ``state_slots`` i32 [rows] (the sequence's state slot, which indexes its tail; negative: a
    padded row), ``seq_first`` i32 [rows] (first step row of the row's sequence; its rows are
    contiguous and in position order), ``tails`` u8 [slots,784] inout (this layer's: i32 count, 12
    zero bytes, then the open block's raw keys, zero past the count) and ``replay`` bf16
    [replay_rows,128] out (this layer's record; ``spec`` needs rows <= replay_rows).

    ``kv_format``: every format of ``qwen4_attn_post`` and the rotated ``i4mr``. ``live_rows``: BMS
    pages stay exact-row.
    """
    max_rows = int(max_rows)
    if max_rows <= 0:
        raise ValueError("max_rows must be positive")
    rotated = kv_format == "i4mr"
    base_format = rotated_bms_base_format(kv_format, g.head_dim, g.head_dim) if rotated else kv_format
    bms = base_format in GQA_BMS_FORMATS
    if rotated and not rotated_bms_rotates_k(kv_format):
        raise ValueError("i4mr rotates its keys")
    if bms and live_rows:
        raise ValueError(f"{kv_format!r} pages are exact-row; live_rows is not supported")
    launch = (_Rotated if rotated else _Bms if bms else _Live if live_rows else _Plain)(g, base_format, max_rows)
    post = launch.post
    d, i, page_stride = g.head_dim, g.index_head_dim, post.page_stride_bytes
    operands = [
        Operand("proj", torch.bfloat16, f"[rows,{g.attn_in_width}]"),
        Operand("q_norm", torch.bfloat16, f"[{d}]"),
        Operand("k_norm", torch.bfloat16, f"[{d}]"),
        Operand("iq_norm", torch.bfloat16, f"[{i}]"),
        Operand("ik_norm", torch.bfloat16, f"[{i}]"),
        Operand("rope_positions", torch.int32, "[rows,3]", align=4),
        Operand("block_rope_positions", torch.int32, "[rows,3]", align=4),
        Operand("positions", torch.int64, "[rows]", align=8),
        Operand("kv_slots", torch.int64, "[rows]", align=8),
        Operand("pool_slots", torch.int64, "[rows]", align=8),
        Operand("state_slots", torch.int32, "[rows]", align=4),
        Operand("seq_first", torch.int32, "[rows]", align=4),
        Operand("kv_cache", torch.uint8, f"[pages,{page_stride}]", "inout"),
        Operand("tails", torch.uint8, f"[slots,{index_tail_bytes(g)}]", "inout"),
        Operand("replay", torch.bfloat16, f"[replay_rows,{i}]", "out"),
        Operand("index_cache", torch.bfloat16, f"[pool_slots,{i}]", "inout"),
        Operand("query", torch.bfloat16, f"[rows,{g.heads},{d}]", "out"),
        Operand("gate", torch.bfloat16, f"[rows,{g.heads * d}]", "out"),
        Operand("index_q", torch.bfloat16, f"[rows,{g.index_heads},{i}]", "out"),
    ]
    scalars = [Scalar("rows"), Scalar("spec")]
    geometry = {"hidden": g.hidden, "heads": g.heads, "kv_heads": g.kv_heads, "head_dim": d,
                "index_heads": g.index_heads, "rope_dim": g.rope_dim, "rope_theta": g.rope_theta,
                "mrope_section": [11, 11, 10], "record_bytes": post.record_bytes, "kv_format": kv_format,
                "page_rows": g.page_rows, "eps": g.norm_eps, "max_rows": max_rows,
                "tail_bytes": index_tail_bytes(g)}
    validate = None
    if bms:
        channels = post.bms_channels
        operands += [
            Operand("staging", torch.bfloat16, f"[staging_slots,{g.page_rows},{channels}]", "inout"),
            Operand("staging_slots", torch.int32, "[rows]", align=4),
            Operand("launch_rows", torch.bfloat16, f"[rows,{channels}]", "out"),
        ]
        scalars += [Scalar("staging_slot_stride", "int64"), Scalar("launch_rows_stride", "int64")]
        geometry |= {"kv_cache": kv_format, "bms_version": KV_BMS_PAGE_VERSION,
                     "kv_bms_page_version": KV_BMS_PAGE_VERSION, "header_bytes": post.page_layout.header_bytes,
                     "page_stride_bytes": page_stride, "staging_channels": channels,
                     "staging_row_bytes": channels * 2}

        def validate(vals):
            rows, _, slot_stride, launch_stride = vals
            if not 0 <= rows <= max_rows:
                raise ValueError("rows outside planned capacity")
            validate_staging_slot_stride(slot_stride)
            validate_launch_rows_stride(launch_stride, min_channels=channels)
    if rotated:
        operands += [Operand(name, torch.int32, f"[{d // 32}]", align=4) for name in ("k_signs", "v_signs")]
        geometry |= {"base_layout": base_format, "rht_layout_version": RHT_LAYOUT_VERSION}
    if live_rows:
        geometry["live_rows"] = True
    return compile_program(
        launch, name=qwen_core_name(g, "attn_post_c"),
        operands=with_live_rows(tuple(operands), live_rows), scalars=tuple(scalars),
        key=("index-tail-v1", max_rows, g, kv_format) + (("live_rows",) if live_rows else ()),
        geometry=geometry, validate_scalars=validate, doc=compile_qwen4_attn_post_c_aot.__doc__,
    )


class _IndexCommit:
    def __init__(self, g: Qwen4Geometry, replay_rows: int):
        self.tail = GlmfIndexTailCommit(kpool=g.index_block, replay_rows=replay_rows, row_bytes=2 * g.index_head_dim)

    @cute.jit
    def __call__(self, tails: cute.Pointer, replay: cute.Pointer, tables: cute.Pointer, sequences: Int32,
                 layers: Int32, slots: Int32, stream: cuda.CUstream):
        self.tail(tails, replay, tables, sequences, layers, slots, stream)


def compile_qwen4_index_commit_aot(g: Qwen4Geometry = QWEN38_FLASH_NEXT, *,
                                   replay_rows: int = REPLAY_ROWS) -> AotProgram:
    """After a speculative step of ``qwen4_attn_post_c``: every full-attention layer's tails advance
    by the rows each sequence keeps, as a plain step over those rows leaves them.

    ``tails`` u8 [layers,slots,784] and ``replay`` bf16 [layers,replay_rows,128] (the layers' pools
    back to back), ``tables`` i32 [3,sequences] as ``qwen4_gdn_commit``'s: state slot (negative:
    skip), first step row and accepted rows per sequence.
    """
    replay_rows = int(replay_rows)
    if replay_rows <= 0:
        raise ValueError("replay_rows must be positive")
    tail = index_tail_bytes(g)
    return compile_program(
        _IndexCommit(g, replay_rows), name=qwen_core_name(g, "index_commit"),
        operands=(Operand("tails", torch.uint8, f"[layers,slots,{tail}]", "inout"),
                  Operand("replay", torch.bfloat16, f"[layers,{replay_rows},{g.index_head_dim}]"),
                  Operand("tables", torch.int32, "[3,sequences]", align=4)),
        scalars=(Scalar("sequences"), Scalar("layers"), Scalar("slots")),
        key=("index-tail-v1", tail, replay_rows),
        geometry={"tail_bytes": tail, "replay_rows": replay_rows}, doc=compile_qwen4_index_commit_aot.__doc__,
    )
