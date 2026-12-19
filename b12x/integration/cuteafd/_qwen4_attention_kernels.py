"""CuTe DSL kernels composed into the Qwen 3.8 Flash Next (``qwen4_*``) attention programs.

Arithmetic follows transformers ``modeling_qwen4_exp`` rounding points: RMS
norms in FP32 times ``1 + w`` rounded once to BF16; RoPE on BF16 operands with
BF16 ``cos``/``sin`` (``bf16(bf16(x * c) + bf16(+-x' * s))``, NeoX halves of
the first ``rope_dim`` dims), ``cos``/``sin`` of ``inv_freq * position`` in
FP32 with the exact ``inv_freq`` table the reference builds; the QSA pooled
key is the FP32 mean of the 4 raw BF16 keys rounded to BF16, then its norm,
then RoPE at the block's first position.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32

from b12x._lib.intrinsics import (
    div_rn_f32,
    cvt_f32x4_to_e4m3x4,
    ld_global_v4_u32,
    pack_f32x2_to_bfloat2,
    st_global_v4_u32,
)
from b12x.attention._shared.gqa_int_cache import (
    GQA_ALL_INT_FORMATS,
    GQA_BMS_FORMATS,
    integer_bms_channels,
    integer_page_layout,
    integer_record_layout,
    store_bms_open_head_strided32,
    store_int_head_strided32,
    zero_record_pad,
)
from b12x.attention._shared.gqa_bms_rht128 import rht_bms_head_contig8
from b12x.attention._shared.kv_int_quant import (
    KV_BMS_SEAL_ROWS,
    is_bms_fmt,
    zero_bms_page_headers,
)
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo

from ._glm_kernels import _fp8_scale, _rsqrt, _warp_max, _warp_sum
from ._live_rows import exit_thread, load_live_rows

TOPK_THREADS = 512


def rope_inv_freq(rope_dim: int, theta: float) -> list[float]:
    """The reference's FP32 ``inv_freq`` (computed with torch on the CPU, as transformers does)."""
    inv = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, dtype=torch.int64).to(dtype=torch.float) / rope_dim))
    return [float(v) for v in inv.float().tolist()]


@cute.jit
def _bf16(value: Float32) -> Float32:
    """Round to BF16 (RNE) through the packing instruction: a plain truncf/extf pair may be folded away."""
    return _bf16_lo(pack_f32x2_to_bfloat2(value, value))


@cute.jit
def _sigmoid(x: Float32) -> Float32:
    return div_rn_f32(Float32(1.0), Float32(1.0) + cute.math.exp(-x, fastmath=False))


class _Rope:
    """``cos``/``sin`` (BF16-rounded) of frequency ``i`` at ``position``."""

    def __init__(self, rope_dim: int, theta: float):
        self.half = int(rope_dim) // 2
        self.inv = rope_inv_freq(rope_dim, theta)

    @cute.jit
    def cos_sin(self, i: Int32, position: Int64):
        inv = Float32(0.0)
        for k in cutlass.range_constexpr(self.half):
            if i == Int32(k):
                inv = Float32(self.inv[k])
        freq = inv * Float32(position)
        return _bf16(cute.math.cos(freq, fastmath=False)), _bf16(cute.math.sin(freq, fastmath=False))

    @cute.jit
    def apply(self, y: Float32, partner: Float32, dim: Int32, position: cute.Tensor) -> Float32:
        """RoPE of dim ``dim`` (``< 2 * half``) whose NeoX partner holds ``partner``."""
        pair = dim % Int32(self.half)
        axis = Int32(0)
        # Qwen's recomposition_frequencies, mrope_section [11, 11, 10].
        if pair % Int32(3) == Int32(1) and pair < Int32(33):
            axis = Int32(1)
        elif pair % Int32(3) == Int32(2) and pair < Int32(30):
            axis = Int32(2)
        c, s = self.cos_sin(pair, Int64(position[axis]))
        rotated = partner * s
        if dim < Int32(self.half):
            rotated = -rotated
        return _bf16(_bf16(y * c) + _bf16(rotated))


class Qwen4AttnPost:
    """Everything after the in-projection of one full-attention layer.

    ``proj`` BF16 ``[rows, P]`` = ``[q/gate per head (24 x 512); k (2 x 256); v
    (2 x 256); index q (4 x 128); raw index key (128)]``. One warp per
    (row, item): items ``0..23`` query heads (``q_norm`` + RoPE -> ``query``,
    the gate half copied to ``gate``), ``24..25`` KV heads (``k_norm`` + RoPE
    -> K, V copied; record ``[K 2x256 | V 2x256]`` BF16 at ``kv_slots[row]``),
    ``26..29`` index query heads (``iq_norm`` + RoPE -> ``index_q``), ``30``
    the raw index key -> ``token_keys[kv_slots[row]]``. Negative slots skip
    the cache writes. ``raw_keys=False`` drops item ``30`` (``token_keys`` None):
    ``qwen4_index_tail`` reads the step's raw keys from ``proj``.

    BMS contract (``kv_format in ("i4m", "i8:i4m")``):
    - **Page-crossing staging precondition (RFC #402 / Review #1152 I1):**
      within a single launch, all rows sharing a non-negative
      ``staging_slots[row] == s`` MUST belong to the same 64-token physical
      page (``kv_slots[row] // 64``). If a decode, verify, cold-replay, or
      mid-page-resume chunk crosses a 64-token page boundary, the runtime MUST
      split the chunk at the page boundary and seal page ``N`` before writing
      rows of page ``N + 1`` into staging slot ``s``; otherwise rows ``0..k``
      of page ``N + 1`` overwrite page ``N``'s staged rows prior to sealing.
    - **Prefill launch-rows Option (a) contract (``BmsLaunchRows``, Review
      #1152 I2):** persistent open-page ``staging`` stays strictly one page per
      request (``[max_seqs, num_bms_layers, 64, C]``). Complete interior prefill
      pages set ``staging_slots[row] == -1`` (skipping persistent ``staging``)
      and rely on ``launch_rows`` (``bf16[rows, C]``, enabled when
      ``launch_rows_stride > 0``), which receives linear post-RoPE BF16
      ``[K | V]`` (``i4m``) or ``[V]`` (``i8:i4m``) for sealing via
      ``compile_gqa_bms_seal_from_launch_rows_aot``. Decode passes
      ``launch_rows_stride == 0`` to skip ``launch_rows`` writes with zero
      dereference.
    """

    def __init__(self, g, kv_format: str = "bf16", indexed: bool = True, raw_keys: bool = True):
        self.g = g
        self.kv_format = kv_format
        self.record_bytes = g.kv_record_bytes(kv_format)
        # FP8 records past the heads' bytes and scales (one KV head only): zeroed by the writer.
        self.fp8_pad_words = (self.record_bytes - 2 * g.kv_heads * (g.head_dim + 4)) // 4 if kv_format == "fp8" else 0
        self.is_bms = kv_format in GQA_BMS_FORMATS
        self.int_layout = (integer_record_layout(g.kv_heads, g.head_dim, g.head_dim, kv_format)
                           if kv_format in GQA_ALL_INT_FORMATS else None)
        if self.is_bms:
            if g.page_rows != KV_BMS_SEAL_ROWS:
                raise ValueError(
                    f"Qwen4AttnPost BMS kv_format {kv_format!r} requires page_rows == {KV_BMS_SEAL_ROWS}, "
                    f"got {g.page_rows}"
                )
            self.page_layout = integer_page_layout(
                g.kv_heads, g.head_dim, g.head_dim, kv_format, page_rows=g.page_rows
            )
            self.page_stride_bytes = self.page_layout.page_stride_bytes
            self.k_is_bms = is_bms_fmt(self.int_layout.k_fmt)
            self.v_is_bms = is_bms_fmt(self.int_layout.v_fmt)
            self.bms_channels = integer_bms_channels(self.int_layout)
            self.k_stage_bytes = (g.kv_heads * g.head_dim * 2) if self.k_is_bms else 0
            self.stage_row_bytes = self.bms_channels * 2
        else:
            self.page_layout = None
            self.page_stride_bytes = g.page_rows * self.record_bytes
            self.k_is_bms = False
            self.v_is_bms = False
            self.bms_channels = 0
            self.k_stage_bytes = 0
            self.stage_row_bytes = 0
        self.heads, self.kv_heads, self.d = g.heads, g.kv_heads, g.head_dim
        self.ih, self.id = (g.index_heads, g.index_head_dim) if indexed else (0, 128)
        self.width = g.attn_in_width
        self.k_off = 2 * self.heads * self.d
        self.v_off = self.k_off + self.kv_heads * self.d
        self.iq_off = self.v_off + self.kv_heads * self.d
        self.ik_off = self.iq_off + self.ih * self.id
        self.items = self.heads + self.kv_heads + (self.ih + int(raw_keys) if indexed else 0)
        self.eps = float(g.norm_eps)
        self.rope = _Rope(g.rope_dim, g.rope_theta)
        if self.d != 256 or self.id != 128 or g.rope_dim != 64:
            raise ValueError("Qwen4AttnPost is built for 256-wide heads, 128-wide index heads and 64 RoPE dims")

    @cute.jit
    def _launch(self, proj: cute.Pointer, q_norm: cute.Pointer, k_norm: cute.Pointer, iq_norm: cute.Pointer,
                ik_norm: cute.Pointer, rope_positions: cute.Pointer, kv_slots: cute.Pointer, kv_cache: cute.Pointer,
                token_keys: cute.Pointer, query: cute.Pointer, gate: cute.Pointer, index_q: cute.Pointer,
                rows: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None,
                staging: cute.Pointer | None = None, staging_slots: cute.Pointer | None = None,
                launch_rows: cute.Pointer | None = None, staging_slot_stride: Int64 | None = None,
                launch_rows_stride: Int64 | None = None):
        if cutlass.const_expr(self.is_bms):
            if cutlass.const_expr(
                staging is None
                or staging_slots is None
                or launch_rows is None
                or staging_slot_stride is None
                or launch_rows_stride is None
            ):
                raise ValueError(
                    f"Qwen4AttnPost BMS kv_format {self.kv_format!r} requires staging, "
                    "staging_slots, launch_rows, staging_slot_stride, and launch_rows_stride"
                )
            if rows > Int32(0):
                if cutlass.const_expr(live_rows_ptr is None):
                    self.bms_kernel(
                        proj, q_norm, k_norm, iq_norm, ik_norm, rope_positions, kv_slots, kv_cache,
                        token_keys, query, gate, index_q, staging, staging_slots, launch_rows,
                        staging_slot_stride, launch_rows_stride,
                    ).launch(grid=(rows, self.items, 1), block=(32, 1, 1), stream=stream)
                else:
                    self.bms_kernel(
                        proj, q_norm, k_norm, iq_norm, ik_norm, rope_positions, kv_slots, kv_cache,
                        token_keys, query, gate, index_q, staging, staging_slots, launch_rows,
                        staging_slot_stride, launch_rows_stride, rows, live_rows_ptr,
                    ).launch(grid=(rows, self.items, 1), block=(32, 1, 1), stream=stream)
        else:
            if cutlass.const_expr(
                staging is not None
                or staging_slots is not None
                or launch_rows is not None
                or staging_slot_stride is not None
                or launch_rows_stride is not None
            ):
                raise ValueError(
                    f"non-BMS kv_format {self.kv_format!r} does not accept staging or launch_rows operands"
                )
            if cutlass.const_expr(live_rows_ptr is None):
                self.kernel(proj, q_norm, k_norm, iq_norm, ik_norm, rope_positions, kv_slots, kv_cache, token_keys, query,
                            gate, index_q).launch(grid=(rows, self.items, 1), block=(32, 1, 1), stream=stream)
            else:
                self.kernel(proj, q_norm, k_norm, iq_norm, ik_norm, rope_positions, kv_slots, kv_cache, token_keys, query,
                            gate, index_q, rows, live_rows_ptr).launch(
                    grid=(rows, self.items, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, proj: cute.Pointer, q_norm: cute.Pointer, k_norm: cute.Pointer, iq_norm: cute.Pointer,
                 ik_norm: cute.Pointer, rope_positions: cute.Pointer, kv_slots: cute.Pointer, kv_cache: cute.Pointer,
                 token_keys: cute.Pointer, query: cute.Pointer, gate: cute.Pointer, index_q: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(proj, q_norm, k_norm, iq_norm, ik_norm, rope_positions, kv_slots, kv_cache, token_keys, query,
                     gate, index_q, rows, stream)

    @cute.jit
    def _load8(self, address: Int64, values: cute.Tensor):
        words = ld_global_v4_u32(address)
        for i in cutlass.range_constexpr(4):
            values[2 * i] = _bf16_lo(words[i])
            values[2 * i + 1] = _bf16_hi(words[i])

    @cute.jit
    def _store8(self, address: Int64, values: cute.Tensor):
        st_global_v4_u32(address, pack_f32x2_to_bfloat2(values[0], values[1]),
                         pack_f32x2_to_bfloat2(values[2], values[3]),
                         pack_f32x2_to_bfloat2(values[4], values[5]),
                         pack_f32x2_to_bfloat2(values[6], values[7]))

    @cute.jit
    def _store_fp8_head(self, out: Int64, scale_out: Int64, lane: Int32, values: cute.Tensor):
        amax = Float32(0.0)
        for j in cutlass.range_constexpr(8):
            amax = cutlass.max(amax, cute.math.abs(values[j]))
        scale = _fp8_scale(_warp_max(amax))
        if lane == Int32(0):
            scales = cute.make_tensor(cute.make_ptr(Float32, scale_out, cute.AddressSpace.gmem,
                                                   assumed_align=4), cute.make_layout((1,)))
            scales[0] = scale
        inverse = div_rn_f32(Float32(1.0), scale)
        words = cute.make_tensor(cute.make_ptr(Uint32, out, cute.AddressSpace.gmem, assumed_align=4),
                                 cute.make_layout((64,)))
        for j in cutlass.range_constexpr(2):
            words[lane * Int32(2) + Int32(j)] = cvt_f32x4_to_e4m3x4(
                values[j * 4] * inverse, values[j * 4 + 1] * inverse,
                values[j * 4 + 2] * inverse, values[j * 4 + 3] * inverse)

    @cute.jit
    def _store_int_head(self, record: Int64, head: Int32, lane: Int32, values: cute.Tensor,
                        is_k: cutlass.Constexpr):
        # Transpose norm/RoPE lane layout (8*l+j) into K1 layout (l+32*j).
        vals = cute.make_rmem_tensor(cute.make_layout((8,)), Float32)
        for j in cutlass.range_constexpr(8):
            source = lane // Int32(8) + Int32(4*j)
            value = Float32(0)
            for i in cutlass.range_constexpr(8):
                candidate = cute.arch.shuffle_sync(values[i], source)
                if lane % Int32(8) == Int32(i):
                    value = candidate
            vals[j] = _bf16(value)
        if cutlass.const_expr(self.is_bms):
            store_bms_open_head_strided32(vals, record, head, lane, self.int_layout, is_k)
        else:
            store_int_head_strided32(vals, record, head, lane, self.int_layout, is_k)

    @cute.jit
    def _head256(self, src: Int64, weight: cute.Pointer, position: cute.Tensor, lane: Int32, out: Int64,
                 scale_out: Int64 = Int64(0), fp8: cutlass.Constexpr = False,
                 integer: cutlass.Constexpr = False, head: Int32 = Int32(0),
                 bms_stage_out: Int64 | None = None, bms_stage_valid=None,
                 bms_launch_out: Int64 | None = None, bms_launch_valid=None,
                 rht_signs: cute.Pointer | None = None):
        """Norm (1 + w) + RoPE of one 256-wide head at ``src``; lane owns dims 8l..8l+7."""
        x = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), Float32)
        self._load8(src + Int64(lane) * Int64(16), x)
        square = Float32(0.0)
        for j in cutlass.range_constexpr(8):
            square = square + x[j] * x[j]
        inv = _rsqrt(_warp_sum(square) / Float32(256.0) + Float32(self.eps))
        w = cute.make_tensor(weight, cute.make_layout((256,)))
        for j in cutlass.range_constexpr(8):
            x[j] = _bf16((x[j] * inv) * (Float32(1.0) + Float32(w[Int32(8) * lane + Int32(j)])))
        for j in cutlass.range_constexpr(8):
            partner = cute.arch.shuffle_sync_bfly(x[j], offset=4)
            dim = Int32(8) * lane + Int32(j)
            if lane < Int32(8):
                x[j] = self.rope.apply(x[j], partner, dim, position)
        if cutlass.const_expr(rht_signs is not None):
            rht_bms_head_contig8(x, Int64(rht_signs.toint()), lane)
            for j in cutlass.range_constexpr(8):
                x[j] = _bf16(x[j])
        if cutlass.const_expr(bms_stage_out is not None):
            if bms_stage_valid:
                self._store8(bms_stage_out + Int64(lane) * Int64(16), x)
        if cutlass.const_expr(bms_launch_out is not None):
            if bms_launch_valid:
                self._store8(bms_launch_out + Int64(lane) * Int64(16), x)
        if cutlass.const_expr(integer):
            self._store_int_head(out, head, lane, x, True)
        elif cutlass.const_expr(fp8):
            self._store_fp8_head(out, scale_out, lane, x)
        else:
            self._store8(out + Int64(lane) * Int64(16), x)

    @cute.jit
    def _head128(self, src: cute.Tensor, weight: cute.Pointer, position: cute.Tensor, lane: Int32, out: cute.Tensor,
                 rope: cutlass.Constexpr):
        """Norm (1 + w) (+ RoPE) of one 128-wide head; lane owns dims 4l..4l+3."""
        x = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Float32)
        for j in cutlass.range_constexpr(4):
            x[j] = Float32(src[Int32(4) * lane + Int32(j)])
        square = Float32(0.0)
        for j in cutlass.range_constexpr(4):
            square = square + x[j] * x[j]
        inv = _rsqrt(_warp_sum(square) / Float32(128.0) + Float32(self.eps))
        w = cute.make_tensor(weight, cute.make_layout((128,)))
        for j in cutlass.range_constexpr(4):
            x[j] = _bf16((x[j] * inv) * (Float32(1.0) + Float32(w[Int32(4) * lane + Int32(j)])))
        if cutlass.const_expr(rope):
            for j in cutlass.range_constexpr(4):
                partner = cute.arch.shuffle_sync_bfly(x[j], offset=8)
                dim = Int32(4) * lane + Int32(j)
                if lane < Int32(16):
                    x[j] = self.rope.apply(x[j], partner, dim, position)
        for j in cutlass.range_constexpr(4):
            out[Int32(4) * lane + Int32(j)] = x[j].to(BFloat16)

    @cute.jit
    def _body(self, proj: cute.Pointer, q_norm: cute.Pointer, k_norm: cute.Pointer, iq_norm: cute.Pointer,
              ik_norm: cute.Pointer, rope_positions: cute.Pointer, kv_slots: cute.Pointer, kv_cache: cute.Pointer,
              token_keys: cute.Pointer, query: cute.Pointer, gate: cute.Pointer, index_q: cute.Pointer,
              staging: cute.Pointer | None = None, staging_slots: cute.Pointer | None = None,
              launch_rows: cute.Pointer | None = None, staging_slot_stride: Int64 | None = None,
              launch_rows_stride: Int64 | None = None,
              rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None,
              rht_k_signs: cute.Pointer | None = None, rht_v_signs: cute.Pointer | None = None):
        if cutlass.const_expr((rht_k_signs is not None or rht_v_signs is not None) and not self.is_bms):
            raise ValueError("RHT sign tables require a BMS producer")
        if cutlass.const_expr(rht_k_signs is not None and not self.k_is_bms):
            raise ValueError("RHT K sign table requires BMS keys (i4mr)")
        if cutlass.const_expr(rht_v_signs is not None and not self.v_is_bms):
            raise ValueError("RHT V sign table requires BMS values")
        if cutlass.const_expr(self.k_is_bms and ((rht_k_signs is None) != (rht_v_signs is None))):
            raise ValueError("RHT i4mr requires both K and V sign tables")
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if row >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        item = Int32(cute.arch.block_idx()[1])
        lane = Int32(cute.arch.thread_idx()[0])
        pos = cute.make_tensor(rope_positions, cute.make_layout((row + Int64(1), 3), stride=(3, 1)))
        slots = cute.make_tensor(kv_slots, cute.make_layout((row + Int64(1),)))
        position = pos[row, None]
        slot = Int64(slots[row])
        base = Int64(proj.toint()) + row * Int64(self.width * 2)
        if item < Int32(self.heads):
            h = Int64(item)
            self._head256(base + h * Int64(2 * self.d * 2), q_norm, position, lane,
                          Int64(query.toint()) + (row * Int64(self.heads) + h) * Int64(self.d * 2),
                          rht_signs=rht_k_signs)
            g = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), Float32)
            self._load8(base + h * Int64(2 * self.d * 2) + Int64(self.d * 2) + Int64(lane) * Int64(16), g)
            self._store8(Int64(gate.toint()) + (row * Int64(self.heads) + h) * Int64(self.d * 2)
                         + Int64(lane) * Int64(16), g)
        elif item < Int32(self.heads + self.kv_heads):
            kh = Int64(item - Int32(self.heads))
            if slot >= Int64(0):
                if cutlass.const_expr(self.is_bms):
                    page_id = slot // Int64(KV_BMS_SEAL_ROWS)
                    in_page = slot - page_id * Int64(KV_BMS_SEAL_ROWS)
                    page_base = Int64(kv_cache.toint()) + page_id * Int64(self.page_stride_bytes)
                    record = page_base + in_page * Int64(self.record_bytes)
                    stage_slot = Int64(
                        cute.make_tensor(staging_slots, cute.make_layout((row + Int64(1),)))[row]
                    )
                    stage_valid = stage_slot >= Int64(0)
                    stage_row = (
                        Int64(staging.toint())
                        + stage_slot * (staging_slot_stride * Int64(2))
                        + in_page * Int64(self.stage_row_bytes)
                    )
                    launch_valid = launch_rows_stride > Int64(0)
                    launch_row = (
                        Int64(launch_rows.toint())
                        + row * (launch_rows_stride * Int64(2))
                    )
                    v_words = ld_global_v4_u32(
                        base + Int64(self.v_off * 2) + kh * Int64(self.d * 2) + Int64(lane) * Int64(16)
                    )
                    v = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), Float32)
                    for i in cutlass.range_constexpr(4):
                        v[2 * i] = _bf16_lo(v_words[i])
                        v[2 * i + 1] = _bf16_hi(v_words[i])
                    if cutlass.const_expr(rht_v_signs is not None):
                        rht_bms_head_contig8(v, Int64(rht_v_signs.toint()), lane)
                        for j in cutlass.range_constexpr(8):
                            v[j] = _bf16(v[j])
                    if cutlass.const_expr(self.k_is_bms):
                        self._head256(
                            base + Int64(self.k_off * 2) + kh * Int64(self.d * 2),
                            k_norm,
                            position,
                            lane,
                            record,
                            integer=True,
                            head=Int32(kh),
                            bms_stage_out=stage_row + kh * Int64(self.d * 2),
                            bms_stage_valid=stage_valid,
                            bms_launch_out=launch_row + kh * Int64(self.d * 2),
                            bms_launch_valid=launch_valid,
                            rht_signs=rht_k_signs,
                        )
                    else:
                        self._head256(
                            base + Int64(self.k_off * 2) + kh * Int64(self.d * 2),
                            k_norm,
                            position,
                            lane,
                            record,
                            integer=True,
                            head=Int32(kh),
                            rht_signs=rht_k_signs,
                        )
                    if cutlass.const_expr(self.v_is_bms):
                        if stage_valid:
                            v_stage_head = stage_row + Int64(self.k_stage_bytes) + kh * Int64(self.d * 2)
                            if cutlass.const_expr(rht_v_signs is not None):
                                self._store8(v_stage_head + Int64(lane) * Int64(16), v)
                            else:
                                st_global_v4_u32(
                                    v_stage_head + Int64(lane) * Int64(16),
                                    v_words[0],
                                    v_words[1],
                                    v_words[2],
                                    v_words[3],
                                )
                        if launch_valid:
                            v_launch_head = launch_row + Int64(self.k_stage_bytes) + kh * Int64(self.d * 2)
                            if cutlass.const_expr(rht_v_signs is not None):
                                self._store8(v_launch_head + Int64(lane) * Int64(16), v)
                            else:
                                st_global_v4_u32(
                                    v_launch_head + Int64(lane) * Int64(16),
                                    v_words[0],
                                    v_words[1],
                                    v_words[2],
                                    v_words[3],
                                )
                    self._store_int_head(record, Int32(kh), lane, v, False)
                    if kh == Int64(0):
                        zero_record_pad(record, lane, self.int_layout)
                        if in_page == Int64(0):
                            zero_bms_page_headers(
                                page_base,
                                self.page_layout.headers_offset,
                                self.page_layout.headers_per_page * self.page_layout.header_bytes,
                                lane,
                                32,
                            )
                else:
                    record = Int64(kv_cache.toint()) + slot * Int64(self.record_bytes)
                    v = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), Float32)
                    self._load8(base + Int64(self.v_off * 2) + kh * Int64(self.d * 2) + Int64(lane) * Int64(16), v)
                    if cutlass.const_expr(self.int_layout is not None):
                        self._head256(base + Int64(self.k_off * 2) + kh * Int64(self.d * 2), k_norm,
                                      position, lane, record, integer=True, head=Int32(kh))
                        self._store_int_head(record, Int32(kh), lane, v, False)
                        if kh == Int64(0):
                            zero_record_pad(record, lane, self.int_layout)
                    elif cutlass.const_expr(self.kv_format == "fp8"):
                        scales = record + Int64(2 * self.kv_heads * self.d)
                        self._head256(base + Int64(self.k_off * 2) + kh * Int64(self.d * 2), k_norm,
                                      position, lane, record + kh * Int64(self.d), scales + kh * Int64(4), True)
                        self._store_fp8_head(record + Int64(self.kv_heads * self.d) + kh * Int64(self.d),
                                             scales + Int64(self.kv_heads * 4) + kh * Int64(4), lane, v)
                        if cutlass.const_expr(self.fp8_pad_words > 0):
                            # One KV head's record (520 bytes) is padded to 528: zero the pad, so every
                            # byte of a record is defined (prefix snapshots and checks compare bytes).
                            if kh == Int64(0) and lane < Int32(self.fp8_pad_words):
                                pad = cute.make_tensor(
                                    cute.make_ptr(Uint32, record + Int64(self.record_bytes - 4 * self.fp8_pad_words),
                                                  cute.AddressSpace.gmem, assumed_align=4),
                                    cute.make_layout((self.fp8_pad_words,)))
                                pad[lane] = Uint32(0)
                    else:
                        self._head256(base + Int64(self.k_off * 2) + kh * Int64(self.d * 2), k_norm, position, lane,
                                      record + kh * Int64(self.d * 2))
                        self._store8(record + Int64(self.kv_heads * self.d * 2) + kh * Int64(self.d * 2)
                                     + Int64(lane) * Int64(16), v)
        elif item < Int32(self.heads + self.kv_heads + self.ih):
            ih = Int64(item - Int32(self.heads + self.kv_heads))
            src = cute.make_tensor(
                cute.make_ptr(BFloat16, base + Int64(self.iq_off * 2) + ih * Int64(self.id * 2),
                              cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((self.id,)))
            out = cute.make_tensor(
                cute.make_ptr(BFloat16, Int64(index_q.toint()) + (row * Int64(self.ih) + ih) * Int64(self.id * 2),
                              cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((self.id,)))
            self._head128(src, iq_norm, position, lane, out, True)
        elif cutlass.const_expr(token_keys is not None):
            if slot >= Int64(0):
                src = cute.make_tensor(
                    cute.make_ptr(BFloat16, base + Int64(self.ik_off * 2), cute.AddressSpace.gmem, assumed_align=16),
                    cute.make_layout((self.id,)))
                out = cute.make_tensor(
                    cute.make_ptr(BFloat16, Int64(token_keys.toint()) + slot * Int64(self.id * 2),
                                  cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((self.id,)))
                for j in cutlass.range_constexpr(4):
                    out[Int32(4) * lane + Int32(j)] = src[Int32(4) * lane + Int32(j)]

    @cute.kernel
    def kernel(self, proj: cute.Pointer, q_norm: cute.Pointer, k_norm: cute.Pointer, iq_norm: cute.Pointer,
               ik_norm: cute.Pointer, rope_positions: cute.Pointer, kv_slots: cute.Pointer, kv_cache: cute.Pointer,
               token_keys: cute.Pointer, query: cute.Pointer, gate: cute.Pointer, index_q: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        self._body(proj, q_norm, k_norm, iq_norm, ik_norm, rope_positions, kv_slots, kv_cache,
                   token_keys, query, gate, index_q, rows=rows, live_rows_ptr=live_rows_ptr)

    @cute.kernel
    def bms_kernel(self, proj: cute.Pointer, q_norm: cute.Pointer, k_norm: cute.Pointer, iq_norm: cute.Pointer,
                   ik_norm: cute.Pointer, rope_positions: cute.Pointer, kv_slots: cute.Pointer,
                   kv_cache: cute.Pointer, token_keys: cute.Pointer, query: cute.Pointer, gate: cute.Pointer,
                   index_q: cute.Pointer, staging: cute.Pointer, staging_slots: cute.Pointer,
                   launch_rows: cute.Pointer, staging_slot_stride: Int64, launch_rows_stride: Int64,
                   rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        self._body(proj, q_norm, k_norm, iq_norm, ik_norm, rope_positions, kv_slots, kv_cache,
                   token_keys, query, gate, index_q, staging=staging, staging_slots=staging_slots,
                   launch_rows=launch_rows, staging_slot_stride=staging_slot_stride,
                   launch_rows_stride=launch_rows_stride, rows=rows, live_rows_ptr=live_rows_ptr)


class Qwen4PoolKeys:
    """QSA block key of every 4-token block a row completes (``pool_slots[row] >= 0``).

    Raw keys of the block's tokens sit at ``token_keys[kv_slots[row] - 3 ..
    kv_slots[row]]`` (a block never crosses a 64-row page). ``key =
    rope(ik_norm(bf16(mean_fp32(raw))), block_rope_positions[row])`` into
    ``index_cache[pool_slots[row]]``. One warp per row.
    """

    def __init__(self, g):
        self.g = g
        self.eps = float(g.norm_eps)
        self.rope = _Rope(g.rope_dim, g.rope_theta)
        self.post = Qwen4AttnPost(g)

    @cute.jit
    def _launch(self, block_rope_positions: cute.Pointer, kv_slots: cute.Pointer, pool_slots: cute.Pointer,
                ik_norm: cute.Pointer, token_keys: cute.Pointer, index_cache: cute.Pointer, rows: Int32,
                stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(block_rope_positions, kv_slots, pool_slots, ik_norm, token_keys, index_cache).launch(
                grid=(rows, 1, 1), block=(32, 1, 1), stream=stream)
        else:
            self.kernel(block_rope_positions, kv_slots, pool_slots, ik_norm, token_keys, index_cache,
                        rows, live_rows_ptr).launch(grid=(rows, 1, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, block_rope_positions: cute.Pointer, kv_slots: cute.Pointer, pool_slots: cute.Pointer,
                 ik_norm: cute.Pointer, token_keys: cute.Pointer, index_cache: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self._launch(block_rope_positions, kv_slots, pool_slots, ik_norm, token_keys, index_cache, rows, stream)

    @cute.kernel
    def kernel(self, block_rope_positions: cute.Pointer, kv_slots: cute.Pointer, pool_slots: cute.Pointer,
               ik_norm: cute.Pointer, token_keys: cute.Pointer, index_cache: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if row >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        lane = Int32(cute.arch.thread_idx()[0])
        pool = Int64(cute.make_tensor(pool_slots, cute.make_layout((row + Int64(1),)))[row])
        if pool >= Int64(0):
            slot = Int64(cute.make_tensor(kv_slots, cute.make_layout((row + Int64(1),)))[row])
            position = cute.make_tensor(block_rope_positions,
                                        cute.make_layout((row + Int64(1), 3), stride=(3, 1)))[row, None]
            keys = cute.make_tensor(
                cute.make_ptr(BFloat16, Int64(token_keys.toint()) + (slot - Int64(3)) * Int64(256),
                              cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((4, 128), stride=(128, 1)))
            mean = cute.make_tensor(
                cute.make_ptr(BFloat16, Int64(index_cache.toint()) + pool * Int64(256), cute.AddressSpace.gmem,
                              assumed_align=16), cute.make_layout((128,)))
            # Mean into the destination row first (BF16), then norm + RoPE in place (same warp).
            for j in cutlass.range_constexpr(4):
                d = Int32(4) * lane + Int32(j)
                total = (Float32(keys[0, d]) + Float32(keys[1, d])) + (Float32(keys[2, d]) + Float32(keys[3, d]))
                mean[d] = (total * Float32(0.25)).to(BFloat16)
            cute.arch.sync_warp()
            self.post._head128(mean, ik_norm, position, lane, mean, True)


class Qwen4BlockTopK:
    """Top ``k`` of ``n = min((positions[row] + 1) // 4, max_groups)`` FP32 block scores per row.

    ``scores`` FP32 ``[rows, score_stride]`` (non-negative for eligible
    blocks); ``out`` i32 ``[rows, k]``: the selected block ids in ascending
    order, ``-1`` padded (every block when ``n <= k``). Exact radix select on
    the score bits; ties at the threshold keep the lowest block ids. One CTA of
    512 threads per row.
    """

    threads = TOPK_THREADS

    def __init__(self, *, k: int, block: int, max_groups: int):
        self.k, self.block, self.max_groups = int(k), int(block), int(max_groups)
        self.warps = self.threads // 32

    @cute.jit
    def _launch(self, positions: cute.Pointer, scores: cute.Pointer, out: cute.Pointer, rows: Int32,
                score_stride: Int64, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None,
                live_rows_cap: Int32 | None = None,
                row_offset: Int32 | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(positions, scores, out, score_stride).launch(
                grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)
        else:
            cap = rows if cutlass.const_expr(live_rows_cap is None) else live_rows_cap
            offset = Int32(0) if cutlass.const_expr(row_offset is None) else row_offset
            self.kernel(positions, scores, out, score_stride, cap, offset, live_rows_ptr).launch(
                grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, positions: cute.Pointer, scores: cute.Pointer, out: cute.Pointer, rows: Int32,
                 score_stride: Int64, stream: cuda.CUstream):
        self._launch(positions, scores, out, rows, score_stride, stream)

    @cute.kernel
    def kernel(self, positions: cute.Pointer, scores: cute.Pointer, out: cute.Pointer, score_stride: Int64,
               live_rows_cap: Int32 | None = None, row_offset: Int32 | None = None,
               live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int64(row_offset) + row >= Int64(load_live_rows(live_rows_cap, live_rows_ptr)):
                exit_thread()
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid % Int32(32)
        warp = tid // Int32(32)
        smem = cutlass_utils.SmemAllocator()
        hist = smem.allocate_tensor(Int32, cute.make_layout((256,)), byte_alignment=16)
        warp_eq = smem.allocate_tensor(Int32, cute.make_layout((self.warps,)), byte_alignment=16)
        warp_sel = smem.allocate_tensor(Int32, cute.make_layout((self.warps,)), byte_alignment=16)
        state = smem.allocate_tensor(Int32, cute.make_layout((4,)), byte_alignment=16)
        position = Int64(cute.make_tensor(positions, cute.make_layout((row + Int64(1),)))[row])
        n = Int32(cutlass.min((position + Int64(1)) // Int64(self.block), Int64(self.max_groups)))
        s = cute.make_tensor(cute.make_ptr(Uint32, Int64(scores.toint()) + row * score_stride * Int64(4),
                                           cute.AddressSpace.gmem, assumed_align=4),
                             cute.make_layout((self.max_groups,)))
        o = cute.make_tensor(cute.make_ptr(Int32, Int64(out.toint()) + row * Int64(self.k * 4),
                                           cute.AddressSpace.gmem, assumed_align=4), cute.make_layout((self.k,)))
        if n <= Int32(self.k):
            for it in cutlass.range_constexpr((self.k + self.threads - 1) // self.threads):
                i = Int32(it * self.threads) + tid
                if i < Int32(self.k):
                    value = Int32(-1)
                    if i < n:
                        value = i
                    o[i] = value
        else:
            prefix = Uint32(0)
            mask = Uint32(0)
            remaining = Int32(self.k)
            for p in cutlass.range_constexpr(4):
                shift = 24 - 8 * p
                if tid < Int32(256):
                    hist[tid] = Int32(0)
                cute.arch.sync_threads()
                i = tid
                while i < n:
                    key = Uint32(s[i])
                    if (key & mask) == prefix:
                        cute.arch.atomic_add(hist.iterator + Int32((key >> Uint32(shift)) & Uint32(255)), Int32(1))
                    i += Int32(self.threads)
                cute.arch.sync_threads()
                if tid == Int32(0):
                    above = Int32(0)
                    chosen = Int32(0)
                    found = Int32(0)
                    b = Int32(255)
                    while b >= Int32(0):
                        c = hist[b]
                        if found == Int32(0):
                            if above + c >= remaining:
                                chosen = b
                                found = Int32(1)
                            else:
                                above = above + c
                        b = b - Int32(1)
                    state[0] = chosen
                    state[1] = remaining - above
                cute.arch.sync_threads()
                prefix = prefix | (Uint32(state[0]) << Uint32(shift))
                mask = mask | (Uint32(255) << Uint32(shift))
                remaining = state[1]
                cute.arch.sync_threads()
            # Emit in ascending id order: keys above the threshold, then the first `remaining` ties.
            emitted = Int32(0)
            ties = Int32(0)
            start = Int32(0)
            while start < n:
                i = start + tid
                key = Uint32(0)
                valid = i < n
                if valid:
                    key = Uint32(s[i])
                is_eq = valid & (key == prefix)
                is_gt = valid & (key > prefix)
                eq_ballot = Uint32(cute.arch.vote_ballot_sync(is_eq))
                lower = (Uint32(1) << Uint32(lane)) - Uint32(1)
                eq_before_lane = Int32(cute.arch.popc(eq_ballot & lower))
                if lane == Int32(0):
                    warp_eq[warp] = Int32(cute.arch.popc(eq_ballot))
                cute.arch.sync_threads()
                eq_before = ties
                eq_total = Int32(0)
                for w in cutlass.range_constexpr(self.warps):
                    c = warp_eq[w]
                    if Int32(w) < warp:
                        eq_before = eq_before + c
                    eq_total = eq_total + c
                take = is_gt | (is_eq & ((eq_before + eq_before_lane) < remaining))
                sel_ballot = Uint32(cute.arch.vote_ballot_sync(take))
                sel_before_lane = Int32(cute.arch.popc(sel_ballot & lower))
                if lane == Int32(0):
                    warp_sel[warp] = Int32(cute.arch.popc(sel_ballot))
                cute.arch.sync_threads()
                sel_before = emitted
                sel_total = Int32(0)
                for w in cutlass.range_constexpr(self.warps):
                    c = warp_sel[w]
                    if Int32(w) < warp:
                        sel_before = sel_before + c
                    sel_total = sel_total + c
                if take:
                    o[sel_before + sel_before_lane] = i
                emitted = emitted + sel_total
                ties = ties + eq_total
                start = start + Int32(self.threads)
                cute.arch.sync_threads()


class Qwen4IndexExpand:
    """Selected logical token positions per row (``width`` wide, ``-1`` padded) and their count.

    Rows with ``p + 1 <= dense_limit`` select every token ``0..p``; longer
    rows expand their top-k blocks (``blocks [rows, pools]``, ascending ids)
    to 4 tokens each, then append the open tail ``(p + 1) // 4 * 4 .. p``.
    One CTA of 256 threads per row.
    """

    threads = 256

    def __init__(self, *, pools: int, width: int, dense_limit: int, kpool: int = 4):
        self.pools, self.width, self.dense_limit, self.kpool = int(pools), int(width), int(dense_limit), int(kpool)

    @cute.jit
    def _launch(self, positions: cute.Pointer, blocks: cute.Pointer, indices: cute.Pointer, lengths: cute.Pointer,
                rows: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        m = Int64(rows)
        pos_t = cute.make_tensor(positions, cute.make_layout((m,)))
        blk_t = cute.make_tensor(blocks, cute.make_layout((m, self.pools), stride=(self.pools, 1)))
        idx_t = cute.make_tensor(indices, cute.make_layout((m, self.width), stride=(self.width, 1)))
        len_t = cute.make_tensor(lengths, cute.make_layout((m,)))
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(pos_t, blk_t, idx_t, len_t).launch(
                grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)
        else:
            self.kernel(pos_t, blk_t, idx_t, len_t, rows, live_rows_ptr).launch(
                grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, positions: cute.Pointer, blocks: cute.Pointer, indices: cute.Pointer, lengths: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(positions, blocks, indices, lengths, rows, stream)

    @cute.kernel
    def kernel(self, positions: cute.Tensor, blocks: cute.Tensor, indices: cute.Tensor, lengths: cute.Tensor,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if row >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        tidx = Int64(cute.arch.thread_idx()[0])
        p = Int64(positions[row])
        count = p + Int64(1)
        if count <= Int64(self.dense_limit):
            for it in cutlass.range_constexpr((self.width + self.threads - 1) // self.threads):
                i = Int64(it * self.threads) + tidx
                if i < Int64(self.width):
                    value = Int32(-1)
                    if i < count:
                        value = Int32(i)
                    indices[row, i] = value
            if tidx == Int64(0):
                lengths[row] = Int32(count)
        else:
            for it in cutlass.range_constexpr((self.pools + self.threads - 1) // self.threads):
                j = Int64(it * self.threads) + tidx
                if j < Int64(self.pools):
                    b = Int64(blocks[row, j])
                    for e in cutlass.range_constexpr(4):
                        value = Int32(-1)
                        if b >= Int64(0):
                            value = Int32(b * Int64(self.kpool) + Int64(e))
                        indices[row, j * Int64(4) + Int64(e)] = value
            tail_start = count // Int64(self.kpool) * Int64(self.kpool)
            tail = count - tail_start
            filled = Int64(self.pools * self.kpool)
            if tidx < Int64(self.width) - filled:
                value = Int32(-1)
                if tidx < tail:
                    value = Int32(tail_start + tidx)
                indices[row, filled + tidx] = value
            if tidx == Int64(0):
                lengths[row] = Int32(filled + tail)


class Qwen4RowTables:
    """Per-row request ids (``row``, the page-table row; ``stride == 0`` rows all read row 0's
    table through a zero stride) and token counts ``positions + 1`` for the b12x kernels."""

    threads = 128

    @cute.jit
    def _launch(self, positions: cute.Pointer, requests: cute.Pointer, lengths: cute.Pointer, rows: Int32,
                shared: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        grid_x = (rows + Int32(self.threads - 1)) // Int32(self.threads)
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(positions, requests, lengths, rows, shared).launch(
                grid=(grid_x, 1, 1), block=(self.threads, 1, 1), stream=stream)
        else:
            self.kernel(positions, requests, lengths, rows, shared, live_rows_ptr).launch(
                grid=(grid_x, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, positions: cute.Pointer, requests: cute.Pointer, lengths: cute.Pointer, rows: Int32,
                 shared: Int32, stream: cuda.CUstream):
        self._launch(positions, requests, lengths, rows, shared, stream)

    @cute.kernel
    def kernel(self, positions: cute.Pointer, requests: cute.Pointer, lengths: cute.Pointer, rows: Int32,
               shared: Int32, live_rows_ptr: cute.Pointer | None = None):
        i = Int32(cute.arch.block_idx()[0]) * Int32(self.threads) + Int32(cute.arch.thread_idx()[0])
        live = rows
        if cutlass.const_expr(live_rows_ptr is not None):
            live = load_live_rows(rows, live_rows_ptr)
        if i < live:
            pos = cute.make_tensor(positions, cute.make_layout((rows,)))
            req = cute.make_tensor(requests, cute.make_layout((rows,)))
            lens = cute.make_tensor(lengths, cute.make_layout((rows,)))
            value = i
            if shared != Int32(0):
                value = Int32(0)
            req[i] = value
            lens[i] = Int32(Int64(pos[i]) + Int64(1))


class Qwen4GateMul:
    """``out = bf16(attn * bf16(sigmoid(gate)))`` over BF16 ``[rows, width]``."""

    def __init__(self, width: int):
        self.width = int(width)
        # Half of a 24-head attention is 3072 wide: 128 threads of three vectors instead of 256.
        self.threads = 256 if self.width % 2048 == 0 else 128
        if self.width % (8 * self.threads):
            raise ValueError("width must be a multiple of 1024")
        self.vectors = self.width // (8 * self.threads)

    @cute.jit
    def _launch(self, attn: cute.Pointer, gate: cute.Pointer, out: cute.Pointer, rows: Int32,
                stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(attn, gate, out).launch(grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)
        else:
            self.kernel(attn, gate, out, rows, live_rows_ptr).launch(
                grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, attn: cute.Pointer, gate: cute.Pointer, out: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self._launch(attn, gate, out, rows, stream)

    @cute.kernel
    def kernel(self, attn: cute.Pointer, gate: cute.Pointer, out: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if row >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        tidx = Int64(cute.arch.thread_idx()[0])
        a = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), Float32)
        g = cute.make_rmem_tensor(cute.make_layout((8,), stride=(1,)), Float32)
        for v in cutlass.range_constexpr(self.vectors):
            offset = row * Int64(self.width * 2) + (Int64(v * self.threads) + tidx) * Int64(16)
            wa = ld_global_v4_u32(Int64(attn.toint()) + offset)
            wg = ld_global_v4_u32(Int64(gate.toint()) + offset)
            for i in cutlass.range_constexpr(4):
                a[2 * i] = _bf16_lo(wa[i])
                a[2 * i + 1] = _bf16_hi(wa[i])
                g[2 * i] = _bf16_lo(wg[i])
                g[2 * i + 1] = _bf16_hi(wg[i])
            for i in cutlass.range_constexpr(8):
                a[i] = _bf16(a[i] * _bf16(_sigmoid(g[i])))
            st_global_v4_u32(Int64(out.toint()) + offset, pack_f32x2_to_bfloat2(a[0], a[1]),
                             pack_f32x2_to_bfloat2(a[2], a[3]), pack_f32x2_to_bfloat2(a[4], a[5]),
                             pack_f32x2_to_bfloat2(a[6], a[7]))


__all__ = [
    "Qwen4AttnPost",
    "Qwen4BlockTopK",
    "Qwen4GateMul",
    "Qwen4IndexExpand",
    "Qwen4PoolKeys",
    "Qwen4RowTables",
    "rope_inv_freq",
]
