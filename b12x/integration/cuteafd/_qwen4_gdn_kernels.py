"""CuTe DSL kernels composed into the Qwen 3.8 Flash Next Gated DeltaNet program (``qwen4_gdn``).

Rounding follows transformers ``modeling_qwen4_exp`` (``Qwen4ExpTextGatedDeltaNet``):

* short convolution: ``bf16(silu(bf16(sum_j w[c, j] * x[t - 3 + j, c])))`` over
  the q/k/v in-projection (BF16 ``F.conv1d`` output, then SiLU on BF16);
* recurrence per value head ``h`` (``S`` FP32 ``[v, k]``, key head ``h // r``):
  ``q, k`` L2-normalized in FP32 (eps 1e-6), ``q *= 128^-0.5``;
  ``g = -exp(A_log[h]) * softplus(a + dt_bias[h])`` (FP32, one scalar per
  head); ``beta = bf16(sigmoid(b))``; ``S *= exp(g)``,
  ``d = (v - S k) * beta``, ``S += d k^T``, ``o = bf16(S q)``;
* output: per head ``bf16(bf16(w * bf16(rmsnorm(o))) * sigmoid(z))`` (eps 1e-6,
  the gate is a sigmoid, the weight is used as ``w``).

Speculative verify steps (``spec`` != 0, decode capacities) leave the conv and
recurrent state untouched and record each row's replay inputs instead
(``gdn_replay_layout``: the normalized key per key head, the value per value
head, decay and beta in FP32, and the q/k/v in-projection row);
``Qwen4GdnCommit`` / ``Qwen4GdnConvCommit`` then apply a sequence's accepted
rows with the recurrent step's own arithmetic, so the state equals that of
serial steps over those rows (the GLM 5.3 Flash KDA verify-by-replay design).
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64

from b12x._lib.intrinsics import (
    div_rn_f32,
    ld_global_nc_v2_u32,
    ld_global_v4_f32,
    st_global_v4_f32,
)
from b12x.attention._shared.kv_int_quant import shfl_idx_f32
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo

from ._glm_kernels import _rsqrt, _warp_sum
from ._glmf_kernels import CONV_TAPS, _conv_state, _shift_conv_state, _sigmoid
from ._live_rows import exit_thread, load_live_rows
from ._qwen4_kernels import _bf16

HEAD = 128
#: Rows one speculative step records per layer (the decode programs' rows).
REPLAY_ROWS = 64


def gdn_replay_layout(key_heads: int, heads: int, channels: int, replay_rows: int = REPLAY_ROWS) -> dict[str, int]:
    """Byte offsets of a GDN layer's replay record: ``k`` FP32 ``[replay_rows, key_heads, 128]``
    (L2-normalized keys), ``v`` FP32 ``[replay_rows, heads, 128]``, ``gates`` FP32
    ``[replay_rows, heads, 2]`` (decay, beta), ``proj`` BF16 ``[replay_rows, channels]`` (the
    q/k/v in-projection rows for the conv state) and ``bytes`` (the record size)."""
    r = int(replay_rows)
    if r <= 0:
        raise ValueError("replay_rows must be positive")
    k = 0
    v = k + r * key_heads * HEAD * 4
    gates = v + r * heads * HEAD * 4
    proj = gates + r * heads * 2 * 4
    total = proj + r * channels * 2
    return {"k": k, "v": v, "gates": gates, "proj": proj, "bytes": (total + 1023) // 1024 * 1024}


@cute.jit
def _replay_f32(address: Int64, heads: cutlass.Constexpr, width: cutlass.Constexpr,
                rows: cutlass.Constexpr = REPLAY_ROWS) -> cute.Tensor:
    return cute.make_tensor(cute.make_ptr(Float32, address, cute.AddressSpace.gmem, assumed_align=16),
                            cute.make_layout((rows, heads, width), stride=(heads * width, width, 1)))


class Qwen4GdnConv:
    """Causal short conv + SiLU over the q/k/v in-projection columns (BF16 rounding before SiLU).

    ``proj`` BF16 ``[rows, P]`` (q/k/v in columns ``[0, C)``), ``weight`` FP32
    ``[C, 4]``, ``conv_state`` BF16 ``[slots, 3, C]`` (the sequence's last three
    inputs before this step, oldest first; a negative slot means zeros),
    ``out`` BF16 ``[rows, C]``. Grid ``(rows, C / 256)``.
    """

    threads = 256

    def __init__(self, *, channels: int, proj_width: int):
        self.channels, self.proj_width = int(channels), int(proj_width)
        if self.channels % self.threads:
            raise ValueError("conv channels must divide by the CTA width")

    @cute.jit
    def _launch(self, proj: cute.Pointer, weight: cute.Pointer, conv_state: cute.Pointer, slots: cute.Pointer,
                seq_first: cute.Pointer, out: cute.Pointer, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        m = Int64(rows)
        c = self.channels
        proj_t = cute.make_tensor(proj, cute.make_layout((m, self.proj_width), stride=(self.proj_width, 1)))
        w_t = cute.make_tensor(weight, cute.make_layout((c, CONV_TAPS), stride=(CONV_TAPS, 1)))
        slots_t = cute.make_tensor(slots, cute.make_layout((m,)))
        sf_t = cute.make_tensor(seq_first, cute.make_layout((m,)))
        out_t = cute.make_tensor(out, cute.make_layout((m, c), stride=(c, 1)))
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(proj_t, w_t, conv_state, slots_t, sf_t, out_t).launch(
                grid=(rows, c // self.threads, 1), block=(self.threads, 1, 1), stream=stream)
        else:
            self.kernel(proj_t, w_t, conv_state, slots_t, sf_t, out_t, rows, live_rows_ptr).launch(
                grid=(rows, c // self.threads, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, proj: cute.Pointer, weight: cute.Pointer, conv_state: cute.Pointer, slots: cute.Pointer,
                 seq_first: cute.Pointer, out: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self._launch(proj, weight, conv_state, slots, seq_first, out, rows, stream)

    @cute.kernel
    def kernel(self, proj: cute.Tensor, weight: cute.Tensor, conv_state: cute.Pointer, slots: cute.Tensor,
               seq_first: cute.Tensor, out: cute.Tensor,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if row >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        ch = Int64(cute.arch.block_idx()[1]) * Int64(self.threads) + Int64(cute.arch.thread_idx()[0])
        first = Int64(seq_first[row])
        slot = Int64(slots[row])
        rel = row - first
        state = _conv_state(conv_state, slot, self.channels)
        acc = Float32(0.0)
        for j in cutlass.range_constexpr(CONV_TAPS):
            s = rel - Int64(CONV_TAPS - 1 - j)
            x = Float32(0.0)
            if s >= Int64(0):
                x = Float32(proj[first + s, ch])
            elif slot >= Int64(0):
                x = Float32(state[Int64(CONV_TAPS - 1) + s, ch])
            acc = acc + Float32(weight[ch, j]) * x
        acc = _bf16(acc)
        out[row, ch] = div_rn_f32(acc, Float32(1.0) + cute.math.exp(-acc, fastmath=False)).to(BFloat16)


class Qwen4GdnGatedNorm:
    """Gated RMSNorm per 128-wide value head, shared by Flash Next and dense Qwen.

    Flash Next uses sigmoid (the unchanged default); dense Qwen uses FP32 SiLU.
    ``o`` BF16 ``[rows, D]``, ``gate`` BF16 rows of stride ``gate_stride``,
    ``weight`` BF16 or FP32 ``[128]``, ``y`` BF16 ``[rows, D]``. Normalize
    in FP32, round to BF16, multiply by the native weight dtype, then gate
    in FP32. A warp per (row, head), grid ``(rows, heads / 8)``.
    """

    threads = 256

    def __init__(self, *, heads: int, eps: float, gate_stride: int, activation: str = "sigmoid"):
        if activation not in ("sigmoid", "silu"):
            raise ValueError("GDN output activation must be sigmoid or silu")
        self.activation = activation
        self.heads, self.eps, self.gate_stride = int(heads), float(eps), int(gate_stride)
        self.width = self.heads * HEAD
        if self.heads % 8:
            raise ValueError("GDN value heads must divide into 8 warps")

    @cute.jit
    def _launch(self, o: cute.Pointer, gate: cute.Pointer, weight: cute.Pointer, y: cute.Pointer, rows: Int32,
                stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        m = Int64(rows)
        d = self.width
        o_t = cute.make_tensor(o, cute.make_layout((m, d), stride=(d, 1)))
        gate_t = cute.make_tensor(gate, cute.make_layout((m, d), stride=(self.gate_stride, 1)))
        w_t = cute.make_tensor(weight, cute.make_layout((HEAD,)))
        y_t = cute.make_tensor(y, cute.make_layout((m, d), stride=(d, 1)))
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(o_t, gate_t, w_t, y_t).launch(
                grid=(rows, self.heads // 8, 1), block=(self.threads, 1, 1), stream=stream)
        else:
            self.kernel(o_t, gate_t, w_t, y_t, rows, live_rows_ptr).launch(
                grid=(rows, self.heads // 8, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, o: cute.Pointer, gate: cute.Pointer, weight: cute.Pointer, y: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        self._launch(o, gate, weight, y, rows, stream)

    @cute.kernel
    def kernel(self, o: cute.Tensor, gate: cute.Tensor, weight: cute.Tensor, y: cute.Tensor,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if row >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        tidx = Int32(cute.arch.thread_idx()[0])
        head = Int64(cute.arch.block_idx()[1]) * Int64(8) + Int64(tidx // Int32(32))
        lane = Int64(tidx % Int32(32))
        x = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Float32)
        square = Float32(0.0)
        for i in cutlass.range_constexpr(4):
            x[i] = Float32(o[row, head * Int64(HEAD) + lane * Int64(4) + Int64(i)])
            square = square + x[i] * x[i]
        inv = _rsqrt(_warp_sum(square) / Float32(HEAD) + Float32(self.eps))
        for i in cutlass.range_constexpr(4):
            d = lane * Int64(4) + Int64(i)
            g = Float32(gate[row, head * Int64(HEAD) + d])
            v = Float32(weight[d]) * _bf16(x[i] * inv)
            if cutlass.const_expr(weight.element_type == BFloat16):
                v = _bf16(v)
            gate_value = _sigmoid(g)
            if cutlass.const_expr(self.activation == "silu"):
                gate_value = div_rn_f32(g, Float32(1.0) + cute.math.exp(-g, fastmath=False))
            y[row, head * Int64(HEAD) + d] = (v * gate_value).to(BFloat16)


class Qwen4GdnRecurrent:
    """Token-sequential gated delta rule over one step's rows.

    ``qkv`` BF16 ``[rows, 2K + V]`` (conv outputs q | k | v; ``K`` =
    key heads x 128, ``V`` = value heads x 128), ``a_raw`` and ``b_raw`` BF16
    rows of stride ``ab_stride`` (one value per value head), ``a_log`` and
    ``dt_bias`` FP32 ``[heads]``, ``state`` FP32 ``[slots, heads, 128 (v), 128
    (k)]`` (the b12x ``gdn_decode`` / delta-prefill layout), ``slots`` i32
    ``[rows]`` (negative: zero state, not stored), ``out`` BF16 ``[rows, V]``.

    Grid ``(heads, 128 / 8)``: a CTA owns 8 value rows of one head, each of
    its 8 warps 1 row, each lane 4 key columns of that row in registers
    (128-bit vectorized state loads/stores, warp-wide gate stripes).
    Rows run in order; a row whose slot differs from the previous row's stores
    the previous sequence's state and loads its own.
    """

    threads = 256
    v_block = 8

    def __init__(self, *, heads: int, key_heads: int, ab_stride: int, eps: float = 1.0e-6,
                 replay_rows: int = REPLAY_ROWS):
        self.heads, self.key_heads = int(heads), int(key_heads)
        self.ratio = self.heads // self.key_heads
        self.key_width = self.key_heads * HEAD
        self.width = self.heads * HEAD
        self.qkv_width = 2 * self.key_width + self.width
        self.ab_stride = int(ab_stride)
        self.eps = float(eps)
        self.scale = HEAD ** -0.5
        self.replay_rows = int(replay_rows)

    @cute.jit
    def _launch(self, qkv: cute.Pointer, a_raw: cute.Pointer, b_raw: cute.Pointer, a_log: cute.Pointer,
                dt_bias: cute.Pointer, state: cute.Pointer, slots: cute.Pointer, out: cute.Pointer,
                replay: cute.Pointer, spec: Int32, rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        """With ``spec`` != 0 the state is read but not stored; each row's normalized
        key, value, decay and beta go to ``replay`` (``gdn_replay_layout``) for
        ``Qwen4GdnCommit``."""
        m = Int64(rows)
        qkv_t = cute.make_tensor(qkv, cute.make_layout((m, self.qkv_width), stride=(self.qkv_width, 1)))
        a_t = cute.make_tensor(a_raw, cute.make_layout((m, self.heads), stride=(self.ab_stride, 1)))
        b_t = cute.make_tensor(b_raw, cute.make_layout((m, self.heads), stride=(self.ab_stride, 1)))
        alog_t = cute.make_tensor(a_log, cute.make_layout((self.heads,)))
        dt_t = cute.make_tensor(dt_bias, cute.make_layout((self.heads,)))
        slots_t = cute.make_tensor(slots, cute.make_layout((m,)))
        out_t = cute.make_tensor(out, cute.make_layout((m, self.width), stride=(self.width, 1)))
        if cutlass.const_expr(live_rows_ptr is None):
            self.kernel(qkv_t, a_t, b_t, alog_t, dt_t, state, slots_t, out_t, replay, spec, rows).launch(
                grid=(self.heads, HEAD // self.v_block, 1), block=(self.threads, 1, 1), stream=stream)
        else:
            self.kernel(qkv_t, a_t, b_t, alog_t, dt_t, state, slots_t, out_t,
                        replay, spec, rows, live_rows_ptr).launch(
                grid=(self.heads, HEAD // self.v_block, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, qkv: cute.Pointer, a_raw: cute.Pointer, b_raw: cute.Pointer, a_log: cute.Pointer,
                 dt_bias: cute.Pointer, state: cute.Pointer, slots: cute.Pointer, out: cute.Pointer,
                 replay: cute.Pointer, spec: Int32, rows: Int32, stream: cuda.CUstream):
        self._launch(qkv, a_raw, b_raw, a_log, dt_bias, state, slots, out, replay, spec, rows, stream)

    @cute.jit
    def _state_tensor(self, state: cute.Pointer, slot: Int64, head: Int64) -> cute.Tensor:
        base = Int64(state.toint()) + ((slot * Int64(self.heads) + head) * Int64(HEAD * HEAD)) * Int64(4)
        return cute.make_tensor(cute.make_ptr(Float32, base, cute.AddressSpace.gmem, assumed_align=16),
                                cute.make_layout((HEAD, HEAD), stride=(HEAD, 1)))

    @cute.kernel
    def kernel(self, qkv: cute.Tensor, a_raw: cute.Tensor, b_raw: cute.Tensor, a_log: cute.Tensor,
               dt_bias: cute.Tensor, state: cute.Pointer, slots: cute.Tensor, out: cute.Tensor,
               replay_ptr: cute.Pointer, spec: Int32, rows: Int32,
               live_rows_ptr: cute.Pointer | None = None):
        head = Int64(cute.arch.block_idx()[0])
        tidx = Int32(cute.arch.thread_idx()[0])
        live = rows
        if cutlass.const_expr(live_rows_ptr is not None):
            live = load_live_rows(rows, live_rows_ptr)
        layout = gdn_replay_layout(self.key_heads, self.heads, self.qkv_width, self.replay_rows)
        base = Int64(replay_ptr.toint())
        replay_k = _replay_f32(base + Int64(layout["k"]), self.key_heads, HEAD, self.replay_rows)
        replay_v = _replay_f32(base + Int64(layout["v"]), self.heads, HEAD, self.replay_rows)
        replay_g = _replay_f32(base + Int64(layout["gates"]), self.heads, 2, self.replay_rows)
        # Warp 0 of the first CTA of a key head's first value head records the key;
        # warp 0 of each head's first CTA its decay and beta.
        first_cta = Int32(cute.arch.block_idx()[1]) == Int32(0)
        key_head = head % Int64(self.ratio) == Int64(0)
        lane = tidx % Int32(32)
        warp_id = tidx // Int32(32)
        v_row = Int64(cute.arch.block_idx()[1]) * Int64(self.v_block) + Int64(warp_id)
        k0 = Int64(lane) * Int64(4)
        kcol = (head // Int64(self.ratio)) * Int64(HEAD)
        vcol = Int64(2 * self.key_width) + head * Int64(HEAD)
        qkv_base = Int64(qkv.iterator.toint())
        state_base = Int64(state.toint())
        state_row_off = (v_row * Int64(HEAD) + k0) * Int64(4)
        replay_k_base = base + Int64(layout["k"])
        kh = head // Int64(self.ratio)

        s0 = Float32(0.0)
        s1 = Float32(0.0)
        s2 = Float32(0.0)
        s3 = Float32(0.0)
        # Each lane owns the scalar inputs of one token. Evaluate their
        # independent gates once per 32-token stripe, while the recurrent
        # state below still advances strictly in token order. No CTA barrier
        # or scratch, and short/tail stripes never touch padded input rows.
        rate = cute.math.exp(Float32(a_log[head]), fastmath=False)
        bias = Float32(dt_bias[head])
        current = Int64(-1)
        for stripe in cutlass.range((live + Int32(31)) // Int32(32), unroll=1):
            first = stripe * Int32(32)
            src = first + lane
            decay_l = Float32(0.0)
            beta_l = Float32(0.0)
            v_l = Float32(0.0)
            if src < live:
                src_row = Int64(src)
                v_l = Float32(qkv[src_row, vcol + v_row])
                x = Float32(a_raw[src_row, head]) + bias
                softplus = x
                if x <= Float32(20.0):
                    softplus = cute.math.log1p(cute.math.exp(x, fastmath=False), fastmath=False)
                decay_l = cute.math.exp(-rate * softplus, fastmath=False)
                beta_l = _bf16(_sigmoid(Float32(b_raw[src_row, head])))
                if spec != Int32(0):
                    replay_v[src_row, head, v_row] = v_l
                    if first_cta:
                        if warp_id == Int32(0):
                            replay_g[src_row, head, 0] = decay_l
                            replay_g[src_row, head, 1] = beta_l

            count = cutlass.select_(live - first < Int32(32), live - first, Int32(32))
            for offset in cutlass.range(count, unroll=1):
                row = Int64(first + offset)
                decay = shfl_idx_f32(decay_l, offset)
                beta = shfl_idx_f32(beta_l, offset)
                v = shfl_idx_f32(v_l, offset)
                slot = Int64(slots[row])
                if slot != current:
                    if current >= Int64(0):
                        if spec == Int32(0):
                            old_addr = (
                                state_base
                                + ((current * Int64(self.heads) + head) * Int64(HEAD * HEAD)) * Int64(4)
                                + state_row_off
                            )
                            st_global_v4_f32(old_addr, s0, s1, s2, s3)
                    if slot >= Int64(0):
                        new_addr = (
                            state_base
                            + ((slot * Int64(self.heads) + head) * Int64(HEAD * HEAD)) * Int64(4)
                            + state_row_off
                        )
                        s0, s1, s2, s3 = ld_global_v4_f32(new_addr)
                    else:
                        s0, s1, s2, s3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                    current = slot

                row_qkv = qkv_base + row * Int64(self.qkv_width * 2)
                qw0, qw1 = ld_global_nc_v2_u32(row_qkv + (kcol + k0) * Int64(2))
                kw0, kw1 = ld_global_nc_v2_u32(row_qkv + (Int64(self.key_width) + kcol + k0) * Int64(2))
                q0, q1, q2, q3 = _bf16_lo(qw0), _bf16_hi(qw0), _bf16_lo(qw1), _bf16_hi(qw1)
                k_0, k_1, k_2, k_3 = _bf16_lo(kw0), _bf16_hi(kw0), _bf16_lo(kw1), _bf16_hi(kw1)
                q_sq = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3
                k_sq = k_0 * k_0 + k_1 * k_1 + k_2 * k_2 + k_3 * k_3
                q_inv = _rsqrt(_warp_sum(q_sq) + Float32(self.eps))
                k_inv = _rsqrt(_warp_sum(k_sq) + Float32(self.eps))
                q0 = q0 * q_inv * Float32(self.scale)
                q1 = q1 * q_inv * Float32(self.scale)
                q2 = q2 * q_inv * Float32(self.scale)
                q3 = q3 * q_inv * Float32(self.scale)
                k_0 = k_0 * k_inv
                k_1 = k_1 * k_inv
                k_2 = k_2 * k_inv
                k_3 = k_3 * k_inv

                if spec != Int32(0):
                    if first_cta:
                        if key_head:
                            if tidx < Int32(32):
                                rk_addr = (
                                    replay_k_base
                                    + ((row * Int64(self.key_heads) + kh) * Int64(HEAD) + k0) * Int64(4)
                                )
                                st_global_v4_f32(rk_addr, k_0, k_1, k_2, k_3)
                s0 = s0 * decay
                s1 = s1 * decay
                s2 = s2 * decay
                s3 = s3 * decay
                memory = s0 * k_0 + s1 * k_1 + s2 * k_2 + s3 * k_3
                delta = (v - _warp_sum(memory)) * beta
                s0 = s0 + k_0 * delta
                s1 = s1 + k_1 * delta
                s2 = s2 + k_2 * delta
                s3 = s3 + k_3 * delta
                o = _warp_sum(s0 * q0 + s1 * q1 + s2 * q2 + s3 * q3)
                if lane == Int32(0):
                    out[row, head * Int64(HEAD) + v_row] = o.to(BFloat16)
        if current >= Int64(0):
            if spec == Int32(0):
                old_addr = (
                    state_base
                    + ((current * Int64(self.heads) + head) * Int64(HEAD * HEAD)) * Int64(4)
                    + state_row_off
                )
                st_global_v4_f32(old_addr, s0, s1, s2, s3)


class Qwen4GdnCommit:
    """Applies each sequence's accepted rows of a speculative step to its recurrent
    state, in every GDN layer at once.

    ``state`` FP32 ``[layers, slots, heads, 128, 128]``, ``replay`` the layers' records
    (``gdn_replay_layout(...)["bytes"]`` apart), ``tables`` i32 ``[3, sequences]``: state
    slot, first step row and accepted rows of each sequence. Grid ``(heads, 128 / 32,
    sequences * layers)`` with ``Qwen4GdnRecurrent``'s thread mapping and update
    arithmetic (decay, memory, delta, rank-1 update per row), so the result is what
    serial steps store.
    """

    threads = 256
    v_block = 8

    def __init__(self, *, heads: int, key_heads: int, channels: int, replay_rows: int = REPLAY_ROWS):
        self.heads, self.key_heads = int(heads), int(key_heads)
        self.ratio = self.heads // self.key_heads
        self.replay_rows = int(replay_rows)
        self.layout = gdn_replay_layout(self.key_heads, self.heads, int(channels), self.replay_rows)

    @cute.jit
    def __call__(self, state: cute.Pointer, replay: cute.Pointer, tables: cute.Pointer, sequences: Int32,
                 layers: Int32, slots: Int32, stream: cuda.CUstream):
        self.kernel(state, replay, cute.make_tensor(tables, cute.make_layout((3, sequences), stride=(sequences, 1))),
                    sequences, slots).launch(
            grid=(self.heads, HEAD // self.v_block, sequences * layers), block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, state: cute.Pointer, replay: cute.Pointer, tables: cute.Tensor, sequences: Int32, slots: Int32):
        head = Int64(cute.arch.block_idx()[0])
        z = Int32(cute.arch.block_idx()[2])
        seq = z % sequences
        layer = Int64(z // sequences)
        tidx = Int32(cute.arch.thread_idx()[0])
        lane = tidx % Int32(32)
        v_row = Int64(cute.arch.block_idx()[1]) * Int64(self.v_block) + Int64(tidx // Int32(32))
        k0 = Int64(lane) * Int64(4)
        slot = Int64(tables[0, seq])
        first = Int64(tables[1, seq])
        keep = Int32(tables[2, seq])
        if slot >= Int64(0):
            st_addr = (
                Int64(state.toint())
                + (((layer * Int64(slots) + slot) * Int64(self.heads) + head) * Int64(HEAD * HEAD)
                   + v_row * Int64(HEAD) + k0) * Int64(4)
            )
            record = Int64(replay.toint()) + layer * Int64(self.layout["bytes"])
            keys_base = record + Int64(self.layout["k"])
            values = _replay_f32(record + Int64(self.layout["v"]), self.heads, HEAD, self.replay_rows)
            gates = _replay_f32(record + Int64(self.layout["gates"]), self.heads, 2, self.replay_rows)
            kh = head // Int64(self.ratio)
            s0, s1, s2, s3 = ld_global_v4_f32(st_addr)
            for t in cutlass.range(keep, unroll=1):
                row = first + Int64(t)
                rk_addr = keys_base + ((row * Int64(self.key_heads) + kh) * Int64(HEAD) + k0) * Int64(4)
                k_0, k_1, k_2, k_3 = ld_global_v4_f32(rk_addr)
                decay = gates[row, head, 0]
                beta = gates[row, head, 1]
                v = values[row, head, v_row]
                s0 = s0 * decay
                s1 = s1 * decay
                s2 = s2 * decay
                s3 = s3 * decay
                memory = s0 * k_0 + s1 * k_1 + s2 * k_2 + s3 * k_3
                delta = (v - _warp_sum(memory)) * beta
                s0 = s0 + k_0 * delta
                s1 = s1 + k_1 * delta
                s2 = s2 + k_2 * delta
                s3 = s3 + k_3 * delta
            st_global_v4_f32(st_addr, s0, s1, s2, s3)


class Qwen4GdnConvCommit:
    """Shifts each sequence's accepted in-projection rows of a speculative step into
    its conv state, in every GDN layer at once: ``conv_state`` BF16 ``[layers, slots,
    3, C]``, ``replay`` and ``tables`` as ``Qwen4GdnCommit``. Grid ``(sequences * layers,
    C / 256)``."""

    threads = 256

    def __init__(self, *, heads: int, key_heads: int, channels: int, replay_rows: int = REPLAY_ROWS):
        self.channels = int(channels)
        self.replay_rows = int(replay_rows)
        self.layout = gdn_replay_layout(int(key_heads), int(heads), self.channels, self.replay_rows)

    @cute.jit
    def __call__(self, conv_state: cute.Pointer, replay: cute.Pointer, tables: cute.Pointer, sequences: Int32,
                 layers: Int32, slots: Int32, stream: cuda.CUstream):
        self.kernel(conv_state, replay,
                    cute.make_tensor(tables, cute.make_layout((3, sequences), stride=(sequences, 1))),
                    sequences, slots).launch(
            grid=(sequences * layers, self.channels // self.threads, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, conv_state: cute.Pointer, replay: cute.Pointer, tables: cute.Tensor, sequences: Int32,
               slots: Int32):
        z = Int32(cute.arch.block_idx()[0])
        seq = z % sequences
        layer = Int64(z // sequences)
        ch = Int64(cute.arch.block_idx()[1]) * Int64(self.threads) + Int64(cute.arch.thread_idx()[0])
        slot = Int64(tables[0, seq])
        first = Int64(tables[1, seq])
        keep = Int64(tables[2, seq])
        if slot >= Int64(0):
            if keep > Int64(0):
                c = self.channels
                base = Int64(conv_state.toint()) + (layer * Int64(slots) + slot) * Int64((CONV_TAPS - 1) * c * 2)
                st = cute.make_tensor(cute.make_ptr(BFloat16, base, cute.AddressSpace.gmem, assumed_align=2),
                                      cute.make_layout((CONV_TAPS - 1, c), stride=(c, 1)))
                record = Int64(replay.toint()) + layer * Int64(self.layout["bytes"]) + Int64(self.layout["proj"])
                proj = cute.make_tensor(cute.make_ptr(BFloat16, record, cute.AddressSpace.gmem, assumed_align=16),
                                        cute.make_layout((self.replay_rows, c), stride=(c, 1)))
                _shift_conv_state(st, proj, first, keep, ch)
