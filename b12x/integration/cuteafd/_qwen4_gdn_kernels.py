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
import cutlass.utils as cutlass_utils
from cutlass import BFloat16, Float32, Int32, Int64

from b12x._lib.intrinsics import (
    div_rn_f32,
    ld_global_nc_v2_u32,
    ld_global_v4_f32,
    ld_shared_v4_f32,
    shared_ptr_to_u32,
    st_global_v4_f32,
    st_shared_v4_f32,
)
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

    ``seq_first`` i32 ``[rows]`` is the first step row of each row's sequence
    (a sequence's rows are contiguous, no two sequences share a stored slot).

    A CTA owns 8 value rows of one head, each of its 8 warps 1 row, each lane 4
    key columns of that row in registers (128-bit vectorized state loads/stores,
    1-lane decay/beta broadcast). Its rows run in order; the first row of a sequence
    (by ``seq_first``, not by slot: neighbours may both have a negative one) stores
    the previous sequence's state and loads its own.

    Launches of up to ``whole_rows`` rows (the bucket of a live-row program) use
    grid ``(heads, 128 / 8)``: each CTA runs every row. Wider ones use grid
    ``(heads, 128 / 8, rows / 8)``: CTA ``z`` runs the sequences whose first row
    lies in ``[8z, 8z + 8)`` to their ends, so requests load their states side by
    side; with live rows the groups past the live count exit. A sequence is never
    divided, so its arithmetic and every bit are the same in both forms.

    Keep the split form at 48 registers or fewer: five of its CTAs then fit one SM, with
    more only four, which cost 7 to 9 % at 16 requests of 4 rows (CuteAFD #1632). The
    running slot is an Int32 for that reason.
    """

    threads = 256
    v_block = 8
    t_block = 8
    group_rows = 8
    def __init__(self, *, heads: int, key_heads: int, ab_stride: int, eps: float = 1.0e-6,
                 replay_rows: int = REPLAY_ROWS, use_pdl: bool = True, whole_rows: int = 16):
        # CuteAFD #1632: at up to 16 rows the split took longer (up to 4 requests) or saved almost nothing.
        self.whole_rows = int(whole_rows)
        self.heads, self.key_heads = int(heads), int(key_heads)
        self.ratio = self.heads // self.key_heads
        self.key_width = self.key_heads * HEAD
        self.width = self.heads * HEAD
        self.qkv_width = 2 * self.key_width + self.width
        self.ab_stride = int(ab_stride)
        self.eps = float(eps)
        self.scale = HEAD ** -0.5
        self.replay_rows = int(replay_rows)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def _launch(self, qkv: cute.Pointer, a_raw: cute.Pointer, b_raw: cute.Pointer, a_log: cute.Pointer,
                dt_bias: cute.Pointer, state: cute.Pointer, slots: cute.Pointer, seq_first: cute.Pointer,
                out: cute.Pointer, replay: cute.Pointer, spec: Int32, rows: Int32, stream: cuda.CUstream,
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
        first_t = cute.make_tensor(seq_first, cute.make_layout((m,)))
        out_t = cute.make_tensor(out, cute.make_layout((m, self.width), stride=(self.width, 1)))
        operands = (qkv_t, a_t, b_t, alog_t, dt_t, state, slots_t, first_t, out_t, replay, spec, rows)
        live = () if live_rows_ptr is None else (live_rows_ptr,)
        if rows <= Int32(self.whole_rows):
            self.kernel(False, *operands, *live).launch(
                grid=(self.heads, HEAD // self.v_block, 1), block=(self.threads, 1, 1),
                use_pdl=self.use_pdl, stream=stream)
        else:
            groups = (rows + Int32(self.group_rows - 1)) // Int32(self.group_rows)
            self.kernel(True, *operands, *live).launch(
                grid=(self.heads, HEAD // self.v_block, groups), block=(self.threads, 1, 1),
                use_pdl=self.use_pdl, stream=stream)

    @cute.jit
    def __call__(self, qkv: cute.Pointer, a_raw: cute.Pointer, b_raw: cute.Pointer, a_log: cute.Pointer,
                 dt_bias: cute.Pointer, state: cute.Pointer, slots: cute.Pointer, seq_first: cute.Pointer,
                 out: cute.Pointer, replay: cute.Pointer, spec: Int32, rows: Int32, stream: cuda.CUstream):
        self._launch(qkv, a_raw, b_raw, a_log, dt_bias, state, slots, seq_first, out, replay, spec, rows, stream)

    @cute.jit
    def _state_tensor(self, state: cute.Pointer, slot: Int64, head: Int64) -> cute.Tensor:
        base = Int64(state.toint()) + ((slot * Int64(self.heads) + head) * Int64(HEAD * HEAD)) * Int64(4)
        return cute.make_tensor(cute.make_ptr(Float32, base, cute.AddressSpace.gmem, assumed_align=16),
                                cute.make_layout((HEAD, HEAD), stride=(HEAD, 1)))

    @cute.kernel
    def kernel(self, split: cutlass.Constexpr, qkv: cute.Tensor, a_raw: cute.Tensor, b_raw: cute.Tensor,
               a_log: cute.Tensor, dt_bias: cute.Tensor, state: cute.Pointer, slots: cute.Tensor,
               seq_first: cute.Tensor, out: cute.Tensor, replay_ptr: cute.Pointer, spec: Int32, rows: Int32,
               live_rows_ptr: cute.Pointer | None = None):
        head = Int64(cute.arch.block_idx()[0])
        v_cta = Int64(cute.arch.block_idx()[1])
        tidx = Int32(cute.arch.thread_idx()[0])
        lane = tidx & Int32(31)
        warp_id = tidx >> Int32(5)

        # Preload static per-head decay parameters ahead of PDL wait.
        rate = Float32(0.0)
        bias = Float32(0.0)
        if lane == Int32(0):
            rate = cute.math.exp(Float32(a_log[head]), fastmath=False)
            bias = Float32(dt_bias[head])

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        live = rows
        if cutlass.const_expr(live_rows_ptr is not None):
            live = load_live_rows(rows, live_rows_ptr)
        # The rows [first_row, end_row) of this CTA: all, or the whole sequences starting in its group.
        first_row = Int32(0)
        if cutlass.const_expr(split):
            first_row = Int32(cute.arch.block_idx()[2]) * Int32(self.group_rows)
        end_row = live
        own = first_row < live
        if cutlass.const_expr(split):
            if own:
                begin = first_row
                end_row = cutlass.select_(begin + Int32(self.group_rows) < live, begin + Int32(self.group_rows), live)
                scan = begin > Int32(0)
                while scan:  # past the rows of a sequence that started in an earlier group
                    scan = False
                    if first_row < end_row:
                        if Int32(seq_first[Int64(first_row)]) < begin:
                            first_row = first_row + Int32(1)
                            scan = True
                own = first_row < end_row
        if not own:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            exit_thread()
        if cutlass.const_expr(split):
            # The last sequence may run on past the group: whole groups first, then single rows.
            limit = (Int32(cute.arch.block_idx()[2]) + Int32(1)) * Int32(self.group_rows)
            for step in (self.group_rows, 1):
                on = end_row + Int32(step) <= live
                while on:
                    on = Int32(seq_first[Int64(end_row + Int32(step - 1))]) < limit
                    if on:
                        end_row = end_row + Int32(step)
                        on = end_row + Int32(step) <= live

        smem = cutlass_utils.SmemAllocator()
        s_q = smem.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((self.t_block, HEAD), stride=(HEAD, 1)),
            byte_alignment=16,
        )
        s_k = smem.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((self.t_block, HEAD), stride=(HEAD, 1)),
            byte_alignment=16,
        )
        s_decay = smem.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((self.t_block,), stride=(1,)),
            byte_alignment=16,
        )
        s_beta = smem.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((self.t_block,), stride=(1,)),
            byte_alignment=16,
        )
        s_v = smem.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((self.t_block, self.v_block), stride=(self.v_block, 1)),
            byte_alignment=16,
        )
        s_q_addr = shared_ptr_to_u32(s_q.iterator)
        s_k_addr = shared_ptr_to_u32(s_k.iterator)

        layout = gdn_replay_layout(self.key_heads, self.heads, self.qkv_width, self.replay_rows)
        base = Int64(replay_ptr.toint())
        replay_v = _replay_f32(base + Int64(layout["v"]), self.heads, HEAD, self.replay_rows)
        replay_g = _replay_f32(base + Int64(layout["gates"]), self.heads, 2, self.replay_rows)
        first_cta = Int32(cute.arch.block_idx()[1]) == Int32(0)
        key_head = head % Int64(self.ratio) == Int64(0)
        v_row = v_cta * Int64(self.v_block) + Int64(warp_id)
        k0 = Int64(lane) * Int64(4)
        kh = head // Int64(self.ratio)
        kcol = kh * Int64(HEAD)
        vcol = Int64(2 * self.key_width) + head * Int64(HEAD)
        qkv_base = Int64(qkv.iterator.toint())
        state_base = Int64(state.toint())
        state_row_off = (v_row * Int64(HEAD) + k0) * Int64(4)
        replay_k_base = base + Int64(layout["k"])

        # Prefetch the group's first state immediately so DRAM/L2 load overlaps with
        # the tile-0 parallel q/k/decay/beta/v precompute across all 8 warps!
        current = Int32(slots[Int64(first_row)])
        start = first_row
        s0, s1, s2, s3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        if current >= Int32(0):
            init_addr = (
                state_base
                + ((Int64(current) * Int64(self.heads) + head) * Int64(HEAD * HEAD)) * Int64(4)
                + state_row_off
            )
            s0, s1, s2, s3 = ld_global_v4_f32(init_addr)

        t0 = first_row
        while t0 < end_row:
            rem = end_row - t0
            tile_len = cutlass.select_(rem < Int32(self.t_block), rem, Int32(self.t_block))

            # 1. Parallel 8-warp precompute: warp w prepares token t0 + w (8x less
            # redundant q/k L2-norm, exp/log1p/sigmoid, and coalesced v loads).
            if warp_id < tile_len:
                p_row = Int64(t0 + warp_id)
                row_qkv = qkv_base + p_row * Int64(self.qkv_width * 2)
                qw0, qw1 = ld_global_nc_v2_u32(row_qkv + (kcol + k0) * Int64(2))
                kw0, kw1 = ld_global_nc_v2_u32(row_qkv + (Int64(self.key_width) + kcol + k0) * Int64(2))
                q0, q1, q2, q3 = _bf16_lo(qw0), _bf16_hi(qw0), _bf16_lo(qw1), _bf16_hi(qw1)
                k_0, k_1, k_2, k_3 = _bf16_lo(kw0), _bf16_hi(kw0), _bf16_lo(kw1), _bf16_hi(kw1)
                q_sq = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3
                k_sq = k_0 * k_0 + k_1 * k_1 + k_2 * k_2 + k_3 * k_3
                q_inv = _rsqrt(_warp_sum(q_sq) + Float32(self.eps))
                k_inv = _rsqrt(_warp_sum(k_sq) + Float32(self.eps))
                q_sc = q_inv * Float32(self.scale)
                q0 = q0 * q_sc
                q1 = q1 * q_sc
                q2 = q2 * q_sc
                q3 = q3 * q_sc
                k_0 = k_0 * k_inv
                k_1 = k_1 * k_inv
                k_2 = k_2 * k_inv
                k_3 = k_3 * k_inv

                sm_off = (warp_id * Int32(HEAD) + Int32(k0)) * Int32(4)
                st_shared_v4_f32(s_q_addr + sm_off, q0, q1, q2, q3)
                st_shared_v4_f32(s_k_addr + sm_off, k_0, k_1, k_2, k_3)

                if lane == Int32(0):
                    x = Float32(a_raw[p_row, head]) + bias
                    softplus = x
                    if x <= Float32(20.0):
                        softplus = cute.math.log1p(cute.math.exp(x, fastmath=False), fastmath=False)
                    dec = cute.math.exp(-rate * softplus, fastmath=False)
                    bet = _bf16(_sigmoid(Float32(b_raw[p_row, head])))
                    s_decay[warp_id] = dec
                    s_beta[warp_id] = bet
                    if spec != Int32(0):
                        if first_cta:
                            replay_g[p_row, head, 0] = dec
                            replay_g[p_row, head, 1] = bet

                if spec != Int32(0):
                    if first_cta:
                        if key_head:
                            rk_addr = (
                                replay_k_base
                                + ((p_row * Int64(self.key_heads) + kh) * Int64(HEAD) + k0) * Int64(4)
                            )
                            st_global_v4_f32(rk_addr, k_0, k_1, k_2, k_3)

                if lane < Int32(self.v_block):
                    v_idx = v_cta * Int64(self.v_block) + Int64(lane)
                    v_val = Float32(qkv[p_row, vcol + v_idx])
                    s_v[warp_id, lane] = v_val
                    if spec != Int32(0):
                        replay_v[p_row, head, v_idx] = v_val

            cute.arch.sync_threads()

            # 2. Tight register + SMEM recurrence over the precomputed tile.
            for dt in cutlass.range(tile_len, unroll=1):
                row = Int64(t0 + dt)
                first = Int32(seq_first[row])
                if first != start:
                    slot = Int32(slots[row])
                    if current >= Int32(0):
                        if spec == Int32(0):
                            old_addr = (
                                state_base
                                + ((Int64(current) * Int64(self.heads) + head) * Int64(HEAD * HEAD)) * Int64(4)
                                + state_row_off
                            )
                            st_global_v4_f32(old_addr, s0, s1, s2, s3)
                    if slot >= Int32(0):
                        new_addr = (
                            state_base
                            + ((Int64(slot) * Int64(self.heads) + head) * Int64(HEAD * HEAD)) * Int64(4)
                            + state_row_off
                        )
                        s0, s1, s2, s3 = ld_global_v4_f32(new_addr)
                    else:
                        s0, s1, s2, s3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                    current = slot
                    start = first

                sm_off = (dt * Int32(HEAD) + Int32(k0)) * Int32(4)
                k_0, k_1, k_2, k_3 = ld_shared_v4_f32(s_k_addr + sm_off)
                q0, q1, q2, q3 = ld_shared_v4_f32(s_q_addr + sm_off)
                decay = Float32(s_decay[dt])
                beta = Float32(s_beta[dt])
                v = Float32(s_v[dt, warp_id])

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

            t0 = t0 + Int32(self.t_block)
            if t0 < end_row:
                cute.arch.sync_threads()

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        if current >= Int32(0):
            if spec == Int32(0):
                old_addr = (
                    state_base
                    + ((Int64(current) * Int64(self.heads) + head) * Int64(HEAD * HEAD)) * Int64(4)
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
