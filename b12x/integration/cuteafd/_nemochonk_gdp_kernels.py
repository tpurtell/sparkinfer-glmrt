"""CuTe DSL kernels composed into the Mistral 5 NemoChonk Rank-3 Householder GDP
programs (``nemochonk_gdp`` and ``nemochonk_gdp_commit``).

All arithmetic is native, unpadded ``dk=128, dv=64`` FP32 matching the NemoChonk
PyTorch reference (``families.nemochonk.ops``) and Mistral's vLLM fork
(``vllm/models/mistral/mistral_large5/nvidia/gdp.py``, ``gdp_decode_prep.py``,
``gdp_log_decay.py``):

* width-4 causal depthwise conv1d over concatenated ``[q | k | v]``
  (``C = H * 704`` channels: ``q [H, 128]``, ``k [H, 3, 128]``, ``v [H, 3, 64]``)
  accumulated in FP32 with FP32 SiLU (no intermediate BF16 round before SiLU),
  then rounded to BF16; ``conv_state`` stores the last 3 pre-conv raw inputs per
  channel in BF16;
* decay: ``g = -exp(A_log.f32) * softplus(decay.f32 + dt_bias.f32)``, optionally
  clamped via ``clamp_min(decay_lower_bound)`` (``-20.0`` Flash, unbounded
  ``None`` Nano);
* beta: ``beta = sigmoid(beta_logits.f32)`` kept strictly in FP32 (never BF16);
* recurrence per head ``h`` (unpadded ``S [64, 128]`` FP32): L2-normalize ``q``
  and each ``k[h, r, :]`` (``r in 0..2``, ``eps = 1e-6``); apply decay
  ``S *= exp(g)`` once before ``r = 0`` (``r = 1, 2`` have decay ``1.0``);
  execute 3 sequential Householder rank-1 updates
  ``S += (beta_r * (v_r - S @ k_r)) (outer) k_r``; read out only after ``r = 2``
  as ``o = bf16(S @ (q * 128^-0.5))``;
* output gate & norm: ``RMSNormGated(group_size=64, norm_before_gate=False,
  activation="silu")`` — multiply ``o * silu(gate)`` in FP32 first, then
  per-head RMSNorm (``eps = 1e-5``), then multiply per-head ``o_norm.weight``
  (``[H * 64]``) in FP32 and round to BF16.

Speculative verify steps (``spec != 0``, decode capacities) leave committed
``(conv_state, S)`` completely immutable and record each row's replay inputs in
``gdp_replay_layout``; ``NemoChonkGdpCommit`` / ``NemoChonkGdpConvCommit`` then
apply only each sequence's accepted prefix ``0..keep`` using the recurrence's
own shared ``_gdp_householder_update`` arithmetic and thread mapping, yielding
bit-identical state to serial decode steps.

All pool/slot-scaled byte offsets use 64-bit ``Int64`` arithmetic.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
from cutlass import BFloat16, Float32, Int32, Int64

from b12x._lib.intrinsics import (
    div_rn_f32,
    fmax_f32,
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

GDP_K_DIM = 128
GDP_V_DIM = 64
GDP_HOUSEHOLDER = 3
#: Default rows one speculative step records per layer (decode capacity m64).
REPLAY_ROWS = 64
#: Cap on concurrent sequence CTAs along grid.z for long prefill steps.
_MAX_SEQ_CTAS = 128


def gdp_replay_layout(heads: int, channels: int, replay_rows: int = REPLAY_ROWS) -> dict[str, int]:
    """Byte offsets of one NemoChonk GDP layer's replay record.

    Layout (all sections 16-byte aligned, total record 1024-byte aligned):
    - ``k``:     FP32 ``[replay_rows, heads, 3, 128]`` (L2-normalized keys)
    - ``v``:     FP32 ``[replay_rows, heads, 3, 64]``  (convolved values)
    - ``gates``: FP32 ``[replay_rows, heads, 4]``      (``decay, beta0, beta1, beta2``)
    - ``proj``:  BF16 ``[replay_rows, channels]``      (raw pre-conv ``[q | k | v]``)
    """
    r = int(replay_rows)
    h = int(heads)
    c = int(channels)
    if r <= 0 or h <= 0 or c <= 0:
        raise ValueError("replay_rows, heads and channels must be positive")
    k = 0
    v = k + r * h * GDP_HOUSEHOLDER * GDP_K_DIM * 4
    gates = v + r * h * GDP_HOUSEHOLDER * GDP_V_DIM * 4
    proj = gates + r * h * (1 + GDP_HOUSEHOLDER) * 4
    total = proj + r * c * 2
    return {"k": k, "v": v, "gates": gates, "proj": proj, "bytes": (total + 1023) // 1024 * 1024}


@cute.jit
def _silu(x: Float32) -> Float32:
    return div_rn_f32(x, Float32(1.0) + cute.math.exp(-x, fastmath=False))


@cute.jit
def _gdp_householder_update(
    s0: Float32,
    s1: Float32,
    s2: Float32,
    s3: Float32,
    k0: Float32,
    k1: Float32,
    k2: Float32,
    k3: Float32,
    v: Float32,
    beta: Float32,
):
    """One rank-1 Householder delta-rule update on 4 key columns of one value row.

    Shared verbatim by ``NemoChonkGdpRecurrent`` and ``NemoChonkGdpCommit`` so
    committed state after speculative verify is bit-identical to serial decode.
    """
    memory = s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3
    delta = (v - _warp_sum(memory)) * beta
    return (
        s0 + k0 * delta,
        s1 + k1 * delta,
        s2 + k2 * delta,
        s3 + k3 * delta,
    )


@cute.jit
def _l2_norm_load_4(
    src_addr: Int64,
    eps: cutlass.Constexpr,
    scale: cutlass.Constexpr,
):
    """Load 4 BF16 elements per lane (128 per warp), L2-normalize in FP32, and scale."""
    w0, w1 = ld_global_nc_v2_u32(src_addr)
    x0, x1, x2, x3 = _bf16_lo(w0), _bf16_hi(w0), _bf16_lo(w1), _bf16_hi(w1)
    sq = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3
    inv = _rsqrt(_warp_sum(sq) + Float32(eps))
    if cutlass.const_expr(scale != 1.0):
        inv = inv * Float32(scale)
    return x0 * inv, x1 * inv, x2 * inv, x3 * inv


class NemoChonkGdpConv:
    """Width-4 causal depthwise conv1d + FP32 SiLU over ``[q | k | v]`` -> BF16.

    ``proj`` BF16 ``[rows, P]`` (raw ``[q | k | v]`` in columns ``[0, C)``),
    ``weight`` FP32 ``[C, 4]``, ``conv_state`` BF16 ``[slots, 3, C]`` (oldest
    first; negative slot means zeros), ``out`` BF16 ``[rows, C]``.
    Grid ``(rows, ceil(C / 256))``. All pool offsets are ``Int64``.
    """

    threads = 256

    def __init__(self, *, channels: int, proj_width: int):
        self.channels = int(channels)
        self.proj_width = int(proj_width)
        if self.channels <= 0 or self.proj_width < self.channels:
            raise ValueError("conv requires positive channels <= proj_width")
        self.ch_blocks = (self.channels + self.threads - 1) // self.threads

    @cute.jit
    def _launch(
        self,
        proj: cute.Pointer,
        weight: cute.Pointer,
        conv_state: cute.Pointer,
        slots: cute.Pointer,
        seq_first: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            m = Int64(rows)
            c = self.channels
            proj_t = cute.make_tensor(proj, cute.make_layout((m, self.proj_width), stride=(self.proj_width, 1)))
            w_t = cute.make_tensor(weight, cute.make_layout((c, CONV_TAPS), stride=(CONV_TAPS, 1)))
            slots_t = cute.make_tensor(slots, cute.make_layout((m,)))
            sf_t = cute.make_tensor(seq_first, cute.make_layout((m,)))
            out_t = cute.make_tensor(out, cute.make_layout((m, c), stride=(c, 1)))
            if cutlass.const_expr(live_rows_ptr is None):
                self.kernel(proj_t, w_t, conv_state, slots_t, sf_t, out_t).launch(
                    grid=(rows, self.ch_blocks, 1), block=(self.threads, 1, 1), stream=stream
                )
            else:
                self.kernel(proj_t, w_t, conv_state, slots_t, sf_t, out_t, rows, live_rows_ptr).launch(
                    grid=(rows, self.ch_blocks, 1), block=(self.threads, 1, 1), stream=stream
                )

    @cute.jit
    def __call__(
        self,
        proj: cute.Pointer,
        weight: cute.Pointer,
        conv_state: cute.Pointer,
        slots: cute.Pointer,
        seq_first: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(proj, weight, conv_state, slots, seq_first, out, rows, stream)

    @cute.kernel
    def kernel(
        self,
        proj: cute.Tensor,
        weight: cute.Tensor,
        conv_state: cute.Pointer,
        slots: cute.Tensor,
        seq_first: cute.Tensor,
        out: cute.Tensor,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if row >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        ch = Int64(cute.arch.block_idx()[1]) * Int64(self.threads) + Int64(cute.arch.thread_idx()[0])
        if ch >= Int64(self.channels):
            exit_thread()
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
        out[row, ch] = _silu(acc).to(BFloat16)


class NemoChonkGdpConvState:
    """Updates committed ``conv_state`` when ``spec == 0``; when ``enable_spec``
    is True and ``spec != 0``, leaves ``conv_state`` immutable and copies
    pre-conv raw rows to ``replay``.

    When ``enable_spec`` is False (prefill / non-spec programs), all replay
    pointer operands and branches are compiled out via ``const_expr``.

    Grid ``(rows, ceil(C / 256))``. All pool offsets are ``Int64``.
    """

    threads = 256

    def __init__(self, *, channels: int, proj_width: int, enable_spec: bool = True):
        self.channels = int(channels)
        self.proj_width = int(proj_width)
        self.enable_spec = bool(enable_spec)
        if self.channels <= 0 or self.proj_width < self.channels:
            raise ValueError("conv state requires positive channels <= proj_width")
        self.ch_blocks = (self.channels + self.threads - 1) // self.threads

    @cute.jit
    def _launch(
        self,
        proj: cute.Pointer,
        conv_state: cute.Pointer,
        slots: cute.Pointer,
        seq_first: cute.Pointer,
        replay_proj: cute.Pointer | None,
        spec: Int32,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            m = Int64(rows)
            c = self.channels
            proj_t = cute.make_tensor(proj, cute.make_layout((m, self.proj_width), stride=(self.proj_width, 1)))
            slots_t = cute.make_tensor(slots, cute.make_layout((m,)))
            sf_t = cute.make_tensor(seq_first, cute.make_layout((m,)))
            if cutlass.const_expr(self.enable_spec):
                rep_t = cute.make_tensor(replay_proj, cute.make_layout((m, c), stride=(c, 1)))
                if cutlass.const_expr(live_rows_ptr is None):
                    self.kernel(proj_t, conv_state, slots_t, sf_t, rep_t, spec, rows).launch(
                        grid=(rows, self.ch_blocks, 1), block=(self.threads, 1, 1), stream=stream
                    )
                else:
                    self.kernel(proj_t, conv_state, slots_t, sf_t, rep_t, spec, rows, live_rows_ptr).launch(
                        grid=(rows, self.ch_blocks, 1), block=(self.threads, 1, 1), stream=stream
                    )
            else:
                if cutlass.const_expr(live_rows_ptr is None):
                    self.kernel(proj_t, conv_state, slots_t, sf_t, None, None, rows).launch(
                        grid=(rows, self.ch_blocks, 1), block=(self.threads, 1, 1), stream=stream
                    )
                else:
                    self.kernel(proj_t, conv_state, slots_t, sf_t, None, None, rows, live_rows_ptr).launch(
                        grid=(rows, self.ch_blocks, 1), block=(self.threads, 1, 1), stream=stream
                    )

    @cute.jit
    def __call__(
        self,
        proj: cute.Pointer,
        conv_state: cute.Pointer,
        slots: cute.Pointer,
        seq_first: cute.Pointer,
        replay_proj: cute.Pointer,
        spec: Int32,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(proj, conv_state, slots, seq_first, replay_proj, spec, rows, stream)

    @cute.jit
    def _update_conv_state(
        self,
        proj: cute.Tensor,
        conv_state: cute.Pointer,
        slots: cute.Tensor,
        seq_first: cute.Tensor,
        row: Int64,
        ch: Int64,
        live: Int32,
    ):
        first = Int64(seq_first[row])
        last = row + Int64(1) == Int64(live)
        if not last:
            last = Int64(seq_first[row + Int64(1)]) != first
        slot = Int64(slots[row])
        if last and slot >= Int64(0):
            _shift_conv_state(
                _conv_state(conv_state, slot, self.channels),
                proj,
                first,
                row - first + Int64(1),
                ch,
            )

    @cute.kernel
    def kernel(
        self,
        proj: cute.Tensor,
        conv_state: cute.Pointer,
        slots: cute.Tensor,
        seq_first: cute.Tensor,
        replay_proj: cute.Tensor | None,
        spec: Int32 | None,
        rows: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        live = rows
        if cutlass.const_expr(live_rows_ptr is not None):
            live = load_live_rows(rows, live_rows_ptr)
        row = Int64(cute.arch.block_idx()[0])
        if row >= Int64(live):
            exit_thread()
        ch = Int64(cute.arch.block_idx()[1]) * Int64(self.threads) + Int64(cute.arch.thread_idx()[0])
        if ch >= Int64(self.channels):
            exit_thread()
        if cutlass.const_expr(self.enable_spec):
            if spec != Int32(0):
                replay_proj[row, ch] = proj[row, ch]
            else:
                self._update_conv_state(proj, conv_state, slots, seq_first, row, ch, live)
        else:
            self._update_conv_state(proj, conv_state, slots, seq_first, row, ch, live)


class NemoChonkGdpRecurrent:
    """Native unpadded ``dk=128, dv=64`` FP32 3-update Rank-3 Householder GDP
    recurrence shared across decode, verify replay, and baseline prefill.

    Each CTA owns ``v_block = 8`` value rows (8 warps = 256 threads; 1 warp per
    value row, 32 lanes x 4 key columns = 128 in registers) of one head and one
    sequence stripe along ``grid.z = min(rows, 128)``.

    Because every sequence executes independently in its own ``grid.z`` CTA
    using identical per-sequence serial math:
    - multi-sequence decode/verify batches run completely in parallel across SMs;
    - outputs and states are strictly batch-width bitwise invariant across
      ``1..=128`` (``m64 == m128`` and ``spec == decode``);
    - live row/seq counts are runtime scalars, never compile keys;
    - all pool/slot-scaled byte offsets use 64-bit ``Int64`` arithmetic.
    """

    threads = 256
    v_block = 8
    t_block = 8

    def __init__(
        self,
        *,
        heads: int,
        decay_stride: int,
        beta_stride: int,
        decay_lower_bound: float | None = None,
        l2_eps: float = 1.0e-6,
        replay_rows: int = REPLAY_ROWS,
        enable_spec: bool = True,
        use_pdl: bool = True,
    ):
        self.heads = int(heads)
        self.q_width = self.heads * GDP_K_DIM
        self.k_width = self.heads * GDP_HOUSEHOLDER * GDP_K_DIM
        self.v_width = self.heads * GDP_HOUSEHOLDER * GDP_V_DIM
        self.qkv_width = self.q_width + self.k_width + self.v_width
        self.o_width = self.heads * GDP_V_DIM
        self.decay_stride = int(decay_stride)
        self.beta_stride = int(beta_stride)
        self.has_lower_bound = decay_lower_bound is not None
        self.lower_bound = 0.0 if decay_lower_bound is None else float(decay_lower_bound)
        self.l2_eps = float(l2_eps)
        self.scale = GDP_K_DIM ** -0.5
        self.replay_rows = int(replay_rows)
        self.enable_spec = bool(enable_spec)
        self.use_pdl = bool(use_pdl)

    @cute.jit
    def _launch(
        self,
        qkv: cute.Pointer,
        decay_raw: cute.Pointer,
        beta_raw: cute.Pointer,
        a_log: cute.Pointer,
        dt_bias: cute.Pointer,
        state: cute.Pointer,
        slots: cute.Pointer,
        seq_first: cute.Pointer,
        out: cute.Pointer,
        replay: cute.Pointer | None,
        spec: Int32,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            m = Int64(rows)
            qkv_t = cute.make_tensor(qkv, cute.make_layout((m, self.qkv_width), stride=(self.qkv_width, 1)))
            decay_t = cute.make_tensor(decay_raw, cute.make_layout((m, self.heads), stride=(self.decay_stride, 1)))
            beta_t = cute.make_tensor(
                beta_raw,
                cute.make_layout((m, self.heads * GDP_HOUSEHOLDER), stride=(self.beta_stride, 1)),
            )
            alog_t = cute.make_tensor(a_log, cute.make_layout((self.heads,)))
            dt_t = cute.make_tensor(dt_bias, cute.make_layout((self.heads,)))
            slots_t = cute.make_tensor(slots, cute.make_layout((m,)))
            sf_t = cute.make_tensor(seq_first, cute.make_layout((m,)))
            out_t = cute.make_tensor(out, cute.make_layout((m, self.o_width), stride=(self.o_width, 1)))
            gz = rows
            if rows > Int32(_MAX_SEQ_CTAS):
                gz = Int32(_MAX_SEQ_CTAS)
            rep_arg = replay if cutlass.const_expr(self.enable_spec) else None
            spec_arg = spec if cutlass.const_expr(self.enable_spec) else None
            if cutlass.const_expr(live_rows_ptr is None):
                self.kernel(
                    qkv_t, decay_t, beta_t, alog_t, dt_t, state, slots_t, sf_t, out_t, rep_arg, spec_arg, rows
                ).launch(
                    grid=(self.heads, GDP_V_DIM // self.v_block, gz),
                    block=(self.threads, 1, 1),
                    use_pdl=self.use_pdl,
                    stream=stream,
                )
            else:
                self.kernel(
                    qkv_t,
                    decay_t,
                    beta_t,
                    alog_t,
                    dt_t,
                    state,
                    slots_t,
                    sf_t,
                    out_t,
                    rep_arg,
                    spec_arg,
                    rows,
                    live_rows_ptr,
                ).launch(
                    grid=(self.heads, GDP_V_DIM // self.v_block, gz),
                    block=(self.threads, 1, 1),
                    use_pdl=self.use_pdl,
                    stream=stream,
                )

    @cute.jit
    def __call__(
        self,
        qkv: cute.Pointer,
        decay_raw: cute.Pointer,
        beta_raw: cute.Pointer,
        a_log: cute.Pointer,
        dt_bias: cute.Pointer,
        state: cute.Pointer,
        slots: cute.Pointer,
        seq_first: cute.Pointer,
        out: cute.Pointer,
        replay: cute.Pointer,
        spec: Int32,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(
            qkv, decay_raw, beta_raw, a_log, dt_bias, state, slots, seq_first, out, replay, spec, rows, stream
        )

    @cute.jit
    def _compute_gates(
        self,
        decay_raw: cute.Tensor,
        beta_raw: cute.Tensor,
        p_row: Int64,
        head: Int64,
        rate: Float32,
        bias: Float32,
    ):
        """Compute FP32 ``(decay_factor, beta0, beta1, beta2)`` for ``(p_row, head)``."""
        x = Float32(decay_raw[p_row, head]) + bias
        softplus = x
        if x <= Float32(20.0):
            softplus = cute.math.log1p(cute.math.exp(x, fastmath=False), fastmath=False)
        log_decay = -rate * softplus
        if cutlass.const_expr(self.has_lower_bound):
            log_decay = fmax_f32(log_decay, Float32(self.lower_bound))
        dec = cute.math.exp(log_decay, fastmath=False)
        b_col = head * Int64(GDP_HOUSEHOLDER)
        b0 = _sigmoid(Float32(beta_raw[p_row, b_col]))
        b1 = _sigmoid(Float32(beta_raw[p_row, b_col + Int64(1)]))
        b2 = _sigmoid(Float32(beta_raw[p_row, b_col + Int64(2)]))
        return dec, b0, b1, b2

    @cute.kernel
    def kernel(
        self,
        qkv: cute.Tensor,
        decay_raw: cute.Tensor,
        beta_raw: cute.Tensor,
        a_log: cute.Tensor,
        dt_bias: cute.Tensor,
        state: cute.Pointer,
        slots: cute.Tensor,
        seq_first: cute.Tensor,
        out: cute.Tensor,
        replay_ptr: cute.Pointer | None,
        spec: Int32 | None,
        rows: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        head = Int64(cute.arch.block_idx()[0])
        v_cta = Int64(cute.arch.block_idx()[1])
        z = Int32(cute.arch.block_idx()[2])
        gz = Int32(cute.arch.grid_dim()[2])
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
        if live <= Int32(0) or z >= live:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            exit_thread()

        smem = cutlass_utils.SmemAllocator()
        s_q = smem.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((self.t_block, GDP_K_DIM), stride=(GDP_K_DIM, 1)),
            byte_alignment=16,
        )
        s_k = smem.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout(
                (self.t_block, GDP_HOUSEHOLDER, GDP_K_DIM),
                stride=(GDP_HOUSEHOLDER * GDP_K_DIM, GDP_K_DIM, 1),
            ),
            byte_alignment=16,
        )
        s_decay = smem.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((self.t_block,), stride=(1,)),
            byte_alignment=16,
        )
        s_beta = smem.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((self.t_block, GDP_HOUSEHOLDER), stride=(GDP_HOUSEHOLDER, 1)),
            byte_alignment=16,
        )
        s_v = smem.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout(
                (self.t_block, GDP_HOUSEHOLDER, self.v_block),
                stride=(GDP_HOUSEHOLDER * self.v_block, self.v_block, 1),
            ),
            byte_alignment=16,
        )
        s_q_addr = shared_ptr_to_u32(s_q.iterator)
        s_k_addr = shared_ptr_to_u32(s_k.iterator)

        layout = gdp_replay_layout(self.heads, self.qkv_width, self.replay_rows) if self.enable_spec else None
        first_cta = Int32(cute.arch.block_idx()[1]) == Int32(0)

        v_row = v_cta * Int64(self.v_block) + Int64(warp_id)
        k0 = Int64(lane) * Int64(4)
        qkv_base = Int64(qkv.iterator.toint())
        state_base = Int64(state.toint())

        row_start = z
        while row_start < live:
            if Int32(seq_first[Int64(row_start)]) == row_start:
                # Find contiguous sequence end [row_start, end): O(1) for decode, O(log T) for prefill.
                end = row_start + Int32(1)
                if end < live:
                    if Int32(seq_first[Int64(end)]) == row_start:
                        lo = row_start + Int32(2)
                        hi = live
                        while lo < hi:
                            mid = lo + ((hi - lo) >> Int32(1))
                            if Int32(seq_first[Int64(mid)]) == row_start:
                                lo = mid + Int32(1)
                            else:
                                hi = mid
                        end = lo

                slot = Int64(slots[Int64(row_start)])
                state_addr = (
                    state_base
                    + (((slot * Int64(self.heads) + head) * Int64(GDP_V_DIM * GDP_K_DIM))
                       + v_row * Int64(GDP_K_DIM)
                       + k0)
                    * Int64(4)
                )
                s0, s1, s2, s3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                if slot >= Int64(0):
                    s0, s1, s2, s3 = ld_global_v4_f32(state_addr)

                t0 = row_start
                while t0 < end:
                    rem = end - t0
                    tile_len = cutlass.select_(rem < Int32(self.t_block), rem, Int32(self.t_block))

                    # 1. Parallel warp precompute (identical per-warp lane arithmetic for tile_len==1 and >1).
                    if tile_len == Int32(1):
                        p_row = Int64(t0)
                        row_qkv = qkv_base + p_row * Int64(self.qkv_width * 2)
                        if warp_id == Int32(0):
                            q0, q1, q2, q3 = _l2_norm_load_4(
                                row_qkv + (head * Int64(GDP_K_DIM) + k0) * Int64(2),
                                self.l2_eps,
                                self.scale,
                            )
                            st_shared_v4_f32(s_q_addr + Int32(k0) * Int32(4), q0, q1, q2, q3)
                        elif warp_id <= Int32(GDP_HOUSEHOLDER):
                            r = Int64(warp_id - Int32(1))
                            k_0, k_1, k_2, k_3 = _l2_norm_load_4(
                                row_qkv
                                + (Int64(self.q_width)
                                   + (head * Int64(GDP_HOUSEHOLDER) + r) * Int64(GDP_K_DIM)
                                   + k0)
                                * Int64(2),
                                self.l2_eps,
                                1.0,
                            )
                            sm_k_off = ((warp_id - Int32(1)) * Int32(GDP_K_DIM) + Int32(k0)) * Int32(4)
                            st_shared_v4_f32(s_k_addr + sm_k_off, k_0, k_1, k_2, k_3)
                            if cutlass.const_expr(self.enable_spec):
                                if spec != Int32(0):
                                    if first_cta:
                                        rk_addr = (
                                            Int64(replay_ptr.toint())
                                            + Int64(layout["k"])
                                            + (((p_row * Int64(self.heads) + head) * Int64(GDP_HOUSEHOLDER) + r)
                                               * Int64(GDP_K_DIM) + k0)
                                            * Int64(4)
                                        )
                                        st_global_v4_f32(rk_addr, k_0, k_1, k_2, k_3)
                        elif warp_id == Int32(4):
                            if lane == Int32(0):
                                dec, b0, b1, b2 = self._compute_gates(decay_raw, beta_raw, p_row, head, rate, bias)
                                s_decay[Int32(0)] = dec
                                s_beta[Int32(0), Int32(0)] = b0
                                s_beta[Int32(0), Int32(1)] = b1
                                s_beta[Int32(0), Int32(2)] = b2
                                if cutlass.const_expr(self.enable_spec):
                                    if spec != Int32(0):
                                        if first_cta:
                                            rg_addr = (
                                                Int64(replay_ptr.toint())
                                                + Int64(layout["gates"])
                                                + ((p_row * Int64(self.heads) + head) * Int64(1 + GDP_HOUSEHOLDER))
                                                * Int64(4)
                                            )
                                            st_global_v4_f32(rg_addr, dec, b0, b1, b2)
                        elif warp_id == Int32(5):
                            if lane < Int32(self.v_block):
                                v_idx = v_cta * Int64(self.v_block) + Int64(lane)
                                v_base_col = (
                                    Int64(self.q_width + self.k_width)
                                    + head * Int64(GDP_HOUSEHOLDER * GDP_V_DIM)
                                    + v_idx
                                )
                                for r in cutlass.range_constexpr(GDP_HOUSEHOLDER):
                                    vr = Float32(qkv[p_row, v_base_col + Int64(r * GDP_V_DIM)])
                                    s_v[Int32(0), Int32(r), lane] = vr
                                    if cutlass.const_expr(self.enable_spec):
                                        if spec != Int32(0):
                                            rv_addr = (
                                                Int64(replay_ptr.toint())
                                                + Int64(layout["v"])
                                                + (((p_row * Int64(self.heads) + head) * Int64(GDP_HOUSEHOLDER) + Int64(r))
                                                   * Int64(GDP_V_DIM) + v_idx)
                                                * Int64(4)
                                            )
                                            cute.make_ptr(Float32, rv_addr, cute.AddressSpace.gmem, assumed_align=4)[Int32(0)] = vr
                    else:
                        if warp_id < tile_len:
                            p_row = Int64(t0 + warp_id)
                            row_qkv = qkv_base + p_row * Int64(self.qkv_width * 2)
                            q0, q1, q2, q3 = _l2_norm_load_4(
                                row_qkv + (head * Int64(GDP_K_DIM) + k0) * Int64(2),
                                self.l2_eps,
                                self.scale,
                            )
                            sm_q_off = (warp_id * Int32(GDP_K_DIM) + Int32(k0)) * Int32(4)
                            st_shared_v4_f32(s_q_addr + sm_q_off, q0, q1, q2, q3)

                            for r in cutlass.range(Int32(GDP_HOUSEHOLDER), unroll=1):
                                r64 = Int64(r)
                                k_0, k_1, k_2, k_3 = _l2_norm_load_4(
                                    row_qkv
                                    + (Int64(self.q_width)
                                       + (head * Int64(GDP_HOUSEHOLDER) + r64) * Int64(GDP_K_DIM)
                                       + k0)
                                    * Int64(2),
                                    self.l2_eps,
                                    1.0,
                                )
                                sm_k_off = (
                                    (warp_id * Int32(GDP_HOUSEHOLDER) + r) * Int32(GDP_K_DIM) + Int32(k0)
                                ) * Int32(4)
                                st_shared_v4_f32(s_k_addr + sm_k_off, k_0, k_1, k_2, k_3)
                                if cutlass.const_expr(self.enable_spec):
                                    if spec != Int32(0):
                                        if first_cta:
                                            rk_addr = (
                                                Int64(replay_ptr.toint())
                                                + Int64(layout["k"])
                                                + (((p_row * Int64(self.heads) + head) * Int64(GDP_HOUSEHOLDER) + r64)
                                                   * Int64(GDP_K_DIM) + k0)
                                                * Int64(4)
                                            )
                                            st_global_v4_f32(rk_addr, k_0, k_1, k_2, k_3)

                            if lane == Int32(0):
                                dec, b0, b1, b2 = self._compute_gates(decay_raw, beta_raw, p_row, head, rate, bias)
                                s_decay[warp_id] = dec
                                s_beta[warp_id, Int32(0)] = b0
                                s_beta[warp_id, Int32(1)] = b1
                                s_beta[warp_id, Int32(2)] = b2
                                if cutlass.const_expr(self.enable_spec):
                                    if spec != Int32(0):
                                        if first_cta:
                                            rg_addr = (
                                                Int64(replay_ptr.toint())
                                                + Int64(layout["gates"])
                                                + ((p_row * Int64(self.heads) + head) * Int64(1 + GDP_HOUSEHOLDER))
                                                * Int64(4)
                                            )
                                            st_global_v4_f32(rg_addr, dec, b0, b1, b2)

                            if lane < Int32(self.v_block):
                                v_idx = v_cta * Int64(self.v_block) + Int64(lane)
                                v_base_col = (
                                    Int64(self.q_width + self.k_width)
                                    + head * Int64(GDP_HOUSEHOLDER * GDP_V_DIM)
                                    + v_idx
                                )
                                for r in cutlass.range_constexpr(GDP_HOUSEHOLDER):
                                    vr = Float32(qkv[p_row, v_base_col + Int64(r * GDP_V_DIM)])
                                    s_v[warp_id, Int32(r), lane] = vr
                                    if cutlass.const_expr(self.enable_spec):
                                        if spec != Int32(0):
                                            rv_addr = (
                                                Int64(replay_ptr.toint())
                                                + Int64(layout["v"])
                                                + (((p_row * Int64(self.heads) + head) * Int64(GDP_HOUSEHOLDER) + Int64(r))
                                                   * Int64(GDP_V_DIM) + v_idx)
                                                * Int64(4)
                                            )
                                            cute.make_ptr(Float32, rv_addr, cute.AddressSpace.gmem, assumed_align=4)[Int32(0)] = vr

                    cute.arch.sync_threads()

                    # 2. Tight register + SMEM 3-update Householder recurrence over the precomputed tile.
                    for dt in cutlass.range(tile_len, unroll=1):
                        row = Int64(t0 + dt)
                        decay = Float32(s_decay[dt])
                        s0 = s0 * decay
                        s1 = s1 * decay
                        s2 = s2 * decay
                        s3 = s3 * decay

                        for r in cutlass.range_constexpr(GDP_HOUSEHOLDER):
                            sm_k_off = (
                                (dt * Int32(GDP_HOUSEHOLDER) + Int32(r)) * Int32(GDP_K_DIM) + Int32(k0)
                            ) * Int32(4)
                            k_0, k_1, k_2, k_3 = ld_shared_v4_f32(s_k_addr + sm_k_off)
                            beta = Float32(s_beta[dt, Int32(r)])
                            v = Float32(s_v[dt, Int32(r), warp_id])
                            s0, s1, s2, s3 = _gdp_householder_update(
                                s0, s1, s2, s3, k_0, k_1, k_2, k_3, v, beta
                            )

                        sm_q_off = (dt * Int32(GDP_K_DIM) + Int32(k0)) * Int32(4)
                        q0, q1, q2, q3 = ld_shared_v4_f32(s_q_addr + sm_q_off)
                        o = _warp_sum(s0 * q0 + s1 * q1 + s2 * q2 + s3 * q3)
                        if lane == Int32(0):
                            out[row, head * Int64(GDP_V_DIM) + v_row] = o.to(BFloat16)

                    t0 = t0 + Int32(self.t_block)
                    if t0 < end:
                        cute.arch.sync_threads()

                # Release dependents once all out writes for this CTA are complete (always on decode/verify).
                if cutlass.const_expr(self.use_pdl):
                    if row_start + gz >= live:
                        cute.arch.griddepcontrol_launch_dependents()

                if slot >= Int64(0):
                    if cutlass.const_expr(self.enable_spec):
                        if spec == Int32(0):
                            st_global_v4_f32(state_addr, s0, s1, s2, s3)
                    else:
                        st_global_v4_f32(state_addr, s0, s1, s2, s3)

                if row_start + gz < live:
                    cute.arch.sync_threads()

            row_start = row_start + gz


class NemoChonkGdpGatedNorm:
    """``RMSNormGated(group_size=64, norm_before_gate=False, activation="silu")``.

    Computes ``gx = o.f32 * silu(gate.f32)`` FIRST, then per-head RMSNorm over
    64 dims in FP32 (``eps = 1e-5``), then multiplies per-head ``weight``
    (``[H * 64]`` BF16 or FP32) in FP32, and rounds to BF16.

    One warp of 32 lanes owns one ``(row, head)`` (2 elements per lane); 4
    warps per CTA (128 threads), grid ``(rows, ceil(heads / 4))``.
    """

    threads = 128
    warps_per_cta = 4

    def __init__(self, *, heads: int, eps: float, gate_stride: int):
        self.heads = int(heads)
        self.eps = float(eps)
        self.gate_stride = int(gate_stride)
        self.width = self.heads * GDP_V_DIM
        if self.heads <= 0 or self.gate_stride < self.width:
            raise ValueError("gated norm requires positive heads and gate_stride >= heads * 64")
        self.head_blocks = (self.heads + self.warps_per_cta - 1) // self.warps_per_cta

    @cute.jit
    def _launch(
        self,
        o: cute.Pointer,
        gate: cute.Pointer,
        weight: cute.Pointer,
        y: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            m = Int64(rows)
            d = self.width
            o_t = cute.make_tensor(o, cute.make_layout((m, d), stride=(d, 1)))
            gate_t = cute.make_tensor(gate, cute.make_layout((m, d), stride=(self.gate_stride, 1)))
            w_t = cute.make_tensor(weight, cute.make_layout((d,)))
            y_t = cute.make_tensor(y, cute.make_layout((m, d), stride=(d, 1)))
            if cutlass.const_expr(live_rows_ptr is None):
                self.kernel(o_t, gate_t, w_t, y_t).launch(
                    grid=(rows, self.head_blocks, 1), block=(self.threads, 1, 1), stream=stream
                )
            else:
                self.kernel(o_t, gate_t, w_t, y_t, rows, live_rows_ptr).launch(
                    grid=(rows, self.head_blocks, 1), block=(self.threads, 1, 1), stream=stream
                )

    @cute.jit
    def __call__(
        self,
        o: cute.Pointer,
        gate: cute.Pointer,
        weight: cute.Pointer,
        y: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(o, gate, weight, y, rows, stream)

    @cute.kernel
    def kernel(
        self,
        o: cute.Tensor,
        gate: cute.Tensor,
        weight: cute.Tensor,
        y: cute.Tensor,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if row >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        tidx = Int32(cute.arch.thread_idx()[0])
        head = Int64(cute.arch.block_idx()[1]) * Int64(self.warps_per_cta) + Int64(tidx >> Int32(5))
        if head >= Int64(self.heads):
            exit_thread()
        lane = Int64(tidx & Int32(31))
        base_col = head * Int64(GDP_V_DIM) + lane * Int64(2)
        g0 = Float32(o[row, base_col]) * _silu(Float32(gate[row, base_col]))
        g1 = Float32(o[row, base_col + Int64(1)]) * _silu(Float32(gate[row, base_col + Int64(1)]))
        inv = _rsqrt(_warp_sum(g0 * g0 + g1 * g1) / Float32(GDP_V_DIM) + Float32(self.eps))
        y[row, base_col] = (g0 * inv * Float32(weight[base_col])).to(BFloat16)
        y[row, base_col + Int64(1)] = (g1 * inv * Float32(weight[base_col + Int64(1)])).to(BFloat16)


class NemoChonkGdpCommit:
    """Applies each sequence's accepted prefix ``0..keep`` of a speculative verify
    step onto committed recurrent state ``S``, in every GDP layer at once.

    Uses the exact thread mapping and ``_gdp_householder_update`` arithmetic of
    ``NemoChonkGdpRecurrent``, so committed state is bit-identical to serial
    decode over the accepted rows. All pool offsets are ``Int64``.

    Commit table contract (``tables`` is contiguous ``int32 [3, sequences]``,
    row stride = ``sequences``):
    - ``tables[0, seq] = slot_idx``: physical pool slot (``0 <= slot_idx < slots``,
      or ``< 0`` to skip as a null slot). Active sequences (``slot_idx >= 0`` and
      ``keep_count > 0``) must reference distinct ``slot_idx`` values.
    - ``tables[1, seq] = first``: starting row index of ``seq`` in ``replay``
      (``first >= 0``).
    - ``tables[2, seq] = keep_count``: accepted prefix length (``0 <= keep_count
      <= window``; ``0`` is a no-op).
    - Bounds invariant (assumed, not clamped inside the kernel): for every active
      sequence, ``first + keep_count <= replay_rows``.
    - Pairing invariant: ``replay_rows`` must exactly match the producing decode
      program's ``geometry["replay_rows"]`` (all section offsets in
      ``gdp_replay_layout`` scale with ``replay_rows``).
    """

    threads = 256
    v_block = 8

    def __init__(self, *, heads: int, channels: int, replay_rows: int):
        self.heads = int(heads)
        self.channels = int(channels)
        self.replay_rows = int(replay_rows)
        self.layout = gdp_replay_layout(self.heads, self.channels, self.replay_rows)

    @cute.jit
    def __call__(
        self,
        state: cute.Pointer,
        replay: cute.Pointer,
        tables: cute.Pointer,
        sequences: Int32,
        layers: Int32,
        slots: Int32,
        stream: cuda.CUstream,
    ):
        if sequences > Int32(0) and layers > Int32(0):
            self.kernel(
                state,
                replay,
                cute.make_tensor(tables, cute.make_layout((3, sequences), stride=(sequences, 1))),
                sequences,
                slots,
            ).launch(
                grid=(self.heads, GDP_V_DIM // self.v_block, sequences * layers),
                block=(self.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        state: cute.Pointer,
        replay: cute.Pointer,
        tables: cute.Tensor,
        sequences: Int32,
        slots: Int32,
    ):
        head = Int64(cute.arch.block_idx()[0])
        z = Int32(cute.arch.block_idx()[2])
        seq = z % sequences
        layer = Int64(z // sequences)
        tidx = Int32(cute.arch.thread_idx()[0])
        lane = tidx & Int32(31)
        warp_id = tidx >> Int32(5)
        v_row = Int64(cute.arch.block_idx()[1]) * Int64(self.v_block) + Int64(warp_id)
        k0 = Int64(lane) * Int64(4)
        slot = Int64(tables[0, seq])
        first = Int64(tables[1, seq])
        keep = Int32(tables[2, seq])
        if slot >= Int64(0) and keep > Int32(0):
            st_addr = (
                Int64(state.toint())
                + (((layer * Int64(slots) + slot) * Int64(self.heads) + head) * Int64(GDP_V_DIM * GDP_K_DIM)
                   + v_row * Int64(GDP_K_DIM)
                   + k0)
                * Int64(4)
            )
            record = Int64(replay.toint()) + layer * Int64(self.layout["bytes"])
            keys_base = record + Int64(self.layout["k"])
            vals_base = record + Int64(self.layout["v"])
            gates_base = record + Int64(self.layout["gates"])
            s0, s1, s2, s3 = ld_global_v4_f32(st_addr)
            for t in cutlass.range(keep, unroll=1):
                row = first + Int64(t)
                rg_addr = (
                    gates_base + ((row * Int64(self.heads) + head) * Int64(1 + GDP_HOUSEHOLDER)) * Int64(4)
                )
                decay, b0, b1, b2 = ld_global_v4_f32(rg_addr)
                s0 = s0 * decay
                s1 = s1 * decay
                s2 = s2 * decay
                s3 = s3 * decay
                betas = (b0, b1, b2)
                for r in cutlass.range_constexpr(GDP_HOUSEHOLDER):
                    rk_addr = (
                        keys_base
                        + (((row * Int64(self.heads) + head) * Int64(GDP_HOUSEHOLDER) + Int64(r))
                           * Int64(GDP_K_DIM)
                           + k0)
                        * Int64(4)
                    )
                    k_0, k_1, k_2, k_3 = ld_global_v4_f32(rk_addr)
                    rv_addr = (
                        vals_base
                        + (((row * Int64(self.heads) + head) * Int64(GDP_HOUSEHOLDER) + Int64(r))
                           * Int64(GDP_V_DIM)
                           + v_row)
                        * Int64(4)
                    )
                    v = cute.make_ptr(Float32, rv_addr, cute.AddressSpace.gmem, assumed_align=4)[Int32(0)]
                    s0, s1, s2, s3 = _gdp_householder_update(
                        s0, s1, s2, s3, k_0, k_1, k_2, k_3, v, betas[r]
                    )
            st_global_v4_f32(st_addr, s0, s1, s2, s3)


class NemoChonkGdpConvCommit:
    """Shifts each sequence's accepted pre-conv rows ``0..keep`` into committed
    ``conv_state`` across every GDP layer at once. All pool offsets are ``Int64``.

    Shares the exact ``tables [3, sequences]`` contract and ``replay_rows``
    pairing invariant documented on ``NemoChonkGdpCommit``:
    ``tables[0, seq] = slot_idx`` (``< 0`` skipped; distinct across active seqs),
    ``tables[1, seq] = first``, ``tables[2, seq] = keep_count``
    (``0 <= keep_count <= window`` and ``first + keep_count <= replay_rows``).
    """

    threads = 256

    def __init__(self, *, heads: int, channels: int, replay_rows: int):
        self.heads = int(heads)
        self.channels = int(channels)
        self.replay_rows = int(replay_rows)
        self.ch_blocks = (self.channels + self.threads - 1) // self.threads
        self.layout = gdp_replay_layout(self.heads, self.channels, self.replay_rows)

    @cute.jit
    def __call__(
        self,
        conv_state: cute.Pointer,
        replay: cute.Pointer,
        tables: cute.Pointer,
        sequences: Int32,
        layers: Int32,
        slots: Int32,
        stream: cuda.CUstream,
    ):
        if sequences > Int32(0) and layers > Int32(0):
            self.kernel(
                conv_state,
                replay,
                cute.make_tensor(tables, cute.make_layout((3, sequences), stride=(sequences, 1))),
                sequences,
                slots,
            ).launch(
                grid=(sequences * layers, self.ch_blocks, 1),
                block=(self.threads, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        conv_state: cute.Pointer,
        replay: cute.Pointer,
        tables: cute.Tensor,
        sequences: Int32,
        slots: Int32,
    ):
        z = Int32(cute.arch.block_idx()[0])
        seq = z % sequences
        layer = Int64(z // sequences)
        ch = Int64(cute.arch.block_idx()[1]) * Int64(self.threads) + Int64(cute.arch.thread_idx()[0])
        if ch >= Int64(self.channels):
            exit_thread()
        slot = Int64(tables[0, seq])
        first = Int64(tables[1, seq])
        keep = Int64(tables[2, seq])
        if slot >= Int64(0):
            if keep > Int64(0):
                c = self.channels
                base = Int64(conv_state.toint()) + (layer * Int64(slots) + slot) * Int64((CONV_TAPS - 1) * c * 2)
                st = cute.make_tensor(
                    cute.make_ptr(BFloat16, base, cute.AddressSpace.gmem, assumed_align=2),
                    cute.make_layout((CONV_TAPS - 1, c), stride=(c, 1)),
                )
                record = Int64(replay.toint()) + layer * Int64(self.layout["bytes"]) + Int64(self.layout["proj"])
                proj = cute.make_tensor(
                    cute.make_ptr(BFloat16, record, cute.AddressSpace.gmem, assumed_align=16),
                    cute.make_layout((self.replay_rows, c), stride=(c, 1)),
                )
                _shift_conv_state(st, proj, first, keep, ch)
