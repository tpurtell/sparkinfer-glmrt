"""NemoChonk (Mistral Large 5) AOT router, post-combine latent RMSNorm, and wire-row quantizer.

* ``compile_nemochonk_router_aot``: ``NORMALIZED_SIGMOID`` top-k router over FP32 logits and
  FP32 load-balancing biases in either ``"score"`` space (Nano-95B: ``sigmoid(logits) + bias``)
  or ``"logit"`` space (Flash-422B: ``logits + bias``). Both ``routed_scale`` and ``bias_space``
  are required keyword arguments (no silent cross-variant defaults). Keys are bit-ordered via
  IEEE-754 order-preserving signed ``int32`` (matching ``families.nemochonk.ops.sigmoid_bias_routing``
  and Mistral vLLM ``moe.py:sigmoid_bias_topk``): NaN keys sort as ``+inf``, ``+0.0`` beats
  ``-0.0``, ties break deterministically to the lower expert ID, and chosen slots are masked
  with ``INT32_MIN`` so even all-``-inf`` rows select distinct expert IDs. Selected weights
  are unbiased ``sigmoid(logits)``, normalized by their sum and multiplied by ``routed_scale``.
  Intentional serving-safety divergence from ``ops.py`` / vLLM ``moe.py:96``: when all selected
  sigmoid scores underflow so ``denom == 0.0``, output weights are guarded to ``0.0`` rather
  than ``NaN``.
* ``compile_nemochonk_latent_rmsnorm_aot``: single-pass 128-bit vectorized BF16 RMSNorm in
  FP32 with a single final BF16 cast: ``(x.f32 * rsqrt(mean(x.f32^2) + eps) * weight.f32).bf16``
  (matching ``families.nemochonk.ops.rms_norm`` for Nano latent 768 and Flash latent 1536).
* ``compile_nemochonk_expert_input_quant_aot``: BF16 latent rows -> FP8 K32 wire rows
  (``amax_floor=0.0``, bit-identical to coordinator ``wire=False`` W4A8). Uses FlashInfer's
  ``pow2_ceil_ue8m0`` scale rounding (differs from ``ops.py:225``'s subnormal flush only when
  ``amax <= 448 * 2^-127`` ~2.63e-36); for an all-zero block, ``_MXFP8RowsQuantLaunch`` writes
  UE8M0 byte ``127`` (``1.0``) with zero payload rather than ``ops.py``'s byte ``0`` (decoded
  values are identically ``0.0``).

All kernels use 64-bit ``Int64`` row addressing, zero scratch/allocation at launch, support
``live_rows=True`` for CUDA-graphed decode/verify buckets, and are bitwise row-invariant.
"""

from __future__ import annotations

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch

from b12x._lib.intrinsics import (
    div_rn_f32,
    ld_global_v4_u32,
    pack_f32x2_to_bfloat2,
    st_global_v4_u32,
)
from b12x._lib.quant.mxfp8_rows import compile_mxfp8_rows_quant_aot
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo

from ._common import AotProgram, Operand, Scalar, compile_program
from ._glm_kernels import _block_sum, _reduction_storage, _rsqrt
from ._live_rows import exit_thread, issue_live_rows, load_live_rows, load_value_held, resolve_live_rows, with_live_rows

__all__ = [
    "compile_nemochonk_expert_input_quant_aot",
    "compile_nemochonk_latent_rmsnorm_aot",
    "compile_nemochonk_router_aot",
]


_KEY_EMPTY = -2147483648  # INT32_MIN: strictly below ordered(-inf) == -2139095041


@dsl_user_op
def _f32_as_ordered_i32(value: Float32, *, loc=None, ip=None) -> Int32:
    """Map any non-NaN IEEE-754 float32 to a strictly order-preserving signed int32.

    Matches vLLM ``moe.py:76-77`` and ``families.nemochonk.ops.sigmoid_bias_routing``:
    ``bits < 0 ? (bits ^ 0x7FFFFFFF) : bits``. Satisfies:
    ``INT32_MIN (-2147483648) < -inf (-2139095041) < ... < -0.0 (-1) < +0.0 (0) < ... < +inf (+2139095040)``.
    """
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Float32(value).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b32 bits;
                .reg .s32 sbits, flipped;
                .reg .pred p_neg;
                mov.b32 bits, $1;
                mov.b32 sbits, bits;
                setp.lt.s32 p_neg, sbits, 0;
                xor.b32 flipped, bits, 2147483647;
                selp.s32 $0, flipped, sbits, p_neg;
            }
            """,
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _router_storage(warps: int):
    class Storage:
        pass

    Storage.__annotations__ = {
        "keys": cute.struct.Align[cute.struct.MemRange[Int32, warps], 16],
        "vals": cute.struct.Align[cute.struct.MemRange[Float32, warps], 16],
        "ids": cute.struct.Align[cute.struct.MemRange[Int32, warps], 16],
    }
    return cute.struct(Storage)


class _NemoChonkRouter:
    threads = 128

    def __init__(self, experts: int, topk: int, routed_scale: float, bias_space: str):
        self.experts = int(experts)
        self.topk = int(topk)
        self.routed_scale = float(routed_scale)
        self.bias_space = str(bias_space)
        self.logit_bias = self.bias_space == "logit"

    @cute.jit
    def _launch(
        self,
        logits: cute.Pointer,
        bias: cute.Pointer,
        ids: cute.Pointer,
        weights: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if const_expr(live_rows_ptr is None):
            self.kernel(logits, bias, ids, weights).launch(
                grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream
            )
        else:
            self.kernel(logits, bias, ids, weights, rows, live_rows_ptr).launch(
                grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream
            )

    @cute.jit
    def __call__(
        self,
        logits: cute.Pointer,
        bias: cute.Pointer,
        ids: cute.Pointer,
        weights: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(logits, bias, ids, weights, rows, stream)

    @cute.kernel
    def kernel(
        self,
        logits: cute.Pointer,
        bias: cute.Pointer,
        ids: cute.Pointer,
        weights: cute.Pointer,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        row = Int64(cute.arch.block_idx()[0])
        tid = Int32(cute.arch.thread_idx()[0])
        warp_id = tid // Int32(32)
        lane = tid % Int32(32)
        raw_live = rows
        if const_expr(live_rows_ptr is not None):
            raw_live = issue_live_rows(rows, live_rows_ptr)

        slots = (self.experts + self.threads - 1) // self.threads
        keys = cute.make_rmem_tensor((slots,), Int32)
        sigs = cute.make_rmem_tensor((slots,), Float32)
        selected = cute.make_rmem_tensor((self.topk,), Float32)

        warps = self.threads // 32
        storage = utils.SmemAllocator().allocate(_router_storage(warps))
        sm_keys = storage.keys.get_tensor(cute.make_layout((warps,)))
        sm_vals = storage.vals.get_tensor(cute.make_layout((warps,)))
        sm_ids = storage.ids.get_tensor(cute.make_layout((warps,)))

        for j in cutlass.range_constexpr(slots):
            expert = tid + Int32(j * self.threads)
            ordered_key = Int32(_KEY_EMPTY)
            sig = Float32(0.0)
            if expert < Int32(self.experts):
                if const_expr(live_rows_ptr is None):
                    value = Float32(logits[row * Int64(self.experts) + Int64(expert)])
                    b = Float32(bias[Int64(expert)])
                else:
                    value = load_value_held(logits, row * Int64(self.experts) + Int64(expert))
                    b = load_value_held(bias, Int64(expert))
                sig = div_rn_f32(Float32(1.0), Float32(1.0) + cute.math.exp(-value, fastmath=False))
                if const_expr(self.logit_bias):
                    key = value + b
                else:
                    key = sig + b
                # Match ops.py:977 / moe.py:75-78: NaN keys sort as +inf, +0.0 > -0.0, lower ID wins ties.
                if key != key:
                    key = Float32(float("inf"))
                ordered_key = _f32_as_ordered_i32(key)
            keys[j] = ordered_key
            sigs[j] = sig

        if const_expr(live_rows_ptr is not None):
            if row >= Int64(resolve_live_rows(raw_live, rows)):
                if tid < Int32(self.topk):
                    ids[row * Int64(self.topk) + Int64(tid)] = Int32(-1)
                    weights[row * Int64(self.topk) + Int64(tid)] = Float32(0.0)
                exit_thread()

        for choice in cutlass.range_constexpr(self.topk):
            best = Int32(_KEY_EMPTY)
            index = Int32(2147483647)
            for j in cutlass.range_constexpr(slots):
                candidate = tid + Int32(j * self.threads)
                if candidate < Int32(self.experts) and keys[j] != Int32(_KEY_EMPTY):
                    if keys[j] > best or (keys[j] == best and candidate < index):
                        best = keys[j]
                        index = candidate
            for shift in cutlass.range_constexpr(5):
                other = Int32(cute.arch.shuffle_sync_bfly(best, offset=1 << shift))
                other_id = Int32(cute.arch.shuffle_sync_bfly(index, offset=1 << shift))
                if other > best or (other == best and other_id < index):
                    best = other
                    index = other_id
            if lane == Int32(0):
                sm_keys[warp_id] = best
                sm_ids[warp_id] = index
            cute.arch.sync_threads()

            best = sm_keys[0]
            index = sm_ids[0]
            for w in cutlass.range_constexpr(1, warps):
                other = sm_keys[w]
                other_id = sm_ids[w]
                if other > best or (other == best and other_id < index):
                    best = other
                    index = other_id
            cute.arch.sync_threads()

            # Exactly one thread owns `index`; mask it with INT32_MIN and broadcast its sigmoid score.
            chosen_sig = Float32(0.0)
            for j in cutlass.range_constexpr(slots):
                if tid + Int32(j * self.threads) == index:
                    chosen_sig = sigs[j]
                    keys[j] = Int32(_KEY_EMPTY)
            for shift in cutlass.range_constexpr(5):
                chosen_sig = chosen_sig + Float32(cute.arch.shuffle_sync_bfly(chosen_sig, offset=1 << shift))
            if lane == Int32(0):
                sm_vals[warp_id] = chosen_sig
            cute.arch.sync_threads()

            total_sig = Float32(0.0)
            for w in cutlass.range_constexpr(warps):
                total_sig = total_sig + sm_vals[w]
            cute.arch.sync_threads()

            selected[choice] = total_sig
            if tid == Int32(0):
                ids[row * Int64(self.topk) + Int64(choice)] = index

        if tid == Int32(0):
            denom = Float32(0.0)
            for choice in cutlass.range_constexpr(self.topk):
                denom = denom + selected[choice]
            for choice in cutlass.range_constexpr(self.topk):
                # Intentional serving-safety guard (differs from ops.py / vLLM moe.py:96,
                # which divide directly and return NaN if all top-k sigmoid scores underflow to 0).
                w_out = Float32(0.0)
                if denom > Float32(0.0):
                    w_out = div_rn_f32(selected[choice], denom) * Float32(self.routed_scale)
                weights[row * Int64(self.topk) + Int64(choice)] = w_out


class _NemoChonkRouterLive:
    def __init__(self, inner: _NemoChonkRouter):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        logits: cute.Pointer,
        bias: cute.Pointer,
        ids: cute.Pointer,
        weights: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(logits, bias, ids, weights, rows, stream, live_rows_ptr=live_rows_ptr)


class _NemoChonkLatentRmsNorm:
    """Single-pass 128-bit vectorized BF16 RMSNorm matching ``families.nemochonk.ops.rms_norm``."""

    def __init__(self, hidden: int):
        self.hidden = int(hidden)
        if self.hidden <= 0 or self.hidden % 64 != 0:
            raise ValueError("NemoChonk latent RMSNorm requires a positive multiple-of-64 hidden width")
        self.vecs = self.hidden // 8
        if self.vecs <= 256 and self.vecs % 32 == 0:
            # 768 -> 96 threads (3 warps, 1 vec/thread); 1536 -> 192 threads (6 warps, 1 vec/thread).
            self.threads = self.vecs
        else:
            self.threads = 256
        self.warps = self.threads // 32
        self.vecs_per_thread = (self.vecs + self.threads - 1) // self.threads

    @cute.jit
    def _launch(
        self,
        x: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        eps: Float32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if const_expr(live_rows_ptr is None):
            self.kernel(x, weight, out, eps).launch(
                grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream
            )
        else:
            self.kernel(x, weight, out, eps, rows, live_rows_ptr).launch(
                grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream
            )

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        self._launch(x, weight, out, rows, eps, stream)

    @cute.kernel
    def kernel(
        self,
        x: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        eps: Float32,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        row = Int32(cute.arch.block_idx()[0])
        if const_expr(live_rows_ptr is not None):
            if row >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        tid = Int32(cute.arch.thread_idx()[0])
        storage = utils.SmemAllocator().allocate(_reduction_storage(1, self.warps))
        sums = storage.sums.get_tensor(cute.make_layout((1, self.warps), stride=(self.warps, 1)))

        row_bytes = Int64(row) * Int64(self.hidden * 2)
        x_base = Int64(x.toint()) + row_bytes
        w_base = Int64(weight.toint())
        out_base = Int64(out.toint()) + row_bytes

        vals = cute.make_rmem_tensor((self.vecs_per_thread * 8,), Float32)
        sq = Float32(0.0)
        for it in cutlass.range_constexpr(self.vecs_per_thread):
            v_idx = tid + Int32(it * self.threads)
            if const_expr(self.vecs % self.threads == 0) or v_idx < Int32(self.vecs):
                words = ld_global_v4_u32(x_base + Int64(v_idx) * Int64(16))
                for wi in cutlass.range_constexpr(4):
                    lo = _bf16_lo(words[wi])
                    hi = _bf16_hi(words[wi])
                    vals[it * 8 + 2 * wi] = lo
                    vals[it * 8 + 2 * wi + 1] = hi
                    sq = sq + lo * lo + hi * hi

        total = _block_sum(sq, sums, Int32(0), self.warps)
        inv = _rsqrt(div_rn_f32(total, Float32(self.hidden)) + eps)

        for it in cutlass.range_constexpr(self.vecs_per_thread):
            v_idx = tid + Int32(it * self.threads)
            if const_expr(self.vecs % self.threads == 0) or v_idx < Int32(self.vecs):
                w_words = ld_global_v4_u32(w_base + Int64(v_idx) * Int64(16))
                packed = cute.make_rmem_tensor((4,), Uint32)
                for wi in cutlass.range_constexpr(4):
                    w0 = _bf16_lo(w_words[wi])
                    w1 = _bf16_hi(w_words[wi])
                    y0 = vals[it * 8 + 2 * wi] * inv * w0
                    y1 = vals[it * 8 + 2 * wi + 1] * inv * w1
                    packed[wi] = pack_f32x2_to_bfloat2(y0, y1)
                st_global_v4_u32(
                    out_base + Int64(v_idx) * Int64(16),
                    packed[0],
                    packed[1],
                    packed[2],
                    packed[3],
                )


class _NemoChonkLatentRmsNormLive:
    def __init__(self, inner: _NemoChonkLatentRmsNorm):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(x, weight, out, rows, eps, stream, live_rows_ptr=live_rows_ptr)


def _check_live(live_rows) -> None:
    if not isinstance(live_rows, bool):
        raise ValueError(f"live_rows must be a bool, got {live_rows!r}")


def compile_nemochonk_router_aot(
    *,
    experts: int = 512,
    topk: int = 10,
    routed_scale: float,
    bias_space: str,
    max_rows: int = 4096,
    live_rows: bool = False,
) -> AotProgram:
    """NemoChonk ``NORMALIZED_SIGMOID`` top-k router (``routed_scale`` & ``bias_space`` required).

    ``bias_space`` must be ``'score'`` (Nano-95B) or ``'logit'`` (Flash-422B).
    Zero-denominator guard outputs ``0.0`` weights rather than ``NaN`` when all
    selected sigmoid scores underflow to zero.
    """
    _check_live(live_rows)
    if (
        type(experts) is not int
        or not 1 <= experts <= 4096
        or type(topk) is not int
        or not 1 <= topk <= min(experts, 16)
        or not math.isfinite(routed_scale)
        or routed_scale <= 0.0
        or bias_space not in ("score", "logit")
        or type(max_rows) is not int
        or not 1 <= max_rows <= 2**31 - 1
    ):
        raise ValueError("invalid NemoChonk routing geometry")
    router = _NemoChonkRouter(experts, topk, routed_scale, bias_space)
    return compile_program(
        _NemoChonkRouterLive(router) if live_rows else router,
        name=f"nemochonk_router_{bias_space}",
        operands=with_live_rows(
            (
                Operand("logits", torch.float32, f"[rows,{experts}]"),
                Operand("bias", torch.float32, f"[{experts}]"),
                Operand("ids", torch.int32, f"[rows,{topk}]", "out"),
                Operand("weights", torch.float32, f"[rows,{topk}]", "out"),
            ),
            live_rows,
        ),
        scalars=(Scalar("rows"),),
        key=("nemochonk_router", 2, experts, topk, float(routed_scale), bias_space, max_rows)
        + (("live_rows",) if live_rows else ()),
        geometry=dict(
            experts=experts,
            topk=topk,
            routed_scale=float(routed_scale),
            bias_space=bias_space,
            max_rows=max_rows,
            **({"live_rows": True} if live_rows else {}),
        ),
        doc=__doc__,
    )


def compile_nemochonk_latent_rmsnorm_aot(*, hidden: int = 768, live_rows: bool = False) -> AotProgram:
    """Post-combine latent RMSNorm matching ``families.nemochonk.ops.rms_norm``."""
    _check_live(live_rows)
    if type(hidden) is not int or hidden <= 0 or hidden % 64 != 0:
        raise ValueError("NemoChonk latent RMSNorm requires a positive multiple-of-64 hidden width")
    norm = _NemoChonkLatentRmsNorm(hidden)
    return compile_program(
        _NemoChonkLatentRmsNormLive(norm) if live_rows else norm,
        name=f"nemochonk_latent_rmsnorm_h{hidden}",
        operands=with_live_rows(
            (
                Operand("x", torch.bfloat16, f"[rows,{hidden}]"),
                Operand("weight", torch.bfloat16, f"[{hidden}]"),
                Operand("out", torch.bfloat16, f"[rows,{hidden}]", "out"),
            ),
            live_rows,
        ),
        scalars=(Scalar("rows"), Scalar("eps", "float32")),
        key=("nemochonk_latent_rmsnorm", 1, hidden) + (("live_rows",) if live_rows else ()),
        geometry=dict(hidden=hidden, **({"live_rows": True} if live_rows else {})),
        doc="Post-combine latent BF16 RMSNorm (FP32 variance and weight product, single BF16 cast).",
    )


def compile_nemochonk_expert_input_quant_aot(
    *,
    hidden: int = 768,
    amax_floor: float = 0.0,
    live_rows: bool = False,
) -> AotProgram:
    """BF16 latent rows -> FP8 K32 wire rows (``[rows, H + H/32]``) for Spark ingress."""
    _check_live(live_rows)
    if type(hidden) is not int or hidden <= 0 or hidden % 128 != 0:
        raise ValueError("NemoChonk expert input quant requires positive 128-aligned hidden width")
    amax_floor = float(amax_floor)
    if not math.isfinite(amax_floor) or not 0.0 <= amax_floor <= 1.0:
        raise ValueError("amax_floor must be finite and in [0, 1]")
    compiled = compile_mxfp8_rows_quant_aot(
        size_k=hidden,
        expected_m=80,
        amax_floor=amax_floor,
        wire_rows=True,
        live_rows=live_rows,
    )
    return AotProgram(
        name=f"nemochonk_expert_input_quant_h{hidden}",
        compiled=compiled,
        operands=with_live_rows(
            (
                Operand("source_ptr", torch.bfloat16, f"[rows,{hidden}]"),
                Operand(
                    "values_ptr",
                    torch.uint32,
                    f"[rows,{(hidden + hidden // 32) // 4}] (u8 [rows,{hidden + hidden // 32}])",
                    "out",
                    align=4,
                ),
                Operand("scale_rows_ptr", torch.uint8, "values_ptr + H", "out", align=4),
                Operand("scale_mma_ptr", torch.uint8, "unused", "in"),
            ),
            live_rows,
        ),
        scalars=(Scalar("m"), Scalar("grid_x")),
        geometry=dict(
            hidden=hidden,
            row_bytes=hidden + hidden // 32,
            expected_m=80,
            amax_floor=amax_floor,
            exact_row_cap=2**31 - 1,
            **({"live_rows": True} if live_rows else {}),
        ),
        doc=(
            "BF16 latent rows -> FP8 K32 wire rows (amax_floor=0.0, bit-identical to coordinator "
            "wire=False; FlashInfer pow2_ceil_ue8m0 and byte-127 scale on all-zero blocks)."
        ),
    )
