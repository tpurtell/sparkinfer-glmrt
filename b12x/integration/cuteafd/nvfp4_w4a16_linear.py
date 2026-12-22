"""General dynamic-shape ModelOpt ``W4A16_NVFP4`` dense linear AOT program.

Computes ``out[r, o] = (x[r, :] . W_deq[o, :])`` for BF16 activations
``x [rows, k]`` and raw row-major ModelOpt ``W4A16_NVFP4`` weights directly as
stored in safetensors (zero host repack, zero expanded weight cache):

* ``weight``         ``uint8 [n, k/2]`` row-major packed E2M1 nibbles
                     (low nibble = even ``k``, high nibble = odd ``k``)
* ``weight_scale``   ``uint8 [n, k/16]`` row-major FP8 E4M3FN group scales
                     (``group_size = 16``)
* ``weight_scale_2`` ``float32 [1]`` per-tensor scalar on device
                     (``global_scale_kind='multiplier'``:
                     ``W_deq = E2M1 * E4M3FN * weight_scale_2``;
                     ``'reciprocal'`` divides by ``weight_scale_2``)
* ``out``            ``bf16`` or ``f32`` ``[rows, out_stride]`` (writes columns
                     ``0..n`` with row pitch ``out_stride >= n``, supporting
                     direct slice writes into concatenated ``qkv`` / ``gate_up``
                     buffers without staging copies)
* ``live_rows_ptr``  optional trailing ``int32 [1]`` (``live_rows=True``) for
                     zero-waste bucketed CUDA graphs; padded rows past
                     ``*live_rows_ptr`` are never written.

Scalars: ``(rows, k, n, out_stride)`` (all ``int32``), then ``stream``.
Zero scratch memory is required.

Numerics & strict row-count bitwise invariance:

* Every finite ``E2M1 * E4M3FN`` product is exactly representable in BF16
  (2-bit x 4-bit significand = 6 bits <= 8-bit BF16 significand, exponent
  within ``[-10, 11]``). On SM120a/SM121a, weights widen inline in registers
  via ``cvt.rn.bf16x2.e2m1x2``, ``cvt.rn.bf16x2.e4m3x2``, and ``mul.bf16x2``
  before feeding ``mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32``.
* Three zero-spill SM12x kernels share one single compiled binary and dispatch
  strictly by runtime ``(rows, n)`` (never placing live ``rows`` in compile or
  cache keys):

  - ``16x8`` (4 warps, 1.5 KiB SMEM, ``<= 56`` regs, 9 CTAs/SM): low-M decode
    (``rows < 16``, ``rows == 16`` with ``n < 16384``, and narrow-N
    ``rows <= 32, n <= 3072``).
  - ``32x128`` (8 warps = 2 N-warps x 4 K-warps, 32 KiB double-buffered
    conflict-free SMEM): mid-M and wave-balanced high-M.
  - ``64x128`` (8 warps = 2 N-warps x 4 K-warps, 64 KiB double-buffered
    conflict-free SMEM): high-M wide-N and large-M compute-bound regime.

* Every kernel uses M-major grid ordering (``blockIdx.x`` = M-tile,
  ``blockIdx.y`` = N-tile) and executes the identical 4-stripe strided
  ``K=128`` block walk (stripe ``kw`` visits ``kb = kw, kw + 4, ...``), the
  identical intra-block MMA step order, the identical pinned ascending
  ``add.rn.f32`` warp reduction ``(((p0 + p1) + p2) + p3)``, and the identical
  ``mul.rn.f32`` / ``div_rn_f32`` ``weight_scale_2`` epilogue. Consequently
  every row ``r`` produces bit-identical output across all live batch sizes
  ``1..2^31-1``, across all ``N`` slices, and across bucketed ``live_rows``
  CUDA graph replays.
* All row/column-scaled byte offsets use 64-bit ``Int64`` arithmetic.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.memory as cutlass_memory
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    bf16_mma_m16n8k16_f32,
    div_rn_f32,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_v2_f32,
)
from ._common import AotProgram, Operand, Scalar, compile_program
from ._live_rows import exit_thread, load_live_rows, with_live_rows

__all__ = [
    "NVFP4_W4A16_GROUP_SIZE",
    "NVFP4_W4A16_K_ALIGNMENT",
    "NVFP4_W4A16_LINEAR_ABI_VERSION",
    "NVFP4_W4A16_MAX_N",
    "Nvfp4W4A16Linear",
    "compile_nvfp4_w4a16_linear_aot",
    "dequantize_nvfp4_w4a16_reference",
    "nvfp4_w4a16_linear_operands",
    "nvfp4_w4a16_linear_scalars",
]

NVFP4_W4A16_LINEAR_ABI_VERSION = 1
NVFP4_W4A16_GROUP_SIZE = 16
NVFP4_W4A16_K_ALIGNMENT = 128
_TILE_M = 16
_TILE_N = 8
NVFP4_W4A16_MAX_N = 65535 * _TILE_N
_WARPS = 4
_TILED_MIN_ROWS = 16  # M=16 when n >= 16384; M>=17 for n > 3072; M>=33 for n <= 3072
_TILED_WIDE_N_AT_16 = 16384
_TILED_NARROW_N_MAX = 3072
_TILED_64_MIN_ROWS = 128
_TILED_64_ALL_N_MIN_ROWS = 384
_TILED_64_WIDE_N = 16384
_TILED_64_MID_MAX_ROWS = 192
_TILED_64_MID_MIN_N = 4096
_TILED_64_MID_MAX_N = 8192
_E2M1_LUT = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def _output_types(output: str):
    if output not in ("bf16", "f32"):
        raise ValueError(f"output must be 'bf16' or 'f32', got {output!r}")
    if output == "bf16":
        return torch.bfloat16, BFloat16
    return torch.float32, Float32


def _validate_global_scale_kind(global_scale_kind: str) -> str:
    if global_scale_kind not in ("multiplier", "reciprocal"):
        raise ValueError(
            f"global_scale_kind must be 'multiplier' or 'reciprocal', got {global_scale_kind!r}"
        )
    return global_scale_kind


def _validate_live_rows(live_rows: object) -> bool:
    if not isinstance(live_rows, bool):
        raise ValueError(f"live_rows must be a bool, got {type(live_rows).__name__}")
    return live_rows


def _validate_runtime_scalars(scalars) -> None:
    rows, k, n, out_stride = (int(v) for v in scalars)
    if any(v > 2**31 - 1 for v in (rows, k, n, out_stride)):
        raise ValueError("nvfp4_w4a16_linear scalars must fit int32")
    if rows < 0:
        raise ValueError(f"rows must be non-negative, got {rows}")
    if k <= 0 or (k % NVFP4_W4A16_K_ALIGNMENT) != 0:
        raise ValueError(
            f"k must be a positive multiple of {NVFP4_W4A16_K_ALIGNMENT}, got {k}"
        )
    if n <= 0 or n > NVFP4_W4A16_MAX_N:
        raise ValueError(f"n must be in 1..{NVFP4_W4A16_MAX_N}, got {n}")
    if out_stride < n:
        raise ValueError(f"out_stride ({out_stride}) must be >= n ({n})")


def nvfp4_w4a16_linear_operands(
    *, output: str = "bf16", live_rows: bool = False
) -> tuple[Operand, ...]:
    """Pointer ABI of ``nvfp4_w4a16_linear``."""
    _validate_live_rows(live_rows)
    out_torch_dtype, _ = _output_types(output)
    operands = (
        Operand("x", torch.bfloat16, "[rows,k]", "in", align=16, note="BF16 activations"),
        Operand(
            "weight",
            torch.uint8,
            "[n,k/2]",
            "in",
            align=16,
            note="row-major packed E2M1 weights (low nibble even k, high nibble odd k)",
        ),
        Operand(
            "weight_scale",
            torch.uint8,
            "[n,k/16]",
            "in",
            align=8,
            note="row-major FP8 E4M3FN group-16 scales straight from safetensors",
        ),
        Operand(
            "weight_scale_2",
            torch.float32,
            "[1]",
            "in",
            align=4,
            note="per-tensor FP32 weight_scale_2 on device",
        ),
        Operand(
            "out",
            out_torch_dtype,
            "[rows,out_stride]",
            "out",
            align=2 if out_torch_dtype == torch.bfloat16 else 4,
            note="row-major output; writes columns 0..n with row pitch out_stride",
        ),
    )
    return with_live_rows(operands, live_rows)


def nvfp4_w4a16_linear_scalars() -> tuple[Scalar, ...]:
    """Scalar launch arguments of ``nvfp4_w4a16_linear``."""
    return (
        Scalar("rows", "int32", note="live row count (or bucket capacity when live_rows=True)"),
        Scalar("k", "int32", note="input width (positive multiple of 128)"),
        Scalar("n", "int32", note="output width (positive)"),
        Scalar("out_stride", "int32", note="output row pitch in elements (>= n)"),
    )


def dequantize_nvfp4_w4a16_reference(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor | float,
    *,
    global_scale_kind: str = "multiplier",
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Reference dequantizer for ModelOpt ``W4A16_NVFP4`` row-major weights.

    Reconstructs ``W_deq[n, k] = E2M1(weight) * E4M3FN(weight_scale) * scale_2``
    (or ``/ scale_2`` when ``global_scale_kind='reciprocal'``) in ``dtype``
    (default FP64 for oracle checks). Never caches weights.
    """
    _validate_global_scale_kind(global_scale_kind)
    if weight.ndim != 2 or weight.dtype != torch.uint8:
        raise ValueError(
            f"weight must be 2D uint8 [N, K/2], got shape={tuple(weight.shape)} dtype={weight.dtype}"
        )
    n, k_half = map(int, weight.shape)
    k = k_half * 2
    if k % NVFP4_W4A16_GROUP_SIZE != 0:
        raise ValueError(f"NVFP4 K={k} must be divisible by {NVFP4_W4A16_GROUP_SIZE}")
    if weight_scale.ndim != 2 or tuple(weight_scale.shape) != (n, k // NVFP4_W4A16_GROUP_SIZE):
        raise ValueError(
            f"weight_scale must have shape {(n, k // NVFP4_W4A16_GROUP_SIZE)}, "
            f"got {tuple(weight_scale.shape)}"
        )
    if weight_scale.dtype == torch.uint8:
        scale_f8 = weight_scale.view(torch.float8_e4m3fn)
    elif weight_scale.dtype == torch.float8_e4m3fn:
        scale_f8 = weight_scale
    else:
        raise ValueError(
            f"weight_scale must be uint8 or float8_e4m3fn, got {weight_scale.dtype}"
        )

    lut = torch.tensor(_E2M1_LUT, dtype=dtype, device=weight.device)
    w_i64 = weight.to(torch.int64)
    lo = lut[w_i64 & 0xF]
    hi = lut[(w_i64 >> 4) & 0xF]
    unpacked = torch.stack((lo, hi), dim=-1).reshape(n, k)
    block_scales = scale_f8.to(dtype).repeat_interleave(NVFP4_W4A16_GROUP_SIZE, dim=1)
    if isinstance(weight_scale_2, torch.Tensor):
        if weight_scale_2.numel() != 1:
            raise ValueError("weight_scale_2 must be scalar")
        s2 = weight_scale_2.reshape(()).to(dtype=dtype, device=weight.device)
    else:
        s2 = torch.tensor(float(weight_scale_2), dtype=dtype, device=weight.device)
    if global_scale_kind == "reciprocal":
        s2 = torch.ones_like(s2) / s2
    return (unpacked * block_scales) * s2


# ---------------------------------------------------------------------------
# PTX helpers (SM120a / SM121a)
# ---------------------------------------------------------------------------


@dsl_user_op
def _ld_stream_v4(address: Int64, *, loc=None, ip=None):
    """16-byte streaming weight load with L1::no_allocate (side-effecting for prefetch order)."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(address).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _ld_cached_u16(address: Int64, *, loc=None, ip=None) -> Uint32:
    """2-byte read-only load of two adjacent E4M3 group scales (cached in L1/L2)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(address).ir_value(loc=loc, ip=ip)],
            "{ .reg .u16 s; ld.global.nc.u16 s, [$1]; cvt.u32.u16 $0, s; }",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_cached_f32(address: Int64, *, loc=None, ip=None) -> Float32:
    """4-byte read-only scalar FP32 load (weight_scale_2)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(address).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.f32 $0, [$1];",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_cached_pred_v4(address: Int64, r: Int32, rows: Int32, *, loc=None, ip=None):
    """Predicated 16-byte L1-cached BF16 activation load (returns zeros when r >= rows)."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Int64(address).ir_value(loc=loc, ip=ip),
            Int32(r).ir_value(loc=loc, ip=ip),
            Int32(rows).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred p; setp.lt.s32 p, $5, $6; "
        "mov.b32 $0, 0; mov.b32 $1, 0; mov.b32 $2, 0; mov.b32 $3, 0; "
        "@p ld.global.nc.L1::evict_last.v4.u32 {$0, $1, $2, $3}, [$4]; }",
        "=r,=r,=r,=r,l,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _e4m3x2_to_bf16x2_pair(sf_u16_in_u32: Uint32, *, loc=None, ip=None):
    """Widen two packed E4M3FN scale bytes ``{s_lo, s_hi}`` to ``({s_lo, s_lo}, {s_hi, s_hi})`` bf16x2."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(sf_u16_in_u32).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b16 sf;
            .reg .b32 both;
            cvt.u16.u32 sf, $2;
            cvt.rn.bf16x2.e4m3x2 both, sf;
            prmt.b32 $0, both, both, 0x1010;
            prmt.b32 $1, both, both, 0x3232;
        }
        """,
        "=r,=r,r",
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
def _nvfp4x8_scaled_bf16x2x4(word: Uint32, sf_bf16x2: Uint32, *, loc=None, ip=None):
    """Exact SM12x widening of 8 packed E2M1 weights (4 bytes) * duplicated E4M3 bf16x2 scale.

    Byte 0 low/high nibbles -> ``$0`` (k0, k1); byte 1 -> ``$1`` (k2, k3);
    byte 2 -> ``$2`` (k4, k5); byte 3 -> ``$3`` (k6, k7).
    """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Uint32(word).ir_value(loc=loc, ip=ip), Uint32(sf_bf16x2).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b8 q0, q1, q2, q3;
            .reg .b32 w1, w2, w3, v0, v1, v2, v3;
            cvt.u8.u32 q0, $4;
            shr.u32 w1, $4, 8;
            cvt.u8.u32 q1, w1;
            shr.u32 w2, $4, 16;
            cvt.u8.u32 q2, w2;
            shr.u32 w3, $4, 24;
            cvt.u8.u32 q3, w3;
            cvt.rn.bf16x2.e2m1x2 v0, q0;
            cvt.rn.bf16x2.e2m1x2 v1, q1;
            cvt.rn.bf16x2.e2m1x2 v2, q2;
            cvt.rn.bf16x2.e2m1x2 v3, q3;
            mul.bf16x2 $0, v0, $5;
            mul.bf16x2 $1, v1, $5;
            mul.bf16x2 $2, v2, $5;
            mul.bf16x2 $3, v3, $5;
        }
        """,
        "=r,=r,=r,=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _st_shared_v4_f32(addr: Int32, a: Float32, b: Float32, c: Float32, d: Float32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip)]
        + [Float32(v).ir_value(loc=loc, ip=ip) for v in (a, b, c, d)],
        "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
        "r,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_v4_f32(addr: Int32, *, loc=None, ip=None):
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _add_rn_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """Pinned IEEE-754 RNE FP32 add so warp fold order never drifts across tiles."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mul_rn_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """Pinned IEEE-754 RNE FP32 multiply for the weight_scale_2 epilogue."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pack_bf16x2_rn(x0: Float32, x1: Float32, *, loc=None, ip=None) -> Uint32:
    """Pack two FP32 values into bf16x2 with exact RNE rounding."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(x0).ir_value(loc=loc, ip=ip), Float32(x1).ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _cp_async_cg_16_zfill(
    smem_addr: Int32,
    smem_off: cutlass.Constexpr,
    gmem_addr: Int64,
    gmem_off: cutlass.Constexpr,
    src_size: Int32,
    *,
    loc=None,
    ip=None,
):
    """16-byte L2-prefetched async global->shared copy with zero-fill when src_size == 0."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(src_size).ir_value(loc=loc, ip=ip),
        ],
        f"cp.async.cg.shared.global.L2::128B [$0 + {int(smem_off)}], [$1 + {int(gmem_off)}], 16, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_commit(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "cp.async.commit_group;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_wait_group(n: cutlass.Constexpr, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        f"cp.async.wait_group {int(n)};",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _bar_sync_group(bar_id: Int32, thread_count: cutlass.Constexpr, *, loc=None, ip=None):
    """Named barrier synchronizing one K-stripe group (``n_warps * 32`` threads)."""
    llvm.inline_asm(
        None,
        [Int32(bar_id).ir_value(loc=loc, ip=ip)],
        f"bar.sync $0, {int(thread_count)};",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mad_wide_u32(base: Int64, idx: Int32, stride: Int32, *, loc=None, ip=None) -> Int64:
    """Exact 64-bit ``base + uint64(idx) * uint64(stride)`` (keeps address calc inside K-loop)."""
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [
                Int32(idx).ir_value(loc=loc, ip=ip),
                Int32(stride).ir_value(loc=loc, ip=ip),
                Int64(base).ir_value(loc=loc, ip=ip),
            ],
            "mad.wide.u32 $0, $1, $2, $3;",
            "=l,r,r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_shared_v4_u32_offset(smem_addr: Int32, offset: cutlass.Constexpr, *, loc=None, ip=None):
    """16-byte conflict-free SMEM load with compile-time byte offset.

    Marked ``has_side_effects=True`` because double-buffered activation SMEM slots
    are refilled at the same addresses on every K-block behind named barriers.
    """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        f"ld.shared.v4.u32 {{$0, $1, $2, $3}}, [$4 + {int(offset)}];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


# ---------------------------------------------------------------------------
# Low-M 16x8 tile kernel & High-M SMEM-staged bitwise-invariant tiled kernel
# ---------------------------------------------------------------------------


class _Nvfp4W4A16Tile16x8:
    """Low-M 4-warp strided-K128 W4A16 NVFP4 16x8 tensor-core kernel.

    Paired with the ``32x128`` and ``64x128`` ``_Nvfp4W4A16Tiled`` kernels under
    ``Nvfp4W4A16Linear``'s 3-tile runtime dispatch. M-major grid dimensions
    ``(ceil(rows/16), ceil(n/8), 1)`` and per-row predicates establish the
    bitwise reference contract (4-stripe ``K=128`` walk, MMA order, ascending
    ``add.rn.f32`` warp reduction, and FP32 ``weight_scale_2`` epilogue) shared
    identically across all three tiles and every bucketed ``live_rows`` replay.
    """

    warps = _WARPS
    cta_m = _TILE_M
    cta_n = _TILE_N

    def __init__(self, *, out_dtype, reciprocal: bool):
        self.out_dtype = out_dtype
        self.reciprocal = bool(reciprocal)
        self.out_bytes = 2 if out_dtype == BFloat16 else 4

    def _storage(self):
        class Storage:
            pass

        # Warps 1..3 store 4 FP32 accumulators per lane (1536 bytes, 16-byte aligned).
        words = (self.warps - 1) * 32 * 4
        Storage.__annotations__ = {
            "partial": cute.struct.Align[cute.struct.MemRange[Float32, words], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def _store_pair(
        self,
        out: cute.Pointer,
        v0: Float32,
        v1: Float32,
        row: Int32,
        col: Int64,
        live_rows: Int32,
        n: Int32,
        out_stride: Int32,
    ):
        if row < live_rows and col < Int64(n):
            base = Int64(out.toint()) + (Int64(row) * Int64(out_stride) + col) * Int64(self.out_bytes)
            if col + Int64(1) < Int64(n) and (base & Int64(self.out_bytes * 2 - 1)) == Int64(0):
                if const_expr(self.out_dtype == BFloat16):
                    st_global_u32(base, _pack_bf16x2_rn(v0, v1))
                else:
                    st_global_v2_f32(base, v0, v1)
            else:
                p0 = cute.make_ptr(
                    self.out_dtype, base, cute.AddressSpace.gmem, assumed_align=self.out_bytes
                )
                p0[0] = v0.to(self.out_dtype)
                if col + Int64(1) < Int64(n):
                    p1 = cute.make_ptr(
                        self.out_dtype,
                        base + Int64(self.out_bytes),
                        cute.AddressSpace.gmem,
                        assumed_align=self.out_bytes,
                    )
                    p1[0] = v1.to(self.out_dtype)

    @cute.jit
    def _launch(
        self,
        x: cute.Pointer,
        weight: cute.Pointer,
        weight_scale: cute.Pointer,
        weight_scale_2: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        k: Int32,
        n: Int32,
        out_stride: Int32,
        grid_m: Int32,
        grid_n: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if const_expr(live_rows_ptr is None):
            self.kernel(
                x, weight, weight_scale, weight_scale_2, out, rows, k, n, out_stride
            ).launch(
                grid=(grid_m, grid_n, 1),
                block=(32 * self.warps, 1, 1),
                stream=stream,
            )
        else:
            self.kernel(
                x,
                weight,
                weight_scale,
                weight_scale_2,
                out,
                rows,
                k,
                n,
                out_stride,
                live_rows_ptr,
            ).launch(
                grid=(grid_m, grid_n, 1),
                block=(32 * self.warps, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        x: cute.Pointer,
        weight: cute.Pointer,
        weight_scale: cute.Pointer,
        weight_scale_2: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        k: Int32,
        n: Int32,
        out_stride: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        tidx = Int32(cute.arch.thread_idx()[0])
        warp_id = cute.arch.make_warp_uniform(tidx >> Int32(5))
        lane = tidx & Int32(31)
        g = lane >> Int32(2)
        j = lane & Int32(3)

        # M-major grid: blockIdx.x = M-tile (fastest), blockIdx.y = N-tile.
        m0 = Int32(cute.arch.block_idx()[0]) * Int32(self.cta_m)
        n0 = Int64(cute.arch.block_idx()[1]) * Int64(self.cta_n)

        live_rows = load_live_rows(rows, live_rows_ptr)
        if m0 >= live_rows:
            exit_thread()

        smem = cutlass_memory.SmemAllocator()
        storage = smem.allocate(self._storage())
        partial_base = shared_ptr_to_u32(storage.partial.data_ptr())

        acc = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Float32)
        for i in cutlass.range_constexpr(4):
            acc[i] = Float32(0.0)

        num_k_blocks = k >> Int32(7)
        warp_blocks = Int32(0)
        if warp_id < num_k_blocks:
            warp_blocks = (num_k_blocks - warp_id + Int32(self.warps - 1)) >> Int32(2)

        if warp_blocks > Int32(0):
            k64 = Int64(k)
            k_half64 = Int64(k >> Int32(1))
            k_sf64 = Int64(k >> Int32(4))
            row_stride_x = k64 * Int64(2)
            row_stride_8 = Int64(8) * row_stride_x

            w_step = Int64(self.warps * 64)
            s_step = Int64(self.warps * 8)
            x_step = Int64(self.warps * 256)

            col_row = n0 + Int64(g)
            n_last = Int64(n - Int32(1))
            if col_row > n_last:
                col_row = n_last

            w_ptr = (
                Int64(weight.toint())
                + Int64(warp_id) * Int64(64)
                + Int64(16 * j)
                + col_row * k_half64
            )
            s_ptr = (
                Int64(weight_scale.toint())
                + Int64(warp_id) * Int64(8)
                + Int64(2 * j)
                + col_row * k_sf64
            )
            x_row0 = (
                Int64(x.toint())
                + Int64(m0 + g) * row_stride_x
                + Int64(warp_id) * Int64(256)
                + Int64(64 * j)
            )
            r_lo = m0 + g
            r_hi = r_lo + Int32(8)

            w_cur = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Uint32)
            w_nxt = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Uint32)
            s_cur = cute.make_rmem_tensor(cute.make_layout((1,), stride=(1,)), Uint32)
            s_nxt = cute.make_rmem_tensor(cute.make_layout((1,), stride=(1,)), Uint32)
            for i in cutlass.range_constexpr(4):
                w_nxt[i] = Uint32(0)
            s_nxt[0] = Uint32(0)

            w0, w1, w2, w3 = _ld_stream_v4(w_ptr)
            w_cur[0] = w0
            w_cur[1] = w1
            w_cur[2] = w2
            w_cur[3] = w3
            s_cur[0] = _ld_cached_u16(s_ptr)

            for b in cutlass.range(warp_blocks, unroll=1):
                if b + Int32(1) < warp_blocks:
                    w_ptr = w_ptr + w_step
                    s_ptr = s_ptr + s_step
                    nw0, nw1, nw2, nw3 = _ld_stream_v4(w_ptr)
                    w_nxt[0] = nw0
                    w_nxt[1] = nw1
                    w_nxt[2] = nw2
                    w_nxt[3] = nw3
                    s_nxt[0] = _ld_cached_u16(s_ptr)

                sf_lo, sf_hi = _e4m3x2_to_bf16x2_pair(s_cur[0])

                for wi in cutlass.range_constexpr(4):
                    sf_use = sf_lo if const_expr(wi < 2) else sf_hi
                    b0, b1, b2, b3 = _nvfp4x8_scaled_bf16x2x4(w_cur[wi], sf_use)
                    x_lo_addr = x_row0 + Int64(wi * 16)
                    lo0, lo1, lo2, lo3 = _ld_cached_pred_v4(x_lo_addr, r_lo, live_rows)
                    hi0, hi1, hi2, hi3 = _ld_cached_pred_v4(
                        x_lo_addr + row_stride_8, r_hi, live_rows
                    )
                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                        acc[0], acc[1], acc[2], acc[3], lo0, hi0, lo1, hi1, b0, b1
                    )
                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                        d0, d1, d2, d3, lo2, hi2, lo3, hi3, b2, b3
                    )
                    acc[0], acc[1], acc[2], acc[3] = d0, d1, d2, d3

                x_row0 = x_row0 + x_step
                for i in cutlass.range_constexpr(4):
                    w_cur[i] = w_nxt[i]
                s_cur[0] = s_nxt[0]

        # Warps 1..3 publish partials to SMEM; warp 0 folds in ascending order (((p0 + p1) + p2) + p3).
        warp_smem_stride = Int32(32 * 16)
        lane_smem_off = lane * Int32(16)
        if warp_id != Int32(0):
            _st_shared_v4_f32(
                partial_base + (warp_id - Int32(1)) * warp_smem_stride + lane_smem_off,
                acc[0],
                acc[1],
                acc[2],
                acc[3],
            )
        cute.arch.sync_threads()

        if warp_id == Int32(0):
            s2 = _ld_cached_f32(Int64(weight_scale_2.toint()))

            a0, a1, a2, a3 = acc[0], acc[1], acc[2], acc[3]
            for src in cutlass.range_constexpr(self.warps - 1):
                p0, p1, p2, p3 = _ld_shared_v4_f32(
                    partial_base + Int32(src * 32 * 16) + lane_smem_off
                )
                a0 = _add_rn_f32(a0, p0)
                a1 = _add_rn_f32(a1, p1)
                a2 = _add_rn_f32(a2, p2)
                a3 = _add_rn_f32(a3, p3)
            if const_expr(self.reciprocal):
                a0 = div_rn_f32(a0, s2)
                a1 = div_rn_f32(a1, s2)
                a2 = div_rn_f32(a2, s2)
                a3 = div_rn_f32(a3, s2)
            else:
                a0 = _mul_rn_f32(a0, s2)
                a1 = _mul_rn_f32(a1, s2)
                a2 = _mul_rn_f32(a2, s2)
                a3 = _mul_rn_f32(a3, s2)
            row_lo = m0 + g
            row_hi = row_lo + Int32(8)
            col = n0 + Int64(2 * j)
            self._store_pair(out, a0, a1, row_lo, col, live_rows, n, out_stride)
            self._store_pair(out, a2, a3, row_hi, col, live_rows, n, out_stride)


class _Nvfp4W4A16Tiled:
    """High-M SMEM-staged W4A16 NVFP4 tiled kernel preserving exact ``strided_k128_w4_ordered_fold``.

    CTA thread layout: ``4 K-warps (kw = warp_id & 3) x n_warps N-warps (nw = warp_id >> 2)``.
    Each warp owns ``m_sub x n_sub`` ``m16n8`` output tiles (``cta_m = 16 * m_sub``,
    ``cta_n = 8 * n_sub * n_warps``).

    * **Activation reuse**: all ``n_warps`` warps sharing a ``kw`` stripe cooperatively
      double-buffer ``X[cta_m, wi_pair]`` (2 ``wi`` steps = 32 contiguous bytes per ``j``,
      100% 32B L2 sector utilization) into conflict-free swizzled SMEM
      ``off(r, j, p) = r*128 + j*32 + (p ^ (r & 1))*16`` via ``cp.async.cg.L2::128B`` with
      zero-fill predication for padded rows and per-``kw`` named barriers (``bar.sync``).
    * **Weight reuse**: each ``N=8`` weight strip is loaded once per ``K=128`` block via
      ``ld.global.nc.L1::no_allocate.v4.u32`` + ``ld.global.nc.u16``, widened inline via
      SM12x ``F2FP.BF16.E2M1`` / ``F2FP.BF16.E4M3``, and reused across all ``m_sub``
      (``cta_m`` rows) in registers. Next-block weights are prefetched in-place during
      ``wi == 3`` with zero extra weight registers.
    * **Bitwise invariance**: every ``(row, col)`` executes the exact same 4-stripe
      ``kb = kw, kw+4, ...`` walk, identical 8-MMA ``K=128`` order, identical ascending
      ``add.rn.f32`` fold ``(((p0 + p1) + p2) + p3)``, and identical ``weight_scale_2``
      epilogue as ``_Nvfp4W4A16Tile16x8``.
    """

    k_warps = _WARPS

    def __init__(
        self,
        *,
        m_sub: int,
        n_sub: int,
        n_warps: int,
        out_dtype,
        reciprocal: bool,
        min_blocks_per_mp: int = 1,
    ):
        if m_sub not in (2, 4):
            raise ValueError(f"m_sub must be 2 or 4, got {m_sub}")
        if n_sub not in (4, 8):
            raise ValueError(f"n_sub must be 4 or 8, got {n_sub}")
        if n_warps not in (2, 4):
            raise ValueError(f"n_warps must be 2 or 4, got {n_warps}")
        self.m_sub = int(m_sub)
        self.n_sub = int(n_sub)
        self.n_warps = int(n_warps)
        self.min_blocks_per_mp = int(min_blocks_per_mp)
        self.warps = self.k_warps * self.n_warps
        self.group_threads = 32 * self.n_warps
        self.cta_m = 16 * self.m_sub
        self.warp_n = 8 * self.n_sub
        self.cta_n = self.warp_n * self.n_warps
        self.out_dtype = out_dtype
        self.reciprocal = bool(reciprocal)
        self.out_bytes = 2 if out_dtype == BFloat16 else 4

        # X SMEM ring: 4 kw x 2 stages x cta_m x 128 B (100% conflict-free for write & read).
        self.x_stage_bytes = self.cta_m * 128
        self.x_kw_bytes = 2 * self.x_stage_bytes
        self.smem_bytes = self.k_warps * self.x_kw_bytes

        # Epilogue reuses the exact same SMEM buffer (0 extra bytes).
        # Each mi strip needs 3 (kw=1..3) * n_warps * n_sub * 512 B.
        self.epi_mi_bytes = (self.k_warps - 1) * self.n_warps * self.n_sub * 512
        self.epi_m_chunk = min(self.m_sub, self.smem_bytes // self.epi_mi_bytes)
        if self.epi_m_chunk <= 0 or (self.m_sub % self.epi_m_chunk) != 0:
            raise ValueError(
                f"epilogue chunking mismatch: smem={self.smem_bytes}, epi_mi={self.epi_mi_bytes}"
            )
        self.epi_chunks = self.m_sub // self.epi_m_chunk

        # Choose N-chunk width for b_outer with split half-0/half-1 MMA loops:
        #   - n_chunk=8 for m_sub=2, n_sub=8 (32x128_8w): 0.5 MOV/HMMA, 12 LDS/kb, 0 spills
        #   - n_chunk=2 for m_sub=4, n_sub=8 (64x128_8w): 0 spills in <=255 regs with deferred prefetch
        #   - n_chunk=4 otherwise: 1.0 MOV/HMMA, 0 spills
        if self.m_sub == 2 and self.n_sub == 8:
            self.n_chunk = 8
        elif self.m_sub == 4 and self.n_sub == 8:
            self.n_chunk = 2
        else:
            self.n_chunk = 4
        self.defer_w_prefetch = (self.m_sub == 4 and self.n_sub == 8)
        if (self.n_sub % self.n_chunk) != 0:
            raise ValueError(f"n_sub={self.n_sub} must be divisible by n_chunk={self.n_chunk}")

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, self.smem_bytes], 128],
        }
        return cute.struct(Storage)

    @cute.jit
    def _store_pair(
        self,
        out: cute.Pointer,
        v0: Float32,
        v1: Float32,
        row: Int32,
        col: Int64,
        live_rows: Int32,
        n: Int32,
        out_stride: Int32,
    ):
        if row < live_rows and col < Int64(n):
            base = Int64(out.toint()) + (Int64(row) * Int64(out_stride) + col) * Int64(self.out_bytes)
            if col + Int64(1) < Int64(n) and (base & Int64(self.out_bytes * 2 - 1)) == Int64(0):
                if const_expr(self.out_dtype == BFloat16):
                    st_global_u32(base, _pack_bf16x2_rn(v0, v1))
                else:
                    st_global_v2_f32(base, v0, v1)
            else:
                p0 = cute.make_ptr(
                    self.out_dtype, base, cute.AddressSpace.gmem, assumed_align=self.out_bytes
                )
                p0[0] = v0.to(self.out_dtype)
                if col + Int64(1) < Int64(n):
                    p1 = cute.make_ptr(
                        self.out_dtype,
                        base + Int64(self.out_bytes),
                        cute.AddressSpace.gmem,
                        assumed_align=self.out_bytes,
                    )
                    p1[0] = v1.to(self.out_dtype)

    @cute.jit
    def _issue_x_pair(
        self,
        smem_wr: Int32,
        x_k_ptr: Int64,
        wp_gmem_off: cutlass.Constexpr,
        m0: Int32,
        r_base: Int32,
        live_rows: Int32,
        row_stride_u32: Int32,
    ):
        for mi in cutlass.range_constexpr(self.m_sub):
            r0 = m0 + Int32(mi * 16) + r_base
            sz0 = (r0 < live_rows).to(Int32) * Int32(16)
            _cp_async_cg_16_zfill(
                smem_wr,
                mi * 2048,
                _mad_wide_u32(x_k_ptr, r0, row_stride_u32),
                wp_gmem_off,
                sz0,
            )
            if const_expr(self.n_warps == 2):
                r1 = r0 + Int32(8)
                sz1 = (r1 < live_rows).to(Int32) * Int32(16)
                _cp_async_cg_16_zfill(
                    smem_wr,
                    mi * 2048 + 1024,
                    _mad_wide_u32(x_k_ptr, r1, row_stride_u32),
                    wp_gmem_off,
                    sz1,
                )
        _cp_async_commit()

    @cute.jit
    def _launch(
        self,
        x: cute.Pointer,
        weight: cute.Pointer,
        weight_scale: cute.Pointer,
        weight_scale_2: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        k: Int32,
        n: Int32,
        out_stride: Int32,
        grid_m: Int32,
        grid_n: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if const_expr(live_rows_ptr is None):
            self.kernel(
                x, weight, weight_scale, weight_scale_2, out, rows, k, n, out_stride
            ).launch(
                grid=(grid_m, grid_n, 1),
                block=(32 * self.warps, 1, 1),
                min_blocks_per_mp=self.min_blocks_per_mp,
                stream=stream,
            )
        else:
            self.kernel(
                x,
                weight,
                weight_scale,
                weight_scale_2,
                out,
                rows,
                k,
                n,
                out_stride,
                live_rows_ptr,
            ).launch(
                grid=(grid_m, grid_n, 1),
                block=(32 * self.warps, 1, 1),
                min_blocks_per_mp=self.min_blocks_per_mp,
                stream=stream,
            )

    @cute.kernel
    def kernel(
        self,
        x: cute.Pointer,
        weight: cute.Pointer,
        weight_scale: cute.Pointer,
        weight_scale_2: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        k: Int32,
        n: Int32,
        out_stride: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        tidx = Int32(cute.arch.thread_idx()[0])
        warp_id = cute.arch.make_warp_uniform(tidx >> Int32(5))
        kw = cute.arch.make_warp_uniform(warp_id & Int32(3))
        nw = cute.arch.make_warp_uniform(warp_id >> Int32(2))
        lane = tidx & Int32(31)
        g = lane >> Int32(2)
        j = lane & Int32(3)

        # M-major grid: blockIdx.x = M-tile (fastest), blockIdx.y = N-tile.
        m0 = Int32(cute.arch.block_idx()[0]) * Int32(self.cta_m)
        n0 = Int64(cute.arch.block_idx()[1]) * Int64(self.cta_n)

        live_rows = load_live_rows(rows, live_rows_ptr)
        if m0 >= live_rows:
            exit_thread()

        smem = cutlass_memory.SmemAllocator()
        storage = smem.allocate(self._storage())
        smem_base = shared_ptr_to_u32(storage.buf.data_ptr())

        acc = cute.make_rmem_tensor(
            cute.make_layout((self.m_sub, self.n_sub, 4), stride=(self.n_sub * 4, 4, 1)),
            Float32,
        )
        for mi in cutlass.range_constexpr(self.m_sub):
            for ni in cutlass.range_constexpr(self.n_sub):
                for idx in cutlass.range_constexpr(4):
                    acc[mi, ni, idx] = Float32(0.0)

        num_k_blocks = k >> Int32(7)
        warp_blocks = Int32(0)
        if kw < num_k_blocks:
            warp_blocks = (num_k_blocks - kw + Int32(self.k_warps - 1)) >> Int32(2)

        n_warp = n0 + Int64(nw) * Int64(self.warp_n)

        if warp_blocks > Int32(0):
            k_half = k >> Int32(1)
            k_sf = k >> Int32(4)
            row_stride_u32 = k << Int32(1)

            w_step = Int64(self.k_warps * 64)
            s_step = Int64(self.k_warps * 8)
            x_step = Int64(self.k_warps * 256)

            n_last = n - Int32(1)
            n_warp_g = Int32(n_warp) + g

            w_k_ptr = Int64(weight.toint()) + Int64(kw) * Int64(64) + Int64(16 * j)
            s_k_ptr = Int64(weight_scale.toint()) + Int64(kw) * Int64(8) + Int64(2 * j)

            # Cooperative cp.async geometry within this kw group (32 * n_warps threads).
            ltid = nw * Int32(32) + lane
            r_base = ltid >> Int32(3)
            j_ld = (ltid >> Int32(1)) & Int32(3)
            p_ld = ltid & Int32(1)
            p_wr_phys = p_ld ^ (r_base & Int32(1))

            kw_smem = smem_base + kw * Int32(self.x_kw_bytes)
            smem_wr0 = kw_smem + r_base * Int32(128) + j_ld * Int32(32) + p_wr_phys * Int32(16)
            smem_rd0_p0 = kw_smem + g * Int32(128) + j * Int32(32) + (g & Int32(1)) * Int32(16)

            x_k_ptr = (
                Int64(x.toint())
                + Int64(kw) * Int64(256)
                + Int64(j_ld) * Int64(64)
                + Int64(p_ld) * Int64(16)
            )
            bar_id = kw + Int32(1)

            w_cur = cute.make_rmem_tensor(
                cute.make_layout((self.n_sub, 4), stride=(4, 1)), Uint32
            )
            s_cur = cute.make_rmem_tensor(cute.make_layout((self.n_sub,), stride=(1,)), Uint32)

            # Prologue: stage b=0 wp=0 into slot 0, issue b=0 weights, stage b=0 wp=1 into slot 1.
            self._issue_x_pair(smem_wr0, x_k_ptr, 0, m0, r_base, live_rows, row_stride_u32)
            for ni in cutlass.range_constexpr(self.n_sub):
                col_i = n_warp_g + Int32(ni * 8)
                if col_i > n_last:
                    col_i = n_last
                w0, w1, w2, w3 = _ld_stream_v4(_mad_wide_u32(w_k_ptr, col_i, k_half))
                w_cur[ni, 0] = w0
                w_cur[ni, 1] = w1
                w_cur[ni, 2] = w2
                w_cur[ni, 3] = w3
                s_cur[ni] = _ld_cached_u16(_mad_wide_u32(s_k_ptr, col_i, k_sf))
            self._issue_x_pair(
                smem_wr0 + Int32(self.x_stage_bytes),
                x_k_ptr,
                32,
                m0,
                r_base,
                live_rows,
                row_stride_u32,
            )

            for b in cutlass.range(warp_blocks, unroll=1):
                has_next = (b + Int32(1) < warp_blocks).to(Int32)

                for wp in cutlass.range_constexpr(2):
                    if const_expr(wp == 0):
                        _cp_async_wait_group(1)
                    else:
                        if has_next != Int32(0):
                            _cp_async_wait_group(1)
                        else:
                            _cp_async_wait_group(0)
                    _bar_sync_group(bar_id, self.group_threads)

                    stage_rd_p0 = (
                        smem_rd0_p0
                        if const_expr(wp == 0)
                        else (smem_rd0_p0 + Int32(self.x_stage_bytes))
                    )
                    w_next_k = w_k_ptr + w_step
                    s_next_k = s_k_ptr + s_step

                    for sub_w in cutlass.range_constexpr(2):
                        wi = wp * 2 + sub_w
                        smem_rd = (
                            stage_rd_p0 if const_expr(sub_w == 0) else (stage_rd_p0 ^ Int32(16))
                        )
                        a_frag = cute.make_rmem_tensor(
                            cute.make_layout((self.m_sub, 8), stride=(8, 1)), Uint32
                        )
                        for mi in cutlass.range_constexpr(self.m_sub):
                            lo0, lo1, lo2, lo3 = _ld_shared_v4_u32_offset(
                                smem_rd, mi * 2048
                            )
                            hi0, hi1, hi2, hi3 = _ld_shared_v4_u32_offset(
                                smem_rd, mi * 2048 + 1024
                            )
                            a_frag[mi, 0] = lo0
                            a_frag[mi, 1] = hi0
                            a_frag[mi, 2] = lo1
                            a_frag[mi, 3] = hi1
                            a_frag[mi, 4] = lo2
                            a_frag[mi, 5] = hi2
                            a_frag[mi, 6] = lo3
                            a_frag[mi, 7] = hi3
                        b_frag = cute.make_rmem_tensor(
                            cute.make_layout((self.n_chunk, 4), stride=(4, 1)), Uint32
                        )
                        for ng in cutlass.range_constexpr(self.n_sub // self.n_chunk):
                            for ci in cutlass.range_constexpr(self.n_chunk):
                                ni = ng * self.n_chunk + ci
                                sf_lo, sf_hi = _e4m3x2_to_bf16x2_pair(s_cur[ni])
                                sf_use = sf_lo if const_expr(wi < 2) else sf_hi
                                b0, b1, b2, b3 = _nvfp4x8_scaled_bf16x2x4(
                                    w_cur[ni, wi], sf_use
                                )
                                b_frag[ci, 0], b_frag[ci, 1], b_frag[ci, 2], b_frag[ci, 3] = (
                                    b0, b1, b2, b3
                                )
                            # Prefetch next K-block weights once all w_cur values are dead (wi==3, last ng)
                            if const_expr(
                                (not self.defer_w_prefetch)
                                and wi == 3
                                and ng == (self.n_sub // self.n_chunk) - 1
                            ):
                                if has_next != Int32(0):
                                    for pni in cutlass.range_constexpr(self.n_sub):
                                        col_i = n_warp_g + Int32(pni * 8)
                                        if col_i > n_last:
                                            col_i = n_last
                                        nw0, nw1, nw2, nw3 = _ld_stream_v4(
                                            _mad_wide_u32(w_next_k, col_i, k_half)
                                        )
                                        w_cur[pni, 0] = nw0
                                        w_cur[pni, 1] = nw1
                                        w_cur[pni, 2] = nw2
                                        w_cur[pni, 3] = nw3
                                        s_cur[pni] = _ld_cached_u16(
                                            _mad_wide_u32(s_next_k, col_i, k_sf)
                                        )
                            for mi in cutlass.range_constexpr(self.m_sub):
                                # Half 0 across all ci: packs {lo0, hi0, lo1, hi1} ONCE per n_chunk!
                                for ci in cutlass.range_constexpr(self.n_chunk):
                                    ni = ng * self.n_chunk + ci
                                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                        acc[mi, ni, 0], acc[mi, ni, 1],
                                        acc[mi, ni, 2], acc[mi, ni, 3],
                                        a_frag[mi, 0], a_frag[mi, 1],
                                        a_frag[mi, 2], a_frag[mi, 3],
                                        b_frag[ci, 0], b_frag[ci, 1],
                                    )
                                    acc[mi, ni, 0], acc[mi, ni, 1], acc[mi, ni, 2], acc[mi, ni, 3] = (
                                        d0, d1, d2, d3
                                    )
                                # Half 1 across all ci: packs {lo2, hi2, lo3, hi3} ONCE per n_chunk!
                                for ci in cutlass.range_constexpr(self.n_chunk):
                                    ni = ng * self.n_chunk + ci
                                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                        acc[mi, ni, 0], acc[mi, ni, 1],
                                        acc[mi, ni, 2], acc[mi, ni, 3],
                                        a_frag[mi, 4], a_frag[mi, 5],
                                        a_frag[mi, 6], a_frag[mi, 7],
                                        b_frag[ci, 2], b_frag[ci, 3],
                                    )
                                    acc[mi, ni, 0], acc[mi, ni, 1], acc[mi, ni, 2], acc[mi, ni, 3] = (
                                        d0, d1, d2, d3
                                    )

                    if has_next != Int32(0):
                        if const_expr(wp == 0):
                            _bar_sync_group(bar_id, self.group_threads)
                            x_k_ptr = x_k_ptr + x_step
                            self._issue_x_pair(
                                smem_wr0, x_k_ptr, 0, m0, r_base, live_rows, row_stride_u32
                            )
                        else:
                            w_k_ptr = w_next_k
                            s_k_ptr = s_next_k
                            if const_expr(self.defer_w_prefetch):
                                for pni in cutlass.range_constexpr(self.n_sub):
                                    col_i = n_warp_g + Int32(pni * 8)
                                    if col_i > n_last:
                                        col_i = n_last
                                    nw0, nw1, nw2, nw3 = _ld_stream_v4(
                                        _mad_wide_u32(w_k_ptr, col_i, k_half)
                                    )
                                    w_cur[pni, 0] = nw0
                                    w_cur[pni, 1] = nw1
                                    w_cur[pni, 2] = nw2
                                    w_cur[pni, 3] = nw3
                                    s_cur[pni] = _ld_cached_u16(
                                        _mad_wide_u32(s_k_ptr, col_i, k_sf)
                                    )
                            _bar_sync_group(bar_id, self.group_threads)
                            self._issue_x_pair(
                                smem_wr0 + Int32(self.x_stage_bytes),
                                x_k_ptr,
                                32,
                                m0,
                                r_base,
                                live_rows,
                                row_stride_u32,
                            )

        # CTA-wide epilogue: warps kw=1..3 publish partials to reused SMEM; kw=0 folds in strict
        # ascending order (((p0 + p1) + p2) + p3), applies weight_scale_2, and stores output.
        s2 = Float32(0.0)
        if kw == Int32(0):
            s2 = _ld_cached_f32(Int64(weight_scale_2.toint()))

        lane_off = lane * Int32(16)
        nw_tile_stride = Int32(self.n_sub * 512)
        src_stride = Int32(self.n_warps * self.n_sub * 512)
        mi_stride = Int32(self.epi_mi_bytes)

        for chunk in cutlass.range_constexpr(self.epi_chunks):
            mi_start = chunk * self.epi_m_chunk
            if m0 + Int32(mi_start * 16) < live_rows:
                cute.arch.sync_threads()
                if kw != Int32(0):
                    base_wr = (
                        smem_base
                        + (kw - Int32(1)) * src_stride
                        + nw * nw_tile_stride
                        + lane_off
                    )
                    for ci in cutlass.range_constexpr(self.epi_m_chunk):
                        mi = mi_start + ci
                        if m0 + Int32(mi * 16) < live_rows:
                            for ni in cutlass.range_constexpr(self.n_sub):
                                _st_shared_v4_f32(
                                    base_wr + Int32(ci) * mi_stride + Int32(ni * 512),
                                    acc[mi, ni, 0],
                                    acc[mi, ni, 1],
                                    acc[mi, ni, 2],
                                    acc[mi, ni, 3],
                                )
                cute.arch.sync_threads()
                if kw == Int32(0):
                    base_rd = smem_base + nw * nw_tile_stride + lane_off
                    for ci in cutlass.range_constexpr(self.epi_m_chunk):
                        mi = mi_start + ci
                        if m0 + Int32(mi * 16) < live_rows:
                            row_lo = m0 + Int32(mi * 16) + g
                            row_hi = row_lo + Int32(8)
                            for ni in cutlass.range_constexpr(self.n_sub):
                                a0 = acc[mi, ni, 0]
                                a1 = acc[mi, ni, 1]
                                a2 = acc[mi, ni, 2]
                                a3 = acc[mi, ni, 3]
                                tile_rd = base_rd + Int32(ci) * mi_stride + Int32(ni * 512)
                                for src in cutlass.range_constexpr(self.k_warps - 1):
                                    p0, p1, p2, p3 = _ld_shared_v4_f32(
                                        tile_rd + Int32(src) * src_stride
                                    )
                                    a0 = _add_rn_f32(a0, p0)
                                    a1 = _add_rn_f32(a1, p1)
                                    a2 = _add_rn_f32(a2, p2)
                                    a3 = _add_rn_f32(a3, p3)
                                if const_expr(self.reciprocal):
                                    a0 = div_rn_f32(a0, s2)
                                    a1 = div_rn_f32(a1, s2)
                                    a2 = div_rn_f32(a2, s2)
                                    a3 = div_rn_f32(a3, s2)
                                else:
                                    a0 = _mul_rn_f32(a0, s2)
                                    a1 = _mul_rn_f32(a1, s2)
                                    a2 = _mul_rn_f32(a2, s2)
                                    a3 = _mul_rn_f32(a3, s2)
                                col = n_warp + Int64(ni * 8) + Int64(2 * j)
                                self._store_pair(out, a0, a1, row_lo, col, live_rows, n, out_stride)
                                self._store_pair(out, a2, a3, row_hi, col, live_rows, n, out_stride)


class Nvfp4W4A16Linear:
    """Dynamic-shape ``(rows, k, n, out_stride)`` ModelOpt ``W4A16_NVFP4`` linear launcher.

    Dispatches purely on runtime ``(rows, n)`` across three bitwise-identical
    ``strided_k128_w4_ordered_fold`` kernels (never putting live ``rows`` in compile keys):

    * ``16x8``   (4 warps, 1.5 KiB SMEM): low-M decode (``rows <= 16`` except wide-N ``M=16``;
      narrow-N ``rows <= 32, n <= 3072``)
    * ``32x128`` (8 warps, 32 KiB SMEM): mid-M & wave-balanced high-M
    * ``64x128`` (8 warps, 64 KiB SMEM): high-M wide-N / large-M compute-bound regime
    """

    def __init__(self, *, out_dtype=BFloat16, reciprocal: bool = False):
        self.out_dtype = out_dtype
        self.reciprocal = bool(reciprocal)
        self.tile = _Nvfp4W4A16Tile16x8(
            out_dtype=out_dtype,
            reciprocal=self.reciprocal,
        )
        self.tile_32x128 = _Nvfp4W4A16Tiled(
            m_sub=2,
            n_sub=8,
            n_warps=2,
            out_dtype=out_dtype,
            reciprocal=self.reciprocal,
            min_blocks_per_mp=1,
        )
        self.tile_64x128 = _Nvfp4W4A16Tiled(
            m_sub=4,
            n_sub=8,
            n_warps=2,
            out_dtype=out_dtype,
            reciprocal=self.reciprocal,
            min_blocks_per_mp=1,
        )

    @cute.jit
    def _launch(
        self,
        x: cute.Pointer,
        weight: cute.Pointer,
        weight_scale: cute.Pointer,
        weight_scale_2: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        k: Int32,
        n: Int32,
        out_stride: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if (
            rows > Int32(0)
            and k > Int32(0)
            and n > Int32(0)
            and n <= Int32(NVFP4_W4A16_MAX_N)
            and (k & Int32(127)) == Int32(0)
            and out_stride >= n
        ):
            use_16x8 = (
                (rows < Int32(_TILED_MIN_ROWS))
                or (rows == Int32(_TILED_MIN_ROWS) and n < Int32(_TILED_WIDE_N_AT_16))
                or (rows <= Int32(32) and n <= Int32(_TILED_NARROW_N_MAX))
            )
            use_64x128 = (rows >= Int32(_TILED_64_MIN_ROWS)) and (
                (rows >= Int32(_TILED_64_ALL_N_MIN_ROWS))
                or (n >= Int32(_TILED_64_WIDE_N))
                or (rows <= Int32(_TILED_64_MIN_ROWS) and n >= Int32(_TILED_64_MID_MIN_N))
                or (
                    rows <= Int32(_TILED_64_MID_MAX_ROWS)
                    and n >= Int32(_TILED_64_MID_MIN_N)
                    and n < Int32(_TILED_64_MID_MAX_N)
                )
            )
            if use_16x8:
                grid_m = ((rows - Int32(1)) >> Int32(4)) + Int32(1)
                grid_n = ((n - Int32(1)) >> Int32(3)) + Int32(1)
                self.tile._launch(
                    x,
                    weight,
                    weight_scale,
                    weight_scale_2,
                    out,
                    rows,
                    k,
                    n,
                    out_stride,
                    grid_m,
                    grid_n,
                    stream,
                    live_rows_ptr=live_rows_ptr,
                )
            elif use_64x128:
                grid_m = ((rows - Int32(1)) >> Int32(6)) + Int32(1)
                grid_n = ((n - Int32(1)) >> Int32(7)) + Int32(1)
                self.tile_64x128._launch(
                    x,
                    weight,
                    weight_scale,
                    weight_scale_2,
                    out,
                    rows,
                    k,
                    n,
                    out_stride,
                    grid_m,
                    grid_n,
                    stream,
                    live_rows_ptr=live_rows_ptr,
                )
            else:
                grid_m = ((rows - Int32(1)) >> Int32(5)) + Int32(1)
                grid_n = ((n - Int32(1)) >> Int32(7)) + Int32(1)
                self.tile_32x128._launch(
                    x,
                    weight,
                    weight_scale,
                    weight_scale_2,
                    out,
                    rows,
                    k,
                    n,
                    out_stride,
                    grid_m,
                    grid_n,
                    stream,
                    live_rows_ptr=live_rows_ptr,
                )

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        weight: cute.Pointer,
        weight_scale: cute.Pointer,
        weight_scale_2: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        k: Int32,
        n: Int32,
        out_stride: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(x, weight, weight_scale, weight_scale_2, out, rows, k, n, out_stride, stream)


class _Nvfp4W4A16LinearLive:
    def __init__(self, inner: Nvfp4W4A16Linear):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        weight: cute.Pointer,
        weight_scale: cute.Pointer,
        weight_scale_2: cute.Pointer,
        out: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        k: Int32,
        n: Int32,
        out_stride: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            x,
            weight,
            weight_scale,
            weight_scale_2,
            out,
            rows,
            k,
            n,
            out_stride,
            stream,
            live_rows_ptr=live_rows_ptr,
        )


def compile_nvfp4_w4a16_linear_aot(
    *,
    output: str = "bf16",
    global_scale_kind: str = "multiplier",
    live_rows: bool = False,
) -> AotProgram:
    """Compile the general dynamic-shape ModelOpt ``W4A16_NVFP4`` dense linear AOT program.

    One compiled binary covers every ``(rows, k, n, out_stride)`` with
    ``k % 128 == 0`` and ``out_stride >= n``, with zero scratch memory and strict
    bitwise row-count invariance across all batch sizes.
    """
    _validate_live_rows(live_rows)
    _validate_global_scale_kind(global_scale_kind)
    _, out_cute_dtype = _output_types(output)
    inner = Nvfp4W4A16Linear(
        out_dtype=out_cute_dtype,
        reciprocal=(global_scale_kind == "reciprocal"),
    )
    launch = _Nvfp4W4A16LinearLive(inner) if live_rows else inner
    name = f"nvfp4_w4a16_linear_{output}"
    return compile_program(
        launch,
        name=name,
        operands=nvfp4_w4a16_linear_operands(output=output, live_rows=live_rows),
        scalars=nvfp4_w4a16_linear_scalars(),
        key=(NVFP4_W4A16_LINEAR_ABI_VERSION, output, global_scale_kind, live_rows),
        geometry={
            "abi_version": NVFP4_W4A16_LINEAR_ABI_VERSION,
            "encoding": "nvfp4_w4a16",
            "group_size": NVFP4_W4A16_GROUP_SIZE,
            "k_alignment": NVFP4_W4A16_K_ALIGNMENT,
            "weight_layout": "row_major_e2m1_lo_hi",
            "scale_layout": "row_major_e4m3fn",
            "global_scale_kind": global_scale_kind,
            "output_dtype": output,
            "warps": _WARPS,
            "tile_shape": (_TILE_M, _TILE_N),
            "tiled_shapes": ((32, 128), (64, 128)),
            "tiled_min_rows": _TILED_MIN_ROWS,
            "grid_order": "m_major_n_minor",
            "max_n": NVFP4_W4A16_MAX_N,
            "reduction": "strided_k128_w4_ordered_fold",
            "exact_row_cap": 2**31 - 1,
            **({"live_rows": True} if live_rows else {}),
        },
        scratch={},
        doc=__doc__,
        validate_scalars=_validate_runtime_scalars,
    )
