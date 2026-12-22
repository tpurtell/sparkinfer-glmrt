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
* All three tile specializations (``m16_g1``, ``m32_g2``, ``m64_g2``) share the
  same 4-warp strided ``K=128`` block walk (warp ``w`` visits
  ``kb = w, w + 4, ...``), the same intra-block MMA step order, the same
  pinned ascending ``add.rn.f32`` warp reduction ``(((p0 + p1) + p2) + p3)``,
  and the same ``mul.rn.f32`` ``weight_scale_2`` epilogue. Consequently every
  row ``r`` produces bit-identical output across all live batch sizes
  ``1..2^31-1`` and across bucketed ``live_rows`` CUDA graph replays.
* All row/column-scaled byte offsets use 64-bit ``Int64`` arithmetic.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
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
    "Nvfp4W4A16Linear",
    "compile_nvfp4_w4a16_linear_aot",
    "dequantize_nvfp4_w4a16_reference",
    "nvfp4_w4a16_linear_operands",
    "nvfp4_w4a16_linear_scalars",
]

NVFP4_W4A16_LINEAR_ABI_VERSION = 1
NVFP4_W4A16_GROUP_SIZE = 16
NVFP4_W4A16_K_ALIGNMENT = 128
_WARPS = 4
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
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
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
            align=16,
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


# ---------------------------------------------------------------------------
# Tile kernel & dynamic-shape dispatcher
# ---------------------------------------------------------------------------


class _Nvfp4W4A16TileKernel:
    """4-warp strided-K128 W4A16 NVFP4 tensor-core tile kernel.

    All ``(m_tiles, groups)`` specializations execute the identical per-element
    K-block walk, MMA instruction order, ascending warp reduction, and FP32
    ``weight_scale_2`` epilogue.
    """

    warps = _WARPS

    def __init__(self, *, m_tiles: int, groups: int, out_dtype, reciprocal: bool):
        self.m_tiles = int(m_tiles)
        self.groups = int(groups)
        self.out_dtype = out_dtype
        self.reciprocal = bool(reciprocal)
        self.cta_m = 16 * self.m_tiles
        self.cta_n = 8 * self.groups
        self.num_slots = self.m_tiles * self.groups
        self.frags = 4 * self.num_slots
        self.out_bytes = 2 if out_dtype == BFloat16 else 4

    def _storage(self):
        class Storage:
            pass

        # [WARPS, num_slots, 32, 4] FP32 -> 16-byte aligned per (warp, slot, lane).
        words = self.warps * self.num_slots * 32 * 4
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
            if col + Int64(1) < Int64(n) and (out_stride & Int32(1)) == Int32(0):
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
        grid_n: Int32,
        grid_m: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if const_expr(live_rows_ptr is None):
            self.kernel(
                x, weight, weight_scale, weight_scale_2, out, rows, k, n, out_stride
            ).launch(
                grid=(grid_n, grid_m, 1),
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
                grid=(grid_n, grid_m, 1),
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

        n0 = Int64(cute.arch.block_idx()[0]) * Int64(self.cta_n)
        m0 = Int32(cute.arch.block_idx()[1]) * Int32(self.cta_m)

        live_rows = load_live_rows(rows, live_rows_ptr)
        if m0 >= live_rows:
            exit_thread()

        live_tiles = (live_rows - m0 + Int32(15)) >> Int32(4)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage())
        partial_base = shared_ptr_to_u32(storage.partial.data_ptr())

        acc = cute.make_rmem_tensor(cute.make_layout((self.frags,), stride=(1,)), Float32)
        for i in cutlass.range_constexpr(self.frags):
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

            w_ptrs = cute.make_rmem_tensor(cute.make_layout((self.groups,), stride=(1,)), Int64)
            s_ptrs = cute.make_rmem_tensor(cute.make_layout((self.groups,), stride=(1,)), Int64)
            w_base = Int64(weight.toint()) + Int64(warp_id) * Int64(64) + Int64(16 * j)
            s_base = Int64(weight_scale.toint()) + Int64(warp_id) * Int64(8) + Int64(2 * j)
            n_last = Int64(n - Int32(1))
            for gi in cutlass.range_constexpr(self.groups):
                col_row = n0 + Int64(8 * gi) + Int64(g)
                if col_row > n_last:
                    col_row = n_last
                w_ptrs[gi] = w_base + col_row * k_half64
                s_ptrs[gi] = s_base + col_row * k_sf64

            x_row0 = (
                Int64(x.toint())
                + Int64(m0 + g) * row_stride_x
                + Int64(warp_id) * Int64(256)
                + Int64(64 * j)
            )

            w_cur = cute.make_rmem_tensor(cute.make_layout((4 * self.groups,), stride=(1,)), Uint32)
            w_nxt = cute.make_rmem_tensor(cute.make_layout((4 * self.groups,), stride=(1,)), Uint32)
            s_cur = cute.make_rmem_tensor(cute.make_layout((self.groups,), stride=(1,)), Uint32)
            s_nxt = cute.make_rmem_tensor(cute.make_layout((self.groups,), stride=(1,)), Uint32)
            for i in cutlass.range_constexpr(4 * self.groups):
                w_nxt[i] = Uint32(0)
            for gi in cutlass.range_constexpr(self.groups):
                s_nxt[gi] = Uint32(0)

            for gi in cutlass.range_constexpr(self.groups):
                w0, w1, w2, w3 = _ld_stream_v4(w_ptrs[gi])
                w_cur[4 * gi + 0] = w0
                w_cur[4 * gi + 1] = w1
                w_cur[4 * gi + 2] = w2
                w_cur[4 * gi + 3] = w3
                s_cur[gi] = _ld_cached_u16(s_ptrs[gi])

            for b in cutlass.range(warp_blocks, unroll=1):
                if b + Int32(1) < warp_blocks:
                    for gi in cutlass.range_constexpr(self.groups):
                        w_next_addr = w_ptrs[gi] + w_step
                        s_next_addr = s_ptrs[gi] + s_step
                        w_ptrs[gi] = w_next_addr
                        s_ptrs[gi] = s_next_addr
                        nw0, nw1, nw2, nw3 = _ld_stream_v4(w_next_addr)
                        w_nxt[4 * gi + 0] = nw0
                        w_nxt[4 * gi + 1] = nw1
                        w_nxt[4 * gi + 2] = nw2
                        w_nxt[4 * gi + 3] = nw3
                        s_nxt[gi] = _ld_cached_u16(s_next_addr)

                sf_lo = cute.make_rmem_tensor(cute.make_layout((self.groups,), stride=(1,)), Uint32)
                sf_hi = cute.make_rmem_tensor(cute.make_layout((self.groups,), stride=(1,)), Uint32)
                for gi in cutlass.range_constexpr(self.groups):
                    flo, fhi = _e4m3x2_to_bf16x2_pair(s_cur[gi])
                    sf_lo[gi] = flo
                    sf_hi[gi] = fhi

                for wi in cutlass.range_constexpr(4):
                    bw = cute.make_rmem_tensor(cute.make_layout((4 * self.groups,), stride=(1,)), Uint32)
                    for gi in cutlass.range_constexpr(self.groups):
                        sf_use = sf_lo[gi] if const_expr(wi < 2) else sf_hi[gi]
                        b0, b1, b2, b3 = _nvfp4x8_scaled_bf16x2x4(w_cur[4 * gi + wi], sf_use)
                        bw[4 * gi + 0] = b0
                        bw[4 * gi + 1] = b1
                        bw[4 * gi + 2] = b2
                        bw[4 * gi + 3] = b3

                    x_word_off = Int64(wi * 16)
                    for mt in cutlass.range_constexpr(self.m_tiles):
                        if const_expr(mt == 0):
                            r_lo = m0 + g
                            r_hi = r_lo + Int32(8)
                            x_lo_addr = x_row0 + x_word_off
                            lo0, lo1, lo2, lo3 = _ld_cached_pred_v4(x_lo_addr, r_lo, live_rows)
                            hi0, hi1, hi2, hi3 = _ld_cached_pred_v4(
                                x_lo_addr + row_stride_8, r_hi, live_rows
                            )
                            for gi in cutlass.range_constexpr(self.groups):
                                f = 4 * gi
                                d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                    acc[f],
                                    acc[f + 1],
                                    acc[f + 2],
                                    acc[f + 3],
                                    lo0,
                                    hi0,
                                    lo1,
                                    hi1,
                                    bw[4 * gi + 0],
                                    bw[4 * gi + 1],
                                )
                                d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                    d0,
                                    d1,
                                    d2,
                                    d3,
                                    lo2,
                                    hi2,
                                    lo3,
                                    hi3,
                                    bw[4 * gi + 2],
                                    bw[4 * gi + 3],
                                )
                                acc[f], acc[f + 1], acc[f + 2], acc[f + 3] = d0, d1, d2, d3
                        else:
                            if Int32(mt) < live_tiles:
                                r_lo = m0 + Int32(16 * mt) + g
                                r_hi = r_lo + Int32(8)
                                x_lo_addr = x_row0 + Int64(2 * mt) * row_stride_8 + x_word_off
                                lo0, lo1, lo2, lo3 = _ld_cached_pred_v4(x_lo_addr, r_lo, live_rows)
                                hi0, hi1, hi2, hi3 = _ld_cached_pred_v4(
                                    x_lo_addr + row_stride_8, r_hi, live_rows
                                )
                                for gi in cutlass.range_constexpr(self.groups):
                                    f = 4 * (mt * self.groups + gi)
                                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                        acc[f],
                                        acc[f + 1],
                                        acc[f + 2],
                                        acc[f + 3],
                                        lo0,
                                        hi0,
                                        lo1,
                                        hi1,
                                        bw[4 * gi + 0],
                                        bw[4 * gi + 1],
                                    )
                                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                        d0,
                                        d1,
                                        d2,
                                        d3,
                                        lo2,
                                        hi2,
                                        lo3,
                                        hi3,
                                        bw[4 * gi + 2],
                                        bw[4 * gi + 3],
                                    )
                                    acc[f], acc[f + 1], acc[f + 2], acc[f + 3] = d0, d1, d2, d3

                x_row0 = x_row0 + x_step
                for i in cutlass.range_constexpr(4 * self.groups):
                    w_cur[i] = w_nxt[i]
                for gi in cutlass.range_constexpr(self.groups):
                    s_cur[gi] = s_nxt[gi]

        # Store per-warp partials to shared memory (one barrier covers all slots).
        warp_smem_stride = Int32(self.num_slots * 32 * 16)
        lane_smem_off = lane * Int32(16)
        my_base = partial_base + warp_id * warp_smem_stride + lane_smem_off
        for slot in cutlass.range_constexpr(self.num_slots):
            f = 4 * slot
            _st_shared_v4_f32(
                my_base + Int32(slot * 32 * 16),
                acc[f],
                acc[f + 1],
                acc[f + 2],
                acc[f + 3],
            )
        cute.arch.sync_threads()

        s2 = _ld_cached_f32(Int64(weight_scale_2.toint()))
        if const_expr(self.reciprocal):
            s2 = div_rn_f32(Float32(1.0), s2)

        for slot in cutlass.range_constexpr(self.num_slots):
            if Int32(slot % self.warps) == warp_id:
                mt = slot // self.groups
                gi = slot % self.groups
                if Int32(mt) < live_tiles:
                    slot_base = partial_base + Int32(slot * 32 * 16) + lane_smem_off
                    a0, a1, a2, a3 = _ld_shared_v4_f32(slot_base)
                    for src in cutlass.range_constexpr(1, self.warps):
                        p0, p1, p2, p3 = _ld_shared_v4_f32(
                            slot_base + Int32(src) * warp_smem_stride
                        )
                        a0 = _add_rn_f32(a0, p0)
                        a1 = _add_rn_f32(a1, p1)
                        a2 = _add_rn_f32(a2, p2)
                        a3 = _add_rn_f32(a3, p3)
                    a0 = _mul_rn_f32(a0, s2)
                    a1 = _mul_rn_f32(a1, s2)
                    a2 = _mul_rn_f32(a2, s2)
                    a3 = _mul_rn_f32(a3, s2)
                    row_lo = m0 + Int32(16 * mt) + g
                    row_hi = row_lo + Int32(8)
                    col = n0 + Int64(8 * gi) + Int64(2 * j)
                    self._store_pair(out, a0, a1, row_lo, col, live_rows, n, out_stride)
                    self._store_pair(out, a2, a3, row_hi, col, live_rows, n, out_stride)


class Nvfp4W4A16Linear:
    """Dynamic-shape ``(rows, k, n, out_stride)`` ModelOpt ``W4A16_NVFP4`` linear launcher."""

    def __init__(self, *, out_dtype=BFloat16, reciprocal: bool = False):
        self.out_dtype = out_dtype
        self.reciprocal = bool(reciprocal)
        self.m16_g1 = _Nvfp4W4A16TileKernel(
            m_tiles=1, groups=1, out_dtype=out_dtype, reciprocal=self.reciprocal
        )
        self.m32_g2 = _Nvfp4W4A16TileKernel(
            m_tiles=2, groups=2, out_dtype=out_dtype, reciprocal=self.reciprocal
        )
        self.m64_g2 = _Nvfp4W4A16TileKernel(
            m_tiles=4, groups=2, out_dtype=out_dtype, reciprocal=self.reciprocal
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
            and (k & Int32(127)) == Int32(0)
            and out_stride >= n
        ):
            if rows <= Int32(16) or (rows <= Int32(32) and n <= Int32(2048)):
                grid_n = (n + Int32(7)) >> Int32(3)
                grid_m = (rows + Int32(15)) >> Int32(4)
                self.m16_g1._launch(
                    x,
                    weight,
                    weight_scale,
                    weight_scale_2,
                    out,
                    rows,
                    k,
                    n,
                    out_stride,
                    grid_n,
                    grid_m,
                    stream,
                    live_rows_ptr=live_rows_ptr,
                )
            elif rows <= Int32(32):
                grid_n = (n + Int32(15)) >> Int32(4)
                self.m32_g2._launch(
                    x,
                    weight,
                    weight_scale,
                    weight_scale_2,
                    out,
                    rows,
                    k,
                    n,
                    out_stride,
                    grid_n,
                    Int32(1),
                    stream,
                    live_rows_ptr=live_rows_ptr,
                )
            else:
                grid_n = (n + Int32(15)) >> Int32(4)
                grid_m = (rows + Int32(63)) >> Int32(6)
                self.m64_g2._launch(
                    x,
                    weight,
                    weight_scale,
                    weight_scale_2,
                    out,
                    rows,
                    k,
                    n,
                    out_stride,
                    grid_n,
                    grid_m,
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
            "tile_schedule": {"m16_g1": (16, 8), "m32_g2": (32, 16), "m64_g2": (64, 16)},
            "reduction": "strided_k128_w4_ordered_fold",
            "exact_row_cap": 2**31 - 1,
            **({"live_rows": True} if live_rows else {}),
        },
        scratch={},
        doc=__doc__,
        validate_scalars=_validate_runtime_scalars,
    )
