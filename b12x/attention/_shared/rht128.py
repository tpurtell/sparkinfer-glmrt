"""RHT_128: block-128 randomized Walsh-Hadamard transform for GQA KV caches.

Definition (the B0 golden simulation's ``kv_quant_sim.rht_128_forward``):
for every 128-wide block ``b`` of a head dimension ``D`` (``D % 128 == 0``)

    forward  y_b = H_128 diag(s_b) x_b / sqrt(128)       (R)
    inverse  x_b = diag(s_b) H_128 y_b / sqrt(128)       (R^T = R^-1)

where ``H_128`` is the natural-order Sylvester Hadamard matrix
(``H[i, j] = (-1)^popcount(i & j)``, symmetric) and ``s`` is a deterministic
+/-1 vector of length ``D`` drawn once per (layer, role) with
``torch.Generator("cpu").manual_seed(seed)`` and ``randint(0, 2, (D,))``
(bit 0 -> -1, bit 1 -> +1). The B0 seed is ``40100 + 17 * layer + role``
with role 0 for K and 1 for V (:func:`rht128_seed`). All heads of a layer
share the same signs.

Attention use (GQA only; the B0 simulation measured it a hard no-go for MLA):
K is stored as ``R_K k`` and V as ``R_V v`` (transform before quantization on
write), Q is multiplied by ``R_K`` before the dot product (``<R q, R k> =
<q, k>``), and the attention output gets ``R_V^T`` (``sum p R v = R sum p v``).

Device arithmetic. One warp owns one 128-block, four FP32 values per lane.
The sign and the ``1/sqrt(128)`` scale fold into one per-element multiplier
``m = s * fl32(1/sqrt(128))`` (exact: only the sign bit differs), so

    forward  = 7 butterfly stages of (x * m)
    inverse  = (7 butterfly stages of y) * m

Every multiply and add is an explicit ``.rn`` PTX op (no FMA contraction), and
the butterfly stages run in a fixed bit order, so each result is bitwise
reproducible by :func:`rht128_fp32_emulate`. The butterfly result does not
depend on how lanes and registers map to block indices (``H_128`` is
invariant under any permutation of index bits); only the sign lookup and the
stage order do. Three lane layouts are supported, matching the KV writers in
``kv_int_quant``:

* ``contig4``    lane ``l`` register ``e`` holds element ``4 l + e``
* ``strided32``  element ``l + 32 e`` (the ``strided32_lanes`` writer)
* ``pairs64``    element ``2 l + (e & 1) + 64 (e >> 1)`` (the pair writer:
  two group-64s, lane ``l`` holds elements ``2l, 2l+1`` of each)

Entry points:

* device: :func:`rht128_lane_multipliers` (once per warp and block) then
  :func:`rht128_warp_forward` / :func:`rht128_warp_inverse` on a 4-value
  register tensor, for fusing into a KV writer or attention prologue;
* host: :func:`rht128_transform` / :func:`compile_rht128_transform`, a
  standalone graph-safe kernel over ``[tokens, heads, D]`` (BF16 or FP32 in
  and out, any token/head strides, in place allowed);
* Torch: :func:`rht128_signs`, :func:`rht128_sign_words`,
  :func:`rht128_reference` (FP64 oracle) and :func:`rht128_fp32_emulate`.

Table-free signs. A kernel with no sign-table operand (the Spark reply records,
``expert_partial``) takes its signs from an integer hash of the element index:
:func:`rht128_hash_multipliers` on the device and :func:`rht128_hash_signs` in
Torch give the same vector, and the transform itself is the one above.
"""

from __future__ import annotations

import math
from threading import RLock

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compiler import KernelCompileSpec, compile as compile_cute, key_field, run_compiled
from b12x._lib.intrinsics import (
    get_ptr_as_int64,
    ld_global_nc_u32,
    ld_global_v2_u32,
    ld_global_v4_u32,
    st_global_u16,
    st_global_u32,
    st_global_v2_u32,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.program_cache import register_program_cache

RHT_BLOCK = 128
RHT_LAYOUT_VERSION = 1
# fl32(1/sqrt(128)) = 0x3DB504F3; the multiplier for sign -1 is 0xBDB504F3.
RHT_SCALE_BITS = 0x3DB504F3
RHT_SCALE = 0.0883883461356163
RHT_SEED_BASE = 40100
RHT_SEED_LAYER_STRIDE = 17
RHT_ROLES = {"k": 0, "v": 1}
RHT_LAYOUTS = ("contig4", "strided32", "pairs64")
RHT_MODES = ("forward", "inverse", "identity")

# Table-free signs: element i is negative when the top bit of
# ((i * M0) ^ ((i * M0) >> 15)) * M1 (mod 2^32) is set.
RHT_HASH_MULTIPLIERS = (0x9E3779B1, 0x85EBCA6B)

# Index bit butterflied by each device stage, in execution order: register
# bit 0, register bit 1, then lane bits 0..4.
RHT_STAGE_BIT_ORDER = {
    "contig4": (0, 1, 2, 3, 4, 5, 6),
    "strided32": (5, 6, 0, 1, 2, 3, 4),
    "pairs64": (0, 6, 1, 2, 3, 4, 5),
}

_IO_DTYPES = {torch.bfloat16: "bf16", torch.float32: "f32"}


# =============================================================================
# Host-side signs and Torch references
# =============================================================================


def rht128_seed(layer: int, role: str) -> int:
    """B0 seed for ``layer``'s K (``role="k"``) or V (``role="v"``) signs."""
    if role not in RHT_ROLES:
        raise ValueError(f"role must be 'k' or 'v', got {role!r}")
    if layer < 0:
        raise ValueError("layer must be non-negative")
    return RHT_SEED_BASE + RHT_SEED_LAYER_STRIDE * int(layer) + RHT_ROLES[role]


def _check_dim(dim: int) -> None:
    if dim <= 0 or dim % RHT_BLOCK != 0:
        raise ValueError(f"RHT_128 needs a head dim that is a positive multiple of 128, got {dim}")


def rht128_signs(dim: int, seed: int, *, device=None) -> torch.Tensor:
    """Deterministic +/-1 FP32 vector ``[dim]`` (B0 ``make_rht_signs``)."""
    _check_dim(dim)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    bits = torch.randint(0, 2, (dim,), generator=generator, dtype=torch.int64)
    signs = bits.to(torch.float32) * 2.0 - 1.0
    return signs if device is None else signs.to(device)


def rht128_hash_signs(dim: int) -> torch.Tensor:
    """The table-free +/-1 FP32 vector ``[dim]`` of :func:`rht128_hash_multipliers`."""
    _check_dim(dim)
    x = (torch.arange(dim, dtype=torch.int64) * RHT_HASH_MULTIPLIERS[0]) & 0xFFFFFFFF
    x = ((x ^ (x >> 15)) * RHT_HASH_MULTIPLIERS[1]) & 0xFFFFFFFF
    return 1.0 - 2.0 * (x >> 31).to(torch.float32)


def rht128_sign_words(signs: torch.Tensor) -> torch.Tensor:
    """Pack a +/-1 vector into int32 words: bit ``i % 32`` of word ``i // 32``
    is 1 where ``signs[i] == -1``. This is the device sign table."""
    flat = signs.detach().reshape(-1).to("cpu", torch.float32)
    _check_dim(int(flat.numel()))
    if not bool(((flat == 1.0) | (flat == -1.0)).all()):
        raise ValueError("signs must be exactly +1 or -1")
    bits = (flat < 0).to(torch.int64).reshape(-1, 32)
    words = (bits << torch.arange(32, dtype=torch.int64)).sum(dim=1)
    words = torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)
    return words.to(signs.device)


def _hadamard_128(dtype: torch.dtype, device) -> torch.Tensor:
    index = torch.arange(RHT_BLOCK, device=device)
    parity = torch.zeros(RHT_BLOCK, RHT_BLOCK, dtype=torch.int64, device=device)
    anded = index[:, None] & index[None, :]
    for bit in range(7):
        parity += (anded >> bit) & 1
    return (1 - 2 * (parity & 1)).to(dtype)


def rht128_reference(x: torch.Tensor, signs: torch.Tensor, *, inverse: bool = False) -> torch.Tensor:
    """FP64 oracle of ``R x`` (or ``R^T x``) along the last dimension."""
    dim = int(x.shape[-1])
    _check_dim(dim)
    if signs.numel() != dim:
        raise ValueError(f"signs has {signs.numel()} entries for head dim {dim}")
    h = _hadamard_128(torch.float64, x.device) / math.sqrt(RHT_BLOCK)
    s = signs.to(device=x.device, dtype=torch.float64).reshape(-1, RHT_BLOCK)
    blocks = x.to(torch.float64).reshape(-1, dim // RHT_BLOCK, RHT_BLOCK)
    if inverse:
        out = (blocks @ h) * s
    else:
        out = (blocks * s) @ h
    return out.reshape(x.shape)


def rht128_fp32_emulate(
    x: torch.Tensor,
    signs: torch.Tensor,
    *,
    inverse: bool = False,
    layout: str = "contig4",
) -> torch.Tensor:
    """Bit-exact FP32 emulation of the device transform for ``layout``."""
    if layout not in RHT_LAYOUTS:
        raise ValueError(f"layout must be one of {RHT_LAYOUTS}, got {layout!r}")
    dim = int(x.shape[-1])
    _check_dim(dim)
    scale = torch.tensor(RHT_SCALE, dtype=torch.float32)
    mult = (signs.to(torch.float32).cpu() * scale).to(x.device).reshape(-1, RHT_BLOCK)
    v = x.to(torch.float32).reshape(-1, dim // RHT_BLOCK, RHT_BLOCK)
    if not inverse:
        v = v * mult
    # Dims after the two batch dims are index bits 6..0 (most significant first).
    v = v.reshape(v.shape[0], v.shape[1], *([2] * 7))
    for bit in RHT_STAGE_BIT_ORDER[layout]:
        axis = 2 + (6 - bit)
        lo = v.select(axis, 0)
        hi = v.select(axis, 1)
        v = torch.stack((lo + hi, lo - hi), dim=axis)
    v = v.reshape(-1, dim // RHT_BLOCK, RHT_BLOCK)
    if inverse:
        v = v * mult
    return v.reshape(x.shape)


# =============================================================================
# Device functions (fusable)
# =============================================================================


@dsl_user_op
def _mul_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(llvm.inline_asm(
        T.f32(), [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
        "mul.rn.f32 $0, $1, $2;", "=f,f,f",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def _add_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(llvm.inline_asm(
        T.f32(), [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
        "add.rn.f32 $0, $1, $2;", "=f,f,f",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def _sub_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(llvm.inline_asm(
        T.f32(), [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
        "sub.rn.f32 $0, $1, $2;", "=f,f,f",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def _fma_rn(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(llvm.inline_asm(
        T.f32(),
        [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip),
         Float32(c).ir_value(loc=loc, ip=ip)],
        "fma.rn.f32 $0, $1, $2, $3;", "=f,f,f,f",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@cute.jit
def rht128_lane_index(lane: Int32, e: cutlass.Constexpr, layout: cutlass.Constexpr) -> Int32:
    """Block index (0..127) held by ``lane``'s register ``e`` in ``layout``."""
    if const_expr(layout == "contig4"):
        return lane * Int32(4) + Int32(e)
    elif const_expr(layout == "strided32"):
        return lane + Int32(32 * e)
    else:
        return lane * Int32(2) + Int32((e & 1) + 64 * (e >> 1))


@cute.jit
def rht128_lane_multipliers(
    m: cute.Tensor,
    sign_words: Int64,
    block: Int32,
    lane: Int32,
    layout: cutlass.Constexpr,
):
    """Fill ``m`` (4 FP32 registers) with ``s_i * fl32(1/sqrt(128))`` for the
    elements ``lane`` holds in 128-block ``block``.

    ``sign_words`` is the address of the int32 table from
    :func:`rht128_sign_words` (``D / 32`` words, 4 per block). Load once per
    warp and block, then reuse across tokens.
    """
    for e in cutlass.range_constexpr(4):
        index = rht128_lane_index(lane, e, layout)
        word_addr = sign_words + (Int64(block) * Int64(4) + (index >> Int32(5)).to(Int64)) * Int64(4)
        word = ld_global_nc_u32(word_addr)
        negative = (word >> Uint32(index & Int32(31))) & Uint32(1)
        m[e] = u32_as_f32(Uint32(RHT_SCALE_BITS) | (negative << Uint32(31)))


@dsl_user_op
def _hash_sign_bit(index: Int32, *, loc=None, ip=None) -> Uint32:
    """0x80000000 when element ``index`` of the table-free sign vector is negative, else 0."""
    return Uint32(llvm.inline_asm(
        T.i32(), [Int32(index).ir_value(loc=loc, ip=ip)],
        "{ .reg .u32 x, y; "
        f"mul.lo.u32 x, $1, {RHT_HASH_MULTIPLIERS[0]}; shr.u32 y, x, 15; xor.b32 x, x, y; "
        f"mul.lo.u32 x, x, {RHT_HASH_MULTIPLIERS[1]}; and.b32 $0, x, 2147483648; }}",
        "=r,r", has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@cute.jit
def rht128_hash_multipliers(m: cute.Tensor, block: Int32, lane: Int32, layout: cutlass.Constexpr):
    """:func:`rht128_lane_multipliers` with the table-free signs (:func:`rht128_hash_signs`):
    element ``128 * block + i`` of a vector of any H128 length."""
    for e in cutlass.range_constexpr(4):
        index = block * Int32(RHT_BLOCK) + rht128_lane_index(lane, e, layout)
        m[e] = u32_as_f32(Uint32(RHT_SCALE_BITS) | _hash_sign_bit(index))


@cute.jit
def rht128_warp_fwht(v: cute.Tensor, lane: Int32):
    """Unnormalized in-register Walsh-Hadamard butterfly over one warp-owned
    128-block (``v``: 4 FP32 registers per lane, any supported layout)."""
    for bit in cutlass.range_constexpr(2):
        stride = 1 << bit
        for low in cutlass.range_constexpr(4):
            if const_expr((low & stride) == 0):
                a = v[low]
                b = v[low + stride]
                v[low] = _add_rn(a, b)
                v[low + stride] = _sub_rn(a, b)
    for stage in cutlass.range_constexpr(5):
        offset = 1 << stage
        # Lower partner: v + partner; upper partner: partner - v. fma with
        # +/-1 is a single exact-product rounding, i.e. the same add.
        sign = Float32(1.0)
        if (lane & Int32(offset)) != Int32(0):
            sign = Float32(-1.0)
        for e in cutlass.range_constexpr(4):
            partner = Float32(cute.arch.shuffle_sync_bfly(v[e], offset=offset))
            v[e] = _fma_rn(sign, v[e], partner)


@cute.jit
def rht128_warp_forward(v: cute.Tensor, m: cute.Tensor, lane: Int32):
    """In place ``v <- R v`` for one warp-owned block (``m`` from
    :func:`rht128_lane_multipliers`). Apply before KV quantization and to Q."""
    for e in cutlass.range_constexpr(4):
        v[e] = _mul_rn(v[e], m[e])
    rht128_warp_fwht(v, lane)


@cute.jit
def rht128_warp_inverse(v: cute.Tensor, m: cute.Tensor, lane: Int32):
    """In place ``v <- R^T v`` (apply to the attention output with V signs)."""
    rht128_warp_fwht(v, lane)
    for e in cutlass.range_constexpr(4):
        v[e] = _mul_rn(v[e], m[e])


# =============================================================================
# Standalone kernel
# =============================================================================


@dsl_user_op
def _ld_b16(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(llvm.inline_asm(
        T.i32(), [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.b16 $0, [$1];", "=r,l",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def _ld_b32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(llvm.inline_asm(
        T.i32(), [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.b32 $0, [$1];", "=r,l",
        has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def _bf16x2_rn(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    """Round two FP32 to BF16 (RN, no saturation, as ``Tensor.to(bfloat16)``)."""
    return Uint32(llvm.inline_asm(
        T.i32(), [Float32(hi).ir_value(loc=loc, ip=ip), Float32(lo).ir_value(loc=loc, ip=ip)],
        "cvt.rn.bf16x2.f32 $0, $1, $2;", "=r,f,f",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@dsl_user_op
def _f32_bits(x: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(llvm.inline_asm(
        T.i32(), [Float32(x).ir_value(loc=loc, ip=ip)],
        "mov.b32 $0, $1;", "=r,f",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT))


@cute.jit
def _bf16_lo(word: Uint32) -> Float32:
    return u32_as_f32(word << Uint32(16))


@cute.jit
def _bf16_hi(word: Uint32) -> Float32:
    return u32_as_f32(word & Uint32(0xFFFF0000))


class _Rht128Kernel:
    """One warp per (token, head, 128-block); ``warps`` warps per CTA."""

    def __init__(self, *, head_dim: int, in_dtype: str, out_dtype: str, mode: str,
                 layout: str, warps: int = 4):
        _check_dim(head_dim)
        if mode not in RHT_MODES:
            raise ValueError(f"mode must be one of {RHT_MODES}, got {mode!r}")
        if layout not in RHT_LAYOUTS:
            raise ValueError(f"layout must be one of {RHT_LAYOUTS}, got {layout!r}")
        self.blocks = head_dim // RHT_BLOCK
        self.in_dtype = in_dtype
        self.out_dtype = out_dtype
        self.in_elem = 2 if in_dtype == "bf16" else 4
        self.out_elem = 2 if out_dtype == "bf16" else 4
        self.mode = mode
        self.layout = layout
        self.warps = int(warps)

    @cute.jit
    def __call__(self, x_bytes: cute.Tensor, out_bytes: cute.Tensor, sign_words: cute.Tensor,
                 tokens: Int32, heads: Int32,
                 x_token_stride: Int64, x_head_stride: Int64,
                 out_token_stride: Int64, out_head_stride: Int64,
                 stream: cuda.CUstream):
        units = tokens * heads * Int32(self.blocks)
        grid = (units + Int32(self.warps - 1)) // Int32(self.warps)
        self.kernel(x_bytes, out_bytes, sign_words, tokens, heads,
                    x_token_stride, x_head_stride, out_token_stride, out_head_stride).launch(
            grid=(grid, 1, 1), block=(32 * self.warps, 1, 1), stream=stream)

    @cute.jit
    def _load(self, block_ptr: Int64, lane: Int32, v: cute.Tensor):
        if const_expr(self.layout == "contig4"):
            if const_expr(self.in_dtype == "bf16"):
                w0, w1 = ld_global_v2_u32(block_ptr + Int64(lane) * Int64(8))
                v[0] = _bf16_lo(w0)
                v[1] = _bf16_hi(w0)
                v[2] = _bf16_lo(w1)
                v[3] = _bf16_hi(w1)
            else:
                w0, w1, w2, w3 = ld_global_v4_u32(block_ptr + Int64(lane) * Int64(16))
                v[0] = u32_as_f32(w0)
                v[1] = u32_as_f32(w1)
                v[2] = u32_as_f32(w2)
                v[3] = u32_as_f32(w3)
        elif const_expr(self.layout == "strided32"):
            for e in cutlass.range_constexpr(4):
                index = Int64(rht128_lane_index(lane, e, self.layout))
                if const_expr(self.in_dtype == "bf16"):
                    v[e] = _bf16_lo(_ld_b16(block_ptr + index * Int64(2)))
                else:
                    v[e] = u32_as_f32(_ld_b32(block_ptr + index * Int64(4)))
        else:
            for pair in cutlass.range_constexpr(2):
                index = Int64(rht128_lane_index(lane, 2 * pair, self.layout))
                if const_expr(self.in_dtype == "bf16"):
                    w = _ld_b32(block_ptr + index * Int64(2))
                    v[2 * pair] = _bf16_lo(w)
                    v[2 * pair + 1] = _bf16_hi(w)
                else:
                    w0, w1 = ld_global_v2_u32(block_ptr + index * Int64(4))
                    v[2 * pair] = u32_as_f32(w0)
                    v[2 * pair + 1] = u32_as_f32(w1)

    @cute.jit
    def _store(self, block_ptr: Int64, lane: Int32, v: cute.Tensor):
        if const_expr(self.layout == "contig4"):
            if const_expr(self.out_dtype == "bf16"):
                st_global_v2_u32(block_ptr + Int64(lane) * Int64(8),
                                 _bf16x2_rn(v[0], v[1]), _bf16x2_rn(v[2], v[3]))
            else:
                st_global_v4_u32(block_ptr + Int64(lane) * Int64(16),
                                 _f32_bits(v[0]), _f32_bits(v[1]), _f32_bits(v[2]), _f32_bits(v[3]))
        elif const_expr(self.layout == "strided32"):
            for e in cutlass.range_constexpr(4):
                index = Int64(rht128_lane_index(lane, e, self.layout))
                if const_expr(self.out_dtype == "bf16"):
                    st_global_u16(block_ptr + index * Int64(2), _bf16x2_rn(v[e], Float32(0.0)))
                else:
                    st_global_u32(block_ptr + index * Int64(4), _f32_bits(v[e]))
        else:
            for pair in cutlass.range_constexpr(2):
                index = Int64(rht128_lane_index(lane, 2 * pair, self.layout))
                if const_expr(self.out_dtype == "bf16"):
                    st_global_u32(block_ptr + index * Int64(2), _bf16x2_rn(v[2 * pair], v[2 * pair + 1]))
                else:
                    st_global_v2_u32(block_ptr + index * Int64(4),
                                     _f32_bits(v[2 * pair]), _f32_bits(v[2 * pair + 1]))

    @cute.kernel
    def kernel(self, x_bytes: cute.Tensor, out_bytes: cute.Tensor, sign_words: cute.Tensor,
               tokens: Int32, heads: Int32,
               x_token_stride: Int64, x_head_stride: Int64,
               out_token_stride: Int64, out_head_stride: Int64):
        tidx = Int32(cute.arch.thread_idx()[0])
        lane = tidx % Int32(32)
        unit = Int32(cute.arch.block_idx()[0]) * Int32(self.warps) + tidx // Int32(32)
        units = tokens * heads * Int32(self.blocks)
        if unit < units:
            block = unit % Int32(self.blocks)
            row = unit // Int32(self.blocks)
            token = Int64(row // heads)
            head = Int64(row % heads)
            x_ptr = (get_ptr_as_int64(x_bytes, Int64(0)) + token * x_token_stride
                     + head * x_head_stride + Int64(block) * Int64(RHT_BLOCK * self.in_elem))
            out_ptr = (get_ptr_as_int64(out_bytes, Int64(0)) + token * out_token_stride
                       + head * out_head_stride + Int64(block) * Int64(RHT_BLOCK * self.out_elem))
            v = cute.make_rmem_tensor((4,), Float32)
            self._load(x_ptr, lane, v)
            if const_expr(self.mode != "identity"):
                m = cute.make_rmem_tensor((4,), Float32)
                rht128_lane_multipliers(m, get_ptr_as_int64(sign_words, Int64(0)), block, lane,
                                        self.layout)
                if const_expr(self.mode == "forward"):
                    rht128_warp_forward(v, m, lane)
                else:
                    rht128_warp_inverse(v, m, lane)
            self._store(out_ptr, lane, v)


_LOCK = RLock()
_CACHE: dict[tuple, object] = {}
register_program_cache(_CACHE, lock=_LOCK)


def clear_rht128_caches() -> None:
    with _LOCK:
        _CACHE.clear()


def rht128_cache_size() -> int:
    with _LOCK:
        return len(_CACHE)


def _byte_view(tensor: torch.Tensor) -> cute.Tensor:
    # Loads and stores are explicit PTX on Int64 addresses; _validate_io
    # checks the alignment each layout's vector width needs, so the DSL
    # pointer only claims byte alignment (a legal 2/4/8 B slice stays legal).
    base = torch.as_strided(tensor.view(torch.uint8), size=(1,), stride=(1,))
    converted = from_dlpack(base, assumed_align=1)
    converted.element_type = cutlass.Uint8
    return converted.mark_layout_dynamic(leading_dim=0)


def _as_3d(t: torch.Tensor, name: str) -> torch.Tensor:
    if t.dim() == 2:
        t = t.unsqueeze(1)
    if t.dim() != 3:
        raise ValueError(f"{name} must be [tokens, D] or [tokens, heads, D]")
    return t


def _validate_io(t: torch.Tensor, name: str, layout: str) -> str:
    if t.dtype not in _IO_DTYPES:
        raise TypeError(f"{name} must be bfloat16 or float32, got {t.dtype}")
    if not t.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor")
    if t.stride(2) != 1:
        raise ValueError(f"{name} head dim must be contiguous")
    elem = t.element_size()
    align = {"contig4": 4 * elem, "strided32": elem, "pairs64": 2 * elem}[layout]
    if t.data_ptr() % align != 0:
        raise ValueError(f"{name} base pointer must be {align}-byte aligned for layout {layout}")
    for dim_index in (0, 1):
        if t.shape[dim_index] > 1 and (t.stride(dim_index) * elem) % align != 0:
            raise ValueError(f"{name} stride {dim_index} must be a multiple of {align} bytes")
    return _IO_DTYPES[t.dtype]


def _validate(x, out, sign_words, mode, layout):
    """Check every argument (also for zero tokens) and return the 3D views."""
    if mode not in RHT_MODES:
        raise ValueError(f"mode must be one of {RHT_MODES}, got {mode!r}")
    if layout not in RHT_LAYOUTS:
        raise ValueError(f"layout must be one of {RHT_LAYOUTS}, got {layout!r}")
    x3 = _as_3d(x, "x")
    out3 = _as_3d(out, "out")
    if x3.shape != out3.shape:
        raise ValueError(f"out shape {tuple(out.shape)} must match x shape {tuple(x.shape)}")
    head_dim = int(x3.shape[2])
    _check_dim(head_dim)
    in_dtype = _validate_io(x3, "x", layout)
    out_dtype = _validate_io(out3, "out", layout)
    if out3.device != x3.device:
        raise ValueError("x and out must be on the same device")
    if (sign_words.dtype != torch.int32 or sign_words.dim() != 1 or not sign_words.is_contiguous()
            or sign_words.numel() != head_dim // 32 or sign_words.device != x3.device):
        raise ValueError(f"sign_words must be contiguous int32 [{head_dim // 32}] on {x3.device}")
    key = ("rht128", x3.device.index, head_dim, in_dtype, out_dtype, mode, layout)
    return x3, out3, key


def _launch_args(x3, out3, sign_words):
    """Launch arguments; call inside ``torch.cuda.device(x3.device)``."""
    words = from_dlpack(sign_words, assumed_align=4)
    words.element_type = cutlass.Int32
    words = words.mark_layout_dynamic(leading_dim=0)
    in_elem = x3.element_size()
    out_elem = out3.element_size()
    return (
        _byte_view(x3), _byte_view(out3), words,
        Int32(int(x3.shape[0])), Int32(int(x3.shape[1])),
        Int64(int(x3.stride(0)) * in_elem), Int64(int(x3.stride(1)) * in_elem),
        Int64(int(out3.stride(0)) * out_elem), Int64(int(out3.stride(1)) * out_elem),
        cuda.CUstream(torch.cuda.current_stream(x3.device).cuda_stream),
    )


def _compile(x3, out3, sign_words, key, mode, layout):
    with _LOCK:
        compiled = _CACHE.get(key)
    if compiled is None:
        _, _, head_dim, in_dtype, out_dtype, _, _ = key
        kernel = _Rht128Kernel(head_dim=head_dim, in_dtype=in_dtype, out_dtype=out_dtype,
                               mode=mode, layout=layout)
        spec = KernelCompileSpec.from_fields(
            "attention.rht128.transform",
            RHT_LAYOUT_VERSION,
            key_field("head_dim", head_dim),
            key_field("in_dtype", in_dtype),
            key_field("out_dtype", out_dtype),
            key_field("mode", mode),
            key_field("layout", layout),
        )
        compiled = compile_cute(kernel, *_launch_args(x3, out3, sign_words), compile_spec=spec)
        with _LOCK:
            _CACHE[key] = compiled
    return compiled


def compile_rht128_transform(x: torch.Tensor, out: torch.Tensor, sign_words: torch.Tensor, *,
                             mode: str = "forward", layout: str = "contig4") -> object:
    """Compile (or fetch) the standalone kernel; call before CUDA graph capture.

    The key holds only static geometry (head dim, dtypes, mode, layout,
    device); token and head counts and strides are runtime launch scalars.
    Compiles on ``x``'s device whatever device is current.
    """
    x3, out3, key = _validate(x, out, sign_words, mode, layout)
    if x3.numel() == 0:
        raise ValueError("compile_rht128_transform needs at least one token")
    with torch.cuda.device(x3.device):
        return _compile(x3, out3, sign_words, key, mode, layout)


def rht128_transform(x: torch.Tensor, out: torch.Tensor, sign_words: torch.Tensor, *,
                     mode: str = "forward", layout: str = "contig4") -> torch.Tensor:
    """Apply ``R`` (``mode="forward"``) or ``R^T`` (``"inverse"``) per 128-block
    of the last dim of ``x`` (``[tokens, D]`` or ``[tokens, heads, D]``, BF16
    or FP32, arbitrary token/head strides) into ``out`` (same shape, BF16 or
    FP32; ``out`` may alias ``x``). ``mode="identity"`` copies (benchmark
    baseline). ``layout`` picks the lane layout of the device functions.
    Launches on ``x``'s device and that device's current stream."""
    x3, out3, key = _validate(x, out, sign_words, mode, layout)
    if x3.numel() == 0:
        return out
    with torch.cuda.device(x3.device):
        with _LOCK:
            compiled = _CACHE.get(key)
        if compiled is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "RHT_128 compile miss during CUDA graph capture; "
                    "precompile with compile_rht128_transform before capture"
                )
            compiled = _compile(x3, out3, sign_words, key, mode, layout)
        run_compiled(compiled, _launch_args(x3, out3, sign_words))
    return out


__all__ = [
    "RHT_BLOCK",
    "RHT_HASH_MULTIPLIERS",
    "RHT_LAYOUTS",
    "RHT_MODES",
    "RHT_SCALE",
    "RHT_STAGE_BIT_ORDER",
    "clear_rht128_caches",
    "compile_rht128_transform",
    "rht128_cache_size",
    "rht128_fp32_emulate",
    "rht128_hash_multipliers",
    "rht128_hash_signs",
    "rht128_lane_index",
    "rht128_lane_multipliers",
    "rht128_reference",
    "rht128_seed",
    "rht128_sign_words",
    "rht128_signs",
    "rht128_transform",
    "rht128_warp_fwht",
    "rht128_warp_forward",
    "rht128_warp_inverse",
]
