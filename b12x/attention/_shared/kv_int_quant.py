"""Shared asymmetric per-64 integer KV-cache layout spec, CuTe DSL pack/unpack
primitives, paged graph-safe kernels, and bit-exact Torch oracle.

This module implements the v8 standard-attention uniform-only integer KV-cache
primitive (``#2942 K1``):

1. **Asymmetric per-64 ``i8`` (``u8`` codes ``0..255``, FP16 scale + ``u8`` zp):**
   - Zero-included group range ``[lo, hi] = [min(0, xmin), max(0, xmax)]`` so
     ``0.0`` is always representable exactly (``q == zp => 0.0``).
   - Non-finite/extreme sanitization on write: ``NaN -> +0.0``, ``-0.0 -> +0.0``,
     clamp to ``[-2^126, +2^126]`` (exact BF16/FP32 ``0x7E800000``) so
     ``hi - lo <= 2^127 < FLT_MAX`` never overflows FP32.
   - All-zero group (``hi == lo == 0.0``): ``scale_f16 = 0x0000 (+0.0)``,
     ``zp = 0``, ``q_i = 0``.
   - Non-zero group (``hi > lo``):
     ``raw_scale = div.rn.f32(hi - lo, 255.0)``, clamped to
     ``[2^-24 (FP16 min subnormal), 65504.0 (FP16 max)]``, rounded UP toward
     ``+inf`` (``cvt.rp.f16.f32``, no ``.ftz``) so group endpoints never clip
     even under subnormal FP16 scales, and widened back via ``cvt.f32.f16``
     (no ``.ftz``).
   - ``zp = cvt.rni.s32.f32(clamp(div.rn.f32(0.0 - lo, scale), 0.0, 255.0))``
   - Frozen integer quantization formula:
     ``q = clamp(cvt.rni.s32.f32(clamp(div.rn.f32(x, scale), -255.0, 255.0)) + zp, 0, 255)``
     (intentionally ``rni(x / s) + zp`` rather than ``rni(x / s + zp)`` so
     half-integer tie rounding stays sign-symmetric around ``0.0`` regardless
     of ``zp`` parity, while preserving ``x == 0.0 => q == zp => x_hat == 0.0``).
   - ``prmt``-widen unpack (no ``xor 0x80808080`` bias ops):
     ``magic_z = 0x4B000000 | zp`` (exact FP32 ``2^23 + zp``),
     ``prmt 0x744{0..3}`` + ``sub.f32 magic_z`` + ``mul.rn.f32 scale`` +
     ``cvt.rn.bf16x2.f32``.

2. **Asymmetric per-64 ``i4`` (``u4`` codes ``0..15``, FP16 scale + packed 2-per-byte ``u4`` zp):**
   - Same exact group math with ``qmax = 15``.
   - Payload nibble order: byte ``k`` stores ``(q[2k] & 0xF) | ((q[2k+1] & 0xF) << 4)``.
   - Per-head ZP packing: ``ceil(G / 2)`` bytes per head so parallel per-head
     writers have zero cross-head write races; byte ``j`` stores
     ``(zp[2j] & 0xF) | ((zp[2j+1] & 0xF) << 4)`` (unused high nibble is ``0``
     when ``G`` is odd).
   - ``prmt``-widen unpack extracts low/high nibbles (``& 0x0F0F0F0F``,
     ``>> 4``) and runs the identical ``prmt + sub magic_z + mul s`` pipeline
     (16 BF16 values per 8 B load).

3. **MLA RoPE ``i8`` (64 dims, ``u8`` codes ``0..255``, FP32 scale + FP32 offset, 72 B):**
   - Sanitized range ``[xmin, xmax]`` (no zero-inclusion required).
   - ``offset = xmin`` (FP32); if ``xmax == xmin``, ``scale = 0.0``, ``q_i = 0``
     (exact reconstruction of any constant group).
   - Else ``scale = div.rn.f32(xmax - offset, 255.0)``; if ``scale > 0.0``,
     ``q = cvt.rni.s32.f32(clamp(div.rn.f32(x - offset, scale), 0.0, 255.0))``.
   - ``prmt``-widen unpack: ``prmt 0x744{0..3}`` + ``sub.f32 0f4B000000`` +
     ``fma.rn.f32(q_f, scale, offset)`` + ``cvt.rn.bf16x2.f32``.

4. **Payload-first, metadata-last 16 B-aligned record layouts:**
   - Every head's quantized payload is 16 B-aligned for ``Uint128`` vector loads
     and ``paged_staging_gather_kv``; every metadata array is naturally aligned;
     trailing record padding bytes are explicitly zeroed on write so prefill,
     decode, and verify routes produce byte-identical records.
"""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compiler import (
    KernelCompileSpec,
    compile as compile_cute,
    key_field,
    run_compiled,
)
from b12x._lib.intrinsics import (
    align_up,
    cvt_f32_to_bf16_bits,
    div_rn_f32,
    fmax_f32,
    fmin_f32,
    get_ptr_as_int64,
    ld_global_nc_u8,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_global_v2_u32,
    ld_global_v4_u32,
    ld_shared_i32,
    st_global_u8,
    st_global_u16,
    st_global_u32,
    st_global_v2_f32,
    st_global_v2_u32,
    st_global_v4_u32,
    st_shared_i32,
)
from b12x._lib.program_cache import register_program_cache
from b12x._lib.utils import current_cuda_stream


# =============================================================================
# Frozen Binary Layout Constants & Specifications
# =============================================================================

KV_INT_LAYOUT_VERSION = 1
KV_INT_GROUP_SIZE = 64
KV_RECORD_ALIGN = 16

# Exact BF16/FP32 clamp bound: 2^126 (0x7E800000). Guarantees hi - lo <= 2^127 < FLT_MAX.
KV_INT_MAX_ABS_INPUT = float(2**126)
# Exact FP16 minimum positive subnormal: 2^-24 (FP16 0x0001, FP32 0x33800000).
KV_FP16_MIN_SUBNORMAL = float(2**-24)
# Exact FP16 maximum finite value: 65504.0 (FP16 0x7BFF, FP32 0x477FE000).
KV_FP16_MAX = 65504.0

KV_INT8_QMAX = 255
KV_INT4_QMAX = 15

# Design B 16-token INT4 Block-Mean Subtraction (BMS) frozen contract (RFC #402 + #411).
KV_BMS_BLOCK_ROWS = 16
KV_BMS_SEAL_ROWS = 64
KV_BMS_PAGE_VERSION = 1
KV_SEALKV_I4_QMAX = 7

_MLA_CONTENT_FORMATS = ("bf16", "fp8", "i8", "i4", "i4m")
_MLA_ROPE_FORMATS = (None, "bf16", "i8")
# "fp8_mimo_g64" is explicitly named for MiMo's per-64 FP32-scale E4M3 layout
# (distinct from Qwen/Muse per-head FP8 layouts).
_GQA_PLANE_FORMATS = ("bf16", "fp8_mimo_g64", "i8", "i4", "i4m")


def is_bms_fmt(fmt: str | None) -> bool:
    """Return True if a single plane or MLA content format uses Design B BMS ``sealkv_i4``."""
    return fmt == "i4m"


@dataclass(frozen=True)
class MlaRecordLayout:
    """16 B-aligned payload-first binary layout for a single MLA token record."""

    latent_dim: int
    rope_dim: int
    content_fmt: str
    rope_fmt: str | None
    latent_groups: int
    latent_payload_offset: int
    latent_payload_bytes: int
    rope_payload_offset: int
    rope_payload_bytes: int
    latent_scales_offset: int
    latent_scales_bytes: int
    rope_meta_gap_offset: int
    rope_meta_gap_bytes: int
    rope_meta_offset: int
    rope_meta_bytes: int
    latent_zps_offset: int
    latent_zps_bytes: int
    unaligned_bytes: int
    record_bytes: int
    pad_bytes: int


@dataclass(frozen=True)
class GqaPlaneLayout:
    """16 B-aligned payload-first binary layout for one GQA/SWA plane (K or V)."""

    kv_heads: int
    head_dim: int
    fmt: str
    groups_per_head: int
    head_payload_bytes: int
    payload_offset: int
    payload_bytes: int
    scale_elem_bytes: int
    scales_offset: int
    scales_bytes: int
    zp_bytes_per_head: int
    zps_offset: int
    zps_bytes: int
    unaligned_bytes: int
    record_bytes: int
    pad_bytes: int


@dataclass(frozen=True)
class GqaRecordLayout:
    """16 B-aligned payload-first binary layout for a combined GQA/SWA K+V token record."""

    kv_heads: int
    k_dim: int
    v_dim: int
    k_fmt: str
    v_fmt: str
    k_groups_per_head: int
    v_groups_per_head: int
    k_head_payload_bytes: int
    v_head_payload_bytes: int
    k_payload_offset: int
    k_payload_bytes: int
    v_payload_offset: int
    v_payload_bytes: int
    k_scale_elem_bytes: int
    v_scale_elem_bytes: int
    k_scales_offset: int
    k_scales_bytes: int
    v_scales_offset: int
    v_scales_bytes: int
    k_zp_bytes_per_head: int
    v_zp_bytes_per_head: int
    k_zps_offset: int
    k_zps_bytes: int
    v_zps_offset: int
    v_zps_bytes: int
    unaligned_bytes: int
    record_bytes: int
    pad_bytes: int


def _plane_elem_geometry(head_dim: int, fmt: str) -> tuple[int, int, int, int]:
    """Return (groups_per_head, head_payload_bytes, scale_elem_bytes, zp_bytes_per_head)."""
    if head_dim <= 0 or head_dim % KV_INT_GROUP_SIZE != 0:
        raise ValueError(
            f"head_dim must be a positive multiple of {KV_INT_GROUP_SIZE}, got {head_dim}"
        )
    if fmt not in _GQA_PLANE_FORMATS:
        raise ValueError(f"unsupported GQA plane format {fmt!r}; expected one of {_GQA_PLANE_FORMATS}")
    groups = head_dim // KV_INT_GROUP_SIZE
    if fmt == "bf16":
        return 0, head_dim * 2, 0, 0
    if fmt == "fp8_mimo_g64":
        return groups, head_dim, 4, 0
    if fmt == "i8":
        return groups, head_dim, 2, groups
    # i4 / i4m: packed 2 codes/byte and per-head packed 2 zero points/byte (ceil(G/2)).
    return groups, head_dim // 2, 2, (groups + 1) // 2


def mla_record_layout(
    content_fmt: str,
    rope_fmt: str | None = "bf16",
    *,
    latent_dim: int = 512,
    rope_dim: int = 64,
) -> MlaRecordLayout:
    """Compute exact 16 B-aligned byte offsets for an MLA token record.

    Supported formats:
    - ``content_fmt`` in ``{"bf16", "fp8", "i8", "i4"}``
    - ``rope_fmt`` in ``{None, "bf16", "i8"}`` (use ``rope_dim=0`` or ``rope_fmt=None`` for NoPE)

    Record sizes for 512 latent + 64 RoPE (16 B-aligned):
    - ``bf16:bf16`` = 1152 B, ``bf16:i8`` = 1104 B
    - ``fp8:bf16`` = 656 B (shipped GLM/Hy4/Kimi layout), ``fp8:i8`` = 608 B
    - ``i8:bf16`` = 672 B, ``i8:i8`` = 608 B
    - ``i4:bf16`` = 416 B, ``i4:i8`` = 352 B

    Record sizes for 512 NoPE (``rope_dim=0`` or ``rope_fmt=None``):
    - ``bf16`` = 1024 B, ``fp8`` = 528 B, ``i8`` = 544 B, ``i4`` = 288 B
    """
    latent_dim = int(latent_dim)
    rope_dim = int(rope_dim)
    if latent_dim <= 0 or latent_dim % KV_INT_GROUP_SIZE != 0:
        raise ValueError(
            f"latent_dim must be a positive multiple of {KV_INT_GROUP_SIZE}, got {latent_dim}"
        )
    if content_fmt not in _MLA_CONTENT_FORMATS:
        raise ValueError(
            f"unsupported MLA content_fmt {content_fmt!r}; expected one of {_MLA_CONTENT_FORMATS}"
        )
    if rope_fmt not in _MLA_ROPE_FORMATS:
        raise ValueError(
            f"unsupported MLA rope_fmt {rope_fmt!r}; expected one of {_MLA_ROPE_FORMATS}"
        )
    if rope_fmt is None:
        rope_dim = 0
    elif rope_dim == 0:
        rope_fmt = None
    elif rope_dim != KV_INT_GROUP_SIZE:
        raise ValueError(
            f"MLA rope_dim must be 0 or {KV_INT_GROUP_SIZE}, got {rope_dim}"
        )

    # Preserve exact shipped FP8 (E4M3 per-128 + FP32 scales) layout:
    # [0, latent_dim) latent E4M3 | [latent_dim, latent_dim + 4*(latent_dim/128)) FP32 scales
    # | [scales_end, ...) RoPE payload | (RoPE i8 meta if i8).
    if content_fmt == "fp8":
        if latent_dim % 128 != 0:
            raise ValueError(f"MLA fp8 requires latent_dim divisible by 128, got {latent_dim}")
        latent_groups = latent_dim // 128
        latent_payload_offset = 0
        latent_payload_bytes = latent_dim
        latent_scales_offset = latent_payload_bytes
        latent_scales_bytes = latent_groups * 4
        cursor = latent_scales_offset + latent_scales_bytes
        if rope_fmt is None:
            rope_payload_offset = cursor
            rope_payload_bytes = 0
            rope_meta_offset = cursor
            rope_meta_bytes = 0
        elif rope_fmt == "bf16":
            rope_payload_offset = cursor
            rope_payload_bytes = rope_dim * 2
            cursor += rope_payload_bytes
            rope_meta_offset = cursor
            rope_meta_bytes = 0
        else:  # rope_fmt == "i8"
            rope_payload_offset = cursor
            rope_payload_bytes = rope_dim
            cursor += rope_payload_bytes
            rope_meta_gap_offset = cursor
            rope_meta_offset = align_up(cursor, 8)
            rope_meta_gap_bytes = rope_meta_offset - rope_meta_gap_offset
            rope_meta_bytes = 8
            cursor = rope_meta_offset + rope_meta_bytes
        if rope_fmt != "i8":
            rope_meta_gap_offset = cursor
            rope_meta_gap_bytes = 0
        record_bytes = align_up(cursor, KV_RECORD_ALIGN)
        return MlaRecordLayout(
            latent_dim=latent_dim,
            rope_dim=rope_dim,
            content_fmt=content_fmt,
            rope_fmt=rope_fmt,
            latent_groups=latent_groups,
            latent_payload_offset=latent_payload_offset,
            latent_payload_bytes=latent_payload_bytes,
            rope_payload_offset=rope_payload_offset,
            rope_payload_bytes=rope_payload_bytes,
            latent_scales_offset=latent_scales_offset,
            latent_scales_bytes=latent_scales_bytes,
            rope_meta_gap_offset=rope_meta_gap_offset,
            rope_meta_gap_bytes=rope_meta_gap_bytes,
            rope_meta_offset=rope_meta_offset,
            rope_meta_bytes=rope_meta_bytes,
            latent_zps_offset=cursor,
            latent_zps_bytes=0,
            unaligned_bytes=cursor,
            record_bytes=record_bytes,
            pad_bytes=record_bytes - cursor,
        )

    # Payload-first, metadata-last layout for bf16, i8, i4:
    # [latent_payload (16B)] [rope_payload (16B)] [latent_scales (FP16)] [gap (0..6B)] [rope_meta (FP32x2, 8B)] [latent_zps] [zero_pad]
    latent_groups = 0 if content_fmt == "bf16" else latent_dim // KV_INT_GROUP_SIZE
    latent_payload_offset = 0
    if content_fmt == "bf16":
        latent_payload_bytes = latent_dim * 2
        latent_scales_bytes = 0
        latent_zps_bytes = 0
    elif content_fmt == "i8":
        latent_payload_bytes = latent_dim
        latent_scales_bytes = latent_groups * 2
        latent_zps_bytes = latent_groups
    else:  # i4
        latent_payload_bytes = latent_dim // 2
        latent_scales_bytes = latent_groups * 2
        latent_zps_bytes = (latent_groups + 1) // 2

    cursor = latent_payload_bytes
    rope_payload_offset = cursor
    if rope_fmt is None:
        rope_payload_bytes = 0
        rope_meta_bytes = 0
    elif rope_fmt == "bf16":
        rope_payload_bytes = rope_dim * 2
        rope_meta_bytes = 0
    else:  # rope_fmt == "i8"
        rope_payload_bytes = rope_dim
        rope_meta_bytes = 8  # FP32 scale + FP32 offset
    cursor += rope_payload_bytes

    latent_scales_offset = align_up(cursor, 2) if latent_scales_bytes > 0 else cursor
    cursor = latent_scales_offset + latent_scales_bytes

    rope_meta_gap_offset = cursor
    rope_meta_offset = align_up(cursor, 8) if rope_meta_bytes > 0 else cursor
    rope_meta_gap_bytes = rope_meta_offset - rope_meta_gap_offset
    cursor = rope_meta_offset + rope_meta_bytes

    latent_zps_offset = cursor
    cursor += latent_zps_bytes

    record_bytes = align_up(cursor, KV_RECORD_ALIGN)
    return MlaRecordLayout(
        latent_dim=latent_dim,
        rope_dim=rope_dim,
        content_fmt=content_fmt,
        rope_fmt=rope_fmt,
        latent_groups=latent_groups,
        latent_payload_offset=latent_payload_offset,
        latent_payload_bytes=latent_payload_bytes,
        rope_payload_offset=rope_payload_offset,
        rope_payload_bytes=rope_payload_bytes,
        latent_scales_offset=latent_scales_offset,
        latent_scales_bytes=latent_scales_bytes,
        rope_meta_gap_offset=rope_meta_gap_offset,
        rope_meta_gap_bytes=rope_meta_gap_bytes,
        rope_meta_offset=rope_meta_offset,
        rope_meta_bytes=rope_meta_bytes,
        latent_zps_offset=latent_zps_offset,
        latent_zps_bytes=latent_zps_bytes,
        unaligned_bytes=cursor,
        record_bytes=record_bytes,
        pad_bytes=record_bytes - cursor,
    )


def parse_mla_kv_cache(
    kv_cache: str,
    *,
    latent_dim: int = 512,
    rope_dim: int = 64,
) -> MlaRecordLayout:
    """Parse canonical MLA KV cache format strings (e.g. ``'bf16'``, ``'fp8'``,
    ``'i8'``, ``'i8:bf16'``, ``'i8:i8'``, ``'i4'``, ``'i4:bf16'``, ``'i4:i8'``)
    into the frozen :class:`MlaRecordLayout`."""
    if not isinstance(kv_cache, str) or not kv_cache:
        raise ValueError(f"kv_cache must be a non-empty string, got {kv_cache!r}")
    if ":" in kv_cache:
        parts = kv_cache.split(":")
        if len(parts) != 2:
            raise ValueError(f"invalid MLA kv_cache format {kv_cache!r}")
        content_fmt, rope_fmt_raw = parts
        if rope_dim == 0:
            raise ValueError(
                f"NoPE MLA (rope_dim=0) does not accept explicit RoPE format in {kv_cache!r}"
            )
        if content_fmt in ("fp8", "bf16") and rope_fmt_raw != "bf16":
            raise ValueError(
                f"unsupported MLA kv_cache format {kv_cache!r}: "
                f"{content_fmt!r} only supports BF16 RoPE (explicit ':i8' RoPE requires 'i8' or 'i4' latents)"
            )
        rope_fmt: str | None = rope_fmt_raw
    else:
        content_fmt = kv_cache
        rope_fmt = "bf16" if rope_dim > 0 else None
    return mla_record_layout(
        content_fmt, rope_fmt, latent_dim=latent_dim, rope_dim=rope_dim
    )


def canonical_mla_kv_cache(
    kv_cache: str,
    *,
    latent_dim: int = 512,
    rope_dim: int = 64,
) -> str:
    """Canonicalize an MLA KV cache format string so equivalent aliases share one
    geometry, compile key, and program name (e.g. ``'i8'`` -> ``'i8:bf16'``,
    ``'fp8:bf16'`` -> ``'fp8'``, ``'bf16:bf16'`` -> ``'bf16'``)."""
    lay = parse_mla_kv_cache(kv_cache, latent_dim=latent_dim, rope_dim=rope_dim)
    if lay.rope_fmt is None or lay.content_fmt in ("bf16", "fp8"):
        return lay.content_fmt
    return f"{lay.content_fmt}:{lay.rope_fmt}"


def mla_kv_cache_tag(kv_cache: str | MlaRecordLayout, *, rope_dim: int = 64) -> str:
    """Return a filesystem/symbol-safe canonical tag for an MLA KV format string or layout."""
    lay = (
        kv_cache
        if isinstance(kv_cache, MlaRecordLayout)
        else parse_mla_kv_cache(kv_cache, rope_dim=rope_dim)
    )
    if lay.rope_fmt is None or lay.rope_fmt == "bf16":
        return lay.content_fmt
    return f"{lay.content_fmt}_{lay.rope_fmt}"


def gqa_plane_layout(kv_heads: int, head_dim: int, fmt: str) -> GqaPlaneLayout:
    """Compute payload-first 16 B-aligned layout for a single GQA/SWA plane (K or V)."""
    kv_heads = int(kv_heads)
    head_dim = int(head_dim)
    if kv_heads <= 0:
        raise ValueError(f"kv_heads must be positive, got {kv_heads}")
    groups, head_payload_bytes, scale_elem_bytes, zp_bytes_per_head = _plane_elem_geometry(
        head_dim, fmt
    )
    payload_offset = 0
    payload_bytes = kv_heads * head_payload_bytes
    cursor = payload_bytes
    scales_bytes = kv_heads * groups * scale_elem_bytes
    scales_offset = align_up(cursor, scale_elem_bytes) if scales_bytes > 0 else cursor
    cursor = scales_offset + scales_bytes
    zps_bytes = kv_heads * zp_bytes_per_head
    zps_offset = cursor
    cursor += zps_bytes
    record_bytes = align_up(cursor, KV_RECORD_ALIGN)
    return GqaPlaneLayout(
        kv_heads=kv_heads,
        head_dim=head_dim,
        fmt=fmt,
        groups_per_head=groups,
        head_payload_bytes=head_payload_bytes,
        payload_offset=payload_offset,
        payload_bytes=payload_bytes,
        scale_elem_bytes=scale_elem_bytes,
        scales_offset=scales_offset,
        scales_bytes=scales_bytes,
        zp_bytes_per_head=zp_bytes_per_head,
        zps_offset=zps_offset,
        zps_bytes=zps_bytes,
        unaligned_bytes=cursor,
        record_bytes=record_bytes,
        pad_bytes=record_bytes - cursor,
    )


def gqa_record_layout(
    kv_heads: int,
    k_dim: int,
    v_dim: int,
    k_fmt: str,
    v_fmt: str | None = None,
) -> GqaRecordLayout:
    """Compute payload-first 16 B-aligned layout for a combined GQA/SWA K+V record.

    Supports equal head dims (D=64, 128, 192, 256) and unequal K/V dims (e.g.
    MiMo K=192, V=128) as well as asymmetric K:V formats (e.g. ``i8:i4``).
    Every head's K and V payload is 16 B-aligned because ``head_dim % 64 == 0``
    implies every head payload is a multiple of 32 B.
    """
    kv_heads = int(kv_heads)
    k_dim = int(k_dim)
    v_dim = int(v_dim)
    v_fmt_resolved = k_fmt if v_fmt is None else v_fmt
    if kv_heads <= 0:
        raise ValueError(f"kv_heads must be positive, got {kv_heads}")
    k_groups, k_head_bytes, k_scale_elem, k_zp_per_head = _plane_elem_geometry(k_dim, k_fmt)
    if v_dim == 0:
        v_groups = v_head_bytes = v_scale_elem = v_zp_per_head = 0
    else:
        v_groups, v_head_bytes, v_scale_elem, v_zp_per_head = _plane_elem_geometry(
            v_dim, v_fmt_resolved
        )

    k_payload_offset = 0
    k_payload_bytes = kv_heads * k_head_bytes
    v_payload_offset = k_payload_bytes
    v_payload_bytes = kv_heads * v_head_bytes
    cursor = v_payload_offset + v_payload_bytes

    k_scales_bytes = kv_heads * k_groups * k_scale_elem
    k_scales_offset = align_up(cursor, k_scale_elem) if k_scales_bytes > 0 else cursor
    cursor = k_scales_offset + k_scales_bytes

    v_scales_bytes = kv_heads * v_groups * v_scale_elem
    v_scales_offset = align_up(cursor, v_scale_elem) if v_scales_bytes > 0 else cursor
    cursor = v_scales_offset + v_scales_bytes

    k_zps_bytes = kv_heads * k_zp_per_head
    k_zps_offset = cursor
    cursor += k_zps_bytes

    v_zps_bytes = kv_heads * v_zp_per_head
    v_zps_offset = cursor
    cursor += v_zps_bytes

    record_bytes = align_up(cursor, KV_RECORD_ALIGN)
    return GqaRecordLayout(
        kv_heads=kv_heads,
        k_dim=k_dim,
        v_dim=v_dim,
        k_fmt=k_fmt,
        v_fmt=v_fmt_resolved,
        k_groups_per_head=k_groups,
        v_groups_per_head=v_groups,
        k_head_payload_bytes=k_head_bytes,
        v_head_payload_bytes=v_head_bytes,
        k_payload_offset=k_payload_offset,
        k_payload_bytes=k_payload_bytes,
        v_payload_offset=v_payload_offset,
        v_payload_bytes=v_payload_bytes,
        k_scale_elem_bytes=k_scale_elem,
        v_scale_elem_bytes=v_scale_elem,
        k_scales_offset=k_scales_offset,
        k_scales_bytes=k_scales_bytes,
        v_scales_offset=v_scales_offset,
        v_scales_bytes=v_scales_bytes,
        k_zp_bytes_per_head=k_zp_per_head,
        v_zp_bytes_per_head=v_zp_per_head,
        k_zps_offset=k_zps_offset,
        k_zps_bytes=k_zps_bytes,
        v_zps_offset=v_zps_offset,
        v_zps_bytes=v_zps_bytes,
        unaligned_bytes=cursor,
        record_bytes=record_bytes,
        pad_bytes=record_bytes - cursor,
    )


@dataclass(frozen=True)
class SealkvI4PlaneLayout:
    """16 B-aligned binary layout of one ``sealkv_i4`` 16-token block-mean header plane.

    Locked format (RFC #402 Q1 + #411):
    - ``[0, kv_heads * (head_dim // 2))``: packed zero-is-zero two's-complement 4-bit
      signed nibbles ``(q_signed & 0xF)`` with ``q_signed in [-7..+7]`` (``head h`` at
      ``h * (head_dim // 2)``; low nibble = even dim ``2k``, high nibble = odd dim ``2k+1``).
    - ``[scales_offset, scales_offset + kv_heads * 2)``: per-head FP16 round-up scales
      (``head h`` at ``scales_offset + h * 2``).
    - ``[unaligned_bytes, header_bytes)``: zero padding up to 16 B alignment.
    All-zero bytes decode to exact IEEE ``+0.0`` (``q = 0``, ``scale = +0.0``).
    """

    kv_heads: int
    head_dim: int
    head_payload_bytes: int
    payload_offset: int
    payload_bytes: int
    scales_offset: int
    scales_bytes: int
    unaligned_bytes: int
    header_bytes: int
    pad_bytes: int


@dataclass(frozen=True)
class SealkvI4GqaHeaderLayout:
    """16 B-aligned ``sealkv_i4`` block header for a GQA page (combined K+V row or single plane).

    - ``i4m`` K+V row: ``[K sealkv_i4 plane (16-B aligned) | V sealkv_i4 plane (16-B aligned)]``
    - ``i8:i4m`` K+V row: ``[V sealkv_i4 plane (16-B aligned)]`` (``k_plane=None``)
    - Single ``i4m`` plane (``v_dim == 0``): ``[K sealkv_i4 plane (16-B aligned)]``
    - Non-BMS layouts: ``k_plane=None, v_plane=None, header_bytes=0``.
    """

    kv_heads: int
    k_dim: int
    v_dim: int
    k_plane: SealkvI4PlaneLayout | None
    v_plane: SealkvI4PlaneLayout | None
    k_header_offset: int
    v_header_offset: int
    header_bytes: int


@dataclass(frozen=True)
class BmsPageLayout:
    """16 B-aligned BMS page layout (``KV_BMS_PAGE_VERSION = 1``).

    A page stores ``page_rows`` (positive multiple of 64) K1 token records of
    ``record_bytes`` followed by ``page_rows // 16`` ``sealkv_i4`` headers of
    ``header_bytes`` each. ``header_bytes == 0`` represents a plain (non-BMS) page.
    """

    page_rows: int
    record_bytes: int
    header_bytes: int
    headers_per_page: int
    headers_offset: int
    page_stride_bytes: int
    bytes_per_token: int


def sealkv_i4_plane_layout(kv_heads: int, head_dim: int) -> SealkvI4PlaneLayout:
    """Compute exact 16 B-aligned ``sealkv_i4`` header layout for one ``[kv_heads, head_dim]`` plane."""
    kv_heads = int(kv_heads)
    head_dim = int(head_dim)
    if kv_heads <= 0:
        raise ValueError(f"kv_heads must be positive, got {kv_heads}")
    if head_dim <= 0 or head_dim % KV_INT_GROUP_SIZE != 0:
        raise ValueError(
            f"head_dim must be a positive multiple of {KV_INT_GROUP_SIZE}, got {head_dim}"
        )
    head_payload_bytes = head_dim // 2
    payload_bytes = kv_heads * head_payload_bytes
    scales_offset = payload_bytes
    scales_bytes = kv_heads * 2
    unaligned_bytes = scales_offset + scales_bytes
    header_bytes = align_up(unaligned_bytes, KV_RECORD_ALIGN)
    return SealkvI4PlaneLayout(
        kv_heads=kv_heads,
        head_dim=head_dim,
        head_payload_bytes=head_payload_bytes,
        payload_offset=0,
        payload_bytes=payload_bytes,
        scales_offset=scales_offset,
        scales_bytes=scales_bytes,
        unaligned_bytes=unaligned_bytes,
        header_bytes=header_bytes,
        pad_bytes=header_bytes - unaligned_bytes,
    )


def sealkv_i4_gqa_header_layout(layout: GqaRecordLayout) -> SealkvI4GqaHeaderLayout:
    """Compute exact 16 B-aligned ``sealkv_i4`` block header layout for a GQA record layout."""
    k_plane = (
        sealkv_i4_plane_layout(layout.kv_heads, layout.k_dim)
        if is_bms_fmt(layout.k_fmt)
        else None
    )
    v_plane = (
        sealkv_i4_plane_layout(layout.kv_heads, layout.v_dim)
        if layout.v_dim > 0 and is_bms_fmt(layout.v_fmt)
        else None
    )
    k_header_offset = 0
    v_header_offset = k_plane.header_bytes if k_plane is not None else 0
    header_bytes = v_header_offset + (v_plane.header_bytes if v_plane is not None else 0)
    return SealkvI4GqaHeaderLayout(
        kv_heads=layout.kv_heads,
        k_dim=layout.k_dim,
        v_dim=layout.v_dim,
        k_plane=k_plane,
        v_plane=v_plane,
        k_header_offset=k_header_offset,
        v_header_offset=v_header_offset,
        header_bytes=header_bytes,
    )


def sealkv_i4_mla_header_layout(layout: MlaRecordLayout) -> SealkvI4PlaneLayout | None:
    """Return the 16 B-aligned ``sealkv_i4`` header layout for MLA ``i4m`` (272 B for D=512), else ``None``."""
    if not is_bms_fmt(layout.content_fmt):
        return None
    return sealkv_i4_plane_layout(1, layout.latent_dim)


def bms_page_layout(
    record_bytes: int,
    header_bytes: int,
    *,
    page_rows: int = KV_BMS_SEAL_ROWS,
) -> BmsPageLayout:
    """Compute exact 16 B-aligned BMS page layout for ``page_rows`` records and ``page_rows // 16`` headers."""
    page_rows = int(page_rows)
    record_bytes = int(record_bytes)
    header_bytes = int(header_bytes)
    if page_rows <= 0 or page_rows % KV_BMS_SEAL_ROWS != 0:
        raise ValueError(
            f"BMS page_rows must be a positive multiple of {KV_BMS_SEAL_ROWS}, got {page_rows}"
        )
    if record_bytes <= 0 or record_bytes % KV_RECORD_ALIGN != 0:
        raise ValueError(
            f"record_bytes must be a positive multiple of {KV_RECORD_ALIGN}, got {record_bytes}"
        )
    if header_bytes < 0 or header_bytes % KV_RECORD_ALIGN != 0:
        raise ValueError(
            f"header_bytes must be a non-negative multiple of {KV_RECORD_ALIGN}, got {header_bytes}"
        )
    headers_per_page = page_rows // KV_BMS_BLOCK_ROWS
    headers_offset = page_rows * record_bytes
    page_stride_bytes = headers_offset + headers_per_page * header_bytes
    bytes_per_token = record_bytes + header_bytes // KV_BMS_BLOCK_ROWS
    return BmsPageLayout(
        page_rows=page_rows,
        record_bytes=record_bytes,
        header_bytes=header_bytes,
        headers_per_page=headers_per_page,
        headers_offset=headers_offset,
        page_stride_bytes=page_stride_bytes,
        bytes_per_token=bytes_per_token,
    )


def gqa_bms_page_layout(
    layout: GqaRecordLayout,
    *,
    page_rows: int = KV_BMS_SEAL_ROWS,
) -> BmsPageLayout:
    """Compute the :class:`BmsPageLayout` for a GQA record layout (plain stride when non-BMS)."""
    hdr = sealkv_i4_gqa_header_layout(layout)
    return bms_page_layout(layout.record_bytes, hdr.header_bytes, page_rows=page_rows)


def mla_bms_page_layout(
    layout: MlaRecordLayout,
    *,
    page_rows: int = KV_BMS_SEAL_ROWS,
) -> BmsPageLayout:
    """Compute the :class:`BmsPageLayout` for an MLA record layout (plain stride when non-BMS)."""
    hdr = sealkv_i4_mla_header_layout(layout)
    return bms_page_layout(
        layout.record_bytes,
        hdr.header_bytes if hdr is not None else 0,
        page_rows=page_rows,
    )


def bms_header_byte_offset(
    page_id: int,
    block_idx: int,
    page_layout: BmsPageLayout,
) -> int:
    """Host mirror of 64-bit byte offset of block header ``block_idx`` within ``page_id``."""
    page_id = int(page_id)
    block_idx = int(block_idx)
    if page_id < 0:
        raise ValueError("page_id must be non-negative")
    if block_idx < 0 or block_idx >= page_layout.headers_per_page:
        raise ValueError(
            f"block_idx must be in [0, {page_layout.headers_per_page}), got {block_idx}"
        )
    return (
        page_id * page_layout.page_stride_bytes
        + page_layout.headers_offset
        + block_idx * page_layout.header_bytes
    )


def bms_row_header_byte_offset(
    slot: int,
    page_layout: BmsPageLayout,
) -> int:
    """Host mirror of 64-bit byte offset of the 16-token block header covering ``slot``."""
    slot = int(slot)
    if slot < 0:
        raise ValueError("slot must be non-negative")
    page_id, in_page = divmod(slot, page_layout.page_rows)
    return bms_header_byte_offset(page_id, in_page >> 4, page_layout)


def slot_byte_offset(
    slot: int,
    *,
    page_size: int,
    page_stride_bytes: int,
    record_bytes: int,
) -> int:
    """Host mirror of the 64-bit paged slot-to-byte offset calculation."""
    if slot < 0:
        raise ValueError("slot must be non-negative")
    if page_size <= 0 or page_stride_bytes <= 0 or record_bytes <= 0:
        raise ValueError("page_size, page_stride_bytes, and record_bytes must be positive")
    page_id, in_page = divmod(int(slot), int(page_size))
    return page_id * int(page_stride_bytes) + in_page * int(record_bytes)


# =============================================================================
# Device-Side PTX & CuTe DSL Primitives (Reusable by K2 / K3 / K4)
# =============================================================================


@dsl_user_op
def sanitize_f32_for_kv_quant(x: Float32, *, loc=None, ip=None) -> Float32:
    """Map NaN -> +0.0, -0.0 -> +0.0, and clamp to [-2^126, +2^126]."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .pred p_ord, p_zero;
                .reg .f32 r;
                setp.eq.f32 p_ord, $1, $1;
                selp.f32 r, $1, 0f00000000, p_ord;
                setp.eq.f32 p_zero, r, 0f00000000;
                selp.f32 r, 0f00000000, r, p_zero;
                max.f32 r, r, 0fFE800000;
                min.f32 $0, r, 0f7E800000;
            }
            """,
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def cvt_f32_to_f16_bits(x: Float32, *, loc=None, ip=None) -> Uint32:
    """IEEE RNE convert float32 -> float16 (no .ftz) returning raw u16 bits in u32."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "{ .reg .f16 h; .reg .b16 b; cvt.rn.f16.f32 h, $1; mov.b16 b, h; cvt.u32.u16 $0, b; }",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def cvt_f32_to_f16_bits_rp(x: Float32, *, loc=None, ip=None) -> Uint32:
    """IEEE round-toward-+inf convert float32 -> float16 (no .ftz), raw u16 bits in u32.

    Used for per-64 FP16 scales (clamped to <= 65504.0 before conversion so the
    result never overflows to +inf) to guarantee ``scale >= span / qmax`` and
    eliminate endpoint clipping even under subnormal FP16 scales.
    """
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "{ .reg .f16 h; .reg .b16 b; cvt.rp.f16.f32 h, $1; mov.b16 b, h; cvt.u32.u16 $0, b; }",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def cvt_f16_bits_to_f32(bits: Uint32, *, loc=None, ip=None) -> Float32:
    """Exact IEEE float16 -> float32 widen (no .ftz, preserves FP16 subnormals)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(bits).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 b; .reg .f16 h; cvt.u16.u32 b, $1; mov.b16 h, b; cvt.f32.f16 $0, h; }",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def cvt_rni_s32_f32(x: Float32, *, loc=None, ip=None) -> Int32:
    """IEEE round-to-nearest-integer (ties to even) float32 -> int32."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "cvt.rni.s32.f32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_shared_u8_zext(smem_addr: Int32, *, loc=None, ip=None) -> Uint32:
    """Load one byte from shared memory, zero-extended to u32."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.u8 $0, [$1];",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_shared_u16_zext(smem_addr: Int32, *, loc=None, ip=None) -> Uint32:
    """Load 16 bits from shared memory, zero-extended to u32."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.u16 $0, [$1];",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_shared_v2_f32(smem_addr: Int32, *, loc=None, ip=None) -> Tuple[Float32, Float32]:
    """Load 64 bits (2 x float32) from shared memory."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v2.f32 {$0, $1}, [$2];",
        "=f,=f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def u8x2_asym_sub_zp_to_bf16x2(
    pair_u16: Uint32, zp: Uint32, *, loc=None, ip=None
) -> Uint32:
    """``prmt``-widen 2 unsigned ``u8`` codes (low 16 bits) to exact ``bf16x2(q - zp)``."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(pair_u16).ir_value(loc=loc, ip=ip),
                Uint32(zp).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b32 m, mz, u0, u1;
                .reg .f32 f0, f1, fmz;
                mov.b32 m, 0x4B000000;
                or.b32 mz, m, $2;
                mov.b32 fmz, mz;
                prmt.b32 u0, $1, m, 0x7440;
                prmt.b32 u1, $1, m, 0x7441;
                mov.b32 f0, u0;
                mov.b32 f1, u1;
                sub.f32 f0, f0, fmz;
                sub.f32 f1, f1, fmz;
                cvt.rn.bf16x2.f32 $0, f1, f0;
            }
            """,
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def u8x2_asym_to_bf16x2(
    pair_u16: Uint32, scale: Float32, zp: Uint32, *, loc=None, ip=None
) -> Uint32:
    """``prmt``-widen 2 unsigned ``u8`` codes (low 16 bits) to ``bf16x2((q - zp) * scale)``."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(pair_u16).ir_value(loc=loc, ip=ip),
                Float32(scale).ir_value(loc=loc, ip=ip),
                Uint32(zp).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b32 m, mz, u0, u1;
                .reg .f32 f0, f1, fmz;
                mov.b32 m, 0x4B000000;
                or.b32 mz, m, $3;
                mov.b32 fmz, mz;
                prmt.b32 u0, $1, m, 0x7440;
                prmt.b32 u1, $1, m, 0x7441;
                mov.b32 f0, u0;
                mov.b32 f1, u1;
                sub.f32 f0, f0, fmz;
                sub.f32 f1, f1, fmz;
                mul.rn.f32 f0, f0, $2;
                mul.rn.f32 f1, f1, $2;
                cvt.rn.bf16x2.f32 $0, f1, f0;
            }
            """,
            "=r,r,f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def u4x2_asym_sub_zp_to_bf16x2(
    byte_u8: Uint32, zp: Uint32, *, loc=None, ip=None
) -> Uint32:
    """``prmt``-widen 2 packed ``u4`` nibbles in low byte to exact ``bf16x2(q - zp)``."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(byte_u8).ir_value(loc=loc, ip=ip),
                Uint32(zp).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b32 lo, hi, m, mz, u0, u1;
                .reg .f32 f0, f1, fmz;
                and.b32 lo, $1, 0x0F;
                shr.b32 hi, $1, 4;
                and.b32 hi, hi, 0x0F;
                mov.b32 m, 0x4B000000;
                or.b32 mz, m, $2;
                mov.b32 fmz, mz;
                or.b32 u0, m, lo;
                or.b32 u1, m, hi;
                mov.b32 f0, u0;
                mov.b32 f1, u1;
                sub.f32 f0, f0, fmz;
                sub.f32 f1, f1, fmz;
                cvt.rn.bf16x2.f32 $0, f1, f0;
            }
            """,
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def u4x2_asym_to_bf16x2(
    byte_u8: Uint32, scale: Float32, zp: Uint32, *, loc=None, ip=None
) -> Uint32:
    """``prmt``-widen 2 packed ``u4`` nibbles in low byte to ``bf16x2((q - zp) * scale)``."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(byte_u8).ir_value(loc=loc, ip=ip),
                Float32(scale).ir_value(loc=loc, ip=ip),
                Uint32(zp).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b32 lo, hi, m, mz, u0, u1;
                .reg .f32 f0, f1, fmz;
                and.b32 lo, $1, 0x0F;
                shr.b32 hi, $1, 4;
                and.b32 hi, hi, 0x0F;
                mov.b32 m, 0x4B000000;
                or.b32 mz, m, $3;
                mov.b32 fmz, mz;
                or.b32 u0, m, lo;
                or.b32 u1, m, hi;
                mov.b32 f0, u0;
                mov.b32 f1, u1;
                sub.f32 f0, f0, fmz;
                sub.f32 f1, f1, fmz;
                mul.rn.f32 f0, f0, $2;
                mul.rn.f32 f1, f1, $2;
                cvt.rn.bf16x2.f32 $0, f1, f0;
            }
            """,
            "=r,r,f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def u8x2_rope_to_bf16x2(
    pair_u16: Uint32, scale: Float32, offset: Float32, *, loc=None, ip=None
) -> Uint32:
    """``prmt``-widen 2 unsigned ``u8`` RoPE codes (low 16 bits) to ``bf16x2(fma(q, s, o))``."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(pair_u16).ir_value(loc=loc, ip=ip),
                Float32(scale).ir_value(loc=loc, ip=ip),
                Float32(offset).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b32 m, u0, u1;
                .reg .f32 f0, f1;
                mov.b32 m, 0x4B000000;
                prmt.b32 u0, $1, m, 0x7440;
                prmt.b32 u1, $1, m, 0x7441;
                mov.b32 f0, u0;
                mov.b32 f1, u1;
                sub.f32 f0, f0, 0f4B000000;
                sub.f32 f1, f1, 0f4B000000;
                fma.rn.f32 f0, f0, $2, $3;
                fma.rn.f32 f1, f1, $2, $3;
                cvt.rn.bf16x2.f32 $0, f1, f0;
            }
            """,
            "=r,r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def u8x4_asym_sub_zp_to_bf16x2x2(
    word: Uint32, zp: Uint32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32]:
    """``prmt``-widen 4 unsigned ``u8`` codes in one ``u32`` to 2 exact ``bf16x2(q - zp)`` words."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Uint32(zp).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 m, mz, u0, u1, u2, u3;
            .reg .f32 f0, f1, f2, f3, fmz;
            mov.b32 m, 0x4B000000;
            or.b32 mz, m, $3;
            mov.b32 fmz, mz;
            prmt.b32 u0, $2, m, 0x7440;
            prmt.b32 u1, $2, m, 0x7441;
            prmt.b32 u2, $2, m, 0x7442;
            prmt.b32 u3, $2, m, 0x7443;
            mov.b32 f0, u0;
            mov.b32 f1, u1;
            mov.b32 f2, u2;
            mov.b32 f3, u3;
            sub.f32 f0, f0, fmz;
            sub.f32 f1, f1, fmz;
            sub.f32 f2, f2, fmz;
            sub.f32 f3, f3, fmz;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
        }
        """,
        "=r,=r,r,r",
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
def u4x8_asym_sub_zp_to_bf16x2x4(
    word: Uint32, zp: Uint32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """``prmt``-widen 8 packed ``u4`` codes in one ``u32`` to 4 exact ``bf16x2(q - zp)`` words."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Uint32(zp).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 xlo, xhi, m, mz, u0, u1, u2, u3, u4, u5, u6, u7;
            .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7, fmz;
            and.b32 xlo, $4, 0x0F0F0F0F;
            shr.b32 xhi, $4, 4;
            and.b32 xhi, xhi, 0x0F0F0F0F;
            mov.b32 m, 0x4B000000;
            or.b32 mz, m, $5;
            mov.b32 fmz, mz;
            prmt.b32 u0, xlo, m, 0x7440;
            prmt.b32 u1, xhi, m, 0x7440;
            prmt.b32 u2, xlo, m, 0x7441;
            prmt.b32 u3, xhi, m, 0x7441;
            prmt.b32 u4, xlo, m, 0x7442;
            prmt.b32 u5, xhi, m, 0x7442;
            prmt.b32 u6, xlo, m, 0x7443;
            prmt.b32 u7, xhi, m, 0x7443;
            mov.b32 f0, u0;
            mov.b32 f1, u1;
            mov.b32 f2, u2;
            mov.b32 f3, u3;
            mov.b32 f4, u4;
            mov.b32 f5, u5;
            mov.b32 f6, u6;
            mov.b32 f7, u7;
            sub.f32 f0, f0, fmz;
            sub.f32 f1, f1, fmz;
            sub.f32 f2, f2, fmz;
            sub.f32 f3, f3, fmz;
            sub.f32 f4, f4, fmz;
            sub.f32 f5, f5, fmz;
            sub.f32 f6, f6, fmz;
            sub.f32 f7, f7, fmz;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
            cvt.rn.bf16x2.f32 $2, f5, f4;
            cvt.rn.bf16x2.f32 $3, f7, f6;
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
def u8x4_per_elem_asym_to_bf16x2x2(
    word: Uint32,
    s0: Float32,
    s1: Float32,
    s2: Float32,
    s3: Float32,
    z0: Uint32,
    z1: Uint32,
    z2: Uint32,
    z3: Uint32,
    *,
    loc=None,
    ip=None,
) -> Tuple[Uint32, Uint32]:
    """``prmt``-widen 4 unsigned ``u8`` codes from 4 distinct tokens (e.g. from
    ``ldmatrix_m16n16x1_trans_b8``) with per-token ``(s_i, z_i)`` into 2 ``bf16x2`` words."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Float32(s0).ir_value(loc=loc, ip=ip),
            Float32(s1).ir_value(loc=loc, ip=ip),
            Float32(s2).ir_value(loc=loc, ip=ip),
            Float32(s3).ir_value(loc=loc, ip=ip),
            Uint32(z0).ir_value(loc=loc, ip=ip),
            Uint32(z1).ir_value(loc=loc, ip=ip),
            Uint32(z2).ir_value(loc=loc, ip=ip),
            Uint32(z3).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 m, mz0, mz1, mz2, mz3, u0, u1, u2, u3;
            .reg .f32 f0, f1, f2, f3, fmz0, fmz1, fmz2, fmz3;
            mov.b32 m, 0x4B000000;
            or.b32 mz0, m, $7;
            or.b32 mz1, m, $8;
            or.b32 mz2, m, $9;
            or.b32 mz3, m, $10;
            mov.b32 fmz0, mz0;
            mov.b32 fmz1, mz1;
            mov.b32 fmz2, mz2;
            mov.b32 fmz3, mz3;
            prmt.b32 u0, $2, m, 0x7440;
            prmt.b32 u1, $2, m, 0x7441;
            prmt.b32 u2, $2, m, 0x7442;
            prmt.b32 u3, $2, m, 0x7443;
            mov.b32 f0, u0;
            mov.b32 f1, u1;
            mov.b32 f2, u2;
            mov.b32 f3, u3;
            sub.f32 f0, f0, fmz0;
            sub.f32 f1, f1, fmz1;
            sub.f32 f2, f2, fmz2;
            sub.f32 f3, f3, fmz3;
            mul.rn.f32 f0, f0, $3;
            mul.rn.f32 f1, f1, $4;
            mul.rn.f32 f2, f2, $5;
            mul.rn.f32 f3, f3, $6;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
        }
        """,
        "=r,=r,r,f,f,f,f,r,r,r,r",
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
def ld_global_nc_u16(base_ptr: Int64, *, loc=None, ip=None) -> Uint32:
    """Load 16 bits from global memory via non-coherent cache (.nc), zero-extended."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.u16 $0, [$1];",
            "=r,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_nc_v2_f32(base_ptr: Int64, *, loc=None, ip=None) -> Tuple[Float32, Float32]:
    """Load 64 bits (2 x float32) from global memory via non-coherent cache (.nc)."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v2.f32 {$0, $1}, [$2];",
        "=f,=f,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def u8x8_asym_to_bf16x2x4(
    lo: Uint32, hi: Uint32, scale: Float32, zp: Uint32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """``prmt``-widen 8 unsigned ``u8`` codes ``(lo, hi)`` with ``(scale, zp)``
    into 4 ``bf16x2`` words: ``bf16((q - zp) * scale)``.

    Drops the two ``xor.b32 ..., 0x80808080`` bias ops required by signed ``s8``
    by encoding ``magic_z = 0x4B000000 | zp`` (exact FP32 ``2^23 + zp``).
    Uses exact ``sub.f32 + mul.rn.f32`` (never ``fma(2^23+q, s, -(2^23+z)*s)``,
    which loses 11 bits of precision and breaks ``q == zp => 0.0``).
    """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(lo).ir_value(loc=loc, ip=ip),
            Uint32(hi).ir_value(loc=loc, ip=ip),
            Float32(scale).ir_value(loc=loc, ip=ip),
            Uint32(zp).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 m, mz, u0, u1, u2, u3, u4, u5, u6, u7;
            .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7, fmz;
            mov.b32 m, 0x4B000000;
            or.b32 mz, m, $7;
            mov.b32 fmz, mz;
            prmt.b32 u0, $4, m, 0x7440;
            prmt.b32 u1, $4, m, 0x7441;
            prmt.b32 u2, $4, m, 0x7442;
            prmt.b32 u3, $4, m, 0x7443;
            prmt.b32 u4, $5, m, 0x7440;
            prmt.b32 u5, $5, m, 0x7441;
            prmt.b32 u6, $5, m, 0x7442;
            prmt.b32 u7, $5, m, 0x7443;
            mov.b32 f0, u0;
            mov.b32 f1, u1;
            mov.b32 f2, u2;
            mov.b32 f3, u3;
            mov.b32 f4, u4;
            mov.b32 f5, u5;
            mov.b32 f6, u6;
            mov.b32 f7, u7;
            sub.f32 f0, f0, fmz;
            sub.f32 f1, f1, fmz;
            sub.f32 f2, f2, fmz;
            sub.f32 f3, f3, fmz;
            sub.f32 f4, f4, fmz;
            sub.f32 f5, f5, fmz;
            sub.f32 f6, f6, fmz;
            sub.f32 f7, f7, fmz;
            mul.rn.f32 f0, f0, $6;
            mul.rn.f32 f1, f1, $6;
            mul.rn.f32 f2, f2, $6;
            mul.rn.f32 f3, f3, $6;
            mul.rn.f32 f4, f4, $6;
            mul.rn.f32 f5, f5, $6;
            mul.rn.f32 f6, f6, $6;
            mul.rn.f32 f7, f7, $6;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
            cvt.rn.bf16x2.f32 $2, f5, f4;
            cvt.rn.bf16x2.f32 $3, f7, f6;
        }
        """,
        "=r,=r,=r,=r,r,r,f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def u8x4_asym_to_bf16x2x2(
    word: Uint32, scale: Float32, zp: Uint32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32]:
    """``prmt``-widen 4 unsigned ``u8`` codes in one ``u32`` into 2 ``bf16x2`` words."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Float32(scale).ir_value(loc=loc, ip=ip),
            Uint32(zp).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 m, mz, u0, u1, u2, u3;
            .reg .f32 f0, f1, f2, f3, fmz;
            mov.b32 m, 0x4B000000;
            or.b32 mz, m, $4;
            mov.b32 fmz, mz;
            prmt.b32 u0, $2, m, 0x7440;
            prmt.b32 u1, $2, m, 0x7441;
            prmt.b32 u2, $2, m, 0x7442;
            prmt.b32 u3, $2, m, 0x7443;
            mov.b32 f0, u0;
            mov.b32 f1, u1;
            mov.b32 f2, u2;
            mov.b32 f3, u3;
            sub.f32 f0, f0, fmz;
            sub.f32 f1, f1, fmz;
            sub.f32 f2, f2, fmz;
            sub.f32 f3, f3, fmz;
            mul.rn.f32 f0, f0, $3;
            mul.rn.f32 f1, f1, $3;
            mul.rn.f32 f2, f2, $3;
            mul.rn.f32 f3, f3, $3;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
        }
        """,
        "=r,=r,r,f,r",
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
def u4x8_asym_to_bf16x2x4(
    word: Uint32, scale: Float32, zp: Uint32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """``prmt``-widen 8 packed ``u4`` codes (4 bytes in one ``u32``) into 4 ``bf16x2`` words.

    Low nibble of each byte is the even element, high nibble is the odd element.
    """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Float32(scale).ir_value(loc=loc, ip=ip),
            Uint32(zp).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 xlo, xhi, m, mz, u0, u1, u2, u3, u4, u5, u6, u7;
            .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7, fmz;
            and.b32 xlo, $4, 0x0F0F0F0F;
            shr.b32 xhi, $4, 4;
            and.b32 xhi, xhi, 0x0F0F0F0F;
            mov.b32 m, 0x4B000000;
            or.b32 mz, m, $6;
            mov.b32 fmz, mz;
            prmt.b32 u0, xlo, m, 0x7440;
            prmt.b32 u1, xhi, m, 0x7440;
            prmt.b32 u2, xlo, m, 0x7441;
            prmt.b32 u3, xhi, m, 0x7441;
            prmt.b32 u4, xlo, m, 0x7442;
            prmt.b32 u5, xhi, m, 0x7442;
            prmt.b32 u6, xlo, m, 0x7443;
            prmt.b32 u7, xhi, m, 0x7443;
            mov.b32 f0, u0;
            mov.b32 f1, u1;
            mov.b32 f2, u2;
            mov.b32 f3, u3;
            mov.b32 f4, u4;
            mov.b32 f5, u5;
            mov.b32 f6, u6;
            mov.b32 f7, u7;
            sub.f32 f0, f0, fmz;
            sub.f32 f1, f1, fmz;
            sub.f32 f2, f2, fmz;
            sub.f32 f3, f3, fmz;
            sub.f32 f4, f4, fmz;
            sub.f32 f5, f5, fmz;
            sub.f32 f6, f6, fmz;
            sub.f32 f7, f7, fmz;
            mul.rn.f32 f0, f0, $5;
            mul.rn.f32 f1, f1, $5;
            mul.rn.f32 f2, f2, $5;
            mul.rn.f32 f3, f3, $5;
            mul.rn.f32 f4, f4, $5;
            mul.rn.f32 f5, f5, $5;
            mul.rn.f32 f6, f6, $5;
            mul.rn.f32 f7, f7, $5;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
            cvt.rn.bf16x2.f32 $2, f5, f4;
            cvt.rn.bf16x2.f32 $3, f7, f6;
        }
        """,
        "=r,=r,=r,=r,r,f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@cute.jit
def u4x16_asym_to_bf16x2x8(lo: Uint32, hi: Uint32, scale: Float32, zp: Uint32):
    """``prmt``-widen 16 packed ``u4`` codes (8 B load ``(lo, hi)``) into 8 ``bf16x2`` words."""
    b0, b1, b2, b3 = u4x8_asym_to_bf16x2x4(lo, scale, zp)
    b4, b5, b6, b7 = u4x8_asym_to_bf16x2x4(hi, scale, zp)
    return b0, b1, b2, b3, b4, b5, b6, b7


@dsl_user_op
def u8x8_rope_to_bf16x2x4(
    lo: Uint32, hi: Uint32, scale: Float32, offset: Float32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """``prmt``-widen 8 unsigned ``u8`` RoPE codes ``(lo, hi)`` with FP32
    ``(scale, offset)`` into 4 ``bf16x2`` words: ``bf16(fma.rn.f32(q, scale, offset))``.
    """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(lo).ir_value(loc=loc, ip=ip),
            Uint32(hi).ir_value(loc=loc, ip=ip),
            Float32(scale).ir_value(loc=loc, ip=ip),
            Float32(offset).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 m, u0, u1, u2, u3, u4, u5, u6, u7;
            .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7;
            mov.b32 m, 0x4B000000;
            prmt.b32 u0, $4, m, 0x7440;
            prmt.b32 u1, $4, m, 0x7441;
            prmt.b32 u2, $4, m, 0x7442;
            prmt.b32 u3, $4, m, 0x7443;
            prmt.b32 u4, $5, m, 0x7440;
            prmt.b32 u5, $5, m, 0x7441;
            prmt.b32 u6, $5, m, 0x7442;
            prmt.b32 u7, $5, m, 0x7443;
            mov.b32 f0, u0;
            mov.b32 f1, u1;
            mov.b32 f2, u2;
            mov.b32 f3, u3;
            mov.b32 f4, u4;
            mov.b32 f5, u5;
            mov.b32 f6, u6;
            mov.b32 f7, u7;
            sub.f32 f0, f0, 0f4B000000;
            sub.f32 f1, f1, 0f4B000000;
            sub.f32 f2, f2, 0f4B000000;
            sub.f32 f3, f3, 0f4B000000;
            sub.f32 f4, f4, 0f4B000000;
            sub.f32 f5, f5, 0f4B000000;
            sub.f32 f6, f6, 0f4B000000;
            sub.f32 f7, f7, 0f4B000000;
            fma.rn.f32 f0, f0, $6, $7;
            fma.rn.f32 f1, f1, $6, $7;
            fma.rn.f32 f2, f2, $6, $7;
            fma.rn.f32 f3, f3, $6, $7;
            fma.rn.f32 f4, f4, $6, $7;
            fma.rn.f32 f5, f5, $6, $7;
            fma.rn.f32 f6, f6, $6, $7;
            fma.rn.f32 f7, f7, $6, $7;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
            cvt.rn.bf16x2.f32 $2, f5, f4;
            cvt.rn.bf16x2.f32 $3, f7, f6;
        }
        """,
        "=r,=r,=r,=r,r,r,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def u8x4_rope_to_bf16x2x2(
    word: Uint32, scale: Float32, offset: Float32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32]:
    """``prmt``-widen 4 unsigned ``u8`` RoPE codes in one ``u32`` into 2 ``bf16x2`` words."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Float32(scale).ir_value(loc=loc, ip=ip),
            Float32(offset).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 m, u0, u1, u2, u3;
            .reg .f32 f0, f1, f2, f3;
            mov.b32 m, 0x4B000000;
            prmt.b32 u0, $2, m, 0x7440;
            prmt.b32 u1, $2, m, 0x7441;
            prmt.b32 u2, $2, m, 0x7442;
            prmt.b32 u3, $2, m, 0x7443;
            mov.b32 f0, u0;
            mov.b32 f1, u1;
            mov.b32 f2, u2;
            mov.b32 f3, u3;
            sub.f32 f0, f0, 0f4B000000;
            sub.f32 f1, f1, 0f4B000000;
            sub.f32 f2, f2, 0f4B000000;
            sub.f32 f3, f3, 0f4B000000;
            fma.rn.f32 f0, f0, $3, $4;
            fma.rn.f32 f1, f1, $3, $4;
            fma.rn.f32 f2, f2, $3, $4;
            fma.rn.f32 f3, f3, $3, $4;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
        }
        """,
        "=r,=r,r,f,f",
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
def shfl_idx_u32(val: Uint32, src_lane: Int32, *, loc=None, ip=None) -> Uint32:
    """Broadcast a 32-bit unsigned value from ``src_lane`` within the warp."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(val).ir_value(loc=loc, ip=ip), Int32(src_lane).ir_value(loc=loc, ip=ip)],
            "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def shfl_idx_f32(val: Float32, src_lane: Int32, *, loc=None, ip=None) -> Float32:
    """Broadcast a 32-bit float value from ``src_lane`` within the warp."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip), Int32(src_lane).ir_value(loc=loc, ip=ip)],
            "shfl.sync.idx.b32 $0, $1, $2, 0x1f, 0xffffffff;",
            "=f,f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def zp_to_magic_f32(zp: Uint32, *, loc=None, ip=None) -> Float32:
    """Convert an integer zero-point ``zp`` in ``[0, 255]`` to FP32 ``2^23 + zp`` once."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(zp).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b32 m, mz;
                mov.b32 m, 0x4B000000;
                or.b32 mz, m, $1;
                mov.b32 $0, mz;
            }
            """,
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def u8x4_asym_sub_zp_fmz_to_bf16x2x2(
    word: Uint32, fmz: Float32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32]:
    """``prmt``-widen 4 ``u8`` codes in one ``u32`` using precomputed ``fmz = 2^23 + zp``."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Float32(fmz).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 m, u0, u1, u2, u3;
            .reg .f32 f0, f1, f2, f3;
            mov.b32 m, 0x4B000000;
            prmt.b32 u0, $2, m, 0x7440;
            prmt.b32 u1, $2, m, 0x7441;
            prmt.b32 u2, $2, m, 0x7442;
            prmt.b32 u3, $2, m, 0x7443;
            mov.b32 f0, u0;
            mov.b32 f1, u1;
            mov.b32 f2, u2;
            mov.b32 f3, u3;
            sub.f32 f0, f0, $3;
            sub.f32 f1, f1, $3;
            sub.f32 f2, f2, $3;
            sub.f32 f3, f3, $3;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
        }
        """,
        "=r,=r,r,f",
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
def u8x8_asym_sub_zp_fmz_to_bf16x2x4(
    lo: Uint32, hi: Uint32, fmz: Float32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """``prmt``-widen 8 ``u8`` codes ``(lo, hi)`` using precomputed ``fmz = 2^23 + zp``."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(lo).ir_value(loc=loc, ip=ip),
            Uint32(hi).ir_value(loc=loc, ip=ip),
            Float32(fmz).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 m, u0, u1, u2, u3, u4, u5, u6, u7;
            .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7;
            mov.b32 m, 0x4B000000;
            prmt.b32 u0, $4, m, 0x7440;
            prmt.b32 u1, $4, m, 0x7441;
            prmt.b32 u2, $4, m, 0x7442;
            prmt.b32 u3, $4, m, 0x7443;
            prmt.b32 u4, $5, m, 0x7440;
            prmt.b32 u5, $5, m, 0x7441;
            prmt.b32 u6, $5, m, 0x7442;
            prmt.b32 u7, $5, m, 0x7443;
            mov.b32 f0, u0;
            mov.b32 f1, u1;
            mov.b32 f2, u2;
            mov.b32 f3, u3;
            mov.b32 f4, u4;
            mov.b32 f5, u5;
            mov.b32 f6, u6;
            mov.b32 f7, u7;
            sub.f32 f0, f0, $6;
            sub.f32 f1, f1, $6;
            sub.f32 f2, f2, $6;
            sub.f32 f3, f3, $6;
            sub.f32 f4, f4, $6;
            sub.f32 f5, f5, $6;
            sub.f32 f6, f6, $6;
            sub.f32 f7, f7, $6;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
            cvt.rn.bf16x2.f32 $2, f5, f4;
            cvt.rn.bf16x2.f32 $3, f7, f6;
        }
        """,
        "=r,=r,=r,=r,r,r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def u8x8_asym_fmz_to_bf16x2x4(
    lo: Uint32, hi: Uint32, scale: Float32, fmz: Float32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """``prmt``-widen 8 ``u8`` codes ``(lo, hi)`` with ``scale`` and precomputed ``fmz = 2^23 + zp``."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(lo).ir_value(loc=loc, ip=ip),
            Uint32(hi).ir_value(loc=loc, ip=ip),
            Float32(scale).ir_value(loc=loc, ip=ip),
            Float32(fmz).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 m, u0, u1, u2, u3, u4, u5, u6, u7;
            .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7;
            mov.b32 m, 0x4B000000;
            prmt.b32 u0, $4, m, 0x7440;
            prmt.b32 u1, $4, m, 0x7441;
            prmt.b32 u2, $4, m, 0x7442;
            prmt.b32 u3, $4, m, 0x7443;
            prmt.b32 u4, $5, m, 0x7440;
            prmt.b32 u5, $5, m, 0x7441;
            prmt.b32 u6, $5, m, 0x7442;
            prmt.b32 u7, $5, m, 0x7443;
            mov.b32 f0, u0;
            mov.b32 f1, u1;
            mov.b32 f2, u2;
            mov.b32 f3, u3;
            mov.b32 f4, u4;
            mov.b32 f5, u5;
            mov.b32 f6, u6;
            mov.b32 f7, u7;
            sub.f32 f0, f0, $7;
            sub.f32 f1, f1, $7;
            sub.f32 f2, f2, $7;
            sub.f32 f3, f3, $7;
            sub.f32 f4, f4, $7;
            sub.f32 f5, f5, $7;
            sub.f32 f6, f6, $7;
            sub.f32 f7, f7, $7;
            mul.rn.f32 f0, f0, $6;
            mul.rn.f32 f1, f1, $6;
            mul.rn.f32 f2, f2, $6;
            mul.rn.f32 f3, f3, $6;
            mul.rn.f32 f4, f4, $6;
            mul.rn.f32 f5, f5, $6;
            mul.rn.f32 f6, f6, $6;
            mul.rn.f32 f7, f7, $6;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
            cvt.rn.bf16x2.f32 $2, f5, f4;
            cvt.rn.bf16x2.f32 $3, f7, f6;
        }
        """,
        "=r,=r,=r,=r,r,r,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def u8_zp_to_neg_bf16x2(zp: Uint32, *, loc=None, ip=None) -> Uint32:
    """Convert ``zp`` in ``[0, 255]`` to packed ``bf16x2(-float(zp))``."""
    result = llvm.inline_asm(
        T.i32(),
        [Uint32(zp).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .s32 nzp;
            .reg .f32 fz;
            neg.s32 nzp, $1;
            cvt.rn.f32.s32 fz, nzp;
            cvt.rn.bf16x2.f32 $0, fz, fz;
        }
        """,
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return Uint32(result)


@dsl_user_op
def u8x4_zp_to_neg_bf16x2x2(
    zp0: Uint32, zp1: Uint32, zp2: Uint32, zp3: Uint32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32]:
    """Convert four ``u8`` zero points into ``(bf16x2(-zp1, -zp0), bf16x2(-zp3, -zp2))``."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(zp0).ir_value(loc=loc, ip=ip),
            Uint32(zp1).ir_value(loc=loc, ip=ip),
            Uint32(zp2).ir_value(loc=loc, ip=ip),
            Uint32(zp3).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .s32 n0, n1, n2, n3;
            .reg .f32 f0, f1, f2, f3;
            neg.s32 n0, $2;
            neg.s32 n1, $3;
            neg.s32 n2, $4;
            neg.s32 n3, $5;
            cvt.rn.f32.s32 f0, n0;
            cvt.rn.f32.s32 f1, n1;
            cvt.rn.f32.s32 f2, n2;
            cvt.rn.f32.s32 f3, n3;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
        }
        """,
        "=r,=r,r,r,r,r",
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
def u8x8_sub_zp_bf16x2x4(
    lo: Uint32, hi: Uint32, neg_zp_bf16x2: Uint32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """Widen 8 ``u8`` codes into 4 bit-exact unscaled ``bf16x2`` ``(q - zp)`` words via ``HADD2.BF16``."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(lo).ir_value(loc=loc, ip=ip),
            Uint32(hi).ir_value(loc=loc, ip=ip),
            Uint32(neg_zp_bf16x2).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 z, r0, r1, r2, r3, b0, b1, b2, b3, m0, m1, m2, m3;
            mov.b32 z, 0;
            prmt.b32 r0, $4, z, 0x4140;
            prmt.b32 r1, $4, z, 0x4342;
            prmt.b32 r2, $5, z, 0x4140;
            prmt.b32 r3, $5, z, 0x4342;
            lop3.b32 b0, r0, 0x007F007F, 0x43004300, 0xEA;
            lop3.b32 b1, r1, 0x007F007F, 0x43004300, 0xEA;
            lop3.b32 b2, r2, 0x007F007F, 0x43004300, 0xEA;
            lop3.b32 b3, r3, 0x007F007F, 0x43004300, 0xEA;
            lop3.b32 m0, r0, 0x00800080, z, 0x0C;
            lop3.b32 m1, r1, 0x00800080, z, 0x0C;
            lop3.b32 m2, r2, 0x00800080, z, 0x0C;
            lop3.b32 m3, r3, 0x00800080, z, 0x0C;
            mul.lo.u32 m0, m0, 0x0186;
            mul.lo.u32 m1, m1, 0x0186;
            mul.lo.u32 m2, m2, 0x0186;
            mul.lo.u32 m3, m3, 0x0186;
            add.rn.bf16x2 b0, b0, m0;
            add.rn.bf16x2 b1, b1, m1;
            add.rn.bf16x2 b2, b2, m2;
            add.rn.bf16x2 b3, b3, m3;
            add.rn.bf16x2 $0, b0, $6;
            add.rn.bf16x2 $1, b1, $6;
            add.rn.bf16x2 $2, b2, $6;
            add.rn.bf16x2 $3, b3, $6;
        }
        """,
        "=r,=r,=r,=r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def u8x4_per_elem_sub_zp_bf16x2x2(
    word: Uint32, nz01: Uint32, nz23: Uint32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32]:
    """Widen 4 ``u8`` codes from 4 tokens into 2 bit-exact ``bf16x2`` ``(q - zp_i)`` words."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Uint32(nz01).ir_value(loc=loc, ip=ip),
            Uint32(nz23).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 z, r0, r1, b0, b1, m0, m1;
            mov.b32 z, 0;
            prmt.b32 r0, $2, z, 0x4140;
            prmt.b32 r1, $2, z, 0x4342;
            lop3.b32 b0, r0, 0x007F007F, 0x43004300, 0xEA;
            lop3.b32 b1, r1, 0x007F007F, 0x43004300, 0xEA;
            lop3.b32 m0, r0, 0x00800080, z, 0x0C;
            lop3.b32 m1, r1, 0x00800080, z, 0x0C;
            mul.lo.u32 m0, m0, 0x0186;
            mul.lo.u32 m1, m1, 0x0186;
            add.rn.bf16x2 b0, b0, m0;
            add.rn.bf16x2 b1, b1, m1;
            add.rn.bf16x2 $0, b0, $3;
            add.rn.bf16x2 $1, b1, $4;
        }
        """,
        "=r,=r,r,r,r",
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
def u4x8_sub_zp_bf16x2x4(
    word: Uint32, neg_128_zp_bf16x2: Uint32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """Widen 8 packed ``u4`` codes into 4 unscaled ``bf16x2`` ``(q - zp)`` words via ``0x4300`` + ``bf16`` add."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Uint32(neg_128_zp_bf16x2).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 xhi, r0, r1, r2, r3;
            shr.b32 xhi, $4, 4;
            prmt.b32 r0, $4, xhi, 0x0400;
            prmt.b32 r1, $4, xhi, 0x0501;
            prmt.b32 r2, $4, xhi, 0x0602;
            prmt.b32 r3, $4, xhi, 0x0703;
            lop3.b32 r0, r0, 0x000F000F, 0x43004300, 0xEA;
            lop3.b32 r1, r1, 0x000F000F, 0x43004300, 0xEA;
            lop3.b32 r2, r2, 0x000F000F, 0x43004300, 0xEA;
            lop3.b32 r3, r3, 0x000F000F, 0x43004300, 0xEA;
            add.rn.bf16x2 $0, r0, $5;
            add.rn.bf16x2 $1, r1, $5;
            add.rn.bf16x2 $2, r2, $5;
            add.rn.bf16x2 $3, r3, $5;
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
def u4x4x2_per_elem_sub_zp_bf16x2x4(
    code: Uint32, nz01: Uint32, nz23: Uint32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """Widen 4 packed ``u4`` pairs (even low nibble, odd high nibble) across 4 tokens into ``(e01, e23, o01, o23)``."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(code).ir_value(loc=loc, ip=ip),
            Uint32(nz01).ir_value(loc=loc, ip=ip),
            Uint32(nz23).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 xhi, r0, r1, r2, r3;
            shr.b32 xhi, $4, 4;
            prmt.b32 r0, $4, xhi, 0x0100;
            prmt.b32 r1, $4, xhi, 0x0302;
            prmt.b32 r2, $4, xhi, 0x0504;
            prmt.b32 r3, $4, xhi, 0x0706;
            lop3.b32 r0, r0, 0x000F000F, 0x43004300, 0xEA;
            lop3.b32 r1, r1, 0x000F000F, 0x43004300, 0xEA;
            lop3.b32 r2, r2, 0x000F000F, 0x43004300, 0xEA;
            lop3.b32 r3, r3, 0x000F000F, 0x43004300, 0xEA;
            add.rn.bf16x2 $0, r0, $5;
            add.rn.bf16x2 $1, r1, $6;
            add.rn.bf16x2 $2, r2, $5;
            add.rn.bf16x2 $3, r3, $6;
        }
        """,
        "=r,=r,=r,=r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def u4x8_asym_sub_zp_fmz_to_bf16x2x4(
    word: Uint32, fmz: Float32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """``prmt``-widen 8 packed ``u4`` codes in one ``u32`` using precomputed ``fmz = 2^23 + zp``."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Float32(fmz).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 xlo, xhi, m, u0, u1, u2, u3, u4, u5, u6, u7;
            .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7;
            and.b32 xlo, $4, 0x0F0F0F0F;
            shr.b32 xhi, $4, 4;
            and.b32 xhi, xhi, 0x0F0F0F0F;
            mov.b32 m, 0x4B000000;
            prmt.b32 u0, xlo, m, 0x7440;
            prmt.b32 u1, xhi, m, 0x7440;
            prmt.b32 u2, xlo, m, 0x7441;
            prmt.b32 u3, xhi, m, 0x7441;
            prmt.b32 u4, xlo, m, 0x7442;
            prmt.b32 u5, xhi, m, 0x7442;
            prmt.b32 u6, xlo, m, 0x7443;
            prmt.b32 u7, xhi, m, 0x7443;
            mov.b32 f0, u0;
            mov.b32 f1, u1;
            mov.b32 f2, u2;
            mov.b32 f3, u3;
            mov.b32 f4, u4;
            mov.b32 f5, u5;
            mov.b32 f6, u6;
            mov.b32 f7, u7;
            sub.f32 f0, f0, $5;
            sub.f32 f1, f1, $5;
            sub.f32 f2, f2, $5;
            sub.f32 f3, f3, $5;
            sub.f32 f4, f4, $5;
            sub.f32 f5, f5, $5;
            sub.f32 f6, f6, $5;
            sub.f32 f7, f7, $5;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
            cvt.rn.bf16x2.f32 $2, f5, f4;
            cvt.rn.bf16x2.f32 $3, f7, f6;
        }
        """,
        "=r,=r,=r,=r,r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def u4x8_asym_fmz_to_bf16x2x4(
    word: Uint32, scale: Float32, fmz: Float32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """``prmt``-widen 8 packed ``u4`` codes with ``scale`` and precomputed ``fmz = 2^23 + zp``."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Float32(scale).ir_value(loc=loc, ip=ip),
            Float32(fmz).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 xlo, xhi, m, u0, u1, u2, u3, u4, u5, u6, u7;
            .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7;
            and.b32 xlo, $4, 0x0F0F0F0F;
            shr.b32 xhi, $4, 4;
            and.b32 xhi, xhi, 0x0F0F0F0F;
            mov.b32 m, 0x4B000000;
            prmt.b32 u0, xlo, m, 0x7440;
            prmt.b32 u1, xhi, m, 0x7440;
            prmt.b32 u2, xlo, m, 0x7441;
            prmt.b32 u3, xhi, m, 0x7441;
            prmt.b32 u4, xlo, m, 0x7442;
            prmt.b32 u5, xhi, m, 0x7442;
            prmt.b32 u6, xlo, m, 0x7443;
            prmt.b32 u7, xhi, m, 0x7443;
            mov.b32 f0, u0;
            mov.b32 f1, u1;
            mov.b32 f2, u2;
            mov.b32 f3, u3;
            mov.b32 f4, u4;
            mov.b32 f5, u5;
            mov.b32 f6, u6;
            mov.b32 f7, u7;
            sub.f32 f0, f0, $6;
            sub.f32 f1, f1, $6;
            sub.f32 f2, f2, $6;
            sub.f32 f3, f3, $6;
            sub.f32 f4, f4, $6;
            sub.f32 f5, f5, $6;
            sub.f32 f6, f6, $6;
            sub.f32 f7, f7, $6;
            mul.rn.f32 f0, f0, $5;
            mul.rn.f32 f1, f1, $5;
            mul.rn.f32 f2, f2, $5;
            mul.rn.f32 f3, f3, $5;
            mul.rn.f32 f4, f4, $5;
            mul.rn.f32 f5, f5, $5;
            mul.rn.f32 f6, f6, $5;
            mul.rn.f32 f7, f7, $5;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
            cvt.rn.bf16x2.f32 $2, f5, f4;
            cvt.rn.bf16x2.f32 $3, f7, f6;
        }
        """,
        "=r,=r,=r,=r,r,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def u8x8_asym_f16_1024_fma_to_bf16x2x4(
    lo: Uint32, hi: Uint32, scale: Float32, neg_1024_zp_scale: Float32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """Widen 8 ``u8`` codes via normalized ``0x6400 | q`` (``1024 + q``) FP16->F32 + FMA.

    Uses ``neg_1024_zp_scale = -(Float32(1024 + zp) * scale)``. Because ``(1024 + zp)``
    uses at most 11 significant bits and FP16 ``scale`` has at most 11 significand bits,
    their product is exact in FP32 and free of FP16 subnormals or rounding drift.
    """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(lo).ir_value(loc=loc, ip=ip),
            Uint32(hi).ir_value(loc=loc, ip=ip),
            Float32(scale).ir_value(loc=loc, ip=ip),
            Float32(neg_1024_zp_scale).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 r0, r1, r2, r3;
            .reg .f16 h0, h1, h2, h3, h4, h5, h6, h7;
            .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7;
            prmt.b32 r0, $4, 0x00006400, 0x5150;
            prmt.b32 r1, $4, 0x00006400, 0x5352;
            prmt.b32 r2, $5, 0x00006400, 0x5150;
            prmt.b32 r3, $5, 0x00006400, 0x5352;
            mov.b32 {h0, h1}, r0;
            mov.b32 {h2, h3}, r1;
            mov.b32 {h4, h5}, r2;
            mov.b32 {h6, h7}, r3;
            cvt.f32.f16 f0, h0;
            cvt.f32.f16 f1, h1;
            cvt.f32.f16 f2, h2;
            cvt.f32.f16 f3, h3;
            cvt.f32.f16 f4, h4;
            cvt.f32.f16 f5, h5;
            cvt.f32.f16 f6, h6;
            cvt.f32.f16 f7, h7;
            fma.rn.f32 f0, f0, $6, $7;
            fma.rn.f32 f1, f1, $6, $7;
            fma.rn.f32 f2, f2, $6, $7;
            fma.rn.f32 f3, f3, $6, $7;
            fma.rn.f32 f4, f4, $6, $7;
            fma.rn.f32 f5, f5, $6, $7;
            fma.rn.f32 f6, f6, $6, $7;
            fma.rn.f32 f7, f7, $6, $7;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
            cvt.rn.bf16x2.f32 $2, f5, f4;
            cvt.rn.bf16x2.f32 $3, f7, f6;
        }
        """,
        "=r,=r,=r,=r,r,r,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def u4x8_asym_f16_1024_fma_to_bf16x2x4(
    word: Uint32, scale: Float32, neg_1024_zp_scale: Float32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """Widen 8 packed ``u4`` codes via normalized ``0x6400 | q`` FP16->F32 + FMA."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Float32(scale).ir_value(loc=loc, ip=ip),
            Float32(neg_1024_zp_scale).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 xlo, xhi, r0, r1, r2, r3;
            .reg .f16 h0, h1, h2, h3, h4, h5, h6, h7;
            .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7;
            and.b32 xlo, $4, 0x0F0F0F0F;
            shr.b32 xhi, $4, 4;
            and.b32 xhi, xhi, 0x0F0F0F0F;
            prmt.b32 r0, xlo, 0x00006400, 0x5150;
            prmt.b32 r1, xhi, 0x00006400, 0x5150;
            prmt.b32 r2, xlo, 0x00006400, 0x5352;
            prmt.b32 r3, xhi, 0x00006400, 0x5352;
            mov.b32 {h0, h2}, r0;
            mov.b32 {h1, h3}, r1;
            mov.b32 {h4, h6}, r2;
            mov.b32 {h5, h7}, r3;
            cvt.f32.f16 f0, h0;
            cvt.f32.f16 f1, h1;
            cvt.f32.f16 f2, h2;
            cvt.f32.f16 f3, h3;
            cvt.f32.f16 f4, h4;
            cvt.f32.f16 f5, h5;
            cvt.f32.f16 f6, h6;
            cvt.f32.f16 f7, h7;
            fma.rn.f32 f0, f0, $5, $6;
            fma.rn.f32 f1, f1, $5, $6;
            fma.rn.f32 f2, f2, $5, $6;
            fma.rn.f32 f3, f3, $5, $6;
            fma.rn.f32 f4, f4, $5, $6;
            fma.rn.f32 f5, f5, $5, $6;
            fma.rn.f32 f6, f6, $5, $6;
            fma.rn.f32 f7, f7, $5, $6;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
            cvt.rn.bf16x2.f32 $2, f5, f4;
            cvt.rn.bf16x2.f32 $3, f7, f6;
        }
        """,
        "=r,=r,=r,=r,r,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def u4x8_asym_f16_1024_noshift_to_bf16x2x4(
    word: Uint32,
    scale: Float32,
    scale_div16: Float32,
    neg_1024_zp_scale: Float32,
    neg_64_zp_scale: Float32,
    *,
    loc=None,
    ip=None,
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """Shift-free widen of 8 packed ``u4`` codes using normalized ``0x6400`` FP16->F32 + FMA.

    High nibbles stay in bits ``[7:4]`` (representing ``16 * q_odd``), widened as
    ``1024 + 16*q_odd``, and scaled by ``scale / 16`` with offset ``-(64 + zp) * scale``.
    """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Float32(scale).ir_value(loc=loc, ip=ip),
            Float32(scale_div16).ir_value(loc=loc, ip=ip),
            Float32(neg_1024_zp_scale).ir_value(loc=loc, ip=ip),
            Float32(neg_64_zp_scale).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 xlo, xhi, r0, r1, r2, r3;
            .reg .f16 h0, h1, h2, h3, h4, h5, h6, h7;
            .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7;
            and.b32 xlo, $4, 0x0F0F0F0F;
            and.b32 xhi, $4, 0xF0F0F0F0;
            prmt.b32 r0, xlo, 0x00006400, 0x5150;
            prmt.b32 r1, xhi, 0x00006400, 0x5150;
            prmt.b32 r2, xlo, 0x00006400, 0x5352;
            prmt.b32 r3, xhi, 0x00006400, 0x5352;
            mov.b32 {h0, h2}, r0;
            mov.b32 {h1, h3}, r1;
            mov.b32 {h4, h6}, r2;
            mov.b32 {h5, h7}, r3;
            cvt.f32.f16 f0, h0;
            cvt.f32.f16 f1, h1;
            cvt.f32.f16 f2, h2;
            cvt.f32.f16 f3, h3;
            cvt.f32.f16 f4, h4;
            cvt.f32.f16 f5, h5;
            cvt.f32.f16 f6, h6;
            cvt.f32.f16 f7, h7;
            fma.rn.f32 f0, f0, $5, $7;
            fma.rn.f32 f1, f1, $6, $8;
            fma.rn.f32 f2, f2, $5, $7;
            fma.rn.f32 f3, f3, $6, $8;
            fma.rn.f32 f4, f4, $5, $7;
            fma.rn.f32 f5, f5, $6, $8;
            fma.rn.f32 f6, f6, $5, $7;
            fma.rn.f32 f7, f7, $6, $8;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
            cvt.rn.bf16x2.f32 $2, f5, f4;
            cvt.rn.bf16x2.f32 $3, f7, f6;
        }
        """,
        "=r,=r,=r,=r,r,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def u8x4_per_elem_asym_fmz_to_bf16x2x2(
    word: Uint32,
    s0: Float32,
    s1: Float32,
    s2: Float32,
    s3: Float32,
    fmz0: Float32,
    fmz1: Float32,
    fmz2: Float32,
    fmz3: Float32,
    *,
    loc=None,
    ip=None,
) -> Tuple[Uint32, Uint32]:
    """``prmt``-widen 4 unsigned ``u8`` codes from 4 distinct tokens with per-token ``(s_i, fmz_i)``."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Float32(s0).ir_value(loc=loc, ip=ip),
            Float32(s1).ir_value(loc=loc, ip=ip),
            Float32(s2).ir_value(loc=loc, ip=ip),
            Float32(s3).ir_value(loc=loc, ip=ip),
            Float32(fmz0).ir_value(loc=loc, ip=ip),
            Float32(fmz1).ir_value(loc=loc, ip=ip),
            Float32(fmz2).ir_value(loc=loc, ip=ip),
            Float32(fmz3).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 m, u0, u1, u2, u3;
            .reg .f32 f0, f1, f2, f3;
            mov.b32 m, 0x4B000000;
            prmt.b32 u0, $2, m, 0x7440;
            prmt.b32 u1, $2, m, 0x7441;
            prmt.b32 u2, $2, m, 0x7442;
            prmt.b32 u3, $2, m, 0x7443;
            mov.b32 f0, u0;
            mov.b32 f1, u1;
            mov.b32 f2, u2;
            mov.b32 f3, u3;
            sub.f32 f0, f0, $7;
            sub.f32 f1, f1, $8;
            sub.f32 f2, f2, $9;
            sub.f32 f3, f3, $10;
            mul.rn.f32 f0, f0, $3;
            mul.rn.f32 f1, f1, $4;
            mul.rn.f32 f2, f2, $5;
            mul.rn.f32 f3, f3, $6;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
        }
        """,
        "=r,=r,r,f,f,f,f,f,f,f,f",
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
def u8x4_per_elem_asym_sub_zp_fmz_to_bf16x2x2(
    word: Uint32,
    fmz0: Float32,
    fmz1: Float32,
    fmz2: Float32,
    fmz3: Float32,
    *,
    loc=None,
    ip=None,
) -> Tuple[Uint32, Uint32]:
    """``prmt``-widen 4 unsigned ``u8`` codes from 4 tokens using unscaled ``fmz_i = 2^23 + zp_i``."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Float32(fmz0).ir_value(loc=loc, ip=ip),
            Float32(fmz1).ir_value(loc=loc, ip=ip),
            Float32(fmz2).ir_value(loc=loc, ip=ip),
            Float32(fmz3).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 m, u0, u1, u2, u3;
            .reg .f32 f0, f1, f2, f3;
            mov.b32 m, 0x4B000000;
            prmt.b32 u0, $2, m, 0x7440;
            prmt.b32 u1, $2, m, 0x7441;
            prmt.b32 u2, $2, m, 0x7442;
            prmt.b32 u3, $2, m, 0x7443;
            mov.b32 f0, u0;
            mov.b32 f1, u1;
            mov.b32 f2, u2;
            mov.b32 f3, u3;
            sub.f32 f0, f0, $3;
            sub.f32 f1, f1, $4;
            sub.f32 f2, f2, $5;
            sub.f32 f3, f3, $6;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
        }
        """,
        "=r,=r,r,f,f,f,f",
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
def scale_bf16x2_by_f32x2(
    packed: Uint32, s0: Float32, s1: Float32, *, loc=None, ip=None
) -> Uint32:
    """Scale packed ``bf16x2`` ``(lo, hi)`` independently by ``(s0, s1)`` in FP32 and repack."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(packed).ir_value(loc=loc, ip=ip),
                Float32(s0).ir_value(loc=loc, ip=ip),
                Float32(s1).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b32 u0, u1;
                .reg .f32 f0, f1;
                shl.b32 u0, $1, 16;
                and.b32 u1, $1, 0xffff0000;
                mov.b32 f0, u0;
                mov.b32 f1, u1;
                mul.rn.f32 f0, f0, $2;
                mul.rn.f32 f1, f1, $3;
                cvt.rn.bf16x2.f32 $0, f1, f0;
            }
            """,
            "=r,r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def warp_min_f32(value: Float32) -> Float32:
    """Full-warp 32-lane butterfly min reduction."""
    for shift in cutlass.range_constexpr(5):
        value = fmin_f32(value, Float32(cute.arch.shuffle_sync_bfly(value, offset=1 << shift)))
    return value


@cute.jit
def warp_max_f32(value: Float32) -> Float32:
    """Full-warp 32-lane butterfly max reduction."""
    for shift in cutlass.range_constexpr(5):
        value = fmax_f32(value, Float32(cute.arch.shuffle_sync_bfly(value, offset=1 << shift)))
    return value


@cute.jit
def quantize_value_u_asym(
    x: Float32, scale: Float32, zp: Int32, qmax: cutlass.Constexpr
) -> Int32:
    """Quantize one sanitized FP32 value to ``[0, qmax]`` with exact zero preservation."""
    qf = div_rn_f32(x, scale)
    qf = fmin_f32(fmax_f32(qf, Float32(-float(qmax))), Float32(float(qmax)))
    qi = cvt_rni_s32_f32(qf) + zp
    if qi < Int32(0):
        qi = Int32(0)
    if qi > Int32(qmax):
        qi = Int32(qmax)
    return qi


@cute.jit
def quantize_value_u8_rope(x: Float32, scale: Float32, offset: Float32) -> Int32:
    """Quantize one sanitized FP32 RoPE value to ``[0, 255]``."""
    qf = div_rn_f32(x - offset, scale)
    qf = fmin_f32(fmax_f32(qf, Float32(0.0)), Float32(255.0))
    return cvt_rni_s32_f32(qf)


@cute.jit
def compute_asym_scale_zp(lo: Float32, hi: Float32, qmax: cutlass.Constexpr):
    """Thread-layout-agnostic asymmetric per-64 parameter solver.

    Given sanitized zero-included group bounds ``lo <= 0.0 <= hi`` and
    ``qmax`` (255 for ``i8``, 15 for ``i4``), returns
    ``(scale_f16_bits: Uint32, scale: Float32, zp: Int32)`` using
    ``cvt.rp.f16.f32`` (round-toward-``+inf``, clamped at ``65504.0``).

    Any K2/K3 writer regardless of warp/CTA lane layout calls this helper plus
    :func:`quantize_value_u_asym` to guarantee byte-identical KV records.
    """
    span = hi - lo
    scale_f16_bits = Uint32(0)
    scale = Float32(0.0)
    zp = Int32(0)
    if span > Float32(0.0):
        raw_scale = div_rn_f32(span, Float32(float(qmax)))
        clamped_scale = fmin_f32(
            fmax_f32(raw_scale, Float32(KV_FP16_MIN_SUBNORMAL)),
            Float32(KV_FP16_MAX),
        )
        scale_f16_bits = cvt_f32_to_f16_bits_rp(clamped_scale)
        scale = cvt_f16_bits_to_f32(scale_f16_bits)
        zp_f = fmin_f32(
            fmax_f32(div_rn_f32(Float32(0.0) - lo, scale), Float32(0.0)),
            Float32(float(qmax)),
        )
        zp = cvt_rni_s32_f32(zp_f)
    return scale_f16_bits, scale, zp


@cute.jit
def compute_rope_i8_scale_offset(xmin: Float32, xmax: Float32):
    """Thread-layout-agnostic MLA RoPE ``i8`` parameter solver.

    Given sanitized group bounds ``xmin <= xmax``, returns ``(scale, offset)``.
    """
    offset = xmin
    span = xmax - offset
    scale = Float32(0.0)
    if span > Float32(0.0):
        scale = div_rn_f32(span, Float32(255.0))
    return scale, offset


@cute.jit
def quantize_group64_asym(v0: Float32, v1: Float32, qmax: cutlass.Constexpr):
    """Warp-cooperative asymmetric per-64 quantizer (32 lanes x 2 values/lane).

    Returns ``(q0: Int32, q1: Int32, scale_f16_bits: Uint32, zp: Int32)`` where
    ``scale_f16_bits`` and ``zp`` are uniform across all 32 lanes.
    """
    x0 = sanitize_f32_for_kv_quant(v0)
    x1 = sanitize_f32_for_kv_quant(v1)
    lo = warp_min_f32(fmin_f32(Float32(0.0), fmin_f32(x0, x1)))
    hi = warp_max_f32(fmax_f32(Float32(0.0), fmax_f32(x0, x1)))
    scale_f16_bits, scale, zp = compute_asym_scale_zp(lo, hi, qmax)
    q0 = Int32(0)
    q1 = Int32(0)
    if scale > Float32(0.0):
        q0 = quantize_value_u_asym(x0, scale, zp, qmax)
        q1 = quantize_value_u_asym(x1, scale, zp, qmax)
    return q0, q1, scale_f16_bits, zp


@cute.jit
def quantize_group64_rope_i8(v0: Float32, v1: Float32):
    """Warp-cooperative MLA RoPE 64-dim ``i8`` quantizer (FP32 scale + FP32 offset).

    Returns ``(q0: Int32, q1: Int32, scale: Float32, offset: Float32)`` where
    ``scale`` and ``offset`` are uniform across all 32 lanes.
    """
    x0 = sanitize_f32_for_kv_quant(v0)
    x1 = sanitize_f32_for_kv_quant(v1)
    xmin = warp_min_f32(fmin_f32(x0, x1))
    xmax = warp_max_f32(fmax_f32(x0, x1))
    scale, offset = compute_rope_i8_scale_offset(xmin, xmax)
    q0 = Int32(0)
    q1 = Int32(0)
    if scale > Float32(0.0):
        q0 = quantize_value_u8_rope(x0, scale, offset)
        q1 = quantize_value_u8_rope(x1, scale, offset)
    return q0, q1, scale, offset


@cute.jit
def store_group64_u8_pairs(payload_ptr: Int64, q0: Int32, q1: Int32, lane: Int32):
    """Store 64 ``u8`` codes when lane ``l`` holds contiguous pair ``(2l, 2l+1)``."""
    packed16 = Uint32(q0 & Int32(0xFF)) | (Uint32(q1 & Int32(0xFF)) << Uint32(8))
    st_global_u16(payload_ptr + lane.to(Int64) * Int64(2), packed16)


@cute.jit
def store_group64_u8_strided32(payload_ptr: Int64, q0: Int32, q1: Int32, lane: Int32):
    """Store 64 ``u8`` codes when lane ``l`` holds strided pair ``(l, l+32)``."""
    st_global_u8(payload_ptr + lane.to(Int64), Uint8(q0 & Int32(0xFF)))
    st_global_u8(payload_ptr + (lane + Int32(32)).to(Int64), Uint8(q1 & Int32(0xFF)))


@cute.jit
def store_group64_u4_pairs(payload_ptr: Int64, q0: Int32, q1: Int32, lane: Int32):
    """Store 64 packed ``u4`` codes (32 B) when lane ``l`` holds contiguous pair ``(2l, 2l+1)``."""
    packed8 = Uint8((q0 & Int32(0xF)) | ((q1 & Int32(0xF)) << Int32(4)))
    st_global_u8(payload_ptr + lane.to(Int64), packed8)


@cute.jit
def store_group64_u4_strided32(payload_ptr: Int64, q0: Int32, q1: Int32, lane: Int32):
    """Store 64 packed ``u4`` codes (32 B) when lane ``l`` holds strided pair ``(l, l+32)``."""
    q0_other = Int32(cute.arch.shuffle_sync_bfly(q0, offset=1))
    q1_other = Int32(cute.arch.shuffle_sync_bfly(q1, offset=1))
    if (lane & Int32(1)) == Int32(0):
        half_idx = (lane >> Int32(1)).to(Int64)
        b0 = Uint8((q0 & Int32(0xF)) | ((q0_other & Int32(0xF)) << Int32(4)))
        b1 = Uint8((q1 & Int32(0xF)) | ((q1_other & Int32(0xF)) << Int32(4)))
        st_global_u8(payload_ptr + half_idx, b0)
        st_global_u8(payload_ptr + Int64(16) + half_idx, b1)


@dsl_user_op
def bf16_bits_to_f32(bits: Uint32, *, loc=None, ip=None) -> Float32:
    """Exact BF16 raw u16 bits (in low 16 bits of u32) -> float32."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(bits).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 t; shl.b32 t, $1, 16; mov.b32 $0, t; }",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def add_rn_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """Strict IEEE-754 ``add.rn.f32`` (prevents FMA contraction across routes)."""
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
def sub_rn_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """Strict IEEE-754 ``sub.rn.f32`` (prevents FMA contraction on ``x - mu_hat``)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "sub.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def mul_rn_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """Strict IEEE-754 ``mul.rn.f32`` (prevents FMA contraction across routes)."""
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
def fabs_f32(x: Float32, *, loc=None, ip=None) -> Float32:
    """Exact IEEE-754 ``abs.f32``."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(x).ir_value(loc=loc, ip=ip)],
            "abs.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def sealkv_i4x8_to_f32x8(
    word: Uint32, scale: Float32, *, loc=None, ip=None
) -> Tuple[Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32]:
    """Decode 8 packed ``sealkv_i4`` two's-complement nibbles into exact FP32 ``q_signed * scale``.

    Uses ``word ^ 0x88888888`` to convert zero-is-zero two's-complement nibbles
    ``[-7..+7]`` into offset-binary ``[1..15]`` (``0 -> 8``) in one instruction,
    then ``prmt + sub.f32 0f4B000008 + mul.rn.f32 scale``. All-zero bytes with
    ``scale = +0.0`` decode to exact IEEE ``+0.0``.
    """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 8),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Float32(scale).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 mx, mlo, mhi, m, u0, u1, u2, u3, u4, u5, u6, u7;
            .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7;
            xor.b32 mx, $8, 0x88888888;
            and.b32 mlo, mx, 0x0F0F0F0F;
            shr.b32 mhi, mx, 4;
            and.b32 mhi, mhi, 0x0F0F0F0F;
            mov.b32 m, 0x4B000000;
            prmt.b32 u0, mlo, m, 0x7440;
            prmt.b32 u1, mhi, m, 0x7440;
            prmt.b32 u2, mlo, m, 0x7441;
            prmt.b32 u3, mhi, m, 0x7441;
            prmt.b32 u4, mlo, m, 0x7442;
            prmt.b32 u5, mhi, m, 0x7442;
            prmt.b32 u6, mlo, m, 0x7443;
            prmt.b32 u7, mhi, m, 0x7443;
            mov.b32 f0, u0;
            mov.b32 f1, u1;
            mov.b32 f2, u2;
            mov.b32 f3, u3;
            mov.b32 f4, u4;
            mov.b32 f5, u5;
            mov.b32 f6, u6;
            mov.b32 f7, u7;
            sub.f32 f0, f0, 0f4B000008;
            sub.f32 f1, f1, 0f4B000008;
            sub.f32 f2, f2, 0f4B000008;
            sub.f32 f3, f3, 0f4B000008;
            sub.f32 f4, f4, 0f4B000008;
            sub.f32 f5, f5, 0f4B000008;
            sub.f32 f6, f6, 0f4B000008;
            sub.f32 f7, f7, 0f4B000008;
            mul.rn.f32 $0, f0, $9;
            mul.rn.f32 $1, f1, $9;
            mul.rn.f32 $2, f2, $9;
            mul.rn.f32 $3, f3, $9;
            mul.rn.f32 $4, f4, $9;
            mul.rn.f32 $5, f5, $9;
            mul.rn.f32 $6, f6, $9;
            mul.rn.f32 $7, f7, $9;
        }
        """,
        "=f,=f,=f,=f,=f,=f,=f,=f,r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), result, [i], loc=loc, ip=ip)) for i in range(8))


@dsl_user_op
def sealkv_i4x8_sub8_bf16x2x4(
    word: Uint32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """Decode 8 packed ``sealkv_i4`` nibbles into 4 exact unscaled ``bf16x2(q_signed)`` words.

    Uses ``xor 0x88888888`` + ``prmt`` + ``lop3 0x43004300`` + ``add.rn.bf16x2 0xC308C308``
    (``(128 + u) - 136 = q_signed in [-7..+7]``, exact in BF16; ``0x00 -> +0.0``).
    """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Uint32(word).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 mx, xhi, r0, r1, r2, r3, neg136;
            xor.b32 mx, $4, 0x88888888;
            shr.b32 xhi, mx, 4;
            prmt.b32 r0, mx, xhi, 0x0400;
            prmt.b32 r1, mx, xhi, 0x0501;
            prmt.b32 r2, mx, xhi, 0x0602;
            prmt.b32 r3, mx, xhi, 0x0703;
            lop3.b32 r0, r0, 0x000F000F, 0x43004300, 0xEA;
            lop3.b32 r1, r1, 0x000F000F, 0x43004300, 0xEA;
            lop3.b32 r2, r2, 0x000F000F, 0x43004300, 0xEA;
            lop3.b32 r3, r3, 0x000F000F, 0x43004300, 0xEA;
            mov.b32 neg136, 0xC308C308;
            add.rn.bf16x2 $0, r0, neg136;
            add.rn.bf16x2 $1, r1, neg136;
            add.rn.bf16x2 $2, r2, neg136;
            add.rn.bf16x2 $3, r3, neg136;
        }
        """,
        "=r,=r,=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def sealkv_i4x8_to_bf16x2x4(
    word: Uint32, scale: Float32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """Decode 8 packed ``sealkv_i4`` nibbles into 4 scaled ``bf16x2(q_signed * scale)`` words."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Float32(scale).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 mx, mlo, mhi, m, u0, u1, u2, u3, u4, u5, u6, u7;
            .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7;
            xor.b32 mx, $4, 0x88888888;
            and.b32 mlo, mx, 0x0F0F0F0F;
            shr.b32 mhi, mx, 4;
            and.b32 mhi, mhi, 0x0F0F0F0F;
            mov.b32 m, 0x4B000000;
            prmt.b32 u0, mlo, m, 0x7440;
            prmt.b32 u1, mhi, m, 0x7440;
            prmt.b32 u2, mlo, m, 0x7441;
            prmt.b32 u3, mhi, m, 0x7441;
            prmt.b32 u4, mlo, m, 0x7442;
            prmt.b32 u5, mhi, m, 0x7442;
            prmt.b32 u6, mlo, m, 0x7443;
            prmt.b32 u7, mhi, m, 0x7443;
            mov.b32 f0, u0;
            mov.b32 f1, u1;
            mov.b32 f2, u2;
            mov.b32 f3, u3;
            mov.b32 f4, u4;
            mov.b32 f5, u5;
            mov.b32 f6, u6;
            mov.b32 f7, u7;
            sub.f32 f0, f0, 0f4B000008;
            sub.f32 f1, f1, 0f4B000008;
            sub.f32 f2, f2, 0f4B000008;
            sub.f32 f3, f3, 0f4B000008;
            sub.f32 f4, f4, 0f4B000008;
            sub.f32 f5, f5, 0f4B000008;
            sub.f32 f6, f6, 0f4B000008;
            sub.f32 f7, f7, 0f4B000008;
            mul.rn.f32 f0, f0, $5;
            mul.rn.f32 f1, f1, $5;
            mul.rn.f32 f2, f2, $5;
            mul.rn.f32 f3, f3, $5;
            mul.rn.f32 f4, f4, $5;
            mul.rn.f32 f5, f5, $5;
            mul.rn.f32 f6, f6, $5;
            mul.rn.f32 f7, f7, $5;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
            cvt.rn.bf16x2.f32 $2, f5, f4;
            cvt.rn.bf16x2.f32 $3, f7, f6;
        }
        """,
        "=r,=r,=r,=r,r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def u4x8_asym_fma_mu_to_bf16x2x4(
    word: Uint32,
    scale: Float32,
    zp: Uint32,
    mu_word: Uint32,
    mu_scale: Float32,
    *,
    loc=None,
    ip=None,
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """Widen 8 packed ``u4`` residual codes + 8 packed ``sealkv_i4`` mean nibbles via ``fma.rn.f32``.

    Computes ``bf16(fma.rn.f32(q - zp, scale, mu_hat_f32))``. When ``mu_word == 0`` and
    ``mu_scale == +0.0`` (open page), matches :func:`u4x8_asym_to_bf16x2x4` bit-for-bit.
    """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Float32(scale).ir_value(loc=loc, ip=ip),
            Uint32(zp).ir_value(loc=loc, ip=ip),
            Uint32(mu_word).ir_value(loc=loc, ip=ip),
            Float32(mu_scale).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 xlo, xhi, mx, mlo, mhi, m, mz, u0, u1, u2, u3, u4, u5, u6, u7;
            .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7, fmz;
            .reg .f32 mu0, mu1, mu2, mu3, mu4, mu5, mu6, mu7;
            mov.b32 m, 0x4B000000;
            xor.b32 mx, $7, 0x88888888;
            and.b32 mlo, mx, 0x0F0F0F0F;
            shr.b32 mhi, mx, 4;
            and.b32 mhi, mhi, 0x0F0F0F0F;
            prmt.b32 u0, mlo, m, 0x7440;
            prmt.b32 u1, mhi, m, 0x7440;
            prmt.b32 u2, mlo, m, 0x7441;
            prmt.b32 u3, mhi, m, 0x7441;
            prmt.b32 u4, mlo, m, 0x7442;
            prmt.b32 u5, mhi, m, 0x7442;
            prmt.b32 u6, mlo, m, 0x7443;
            prmt.b32 u7, mhi, m, 0x7443;
            mov.b32 mu0, u0;
            mov.b32 mu1, u1;
            mov.b32 mu2, u2;
            mov.b32 mu3, u3;
            mov.b32 mu4, u4;
            mov.b32 mu5, u5;
            mov.b32 mu6, u6;
            mov.b32 mu7, u7;
            sub.f32 mu0, mu0, 0f4B000008;
            sub.f32 mu1, mu1, 0f4B000008;
            sub.f32 mu2, mu2, 0f4B000008;
            sub.f32 mu3, mu3, 0f4B000008;
            sub.f32 mu4, mu4, 0f4B000008;
            sub.f32 mu5, mu5, 0f4B000008;
            sub.f32 mu6, mu6, 0f4B000008;
            sub.f32 mu7, mu7, 0f4B000008;
            mul.rn.f32 mu0, mu0, $8;
            mul.rn.f32 mu1, mu1, $8;
            mul.rn.f32 mu2, mu2, $8;
            mul.rn.f32 mu3, mu3, $8;
            mul.rn.f32 mu4, mu4, $8;
            mul.rn.f32 mu5, mu5, $8;
            mul.rn.f32 mu6, mu6, $8;
            mul.rn.f32 mu7, mu7, $8;
            and.b32 xlo, $4, 0x0F0F0F0F;
            shr.b32 xhi, $4, 4;
            and.b32 xhi, xhi, 0x0F0F0F0F;
            or.b32 mz, m, $6;
            mov.b32 fmz, mz;
            prmt.b32 u0, xlo, m, 0x7440;
            prmt.b32 u1, xhi, m, 0x7440;
            prmt.b32 u2, xlo, m, 0x7441;
            prmt.b32 u3, xhi, m, 0x7441;
            prmt.b32 u4, xlo, m, 0x7442;
            prmt.b32 u5, xhi, m, 0x7442;
            prmt.b32 u6, xlo, m, 0x7443;
            prmt.b32 u7, xhi, m, 0x7443;
            mov.b32 f0, u0;
            mov.b32 f1, u1;
            mov.b32 f2, u2;
            mov.b32 f3, u3;
            mov.b32 f4, u4;
            mov.b32 f5, u5;
            mov.b32 f6, u6;
            mov.b32 f7, u7;
            sub.f32 f0, f0, fmz;
            sub.f32 f1, f1, fmz;
            sub.f32 f2, f2, fmz;
            sub.f32 f3, f3, fmz;
            sub.f32 f4, f4, fmz;
            sub.f32 f5, f5, fmz;
            sub.f32 f6, f6, fmz;
            sub.f32 f7, f7, fmz;
            fma.rn.f32 f0, f0, $5, mu0;
            fma.rn.f32 f1, f1, $5, mu1;
            fma.rn.f32 f2, f2, $5, mu2;
            fma.rn.f32 f3, f3, $5, mu3;
            fma.rn.f32 f4, f4, $5, mu4;
            fma.rn.f32 f5, f5, $5, mu5;
            fma.rn.f32 f6, f6, $5, mu6;
            fma.rn.f32 f7, f7, $5, mu7;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
            cvt.rn.bf16x2.f32 $2, f5, f4;
            cvt.rn.bf16x2.f32 $3, f7, f6;
        }
        """,
        "=r,=r,=r,=r,r,f,r,r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def u4x8_asym_fmz_fma_mu_to_bf16x2x4(
    word: Uint32,
    scale: Float32,
    fmz: Float32,
    mu_word: Uint32,
    mu_scale: Float32,
    *,
    loc=None,
    ip=None,
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """Widen 8 packed ``u4`` residual codes with precomputed ``fmz = 2^23 + zp`` + ``sealkv_i4`` mean."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Float32(scale).ir_value(loc=loc, ip=ip),
            Float32(fmz).ir_value(loc=loc, ip=ip),
            Uint32(mu_word).ir_value(loc=loc, ip=ip),
            Float32(mu_scale).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 xlo, xhi, mx, mlo, mhi, m, u0, u1, u2, u3, u4, u5, u6, u7;
            .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7;
            .reg .f32 mu0, mu1, mu2, mu3, mu4, mu5, mu6, mu7;
            mov.b32 m, 0x4B000000;
            xor.b32 mx, $7, 0x88888888;
            and.b32 mlo, mx, 0x0F0F0F0F;
            shr.b32 mhi, mx, 4;
            and.b32 mhi, mhi, 0x0F0F0F0F;
            prmt.b32 u0, mlo, m, 0x7440;
            prmt.b32 u1, mhi, m, 0x7440;
            prmt.b32 u2, mlo, m, 0x7441;
            prmt.b32 u3, mhi, m, 0x7441;
            prmt.b32 u4, mlo, m, 0x7442;
            prmt.b32 u5, mhi, m, 0x7442;
            prmt.b32 u6, mlo, m, 0x7443;
            prmt.b32 u7, mhi, m, 0x7443;
            mov.b32 mu0, u0;
            mov.b32 mu1, u1;
            mov.b32 mu2, u2;
            mov.b32 mu3, u3;
            mov.b32 mu4, u4;
            mov.b32 mu5, u5;
            mov.b32 mu6, u6;
            mov.b32 mu7, u7;
            sub.f32 mu0, mu0, 0f4B000008;
            sub.f32 mu1, mu1, 0f4B000008;
            sub.f32 mu2, mu2, 0f4B000008;
            sub.f32 mu3, mu3, 0f4B000008;
            sub.f32 mu4, mu4, 0f4B000008;
            sub.f32 mu5, mu5, 0f4B000008;
            sub.f32 mu6, mu6, 0f4B000008;
            sub.f32 mu7, mu7, 0f4B000008;
            mul.rn.f32 mu0, mu0, $8;
            mul.rn.f32 mu1, mu1, $8;
            mul.rn.f32 mu2, mu2, $8;
            mul.rn.f32 mu3, mu3, $8;
            mul.rn.f32 mu4, mu4, $8;
            mul.rn.f32 mu5, mu5, $8;
            mul.rn.f32 mu6, mu6, $8;
            mul.rn.f32 mu7, mu7, $8;
            and.b32 xlo, $4, 0x0F0F0F0F;
            shr.b32 xhi, $4, 4;
            and.b32 xhi, xhi, 0x0F0F0F0F;
            prmt.b32 u0, xlo, m, 0x7440;
            prmt.b32 u1, xhi, m, 0x7440;
            prmt.b32 u2, xlo, m, 0x7441;
            prmt.b32 u3, xhi, m, 0x7441;
            prmt.b32 u4, xlo, m, 0x7442;
            prmt.b32 u5, xhi, m, 0x7442;
            prmt.b32 u6, xlo, m, 0x7443;
            prmt.b32 u7, xhi, m, 0x7443;
            mov.b32 f0, u0;
            mov.b32 f1, u1;
            mov.b32 f2, u2;
            mov.b32 f3, u3;
            mov.b32 f4, u4;
            mov.b32 f5, u5;
            mov.b32 f6, u6;
            mov.b32 f7, u7;
            sub.f32 f0, f0, $6;
            sub.f32 f1, f1, $6;
            sub.f32 f2, f2, $6;
            sub.f32 f3, f3, $6;
            sub.f32 f4, f4, $6;
            sub.f32 f5, f5, $6;
            sub.f32 f6, f6, $6;
            sub.f32 f7, f7, $6;
            fma.rn.f32 f0, f0, $5, mu0;
            fma.rn.f32 f1, f1, $5, mu1;
            fma.rn.f32 f2, f2, $5, mu2;
            fma.rn.f32 f3, f3, $5, mu3;
            fma.rn.f32 f4, f4, $5, mu4;
            fma.rn.f32 f5, f5, $5, mu5;
            fma.rn.f32 f6, f6, $5, mu6;
            fma.rn.f32 f7, f7, $5, mu7;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
            cvt.rn.bf16x2.f32 $2, f5, f4;
            cvt.rn.bf16x2.f32 $3, f7, f6;
        }
        """,
        "=r,=r,=r,=r,r,f,f,r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def u4x8_asym_f16_1024_fma_mu_to_bf16x2x4(
    word: Uint32,
    scale: Float32,
    neg_1024_zp_scale: Float32,
    mu_word: Uint32,
    mu_scale: Float32,
    *,
    loc=None,
    ip=None,
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """Widen 8 packed ``u4`` codes via ``0x6400`` FP16->F32 + FMA, then fold ``sealkv_i4`` mean.

    Because both ``(q - zp) * scale`` (<= 15 sig bits) and ``q_mu * mu_scale`` (<= 14 sig bits)
    are exact in FP32, ``fma.rn.f32(q_mu, mu_scale, (q - zp) * scale)`` is bit-for-bit identical
    to ``fma.rn.f32(q - zp, scale, mu_hat_f32)`` while saving 8 FP32 multiplies per 8 elements.
    """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(word).ir_value(loc=loc, ip=ip),
            Float32(scale).ir_value(loc=loc, ip=ip),
            Float32(neg_1024_zp_scale).ir_value(loc=loc, ip=ip),
            Uint32(mu_word).ir_value(loc=loc, ip=ip),
            Float32(mu_scale).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 xlo, xhi, r0, r1, r2, r3, mx, mlo, mhi, m, u0, u1, u2, u3, u4, u5, u6, u7;
            .reg .f16 h0, h1, h2, h3, h4, h5, h6, h7;
            .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7;
            .reg .f32 qm0, qm1, qm2, qm3, qm4, qm5, qm6, qm7;
            and.b32 xlo, $4, 0x0F0F0F0F;
            shr.b32 xhi, $4, 4;
            and.b32 xhi, xhi, 0x0F0F0F0F;
            prmt.b32 r0, xlo, 0x00006400, 0x5150;
            prmt.b32 r1, xhi, 0x00006400, 0x5150;
            prmt.b32 r2, xlo, 0x00006400, 0x5352;
            prmt.b32 r3, xhi, 0x00006400, 0x5352;
            mov.b32 {h0, h2}, r0;
            mov.b32 {h1, h3}, r1;
            mov.b32 {h4, h6}, r2;
            mov.b32 {h5, h7}, r3;
            cvt.f32.f16 f0, h0;
            cvt.f32.f16 f1, h1;
            cvt.f32.f16 f2, h2;
            cvt.f32.f16 f3, h3;
            cvt.f32.f16 f4, h4;
            cvt.f32.f16 f5, h5;
            cvt.f32.f16 f6, h6;
            cvt.f32.f16 f7, h7;
            fma.rn.f32 f0, f0, $5, $6;
            fma.rn.f32 f1, f1, $5, $6;
            fma.rn.f32 f2, f2, $5, $6;
            fma.rn.f32 f3, f3, $5, $6;
            fma.rn.f32 f4, f4, $5, $6;
            fma.rn.f32 f5, f5, $5, $6;
            fma.rn.f32 f6, f6, $5, $6;
            fma.rn.f32 f7, f7, $5, $6;
            xor.b32 mx, $7, 0x88888888;
            and.b32 mlo, mx, 0x0F0F0F0F;
            shr.b32 mhi, mx, 4;
            and.b32 mhi, mhi, 0x0F0F0F0F;
            mov.b32 m, 0x4B000000;
            prmt.b32 u0, mlo, m, 0x7440;
            prmt.b32 u1, mhi, m, 0x7440;
            prmt.b32 u2, mlo, m, 0x7441;
            prmt.b32 u3, mhi, m, 0x7441;
            prmt.b32 u4, mlo, m, 0x7442;
            prmt.b32 u5, mhi, m, 0x7442;
            prmt.b32 u6, mlo, m, 0x7443;
            prmt.b32 u7, mhi, m, 0x7443;
            mov.b32 qm0, u0;
            mov.b32 qm1, u1;
            mov.b32 qm2, u2;
            mov.b32 qm3, u3;
            mov.b32 qm4, u4;
            mov.b32 qm5, u5;
            mov.b32 qm6, u6;
            mov.b32 qm7, u7;
            sub.f32 qm0, qm0, 0f4B000008;
            sub.f32 qm1, qm1, 0f4B000008;
            sub.f32 qm2, qm2, 0f4B000008;
            sub.f32 qm3, qm3, 0f4B000008;
            sub.f32 qm4, qm4, 0f4B000008;
            sub.f32 qm5, qm5, 0f4B000008;
            sub.f32 qm6, qm6, 0f4B000008;
            sub.f32 qm7, qm7, 0f4B000008;
            fma.rn.f32 f0, qm0, $8, f0;
            fma.rn.f32 f1, qm1, $8, f1;
            fma.rn.f32 f2, qm2, $8, f2;
            fma.rn.f32 f3, qm3, $8, f3;
            fma.rn.f32 f4, qm4, $8, f4;
            fma.rn.f32 f5, qm5, $8, f5;
            fma.rn.f32 f6, qm6, $8, f6;
            fma.rn.f32 f7, qm7, $8, f7;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
            cvt.rn.bf16x2.f32 $2, f5, f4;
            cvt.rn.bf16x2.f32 $3, f7, f6;
        }
        """,
        "=r,=r,=r,=r,r,f,f,r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


@cute.jit
def u4x16_asym_fma_mu_to_bf16x2x8(
    lo: Uint32,
    hi: Uint32,
    scale: Float32,
    zp: Uint32,
    mu_lo: Uint32,
    mu_hi: Uint32,
    mu_scale: Float32,
):
    """Widen 16 packed ``u4`` residual codes + 16 ``sealkv_i4`` mean nibbles into 8 ``bf16x2`` words."""
    b0, b1, b2, b3 = u4x8_asym_fma_mu_to_bf16x2x4(lo, scale, zp, mu_lo, mu_scale)
    b4, b5, b6, b7 = u4x8_asym_fma_mu_to_bf16x2x4(hi, scale, zp, mu_hi, mu_scale)
    return b0, b1, b2, b3, b4, b5, b6, b7


@cute.jit
def bms_mean16_prescaled_pairwise_f32(
    y0: Float32,
    y1: Float32,
    y2: Float32,
    y3: Float32,
    y4: Float32,
    y5: Float32,
    y6: Float32,
    y7: Float32,
    y8: Float32,
    y9: Float32,
    y10: Float32,
    y11: Float32,
    y12: Float32,
    y13: Float32,
    y14: Float32,
    y15: Float32,
) -> Float32:
    """Balanced pairwise tree sum of 16 pre-scaled (``sanitize(x_t) * 0.0625f``) values."""
    s0 = add_rn_f32(y0, y1)
    s1 = add_rn_f32(y2, y3)
    s2 = add_rn_f32(y4, y5)
    s3 = add_rn_f32(y6, y7)
    s4 = add_rn_f32(y8, y9)
    s5 = add_rn_f32(y10, y11)
    s6 = add_rn_f32(y12, y13)
    s7 = add_rn_f32(y14, y15)
    t0 = add_rn_f32(s0, s1)
    t1 = add_rn_f32(s2, s3)
    t2 = add_rn_f32(s4, s5)
    t3 = add_rn_f32(s6, s7)
    u0 = add_rn_f32(t0, t1)
    u1 = add_rn_f32(t2, t3)
    return sanitize_f32_for_kv_quant(add_rn_f32(u0, u1))


@cute.jit
def bms_mean16_pairwise_f32(
    x0: Float32,
    x1: Float32,
    x2: Float32,
    x3: Float32,
    x4: Float32,
    x5: Float32,
    x6: Float32,
    x7: Float32,
    x8: Float32,
    x9: Float32,
    x10: Float32,
    x11: Float32,
    x12: Float32,
    x13: Float32,
    x14: Float32,
    x15: Float32,
) -> Float32:
    """Zero-overflow balanced pairwise tree mean over 16 BF16-rounded rows in FP32.

    Sanitizes each input first (``NaN -> +0.0``, clamp ``[-2^126, +2^126]``), pre-scales
    by exact ``0.0625f`` (``2^-4``), then sums in exact balanced pairwise order so even
    all-``±2^126`` inputs never overflow ``FLT_MAX``.
    """
    inv16 = Float32(0.0625)
    return bms_mean16_prescaled_pairwise_f32(
        mul_rn_f32(sanitize_f32_for_kv_quant(x0), inv16),
        mul_rn_f32(sanitize_f32_for_kv_quant(x1), inv16),
        mul_rn_f32(sanitize_f32_for_kv_quant(x2), inv16),
        mul_rn_f32(sanitize_f32_for_kv_quant(x3), inv16),
        mul_rn_f32(sanitize_f32_for_kv_quant(x4), inv16),
        mul_rn_f32(sanitize_f32_for_kv_quant(x5), inv16),
        mul_rn_f32(sanitize_f32_for_kv_quant(x6), inv16),
        mul_rn_f32(sanitize_f32_for_kv_quant(x7), inv16),
        mul_rn_f32(sanitize_f32_for_kv_quant(x8), inv16),
        mul_rn_f32(sanitize_f32_for_kv_quant(x9), inv16),
        mul_rn_f32(sanitize_f32_for_kv_quant(x10), inv16),
        mul_rn_f32(sanitize_f32_for_kv_quant(x11), inv16),
        mul_rn_f32(sanitize_f32_for_kv_quant(x12), inv16),
        mul_rn_f32(sanitize_f32_for_kv_quant(x13), inv16),
        mul_rn_f32(sanitize_f32_for_kv_quant(x14), inv16),
        mul_rn_f32(sanitize_f32_for_kv_quant(x15), inv16),
    )


@cute.jit
def bms_mean16_lane16_f32(x: Float32) -> Float32:
    """16-lane butterfly mirror of :func:`bms_mean16_pairwise_f32` (half-warp lanes ``0..15`` or ``16..31``)."""
    val = mul_rn_f32(sanitize_f32_for_kv_quant(x), Float32(0.0625))
    for shift in cutlass.range_constexpr(4):
        other = Float32(cute.arch.shuffle_sync_bfly(val, offset=1 << shift))
        val = add_rn_f32(val, other)
    return sanitize_f32_for_kv_quant(val)


@cute.jit
def compute_sealkv_i4_scale(max_abs: Float32):
    """Per-head / per-latent ``sealkv_i4`` FP16 round-up scale solver.

    Returns ``(scale_f16_bits: Uint32, scale_f32: Float32)``. All-zero input returns ``(0, +0.0)``.
    """
    scale_f16_bits = Uint32(0)
    scale = Float32(0.0)
    if max_abs > Float32(0.0):
        raw_scale = div_rn_f32(max_abs, Float32(float(KV_SEALKV_I4_QMAX)))
        clamped_scale = fmin_f32(
            fmax_f32(raw_scale, Float32(KV_FP16_MIN_SUBNORMAL)),
            Float32(KV_FP16_MAX),
        )
        scale_f16_bits = cvt_f32_to_f16_bits_rp(clamped_scale)
        scale = cvt_f16_bits_to_f32(scale_f16_bits)
    return scale_f16_bits, scale


@cute.jit
def quantize_value_sealkv_i4(mu: Float32, scale: Float32) -> Int32:
    """Quantize one sanitized FP32 mean value to signed ``[-7, +7]`` (returns ``0`` when ``scale == 0``)."""
    q = Int32(0)
    if scale > Float32(0.0):
        qf = div_rn_f32(mu, scale)
        qf = fmin_f32(
            fmax_f32(qf, Float32(-float(KV_SEALKV_I4_QMAX))),
            Float32(float(KV_SEALKV_I4_QMAX)),
        )
        q = cvt_rni_s32_f32(qf)
    return q


@cute.jit
def sealkv_i4_signed_to_nibble(q_signed: Int32) -> Int32:
    """Encode signed ``q_signed in [-7..+7]`` as zero-is-zero 4-bit two's-complement nibble."""
    return q_signed & Int32(0xF)


@cute.jit
def sealkv_i4_pack_pair(q_even: Int32, q_odd: Int32) -> Uint8:
    """Pack even/odd signed ``sealkv_i4`` codes into one byte (low nibble = even, high = odd)."""
    return Uint8((q_even & Int32(0xF)) | ((q_odd & Int32(0xF)) << Int32(4)))


@cute.jit
def dequantize_sealkv_i4_scalar(q_signed: Int32, scale: Float32) -> Float32:
    """Exact FP32 reconstruction ``mul.rn.f32(float(q_signed), scale)`` (``0 * +0.0 == +0.0``)."""
    return mul_rn_f32(Float32(q_signed), scale)


@cute.jit
def slot_to_bms_header_ptr(
    cache_base: Int64,
    slot: Int64,
    page_size: Int64,
    page_stride_bytes: Int64,
    headers_offset: Int64,
    header_bytes: Int64,
) -> Int64:
    """64-bit address of the 16-token BMS header covering ``slot`` (strict ``Int64`` arithmetic)."""
    page_id = slot // page_size
    in_page = slot - page_id * page_size
    block_idx = in_page >> Int64(4)
    return cache_base + page_id * page_stride_bytes + headers_offset + block_idx * header_bytes


@cute.jit
def zero_bms_page_headers(
    page_base: Int64,
    headers_offset: cutlass.Constexpr,
    total_header_bytes: cutlass.Constexpr,
    tid: Int32,
    num_threads: cutlass.Constexpr,
):
    """Zero all 16 B-aligned BMS headers of one page (RFC C4 header-zero invariant on row 0)."""
    if const_expr(total_header_bytes > 0):
        total_vecs: cutlass.Constexpr = total_header_bytes // 16
        hdr_base = page_base + Int64(headers_offset)
        for it in cutlass.range_constexpr((total_vecs + num_threads - 1) // num_threads):
            vec = Int32(it * num_threads) + tid
            if vec < Int32(total_vecs):
                st_global_v4_u32(
                    hdr_base + vec.to(Int64) * Int64(16),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                    Uint32(0),
                )


@cute.jit
def _slot_to_record_ptr(
    cache_base: Int64,
    slot: Int64,
    page_size: Int64,
    page_stride_bytes: Int64,
    record_bytes: Int64,
) -> Int64:
    """64-bit paged slot address: ``cache_base + page_id * page_stride + in_page * record_bytes``."""
    page_id = slot // page_size
    in_page = slot - page_id * page_size
    return cache_base + page_id * page_stride_bytes + in_page * record_bytes


@cute.jit
def _zero_byte_range(
    record_ptr: Int64, start_offset: cutlass.Constexpr, num_bytes: cutlass.Constexpr, lane: Int32
):
    """Zero alignment gap or trailing padding bytes ``[start_offset, start_offset + num_bytes)``."""
    if const_expr(num_bytes > 0):
        for it in cutlass.range_constexpr((num_bytes + 31) // 32):
            idx = Int32(it * 32) + lane
            if idx < Int32(num_bytes):
                st_global_u8(record_ptr + Int64(start_offset) + idx.to(Int64), Uint8(0))


@cute.jit
def store_mla_int_latent_group64(
    record_ptr: Int64,
    v0: Float32,
    v1: Float32,
    warp_id: Int32,
    lane: Int32,
    zp_smem_addr: Int32,
    *,
    layout: MlaRecordLayout,
):
    """Warp-cooperative packer for one 64-dim MLA latent group (8 warps x 32 lanes = 512 dims).

    Lane ``l`` of warp ``warp_id`` holds contiguous pair ``(warp_id*64 + 2*l, warp_id*64 + 2*l + 1)``.
    For ``i4``, stores per-group zero points into ``zp_smem_addr[warp_id]`` (8 x i32 = 32 B) so
    :func:`finish_mla_int_i4_zps` can pack pairs race-free after a CTA barrier.
    """
    qmax: cutlass.Constexpr = KV_INT8_QMAX if layout.content_fmt == "i8" else KV_INT4_QMAX
    group_payload_bytes: cutlass.Constexpr = 64 if layout.content_fmt == "i8" else 32
    q0, q1, s_bits, zp = quantize_group64_asym(v0, v1, qmax)
    dst_payload = (
        record_ptr
        + Int64(layout.latent_payload_offset)
        + warp_id.to(Int64) * Int64(group_payload_bytes)
    )
    if const_expr(layout.content_fmt == "i8"):
        store_group64_u8_pairs(dst_payload, q0, q1, lane)
    else:
        store_group64_u4_pairs(dst_payload, q0, q1, lane)
    if lane == Int32(0):
        st_global_u16(
            record_ptr + Int64(layout.latent_scales_offset) + warp_id.to(Int64) * Int64(2),
            s_bits,
        )
        if const_expr(layout.content_fmt == "i8"):
            st_global_u8(
                record_ptr + Int64(layout.latent_zps_offset) + warp_id.to(Int64),
                Uint8(zp & Int32(0xFF)),
            )
        else:
            st_shared_i32(zp_smem_addr + warp_id * Int32(4), zp)


@cute.jit
def finish_mla_int_i4_zps(
    record_ptr: Int64,
    tid: Int32,
    zp_smem_addr: Int32,
    *,
    layout: MlaRecordLayout,
):
    """After a CTA barrier following :func:`store_mla_int_latent_group64`, pack ``i4`` ZP pairs."""
    if const_expr(layout.content_fmt in ("i4", "i4m")):
        num_pairs: cutlass.Constexpr = (layout.latent_groups + 1) // 2
        if tid < Int32(num_pairs):
            z0 = ld_shared_i32(zp_smem_addr + (tid * Int32(2)) * Int32(4))
            z1 = Int32(0)
            if tid * Int32(2) + Int32(1) < Int32(layout.latent_groups):
                z1 = ld_shared_i32(zp_smem_addr + (tid * Int32(2) + Int32(1)) * Int32(4))
            zp_byte = Uint8((z0 & Int32(0xF)) | ((z1 & Int32(0xF)) << Int32(4)))
            st_global_u8(record_ptr + Int64(layout.latent_zps_offset) + tid.to(Int64), zp_byte)


@cute.jit
def store_mla_rope_and_pad(
    record_ptr: Int64,
    r0: Float32,
    r1: Float32,
    lane: Int32,
    *,
    layout: MlaRecordLayout,
    strided32: cutlass.Constexpr = False,
):
    """Single-warp (32-lane) MLA RoPE writer + gap/tail zeroing for ``MlaRecordLayout``.

    Inputs ``r0, r1`` should already be BF16-quantized FP32 values (i.e. ``Float32(x.to(BFloat16))``)
    so fused writers match ``pack_mla_record_torch`` bit-for-bit.
    When ``strided32=False``, lane ``l`` holds ``(2*l, 2*l+1)``; when ``True``, ``(l, l+32)``.
    """
    if const_expr(layout.rope_fmt == "bf16"):
        dst_rope = record_ptr + Int64(layout.rope_payload_offset)
        b0 = cvt_f32_to_bf16_bits(r0)
        b1 = cvt_f32_to_bf16_bits(r1)
        if const_expr(strided32):
            st_global_u16(dst_rope + lane.to(Int64) * Int64(2), b0)
            st_global_u16(dst_rope + (lane + Int32(32)).to(Int64) * Int64(2), b1)
        else:
            packed = (b0 & Uint32(0xFFFF)) | ((b1 & Uint32(0xFFFF)) << Uint32(16))
            st_global_u32(dst_rope + lane.to(Int64) * Int64(4), packed)
    elif const_expr(layout.rope_fmt == "i8"):
        dst_rope = record_ptr + Int64(layout.rope_payload_offset)
        rq0, rq1, r_scale, r_offset = quantize_group64_rope_i8(r0, r1)
        if const_expr(strided32):
            store_group64_u8_strided32(dst_rope, rq0, rq1, lane)
        else:
            store_group64_u8_pairs(dst_rope, rq0, rq1, lane)
        if lane == Int32(0):
            st_global_v2_f32(record_ptr + Int64(layout.rope_meta_offset), r_scale, r_offset)
    _zero_byte_range(record_ptr, layout.rope_meta_gap_offset, layout.rope_meta_gap_bytes, lane)
    _zero_byte_range(record_ptr, layout.unaligned_bytes, layout.pad_bytes, lane)


# =============================================================================
# Standalone Graph-Safe Paged Pack & Unpack Kernels (MLA + GQA)
# =============================================================================


class _MlaIntPackKernel:
    """Quantize-on-write paged MLA record packer (``i8``/``i4`` latent, ``None``/``bf16``/``i8`` RoPE)."""

    def __init__(
        self,
        layout: MlaRecordLayout,
        *,
        tokens_per_cta: int = 1,
        strided32_lanes: bool = False,
    ):
        if layout.content_fmt not in ("i8", "i4"):
            raise ValueError(f"_MlaIntPackKernel expects i8/i4 content, got {layout.content_fmt!r}")
        if layout.rope_fmt not in (None, "bf16", "i8"):
            raise ValueError(f"unsupported MLA rope_fmt {layout.rope_fmt!r}")
        self.layout = layout
        self.tokens_per_cta = int(tokens_per_cta)
        self.strided32_lanes = bool(strided32_lanes)
        self.warps_per_token = 4
        self.threads = 32 * self.warps_per_token
        self.qmax = KV_INT8_QMAX if layout.content_fmt == "i8" else KV_INT4_QMAX
        self.group_pairs = (layout.latent_groups + 1) // 2

    @cute.jit
    def __call__(
        self,
        latent_bytes: cute.Tensor,
        rope_bytes: cute.Tensor,
        cache_bytes: cute.Tensor,
        slots: cute.Tensor,
        latent_row_stride_bytes: Int64,
        rope_row_stride_bytes: Int64,
        page_size: Int64,
        page_stride_bytes: Int64,
        slot_capacity: Int64,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        grid_x = (num_tokens + Int32(self.tokens_per_cta - 1)) // Int32(self.tokens_per_cta)
        self.kernel(
            latent_bytes,
            rope_bytes,
            cache_bytes,
            slots,
            latent_row_stride_bytes,
            rope_row_stride_bytes,
            page_size,
            page_stride_bytes,
            slot_capacity,
            num_tokens,
        ).launch(grid=(grid_x, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def _pack_group(
        self,
        src_group_ptr: Int64,
        dst_payload_ptr: Int64,
        lane: Int32,
    ):
        if const_expr(self.strided32_lanes):
            v0 = bf16_bits_to_f32(ld_global_nc_u16(src_group_ptr + lane.to(Int64) * Int64(2)))
            v1 = bf16_bits_to_f32(
                ld_global_nc_u16(src_group_ptr + (lane + Int32(32)).to(Int64) * Int64(2))
            )
            q0, q1, scale_bits, zp = quantize_group64_asym(v0, v1, self.qmax)
            if const_expr(self.layout.content_fmt == "i8"):
                store_group64_u8_strided32(dst_payload_ptr, q0, q1, lane)
            else:
                store_group64_u4_strided32(dst_payload_ptr, q0, q1, lane)
        else:
            v0 = bf16_bits_to_f32(ld_global_nc_u16(src_group_ptr + lane.to(Int64) * Int64(4)))
            v1 = bf16_bits_to_f32(
                ld_global_nc_u16(src_group_ptr + lane.to(Int64) * Int64(4) + Int64(2))
            )
            q0, q1, scale_bits, zp = quantize_group64_asym(v0, v1, self.qmax)
            if const_expr(self.layout.content_fmt == "i8"):
                store_group64_u8_pairs(dst_payload_ptr, q0, q1, lane)
            else:
                store_group64_u4_pairs(dst_payload_ptr, q0, q1, lane)
        return scale_bits, zp

    @cute.kernel
    def kernel(
        self,
        latent_bytes: cute.Tensor,
        rope_bytes: cute.Tensor,
        cache_bytes: cute.Tensor,
        slots: cute.Tensor,
        latent_row_stride_bytes: Int64,
        rope_row_stride_bytes: Int64,
        page_size: Int64,
        page_stride_bytes: Int64,
        slot_capacity: Int64,
        num_tokens: Int32,
    ):
        tidx = Int32(cute.arch.thread_idx()[0])
        warp_id = tidx // Int32(32)
        lane = tidx % Int32(32)
        bidx = Int32(cute.arch.block_idx()[0])

        latent_base = get_ptr_as_int64(latent_bytes, Int64(0))
        rope_base = get_ptr_as_int64(rope_bytes, Int64(0))
        cache_base = get_ptr_as_int64(cache_bytes, Int64(0))
        group_payload_bytes = 64 if self.layout.content_fmt == "i8" else 32

        for local_t in cutlass.range_constexpr(self.tokens_per_cta):
            tok = bidx * Int32(self.tokens_per_cta) + Int32(local_t)
            if tok < num_tokens:
                slot = Int64(slots[tok])
                if slot >= Int64(0) and slot < slot_capacity:
                    tok64 = tok.to(Int64)
                    src_lat = latent_base + tok64 * latent_row_stride_bytes
                    rec_ptr = _slot_to_record_ptr(
                        cache_base,
                        slot,
                        page_size,
                        page_stride_bytes,
                        Int64(self.layout.record_bytes),
                    )
                    # Process consecutive pairs of 64-dim groups per warp so i4 ZPs pack race-free.
                    for p_it in cutlass.range_constexpr(
                        (self.group_pairs + self.warps_per_token - 1) // self.warps_per_token
                    ):
                        pair_idx = Int32(p_it * self.warps_per_token) + warp_id
                        if pair_idx < Int32(self.group_pairs):
                            g_even = pair_idx * Int32(2)
                            g_odd = g_even + Int32(1)
                            s0, z0 = self._pack_group(
                                src_lat + g_even.to(Int64) * Int64(128),
                                rec_ptr
                                + Int64(self.layout.latent_payload_offset)
                                + g_even.to(Int64) * Int64(group_payload_bytes),
                                lane,
                            )
                            if lane == Int32(0):
                                st_global_u16(
                                    rec_ptr
                                    + Int64(self.layout.latent_scales_offset)
                                    + g_even.to(Int64) * Int64(2),
                                    s0,
                                )
                                if const_expr(self.layout.content_fmt == "i8"):
                                    st_global_u8(
                                        rec_ptr
                                        + Int64(self.layout.latent_zps_offset)
                                        + g_even.to(Int64),
                                        Uint8(z0 & Int32(0xFF)),
                                    )
                            z1 = Int32(0)
                            if g_odd < Int32(self.layout.latent_groups):
                                s1, z1 = self._pack_group(
                                    src_lat + g_odd.to(Int64) * Int64(128),
                                    rec_ptr
                                    + Int64(self.layout.latent_payload_offset)
                                    + g_odd.to(Int64) * Int64(group_payload_bytes),
                                    lane,
                                )
                                if lane == Int32(0):
                                    st_global_u16(
                                        rec_ptr
                                        + Int64(self.layout.latent_scales_offset)
                                        + g_odd.to(Int64) * Int64(2),
                                        s1,
                                    )
                                    if const_expr(self.layout.content_fmt == "i8"):
                                        st_global_u8(
                                            rec_ptr
                                            + Int64(self.layout.latent_zps_offset)
                                            + g_odd.to(Int64),
                                            Uint8(z1 & Int32(0xFF)),
                                        )
                            if const_expr(self.layout.content_fmt == "i4"):
                                if lane == Int32(0):
                                    zp_byte = Uint8((z0 & Int32(0xF)) | ((z1 & Int32(0xF)) << Int32(4)))
                                    st_global_u8(
                                        rec_ptr
                                        + Int64(self.layout.latent_zps_offset)
                                        + pair_idx.to(Int64),
                                        zp_byte,
                                    )

                    # Warp 0 handles RoPE payload + metadata and record tail zero-padding.
                    if warp_id == Int32(0):
                        if const_expr(self.layout.rope_fmt == "bf16"):
                            src_rope = rope_base + tok64 * rope_row_stride_bytes
                            dst_rope = rec_ptr + Int64(self.layout.rope_payload_offset)
                            # 32 lanes x 4 bytes (2 BF16) = 128 B.
                            w = ld_global_nc_u32(src_rope + lane.to(Int64) * Int64(4))
                            st_global_u32(dst_rope + lane.to(Int64) * Int64(4), w)
                        elif const_expr(self.layout.rope_fmt == "i8"):
                            src_rope = rope_base + tok64 * rope_row_stride_bytes
                            dst_rope = rec_ptr + Int64(self.layout.rope_payload_offset)
                            if const_expr(self.strided32_lanes):
                                r0 = bf16_bits_to_f32(
                                    ld_global_nc_u16(src_rope + lane.to(Int64) * Int64(2))
                                )
                                r1 = bf16_bits_to_f32(
                                    ld_global_nc_u16(
                                        src_rope + (lane + Int32(32)).to(Int64) * Int64(2)
                                    )
                                )
                                rq0, rq1, r_scale, r_offset = quantize_group64_rope_i8(r0, r1)
                                store_group64_u8_strided32(dst_rope, rq0, rq1, lane)
                            else:
                                r0 = bf16_bits_to_f32(
                                    ld_global_nc_u16(src_rope + lane.to(Int64) * Int64(4))
                                )
                                r1 = bf16_bits_to_f32(
                                    ld_global_nc_u16(
                                        src_rope + lane.to(Int64) * Int64(4) + Int64(2)
                                    )
                                )
                                rq0, rq1, r_scale, r_offset = quantize_group64_rope_i8(r0, r1)
                                store_group64_u8_pairs(dst_rope, rq0, rq1, lane)
                            if lane == Int32(0):
                                st_global_v2_f32(
                                    rec_ptr + Int64(self.layout.rope_meta_offset),
                                    r_scale,
                                    r_offset,
                                )
                        _zero_byte_range(
                            rec_ptr,
                            self.layout.rope_meta_gap_offset,
                            self.layout.rope_meta_gap_bytes,
                            lane,
                        )
                        _zero_byte_range(
                            rec_ptr, self.layout.unaligned_bytes, self.layout.pad_bytes, lane
                        )


class _MlaIntUnpackKernel:
    """``prmt``-widen paged MLA record unpacker (``i8``/``i4`` latent, ``None``/``bf16``/``i8`` RoPE)."""

    def __init__(self, layout: MlaRecordLayout):
        if layout.content_fmt not in ("i8", "i4"):
            raise ValueError(f"_MlaIntUnpackKernel expects i8/i4 content, got {layout.content_fmt!r}")
        if layout.rope_fmt not in (None, "bf16", "i8"):
            raise ValueError(f"unsupported MLA rope_fmt {layout.rope_fmt!r}")
        self.layout = layout
        # 64 threads: for i8 (8 vals/thread -> 512 vals), for i4 (16 vals/thread -> 32 threads active).
        self.threads = 64

    @cute.jit
    def __call__(
        self,
        cache_bytes: cute.Tensor,
        slots: cute.Tensor,
        latent_out_bytes: cute.Tensor,
        rope_out_bytes: cute.Tensor,
        latent_row_stride_bytes: Int64,
        rope_row_stride_bytes: Int64,
        page_size: Int64,
        page_stride_bytes: Int64,
        slot_capacity: Int64,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            cache_bytes,
            slots,
            latent_out_bytes,
            rope_out_bytes,
            latent_row_stride_bytes,
            rope_row_stride_bytes,
            page_size,
            page_stride_bytes,
            slot_capacity,
            num_tokens,
        ).launch(grid=(num_tokens, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        cache_bytes: cute.Tensor,
        slots: cute.Tensor,
        latent_out_bytes: cute.Tensor,
        rope_out_bytes: cute.Tensor,
        latent_row_stride_bytes: Int64,
        rope_row_stride_bytes: Int64,
        page_size: Int64,
        page_stride_bytes: Int64,
        slot_capacity: Int64,
        num_tokens: Int32,
    ):
        tok = Int32(cute.arch.block_idx()[0])
        tidx = Int32(cute.arch.thread_idx()[0])
        if tok < num_tokens:
            slot = Int64(slots[tok])
            if slot >= Int64(0) and slot < slot_capacity:
                tok64 = tok.to(Int64)
                cache_base = get_ptr_as_int64(cache_bytes, Int64(0))
                lat_out = get_ptr_as_int64(latent_out_bytes, Int64(0)) + tok64 * latent_row_stride_bytes
                rec_ptr = _slot_to_record_ptr(
                    cache_base,
                    slot,
                    page_size,
                    page_stride_bytes,
                    Int64(self.layout.record_bytes),
                )

                if const_expr(self.layout.content_fmt == "i8"):
                    # Each thread unpacks 8 u8 codes -> 4 bf16x2 (16 B store).
                    total_chunks = self.layout.latent_dim // 8
                    for it in cutlass.range_constexpr((total_chunks + self.threads - 1) // self.threads):
                        chunk = Int32(it * self.threads) + tidx
                        if chunk < Int32(total_chunks):
                            g = chunk // Int32(8)
                            lo, hi = ld_global_nc_v2_u32(
                                rec_ptr
                                + Int64(self.layout.latent_payload_offset)
                                + chunk.to(Int64) * Int64(8)
                            )
                            s_bits = ld_global_nc_u16(
                                rec_ptr
                                + Int64(self.layout.latent_scales_offset)
                                + g.to(Int64) * Int64(2)
                            )
                            zp = ld_global_nc_u8(
                                rec_ptr + Int64(self.layout.latent_zps_offset) + g.to(Int64)
                            )
                            scale = cvt_f16_bits_to_f32(s_bits)
                            b0, b1, b2, b3 = u8x8_asym_to_bf16x2x4(lo, hi, scale, zp)
                            st_global_v4_u32(lat_out + chunk.to(Int64) * Int64(16), b0, b1, b2, b3)
                else:
                    # i4: each thread unpacks 16 u4 codes (8 B load) -> 8 bf16x2 (32 B store).
                    total_chunks = self.layout.latent_dim // 16
                    for it in cutlass.range_constexpr((total_chunks + self.threads - 1) // self.threads):
                        chunk = Int32(it * self.threads) + tidx
                        if chunk < Int32(total_chunks):
                            g = chunk // Int32(4)
                            lo, hi = ld_global_nc_v2_u32(
                                rec_ptr
                                + Int64(self.layout.latent_payload_offset)
                                + chunk.to(Int64) * Int64(8)
                            )
                            s_bits = ld_global_nc_u16(
                                rec_ptr
                                + Int64(self.layout.latent_scales_offset)
                                + g.to(Int64) * Int64(2)
                            )
                            zp_byte = ld_global_nc_u8(
                                rec_ptr
                                + Int64(self.layout.latent_zps_offset)
                                + (g >> Int32(1)).to(Int64)
                            )
                            zp = (zp_byte >> Uint32((g & Int32(1)) * Int32(4))) & Uint32(0xF)
                            scale = cvt_f16_bits_to_f32(s_bits)
                            b0, b1, b2, b3, b4, b5, b6, b7 = u4x16_asym_to_bf16x2x8(
                                lo, hi, scale, zp
                            )
                            dst = lat_out + chunk.to(Int64) * Int64(32)
                            st_global_v4_u32(dst, b0, b1, b2, b3)
                            st_global_v4_u32(dst + Int64(16), b4, b5, b6, b7)

                if const_expr(self.layout.rope_fmt == "bf16"):
                    if tidx < Int32(8):
                        rope_out = (
                            get_ptr_as_int64(rope_out_bytes, Int64(0))
                            + tok64 * rope_row_stride_bytes
                        )
                        w0, w1, w2, w3 = ld_global_v4_u32(
                            rec_ptr
                            + Int64(self.layout.rope_payload_offset)
                            + tidx.to(Int64) * Int64(16)
                        )
                        st_global_v4_u32(rope_out + tidx.to(Int64) * Int64(16), w0, w1, w2, w3)
                elif const_expr(self.layout.rope_fmt == "i8"):
                    if tidx < Int32(8):
                        rope_out = (
                            get_ptr_as_int64(rope_out_bytes, Int64(0))
                            + tok64 * rope_row_stride_bytes
                        )
                        r_scale, r_offset = ld_global_nc_v2_f32(
                            rec_ptr + Int64(self.layout.rope_meta_offset)
                        )
                        lo, hi = ld_global_nc_v2_u32(
                            rec_ptr
                            + Int64(self.layout.rope_payload_offset)
                            + tidx.to(Int64) * Int64(8)
                        )
                        b0, b1, b2, b3 = u8x8_rope_to_bf16x2x4(lo, hi, r_scale, r_offset)
                        st_global_v4_u32(rope_out + tidx.to(Int64) * Int64(16), b0, b1, b2, b3)


class _GqaIntPackKernel:
    """Quantize-on-write paged GQA/SWA K+V record packer (supports ``bf16``/``i8``/``i4``/``i4m``,
    equal or unequal K/V head dims, and mixed ``k_fmt:v_fmt`` such as ``i8:i4`` / ``i8:i4m``).

    For BMS layouts (``k_fmt == "i4m"`` or ``v_fmt == "i4m"``), writing in-page row 0
    zeroes all ``sealkv_i4`` block headers of that page (RFC #402 C4 header-zero invariant).
    """

    def __init__(
        self,
        layout: GqaRecordLayout,
        *,
        tokens_per_cta: int = 1,
        strided32_lanes: bool = False,
    ):
        for name, fmt in (("k_fmt", layout.k_fmt), ("v_fmt", layout.v_fmt)):
            if fmt not in ("bf16", "i8", "i4", "i4m"):
                raise ValueError(
                    f"_GqaIntPackKernel expects bf16/i8/i4/i4m for {name}, got {fmt!r}"
                )
        self.layout = layout
        self.hdr_layout = sealkv_i4_gqa_header_layout(layout)
        self.tokens_per_cta = int(tokens_per_cta)
        self.strided32_lanes = bool(strided32_lanes)
        self.warps_per_token = 4
        self.threads = 32 * self.warps_per_token
        self.k_qmax = KV_INT8_QMAX if layout.k_fmt == "i8" else KV_INT4_QMAX
        self.v_qmax = KV_INT8_QMAX if layout.v_fmt == "i8" else KV_INT4_QMAX

    @cute.jit
    def __call__(
        self,
        k_bytes: cute.Tensor,
        v_bytes: cute.Tensor,
        cache_bytes: cute.Tensor,
        slots: cute.Tensor,
        k_row_stride_bytes: Int64,
        v_row_stride_bytes: Int64,
        page_size: Int64,
        page_stride_bytes: Int64,
        slot_capacity: Int64,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        grid_x = (num_tokens + Int32(self.tokens_per_cta - 1)) // Int32(self.tokens_per_cta)
        self.kernel(
            k_bytes,
            v_bytes,
            cache_bytes,
            slots,
            k_row_stride_bytes,
            v_row_stride_bytes,
            page_size,
            page_stride_bytes,
            slot_capacity,
            num_tokens,
        ).launch(grid=(grid_x, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def _pack_plane_head(
        self,
        src_head_ptr: Int64,
        dst_payload_head_ptr: Int64,
        dst_scales_head_ptr: Int64,
        dst_zps_head_ptr: Int64,
        fmt: cutlass.Constexpr,
        head_dim: cutlass.Constexpr,
        lane: Int32,
    ):
        if const_expr(fmt == "bf16"):
            # Copy head_dim * 2 bytes in 4-byte steps across 32 lanes (128 B/iter).
            total_u32 = head_dim // 2
            for it in cutlass.range_constexpr((total_u32 + 31) // 32):
                idx = Int32(it * 32) + lane
                if idx < Int32(total_u32):
                    w = ld_global_nc_u32(src_head_ptr + idx.to(Int64) * Int64(4))
                    st_global_u32(dst_payload_head_ptr + idx.to(Int64) * Int64(4), w)
        else:
            qmax = KV_INT8_QMAX if fmt == "i8" else KV_INT4_QMAX
            group_payload_bytes = 64 if fmt == "i8" else 32
            num_groups = head_dim // KV_INT_GROUP_SIZE
            num_pairs = (num_groups + 1) // 2
            for pair_idx in cutlass.range_constexpr(num_pairs):
                g_even = pair_idx * 2
                g_odd = g_even + 1
                src0 = src_head_ptr + Int64(g_even * 128)
                dst0 = dst_payload_head_ptr + Int64(g_even * group_payload_bytes)
                if const_expr(self.strided32_lanes):
                    x0 = bf16_bits_to_f32(ld_global_nc_u16(src0 + lane.to(Int64) * Int64(2)))
                    x1 = bf16_bits_to_f32(
                        ld_global_nc_u16(src0 + (lane + Int32(32)).to(Int64) * Int64(2))
                    )
                    q0, q1, s0, z0 = quantize_group64_asym(x0, x1, qmax)
                    if const_expr(fmt == "i8"):
                        store_group64_u8_strided32(dst0, q0, q1, lane)
                    else:
                        store_group64_u4_strided32(dst0, q0, q1, lane)
                else:
                    x0 = bf16_bits_to_f32(ld_global_nc_u16(src0 + lane.to(Int64) * Int64(4)))
                    x1 = bf16_bits_to_f32(
                        ld_global_nc_u16(src0 + lane.to(Int64) * Int64(4) + Int64(2))
                    )
                    q0, q1, s0, z0 = quantize_group64_asym(x0, x1, qmax)
                    if const_expr(fmt == "i8"):
                        store_group64_u8_pairs(dst0, q0, q1, lane)
                    else:
                        store_group64_u4_pairs(dst0, q0, q1, lane)
                if lane == Int32(0):
                    st_global_u16(dst_scales_head_ptr + Int64(g_even * 2), s0)
                    if const_expr(fmt == "i8"):
                        st_global_u8(dst_zps_head_ptr + Int64(g_even), Uint8(z0 & Int32(0xFF)))

                z1 = Int32(0)
                if const_expr(g_odd < num_groups):
                    src1 = src_head_ptr + Int64(g_odd * 128)
                    dst1 = dst_payload_head_ptr + Int64(g_odd * group_payload_bytes)
                    if const_expr(self.strided32_lanes):
                        y0 = bf16_bits_to_f32(ld_global_nc_u16(src1 + lane.to(Int64) * Int64(2)))
                        y1 = bf16_bits_to_f32(
                            ld_global_nc_u16(src1 + (lane + Int32(32)).to(Int64) * Int64(2))
                        )
                        p0, p1, s1, z1 = quantize_group64_asym(y0, y1, qmax)
                        if const_expr(fmt == "i8"):
                            store_group64_u8_strided32(dst1, p0, p1, lane)
                        else:
                            store_group64_u4_strided32(dst1, p0, p1, lane)
                    else:
                        y0 = bf16_bits_to_f32(ld_global_nc_u16(src1 + lane.to(Int64) * Int64(4)))
                        y1 = bf16_bits_to_f32(
                            ld_global_nc_u16(src1 + lane.to(Int64) * Int64(4) + Int64(2))
                        )
                        p0, p1, s1, z1 = quantize_group64_asym(y0, y1, qmax)
                        if const_expr(fmt == "i8"):
                            store_group64_u8_pairs(dst1, p0, p1, lane)
                        else:
                            store_group64_u4_pairs(dst1, p0, p1, lane)
                    if lane == Int32(0):
                        st_global_u16(dst_scales_head_ptr + Int64(g_odd * 2), s1)
                        if const_expr(fmt == "i8"):
                            st_global_u8(dst_zps_head_ptr + Int64(g_odd), Uint8(z1 & Int32(0xFF)))

                if const_expr(fmt in ("i4", "i4m")):
                    if lane == Int32(0):
                        zp_byte = Uint8((z0 & Int32(0xF)) | ((z1 & Int32(0xF)) << Int32(4)))
                        st_global_u8(dst_zps_head_ptr + Int64(pair_idx), zp_byte)

    @cute.kernel
    def kernel(
        self,
        k_bytes: cute.Tensor,
        v_bytes: cute.Tensor,
        cache_bytes: cute.Tensor,
        slots: cute.Tensor,
        k_row_stride_bytes: Int64,
        v_row_stride_bytes: Int64,
        page_size: Int64,
        page_stride_bytes: Int64,
        slot_capacity: Int64,
        num_tokens: Int32,
    ):
        tidx = Int32(cute.arch.thread_idx()[0])
        warp_id = tidx // Int32(32)
        lane = tidx % Int32(32)
        bidx = Int32(cute.arch.block_idx()[0])

        k_base = get_ptr_as_int64(k_bytes, Int64(0))
        v_base = get_ptr_as_int64(v_bytes, Int64(0))
        cache_base = get_ptr_as_int64(cache_bytes, Int64(0))

        has_v = self.layout.v_dim > 0
        units = self.layout.kv_heads * (2 if has_v else 1)

        for local_t in cutlass.range_constexpr(self.tokens_per_cta):
            tok = bidx * Int32(self.tokens_per_cta) + Int32(local_t)
            if tok < num_tokens:
                slot = Int64(slots[tok])
                if slot >= Int64(0) and slot < slot_capacity:
                    tok64 = tok.to(Int64)
                    rec_ptr = _slot_to_record_ptr(
                        cache_base,
                        slot,
                        page_size,
                        page_stride_bytes,
                        Int64(self.layout.record_bytes),
                    )
                    for it in cutlass.range_constexpr(
                        (units + self.warps_per_token - 1) // self.warps_per_token
                    ):
                        unit = Int32(it * self.warps_per_token) + warp_id
                        if unit < Int32(self.layout.kv_heads):
                            h = unit.to(Int64)
                            self._pack_plane_head(
                                k_base + tok64 * k_row_stride_bytes + h * Int64(self.layout.k_dim * 2),
                                rec_ptr
                                + Int64(self.layout.k_payload_offset)
                                + h * Int64(self.layout.k_head_payload_bytes),
                                rec_ptr
                                + Int64(self.layout.k_scales_offset)
                                + h * Int64(self.layout.k_groups_per_head * 2),
                                rec_ptr
                                + Int64(self.layout.k_zps_offset)
                                + h * Int64(self.layout.k_zp_bytes_per_head),
                                self.layout.k_fmt,
                                self.layout.k_dim,
                                lane,
                            )
                        elif const_expr(has_v):
                            if unit < Int32(units):
                                h = (unit - Int32(self.layout.kv_heads)).to(Int64)
                                self._pack_plane_head(
                                    v_base
                                    + tok64 * v_row_stride_bytes
                                    + h * Int64(self.layout.v_dim * 2),
                                    rec_ptr
                                    + Int64(self.layout.v_payload_offset)
                                    + h * Int64(self.layout.v_head_payload_bytes),
                                    rec_ptr
                                    + Int64(self.layout.v_scales_offset)
                                    + h * Int64(self.layout.v_groups_per_head * 2),
                                    rec_ptr
                                    + Int64(self.layout.v_zps_offset)
                                    + h * Int64(self.layout.v_zp_bytes_per_head),
                                    self.layout.v_fmt,
                                    self.layout.v_dim,
                                    lane,
                                )
                    if warp_id == Int32(0):
                        _zero_byte_range(
                            rec_ptr, self.layout.unaligned_bytes, self.layout.pad_bytes, lane
                        )
                    if const_expr(self.hdr_layout.header_bytes > 0):
                        page_id = slot // page_size
                        in_page = slot - page_id * page_size
                        if in_page == Int64(0):
                            hdr_base = (
                                cache_base
                                + page_id * page_stride_bytes
                                + page_size * Int64(self.layout.record_bytes)
                            )
                            total_vecs = (page_size >> Int64(4)) * Int64(
                                self.hdr_layout.header_bytes // 16
                            )
                            vec = tidx.to(Int64)
                            step = Int64(self.threads)
                            while vec < total_vecs:
                                st_global_v4_u32(
                                    hdr_base + vec * Int64(16),
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                    Uint32(0),
                                )
                                vec = vec + step


class _GqaBmsOpenPackKernel(_GqaIntPackKernel):
    """Fused BMS open-page GQA writer: writes open-page K1 token records, zeroes page headers
    on in-page row 0, and stages BF16 BMS channels into ``staging[req_slot, in_page % 64, C]``."""

    def __init__(
        self,
        layout: GqaRecordLayout,
        *,
        tokens_per_cta: int = 1,
        strided32_lanes: bool = False,
    ):
        super().__init__(
            layout, tokens_per_cta=tokens_per_cta, strided32_lanes=strided32_lanes
        )
        if self.hdr_layout.header_bytes == 0:
            raise ValueError(
                f"_GqaBmsOpenPackKernel requires at least one i4m plane, got {layout.k_fmt}:{layout.v_fmt}"
            )
        self.k_is_bms = is_bms_fmt(layout.k_fmt)
        self.v_is_bms = layout.v_dim > 0 and is_bms_fmt(layout.v_fmt)
        self.k_stage_bytes = layout.kv_heads * layout.k_dim * 2 if self.k_is_bms else 0
        self.v_stage_bytes = layout.kv_heads * layout.v_dim * 2 if self.v_is_bms else 0
        self.stage_row_bytes = self.k_stage_bytes + self.v_stage_bytes

    @cute.jit
    def __call__(
        self,
        k_bytes: cute.Tensor,
        v_bytes: cute.Tensor,
        cache_bytes: cute.Tensor,
        staging_bytes: cute.Tensor,
        slots: cute.Tensor,
        staging_slots: cute.Tensor,
        k_row_stride_bytes: Int64,
        v_row_stride_bytes: Int64,
        staging_slot_stride_bytes: Int64,
        staging_row_stride_bytes: Int64,
        page_size: Int64,
        page_stride_bytes: Int64,
        slot_capacity: Int64,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        grid_x = (num_tokens + Int32(self.tokens_per_cta - 1)) // Int32(self.tokens_per_cta)
        self.open_kernel(
            k_bytes,
            v_bytes,
            cache_bytes,
            staging_bytes,
            slots,
            staging_slots,
            k_row_stride_bytes,
            v_row_stride_bytes,
            staging_slot_stride_bytes,
            staging_row_stride_bytes,
            page_size,
            page_stride_bytes,
            slot_capacity,
            num_tokens,
        ).launch(grid=(grid_x, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def open_kernel(
        self,
        k_bytes: cute.Tensor,
        v_bytes: cute.Tensor,
        cache_bytes: cute.Tensor,
        staging_bytes: cute.Tensor,
        slots: cute.Tensor,
        staging_slots: cute.Tensor,
        k_row_stride_bytes: Int64,
        v_row_stride_bytes: Int64,
        staging_slot_stride_bytes: Int64,
        staging_row_stride_bytes: Int64,
        page_size: Int64,
        page_stride_bytes: Int64,
        slot_capacity: Int64,
        num_tokens: Int32,
    ):
        tidx = Int32(cute.arch.thread_idx()[0])
        warp_id = tidx // Int32(32)
        lane = tidx % Int32(32)
        bidx = Int32(cute.arch.block_idx()[0])

        k_base = get_ptr_as_int64(k_bytes, Int64(0))
        v_base = get_ptr_as_int64(v_bytes, Int64(0))
        cache_base = get_ptr_as_int64(cache_bytes, Int64(0))
        staging_base = get_ptr_as_int64(staging_bytes, Int64(0))

        has_v = self.layout.v_dim > 0
        units = self.layout.kv_heads * (2 if has_v else 1)

        for local_t in cutlass.range_constexpr(self.tokens_per_cta):
            tok = bidx * Int32(self.tokens_per_cta) + Int32(local_t)
            if tok < num_tokens:
                slot = Int64(slots[tok])
                if slot >= Int64(0) and slot < slot_capacity:
                    tok64 = tok.to(Int64)
                    page_id = slot // page_size
                    in_page = slot - page_id * page_size
                    rec_ptr = (
                        cache_base
                        + page_id * page_stride_bytes
                        + in_page * Int64(self.layout.record_bytes)
                    )
                    for it in cutlass.range_constexpr(
                        (units + self.warps_per_token - 1) // self.warps_per_token
                    ):
                        unit = Int32(it * self.warps_per_token) + warp_id
                        if unit < Int32(self.layout.kv_heads):
                            h = unit.to(Int64)
                            self._pack_plane_head(
                                k_base + tok64 * k_row_stride_bytes + h * Int64(self.layout.k_dim * 2),
                                rec_ptr
                                + Int64(self.layout.k_payload_offset)
                                + h * Int64(self.layout.k_head_payload_bytes),
                                rec_ptr
                                + Int64(self.layout.k_scales_offset)
                                + h * Int64(self.layout.k_groups_per_head * 2),
                                rec_ptr
                                + Int64(self.layout.k_zps_offset)
                                + h * Int64(self.layout.k_zp_bytes_per_head),
                                self.layout.k_fmt,
                                self.layout.k_dim,
                                lane,
                            )
                        elif const_expr(has_v):
                            if unit < Int32(units):
                                h = (unit - Int32(self.layout.kv_heads)).to(Int64)
                                self._pack_plane_head(
                                    v_base
                                    + tok64 * v_row_stride_bytes
                                    + h * Int64(self.layout.v_dim * 2),
                                    rec_ptr
                                    + Int64(self.layout.v_payload_offset)
                                    + h * Int64(self.layout.v_head_payload_bytes),
                                    rec_ptr
                                    + Int64(self.layout.v_scales_offset)
                                    + h * Int64(self.layout.v_groups_per_head * 2),
                                    rec_ptr
                                    + Int64(self.layout.v_zps_offset)
                                    + h * Int64(self.layout.v_zp_bytes_per_head),
                                    self.layout.v_fmt,
                                    self.layout.v_dim,
                                    lane,
                                )
                    if warp_id == Int32(0):
                        _zero_byte_range(
                            rec_ptr, self.layout.unaligned_bytes, self.layout.pad_bytes, lane
                        )
                    if in_page == Int64(0):
                        hdr_base = (
                            cache_base
                            + page_id * page_stride_bytes
                            + page_size * Int64(self.layout.record_bytes)
                        )
                        total_vecs = (page_size >> Int64(4)) * Int64(
                            self.hdr_layout.header_bytes // 16
                        )
                        vec = tidx.to(Int64)
                        step = Int64(self.threads)
                        while vec < total_vecs:
                            st_global_v4_u32(
                                hdr_base + vec * Int64(16),
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                                Uint32(0),
                            )
                            vec = vec + step
                    req_slot = Int64(staging_slots[tok])
                    if req_slot >= Int64(0):
                        in_seal_row = in_page & Int64(KV_BMS_SEAL_ROWS - 1)
                        dst_stage = (
                            staging_base
                            + req_slot * staging_slot_stride_bytes
                            + in_seal_row * staging_row_stride_bytes
                        )
                        if const_expr(self.k_is_bms):
                            k_vecs: cutlass.Constexpr = self.k_stage_bytes // 16
                            src_k = k_base + tok64 * k_row_stride_bytes
                            for it in cutlass.range_constexpr(
                                (k_vecs + self.threads - 1) // self.threads
                            ):
                                vi = Int32(it * self.threads) + tidx
                                if vi < Int32(k_vecs):
                                    w0, w1, w2, w3 = ld_global_v4_u32(
                                        src_k + vi.to(Int64) * Int64(16)
                                    )
                                    st_global_v4_u32(
                                        dst_stage + vi.to(Int64) * Int64(16), w0, w1, w2, w3
                                    )
                        if const_expr(self.v_is_bms):
                            v_vecs: cutlass.Constexpr = self.v_stage_bytes // 16
                            src_v = v_base + tok64 * v_row_stride_bytes
                            dst_v = dst_stage + Int64(self.k_stage_bytes)
                            for it in cutlass.range_constexpr(
                                (v_vecs + self.threads - 1) // self.threads
                            ):
                                vi = Int32(it * self.threads) + tidx
                                if vi < Int32(v_vecs):
                                    w0, w1, w2, w3 = ld_global_v4_u32(
                                        src_v + vi.to(Int64) * Int64(16)
                                    )
                                    st_global_v4_u32(
                                        dst_v + vi.to(Int64) * Int64(16), w0, w1, w2, w3
                                    )


@cute.jit
def seal_gqa_bms_block16_plane_device(
    src_head_base: Int64,
    src_row_stride_bytes: Int64,
    page_base: Int64,
    hdr_plane_ptr: Int64,
    block_row_base: Int32,
    head: Int32,
    tidx: Int32,
    s_x: cute.Tensor,
    s_mu: cute.Tensor,
    s_q: cute.Tensor,
    s_warp_max: cute.Tensor,
    *,
    head_dim: cutlass.Constexpr,
    record_bytes: cutlass.Constexpr,
    payload_offset: cutlass.Constexpr,
    scales_offset: cutlass.Constexpr,
    zps_offset: cutlass.Constexpr,
    zp_bytes_per_head: cutlass.Constexpr,
    plane_layout: cutlass.Constexpr,
    record_unaligned_bytes: cutlass.Constexpr,
    record_pad_bytes: cutlass.Constexpr,
    zero_rec_pad: cutlass.Constexpr,
):
    """Shared pure device function sealing one 16-token BMS block of one GQA plane head.

    Called identically by both the decode/staging seal kernel and the prefill direct-rows
    seal kernel, guaranteeing byte-exact route identity (RFC #402 G2).
    Requires a 128-thread (4-warp) CTA.
    """
    warp_id = tidx // Int32(32)
    lane = tidx % Int32(32)
    head_payload_bytes: cutlass.Constexpr = head_dim // 2
    num_groups: cutlass.Constexpr = head_dim // KV_INT_GROUP_SIZE
    num_pairs: cutlass.Constexpr = (num_groups + 1) // 2

    # 1. Load & sanitize 16 x head_dim BF16 values into s_x.
    total_elems: cutlass.Constexpr = KV_BMS_BLOCK_ROWS * head_dim
    for it in cutlass.range_constexpr(total_elems // 128):
        idx = Int32(it * 128) + tidx
        t = idx // Int32(head_dim)
        d = idx - t * Int32(head_dim)
        src_ptr = src_head_base + t.to(Int64) * src_row_stride_bytes + d.to(Int64) * Int64(2)
        s_x[idx] = sanitize_f32_for_kv_quant(bf16_bits_to_f32(ld_global_nc_u16(src_ptr)))
    cute.arch.sync_threads()

    # 2. Exact zero-overflow balanced pairwise mean over 16 rows + head-wide max_abs.
    inv16 = Float32(0.0625)
    local_max = Float32(0.0)
    for it in cutlass.range_constexpr((head_dim + 127) // 128):
        d = Int32(it * 128) + tidx
        if d < Int32(head_dim):
            mu = bms_mean16_prescaled_pairwise_f32(
                mul_rn_f32(s_x[Int32(0 * head_dim) + d], inv16),
                mul_rn_f32(s_x[Int32(1 * head_dim) + d], inv16),
                mul_rn_f32(s_x[Int32(2 * head_dim) + d], inv16),
                mul_rn_f32(s_x[Int32(3 * head_dim) + d], inv16),
                mul_rn_f32(s_x[Int32(4 * head_dim) + d], inv16),
                mul_rn_f32(s_x[Int32(5 * head_dim) + d], inv16),
                mul_rn_f32(s_x[Int32(6 * head_dim) + d], inv16),
                mul_rn_f32(s_x[Int32(7 * head_dim) + d], inv16),
                mul_rn_f32(s_x[Int32(8 * head_dim) + d], inv16),
                mul_rn_f32(s_x[Int32(9 * head_dim) + d], inv16),
                mul_rn_f32(s_x[Int32(10 * head_dim) + d], inv16),
                mul_rn_f32(s_x[Int32(11 * head_dim) + d], inv16),
                mul_rn_f32(s_x[Int32(12 * head_dim) + d], inv16),
                mul_rn_f32(s_x[Int32(13 * head_dim) + d], inv16),
                mul_rn_f32(s_x[Int32(14 * head_dim) + d], inv16),
                mul_rn_f32(s_x[Int32(15 * head_dim) + d], inv16),
            )
            s_mu[d] = mu
            local_max = fmax_f32(local_max, fabs_f32(mu))
    wmax = warp_max_f32(local_max)
    if lane == Int32(0):
        s_warp_max[warp_id] = wmax
    cute.arch.sync_threads()
    max_abs = fmax_f32(
        fmax_f32(s_warp_max[Int32(0)], s_warp_max[Int32(1)]),
        fmax_f32(s_warp_max[Int32(2)], s_warp_max[Int32(3)]),
    )

    # 3. Quantize sealkv_i4 header, store packed nibbles + FP16 scale (+ pad), keep mu_hat in s_mu.
    scale_f16_bits, scale_f32 = compute_sealkv_i4_scale(max_abs)
    for it in cutlass.range_constexpr((head_dim + 127) // 128):
        d = Int32(it * 128) + tidx
        if d < Int32(head_dim):
            q = quantize_value_sealkv_i4(s_mu[d], scale_f32)
            s_q[d] = q
            s_mu[d] = dequantize_sealkv_i4_scalar(q, scale_f32)
    cute.arch.sync_threads()
    if tidx < Int32(head_payload_bytes):
        packed_b = sealkv_i4_pack_pair(s_q[tidx * Int32(2)], s_q[tidx * Int32(2) + Int32(1)])
        st_global_u8(
            hdr_plane_ptr + head.to(Int64) * Int64(head_payload_bytes) + tidx.to(Int64),
            packed_b,
        )
    if tidx == Int32(0):
        st_global_u16(
            hdr_plane_ptr + Int64(plane_layout.scales_offset) + head.to(Int64) * Int64(2),
            scale_f16_bits,
        )
    if const_expr(plane_layout.pad_bytes > 0):
        if head == Int32(0) and tidx < Int32(plane_layout.pad_bytes):
            st_global_u8(
                hdr_plane_ptr + Int64(plane_layout.unaligned_bytes) + tidx.to(Int64),
                Uint8(0),
            )

    # 4. Re-quantize all 16 tokens' residuals into K1 v1 i4 token records (4 tokens per warp).
    for t_it in cutlass.range_constexpr(4):
        t = warp_id + Int32(t_it * 4)
        rec_ptr = page_base + (block_row_base + t).to(Int64) * Int64(record_bytes)
        dst_payload = rec_ptr + Int64(payload_offset) + head.to(Int64) * Int64(head_payload_bytes)
        dst_scales = rec_ptr + Int64(scales_offset) + head.to(Int64) * Int64(num_groups * 2)
        dst_zps = rec_ptr + Int64(zps_offset) + head.to(Int64) * Int64(zp_bytes_per_head)
        row_off = t * Int32(head_dim)
        for pair_idx in cutlass.range_constexpr(num_pairs):
            g_even = pair_idx * 2
            g_odd = g_even + 1
            d0 = Int32(g_even * KV_INT_GROUP_SIZE) + lane * Int32(2)
            r0 = sub_rn_f32(s_x[row_off + d0], s_mu[d0])
            r1 = sub_rn_f32(s_x[row_off + d0 + Int32(1)], s_mu[d0 + Int32(1)])
            q0, q1, s0, z0 = quantize_group64_asym(r0, r1, KV_INT4_QMAX)
            store_group64_u4_pairs(dst_payload + Int64(g_even * 32), q0, q1, lane)
            if lane == Int32(0):
                st_global_u16(dst_scales + Int64(g_even * 2), s0)
            z1 = Int32(0)
            if const_expr(g_odd < num_groups):
                d1 = Int32(g_odd * KV_INT_GROUP_SIZE) + lane * Int32(2)
                p_r0 = sub_rn_f32(s_x[row_off + d1], s_mu[d1])
                p_r1 = sub_rn_f32(s_x[row_off + d1 + Int32(1)], s_mu[d1 + Int32(1)])
                p0, p1, s1, z1 = quantize_group64_asym(p_r0, p_r1, KV_INT4_QMAX)
                store_group64_u4_pairs(dst_payload + Int64(g_odd * 32), p0, p1, lane)
                if lane == Int32(0):
                    st_global_u16(dst_scales + Int64(g_odd * 2), s1)
            if lane == Int32(0):
                zp_byte = Uint8((z0 & Int32(0xF)) | ((z1 & Int32(0xF)) << Int32(4)))
                st_global_u8(dst_zps + Int64(pair_idx), zp_byte)
        if const_expr(zero_rec_pad and record_pad_bytes > 0):
            if head == Int32(0):
                _zero_byte_range(rec_ptr, record_unaligned_bytes, record_pad_bytes, lane)


class _GqaBmsSealKernel:
    """64-token paged GQA BMS sealer (decode staging route & prefill direct-rows route).

    Both modes invoke the identical :func:`seal_gqa_bms_block16_plane_device`, guaranteeing
    byte-for-byte route identity (G2). Grid = ``(num_seals, 4, kv_heads * num_bms_planes)``,
    Block = 128 threads (4 warps). Zero live counts in compile/cache keys.
    """

    def __init__(self, layout: GqaRecordLayout, *, from_staging: bool, has_row_offsets: bool):
        self.layout = layout
        self.hdr_layout = sealkv_i4_gqa_header_layout(layout)
        if self.hdr_layout.header_bytes == 0:
            raise ValueError(
                f"_GqaBmsSealKernel requires at least one i4m plane, got {layout.k_fmt}:{layout.v_fmt}"
            )
        self.from_staging = bool(from_staging)
        self.has_row_offsets = bool(has_row_offsets)
        self.k_is_bms = self.hdr_layout.k_plane is not None
        self.v_is_bms = self.hdr_layout.v_plane is not None
        self.num_bms_planes = (1 if self.k_is_bms else 0) + (1 if self.v_is_bms else 0)
        self.max_dim = max(
            layout.k_dim if self.k_is_bms else 0,
            layout.v_dim if self.v_is_bms else 0,
        )
        self.k_stage_bytes = layout.kv_heads * layout.k_dim * 2 if self.k_is_bms else 0
        self.threads = 128

    @cute.jit
    def __call__(
        self,
        src_k_or_staging_bytes: cute.Tensor,
        src_v_bytes: cute.Tensor,
        cache_bytes: cute.Tensor,
        seal_src_indices: cute.Tensor,
        seal_pages: cute.Tensor,
        seal_row_offsets: cute.Tensor,
        src_k_slot_stride_bytes: Int64,
        src_k_row_stride_bytes: Int64,
        src_v_row_stride_bytes: Int64,
        page_size: Int64,
        page_stride_bytes: Int64,
        num_pages: Int64,
        num_seals: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            src_k_or_staging_bytes,
            src_v_bytes,
            cache_bytes,
            seal_src_indices,
            seal_pages,
            seal_row_offsets,
            src_k_slot_stride_bytes,
            src_k_row_stride_bytes,
            src_v_row_stride_bytes,
            page_size,
            page_stride_bytes,
            num_pages,
            num_seals,
        ).launch(
            grid=(num_seals, 4, self.layout.kv_heads * self.num_bms_planes),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        src_k_or_staging_bytes: cute.Tensor,
        src_v_bytes: cute.Tensor,
        cache_bytes: cute.Tensor,
        seal_src_indices: cute.Tensor,
        seal_pages: cute.Tensor,
        seal_row_offsets: cute.Tensor,
        src_k_slot_stride_bytes: Int64,
        src_k_row_stride_bytes: Int64,
        src_v_row_stride_bytes: Int64,
        page_size: Int64,
        page_stride_bytes: Int64,
        num_pages: Int64,
        num_seals: Int32,
    ):
        seal_idx = Int32(cute.arch.block_idx()[0])
        block_b = Int32(cute.arch.block_idx()[1])
        hz = Int32(cute.arch.block_idx()[2])
        tidx = Int32(cute.arch.thread_idx()[0])

        allocator = cutlass.utils.SmemAllocator()
        s_x = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((KV_BMS_BLOCK_ROWS * self.max_dim,), stride=(1,)),
            byte_alignment=16,
        )
        s_mu = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((self.max_dim,), stride=(1,)),
            byte_alignment=16,
        )
        s_q = allocator.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self.max_dim,), stride=(1,)),
            byte_alignment=16,
        )
        s_warp_max = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((4,), stride=(1,)),
            byte_alignment=16,
        )

        if seal_idx < num_seals:
            src_idx = Int64(seal_src_indices[seal_idx])
            page_id = Int64(seal_pages[seal_idx])
            if src_idx >= Int64(0) and page_id >= Int64(0) and page_id < num_pages:
                seal_row_off = (
                    Int32(seal_row_offsets[seal_idx])
                    if const_expr(self.has_row_offsets)
                    else Int32(0)
                )
                block_row_base = seal_row_off + block_b * Int32(KV_BMS_BLOCK_ROWS)
                block_idx_in_page = (seal_row_off >> Int32(4)) + block_b
                cache_base = get_ptr_as_int64(cache_bytes, Int64(0))
                page_base = cache_base + page_id * page_stride_bytes
                hdr_base = (
                    page_base
                    + page_size * Int64(self.layout.record_bytes)
                    + block_idx_in_page.to(Int64) * Int64(self.hdr_layout.header_bytes)
                )
                src_k_base = get_ptr_as_int64(src_k_or_staging_bytes, Int64(0))
                src_v_base = get_ptr_as_int64(src_v_bytes, Int64(0))

                if const_expr(self.k_is_bms and self.v_is_bms):
                    if hz < Int32(self.layout.kv_heads):
                        head = hz
                        if const_expr(self.from_staging):
                            src_head = (
                                src_k_base
                                + src_idx * src_k_slot_stride_bytes
                                + (block_b * Int32(KV_BMS_BLOCK_ROWS)).to(Int64)
                                * src_k_row_stride_bytes
                                + head.to(Int64) * Int64(self.layout.k_dim * 2)
                            )
                        else:
                            src_head = (
                                src_k_base
                                + (src_idx + (block_b * Int32(KV_BMS_BLOCK_ROWS)).to(Int64))
                                * src_k_row_stride_bytes
                                + head.to(Int64) * Int64(self.layout.k_dim * 2)
                            )
                        seal_gqa_bms_block16_plane_device(
                            src_head,
                            src_k_row_stride_bytes,
                            page_base,
                            hdr_base + Int64(self.hdr_layout.k_header_offset),
                            block_row_base,
                            head,
                            tidx,
                            s_x,
                            s_mu,
                            s_q,
                            s_warp_max,
                            head_dim=self.layout.k_dim,
                            record_bytes=self.layout.record_bytes,
                            payload_offset=self.layout.k_payload_offset,
                            scales_offset=self.layout.k_scales_offset,
                            zps_offset=self.layout.k_zps_offset,
                            zp_bytes_per_head=self.layout.k_zp_bytes_per_head,
                            plane_layout=self.hdr_layout.k_plane,
                            record_unaligned_bytes=self.layout.unaligned_bytes,
                            record_pad_bytes=self.layout.pad_bytes,
                            zero_rec_pad=True,
                        )
                    else:
                        head = hz - Int32(self.layout.kv_heads)
                        if const_expr(self.from_staging):
                            src_head = (
                                src_k_base
                                + src_idx * src_k_slot_stride_bytes
                                + (block_b * Int32(KV_BMS_BLOCK_ROWS)).to(Int64)
                                * src_k_row_stride_bytes
                                + Int64(self.k_stage_bytes)
                                + head.to(Int64) * Int64(self.layout.v_dim * 2)
                            )
                            v_stride = src_k_row_stride_bytes
                        else:
                            src_head = (
                                src_v_base
                                + (src_idx + (block_b * Int32(KV_BMS_BLOCK_ROWS)).to(Int64))
                                * src_v_row_stride_bytes
                                + head.to(Int64) * Int64(self.layout.v_dim * 2)
                            )
                            v_stride = src_v_row_stride_bytes
                        seal_gqa_bms_block16_plane_device(
                            src_head,
                            v_stride,
                            page_base,
                            hdr_base + Int64(self.hdr_layout.v_header_offset),
                            block_row_base,
                            head,
                            tidx,
                            s_x,
                            s_mu,
                            s_q,
                            s_warp_max,
                            head_dim=self.layout.v_dim,
                            record_bytes=self.layout.record_bytes,
                            payload_offset=self.layout.v_payload_offset,
                            scales_offset=self.layout.v_scales_offset,
                            zps_offset=self.layout.v_zps_offset,
                            zp_bytes_per_head=self.layout.v_zp_bytes_per_head,
                            plane_layout=self.hdr_layout.v_plane,
                            record_unaligned_bytes=self.layout.unaligned_bytes,
                            record_pad_bytes=self.layout.pad_bytes,
                            zero_rec_pad=False,
                        )
                elif const_expr(self.k_is_bms):
                    head = hz
                    if const_expr(self.from_staging):
                        src_head = (
                            src_k_base
                            + src_idx * src_k_slot_stride_bytes
                            + (block_b * Int32(KV_BMS_BLOCK_ROWS)).to(Int64)
                            * src_k_row_stride_bytes
                            + head.to(Int64) * Int64(self.layout.k_dim * 2)
                        )
                    else:
                        src_head = (
                            src_k_base
                            + (src_idx + (block_b * Int32(KV_BMS_BLOCK_ROWS)).to(Int64))
                            * src_k_row_stride_bytes
                            + head.to(Int64) * Int64(self.layout.k_dim * 2)
                        )
                    seal_gqa_bms_block16_plane_device(
                        src_head,
                        src_k_row_stride_bytes,
                        page_base,
                        hdr_base + Int64(self.hdr_layout.k_header_offset),
                        block_row_base,
                        head,
                        tidx,
                        s_x,
                        s_mu,
                        s_q,
                        s_warp_max,
                        head_dim=self.layout.k_dim,
                        record_bytes=self.layout.record_bytes,
                        payload_offset=self.layout.k_payload_offset,
                        scales_offset=self.layout.k_scales_offset,
                        zps_offset=self.layout.k_zps_offset,
                        zp_bytes_per_head=self.layout.k_zp_bytes_per_head,
                        plane_layout=self.hdr_layout.k_plane,
                        record_unaligned_bytes=self.layout.unaligned_bytes,
                        record_pad_bytes=self.layout.pad_bytes,
                        zero_rec_pad=True,
                    )
                else:
                    # V-only BMS (e.g., i8:i4m): leaves K bytes untouched, seals V + zero pad.
                    head = hz
                    if const_expr(self.from_staging):
                        src_head = (
                            src_k_base
                            + src_idx * src_k_slot_stride_bytes
                            + (block_b * Int32(KV_BMS_BLOCK_ROWS)).to(Int64)
                            * src_k_row_stride_bytes
                            + head.to(Int64) * Int64(self.layout.v_dim * 2)
                        )
                        v_stride = src_k_row_stride_bytes
                    else:
                        src_head = (
                            src_v_base
                            + (src_idx + (block_b * Int32(KV_BMS_BLOCK_ROWS)).to(Int64))
                            * src_v_row_stride_bytes
                            + head.to(Int64) * Int64(self.layout.v_dim * 2)
                        )
                        v_stride = src_v_row_stride_bytes
                    seal_gqa_bms_block16_plane_device(
                        src_head,
                        v_stride,
                        page_base,
                        hdr_base + Int64(self.hdr_layout.v_header_offset),
                        block_row_base,
                        head,
                        tidx,
                        s_x,
                        s_mu,
                        s_q,
                        s_warp_max,
                        head_dim=self.layout.v_dim,
                        record_bytes=self.layout.record_bytes,
                        payload_offset=self.layout.v_payload_offset,
                        scales_offset=self.layout.v_scales_offset,
                        zps_offset=self.layout.v_zps_offset,
                        zp_bytes_per_head=self.layout.v_zp_bytes_per_head,
                        plane_layout=self.hdr_layout.v_plane,
                        record_unaligned_bytes=self.layout.unaligned_bytes,
                        record_pad_bytes=self.layout.pad_bytes,
                        zero_rec_pad=True,
                    )


class _GqaIntUnpackKernel:
    """``prmt``-widen paged GQA/SWA K+V record unpacker (open & sealed BMS ``i4m`` aware)."""

    def __init__(self, layout: GqaRecordLayout):
        for name, fmt in (("k_fmt", layout.k_fmt), ("v_fmt", layout.v_fmt)):
            if fmt not in ("bf16", "i8", "i4", "i4m"):
                raise ValueError(
                    f"_GqaIntUnpackKernel expects bf16/i8/i4/i4m for {name}, got {fmt!r}"
                )
        self.layout = layout
        self.hdr_layout = sealkv_i4_gqa_header_layout(layout)
        self.threads = 128

    @cute.jit
    def __call__(
        self,
        cache_bytes: cute.Tensor,
        slots: cute.Tensor,
        k_out_bytes: cute.Tensor,
        v_out_bytes: cute.Tensor,
        k_row_stride_bytes: Int64,
        v_row_stride_bytes: Int64,
        page_size: Int64,
        page_stride_bytes: Int64,
        slot_capacity: Int64,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            cache_bytes,
            slots,
            k_out_bytes,
            v_out_bytes,
            k_row_stride_bytes,
            v_row_stride_bytes,
            page_size,
            page_stride_bytes,
            slot_capacity,
            num_tokens,
        ).launch(grid=(num_tokens, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def _unpack_plane(
        self,
        rec_ptr: Int64,
        hdr_plane_ptr: Int64,
        out_row_ptr: Int64,
        fmt: cutlass.Constexpr,
        head_dim: cutlass.Constexpr,
        head_payload_bytes: cutlass.Constexpr,
        payload_offset: cutlass.Constexpr,
        groups_per_head: cutlass.Constexpr,
        scales_offset: cutlass.Constexpr,
        zp_bytes_per_head: cutlass.Constexpr,
        zps_offset: cutlass.Constexpr,
        hdr_plane: cutlass.Constexpr,
        tidx: Int32,
    ):
        kv_heads = self.layout.kv_heads
        if const_expr(fmt == "bf16"):
            chunks_per_head = head_dim // 8
            total_chunks = kv_heads * chunks_per_head
            for it in cutlass.range_constexpr((total_chunks + self.threads - 1) // self.threads):
                chunk = Int32(it * self.threads) + tidx
                if chunk < Int32(total_chunks):
                    w0, w1, w2, w3 = ld_global_v4_u32(
                        rec_ptr + Int64(payload_offset) + chunk.to(Int64) * Int64(16)
                    )
                    st_global_v4_u32(out_row_ptr + chunk.to(Int64) * Int64(16), w0, w1, w2, w3)
        elif const_expr(fmt == "i8"):
            chunks_per_head = head_dim // 8
            total_chunks = kv_heads * chunks_per_head
            for it in cutlass.range_constexpr((total_chunks + self.threads - 1) // self.threads):
                chunk = Int32(it * self.threads) + tidx
                if chunk < Int32(total_chunks):
                    h = chunk // Int32(chunks_per_head)
                    c_in_h = chunk - h * Int32(chunks_per_head)
                    g = c_in_h // Int32(8)
                    lo, hi = ld_global_nc_v2_u32(
                        rec_ptr
                        + Int64(payload_offset)
                        + h.to(Int64) * Int64(head_payload_bytes)
                        + c_in_h.to(Int64) * Int64(8)
                    )
                    s_bits = ld_global_nc_u16(
                        rec_ptr
                        + Int64(scales_offset)
                        + (h * Int32(groups_per_head) + g).to(Int64) * Int64(2)
                    )
                    zp = ld_global_nc_u8(
                        rec_ptr
                        + Int64(zps_offset)
                        + (h * Int32(zp_bytes_per_head) + g).to(Int64)
                    )
                    scale = cvt_f16_bits_to_f32(s_bits)
                    b0, b1, b2, b3 = u8x8_asym_to_bf16x2x4(lo, hi, scale, zp)
                    st_global_v4_u32(out_row_ptr + chunk.to(Int64) * Int64(16), b0, b1, b2, b3)
        else:  # i4 or i4m
            chunks_per_head = head_dim // 16
            total_chunks = kv_heads * chunks_per_head
            for it in cutlass.range_constexpr((total_chunks + self.threads - 1) // self.threads):
                chunk = Int32(it * self.threads) + tidx
                if chunk < Int32(total_chunks):
                    h = chunk // Int32(chunks_per_head)
                    c_in_h = chunk - h * Int32(chunks_per_head)
                    g = c_in_h // Int32(4)
                    lo, hi = ld_global_nc_v2_u32(
                        rec_ptr
                        + Int64(payload_offset)
                        + h.to(Int64) * Int64(head_payload_bytes)
                        + c_in_h.to(Int64) * Int64(8)
                    )
                    s_bits = ld_global_nc_u16(
                        rec_ptr
                        + Int64(scales_offset)
                        + (h * Int32(groups_per_head) + g).to(Int64) * Int64(2)
                    )
                    zp_byte = ld_global_nc_u8(
                        rec_ptr
                        + Int64(zps_offset)
                        + h.to(Int64) * Int64(zp_bytes_per_head)
                        + (g >> Int32(1)).to(Int64)
                    )
                    zp = (zp_byte >> Uint32((g & Int32(1)) * Int32(4))) & Uint32(0xF)
                    scale = cvt_f16_bits_to_f32(s_bits)
                    if const_expr(is_bms_fmt(fmt)):
                        mu_lo, mu_hi = ld_global_nc_v2_u32(
                            hdr_plane_ptr
                            + h.to(Int64) * Int64(hdr_plane.head_payload_bytes)
                            + c_in_h.to(Int64) * Int64(8)
                        )
                        mu_s_bits = ld_global_nc_u16(
                            hdr_plane_ptr
                            + Int64(hdr_plane.scales_offset)
                            + h.to(Int64) * Int64(2)
                        )
                        mu_scale = cvt_f16_bits_to_f32(mu_s_bits)
                        b0, b1, b2, b3, b4, b5, b6, b7 = u4x16_asym_fma_mu_to_bf16x2x8(
                            lo, hi, scale, zp, mu_lo, mu_hi, mu_scale
                        )
                    else:
                        b0, b1, b2, b3, b4, b5, b6, b7 = u4x16_asym_to_bf16x2x8(lo, hi, scale, zp)
                    dst = out_row_ptr + chunk.to(Int64) * Int64(32)
                    st_global_v4_u32(dst, b0, b1, b2, b3)
                    st_global_v4_u32(dst + Int64(16), b4, b5, b6, b7)

    @cute.kernel
    def kernel(
        self,
        cache_bytes: cute.Tensor,
        slots: cute.Tensor,
        k_out_bytes: cute.Tensor,
        v_out_bytes: cute.Tensor,
        k_row_stride_bytes: Int64,
        v_row_stride_bytes: Int64,
        page_size: Int64,
        page_stride_bytes: Int64,
        slot_capacity: Int64,
        num_tokens: Int32,
    ):
        tok = Int32(cute.arch.block_idx()[0])
        tidx = Int32(cute.arch.thread_idx()[0])
        if tok < num_tokens:
            slot = Int64(slots[tok])
            if slot >= Int64(0) and slot < slot_capacity:
                tok64 = tok.to(Int64)
                cache_base = get_ptr_as_int64(cache_bytes, Int64(0))
                page_id = slot // page_size
                in_page = slot - page_id * page_size
                page_base = cache_base + page_id * page_stride_bytes
                rec_ptr = page_base + in_page * Int64(self.layout.record_bytes)
                hdr_base = (
                    page_base
                    + page_size * Int64(self.layout.record_bytes)
                    + (in_page >> Int64(4)) * Int64(self.hdr_layout.header_bytes)
                )
                self._unpack_plane(
                    rec_ptr,
                    hdr_base + Int64(self.hdr_layout.k_header_offset),
                    get_ptr_as_int64(k_out_bytes, Int64(0)) + tok64 * k_row_stride_bytes,
                    self.layout.k_fmt,
                    self.layout.k_dim,
                    self.layout.k_head_payload_bytes,
                    self.layout.k_payload_offset,
                    self.layout.k_groups_per_head,
                    self.layout.k_scales_offset,
                    self.layout.k_zp_bytes_per_head,
                    self.layout.k_zps_offset,
                    self.hdr_layout.k_plane,
                    tidx,
                )
                if const_expr(self.layout.v_dim > 0):
                    self._unpack_plane(
                        rec_ptr,
                        hdr_base + Int64(self.hdr_layout.v_header_offset),
                        get_ptr_as_int64(v_out_bytes, Int64(0)) + tok64 * v_row_stride_bytes,
                        self.layout.v_fmt,
                        self.layout.v_dim,
                        self.layout.v_head_payload_bytes,
                        self.layout.v_payload_offset,
                        self.layout.v_groups_per_head,
                        self.layout.v_scales_offset,
                        self.layout.v_zp_bytes_per_head,
                        self.layout.v_zps_offset,
                        self.hdr_layout.v_plane,
                        tidx,
                    )


# =============================================================================
# Graph-Safe Program Cache & Public Launchers (Zero Live Counts in Keys)
# =============================================================================

_LOCK = RLock()
_CACHE: dict[tuple, object] = {}
register_program_cache(_CACHE, lock=_LOCK)


def clear_kv_int_quant_caches() -> None:
    with _LOCK:
        _CACHE.clear()


def kv_int_quant_cache_size() -> int:
    with _LOCK:
        return len(_CACHE)


def _device_index(tensor: torch.Tensor) -> int:
    idx = tensor.device.index
    return int(torch.cuda.current_device() if idx is None else idx)


def _byte_base_pointer(tensor: torch.Tensor) -> torch.Tensor:
    byte_view = tensor.view(torch.uint8)
    return torch.as_strided(byte_view, size=(1,), stride=(1,))


def _to_cute_1d(tensor: torch.Tensor, dtype, *, align: int) -> cute.Tensor:
    if hasattr(tensor, "fake_mode"):
        from cutlass.cute.runtime import make_fake_tensor

        return make_fake_tensor(dtype, (cute.sym_int(32),), (1,), assumed_align=align)
    converted = from_dlpack(tensor, assumed_align=align)
    converted.element_type = dtype
    return converted.mark_layout_dynamic(leading_dim=0)


def _slot_cutlass_dtype(slots: torch.Tensor):
    if slots.dtype == torch.int32:
        return cutlass.Int32
    if slots.dtype == torch.int64:
        return cutlass.Int64
    raise TypeError(f"slots must be int32 or int64, got {slots.dtype}")


def _live_data_ptr(tensor: torch.Tensor) -> int:
    """Return ``tensor.data_ptr()`` for real tensors, or ``0`` under FakeTensorMode."""
    if hasattr(tensor, "fake_mode"):
        return 0
    return int(tensor.data_ptr())


def _validate_aligned_bf16(tensor: torch.Tensor, name: str) -> None:
    """Validate 16 B base-pointer and row-stride alignment before assumed_align=16 loads/stores."""
    ptr = _live_data_ptr(tensor)
    if ptr != 0 and ptr % KV_RECORD_ALIGN != 0:
        raise ValueError(
            f"{name} base pointer ({ptr}) must be {KV_RECORD_ALIGN}-byte aligned"
        )
    if (int(tensor.stride(0)) * 2) % KV_RECORD_ALIGN != 0:
        raise ValueError(
            f"{name} row byte stride ({int(tensor.stride(0)) * 2}) must be {KV_RECORD_ALIGN}-byte aligned"
        )


def _validate_slots(slots: torch.Tensor, expected_len: int | None = None) -> None:
    if slots.ndim != 1 or not slots.is_contiguous():
        raise ValueError("slots must be contiguous 1D")
    if expected_len is not None and slots.shape[0] != expected_len:
        raise ValueError(f"slots length ({slots.shape[0]}) must match token count ({expected_len})")
    align = 8 if slots.dtype == torch.int64 else 4
    ptr = _live_data_ptr(slots)
    if ptr != 0 and ptr % align != 0:
        raise ValueError(f"slots base pointer ({ptr}) must be {align}-byte aligned")


def _validate_cache_pool(kv_cache: torch.Tensor, record_bytes: int) -> tuple[int, int, int]:
    """Validate 3D paged uint8 cache ``[num_pages, page_size, record_bytes]`` and return
    ``(page_size, page_stride_bytes, slot_capacity)``."""
    if kv_cache.dtype != torch.uint8 or kv_cache.ndim != 3:
        raise TypeError("kv_cache must be a 3D uint8 tensor [num_pages, page_size, record_bytes]")
    ptr = _live_data_ptr(kv_cache)
    if ptr != 0 and ptr % KV_RECORD_ALIGN != 0:
        raise ValueError(
            f"kv_cache base pointer ({ptr}) must be {KV_RECORD_ALIGN}-byte aligned"
        )
    if kv_cache.stride(2) != 1 or kv_cache.shape[2] != record_bytes:
        raise ValueError(
            f"kv_cache last dim must be contiguous with exact size {record_bytes}, got shape={tuple(kv_cache.shape)}, stride(2)={kv_cache.stride(2)}"
        )
    if kv_cache.stride(1) != record_bytes:
        raise ValueError(
            f"kv_cache must be contiguous within a page (stride(1)={kv_cache.stride(1)} != record_bytes={record_bytes})"
        )
    num_pages, page_size, _ = kv_cache.shape
    min_page_stride = int(page_size) * int(record_bytes)
    page_stride_bytes = int(kv_cache.stride(0))
    if num_pages > 1 and page_stride_bytes < min_page_stride:
        raise ValueError(
            f"kv_cache page stride ({page_stride_bytes}) must be >= page_size * record_bytes ({min_page_stride})"
        )
    if page_stride_bytes % KV_RECORD_ALIGN != 0:
        raise ValueError(
            f"kv_cache page stride ({page_stride_bytes}) must be {KV_RECORD_ALIGN}-byte aligned"
        )
    return int(page_size), page_stride_bytes, int(num_pages) * int(page_size)


def _mla_pack_signature(
    device_idx: int,
    layout: MlaRecordLayout,
    slot_dtype: torch.dtype,
    tokens_per_cta: int,
    strided32_lanes: bool,
) -> tuple:
    return (
        "mla_pack",
        int(device_idx),
        layout.latent_dim,
        layout.rope_dim,
        layout.content_fmt,
        layout.rope_fmt,
        slot_dtype,
        int(tokens_per_cta),
        bool(strided32_lanes),
    )


def _mla_pack_launch(
    latent: torch.Tensor,
    rope: torch.Tensor | None,
    kv_cache: torch.Tensor,
    slots: torch.Tensor,
    layout: MlaRecordLayout,
    *,
    tokens_per_cta: int,
    strided32_lanes: bool,
):
    if latent.dtype != torch.bfloat16 or latent.ndim != 2 or latent.shape[1] != layout.latent_dim:
        raise ValueError(
            f"latent must be BF16 [tokens, {layout.latent_dim}], got {latent.dtype} {tuple(latent.shape)}"
        )
    if latent.stride(1) != 1:
        raise ValueError("latent must be contiguous along the last dimension")
    _validate_aligned_bf16(latent, "latent")
    _validate_slots(slots, latent.shape[0])
    if layout.rope_fmt is not None:
        if (
            rope is None
            or rope.dtype != torch.bfloat16
            or rope.ndim != 2
            or rope.shape != (latent.shape[0], layout.rope_dim)
            or rope.stride(1) != 1
        ):
            raise ValueError(
                f"rope must be contiguous-last BF16 [{latent.shape[0]}, {layout.rope_dim}]"
            )
        _validate_aligned_bf16(rope, "rope")
        rope_ptr_tensor = _byte_base_pointer(rope)
        rope_row_stride_bytes = int(rope.stride(0)) * 2
    else:
        rope_ptr_tensor = _byte_base_pointer(latent)
        rope_row_stride_bytes = 0

    page_size, page_stride_bytes, slot_capacity = _validate_cache_pool(
        kv_cache, layout.record_bytes
    )
    kernel = _MlaIntPackKernel(
        layout, tokens_per_cta=tokens_per_cta, strided32_lanes=strided32_lanes
    )
    args = (
        _to_cute_1d(_byte_base_pointer(latent), cutlass.Uint8, align=16),
        _to_cute_1d(rope_ptr_tensor, cutlass.Uint8, align=16),
        _to_cute_1d(_byte_base_pointer(kv_cache), cutlass.Uint8, align=16),
        _to_cute_1d(slots, _slot_cutlass_dtype(slots), align=8 if slots.dtype == torch.int64 else 4),
        Int64(int(latent.stride(0)) * 2),
        Int64(rope_row_stride_bytes),
        Int64(page_size),
        Int64(page_stride_bytes),
        Int64(slot_capacity),
        Int32(int(slots.shape[0])),
        current_cuda_stream(),
    )
    spec = KernelCompileSpec.from_fields(
        "attention.kv_int_quant.mla_pack",
        KV_INT_LAYOUT_VERSION,
        key_field("latent_dim", layout.latent_dim),
        key_field("rope_dim", layout.rope_dim),
        key_field("content_fmt", layout.content_fmt),
        key_field("rope_fmt", layout.rope_fmt or "none"),
        key_field("slot_dtype", str(slots.dtype)),
        key_field("tokens_per_cta", int(tokens_per_cta)),
        key_field("strided32_lanes", bool(strided32_lanes)),
    )
    return kernel, args, spec


def compile_mla_int_pack(
    latent: torch.Tensor,
    rope: torch.Tensor | None,
    kv_cache: torch.Tensor,
    slots: torch.Tensor,
    layout: MlaRecordLayout,
    *,
    tokens_per_cta: int = 1,
    strided32_lanes: bool = False,
) -> object:
    sig = _mla_pack_signature(
        _device_index(latent), layout, slots.dtype, tokens_per_cta, strided32_lanes
    )
    with _LOCK:
        compiled = _CACHE.get(sig)
    if compiled is None:
        kernel, args, spec = _mla_pack_launch(
            latent,
            rope,
            kv_cache,
            slots,
            layout,
            tokens_per_cta=tokens_per_cta,
            strided32_lanes=strided32_lanes,
        )
        compiled = compile_cute(kernel, *args, compile_spec=spec)
        with _LOCK:
            _CACHE[sig] = compiled
    return compiled


def pack_mla_int_kv(
    latent: torch.Tensor,
    rope: torch.Tensor | None,
    kv_cache: torch.Tensor,
    slots: torch.Tensor,
    layout: MlaRecordLayout,
    *,
    tokens_per_cta: int = 1,
    strided32_lanes: bool = False,
) -> None:
    """Pack BF16 MLA latent (+ optional RoPE) into a paged uint8 KV cache."""
    if int(slots.shape[0]) == 0:
        return
    sig = _mla_pack_signature(
        _device_index(latent), layout, slots.dtype, tokens_per_cta, strided32_lanes
    )
    with _LOCK:
        compiled = _CACHE.get(sig)
    if compiled is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "MLA int KV pack compile miss during CUDA graph capture; "
                "precompile with compile_mla_int_pack before capture"
            )
        compiled = compile_mla_int_pack(
            latent,
            rope,
            kv_cache,
            slots,
            layout,
            tokens_per_cta=tokens_per_cta,
            strided32_lanes=strided32_lanes,
        )
    _, args, _ = _mla_pack_launch(
        latent,
        rope,
        kv_cache,
        slots,
        layout,
        tokens_per_cta=tokens_per_cta,
        strided32_lanes=strided32_lanes,
    )
    run_compiled(compiled, args)


def _mla_unpack_signature(
    device_idx: int, layout: MlaRecordLayout, slot_dtype: torch.dtype
) -> tuple:
    return (
        "mla_unpack",
        int(device_idx),
        layout.latent_dim,
        layout.rope_dim,
        layout.content_fmt,
        layout.rope_fmt,
        slot_dtype,
    )


def _mla_unpack_launch(
    kv_cache: torch.Tensor,
    slots: torch.Tensor,
    latent_out: torch.Tensor,
    rope_out: torch.Tensor | None,
    layout: MlaRecordLayout,
):
    if (
        latent_out.dtype != torch.bfloat16
        or latent_out.ndim != 2
        or latent_out.shape != (slots.shape[0], layout.latent_dim)
        or latent_out.stride(1) != 1
    ):
        raise ValueError(
            f"latent_out must be contiguous-last BF16 [{slots.shape[0]}, {layout.latent_dim}]"
        )
    _validate_aligned_bf16(latent_out, "latent_out")
    _validate_slots(slots)
    if layout.rope_fmt is not None:
        if (
            rope_out is None
            or rope_out.dtype != torch.bfloat16
            or rope_out.ndim != 2
            or rope_out.shape != (slots.shape[0], layout.rope_dim)
            or rope_out.stride(1) != 1
        ):
            raise ValueError(
                f"rope_out must be contiguous-last BF16 [{slots.shape[0]}, {layout.rope_dim}]"
            )
        _validate_aligned_bf16(rope_out, "rope_out")
        rope_ptr_tensor = _byte_base_pointer(rope_out)
        rope_row_stride_bytes = int(rope_out.stride(0)) * 2
    else:
        rope_ptr_tensor = _byte_base_pointer(latent_out)
        rope_row_stride_bytes = 0

    page_size, page_stride_bytes, slot_capacity = _validate_cache_pool(
        kv_cache, layout.record_bytes
    )
    kernel = _MlaIntUnpackKernel(layout)
    args = (
        _to_cute_1d(_byte_base_pointer(kv_cache), cutlass.Uint8, align=16),
        _to_cute_1d(slots, _slot_cutlass_dtype(slots), align=8 if slots.dtype == torch.int64 else 4),
        _to_cute_1d(_byte_base_pointer(latent_out), cutlass.Uint8, align=16),
        _to_cute_1d(rope_ptr_tensor, cutlass.Uint8, align=16),
        Int64(int(latent_out.stride(0)) * 2),
        Int64(rope_row_stride_bytes),
        Int64(page_size),
        Int64(page_stride_bytes),
        Int64(slot_capacity),
        Int32(int(slots.shape[0])),
        current_cuda_stream(),
    )
    spec = KernelCompileSpec.from_fields(
        "attention.kv_int_quant.mla_unpack",
        KV_INT_LAYOUT_VERSION,
        key_field("latent_dim", layout.latent_dim),
        key_field("rope_dim", layout.rope_dim),
        key_field("content_fmt", layout.content_fmt),
        key_field("rope_fmt", layout.rope_fmt or "none"),
        key_field("slot_dtype", str(slots.dtype)),
    )
    return kernel, args, spec


def compile_mla_int_unpack(
    kv_cache: torch.Tensor,
    slots: torch.Tensor,
    latent_out: torch.Tensor,
    rope_out: torch.Tensor | None,
    layout: MlaRecordLayout,
) -> object:
    sig = _mla_unpack_signature(_device_index(kv_cache), layout, slots.dtype)
    with _LOCK:
        compiled = _CACHE.get(sig)
    if compiled is None:
        kernel, args, spec = _mla_unpack_launch(kv_cache, slots, latent_out, rope_out, layout)
        compiled = compile_cute(kernel, *args, compile_spec=spec)
        with _LOCK:
            _CACHE[sig] = compiled
    return compiled


def unpack_mla_int_kv(
    kv_cache: torch.Tensor,
    slots: torch.Tensor,
    latent_out: torch.Tensor,
    rope_out: torch.Tensor | None,
    layout: MlaRecordLayout,
) -> None:
    """Unpack paged uint8 MLA int records into BF16 latent (+ optional RoPE) tensors."""
    if int(slots.shape[0]) == 0:
        return
    sig = _mla_unpack_signature(_device_index(kv_cache), layout, slots.dtype)
    with _LOCK:
        compiled = _CACHE.get(sig)
    if compiled is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "MLA int KV unpack compile miss during CUDA graph capture; "
                "precompile with compile_mla_int_unpack before capture"
            )
        compiled = compile_mla_int_unpack(kv_cache, slots, latent_out, rope_out, layout)
    _, args, _ = _mla_unpack_launch(kv_cache, slots, latent_out, rope_out, layout)
    run_compiled(compiled, args)


def _gqa_pack_signature(
    device_idx: int,
    layout: GqaRecordLayout,
    slot_dtype: torch.dtype,
    tokens_per_cta: int,
    strided32_lanes: bool,
) -> tuple:
    return (
        "gqa_pack",
        int(device_idx),
        layout.kv_heads,
        layout.k_dim,
        layout.v_dim,
        layout.k_fmt,
        layout.v_fmt,
        slot_dtype,
        int(tokens_per_cta),
        bool(strided32_lanes),
    )


def _gqa_pack_launch(
    k: torch.Tensor,
    v: torch.Tensor | None,
    kv_cache: torch.Tensor,
    slots: torch.Tensor,
    layout: GqaRecordLayout,
    *,
    tokens_per_cta: int,
    strided32_lanes: bool,
):
    if (
        k.dtype != torch.bfloat16
        or k.ndim != 3
        or k.shape[1:] != (layout.kv_heads, layout.k_dim)
        or not k.is_contiguous()
    ):
        raise ValueError(
            f"k must be contiguous BF16 [tokens, {layout.kv_heads}, {layout.k_dim}]"
        )
    _validate_aligned_bf16(k, "k")
    _validate_slots(slots, k.shape[0])
    if layout.v_dim > 0:
        if (
            v is None
            or v.dtype != torch.bfloat16
            or v.ndim != 3
            or v.shape != (k.shape[0], layout.kv_heads, layout.v_dim)
            or not v.is_contiguous()
        ):
            raise ValueError(
                f"v must be contiguous BF16 [{k.shape[0]}, {layout.kv_heads}, {layout.v_dim}]"
            )
        _validate_aligned_bf16(v, "v")
        v_ptr_tensor = _byte_base_pointer(v)
        v_row_stride_bytes = int(v.stride(0)) * 2
    else:
        v_ptr_tensor = _byte_base_pointer(k)
        v_row_stride_bytes = 0

    page_size, page_stride_bytes, slot_capacity = _validate_gqa_cache_pool(kv_cache, layout)
    kernel = _GqaIntPackKernel(
        layout, tokens_per_cta=tokens_per_cta, strided32_lanes=strided32_lanes
    )
    args = (
        _to_cute_1d(_byte_base_pointer(k), cutlass.Uint8, align=16),
        _to_cute_1d(v_ptr_tensor, cutlass.Uint8, align=16),
        _to_cute_1d(_byte_base_pointer(kv_cache), cutlass.Uint8, align=16),
        _to_cute_1d(slots, _slot_cutlass_dtype(slots), align=8 if slots.dtype == torch.int64 else 4),
        Int64(int(k.stride(0)) * 2),
        Int64(v_row_stride_bytes),
        Int64(page_size),
        Int64(page_stride_bytes),
        Int64(slot_capacity),
        Int32(int(slots.shape[0])),
        current_cuda_stream(),
    )
    spec = KernelCompileSpec.from_fields(
        "attention.kv_int_quant.gqa_pack",
        KV_INT_LAYOUT_VERSION,
        key_field("kv_heads", layout.kv_heads),
        key_field("k_dim", layout.k_dim),
        key_field("v_dim", layout.v_dim),
        key_field("k_fmt", layout.k_fmt),
        key_field("v_fmt", layout.v_fmt),
        key_field("slot_dtype", str(slots.dtype)),
        key_field("tokens_per_cta", int(tokens_per_cta)),
        key_field("strided32_lanes", bool(strided32_lanes)),
    )
    return kernel, args, spec


def compile_gqa_int_pack(
    k: torch.Tensor,
    v: torch.Tensor | None,
    kv_cache: torch.Tensor,
    slots: torch.Tensor,
    layout: GqaRecordLayout,
    *,
    tokens_per_cta: int = 1,
    strided32_lanes: bool = False,
) -> object:
    sig = _gqa_pack_signature(
        _device_index(k), layout, slots.dtype, tokens_per_cta, strided32_lanes
    )
    with _LOCK:
        compiled = _CACHE.get(sig)
    if compiled is None:
        kernel, args, spec = _gqa_pack_launch(
            k,
            v,
            kv_cache,
            slots,
            layout,
            tokens_per_cta=tokens_per_cta,
            strided32_lanes=strided32_lanes,
        )
        compiled = compile_cute(kernel, *args, compile_spec=spec)
        with _LOCK:
            _CACHE[sig] = compiled
    return compiled


def pack_gqa_int_kv(
    k: torch.Tensor,
    v: torch.Tensor | None,
    kv_cache: torch.Tensor,
    slots: torch.Tensor,
    layout: GqaRecordLayout,
    *,
    tokens_per_cta: int = 1,
    strided32_lanes: bool = False,
) -> None:
    """Pack BF16 GQA/SWA K (+ optional V) into a paged uint8 KV cache."""
    if int(slots.shape[0]) == 0:
        return
    sig = _gqa_pack_signature(
        _device_index(k), layout, slots.dtype, tokens_per_cta, strided32_lanes
    )
    with _LOCK:
        compiled = _CACHE.get(sig)
    if compiled is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "GQA int KV pack compile miss during CUDA graph capture; "
                "precompile with compile_gqa_int_pack before capture"
            )
        compiled = compile_gqa_int_pack(
            k,
            v,
            kv_cache,
            slots,
            layout,
            tokens_per_cta=tokens_per_cta,
            strided32_lanes=strided32_lanes,
        )
    _, args, _ = _gqa_pack_launch(
        k,
        v,
        kv_cache,
        slots,
        layout,
        tokens_per_cta=tokens_per_cta,
        strided32_lanes=strided32_lanes,
    )
    run_compiled(compiled, args)


def _gqa_unpack_signature(
    device_idx: int, layout: GqaRecordLayout, slot_dtype: torch.dtype
) -> tuple:
    return (
        "gqa_unpack",
        int(device_idx),
        layout.kv_heads,
        layout.k_dim,
        layout.v_dim,
        layout.k_fmt,
        layout.v_fmt,
        slot_dtype,
    )


def _gqa_unpack_launch(
    kv_cache: torch.Tensor,
    slots: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor | None,
    layout: GqaRecordLayout,
):
    if (
        k_out.dtype != torch.bfloat16
        or k_out.ndim != 3
        or k_out.shape != (slots.shape[0], layout.kv_heads, layout.k_dim)
        or not k_out.is_contiguous()
    ):
        raise ValueError(
            f"k_out must be contiguous BF16 [{slots.shape[0]}, {layout.kv_heads}, {layout.k_dim}]"
        )
    _validate_aligned_bf16(k_out, "k_out")
    _validate_slots(slots)
    if layout.v_dim > 0:
        if (
            v_out is None
            or v_out.dtype != torch.bfloat16
            or v_out.ndim != 3
            or v_out.shape != (slots.shape[0], layout.kv_heads, layout.v_dim)
            or not v_out.is_contiguous()
        ):
            raise ValueError(
                f"v_out must be contiguous BF16 [{slots.shape[0]}, {layout.kv_heads}, {layout.v_dim}]"
            )
        _validate_aligned_bf16(v_out, "v_out")
        v_ptr_tensor = _byte_base_pointer(v_out)
        v_row_stride_bytes = int(v_out.stride(0)) * 2
    else:
        v_ptr_tensor = _byte_base_pointer(k_out)
        v_row_stride_bytes = 0

    page_size, page_stride_bytes, slot_capacity = _validate_gqa_cache_pool(kv_cache, layout)
    kernel = _GqaIntUnpackKernel(layout)
    args = (
        _to_cute_1d(_byte_base_pointer(kv_cache), cutlass.Uint8, align=16),
        _to_cute_1d(slots, _slot_cutlass_dtype(slots), align=8 if slots.dtype == torch.int64 else 4),
        _to_cute_1d(_byte_base_pointer(k_out), cutlass.Uint8, align=16),
        _to_cute_1d(v_ptr_tensor, cutlass.Uint8, align=16),
        Int64(int(k_out.stride(0)) * 2),
        Int64(v_row_stride_bytes),
        Int64(page_size),
        Int64(page_stride_bytes),
        Int64(slot_capacity),
        Int32(int(slots.shape[0])),
        current_cuda_stream(),
    )
    spec = KernelCompileSpec.from_fields(
        "attention.kv_int_quant.gqa_unpack",
        KV_INT_LAYOUT_VERSION,
        key_field("kv_heads", layout.kv_heads),
        key_field("k_dim", layout.k_dim),
        key_field("v_dim", layout.v_dim),
        key_field("k_fmt", layout.k_fmt),
        key_field("v_fmt", layout.v_fmt),
        key_field("slot_dtype", str(slots.dtype)),
    )
    return kernel, args, spec


def compile_gqa_int_unpack(
    kv_cache: torch.Tensor,
    slots: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor | None,
    layout: GqaRecordLayout,
) -> object:
    sig = _gqa_unpack_signature(_device_index(kv_cache), layout, slots.dtype)
    with _LOCK:
        compiled = _CACHE.get(sig)
    if compiled is None:
        kernel, args, spec = _gqa_unpack_launch(kv_cache, slots, k_out, v_out, layout)
        compiled = compile_cute(kernel, *args, compile_spec=spec)
        with _LOCK:
            _CACHE[sig] = compiled
    return compiled


def unpack_gqa_int_kv(
    kv_cache: torch.Tensor,
    slots: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor | None,
    layout: GqaRecordLayout,
) -> None:
    """Unpack paged uint8 GQA/SWA int records into BF16 K (+ optional V) tensors."""
    if int(slots.shape[0]) == 0:
        return
    sig = _gqa_unpack_signature(_device_index(kv_cache), layout, slots.dtype)
    with _LOCK:
        compiled = _CACHE.get(sig)
    if compiled is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "GQA int KV unpack compile miss during CUDA graph capture; "
                "precompile with compile_gqa_int_unpack before capture"
            )
        compiled = compile_gqa_int_unpack(kv_cache, slots, k_out, v_out, layout)
    _, args, _ = _gqa_unpack_launch(kv_cache, slots, k_out, v_out, layout)
    run_compiled(compiled, args)


def _validate_gqa_cache_pool(
    kv_cache: torch.Tensor, layout: GqaRecordLayout
) -> tuple[int, int, int]:
    """Validate 3D paged uint8 GQA cache, enforcing BMS page geometry when ``i4m`` is active."""
    page_size, page_stride_bytes, slot_capacity = _validate_cache_pool(
        kv_cache, layout.record_bytes
    )
    hdr = sealkv_i4_gqa_header_layout(layout)
    if hdr.header_bytes > 0:
        page_layout = bms_page_layout(layout.record_bytes, hdr.header_bytes, page_rows=page_size)
        if page_stride_bytes < page_layout.page_stride_bytes:
            raise ValueError(
                f"BMS kv_cache page stride ({page_stride_bytes}) must be >= "
                f"{page_layout.page_stride_bytes} (page_rows={page_size}, "
                f"record_bytes={layout.record_bytes}, header_bytes={hdr.header_bytes})"
            )
    return page_size, page_stride_bytes, slot_capacity


def allocate_bms_kv_cache(
    num_pages: int,
    page_layout: BmsPageLayout,
    *,
    device: torch.device | str,
    fill: int | None = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate a paged BMS KV buffer ``[num_pages, page_stride_bytes]`` and return
    ``(raw_pages, kv_cache_view)`` where ``kv_cache_view`` has shape
    ``[num_pages, page_rows, record_bytes]`` and ``stride(0) == page_stride_bytes``."""
    raw = torch.empty(
        (int(num_pages), page_layout.page_stride_bytes), dtype=torch.uint8, device=device
    )
    if fill is not None:
        raw.fill_(int(fill))
    view = torch.as_strided(
        raw,
        size=(int(num_pages), page_layout.page_rows, page_layout.record_bytes),
        stride=(page_layout.page_stride_bytes, page_layout.record_bytes, 1),
    )
    return raw, view


def _gqa_bms_open_pack_signature(
    device_idx: int,
    layout: GqaRecordLayout,
    slot_dtype: torch.dtype,
    staging_slot_dtype: torch.dtype,
    tokens_per_cta: int,
    strided32_lanes: bool,
) -> tuple:
    return (
        "gqa_bms_open_pack",
        int(device_idx),
        layout.kv_heads,
        layout.k_dim,
        layout.v_dim,
        layout.k_fmt,
        layout.v_fmt,
        slot_dtype,
        staging_slot_dtype,
        int(tokens_per_cta),
        bool(strided32_lanes),
    )


def _gqa_bms_open_pack_launch(
    k: torch.Tensor,
    v: torch.Tensor | None,
    kv_cache: torch.Tensor,
    staging: torch.Tensor,
    slots: torch.Tensor,
    staging_slots: torch.Tensor,
    layout: GqaRecordLayout,
    *,
    tokens_per_cta: int,
    strided32_lanes: bool,
):
    if (
        k.dtype != torch.bfloat16
        or k.ndim != 3
        or k.shape[1:] != (layout.kv_heads, layout.k_dim)
        or not k.is_contiguous()
    ):
        raise ValueError(
            f"k must be contiguous BF16 [tokens, {layout.kv_heads}, {layout.k_dim}]"
        )
    _validate_aligned_bf16(k, "k")
    _validate_slots(slots, k.shape[0])
    _validate_slots(staging_slots, k.shape[0])
    if layout.v_dim > 0:
        if (
            v is None
            or v.dtype != torch.bfloat16
            or v.ndim != 3
            or v.shape != (k.shape[0], layout.kv_heads, layout.v_dim)
            or not v.is_contiguous()
        ):
            raise ValueError(
                f"v must be contiguous BF16 [{k.shape[0]}, {layout.kv_heads}, {layout.v_dim}]"
            )
        _validate_aligned_bf16(v, "v")
        v_ptr_tensor = _byte_base_pointer(v)
        v_row_stride_bytes = int(v.stride(0)) * 2
    else:
        v_ptr_tensor = _byte_base_pointer(k)
        v_row_stride_bytes = 0

    kernel = _GqaBmsOpenPackKernel(
        layout, tokens_per_cta=tokens_per_cta, strided32_lanes=strided32_lanes
    )
    expected_channels = kernel.stage_row_bytes // 2
    if (
        staging.dtype != torch.bfloat16
        or staging.ndim != 3
        or staging.shape[1:] != (KV_BMS_SEAL_ROWS, expected_channels)
        or staging.stride(2) != 1
    ):
        raise ValueError(
            f"staging must be BF16 [num_slots, {KV_BMS_SEAL_ROWS}, {expected_channels}] "
            f"contiguous in last dim, got {staging.dtype} {tuple(staging.shape)}"
        )
    _validate_aligned_bf16(staging, "staging")
    if (int(staging.stride(1)) * 2) % KV_RECORD_ALIGN != 0:
        raise ValueError("staging row byte stride must be 16-byte aligned")

    page_size, page_stride_bytes, slot_capacity = _validate_gqa_cache_pool(kv_cache, layout)
    args = (
        _to_cute_1d(_byte_base_pointer(k), cutlass.Uint8, align=16),
        _to_cute_1d(v_ptr_tensor, cutlass.Uint8, align=16),
        _to_cute_1d(_byte_base_pointer(kv_cache), cutlass.Uint8, align=16),
        _to_cute_1d(_byte_base_pointer(staging), cutlass.Uint8, align=16),
        _to_cute_1d(slots, _slot_cutlass_dtype(slots), align=8 if slots.dtype == torch.int64 else 4),
        _to_cute_1d(
            staging_slots,
            _slot_cutlass_dtype(staging_slots),
            align=8 if staging_slots.dtype == torch.int64 else 4,
        ),
        Int64(int(k.stride(0)) * 2),
        Int64(v_row_stride_bytes),
        Int64(int(staging.stride(0)) * 2),
        Int64(int(staging.stride(1)) * 2),
        Int64(page_size),
        Int64(page_stride_bytes),
        Int64(slot_capacity),
        Int32(int(slots.shape[0])),
        current_cuda_stream(),
    )
    spec = KernelCompileSpec.from_fields(
        "attention.kv_int_quant.gqa_bms_open_pack",
        KV_BMS_PAGE_VERSION,
        key_field("kv_heads", layout.kv_heads),
        key_field("k_dim", layout.k_dim),
        key_field("v_dim", layout.v_dim),
        key_field("k_fmt", layout.k_fmt),
        key_field("v_fmt", layout.v_fmt),
        key_field("slot_dtype", str(slots.dtype)),
        key_field("staging_slot_dtype", str(staging_slots.dtype)),
        key_field("tokens_per_cta", int(tokens_per_cta)),
        key_field("strided32_lanes", bool(strided32_lanes)),
    )
    return kernel, args, spec


def compile_gqa_bms_open_pack(
    k: torch.Tensor,
    v: torch.Tensor | None,
    kv_cache: torch.Tensor,
    staging: torch.Tensor,
    slots: torch.Tensor,
    staging_slots: torch.Tensor,
    layout: GqaRecordLayout,
    *,
    tokens_per_cta: int = 1,
    strided32_lanes: bool = False,
) -> object:
    sig = _gqa_bms_open_pack_signature(
        _device_index(k), layout, slots.dtype, staging_slots.dtype, tokens_per_cta, strided32_lanes
    )
    with _LOCK:
        compiled = _CACHE.get(sig)
    if compiled is None:
        kernel, args, spec = _gqa_bms_open_pack_launch(
            k,
            v,
            kv_cache,
            staging,
            slots,
            staging_slots,
            layout,
            tokens_per_cta=tokens_per_cta,
            strided32_lanes=strided32_lanes,
        )
        compiled = compile_cute(kernel, *args, compile_spec=spec)
        with _LOCK:
            _CACHE[sig] = compiled
    return compiled


def pack_gqa_bms_open_kv(
    k: torch.Tensor,
    v: torch.Tensor | None,
    kv_cache: torch.Tensor,
    staging: torch.Tensor,
    slots: torch.Tensor,
    staging_slots: torch.Tensor,
    layout: GqaRecordLayout,
    *,
    tokens_per_cta: int = 1,
    strided32_lanes: bool = False,
) -> None:
    """Write open-page GQA BMS records (zeroing headers on row 0) and stage BF16 BMS channels."""
    if int(slots.shape[0]) == 0:
        return
    sig = _gqa_bms_open_pack_signature(
        _device_index(k), layout, slots.dtype, staging_slots.dtype, tokens_per_cta, strided32_lanes
    )
    with _LOCK:
        compiled = _CACHE.get(sig)
    if compiled is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "GQA BMS open-page pack compile miss during CUDA graph capture; "
                "precompile with compile_gqa_bms_open_pack before capture"
            )
        compiled = compile_gqa_bms_open_pack(
            k,
            v,
            kv_cache,
            staging,
            slots,
            staging_slots,
            layout,
            tokens_per_cta=tokens_per_cta,
            strided32_lanes=strided32_lanes,
        )
    _, args, _ = _gqa_bms_open_pack_launch(
        k,
        v,
        kv_cache,
        staging,
        slots,
        staging_slots,
        layout,
        tokens_per_cta=tokens_per_cta,
        strided32_lanes=strided32_lanes,
    )
    run_compiled(compiled, args)


def _gqa_bms_seal_signature(
    device_idx: int,
    layout: GqaRecordLayout,
    *,
    from_staging: bool,
    src_idx_dtype: torch.dtype,
    page_dtype: torch.dtype,
    row_offset_dtype: torch.dtype | None,
) -> tuple:
    return (
        "gqa_bms_seal",
        int(device_idx),
        layout.kv_heads,
        layout.k_dim,
        layout.v_dim,
        layout.k_fmt,
        layout.v_fmt,
        bool(from_staging),
        src_idx_dtype,
        page_dtype,
        row_offset_dtype,
    )


def _gqa_bms_seal_staging_launch(
    staging: torch.Tensor,
    kv_cache: torch.Tensor,
    seal_slots: torch.Tensor,
    seal_pages: torch.Tensor,
    layout: GqaRecordLayout,
    *,
    seal_row_offsets: torch.Tensor | None = None,
):
    kernel = _GqaBmsSealKernel(
        layout, from_staging=True, has_row_offsets=seal_row_offsets is not None
    )
    expected_channels = (
        (layout.kv_heads * layout.k_dim if kernel.k_is_bms else 0)
        + (layout.kv_heads * layout.v_dim if kernel.v_is_bms else 0)
    )
    if (
        staging.dtype != torch.bfloat16
        or staging.ndim != 3
        or staging.shape[1:] != (KV_BMS_SEAL_ROWS, expected_channels)
        or staging.stride(2) != 1
    ):
        raise ValueError(
            f"staging must be BF16 [num_slots, {KV_BMS_SEAL_ROWS}, {expected_channels}] "
            f"contiguous in last dim, got {staging.dtype} {tuple(staging.shape)}"
        )
    _validate_aligned_bf16(staging, "staging")
    _validate_slots(seal_slots)
    _validate_slots(seal_pages, seal_slots.shape[0])
    if seal_row_offsets is not None:
        _validate_slots(seal_row_offsets, seal_slots.shape[0])
        row_off_tensor = seal_row_offsets
    else:
        row_off_tensor = seal_slots

    page_size, page_stride_bytes, _ = _validate_gqa_cache_pool(kv_cache, layout)
    num_pages = int(kv_cache.shape[0])
    args = (
        _to_cute_1d(_byte_base_pointer(staging), cutlass.Uint8, align=16),
        _to_cute_1d(_byte_base_pointer(staging), cutlass.Uint8, align=16),
        _to_cute_1d(_byte_base_pointer(kv_cache), cutlass.Uint8, align=16),
        _to_cute_1d(
            seal_slots,
            _slot_cutlass_dtype(seal_slots),
            align=8 if seal_slots.dtype == torch.int64 else 4,
        ),
        _to_cute_1d(
            seal_pages,
            _slot_cutlass_dtype(seal_pages),
            align=8 if seal_pages.dtype == torch.int64 else 4,
        ),
        _to_cute_1d(
            row_off_tensor,
            _slot_cutlass_dtype(row_off_tensor),
            align=8 if row_off_tensor.dtype == torch.int64 else 4,
        ),
        Int64(int(staging.stride(0)) * 2),
        Int64(int(staging.stride(1)) * 2),
        Int64(int(staging.stride(1)) * 2),
        Int64(page_size),
        Int64(page_stride_bytes),
        Int64(num_pages),
        Int32(int(seal_slots.shape[0])),
        current_cuda_stream(),
    )
    spec = KernelCompileSpec.from_fields(
        "attention.kv_int_quant.gqa_bms_seal_staging",
        KV_BMS_PAGE_VERSION,
        key_field("kv_heads", layout.kv_heads),
        key_field("k_dim", layout.k_dim),
        key_field("v_dim", layout.v_dim),
        key_field("k_fmt", layout.k_fmt),
        key_field("v_fmt", layout.v_fmt),
        key_field("src_idx_dtype", str(seal_slots.dtype)),
        key_field("page_dtype", str(seal_pages.dtype)),
        key_field(
            "row_offset_dtype",
            str(seal_row_offsets.dtype) if seal_row_offsets is not None else "none",
        ),
    )
    return kernel, args, spec


def compile_gqa_bms_seal(
    staging: torch.Tensor,
    kv_cache: torch.Tensor,
    seal_slots: torch.Tensor,
    seal_pages: torch.Tensor,
    layout: GqaRecordLayout,
    *,
    seal_row_offsets: torch.Tensor | None = None,
) -> object:
    sig = _gqa_bms_seal_signature(
        _device_index(staging),
        layout,
        from_staging=True,
        src_idx_dtype=seal_slots.dtype,
        page_dtype=seal_pages.dtype,
        row_offset_dtype=None if seal_row_offsets is None else seal_row_offsets.dtype,
    )
    with _LOCK:
        compiled = _CACHE.get(sig)
    if compiled is None:
        kernel, args, spec = _gqa_bms_seal_staging_launch(
            staging,
            kv_cache,
            seal_slots,
            seal_pages,
            layout,
            seal_row_offsets=seal_row_offsets,
        )
        compiled = compile_cute(kernel, *args, compile_spec=spec)
        with _LOCK:
            _CACHE[sig] = compiled
    return compiled


def seal_gqa_bms_pages(
    staging: torch.Tensor,
    kv_cache: torch.Tensor,
    seal_slots: torch.Tensor,
    seal_pages: torch.Tensor,
    layout: GqaRecordLayout,
    *,
    seal_row_offsets: torch.Tensor | None = None,
) -> None:
    """Seal 64-token GQA BMS pages from open-page BF16 staging ``[num_slots, 64, C]``."""
    if int(seal_slots.shape[0]) == 0:
        return
    sig = _gqa_bms_seal_signature(
        _device_index(staging),
        layout,
        from_staging=True,
        src_idx_dtype=seal_slots.dtype,
        page_dtype=seal_pages.dtype,
        row_offset_dtype=None if seal_row_offsets is None else seal_row_offsets.dtype,
    )
    with _LOCK:
        compiled = _CACHE.get(sig)
    if compiled is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "GQA BMS seal compile miss during CUDA graph capture; "
                "precompile with compile_gqa_bms_seal before capture"
            )
        compiled = compile_gqa_bms_seal(
            staging,
            kv_cache,
            seal_slots,
            seal_pages,
            layout,
            seal_row_offsets=seal_row_offsets,
        )
    _, args, _ = _gqa_bms_seal_staging_launch(
        staging,
        kv_cache,
        seal_slots,
        seal_pages,
        layout,
        seal_row_offsets=seal_row_offsets,
    )
    run_compiled(compiled, args)


def _gqa_bms_seal_direct_launch(
    k: torch.Tensor | None,
    v: torch.Tensor | None,
    kv_cache: torch.Tensor,
    seal_token_starts: torch.Tensor,
    seal_pages: torch.Tensor,
    layout: GqaRecordLayout,
    *,
    seal_row_offsets: torch.Tensor | None = None,
):
    kernel = _GqaBmsSealKernel(
        layout, from_staging=False, has_row_offsets=seal_row_offsets is not None
    )
    if kernel.k_is_bms:
        if (
            k is None
            or k.dtype != torch.bfloat16
            or k.ndim != 3
            or k.shape[1:] != (layout.kv_heads, layout.k_dim)
            or not k.is_contiguous()
        ):
            raise ValueError(
                f"k must be contiguous BF16 [tokens, {layout.kv_heads}, {layout.k_dim}]"
            )
        _validate_aligned_bf16(k, "k")
    if kernel.v_is_bms:
        if (
            v is None
            or v.dtype != torch.bfloat16
            or v.ndim != 3
            or v.shape[1:] != (layout.kv_heads, layout.v_dim)
            or not v.is_contiguous()
        ):
            raise ValueError(
                f"v must be contiguous BF16 [tokens, {layout.kv_heads}, {layout.v_dim}]"
            )
        _validate_aligned_bf16(v, "v")
    anchor = k if k is not None else v
    assert anchor is not None
    k_ptr_tensor = _byte_base_pointer(k if k is not None else anchor)
    v_ptr_tensor = _byte_base_pointer(v if v is not None else anchor)
    k_row_stride_bytes = int(k.stride(0)) * 2 if k is not None else 0
    v_row_stride_bytes = int(v.stride(0)) * 2 if v is not None else 0

    _validate_slots(seal_token_starts)
    _validate_slots(seal_pages, seal_token_starts.shape[0])
    if seal_row_offsets is not None:
        _validate_slots(seal_row_offsets, seal_token_starts.shape[0])
        row_off_tensor = seal_row_offsets
    else:
        row_off_tensor = seal_token_starts

    page_size, page_stride_bytes, _ = _validate_gqa_cache_pool(kv_cache, layout)
    num_pages = int(kv_cache.shape[0])
    args = (
        _to_cute_1d(k_ptr_tensor, cutlass.Uint8, align=16),
        _to_cute_1d(v_ptr_tensor, cutlass.Uint8, align=16),
        _to_cute_1d(_byte_base_pointer(kv_cache), cutlass.Uint8, align=16),
        _to_cute_1d(
            seal_token_starts,
            _slot_cutlass_dtype(seal_token_starts),
            align=8 if seal_token_starts.dtype == torch.int64 else 4,
        ),
        _to_cute_1d(
            seal_pages,
            _slot_cutlass_dtype(seal_pages),
            align=8 if seal_pages.dtype == torch.int64 else 4,
        ),
        _to_cute_1d(
            row_off_tensor,
            _slot_cutlass_dtype(row_off_tensor),
            align=8 if row_off_tensor.dtype == torch.int64 else 4,
        ),
        Int64(0),
        Int64(k_row_stride_bytes),
        Int64(v_row_stride_bytes),
        Int64(page_size),
        Int64(page_stride_bytes),
        Int64(num_pages),
        Int32(int(seal_token_starts.shape[0])),
        current_cuda_stream(),
    )
    spec = KernelCompileSpec.from_fields(
        "attention.kv_int_quant.gqa_bms_seal_direct",
        KV_BMS_PAGE_VERSION,
        key_field("kv_heads", layout.kv_heads),
        key_field("k_dim", layout.k_dim),
        key_field("v_dim", layout.v_dim),
        key_field("k_fmt", layout.k_fmt),
        key_field("v_fmt", layout.v_fmt),
        key_field("src_idx_dtype", str(seal_token_starts.dtype)),
        key_field("page_dtype", str(seal_pages.dtype)),
        key_field(
            "row_offset_dtype",
            str(seal_row_offsets.dtype) if seal_row_offsets is not None else "none",
        ),
    )
    return kernel, args, spec


def compile_gqa_bms_seal_from_kv(
    k: torch.Tensor | None,
    v: torch.Tensor | None,
    kv_cache: torch.Tensor,
    seal_token_starts: torch.Tensor,
    seal_pages: torch.Tensor,
    layout: GqaRecordLayout,
    *,
    seal_row_offsets: torch.Tensor | None = None,
) -> object:
    anchor = k if k is not None else v
    if anchor is None:
        raise ValueError("at least one of k or v must be provided")
    sig = _gqa_bms_seal_signature(
        _device_index(anchor),
        layout,
        from_staging=False,
        src_idx_dtype=seal_token_starts.dtype,
        page_dtype=seal_pages.dtype,
        row_offset_dtype=None if seal_row_offsets is None else seal_row_offsets.dtype,
    )
    with _LOCK:
        compiled = _CACHE.get(sig)
    if compiled is None:
        kernel, args, spec = _gqa_bms_seal_direct_launch(
            k,
            v,
            kv_cache,
            seal_token_starts,
            seal_pages,
            layout,
            seal_row_offsets=seal_row_offsets,
        )
        compiled = compile_cute(kernel, *args, compile_spec=spec)
        with _LOCK:
            _CACHE[sig] = compiled
    return compiled


def seal_gqa_bms_pages_from_kv(
    k: torch.Tensor | None,
    v: torch.Tensor | None,
    kv_cache: torch.Tensor,
    seal_token_starts: torch.Tensor,
    seal_pages: torch.Tensor,
    layout: GqaRecordLayout,
    *,
    seal_row_offsets: torch.Tensor | None = None,
) -> None:
    """Seal 64-token GQA BMS pages directly from prefill BF16 ``k``/``v`` rows (byte-identical to staging seal)."""
    if int(seal_token_starts.shape[0]) == 0:
        return
    anchor = k if k is not None else v
    if anchor is None:
        raise ValueError("at least one of k or v must be provided")
    sig = _gqa_bms_seal_signature(
        _device_index(anchor),
        layout,
        from_staging=False,
        src_idx_dtype=seal_token_starts.dtype,
        page_dtype=seal_pages.dtype,
        row_offset_dtype=None if seal_row_offsets is None else seal_row_offsets.dtype,
    )
    with _LOCK:
        compiled = _CACHE.get(sig)
    if compiled is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "GQA BMS direct seal compile miss during CUDA graph capture; "
                "precompile with compile_gqa_bms_seal_from_kv before capture"
            )
        compiled = compile_gqa_bms_seal_from_kv(
            k,
            v,
            kv_cache,
            seal_token_starts,
            seal_pages,
            layout,
            seal_row_offsets=seal_row_offsets,
        )
    _, args, _ = _gqa_bms_seal_direct_launch(
        k,
        v,
        kv_cache,
        seal_token_starts,
        seal_pages,
        layout,
        seal_row_offsets=seal_row_offsets,
    )
    run_compiled(compiled, args)


# =============================================================================
# Bit-Exact Pure-Torch Reference Oracle
# =============================================================================


def sanitize_f32_for_kv_quant_torch(x: torch.Tensor) -> torch.Tensor:
    """Exact Torch mirror of ``sanitize_f32_for_kv_quant``."""
    xf = x.to(torch.float32)
    xf = torch.where(torch.isnan(xf), torch.zeros_like(xf), xf)
    xf = torch.where(xf == 0.0, torch.zeros_like(xf), xf)
    return xf.clamp(-KV_INT_MAX_ABS_INPUT, KV_INT_MAX_ABS_INPUT)


def fma_rn_f32_torch(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Bit-exact IEEE-754 ``fma.rn.f32(a, b, c)`` via Boldo-Melquiond round-to-odd in FP64."""
    ad = a.to(torch.float64)
    bd = b.to(torch.float64)
    cd = c.to(torch.float64)
    # 24-bit * 24-bit = 48-bit <= 53-bit: product is 100% exact in FP64.
    p = ad * bd
    # Exact TwoSum of p and cd in FP64.
    s = p + cd
    v = s - p
    err = (p - (s - v)) + (cd - v)
    # Boldo-Melquiond round-to-odd: whenever err != 0 and s has even FP64 LSB
    # (which covers every normal and subnormal FP32 midpoint), nudge by 1 FP64 ULP
    # toward the exact sum so converting to FP32 has zero double-rounding error.
    s_bits = s.view(torch.int64)
    needs_nudge = torch.isfinite(s) & (err != 0.0) & ((s_bits & 1) == 0)
    if bool(needs_nudge.any().item()):
        nudge = torch.where(
            (err > 0.0) == (s >= 0.0),
            torch.ones_like(s_bits),
            -torch.ones_like(s_bits),
        )
        s_bits = torch.where(needs_nudge, s_bits + nudge, s_bits)
        s = s_bits.view(torch.float64)
    return s.to(torch.float32)


def _div_rn_f32_torch(num: torch.Tensor, denom: float) -> torch.Tensor:
    """Exact IEEE-754 ``div.rn.f32`` against a scalar denominator.

    PyTorch's CUDA ``tensor / float_scalar`` kernel lowers scalar division to
    ``tensor * float32(1.0 / scalar)``, which can differ by 1 ULP from true
    IEEE ``div.rn.f32`` (e.g., ``30.5 / 255.0``). Dividing by a ``float32``
    tensor forces true IEEE division on both CPU and CUDA.
    """
    return torch.div(num, torch.tensor(float(denom), dtype=torch.float32, device=num.device))


def f32_to_fp16_rp_torch(x: torch.Tensor) -> torch.Tensor:
    """Bit-exact IEEE-754 round-toward-+inf (``cvt.rp.f16.f32``) for finite ``x in [0, 65504.0]``.

    Steps up by 1 FP16 ULP whenever round-to-nearest lands strictly below ``x``,
    guaranteeing ``scale_fp16 >= x`` without ever overflowing ``65504.0`` to ``+inf``.
    """
    f16_rn = x.to(torch.float16)
    u16 = f16_rn.view(torch.uint16).to(torch.int32)
    needs_up = (f16_rn.to(torch.float32) < x) & (u16 < 0x7BFF)
    return torch.where(needs_up, u16 + 1, u16).to(torch.uint16).view(torch.float16)


def quantize_group64_asym_torch(
    x: torch.Tensor, *, bits: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-exact Torch oracle for asymmetric per-64 ``i8``/``i4`` quantization.

    Returns ``(codes_u8 [..., G, 64], scale_f16 [..., G], zp_u8 [..., G])``.
    """
    if bits not in (4, 8):
        raise ValueError(f"bits must be 4 or 8, got {bits}")
    qmax = (1 << bits) - 1
    xf = sanitize_f32_for_kv_quant_torch(x)
    d = xf.shape[-1]
    if d % KV_INT_GROUP_SIZE != 0:
        raise ValueError(f"last dim {d} must be divisible by {KV_INT_GROUP_SIZE}")
    grouped = xf.reshape(*xf.shape[:-1], d // KV_INT_GROUP_SIZE, KV_INT_GROUP_SIZE)

    lo = grouped.amin(dim=-1, keepdim=True).clamp_max(0.0)
    hi = grouped.amax(dim=-1, keepdim=True).clamp_min(0.0)
    span = hi - lo
    nonzero = span > 0.0

    raw_scale = _div_rn_f32_torch(span, float(qmax))
    clamped_scale = raw_scale.clamp(KV_FP16_MIN_SUBNORMAL, KV_FP16_MAX)
    scale_f16 = torch.where(
        nonzero,
        f32_to_fp16_rp_torch(clamped_scale),
        torch.zeros_like(clamped_scale, dtype=torch.float16),
    )
    scale = scale_f16.to(torch.float32)
    safe_scale = torch.where(nonzero, scale, torch.ones_like(scale))

    zp_f = ((0.0 - lo) / safe_scale).clamp(0.0, float(qmax))
    zp_i = torch.where(nonzero, torch.round(zp_f).to(torch.int32), torch.zeros_like(zp_f, dtype=torch.int32))

    q_f = (grouped / safe_scale).clamp(-float(qmax), float(qmax))
    q_i = torch.where(
        nonzero,
        (torch.round(q_f).to(torch.int32) + zp_i).clamp(0, qmax),
        torch.zeros_like(grouped, dtype=torch.int32),
    )
    return q_i.to(torch.uint8), scale_f16.squeeze(-1), zp_i.squeeze(-1).to(torch.uint8)


def dequantize_group64_asym_torch(
    codes_u8: torch.Tensor, scale_f16: torch.Tensor, zp_u8: torch.Tensor
) -> torch.Tensor:
    """Bit-exact Torch oracle for asymmetric per-64 ``prmt``-widen unpack -> BF16."""
    q = codes_u8.to(torch.float32)
    z = zp_u8.to(torch.float32).unsqueeze(-1)
    s = scale_f16.to(torch.float32).unsqueeze(-1)
    deq = ((q - z) * s).to(torch.bfloat16)
    return deq.reshape(*codes_u8.shape[:-2], codes_u8.shape[-2] * codes_u8.shape[-1])


def quantize_group64_rope_i8_torch(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-exact Torch oracle for MLA RoPE 64-dim ``i8`` (FP32 scale + FP32 offset)."""
    xf = sanitize_f32_for_kv_quant_torch(x)
    if xf.shape[-1] != KV_INT_GROUP_SIZE:
        raise ValueError(f"MLA RoPE last dim must be {KV_INT_GROUP_SIZE}, got {xf.shape[-1]}")
    xmin = xf.amin(dim=-1, keepdim=True)
    xmax = xf.amax(dim=-1, keepdim=True)
    offset = xmin
    span = xmax - offset
    scale = torch.where(span > 0.0, _div_rn_f32_torch(span, 255.0), torch.zeros_like(span))
    active = scale > 0.0
    safe_scale = torch.where(active, scale, torch.ones_like(scale))
    q_f = ((xf - offset) / safe_scale).clamp(0.0, 255.0)
    q_u8 = torch.where(active, torch.round(q_f).to(torch.int32), torch.zeros_like(xf, dtype=torch.int32)).to(
        torch.uint8
    )
    return q_u8, scale.squeeze(-1), offset.squeeze(-1)


def dequantize_group64_rope_i8_torch(
    codes_u8: torch.Tensor, scale_f32: torch.Tensor, offset_f32: torch.Tensor
) -> torch.Tensor:
    """Bit-exact Torch oracle for MLA RoPE ``i8`` ``prmt``-widen unpack -> BF16."""
    q = codes_u8.to(torch.float32)
    s = scale_f32.to(torch.float32).unsqueeze(-1)
    o = offset_f32.to(torch.float32).unsqueeze(-1)
    return fma_rn_f32_torch(q, s, o).to(torch.bfloat16)


def _pack_u4_nibbles_torch(values_u8: torch.Tensor) -> torch.Tensor:
    """Pack low 4 bits of consecutive pairs along the last dim (zero-pads odd length)."""
    n = values_u8.shape[-1]
    if n % 2 != 0:
        pad = torch.zeros((*values_u8.shape[:-1], 1), dtype=torch.uint8, device=values_u8.device)
        values_u8 = torch.cat([values_u8, pad], dim=-1)
    pairs = values_u8.reshape(*values_u8.shape[:-1], values_u8.shape[-1] // 2, 2)
    return (pairs[..., 0] & 0xF) | ((pairs[..., 1] & 0xF) << 4)


def _unpack_u4_nibbles_torch(packed_u8: torch.Tensor, count: int) -> torch.Tensor:
    """Unpack ``count`` 4-bit unsigned codes from packed bytes along the last dim."""
    lo = packed_u8 & 0xF
    hi = (packed_u8 >> 4) & 0xF
    unpacked = torch.stack([lo, hi], dim=-1).reshape(*packed_u8.shape[:-1], packed_u8.shape[-1] * 2)
    return unpacked[..., :count]


def pack_mla_record_torch(
    latent: torch.Tensor, rope: torch.Tensor | None, layout: MlaRecordLayout
) -> torch.Tensor:
    """Bit-exact Torch reference packer returning ``uint8 [num_tokens, layout.record_bytes]``."""
    if layout.content_fmt not in ("i8", "i4", "i4m"):
        raise ValueError(f"pack_mla_record_torch supports i8/i4/i4m, got {layout.content_fmt!r}")
    num_tokens = latent.shape[0]
    out = torch.zeros((num_tokens, layout.record_bytes), dtype=torch.uint8, device=latent.device)
    bits = 8 if layout.content_fmt == "i8" else 4
    codes, scales_f16, zps_u8 = quantize_group64_asym_torch(latent, bits=bits)
    flat_codes = codes.reshape(num_tokens, layout.latent_dim)
    if bits == 8:
        out[:, layout.latent_payload_offset : layout.latent_payload_offset + layout.latent_payload_bytes] = flat_codes
        out[:, layout.latent_zps_offset : layout.latent_zps_offset + layout.latent_zps_bytes] = zps_u8
    else:
        out[:, layout.latent_payload_offset : layout.latent_payload_offset + layout.latent_payload_bytes] = (
            _pack_u4_nibbles_torch(flat_codes)
        )
        out[:, layout.latent_zps_offset : layout.latent_zps_offset + layout.latent_zps_bytes] = (
            _pack_u4_nibbles_torch(zps_u8)
        )
    out[:, layout.latent_scales_offset : layout.latent_scales_offset + layout.latent_scales_bytes] = (
        scales_f16.contiguous().view(torch.uint8).reshape(num_tokens, layout.latent_scales_bytes)
    )

    if layout.rope_fmt == "bf16":
        assert rope is not None
        out[:, layout.rope_payload_offset : layout.rope_payload_offset + layout.rope_payload_bytes] = (
            rope.to(torch.bfloat16).contiguous().view(torch.uint8).reshape(num_tokens, layout.rope_payload_bytes)
        )
    elif layout.rope_fmt == "i8":
        assert rope is not None
        r_codes, r_scale, r_offset = quantize_group64_rope_i8_torch(rope)
        out[:, layout.rope_payload_offset : layout.rope_payload_offset + layout.rope_payload_bytes] = r_codes
        r_meta = torch.stack([r_scale, r_offset], dim=-1).contiguous().view(torch.uint8)
        out[:, layout.rope_meta_offset : layout.rope_meta_offset + layout.rope_meta_bytes] = r_meta
    return out


def unpack_mla_record_torch(
    records: torch.Tensor, layout: MlaRecordLayout
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Bit-exact Torch reference unpacker returning ``(latent_bf16, rope_bf16 | None)``."""
    if layout.content_fmt not in ("i8", "i4", "i4m"):
        raise ValueError(f"unpack_mla_record_torch supports i8/i4/i4m, got {layout.content_fmt!r}")
    num_tokens = records.shape[0]
    raw_payload = records[
        :, layout.latent_payload_offset : layout.latent_payload_offset + layout.latent_payload_bytes
    ].contiguous()
    scales_f16 = (
        records[
            :, layout.latent_scales_offset : layout.latent_scales_offset + layout.latent_scales_bytes
        ]
        .contiguous()
        .view(torch.float16)
        .reshape(num_tokens, layout.latent_groups)
    )
    raw_zps = records[
        :, layout.latent_zps_offset : layout.latent_zps_offset + layout.latent_zps_bytes
    ].contiguous()
    if layout.content_fmt == "i8":
        codes = raw_payload.reshape(num_tokens, layout.latent_groups, KV_INT_GROUP_SIZE)
        zps = raw_zps.reshape(num_tokens, layout.latent_groups)
    else:
        codes = _unpack_u4_nibbles_torch(raw_payload, layout.latent_dim).reshape(
            num_tokens, layout.latent_groups, KV_INT_GROUP_SIZE
        )
        zps = _unpack_u4_nibbles_torch(raw_zps, layout.latent_groups)
    latent = dequantize_group64_asym_torch(codes, scales_f16, zps)

    rope: torch.Tensor | None = None
    if layout.rope_fmt == "bf16":
        rope = (
            records[:, layout.rope_payload_offset : layout.rope_payload_offset + layout.rope_payload_bytes]
            .contiguous()
            .view(torch.bfloat16)
            .reshape(num_tokens, layout.rope_dim)
        )
    elif layout.rope_fmt == "i8":
        r_codes = records[
            :, layout.rope_payload_offset : layout.rope_payload_offset + layout.rope_payload_bytes
        ].contiguous()
        r_meta = (
            records[:, layout.rope_meta_offset : layout.rope_meta_offset + layout.rope_meta_bytes]
            .contiguous()
            .view(torch.float32)
            .reshape(num_tokens, 2)
        )
        rope = dequantize_group64_rope_i8_torch(r_codes, r_meta[:, 0], r_meta[:, 1])
    return latent, rope


def _pack_gqa_plane_into_torch(
    tensor: torch.Tensor,
    out: torch.Tensor,
    *,
    fmt: str,
    kv_heads: int,
    head_dim: int,
    payload_offset: int,
    payload_bytes: int,
    scales_offset: int,
    scales_bytes: int,
    zps_offset: int,
    zps_bytes: int,
) -> None:
    num_tokens = tensor.shape[0]
    if fmt == "bf16":
        out[:, payload_offset : payload_offset + payload_bytes] = (
            tensor.to(torch.bfloat16).contiguous().view(torch.uint8).reshape(num_tokens, payload_bytes)
        )
        return
    bits = 8 if fmt == "i8" else 4
    codes, scales_f16, zps_u8 = quantize_group64_asym_torch(tensor, bits=bits)
    # codes: [T, H, G, 64], scales_f16: [T, H, G], zps_u8: [T, H, G]
    if bits == 8:
        out[:, payload_offset : payload_offset + payload_bytes] = codes.reshape(
            num_tokens, payload_bytes
        )
        out[:, zps_offset : zps_offset + zps_bytes] = zps_u8.reshape(num_tokens, zps_bytes)
    else:
        packed_codes = _pack_u4_nibbles_torch(codes.reshape(num_tokens, kv_heads, head_dim))
        out[:, payload_offset : payload_offset + payload_bytes] = packed_codes.reshape(
            num_tokens, payload_bytes
        )
        packed_zps = _pack_u4_nibbles_torch(zps_u8)
        out[:, zps_offset : zps_offset + zps_bytes] = packed_zps.reshape(num_tokens, zps_bytes)
    out[:, scales_offset : scales_offset + scales_bytes] = (
        scales_f16.contiguous().view(torch.uint8).reshape(num_tokens, scales_bytes)
    )


def _unpack_gqa_plane_from_torch(
    records: torch.Tensor,
    *,
    fmt: str,
    kv_heads: int,
    head_dim: int,
    groups_per_head: int,
    head_payload_bytes: int,
    payload_offset: int,
    payload_bytes: int,
    scales_offset: int,
    scales_bytes: int,
    zp_bytes_per_head: int,
    zps_offset: int,
    zps_bytes: int,
) -> torch.Tensor:
    num_tokens = records.shape[0]
    raw_payload = records[:, payload_offset : payload_offset + payload_bytes].contiguous()
    if fmt == "bf16":
        return raw_payload.view(torch.bfloat16).reshape(num_tokens, kv_heads, head_dim)
    scales_f16 = (
        records[:, scales_offset : scales_offset + scales_bytes]
        .contiguous()
        .view(torch.float16)
        .reshape(num_tokens, kv_heads, groups_per_head)
    )
    raw_zps = records[:, zps_offset : zps_offset + zps_bytes].contiguous().reshape(
        num_tokens, kv_heads, zp_bytes_per_head
    )
    if fmt == "i8":
        codes = raw_payload.reshape(num_tokens, kv_heads, groups_per_head, KV_INT_GROUP_SIZE)
        zps = raw_zps
    else:
        codes = _unpack_u4_nibbles_torch(
            raw_payload.reshape(num_tokens, kv_heads, head_payload_bytes), head_dim
        ).reshape(num_tokens, kv_heads, groups_per_head, KV_INT_GROUP_SIZE)
        zps = _unpack_u4_nibbles_torch(raw_zps, groups_per_head)
    return dequantize_group64_asym_torch(codes, scales_f16, zps)


def pack_gqa_record_torch(
    k: torch.Tensor, v: torch.Tensor | None, layout: GqaRecordLayout
) -> torch.Tensor:
    """Bit-exact Torch reference packer returning ``uint8 [num_tokens, layout.record_bytes]``."""
    num_tokens = k.shape[0]
    out = torch.zeros((num_tokens, layout.record_bytes), dtype=torch.uint8, device=k.device)
    _pack_gqa_plane_into_torch(
        k,
        out,
        fmt=layout.k_fmt,
        kv_heads=layout.kv_heads,
        head_dim=layout.k_dim,
        payload_offset=layout.k_payload_offset,
        payload_bytes=layout.k_payload_bytes,
        scales_offset=layout.k_scales_offset,
        scales_bytes=layout.k_scales_bytes,
        zps_offset=layout.k_zps_offset,
        zps_bytes=layout.k_zps_bytes,
    )
    if layout.v_dim > 0:
        assert v is not None
        _pack_gqa_plane_into_torch(
            v,
            out,
            fmt=layout.v_fmt,
            kv_heads=layout.kv_heads,
            head_dim=layout.v_dim,
            payload_offset=layout.v_payload_offset,
            payload_bytes=layout.v_payload_bytes,
            scales_offset=layout.v_scales_offset,
            scales_bytes=layout.v_scales_bytes,
            zps_offset=layout.v_zps_offset,
            zps_bytes=layout.v_zps_bytes,
        )
    return out


def unpack_gqa_record_torch(
    records: torch.Tensor, layout: GqaRecordLayout
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Bit-exact Torch reference unpacker returning ``(k_bf16, v_bf16 | None)``."""
    k = _unpack_gqa_plane_from_torch(
        records,
        fmt=layout.k_fmt,
        kv_heads=layout.kv_heads,
        head_dim=layout.k_dim,
        groups_per_head=layout.k_groups_per_head,
        head_payload_bytes=layout.k_head_payload_bytes,
        payload_offset=layout.k_payload_offset,
        payload_bytes=layout.k_payload_bytes,
        scales_offset=layout.k_scales_offset,
        scales_bytes=layout.k_scales_bytes,
        zp_bytes_per_head=layout.k_zp_bytes_per_head,
        zps_offset=layout.k_zps_offset,
        zps_bytes=layout.k_zps_bytes,
    )
    v: torch.Tensor | None = None
    if layout.v_dim > 0:
        v = _unpack_gqa_plane_from_torch(
            records,
            fmt=layout.v_fmt,
            kv_heads=layout.kv_heads,
            head_dim=layout.v_dim,
            groups_per_head=layout.v_groups_per_head,
            head_payload_bytes=layout.v_head_payload_bytes,
            payload_offset=layout.v_payload_offset,
            payload_bytes=layout.v_payload_bytes,
            scales_offset=layout.v_scales_offset,
            scales_bytes=layout.v_scales_bytes,
            zp_bytes_per_head=layout.v_zp_bytes_per_head,
            zps_offset=layout.v_zps_offset,
            zps_bytes=layout.v_zps_bytes,
        )
    return k, v


def bms_mean16_torch(x: torch.Tensor, *, dim: int = -3) -> torch.Tensor:
    """Bit-exact Torch mirror of :func:`bms_mean16_pairwise_f32` over 16 BF16-rounded rows.

    Sanitizes each input first (K1 rule), pre-scales by exact ``0.0625f`` (``2^-4``) to prevent
    ``±2^126`` FP32 overflow, and sums in exact balanced pairwise order ``(((y0+y1)+(y2+y3))+...)``.
    """
    dim = dim % x.ndim
    if x.shape[dim] != KV_BMS_BLOCK_ROWS:
        raise ValueError(
            f"bms_mean16_torch expects size {KV_BMS_BLOCK_ROWS} along dim {dim}, got {x.shape[dim]}"
        )
    xs = sanitize_f32_for_kv_quant_torch(x.to(torch.bfloat16))
    y = xs.movedim(dim, -1) * 0.0625
    s8 = y[..., 0::2] + y[..., 1::2]
    s4 = s8[..., 0::2] + s8[..., 1::2]
    s2 = s4[..., 0::2] + s4[..., 1::2]
    total = s2[..., 0] + s2[..., 1]
    return sanitize_f32_for_kv_quant_torch(total)


def quantize_sealkv_i4_header_torch(
    mu: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact Torch oracle for zero-is-zero symmetric two's-complement INT4 ``sealkv_i4`` header.

    Input ``mu`` has shape ``[..., D]`` (``D`` even, typically a multiple of 64).
    Returns ``(packed_u8 [..., D // 2], scale_f16 [...])`` where:
    - low nibble = even dim ``2k``, high nibble = odd dim ``2k+1``
    - stored nibble = ``q_signed & 0xF`` (``q_signed in [-7..+7]``, ``0 -> 0x0``)
    - all-zero input gives ``scale_f16 = +0.0``, ``packed_u8 = 0x00``.
    """
    if mu.shape[-1] <= 0 or mu.shape[-1] % 2 != 0:
        raise ValueError(f"sealkv_i4 last dim must be a positive even integer, got {mu.shape[-1]}")
    muf = sanitize_f32_for_kv_quant_torch(mu)
    max_abs = muf.abs().amax(dim=-1, keepdim=True)
    nonzero = max_abs > 0.0
    raw_scale = _div_rn_f32_torch(max_abs, float(KV_SEALKV_I4_QMAX))
    clamped_scale = raw_scale.clamp(KV_FP16_MIN_SUBNORMAL, KV_FP16_MAX)
    scale_f16 = torch.where(
        nonzero,
        f32_to_fp16_rp_torch(clamped_scale),
        torch.zeros_like(clamped_scale, dtype=torch.float16),
    )
    scale = scale_f16.to(torch.float32)
    safe_scale = torch.where(nonzero, scale, torch.ones_like(scale))
    qf = (muf / safe_scale).clamp(-float(KV_SEALKV_I4_QMAX), float(KV_SEALKV_I4_QMAX))
    q_signed = torch.where(
        nonzero,
        torch.round(qf).to(torch.int32),
        torch.zeros_like(muf, dtype=torch.int32),
    )
    nibbles_u8 = (q_signed & 0xF).to(torch.uint8)
    packed_u8 = _pack_u4_nibbles_torch(nibbles_u8)
    return packed_u8, scale_f16.squeeze(-1)


def dequantize_sealkv_i4_header_torch(
    packed_u8: torch.Tensor, scale_f16: torch.Tensor
) -> torch.Tensor:
    """Bit-exact Torch oracle decoding ``sealkv_i4`` ``(packed_u8 [..., D // 2], scale_f16 [...])`` -> FP32 ``[..., D]``."""
    d = packed_u8.shape[-1] * 2
    nibbles = _unpack_u4_nibbles_torch(packed_u8, d)
    q_signed = ((nibbles ^ 8).to(torch.int32) - 8).to(torch.float32)
    scale = scale_f16.to(torch.float32).unsqueeze(-1)
    return q_signed * scale


def pack_sealkv_i4_plane_torch(
    mu: torch.Tensor, plane_layout: SealkvI4PlaneLayout
) -> torch.Tensor:
    """Pack ``mu [..., kv_heads, head_dim]`` into 16 B-aligned ``uint8 [..., plane_layout.header_bytes]``."""
    if mu.shape[-2:] != (plane_layout.kv_heads, plane_layout.head_dim):
        raise ValueError(
            f"mu trailing shape must be {(plane_layout.kv_heads, plane_layout.head_dim)}, got {tuple(mu.shape[-2:])}"
        )
    prefix = mu.shape[:-2]
    out = torch.zeros((*prefix, plane_layout.header_bytes), dtype=torch.uint8, device=mu.device)
    packed_u8, scale_f16 = quantize_sealkv_i4_header_torch(mu)
    out[..., plane_layout.payload_offset : plane_layout.payload_offset + plane_layout.payload_bytes] = (
        packed_u8.reshape(*prefix, plane_layout.payload_bytes)
    )
    out[..., plane_layout.scales_offset : plane_layout.scales_offset + plane_layout.scales_bytes] = (
        scale_f16.contiguous().view(torch.uint8).reshape(*prefix, plane_layout.scales_bytes)
    )
    return out


def unpack_sealkv_i4_plane_torch(
    header_bytes: torch.Tensor, plane_layout: SealkvI4PlaneLayout
) -> torch.Tensor:
    """Unpack ``uint8 [..., plane_layout.header_bytes]`` into exact FP32 ``mu_hat [..., kv_heads, head_dim]``."""
    if header_bytes.shape[-1] != plane_layout.header_bytes:
        raise ValueError(
            f"header_bytes last dim must be {plane_layout.header_bytes}, got {header_bytes.shape[-1]}"
        )
    prefix = header_bytes.shape[:-1]
    packed_u8 = (
        header_bytes[
            ..., plane_layout.payload_offset : plane_layout.payload_offset + plane_layout.payload_bytes
        ]
        .contiguous()
        .reshape(*prefix, plane_layout.kv_heads, plane_layout.head_payload_bytes)
    )
    scale_f16 = (
        header_bytes[
            ..., plane_layout.scales_offset : plane_layout.scales_offset + plane_layout.scales_bytes
        ]
        .contiguous()
        .view(torch.float16)
        .reshape(*prefix, plane_layout.kv_heads)
    )
    return dequantize_sealkv_i4_header_torch(packed_u8, scale_f16)


def _dequantize_group64_asym_fma_mu_torch(
    codes_u8: torch.Tensor,
    scale_f16: torch.Tensor,
    zp_u8: torch.Tensor,
    mu_hat_f32: torch.Tensor,
) -> torch.Tensor:
    """Bit-exact Torch oracle for BMS widen-FMA: ``bf16(fma.rn.f32(q - zp, s, mu_hat_f32))``."""
    q = codes_u8.to(torch.float32)
    z = zp_u8.to(torch.float32).unsqueeze(-1)
    s = scale_f16.to(torch.float32).unsqueeze(-1)
    mu = mu_hat_f32.reshape(q.shape)
    return fma_rn_f32_torch(q - z, s, mu).to(torch.bfloat16).reshape(
        *codes_u8.shape[:-2], codes_u8.shape[-2] * codes_u8.shape[-1]
    )


def seal_gqa_bms_page_torch(
    k: torch.Tensor,
    v: torch.Tensor | None,
    layout: GqaRecordLayout,
    *,
    page_rows: int = KV_BMS_SEAL_ROWS,
) -> torch.Tensor:
    """Bit-exact Torch oracle sealing one GQA BMS page (``page_rows`` BF16 rows -> ``uint8 [page_stride_bytes]``).

    For ``i4m`` planes: computes exact balanced pairwise tree 16-token means, encodes 16-B aligned
    ``sealkv_i4`` headers, subtracts ``mu_hat_f32`` from sanitized BF16 inputs via exact FP32
    ``sub.rn.f32``, and quantizes residuals into unchanged K1 v1 ``i4`` token records.
    Non-BMS planes (e.g., K in ``i8:i4m``) are packed with unchanged K1 v1 token records.
    """
    page_layout = gqa_bms_page_layout(layout, page_rows=page_rows)
    hdr_layout = sealkv_i4_gqa_header_layout(layout)
    if k.shape != (page_rows, layout.kv_heads, layout.k_dim):
        raise ValueError(
            f"k must have shape {(page_rows, layout.kv_heads, layout.k_dim)}, got {tuple(k.shape)}"
        )
    if layout.v_dim > 0:
        if v is None or v.shape != (page_rows, layout.kv_heads, layout.v_dim):
            raise ValueError(
                f"v must have shape {(page_rows, layout.kv_heads, layout.v_dim)}, got {None if v is None else tuple(v.shape)}"
            )
    num_blocks = page_layout.headers_per_page
    page = torch.zeros((page_layout.page_stride_bytes,), dtype=torch.uint8, device=k.device)
    records = page[: page_layout.headers_offset].reshape(page_rows, layout.record_bytes)
    headers = (
        page[page_layout.headers_offset :].reshape(num_blocks, page_layout.header_bytes)
        if page_layout.header_bytes > 0
        else None
    )

    # K plane
    if is_bms_fmt(layout.k_fmt):
        assert hdr_layout.k_plane is not None and headers is not None
        k_s = sanitize_f32_for_kv_quant_torch(k.to(torch.bfloat16))
        k_blk = k_s.reshape(num_blocks, KV_BMS_BLOCK_ROWS, layout.kv_heads, layout.k_dim)
        mu_k = bms_mean16_torch(k_blk, dim=1)
        hdr_k = pack_sealkv_i4_plane_torch(mu_k, hdr_layout.k_plane)
        headers[
            :, hdr_layout.k_header_offset : hdr_layout.k_header_offset + hdr_layout.k_plane.header_bytes
        ] = hdr_k
        mu_k_hat = unpack_sealkv_i4_plane_torch(hdr_k, hdr_layout.k_plane)
        k_res = (k_blk - mu_k_hat.unsqueeze(1)).reshape(page_rows, layout.kv_heads, layout.k_dim)
        _pack_gqa_plane_into_torch(
            k_res,
            records,
            fmt="i4",
            kv_heads=layout.kv_heads,
            head_dim=layout.k_dim,
            payload_offset=layout.k_payload_offset,
            payload_bytes=layout.k_payload_bytes,
            scales_offset=layout.k_scales_offset,
            scales_bytes=layout.k_scales_bytes,
            zps_offset=layout.k_zps_offset,
            zps_bytes=layout.k_zps_bytes,
        )
    else:
        _pack_gqa_plane_into_torch(
            k,
            records,
            fmt=layout.k_fmt,
            kv_heads=layout.kv_heads,
            head_dim=layout.k_dim,
            payload_offset=layout.k_payload_offset,
            payload_bytes=layout.k_payload_bytes,
            scales_offset=layout.k_scales_offset,
            scales_bytes=layout.k_scales_bytes,
            zps_offset=layout.k_zps_offset,
            zps_bytes=layout.k_zps_bytes,
        )

    # V plane
    if layout.v_dim > 0:
        assert v is not None
        if is_bms_fmt(layout.v_fmt):
            assert hdr_layout.v_plane is not None and headers is not None
            v_s = sanitize_f32_for_kv_quant_torch(v.to(torch.bfloat16))
            v_blk = v_s.reshape(num_blocks, KV_BMS_BLOCK_ROWS, layout.kv_heads, layout.v_dim)
            mu_v = bms_mean16_torch(v_blk, dim=1)
            hdr_v = pack_sealkv_i4_plane_torch(mu_v, hdr_layout.v_plane)
            headers[
                :, hdr_layout.v_header_offset : hdr_layout.v_header_offset + hdr_layout.v_plane.header_bytes
            ] = hdr_v
            mu_v_hat = unpack_sealkv_i4_plane_torch(hdr_v, hdr_layout.v_plane)
            v_res = (v_blk - mu_v_hat.unsqueeze(1)).reshape(page_rows, layout.kv_heads, layout.v_dim)
            _pack_gqa_plane_into_torch(
                v_res,
                records,
                fmt="i4",
                kv_heads=layout.kv_heads,
                head_dim=layout.v_dim,
                payload_offset=layout.v_payload_offset,
                payload_bytes=layout.v_payload_bytes,
                scales_offset=layout.v_scales_offset,
                scales_bytes=layout.v_scales_bytes,
                zps_offset=layout.v_zps_offset,
                zps_bytes=layout.v_zps_bytes,
            )
        else:
            _pack_gqa_plane_into_torch(
                v,
                records,
                fmt=layout.v_fmt,
                kv_heads=layout.kv_heads,
                head_dim=layout.v_dim,
                payload_offset=layout.v_payload_offset,
                payload_bytes=layout.v_payload_bytes,
                scales_offset=layout.v_scales_offset,
                scales_bytes=layout.v_scales_bytes,
                zps_offset=layout.v_zps_offset,
                zps_bytes=layout.v_zps_bytes,
            )
    return page


def unpack_gqa_bms_page_torch(
    page_bytes: torch.Tensor,
    layout: GqaRecordLayout,
    *,
    page_rows: int = KV_BMS_SEAL_ROWS,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Bit-exact Torch oracle unpacking one GQA BMS page (open or sealed) -> ``(k_bf16, v_bf16 | None)``."""
    page_layout = gqa_bms_page_layout(layout, page_rows=page_rows)
    hdr_layout = sealkv_i4_gqa_header_layout(layout)
    if page_bytes.ndim != 1 or page_bytes.shape[0] < page_layout.page_stride_bytes:
        raise ValueError(
            f"page_bytes must be 1D uint8 with >= {page_layout.page_stride_bytes} bytes, got {tuple(page_bytes.shape)}"
        )
    num_blocks = page_layout.headers_per_page
    records = page_bytes[: page_layout.headers_offset].reshape(page_rows, layout.record_bytes)
    headers = (
        page_bytes[page_layout.headers_offset : page_layout.page_stride_bytes].reshape(
            num_blocks, page_layout.header_bytes
        )
        if page_layout.header_bytes > 0
        else None
    )

    def _unpack_one(
        fmt: str,
        head_dim: int,
        groups_per_head: int,
        head_payload_bytes: int,
        payload_offset: int,
        payload_bytes: int,
        scales_offset: int,
        scales_bytes: int,
        zp_bytes_per_head: int,
        zps_offset: int,
        zps_bytes: int,
        hdr_plane: SealkvI4PlaneLayout | None,
        hdr_offset: int,
    ) -> torch.Tensor:
        if not is_bms_fmt(fmt):
            return _unpack_gqa_plane_from_torch(
                records,
                fmt=fmt,
                kv_heads=layout.kv_heads,
                head_dim=head_dim,
                groups_per_head=groups_per_head,
                head_payload_bytes=head_payload_bytes,
                payload_offset=payload_offset,
                payload_bytes=payload_bytes,
                scales_offset=scales_offset,
                scales_bytes=scales_bytes,
                zp_bytes_per_head=zp_bytes_per_head,
                zps_offset=zps_offset,
                zps_bytes=zps_bytes,
            )
        assert hdr_plane is not None and headers is not None
        raw_payload = records[:, payload_offset : payload_offset + payload_bytes].contiguous()
        scales_f16 = (
            records[:, scales_offset : scales_offset + scales_bytes]
            .contiguous()
            .view(torch.float16)
            .reshape(page_rows, layout.kv_heads, groups_per_head)
        )
        raw_zps = (
            records[:, zps_offset : zps_offset + zps_bytes]
            .contiguous()
            .reshape(page_rows, layout.kv_heads, zp_bytes_per_head)
        )
        codes = _unpack_u4_nibbles_torch(
            raw_payload.reshape(page_rows, layout.kv_heads, head_payload_bytes), head_dim
        ).reshape(page_rows, layout.kv_heads, groups_per_head, KV_INT_GROUP_SIZE)
        zps = _unpack_u4_nibbles_torch(raw_zps, groups_per_head)
        hdr_slice = headers[:, hdr_offset : hdr_offset + hdr_plane.header_bytes]
        mu_hat = (
            unpack_sealkv_i4_plane_torch(hdr_slice, hdr_plane)
            .unsqueeze(1)
            .expand(num_blocks, KV_BMS_BLOCK_ROWS, layout.kv_heads, head_dim)
            .reshape(page_rows, layout.kv_heads, head_dim)
        )
        return _dequantize_group64_asym_fma_mu_torch(codes, scales_f16, zps, mu_hat)

    k = _unpack_one(
        layout.k_fmt,
        layout.k_dim,
        layout.k_groups_per_head,
        layout.k_head_payload_bytes,
        layout.k_payload_offset,
        layout.k_payload_bytes,
        layout.k_scales_offset,
        layout.k_scales_bytes,
        layout.k_zp_bytes_per_head,
        layout.k_zps_offset,
        layout.k_zps_bytes,
        hdr_layout.k_plane,
        hdr_layout.k_header_offset,
    )
    v: torch.Tensor | None = None
    if layout.v_dim > 0:
        v = _unpack_one(
            layout.v_fmt,
            layout.v_dim,
            layout.v_groups_per_head,
            layout.v_head_payload_bytes,
            layout.v_payload_offset,
            layout.v_payload_bytes,
            layout.v_scales_offset,
            layout.v_scales_bytes,
            layout.v_zp_bytes_per_head,
            layout.v_zps_offset,
            layout.v_zps_bytes,
            hdr_layout.v_plane,
            hdr_layout.v_header_offset,
        )
    return k, v


def seal_mla_bms_page_torch(
    latent: torch.Tensor,
    rope: torch.Tensor | None,
    layout: MlaRecordLayout,
    *,
    page_rows: int = KV_BMS_SEAL_ROWS,
) -> torch.Tensor:
    """Bit-exact Torch oracle sealing one MLA ``i4m`` BMS page (``page_rows`` rows -> ``uint8 [page_stride_bytes]``)."""
    if not is_bms_fmt(layout.content_fmt):
        raise ValueError(f"seal_mla_bms_page_torch requires content_fmt='i4m', got {layout.content_fmt!r}")
    if latent.shape != (page_rows, layout.latent_dim):
        raise ValueError(
            f"latent must have shape {(page_rows, layout.latent_dim)}, got {tuple(latent.shape)}"
        )
    page_layout = mla_bms_page_layout(layout, page_rows=page_rows)
    hdr_plane = sealkv_i4_mla_header_layout(layout)
    assert hdr_plane is not None
    num_blocks = page_layout.headers_per_page
    page = torch.zeros((page_layout.page_stride_bytes,), dtype=torch.uint8, device=latent.device)
    lat_s = sanitize_f32_for_kv_quant_torch(latent.to(torch.bfloat16))
    lat_blk = lat_s.reshape(num_blocks, KV_BMS_BLOCK_ROWS, 1, layout.latent_dim)
    mu = bms_mean16_torch(lat_blk, dim=1)  # [num_blocks, 1, latent_dim]
    hdr_bytes = pack_sealkv_i4_plane_torch(mu, hdr_plane)
    page[page_layout.headers_offset :] = hdr_bytes.reshape(-1)
    mu_hat = unpack_sealkv_i4_plane_torch(hdr_bytes, hdr_plane)  # [num_blocks, 1, latent_dim]
    lat_res = (lat_blk - mu_hat.unsqueeze(1)).reshape(page_rows, layout.latent_dim)
    records = pack_mla_record_torch(lat_res, rope, layout)
    page[: page_layout.headers_offset] = records.reshape(-1)
    return page


def unpack_mla_bms_page_torch(
    page_bytes: torch.Tensor,
    layout: MlaRecordLayout,
    *,
    page_rows: int = KV_BMS_SEAL_ROWS,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Bit-exact Torch oracle unpacking one MLA ``i4m`` BMS page (open or sealed) -> ``(latent_bf16, rope_bf16 | None)``."""
    if not is_bms_fmt(layout.content_fmt):
        raise ValueError(f"unpack_mla_bms_page_torch requires content_fmt='i4m', got {layout.content_fmt!r}")
    page_layout = mla_bms_page_layout(layout, page_rows=page_rows)
    hdr_plane = sealkv_i4_mla_header_layout(layout)
    assert hdr_plane is not None
    if page_bytes.ndim != 1 or page_bytes.shape[0] < page_layout.page_stride_bytes:
        raise ValueError(
            f"page_bytes must be 1D uint8 with >= {page_layout.page_stride_bytes} bytes, got {tuple(page_bytes.shape)}"
        )
    num_blocks = page_layout.headers_per_page
    records = page_bytes[: page_layout.headers_offset].reshape(page_rows, layout.record_bytes)
    headers = page_bytes[page_layout.headers_offset : page_layout.page_stride_bytes].reshape(
        num_blocks, hdr_plane.header_bytes
    )
    raw_payload = records[
        :, layout.latent_payload_offset : layout.latent_payload_offset + layout.latent_payload_bytes
    ].contiguous()
    scales_f16 = (
        records[:, layout.latent_scales_offset : layout.latent_scales_offset + layout.latent_scales_bytes]
        .contiguous()
        .view(torch.float16)
        .reshape(page_rows, layout.latent_groups)
    )
    raw_zps = records[
        :, layout.latent_zps_offset : layout.latent_zps_offset + layout.latent_zps_bytes
    ].contiguous()
    codes = _unpack_u4_nibbles_torch(raw_payload, layout.latent_dim).reshape(
        page_rows, layout.latent_groups, KV_INT_GROUP_SIZE
    )
    zps = _unpack_u4_nibbles_torch(raw_zps, layout.latent_groups)
    mu_hat = (
        unpack_sealkv_i4_plane_torch(headers, hdr_plane)
        .squeeze(1)
        .unsqueeze(1)
        .expand(num_blocks, KV_BMS_BLOCK_ROWS, layout.latent_dim)
        .reshape(page_rows, layout.latent_dim)
    )
    latent = _dequantize_group64_asym_fma_mu_torch(codes, scales_f16, zps, mu_hat)
    _, rope = unpack_mla_record_torch(records, layout)
    return latent, rope


def seal_bms_page_torch(
    first: torch.Tensor,
    second: torch.Tensor | None,
    layout: GqaRecordLayout | MlaRecordLayout,
    *,
    page_rows: int = KV_BMS_SEAL_ROWS,
) -> torch.Tensor:
    """Unified bit-exact Torch oracle sealing one GQA or MLA BMS page."""
    if isinstance(layout, GqaRecordLayout):
        return seal_gqa_bms_page_torch(first, second, layout, page_rows=page_rows)
    if isinstance(layout, MlaRecordLayout):
        return seal_mla_bms_page_torch(first, second, layout, page_rows=page_rows)
    raise TypeError(f"unsupported BMS layout type {type(layout).__name__}")


__all__ = [
    "BmsPageLayout",
    "GqaPlaneLayout",
    "GqaRecordLayout",
    "KV_BMS_BLOCK_ROWS",
    "KV_BMS_PAGE_VERSION",
    "KV_BMS_SEAL_ROWS",
    "KV_FP16_MAX",
    "KV_FP16_MIN_SUBNORMAL",
    "KV_INT4_QMAX",
    "KV_INT8_QMAX",
    "KV_INT_GROUP_SIZE",
    "KV_INT_LAYOUT_VERSION",
    "KV_INT_MAX_ABS_INPUT",
    "KV_RECORD_ALIGN",
    "KV_SEALKV_I4_QMAX",
    "MlaRecordLayout",
    "SealkvI4GqaHeaderLayout",
    "SealkvI4PlaneLayout",
    "add_rn_f32",
    "allocate_bms_kv_cache",
    "bf16_bits_to_f32",
    "bms_header_byte_offset",
    "bms_mean16_lane16_f32",
    "bms_mean16_pairwise_f32",
    "bms_mean16_prescaled_pairwise_f32",
    "bms_mean16_torch",
    "bms_page_layout",
    "bms_row_header_byte_offset",
    "canonical_mla_kv_cache",
    "clear_kv_int_quant_caches",
    "compile_gqa_bms_open_pack",
    "compile_gqa_bms_seal",
    "compile_gqa_bms_seal_from_kv",
    "compile_gqa_int_pack",
    "compile_gqa_int_unpack",
    "compile_mla_int_pack",
    "compile_mla_int_unpack",
    "compute_asym_scale_zp",
    "compute_rope_i8_scale_offset",
    "compute_sealkv_i4_scale",
    "cvt_f16_bits_to_f32",
    "cvt_f32_to_f16_bits",
    "cvt_f32_to_f16_bits_rp",
    "cvt_rni_s32_f32",
    "dequantize_group64_asym_torch",
    "dequantize_group64_rope_i8_torch",
    "dequantize_sealkv_i4_header_torch",
    "dequantize_sealkv_i4_scalar",
    "f32_to_fp16_rp_torch",
    "fabs_f32",
    "finish_mla_int_i4_zps",
    "fma_rn_f32_torch",
    "gqa_bms_page_layout",
    "gqa_plane_layout",
    "gqa_record_layout",
    "is_bms_fmt",
    "kv_int_quant_cache_size",
    "ld_global_nc_u16",
    "ld_global_nc_v2_f32",
    "ld_shared_u16_zext",
    "ld_shared_u8_zext",
    "ld_shared_v2_f32",
    "mla_bms_page_layout",
    "mla_kv_cache_tag",
    "mla_record_layout",
    "mul_rn_f32",
    "pack_gqa_bms_open_kv",
    "pack_gqa_int_kv",
    "pack_gqa_record_torch",
    "pack_mla_int_kv",
    "pack_mla_record_torch",
    "pack_sealkv_i4_plane_torch",
    "parse_mla_kv_cache",
    "quantize_group64_asym",
    "quantize_group64_asym_torch",
    "quantize_group64_rope_i8",
    "quantize_group64_rope_i8_torch",
    "quantize_sealkv_i4_header_torch",
    "quantize_value_sealkv_i4",
    "quantize_value_u8_rope",
    "quantize_value_u_asym",
    "sanitize_f32_for_kv_quant",
    "sanitize_f32_for_kv_quant_torch",
    "scale_bf16x2_by_f32x2",
    "seal_bms_page_torch",
    "seal_gqa_bms_block16_plane_device",
    "seal_gqa_bms_page_torch",
    "seal_gqa_bms_pages",
    "seal_gqa_bms_pages_from_kv",
    "seal_mla_bms_page_torch",
    "sealkv_i4_gqa_header_layout",
    "sealkv_i4_mla_header_layout",
    "sealkv_i4_pack_pair",
    "sealkv_i4_plane_layout",
    "sealkv_i4_signed_to_nibble",
    "sealkv_i4x8_sub8_bf16x2x4",
    "sealkv_i4x8_to_bf16x2x4",
    "sealkv_i4x8_to_f32x8",
    "slot_byte_offset",
    "slot_to_bms_header_ptr",
    "store_group64_u4_pairs",
    "store_group64_u4_strided32",
    "store_group64_u8_pairs",
    "store_group64_u8_strided32",
    "store_mla_int_latent_group64",
    "store_mla_rope_and_pad",
    "sub_rn_f32",
    "u4x16_asym_fma_mu_to_bf16x2x8",
    "u4x16_asym_to_bf16x2x8",
    "u4x2_asym_sub_zp_to_bf16x2",
    "u4x2_asym_to_bf16x2",
    "u4x4x2_per_elem_sub_zp_bf16x2x4",
    "u4x8_asym_f16_1024_fma_mu_to_bf16x2x4",
    "u4x8_asym_f16_1024_fma_to_bf16x2x4",
    "u4x8_asym_f16_1024_noshift_to_bf16x2x4",
    "u4x8_asym_fma_mu_to_bf16x2x4",
    "u4x8_asym_fmz_fma_mu_to_bf16x2x4",
    "u4x8_asym_fmz_to_bf16x2x4",
    "u4x8_asym_sub_zp_fmz_to_bf16x2x4",
    "u4x8_asym_sub_zp_to_bf16x2x4",
    "u4x8_asym_to_bf16x2x4",
    "u4x8_sub_zp_bf16x2x4",
    "u8_zp_to_neg_bf16x2",
    "u8x2_asym_sub_zp_to_bf16x2",
    "u8x2_asym_to_bf16x2",
    "u8x2_rope_to_bf16x2",
    "u8x4_asym_sub_zp_fmz_to_bf16x2x2",
    "u8x4_asym_sub_zp_to_bf16x2x2",
    "u8x4_asym_to_bf16x2x2",
    "u8x4_per_elem_asym_fmz_to_bf16x2x2",
    "u8x4_per_elem_asym_sub_zp_fmz_to_bf16x2x2",
    "u8x4_per_elem_asym_to_bf16x2x2",
    "u8x4_per_elem_sub_zp_bf16x2x2",
    "u8x4_rope_to_bf16x2x2",
    "u8x4_zp_to_neg_bf16x2x2",
    "u8x8_asym_f16_1024_fma_to_bf16x2x4",
    "u8x8_asym_fmz_to_bf16x2x4",
    "u8x8_asym_sub_zp_fmz_to_bf16x2x4",
    "u8x8_asym_to_bf16x2x4",
    "u8x8_rope_to_bf16x2x4",
    "u8x8_sub_zp_bf16x2x4",
    "unpack_gqa_bms_page_torch",
    "unpack_gqa_int_kv",
    "unpack_gqa_record_torch",
    "unpack_mla_bms_page_torch",
    "unpack_mla_int_kv",
    "unpack_mla_record_torch",
    "unpack_sealkv_i4_plane_torch",
    "warp_max_f32",
    "warp_min_f32",
    "zero_bms_page_headers",
    "zp_to_magic_f32",
]
