"""Shared AOT GQA BMS (``sealkv_i4``) page sealers and open-page packers.

Reusable across all B5 GQA families (Qwen4 / Qwen4-MoE ``2x256``, dense Qwen
``4x256``, Inkling2 ``4x128`` / ``8x128``, LFM3 ``8x128``, MiMo ``4x(192|128)``
/ ``8x(192|128)``, Muse ``head_dim=64``, and planar MiniMax ``2x128`` /
``4x128`` with ``v_dim=0``).

All CTA dispatch, bounds checks (``0 <= page_id < num_pages``,
``0 <= slot < num_pages * 64``), open-page packing, and sealing math delegate
directly to :class:`b12x.attention._shared.kv_int_quant._GqaBmsSealKernel` and
:class:`b12x.attention._shared.kv_int_quant._GqaBmsOpenPackKernel` (#403),
eliminating duplicated kernel logic and guaranteeing byte-for-byte identity
across staging seals, packed launch-rows seals (``BmsLaunchRows``), direct-KV
prefill seals, and the Torch oracle (RFC #402 G1/G2). All pool and staging
offsets are computed in strict ``Int64`` arithmetic; live counts and strides
never enter compile or cache keys.
"""

from __future__ import annotations

from collections.abc import Sequence

import cuda.bindings.driver as cuda
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64

from b12x.attention._shared.gqa_int_cache import (
    GQA_BMS_FORMATS,
    integer_bms_channels,
    integer_record_layout,
)
from b12x.attention._shared.kv_int_quant import (
    KV_BMS_BLOCK_ROWS,
    KV_BMS_PAGE_VERSION,
    KV_BMS_SEAL_ROWS,
    BmsPageLayout,
    GqaRecordLayout,
    SealkvI4GqaHeaderLayout,
    _GqaBmsOpenPackKernel,
    _GqaBmsSealKernel,
    gqa_bms_page_layout,
    gqa_record_layout,
    sealkv_i4_gqa_header_layout,
)

from ._common import AotProgram, Operand, Scalar, compile_program

__all__ = [
    "compile_gqa_bms_open_pack_aot",
    "compile_gqa_bms_seal_aot",
    "compile_gqa_bms_seal_from_kv_aot",
    "compile_gqa_bms_seal_from_launch_rows_aot",
    "compile_gqa_bms_seal_pages_aot",
    "validate_launch_rows_stride",
    "validate_num_pages",
    "validate_staging_slot_stride",
]


def validate_staging_slot_stride(
    staging_slot_stride: object,
    *,
    min_stride: int | None = None,
    name: str = "staging_slot_stride",
) -> int:
    """Host assertion: staging-slot stride in BF16 elements must be a non-negative multiple of 8.

    16-byte vector loads/stores (``ld/st.global.v4.u32``) require 16-byte alignment, which
    corresponds to multiples of 8 BF16 elements. When ``min_stride`` is provided (typically
    ``KV_BMS_SEAL_ROWS * channels``), enforces ``staging_slot_stride >= min_stride`` so adjacent
    persistent staging slots cannot alias.
    """
    if isinstance(staging_slot_stride, bool) or not isinstance(staging_slot_stride, int):
        raise ValueError(f"{name} must be an int, got {staging_slot_stride!r}")
    if staging_slot_stride < 0 or staging_slot_stride % 8 != 0:
        raise ValueError(
            f"{name} must be a non-negative multiple of 8 BF16 elements (16-byte aligned), "
            f"got {staging_slot_stride}"
        )
    if min_stride is not None and staging_slot_stride < min_stride:
        raise ValueError(
            f"{name} must be >= {min_stride} BF16 elements (64 rows * staging channels) "
            f"so adjacent staging slots do not alias, got {staging_slot_stride}"
        )
    return staging_slot_stride


def validate_launch_rows_stride(
    launch_rows_stride: object,
    *,
    min_channels: int,
    name: str = "launch_rows_stride",
) -> int:
    """Host assertion: per-launch BF16 row stride is either 0 (disabled) or exactly ``C``.

    The ``launch_rows`` sealer indexes rows linearly with stride ``C`` (``min_channels``),
    so any padded stride ``> C`` would silently misalign the writer and sealer.
    """
    if isinstance(launch_rows_stride, bool) or not isinstance(launch_rows_stride, int):
        raise ValueError(f"{name} must be an int, got {launch_rows_stride!r}")
    if launch_rows_stride == 0:
        return 0
    if launch_rows_stride != min_channels or launch_rows_stride % 8 != 0:
        raise ValueError(
            f"{name} must be 0 (disabled) or exactly {min_channels} BF16 elements (16-byte aligned), "
            f"got {launch_rows_stride}"
        )
    return launch_rows_stride


def validate_num_pages(num_pages: object, *, name: str = "num_pages") -> int:
    """Host assertion: ``num_pages`` pool bound must be a non-negative int."""
    if isinstance(num_pages, bool) or not isinstance(num_pages, int) or num_pages < 0:
        raise ValueError(f"{name} must be a non-negative int, got {num_pages!r}")
    return num_pages


def _resolve_gqa_bms_layout(
    *,
    kv_heads: int,
    head_dim: int | None,
    k_dim: int | None,
    v_dim: int | None,
    kv_format: str,
    staging_channels: int | None = None,
    geometry_kv_format: str | None = None,
) -> tuple[GqaRecordLayout, BmsPageLayout, SealkvI4GqaHeaderLayout, int, str]:
    if kv_format in ("i4mr", "i8:i4mr"):
        raise ValueError(
            f"rotated BMS KV format {kv_format!r} (+RHT_128) is not yet supported in GQA BMS AOT sealers"
        )
    if kv_format not in GQA_BMS_FORMATS:
        raise ValueError(
            f"GQA BMS AOT sealer requires one of {GQA_BMS_FORMATS}, got {kv_format!r}"
        )
    if geometry_kv_format is not None:
        if geometry_kv_format in ("i4mr", "i8:i4mr"):
            raise ValueError(
                f"rotated BMS KV format {geometry_kv_format!r} (+RHT_128) is not yet supported in GQA BMS AOT sealers"
            )
        if geometry_kv_format not in GQA_BMS_FORMATS:
            raise ValueError(
                f"geometry_kv_format must be one of {GQA_BMS_FORMATS}, got {geometry_kv_format!r}"
            )
    if type(kv_heads) is not int or kv_heads <= 0:
        raise ValueError(f"kv_heads must be a positive int, got {kv_heads!r}")
    if head_dim is not None:
        if k_dim is not None or v_dim is not None:
            raise ValueError("specify either head_dim or (k_dim, v_dim), not both")
        if type(head_dim) is not int:
            raise ValueError(f"head_dim must be an int, got {head_dim!r}")
        resolved_k_dim = head_dim
        resolved_v_dim = head_dim
    else:
        if type(k_dim) is not int:
            raise ValueError("must specify head_dim or integer k_dim")
        resolved_k_dim = k_dim
        resolved_v_dim = resolved_k_dim if v_dim is None else v_dim
        if type(resolved_v_dim) is not int:
            raise ValueError(f"v_dim must be an int, got {v_dim!r}")

    if resolved_k_dim not in (64, 128, 192, 256):
        raise ValueError(f"k_dim must be one of (64, 128, 192, 256), got {resolved_k_dim}")
    if resolved_v_dim not in (0, 64, 128, 192, 256):
        raise ValueError(f"v_dim must be one of (0, 64, 128, 192, 256), got {resolved_v_dim}")

    if resolved_v_dim == 0:
        if kv_format != "i4m":
            raise ValueError(
                f"single-plane GQA BMS (v_dim=0) requires kv_format='i4m', got {kv_format!r}"
            )
        layout = gqa_record_layout(kv_heads, resolved_k_dim, 0, "i4m")
    else:
        if geometry_kv_format is not None and geometry_kv_format != kv_format:
            raise ValueError(
                f"geometry_kv_format={geometry_kv_format!r} must match kv_format={kv_format!r} "
                "for combined K+V layouts (v_dim > 0)"
            )
        layout = integer_record_layout(kv_heads, resolved_k_dim, resolved_v_dim, kv_format)

    page_layout = gqa_bms_page_layout(layout, page_rows=KV_BMS_SEAL_ROWS)
    hdr_layout = sealkv_i4_gqa_header_layout(layout)
    plane_channels = integer_bms_channels(layout)
    if staging_channels is None:
        resolved_channels = plane_channels
    else:
        if isinstance(staging_channels, bool) or not isinstance(staging_channels, int):
            raise ValueError(f"staging_channels must be an int, got {staging_channels!r}")
        if staging_channels < plane_channels or staging_channels % 8 != 0:
            raise ValueError(
                f"staging_channels must be >= {plane_channels} and a multiple of 8 BF16 elements "
                f"(16-byte aligned), got {staging_channels}"
            )
        resolved_channels = staging_channels
    resolved_geo_fmt = kv_format if geometry_kv_format is None else geometry_kv_format
    return layout, page_layout, hdr_layout, resolved_channels, resolved_geo_fmt


class _GqaBmsSealStagingAot:
    """Thin AOT adapter around #403 ``_GqaBmsSealKernel(from_staging=True)`` for open-page staging."""

    def __init__(self, layout: GqaRecordLayout, page_layout: BmsPageLayout, channels: int):
        self.page_layout = page_layout
        self.stage_row_bytes = channels * 2
        self._inner = _GqaBmsSealKernel(layout, from_staging=True, has_row_offsets=False)

    @cute.jit
    def __call__(
        self,
        staging: cute.Pointer,
        kv_cache: cute.Pointer,
        source_slots: cute.Pointer,
        page_ids: cute.Pointer,
        staging_slot_stride: Int64,
        num_pages: Int64,
        count: Int32,
        stream: cuda.CUstream,
    ):
        if count > Int32(0):
            staging_t = cute.make_tensor(staging, cute.make_layout((1,)))
            cache_t = cute.make_tensor(kv_cache, cute.make_layout((1,)))
            src_slots_t = cute.make_tensor(source_slots, cute.make_layout((count,)))
            page_ids_t = cute.make_tensor(page_ids, cute.make_layout((count,)))
            self._inner(
                staging_t,
                staging_t,
                cache_t,
                src_slots_t,
                page_ids_t,
                src_slots_t,
                staging_slot_stride * Int64(2),
                Int64(self.stage_row_bytes),
                Int64(self.stage_row_bytes),
                Int64(KV_BMS_SEAL_ROWS),
                Int64(self.page_layout.page_stride_bytes),
                num_pages,
                count,
                stream,
            )


class _GqaBmsSealFromLaunchRowsAot:
    """Thin AOT adapter around #403 ``_GqaBmsSealKernel(from_staging=True)`` for ``BmsLaunchRows``.

    Reads 64 contiguous rows starting at ``launch_rows[token_starts[i] .. token_starts[i] + 64]``
    where ``launch_rows`` is dense BF16 ``[rows, C]`` (``[K | V]`` per row for ``i4m``, ``[V]``
    for ``i8:i4m``, ``[K]`` for planar ``v_dim=0``), reusing the exact ``_GqaBmsSealKernel`` path
    with ``src_k_slot_stride_bytes = src_k_row_stride_bytes = C * 2``.
    """

    def __init__(self, layout: GqaRecordLayout, page_layout: BmsPageLayout, channels: int):
        self.page_layout = page_layout
        self.stage_row_bytes = channels * 2
        self._inner = _GqaBmsSealKernel(layout, from_staging=True, has_row_offsets=False)

    @cute.jit
    def __call__(
        self,
        launch_rows: cute.Pointer,
        kv_cache: cute.Pointer,
        token_starts: cute.Pointer,
        page_ids: cute.Pointer,
        num_pages: Int64,
        count: Int32,
        stream: cuda.CUstream,
    ):
        if count > Int32(0):
            rows_t = cute.make_tensor(launch_rows, cute.make_layout((1,)))
            cache_t = cute.make_tensor(kv_cache, cute.make_layout((1,)))
            starts_t = cute.make_tensor(token_starts, cute.make_layout((count,)))
            page_ids_t = cute.make_tensor(page_ids, cute.make_layout((count,)))
            self._inner(
                rows_t,
                rows_t,
                cache_t,
                starts_t,
                page_ids_t,
                starts_t,
                Int64(self.stage_row_bytes),
                Int64(self.stage_row_bytes),
                Int64(self.stage_row_bytes),
                Int64(KV_BMS_SEAL_ROWS),
                Int64(self.page_layout.page_stride_bytes),
                num_pages,
                count,
                stream,
            )


class _GqaBmsSealFromKvDualAot:
    """Thin AOT adapter around #403 ``_GqaBmsSealKernel(from_staging=False)`` for separate BF16 K & V."""

    def __init__(self, layout: GqaRecordLayout, page_layout: BmsPageLayout):
        self.page_layout = page_layout
        self.k_row_bytes = layout.kv_heads * layout.k_dim * 2
        self.v_row_bytes = layout.kv_heads * layout.v_dim * 2
        self._inner = _GqaBmsSealKernel(layout, from_staging=False, has_row_offsets=False)

    @cute.jit
    def __call__(
        self,
        k: cute.Pointer,
        v: cute.Pointer,
        kv_cache: cute.Pointer,
        token_starts: cute.Pointer,
        page_ids: cute.Pointer,
        num_pages: Int64,
        count: Int32,
        stream: cuda.CUstream,
    ):
        if count > Int32(0):
            k_t = cute.make_tensor(k, cute.make_layout((1,)))
            v_t = cute.make_tensor(v, cute.make_layout((1,)))
            cache_t = cute.make_tensor(kv_cache, cute.make_layout((1,)))
            starts_t = cute.make_tensor(token_starts, cute.make_layout((count,)))
            page_ids_t = cute.make_tensor(page_ids, cute.make_layout((count,)))
            self._inner(
                k_t,
                v_t,
                cache_t,
                starts_t,
                page_ids_t,
                starts_t,
                Int64(0),
                Int64(self.k_row_bytes),
                Int64(self.v_row_bytes),
                Int64(KV_BMS_SEAL_ROWS),
                Int64(self.page_layout.page_stride_bytes),
                num_pages,
                count,
                stream,
            )


class _GqaBmsSealFromKvSingleAot:
    """Thin AOT adapter around #403 ``_GqaBmsSealKernel(from_staging=False)`` for single BMS plane."""

    def __init__(self, layout: GqaRecordLayout, page_layout: BmsPageLayout):
        self.page_layout = page_layout
        self.k_row_bytes = layout.kv_heads * layout.k_dim * 2
        self.v_row_bytes = layout.kv_heads * layout.v_dim * 2
        self._inner = _GqaBmsSealKernel(layout, from_staging=False, has_row_offsets=False)

    @cute.jit
    def _seal(
        self,
        src: cute.Pointer,
        kv_cache: cute.Pointer,
        token_starts: cute.Pointer,
        page_ids: cute.Pointer,
        num_pages: Int64,
        count: Int32,
        stream: cuda.CUstream,
    ):
        if count > Int32(0):
            src_t = cute.make_tensor(src, cute.make_layout((1,)))
            cache_t = cute.make_tensor(kv_cache, cute.make_layout((1,)))
            starts_t = cute.make_tensor(token_starts, cute.make_layout((count,)))
            page_ids_t = cute.make_tensor(page_ids, cute.make_layout((count,)))
            self._inner(
                src_t,
                src_t,
                cache_t,
                starts_t,
                page_ids_t,
                starts_t,
                Int64(0),
                Int64(self.k_row_bytes),
                Int64(self.v_row_bytes),
                Int64(KV_BMS_SEAL_ROWS),
                Int64(self.page_layout.page_stride_bytes),
                num_pages,
                count,
                stream,
            )


class _GqaBmsSealFromKAot(_GqaBmsSealFromKvSingleAot):
    @cute.jit
    def __call__(
        self,
        k: cute.Pointer,
        kv_cache: cute.Pointer,
        token_starts: cute.Pointer,
        page_ids: cute.Pointer,
        num_pages: Int64,
        count: Int32,
        stream: cuda.CUstream,
    ):
        self._seal(k, kv_cache, token_starts, page_ids, num_pages, count, stream)


class _GqaBmsSealFromVAot(_GqaBmsSealFromKvSingleAot):
    @cute.jit
    def __call__(
        self,
        v: cute.Pointer,
        kv_cache: cute.Pointer,
        token_starts: cute.Pointer,
        page_ids: cute.Pointer,
        num_pages: Int64,
        count: Int32,
        stream: cuda.CUstream,
    ):
        self._seal(v, kv_cache, token_starts, page_ids, num_pages, count, stream)


class _GqaBmsOpenPackDualAot:
    """Thin AOT adapter around #403 ``_GqaBmsOpenPackKernel`` for combined K+V rows."""

    def __init__(self, layout: GqaRecordLayout, page_layout: BmsPageLayout, channels: int):
        self.page_layout = page_layout
        self.k_row_bytes = layout.kv_heads * layout.k_dim * 2
        self.v_row_bytes = layout.kv_heads * layout.v_dim * 2
        self.stage_row_bytes = channels * 2
        self._inner = _GqaBmsOpenPackKernel(layout, tokens_per_cta=1, strided32_lanes=False)

    @cute.jit
    def __call__(
        self,
        k: cute.Pointer,
        v: cute.Pointer,
        kv_cache: cute.Pointer,
        staging: cute.Pointer,
        physical_slots: cute.Pointer,
        staging_slots: cute.Pointer,
        staging_slot_stride: Int64,
        num_pages: Int64,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        if rows > Int32(0):
            k_t = cute.make_tensor(k, cute.make_layout((1,)))
            v_t = cute.make_tensor(v, cute.make_layout((1,)))
            cache_t = cute.make_tensor(kv_cache, cute.make_layout((1,)))
            stage_t = cute.make_tensor(staging, cute.make_layout((1,)))
            slots_t = cute.make_tensor(physical_slots, cute.make_layout((rows,)))
            stage_slots_t = cute.make_tensor(staging_slots, cute.make_layout((rows,)))
            self._inner(
                k_t,
                v_t,
                cache_t,
                stage_t,
                slots_t,
                stage_slots_t,
                Int64(self.k_row_bytes),
                Int64(self.v_row_bytes),
                staging_slot_stride * Int64(2),
                Int64(self.stage_row_bytes),
                Int64(KV_BMS_SEAL_ROWS),
                Int64(self.page_layout.page_stride_bytes),
                num_pages * Int64(KV_BMS_SEAL_ROWS),
                rows,
                stream,
            )


class _GqaBmsOpenPackSingleAot:
    """Thin AOT adapter around #403 ``_GqaBmsOpenPackKernel`` for single-plane (``v_dim=0``) rows."""

    def __init__(self, layout: GqaRecordLayout, page_layout: BmsPageLayout, channels: int):
        self.page_layout = page_layout
        self.k_row_bytes = layout.kv_heads * layout.k_dim * 2
        self.stage_row_bytes = channels * 2
        self._inner = _GqaBmsOpenPackKernel(layout, tokens_per_cta=1, strided32_lanes=False)

    @cute.jit
    def __call__(
        self,
        k: cute.Pointer,
        kv_cache: cute.Pointer,
        staging: cute.Pointer,
        physical_slots: cute.Pointer,
        staging_slots: cute.Pointer,
        staging_slot_stride: Int64,
        num_pages: Int64,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        if rows > Int32(0):
            k_t = cute.make_tensor(k, cute.make_layout((1,)))
            cache_t = cute.make_tensor(kv_cache, cute.make_layout((1,)))
            stage_t = cute.make_tensor(staging, cute.make_layout((1,)))
            slots_t = cute.make_tensor(physical_slots, cute.make_layout((rows,)))
            stage_slots_t = cute.make_tensor(staging_slots, cute.make_layout((rows,)))
            self._inner(
                k_t,
                k_t,
                cache_t,
                stage_t,
                slots_t,
                stage_slots_t,
                Int64(self.k_row_bytes),
                Int64(0),
                staging_slot_stride * Int64(2),
                Int64(self.stage_row_bytes),
                Int64(KV_BMS_SEAL_ROWS),
                Int64(self.page_layout.page_stride_bytes),
                num_pages * Int64(KV_BMS_SEAL_ROWS),
                rows,
                stream,
            )


def _bms_geometry_dict(
    layout: GqaRecordLayout,
    page_layout: BmsPageLayout,
    channels: int,
    kv_format: str,
    mode: str,
) -> dict[str, object]:
    return {
        "kv_heads": layout.kv_heads,
        "k_dim": layout.k_dim,
        "v_dim": layout.v_dim,
        "kv_format": kv_format,
        "kv_cache": kv_format,
        "bms_version": KV_BMS_PAGE_VERSION,
        "kv_bms_page_version": KV_BMS_PAGE_VERSION,
        "page_rows": KV_BMS_SEAL_ROWS,
        "block_rows": KV_BMS_BLOCK_ROWS,
        "record_bytes": layout.record_bytes,
        "header_bytes": page_layout.header_bytes,
        "page_stride_bytes": page_layout.page_stride_bytes,
        "staging_channels": channels,
        "staging_row_bytes": channels * 2,
        "mode": mode,
    }


def _validate_count(count: object, *, name: str = "count") -> int:
    if isinstance(count, bool) or not isinstance(count, int):
        raise ValueError(f"{name} must be an int, got {count!r}")
    if count < 0:
        raise ValueError(f"{name} must be non-negative, got {count}")
    return count


def _validate_optional_staging_slot_stride(
    staging_slot_stride: object,
    *,
    min_stride: int,
    name: str = "staging_slot_stride",
) -> int:
    """Validate optional persistent staging stride (0 disabled, or multiple of 8 >= min_stride)."""
    if isinstance(staging_slot_stride, bool) or not isinstance(staging_slot_stride, int):
        raise ValueError(f"{name} must be an int, got {staging_slot_stride!r}")
    if staging_slot_stride == 0:
        return validate_staging_slot_stride(staging_slot_stride, name=name)
    return validate_staging_slot_stride(staging_slot_stride, min_stride=min_stride, name=name)


def _make_staging_seal_scalar_validator(min_stride: int):
    def _validate(scalars: Sequence[object]) -> None:
        staging_slot_stride, num_pages, count = scalars
        c = _validate_count(count, name="count")
        if (
            c == 0
            and isinstance(staging_slot_stride, int)
            and not isinstance(staging_slot_stride, bool)
            and staging_slot_stride == 0
        ):
            validate_staging_slot_stride(staging_slot_stride)
        else:
            validate_staging_slot_stride(staging_slot_stride, min_stride=min_stride)
        validate_num_pages(num_pages)

    return _validate


def _make_open_pack_scalar_validator(min_stride: int):
    def _validate(scalars: Sequence[object]) -> None:
        staging_slot_stride, num_pages, rows = scalars
        _validate_count(rows, name="rows")
        _validate_optional_staging_slot_stride(staging_slot_stride, min_stride=min_stride)
        validate_num_pages(num_pages)

    return _validate


def _validate_direct_seal_scalars(scalars: Sequence[object]) -> None:
    num_pages, count = scalars
    validate_num_pages(num_pages)
    _validate_count(count, name="count")


def compile_gqa_bms_seal_aot(
    *,
    kv_heads: int,
    head_dim: int | None = None,
    k_dim: int | None = None,
    v_dim: int | None = None,
    kv_format: str = "i4m",
    staging_channels: int | None = None,
    geometry_kv_format: str | None = None,
    name: str = "gqa_bms_seal",
) -> AotProgram:
    """Compile an AOT 64-token GQA BMS page sealer reading from open-page BF16 staging.

    ABI::

        staging              bf16  [staging_slots,64,C]        in
        kv_cache             u8    [pages,page_stride_bytes]   inout
        source_slots         i32   [count]                     in  (<0 skips)
        page_ids             i32   [count]                     in  (<0 or >=num_pages skips)
        staging_slot_stride  int64 BF16 elements between source slots (multiple of 8 >= 64*C when count > 0; 0 allowed only when count == 0)
        num_pages            int64 page capacity of kv_cache (bounds check: 0 <= page_id < num_pages)
        count                int32 runtime number of pages to seal (>=0; 0 is a safe no-op)
    """
    layout, page_layout, _, channels, geo_fmt = _resolve_gqa_bms_layout(
        kv_heads=kv_heads,
        head_dim=head_dim,
        k_dim=k_dim,
        v_dim=v_dim,
        kv_format=kv_format,
        staging_channels=staging_channels,
        geometry_kv_format=geometry_kv_format,
    )
    plane_channels = integer_bms_channels(layout)
    kernel = _GqaBmsSealStagingAot(layout, page_layout, channels)
    return compile_program(
        kernel,
        name=name,
        operands=(
            Operand("staging", torch.bfloat16, f"[staging_slots,{KV_BMS_SEAL_ROWS},{channels}]"),
            Operand("kv_cache", torch.uint8, f"[pages,{page_layout.page_stride_bytes}]", "inout"),
            Operand("source_slots", torch.int32, "[count]", align=4),
            Operand("page_ids", torch.int32, "[count]", align=4),
        ),
        scalars=(
            Scalar(
                "staging_slot_stride",
                "int64",
                f"BF16 elements between source slots (multiple of 8 >= {KV_BMS_SEAL_ROWS * channels} "
                "when count > 0; 0 allowed only when count == 0)",
            ),
            Scalar("num_pages", "int64", "kv_cache pool page count (bounds check: page_id < num_pages)"),
            Scalar("count"),
        ),
        key=(
            "sealkv_i4_v2_shared403",
            "staging",
            layout.kv_heads,
            layout.k_dim,
            layout.v_dim,
            layout.k_fmt,
            layout.v_fmt,
        ) + ((channels,) if channels != plane_channels else ()),
        geometry=_bms_geometry_dict(layout, page_layout, channels, geo_fmt, "staging"),
        validate_scalars=_make_staging_seal_scalar_validator(KV_BMS_SEAL_ROWS * channels),
    )


compile_gqa_bms_seal_pages_aot = compile_gqa_bms_seal_aot


def compile_gqa_bms_seal_from_launch_rows_aot(
    *,
    kv_heads: int,
    head_dim: int | None = None,
    k_dim: int | None = None,
    v_dim: int | None = None,
    kv_format: str = "i4m",
    staging_channels: int | None = None,
    geometry_kv_format: str | None = None,
    name: str = "gqa_bms_seal_from_launch_rows",
) -> AotProgram:
    """Compile an AOT 64-token GQA BMS prefill sealer reading from packed ``BmsLaunchRows``.

    Seals 64 contiguous rows starting at ``launch_rows[token_starts[i] .. token_starts[i] + 64]``
    directly into ``kv_cache[page_ids[i]]``, matching CuteAFD's ``BmsLaunchRows`` (``rows x C x 2``
    bytes, ``[K | V]`` per row for ``i4m``, ``[V]`` for ``i8:i4m``, ``[K]`` for planar ``v_dim=0``)
    and ``BmsSeal::start >= 0``. Byte-identical to :func:`compile_gqa_bms_seal_aot` (RFC #402 G2).

    ABI::

        launch_rows          bf16  [rows,C]                    in
        kv_cache             u8    [pages,page_stride_bytes]   inout
        token_starts         i32   [count]                     in  (<0 skips)
        page_ids             i32   [count]                     in  (<0 or >=num_pages skips)
        num_pages            int64 page capacity of kv_cache (bounds check: 0 <= page_id < num_pages)
        count                int32 runtime number of pages to seal (0 is a safe no-op)
    """
    layout, page_layout, _, channels, geo_fmt = _resolve_gqa_bms_layout(
        kv_heads=kv_heads,
        head_dim=head_dim,
        k_dim=k_dim,
        v_dim=v_dim,
        kv_format=kv_format,
        staging_channels=staging_channels,
        geometry_kv_format=geometry_kv_format,
    )
    plane_channels = integer_bms_channels(layout)
    kernel = _GqaBmsSealFromLaunchRowsAot(layout, page_layout, channels)
    return compile_program(
        kernel,
        name=name,
        operands=(
            Operand("launch_rows", torch.bfloat16, f"[rows,{channels}]"),
            Operand("kv_cache", torch.uint8, f"[pages,{page_layout.page_stride_bytes}]", "inout"),
            Operand("token_starts", torch.int32, "[count]", align=4),
            Operand("page_ids", torch.int32, "[count]", align=4),
        ),
        scalars=(
            Scalar("num_pages", "int64", "kv_cache pool page count (bounds check: page_id < num_pages)"),
            Scalar("count"),
        ),
        key=(
            "sealkv_i4_v2_shared403",
            "launch_rows",
            layout.kv_heads,
            layout.k_dim,
            layout.v_dim,
            layout.k_fmt,
            layout.v_fmt,
        ) + ((channels,) if channels != plane_channels else ()),
        geometry=_bms_geometry_dict(layout, page_layout, channels, geo_fmt, "launch_rows"),
        validate_scalars=_validate_direct_seal_scalars,
    )


def compile_gqa_bms_seal_from_kv_aot(
    *,
    kv_heads: int,
    head_dim: int | None = None,
    k_dim: int | None = None,
    v_dim: int | None = None,
    kv_format: str = "i4m",
    name: str = "gqa_bms_seal_from_kv",
) -> AotProgram:
    """Compile an AOT 64-token GQA BMS page sealer reading directly from separate contiguous BF16 K/V rows.

    Produces byte-identical pages to :func:`compile_gqa_bms_seal_aot` and
    :func:`compile_gqa_bms_seal_from_launch_rows_aot` (RFC #402 G2).
    """
    layout, page_layout, hdr_layout, channels, _ = _resolve_gqa_bms_layout(
        kv_heads=kv_heads, head_dim=head_dim, k_dim=k_dim, v_dim=v_dim, kv_format=kv_format
    )
    k_is_bms = hdr_layout.k_plane is not None
    v_is_bms = hdr_layout.v_plane is not None
    if k_is_bms and v_is_bms:
        kernel = _GqaBmsSealFromKvDualAot(layout, page_layout)
        src_operands = (
            Operand("k", torch.bfloat16, f"[tokens,{layout.kv_heads},{layout.k_dim}]"),
            Operand("v", torch.bfloat16, f"[tokens,{layout.kv_heads},{layout.v_dim}]"),
        )
    elif k_is_bms:
        kernel = _GqaBmsSealFromKAot(layout, page_layout)
        src_operands = (
            Operand("k", torch.bfloat16, f"[tokens,{layout.kv_heads},{layout.k_dim}]"),
        )
    else:
        kernel = _GqaBmsSealFromVAot(layout, page_layout)
        src_operands = (
            Operand("v", torch.bfloat16, f"[tokens,{layout.kv_heads},{layout.v_dim}]"),
        )
    return compile_program(
        kernel,
        name=name,
        operands=(
            *src_operands,
            Operand("kv_cache", torch.uint8, f"[pages,{page_layout.page_stride_bytes}]", "inout"),
            Operand("token_starts", torch.int32, "[count]", align=4),
            Operand("page_ids", torch.int32, "[count]", align=4),
        ),
        scalars=(
            Scalar("num_pages", "int64", "kv_cache pool page count (bounds check: page_id < num_pages)"),
            Scalar("count"),
        ),
        key=(
            "sealkv_i4_v2_shared403",
            "from_kv",
            layout.kv_heads,
            layout.k_dim,
            layout.v_dim,
            layout.k_fmt,
            layout.v_fmt,
        ),
        geometry=_bms_geometry_dict(layout, page_layout, channels, kv_format, "from_kv"),
        validate_scalars=_validate_direct_seal_scalars,
    )


def compile_gqa_bms_open_pack_aot(
    *,
    kv_heads: int,
    head_dim: int | None = None,
    k_dim: int | None = None,
    v_dim: int | None = None,
    kv_format: str = "i4m",
    name: str = "gqa_bms_open_pack",
) -> AotProgram:
    """Compile an AOT GQA BMS open-page packer (K1 open record + row-0 header zero + BF16 staging).

    Precondition (page-crossing staging invariant): within a single launch, all rows sharing a
    non-negative ``staging_slots[row]`` must map to the same 64-token physical page
    (``physical_slots[row] // 64``). The runtime must split any page-crossing chunk at the 64-token
    boundary and seal the completed page before reusing that staging slot for the next page.
    Rows with ``staging_slots[row] < 0`` write their K1 open record (and zero headers on
    ``in_page == 0``) while skipping ``staging`` with zero dereference.

    ABI::

        k                    bf16  [rows,kv_heads,k_dim]       in
        v                    bf16  [rows,kv_heads,v_dim]       in  (omitted when v_dim == 0)
        kv_cache             u8    [pages,page_stride_bytes]   inout
        staging              bf16  [staging_slots,64,C]        inout (ignored when staging_slots[row] < 0)
        physical_slots       i64   [rows]                      in  (<0 or >=num_pages*64 skips)
        staging_slots        i32   [rows]                      in  (<0 skips staging)
        staging_slot_stride  int64 BF16 elements between staging slots (0 when staging disabled with staging_slots < 0, or multiple of 8 >= 64*C)
        num_pages            int64 page capacity of kv_cache (bounds check: 0 <= slot < num_pages * 64)
        rows                 int32 runtime row count (>=0; 0 is a safe no-op)
    """
    layout, page_layout, _, channels, _ = _resolve_gqa_bms_layout(
        kv_heads=kv_heads, head_dim=head_dim, k_dim=k_dim, v_dim=v_dim, kv_format=kv_format
    )
    if layout.v_dim > 0:
        kernel = _GqaBmsOpenPackDualAot(layout, page_layout, channels)
        src_operands = (
            Operand("k", torch.bfloat16, f"[rows,{layout.kv_heads},{layout.k_dim}]"),
            Operand("v", torch.bfloat16, f"[rows,{layout.kv_heads},{layout.v_dim}]"),
        )
    else:
        kernel = _GqaBmsOpenPackSingleAot(layout, page_layout, channels)
        src_operands = (
            Operand("k", torch.bfloat16, f"[rows,{layout.kv_heads},{layout.k_dim}]"),
        )
    return compile_program(
        kernel,
        name=name,
        operands=(
            *src_operands,
            Operand("kv_cache", torch.uint8, f"[pages,{page_layout.page_stride_bytes}]", "inout"),
            Operand(
                "staging",
                torch.bfloat16,
                f"[staging_slots,{KV_BMS_SEAL_ROWS},{channels}]",
                "inout",
            ),
            Operand("physical_slots", torch.int64, "[rows]", align=8),
            Operand("staging_slots", torch.int32, "[rows]", align=4),
        ),
        scalars=(
            Scalar(
                "staging_slot_stride",
                "int64",
                f"BF16 elements between staging slots (0 when staging disabled with staging_slots < 0, "
                f"or multiple of 8 >= {KV_BMS_SEAL_ROWS * channels})",
            ),
            Scalar("num_pages", "int64", "kv_cache pool page count (bounds check: slot < num_pages * 64)"),
            Scalar("rows"),
        ),
        key=(
            "sealkv_i4_v2_shared403",
            "open_pack",
            layout.kv_heads,
            layout.k_dim,
            layout.v_dim,
            layout.k_fmt,
            layout.v_fmt,
        ),
        geometry=_bms_geometry_dict(layout, page_layout, channels, kv_format, "open_pack"),
        validate_scalars=_make_open_pack_scalar_validator(KV_BMS_SEAL_ROWS * channels),
    )
