"""Shared AOT MLA BMS (``sealkv_i4``) open-page writer, staging sealer, and ``BmsLaunchRows`` sealer.

Reusable across all B5 MLA families (GLM 5.3 ``i4m:bf16`` / ``i4m:i8``, Mistral Large 4
RoPE ``i4m:bf16`` / ``i4m:i8`` + NoPE ``i4m``, GLM 5.3 Flash NoPE ``i4m``, ERNIE 5.5,
Kimi K3 / K3.1, and HY4 / HY4-flash).

Option (a) ``BmsLaunchRows`` contract (RFC #402 Appendix C, Review #1152 I1/I2 & #1157):

* Persistent open-page staging stays strictly ``[max_seqs][num_bms_layers][64][512]``
  (1 open page per request per BMS layer).
* :func:`compile_mla_bms_seal_from_launch_rows_aot` seals 64 contiguous BF16 rows from
  linear ``launch_rows[token_starts[i] .. token_starts[i] + 64]`` directly into
  ``cache[page_ids[i]]`` by delegating to #426 :class:`MlaBmsSeal` with
  ``staging_slot_stride = 512`` (zero duplicated sealing math, guaranteed G2 byte identity).
* :func:`compile_mla_bms_seal_aot` seals 64-row pages from persistent ``staging`` slots
  (leading mid-page-resume pages, call-final boundary pages, and post-commit decode pages).
* All sealers and open writers enforce ``0 <= page_id < num_pages`` (``num_pages: int64``)
  in-kernel and validate host scalars via :attr:`AotProgram.validate_scalars`
  (``staging_slot_stride % 8 == 0``, ``launch_rows_stride in (0, 512)``, ``num_pages >= 0``).
* All pool and staging offsets are computed in strict ``Int64`` arithmetic; live counts and
  strides never enter compile or cache keys.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial

import cuda.bindings.driver as cuda
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64

from b12x.attention._shared.kv_int_quant import (
    KV_BMS_BLOCK_ROWS,
    KV_BMS_PAGE_VERSION,
    KV_BMS_SEAL_ROWS,
    BmsPageLayout,
    MlaRecordLayout,
    mla_bms_page_layout,
    mla_kv_cache_tag,
    mla_record_layout,
)
from b12x.attention._shared.mla.bms import (
    MLA_BMS_CHANNELS,
    MLA_BMS_SEAL_ROWS,
    MlaBmsOpenWrite,
    MlaBmsSeal,
)

from ._common import AotProgram, Operand, Scalar, compile_program
from .gqa_bms_seal import (
    validate_launch_rows_stride,
    validate_num_pages,
    validate_staging_slot_stride,
)

__all__ = [
    "MLA_BMS_CHANNELS",
    "compile_mla_bms_open_write_aot",
    "compile_mla_bms_seal_aot",
    "compile_mla_bms_seal_from_launch_rows_aot",
    "compile_mla_bms_seal_pages_aot",
    "mla_bms_seal_inventory",
    "mla_bms_writer_geometry",
    "mla_bms_writer_operands",
    "mla_bms_writer_scalars",
    "validate_launch_rows_stride",
    "validate_mla_bms_writer_scalars",
    "validate_num_pages",
    "validate_staging_slot_stride",
]

_VALID_ROPE_FMTS = (None, "bf16", "i8")


def _resolve_mla_bms_layout(rope_fmt: str | None) -> tuple[MlaRecordLayout, BmsPageLayout]:
    if rope_fmt not in _VALID_ROPE_FMTS:
        raise ValueError(
            f"MLA BMS rope_fmt must be one of {_VALID_ROPE_FMTS} (rotated MLA formats are unsupported), "
            f"got {rope_fmt!r}"
        )
    layout = mla_record_layout("i4m", rope_fmt)
    page_layout = mla_bms_page_layout(layout, page_rows=KV_BMS_SEAL_ROWS)
    return layout, page_layout


def _mla_bms_geometry(
    layout: MlaRecordLayout,
    page_layout: BmsPageLayout,
    mode: str,
) -> dict[str, object]:
    canonical = layout.content_fmt if layout.rope_fmt is None else f"{layout.content_fmt}:{layout.rope_fmt}"
    return {
        "kv_cache": canonical,
        "kv_cache_tag": mla_kv_cache_tag(layout),
        "bms_version": KV_BMS_PAGE_VERSION,
        "kv_bms_page_version": KV_BMS_PAGE_VERSION,
        "page_rows": KV_BMS_SEAL_ROWS,
        "block_rows": KV_BMS_BLOCK_ROWS,
        "record_bytes": layout.record_bytes,
        "header_bytes": page_layout.header_bytes,
        "page_stride_bytes": page_layout.page_stride_bytes,
        "rope_fmt": layout.rope_fmt,
        "staging_channels": MLA_BMS_CHANNELS,
        "staging_row_bytes": MLA_BMS_CHANNELS * 2,
        "mode": mode,
    }


def mla_bms_writer_operands() -> tuple[Operand, ...]:
    """Option (a) BMS staging + ``BmsLaunchRows`` operands appended to fused MLA writers."""
    return (
        Operand(
            "staging",
            torch.bfloat16,
            f"[staging_slots,{MLA_BMS_SEAL_ROWS},{MLA_BMS_CHANNELS}]",
            "inout",
            note="persistent open-page BF16 staging [max_seqs, num_bms_layers, 64, 512]; ignored when staging_slots[row] < 0",
        ),
        Operand(
            "staging_slots",
            torch.int32,
            "[rows]",
            align=4,
            note="staging slot index per row (<0 skips staging; rows with kv slots[row] < 0 skip KV, staging, and launch_rows)",
        ),
        Operand(
            "launch_rows",
            torch.bfloat16,
            f"[rows,{MLA_BMS_CHANNELS}]",
            "out",
            note="per-launch BF16 BMS rows [rows, 512] for prefill sealing; ignored when launch_rows_stride == 0",
        ),
    )


MLA_BMS_STAGING_SLOT_ELEMS = KV_BMS_SEAL_ROWS * MLA_BMS_CHANNELS


def mla_bms_writer_scalars() -> tuple[Scalar, ...]:
    """Option (a) BMS stride scalars appended to fused MLA writers."""
    return (
        Scalar(
            "staging_slot_stride",
            "int64",
            f"BF16 elements between staging slots (0 disables staging when staging_slots < 0; "
            f"otherwise multiple of 8 and >= {MLA_BMS_STAGING_SLOT_ELEMS})",
        ),
        Scalar(
            "launch_rows_stride",
            "int64",
            f"BF16 elements between launch_rows rows (0 disables writes on decode; exactly {MLA_BMS_CHANNELS} on prefill)",
        ),
    )


def _validate_optional_staging_slot_stride(slot_stride: object) -> None:
    """Validate optional persistent staging stride (0 disabled, or multiple of 8 >= 32768)."""
    if isinstance(slot_stride, bool) or not isinstance(slot_stride, int):
        raise ValueError(f"staging_slot_stride must be an int, got {slot_stride!r}")
    if slot_stride == 0:
        validate_staging_slot_stride(slot_stride)
    else:
        validate_staging_slot_stride(slot_stride, min_stride=MLA_BMS_STAGING_SLOT_ELEMS)


def validate_mla_bms_writer_scalars(vals: Sequence[object]) -> None:
    """Host validator for fused MLA BMS writers (trailing ``staging_slot_stride``, ``launch_rows_stride``).

    ``staging_slot_stride == 0`` explicitly preserves disabled persistent staging
    (callers must pass ``staging_slots < 0`` / no staging writes); any positive stride
    must be a multiple of 8 and at least ``64 * 512 == 32768`` BF16 elements (one full
    64-row staging slot) so adjacent persistent slots cannot overlap.
    """
    _validate_optional_staging_slot_stride(vals[-2])
    validate_launch_rows_stride(vals[-1], min_channels=MLA_BMS_CHANNELS)


def mla_bms_writer_geometry(
    layout: MlaRecordLayout,
    page_layout: BmsPageLayout,
) -> dict[str, object]:
    """Extra manifest geometry keys recorded on fused MLA BMS writers."""
    return {
        "bms_version": KV_BMS_PAGE_VERSION,
        "kv_bms_page_version": KV_BMS_PAGE_VERSION,
        "header_bytes": page_layout.header_bytes,
        "page_stride_bytes": page_layout.page_stride_bytes,
        "staging_channels": MLA_BMS_CHANNELS,
        "staging_row_bytes": MLA_BMS_CHANNELS * 2,
        "rope_fmt": layout.rope_fmt,
    }


def _validate_count(count: object) -> int:
    if isinstance(count, bool) or not isinstance(count, int):
        raise ValueError(f"count must be an int, got {count!r}")
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")
    return count


def _validate_open_write_scalars(scalars: Sequence[object]) -> None:
    staging_slot_stride, num_pages, rows = scalars
    _validate_count(rows)
    _validate_optional_staging_slot_stride(staging_slot_stride)
    validate_num_pages(num_pages)


def _validate_staging_seal_scalars(scalars: Sequence[object]) -> None:
    staging_slot_stride, num_pages, count = scalars
    c = _validate_count(count)
    if c == 0 and not isinstance(staging_slot_stride, bool) and staging_slot_stride == 0:
        validate_staging_slot_stride(staging_slot_stride)
    else:
        validate_staging_slot_stride(staging_slot_stride, min_stride=MLA_BMS_STAGING_SLOT_ELEMS)
    validate_num_pages(num_pages)


def _validate_direct_seal_scalars(scalars: Sequence[object]) -> None:
    num_pages, count = scalars
    validate_num_pages(num_pages)
    _validate_count(count)


class _MlaBmsSealFromLaunchRowsAot:
    """Thin AOT adapter around #426 :class:`MlaBmsSeal` for Option (a) ``BmsLaunchRows``.

    Reads 64 contiguous rows starting at ``launch_rows[token_starts[i] .. token_starts[i] + 64]``
    where ``launch_rows`` is dense BF16 ``[rows, 512]``, reusing the exact ``MlaBmsSeal`` kernel
    with ``staging_slot_stride = 512``.
    """

    def __init__(self, layout: MlaRecordLayout):
        self._inner = MlaBmsSeal(layout)

    @cute.jit
    def __call__(
        self,
        launch_rows: cute.Pointer,
        cache: cute.Pointer,
        token_starts: cute.Pointer,
        page_ids: cute.Pointer,
        num_pages: Int64,
        count: Int32,
        stream: cuda.CUstream,
    ):
        self._inner(
            launch_rows,
            cache,
            token_starts,
            page_ids,
            Int64(MLA_BMS_CHANNELS),
            num_pages,
            count,
            stream,
        )


def compile_mla_bms_seal_aot(
    rope_fmt: str | None = "bf16",
    *,
    name: str = "mla_bms_seal",
) -> AotProgram:
    """Compile an AOT 64-token MLA BMS page sealer reading from persistent open-page BF16 staging.

    ABI::

        staging              bf16  [staging_slots,64,512]      in
        cache                u8    [pages,page_stride_bytes]   inout
        source_slots         i32   [count]                     in  (<0 skips)
        page_ids             i32   [count]                     in  (<0 or >=num_pages skips)
        staging_slot_stride  int64 BF16 elements between source slots (non-negative multiple of 8)
        num_pages            int64 cache pool page count (bounds check: 0 <= page_id < num_pages)
        count                int32 runtime number of pages to seal (0 is a safe no-op)
    """
    layout, page_layout = _resolve_mla_bms_layout(rope_fmt)
    kernel = MlaBmsSeal(layout)
    return compile_program(
        kernel,
        name=name,
        operands=(
            Operand("staging", torch.bfloat16, f"[staging_slots,{MLA_BMS_SEAL_ROWS},{MLA_BMS_CHANNELS}]"),
            Operand("cache", torch.uint8, f"[pages,{page_layout.page_stride_bytes}]", "inout"),
            Operand("source_slots", torch.int32, "[count]", align=4),
            Operand("page_ids", torch.int32, "[count]", align=4),
        ),
        scalars=(
            Scalar(
                "staging_slot_stride",
                "int64",
                "BF16 elements between source slots (multiple of 8 >= 32768 when count > 0; 0 allowed only when count == 0)",
            ),
            Scalar("num_pages", "int64", "cache pool page count (bounds check: 0 <= page_id < num_pages)"),
            Scalar("count"),
        ),
        key=("sealkv_i4_v2_shared426", "staging", rope_fmt),
        geometry=_mla_bms_geometry(layout, page_layout, "staging"),
        validate_scalars=_validate_staging_seal_scalars,
    )


compile_mla_bms_seal_pages_aot = compile_mla_bms_seal_aot


def compile_mla_bms_seal_from_launch_rows_aot(
    rope_fmt: str | None = "bf16",
    *,
    name: str = "mla_bms_seal_from_launch_rows",
) -> AotProgram:
    """Compile an AOT 64-token MLA BMS prefill sealer reading from linear ``BmsLaunchRows``.

    Seals 64 contiguous rows starting at ``launch_rows[token_starts[i] .. token_starts[i] + 64]``
    directly into ``cache[page_ids[i]]``, matching CuteAFD's ``BmsLaunchRows`` (``rows x 512 x 2``
    bytes) and ``BmsSeal::start >= 0``. Byte-identical to :func:`compile_mla_bms_seal_aot`
    (RFC #402 G2) because both execute the exact same :class:`MlaBmsSeal` kernel.

    Precondition (frozen Option (a) 2-scalar ABI shared with ``gqa_bms_seal.py`` and CuteAFD
    ``SEAL_FROM`` / ``PrefillSealer``): entries with ``token_starts[i] < 0`` are skipped; for
    every entry with ``token_starts[i] >= 0``, the host caller MUST guarantee
    ``0 <= token_starts[i]`` and ``token_starts[i] + 64 <= launch_rows.shape[0]`` (the kernel
    intentionally omits a ``rows`` scalar to keep the identical 2-scalar ABI across GQA and MLA).

    ABI::

        launch_rows   bf16  [rows,512]                  in
        cache         u8    [pages,page_stride_bytes]   inout
        token_starts  i32   [count]                     in  (<0 skips; caller guarantees start+64 <= rows)
        page_ids      i32   [count]                     in  (<0 or >=num_pages skips)
        num_pages     int64 cache pool page count (bounds check: 0 <= page_id < num_pages)
        count         int32 runtime number of pages to seal (>=0; 0 is a safe no-op)
    """
    layout, page_layout = _resolve_mla_bms_layout(rope_fmt)
    kernel = _MlaBmsSealFromLaunchRowsAot(layout)
    return compile_program(
        kernel,
        name=name,
        operands=(
            Operand("launch_rows", torch.bfloat16, f"[rows,{MLA_BMS_CHANNELS}]"),
            Operand("cache", torch.uint8, f"[pages,{page_layout.page_stride_bytes}]", "inout"),
            Operand(
                "token_starts",
                torch.int32,
                "[count]",
                align=4,
                note="<0 skips; caller guarantees token_starts[i] + 64 <= launch_rows.shape[0]",
            ),
            Operand("page_ids", torch.int32, "[count]", align=4),
        ),
        scalars=(
            Scalar("num_pages", "int64", "cache pool page count (bounds check: 0 <= page_id < num_pages)"),
            Scalar("count"),
        ),
        key=("sealkv_i4_v2_shared426", "launch_rows", rope_fmt),
        geometry=_mla_bms_geometry(layout, page_layout, "launch_rows"),
        validate_scalars=_validate_direct_seal_scalars,
    )


def compile_mla_bms_open_write_aot(
    rope_fmt: str | None = "bf16",
    *,
    name: str = "mla_bms_open_write",
) -> AotProgram:
    """Compile an AOT MLA BMS open-page writer (K1 open record + row-0 header zero + optional staging).

    Precondition (Review #1152 I1 page-crossing staging invariant): within a single launch, all
    rows sharing a non-negative ``staging_slots[row] == s`` must map to the same 64-token physical
    page (``physical_slots[row] // 64``). The runtime must split any page-crossing chunk at the
    64-token boundary and seal page ``N`` before reusing staging slot ``s`` for page ``N + 1``.
    Rows with ``staging_slots[row] < 0`` write their K1 open record (and zero headers on
    ``in_page == 0``) while skipping ``staging`` with zero dereference.

    ABI::

        latent               bf16  [rows,512]                  in
        rope                 bf16  [rows,64]                   in  (unused for NoPE)
        cache                u8    [pages,page_stride_bytes]   inout
        staging              bf16  [staging_slots,64,512]      inout (ignored when staging_slots[row] < 0)
        physical_slots       i64   [rows]                      in  (<0 or //64 >= num_pages skips)
        staging_slots        i32   [rows]                      in  (<0 skips staging)
        staging_slot_stride  int64 BF16 elements between staging slots (non-negative multiple of 8)
        num_pages            int64 cache pool page count (bounds check: 0 <= slot // 64 < num_pages)
        rows                 int32 runtime row count (0 is a safe no-op)
    """
    layout, page_layout = _resolve_mla_bms_layout(rope_fmt)
    kernel = MlaBmsOpenWrite(layout)
    return compile_program(
        kernel,
        name=name,
        operands=(
            Operand("latent", torch.bfloat16, f"[rows,{MLA_BMS_CHANNELS}]"),
            Operand("rope", torch.bfloat16, "[rows,64]", note="unused for NoPE"),
            Operand("cache", torch.uint8, f"[pages,{page_layout.page_stride_bytes}]", "inout"),
            Operand(
                "staging",
                torch.bfloat16,
                f"[staging_slots,{MLA_BMS_SEAL_ROWS},{MLA_BMS_CHANNELS}]",
                "inout",
                note="ignored when staging_slots[row] < 0",
            ),
            Operand("physical_slots", torch.int64, "[rows]", align=8),
            Operand(
            "staging_slots",
            torch.int32,
            "[rows]",
            align=4,
            note="staging slot index per row (<0 skips staging; rows with kv slots[row] < 0 skip KV, staging, and launch_rows)",
        ),
        ),
        scalars=(
            Scalar(
                "staging_slot_stride",
                "int64",
                "BF16 elements between staging slots (0 when staging disabled with staging_slots < 0, or multiple of 8 >= 32768)",
            ),
            Scalar("num_pages", "int64", "cache pool page count (bounds check: 0 <= slot // 64 < num_pages)"),
            Scalar("rows"),
        ),
        key=("sealkv_i4_v2_shared426", "open_write", rope_fmt),
        geometry=_mla_bms_geometry(layout, page_layout, "open_write"),
        validate_scalars=_validate_open_write_scalars,
    )


def mla_bms_seal_inventory(
    prefix: str,
    *,
    rope_fmts: Sequence[str | None],
    mixed_nope: bool = False,
    include_bms: bool = False,
) -> dict[str, tuple[int, partial]]:
    """Family-prefixed MLA BMS open-write / staging-seal / launch-rows-seal export inventory.

    Returns an empty mapping when ``include_bms=False`` so default inventories stay unchanged.
    """
    if not include_bms:
        return {}
    items: dict[str, tuple[int, partial]] = {}
    for rope_fmt in rope_fmts:
        layout, _ = _resolve_mla_bms_layout(rope_fmt)
        tag = f"_kv{mla_kv_cache_tag(layout)}"
        nope = "_nope" if (mixed_nope and rope_fmt is None) else ""
        open_name = f"{prefix}_mla_bms_open_write{nope}{tag}"
        seal_name = f"{prefix}_mla_bms_seal{nope}{tag}"
        seal_from_name = f"{prefix}_mla_bms_seal_from{nope}{tag}"
        items[open_name] = (
            4096,
            partial(compile_mla_bms_open_write_aot, rope_fmt=rope_fmt, name=open_name),
        )
        items[seal_name] = (
            64,
            partial(compile_mla_bms_seal_aot, rope_fmt=rope_fmt, name=seal_name),
        )
        items[seal_from_name] = (
            4096,
            partial(compile_mla_bms_seal_from_launch_rows_aot, rope_fmt=rope_fmt, name=seal_from_name),
        )
    return items
