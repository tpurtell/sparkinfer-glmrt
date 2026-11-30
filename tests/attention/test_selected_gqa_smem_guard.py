"""Pre-AOT SMEM budget guard for selected-position paged forward kernels."""

from __future__ import annotations

import pytest

from b12x.attention._shared.gqa_int_cache import GQA_INT_FORMATS, integer_record_layout
from b12x.attention._shared.kv_int_quant import gqa_record_layout
from b12x.attention.paged._selected_forward import (
    _MAX_SELECTED_FORWARD_SMEM_BYTES,
    _SelectedPositionPagedForwardKernel,
)
from b12x.attention.paged.forward_extend_generic import PagedForwardKernel
from b12x.integration.cuteafd import QWEN38_FLASH_NEXT as QWEN4
from b12x.integration.cuteafd import qwen4_attention as qa


def _make_selected_kernel(
    *,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    selection_width: int,
    selection_groups: int,
    kv_warps: int,
    kv_format: str,
    direct_output: bool,
    planar: bool = False,
) -> _SelectedPositionPagedForwardKernel:
    page_size = 64
    fp8 = kv_format == "fp8"
    if kv_format in GQA_INT_FORMATS:
        if planar:
            k_fmt, _, v_fmt = kv_format.partition(":")
            k_layout = gqa_record_layout(kv_heads, head_dim, 0, k_fmt)
            v_layout = gqa_record_layout(kv_heads, head_dim, 0, v_fmt or k_fmt)
            key_strides = (page_size * k_layout.record_bytes, k_layout.record_bytes, 0)
            value_strides = (page_size * v_layout.record_bytes, v_layout.record_bytes, 0)
            int_layout, int_value_layout = k_layout, v_layout
        else:
            int_layout = integer_record_layout(kv_heads, head_dim, head_dim, kv_format)
            int_value_layout = None
            key_strides = (page_size * int_layout.record_bytes, int_layout.record_bytes, 0)
            value_strides = key_strides
    else:
        int_layout = None
        int_value_layout = None
        token_stride = kv_heads * head_dim + (kv_heads * 4 if fp8 else 0)
        key_strides = (page_size * token_stride, token_stride, head_dim)
        value_strides = key_strides

    return PagedForwardKernel.selected_positions(
        q_heads=q_heads,
        kv_heads=kv_heads,
        kv_is_fp8=fp8,
        direct_output=direct_output,
        kv_warps=kv_warps,
        page_size=page_size,
        key_strides=key_strides,
        value_strides=value_strides,
        selection_width=selection_width,
        head_dim=head_dim,
        selection_groups=selection_groups,
        inline_scale_offsets=(kv_heads * head_dim, kv_heads * head_dim) if fp8 else None,
        int_layout=int_layout,
        int_value_layout=int_value_layout,
    )


@pytest.mark.parametrize("kv_format", GQA_INT_FORMATS)
@pytest.mark.parametrize("route", ("prefill", "decode"))
def test_qwen4_d256_int_kv_warps4_fails_closed_pre_aot(monkeypatch, kv_format: str, route: str) -> None:
    """Qwen4 D256 integer KV with kv_warps=4 overflows 101,376 B SMEM and fails before AOT compile."""
    compile_calls = []
    monkeypatch.setattr(qa, "compile_program", lambda *args, **kwargs: compile_calls.append(args))

    kwargs = dict(max_rows=16, kv_format=kv_format, route=route)
    if route == "prefill":
        kwargs["direct_kv_warps"] = 4
    else:
        kwargs["split_kv_warps"] = 4

    # Fails inside _SparseGqa -> _SelectedPositionPagedForwardKernel before compile_program().
    with pytest.raises(ValueError) as exc_info:
        qa.compile_qwen4_sparse_gqa_aot(QWEN4, **kwargs)
    assert compile_calls == []

    # Also verify unpatched public entry point fails pre-AOT without CUDA.
    monkeypatch.undo()
    with pytest.raises(ValueError) as direct_exc_info:
        qa.compile_qwen4_sparse_gqa_aot(QWEN4, **kwargs)
    assert str(direct_exc_info.value) == str(exc_info.value)
    message = str(exc_info.value)
    assert "kv_warps=4" in message
    assert "head_dim=256" in message
    assert f"kv_format={kv_format!r}" in message
    assert str(_MAX_SELECTED_FORWARD_SMEM_BYTES) in message
    assert "kv_warps=2" in message


@pytest.mark.parametrize("kv_format", GQA_INT_FORMATS)
@pytest.mark.parametrize("planar", (False, True))
def test_selected_positions_d256_int_kv_warps4_fails_closed(kv_format: str, planar: bool) -> None:
    """Both interleaved and planar D256 integer layouts enforce the SMEM limit pre-AOT."""
    with pytest.raises(ValueError) as exc_info:
        _make_selected_kernel(
            q_heads=24,
            kv_heads=2,
            head_dim=256,
            selection_width=2051,
            selection_groups=1,
            kv_warps=4,
            kv_format=kv_format,
            direct_output=True,
            planar=planar,
        )
    message = str(exc_info.value)
    assert "kv_warps=4" in message
    assert "head_dim=256" in message
    assert f"kv_format={kv_format!r}" in message
    assert str(_MAX_SELECTED_FORWARD_SMEM_BYTES) in message
    assert "kv_warps=2" in message


@pytest.mark.parametrize("kv_format", ("bf16", "fp8", *GQA_INT_FORMATS))
@pytest.mark.parametrize("kv_warps", (1, 2))
@pytest.mark.parametrize("route", ("decode", "prefill"))
def test_qwen4_d256_default_and_kv_warps1_remain_within_smem_limit(
    monkeypatch,
    kv_format: str,
    kv_warps: int,
    route: str,
) -> None:
    """Qwen4 D256 kv_warps=2 default (and kv_warps=1) construct pre-AOT with static SMEM <= 101,376 B."""
    captured = {}

    def fake_compile_program(launch, *, name, operands, scalars, key, geometry=None, scratch=None, doc="", version=1):
        captured["launch"] = launch
        captured["geometry"] = geometry
        return {"launch": launch, "geometry": geometry}

    monkeypatch.setattr(qa, "compile_program", fake_compile_program)
    prog = qa.compile_qwen4_sparse_gqa_aot(
        QWEN4,
        max_rows=16,
        direct_kv_warps=kv_warps,
        split_kv_warps=kv_warps,
        kv_format=kv_format,
        route=route,
    )
    launch = prog["launch"]
    assert launch.split.static_smem_bytes() <= _MAX_SELECTED_FORWARD_SMEM_BYTES
    if route == "prefill":
        assert launch.direct is not None
        assert launch.direct.static_smem_bytes() <= _MAX_SELECTED_FORWARD_SMEM_BYTES


@pytest.mark.parametrize("kv_format", ("bf16", "fp8"))
@pytest.mark.parametrize("route", ("decode", "prefill"))
def test_qwen4_d256_bf16_fp8_kv_warps4_still_allowed(monkeypatch, kv_format: str, route: str) -> None:
    """BF16/FP8 D256 kv_warps=4 has no raw staging buffers (88,496 B <= 101,376 B) and stays valid."""
    monkeypatch.setattr(qa, "compile_program", lambda launch, **kwargs: launch)
    launch = qa.compile_qwen4_sparse_gqa_aot(
        QWEN4,
        max_rows=16,
        direct_kv_warps=4,
        split_kv_warps=4,
        kv_format=kv_format,
        route=route,
    )
    assert launch.split.static_smem_bytes() <= _MAX_SELECTED_FORWARD_SMEM_BYTES
    if route == "prefill":
        assert launch.direct is not None
        assert launch.direct.static_smem_bytes() <= _MAX_SELECTED_FORWARD_SMEM_BYTES


@pytest.mark.parametrize(
    ("q_heads", "kv_heads", "selection_width", "selection_groups"),
    [
        (64, 4, 4104, 4),  # Step-5 CSA
        (32, 2, 512, 1),   # Step-5 SWA
    ],
)
@pytest.mark.parametrize("kv_format", ("bf16", "fp8", *GQA_INT_FORMATS))
@pytest.mark.parametrize("kv_warps", (2, 4))
def test_step5_d192_remains_accepted(
    q_heads: int,
    kv_heads: int,
    selection_width: int,
    selection_groups: int,
    kv_format: str,
    kv_warps: int,
) -> None:
    """Step-5 D192 CSA/SWA fits comfortably inside the 101,376 B static SMEM ceiling."""
    kernel = _make_selected_kernel(
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=192,
        selection_width=selection_width,
        selection_groups=selection_groups,
        kv_warps=kv_warps,
        kv_format=kv_format,
        direct_output=True,
        planar=kv_format in GQA_INT_FORMATS,
    )
    assert kernel.static_smem_bytes() <= _MAX_SELECTED_FORWARD_SMEM_BYTES


@pytest.mark.parametrize(
    ("q_heads", "kv_heads", "head_dim", "selection_width", "selection_groups", "kv_format", "planar", "expected_bytes"),
    [
        (24, 2, 256, QWEN4.sparse_topk, 1, "bf16", False, 52_928),
        (24, 2, 256, QWEN4.sparse_topk, 1, "i4", False, 62_144),
        (24, 2, 256, QWEN4.sparse_topk, 1, "i8:i4", False, 66_240),
        (24, 2, 256, QWEN4.sparse_topk, 1, "i8", False, 70_336),
        (64, 4, 192, 4104, 4, "i4", True, 41_040),
        (64, 4, 192, 4104, 4, "i8:i4", True, 44_112),
        (64, 4, 192, 4104, 4, "i8", True, 47_184),
        (32, 2, 192, 512, 1, "i8", True, 46_288),
    ],
)
def test_static_smem_bytes_matches_compiled_layouts(
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    selection_width: int,
    selection_groups: int,
    kv_format: str,
    planar: bool,
    expected_bytes: int,
) -> None:
    """Verify exact aligned static SMEM calculation against compiled AOT allocations."""
    kernel = _make_selected_kernel(
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        selection_width=selection_width,
        selection_groups=selection_groups,
        kv_warps=2,
        kv_format=kv_format,
        direct_output=True,
        planar=planar,
    )
    assert kernel.static_smem_bytes() == expected_bytes

