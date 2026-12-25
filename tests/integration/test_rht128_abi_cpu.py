"""Private rotated GQA AOT contracts: cache identity, V-only i8:i4mr, exact-row ABI, scratch & bounds."""
from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest

from b12x.attention._shared.rht128 import RHT_LAYOUT_VERSION
from b12x.integration.cuteafd import (
    gqa_bms_rht128_post as shared,
    qwen4_attention as q4_attn,
    qwen4_rht128 as qwen,
    qwen4moe_core as moe_core,
    qwen_dense as dense,
)
from b12x.integration.cuteafd._common import (
    QWEN35_9B,
    QWEN38_27B,
    QWEN38_FLASH_NEXT,
    QWEN4_MOE,
)


def _capture(launch, **kw):
    return SimpleNamespace(launch=launch, **kw)


def _check_sig(record):
    assert list(inspect.signature(record.launch.__call__).parameters) == (
        [o.name for o in record.operands] + [s.name for s in record.scalars] + ["stream"]
    )


@pytest.mark.parametrize("dim", [128, 256])
@pytest.mark.parametrize("fmt", ["i4mr", "i8:i4mr"])
@pytest.mark.parametrize("live_rows", [False, True])
def test_shared_aot_contract(monkeypatch, dim, fmt, live_rows):
    monkeypatch.setattr(shared, "compile_program", _capture)
    post = shared.compile_gqa_rht128_post_aot(
        heads=4, kv_heads=2, dim=dim, kv_format=fmt, max_rows=65536, live_rows=live_rows
    )
    inverse = shared.compile_gqa_rht128_inverse_aot(
        heads=4, dim=dim, max_rows=65536, live_rows=live_rows
    )
    assert post.geometry["base_layout"] == fmt[:-1]
    post_names = [o.name for o in post.operands]
    if fmt == "i4mr":
        assert "k_signs" in post_names and "v_signs" in post_names
    else:
        assert "k_signs" not in post_names and "v_signs" in post_names
    for p in (post, inverse):
        _check_sig(p)
        names = [o.name for o in p.operands]
        assert "live" not in names
        assert p.geometry["rht_layout_version"] == RHT_LAYOUT_VERSION
        assert RHT_LAYOUT_VERSION in p.key
        if live_rows:
            assert p.geometry["live_rows"] is True
            assert names[-1] == "live_rows_ptr"
        else:
            assert "live_rows" not in p.geometry
            assert "live_rows_ptr" not in names
    for rows in (0, 65536):
        inverse.validate_scalars((rows,))
    for rows in (-1, 65537):
        with pytest.raises(ValueError):
            inverse.validate_scalars((rows,))
    with pytest.raises(ValueError):
        shared.compile_gqa_rht128_inverse_aot(heads=65536, dim=dim, max_rows=64)
    with pytest.raises(ValueError):
        shared.compile_gqa_rht128_post_aot(heads=65536, kv_heads=2, dim=dim, kv_format=fmt, max_rows=64)


@pytest.mark.parametrize("geom", [QWEN38_FLASH_NEXT, QWEN4_MOE])
@pytest.mark.parametrize("fmt", ["i4mr", "i8:i4mr"])
@pytest.mark.parametrize("live_rows", [False, True])
def test_qwen4_rht128_post_and_selected_abi_alignment(monkeypatch, geom, fmt, live_rows):
    monkeypatch.setattr(qwen, "compile_program", _capture)
    monkeypatch.setattr(q4_attn, "compile_program", _capture)
    base_fmt = fmt[:-1]

    base_post = q4_attn.compile_qwen4_attn_post_aot(geom, max_rows=4096, kv_format=base_fmt, live_rows=live_rows)
    rht_post = qwen.compile_qwen4_rht128_post_aot(geom, max_rows=4096, kv_format=fmt, live_rows=live_rows)
    _check_sig(rht_post)
    assert rht_post.name == base_post.name
    assert [s.name for s in rht_post.scalars] == [s.name for s in base_post.scalars] == [
        "rows", "staging_slot_stride", "launch_rows_stride"
    ]
    base_post_ptrs = [o.name for o in base_post.operands if o.name != "live_rows_ptr"]
    expected_signs = ["k_signs", "v_signs"] if fmt == "i4mr" else ["v_signs"]
    expected_post_ptrs = base_post_ptrs + expected_signs + (["live_rows_ptr"] if live_rows else [])
    assert [o.name for o in rht_post.operands] == expected_post_ptrs
    if not live_rows:
        assert len(rht_post.operands) == (20 if fmt == "i4mr" else 19)
        assert "live_rows" not in rht_post.geometry
    else:
        assert rht_post.geometry["live_rows"] is True
    for key in (
        "hidden", "heads", "kv_heads", "head_dim", "index_heads", "rope_dim", "rope_theta",
        "mrope_section", "record_bytes", "page_rows", "eps", "max_rows",
        "bms_version", "kv_bms_page_version", "header_bytes", "page_stride_bytes",
        "staging_channels", "staging_row_bytes",
    ):
        assert rht_post.geometry[key] == base_post.geometry[key], key
    assert rht_post.geometry["kv_format"] == fmt
    assert rht_post.geometry["kv_cache"] == fmt
    assert rht_post.geometry["base_layout"] == base_fmt
    assert rht_post.geometry["rht_layout_version"] == RHT_LAYOUT_VERSION

    for route, cap in (("decode", 64), ("prefill", 4096)):
        if live_rows and route == "prefill":
            with pytest.raises(ValueError, match="live_rows"):
                qwen.compile_qwen4_rht128_selected_attention_aot(
                    geom, max_rows=cap, kv_format=fmt, route=route, live_rows=True
                )
            continue
        base_gqa = q4_attn.compile_qwen4_sparse_gqa_aot(
            geom, max_rows=cap, kv_format=base_fmt, route=route, live_rows=live_rows
        )
        rht_gqa = qwen.compile_qwen4_rht128_selected_attention_aot(
            geom, max_rows=cap, kv_format=fmt, route=route, live_rows=live_rows
        )
        _check_sig(rht_gqa)
        assert rht_gqa.name == base_gqa.name
        assert [s.name for s in rht_gqa.scalars] == [s.name for s in base_gqa.scalars] == [
            "rows", "table_width", "table_stride", "plan_rows"
        ]
        base_gqa_ptrs = [o.name for o in base_gqa.operands if o.name != "live_rows_ptr"]
        expected_gqa_ptrs = base_gqa_ptrs + ["v_signs"] + (["live_rows_ptr"] if live_rows else [])
        assert [o.name for o in rht_gqa.operands] == expected_gqa_ptrs
        if not live_rows:
            assert len(rht_gqa.operands) == 8
            assert "live_rows" not in rht_gqa.geometry
        else:
            assert rht_gqa.geometry["live_rows"] is True
        # Fused inverse RHT eliminates the FP32 partial staging buffer completely:
        # m64 = 2,048 B, m4096 = 32,768 B (0 B extra scratch vs unrotated direct i4m!).
        expected_scratch = 2_048 if cap == 64 else 32_768
        assert rht_gqa.scratch["scratch"](cap) == expected_scratch
        if route == "prefill" or geom is QWEN4_MOE:
            assert rht_gqa.scratch["scratch"](cap) == base_gqa.scratch["scratch"](cap)
        for key in (
            "heads", "kv_heads", "head_dim", "width", "softmax_scale", "max_rows",
            "split_max_rows", "kv_warps", "record_bytes", "route",
            "bms_version", "header_bytes", "page_stride_bytes", "page_rows",
        ):
            assert rht_gqa.geometry[key] == base_gqa.geometry[key], key
        assert rht_gqa.geometry["kv_format"] == fmt
        assert rht_gqa.geometry["base_layout"] == base_fmt
        assert rht_gqa.geometry["rht_layout_version"] == RHT_LAYOUT_VERSION
        assert rht_gqa.geometry["splits"] == 1
        assert rht_gqa.geometry["inverse_fused"] is True
        if geom is QWEN4_MOE:
            assert rht_gqa.geometry["reduction"] == "direct"
        else:
            assert "reduction" not in rht_gqa.geometry
        if route == "decode":
            assert rht_gqa.geometry["attention_plan_capacity_rows"] == 64
            assert all(entry["scratch"] == 2_048 for entry in rht_gqa.geometry["attention_plan_scratch"])

    # Decode capacity > 64 refused fail-closed.
    with pytest.raises(ValueError, match="max_rows <= 64"):
        qwen.compile_qwen4_rht128_selected_attention_aot(geom, max_rows=128, kv_format=fmt, route="decode")


@pytest.mark.parametrize("width", [2112, 2113])
def test_selected_contract(monkeypatch, width):
    monkeypatch.setattr(qwen, "compile_program", _capture)
    args = dict(heads=4, kv_heads=2, dim=256, width=width, max_rows=64, kv_format="i4mr", scale=0.0625)
    p = qwen.compile_rht128_selected_attention_aot(**args)
    _check_sig(p)
    assert set(p.scratch) == {"scratch"}
    assert p.scratch["scratch"](64) == 2_048
    assert next(o.align for o in p.operands if o.name == "indices") == (16 if width % 4 == 0 else 4)
    assert [o.name for o in p.operands][-1] == "v_signs"
    assert "live_rows" not in p.geometry
    p.validate_scalars((64, 1, 0, 64))
    for vals in ((-1, 1, 0, 64), (65, 1, 0, 64), (1, -1, 0, 64), (1, 1, -1, 64), (1, 2**31, 0, 64), (1, 1, 0, -1)):
        with pytest.raises(ValueError):
            p.validate_scalars(vals)
    for scale in (0, -1, float("nan"), float("inf"), 1e100, 1e-100):
        with pytest.raises(ValueError):
            qwen.compile_rht128_selected_attention_aot(**dict(args, scale=scale))
    with pytest.raises(ValueError):
        qwen.compile_rht128_selected_attention_aot(**dict(args, max_rows=2**31 - 1, route="prefill"))
    with pytest.raises(ValueError):
        qwen.compile_qwen4_rht128_post_aot(g=object(), max_rows=64, kv_format="i4mr")


def test_qwen4moe_core_rht128_inventory_backwards_compat(monkeypatch):
    monkeypatch.setattr(qwen, "compile_program", _capture)
    base_inv = moe_core.program_inventory()
    bms_inv = moe_core.program_inventory(include_bms=True)
    rht_inv = moe_core.program_inventory(include_bms=True, include_rht128=True)
    # 46 core programs + the 3 #552 stage 3 programs; +10 BMS; +6 RHT_128.
    assert len(base_inv) == 49
    assert len(bms_inv) == 59
    assert len(rht_inv) == 65
    expected_rht = {
        "qwen4moe_attn_post_kv_i4mr",
        "qwen4moe_attn_post_kv_i8_i4mr",
        "qwen4moe_sparse_gqa_kv_i4mr_m64",
        "qwen4moe_sparse_gqa_kv_i4mr_m4096",
        "qwen4moe_sparse_gqa_kv_i8_i4mr_m64",
        "qwen4moe_sparse_gqa_kv_i8_i4mr_m4096",
    }
    assert set(rht_inv) - set(bms_inv) == expected_rht
    # No duplicate sealers for rotated formats (seals reuse base i4m / i8:i4m).
    assert not any("bms_seal" in name and "i4mr" in name for name in rht_inv)
    for name in sorted(expected_rht):
        cap, build = rht_inv[name]
        rec = build()
        assert rec.geometry["max_rows"] == cap
        assert "live_rows" not in rec.geometry
        if "sparse_gqa" in name:
            assert rec.scratch["scratch"](cap) == (2_048 if cap == 64 else 32_768)
            assert [o.name for o in rec.operands][-2:] == ["scratch", "v_signs"]
        else:
            if "i8_i4mr" in name:
                assert [o.name for o in rec.operands][-2:] == ["launch_rows", "v_signs"]
            else:
                assert [o.name for o in rec.operands][-3:] == ["launch_rows", "k_signs", "v_signs"]


@pytest.mark.parametrize("geom,m64_scratch,m4096_scratch", [
    (QWEN35_9B, 1_052_672, 67_371_008),
    (QWEN38_27B, 1_579_008, 101_056_512),
])
@pytest.mark.parametrize("fmt", ["i4mr", "i8:i4mr"])
@pytest.mark.parametrize("live_rows", [False, True])
def test_qwen_dense_rht128_abi_and_zero_extra_scratch(monkeypatch, geom, m64_scratch, m4096_scratch, fmt, live_rows):
    monkeypatch.setattr(dense, "compile_program", _capture)
    base_fmt = fmt[:-1]

    base_post = dense.compile_qwen_dense_post_aot(geom, max_rows=4096, kv_format=base_fmt)
    rht_post = dense.compile_qwen_dense_rht128_post_aot(
        geom, max_rows=4096, kv_format=fmt, live_rows=live_rows
    )
    _check_sig(rht_post)
    assert rht_post.name == base_post.name
    base_post_ptrs = [o.name for o in base_post.operands]
    expected_signs = ["k_signs", "v_signs"] if fmt == "i4mr" else ["v_signs"]
    assert [o.name for o in rht_post.operands] == (
        base_post_ptrs + expected_signs + (["live_rows_ptr"] if live_rows else [])
    )
    assert [s.name for s in rht_post.scalars] == [s.name for s in base_post.scalars] == [
        "rows", "staging_slot_stride", "launch_rows_stride"
    ]
    if not live_rows:
        assert "live_rows" not in rht_post.geometry
    else:
        assert rht_post.geometry["live_rows"] is True
    for key in (
        "hidden", "heads", "kv_heads", "head_dim", "in_width", "record_bytes",
        "max_rows", "rope_dim", "rope_theta", "indexed", "page_rows",
        "bms_version", "kv_bms_page_version", "header_bytes", "page_stride_bytes",
        "staging_channels", "staging_row_bytes",
    ):
        assert rht_post.geometry[key] == base_post.geometry[key], key
    assert rht_post.geometry["kv_format"] == fmt
    assert rht_post.geometry["kv_cache"] == fmt
    assert rht_post.geometry["base_layout"] == base_fmt
    assert rht_post.geometry["rht_layout_version"] == RHT_LAYOUT_VERSION

    for cap, expected_scratch in ((64, m64_scratch), (4096, m4096_scratch)):
        if live_rows and cap > 64:
            with pytest.raises(ValueError, match="live_rows"):
                dense.compile_qwen_dense_rht128_full_gqa_aot(
                    geom, max_rows=cap, max_splits=1, kv_format=fmt, live_rows=True
                )
            continue
        base_gqa = dense.compile_qwen_dense_full_gqa_aot(geom, max_rows=cap, max_splits=1, kv_format=base_fmt)
        rht_gqa = dense.compile_qwen_dense_rht128_full_gqa_aot(
            geom, max_rows=cap, max_splits=1, kv_format=fmt, live_rows=live_rows
        )
        _check_sig(rht_gqa)
        assert rht_gqa.name == base_gqa.name
        assert [o.name for o in rht_gqa.operands] == (
            [o.name for o in base_gqa.operands] + ["v_signs"] + (["live_rows_ptr"] if live_rows else [])
        )
        assert [s.name for s in rht_gqa.scalars] == [s.name for s in base_gqa.scalars] == [
            "rows", "table_stride", "splits"
        ]
        # 0 B extra scratch vs unrotated i4m / i8:i4m!
        assert rht_gqa.scratch["scratch"](cap) == expected_scratch
        assert rht_gqa.scratch["scratch"](cap) == base_gqa.scratch["scratch"](cap)
        for key in (
            "heads", "kv_heads", "head_dim", "page_rows", "record_bytes", "max_rows",
            "max_splits", "causal", "indexed", "empty_rows_zero", "split_chunk",
            "per_row_splits", "bms_version", "header_bytes", "page_stride_bytes",
        ):
            assert rht_gqa.geometry[key] == base_gqa.geometry[key], key
        assert rht_gqa.geometry["kv_format"] == fmt
        assert rht_gqa.geometry["base_layout"] == base_fmt
        assert rht_gqa.geometry["rht_layout_version"] == RHT_LAYOUT_VERSION
        if not live_rows:
            assert len(rht_gqa.operands) == 7
            assert "live_rows" not in rht_gqa.geometry
        else:
            assert rht_gqa.geometry["live_rows"] is True
        rht_gqa.validate_scalars((cap, 0, 1))
        for bad in ((-1, 0, 1), (cap + 1, 0, 1), (1, -1, 1), (1, 0, 0), (1, 0, 2)):
            with pytest.raises(ValueError):
                rht_gqa.validate_scalars(bad)

    # Fail closed on split_chunk > 0 and on unrotated dense entry points.
    with pytest.raises(ValueError, match="per_row_splits"):
        dense.compile_qwen_dense_rht128_full_gqa_aot(geom, max_rows=64, max_splits=4, kv_format=fmt, split_chunk=256)
    with pytest.raises(ValueError, match="RHT_128"):
        dense.compile_qwen_dense_post_aot(geom, max_rows=64, kv_format=fmt)
    with pytest.raises(ValueError, match="RHT_128"):
        dense.compile_qwen_dense_full_gqa_aot(geom, max_rows=64, kv_format=fmt)


@pytest.mark.parametrize("geom", [QWEN35_9B, QWEN38_27B])
@pytest.mark.parametrize("fmt,chunk", [("fp8", 0), ("i8", 512), ("i4mr", 0)])
def test_dense_gqa_explicit_wide_live(monkeypatch, geom, fmt, chunk):
    monkeypatch.setattr(dense, "compile_program", _capture)
    make = (dense.compile_qwen_dense_rht128_full_gqa_aot if fmt == "i4mr"
            else dense.compile_qwen_dense_full_gqa_aot)
    opts = dict(kv_format=fmt, max_splits=32 if chunk else 1, split_chunk=chunk)
    narrow = make(geom, max_rows=64, **opts)
    wide = make(geom, max_rows=128, decode=True, **opts)
    live = make(geom, max_rows=128, decode=True, live_rows=True, **opts)
    assert wide.key == (128, narrow.key[1])
    assert live.key == wide.key + ("live_rows",)
    assert wide.launch.attn.tokens == live.launch.inner.attn.tokens == 1
    assert wide.geometry["mode"] == live.geometry["mode"] == "decode"
    assert live.geometry["per_row_splits"] == bool(chunk)
    assert live.operands[:-1] == wide.operands == narrow.operands
    assert live.operands[-1].name == "live_rows_ptr"
    assert live.scratch["scratch"](128) == wide.scratch["scratch"](128)
    for record in (narrow, wide, live):
        _check_sig(record)
    with pytest.raises(ValueError, match="live_rows"):
        make(geom, max_rows=128, live_rows=True, **opts)
    if chunk:
        with pytest.raises(ValueError, match="row splits"):
            make(geom, max_rows=128, **opts)
    else:
        prefill = make(geom, max_rows=128, **opts)
        assert prefill.launch.attn.tokens > 1
        assert prefill.key != wide.key
