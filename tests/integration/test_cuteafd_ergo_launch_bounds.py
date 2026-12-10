"""Exercise native launcher control flow on CPU, before CuTe lowers it."""
from inspect import unwrap
from unittest.mock import Mock

import pytest

from b12x.integration.cuteafd import ergo_attention, ergo_mxfp4, ergo_residual, ergo_tp


@pytest.mark.parametrize("wrapper,pointers,extra", [
    (ergo_attention._Paged, 5, (0,)),
    (ergo_attention._Sliding, 7, ()),
])
@pytest.mark.parametrize("rows", [-1, 0, 1])
def test_attention_emits_work_only_for_positive_rows(monkeypatch, wrapper, pointers, extra, rows):
    monkeypatch.setattr(ergo_attention, "Int32", int)
    monkeypatch.setattr(ergo_attention.cute, "recast_ptr", Mock())
    attention = Mock()
    unwrap(wrapper.__call__)(wrapper(attention), *([None] * pointers), rows, *extra, None)
    assert attention.call_count == int(rows > 0)


def test_residual_launches_long_prefill_rows_on_grid_x(monkeypatch):
    monkeypatch.setattr(ergo_residual, "Int32", int)
    gate = ergo_residual.ErgoResidualGate()
    kernel = Mock()
    monkeypatch.setattr(gate, "kernel", kernel)
    for rows in (1, 65535, 65536):
        unwrap(type(gate).__call__)(gate, *([None] * 5), rows, None)
        kernel.return_value.launch.assert_called_with(grid=(rows, 32, 1), block=(256, 1, 1), stream=None)


@pytest.mark.parametrize("region_rows", [-1, 0, 1, 32, 33])
def test_mxfp4_launch_is_bounded_by_region_capacity(monkeypatch, region_rows):
    op = ergo_mxfp4.ErgoMxfp4Partials(672, "fp8", "bf16", max_rows=32)
    for name in ("Int32", "Int64"):
        monkeypatch.setattr(ergo_mxfp4, name, int)
    monkeypatch.setattr(ergo_mxfp4.cutlass, "min", min)
    monkeypatch.setattr(ergo_mxfp4.cute, "make_ptr", Mock())
    monkeypatch.setattr(ergo_mxfp4, "_aligned", ergo_mxfp4._size)
    monkeypatch.setattr(ergo_mxfp4, "_view", lambda operand: operand)
    stages = [Mock() for _ in range(5)]
    op.compact_ids, op.prep, op.quantize_input, op.up, op.down = stages
    scratch = Mock()
    scratch.toint.return_value = 0
    # The full input row count can exceed the rank's smaller region capacity.
    unwrap(type(op).__call__)(op, *([None] * 8), scratch, region_rows, 64, None)
    expected = int(0 < region_rows <= 32)
    assert scratch.toint.call_count == expected
    assert [stage.call_count for stage in stages] == [expected] * len(stages)


def test_shared_reply_imports_canonical_tp_scale_helper():
    # The additive Ergo role exports generic reply codecs as well as Ergo's
    # partials. They must share the same decoder without GPU initialization.
    from b12x.integration.cuteafd import _tp_partials
    from b12x.moe._shared.kernels.w4a16 import expert_reply

    assert expert_reply._ue8m0_scale is _tp_partials._ue8m0_scale
    assert ergo_mxfp4._ue8m0_scale is _tp_partials._ue8m0_scale


@pytest.mark.parametrize("fmt,expected_passes", [("bf16", 4), ("fp8", 2), ("nvfp4", 1), ("nvfp4r", 1), ("i8", 4), ("i8r", 4)])
def test_ergo_tp_combine_accepts_hidden_8192(fmt, expected_passes):
    op = ergo_tp.ErgoTpCombine(8192, 8, fmt)
    assert op.width == 8192
    assert op.passes == expected_passes


@pytest.mark.parametrize("bad_width", [128, 4096, 16384])
@pytest.mark.parametrize("fmt", ["bf16", "fp8", "nvfp4", "nvfp4r", "i8", "i8r"])
def test_ergo_tp_combine_rejects_unsupported_hidden_width(bad_width, fmt):
    with pytest.raises(ValueError, match="8192"):
        ergo_tp.ErgoTpCombine(bad_width, 8, fmt)
