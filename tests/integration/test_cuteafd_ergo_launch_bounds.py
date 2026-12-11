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


@pytest.mark.parametrize("fmt,width,topk", [("i8", 8192, 8), ("nvfp4r", 8192, 8), ("bf16", 128, 8)])
def test_expert_partial_grid_x_launch_bounds(monkeypatch, fmt, width, topk):
    from cutlass.base_dsl import ast_helpers
    from b12x.moe._shared.kernels.w4a16 import expert_partial

    op = expert_partial.ExpertPartial(width, topk, fmt, rotated=False)
    monkeypatch.setattr(expert_partial, "Int32", int)
    # If ExpertPartial.__call__ was already compiled in this process (a GPU test ran first), CuTe rewrote its
    # `if` in place to call ast_helpers.if_executor, which would emit an scf.if with no MLIR context. Run the
    # branch as plain Python instead. The rewritten code looks the executor up on ast_helpers at call time, so
    # that module is the one to patch (cutlass_ast_decorators only re-exports it). The real const_expr passes plain
    # Python values through, and the rewritten code rejects a stand-in such as bool, so it is left alone.
    monkeypatch.setattr(
        ast_helpers,
        "if_executor",
        lambda pred, then_block, else_block=None, write_args=(), *_a, **_kw: (
            then_block(*write_args) if pred else (else_block(*write_args) if else_block is not None else None)
        ),
    )
    kernel = Mock()
    monkeypatch.setattr(op, "row_kernel" if fmt == "nvfp4r" else "slab_kernel", kernel)
    monkeypatch.setattr(op, "_row_storage" if fmt == "nvfp4r" else "_slab_storage", Mock(return_value="S"))
    max_rows = 0x7FFF_FFFF // (topk * op.grid_z)
    assert op.max_region_rows == max_rows
    for region_rows, should_launch in ((-1, False), (0, False), (1, True), (max_rows, True), (max_rows + 1, False)):
        kernel.reset_mock()
        unwrap(type(op).__call__)(op, *([None] * 6), region_rows, 1024, 0, 0, None)
        assert kernel.call_count == int(should_launch)
        if should_launch:
            grid_x = region_rows * topk * op.grid_z
            assert 0 < grid_x < (1 << 31)
            kernel.return_value.launch.assert_called_with(
                grid=(grid_x, 1, 1), block=(256 if fmt == "nvfp4r" else op.threads, 1, 1), stream=None,
            )


@pytest.mark.parametrize("fmt", ["i8", "nvfp4r"])
def test_expert_partial_validate_scalars_rejects_grid_overflow(monkeypatch, fmt):
    from b12x.moe._shared.kernels.w4a16 import expert_partial

    captured = {}

    def _fake_compile(op, **kwargs):
        captured["op"] = op
        captured["validate_scalars"] = kwargs.get("validate_scalars")
        return kwargs

    monkeypatch.setattr(expert_partial, "compile_program", _fake_compile)
    expert_partial.compile_expert_partial_aot(width=8192, topk=8, format=fmt, rotated=False)
    validate = captured["validate_scalars"]
    max_rows = captured["op"].max_region_rows
    assert validate is not None
    validate((0, 0, 0, 0))
    validate((max_rows, max_rows, 0, 0))
    with pytest.raises(ValueError, match="grid.x overflow"):
        validate((max_rows + 1, max_rows + 1, 0, 0))


@pytest.mark.parametrize("topk", [1, 4, 16])
def test_ergo_tp_combine_rejects_topk_other_than_cluster(topk):
    # Phase 2 maps CTA c to columns 1024c..1024c+1023 (256 threads x 4): only top-8 covers 8192.
    with pytest.raises(ValueError, match="top-8"):
        ergo_tp.ErgoTpCombine(8192, topk, "bf16")


def _fake_device(monkeypatch, capability, *, offline, clusters):
    import torch

    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    monkeypatch.setattr(ergo_tp.aot_target, "is_offline", lambda: offline)
    probed = []
    monkeypatch.setattr(ergo_tp, "get_max_active_clusters", lambda n: probed.append(n) or clusters)
    return probed


@pytest.mark.parametrize("offline", [False, True])
def test_ergo_tp_cluster_refuses_pre_cluster_targets(monkeypatch, offline):
    _fake_device(monkeypatch, (8, 9), offline=offline, clusters=1)
    with pytest.raises(ValueError, match="sm_90\\+.*sm_89"):
        ergo_tp.require_ergo_tp_cluster()


def test_ergo_tp_cluster_refuses_device_without_an_8_cta_cluster(monkeypatch):
    probed = _fake_device(monkeypatch, (12, 0), offline=False, clusters=0)
    with pytest.raises(ValueError, match="co-schedules none"):
        ergo_tp.require_ergo_tp_cluster()
    assert probed == [8]


@pytest.mark.parametrize("capability", [(12, 0), (12, 1)])
def test_ergo_tp_cluster_accepts_sm12x(monkeypatch, capability):
    probed = _fake_device(monkeypatch, capability, offline=False, clusters=2)
    ergo_tp.require_ergo_tp_cluster()
    assert probed == [8]
    # Offline export: the target architecture alone decides; no device probe.
    probed = _fake_device(monkeypatch, capability, offline=True, clusters=0)
    ergo_tp.require_ergo_tp_cluster()
    assert probed == []


@pytest.mark.parametrize("live_rows", [False, True])
def test_ergo_tp_combine_export_checks_cluster_before_compiling(monkeypatch, live_rows):
    def refuse():
        raise ValueError("no 8-CTA cluster here")

    def never_compile(*_args, **_kwargs):
        raise AssertionError("compiled after a refused cluster check")

    monkeypatch.setattr(ergo_tp, "require_ergo_tp_cluster", refuse)
    monkeypatch.setattr(ergo_tp, "compile_program", never_compile)
    with pytest.raises(ValueError, match="no 8-CTA cluster here"):
        ergo_tp.compile_ergo_tp_combine_aot(format="bf16", live_rows=live_rows)
