"""CuteAFD #589: no data byte range of a carved shared-memory buffer may overlap its mbarriers.

An mbarrier's memory must never be reused as plain data without ``mbarrier.inval``. When another
process time-slices the GPU, a context switch restores the barrier words over whatever a kernel
stored there (#492: the ERNIE Quad prefill staged its output over its gather mbarriers).
"""
import importlib

import pytest

from b12x._lib.smem import check_mbarriers_clear_of_data


def test_check_accepts_disjoint_ranges():
    check_mbarriers_clear_of_data(
        "ring", [("full+empty", 65536, 65600)], [("stages", 0, 65536), ("carry", 65664, 98432)],
        total=98432,
    )


def test_check_rejects_the_492_shape():
    # Gather mbarriers in row 0's pad (q + 1152) under the 16 x 1024 B staged heads.
    with pytest.raises(AssertionError, match="staged output"):
        check_mbarriers_clear_of_data("quad", [("gather", 1152, 1168)], [("staged output", 0, 16384)])


@pytest.mark.parametrize(
    ("barriers", "data", "total"),
    [
        ([("b", 64, 72)], [("d", 71, 80)], None),  # one byte of overlap
        ([("b", 60, 68)], [], None),  # not 8-byte aligned
        ([("b", 64, 68)], [], None),  # not whole 8-byte words
        ([("b", 64, 80)], [], 72),  # past the buffer
        ([("b", 64, 72)], [("d", 72, 90)], 80),  # data past the buffer
    ],
)
def test_check_rejects_bad_layouts(barriers, data, total):
    with pytest.raises(AssertionError):
        check_mbarriers_clear_of_data("layout", barriers, data, total=total)


@pytest.mark.parametrize(
    ("barriers", "data", "match"),
    [
        ([("b", 72, 64)], [], "start > stop"),
        ([("b", 64, 72)], [("d", 90, 80)], "start > stop"),
        ([("b", -8, 8)], [], "negative"),
        ([("b", 64, 72)], [("d", -4, 8)], "negative"),
        ([("b", 64.0, 72)], [], "not an int"),
        ([("b", 64, "72")], [], "not an int"),
        ([("b", 64, 72)], [("d", 0, 8.5)], "not an int"),
        ([("b", True, 8)], [], "not an int"),
        ([("b", 64, 64)], [], "is empty"),
        ([("b", 64, 72)], [("d", 0)], "not .name, start, stop."),
        ([("b", 64, 80), ("c", 72, 88)], [], "overlap"),
        ([("c", 72, 88), ("b", 64, 80)], [], "overlap"),  # unordered input
        ([(5, 64, 72)], [], "not a str"),
    ],
)
def test_check_rejects_malformed_intervals(barriers, data, match):
    with pytest.raises(AssertionError, match=match):
        check_mbarriers_clear_of_data("layout", barriers, data)


def test_check_allows_empty_data_and_unordered_input():
    # Empty data ranges are no-ops; input order and data/data overlap are not constrained.
    check_mbarriers_clear_of_data(
        "layout", [("hi", 128, 136), ("lo", 64, 72)],
        [("late", 100, 120), ("empty", 64, 64), ("dead", 0, 64), ("reuse", 10, 50)], total=136,
    )


@pytest.mark.parametrize("max_live", [8, 16])
def test_gate_up_small_dyn_accepts_supported_live_rows(max_live):
    from b12x.integration.cuteafd._nvfp4_moe_dynamic import GateUpSmallDyn

    kernel = GateUpSmallDyn(inter=576, hidden=4608, experts=4, max_live=max_live)
    assert kernel.max_live == max_live


@pytest.mark.parametrize("max_live", [17, 0, -1])
def test_gate_up_small_dyn_rejects_unsupported_live_rows(max_live):
    from b12x.integration.cuteafd._nvfp4_moe_dynamic import GateUpSmallDyn

    with pytest.raises(ValueError, match="at most 16 live rows"):
        GateUpSmallDyn(inter=576, hidden=4608, experts=4, max_live=max_live)


@pytest.mark.parametrize(
    "module",
    [
        # Module-level checks of the fixed-geometry carved rings and staging strides.
        "b12x.gemm.trellis_linear._fitq_a8",
        "b12x.gemm.trellis_linear._fitq_prefill",
        "b12x.gemm.trellis_linear._prefill_wide",
        "b12x.integration.cuteafd._inkling2_mini_moe",
        "b12x.integration.cuteafd.ernie55_mla_dsa",
    ],
)
def test_module_layout_checks_hold(module):
    importlib.import_module(module)


def test_wide_prefill_rings_place_barriers_between_stages_and_carry():
    from b12x.gemm.trellis_linear import _prefill_wide as w

    for stages, stage_bytes, bar_off, sc_off in (
        (w._P128_STAGES, w._P128_STAGE_BYTES, w._P128_BAR_OFF, w._P128_SC_OFF),
        (w._P128X96_STAGES, w._P128X96_STAGE_BYTES, w._P128X96_BAR_OFF, w._P128X96_SC_OFF),
    ):
        assert stages * stage_bytes <= bar_off and bar_off + 16 * stages <= sc_off


def test_shared_input_dynamic_moe_rejects_topk_past_route_slots():
    # 32 route slots per route warp sit right before the pipeline mbarriers.
    torch = pytest.importorskip("torch")
    from b12x.moe.fused_moe._impl import _get_dynamic_kernel

    with pytest.raises(ValueError, match="top-k <= 32"):
        _get_dynamic_kernel(
            256, 1, 1024, 512, 33, 1, topk_ids_dtype=torch.int32, fast_math=False,
            quant_mode="nvfp4", share_input_across_experts=True,
        )


def test_dense_int_prefill_keeps_q_free_of_staging():
    """The gather mbarriers sit in Q row 0's pad, the #492 shape; only data-free Q keeps it safe."""
    import inspect

    from b12x.attention.dense_mla import _prefill_int as m

    source = inspect.getsource(m)
    assert source.count("storage.q.data_ptr() + Int32(MBAR_OFFSET), dtype=cutlass.Uint64") == 1
    # The output is staged in the record buffer, never over the dead Q rows.
    assert "coalesced_emit_16x512_u16_from_smem(\n                        kv_base," in source
    assert "coalesced_emit_16x512_u16_from_smem(q_" not in source
    assert "pad_row = Int32(1) + q_row_slot * Int32(4) + (head_idx >> Int32(2))" in source
