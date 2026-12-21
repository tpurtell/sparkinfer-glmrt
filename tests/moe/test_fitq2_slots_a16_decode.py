"""#1053 ticket (d): the FITQ 2.0 slot ABI on the A16 decode (SM120 C6 dedicated + generic), bitwise on the GPU.

Oracle: ``test_fitq_routed_experts.reference_fitq_routed_moe`` (the independent A16 routed oracle; K64 FP32 order;
ungated layers: ``test_nemochonk_ungated_fitq.reference_ungated_fitq_routed_moe``), per expert, so it takes any number
of codes. Every layer of the fixed set (DESIGN-1053 section 5.1: T1-T6, #1054's
11 scored pairs, every code alone for F) and every pattern runs through the class binary of its codes, on the
kernel the planner picks (SM120: C6 when every code has a C6 body, else generic; SM121: generic):

- every row of the engine decode rows equals its single-row run on a capacity-1 program, and both equal the oracle;
- for each capacity in {16, 80, 128} (128: generic only, as the paired planner), the captured graph of every row
  count in the ladder replays bitwise with poisoned scratch and the tail untouched, no allocation, under frozen
  kernel resolution (the A16 decode runs exact rows: the paired A16 programs have no live-rows form);
- the permuted slot order gives the same bits; layers with different code subsets replay in one graph on one binary;
  a layer gives the same bits on every class binary that holds its codes, and on C6 and generic alike;
- both tile orders (input-major and N64-major).
Engine geometry Qwen4-35B-A3B (H2048 I512, top-8 of 16 experts here); GLM Flash and NemoChonk (ungated, generic)
spot sets.
"""
from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.activations import CLAMPED_RELU2
from b12x.moe._shared.kernels.w4a16.fitq2_slots import (
    a16s_plan,
    compile_fitq2_slots,
    make_slot_buffers,
    run_bound_mixed_trellis_slots,
)
from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
from b12x.moe._shared.kernels.w4a16.mixed_trellis import compile_mixed_trellis
from tests.moe import test_fitq2_slots_a8_decode as a8t
from tests.moe import test_fitq_routed_experts as base
from tests.moe.test_mul1_routed_experts import _sm12x_available, assert_bitwise_equal
from tests.moe.test_nemochonk_ungated_fitq import reference_ungated_fitq_routed_moe

pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120 or SM121 GPU")

# The A16 decode also decodes fq5 (the INT8 decode refuses it).
a8t.MARKERS.setdefault("fq5", 1035)
a8t.SETS.setdefault("P:fq4+fq5", ("fq4", "fq5"))
MARKERS = a8t.MARKERS
TRIPLES = a8t.TRIPLES
PAIRS = a8t.PAIRS + [("fq4", "fq5")]
SETS = {**TRIPLES, **{f"P:{a}+{b}": (a, b) for a, b in PAIRS}}
ORDERS = a8t.ORDERS
QWEN, GLMF, NEMO = a8t.QWEN, a8t.GLMF, a8t.NEMO
EXPERTS, TOP_K, ROWS = a8t.EXPERTS, a8t.TOP_K, 80
CAPACITIES = (16, 80, 128)
LADDER = (1, 2, 3, 8, 9, 16, 17, 33, 64, 79, 80, 128)
make_layer, build_layer, inputs, poison, bind = a8t.make_layer, a8t.build_layer, a8t.inputs, a8t.poison, a8t.bind


def _sm120() -> bool:
    return torch.cuda.get_device_capability(torch.cuda.current_device()) == (12, 0)


def _out_dtype():
    return "fp32" if _sm120() else "bf16"


def patterns(set_name: str) -> list[str]:
    codes = SETS[set_name]
    out = ["hi25", "hi75"] if len(codes) == 2 else ["run2", "equal", "subset"]
    return out + ["split", "aligned", "perm"] + [f"one:{c}" for c in a8t.by_bytes(codes)]


def plan(codes, capacity, *, kernel=None, gated=True):
    """``(slot_kernel, slot_class)`` the planner takes for these codes at this capacity on this GPU."""
    c6_ok = _sm120() and gated and capacity <= 80
    return a16s_plan(tuple(MARKERS[c] for c in codes), slot_kernel=kernel, c6_ok=c6_ok)


_LAUNCH: dict = {}


def launch_for(kernel, slot_class, capacity, shape, *, order="input_major", gated=True, experts=EXPERTS,
               top_k=TOP_K, srow_bytes=4):
    key = (kernel, slot_class, capacity, shape[:2], order, gated, experts, top_k, srow_bytes)
    if key not in _LAUNCH:
        device = torch.device("cuda", torch.cuda.current_device())
        props = torch.cuda.get_device_properties(device)
        hidden, inter, tile = shape
        slots = max_packed_route_slots(capacity * top_k, 8, experts)
        kw = dict(size_m=capacity, hidden_size=hidden, intermediate_size=inter, route_num_experts=experts,
                  top_k=top_k, max_m_blocks=(slots + 7) // 8, sms=int(props.multi_processor_count),
                  workspace_sms=int(props.multi_processor_count),
                  max_shared_mem=int(props.shared_memory_per_block_optin), force_tile_config=tile,
                  trellis_codebook="fitq", moe_block_size=8, rotation_input_dtype="bf16",
                  full_rotation_output_dtype=_out_dtype(), direct_topk_routes=False, activations="a16",
                  a8_decode=False, tile_order=order, fitq_srow_bytes=srow_bytes,
                  activation="silu" if gated else CLAMPED_RELU2, swiglu_limit=None if gated else 16.0)
        launch = compile_fitq2_slots(slot_class=slot_class, slot_kernel=kernel, **kw)
        assert (launch.slot_kernel, launch.slot_class, launch.tile_order) == (kernel, slot_class, order)
        assert launch.path == "a16_decode" and not launch.live_rows
        _LAUNCH[key] = (launch, make_slot_buffers(launch, device=device, sms=int(props.multi_processor_count)))
    return _LAUNCH[key]


def oracle(x, ids, w, gate, up, down, rotations, *, gated=True):
    if not gated:
        return reference_ungated_fitq_routed_moe(
            x, ids, w, up, down, rotations, activation=CLAMPED_RELU2, swiglu_limit=16.0,
            output_dtype=torch.float32 if _out_dtype() == "fp32" else torch.bfloat16, tile_k=64)
    return base.reference_fitq_routed_moe(
        x, ids, w, gate, up, down, rotations, activation="silu" if gated else CLAMPED_RELU2,
        swiglu_limit=None if gated else 16.0,
        output_dtype=torch.float32 if _out_dtype() == "fp32" else torch.bfloat16, tile_k=64)


def run(launch, buffers, b, x, ids, w, rows):
    poison(buffers)
    buffers.output.fill_(float("nan"))
    out = run_bound_mixed_trellis_slots(x[:rows].contiguous(), w[:rows].contiguous(), ids[:rows].contiguous(), b,
                                        buffers)
    return out


def single_rows(layer, codes, shape, x, ids, w, *, order, kernel=None, gated=True):
    """Every row alone on the capacity-1 program."""
    sk, cls = plan(codes, 1, kernel=kernel, gated=gated)
    launch, buffers = launch_for(sk, cls, 1, shape, order=order, gated=gated)
    b = bind(layer, launch)
    out = []
    for r in range(x.shape[0]):
        out.append(run(launch, buffers, b, x[r:r + 1], ids[r:r + 1], w[r:r + 1], 1).clone())
    torch.cuda.synchronize()
    return torch.cat(out)


def graph_ladder(layer, codes, shape, x, ids, w, want, label, *, order, kernel=None, gated=True, caps=CAPACITIES):
    """Per capacity, every ladder row count through a captured graph of that capacity's program, bitwise against
    ``want`` (the single-row runs), poisoned scratch, untouched tail, no allocation."""
    for cap in caps:
        if cap == 128 and kernel == "c6":
            continue
        sk, cls = plan(codes, cap, kernel=kernel, gated=gated)
        launch, buffers = launch_for(sk, cls, cap, shape, order=order, gated=gated)
        b = bind(layer, launch)
        for rows in [r for r in LADDER if r <= min(cap, x.shape[0])]:
            xr, wr, ir = x[:rows].contiguous(), w[:rows].contiguous(), ids[:rows].contiguous()
            run_bound_mixed_trellis_slots(xr, wr, ir, b, buffers)
            torch.cuda.synchronize()
            with kernel_resolution_guard(f"slot a16 decode cap={cap} rows={rows}"):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    run_bound_mixed_trellis_slots(xr, wr, ir, b, buffers)
                for _ in range(2):
                    poison(buffers)
                    buffers.output.fill_(float("nan"))
                    before = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
                    graph.replay()
                    torch.cuda.synchronize()
                    assert torch.cuda.memory_stats()["allocated_bytes.all.allocated"] == before
                    assert_bitwise_equal(buffers.output[:rows], want[:rows],
                                         f"{label} {sk}/{cls} cap={cap} rows={rows}: vs the single-row runs")
                    if rows < cap:
                        assert torch.isnan(buffers.output[rows:cap]).all(), f"{label} cap={cap} rows={rows}: tail"
            del graph


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("set_name", list(SETS))
def test_a16_slots_fixed_set_bitwise(set_name, order):
    x, ids, w = inputs(QWEN[0], 1_053_100 + sum(MARKERS[c] for c in SETS[set_name]), rows=ROWS)
    results = {}
    for pattern in patterns(set_name):
        codes, fc1, fc2 = make_layer(set_name, pattern)
        layer, (gate, up, down, rotations) = build_layer(QWEN, codes, fc1, fc2, order=order)
        label = f"{set_name} {pattern} {order} codes {codes}"
        want = oracle(x, ids, w, gate, up, down, rotations)
        alone = single_rows(layer, codes, QWEN, x, ids, w, order=order)
        assert_bitwise_equal(alone, want, f"{label}: single-row runs vs the CPU A16 oracle")
        graph_ladder(layer, codes, QWEN, x, ids, w, want, label, order=order)
        results[pattern] = want
    base_pattern = "run2" if "run2" in results else "hi25"
    codes, fc1, fc2 = make_layer(set_name, base_pattern)
    pc, p1, p2 = make_layer(set_name, "perm")
    assert pc != codes and all(pc[p1[e]] == codes[fc1[e]] and pc[p2[e]] == codes[fc2[e]] for e in range(EXPERTS))
    assert torch.equal(results["perm"].view(torch.int16), results[base_pattern].view(torch.int16)), \
        f"{set_name}: permuted slot order changed the bits"


@pytest.mark.parametrize("set_name", ["T1", "T5", "T6", "P:fq0p75+fq1p25", "T4"])
def test_a16_slots_c6_and_generic_same_bits(set_name):
    """SM120: a C6-eligible layer gives the same bits on the C6 and the generic class binaries (both on slots)."""
    if not _sm120():
        pytest.skip("C6 runs on SM120 only")
    codes, fc1, fc2 = make_layer(set_name, "run2" if len(SETS[set_name]) > 2 else "hi75")
    x, ids, w = inputs(QWEN[0], 1_053_200, rows=ROWS)
    layer, orc = build_layer(QWEN, codes, fc1, fc2)
    want = oracle(x, ids, w, *orc)
    for kernel in ("c6", "generic"):
        for cap in (1, 16, 80):
            sk, cls = plan(codes, cap, kernel=kernel)
            launch, buffers = launch_for(sk, cls, cap, QWEN)
            got = run(launch, buffers, bind(layer, launch), x, ids, w, cap).clone()
            torch.cuda.synchronize()
            assert_bitwise_equal(got, want[:cap], f"{set_name} {kernel}/{cls} cap={cap}")


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("kernel", ["c6", "generic"])
def test_a16_slots_layers_with_different_subsets_share_one_binary_in_one_graph(kernel, order):
    """Three layers of T5's class (four codes; its first and last code; one code) bound to one binary, replayed in
    one captured graph with their own buffers: each bitwise."""
    if kernel == "c6" and not _sm120():
        pytest.skip("C6 runs on SM120 only")
    x, ids, w = inputs(QWEN[0], 1_053_300, rows=16)
    specs = [make_layer("T5", "run2"), make_layer("T5", "subset"), make_layer("T5", "one:fq1p25")]
    _, cls = plan(specs[0][0], 16, kernel=kernel)
    launch, _ = launch_for(kernel, cls, 16, QWEN, order=order)
    props = torch.cuda.get_device_properties(x.device)
    runs, wants = [], []
    for codes, fc1, fc2 in specs:
        layer, orc = build_layer(QWEN, codes, fc1, fc2, order=order)
        b = bind(layer, launch)
        buffers = make_slot_buffers(launch, device=x.device, sms=int(props.multi_processor_count))
        runs.append((b, buffers))
        wants.append(oracle(x, ids, w, *orc))
    for b, buffers in runs:
        run_bound_mixed_trellis_slots(x, w, ids, b, buffers)
    torch.cuda.synchronize()
    with kernel_resolution_guard("a16 slot layers in one graph"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for b, buffers in runs:
                run_bound_mixed_trellis_slots(x, w, ids, b, buffers)
        for _, buffers in runs:
            poison(buffers)
            buffers.output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
    for (b, buffers), want in zip(runs, wants, strict=True):
        assert_bitwise_equal(buffers.output, want, f"{kernel} layer {b.codes} in a shared graph")


@pytest.mark.parametrize("kernel", ["c6", "generic"])
@pytest.mark.parametrize("set_name", ["T1", "P:fq1p5+fq2", "T4"])
def test_a16_slots_same_bits_on_every_class_holding_the_codes(set_name, kernel):
    """A layer's output does not depend on the class binary that runs it (ring depths and sizing never change the
    bits)."""
    if kernel == "c6" and not _sm120():
        pytest.skip("C6 runs on SM120 only")
    codes, fc1, fc2 = make_layer(set_name, "run2" if len(SETS[set_name]) > 2 else "hi75")
    _, own = plan(codes, 16, kernel=kernel)
    x, ids, w = inputs(QWEN[0], 1_053_400, rows=ROWS)
    layer, orc = build_layer(QWEN, codes, fc1, fc2)
    want = oracle(x, ids, w, *orc)
    for slot_class in ("L", "M", "H")[("L", "M", "H").index(own):]:
        for cap in (1, 16, 80):
            launch, buffers = launch_for(kernel, slot_class, cap, QWEN)
            got = run(launch, buffers, bind(layer, launch), x, ids, w, cap).clone()
            torch.cuda.synchronize()
            assert_bitwise_equal(got, want[:cap], f"{set_name} on {kernel} class {slot_class} cap={cap}")


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("set_name", ["T1", "T6", "P:fq3p5+fq4p5"])
def test_a16_slots_glmf_bitwise(set_name, order):
    codes, fc1, fc2 = make_layer(set_name, "split")
    layer, orc = build_layer(GLMF, codes, fc1, fc2, order=order)
    x, ids, w = inputs(GLMF[0], 1_053_500, rows=ROWS)
    want = oracle(x, ids, w, *orc)
    for cap in (1, 80):
        sk, cls = plan(codes, cap)
        launch, buffers = launch_for(sk, cls, cap, GLMF, order=order)
        got = run(launch, buffers, bind(layer, launch), x, ids, w, cap).clone()
        torch.cuda.synchronize()
        assert_bitwise_equal(got, want[:cap], f"glmf {set_name} {order} {sk}/{cls} cap={cap}")


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("set_name", ["T2", "T5", "T6"])
def test_a16_slots_ungated_nemochonk_bitwise(set_name, order):
    """Ungated (clamped ReLU^2) layers run the generic kernel (C6 is gated only)."""
    codes, fc1, fc2 = make_layer(set_name, "split")
    layer, orc = build_layer(NEMO, codes, fc1, fc2, gated=False, order=order)
    x, ids, w = inputs(NEMO[0], 1_053_600, rows=16)
    want = oracle(x, ids, w, *orc, gated=False)
    for cap in (1, 16):
        sk, cls = plan(codes, cap, gated=False)
        assert sk == "generic"
        launch, buffers = launch_for(sk, cls, cap, NEMO, order=order, gated=False)
        got = run(launch, buffers, bind(layer, launch), x, ids, w, cap).clone()
        torch.cuda.synchronize()
        assert_bitwise_equal(got, want[:cap], f"nemo {set_name} {order} cap={cap}")


def test_a16_slots_fp16_row_scales_bitwise():
    codes, fc1, fc2 = make_layer("T1", "split")
    layer, orc = build_layer(QWEN, codes, fc1, fc2, srow_dtype=torch.float16)
    x, ids, w = inputs(QWEN[0], 1_053_700, rows=16)
    want = oracle(x, ids, w, *orc)
    for kernel in (("c6", "generic") if _sm120() else ("generic",)):
        sk, cls = plan(codes, 16, kernel=kernel)
        launch, buffers = launch_for(sk, cls, 16, QWEN, srow_bytes=2)
        got = run(launch, buffers, bind(layer, launch), x, ids, w, 16).clone()
        torch.cuda.synchronize()
        assert_bitwise_equal(got, want, f"fp16 row scales {kernel}")


def test_a16_slots_compile_mixed_trellis_tier_bits_entry():
    """``compile_mixed_trellis(tier_bits=[...])`` (A16 defaults) is the slot planner: C6 on SM120 where every code has
    a C6 body, the generic kernel otherwise; the smallest class of the codes."""
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    slots = max_packed_route_slots(16 * TOP_K, 8, EXPERTS)
    common = dict(size_m=16, hidden_size=QWEN[0], intermediate_size=QWEN[1], route_num_experts=EXPERTS, top_k=TOP_K,
                  max_m_blocks=(slots + 7) // 8, sms=int(props.multi_processor_count),
                  max_shared_mem=int(props.shared_memory_per_block_optin), force_tile_config=QWEN[2],
                  trellis_codebook="fitq", moe_block_size=8, fitq_srow_bytes=4,
                  full_rotation_output_dtype=_out_dtype())
    c6 = _sm120()
    for codes, want in ((("fq1p25", "fq1p75", "fq2"), ("c6", "L") if c6 else ("generic", "L")),
                        (("fq0p5", "fq1p25", "fq2", "fq3"), ("c6", "M") if c6 else ("generic", "M")),
                        (("fq0p75", "fq2", "fq4"), ("c6", "H") if c6 else ("generic", "H")),
                        (("fq1", "fq1p5", "fq2p5"), ("generic", "L")), (("fq4", "fq5"), ("generic", "H"))):
        launch = compile_mixed_trellis(tier_bits=[MARKERS[c] for c in codes], **common)
        assert (launch.slot_kernel, launch.slot_class) == want and launch.slot_count == 4, (codes, launch.slot_kernel)
    with pytest.raises(ValueError, match="1..4"):
        compile_mixed_trellis(tier_bits=[20050, 20075, 20100, 20125, 20150], **common)


_TRAP_CHILD = r"""
import sys, torch
from dataclasses import replace
sys.path.insert(0, sys.argv[1])
from tests.moe import test_fitq2_slots_a16_decode as t
codes, fc1, fc2 = t.make_layer("T1", "run2")
layer, _ = t.build_layer(t.QWEN, codes, fc1, fc2)
launch, buffers = t.launch_for(sys.argv[2], "L", 8, t.QWEN)
b = t.bind(layer, launch)
x, ids, w = t.inputs(t.QWEN[0], 7, rows=8)
torch.cuda.synchronize()
bad = replace(b, codes=(9999,) + b.codes[1:])
try:
    t.run_bound_mixed_trellis_slots(x, w, ids, bad, buffers)
    torch.cuda.synchronize()
except Exception as e:
    print("TRAPPED", type(e).__name__, str(e)[:200])
    sys.exit(0)
print("NO TRAP")
sys.exit(1)
"""


@pytest.mark.parametrize("kernel", ["c6", "generic"])
def test_a16_slots_dispatch_default_leaf_traps(kernel):
    """A slot code outside the class menu (bypassing bind validation) hits the dispatch tree's trap leaf. Runs in a
    child process (the trap poisons the CUDA context)."""
    if kernel == "c6" and not _sm120():
        pytest.skip("C6 runs on SM120 only")
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    proc = subprocess.run([sys.executable, "-c", _TRAP_CHILD, root, kernel], capture_output=True, text=True,
                          timeout=900, env=dict(os.environ, PYTHONPATH=root))
    assert proc.returncode == 0 and "TRAPPED" in proc.stdout, proc.stdout[-2000:] + proc.stderr[-3000:]


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("cap", [1, 16, 80])
@pytest.mark.parametrize("set_name", ["T1", "T5", "T6"])
def test_a16_slots_repeat_under_load_bitwise(set_name, cap, order):
    """Duel-kernel checklist item 4: ``B12X_LOWBIT_STRESS`` launches (default 2000) with hot L2 while a second stream
    runs another expert layer on the same card; every output equals the first, bit for bit."""
    n = int(os.environ.get("B12X_LOWBIT_STRESS", "2000"))
    codes, fc1, fc2 = make_layer(set_name, "split")
    sk, cls = plan(codes, cap)
    layer, orc = build_layer(QWEN, codes, fc1, fc2, order=order)
    launch, buffers = launch_for(sk, cls, cap, QWEN, order=order)
    b = bind(layer, launch)
    x, ids, w = inputs(QWEN[0], 1_053_800 + cap, rows=ROWS)
    x, ids, w = x[:cap].contiguous(), ids[:cap].contiguous(), w[:cap].contiguous()
    lcodes, l1, l2 = make_layer("T6", "run2")
    load_layer, _ = build_layer(QWEN, lcodes, l1, l2, order=order)
    lk, lcls = plan(lcodes, 80)
    load_launch, _ = launch_for(lk, lcls, 80, QWEN, order=order)
    props = torch.cuda.get_device_properties(x.device)
    load_buffers = make_slot_buffers(load_launch, device=x.device, sms=int(props.multi_processor_count))
    lb = bind(load_layer, load_launch)
    lx, lids, lw = inputs(QWEN[0], 1_053_900, rows=80)
    main, side = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(main):
        first = run_bound_mixed_trellis_slots(x, w, ids, b, buffers).clone()
    torch.cuda.synchronize()
    assert_bitwise_equal(first, oracle(x, ids, w, *orc), f"{set_name} cap={cap} first launch")
    bad = torch.zeros((), dtype=torch.int64, device=x.device)
    for _ in range(n):
        with torch.cuda.stream(side):
            run_bound_mixed_trellis_slots(lx, lw, lids, lb, load_buffers)
        with torch.cuda.stream(main):
            out = run_bound_mixed_trellis_slots(x, w, ids, b, buffers)
            bad += (out.view(torch.int32) != first.view(torch.int32)).any().to(torch.int64) if out.dtype == \
                torch.float32 else (out.view(torch.int16) != first.view(torch.int16)).any().to(torch.int64)
    torch.cuda.synchronize()
    assert int(bad) == 0, f"{set_name} cap={cap} {order} {sk}/{cls}: {int(bad)} of {n} launches differ from the first"


def test_a16_slots_c6_refuses_the_multi_kernel_fallback():
    """The C6 slot kernel runs the persistent schedule only: a workspace too small for it is refused at compile."""
    if not _sm120():
        pytest.skip("C6 runs on SM120 only")
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    slots = max_packed_route_slots(80 * TOP_K, 8, EXPERTS)
    with pytest.raises(ValueError, match="multi-kernel fallback"):
        compile_fitq2_slots(size_m=80, hidden_size=QWEN[0], intermediate_size=QWEN[1], route_num_experts=EXPERTS,
                            top_k=TOP_K, max_m_blocks=(slots + 7) // 8, sms=4, workspace_sms=4,
                            max_shared_mem=int(props.shared_memory_per_block_optin), force_tile_config=QWEN[2],
                            trellis_codebook="fitq", moe_block_size=8, activations="a16", a8_decode=False,
                            fitq_srow_bytes=4, slot_class="L", slot_kernel="c6")
