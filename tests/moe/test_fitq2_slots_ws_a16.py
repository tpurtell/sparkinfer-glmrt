"""#1053 ticket (e): the FITQ 2.0 slot ABI on the WS A16 prefill, bitwise on the GPU.

Oracle: ``test_fitq_routed_experts.reference_fitq_routed_moe`` (the independent A16 routed oracle, K64 FP32 order;
ungated layers ``test_nemochonk_ungated_fitq.reference_ungated_fitq_routed_moe``), per expert, so it takes any number
of codes. Every layer of the fixed set (DESIGN-1053 section 5.1: T1-T6, #1054's 11 scored pairs plus fq1p75 + fq6,
every code alone for F) and every pattern runs through the class binary of its codes:

- at the prefill capacity 1024, the full 1024-row run and several active row counts equal the oracle; a spread of rows
  each run alone equals it too (every row equals its single-row run);
- every row count runs again from a captured graph with poisoned scratch, the output tail untouched and no
  allocation, under frozen kernel resolution (the WS A16 programs run exact rows: no live-rows word);
- the engine row counts 2048 / 2752 / 4096 on the capacity-4096 program;
- the permuted slot order gives the same bits; layers with different code subsets replay in one graph on one binary;
  a layer gives the same bits on every class binary that holds its codes;
- general == paired: at the engine geometry (bench (f) layers, E = 256), the class binary equals the paired / flat
  WS A16 program bit for bit;
- both tile orders (input-major and N64-major).
Geometry Qwen4-35B-A3B (H2048 I512, top-8 of 16 experts here); GLM Flash and NemoChonk (ungated) spot sets.
"""
from __future__ import annotations

import os
import subprocess
import sys

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.activations import CLAMPED_RELU2
from b12x.moe._shared.kernels.w4a16.fitq2_slots_ws_a16 import WS16S_CLASSES, ws16s_class_for
from b12x.moe._shared.kernels.w4a16.fitq2_slots_ws_a16_host import (
    bind_ws_a16_slots,
    compile_fitq2_slots_ws_a16,
    make_ws_a16_slot_buffers,
    run_bound_ws_a16_slots,
)
from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
from b12x.moe._shared.kernels.w4a16.mixed_trellis import compile_mixed_trellis
from tests.moe import test_fitq2_slots_a8_decode as a8t
from tests.moe import test_fitq_routed_experts as base
from tests.moe.test_mul1_routed_experts import _sm12x_available, assert_bitwise_equal
from tests.moe.test_nemochonk_ungated_fitq import reference_ungated_fitq_routed_moe

pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120 or SM121 GPU")

# The WS A16 prefill also decodes fq5 (the INT8 decode refuses it).
a8t.MARKERS.setdefault("fq5", 1035)
MARKERS = a8t.MARKERS
TRIPLES = a8t.TRIPLES
PAIRS = a8t.PAIRS + [("fq4", "fq5"), ("fq1p75", "fq6")]
SETS = {**TRIPLES, **{f"P:{a}+{b}": (a, b) for a, b in PAIRS}}
for _name, _codes in SETS.items():
    a8t.SETS.setdefault(_name, _codes)
ORDERS = a8t.ORDERS
QWEN, GLMF, NEMO = a8t.QWEN, a8t.GLMF, a8t.NEMO
EXPERTS, TOP_K, BLOCK = a8t.EXPERTS, a8t.TOP_K, 64
ROWS = 1024
CAP_ROWS = (1, 63, 64, 65, 333, 777, 1024)
SINGLE_ROWS = (0, 1, 2, 63, 64, 65, 127, 128, 255, 511, 512, 700, 1022, 1023)
ENGINE_ROWS = (2048, 2752, 4096)
make_layer, build_layer, poison, by_bytes = a8t.make_layer, a8t.build_layer, a8t.poison, a8t.by_bytes


def _sm120() -> bool:
    return torch.cuda.get_device_capability(torch.cuda.current_device()) == (12, 0)


def _out_dtype():
    return torch.float32 if _sm120() else torch.bfloat16


def patterns(set_name: str) -> list[str]:
    codes = SETS[set_name]
    out = ["hi25", "hi75"] if len(codes) == 2 else ["run2", "equal", "subset"]
    return out + ["split", "aligned", "perm"] + [f"one:{c}" for c in by_bytes(codes)]


def class_of(codes) -> str:
    return ws16s_class_for([MARKERS[c] for c in codes])


_LAUNCH: dict = {}


def launch_for(slot_class, capacity, shape, *, order="input_major", gated=True, experts=EXPERTS, top_k=TOP_K,
               srow_bytes=4, dynamic=True):
    key = (slot_class, capacity, shape[:2], order, gated, experts, top_k, srow_bytes, dynamic)
    if key not in _LAUNCH:
        device = torch.device("cuda", torch.cuda.current_device())
        props = torch.cuda.get_device_properties(device)
        hidden, inter, tile = shape
        slots = max_packed_route_slots(capacity * top_k, BLOCK, experts)
        kw = dict(size_m=capacity, hidden_size=hidden, intermediate_size=inter, route_num_experts=experts,
                  top_k=top_k, max_m_blocks=(slots + BLOCK - 1) // BLOCK, sms=int(props.multi_processor_count),
                  workspace_sms=int(props.multi_processor_count),
                  max_shared_mem=int(props.shared_memory_per_block_optin), force_tile_config=tile,
                  trellis_codebook="fitq", moe_block_size=BLOCK, rotation_input_dtype="bf16",
                  full_rotation_output_dtype="fp32" if _sm120() else "bf16", tile_order=order,
                  fitq_srow_bytes=srow_bytes, activation="silu" if gated else CLAMPED_RELU2,
                  swiglu_limit=None if gated else 16.0, ws_dynamic_tiles=dynamic)
        launch = compile_fitq2_slots_ws_a16(slot_class=slot_class, **kw)
        assert launch.slot_class == slot_class and launch.tile_order == order and launch.path == "a16_prefill"
        _LAUNCH[key] = (launch, make_ws_a16_slot_buffers(launch, device=device,
                                                          sms=int(props.multi_processor_count)))
    return _LAUNCH[key]


def inputs(hidden, seed, experts=EXPERTS, top_k=TOP_K, rows=ROWS):
    return a8t.inputs(hidden, seed, experts=experts, top_k=top_k, rows=rows)


def bind(layer, launch):
    return bind_ws_a16_slots(layer.tiers, layer.codes, layer.mapping, layer.descriptor, layer.rotations, launch,
                             counts=layer.counts)


def oracle(x, ids, w, gate, up, down, rotations, *, gated=True):
    if not gated:
        return reference_ungated_fitq_routed_moe(x, ids, w, up, down, rotations, activation=CLAMPED_RELU2,
                                                 swiglu_limit=16.0, output_dtype=_out_dtype(), tile_k=64)
    return base.reference_fitq_routed_moe(x, ids, w, gate, up, down, rotations, activation="silu",
                                          swiglu_limit=None, output_dtype=_out_dtype(), tile_k=64)


def run(launch, buffers, b, x, ids, w, rows):
    poison(buffers)
    buffers.output.fill_(float("nan"))
    return run_bound_ws_a16_slots(x[:rows].contiguous(), w[:rows].contiguous(), ids[:rows].contiguous(), b, buffers)


def check_rows(layer, slot_class, shape, x, ids, w, want, label, *, order, cap=ROWS, rows_list=CAP_ROWS,
               gated=True, single=SINGLE_ROWS):
    """Each row count on the capacity program, eager then from a captured graph (poisoned scratch, untouched tail,
    no allocation, frozen kernel resolution), bitwise against ``want``; then rows run alone."""
    launch, buffers = launch_for(slot_class, cap, shape, order=order, gated=gated)
    b = bind(layer, launch)
    for rows in rows_list:
        xr, wr, ir = x[:rows].contiguous(), w[:rows].contiguous(), ids[:rows].contiguous()
        got = run(launch, buffers, b, xr, ir, wr, rows).clone()
        torch.cuda.synchronize()
        assert_bitwise_equal(got, want[:rows], f"{label} cap={cap} rows={rows} eager")
        with kernel_resolution_guard(f"slot ws a16 cap={cap} rows={rows}"):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run_bound_ws_a16_slots(xr, wr, ir, b, buffers)
            poison(buffers)
            buffers.output.fill_(float("nan"))
            before = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
            graph.replay()
            torch.cuda.synchronize()
            assert torch.cuda.memory_stats()["allocated_bytes.all.allocated"] == before
        assert_bitwise_equal(buffers.output[:rows], want[:rows], f"{label} cap={cap} rows={rows} graph")
        if rows < cap:
            assert torch.isnan(buffers.output[rows:cap]).all(), f"{label} cap={cap} rows={rows}: tail written"
        del graph
    for r in single:
        if r >= x.shape[0]:
            continue
        got = run(launch, buffers, b, x[r:r + 1], ids[r:r + 1], w[r:r + 1], 1).clone()
        torch.cuda.synchronize()
        assert_bitwise_equal(got, want[r:r + 1], f"{label} cap={cap} row {r} alone")


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("set_name", list(SETS))
def test_ws16s_fixed_set_bitwise(set_name, order):
    hidden = QWEN[0]
    x, ids, w = inputs(hidden, 1_053_100 + sum(MARKERS[c] for c in SETS[set_name]))
    results = {}
    for pattern in patterns(set_name):
        codes, fc1, fc2 = make_layer(set_name, pattern)
        slot_class = class_of(codes)
        layer, (gate, up, down, rotations) = build_layer(QWEN, codes, fc1, fc2, order=order)
        label = f"{set_name} {pattern} {order} class {slot_class} codes {codes}"
        want = oracle(x, ids, w, gate, up, down, rotations)
        quick = pattern.startswith("one:") or pattern in ("aligned", "equal", "hi25")
        check_rows(layer, slot_class, QWEN, x, ids, w, want, label, order=order,
                   rows_list=(1, 65, ROWS) if quick else CAP_ROWS, single=SINGLE_ROWS[::3] if quick else SINGLE_ROWS)
        results[pattern] = want
    base_pattern = "run2" if "run2" in results else "hi25"
    codes, fc1, fc2 = make_layer(set_name, base_pattern)
    pc, p1, p2 = make_layer(set_name, "perm")
    assert pc != codes and all(pc[p1[e]] == codes[fc1[e]] and pc[p2[e]] == codes[fc2[e]] for e in range(EXPERTS))
    assert torch.equal(results["perm"].view(torch.int16), results[base_pattern].view(torch.int16)), \
        f"{set_name}: permuted slot order changed the bits"


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("set_name", ["T1", "T4", "T5", "T6", "P:fq4+fq5"])
def test_ws16s_engine_rows_bitwise(set_name, order):
    """The checklist rows 2048 / 2752 / 4096 on the capacity-4096 program (4096 rows x top-8 over 16 experts: 2048
    routes, 32 full route blocks, per expert)."""
    codes, fc1, fc2 = make_layer(set_name, "split")
    slot_class = class_of(codes)
    x, ids, w = inputs(QWEN[0], 1_053_150, rows=max(ENGINE_ROWS))
    layer, oracle_args = build_layer(QWEN, codes, fc1, fc2, order=order)
    want = oracle(x, ids, w, *oracle_args)
    check_rows(layer, slot_class, QWEN, x, ids, w, want, f"{set_name} split {order}", order=order,
               cap=max(ENGINE_ROWS), rows_list=ENGINE_ROWS, single=(0, 2751, 4095))


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("set_name", ["T1", "T5", "T6"])
@pytest.mark.parametrize("shape", [QWEN, GLMF], ids=["qwen", "glmf"])
def test_ws16s_cap2048_and_glmf_engine_rows_bitwise(shape, set_name, order):
    """The capacities where the rotation placement differs from the paired program's (Qwen4 2048 rotates in the tile,
    GLM Flash from 2048 hoists): 2048 rows on the capacity-2048 program, and GLM Flash's 2752 / 4096."""
    codes, fc1, fc2 = make_layer(set_name, "split")
    slot_class = class_of(codes)
    rows = 4096 if shape is GLMF else 2048
    x, ids, w = inputs(shape[0], 1_053_160, rows=rows)
    layer, oracle_args = build_layer(shape, codes, fc1, fc2, order=order)
    want = oracle(x, ids, w, *oracle_args)
    label = f"{set_name} {shape[:2]} {order}"
    check_rows(layer, slot_class, shape, x, ids, w, want, label, order=order, cap=2048, rows_list=(1, 1025, 2048),
               single=(0, 1024, 2047))
    if shape is GLMF:
        check_rows(layer, slot_class, shape, x, ids, w, want, label, order=order, cap=4096, rows_list=(2752, 4096),
                   single=(0, 2751, 4095))


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("set_name", ["T1", "T5", "T6"])
def test_ws16s_permuted_order_same_bits_on_device(set_name, order):
    """Same experts, slot order reversed, on the same binary: the device output is bit-identical."""
    codes, fc1, fc2 = make_layer(set_name, "run2")
    k = len(codes)
    inv = {old: new for new, old in enumerate(reversed(range(k)))}
    pcodes = tuple(reversed(codes))
    p1, p2 = tuple(inv[s] for s in fc1), tuple(inv[s] for s in fc2)
    slot_class = class_of(codes)
    x, ids, w = inputs(QWEN[0], 1_053_200)
    outs = []
    for c, f1, f2 in ((codes, fc1, fc2), (pcodes, p1, p2)):
        layer, oracle_args = build_layer(QWEN, c, f1, f2, order=order)
        launch, buffers = launch_for(slot_class, ROWS, QWEN, order=order)
        outs.append(run(launch, buffers, bind(layer, launch), x, ids, w, ROWS).clone())
    torch.cuda.synchronize()
    assert torch.equal(outs[0].view(torch.int16), outs[1].view(torch.int16))
    assert_bitwise_equal(outs[0], oracle(x, ids, w, *oracle_args), f"{set_name} perm oracle")


@pytest.mark.parametrize("order", ORDERS)
def test_ws16s_layers_with_different_subsets_share_one_binary_in_one_graph(order):
    """Three layers of T5's class (four codes; its first and last code; one code) bound to one binary, replayed in one
    captured graph with their own buffers: each bitwise."""
    x, ids, w = inputs(QWEN[0], 1_053_300)
    specs = [make_layer("T5", "run2"), make_layer("T5", "subset"), make_layer("T5", "one:fq1p25")]
    slot_class = "M"
    assert all(set(c) <= set(WS16S_CLASSES[slot_class]) for c, _, _ in specs)
    launch, _ = launch_for(slot_class, ROWS, QWEN, order=order)
    device = x.device
    props = torch.cuda.get_device_properties(device)
    runs, wants = [], []
    for codes, fc1, fc2 in specs:
        layer, oracle_args = build_layer(QWEN, codes, fc1, fc2, order=order)
        b = bind(layer, launch)
        buffers = make_ws_a16_slot_buffers(launch, device=device, sms=int(props.multi_processor_count))
        runs.append((b, buffers))
        wants.append(oracle(x, ids, w, *oracle_args))
    for b, buffers in runs:
        run_bound_ws_a16_slots(x, w, ids, b, buffers)
    torch.cuda.synchronize()
    with kernel_resolution_guard("ws a16 slot layers in one graph"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for b, buffers in runs:
                run_bound_ws_a16_slots(x, w, ids, b, buffers)
        for _, buffers in runs:
            poison(buffers)
            buffers.output.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
    for (b, buffers), want in zip(runs, wants, strict=True):
        assert_bitwise_equal(buffers.output, want, f"layer {b.codes} in a shared graph")


@pytest.mark.parametrize("set_name", ["T1", "P:fq1p5+fq2", "T4", "P:fq3+fq4"])
def test_ws16s_same_bits_on_every_class_holding_the_codes(set_name):
    """A layer's output does not depend on the class binary that runs it (ring depths never change the bits), nor
    on the capacity program or the claim schedule (static or dynamic tiles)."""
    codes, fc1, fc2 = make_layer(set_name, "run2" if len(SETS[set_name]) > 2 else "hi75")
    own = class_of(codes)
    x, ids, w = inputs(QWEN[0], 1_053_400)
    layer, oracle_args = build_layer(QWEN, codes, fc1, fc2)
    want = oracle(x, ids, w, *oracle_args)
    for slot_class in ("L", "M", "H")[("L", "M", "H").index(own):]:
        for cap, dynamic in ((ROWS, True), (ROWS, False), (2048, True)):
            launch, buffers = launch_for(slot_class, cap, QWEN, dynamic=dynamic)
            got = run(launch, buffers, bind(layer, launch), x, ids, w, ROWS).clone()
            torch.cuda.synchronize()
            assert_bitwise_equal(got, want, f"{set_name} on class {slot_class} cap={cap} dynamic={dynamic}")


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("set_name", ["T1", "T6", "P:fq3p5+fq4p5"])
def test_ws16s_glmf_bitwise(set_name, order):
    codes, fc1, fc2 = make_layer(set_name, "split")
    slot_class = class_of(codes)
    x, ids, w = inputs(GLMF[0], 1_053_500)
    layer, oracle_args = build_layer(GLMF, codes, fc1, fc2, order=order)
    want = oracle(x, ids, w, *oracle_args)
    check_rows(layer, slot_class, GLMF, x, ids, w, want, f"glmf {set_name} {order}", order=order,
               rows_list=(1, 333, ROWS), single=(0, 511, 1023))


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("set_name", ["T2", "T5", "T6"])
def test_ws16s_ungated_nemochonk_bitwise(set_name, order):
    """Ungated clamped_relu2 (NemoChonk latent geometry): the gate row is -1, counts gate 0."""
    codes, fc1, fc2 = make_layer(set_name, "split")
    slot_class = class_of(codes)
    x, ids, w = inputs(NEMO[0], 1_053_600)
    layer, (_, up, down, rotations) = build_layer(NEMO, codes, fc1, fc2, gated=False, order=order)
    want = oracle(x, ids, w, None, up, down, rotations, gated=False)
    check_rows(layer, slot_class, NEMO, x, ids, w, want, f"nemo {set_name} {order}", order=order, gated=False,
               rows_list=(1, 333, ROWS), single=(0, 511, 1023))


def test_ws16s_fp16_row_scales_bitwise():
    """FP16 fitq_srow tables (fitq_srow_bytes=2) as well as the FP32 ones CuteAFD binds."""
    codes, fc1, fc2 = make_layer("T5", "split")
    x, ids, w = inputs(QWEN[0], 1_053_700)
    layer, oracle_args = build_layer(QWEN, codes, fc1, fc2, srow_dtype=torch.float16)
    launch, buffers = launch_for("M", ROWS, QWEN, srow_bytes=2)
    got = run(launch, buffers, bind(layer, launch), x, ids, w, ROWS).clone()
    torch.cuda.synchronize()
    assert_bitwise_equal(got, oracle(x, ids, w, *oracle_args), "fp16 srow")


def test_ws16s_compile_mixed_trellis_tier_bits_entry():
    """``compile_mixed_trellis(tier_bits=[...], warp_specialized=True)`` (activations a16) is the WS A16 slot planner:
    the smallest class of the codes."""
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    slots = max_packed_route_slots(ROWS * TOP_K, BLOCK, EXPERTS)
    common = dict(size_m=ROWS, hidden_size=QWEN[0], intermediate_size=QWEN[1], route_num_experts=EXPERTS, top_k=TOP_K,
                  max_m_blocks=(slots + BLOCK - 1) // BLOCK, sms=int(props.multi_processor_count),
                  max_shared_mem=int(props.shared_memory_per_block_optin), force_tile_config=QWEN[2],
                  trellis_codebook="fitq", moe_block_size=BLOCK, warp_specialized=True, ws_dynamic_tiles=True,
                  fitq_srow_bytes=4)
    for codes, cls in ((("fq1p25", "fq1p75", "fq2"), "L"), (("fq0p5", "fq1p25", "fq2", "fq3"), "M"),
                       (("fq1p75", "fq3", "fq6"), "H"), (("fq4", "fq5"), "H"), (("fq2p5",), "L")):
        launch = compile_mixed_trellis(tier_bits=[MARKERS[c] for c in codes], **common)
        assert launch.slot_class == cls and launch.slot_count == 4 and launch.path == "a16_prefill"
        assert launch.code_menu == tuple(MARKERS[c] for c in WS16S_CLASSES[cls])
    with pytest.raises(ValueError, match="1..4"):
        compile_mixed_trellis(tier_bits=[20050, 20075, 20100, 20125, 20150], **common)
    with pytest.raises(ValueError, match="alias"):
        compile_mixed_trellis(tier_bits=[2, 20050], **common)


# ----------------------------------------------------------------------------------- general == paired (bench (f))
def _bench():
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sys.path.insert(0, os.path.join(root, "benchmarks"))
    import bench_fitq2_general as bench

    return bench


_BENCH_W: dict = {}
_PAIRED: dict = {}


def _paired_and_general(model: str, program: tuple[str, str], cap: int):
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import make_mixed_trellis_buffers

    bench = _bench()
    arch = "sm120" if _sm120() else "sm121"
    key = (model, program, cap)
    if key not in _PAIRED:
        device = torch.device("cuda", torch.cuda.current_device())
        props = torch.cuda.get_device_properties(device)
        opt = bench.planner_options(model, "a16p", cap, arch)
        paired = compile_mixed_trellis(**dict(opt, tier0_bits=MARKERS[program[0]], tier1_bits=MARKERS[program[1]]))
        general = compile_fitq2_slots_ws_a16(**dict(opt, tier_bits=tuple(MARKERS[c] for c in dict.fromkeys(program))))
        sms = int(props.multi_processor_count)
        _PAIRED[key] = (paired, make_mixed_trellis_buffers(paired, device=device, sms=sms), general,
                        make_ws_a16_slot_buffers(general, device=device, sms=sms))
    return bench, _PAIRED[key]


@pytest.mark.parametrize("rows", [1024, 2048, 2752])
@pytest.mark.parametrize("program", [p for p in PAIRS] + [(c, c) for c in ("fq0p75", "fq1p25", "fq2", "fq2p5", "fq3",
                                                                            "fq4", "fq5")],
                         ids=lambda p: "+".join(p))
def test_ws16s_equals_paired_program_bitwise(program, rows):
    """At the engine geometry (Qwen4, E = 256, bench (f)'s layers and routes, CuteAFD's legacy binding for the base),
    the class binary gives the paired (two codes) or flat (one code) WS A16 program's bits, for every pattern the
    program runs. Where the paired program runs another kernel family (``(fq2, fq3)``'s fused FC1 + activation,
    ``(fq4, fq6)``'s K46 profile, SM121's arrive-finalize FC2) the bits still have to match: every family keeps the
    oracle's K order."""
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import run_bound_mixed_trellis

    cap = 4096 if rows > 2048 else rows
    bench, (paired, pbuf, general, gbuf) = _paired_and_general("q4", program, cap)
    device = torch.device("cuda", torch.cuda.current_device())
    w = _BENCH_W.setdefault("q4", bench.Weights("q4", device))
    E = bench.MODELS["q4"].experts
    flat = program[0] == program[1]
    pats = ["one"] if flat else ["hi25", "hi75", "split", f"one:{program[0]}", f"one:{program[1]}"]
    set_name = None if flat else f"P:{program[0]}+{program[1]}"
    if set_name is not None and set_name not in bench.SETS:
        bench.SETS[set_name] = program
    for dist in ("uniform", "zipf"):
        x, wt, ids = bench.make_routes("q4", rows, dist, 1)[0]
        x = x.to(device, torch.bfloat16).contiguous()
        wt = wt.to(device, torch.float32).contiguous()
        ids = ids.to(device, torch.int32).contiguous()
        for pat in pats:
            if flat or pat.startswith("one:"):
                # One code: the general binds it alone (k = 1); the paired program takes it in its tier with the
                # other tier resident-empty (bench (f)'s single-code form; the flat program: [x, x]).
                code = program[0] if flat else pat[4:]
                gspec = bench.LayerSpec((code,), (0,) * E, (0,) * E)
                pspec = gspec if flat else bench.flat_layer(code, program, program.index(code), E)
            else:
                gspec = pspec = bench.make_layer(set_name, pat, E)
            layer = bench.slot_layer(gspec, w)
            pb = bench.legacy_bind(paired, bench.slot_layer(pspec, w))
            gb = bind_ws_a16_slots(layer.tiers, layer.markers, layer.global_to_combined, layer.descriptor,
                                   layer.rotations, general, counts=layer.counts)
            pbuf.output.fill_(float("nan"))
            gbuf.output.fill_(float("nan"))
            want = run_bound_mixed_trellis(x, wt, ids, pb, pbuf).clone()
            got = run_bound_ws_a16_slots(x, wt, ids, gb, gbuf).clone()
            torch.cuda.synchronize()
            assert_bitwise_equal(got, want, f"{program} {pat} {dist} rows={rows}: general vs paired")
    w.drop()


# ----------------------------------------------------------------------------------- trap, stress
# CUDA_ERROR_LAUNCH_FAILED: what the driver reports for a kernel's ``trap``.
_TRAP_ERROR = "719"
_TRAP_CHILD = r"""
import sys, torch
from dataclasses import replace
sys.path.insert(0, sys.argv[1])
case = sys.argv[2]
from b12x.moe._shared.kernels.w4a16.fitq2_slots_ws_a16 import _WsA16SlotsMixin
from tests.moe import test_fitq2_slots_ws_a16 as t
if case == "missing_leaf":
    # Weights, codes and transfers stay valid; only fq2's leaf is gone, so nothing but the trap can fail.
    setup = _WsA16SlotsMixin._slots_setup
    def without_fq2(self, menu_tiers, slot_class):
        setup(self, menu_tiers, slot_class)
        kept = tuple(leaf for leaf in self.dispatch_order if leaf[0] != t.MARKERS["fq2"])
        assert len(kept) == len(self.dispatch_order) - 1
        self.dispatch_order = kept
    _WsA16SlotsMixin._slots_setup = without_fq2
launch, buffers = t.launch_for("L", 1024, t.QWEN)
x, ids, w = t.inputs(t.QWEN[0], 7, rows=256)
def bound(pattern):
    codes, fc1, fc2 = t.make_layer("T1", pattern)
    layer, oracle_args = t.build_layer(t.QWEN, codes, fc1, fc2)
    return codes, t.bind(layer, launch), oracle_args
codes, good, oracle_args = bound("run2")
assert "fq2" in codes
bad = good if case == "missing_leaf" else replace(good, codes=(9999,) + good.codes[1:])
if case == "missing_leaf":
    _, good, oracle_args = bound("one:fq1p25")
out = t.run_bound_ws_a16_slots(x, w, ids, good, buffers)
torch.cuda.synchronize()
t.assert_bitwise_equal(out, t.oracle(x, ids, w, *oracle_args), "valid binding")
torch.cuda.synchronize()
print("VALID OK", flush=True)
try:
    t.run_bound_ws_a16_slots(x, w, ids, bad, buffers)
except RuntimeError as e:
    print("launch raised", type(e).__name__, str(e)[:200], flush=True)
# A device fault stays on the context, so this reports it whichever call saw it first; a host-side error does not.
try:
    torch.cuda.synchronize()
except torch.AcceleratorError as e:
    print("DEVICE FAULT", e.error_code, str(e).splitlines()[0][:200], flush=True)
else:
    print("NO DEVICE FAULT", flush=True)
"""


@pytest.mark.parametrize("case", ["bad_code", "missing_leaf"])
def test_ws16s_dispatch_default_leaf_traps(case):
    """A slot code without a leaf hits the dispatch tree's trap: the launch fails instead of skipping the work
    silently. ``bad_code`` binds a code outside the class menu past the bind validation; ``missing_leaf`` runs a valid
    binding on a program built without one code's leaf. A valid binding on the same program is bitwise first. Child
    process: the trap poisons the CUDA context, and the altered program must not reach a compile cache."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    proc = subprocess.run([sys.executable, "-c", _TRAP_CHILD, root, case], capture_output=True, text=True,
                          timeout=1500, env=dict(os.environ, PYTHONPATH=root, B12X_COMPILE_DISK_CACHE="0"))
    log = proc.stdout[-2000:] + proc.stderr[-3000:]
    lines = proc.stdout.splitlines()
    assert proc.returncode == 0 and "VALID OK" in lines, log
    assert any(line.startswith(f"DEVICE FAULT {_TRAP_ERROR} ") for line in lines), log
    print(proc.stdout)


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("rows", [1024, 2752])
@pytest.mark.parametrize("set_name", ["T1", "T5", "T6"])
def test_ws16s_repeat_under_load_bitwise(set_name, rows, order):
    """Duel-kernel checklist item 4: ``B12X_LOWBIT_STRESS`` launches (default 2000) with hot L2 while a second stream
    runs another expert layer on the same card; every output equals the first (and the oracle), bit for bit."""
    n = int(os.environ.get("B12X_LOWBIT_STRESS", "2000"))
    cap = 1024 if rows <= 1024 else 4096
    codes, fc1, fc2 = make_layer(set_name, "split")
    cls = class_of(codes)
    layer, oracle_args = build_layer(QWEN, codes, fc1, fc2, order=order)
    launch, buffers = launch_for(cls, cap, QWEN, order=order)
    b = bind(layer, launch)
    x, ids, w = inputs(QWEN[0], 1_053_800 + rows, rows=rows)
    lcodes, l1, l2 = make_layer("T6", "run2")
    load_layer, _ = build_layer(QWEN, lcodes, l1, l2, order=order)
    load_launch, _ = launch_for("H", ROWS, QWEN, order=order)
    props = torch.cuda.get_device_properties(x.device)
    load_buffers = make_ws_a16_slot_buffers(load_launch, device=x.device, sms=int(props.multi_processor_count))
    lb = bind(load_layer, load_launch)
    lx, lids, lw = inputs(QWEN[0], 1_053_900)
    main, side = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(main):
        first = run_bound_ws_a16_slots(x, w, ids, b, buffers).clone()
    torch.cuda.synchronize()
    assert_bitwise_equal(first, oracle(x, ids, w, *oracle_args), f"{set_name} rows={rows} first launch")
    bad = torch.zeros((), dtype=torch.int64, device=x.device)
    for _ in range(n):
        with torch.cuda.stream(side):
            run_bound_ws_a16_slots(lx, lw, lids, lb, load_buffers)
        with torch.cuda.stream(main):
            out = run_bound_ws_a16_slots(x, w, ids, b, buffers)
            bad += (out.contiguous().view(torch.int16) != first.contiguous().view(torch.int16)).any().to(torch.int64)
    torch.cuda.synchronize()
    assert int(bad) == 0, f"{set_name} rows={rows} {order}: {int(bad)} of {n} launches differ from the first"


def test_ws16s_refuse_workspace_smaller_than_the_compiled_capacity():
    """A capacity-4096 launch run with few rows refuses capacity-1024 buffers (shorter than the layout the kernel
    addresses), before any packing or launch; the right buffers still run."""
    codes, fc1, fc2 = make_layer("T1", "run2")
    cls = class_of(codes)
    layer, _ = build_layer(QWEN, codes, fc1, fc2)
    x, ids, w = inputs(QWEN[0], 41, rows=64)
    launch4k, buffers4k = launch_for(cls, 4096, QWEN)
    _, buffers1k = launch_for(cls, ROWS, QWEN)
    b = bind(layer, launch4k)
    # The output buffer (capacity rows) is checked first, then every workspace buffer against the compiled capacity.
    with pytest.raises(ValueError, match="compiled capacity|output buffer has the wrong shape"):
        run_bound_ws_a16_slots(x, w, ids, b, buffers1k)
    out = run_bound_ws_a16_slots(x, w, ids, b, buffers4k)
    torch.cuda.synchronize()
    assert bool(torch.isfinite(out).all())
