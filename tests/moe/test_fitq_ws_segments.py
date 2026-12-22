"""FITQ merged-wave (row-address) WS prefill, A16 and fused A8 (CuteAFD #623).

A merged launch reads every member row and writes every member reply through
Int64 row-address tables. Each member must come out byte-identical to the
same unit run alone through the ordinary contiguous program, in any member
order and row order, without touching a byte outside the addressed reply rows:
  - A16: also bitwise equal to the CPU FITQ oracle;
  - A8: the singleton A8 bits (per-token INT8 rows, per-route activation scales,
    per-token exponent and the associative INT32 reduction do not depend on what
    else shares the launch), so the A8-vs-A16 bounds carry over unchanged.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import permutations

import pytest
import torch

pytest.importorskip("cutlass")

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
from b12x.moe._shared.kernels.w4a16.kernel import pack_topk_routes_by_expert
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    MixedTrellisRotations,
    bind_mixed_trellis,
    compile_mixed_trellis,
    make_mixed_trellis_buffers,
    make_mixed_trellis_segment_buffers,
    run_bound_mixed_trellis,
)
from tests.moe.test_fitq_routed_experts import K6_KEYS, _fixture, reference_fitq_routed_moe
from tests.moe.test_mul1_routed_experts import _sm12x_available, assert_bitwise_equal

pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120 or SM121 GPU")

GUARD = 173
EXPERTS, TOP_K, BLOCK = 4, 2, 64


def _launch(props, *, capacity, hidden, intermediate, tile, activations, row_addresses, shared,
            mode="shared", k6=1046):
    slots = max_packed_route_slots(capacity * TOP_K, BLOCK, EXPERTS)
    options = dict(
        size_m=capacity, hidden_size=hidden, intermediate_size=intermediate,
        tier0_num_experts=2, tier1_num_experts=2, route_num_experts=EXPERTS, top_k=TOP_K,
        max_m_blocks=(slots + BLOCK - 1) // BLOCK,
        sms=int(props.multi_processor_count), max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=tile, tier0_bits=4, tier1_bits=k6, trellis_codebook="fitq",
        moe_block_size=BLOCK, rotation_input_dtype="bf16", full_rotation_output_dtype="bf16",
        direct_topk_routes=False, warp_specialized=True, ws_dynamic_tiles=True,
        activations=activations, row_addresses=row_addresses)
    if activations == "a8":
        options.update(a8_schedule="fused")
        if shared:
            # The four fused A8 FC1 rotation modes; "shared" is the FITQ 2.0 shipping one.
            options.update({
                "shared": dict(broadcast_suh=True, ws_shared_fc1_rotation=True),
                "bcast": dict(broadcast_suh=True, ws_prerotate=True),
                "prerot": dict(ws_prerotate=True),
                "intile": dict(ws_prerotate=False),
            }[mode])
    else:
        options.update(ws_prerotate=False)
    return compile_mixed_trellis(**options)


def _members(lengths, hidden, device, seed):
    """Each member's BF16 rows and reply rows inside its own guarded device frame."""
    rng = torch.Generator(device="cpu").manual_seed(seed)
    members = []
    for index, rows in enumerate(lengths):
        x = torch.randn((rows, hidden), generator=rng) * 0.05
        if rows > 6:
            x[3] *= 1e-4  # the tiny-block lift
            x[5] = 0.0
        x = x.to(device=device, dtype=torch.bfloat16)
        head = 96 + 16 * index
        frame = torch.full((head + rows * hidden * 2 + 64,), GUARD, dtype=torch.uint8, device=device)
        frame[head:head + rows * hidden * 2] = x.view(torch.uint8).flatten()
        reply = torch.full((head + rows * hidden * 2 + 64,), GUARD, dtype=torch.uint8, device=device)
        ids = torch.stack([torch.randperm(EXPERTS, generator=rng)[:TOP_K] for _ in range(rows)]).to(
            device=device, dtype=torch.int32)
        weights = torch.softmax(torch.randn((rows, TOP_K), generator=rng), dim=-1).to(device)
        assert (frame.data_ptr() + head) % 16 == 0 and (reply.data_ptr() + head) % 16 == 0
        members.append(dict(rows=rows, x=x, frame=frame, snapshot=frame.clone(), reply=reply, head=head,
                            ids=ids, weights=weights))
    return members


def _merged_tables(members, order, hidden, device):
    x_addr, y_addr, ids, weights = [], [], [], []
    for position, member in enumerate(order):
        m = members[member]
        rows = m["rows"]
        perm = (torch.arange(rows - 1, -1, -1, device=device) if position
                else torch.randperm(rows, device=device))
        x_addr.append(m["frame"].data_ptr() + m["head"] + perm.long() * hidden * 2)
        y_addr.append(m["reply"].data_ptr() + m["head"] + perm.long() * hidden * 2)
        ids.append(m["ids"][perm])
        weights.append(m["weights"][perm])
    return (torch.cat(x_addr).contiguous(), torch.cat(y_addr).contiguous(),
            torch.cat(ids).contiguous(), torch.cat(weights).contiguous())


def _check_replies(members, order, hidden, label):
    for index, m in enumerate(members):
        assert torch.equal(m["frame"], m["snapshot"]), f"{label}: input frame modified"
        raw, start = m["reply"], m["head"]
        end = start + m["rows"] * hidden * 2
        assert (raw[:start] == GUARD).all() and (raw[end:] == GUARD).all(), f"{label}: reply guards modified"
        if index in order:
            assert torch.equal(raw[start:end], m["reference"].view(torch.uint8).flatten()), (
                f"{label}: member {index} differs from its singleton launch")
        else:
            assert (raw == GUARD).all(), f"{label}: non-member reply modified"


@pytest.mark.parametrize(
    ("activations", "shape", "single_capacity", "maximum", "lengths"),
    [
        ("a8", (512, 512, (64, 256, 64, 256)), 256, 512, (256, 201, 77, 1)),
        ("a8", (512, 256, (64, 128, 64, 256)), 192, 384, (192, 130, 64)),
        ("a8", (1024, 512, (64, 256, 64, 256)), 344, 8192, (344, 344, 311, 40)),
        # Above fitq_ws_a8_fc2_split_rows (6144): FC2 runs as two token-range passes.
        ("a8", (512, 512, (64, 256, 64, 256)), 3200, 8192, (3200, 3072, 1100)),
        ("a8:bcast", (512, 512, (64, 256, 64, 256)), 256, 512, (256, 201, 77, 1)),
        ("a8:prerot", (512, 256, (64, 128, 64, 256)), 192, 384, (192, 130, 64)),
        ("a8:intile", (512, 512, (64, 256, 64, 256)), 256, 512, (256, 201, 77, 1)),
        ("a8:intile", (512, 512, (64, 256, 64, 256)), 3200, 8192, (3200, 3072, 1100)),
        ("a16", (512, 512, (64, 256, 64, 256)), 256, 512, (256, 201, 77, 1)),
        ("a16", (512, 256, (64, 128, 64, 128)), 192, 8192, (192, 130, 64)),
    ],
)
@pytest.mark.parametrize("k6", K6_KEYS)
def test_fitq_merged_wave_members_match_singletons(activations, shape, single_capacity, maximum, lengths, k6):
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    activations, _, mode = activations.partition(":")
    mode = mode or "shared"
    a8 = activations == "a8"
    sm121 = (props.major, props.minor) == (12, 1)
    hidden, intermediate, tile = shape
    tiers, mapping, descriptor, rotations, gate, up, down = _fixture(
        hidden, intermediate, tile, "silu", device, seed=623_000 + hidden + intermediate + int(a8),
        bits=(4, k6))
    sms = int(props.multi_processor_count)
    a16_rotations = rotations
    if a8 and mode in ("shared", "bcast"):
        # FITQ 2.0 checkpoints rotate every expert's gate and up input with one SUH.
        suh = rotations.gate_suh[:1].contiguous()
        rotations = MixedTrellisRotations(intermediate=rotations.intermediate, gate_suh=suh, up_suh=suh,
                                          down_svh=rotations.down_svh)
        a16_rotations = replace(rotations, gate_suh=suh.expand(EXPERTS, hidden).contiguous(),
                                up_suh=suh.expand(EXPERTS, hidden).contiguous())
    single = _launch(props, k6=k6, capacity=single_capacity, hidden=hidden, intermediate=intermediate, tile=tile,
                     activations=activations, row_addresses=False, shared=True, mode=mode)
    merged = _launch(props, k6=k6, capacity=maximum, hidden=hidden, intermediate=intermediate, tile=tile,
                     activations=activations, row_addresses=True, shared=True, mode=mode)
    assert merged.row_addresses and not single.row_addresses
    assert merged.trellis_codebook == "fitq" and merged.activations == activations
    if a8:
        assert merged.fitq_ws_a8_fc2_split_rows == (6144 if maximum == 8192 and sm121 else 0)
        assert single.fitq_ws_a8_fc2_split_rows == 0
        assert merged.fitq_ws_a8_fused_reduce
        assert merged.fitq_ws_a8_shared_rotation == (mode == "shared")
        assert merged.fitq_ws_a8_in_kernel_finalize == sm121
        assert merged.fitq_ws_a8_abi_version == single.fitq_ws_a8_abi_version
    bind = lambda launch: bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, rotations, launch,
                                             gate_experts=(2, 2), up_experts=(2, 2))
    b_single, b_merged = bind(single), bind(merged)
    buf_single = make_mixed_trellis_buffers(single, device=device, sms=sms)
    members = _members(lengths, hidden, device, seed=623 + hidden + maximum)
    a16_single = a16_bind = a16_buf = None
    if a8:
        a16_single = _launch(props, k6=k6, capacity=single_capacity, hidden=hidden, intermediate=intermediate,
                             tile=tile, activations="a16", row_addresses=False, shared=False)
        a16_bind = bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, a16_rotations, a16_single,
                                      gate_experts=(2, 2), up_experts=(2, 2))
        a16_buf = make_mixed_trellis_buffers(a16_single, device=device, sms=sms)
    for m in members:
        buf_single.output.fill_(float("nan"))
        m["reference"] = run_bound_mixed_trellis(m["x"], m["weights"], m["ids"], b_single, buf_single).clone()
        torch.cuda.synchronize(device)
        assert torch.isfinite(m["reference"]).all() and m["reference"].count_nonzero()
        if a8:
            exact = run_bound_mixed_trellis(m["x"], m["weights"], m["ids"], a16_bind, a16_buf).float().cpu()
            got = m["reference"].float().cpu()
            if m["rows"] >= 64:
                rel = float(torch.linalg.norm(got - exact) / torch.linalg.norm(exact))
                cos = float(torch.nn.functional.cosine_similarity(got.flatten(), exact.flatten(), dim=0))
                assert rel < 2.5e-2 and cos > 0.9995, f"A8 singleton bound: rel_l2={rel} cos={cos}"
        else:
            # The A16 oracle rotates with each expert's own SUH.
            expected = reference_fitq_routed_moe(
                m["x"], m["ids"], m["weights"], gate, up, down, rotations,
                activation="silu", swiglu_limit=None, output_dtype=torch.bfloat16, tile_k=tile[0])
            assert_bitwise_equal(m["reference"], expected, f"fitq a16 singleton rows{m['rows']}")

    cases = 0
    for count in (1, 2):
        for order in permutations(range(len(members)), count):
            if sum(members[i]["rows"] for i in order) > maximum:
                continue
            for m in members:
                m["reply"].fill_(GUARD)
            x_addr, y_addr, ids, weights = _merged_tables(members, order, hidden, device)
            rows = int(x_addr.numel())
            if a8 and cases % 2:
                # Capacity-sized arena.
                live = make_mixed_trellis_buffers(merged, device=device, sms=sms)
                assert live.output.dtype == torch.int64 and tuple(live.output.shape) == (maximum,)
            else:
                live = make_mixed_trellis_segment_buffers(merged, rows=rows, device=device, sms=sms)
                if not a8:
                    live.fc1.fill_(float("nan"))
                    live.fc2.fill_(float("nan"))
            live.activated.fill_(float("nan"))
            live = replace(live, output=y_addr)
            # Route-pack buckets depend on live rows; warm outside the resolution guard.
            pack_topk_routes_by_expert(
                ids, BLOCK, EXPERTS, expert_map=mapping,
                packed_route_indices=live.packed_route_indices, block_expert_ids=live.block_expert_ids,
                packed_route_count=live.packed_route_count, expert_offsets=live.expert_offsets,
                expert_counts=live.expert_counts)
            if a8 and rows > merged.fitq_ws_a8_fc2_split_rows > 0:
                # Each FC2 token range packs its own routes: warm both buckets too.
                first = ((rows + 1) // 2 + 1) & ~1
                for part in (ids[:first], ids[first:]):
                    pack_topk_routes_by_expert(part, BLOCK, EXPERTS, expert_map=mapping)
            with kernel_resolution_guard("FITQ merged wave"):
                run_bound_mixed_trellis(x_addr, weights, ids, b_merged, live)
            torch.cuda.synchronize(device)
            label = f"fitq {activations} m{maximum} order={order} rows={rows}"
            _check_replies(members, order, hidden, label)
            if count == 2 and cases % 3 == 0:
                # Frozen CUDA-graph replay, twice (the A8 accumulator and exponents self-zero).
                graph = torch.cuda.CUDAGraph()
                with kernel_resolution_guard("FITQ merged wave graph capture"), torch.cuda.graph(graph):
                    run_bound_mixed_trellis(x_addr, weights, ids, b_merged, live)
                for _ in range(2):
                    for m in members:
                        m["reply"].fill_(GUARD)
                    graph.replay()
                    torch.cuda.synchronize(device)
                    _check_replies(members, order, hidden, label + " graph replay")
                graph.reset()
            cases += 1
    assert cases >= len(members)


def test_fitq_a8_row_addresses_refusals():
    base = dict(size_m=512, hidden_size=512, intermediate_size=512, tier0_num_experts=2,
                tier1_num_experts=2, top_k=2, max_m_blocks=20, sms=48, max_shared_mem=101376,
                force_tile_config=(64, 256, 64, 256), tier0_bits=4, tier1_bits=1046,
                trellis_codebook="fitq", moe_block_size=64, warp_specialized=True,
                activations="a8", row_addresses=True, full_rotation_output_dtype="bf16")
    with pytest.raises(ValueError, match="row addresses require"):
        compile_mixed_trellis(**base, broadcast_suh=True, ws_shared_fc1_rotation=True, a8_schedule="retrofit")
    with pytest.raises(ValueError, match="1..8192"):
        compile_mixed_trellis(**{**base, "size_m": 8193}, broadcast_suh=True, ws_shared_fc1_rotation=True)


def test_fitq_a8_row_addresses_static_eligibility():
    from b12x.moe._shared.kernels.w4a16.fitq_ws_a8 import fitq_ws_a8_fused_eligibility

    common = dict(trellis_codebook="fitq", activations="a8", warp_specialized=True, hidden_size=4096,
                  intermediate_size=1024, fc1_tile_n=256, fc2_tile_n=256, row_addresses=True)
    for capability in ((12, 1), (12, 0)):
        for rotation in (dict(), dict(broadcast_suh=True), dict(broadcast_suh=True, shared_fc1_rotation=True)):
            ok, reason = fitq_ws_a8_fused_eligibility(**common, capability=capability, **rotation)
            assert ok, reason
