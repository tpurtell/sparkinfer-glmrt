"""The dSpark drafter's routed experts through the grouped BF16 program (``fp8_moe``'s ``LING33_DSPARK_EXPERTS``, route
decode) against the drafter's per-row program and the CPU reference.

Both round at the same places, but the grouped sums run on the tensor cores, whose order and rounding inside one sum
PTX leaves open, and its silu is one division where the per-row program multiplies by a rounded sigmoid. The bits
therefore need not be the same: the test prints the distance and bounds it by two BF16 steps of the largest value
(an output is a sum of four rounded routes, so a small output can be off by more than its own last bit) and the
count of differing values by one in twenty. A row's result must not depend on the
other rows of its launch, as in the per-row program.
"""
from __future__ import annotations

import math

import pytest
import torch

from ..conftest import require_b12x
from .test_cuteafd_expert_contract import PRE, bf16_reference

# Rows of 1, 4, 12 and 16 requests with blocks of 5.
ROWS = (5, 20, 60, 80)


def _bf16_step(value: float) -> float:
    """The distance between neighbouring BF16 values at ``value`` (8 significant bits)."""
    return 2.0 ** (math.floor(math.log2(value)) - 7)


def test_cpu_geometry_is_the_drafters():
    from b12x.integration.cuteafd import ling33_dspark as ds
    from b12x.integration.cuteafd.fp8_moe import GEOMETRIES, LING33_DSPARK_EXPERTS, fp8_moe_scratch_bytes

    g, d = LING33_DSPARK_EXPERTS, ds.Ling33DsparkGeometry()
    # Not a registered geometry: no package, reply program or default export follows from it.
    assert g.name == "ling33_dspark" and g.name not in GEOMETRIES and g not in GEOMETRIES.values()
    assert (g.hidden, g.experts, g.top_k, g.intermediate, g.slice) == (d.hidden, d.num_experts, d.top_k, d.moe_inter, d.moe_inter)
    assert (g.weights, g.activation, g.swiglu_limit, g.projection, g.tp) == ("bf16", PRE, 0.0, "bf16", 1)
    # What the engine plans for a launch of 64 rows: the grouping table, two maps, and a route's rows in three widths.
    assert fp8_moe_scratch_bytes(g, "decode", 64, False) == 2_048 + 2 * 1_024 + 2_097_152 + 1_310_720 + 655_360
    assert fp8_moe_scratch_bytes(g, "decode", 128, False) > fp8_moe_scratch_bytes(g, "decode", 64, False)
    inventory = ds.ling33_dspark_program_inventory()
    assert [inventory[f"ling33_dspark_moe_grouped_m{rows}"][0] for rows in (64, 128)] == [64, 128]


@pytest.mark.parametrize("capacity", [64, 128])
def test_gpu_grouped_against_the_per_row_program(capacity):
    require_b12x()
    from b12x.integration.cuteafd import ling33_dspark as ds
    from b12x.integration.cuteafd.fp8_moe import LING33_DSPARK_EXPERTS, fp8_moe_scratch_bytes

    torch.backends.cuda.matmul.allow_tf32 = False
    g, d = LING33_DSPARK_EXPERTS, ds.Ling33DsparkGeometry()
    most = max(rows for rows in ROWS if rows <= capacity)
    gen = torch.Generator(device="cuda").manual_seed(1514)
    w1, w3 = [(torch.randn(g.experts, g.slice, g.hidden, device="cuda", generator=gen) * 0.03).bfloat16() for _ in range(2)]
    w2 = (torch.randn(g.experts, g.hidden, g.slice, device="cuda", generator=gen) * 0.03).bfloat16()
    x = torch.randn(most, g.hidden, device="cuda", generator=gen).bfloat16()
    # Four different experts a row, as the drafter's router picks them; the rows of a block share most of theirs.
    ids = torch.stack([torch.randperm(24, device="cuda", generator=gen)[:g.top_k] + 8 * (row // 5 % 13)
                       for row in range(most)]).to(torch.int32)
    weights = torch.rand(most, g.top_k, device="cuda", generator=gen)
    weights = weights / weights.sum(1, keepdim=True) * 2.5
    unused = torch.empty(0, device="cuda", dtype=torch.uint8)
    scratch = torch.empty(fp8_moe_scratch_bytes(g, "decode", capacity, False), device="cuda", dtype=torch.uint8)
    own_scratch = torch.empty(ds.ling33_dspark_moe_scratch_bytes(d, capacity), device="cuda", dtype=torch.uint8)
    grouped = ds.compile_ling33_dspark_moe_grouped_aot(d, max_rows=capacity)
    per_row = ds.compile_ling33_dspark_moe_aot(d, max_rows=capacity)
    assert grouped.geometry["route"] == "decode" and grouped.geometry["weights"] == "bf16"
    assert max(grouped.scratch_bytes(capacity).values()) == scratch.numel()
    packed = ds.pack_ling33_dspark_gate_up_bf16(w1, w3)

    def run(rows):
        out, own = torch.full_like(x[:rows], 42.0), torch.full_like(x[:rows], 42.0)
        grouped.launch(x[:rows], ids[:rows], weights[:rows], w1, unused, w3, unused, w2, unused, out, scratch, scalars=(rows,))
        per_row.launch(x[:rows], ids[:rows], weights[:rows], packed, w2, own, own_scratch, scalars=(rows,))
        torch.cuda.synchronize()
        return out, own

    whole, whole_own = run(most)
    reference = bf16_reference(x, ids, weights, w1, w3, w2, 0, PRE)
    for rows in (rows for rows in ROWS if rows <= capacity):
        out, own = run(rows)
        assert torch.equal(own, whole_own[:rows])
        assert torch.equal(out, whole[:rows]), f"{rows} rows: a row's result depends on the other rows of the launch"
        for name, other in (("the per-row program", own), ("the CPU reference", reference[:rows])):
            apart = (out.float() - other.float()).abs()
            scale = other.float().abs().max().item()
            print(f"grouped against {name}, capacity {capacity}, {rows} rows: {int(torch.count_nonzero(out != other))} of "
                  f"{out.numel()} values differ, largest difference {apart.max().item():.6g} at values up to {scale:.4g}")
            assert apart.max().item() <= 2 * _bf16_step(scale), name
            assert int(torch.count_nonzero(out != other)) <= out.numel() // 20, name
            assert torch.nn.functional.cosine_similarity(out.float().flatten(), other.float().flatten(), dim=0) > 0.9999
        assert torch.count_nonzero(out) > 0
    # A route outside the experts adds nothing, in either program.
    ids[most - 1, 1] = -1
    out, own = run(most)
    assert torch.equal(out[: most - 1], whole[: most - 1]) and torch.equal(own[: most - 1], whole_own[: most - 1])
    assert (out[most - 1].float() - own[most - 1].float()).abs().max().item() <= 2 * _bf16_step(own.float().abs().max().item())
    assert not torch.equal(out[most - 1], whole[most - 1])


def test_gpu_one_group_across_the_chunk_of_64_rows():
    """All rows pick the same four experts, so each expert's group passes the kernel's chunk of 64 rows at row 65."""
    require_b12x()
    from b12x.integration.cuteafd import ling33_dspark as ds
    from b12x.integration.cuteafd.fp8_moe import LING33_DSPARK_EXPERTS, fp8_moe_scratch_bytes

    torch.backends.cuda.matmul.allow_tf32 = False
    g, d, capacity = LING33_DSPARK_EXPERTS, ds.Ling33DsparkGeometry(), 128
    gen = torch.Generator(device="cuda").manual_seed(1514)
    w1, w3 = [(torch.randn(g.experts, g.slice, g.hidden, device="cuda", generator=gen) * 0.03).bfloat16() for _ in range(2)]
    w2 = (torch.randn(g.experts, g.hidden, g.slice, device="cuda", generator=gen) * 0.03).bfloat16()
    x = torch.randn(65, g.hidden, device="cuda", generator=gen).bfloat16()
    ids = torch.tensor([3, 17, 40, 99], device="cuda", dtype=torch.int32).repeat(65, 1)
    weights = torch.rand(65, g.top_k, device="cuda", generator=gen)
    weights = weights / weights.sum(1, keepdim=True) * 2.5
    unused = torch.empty(0, device="cuda", dtype=torch.uint8)
    scratch = torch.empty(fp8_moe_scratch_bytes(g, "decode", capacity, False), device="cuda", dtype=torch.uint8)
    grouped = ds.compile_ling33_dspark_moe_grouped_aot(d, max_rows=capacity)

    def run(rows):
        out = torch.full_like(x[:rows], 42.0)
        grouped.launch(x[:rows], ids[:rows], weights[:rows], w1, unused, w3, unused, w2, unused, out, scratch, scalars=(rows,))
        torch.cuda.synchronize()
        return out

    below, at, over = run(63), run(64), run(65)
    assert torch.equal(below, at[:63]) and torch.equal(at, over[:64]), "a row's result depends on its group's chunks"
    reference = bf16_reference(x, ids, weights, w1, w3, w2, 0, PRE)
    apart = (over.float() - reference.float()).abs()
    assert apart.max().item() <= 2 * _bf16_step(reference.float().abs().max().item())
    assert apart[64].max().item() <= 2 * _bf16_step(reference[64].float().abs().max().item()), "the row of the second chunk"
    assert int(torch.count_nonzero(over != reference)) <= over.numel() // 20
