"""An EXL3 routed row keeps its bits in every decode capacity of its package.

The engine runs a decode wave in the first capacity (1, 80, 128) that holds it, so the same row runs alone in m1 and
beside 127 others in m128. Up to 80 rows many shapes run a persistent decode kernel, above it the cooperative one; the
export manifest does not name the kernel, so the engine cannot see the switch. Each row alone through m1 is the
reference. m16 is left out: its wider K tile adds in another order, the engine skips it, and the control uses it to show
that this data exposes such an order.

One case per shape of a family that decodes more than 64 rows with EXL3 experts: the two RTX splits on SM120, the
Spark slices on SM121. The weights are synthetic.
"""
from __future__ import annotations

import pytest
import torch

from b12x.moe._shared.kernels.w4a16.host import route_pack_capacity
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    EXL3_AOT_MAX_SMS,
    bind_mixed_trellis,
    compile_mixed_trellis,
    make_mixed_trellis_buffers,
    run_bound_mixed_trellis,
)

from .test_sm120_k4_decode import _make_bundle

CAPACITIES = (1, 80, 128)
BATCHES = (2, 7, 16, 17, 33, 64, 65, 80, 81, 127, 128)
ROWS = 128
ACTIVE = 32
STREAM = "l2=2,pf1=0,pf2=0,pdl=1"
FAMILIES = {
    # hidden, experts, top-k, activation, tier bits
    "qwen4": (2560, 512, 10, "silu", (4, 5)),
    "kimik3": (3584, 896, 16, "situ", (2, 3)),
    "muse": (4096, 256, 8, "silu", (4, 5)),
    "inkling2": (4608, 384, 8, "situ", (4, 5)),
}
RTX = [("qwen4", 640), ("qwen4", 384), ("qwen4", 256), ("kimik3", 3072), ("kimik3", 1536),
       ("muse", 4096), ("muse", 2048), ("inkling2", 2304), ("inkling2", 1152)]
# (family, width, compact, decode schedule, 128-wide tile at two CTAs per SM)
SPARK = [("qwen4", 640, False, None, False), ("qwen4", 256, True, STREAM, False),
         ("kimik3", 512, False, STREAM, False), ("kimik3", 384, False, None, False),
         ("muse", 1024, False, None, False), ("muse", 768, False, STREAM, True), ("muse", 768, True, STREAM, True),
         ("muse", 640, False, STREAM, True), ("inkling2", 640, True, None, False),
         ("inkling2", 384, False, None, False), ("inkling2", 384, True, None, False)]
CASES = [(12, 0, *case, False, None, False) for case in RTX] + [(12, 1, *case) for case in SPARK]


class Package:
    def __init__(self, family, width, compact, schedule, narrow):
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.hidden, self.experts, self.top_k, self.activation, self.bits = FAMILIES[family]
        self.width, self.compact, self.schedule, self.narrow = width, compact, schedule, narrow
        self.arch = tuple(torch.cuda.get_device_capability(self.device))
        widths = [width - 128 * (e % 2) for e in range(ACTIVE)] if compact else None
        self.bundles = {}
        self.widths = widths
        self.programs = {capacity: self.compile(capacity) for capacity in CAPACITIES}

    def bundle(self, tile_k):
        if tile_k not in self.bundles:
            self.bundles[tile_k] = _make_bundle(
                codebook="mcg", bits=self.bits, hidden=self.hidden, inter=self.width, num_experts=self.experts,
                active_experts=ACTIVE, top_k=self.top_k, activation=self.activation, tile_k=tile_k,
                device=self.device, seed=1146, compact_widths=self.widths)
        return self.bundles[tile_k]

    def compile(self, capacity, tile_k=64):
        bundle, props = self.bundle(tile_k), torch.cuda.get_device_properties(self.device)
        slots = route_pack_capacity(capacity * self.top_k, 8, self.experts, topk=self.top_k)[1]
        launch = compile_mixed_trellis(
            size_m=capacity, hidden_size=self.hidden, intermediate_size=self.width,
            tier0_num_experts=bundle["t0_n"], tier1_num_experts=bundle["t1_n"], route_num_experts=self.experts,
            top_k=self.top_k, max_m_blocks=(slots + 7) // 8, sms=EXL3_AOT_MAX_SMS[self.arch],
            workspace_sms=EXL3_AOT_MAX_SMS[self.arch], max_shared_mem=props.shared_memory_per_block_optin,
            force_tile_config=(64, 128, 64, 128) if self.narrow and tile_k == 64 else bundle["tile_cfg"],
            tier0_bits=self.bits[0], tier1_bits=self.bits[1], trellis_codebook="mcg", activation=self.activation,
            swiglu_limit=None, moe_block_size=8, rotation_input_dtype="bf16",
            full_rotation_output_dtype="fp32" if self.arch == (12, 0) else "bf16", route_ids_dtype=torch.int32,
            compact_weights=self.compact, force_blocks_per_sm=2 if self.narrow and tile_k == 64 else None,
            decode_schedule=self.schedule if capacity <= 80 or self.narrow else None)
        binding = bind_mixed_trellis(bundle["tier0"], bundle["tier1"], bundle["g2c"], bundle["desc"],
                                     bundle["rotations"], launch, gate_experts=bundle["gate_counts"],
                                     up_experts=bundle["up_counts"])
        return launch, binding, make_mixed_trellis_buffers(launch, device=self.device, sms=EXL3_AOT_MAX_SMS[self.arch])

    def launch(self, x, ids, weights, program=None):
        rows = x.shape[0]
        _, binding, buffers = program or self.programs[next(c for c in CAPACITIES if c >= rows)]
        buffers.output.fill_(float("nan"))
        out = run_bound_mixed_trellis(x.contiguous(), weights.contiguous(), ids.contiguous(), binding, buffers)
        torch.cuda.synchronize(self.device)
        return out[:rows].clone()

    def inputs(self, seed, mode):
        """``spread``: random experts; ``same``: one route set, so an expert gets every row. The scale of ``x`` varies
        between the H128 blocks, so that the FP32 sums over K really round; SiLU rows are small enough for FP16."""
        generator = torch.Generator(device=self.device).manual_seed(seed)

        def rand(*shape):
            return torch.rand(shape, device=self.device, generator=generator)

        def randn(*shape):
            return torch.randn(shape, device=self.device, generator=generator)

        scale = 0.02 if self.activation == "situ" else 0.002
        x = randn(ROWS, self.hidden // 128, 128) * torch.exp(randn(ROWS, self.hidden // 128, 1) * 1.5) * scale
        score = rand(ROWS, ACTIVE) if mode == "spread" else rand(1, ACTIVE).expand(ROWS, ACTIVE)
        ids, weights = score.topk(self.top_k, -1).indices.int(), rand(ROWS, self.top_k) + 1e-3
        return x.view(ROWS, self.hidden).bfloat16(), ids, weights / weights.sum(1, keepdim=True)


def _differ(got, reference):
    kind = torch.int16 if got.element_size() == 2 else torch.int32
    return int((got.contiguous().view(kind) != reference.contiguous().view(kind)).any(1).sum())


@pytest.fixture(scope="module", params=CASES, ids=lambda c: f"sm12{c[1]}-{c[2]}-w{c[3]}{'-compact' if c[4] else ''}")
def package(request):
    major, minor, *case = request.param
    if not torch.cuda.is_available() or tuple(torch.cuda.get_device_capability()) != (major, minor):
        pytest.skip(f"needs an SM{major}{minor} card")
    yield Package(*case)
    torch.cuda.empty_cache()


@pytest.mark.parametrize("mode", ["spread", "same"])
def test_a_row_keeps_its_bits_in_every_decode_capacity(package, mode):
    x, ids, weights = package.inputs(1, mode)
    alone = torch.cat([package.launch(x[i:i + 1], ids[i:i + 1], weights[i:i + 1]) for i in range(ROWS)])
    assert bool(alone.isfinite().all()), "the data overflows"
    assert float((alone == 0).float().mean()) < 0.1
    for rows in BATCHES:
        for first in {0, ROWS - rows}:
            part = slice(first, first + rows)
            differ = _differ(package.launch(x[part], ids[part], weights[part]), alone[part])
            assert differ == 0, f"{differ} of {rows} rows from {first} differ from the same rows alone"
    for capacity in (80, 128):
        one = package.launch(x[:1], ids[:1], weights[:1], package.programs[capacity])
        assert _differ(one, alone[:1]) == 0, f"one row in m{capacity}"


def test_control_the_wider_k_tile_changes_bits(package):
    if package.narrow or package.compact:
        pytest.skip("the same data as the family's other slices")
    x, ids, weights = package.inputs(1, "spread")
    wide = package.launch(x[:16], ids[:16], weights[:16], package.compile(16, tile_k=128))
    assert _differ(wide, package.launch(x[:16], ids[:16], weights[:16])) > 0
