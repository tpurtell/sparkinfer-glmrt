"""A routed row keeps its bits in every decode capacity of its expert package.

The engine launches the first capacity (1, 16, 80, 128) that holds the wave, so
the same row runs alone in m1 and beside 127 others in m128. Each row alone
through m1 is the reference; every other batch must return the same BF16 bits.

With ordinary random data this proves little: the FP32 sums are then almost
exact, and even a reversed K order rounds to the same BF16 output. The test
therefore also uses ``cancel`` data, where the second half of every K sum nearly
undoes the first: partial sums are large, the result is small, and the order of
the additions shows. The control tests reverse the K blocks of gate/up and of the
down projection, which must change bits; without them an unchanged output would
not mean that the order is the same.

The scratch memory is filled with another pattern before every launch, because
the programs may not read what they did not write.

One program set per expert kernel family; the weights are synthetic.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import itertools

import pytest
import torch

from ..conftest import require_b12x

CAPACITIES = (1, 16, 80, 128)
BATCHES = (2, 3, 4, 8, 15, 16, 17, 64, 80, 81, 128)
ROWS = 128
# name: (geometry, TP world, weight scale block)
CASES = {
    "fp8-gemv": ("glm", 4, 128),
    "mxfp4-gemv": ("mimop", 6, 32),
    "mxfp8-stream": ("inkling2_mxfp8", 4, 32),
    "nvfp4-calibrated": ("glmf_nvfp4a4", 2, 16),
    "nvfp4-divisor": ("minimax_nvfp4a4", 3, 16),
    "nvfp4-dynamic-padded": ("inkling2_nvfp4", 4, 16),
    "nvfp4-dynamic-w576": ("inkling2_nvfp4", 4, 16),  # exact slice: own kernels up to 16 rows
    "nvfp4-dynamic": ("inkling2_nvfp4", 2, 16),
    "nvfp4-dynamic-mini": ("inkling2_mini_nvfp4", 1, 16),
    "nvfp4-qwen4": ("qwen4_nvfp4a4", 4, 16),
    "fp8-qwen4": ("qwen4", 4, 128),
    "mxfp8-stream-mini": ("inkling2_mini_mxfp8", 1, 32),
    "bf16-gemv": ("step5_bf16", 4, 16),
    "nvfp4-modelopt-dense": ("lfm3_dense_nvfp4", 1, 16),  # one expert, so every row is in its chunks
    "mxfp4-clamped-relu2-nano": ("nemochonk_nano", 2, 32),
    "mxfp4-clamped-relu2-flash": ("nemochonk_flash", 4, 32),
}


EXACT_SLICE = {"nvfp4-dynamic-w576": 576}


def _with_slice(g, width):
    """``g`` with the stored slice of an exact ``tp<n>-w<width>`` package instead of the padded one."""
    @dataclass(frozen=True)
    class ExactSlice(type(g)):
        width: int = 0

        @property
        def slice(self):
            return self.width

    return ExactSlice(**{f.name: getattr(g, f.name) for f in fields(g)}, width=width)


@pytest.fixture(scope="module", autouse=True)
def _b12x():
    require_b12x()


def _generator(seed):
    return torch.Generator(device="cuda").manual_seed(seed)


def _spread(shape, generator, sigma):
    return torch.exp(torch.randn(shape, device="cuda", generator=generator) * sigma)


def _e2m1(x):
    """Packed E2M1 codes of ``x``, even element low."""
    levels = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], device="cuda")
    codes = torch.bucketize(x.abs(), (levels[1:] + levels[:-1]) / 2) | torch.where(x < 0, 8, 0)
    return (codes[..., 0::2] | (codes[..., 1::2] << 4)).to(torch.uint8)


class Package:
    """The decode programs of one geometry with one synthetic weight set."""

    def __init__(self, name, cancel):
        from b12x.integration.cuteafd import fp8_moe
        from b12x.integration.cuteafd.fp8_moe import GEOMETRIES, compile_fp8_moe_aot, fp8_moe_scratch_bytes

        geometry, tp, self.block = CASES[name]
        g = GEOMETRIES[geometry].with_tp(tp)
        self.name, self.g = name, _with_slice(g, EXACT_SLICE[name]) if name in EXACT_SLICE else g
        g = self.g
        self.cancel, self.dynamic = cancel, g.dynamic_nvfp4
        # FP8, MXFP4 and MXFP8 Sparks take FP8 K32 wire rows, NVFP4 and BF16 take BF16.
        self.wire = g.weights not in ("nvfp4", "bf16")
        # The route weight enters before the down projection: a single route then needs its real weight.
        self.early_gamma = g.dynamic_nvfp4 or g.weights == "mxfp8"
        self.launches, compile_program = {}, fp8_moe.compile_program

        def compile_and_keep(launch, **options):
            self.launches[options["geometry"]["max_rows"]] = launch
            return compile_program(launch, **options)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(fp8_moe, "compile_program", compile_and_keep)
            self.programs = {c: compile_fp8_moe_aot(g, route="auto", max_rows=c, wire=self.wire) for c in CAPACITIES}
        self.scratch_bytes = {c: fp8_moe_scratch_bytes(g, "auto", c, self.wire, max_rows=c) for c in CAPACITIES}
        self.scratch = torch.empty(max(self.scratch_bytes.values()), device="cuda", dtype=torch.uint8)
        self.poison = itertools.cycle((0xFF, 0x00, 0x5A))  # NaN in every float format, zero, ordinary values
        self.weights = []
        for slot, (rows, cols) in enumerate(((g.slice, g.hidden), (g.slice, g.hidden), (g.hidden, g.slice))):
            self.weights += self._matrix(slot, rows, cols)

    def _matrix(self, slot, rows, cols):
        """One projection with widely spread block scales, so that FP32 sums really round."""
        kind, sigma = self.g.weights, 2.0 if self.cancel else 1.0
        codes, scales, amax = [], [], []
        for expert in range(self.g.experts):
            generator = _generator(slot * 100003 + expert)
            if kind == "fp8":
                codes.append((torch.randn((rows, cols), device="cuda", generator=generator) * 100).clamp(-448, 448)
                             .to(torch.float8_e4m3fn).view(torch.uint8))
                scales.append(_spread((rows // 128, cols // 128), generator, sigma) * 2e-4)
                continue
            values = (torch.randn((rows, cols // self.block, self.block), device="cuda", generator=generator) * 0.02
                      * _spread((rows, cols // self.block, 1), generator, sigma))
            top = values.abs().amax(-1, keepdim=True)
            if kind == "bf16":
                codes.append(values.view(rows, cols).bfloat16())
                scales.append(torch.empty((0, 0), device="cuda", dtype=torch.uint8))
            elif kind in ("mxfp4", "mxfp8"):
                power = torch.ceil(torch.log2(top / (6 if kind == "mxfp4" else 448))).clamp(-126, 127)
                scaled = (values / torch.exp2(power)).view(rows, cols)
                codes.append(_e2m1(scaled) if kind == "mxfp4" else scaled.to(torch.float8_e4m3fn).view(torch.uint8))
                scales.append((power[..., 0] + 127).to(torch.uint8))
            else:
                largest = values.abs().amax()
                scale = (top / 6 * (2688 / largest)).clamp(2 ** -6, 448).to(torch.float8_e4m3fn)
                codes.append(_e2m1((values * (2688 / largest) / scale.float()).view(rows, cols)))
                scales.append(scale[..., 0].view(torch.uint8))
                amax.append(largest)
        codes, scales = torch.stack(codes).contiguous(), torch.stack(scales).contiguous()
        if self.cancel:
            self._mirror(codes, scales, slot)
        if kind in ("mxfp4", "mxfp8"):  # scale rows end on whole 32-bit words
            scales = torch.nn.functional.pad(scales, (0, -scales.shape[-1] % 4), value=127).contiguous()
        elif kind == "nvfp4" and self.dynamic:
            scales = torch.cat([scales.flatten(), torch.stack(amax).view(torch.uint8),
                                torch.tensor([2688.0], device="cuda").view(torch.uint8)])
        elif kind == "nvfp4":
            factors = torch.cat([torch.stack(amax) / 2688, torch.full((self.g.experts,), 0.02, device="cuda")])
            factors = 1 / factors if self.g.scale_convention == "divisor" else factors
            scales = torch.cat([scales.flatten(), factors.view(torch.uint8)])
        return [codes, scales]

    def _mirror(self, codes, scales, slot):
        """Second half of K = minus the first half, except for 1 % of the bytes, or two bytes per sum
        where a narrow slice would have fewer: a sum without any is exactly zero and shows nothing.
        The gate/up rows repeat too, so that the activations the down projection sums also come in
        equal pairs."""
        half, scale_half = codes.shape[2] // 2, scales.shape[2] // 2
        keep = torch.rand(codes[:, :, half:].shape, device="cuda", generator=_generator(900 + slot)) < max(0.01, 2 / half)
        if self.g.weights == "bf16":
            negative = -codes[:, :, :half]
        else:
            negative = codes[:, :, :half] ^ (0x80 if self.g.weights in ("fp8", "mxfp8") else 0x88)
        codes[:, :, half:] = torch.where(keep, codes[:, :, half:], negative)
        scales[:, :, scale_half:] = scales[:, :, :scale_half]
        if slot < 2:
            rows, scale_rows = codes.shape[1] // 2, scales.shape[1] // 2
            codes[:, rows:] = codes[:, :rows]
            scales[:, scale_rows:] = scales[:, :scale_rows]

    def inputs(self, seed):
        hidden, generator = self.g.hidden, _generator(1000 + seed)
        x = (torch.randn((ROWS, hidden // 16, 16), device="cuda", generator=generator)
             * _spread((ROWS, hidden // 16, 1), generator, 1.5 if self.cancel else 0.8)
             * _spread((ROWS, 1, 1), generator, 0.4)).view(ROWS, hidden).bfloat16()
        if self.cancel:
            x[:, hidden // 2:] = x[:, :hidden // 2]
        if not self.wire:
            return x
        blocks = x.float().view(ROWS, hidden // 32, 32)
        power = torch.ceil(torch.log2(blocks.abs().amax(-1).clamp_min(1e-4) / 448)).clamp(-127, 127)
        payload = (blocks / torch.exp2(power)[..., None]).to(torch.float8_e4m3fn).view(ROWS, hidden)
        return torch.cat([payload.view(torch.uint8), (power + 127).to(torch.uint8)], 1)

    def routes(self, seed, mode):
        """``spread``: random experts; ``same``: one route set, so an expert gets every row;
        ``mixed``: two crowded experts beside sparse ones, in random slots."""
        generator, (experts, top_k) = _generator(2000 + seed), (self.g.experts, self.g.top_k)
        score = torch.rand((ROWS, experts), device="cuda", generator=generator)
        if mode == "same":
            score = score[:1].expand(ROWS, experts).clone()
        if mode == "mixed":
            score[:, :2] += 2
        ids = score.topk(top_k, -1).indices.int()
        if mode == "mixed":
            ids = ids.gather(1, torch.rand((ROWS, top_k), device="cuda", generator=generator).argsort(1))
        gamma = torch.rand((ROWS, top_k), device="cuda", generator=generator) + 1e-3
        return ids, gamma / gamma.sum(1, keepdim=True)

    def one_route(self, gamma, seed=0):
        """Only one route per row has weight: its down output is the result, nothing can mask it."""
        rows = torch.arange(ROWS, device="cuda")
        slot = (rows + seed) % self.g.top_k
        one = torch.zeros_like(gamma)
        one[rows, slot] = gamma[rows, slot] if self.early_gamma else 1.0
        return one

    def launch(self, x, ids, gamma, *, capacity=None, weights=None):
        rows = x.shape[0]
        capacity = capacity or next(c for c in CAPACITIES if c >= rows)
        out = torch.full((rows + 2, self.g.hidden), 11, device="cuda", dtype=torch.bfloat16)
        scratch = self.scratch[:self.scratch_bytes[capacity]].fill_(next(self.poison))
        self.programs[capacity].launch(x.clone(), ids.contiguous(), gamma.contiguous(), *(weights or self.weights),
                                       out[1:], scratch, scalars=(rows,))
        torch.cuda.synchronize()
        assert bool((out[[0, -1]] == 11).all()), "wrote outside the output"
        return out[1:-1]

    def alone(self, x, ids, gamma):
        return torch.cat([self.launch(x[i:i + 1], ids[i:i + 1], gamma[i:i + 1]) for i in range(ROWS)])

    def _flip(self, weights, slot, dim, block):
        """Reverse the order of the ``block``-wide rows (dim 1) or columns (dim 2) of one projection."""
        g = self.g
        rows, cols = (g.hidden, g.slice) if slot == 2 else (g.slice, g.hidden)
        codes, scales = weights[2 * slot], weights[2 * slot + 1]
        extent, count = (rows, cols)[dim - 1], (rows, cols)[dim - 1] // block

        def flip(matrix):
            groups = min(count, matrix.shape[dim])  # one FP8 scale spans 128, so it may cover two blocks
            parts = matrix.view(*matrix.shape[:dim], groups, matrix.shape[dim] // groups, *matrix.shape[dim + 1:])
            return parts.flip(dim).reshape(matrix.shape).contiguous()

        assert extent % block == 0
        weights[2 * slot] = flip(codes)
        if g.weights != "bf16":
            scale_rows = rows // 128 if g.weights == "fp8" else rows
            shape = (g.experts, scale_rows, cols // self.block)
            size = g.experts * scale_rows * (cols // self.block)
            flat = scales.flatten()  # NVFP4 factors follow the block scales
            weights[2 * slot + 1] = torch.cat([flip(flat[:size].view(shape)).flatten(), flat[size:]])

    def reversed_gate_up(self, x):
        """The same products with the K blocks of 128 in reverse order: the exact sums are unchanged."""
        g, blocks = self.g, self.g.hidden // 128
        if self.wire:
            x = torch.cat([part.view(ROWS, blocks, -1).flip(1).flatten(1) for part in (x[:, :g.hidden], x[:, g.hidden:])], 1)
        else:
            x = x.view(ROWS, blocks, 128).flip(1).flatten(1)
        weights = list(self.weights)
        for slot in (0, 1):
            self._flip(weights, slot, 2, 128)
        return x, weights

    def reversed_down(self, x):
        """The same for the down projection: the intermediate columns change places, in all three matrices.
        A narrow slice has only two blocks of 128, and a + b = b + a: FP8 and NVFP4 reverse blocks of 64."""
        weights, block = list(self.weights), 64 if self.g.weights in ("fp8", "nvfp4") else 128
        for slot in (0, 1):
            self._flip(weights, slot, 1, block)
        self._flip(weights, 2, 2, block)
        return x, weights


def _differ(got, reference):
    return int((got.contiguous().view(torch.int16) != reference.contiguous().view(torch.int16)).sum())


@pytest.fixture(scope="module", params=[(name, cancel) for name in CASES for cancel in (False, True)],
                ids=lambda p: f"{p[0]}-{'cancel' if p[1] else 'plain'}")
def package(request):
    yield Package(*request.param)
    torch.cuda.empty_cache()


def test_only_the_exact_slice_runs_the_small_row_kernels(package):
    """Without this, a case could pass on the ordinary kernels in every capacity."""
    small = [c for c, launch in package.launches.items() if getattr(launch.prefill, "fast_small_m", False)]
    assert small == ([1, 16] if package.name == "nvfp4-dynamic-w576" else [])


@pytest.mark.parametrize("mode", ["spread", "same", "mixed"])
def test_a_row_keeps_its_bits_in_every_decode_capacity(package, mode):
    zeros = []  # judged last: a poor input must not hide the comparison
    for seed in range(2):
        x = package.inputs(seed)
        ids, gamma = package.routes(seed, mode)
        for weight in (gamma, package.one_route(gamma, seed)):
            alone = package.alone(x, ids, weight)
            zeros.append(float((alone == 0).float().mean()))
            assert bool(alone.isfinite().all())
            runs = [(rows, None) for rows in BATCHES]
            runs += [(rows, c) for rows in (1, 16) for c in CAPACITIES if c > rows]
            for rows, capacity in runs:
                got = package.launch(x[:rows], ids[:rows], weight[:rows], capacity=capacity)
                differ = _differ(got, alone[:rows])
                assert differ == 0, f"{rows} rows in m{capacity or 'first fit'}: {differ} elements differ from m1"
            order = torch.arange(ROWS - 1, -1, -1, device="cuda")
            assert _differ(package.launch(x[order], ids[order], weight[order]), alone[order]) == 0, "reversed rows"
    assert max(zeros) < 0.7, f"the rows are equal, but the inputs say little: exact zeros {zeros}"


@pytest.mark.parametrize("projection", ["gate_up", "down"])
def test_control_another_order_of_the_sum_changes_bits(package, projection):
    x = package.inputs(0)
    # Every route has weight: four-bit activations hide most of what the gate/up order changes, and
    # with one route per row an input set can happen to show nothing.
    ids, gamma = package.routes(0, "spread")
    x_reversed, weights = getattr(package, f"reversed_{projection}")(x)
    got, reference = package.launch(x_reversed, ids, gamma, weights=weights), package.launch(x, ids, gamma)
    if package.cancel:
        assert _differ(got, reference) > 0
    else:
        # Ordinary data hides the order, but shows a wrong reordering: other products, not other rounding.
        error, size = (got.float() - reference.float()).abs().max(), reference.float().abs().max()
        assert float(error) <= 0.02 * float(size), f"the reordered weights compute something else: {error} of {size}"
