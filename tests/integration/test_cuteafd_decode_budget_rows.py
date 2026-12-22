"""A decode or verify row has the same bits alone and in every batch up to DECODE_ROWS=128.

One launch of 128 rows is the reference. Batches of 1, 2, 16, 17, 64 and 65 rows, cut from the start and from
the end of the same rows, must give the same bits in every output. Row counts are not compared with a program
that switches at the same count: both sides are the program the engine launches for a 128-row decode budget.

The guard tests end every input at an unmapped page, so one row read past ``rows`` faults. A memory checker
does not see such a read when it comes from TMA or lands in a neighbouring allocation.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

try:
    from ..conftest import require_b12x
except ImportError:  # the guard cases run this file as a script
    require_b12x = None

BUDGET = 128
BATCHES = (1, 2, 16, 17, 64, 65)
GUARD_ROWS = (1, 15, 17, 64, 65, 127, 128)

# [N, K] of the FP8 core projections Kimi K3, Muse Spark and Inkling 2 launch from ``native_attention_*``,
# whole and on one of two GPUs, and whether a K-split output stays FP32.
NATIVE = {
    "kimi": ((18432, 1536, 0), (9216, 1536, 0), (7168, 12288, 0), (7168, 6144, 1), (1536, 7168, 0), (640, 7168, 0),
             (12288, 7168, 0), (6144, 7168, 0), (3072, 7168, 0), (7168, 6144, 0), (7168, 3072, 0), (7168, 3072, 1),
             (3584, 7168, 0), (7168, 3584, 0), (33792, 7168, 0), (16896, 7168, 0), (7168, 33792, 0), (7168, 16896, 0),
             (7168, 16896, 1)),
    "muse": ((8192, 8192, 0), (8192, 4096, 0), (8192, 4096, 1), (4096, 8192, 0), (1024, 8192, 0), (512, 8192, 0),
             (2048, 8192, 0), (8192, 2048, 1)),
    "inkling2": ((6144, 4608, 1), (3072, 4608, 1), (768, 4608, 1), (384, 4608, 1), (1024, 4608, 1), (512, 4608, 1),
                 (4608, 6144, 1), (4608, 3072, 1)),
}
NATIVE_CASES = [f"native-{family}-{n}-{k}-{'f32' if f32 else 'bf16'}"
                for family, shapes in NATIVE.items() for n, k, f32 in shapes]
QWEN4_CASES = ["router", "shared", "shared_tp2", "attn_in_w8", "attn_o_w8", "gdn_w8"]
CASES = QWEN4_CASES + NATIVE_CASES


def _gen(seed):
    return torch.Generator(device="cuda").manual_seed(seed)


def _randn(shape, seed, scale=1.0, dtype=torch.bfloat16):
    return (torch.randn(shape, generator=_gen(seed), device="cuda") * scale).to(dtype)


def _fp8(n, k, seed):
    values = _randn((n, k), seed, 0.6, torch.float8_e4m3fn)
    scales = (torch.rand((-(-n // 128), k // 128), generator=_gen(seed + 1), device="cuda") + 0.5) * 0.02
    return values, scales.contiguous()


def _native_program(n, k, f32):
    """``native_attention_n{n}_k{k}_m128``: the exporter's wrapper over the same ``Fp8Projection``."""
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Int64

    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
    from b12x.integration.cuteafd._fp8_weights import Fp8Projection

    class Launch:
        def __init__(self):
            self.projection = Fp8Projection(n, k, decode_rows=BUDGET,
                                            out_dtype=cutlass.Float32 if f32 else cutlass.BFloat16)

        @cute.jit
        def __call__(self, x, w, s, out, rows, stream):
            self.projection(x, w, s, out, rows, Int32(BUDGET), Int64(0), stream)

    launch = Launch()
    return compile_program(launch, name="native_decode_budget", scalars=(Scalar("rows"),), operands=(
        Operand("x", torch.bfloat16, f"[rows,{k}]"), Operand("w", torch.uint8, f"[{n},{k}]"),
        Operand("s", torch.float32, "[scale grid]"),
        Operand("out", torch.float32 if f32 else torch.bfloat16, f"[rows,{n}]", "out")),
        key=("decode_budget", n, k, f32, launch.projection.key()))


def _case(name):
    """``launch(first, rows, place=None) -> per-row outputs`` over one fixed set of 128 rows.

    ``place`` receives every input and returns the operand to launch with (the guard tests move them)."""
    from b12x.integration.cuteafd import QWEN38_FLASH_NEXT as g
    from b12x.integration.cuteafd import qwen4, qwen4_attention, qwen4_gdn

    keep = lambda tensor: tensor  # noqa: E731
    if name.startswith("native-"):
        _, _, n, k, dtype = name.split("-")
        n, k, dtype = int(n), int(k), torch.float32 if dtype == "f32" else torch.bfloat16
        program = _native_program(n, k, dtype == torch.float32)
        x, weight = _randn((BUDGET, k), 1), _fp8(n, k, 2)

        def launch(first, rows, place=keep):
            out = torch.full((rows, n), float("nan"), dtype=dtype, device="cuda")
            program.launch(place(x[first:first + rows].clone()), *map(place, weight), out, scalars=(rows,))
            return (out,)
        return launch
    if name in ("router", "shared", "shared_tp2"):
        x = _randn((BUDGET, g.hidden), 1)
        if name == "router":
            program = qwen4.compile_qwen4_router_scores_aot(g)
            weights = (_randn((g.routed_experts, g.hidden), 2, 0.02),)
            shape, dtype = g.routed_experts, torch.float32
        else:
            from b12x.integration.cuteafd._common import qwen4_tp2_half

            tp2 = name == "shared_tp2"  # one of two GPUs: half the inner width, an unrounded FP32 partial
            shared = qwen4_tp2_half(g) if tp2 else g
            program = qwen4.compile_qwen4_shared_aot(shared, output_dtype="float32" if tp2 else "bfloat16")
            gate_up = _randn((program.geometry["rows"], g.hidden), 2, 0.02)
            gate_up[2 * shared.shared_inter + 1:] = 0
            weights = (gate_up, _randn((g.hidden, shared.shared_inter), 3, 0.02))
            shape, dtype = g.hidden, torch.float32 if tp2 else torch.bfloat16

        def launch(first, rows, place=keep):
            out = torch.full((rows, shape), float("nan"), dtype=dtype, device="cuda")
            scratch = () if name == "router" else (_scratch(program, rows),)
            program.launch(place(x[first:first + rows].clone()), *map(place, weights), out, *scratch, scalars=(rows,))
            return (out,)
        return launch
    if name == "attn_in_w8":
        program = qwen4_attention.compile_qwen4_attn_projection_aot(g, max_rows=BUDGET, fp8_only="decode")
        x, weight, width = _randn((BUDGET, g.hidden), 1), _fp8(g.attn_in_width, g.hidden, 2), g.attn_in_width

        def launch(first, rows, place=keep):
            scratch = _scratch(program, rows)
            program.launch(place(x[first:first + rows].clone()), *map(place, weight), scratch, scalars=(rows,))
            return (scratch[:rows * width * 2].view(torch.bfloat16).view(rows, width),)
        return launch
    if name == "attn_o_w8":
        program = qwen4_attention.compile_qwen4_attn_o_aot(g, max_rows=BUDGET, fp8_only="decode")
        width = g.heads * g.head_dim
        attn, gate, weight = _randn((BUDGET, width), 1), _randn((BUDGET, width), 2), _fp8(g.hidden, width, 3)

        def launch(first, rows, place=keep):
            out = torch.full((rows, g.hidden), float("nan"), dtype=torch.bfloat16, device="cuda")
            program.launch(place(attn[first:first + rows].clone()), place(gate[first:first + rows].clone()),
                           *map(place, weight), out, _scratch(program, rows), scalars=(rows,))
            return (out,)
        return launch
    assert name == "gdn_w8", name
    # One sequence per row: a row's output and new state depend on that row only.
    program = qwen4_gdn.compile_qwen4_gdn_aot(g, max_rows=BUDGET, fp8_only="decode")
    x = _randn((BUDGET, g.hidden), 1)
    w_in, w_out = _fp8(g.gdn_in_width, g.hidden, 2), _fp8(g.hidden, g.gdn_value_width, 4)
    middle = (_randn((g.gdn_conv_width, 4), 6, 0.3, torch.float32), _randn((g.gdn_value_heads,), 7, 0.5, torch.float32),
              _randn((g.gdn_value_heads,), 8, 0.5, torch.float32), 1 + _randn((g.gdn_head_dim,), 9, 0.1))
    conv = _randn((BUDGET, 3, g.gdn_conv_width), 10, 0.3)
    state = _randn((BUDGET, g.gdn_value_heads, 128, 128), 11, 0.05, torch.float32)

    def launch(first, rows, place=keep):
        out = torch.full((rows, g.hidden), float("nan"), dtype=torch.bfloat16, device="cuda")
        new_conv, new_state = conv[first:first + rows].clone(), state[first:first + rows].clone()
        index = torch.arange(rows, dtype=torch.int32, device="cuda")
        replay = torch.zeros(program.geometry["replay_bytes"], dtype=torch.uint8, device="cuda")
        program.launch(place(x[first:first + rows].clone()), *map(place, w_in), *map(place, middle), *map(place, w_out),
                       new_conv, new_state, place(index), place(index.clone()), out, replay, _scratch(program, rows),
                       scalars=(rows, 0))
        return out, new_conv, new_state
    return launch


def _scratch(program, rows):
    return torch.zeros(program.scratch_bytes(rows)["scratch"], dtype=torch.uint8, device="cuda")


def _differing(got, want):
    """Rows with any differing bit, over all outputs."""
    bad = torch.zeros(len(got[0]), dtype=torch.bool, device="cuda")
    for a, b in zip(got, want):
        bad |= (a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8)).flatten(1).any(1)
    return bad.nonzero().flatten().tolist()


@pytest.fixture(scope="module")
def _sm12x():
    require_b12x()


@pytest.mark.usefixtures("_sm12x")
@pytest.mark.parametrize("name", CASES)
def test_a_row_has_the_same_bits_alone_and_in_every_batch(name):
    launch = _case(name)
    full = launch(0, BUDGET)
    assert all(torch.isfinite(o).all() and torch.count_nonzero(o) > 0 for o in full)
    bad = {}
    for rows in BATCHES:
        for first in (0, 37, BUDGET - rows) if rows < 65 else (0, BUDGET - rows):
            rows_off = _differing(launch(first, rows), [o[first:first + rows] for o in full])
            if rows_off:
                bad[rows, first] = len(rows_off)
    assert not bad, f"{name}: (batch rows, first row) -> rows that differ from the 128-row batch: {bad}"


def _guarded(tensor):
    """A copy of ``tensor`` whose last byte is followed by an unmapped page."""
    import cuda.bindings.driver as d

    def ok(result):
        assert result[0] == d.CUresult.CUDA_SUCCESS, result
        return result[1] if len(result) == 2 else None

    prop = d.CUmemAllocationProp()
    prop.type = d.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = d.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = torch.cuda.current_device()
    page = ok(d.cuMemGetAllocationGranularity(prop, d.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM))
    held = -(-tensor.nbytes // page) * page
    base = ok(d.cuMemAddressReserve(held + page, 0, 0, 0))
    ok(d.cuMemMap(base, held, 0, ok(d.cuMemCreate(held, prop, 0)), 0))
    access = d.CUmemAccessDesc()
    access.location = prop.location
    access.flags = d.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    ok(d.cuMemSetAccess(base, held, [access], 1))
    address = int(base) + held - tensor.nbytes
    ok(d.cuMemcpyDtoD(address, tensor.contiguous().data_ptr(), tensor.nbytes))
    return SimpleNamespace(data_ptr=lambda: address)


def _guarded_case(name, missing):
    """Every row count of one program with guarded inputs; ``missing`` leaves out that many rows of the first."""
    launch = _case(name)
    for rows in GUARD_ROWS if not missing else (17,):
        want, inputs = launch(0, rows), []

        def place(tensor):
            inputs.append(tensor)
            return _guarded(tensor[:-missing] if missing and len(inputs) == 1 else tensor)
        print("guarded launch", flush=True)
        got = launch(0, rows, place)
        torch.cuda.synchronize()
        assert not _differing(got, want), rows


def _run_guarded(name, missing=0):
    return subprocess.run([sys.executable, "-m", __name__, name, str(missing)], capture_output=True, text=True,
                          timeout=900, cwd=Path(__file__).resolve().parents[2])


GUARDED = QWEN4_CASES + ["native-kimi-7168-12288-bf16", "native-muse-8192-4096-f32", "native-inkling2-512-4608-f32"]


@pytest.mark.usefixtures("_sm12x")
@pytest.mark.parametrize("name", GUARDED)
def test_nothing_behind_the_inputs_is_read(name):
    done = _run_guarded(name)
    assert done.returncode == 0 and "guarded ok" in done.stdout, done.stdout[-500:] + done.stderr[-1500:]


@pytest.mark.usefixtures("_sm12x")
@pytest.mark.parametrize("name", ["router", "native-kimi-7168-12288-bf16"])
def test_the_guard_page_catches_one_missing_row(name):
    done = _run_guarded(name, missing=1)
    assert done.returncode != 0 and "guarded launch" in done.stdout and "guarded ok" not in done.stdout, done.stdout
    assert "CUDA" in done.stderr, done.stderr[-1500:]


if __name__ == "__main__":
    _guarded_case(sys.argv[1], int(sys.argv[2]))
    print("guarded ok", flush=True)
