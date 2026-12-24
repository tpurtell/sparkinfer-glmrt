"""Every buffer of the GLM 5.4 loop programs ends at an unmapped page; live rows leave the padded tail unmapped."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from b12x.integration.cuteafd._common import GLM54, GLM54_LOOP

from ._lib import glm54_reference as ref

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
ROWS, CAPACITY = 3, 64
# How a counter-check's process ends: its launch or the synchronize after it faulted, or neither did.
FAULTED, NO_FAULT = 42, 43


def _launch(program, tensors, scalars, *, per_row=(), skew=None):
    """Launch with each buffer right-aligned; ``per_row`` buffers map ROWS of CAPACITY rows.

    With ``skew`` that buffer lies one alignment step too far, and the process ends here: with FAULTED for an illegal
    address from the launch or its synchronize, else with NO_FAULT. Nothing is read back, because reading the shifted
    buffer faults too."""
    from .test_fitq2_routed_a8_decode_guard_pages import _ILLEGAL_ADDRESS_RE, VmmGuardArena

    names = {operand.name for operand in program.operands}
    assert {*per_row, *([skew] if skew else [])} <= names, f"{per_row} and {skew} are not all operands: {names}"
    arena = VmmGuardArena()
    guarded = []
    for operand, tensor in zip(program.operands, tensors, strict=True):
        shape = (CAPACITY, *tensor.shape[1:]) if operand.name in per_row else None
        shift = operand.align if operand.name == skew else 0
        guarded.append(arena.wrap_tensor(tensor.cuda(), align=operand.align, logical_shape=shape,
                                         ptr_shift_bytes=shift)[0])
    torch.cuda.synchronize()
    if skew:
        print("guarded launch", flush=True)
    try:
        if not (skew and os.environ.get("GLM54_GUARD_NOOP")):
            program.launch(*guarded, scalars=scalars)
        torch.cuda.synchronize()
    except Exception as error:
        if skew and _ILLEGAL_ADDRESS_RE.search(str(error)):
            os._exit(FAULTED)
        raise
    if skew:
        os._exit(NO_FAULT)
    result = {o.name: t[:ROWS].cpu() if o.name in per_row else t.cpu() for o, t in zip(program.operands, guarded)}
    arena.close()
    return result


LIVE = torch.tensor([ROWS], dtype=torch.int32)


def run_mrope(skew=None):
    from b12x.integration.cuteafd.glm54 import compile_glm54_mrope_rows_aot

    table, axes = ref.cos_sin_table(128), ref.mrope_axes()
    at = torch.tensor([[127, 127, 127], [0, 127, 5], [9, 8, 127]], dtype=torch.int32)
    got = _launch(compile_glm54_mrope_rows_aot(live_rows=True), (at, axes, table, torch.zeros(ROWS, 64), LIVE),
                  (CAPACITY,), per_row=("rope_positions", "cos_sin_rows"), skew=skew)
    assert torch.equal(got["cos_sin_rows"], ref.mrope_rows(at, axes, table))


def run_boundary(skew=None):
    from b12x.integration.cuteafd.glm54 import compile_glm54_loop_boundary_aot

    h, gen = GLM54.hidden, torch.Generator().manual_seed(1)
    rand = lambda *shape: torch.randn(shape, generator=gen).bfloat16()
    x, d0, d1, start, w = rand(ROWS, h), rand(ROWS, h), rand(ROWS, h), rand(ROWS, h), rand(h)
    beta = torch.rand(ROWS, generator=gen).bfloat16()
    got = _launch(compile_glm54_loop_boundary_aot(live_rows=True),
                  (x, d0, d1, start, beta, w, torch.tensor([0.1], dtype=torch.bfloat16), LIVE), (CAPACITY, 2, 1),
                  per_row=("residual", "delta0", "delta1", "cycle_input", "beta"), skew=skew)
    want = ref.blend(ref.merge_residual(x, d0, d1, 2), start, beta)
    assert torch.equal(got["residual"].float(), want) and torch.equal(got["cycle_input"].float(), want)


def run_indices(skew=None, shared=False):
    from b12x.integration.cuteafd.glm54 import compile_glm54_loop_indices_aot

    topk = torch.arange(ROWS * 2048, dtype=torch.int32).reshape(ROWS, 2048)
    lengths, positions = torch.tensor([1, 77, 2048], dtype=torch.int32), torch.tensor([0, 76, 9999])
    # Position 9999 reads the last of the 5 columns. A shared table is those 5 entries and nothing behind them.
    tables = torch.randint(0, 1 << 20, (5,) if shared else (ROWS, 5), dtype=torch.int32)
    got = _launch(compile_glm54_loop_indices_aot(live_rows=True),
                  (topk, lengths, positions, tables, torch.zeros(ROWS, 2176, dtype=torch.int32),
                   torch.zeros(ROWS, dtype=torch.int32), LIVE), (CAPACITY, 5, 0 if shared else 5),
                  per_row=("topk", "topk_lengths", "positions", *(() if shared else ("window_pages",)), "indices", "lengths"),
                  skew=skew)
    want, total = ref.loop_indices(topk, lengths, positions, tables[None] if shared else tables)
    assert torch.equal(got["indices"], want) and torch.equal(got["lengths"], total)


def run_index_post(skew=None):
    from b12x.integration.cuteafd.glm_attention import compile_glm_attention_stage_aot

    gen, heads = torch.Generator().manual_seed(2), GLM54.index_heads
    rand = lambda *shape: torch.randn(shape, generator=gen).bfloat16()
    iq, kw, rope = rand(ROWS, heads, 128), rand(ROWS, 128 + heads), ref.cos_sin_table(ROWS)
    got = _launch(compile_glm_attention_stage_aot(GLM54, stage="index_post", max_rows=CAPACITY, live_rows=True),
                  (iq, kw, torch.arange(ROWS), torch.tensor([61, 62, 63]), rope, rand(128), rand(128),
                   torch.zeros(ROWS, heads, 128, dtype=torch.uint8), torch.zeros(ROWS, heads),
                   torch.zeros(1, 64 * 132, dtype=torch.uint8), LIVE), (CAPACITY,),
                  per_row=("iq", "kw", "positions", "slots", "q_fp8", "head_weights"), skew=skew)
    want, _ = ref.e4m3(ref.hadamard128(ref.index_rotate(iq, rope)))
    assert torch.equal(got["q_fp8"], want.view(torch.uint8))


def run_attention(kv, skew=None):
    from b12x.integration.cuteafd.glm_sparse_mla import compile_glm_sparse_mla_aot

    gen = torch.Generator().manual_seed(4)
    x = (torch.randn(2304, 576, generator=gen) * 0.5).bfloat16()
    pool, _ = ref.pack_pages(x[:, :512].contiguous(), x[:, 512:].contiguous(), kv)
    q = (torch.randn(ROWS, 64, 576, generator=gen) * 0.3).bfloat16()
    # Every row reads the pool's last records.
    indices = torch.stack([torch.arange(2304 - 2176, 2304)] * ROWS).int()
    lengths = torch.tensor([2176, 2176, 2176], dtype=torch.int32)
    program = compile_glm_sparse_mla_aot(GLM54_LOOP, route="decode", max_rows=CAPACITY, kv_cache=kv, live_rows=True)
    scratch = torch.zeros(program.scratch_bytes(CAPACITY)["scratch"], dtype=torch.uint8)
    got = _launch(program, (q, pool, indices, lengths, torch.zeros(ROWS, 64, 512, dtype=torch.bfloat16), scratch, LIVE),
                  (CAPACITY, CAPACITY), per_row=("q", "indices", "lengths", "out"), skew=skew)["out"]
    plain = compile_glm_sparse_mla_aot(GLM54_LOOP, route="decode", max_rows=CAPACITY, kv_cache=kv)
    out = torch.empty((ROWS, 64, 512), dtype=torch.bfloat16, device="cuda")
    plain.launch(q.cuda(), pool.cuda(), indices.cuda(), lengths.cuda(), out, scratch.cuda(), scalars=(ROWS, CAPACITY))
    torch.cuda.synchronize()
    assert torch.equal(got, out.cpu())


CASES = {"mrope": run_mrope, "boundary": run_boundary, "indices": run_indices,
         "indices_shared": lambda skew=None: run_indices(skew, shared=True), "index_post": run_index_post,
         **{f"attention_{kv}": (lambda skew=None, kv=kv: run_attention(kv, skew))
            for kv in ("fp8", "bf16", "i8:i8", "i4:i8", "i4m:i8")}}


@pytest.mark.parametrize("case", CASES)
def test_buffers_end_at_unmapped_memory(case):
    CASES[case]()


@pytest.mark.parametrize("case,operand", [
    ("mrope", "cos_sin"), ("boundary", "gate_w"), ("indices", "window_pages"), ("indices_shared", "window_pages"), ("index_post", "cos_sin"),
    ("attention_fp8", "kv_cache")])
def test_one_step_past_the_end_faults(case, operand):
    """The guard works: the same launch with one buffer shifted by its alignment must fault, and only the launch."""
    root = Path(__file__).resolve().parents[1]
    code = f"from tests.test_glm54_loop_guard_pages import CASES; CASES[{case!r}](skew={operand!r})"
    for noop, end in (("", FAULTED), ("1", NO_FAULT)):
        done = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=900,
                              env={**os.environ, "PYTHONPATH": str(root), "GLM54_GUARD_NOOP": noop})
        assert done.returncode == end and "guarded launch" in done.stdout, (noop, done.returncode, done.stderr[-2000:])
