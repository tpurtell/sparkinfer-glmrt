"""Qwen4 verify oracles, big page IDs and graph replay at every live width.

Run with python -m tests.integration.test_cuteafd_qwen4moe_verify {hc,fp8,bf16} --time.
The HC graph exercises 80 injected sites plus the final mixer with distinct
weights. The 10 attention calls use one hot pool at --context plus row offset.
Timings are separate site graphs and exclude all other model work.
"""
import argparse
import statistics
from unittest.mock import patch

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.integration.cuteafd import qwen4 as hc
from b12x.integration.cuteafd import qwen4_attention as qa
from b12x.integration.cuteafd._common import QWEN4_MOE as g
from tests.conftest import require_b12x
from tests.integration.test_cuteafd_qwen4_fp8_kv import _pack, _unpack

WIDTHS = (1, 4, 6, 8, 12, 16, 32, 64)


def rand(*shape, scale=1.):
    return (torch.randn(*shape, device="cuda") * scale).bfloat16()


def attention(fmt, context, *, shared=True):
    stride = g.kv_record_bytes(fmt)
    first = (1 << 31) // (64 * (stride if fmt == "fp8" else stride // 2)) + 1
    pages = (context + 63 + 63) // 64
    cache = torch.empty((first + pages) * 64, stride, device="cuda", dtype=torch.uint8)
    kv = rand(pages * 64, 2, 2, 256)
    if fmt == "fp8":
        packed = _pack(kv)[0]
        kv = _unpack(packed)
    else:
        packed = kv.view(torch.uint8).flatten(1)
    cache[first * 64:].copy_(packed)
    table = torch.arange(first, first + pages, device="cuda", dtype=torch.int32)
    if not shared:
        table = table.repeat(64, 1)
        table[1::2] = table[1::2].flip(1)
    pos = torch.arange(context - 1, context + 63, device="cuda")
    ids = torch.arange(g.sparse_topk, device="cuda", dtype=torch.int32).expand(64, -1).clone()
    ids[(ids > pos[:, None]) | (ids >= 2051)] = -1
    q = rand(64, 16, 256)
    v = kv.float().repeat_interleave(8, 2)
    scores = torch.einsum("rhd,thd->rht", q.float(), v[:, 0]) / 16
    t = torch.arange(len(v), device="cuda")
    scores.masked_fill_((t > pos[:, None, None]) | (t >= 2051), -torch.inf)
    ref = torch.einsum("rht,thd->rhd", scores.softmax(-1), v[:, 1]).flatten(1)
    if not shared:
        v = v.view(pages, 64, 2, 16, 256).flip(0).flatten(0, 1)
        scores = torch.einsum("rhd,thd->rht", q[1::2].float(), v[:, 0]) / 16
        scores.masked_fill_((t > pos[1::2, None, None]) | (t >= 2051), -torch.inf)
        ref[1::2] = torch.einsum("rht,thd->rhd", scores.softmax(-1), v[:, 1]).flatten(1)
    out = torch.empty_like(q.flatten(1))
    scratch = torch.empty(qa.sparse_gqa_scratch_bytes(g, 64, route="prefill"), device="cuda", dtype=torch.uint8)
    def compile_op(live):
        return qa.compile_qwen4_sparse_gqa_aot(g, max_rows=64, kv_format=fmt, live_rows=live)
    def run(op, rows, extra, i):
        op.launch(q, cache, pos, table, ids, out, scratch, *extra, scalars=(rows, pages, 0 if shared else pages, 64))
    return compile_op, run, [(out, ref)], 10


def hyper(count):
    x, residual, inj = rand(64, 2048), rand(64, 4, 2048), rand(64, 4)
    norm = rand(8192, scale=.1)
    down, up = rand(count, 260, 8192, scale=.02), rand(count, 8192, 256, scale=.05)
    post = residual + x[:, None] * inj[:, :, None]
    n = post.float() * (post.float().square().mean(-1, keepdim=True) + g.norm_eps).rsqrt()
    n = (n.flatten(1) * (1 + norm.float())).bfloat16()
    d = (n.float() @ down[0].float().T).bfloat16() / 4
    a = torch.nn.functional.silu(d[:, :256].float()).bfloat16()
    u = (a.float() @ up[0].float().T).bfloat16()
    y = (u.sigmoid() * n).view_as(post).float().mean(1)
    scratch = torch.empty(hc.hc_scratch_bytes(g, 64), device="cuda", dtype=torch.uint8)
    output, residual_out, inject = torch.empty_like(x), torch.empty_like(residual), inj.clone()
    def compile_op(live):
        return hc.compile_qwen4_hc_post_pre_aot(g, live_rows=live)
    def run(op, rows, extra, i):
        op.launch(x, residual, inject, norm, down[i], up[i], residual_out, output, scratch, *extra, scalars=(rows,))
    def compile_step():
        pre = hc.compile_qwen4_hc_pre_aot(g)
        finish = hc.compile_qwen4_hc_post_aot(g)
        head = hc.compile_qwen4_head_aot(g)

        def step(op, rows):
            # Two runs of 40 sites with a standalone post at each boundary.
            for start in (0, 40):
                pre.launch(residual, norm, down[start], up[start], output, inject, scratch, scalars=(rows,))
                for i in range(start + 1, start + 40):
                    run(op, rows, (), i)
                finish.launch(x, residual, inject, residual_out, scalars=(rows,))
            head.launch(residual_out, norm, down[80, :256], up[80], output, scratch, scalars=(rows,))
        return step

    def reset():
        inject.copy_(inj)
    run.reset = reset
    run.compile_step = compile_step
    return compile_op, run, [(output, y), (residual_out, post.float()), (inject, 2 * d[:, 256:].sigmoid().float())], count


def capture(fn):
    fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    return graph


def sanitize(case):
    """One full live-bucket launch with a partial last warp, for compute-sanitizer."""
    compile_op, run, outputs, count = case
    header = torch.tensor([19], device="cuda", dtype=torch.int32)
    run(compile_op(True), 64, (header,), 0)
    torch.cuda.synchronize()
    for out, ref in outputs:
        assert (out[:19].float() - ref[:19]).norm() < .01 * ref[:19].norm()


def check(case, timing=False, quick=False):
    compile_op, run, outputs, count = case
    with patch("b12x.integration.cuteafd._common.qwen4moe_sm120", return_value=False):
        baseline = compile_op(False)
        if timing and hasattr(run, "compile_step"):
            baseline_step = run.compile_step()
    if timing and hasattr(run, "compile_step"):
        candidate_step = run.compile_step()
    eager, live = compile_op(False), compile_op(True)
    header = torch.tensor([64], device="cuda", dtype=torch.int32)
    reset = getattr(run, "reset", lambda: None)
    with kernel_resolution_guard("verify"):
        reset()
        run(baseline, 64, (), 0)
        expected = [out.clone() for out, _ in outputs]
        for actual, (_, ref) in zip(expected, outputs):
            err = ((actual.float() - ref).norm() / ref.norm()).item()
            print("relative L2", err)
            assert err < .01 and actual.count_nonzero()
        graph = capture(lambda: run(live, 64, (header,), 0))
        for rows in ((1, 6, 64) if quick else range(1, 65)):
            for replay in (False, True):
                for out, _ in outputs:
                    out.fill_(float("nan"))
                reset()
                header.fill_(rows)
                before = torch.cuda.memory_allocated()
                if replay:
                    graph.replay()
                else:
                    run(eager, rows, (), 0)
                assert torch.cuda.memory_allocated() == before
                for (out, _), target in zip(outputs, expected):
                    assert torch.equal(out[:rows], target[:rows]), (rows, replay, out.shape)
                    if out is outputs[0][0]:
                        assert out[rows:].isnan().all()
        print("PASS", eager.name)
        if timing:
            for rows in WIDTHS:
                def step(op):
                    for i in range(count):
                        run(op, rows, (), i)
                if hasattr(run, "compile_step"):
                    graphs = [capture(lambda: baseline_step(baseline, rows)),
                              capture(lambda: candidate_step(eager, rows))]
                    graphs[0].replay()
                    ref = outputs[0][0][:rows].clone()
                    graphs[1].replay()
                    assert torch.equal(ref, outputs[0][0][:rows])
                else:
                    graphs = [capture(lambda: step(op)) for op in (baseline, eager)]
                samples = [[], []]
                for rep in range(12):
                    for arm in (rep % 2, 1 - rep % 2):
                        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        start.record()
                        for _ in range(12):
                            graphs[arm].replay()
                        end.record()
                        end.synchronize()
                        if rep:
                            samples[arm].append(start.elapsed_time(end) * 1000 / 12)
                a, b = map(statistics.median, samples)
                print(f"Q={rows} base={a:.2f} candidate={b:.2f} saved={a-b:.2f} us")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("op", ["hc", "bf16", "fp8"])
def test_verify(op):
    require_b12x()
    torch.manual_seed(717)
    check(hyper(1) if op == "hc" else attention(op, 256, shared=op == "fp8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("op", choices=("hc", "bf16", "fp8", "sanitize"))
    parser.add_argument("--time", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--context", type=int, default=256)
    args = parser.parse_args()
    torch.manual_seed(717)
    print(torch.cuda.get_device_name(), "context", args.context)
    if args.op == "sanitize":
        sanitize(hyper(1))
        for fmt in ("bf16", "fp8"):
            sanitize(attention(fmt, args.context))
    else:
        check(hyper(81 if args.time else 1) if args.op == "hc" else attention(args.op, args.context),
              args.time, args.quick)
