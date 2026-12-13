"""Qwen4 MoE verify oracles, large page IDs and live graph replay at every width."""
import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.integration.cuteafd import qwen4 as hc
from b12x.integration.cuteafd import qwen4_attention as qa
from b12x.integration.cuteafd._common import QWEN4_MOE as g
from tests.conftest import require_b12x
from tests.integration.test_cuteafd_qwen4_fp8_kv import _pack, _unpack

def test_independent_verify_target(monkeypatch):
    from b12x._lib import aot_target
    from b12x.integration.cuteafd._common import QWEN38_FLASH_NEXT, qwen4moe_sm120

    def no_device(*args, **kwargs):
        pytest.fail("queried a physical device while offline")

    monkeypatch.setattr(torch.cuda, "get_device_capability", no_device)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(aot_target, "active_target", lambda: None)
    assert not qwen4moe_sm120(g)
    for arch in ("sm120", "sm121"):
        monkeypatch.setattr(aot_target, "active_target", lambda: aot_target.TARGETS[arch])
        assert qwen4moe_sm120(g) == (arch == "sm120")
        assert not qwen4moe_sm120(QWEN38_FLASH_NEXT)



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
    return compile_op, run, [(out, ref)]


def hyper():
    x, residual, inj = rand(64, 2048), rand(64, 4, 2048), rand(64, 4)
    norm = rand(8192, scale=.1)
    down, up = rand(1, 260, 8192, scale=.02), rand(1, 8192, 256, scale=.05)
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
    def reset():
        inject.copy_(inj)
    run.reset = reset
    return compile_op, run, [(output, y), (residual_out, post.float()), (inject, 2 * d[:, 256:].sigmoid().float())]


def capture(fn):
    fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    return graph


def check(case):
    compile_op, run, outputs = case
    eager, live = compile_op(False), compile_op(True)
    header = torch.tensor([64], device="cuda", dtype=torch.int32)
    reset = getattr(run, "reset", lambda: None)
    with kernel_resolution_guard("verify"):
        reset()
        run(eager, 64, (), 0)
        expected = [out.clone() for out, _ in outputs]
        for actual, (_, ref) in zip(expected, outputs):
            err = ((actual.float() - ref).norm() / ref.norm()).item()
            print("relative L2", err)
            assert err < .01 and actual.count_nonzero()
        graph = capture(lambda: run(live, 64, (header,), 0))
        for rows in range(1, 65):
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("op", ["hc", "bf16", "fp8"])
def test_verify(op):
    require_b12x()
    torch.manual_seed(717)
    check(hyper() if op == "hc" else attention(op, 256, shared=op == "fp8"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_recurrent_stripes_against_fp64():
    """Recompute every recurrent update from the actual BF16 conv and gate inputs."""
    from tests.integration.test_cuteafd_qwen4moe_split import _GdnWeights, _gdn_fused, _programs

    require_b12x()
    gen = torch.Generator().manual_seed(71703)
    w = _GdnWeights(gen)
    (program,) = _programs("qwen4moe_gdn_m64")
    c, v, p = g.gdn_conv_width, g.gdn_value_width, g.gdn_in_width
    h, kh = g.gdn_value_heads, g.gdn_key_heads
    x = (torch.randn(64, g.hidden, generator=gen) * 0.4).bfloat16().cuda()
    conv = (torch.randn(1, 3, c, generator=gen) * 0.3).bfloat16().cuda()
    initial = (torch.randn(1, h, 128, 128, generator=gen) * 0.05).cuda()
    slots = torch.zeros(64, device="cuda", dtype=torch.int32)
    replay = torch.empty(program.geometry["replay_bytes"] // 4, device="cuda")

    def run(rows, spec):
        state = initial.clone()
        scratch = _gdn_fused(program, w, x[:rows], conv.clone(), state,
                             slots[:rows], slots[:rows], spec, replay)
        qkv_off = ((rows * p * 2 + 1023) // 1024) * 1024
        out_off = qkv_off + ((rows * c * 2 + 1023) // 1024) * 1024
        qkv = scratch[qkv_off:qkv_off + rows * c * 2].view(torch.bfloat16).view(rows, c)
        raw = scratch[:rows * p * 2].view(torch.bfloat16).view(rows, p)
        out = scratch[out_off:out_off + rows * v * 2].view(torch.bfloat16).view(rows, h, 128)
        return state, qkv, raw, out

    final, qkv, raw, out = run(64, 0)
    q, k, value = qkv.double().view(64, -1, 128).split([kh, kh, h], dim=1)
    b, a = raw[:, c + v:].double().chunk(2, dim=1)
    decay = (-w.a_log.double().exp() * torch.nn.functional.softplus(a + w.dt_bias.double())).exp()
    beta = b.sigmoid().bfloat16().double()

    def norm(t):
        t = t * (t.square().sum(-1, keepdim=True) + g.norm_eps).rsqrt()
        return t.repeat_interleave(h // kh, dim=1)

    query, key = norm(q) * (128 ** -0.5), norm(k)
    state = initial[0].double()
    expected = []
    for t in range(64):
        state *= decay[t, :, None, None]
        memory = (state @ key[t, :, :, None]).squeeze(-1)
        delta = (value[t] - memory) * beta[t, :, None]
        state += delta[:, :, None] * key[t, :, None, :]
        expected.append((state @ query[t, :, :, None]).squeeze(-1))
    ref = torch.stack(expected)
    assert (final[0].double() - state).norm() < 1e-4 * state.norm()
    assert (out.double() - ref).norm() < 0.004 * ref.norm()
    for rows in range(1, 65):
        unchanged, _, _, verified = run(rows, 1)
        assert torch.equal(unchanged.view(torch.int32), initial.view(torch.int32))
        assert torch.equal(verified.view(torch.int16), out[:rows].view(torch.int16))
