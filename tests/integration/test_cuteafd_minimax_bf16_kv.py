"""MiniMax MSA BF16 target KV writer/reader qualification through native pointer ABIs."""
from __future__ import annotations

import pytest
import torch

from ..conftest import require_b12x


def test_minimax_bf16_compile_contracts(monkeypatch):
    from b12x.integration.cuteafd import minimax, minimax_attention

    work_d, _, size_d = minimax_attention._layout(64, 64, "decode", 64, 4)
    assert work_d == 64 and size_d > 0
    work_e, _, size_e = minimax_attention._layout(4096, 64, "extend", 32, 2)
    assert work_e == 576 and size_e > 0

    for name, fn in (
        ("minimax_kv_pack", lambda fmt: minimax.compile_minimax_kv_pack_aot(heads=4, kv_format=fmt)),
        ("minimax_attention", lambda fmt: minimax_attention.compile_minimax_attention_aot(
            max_rows=16, max_batch=4, mode="decode", query_heads=64, kv_heads=4, kv_format=fmt)),
    ):
        with pytest.raises(ValueError, match="unsupported MiniMax KV format"):
            fn("fp4")

    monkeypatch.setattr(minimax, "compile_program", lambda launch, **contract: contract)
    monkeypatch.setattr(minimax_attention, "compile_program", lambda launch, **contract: contract)

    for heads in (2, 4):
        fp8_pack = minimax.compile_minimax_kv_pack_aot(heads=heads, kv_format="fp8")
        bf16_pack = minimax.compile_minimax_kv_pack_aot(heads=heads, kv_format="bf16")
        i8_pack = minimax.compile_minimax_kv_pack_aot(heads=heads, kv_format="i8")
        assert fp8_pack["key"] != bf16_pack["key"] != i8_pack["key"]
        assert "kv_format" not in fp8_pack["geometry"] and "scale_offset" in fp8_pack["geometry"]
        assert bf16_pack["geometry"] == {
            "heads": heads, "head_dim": 128, "page_rows": 64,
            "record_bytes": heads * 256, "kv_format": "bf16", "value_record_bytes": heads * 256,
        }
        assert [op.dtype for op in bf16_pack["operands"][3:]] == [torch.bfloat16, torch.bfloat16]
        assert bf16_pack["operands"][3].shape == f"[pages,64,{heads},128]"

        for mode in ("decode", "extend"):
            fp8_attn = minimax_attention.compile_minimax_attention_aot(
                max_rows=16, max_batch=4, mode=mode, query_heads=heads * 16, kv_heads=heads, kv_format="fp8")
            bf16_attn = minimax_attention.compile_minimax_attention_aot(
                max_rows=16, max_batch=4, mode=mode, query_heads=heads * 16, kv_heads=heads, kv_format="bf16")
            i8_attn = minimax_attention.compile_minimax_attention_aot(
                max_rows=16, max_batch=4, mode=mode, query_heads=heads * 16, kv_heads=heads, kv_format="i8")
            assert len({fp8_attn["key"], bf16_attn["key"], i8_attn["key"]}) == 3
            assert "kv_format" not in fp8_attn["geometry"] and "scale_offset" in fp8_attn["geometry"]
            assert bf16_attn["geometry"]["kv_format"] == "bf16"
            assert bf16_attn["geometry"]["record_bytes"] == heads * 256
            assert bf16_attn["geometry"]["value_record_bytes"] == heads * 256
            assert [op.dtype for op in bf16_attn["operands"][1:3]] == [torch.bfloat16, torch.bfloat16]
            assert bf16_attn["operands"][1].shape == f"[pool_pages,64,{heads},128]"
            assert bf16_attn["operands"][2].shape == f"[pool_pages,64,{heads},128]"


@pytest.mark.parametrize("heads", (2, 4))
def test_minimax_bf16_pack_bytes_and_big_slot(heads):
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.minimax import compile_minimax_kv_pack_aot

    torch.manual_seed(20261130 + heads)
    rows = 9
    record_bytes = heads * 256
    k = (torch.randn(rows, heads, 128, device="cuda") * 2.0).bfloat16()
    v = (torch.randn(rows, heads, 128, device="cuda") * 2.0).bfloat16()
    # Preserve exact bit patterns including -0.0 and extreme magnitudes.
    k.view(torch.uint16)[0, 0, 0] = 0x8000
    v.view(torch.uint16)[1, heads - 1, 127] = 0x7F7F

    high = ((1 << 31) // (64 * record_bytes) + 2) * 64
    slots = torch.tensor(
        [high, high + 63, high + 64, -1, high + 129, high + 11, high + 130, high + 131, high + 31],
        dtype=torch.int64,
        device="cuda",
    )
    pools = [torch.empty(high + 192, heads, 128, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    targets = [torch.full((192, heads, 128), -7.0, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    for pool, target, src in zip(pools, targets, (k, v)):
        pool[0].view(torch.uint16).fill_(0x5A5A)
        target[slots[slots >= 0] - high] = src[slots >= 0]

    pack = compile_minimax_kv_pack_aot(heads=heads, kv_format="bf16")
    assert pack.geometry["kv_format"] == "bf16"
    assert pack.geometry["record_bytes"] == record_bytes
    assert pack.geometry["value_record_bytes"] == record_bytes
    assert pack.operands[3].dtype is torch.bfloat16 and pack.operands[4].dtype is torch.bfloat16

    slot_args = {
        (start, min(rows, start + n)): slots[start : min(rows, start + n)].clone()
        for n in (1, 3, rows)
        for start in range(0, rows, n)
    }

    def run(start=0, end=rows):
        pack.launch(k[start:end], v[start:end], slot_args[start, end], *pools, scalars=[end - start])

    def check():
        torch.cuda.synchronize()
        for pool, target in zip(pools, targets):
            assert torch.equal(pool[high:].view(torch.uint16), target.view(torch.uint16))
            assert (pool[0].view(torch.uint16) == 0x5A5A).all()

    with kernel_resolution_guard("MiniMax BF16 KV writer"):
        for n in (1, 3, rows):
            for pool in pools:
                pool[high:] = -7.0
            for start in range(0, rows, n):
                run(start, min(rows, start + n))
            check()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        for pool in pools:
            pool[high:] = -7.0
        allocated = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == allocated
        check()


def test_minimax_bf16_half_head_pack_and_attention_slice():
    require_b12x()
    from b12x.integration.cuteafd.minimax import compile_minimax_kv_pack_aot
    from b12x.integration.cuteafd.minimax_attention import compile_minimax_attention_aot

    torch.manual_seed(20261131)
    pages, rows, batch, cap = 5, 9, 2, 16
    k = torch.randn(pages * 64, 4, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    slots = torch.arange(pages * 64, device="cuda", dtype=torch.int64)
    pack4 = compile_minimax_kv_pack_aot(heads=4, kv_format="bf16")
    pack2 = compile_minimax_kv_pack_aot(heads=2, kv_format="bf16")

    whole_kv = [torch.empty(pages, 64, 4, 128, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    pack4.launch(k, v, slots, *whole_kv, scalars=[pages * 64])
    q = (torch.randn(rows, 64, 128, device="cuda") * 0.5).bfloat16()
    table = torch.arange(pages, device="cuda", dtype=torch.int32).repeat(batch, 1)
    lengths = torch.tensor([257, 132], device="cuda", dtype=torch.int32)
    cu = torch.tensor([0, 5, 9], device="cuda", dtype=torch.int32)
    selected = torch.full((4, cap, 16), -1, device="cuda", dtype=torch.int32)
    for h in range(4):
        for r in range(rows):
            selected[h, r, : (2 if h % 2 == 0 else 3)] = torch.arange(2 if h % 2 == 0 else 3, device="cuda", dtype=torch.int32)

    attn4 = compile_minimax_attention_aot(max_rows=cap, max_batch=batch, mode="extend", query_heads=64, kv_heads=4, kv_format="bf16")
    attn2 = compile_minimax_attention_aot(max_rows=cap, max_batch=batch, mode="extend", query_heads=32, kv_heads=2, kv_format="bf16")
    out4 = torch.empty(rows, 64, 128, device="cuda", dtype=torch.bfloat16)
    lse4 = torch.empty(rows, 64, device="cuda", dtype=torch.float32)
    scratch4 = torch.empty(attn4.scratch_bytes(cap)["scratch"], device="cuda", dtype=torch.uint8)
    attn4.launch(q, *whole_kv, table, lengths, cu, selected, out4, lse4, scratch4, scalars=[rows, batch, pages, pages])
    torch.cuda.synchronize()

    for first in (0, 2):
        half_kv = [torch.empty(pages, 64, 2, 128, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
        pack2.launch(k[:, first : first + 2].contiguous(), v[:, first : first + 2].contiguous(), slots, *half_kv, scalars=[pages * 64])
        for h_t, w_t in zip(half_kv, whole_kv):
            assert torch.equal(h_t.view(torch.uint16), w_t[:, :, first : first + 2].contiguous().view(torch.uint16))
        out2 = torch.empty(rows, 32, 128, device="cuda", dtype=torch.bfloat16)
        lse2 = torch.empty(rows, 32, device="cuda", dtype=torch.float32)
        scratch2 = torch.empty(attn2.scratch_bytes(cap)["scratch"], device="cuda", dtype=torch.uint8)
        attn2.launch(
            q[:, first * 16 : (first + 2) * 16].contiguous(),
            *half_kv,
            table,
            lengths,
            cu,
            selected[first : first + 2].contiguous(),
            out2,
            lse2,
            scratch2,
            scalars=[rows, batch, pages, pages],
        )
        torch.cuda.synchronize()
        assert torch.equal(out2.view(torch.uint16), out4[:, first * 16 : (first + 2) * 16].contiguous().view(torch.uint16))
        assert torch.equal(lse2, lse4[:, first * 16 : (first + 2) * 16].contiguous())


@pytest.mark.parametrize("heads", (2, 4))
@pytest.mark.parametrize("mode", ("decode", "extend"))
def test_minimax_bf16_msa_attention_oracle_invariance_and_big_pid(heads, mode):
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.minimax import compile_minimax_kv_pack_aot
    from b12x.integration.cuteafd.minimax_attention import compile_minimax_attention_aot

    torch.manual_seed(424 + heads + (0 if mode == "decode" else 100))
    record_bytes = heads * 256
    high = (1 << 31) // (64 * record_bytes) + 2
    pages = high + 37
    pools = [torch.empty(pages, 64, heads, 128, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    k = torch.randn(37 * 64, heads, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    k[::17] *= 8
    v[::13] *= 0.01
    slots = torch.arange(high * 64, pages * 64, device="cuda", dtype=torch.int64)
    pack = compile_minimax_kv_pack_aot(heads=heads, kv_format="bf16")
    for pool in pools:
        pool[0].view(torch.uint16).fill_(0x5A5A)
    pack.launch(k, v, slots, *pools, scalars=[len(k)])
    for pool, src in zip(pools, (k, v)):
        assert torch.equal(pool[high:].reshape(-1, heads, 128).view(torch.uint16), src.view(torch.uint16))

    cap, rows = 16, 9
    q = (torch.randn(cap, heads * 16, 128, device="cuda") * 0.5).bfloat16()
    table = (torch.arange(37, device="cuda", dtype=torch.int32).flip(0) + high).repeat(cap, 1)
    table[1::2] = table[1::2].flip(1)
    if mode == "extend":
        lengths = [2305, 132]
        cu = [0, 5, 9]
        req = [0] * 5 + [1] * 4
        visible = list(range(2301, 2306)) + list(range(129, 133))
    else:
        lengths = [1, 17, 63, 65, 128, 129, 190, 2194, 2305]
        cu = list(range(rows + 1))
        req = list(range(rows))
        visible = lengths
    lengths_t = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    cu_t = torch.tensor(cu, device="cuda", dtype=torch.int32)
    selected = torch.full((heads, cap, 16), -1, device="cuda", dtype=torch.int32)
    for h in range(heads):
        for r in range(rows):
            blocks = (visible[r] + 127) // 128
            hits = list(range(blocks))
            if blocks > 16:
                hits = sorted([b for b in hits if b not in {(r + h + i) % blocks for i in range(blocks - 16)}])
            selected[h, r, : len(hits)] = torch.tensor(hits, device="cuda", dtype=torch.int32)
    out = torch.empty_like(q)
    lse = torch.empty(cap, heads * 16, device="cuda", dtype=torch.float32)
    program = compile_minimax_attention_aot(
        max_rows=cap, max_batch=cap, mode=mode, query_heads=heads * 16, kv_heads=heads, kv_format="bf16"
    )
    assert program.geometry["kv_format"] == "bf16"
    assert program.geometry["record_bytes"] == record_bytes
    assert program.geometry["value_record_bytes"] == record_bytes
    assert program.operands[1].dtype is torch.bfloat16 and program.operands[2].dtype is torch.bfloat16
    nbytes = program.scratch_bytes(cap)["scratch"]
    storage = torch.full((nbytes + 1024,), 0xA5, device="cuda", dtype=torch.uint8)
    scratch = storage[:nbytes]

    def run():
        program.launch(q, *pools, table, lengths_t, cu_t, selected, out, lse, scratch, scalars=[rows, len(lengths), 37, pages])

    kd, vd = k, v
    with kernel_resolution_guard("MiniMax BF16 MSA"):
        run()
        torch.cuda.synchronize()
        got = out[:rows].clone()
        got_lse = lse[:rows].clone()
        for r in range(rows):
            for h in range(heads):
                hits = selected[h, r][selected[h, r] >= 0].tolist()
                pos = [p for b in hits for p in range(b * 128, min((b + 1) * 128, visible[r]))]
                if not pos:
                    assert torch.count_nonzero(got[r, h * 16 : (h + 1) * 16]) == 0
                    continue
                pos_t = torch.tensor(pos, device="cuda", dtype=torch.int64)
                physical = (table[req[r], pos_t // 64].long() - high) * 64 + pos_t % 64
                scores = q[r, h * 16 : (h + 1) * 16].double() @ kd[physical, h].double().T / 128**0.5
                expected = scores.softmax(-1) @ vd[physical, h].double()
                actual = got[r, h * 16 : (h + 1) * 16]
                relative = (actual.double() - expected).norm() / expected.norm().clamp_min(1e-8)
                assert relative < 0.005, (heads, mode, r, h, relative.item())
                assert torch.isfinite(actual).all() and torch.count_nonzero(actual) > 0
                torch.testing.assert_close(
                    got_lse[r, h * 16 : (h + 1) * 16].double(),
                    torch.logsumexp(scores, -1) / torch.log(torch.tensor(2.0)),
                    rtol=0.002,
                    atol=0.02,
                )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        allocated = torch.cuda.memory_allocated()
        out.fill_(float("nan"))
        lse.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == allocated
        assert torch.equal(got, out[:rows]) and torch.equal(got_lse, lse[:rows])

        for r in range(rows):
            single_sel = torch.full_like(selected, -1)
            single_sel[:, 0:1] = selected[:, r : r + 1]
            one_len = torch.tensor([visible[r]], device="cuda", dtype=torch.int32)
            one_cu = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
            one_out, one_lse = torch.empty_like(q[:1]), torch.empty_like(lse[:1])
            program.launch(
                q[r : r + 1], *pools, table[req[r] : req[r] + 1], one_len, one_cu, single_sel,
                one_out, one_lse, scratch, scalars=[1, 1, 37, pages]
            )
            torch.cuda.synchronize()
            assert torch.equal(got[r : r + 1], one_out), (heads, mode, r)
            assert torch.equal(got_lse[r : r + 1], one_lse)

        # Empty selection produces zero output and -inf LSE without reading KV pages, even with stale scratch.
        single_sel = torch.full_like(selected, -1)
        empty_tbl = torch.full_like(table[:1], -1)
        one_out, one_lse = torch.empty_like(q[:1]), torch.empty_like(lse[:1])
        program.launch(
            q[:1], *pools, empty_tbl, torch.tensor([129], device="cuda", dtype=torch.int32),
            torch.tensor([0, 1], device="cuda", dtype=torch.int32), single_sel,
            one_out, one_lse, scratch, scalars=[1, 1, 37, pages]
        )
        torch.cuda.synchronize()
        assert torch.count_nonzero(one_out) == 0
        assert (one_lse == -float("inf")).all()

        assert (storage[nbytes:] == 0xA5).all()
        assert (pools[0][0].view(torch.uint16) == 0x5A5A).all()
        assert (pools[1][0].view(torch.uint16) == 0x5A5A).all()
