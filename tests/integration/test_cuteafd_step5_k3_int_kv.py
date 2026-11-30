"""Step-5 CSA/SWA compact writer and native D192 selected-position attention."""
import pytest
import torch

from ..conftest import require_b12x
from ..attention.test_kv_int_quant import _make_adversarial_groups


@pytest.mark.parametrize("heads", [2, 4])
@pytest.mark.parametrize("fmt", ["i8", "i4"])
def test_compact_integer_plane_bytes(heads, fmt):
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention._shared.kv_int_quant import gqa_record_layout, pack_gqa_record_torch
    from b12x.integration.cuteafd.pointwise import compile_pack_int_kv_plane_aot

    rows = 9
    layout = gqa_record_layout(heads, 192, 0, fmt)
    source = _make_adversarial_groups("cuda", rows * heads * 3).reshape(rows, heads, 192).bfloat16()
    expected = pack_gqa_record_torch(source, None, layout)
    out = torch.full_like(expected, 0xA5)
    program = compile_pack_int_kv_plane_aot(kv_heads=heads, kv_format=fmt)
    assert program.geometry["record_bytes"] == layout.record_bytes
    with kernel_resolution_guard("Step-5 compact writer"):
        for count in (1, 3, rows):
            out.fill_(0xA5)
            # Verify only live rows are written, including record padding.
            program.launch(source, out, scalars=[count])
            assert torch.equal(out[:count], expected[:count])
            assert (out[count:] == 0xA5).all()
            for start in range(count, rows, count):
                end = min(start + count, rows)
                program.launch(source[start:end], out[start:end], scalars=[end-start])
            assert torch.equal(out, expected)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            program.launch(source, out, scalars=[rows])
        out.fill_(0xA5)
        allocated = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == allocated
        assert torch.equal(out, expected)


@pytest.mark.parametrize("heads", [2, 4])
@pytest.mark.parametrize("kind,fmt", [("swa", "i8"), ("csa", "i8"), ("csa", "i8:i4"), ("csa", "i4")])
def test_integer_selected_planes(heads, kind, fmt):
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention._shared.kv_int_quant import gqa_record_layout, pack_gqa_record_torch, unpack_gqa_record_torch
    from b12x.integration.cuteafd.pointwise import compile_pack_int_kv_plane_aot
    from b12x.integration.cuteafd.region_attention import compile_selected_gqa_aot

    torch.manual_seed(276)
    d, rows, qh = 192, 5, heads*16
    groups, width = (1, 512) if kind == "swa" else (heads, 4104)
    kfmt, _, vfmt = fmt.partition(":")
    vfmt = vfmt or kfmt
    kl, vl = (gqa_record_layout(heads, d, 0, f) for f in (kfmt, vfmt))
    # Both planes exceed the 2 GiB boundary, independently of their strides.
    high = (1 << 31) // (64 * min(kl.record_bytes, vl.record_bytes)) + 2
    pages = high + 9
    kp = torch.empty(pages*64, kl.record_bytes, device="cuda", dtype=torch.uint8)
    vp = torch.empty(pages*64, vl.record_bytes, device="cuda", dtype=torch.uint8)
    k = torch.randn(9*64, heads, d, device="cuda").bfloat16()
    v = torch.randn_like(k)
    refs = [pack_gqa_record_torch(x, None, layout) for x, layout in ((k, kl), (v, vl))]
    for x, pool, layout, mode, want in zip((k,v), (kp,vp), (kl,vl), (kfmt,vfmt), refs):
        pack = compile_pack_int_kv_plane_aot(kv_heads=heads, head_dim=d, kv_format=mode)
        pool[0].fill_(0x5A)
        # Staging records publish bytewise into the owner's retained planes.
        stage = torch.empty_like(want)
        pack.launch(x, stage, scalars=[len(x)])
        assert torch.equal(stage, want)
        pool[high*64:].copy_(stage)
    kd, vd = [unpack_gqa_record_torch(p, layout)[0] for p, layout in zip(refs, (kl,vl))]
    table = (torch.arange(9, device="cuda", dtype=torch.int32).flip(0) + high).repeat(2,1)
    table[1] = table[1].flip(0)
    requests = torch.tensor([0,1,0,1,0], device="cuda", dtype=torch.int32)
    positions = torch.tensor([0,575,511,512,575], device="cuda", dtype=torch.int64)
    q = torch.randn(rows, qh, d, device="cuda").bfloat16()
    selected = torch.full((rows, groups, width), -1, device="cuda", dtype=torch.int32)
    selected[0, :, -2:] = torch.tensor([0,1], device="cuda", dtype=torch.int32)
    # Select a full 512-token sliding window crossing the page/ring boundary.
    if kind == "swa":
        selected[1,0] = torch.arange(64,576,device="cuda",dtype=torch.int32)
        selected[2,0] = torch.arange(512,device="cuda",dtype=torch.int32)
        selected[3,0] = torch.arange(1,513,device="cuda",dtype=torch.int32)
    else:
        for g in range(groups):
            selected[1,g,:256] = torch.arange(g*8,g*8+256,device="cuda",dtype=torch.int32)
            selected[1,g,-8:] = torch.arange(568,576,device="cuda",dtype=torch.int32)
            selected[2,g,:64] = torch.arange(g*64,(g+1)*64,device="cuda",dtype=torch.int32)
            selected[3,g,-1] = 512
    out = torch.empty_like(q)
    program = compile_selected_gqa_aot(query_heads=qh, kv_heads=heads, head_dim=d,
        selection_width=width, selection_groups=groups, kv_format=fmt)
    assert program.geometry["record_bytes"] == kl.record_bytes
    assert program.geometry["value_record_bytes"] == vl.record_bytes

    def run(start=0,end=rows):
        program.launch(q[start:end],kp,vp,None,None,table,requests[start:end],selected[start:end],
            positions[start:end],None,None,out[start:end],scalars=[pages,2,9,d**-0.5,end-start,1])

    with kernel_resolution_guard("Step-5 integer selected reader"):
        run()
        torch.cuda.synchronize()
        actual = out.clone()
        for row in range(rows):
            for h in range(heads):
                pos = selected[row,h if groups > 1 else 0]
                pos = pos[(pos>=0)&(pos<=positions[row])].long()
                got = actual[row,h*16:(h+1)*16]
                if not pos.numel():
                    assert torch.count_nonzero(got) == 0
                    continue
                phys = (table[requests[row],pos//64].long()-high)*64 + pos%64
                keys, values = kd[phys,h].double(), vd[phys,h].double()
                scores = q[row,h*16:(h+1)*16].double() @ keys.T / d**.5
                expected = scores.softmax(-1) @ values
                relative = (got.double()-expected).norm()/expected.norm()
                assert relative < .01, (heads,kind,fmt,row,h,relative.item())
                assert torch.isfinite(got).all() and torch.count_nonzero(got) > 0
        for row in range(rows):
            run(row,row+1)
        torch.cuda.synchronize()
        assert torch.equal(actual,out)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        allocated = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == allocated
        assert torch.equal(actual,out)
        selected.fill_(-1)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.count_nonzero(out) == 0
        assert (kp[0] == 0x5A).all() and (vp[0] == 0x5A).all()
        assert torch.equal(kp[high*64:],refs[0]) and torch.equal(vp[high*64:],refs[1])
