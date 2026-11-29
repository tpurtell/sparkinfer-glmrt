"""MiniMax MSA K1 integer writer/reader qualification through native pointer ABIs."""
import pytest
import torch

from ..conftest import require_b12x
from ..attention.test_kv_int_quant import _make_adversarial_groups

FORMATS = ("i8", "i8:i4", "i4")


@pytest.mark.parametrize("heads", (2, 4))
@pytest.mark.parametrize("fmt", FORMATS)
def test_integer_pack_bytes(heads, fmt):
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention._shared.kv_int_quant import gqa_record_layout, pack_gqa_record_torch
    from b12x.integration.cuteafd.minimax import compile_minimax_kv_pack_aot

    rows = 9
    kfmt, _, vfmt = fmt.partition(":")
    layouts = tuple(gqa_record_layout(heads,128,0,f) for f in (kfmt,vfmt or kfmt))
    k = _make_adversarial_groups("cuda", rows*heads*2).reshape(rows,heads,128).bfloat16()
    v = k.flip(0).contiguous()
    expected = [pack_gqa_record_torch(x,None,l) for x,l in zip((k,v),layouts)]
    high = ((1<<31)//(min(l.record_bytes for l in layouts)*64)+2)*64
    slots = torch.tensor([high,high+63,high+64,-1,high+129,high+11,high+130,high+131,high+31],
                         dtype=torch.int64,device="cuda")
    pools = [torch.empty(high+192,l.record_bytes,device="cuda",dtype=torch.uint8) for l in layouts]
    targets = [torch.full((192,l.record_bytes),0xA5,device="cuda",dtype=torch.uint8) for l in layouts]
    for pool,target,want in zip(pools,targets,expected):
        pool[0].fill_(0x5A)
        target[slots[slots>=0]-high] = want[slots>=0]
    pack = compile_minimax_kv_pack_aot(heads=heads,kv_format=fmt)
    assert pack.geometry["record_bytes"] == layouts[0].record_bytes
    assert pack.geometry["value_record_bytes"] == layouts[1].record_bytes

    # The legacy ABI promises 16-byte aligned slot pointers. Prestage
    # independently aligned slot arrays for the decode/verify schedules.
    slot_args = {(start,min(rows,start+n)): slots[start:min(rows,start+n)].clone()
                 for n in (1,3,rows) for start in range(0,rows,n)}

    def run(start=0,end=rows):
        pack.launch(k[start:end],v[start:end],slot_args[start,end],*pools,scalars=[end-start])

    def check():
        torch.cuda.synchronize()
        for pool,target in zip(pools,targets):
            assert torch.equal(pool[high:],target)
            assert (pool[0]==0x5A).all()

    with kernel_resolution_guard("MiniMax integer writer"):
        for n in (1,3,rows):
            for pool in pools:
                pool[high:].fill_(0xA5)
            for start in range(0,rows,n):
                run(start,min(rows,start+n))
            check()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        for pool in pools:
            pool[high:].fill_(0xA5)
        allocated = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == allocated
        check()


@pytest.mark.parametrize("heads", (2,4))
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("mode", ("decode","extend"))
def test_integer_msa_attention(heads, fmt, mode):
    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention._shared.kv_int_quant import gqa_record_layout, pack_gqa_record_torch, unpack_gqa_record_torch
    from b12x.integration.cuteafd.minimax import compile_minimax_kv_pack_aot
    from b12x.integration.cuteafd.minimax_attention import compile_minimax_attention_aot

    torch.manual_seed(424)
    kfmt,_,vfmt = fmt.partition(":")
    kl,vl = (gqa_record_layout(heads,128,0,f) for f in (kfmt,vfmt or kfmt))
    high = (1<<31)//(64*min(kl.record_bytes,vl.record_bytes))+2
    pages = high+37
    pools = [torch.empty(pages*64,l.record_bytes,device="cuda",dtype=torch.uint8) for l in (kl,vl)]
    k = torch.randn(37*64,heads,128,device="cuda").bfloat16()
    v = torch.randn_like(k)
    k[::17] *= 8
    v[::13] *= .01
    slots = torch.arange(high*64,pages*64,device="cuda",dtype=torch.int64)
    refs = [pack_gqa_record_torch(x,None,l) for x,l in zip((k,v),(kl,vl))]
    pack = compile_minimax_kv_pack_aot(heads=heads,kv_format=fmt)
    for pool in pools:
        pool[0].fill_(0x5A)
    pack.launch(k,v,slots,*pools,scalars=[len(k)])
    for pool,want in zip(pools,refs):
        assert torch.equal(pool[high*64:],want)
    kd,vd = [unpack_gqa_record_torch(r,l)[0] for r,l in zip(refs,(kl,vl))]
    cap, rows = 16, 9
    q = (torch.randn(cap,heads*16,128,device="cuda")*.5).bfloat16()
    table = (torch.arange(37,device="cuda",dtype=torch.int32).flip(0)+high).repeat(cap,1)
    table[1::2] = table[1::2].flip(1)
    if mode=="extend":
        lengths = [2305,132]
        cu = [0,5,9]
        req = [0]*5+[1]*4
        visible = list(range(2301,2306))+list(range(129,133))
    else:
        lengths = [1,17,63,65,128,129,190,2194,2305]
        cu = list(range(rows+1))
        req = list(range(rows))
        visible = lengths
    lengths = torch.tensor(lengths,device="cuda",dtype=torch.int32)
    cu = torch.tensor(cu,device="cuda",dtype=torch.int32)
    selected = torch.full((heads,cap,16),-1,device="cuda",dtype=torch.int32)
    # The real indexer returns all blocks if <=16 are visible, otherwise
    # exactly 16 distinct sorted blocks. Exercise per-head union masks.
    for h in range(heads):
        for r in range(rows):
            blocks = (visible[r]+127)//128
            hits = list(range(blocks))
            if blocks > 16:
                hits = sorted([b for b in hits if b not in {(r+h+i)%blocks for i in range(blocks-16)}])
            selected[h,r,:len(hits)] = torch.tensor(hits,device="cuda",dtype=torch.int32)
    out = torch.empty_like(q)
    lse = torch.empty(cap,heads*16,device="cuda")
    program = compile_minimax_attention_aot(max_rows=cap,max_batch=cap,mode=mode,
                                           query_heads=heads*16,kv_heads=heads,kv_format=fmt)
    nbytes = program.scratch_bytes(cap)["scratch"]
    storage = torch.full((nbytes+1024,),0xA5,device="cuda",dtype=torch.uint8)
    scratch = storage[:nbytes]

    def run():
        program.launch(q,*pools,table,lengths,cu,selected,out,lse,scratch,
                       scalars=[rows,len(lengths),37,pages])

    with kernel_resolution_guard("MiniMax integer MSA"):
        run()
        torch.cuda.synchronize()
        got = out[:rows].clone()
        got_lse = lse[:rows].clone()
        for r in range(rows):
            for h in range(heads):
                hits = selected[h,r][selected[h,r]>=0].tolist()
                pos = [p for b in hits for p in range(b*128,min((b+1)*128,visible[r]))]
                if not pos:
                    assert torch.count_nonzero(got[r,h*16:(h+1)*16])==0
                    continue
                pos = torch.tensor(pos,device="cuda",dtype=torch.int64)
                physical = (table[req[r],pos//64].long()-high)*64+pos%64
                scores = q[r,h*16:(h+1)*16].double()@kd[physical,h].double().T / 128**.5
                expected = scores.softmax(-1)@vd[physical,h].double()
                actual = got[r,h*16:(h+1)*16]
                relative = (actual.double()-expected).norm()/expected.norm()
                assert relative<.01, (heads,mode,fmt,r,h,relative.item())
                assert torch.isfinite(actual).all() and torch.count_nonzero(actual)>0
                torch.testing.assert_close(got_lse[r,h*16:(h+1)*16].double(),
                    torch.logsumexp(scores,-1)/torch.log(torch.tensor(2.)), rtol=.002,atol=.02)
        # Replay fixed buffers without allocation and preserve output under
        # changing live rows in the same compiled program.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        allocated = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated()==allocated
        assert torch.equal(got,out[:rows]) and torch.equal(got_lse,lse[:rows])
        for r in range(rows):
            row_sel = selected[:,r:r+1].clone()
            single_sel = torch.full_like(selected,-1)
            single_sel[:,0:1] = row_sel
            one_len = torch.tensor([visible[r]],device="cuda",dtype=torch.int32)
            one_cu = torch.tensor([0,1],device="cuda",dtype=torch.int32)
            one_out,one_lse = torch.empty_like(q[:1]),torch.empty_like(lse[:1])
            program.launch(q[r:r+1],*pools,table[req[r]:req[r]+1],one_len,one_cu,single_sel,
                           one_out,one_lse,scratch,scalars=[1,1,37,pages])
            torch.cuda.synchronize()
            assert torch.equal(got[r:r+1],one_out), (heads,mode,fmt,r)
            assert torch.equal(got_lse[r:r+1],one_lse)
        assert (storage[nbytes:]==0xA5).all()
        for pool,ref in zip(pools,refs):
            assert (pool[0]==0x5A).all() and torch.equal(pool[high*64:],ref)
