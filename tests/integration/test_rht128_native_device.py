"""Actual native Qwen/LFM3 rotated BMS and inverse device coverage.

The CPU preparation harness may replace _program with linked, validated
AOT wrappers; ordinary GPU tests compile the exact same program factories.
"""
from __future__ import annotations
import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.attention._shared.gqa_int_cache import integer_record_layout,integer_page_layout
from b12x.attention._shared.kv_int_quant import pack_gqa_record_torch,seal_gqa_bms_page_torch,unpack_gqa_bms_page_torch
from b12x.attention._shared.rht128 import rht128_signs,rht128_seed,rht128_sign_words,rht128_fp32_emulate
from b12x.integration.cuteafd import lfm3,lfm3_rht128,gqa_bms_rht128_post
from b12x.integration.cuteafd._common import QWEN38_FLASH_NEXT as g
from b12x.integration.cuteafd.qwen4_attention import compile_qwen4_attn_post_aot
from b12x.integration.cuteafd.qwen4_rht128 import compile_qwen4_rht128_post_aot,compile_rht128_selected_attention_aot
from b12x.integration.cuteafd.gqa_bms_seal import compile_gqa_bms_seal_aot,compile_gqa_bms_seal_from_launch_rows_aot
from tests.integration import test_lfm3_rht128_cpu as lfm_test
from tests.integration.test_cuteafd_mimo_gqa_bms import _make_biased,_assert_close_to_oracle
from ..conftest import require_b12x


@pytest.fixture(autouse=True)
def _device():
    require_b12x()


def _program(key):
    if key.startswith("inverse-"):
        return gqa_bms_rht128_post.compile_gqa_rht128_inverse_aot(heads=4,dim=int(key.split("-")[1]),max_rows=64)
    if key.startswith(("seal-","directseal-")):
        mode,d,kv,fmt=key.split("-")
        fn=compile_gqa_bms_seal_aot if mode=="seal" else compile_gqa_bms_seal_from_launch_rows_aot
        return fn(kv_heads=int(kv),head_dim=int(d),kv_format=fmt[:-1])
    if key.startswith("lfm3-base-"):
        _,_,kv=key.split("-")
        return lfm3.compile_qkv_post(kv_heads=int(kv),fmt="bf16",active_pairs=32,with_gate=True)
    if key.startswith("lfm3-baseungated-"):
        _,_,kv=key.split("-")
        return lfm3.compile_qkv_post(kv_heads=int(kv),fmt="bf16",active_pairs=32,with_gate=False)
    if key.startswith("lfm3-"):
        _,op,kv,fmt=key.split("-")
        with_gate=not op.endswith("ungated")
        fn=lfm3_rht128.compile_lfm3_rht128_post_aot if op.startswith("post") else lfm3_rht128.compile_lfm3_rht128_gqa_aot
        return fn(kv_heads=int(kv),kv_format=fmt,max_rows=64,with_gate=with_gate)
    if key=="qwen-base":
        return compile_qwen4_attn_post_aot(g=g,max_rows=64,kv_format="bf16")
    _,op,fmt=key.split("-")
    if op=="post":
        return compile_qwen4_rht128_post_aot(g=g,max_rows=64,kv_format=fmt)
    return compile_rht128_selected_attention_aot(heads=g.heads,kv_heads=g.kv_heads,dim=g.head_dim,width=g.sparse_topk,max_rows=64,kv_format=fmt,scale=g.softmax_scale)


def _signs(dim):
    s=tuple(rht128_signs(dim,rht128_seed(3,r)) for r in ('k','v'))
    return s,tuple(rht128_sign_words(x).cuda() for x in s)

def _rot(x,s,layout):
    return rht128_fp32_emulate(x.cpu(),s,layout=layout).bfloat16()

def _seal_both(dim,kv,fmt,kr,vr,cache,stage,launch_rows):
    """Actual native staging and launch-rows sealers on rotated BF16 owners."""
    rec=integer_record_layout(kv,dim,dim,fmt[:-1])
    expected=seal_gqa_bms_page_torch(kr,vr,rec)
    st,dr=cache.clone(),cache.clone()
    zero=torch.full((1,),0,device='cuda',dtype=torch.int32)
    c=launch_rows.shape[1]
    _program(f"seal-{dim}-{kv}-{fmt}").launch(stage,st,zero,zero,scalars=(64*c,1,1))
    _program(f"directseal-{dim}-{kv}-{fmt}").launch(launch_rows,dr,zero,zero,scalars=(1,1))
    torch.cuda.synchronize()
    assert torch.equal(st.cpu().flatten(),expected)
    assert torch.equal(dr,st)
    return st

@pytest.mark.parametrize("kv",[2,4])
@pytest.mark.parametrize("fmt",["i4mr","i8:i4mr"])
def test_lfm3_actual_sealers(kv,fmt):
    heads=4*kv;device=torch.device('cuda')
    src,qw,kw,cos,sin,pos=lfm_test._make_fixture(kv,device)
    (ks,vs),(kwds,vwds)=_signs(128)
    base=integer_record_layout(kv,128,128,fmt[:-1])
    page=integer_page_layout(kv,128,128,fmt[:-1])
    query=torch.empty((64,heads,128),device=device,dtype=torch.bfloat16)
    gate=torch.empty((64,heads),device=device,dtype=torch.bfloat16)
    cache_bf=torch.empty((64,2*kv*128),device=device,dtype=torch.bfloat16)
    basep=_program(f"lfm3-base-{kv}")
    basep.launch(src,qw,kw,cos,sin,pos,pos,query,cache_bf,gate,scalars=(64,))
    torch.cuda.synchronize()
    k,v=cache_bf.cpu().reshape(64,2,kv,128).unbind(1)
    kr,vr=_rot(k,ks,'strided32'),_rot(v,vs,'strided32')
    prog=_program(f"lfm3-post-{kv}-{fmt}");c=prog.geometry['staging_channels']
    cache=torch.full((1,page.page_stride_bytes),0xA5,device=device,dtype=torch.uint8)
    stage_slots=torch.full((64,),0,device=device,dtype=torch.int32)
    live=torch.full((1,),64,device=device,dtype=torch.int32)
    stage=torch.empty((1,64,c),device=device,dtype=torch.bfloat16)
    launch_rows=torch.empty_like(stage[0])
    prog.launch(src,qw,kw,cos,sin,pos,pos,query,cache,gate,stage,stage_slots,
                launch_rows,kwds,vwds,live,scalars=(64,64*c,c))
    torch.cuda.synchronize()
    _seal_both(128,kv,fmt,kr,vr,cache,stage,launch_rows)

@pytest.mark.parametrize("fmt",["i4mr","i8:i4mr"])
def test_qwen_native_post_reader_and_actual_seal(fmt):
    device=torch.device("cuda")
    heads,kv,d=g.heads,g.kv_heads,g.head_dim
    proj=_make_biased((64,g.attn_in_width),device=device,seed=51)
    gen=torch.Generator(device=device).manual_seed(51)
    norms=[(torch.randn(dim,device=device,generator=gen)*.1).bfloat16() for dim in (256,256,128,128)]
    pos=torch.arange(64,device=device,dtype=torch.int32)[:,None].expand(-1,3).contiguous()
    block_pos=pos.clone()
    slots=torch.arange(64,device=device,dtype=torch.int64)
    pool_slots=torch.full_like(slots,-1)
    # Actual native pool path on the final token of complete four-token blocks.
    pool_slots[3::4]=torch.arange(16,device=device,dtype=torch.int64)
    block_pos[3::4]-=3
    query=torch.empty((64,heads,d),device=device,dtype=torch.bfloat16)
    gate=torch.empty((64,heads*d),device=device,dtype=torch.bfloat16)
    index_q=torch.empty((64,g.index_heads,g.index_head_dim),device=device,dtype=torch.bfloat16)
    raw=torch.empty((64,g.index_head_dim),device=device,dtype=torch.bfloat16)
    index_cache=torch.empty((16,g.index_head_dim),device=device,dtype=torch.bfloat16)
    cache_bf=torch.empty((64,g.kv_record_bytes("bf16")),device=device,dtype=torch.uint8)
    _program("qwen-base").launch(proj,*norms,pos,block_pos,slots,pool_slots,cache_bf,raw,index_cache,query,gate,index_q,scalars=(64,))
    torch.cuda.synchronize()
    k0,v0=cache_bf.cpu().view(torch.bfloat16).reshape(64,2,kv,d).unbind(1)
    (ks,vs),(kwds,vwds)=_signs(d)
    qr,kr,vr=_rot(query,ks,"contig4"),_rot(k0,ks,"contig4"),_rot(v0,vs,"contig4")
    gate_ref,index_q_ref,raw_ref,pool_ref=[x.clone() for x in (gate,index_q,raw,index_cache)]
    rec=integer_record_layout(kv,d,d,fmt[:-1]);page=integer_page_layout(kv,d,d,fmt[:-1])
    expected=pack_gqa_record_torch(kr,vr,rec)
    prog=_program(f"qwen-post-{fmt}")
    c=prog.geometry["staging_channels"]
    stage_expected=vr.flatten(1) if fmt.startswith("i8:") else torch.cat((kr.flatten(1),vr.flatten(1)),dim=1)
    cache=torch.full((1,page.page_stride_bytes),0xA5,device=device,dtype=torch.uint8)
    stage=torch.empty((1,64,c),device=device,dtype=torch.bfloat16)
    launch_rows=torch.empty_like(stage[0])
    stage_slots=torch.full((64,),0,device=device,dtype=torch.int32)
    live=torch.full((1,),64,device=device,dtype=torch.int32)
    def issue():
        prog.launch(proj,*norms,pos,block_pos,slots,pool_slots,cache,raw,index_cache,query,gate,index_q,
                    stage,stage_slots,launch_rows,kwds,vwds,live,scalars=(64,64*c,c))
    issue();torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):issue()
    with kernel_resolution_guard("Qwen rotated native post"):
        for n in (0,1,3,15,16,17,63,64):
            query.fill_(-91);gate.fill_(-91);index_q.fill_(-91);raw.fill_(-91);index_cache.fill_(-91)
            stage.fill_(-91);launch_rows.fill_(-91);cache.fill_(0xA5)
            live.fill_(n);graph.replay();torch.cuda.synchronize()
            assert torch.equal(query[:n].cpu(),qr[:n])
            assert torch.equal(gate[:n],gate_ref[:n])
            assert torch.equal(index_q[:n],index_q_ref[:n])
            assert torch.equal(raw[:n],raw_ref[:n])
            assert torch.equal(index_cache[:n//4],pool_ref[:n//4])
            assert (query[n:]==-91).all() and (gate[n:]==-91).all() and (index_q[n:]==-91).all()
            assert (raw[n:]==-91).all() and (index_cache[n//4:]==-91).all()
            assert torch.equal(stage[0,:n].cpu(),stage_expected[:n])
            assert torch.equal(launch_rows[:n].cpu(),stage_expected[:n])
            assert (stage[0,n:]==-91).all() and (launch_rows[n:]==-91).all()
            record=cache.flatten()[:page.headers_offset].reshape(64,rec.record_bytes)
            assert torch.equal(record[:n].cpu(),expected[:n])
            assert (record[n:]==0xA5).all()
            assert (cache.flatten()[page.headers_offset:]==(0 if n else 0xA5)).all()
    cache_sealed=_seal_both(d,kv,fmt,kr,vr,cache,stage,launch_rows)
    # Native selected BMS reader with one fixed split followed by FP32 inverse.
    rows=16
    pos64=torch.arange(rows,device=device,dtype=torch.int64)
    page_table=torch.full((1,1),0,device=device,dtype=torch.int32)
    # Each row selects all causal visible positions, with the rest masked.
    idx=torch.full((rows,g.sparse_topk),-1,device=device,dtype=torch.int32)
    for r in range(rows):idx[r,:r+1]=torch.arange(r+1,device=device,dtype=torch.int32)
    out=torch.empty((rows,heads,d),device=device,dtype=torch.bfloat16)
    attn=_program(f"qwen-attn-{fmt}")
    scratch=torch.empty(attn.scratch_bytes(64)["scratch"],device=device,dtype=torch.uint8)
    for physical in (cache,cache_sealed):
        live.fill_(rows)
        def run():
            attn.launch(query[:rows],physical,pos64,page_table,idx,out,scratch,vwds,live,scalars=(rows,1,0))
        run();torch.cuda.synchronize();full=out.clone()
        graph2=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph2):run()
        with kernel_resolution_guard("Qwen rotated selected reader"):
            for n in (0,1,3,15,16):
                live.fill_(n);out.fill_(-91);graph2.replay();torch.cuda.synchronize()
                assert torch.equal(out[:n],full[:n])
                assert (out[n:]==-91).all()
        kd,vd=unpack_gqa_bms_page_torch(physical[0].cpu(),rec)
        # independent BF16 probability / FP32 accumulation reference
        kf=kd.float().repeat_interleave(heads//kv,dim=1)
        vf=vd.float().repeat_interleave(heads//kv,dim=1)
        ref=[]
        for r in range(rows):
            scores=torch.einsum('hd,shd->hs',qr[r].float(),kf[:r+1])*g.softmax_scale
            prob=torch.softmax(scores,dim=-1).bfloat16().float()
            ref.append(torch.einsum('hs,shd->hd',prob,vf[:r+1]))
        ref=rht128_fp32_emulate(torch.stack(ref),vs,inverse=True,layout="strided32").bfloat16()
        _assert_close_to_oracle(full.cpu(),ref,label=f"Qwen actual rotated BMS {fmt}")

@pytest.mark.parametrize("dim",[128,256])
def test_inverse_exact_device(dim):
    device=torch.device("cuda")
    (ks,vs),(kwds,vwds)=_signs(dim)
    # Same existing BMS fixture generator; FP32 value acts as normalized O.
    from tests.attention.test_gqa_bms_sealkv_i4 import _make_bms_test_kv
    v,_=_make_bms_test_kv(64,4,dim,0,device=device,seed=404)
    partial=v.float()
    expected=rht128_fp32_emulate(partial.cpu(),vs,inverse=True,layout="strided32").bfloat16()
    out=torch.empty_like(v)
    live=torch.full((1,),64,device=device,dtype=torch.int32)
    kernel=_program(f"inverse-{dim}")
    def run():kernel.launch(partial,out,vwds,live,scalars=(64,))
    run();torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):run()
    for r in (0,1,3,15,16,17,63,64):
        live.fill_(r);out.fill_(-91);graph.replay();torch.cuda.synchronize()
        assert torch.equal(out[:r].cpu(),expected[:r])
        assert (out[r:]==-91).all()

@pytest.mark.parametrize("kv",[2,4])
@pytest.mark.parametrize("fmt",["i4mr","i8:i4mr"])
def test_lfm3_large_physical_page_ungated(kv,fmt):
    """Exercise actual >2 GiB addressing, sparse staging and disabled launch rows."""
    device=torch.device("cuda")
    heads=4*kv
    src,qw,kw,cos,sin,pos=lfm_test._make_fixture(kv,device)
    src=src[:,:(heads+2*kv)*128].contiguous()
    (ks,vs),(kwds,vwds)=_signs(128)
    rec=integer_record_layout(kv,128,128,fmt[:-1])
    page=integer_page_layout(kv,128,128,fmt[:-1])
    pid=(1<<31)//page.page_stride_bytes+1
    assert pid*page.page_stride_bytes > 1<<31
    query=torch.empty((64,heads,128),device=device,dtype=torch.bfloat16)
    cache_bf=torch.empty((64,2*kv*128),device=device,dtype=torch.bfloat16)
    _program(f"lfm3-baseungated-{kv}").launch(src,qw,kw,cos,sin,pos,pos,query,cache_bf,scalars=(64,))
    torch.cuda.synchronize()
    k,v=cache_bf.cpu().reshape(64,2,kv,128).unbind(1)
    qr,kr,vr=_rot(query,ks,"strided32"),_rot(k,ks,"strided32"),_rot(v,vs,"strided32")
    expected=pack_gqa_record_torch(kr,vr,rec)
    stage_expected=vr.flatten(1) if fmt.startswith("i8:") else torch.cat((kr.flatten(1),vr.flatten(1)),dim=1)
    # Allocate the genuine backing store; initialize only the accessed pages.
    cache=torch.empty((pid+1,page.page_stride_bytes),device=device,dtype=torch.uint8)
    cache[0].fill_(0x5A)
    cache[pid].fill_(0xA5)
    slots=pos+64*pid
    slots[7]=-1
    stage_slots=torch.full((64,),1,device=device,dtype=torch.int32)
    stage_slots[9]=-1
    live=torch.full((1,),64,device=device,dtype=torch.int32)
    post=_program(f"lfm3-postungated-{kv}-{fmt}")
    c=post.geometry["staging_channels"]
    stage=torch.full((2,64,c),-91,device=device,dtype=torch.bfloat16)
    launch_rows=torch.full_like(stage[0],-91)
    def issue():
        post.launch(src,qw,kw,cos,sin,pos,slots,query,cache,stage,stage_slots,launch_rows,
                    kwds,vwds,live,scalars=(64,64*c,0))
    issue();torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):issue()
    for n in (0,1,7,8,9,10,64):
        query.fill_(-91);cache[pid].fill_(0xA5);stage.fill_(-91);live.fill_(n)
        graph.replay();torch.cuda.synchronize()
        assert torch.equal(query[:n].cpu(),qr[:n])
        assert (query[n:]==-91).all() and (cache[0]==0x5A).all()
        mask=(torch.arange(64)<n)&(torch.arange(64)!=7)
        stage_mask=mask&(torch.arange(64)!=9)
        actual=cache[pid,:page.headers_offset].reshape(64,rec.record_bytes).cpu()
        assert torch.equal(actual[mask],expected[mask])
        assert (actual[~mask]==0xA5).all()
        assert (cache[pid,page.headers_offset:]==(0 if n else 0xA5)).all()
        assert torch.equal(stage[1].cpu()[stage_mask],stage_expected[stage_mask])
        assert (stage[1].cpu()[~stage_mask]==-91).all()
        assert (stage[0]==-91).all() and (launch_rows==-91).all()
    # Open page: read only populated causal prefix; negative position reads none.
    rows,splits=8,4
    positions=pos[:rows].clone();positions[-1]=-1
    table=torch.full((1,1),pid,device=device,dtype=torch.int32)
    out=torch.empty((rows,heads,128),device=device,dtype=torch.bfloat16)
    attn=_program(f"lfm3-attungated-{kv}-{fmt}")
    scratch=torch.empty(attn.scratch_bytes(rows)["scratch"],device=device,dtype=torch.uint8)
    live.fill_(rows)
    def read():
        attn.launch(query[:rows],cache,positions,table,out,scratch,vwds,live,scalars=(rows,0,splits))
    read();torch.cuda.synchronize();full=out.clone()
    reader_graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(reader_graph):read()
    for n in (0,1,3,7,8):
        out.fill_(-91);live.fill_(n);reader_graph.replay();torch.cuda.synchronize()
        assert torch.equal(out[:n],full[:n]) and (out[n:]==-91).all()
    kd,vd=unpack_gqa_bms_page_torch(cache[pid].cpu(),rec)
    ref=lfm_test._finish_o(torch.stack([lfm_test._split_reference(qr[r],kd,vd,int(positions[r]),splits)
                                      for r in range(rows)]),vs,None)
    _assert_close_to_oracle(full.cpu(),ref,label="LFM3 large physical-page native open reader")
    assert (full[-1]==0).all()
