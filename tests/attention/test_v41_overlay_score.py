"""Native-oracle and high-address checks for the private V4.1 score kernel."""
import ctypes as C
import os
from pathlib import Path

import pytest
import torch
import cutlass.cute as cute
from cutlass import Uint8, Uint32, Int32, Int64, BFloat16, Float32

from b12x._lib.compiler import compile as compile_kernel, KernelCompileSpec
from b12x._lib.utils import make_ptr, current_cuda_stream
from b12x.attention.dsa_indexer._v41_overlay import V41OverlayScore, V41OverlayScoreMXFP4Pilot

DTYPES = [Uint8, Uint8, BFloat16, Uint8, Uint8, Uint32, Int64, Int64,
          Int64, Float32, Uint8, Uint8]


def compile_scorer(cls):
    name = 'attention.indexer.v41_overlay'
    if cls is V41OverlayScoreMXFP4Pilot:
        name += '_mxfp4'
    return compile_kernel(cls(),
        *[make_ptr(t,16,cute.AddressSpace.gmem,assumed_align=1) for t in DTYPES],
        Int32(1),Int32(1),Int32(1),Int32(1),Int64(256),Int64(1),current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(name,1,()))


@pytest.fixture(scope='module')
def scorers():
    if not torch.cuda.is_available():
        pytest.skip('requires a Blackwell GPU')
    return {cls: compile_scorer(cls) for cls in (V41OverlayScore, V41OverlayScoreMXFP4Pilot)}


@pytest.fixture(scope='module', params=[V41OverlayScore, V41OverlayScoreMXFP4Pilot])
def scorer(scorers, request):
    return scorers[request.param]


@pytest.fixture(scope='module')
def kernels(scorer):
    path = os.environ.get('DS41RT_INDEX_BASELINE_LIB')
    if not path or not Path(path).is_file():
        pytest.skip('requires DS41RT_INDEX_BASELINE_LIB with native overlay scorer')
    lib = C.CDLL(path)
    native = lib.ds41rt_v41_index_scores_overlay
    native.argtypes = [C.c_void_p]*12 + [C.c_int32]*4 + [C.c_uint64]*2 + [C.c_void_p]
    native.restype = C.c_int32
    return scorer, native


def launch(raw, tensors, rows, width, capacity, proposal_capacity=256):
    raw(*[make_ptr(t,x.data_ptr(),cute.AddressSpace.gmem,assumed_align=1)
          for x,t in zip(tensors,DTYPES)], rows,width,1,capacity//256,
        capacity,proposal_capacity,current_cuda_stream())


def inputs(rows, width):
    torch.manual_seed(4191+rows+width)
    q=torch.randint(256,(rows,32,64),device='cuda',dtype=torch.uint8)
    qs=torch.randint(120,128,(rows,32,4),device='cuda',dtype=torch.uint8)
    w=torch.randn((rows,32),device='cuda',dtype=torch.bfloat16)
    k=torch.randint(256,(256,64),device='cuda',dtype=torch.uint8)
    ks=torch.randint(120,128,(256,4),device='cuda',dtype=torch.uint8)
    pages=torch.zeros(1,device='cuda',dtype=torch.int32)
    lengths=torch.tensor([256],device='cuda',dtype=torch.int64)
    meta=torch.tensor([0,384,256,128,0,2],device='cuda',dtype=torch.int64).expand(rows,6).contiguous()
    positions=torch.arange(width,device='cuda',dtype=torch.int64).expand(rows,width).contiguous()
    positions[:,1::67]=-1
    out=torch.empty((rows,width),device='cuda')
    p=torch.randint(256,(256,64),device='cuda',dtype=torch.uint8)
    ps=torch.randint(120,128,(256,4),device='cuda',dtype=torch.uint8)
    return [q,qs,w,k,ks,pages,lengths,meta,positions,out,p,ps]


@pytest.mark.parametrize('rows,width',[(1,1),(6,65),(16,255),(80,513),(256,1024),(1024,4096)])
def test_overlay_replay(kernels, rows, width):
    raw,native=kernels
    t=inputs(rows,width)
    ref=torch.empty_like(t[9])
    graph=torch.cuda.CUDAGraph()
    launch(raw,t,rows,width,256)
    with torch.cuda.graph(graph):
        launch(raw,t,rows,width,256)
    pointers=[x.data_ptr() for x in t]
    for cycle in range(7):
        t[0].bitwise_xor_(255)
        t[2].neg_()
        if cycle==1: t[5].fill_(-1)  # invalid committed page, proposals still reachable
        if cycle==2: t[7][:,5]=0     # malformed proposal descriptor
        if cycle==3:
            t[5].zero_();t[7][:,5]=2;t[7][:,2]=255  # stale committed start
        if cycle==4:
            t[7][:,2]=256;t[7][:,1]=0              # fully masked causal window
        if cycle==5:
            t[7][:,1]=384;t[8][:,0]=383            # final strided proposal row
        if cycle==6: t[7][:,1]=-1  # unsigned U64 causal bound, as in native ABI
        n=t[:];n[9]=ref
        assert native(*[x.data_ptr() for x in n],rows,width,1,1,256,256,
                      torch.cuda.current_stream().cuda_stream)==0
        t[9].fill_(float('nan'))
        before=torch.cuda.memory_allocated()
        graph.replay();torch.cuda.synchronize()
        assert torch.cuda.memory_allocated()==before
        assert pointers==[x.data_ptr() for x in t]
        torch.testing.assert_close(t[9],ref,rtol=0,atol=0)
        assert not torch.isnan(t[9]).any()
        if cycle in [0,5]:
            assert torch.isfinite(t[9]).any() and (t[9][torch.isfinite(t[9])]!=0).any()


@pytest.mark.parametrize('bits', [31, 32])
def test_high_physical_page(scorer, bits):
    # Include a strided proposal in the same warp as committed keys. Test
    # both address paths above 2 and 4 GiB using a single backing allocation.
    t = inputs(6, 385)
    t[8][:, 0] = 383
    launch(scorer, t, 6, 385, 256)
    expected = t[9].clone()
    assert torch.isfinite(expected[:, [0, 2, 256]]).all()
    base = (1 << bits) // 64 + 256
    capacity = base + 512
    pool = torch.empty((capacity, 64), device='cuda', dtype=torch.uint8)
    scales = torch.empty((capacity, 4), device='cuda', dtype=torch.uint8)
    # Poison the low addresses that would be read if the offset wrapped.
    pool[256:768].fill_(0)
    pool[base:base + 256].copy_(t[3])
    scales[base:base + 256].copy_(t[4])
    pool[base + 256:].copy_(t[10])
    scales[base + 256:].copy_(t[11])
    t[3] = t[10] = pool
    t[4] = t[11] = scales
    t[5] = torch.zeros(capacity // 256, device='cuda', dtype=torch.int32)
    t[5][0] = base // 256
    t[7][:, 4] = base + 256
    t[9].fill_(float('nan'))
    launch(scorer, t, 6, 385, capacity, capacity)
    assert torch.equal(t[9].view(torch.int32), expected.view(torch.int32))


def test_mxfp4_score_parity(scorers):
    # Run even without the separate native-oracle shared library.
    t = inputs(6, 513)
    launch(scorers[V41OverlayScore], t, 6, 513, 256)
    expected = t[9].clone()
    valid = (t[8] >= 0) & (t[8] < 384)
    assert torch.equal(torch.isfinite(expected), valid)
    assert torch.isneginf(expected[~valid]).all()
    assert torch.isneginf(expected[:, 384:]).all()
    t[9].fill_(float('nan'))
    launch(scorers[V41OverlayScoreMXFP4Pilot], t, 6, 513, 256)
    assert torch.equal(t[9].view(torch.int32), expected.view(torch.int32))
