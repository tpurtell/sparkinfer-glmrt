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
          for x,t in zip(tensors,DTYPES)], rows,width,1,tensors[5].numel(),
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


def check_fused_top512(run, reference, width, *, bits=None):
    rows = 9
    t = inputs(rows, width)
    size = ((width + 255) // 256 + 1) * 256
    t[3] = torch.randint(256, (size, 64), device='cuda', dtype=torch.uint8)
    t[4] = torch.randint(120, 128, (size, 4), device='cuda', dtype=torch.uint8)
    t[5] = torch.randperm(size // 256, device='cuda', dtype=torch.int32)
    t[6].fill_(size - 128)
    t[7][:, 2] = size - 128
    offsets = torch.arange(rows, device='cuda', dtype=torch.int64) * 19
    offsets[-1] = size - width
    t[8] = offsets[:, None] + torch.arange(width, device='cuda')
    t[7][:, 1] = offsets + torch.tensor(
        [0, 1, 255, 511, 512, 513, width, width, width], device='cuda')
    # A cutoff tie across warps and a fully invalid row.
    t[2][6].zero_()
    t[7][2, 5] = 0
    capacity = size
    proposal_capacity = 256
    if bits is not None:
        base = (1 << bits) // 64 + 256
        capacity = proposal_capacity = base + size + 256
        for src, prop, cols in [(3, 10, 64), (4, 11, 4)]:
            pool = torch.empty((capacity, cols), device='cuda', dtype=torch.uint8)
            pool[256:256 + size + 256].zero_()
            pool[base:base + size].copy_(t[src])
            pool[base + size:].copy_(t[prop])
            t[src] = t[prop] = pool
        t[5] += base // 256
        t[7][:, 4] = base + size
    out = torch.empty((rows, 512), device='cuda', dtype=torch.int32)
    fused = t[:8] + [offsets, out] + t[10:]
    args = rows, width, capacity, proposal_capacity
    run(fused, *args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(fused, *args)
    for cycle in range(3):
        if cycle == 1:
            t[7][:, 1] = offsets + width
            t[2].neg_()
            t[5][0] = -1
        if cycle == 2:
            t[7][:, 1] = offsets + width // 2
            t[2][0].fill_(float('nan'))
            t[2][1].fill_(float('inf'))
        expected = reference(t, *args)
        if cycle == 0 and width > 512:
            assert (expected[-1] >= 0).sum() == 512
            assert torch.equal(expected[6], t[8][6, :512].int())
        out.fill_(-2)
        graph.replay()
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize('width', [1, 511, 512, 513, 1023, 4096, 8193, 16384])
def test_fused_top512(scorers, width):
    from b12x.attention.dsa_indexer._v41_top512 import V41OverlayTop512Pilot
    types = DTYPES.copy()
    types[9] = Int32
    raw = compile_kernel(V41OverlayTop512Pilot(),
        *[make_ptr(t, 16, cute.AddressSpace.gmem, assumed_align=1) for t in types],
        Int32(1), Int32(1), Int32(1), Int32(1), Int64(256), Int64(1), current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key('attention.indexer.v41_top512', 1, ()))

    def run(t, rows, width, capacity, proposal_capacity):
        raw(*[make_ptr(dtype, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=1)
              for x, dtype in zip(t, types)], rows, width, 1, t[5].numel(),
            capacity, proposal_capacity, current_cuda_stream())

    def reference(t, *args):
        launch(scorers[V41OverlayScoreMXFP4Pilot], t, *args)
        valid = ~t[9].isnan() & ~t[9].isneginf()
        order = t[9].masked_fill(~valid, -torch.inf).argsort(descending=True, stable=True)
        selected = order[:, :512]
        ids = t[8].gather(1, selected).masked_fill(~valid.gather(1, selected), 1048576)
        ids = ids.sort().values
        return torch.nn.functional.pad(ids.masked_fill(ids == 1048576, -1).int(),
                                       (0, 512 - ids.shape[1]), value=-1)

    check_fused_top512(run, reference, width, bits=31 if width == 513 else None)


def history_inputs(width, base, bits):
    rows = 8
    t = inputs(rows, 1)
    end = base + width
    capacity = (end + 255) // 256 * 256
    physical = (1 << bits) // 64 + 256 if bits is not None else 0
    t[5] = torch.randperm(capacity // 256, device='cuda', dtype=torch.int32)
    t[5] += physical // 256
    for idx, cols in [(3, 64), (4, 4)]:
        data = torch.empty((physical + capacity, cols), device='cuda', dtype=torch.uint8)
        data[physical:].random_(0 if idx == 3 else 120, 256 if idx == 3 else 128)
        if physical:
            data[256:256 + capacity].zero_()
        t[idx] = data
    committed = max(0, end - 128)
    t[6].fill_(committed)
    t[7][:, 2] = committed
    t[7][:, 3] = end - committed
    t[7][:, 1] = torch.tensor(
        [0, base + 511, base + 16384, base + 16385, end, end, end, end],
        device='cuda').clamp_max_(end)
    t[2][4].zero_()  # all equal, including the 512th and 2048th boundaries
    t[8] = torch.full((rows,), base, device='cuda', dtype=torch.int64)
    t[9] = torch.empty((rows, 2560), device='cuda', dtype=torch.int32)
    return t, (rows, width, physical + capacity, 256)


def check_carry(run, reference, width, *, base=0, bits=None):
    """Compare every token and block ID under changed-length graph replay."""
    t, args = history_inputs(width, base, bits)
    end = base + width
    tokens = torch.empty((args[0], 512), device='cuda', dtype=torch.int32)
    run(t, tokens, *args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(t, tokens, *args)
    for cycle in range(3):
        if cycle == 1:
            t[7][:, 1] = end
            t[2].neg_()
            t[5][base // 256] = -1
        if cycle == 2:
            t[7][:, 1] = base + width // 2
            t[7][0, 5] = 0  # invalid descriptor, newest block still forced
            t[2][1].fill_(float('nan'))
            t[2][2].fill_(float('inf'))
        expected = reference(t, *args)
        if cycle == 0 and width > 16384:
            assert torch.equal(expected[4, :512], torch.arange(base, base + 512, device='cuda'))
            assert expected[4, -1] == (end - 1) // 8
            assert expected[4, -2] == base // 8 + 2046
        t[9].fill_(-2)
        tokens.fill_(-2)
        graph.replay()
        torch.testing.assert_close(t[9], expected, rtol=0, atol=0)
        torch.testing.assert_close(tokens, expected[:, :512], rtol=0, atol=0)


@pytest.mark.parametrize('width,base,bits', [
    (16385, 0, None), (32768, 0, None), (65543, 0, None),
    (16385, 1032184, 32), (1048576, 0, None),
])
def test_carry(scorers, width, base, bits):
    from b12x.attention.dsa_indexer._v41_top512 import V41OverlayCarryPilot, V41OverlayL20Pilot
    types = DTYPES.copy()
    types[9] = Int32
    kernels = [compile_kernel(cls(),
        *[make_ptr(t, 16, cute.AddressSpace.gmem, assumed_align=1) for t in types],
        Int32(1), Int32(1), Int32(1), Int32(1), Int64(256), Int64(1), current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key('attention.indexer.' + cls.__name__, 1, ()))
        for cls in (V41OverlayCarryPilot, V41OverlayL20Pilot)]

    def run(t, tokens, rows, width, capacity, proposal_capacity):
        for raw, out in zip(kernels, [tokens, t[9]]):
            args = t[:9] + [out] + t[10:]
            raw(*[make_ptr(dtype, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=1)
                  for x, dtype in zip(args, types)], rows, width, 1, t[5].numel(),
                capacity, proposal_capacity, current_cuda_stream())

    def reference(t, rows, width, capacity, proposal_capacity):
        positions = t[8][:, None] + torch.arange(width, device='cuda')
        scores = torch.empty((rows, width), device='cuda')
        launch(scorers[V41OverlayScoreMXFP4Pilot], t[:8] + [positions, scores] + t[10:],
               rows, width, capacity, proposal_capacity)
        scores.masked_fill_(scores.isnan(), -torch.inf)
        maxima = torch.nn.functional.pad(scores, (0, -width % 8), value=-torch.inf)
        maxima = maxima.view(rows, -1, 8).amax(dim=-1)
        blocks = positions[:, ::8] // 8
        maxima.masked_fill_(blocks == (t[7][:, 1:2] - 1) // 8, torch.inf)

        def select(values, ids, k):
            indices = values.argsort(descending=True, stable=True)[:, :k]
            chosen = ids.gather(1, indices)
            chosen.masked_fill_(values.gather(1, indices).isneginf(), 1048576)
            chosen = chosen.sort().values
            return chosen.masked_fill_(chosen == 1048576, -1).int()

        return torch.cat([select(scores, positions, 512), select(maxima, blocks, 2048)], dim=1)

    check_carry(run, reference, width, base=base, bits=bits)


def check_follower(source, run, reference, width, *, bits=None):
    t, args = history_inputs(width, 0, bits)
    rows, _, capacity, proposal_capacity = args
    source(t, *args)
    # Separate query and head weights so the follower must re-score the
    # producer's sparse candidates. Both views have stable replay addresses.
    follower = t.copy()
    follower[0] = t[0].bitwise_xor(255)
    follower[2] = t[2].neg()
    follower[8] = t[9][:, 512:].contiguous()
    follower[9] = t[9].new_empty((rows, 512))
    packed_out = torch.empty_like(follower[9])
    params = rows, 16384, capacity, proposal_capacity
    run(follower, t[9], packed_out, *params)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(follower, t[9], packed_out, *params)
    for cycle in range(4):
        if cycle == 1:
            t[7][:, 1] = width
            t[2].neg_()
            source(t, *args)
            assert not torch.equal(follower[8], t[9][:, 512:])
            follower[0].bitwise_xor_(123)
            follower[2][5].zero_()  # tie across gaps in a random sparse list
        if cycle == 2:
            t[7][:, 1] = width - 5
            t[7][0, 1] = 1048577
            t[7][1, 1] = -1
            t[7][2, 5] = 0
            t[9][3, 512::2] = 131072
            t[9][4, 512::3] = -1
            t[5][0] = -1
        if cycle == 3:
            t[7][:, 1] = width
            # Leave only the final block to exercise a sparse proposal tail.
            t[9][:, 512:-1] = -1
            t[9][:, -1] = (width - 1) // 8
            follower[2][6].fill_(float('nan'))
        follower[8].copy_(t[9][:, 512:])
        expected = reference(follower, *params)
        if cycle == 0:
            assert (expected[0] == -1).all()
            assert (expected[1] >= 0).sum() == 511
            assert torch.equal(expected[4], torch.arange(512, device='cuda'))
        if cycle == 3:
            assert (expected[-1] >= 0).sum() == (width - 1) % 8 + 1
        follower[9].fill_(-2)
        packed_out.fill_(-2)
        graph.replay()
        for result in [follower[9], packed_out]:
            torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.parametrize('width', [16385, 32768, 65543])
def test_follower(scorers, width):
    from b12x.attention.dsa_indexer._v41_top512 import (
        V41OverlayL20Pilot, V41OverlayFollowerPilot, V41OverlayPackedFollowerPilot)

    def compile_pilot(cls):
        types = DTYPES.copy()
        types[9] = Int32
        if cls != V41OverlayL20Pilot:
            types[8] = Int32
        raw = compile_kernel(cls(),
            *[make_ptr(t, 16, cute.AddressSpace.gmem, assumed_align=1) for t in types],
            Int32(1), Int32(1), Int32(1), Int32(1), Int64(256), Int64(1), current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key('attention.indexer.' + cls.__name__, 1, ()))

        def invoke(t, rows, width, capacity, proposal_capacity):
            raw(*[make_ptr(dtype, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=1)
                  for x, dtype in zip(t, types)], rows, width, 1, t[5].numel(),
                capacity, proposal_capacity, current_cuda_stream())

        return invoke

    source = compile_pilot(V41OverlayL20Pilot)
    compact = compile_pilot(V41OverlayFollowerPilot)
    combined = compile_pilot(V41OverlayPackedFollowerPilot)

    def run(t, packed, out, *args):
        compact(t, *args)
        combined(t[:8] + [packed, out] + t[10:], *args)

    def reference(t, rows, width, capacity, proposal_capacity):
        ids = t[8].long().repeat_interleave(8, dim=1) * 8 + torch.arange(width, device='cuda') % 8
        end = t[7][:, 1:2]
        ids.masked_fill_((ids < 0) | (ids >= end) | (end > 1048576), -1)
        scores = torch.empty((rows, width), device='cuda')
        launch(scorers[V41OverlayScore], t[:8] + [ids, scores] + t[10:],
               rows, width, capacity, proposal_capacity)
        scores.masked_fill_(scores.isnan(), -torch.inf)
        order = scores.argsort(descending=True, stable=True)[:, :512]
        chosen = ids.gather(1, order).masked_fill(scores.gather(1, order).isneginf(), 1048576)
        chosen = chosen.sort().values
        return chosen.masked_fill_(chosen == 1048576, -1).int()

    check_follower(source, run, reference, width)
