"""GPU unit tests of the FITQ 2.0-order decode primitives (b12x/gemm/trellis_linear/_fitq2.py) on SM120 / SM121.

One warp decodes every tile of a ``[N=32, K=64]`` golden matrix (from global and from shared memory) and compares, bit
for bit, against the CPU oracle (tests/_reference/fitq2_trellis.py): the lane's code words, its four BF16 B pairs and
its two INT8 B registers. It then runs the option-C MMAs: bf16 ``m16n8k16`` with the lane's 8-byte activation loads
and INT8 ``m16n8k32`` on the raw step words, and stores the accumulators through the epilogue quad (physical outputs
``4c..4c+3``; plain8, whose re-tile keeps contiguous n-halves, ``2c, 2c+1`` and ``+ 8``). Integer activations keep both MMAs
exact, so they too compare bitwise.
"""
import base64
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tests._reference import fitq2_trellis as ref

GOLDEN = json.loads((Path(ref.__file__).parent / "data" / "fitq2_golden_decode.json").read_text())["codes"]
KINDS = tuple(ref.CODES) + (ref.PLAIN8,)
N, K = 32, 64
TK, TN = K // 16, N // 16


def _raw(entry, key, dtype):
    return np.frombuffer(base64.b64decode(entry[key]), dtype=dtype).copy()


def _case(kind):
    """Device words (trellis streams, or the plain8 lane-order re-tile), the oracle's tiles q and the row scales."""
    entry = GOLDEN[kind]
    s = torch.from_numpy(_raw(entry, "s_row_f32_b64", "<f4"))
    if kind == ref.PLAIN8:
        u = _raw(entry, "u8_b64", np.uint8)
        q = ref.plain8_tiles(u, (N, K))
        words = ref.plain8_lane_tiles(u, (N, K)).to(torch.uint8).numpy().view("<u4")
    else:
        words = _raw(entry, "streams_u32_b64", "<u4")
        q = ref.decode_codes(words.reshape(TK, TN, -1), kind)
    return torch.from_numpy(words.astype(np.int64)).to(torch.int32).flatten(), q, s


def _kernel(kind: str, smem: bool):
    import cuda.bindings.driver as cuda  # noqa: F401
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as cutlass_utils
    from cutlass import Float32, Int32, Int64, Uint32

    from b12x._lib.intrinsics import (
        bf16_mma_m16n8k16_f32,
        ld_global_nc_u32,
        ld_global_nc_v2_u32,
        shared_ptr_to_u32,
        st_shared_u32,
    )
    from b12x.gemm.trellis_linear import _fitq2 as f2
    from b12x.moe._shared.kernels.w4a16.ws_a8 import imma_m16n8k32_s8

    words = f2.fitq2_tile_words(kind)
    total = TK * TN * words
    plain8 = kind == f2.FITQ2_PLAIN8

    class Storage:
        pass

    Storage.__annotations__ = {"w": cute.struct.Align[cute.struct.MemRange[Uint32, total], 16]}
    storage_type = cute.struct(Storage)

    class Probe:
        @cute.jit
        def __call__(self, streams, act16, act8, srow, frags, acc, scaled, iacc, stream):
            self.kernel(streams, act16, act8, srow, frags, acc, scaled, iacc).launch(
                grid=(1, 1, 1), block=[32, 1, 1], stream=stream)

        @cute.kernel
        def kernel(self, streams, act16, act8, srow, frags, acc, scaled, iacc):
            tid, _, _ = cute.arch.thread_idx()
            lane = Int32(tid)
            g = lane >> Int32(2)
            gbase = streams.iterator.toint()
            sbase = Int32(0)
            if cutlass.const_expr(smem):
                alloc = cutlass_utils.SmemAllocator()
                st = alloc.allocate(storage_type)
                sbase = shared_ptr_to_u32(st.w.data_ptr())
                for i in cutlass.range_constexpr(total // 32):
                    idx = Int32(32 * i) + lane
                    st_shared_u32(sbase + idx * Int32(4), ld_global_nc_u32(gbase + idx.to(Int64) * Int64(4)))
                cute.arch.sync_threads()
            a16 = act16.iterator.toint()
            a8 = act8.iterator.toint()
            for tj in cutlass.range_constexpr(TN):
                h0 = [Float32(0.0)] * 4
                h1 = [Float32(0.0)] * 4
                i0 = [Uint32(0)] * 4
                i1 = [Uint32(0)] * 4
                s8_prev = None
                for ti in cutlass.range_constexpr(TK):
                    tile = ti * TN + tj
                    if cutlass.const_expr(smem):
                        base = sbase + Int32(4 * tile * words)
                    else:
                        base = gbase + Int64(4 * tile * words)
                    if cutlass.const_expr(plain8):
                        r = f2.fitq2_plain8_lane_words(base, lane, global_tile=not smem)
                        bf = f2.fitq2_plain8_to_bf16x2x4(*r)
                        s8 = f2.fitq2_plain8_to_s8x4x2(*r)
                    else:
                        x0, x1, f0, f1 = f2.fitq2_lane_states(base, lane, kind, global_tile=not smem)
                        r = f2.fitq2_lane_codes(x0, x1, f0, f1, lane, kind)
                        bf = f2.fitq2_codes_to_bf16x2x4(*r, kind)
                        s8 = f2.fitq2_codes_to_s8x4x2(*r, kind)
                    out = (Int32(tile * 32) + lane) * Int32(8)
                    for j, v in enumerate((*r, *bf, *s8)):
                        frags[out + Int32(j)] = Uint32(v)
                    col = f2.fitq2_a16_lane_input(lane, ti)
                    row_g = ld_global_nc_v2_u32(a16 + ((g * Int32(K) + col) * Int32(2)).to(Int64))
                    row_g8 = ld_global_nc_v2_u32(a16 + (((g + Int32(8)) * Int32(K) + col) * Int32(2)).to(Int64))
                    a = f2.fitq2_a16_regs(row_g, row_g8)
                    h0 = list(bf16_mma_m16n8k16_f32(*h0, *a, bf[0], bf[1]))
                    h1 = list(bf16_mma_m16n8k16_f32(*h1, *a, bf[2], bf[3]))
                    if cutlass.const_expr(ti % 2 == 1):
                        k0 = Int32(16 * (ti - 1)) + (lane & Int32(3)) * Int32(4)
                        regs = []
                        for row, dk in ((g, 0), (g + Int32(8), 0), (g, 16), (g + Int32(8), 16)):
                            regs.append(ld_global_nc_u32(a8 + (row * Int32(K) + k0 + Int32(dk)).to(Int64)))
                        i0 = list(imma_m16n8k32_s8(*i0, *regs, s8_prev[0], s8[0]))
                        i1 = list(imma_m16n8k32_s8(*i1, *regs, s8_prev[1], s8[1]))
                    s8_prev = s8
                if cutlass.const_expr(plain8):
                    # plain8 re-tile (contiguous n-halves): n-half h column j is output 16 tj + 8h + j.
                    col = Int32(16 * tj) + (lane & Int32(3)) * Int32(2)
                    for nh, (hm, im) in enumerate(((h0, i0), (h1, i1))):
                        for e in cutlass.range_constexpr(2):
                            o = col + Int32(8 * nh + e)
                            fac = Float32(srow[o])
                            for half, row in enumerate((g, g + Int32(8))):
                                idx = row * Int32(N) + o
                                acc[idx] = hm[2 * half + e]
                                scaled[idx] = hm[2 * half + e] * fac
                                iacc[idx] = im[2 * half + e]
                else:
                    col = f2.fitq2_output_col(lane, tj)
                    quad = f2.fitq2_epilogue_quad(h0, h1)
                    iquad = f2.fitq2_epilogue_quad(i0, i1)
                    factors = f2.fitq2_epilogue_factors(srow.iterator.toint(), col, 4, kind)
                    for half, row in enumerate((g, g + Int32(8))):
                        for j in cutlass.range_constexpr(4):
                            idx = row * Int32(N) + col + Int32(j)
                            acc[idx] = quad[half][j]
                            scaled[idx] = quad[half][j] * factors[j]
                            iacc[idx] = iquad[half][j]

    return Probe()


def _run(kind: str, smem: bool, x16: torch.Tensor, x8: torch.Tensor):
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    def tensor(x, dtype):
        t = from_dlpack(x, assumed_align=16)
        t.element_type = dtype
        return t

    words, q, s = _case(kind)
    dev = torch.device("cuda")
    frags = torch.zeros(TK * TN * 32 * 8, dtype=torch.int32, device=dev)
    acc = torch.full((16 * N,), float("nan"), dtype=torch.float32, device=dev)
    scaled = torch.full_like(acc, float("nan"))
    iacc = torch.zeros(16 * N, dtype=torch.int32, device=dev)
    args = (
        tensor(words.to(dev), cutlass.Uint32),
        tensor(x16.to(dev).contiguous().view(torch.int32).flatten(), cutlass.Uint32),
        tensor(x8.to(dev).contiguous().view(torch.int32).flatten(), cutlass.Uint32),
        tensor(s.to(dev), cutlass.Float32),
        tensor(frags, cutlass.Uint32), tensor(acc, cutlass.Float32), tensor(scaled, cutlass.Float32),
        tensor(iacc, cutlass.Uint32),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    probe = _kernel(kind, smem)
    compiled = cute.compile(probe, *args)
    compiled(*args)
    torch.cuda.synchronize()
    return q, s, frags.cpu().to(torch.int64) & 0xFFFFFFFF, acc.cpu().reshape(16, N), scaled.cpu().reshape(16, N), \
        iacc.cpu().reshape(16, N).to(torch.int64)


@pytest.mark.parametrize("smem", [False, True], ids=["global", "shared"])
@pytest.mark.parametrize("kind", KINDS)
def test_fitq2_primitives_match_the_oracle_bitwise(kind, smem):
    from tests._reference.helpers import require_b12x

    require_b12x()
    gen = torch.Generator().manual_seed(1032 + KINDS.index(kind))
    x16 = torch.randint(-3, 4, (16, K), generator=gen).to(torch.bfloat16)
    x8 = torch.randint(-3, 4, (16, K), generator=gen).to(torch.int8)
    q, s, frags, acc, scaled, iacc = _run(kind, smem, x16, x8)

    expected = ref.lane_fragments(q, kind)  # [TK, TN, 32, *]
    frags = frags.reshape(TK, TN, 32, 8)
    assert torch.equal(frags[..., 0:2], expected["codes"]), "code words"
    assert torch.equal(frags[..., 2:6], expected["bf16"]), "bf16 B pairs"
    assert torch.equal(frags[..., 6:8], expected["s8"]), "int8 B registers"

    m = ref.untile(q)  # [N, K] codes (plain8: u)
    bf = ref.bf16_fragment(m, kind).to(torch.float64)
    want = (x16.to(torch.float64) @ bf.T).to(torch.float32)  # exact: integer sums far below 2^24
    assert torch.equal(acc.view(torch.int32), want.view(torch.int32)), "bf16 MMA + epilogue order"
    want_scaled = want * ref.engine_scale(s, kind)[None, :]
    assert torch.equal(scaled.view(torch.int32), want_scaled.view(torch.int32)), "row-scale epilogue"
    want_i = x8.to(torch.int64) @ ref.s8_fragment(m, kind).T
    assert torch.equal(iacc, want_i), "int8 MMA + epilogue order"
