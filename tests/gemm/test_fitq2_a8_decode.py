"""Opt-in INT8 FITQ 2.0 token decode (#1057) against the bitwise NumPy reference, SM120 and SM121.

Every launch is compared bit for bit with ``tests/_reference/fitq2_a8_decode.py`` at engine decode row counts. The
reference of a row does not depend on the row count, so equality at every count is also the row-count invariance
(decode = verify) check. Padded rows must stay untouched."""
import numpy as np
import pytest
import torch

from tests._reference import fitq2_a8_decode as a8d
from tests._reference import fitq2_trellis as ref

DENSE = ("fitq_t4", "fitq_q4k6", "fitq_plain8", "fitq_q3k4p5", "fitq_q3k5", "fitq_q3k5p5")
OTHER = ("fq2", "fq2p5", "fq3", "fq3p5")
DECODE_ROWS = (1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 24, 31, 32, 33, 40, 47, 48, 49, 56, 63, 64)


def _sm12x_available() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major == 12 and minor in (0, 1)


pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120/SM121 GPU")


def _tiles(rng, count: int, code: str):
    """Staged payload bytes and unsigned codes ``[count, 256]`` (2.0 order) of random tiles of any code."""
    dense = {v: k for k, v in ref.DENSE_CODE.items()}
    if code in dense:
        words = None
        if code == "fq6":
            words = rng.integers(0, 1 << 32, (count, ref.CODES["fq6"].words), dtype=np.uint32)
            words[0] = ref.fq6_max_tile()  # code 240 is too rare for random tiles
        return ref.dense_tiles(rng, count, dense[code], words)
    words = rng.integers(0, 1 << 32, (count, ref.CODES[code].words), dtype=np.uint32)
    return words.astype("<u4").tobytes(), ref.decode_codes(words.astype(np.int64), code)


class _Case:
    def __init__(self, rng, code: str, k: int, n: int, side: int, srow_bytes: int, rows: int = 64):
        raw, q = _tiles(rng, k * n // 256, code)
        self.q = q
        srow = rng.uniform(0.25, 4.0, n).astype(np.float32)
        if srow_bytes == 2:
            srow = srow.astype(np.float16)
        self.srow = srow.astype(np.float32)
        tail = np.frombuffer(srow.tobytes(), dtype=np.uint8)
        self.payload = torch.tensor(np.concatenate([np.frombuffer(raw, dtype=np.uint8), tail]), device="cuda")
        # Heavy tails and a zero block exercise amax, the floor and the rounding.
        x = torch.randn(rows, k) * torch.exp(torch.randn(rows, 1))
        x[:, :128] *= 40.0
        x[min(3, rows - 1), 128:256] = 0.0
        self.x = x.to(torch.bfloat16)
        self.block_scales = torch.tensor(rng.choice(np.float32([0.5, 1.0, 1.25, 2.0]), k // 128), dtype=torch.float16)
        w8 = a8d.dense_q_matrix(a8d.s8_weights(q, code), k, n, side)
        self.want = a8d.forward(self.x.float().numpy(), w8, self.srow, code, self.block_scales.float().numpy())
        self.produced = a8d.produce(self.x).cuda()

    def check(self, out: torch.Tensor, rows: int):
        got = out[:rows].cpu().numpy()
        want = self.want[:rows]
        bad = got.view(np.uint32) != want.view(np.uint32)
        assert not bad.any(), (f"{int(bad.sum())} mismatches, first at {np.argwhere(bad)[0].tolist()}: "
                               f"{got[bad][:4]} vs {want[bad][:4]}")


@pytest.mark.parametrize("codebook", DENSE)
def test_a8_decode_words_exact(codebook: str):
    """The GEMM's tile loads + INT8 decode: each lane's two words of a staged 2.0 tile are raw ``q`` (``q ^ 0x80``
    for the wide codes), byte ``v`` = input ``4c + v`` of outputs ``2g`` (half 0) and ``2g + 1`` (half 1)."""
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda
    from cutlass import Int32, Int64, Uint32
    from cutlass.cute.runtime import from_dlpack

    from b12x._lib.intrinsics import weight_stream_policy
    from b12x.gemm.trellis_linear._fitq2 import fitq2_lane_consts
    from b12x.gemm.trellis_linear._fitq_a8_decode import Fitq2A8Decode

    tiles = 4096
    code = ref.DENSE_CODE[codebook]
    core = Fitq2A8Decode(128, 128, codebook)

    @cute.kernel
    def probe_k(payload: cute.Tensor, output: cute.Tensor):
        lane = Int32(cute.arch.thread_idx()[0])
        blk = Int32(cute.arch.block_idx()[0])
        p = payload.iterator.toint()
        w_base, w_base_f = core._lane_bases(p, lane)
        consts = fitq2_lane_consts(lane, core.dense_id) if core.split_code else None
        dec = cute.make_rmem_tensor((8, 2), Uint32)
        # A block reads tiles base + 8t (t = 0..7), as the GEMM reads one K128 block of an n16 tile.
        base = (blk >> Int32(3)) * Int32(64) + (blk & Int32(7))
        off = base.to(Int64) * Int64(core.tile_bytes)
        core._block_weights(dec, w_base + off, w_base_f + off, p + off, lane, consts, weight_stream_policy(Int32(1)))
        for t in range(8):
            o = ((base + Int32(8 * t)) * Int32(32) + lane) * Int32(2)
            output[o] = dec[t, 0]
            output[o + Int32(1)] = dec[t, 1]

    @cute.jit
    def probe(payload: cute.Tensor, output: cute.Tensor, stream):
        probe_k(payload, output).launch(grid=(tiles // 8, 1, 1), block=(32, 1, 1), stream=stream)

    rng = np.random.default_rng(447)
    raw, q = _tiles(rng, tiles, code)
    p = torch.tensor(np.frombuffer(raw, dtype=np.uint8), device="cuda")
    out = torch.zeros(tiles * 64, dtype=torch.int32, device="cuda")
    pv, ov = from_dlpack(p), from_dlpack(out)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    cute.compile(probe, pv, ov, stream)(pv, ov, stream)

    got = out.cpu().to(torch.int64).reshape(tiles, 32, 2) & 0xFFFFFFFF
    steps = a8d.s8_weights(q, code).reshape(tiles, 64, 4)[:, ref.LANE_STEPS, :]
    want = sum((steps[..., v] & 255) << (8 * v) for v in range(4))
    assert torch.equal(got, want)
    if code in ("fq4", "fq6", "plain8"):
        assert (int(q.min()), int(q.max())) == (0, {"fq4": 57, "fq6": 240, "plain8": 255}[code])


@pytest.mark.parametrize("codebook", DENSE)
@pytest.mark.parametrize(
    "k,n,side,srow_bytes",
    [
        (1152, 256, 1, 4),   # partial last K1024 split (one block)
        (2048, 1536, 1, 2),
        (4096, 2048, 1, 4),  # q4.o_proj
        (6144, 2048, 2, 4),  # input-sharded unit layout
        (8192, 512, 1, 4),
    ],
)
def test_a8_decode_bitwise(codebook: str, k: int, n: int, side: int, srow_bytes: int):
    from b12x.gemm.trellis_linear._fitq_a8_decode import a8d_scratch_bytes
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_a8_decode_aot

    rng = np.random.default_rng(k + n + side)
    case = _Case(rng, ref.DENSE_CODE[codebook], k, n, side, srow_bytes)
    prog = compile_trellis_linear_a8_decode_aot(
        input_features=k, output_features=n, bits=ref.DENSE_BITS[codebook], codebook=codebook, sharded_side=side,
        rotation_count=2, max_rows=64, fitq_srow_bytes=srow_bytes)
    junk = torch.zeros_like(case.produced)
    inputs = torch.tensor([junk.data_ptr(), case.produced.data_ptr()], dtype=torch.int64, device="cuda")
    scales = case.block_scales.cuda()
    scratch = torch.empty(a8d_scratch_bytes(64, k), dtype=torch.uint8, device="cuda")
    out = torch.empty((64, n), dtype=torch.float32, device="cuda")
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    for rows in DECODE_ROWS:
        for cta_limit in ((sms * 4, 3) if rows in (1, 17, 64) else (sms * 4,)):
            out.fill_(float("nan"))
            scratch.fill_(0xA5)
            prog.launch(inputs, case.payload, scales, scratch, out, scalars=(rows, 1, cta_limit))
            torch.cuda.synchronize()
            case.check(out, rows)
            assert torch.isnan(out[rows:]).all(), rows


@pytest.mark.parametrize("codebook", ("fitq_t4", "fitq_q4k6", "fitq_plain8", "fitq_q3k5"))
def test_a8_decode_live_rows(codebook: str):
    """Live programs: the bucket ``rows`` picks the route, ``*live_rows`` bounds the rows; same bits, padded rows
    untouched."""
    from b12x.gemm.trellis_linear._fitq_a8_decode import a8d_scratch_bytes
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_a8_decode_aot

    k, n = 4096, 1024
    rng = np.random.default_rng(1057)
    case = _Case(rng, ref.DENSE_CODE[codebook], k, n, 1, 4)
    prog = compile_trellis_linear_a8_decode_aot(
        input_features=k, output_features=n, bits=ref.DENSE_BITS[codebook], codebook=codebook, sharded_side=1,
        rotation_count=1, max_rows=64, live_rows=True, fitq_srow_bytes=4)
    inputs = torch.tensor([case.produced.data_ptr()], dtype=torch.int64, device="cuda")
    scales = case.block_scales.cuda()
    scratch = torch.empty(a8d_scratch_bytes(64, k), dtype=torch.uint8, device="cuda")
    out = torch.empty((64, n), dtype=torch.float32, device="cuda")
    live = torch.zeros(1, dtype=torch.int32, device="cuda")
    limit = torch.cuda.get_device_properties(0).multi_processor_count * 4
    for bucket, count in ((8, 1), (8, 8), (16, 9), (32, 17), (32, 32), (48, 40), (64, 49), (64, 64), (64, 0)):
        live.fill_(count)
        out.fill_(float("nan"))
        prog.launch(inputs, case.payload, scales, scratch, out, live, scalars=(bucket, 0, limit))
        torch.cuda.synchronize()
        if count:
            case.check(out, count)
        assert torch.isnan(out[count:]).all(), (bucket, count)


@pytest.mark.parametrize("code", OTHER)
def test_a8_decode_other_codes_bitwise(code: str):
    """fq2 .. fq3p5 have no dense payload yet; the kernel takes them planar and must match the reference too."""
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda

    from b12x.gemm.trellis_linear._fitq_a8_decode import Fitq2A8Decode, a8d_scratch_bytes
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program

    k, n = 2048, 1024
    core = Fitq2A8Decode(k, n, code, fitq_srow_bytes=4)

    class Pointers:
        @cute.jit
        def __call__(self, inputs: cute.Pointer, payload: cute.Pointer, scales: cute.Pointer, scratch: cute.Pointer,
                     output: cute.Pointer, rows: cutlass.Int32, rotation_id: cutlass.Int32,
                     cta_limit: cutlass.Int32, stream: cuda.CUstream):
            layout = cute.make_layout(1, stride=1)
            core(cute.make_tensor(inputs, layout), cute.make_tensor(payload, layout), cute.make_tensor(scales, layout),
                 cute.make_tensor(scratch, layout), cute.make_tensor(output, layout), rows, rotation_id, cta_limit,
                 stream)

    rng = np.random.default_rng(2)
    case = _Case(rng, code, k, n, 1, 4)
    sbytes = a8d_scratch_bytes(64, k)
    prog = compile_program(
        Pointers(), name=f"test_fitq_a8_decode_{code}",
        operands=(Operand("inputs", torch.int64, "[1]"), Operand("payload", torch.uint8, f"[{case.payload.numel()}]"),
                  Operand("scales", torch.float16, f"[{k // 128}]"),
                  Operand("scratch", torch.uint8, f"[{sbytes}]", "scratch"),
                  Operand("output", torch.float32, f"[rows,{n}]", "out")),
        scalars=tuple(Scalar(s) for s in ("rows", "rotation_id", "cta_limit")), key=(code, k, n))
    inputs = torch.tensor([case.produced.data_ptr()], dtype=torch.int64, device="cuda")
    scratch = torch.empty(sbytes, dtype=torch.uint8, device="cuda")
    out = torch.empty((64, n), dtype=torch.float32, device="cuda")
    limit = torch.cuda.get_device_properties(0).multi_processor_count * 4
    for rows in (1, 5, 8, 9, 16, 31, 33, 48, 64):
        out.fill_(float("nan"))
        prog.launch(inputs, case.payload, case.block_scales.cuda(), scratch, out, scalars=(rows, 0, limit))
        torch.cuda.synchronize()
        case.check(out, rows)
