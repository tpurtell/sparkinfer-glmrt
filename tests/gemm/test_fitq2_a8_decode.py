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
    """One random weight payload and ``inputs`` independent activation sets (each with its reference)."""

    def __init__(self, rng, code: str, k: int, n: int, side: int, rows: int = 64, inputs: int = 2):
        raw, q = _tiles(rng, k * n // 256, code)
        srow = rng.uniform(0.25, 4.0, n).astype(np.float32)
        srow32 = srow.astype(np.float32)
        tail = np.frombuffer(srow.tobytes(), dtype=np.uint8)
        self.payload = torch.tensor(np.concatenate([np.frombuffer(raw, dtype=np.uint8), tail]), device="cuda")
        self.block_scales = torch.tensor(rng.choice(np.float32([0.5, 1.0, 1.25, 2.0]), k // 128), dtype=torch.float16)
        w8 = a8d.dense_q_matrix(a8d.s8_weights(q, code), k, n, side)
        self.want, produced = [], []
        for i in range(inputs):
            # Heavy tails and a zero block exercise amax, the floor and the rounding.
            x = torch.randn(rows, k) * torch.exp(torch.randn(rows, 1))
            x[:, :128] *= 40.0
            x[min(3 + i, rows - 1), 128:256] = 0.0
            x = x.to(torch.bfloat16)
            self.want.append(a8d.forward(x.float().numpy(), w8, srow32, code, self.block_scales.float().numpy()))
            produced.append(a8d.produce(x).cuda())
        self.produced = produced
        self.inputs = torch.tensor([p.data_ptr() for p in produced], dtype=torch.int64, device="cuda")

    def check(self, out: torch.Tensor, rows: int, which: int = 0):
        got = out[:rows].cpu().numpy()
        want = self.want[which][:rows]
        bad = got.view(np.uint32) != want.view(np.uint32)
        assert not bad.any(), (f"{int(bad.sum())} mismatches, first at {np.argwhere(bad)[0].tolist()}: "
                               f"{got[bad][:4]} vs {want[bad][:4]}")


@pytest.mark.parametrize("codebook", DENSE)
def test_a8_decode_words_exact(codebook: str):
    """The GEMM's tile loads + INT8 decode: each lane's two words of a staged 2.0 tile are raw ``q`` (``q ^ 0x80``
    for the wide codes), byte ``v`` = input ``4c + v`` of outputs ``2g`` (half 0) and ``2g + 1`` (half 1); plain8 ``g``
    and ``g + 8``."""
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
    steps = a8d.s8_weights(q, code).reshape(tiles, 64, 4)[:, ref.code_lane_steps(code), :]
    want = sum((steps[..., v] & 255) << (8 * v) for v in range(4))
    assert torch.equal(got, want)
    if code in ("fq4", "fq6", "plain8"):
        assert (int(q.min()), int(q.max())) == (0, {"fq4": 57, "fq6": 240, "plain8": 255}[code])


@pytest.mark.parametrize("codebook", DENSE)
@pytest.mark.parametrize(
    "k,n,side",
    [
        (1152, 256, 1),   # partial last K1024 split (one block)
        (2048, 1536, 1),
        (4096, 2048, 1),  # q4.o_proj
        (6144, 2048, 2),  # input-sharded unit layout
        (8192, 512, 1),
    ],
)
def test_a8_decode_bitwise(codebook: str, k: int, n: int, side: int):
    from b12x.gemm.trellis_linear._fitq_a8_decode import a8d_scratch_bytes
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_a8_decode_aot

    rng = np.random.default_rng(k + n + side)
    case = _Case(rng, ref.DENSE_CODE[codebook], k, n, side)
    prog = compile_trellis_linear_a8_decode_aot(
        input_features=k, output_features=n, bits=ref.DENSE_BITS[codebook], codebook=codebook, sharded_side=side,
        rotation_count=2, max_rows=64)
    scales = case.block_scales.cuda()
    scratch = torch.empty(a8d_scratch_bytes(64, k, n), dtype=torch.uint8, device="cuda")
    out = torch.empty((64, n), dtype=torch.float32, device="cuda")
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    # The two inputs alternate, so a GEMM reading its quantizer's scratch early sees the other input's codes.
    for i, rows in enumerate(DECODE_ROWS):
        for j, cta_limit in enumerate((sms * 4, 3) if rows in (1, 17, 64) else (sms * 4,)):
            which = (i + j) & 1
            out.fill_(float("nan"))
            prog.launch(case.inputs, case.payload, scales, scratch, out, scalars=(rows, which, cta_limit))
            torch.cuda.synchronize()
            case.check(out, rows, which)
            assert torch.isnan(out[rows:]).all(), rows
    # Back to back without host syncs (the CUDA graph / PDL situation), one output per launch.
    outs = [torch.full((64, n), float("nan"), device="cuda") for _ in range(12)]
    for i, o in enumerate(outs):
        prog.launch(case.inputs, case.payload, scales, scratch, o, scalars=(DECODE_ROWS[i * 2 % len(DECODE_ROWS)],
                                                                            i & 1, sms * 4))
    torch.cuda.synchronize()
    for i, o in enumerate(outs):
        case.check(o, DECODE_ROWS[i * 2 % len(DECODE_ROWS)], i & 1)


@pytest.mark.parametrize("codebook", ("fitq_t4", "fitq_q4k6", "fitq_plain8", "fitq_q3k5"))
def test_a8_decode_live_rows(codebook: str):
    """Live programs: the bucket ``rows`` picks the route, ``*live_rows`` bounds the rows; same bits, padded rows
    untouched."""
    from b12x.gemm.trellis_linear._fitq_a8_decode import a8d_scratch_bytes
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_a8_decode_aot

    k, n = 4096, 1024
    rng = np.random.default_rng(1057)
    case = _Case(rng, ref.DENSE_CODE[codebook], k, n, 1)
    prog = compile_trellis_linear_a8_decode_aot(
        input_features=k, output_features=n, bits=ref.DENSE_BITS[codebook], codebook=codebook, sharded_side=1,
        rotation_count=2, max_rows=64, live_rows=True)
    inputs = case.inputs
    scales = case.block_scales.cuda()
    scratch = torch.empty(a8d_scratch_bytes(64, k, n), dtype=torch.uint8, device="cuda")
    out = torch.empty((64, n), dtype=torch.float32, device="cuda")
    live = torch.zeros(1, dtype=torch.int32, device="cuda")
    limit = torch.cuda.get_device_properties(0).multi_processor_count * 4
    cases = ((8, 1), (8, 8), (16, 9), (32, 17), (32, 32), (48, 40), (64, 49), (64, 64), (64, 0))
    for i, (bucket, count) in enumerate(cases):
        live.fill_(count)
        out.fill_(float("nan"))
        prog.launch(inputs, case.payload, scales, scratch, out, live, scalars=(bucket, i & 1, limit))
        torch.cuda.synchronize()
        if count:
            case.check(out, count, i & 1)
        assert torch.isnan(out[count:]).all(), (bucket, count)


def _core_program(core, payload_bytes: int, name: str):
    """An AOT program around a :class:`Fitq2A8Decode` core built outside the integration API (2 input slots)."""
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda

    from b12x.gemm.trellis_linear._fitq_a8_decode import a8d_scratch_bytes
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program

    class Pointers:
        @cute.jit
        def __call__(self, inputs: cute.Pointer, payload: cute.Pointer, scales: cute.Pointer, scratch: cute.Pointer,
                     output: cute.Pointer, rows: cutlass.Int32, rotation_id: cutlass.Int32,
                     cta_limit: cutlass.Int32, stream: cuda.CUstream):
            layout = cute.make_layout(1, stride=1)
            core(cute.make_tensor(inputs, layout), cute.make_tensor(payload, layout), cute.make_tensor(scales, layout),
                 cute.make_tensor(scratch, layout), cute.make_tensor(output, layout), rows, rotation_id, cta_limit,
                 stream, 2)

    return compile_program(
        Pointers(), name=name,
        operands=(Operand("inputs", torch.int64, "[2]"), Operand("payload", torch.uint8, f"[{payload_bytes}]"),
                  Operand("scales", torch.float16, f"[{core.k // 128}]"),
                  Operand("scratch", torch.uint8, f"[{a8d_scratch_bytes(core.max_rows, core.k, core.n)}]", "scratch"),
                  Operand("output", torch.float32, f"[rows,{core.n}]", "out")),
        scalars=tuple(Scalar(s) for s in ("rows", "rotation_id", "cta_limit")),
        key=(core.kind, core.k, core.n, core.input_units, core.routes))


def _run_rows(prog, case, k: int, n: int, rows_list):
    from b12x.gemm.trellis_linear._fitq_a8_decode import a8d_scratch_bytes

    scratch = torch.empty(a8d_scratch_bytes(64, k, n), dtype=torch.uint8, device="cuda")
    out = torch.empty((64, n), dtype=torch.float32, device="cuda")
    limit = torch.cuda.get_device_properties(0).multi_processor_count * 4
    for i, rows in enumerate(rows_list):
        out.fill_(float("nan"))
        prog.launch(case.inputs, case.payload, case.block_scales.cuda(), scratch, out, scalars=(rows, i & 1, limit))
        torch.cuda.synchronize()
        case.check(out, rows, i & 1)
        assert torch.isnan(out[rows:]).all(), rows


@pytest.mark.parametrize("code", OTHER)
def test_a8_decode_other_codes_bitwise(code: str):
    """fq2 .. fq3p5 have no dense payload yet; the kernel takes them planar and must match the reference too."""
    from b12x.gemm.trellis_linear._fitq_a8_decode import Fitq2A8Decode

    k, n = 2048, 1024
    case = _Case(np.random.default_rng(2), code, k, n, 1)
    core = Fitq2A8Decode(k, n, code)
    _run_rows(_core_program(core, case.payload.numel(), f"test_fitq_a8_decode_{code}"), case, k, n,
              (1, 5, 8, 9, 16, 31, 33, 48, 64))


@pytest.mark.parametrize("codebook", ("fitq_t4", "fitq_q4k6", "fitq_q3k5"))
@pytest.mark.parametrize("targets", ((4,) * 5, (8,) * 5, (32,) * 5))
@pytest.mark.parametrize("modes", ((None, None, None), (0, 99, None), (8, 99, None), (0, 1, True), (0, 1, False)))
def test_a8_decode_routes_same_bits(codebook: str, targets, modes):
    """The warps-per-CTA split (and so the cross-warp handoff) and the route mode (fused quantizer, quantizer kernel +
    N16 GEMM, shared-memory N64 split GEMM) never change the bits: every route matches the reference."""
    from b12x.gemm.trellis_linear._fitq_a8_decode import Fitq2A8Decode, a8d_routes

    k, n = 3072, 1024
    case = _Case(np.random.default_rng(5), ref.DENSE_CODE[codebook], k, n, 1)
    core = Fitq2A8Decode(k, n, codebook,
                         routes=a8d_routes(k, n, targets=targets, fused_tb=modes[0], smem_tb=modes[1],
                                           smem_serial=modes[2]))
    _run_rows(_core_program(core, case.payload.numel(), "test_fitq_a8_decode_routes"), case, k, n,
              (1, 8, 9, 17, 33, 49, 64))


@pytest.mark.parametrize("codebook", ("fitq_t4", "fitq_q4k6"))
@pytest.mark.parametrize("k", (16384, 22528))
def test_a8_decode_large_k_bitwise(codebook: str, k: int):
    """The engine's largest dense K (GLM Flash o_proj 16384, NemoChonk FFN down 22528): the 48/64-row routes keep
    61-86 KB of split totals in shared memory (above the 48 KB default)."""
    from b12x.gemm.trellis_linear._fitq_a8_decode import Fitq2A8Decode

    n = 256
    case = _Case(np.random.default_rng(k), ref.DENSE_CODE[codebook], k, n, 1)
    core = Fitq2A8Decode(k, n, codebook)
    _run_rows(_core_program(core, case.payload.numel(), "test_fitq_a8_decode_large_k"), case, k, n,
              (1, 9, 17, 33, 49, 64))


@pytest.mark.parametrize("codebook", ("fitq_t4", "fitq_plain8"))
@pytest.mark.parametrize("k", (8192, 22528))
@pytest.mark.parametrize("modes", ((2, None, None), (0, 99, None), (0, 1, False), (0, 1, True)))
def test_a8_decode_large_k_routes(codebook: str, k: int, modes):
    """K 8192 (GLM Flash KDA o_proj) and 22528 (NemoChonk FFN down) on every route mode: fused up to 16 rows,
    quantizer kernel + N16 GEMM, cross-CTA and serial shared-memory N64 splits."""
    from b12x.gemm.trellis_linear._fitq_a8_decode import Fitq2A8Decode, a8d_routes

    n = 256
    case = _Case(np.random.default_rng(k + 7), ref.DENSE_CODE[codebook], k, n, 1)
    core = Fitq2A8Decode(k, n, codebook,
                         routes=a8d_routes(k, n, fused_tb=modes[0], smem_tb=modes[1], smem_serial=modes[2]))
    _run_rows(_core_program(core, case.payload.numel(), "test_fitq_a8_decode_large_k_routes"), case, k, n,
              (1, 8, 9, 16, 17, 33, 64))


@pytest.mark.parametrize("codebook", ("fitq_t4", "fitq_plain8", "fitq_q3k5"))
def test_a8_decode_n16_several_splits_per_warp(codebook: str):
    """N16 routes where one warp walks several K1024 splits at a small split count (K3072: spw = splits = 3, one warp
    per CTA; split 0's total in its shared-memory slot), as the serial override leaves planar codes after their
    shared-memory buckets are demoted: same bits as the reference at every bucket."""
    from b12x.gemm.trellis_linear._fitq_a8_decode import A8D_BUCKETS, A8D_QUANT, Fitq2A8Decode

    k, n = 3072, 1024
    case = _Case(np.random.default_rng(31), ref.DENSE_CODE[codebook], k, n, 1)
    routes = tuple((rows, (rows + 7) // 8, 1, 3, A8D_QUANT) for rows in A8D_BUCKETS)
    core = Fitq2A8Decode(k, n, codebook, routes=routes)
    _run_rows(_core_program(core, case.payload.numel(), "test_fitq_a8_decode_spw"), case, k, n,
              (1, 8, 9, 16, 17, 33, 49, 64))


@pytest.mark.parametrize("codebook", ("fitq_t4", "fitq_q4k6", "fitq_plain8"))
@pytest.mark.parametrize("k", (8192, 22528))
@pytest.mark.parametrize("modes", ((0, 99, None), (0, 1, False)))
@pytest.mark.parametrize("knobs", ((True, 2), (True, 3), (False, 1)))
def test_a8_decode_latency_knobs_same_bits(codebook: str, k: int, modes, knobs):
    """The RTX latency paths on both arches, forced: the N16 dynamic loop one block ahead (``dyn_pipe``; K22528 has
    24 blocks per warp; split codes peel the warp's last block, plain8 branches around its lookahead) and the
    shared-memory route's weight depth (``s_ahead``), on the N16 and cross-CTA shared-memory routes: same bits as the
    reference."""
    from b12x.gemm.trellis_linear._fitq_a8_decode import Fitq2A8Decode, a8d_routes

    n = 256
    case = _Case(np.random.default_rng(k + 11), ref.DENSE_CODE[codebook], k, n, 1)
    core = Fitq2A8Decode(k, n, codebook, dyn_pipe=knobs[0], s_ahead=knobs[1],
                         routes=a8d_routes(k, n, fused_tb=modes[0], smem_tb=modes[1], smem_serial=modes[2]))
    _run_rows(_core_program(core, case.payload.numel(), "test_fitq_a8_decode_knobs"), case, k, n,
              (1, 8, 9, 16, 17, 33, 64))


def _stage_program(core, name: str, ingress: bool):
    """The core's activation stage alone: the quantizer on rotated producer-order rows, or the INT8 ingress on
    normalized rows (rotation signs ``suh``)."""
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda

    from b12x.gemm.trellis_linear._fitq_a8_decode import a8d_scratch_bytes
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program

    k = core.k

    class Stage:
        @cute.jit
        def __call__(self, x: cute.Pointer, suh: cute.Pointer, inputs: cute.Pointer, scales: cute.Pointer,
                     scratch: cute.Pointer, rows: cutlass.Int32, stream: cuda.CUstream):
            one = cute.make_layout(1, stride=1)
            if cutlass.const_expr(ingress):
                core.launch_ingress(cute.make_tensor(x, cute.make_layout(core.max_rows * k)),
                                    cute.make_tensor(suh, cute.make_layout(k)),
                                    cute.make_tensor(scratch, one), rows, rows, stream)
            else:
                core.launch_quantize(cute.make_tensor(inputs, one), cute.make_tensor(scales, one),
                                     cute.make_tensor(scratch, one), rows, cutlass.Int32(0), rows, stream)

    return compile_program(Stage(), name=name, operands=(
        Operand("x", torch.bfloat16, f"[rows,{k}]"), Operand("suh", torch.float16, f"[{k}]"),
        Operand("inputs", torch.int64, "[1]"), Operand("scales", torch.float16, f"[{k // 128}]", "out"),
        Operand("scratch", torch.uint8, f"[{a8d_scratch_bytes(core.max_rows, k, core.n)}]", "scratch")),
        scalars=(Scalar("rows"),), key=(core.k, core.n, core.routes, ingress))


@pytest.mark.parametrize("k", (2048, 8192, 22528))
def test_a8_decode_ingress_matches_transform_quantizer(k: int):
    """The INT8 ingress (``trellis_input``'s rotation + the quantizer in one pass) writes exactly the scratch the
    quantizer writes from ``trellis_input``'s BF16 producer-order rows: INT8 words, block factors and ``S``'s chain
    values, at every engine row count. The GEMM reads only the scratch, so the bitwise contract carries over."""
    from b12x.gemm.trellis_linear._fitq_a8_decode import (
        Fitq2A8Decode,
        a8d_routes,
        a8d_rows_pad,
        a8d_scratch_layout,
    )
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_input_aot

    n = 256
    core = Fitq2A8Decode(k, n, "fitq_t4", routes=a8d_routes(k, n, fused_tb=0, smem_tb=99))
    tin = compile_trellis_input_aot(features=k, max_rows=64, output_dtype="bf16", fitq2_order=True)
    quant = _stage_program(core, "test_fitq_a8_decode_stage_q", False)
    ingr = _stage_program(core, "test_fitq_a8_decode_stage_i", True)
    gen = torch.Generator(device="cuda").manual_seed(k)
    x = (torch.randn((64, k), device="cuda", generator=gen) * 0.3).to(torch.bfloat16)
    x[3, 128:256] = 0  # a zero block: amax floor
    sign = torch.randint(0, 2, (k,), device="cuda", generator=gen) * 2 - 1
    suh = (sign * (0.5 + torch.rand(k, device="cuda", generator=gen) * 1.5)).to(torch.float16)
    rotated = torch.empty((64, k), dtype=torch.bfloat16, device="cuda")
    inputs = torch.tensor([rotated.data_ptr()], dtype=torch.int64, device="cuda")
    bs = torch.empty(k // 128, dtype=torch.float16, device="cuda")
    aq, asc, s_off, _, _, total = a8d_scratch_layout(64, k, n)
    sc_a = torch.empty(total, dtype=torch.uint8, device="cuda")
    sc_b = torch.empty_like(sc_a)
    nkb, rows_pad = k // 128, a8d_rows_pad(64)
    asc_bytes = nkb * rows_pad * 4
    for rows in range(1, 65):
        sc_a.fill_(0xA5)
        sc_b.fill_(0x5A)
        tin.launch(x, suh, rotated, bs, scalars=(rows, 4096))
        quant.launch(x, suh, inputs, bs, sc_a, scalars=(rows,))
        ingr.launch(x, suh, inputs, bs, sc_b, scalars=(rows,))
        torch.cuda.synchronize()
        assert torch.equal(sc_b[aq:aq + rows * k], sc_a[aq:aq + rows * k]), rows
        fa = sc_a[asc:asc + asc_bytes].view(torch.int32).view(nkb, rows_pad)[:, :rows]
        fb = sc_b[asc:asc + asc_bytes].view(torch.int32).view(nkb, rows_pad)[:, :rows]
        assert torch.equal(fb, fa), rows
        chains = min(32, nkb)
        ca = sc_a[s_off:s_off + 128 * rows].view(torch.int32).view(rows, 32)[:, :chains]
        cb = sc_b[s_off:s_off + 128 * rows].view(torch.int32).view(rows, 32)[:, :chains]
        assert torch.equal(cb, ca), rows


# (K, output widths of one shared input in launch order, the counter owner first where the group has it).
SHARED_INPUTS = (
    (2048, 8192, (8192, 4096)),           # Qwen4 qkv, z
    (2048, 8192, (8192, 512, 512, 640)),  # q, k, v, index_qk
    (2048, 8192, (512, 512)),             # shared gate, up: no owner in the group
    (4096, 2048, (2048,)),                # out_proj, o_proj
    (512, 2048, (2048,)),                 # shared down
    (8192, 512, (512, 5632)),             # an input step compiled for the narrower matrix
    (22528, 256, (256,)),
)


class _Matrix:
    """A random weight: today's two-launch program and its shared-input GEMM."""

    def __init__(self, rng, codebook: str, k: int, n: int, owner: bool):
        from b12x.gemm.trellis_linear._fitq_a8_decode import a8d_scratch_bytes
        from b12x.integration.cuteafd.trellis_linear import (
            compile_trellis_linear_a8_decode_aot,
            compile_trellis_linear_a8_decode_prequant_aot,
        )

        raw, _ = _tiles(rng, k * n // 256, ref.DENSE_CODE[codebook])
        srow = np.frombuffer(rng.uniform(0.25, 4.0, n).astype(np.float32).tobytes(), dtype=np.uint8)
        self.payload = torch.tensor(np.concatenate([np.frombuffer(raw, dtype=np.uint8), srow]), device="cuda")
        self.n, self.owner = n, owner
        g = dict(input_features=k, output_features=n, bits=ref.DENSE_BITS[codebook], codebook=codebook, max_rows=64)
        self.two_launch = compile_trellis_linear_a8_decode_aot(**g, rotation_count=1)
        self.prequant = compile_trellis_linear_a8_decode_prequant_aot(**g, counter_owner=owner)
        self.scratch = torch.empty(a8d_scratch_bytes(64, k, n), dtype=torch.uint8, device="cuda")


@pytest.mark.parametrize("codebook", ("fitq_t4", "fitq_q4k6", "fitq_plain8", "fitq_q3k5"))
@pytest.mark.parametrize("k", sorted({k for k, _, _ in SHARED_INPUTS}))
def test_a8_decode_shared_input_bitwise(codebook: str, k: int):
    """One input step, then every matrix that reads the input: the bits of today's ``trellis_input``, quantizer and
    GEMM per matrix, at rows 1..64 in the engine's launch order. The one scratch starts each pass as garbage (counters
    too) or as the last group left it; no host sync separates the launches of a group. A GEMM that is not the counter
    owner leaves every byte of the scratch alone. The scratch has the input step's size, also for a wider GEMM."""
    from b12x.gemm.trellis_linear._fitq_a8_decode import a8d_scratch_bytes
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_input_a8_decode_aot
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_input_aot

    groups = [(owner, widths) for features, owner, widths in SHARED_INPUTS if features == k]
    owner = groups[0][0]
    rng = np.random.default_rng(1111 + k)
    matrices = {n: _Matrix(rng, codebook, k, n, n == owner) for n in {n for _, widths in groups for n in widths}}
    tin = compile_trellis_input_aot(features=k, max_rows=64, output_dtype="bf16", fitq2_order=True)
    shared = compile_trellis_input_a8_decode_aot(input_features=k, output_features=owner, codebook=codebook, max_rows=64)
    limit = torch.cuda.get_device_properties(0).multi_processor_count * 4
    gen = torch.Generator(device="cuda").manual_seed(k)
    # One input and sign vector per group, so rows left by the group before are the wrong ones.
    xs, suhs = [], []
    for _ in groups:
        x = torch.randn((64, k), device="cuda", generator=gen) * torch.exp(torch.randn((64, 1), device="cuda", generator=gen))
        x[3, 128:256] = 0  # amax floor
        sign = torch.randint(0, 2, (k,), device="cuda", generator=gen) * 2 - 1
        xs.append(x.to(torch.bfloat16))
        suhs.append((sign * (0.5 + torch.rand(k, device="cuda", generator=gen) * 1.5)).to(torch.float16))
    rotated = torch.empty((64, k), dtype=torch.bfloat16, device="cuda")
    pointer = torch.tensor([rotated.data_ptr()], dtype=torch.int64, device="cuda")
    ones = torch.empty(k // 128, dtype=torch.float16, device="cuda")
    scratch_bytes = a8d_scratch_bytes(64, k, owner)
    guarded = torch.empty(scratch_bytes + (1 << 20), dtype=torch.uint8, device="cuda")
    scratch, guard = guarded[:scratch_bytes], guarded[scratch_bytes:]
    guard.fill_(0xA5)
    want = {n: torch.empty((64, n), device="cuda") for n in matrices}
    got = [[torch.empty((64, n), device="cuda") for n in widths] for _, widths in groups]
    for rows in range(1, 65):
        for garbage in (True, False):
            if garbage:
                scratch.random_(0, 256, generator=gen)
            for (_, widths), x, suh, outs in zip(groups, xs, suhs, got):
                shared.launch(x, suh, scratch, scalars=(rows, limit))
                for n, out in zip(widths, outs):
                    out.fill_(float("nan"))
                    matrices[n].prequant.launch(matrices[n].payload, scratch, out, scalars=(rows, limit))
        for (_, widths), x, suh, outs in zip(groups, xs, suhs, got):
            tin.launch(x, suh, rotated, ones, scalars=(rows, limit))
            for n, out in zip(widths, outs):
                m = matrices[n]
                m.two_launch.launch(pointer, m.payload, ones, m.scratch, want[n], scalars=(rows, 0, limit))
                assert torch.equal(out[:rows].view(torch.int32), want[n][:rows].view(torch.int32)), (rows, n)
                assert torch.isnan(out[rows:]).all(), (rows, n)
        for n, m in matrices.items():
            if not m.owner:
                shared.launch(xs[0], suhs[0], scratch, scalars=(rows, limit))
                before = scratch.clone()
                m.prequant.launch(m.payload, scratch, want[n], scalars=(rows, limit))
                assert torch.equal(scratch, before), (rows, n)
    assert bool((guard == 0xA5).all())


# (output widths of a stack, whether it owns the counters): Qwen4 gate|up and q|k|v|index_qk, and stacks with a matrix of
# a single N128 block at the start, in the middle and at the end.
STACKS = (((512, 512), False), ((8192, 512, 512, 640), True), ((128, 640), False), ((640, 128, 256, 128), True))


@pytest.mark.parametrize("codebook", ("fitq_t4", "fitq_q4k6", "fitq_plain8", "fitq_q3k5"))
@pytest.mark.parametrize("widths,owner", STACKS)
def test_a8_decode_stacked_bitwise(codebook: str, widths, owner: bool):
    """One launch of several matrices, each read through its own payload and signs, against their single programs on
    the same input step: F32 rows and BF16 output rows bit for bit at rows 1..64. Then the last N16 tile and the last
    row scale of one matrix at a time change: only that tile's 16 outputs and that one output may follow, so no tile
    reads the matrix next to its own. Payloads are separate allocations with guards behind the outputs. Captured graphs
    replay the launches' bits."""
    from b12x.gemm.trellis_linear._fitq_a8_decode import a8d_scratch_bytes
    from b12x.integration.cuteafd import trellis_linear as tl
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_output_aot, compile_trellis_output_stacked_aot

    k, n = 2048, sum(widths)
    rng = np.random.default_rng(1119 + n)
    payloads, svhs = [], []
    for w in widths:
        raw, _ = _tiles(rng, k * w // 256, ref.DENSE_CODE[codebook])
        srow = np.frombuffer(rng.uniform(0.25, 4.0, w).astype(np.float32).tobytes(), dtype=np.uint8)
        payloads.append(torch.tensor(np.concatenate([np.frombuffer(raw, dtype=np.uint8), srow]), device="cuda"))
        svhs.append(torch.tensor(rng.choice(np.float32([-1.0, 1.0]), w) * rng.uniform(0.5, 2.0, w), dtype=torch.float16,
                                 device="cuda"))
    wide = max(8192, n)
    shared = tl.compile_trellis_input_a8_decode_aot(input_features=k, output_features=wide, codebook=codebook, max_rows=64)
    step = tl.compile_trellis_input_a8_decode_aot(input_features=k, output_features=n, codebook=codebook, max_rows=64) \
        if owner else shared
    stacked = tl.compile_trellis_linear_a8_decode_stacked_aot(
        input_features=k, output_widths=widths, codebook=codebook, max_rows=64, counter_owner=owner)
    out_stacked = compile_trellis_output_stacked_aot(widths=widths)
    single = {w: (tl.compile_trellis_linear_a8_decode_prequant_aot(
        input_features=k, output_features=w, bits=ref.DENSE_BITS[codebook], codebook=codebook, max_rows=64),
        compile_trellis_output_aot(features=w, output_dtype="bf16", max_rows=4096)) for w in set(widths)}
    limit = torch.cuda.get_device_properties(0).multi_processor_count * 4
    gen = torch.Generator(device="cuda").manual_seed(n)
    x = torch.randn((64, k), device="cuda", generator=gen) * torch.exp(torch.randn((64, 1), device="cuda", generator=gen))
    x[3, 128:256] = 0
    x = x.to(torch.bfloat16)
    suh = (torch.randint(0, 2, (k,), device="cuda", generator=gen) * 2 - 1).to(torch.float16)
    scratch = torch.empty(a8d_scratch_bytes(64, k, wide), dtype=torch.uint8, device="cuda")
    acc = torch.empty(64 * n + 4096, device="cuda")
    out = torch.empty(64 * n + 4096, dtype=torch.bfloat16, device="cuda")

    def run(rows):
        scratch.random_(0, 256, generator=gen)
        acc.fill_(float("nan"))
        out.fill_(float("nan"))
        step.launch(x, suh, scratch, scalars=(rows, limit))
        stacked.launch(*payloads, scratch, acc, scalars=(rows, limit))
        out_stacked.launch(acc, *svhs, out, scalars=(rows, limit))
        assert torch.isnan(acc[rows * n:]).all() and torch.isnan(out[rows * n:]).all(), rows
        return acc[:rows * n].view(torch.int32).view(rows, n).clone(), out[:rows * n].view(torch.int16).view(rows, n).clone()

    for rows in range(1, 65):
        got_acc, got_out = run(rows)
        shared.launch(x, suh, scratch, scalars=(rows, limit))
        start = 0
        for w, payload, svh in zip(widths, payloads, svhs):
            a, o = torch.empty((rows, w), device="cuda"), torch.empty((rows, w), dtype=torch.bfloat16, device="cuda")
            single[w][0].launch(payload, scratch, a, scalars=(rows, limit))
            single[w][1].launch(a, svh, o, scalars=(rows, limit))
            assert torch.equal(got_acc[:, start:start + w], a.view(torch.int32)), (rows, w, start)
            assert torch.equal(got_out[:, start:start + w], o.view(torch.int16)), (rows, w, start)
            start += w

    # A captured graph replays the same bits whatever the scratch and the planes held before, also on new input rows.
    for rows in (1, 16, 33, 64):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step.launch(x, suh, scratch, scalars=(rows, limit))
            stacked.launch(*payloads, scratch, acc, scalars=(rows, limit))
            out_stacked.launch(acc, *svhs, out, scalars=(rows, limit))
        for _ in range(3):
            x.copy_(x.roll(1, 0))
            want = run(rows)
            for repeat in range(2):
                if repeat == 0:
                    scratch.random_(0, 256, generator=gen)
                acc.fill_(float("nan"))
                out.fill_(float("nan"))
                graph.replay()
                assert torch.equal(acc[:rows * n].view(torch.int32).view(rows, n), want[0]), (rows, repeat)
                assert torch.equal(out[:rows * n].view(torch.int16).view(rows, n), want[1]), (rows, repeat)

    tile = (payloads[0].numel() - 4 * widths[0]) // (k * widths[0] // 256)
    for rows in (1, 16, 32, 64):
        base, _ = run(rows)
        start = 0
        for w, payload in zip(widths, payloads):
            saved = payload.clone()
            # K16 stride of 8 tiles; the last tile of every K16 of the last N128 block is outputs w - 16 .. w - 1.
            tiles = payload[:k * w // 256 * tile].view(w // 128, k // 16, 8, tile)
            tiles[-1, :, 7] = tiles[-1, :, 7].flip(0).clone()
            changed = (run(rows)[0] != base).any(dim=0).nonzero()[:, 0]
            assert changed.numel() and changed.min() >= start + w - 16 and changed.max() < start + w, (rows, w, start)
            payload.copy_(saved)
            srow = payload[-4 * w:].view(torch.float32)
            srow[-1] *= 2
            changed = (run(rows)[0] != base).any(dim=0).nonzero()[:, 0]
            assert changed.tolist() == [start + w - 1], (rows, w, start)
            payload.copy_(saved)
            start += w


def test_a8_decode_stacked_refuses_bad_widths():
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_a8_decode_stacked_aot
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_output_stacked_aot

    for widths in ((512,), (512, 512, 512), (512, 64)):
        with pytest.raises(ValueError):
            compile_trellis_linear_a8_decode_stacked_aot(input_features=2048, output_widths=widths, codebook="fitq_q4k6")
        with pytest.raises(ValueError):
            compile_trellis_output_stacked_aot(widths=widths)
    with pytest.raises(ValueError):
        compile_trellis_output_stacked_aot(widths=(512, 512), max_rows=65)


@pytest.mark.parametrize("n", (4096, 512, 640))
def test_a8_decode_plain8_counter_route_matches_n16(n: int):
    """plain8 at 49..64 rows on SM120: the two-launch program takes the cross-CTA counter route, the shared-input GEMM
    the N16 route, and both give the reference's bits."""
    from b12x.gemm.trellis_linear._fitq_a8_decode import Fitq2A8Decode, a8d_scratch_bytes
    from b12x.integration.cuteafd.trellis_linear import (
        compile_trellis_linear_a8_decode_aot,
        compile_trellis_linear_a8_decode_prequant_aot,
    )

    k, codebook = 2048, "fitq_plain8"
    counted, n16 = (Fitq2A8Decode(k, n, codebook, counters=c) for c in (True, False))
    if counted.sm121:
        pytest.skip("GB10 has no counter route for plain8 K2048")
    assert counted.route_counts(counted.routes[-1]) and not n16.route_counts(n16.routes[-1])
    case = _Case(np.random.default_rng(n), "plain8", k, n, 1)
    g = dict(input_features=k, output_features=n, bits=8, codebook=codebook, max_rows=64)
    old = compile_trellis_linear_a8_decode_aot(**g, rotation_count=2)
    new = compile_trellis_linear_a8_decode_prequant_aot(**g)
    scratch = torch.empty(a8d_scratch_bytes(64, k, n), dtype=torch.uint8, device="cuda")
    limit = torch.cuda.get_device_properties(0).multi_processor_count * 4
    a, b = torch.empty((64, n), device="cuda"), torch.empty((64, n), device="cuda")
    for rows in range(49, 65):
        # The old program leaves its quantized activations in the scratch; the new GEMM reads them.
        old.launch(case.inputs, case.payload, case.block_scales.cuda(), scratch, a, scalars=(rows, rows & 1, limit))
        new.launch(case.payload, scratch, b, scalars=(rows, limit))
        torch.cuda.synchronize()
        case.check(a, rows, rows & 1)
        case.check(b, rows, rows & 1)


def test_a8_decode_division_tables_exhaustive():
    """The fused routes' table division equals div.rn for every amax the quantizer can see: max(|bf16|, floor) over
    all non-negative bf16 values (zero and subnormals give the floor) up to +inf."""
    import cutlass.cute as cute
    import cutlass.utils as cutlass_utils
    from cuda.bindings import driver as cuda
    from cutlass import Float32, Int32, Uint32
    from cutlass.cute.runtime import from_dlpack

    from b12x._lib.intrinsics import shared_ptr_to_u32
    from b12x.gemm.trellis_linear._fitq_a8 import _fmax_f32
    from b12x.gemm.trellis_linear._fitq_a8_decode import (
        A8D_AMAX_FLOOR,
        _div127_tables,
        _div_rn_f32,
        a8d_fill_div_tables,
    )

    count = 0x7F81

    class Storage:
        pass

    Storage.__annotations__ = {"smem": cute.struct.Align[cute.struct.MemRange[Uint32, 256], 16]}
    storage_t = cute.struct(Storage)

    @cute.kernel
    def probe_k(amax_in: cute.Tensor, out: cute.Tensor):
        tid = Int32(cute.arch.thread_idx()[0])
        blk = Int32(cute.arch.block_idx()[0])
        storage = cutlass_utils.SmemAllocator().allocate(storage_t)
        tab = shared_ptr_to_u32(storage.smem.data_ptr())
        a8d_fill_div_tables(tab, tid, 128)
        cute.arch.sync_threads()
        i = blk * Int32(128) + tid
        if i < Int32(count):
            amax = _fmax_f32(amax_in[i], Float32(A8D_AMAX_FLOOR))
            inv, s = _div127_tables(amax, tab)
            out[i * Int32(4)] = inv
            out[i * Int32(4) + Int32(1)] = s
            out[i * Int32(4) + Int32(2)] = _div_rn_f32(Float32(127.0), amax)
            out[i * Int32(4) + Int32(3)] = _div_rn_f32(amax, Float32(127.0))

    @cute.jit
    def probe(amax_in: cute.Tensor, out: cute.Tensor, stream):
        probe_k(amax_in, out).launch(grid=((count + 127) // 128, 1, 1), block=(128, 1, 1), stream=stream)

    amax = (torch.arange(count, dtype=torch.int32) << 16).view(torch.float32).cuda()
    out = torch.zeros(count * 4, dtype=torch.float32, device="cuda")
    av, ov = from_dlpack(amax), from_dlpack(out)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    cute.compile(probe, av, ov, stream)(av, ov, stream)
    got = out.cpu().view(torch.int32).reshape(count, 4)
    assert torch.equal(got[:, 0], got[:, 2]), int((got[:, 0] != got[:, 2]).sum())
    assert torch.equal(got[:, 1], got[:, 3]), int((got[:, 1] != got[:, 3]).sum())
