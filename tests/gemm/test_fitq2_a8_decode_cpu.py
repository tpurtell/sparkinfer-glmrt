"""CPU checks of the INT8 FITQ 2.0 decode reference (#1057): exact FMA rounding and agreement with the FP64 oracle."""
from fractions import Fraction

import numpy as np
import pytest
import torch

from tests._reference import fitq2_a8_decode as a8d
from tests._reference import fitq2_trellis as ref


def _fma_exact(a: np.float32, b: np.float32, c: np.float32) -> np.float32:
    exact = Fraction(float(a)) * Fraction(float(b)) + Fraction(float(c))
    lo = np.float32(float(exact))  # nearest float64, then a float32 neighbour
    cands = {lo, np.nextafter(lo, np.float32(np.inf)), np.nextafter(lo, np.float32(-np.inf))}
    best = min(cands, key=lambda v: (abs(Fraction(float(v)) - exact),
                                     int(np.array(v, dtype=np.float32).view(np.uint32)) & 1))
    return np.float32(best)


def test_fma32_rounds_once():
    rng = np.random.default_rng(1057)
    a = rng.standard_normal(4000).astype(np.float32)
    b = (rng.standard_normal(4000) * 1e3).astype(np.float32)
    c = (rng.standard_normal(4000) * 1e2).astype(np.float32)
    # Cases where a*b + c lands on a float32 midpoint in float64 but is not one exactly.
    a[:8] = np.float32(1.0)
    b[:8] = np.float32(2.0 ** -24)
    c[:8] = np.float32(1.0) + np.arange(8, dtype=np.float32) * np.float32(2.0 ** -23)
    # (1 + 2^-12)^2 = 1 + 2^-11 + 2^-24 is a float32 midpoint; +-2^-80 is lost in float64 but decides the rounding.
    a[8:16] = b[8:16] = np.float32(1.0 + 2.0 ** -12)
    c[8:16] = np.float32(2.0 ** -80) * np.float32([1, -1, 1, -1, 3, -3, 5, -5])
    a[16:20] = -a[8:12]
    got = a8d.fma32(a, b, c)
    want = np.array([_fma_exact(x, y, z) for x, y, z in zip(a, b, c)], dtype=np.float32)
    assert np.array_equal(got.view(np.uint32), want.view(np.uint32))


def test_fma32_subnormal_results():
    """Subnormal float32 results, exact or with a float64 residual, round like the exact value (spacing 2**-149)."""
    f = np.float32
    rows = [
        (2.0 ** -100, 2.0 ** -100, 2.0 ** -130),     # float64 sum 2**-130 with a residual; result exactly 2**-130
        (-(2.0 ** -100), 2.0 ** -100, 2.0 ** -130),
        (2.0 ** -100, 2.0 ** -100, -(2.0 ** -130)),
        (3 * 2.0 ** -75, 2.0 ** -75, 0.0),           # 3 * 2**-150: an exact subnormal midpoint, ties to even
        (5 * 2.0 ** -75, 2.0 ** -75, 0.0),           # 2.5 * 2**-149 ties to 2 * 2**-149
        (3 * 2.0 ** -75, 2.0 ** -75, 2.0 ** -149),
        (3 * 2.0 ** -75, -(2.0 ** -75), 2.0 ** -149),
        (2.0 ** -75, 2.0 ** -75, -(2.0 ** -126)),    # to the subnormal / normal boundary
        (2.0 ** -75, -(2.0 ** -75), 2.0 ** -126),
        (2.0 ** -60, 2.0 ** -100, 2.0 ** -149),      # product far below the spacing
        (2.0 ** -60, -(2.0 ** -100), 2.0 ** -149),
    ]
    a, b, c = (np.array(col, dtype=np.float32) for col in zip(*rows))
    rng = np.random.default_rng(31)
    a = np.concatenate([a, (rng.standard_normal(3000) * 2.0 ** -70).astype(f)])
    b = np.concatenate([b, (rng.standard_normal(3000) * 2.0 ** -70).astype(f)])
    c = np.concatenate([c, (rng.standard_normal(3000) * 2.0 ** -138).astype(f)])
    got = a8d.fma32(a, b, c)
    want = np.array([_fma_exact(x, y, z) for x, y, z in zip(a, b, c)], dtype=np.float32)
    assert np.array_equal(got.view(np.uint32), want.view(np.uint32))
    assert got[0] == f(2.0 ** -130) and got[3] == f(2.0 ** -148) and got[4] == f(2.0 ** -148)


@pytest.mark.parametrize("codebook", tuple(ref.DENSE_CODE))
@pytest.mark.parametrize("k,n,side", [(1152, 256, 1), (2048, 384, 2)])
def test_reference_matches_fp64_oracle(codebook, k, n, side):
    """The INT8 reference equals the FP64 product of its own quantised activations and the independent dense oracle's
    weights to FP32 accuracy (this pins the weight mapping, the wide-code offset and the centre term)."""
    rng = np.random.default_rng(31)
    code = ref.DENSE_CODE[codebook]
    _, q = ref.dense_tiles(rng, k * n // 256, codebook)
    srow = rng.uniform(0.25, 4.0, n).astype(np.float32)
    x = torch.randn(9, k).to(torch.bfloat16).float().numpy()
    scales = rng.choice(np.float32([0.5, 1.0, 2.0]), k // 128)
    y = a8d.forward(x, a8d.dense_q_matrix(a8d.s8_weights(q, code), k, n, side), srow, code, scales)
    a, s, _, _ = a8d.quantize(x, scales)
    xq = a.astype(np.float64) * np.repeat(s.astype(np.float64), 128, axis=1)
    frag = ref.dense_matrix(q, codebook, k, n, side).double().numpy()
    want = xq @ (frag * ref.engine_scale(torch.from_numpy(srow), code).double().numpy()[None, :])
    err = np.abs(y.astype(np.float64) - want).max() / np.abs(want).max()
    assert err < 2e-6, err


def test_a8_decode_shared_memory_bounds():
    """Every route a K/max_rows pair keeps fits the per-CTA shared-memory limit, or construction refuses it; the dense
    FITQ matrices the engine uses (largest K: NemoChonk FFN down 22528, GLM Flash o_proj 16384, Qwen4 o_proj 4096)
    are accepted at max_rows 64 on both arches."""
    pytest.importorskip("cutlass")
    from b12x.gemm.trellis_linear._fitq_a8_decode import (A8D_SMEM_LIMIT, Fitq2A8Decode, a8d_route_smem_bytes,
                                                           a8d_routes)

    for k, n in ((22528, 5632), (16384, 4096), (12288, 4096), (11264, 5632), (8192, 5632), (4096, 2048)):
        for sm121 in (False, True):
            core = Fitq2A8Decode(k, n, "fitq_t4", routes=a8d_routes(k, n, sm121=sm121))
            assert len(core.routes) == 5
            assert all(a8d_route_smem_bytes(core.splits, tb, b, core.nkb, mode=mode) <= A8D_SMEM_LIMIT
                       for _, tb, b, _, mode in core.routes)
            assert all(core.route_warps(r) <= 8 or r[2] > 1 for r in core.routes)
    # N16 routes keep every split total in shared memory: K32768 at 64 rows does not fit; the shared-memory route
    # (the default from 17 rows) does.
    with pytest.raises(ValueError, match="shared memory"):
        Fitq2A8Decode(32768, 1024, "fitq_t4", max_rows=64, routes=a8d_routes(32768, 1024, smem_tb=99))
    Fitq2A8Decode(32768, 1024, "fitq_t4", max_rows=48, routes=a8d_routes(32768, 1024, smem_tb=99))
    Fitq2A8Decode(32768, 1024, "fitq_t4", max_rows=64, routes=a8d_routes(32768, 1024))
    with pytest.raises(ValueError, match="K <= 32768"):
        Fitq2A8Decode(33792, 1024, "fitq_t4", routes=a8d_routes(33792, 1024))


@pytest.mark.parametrize("codebook", ("fitq_q3k5", "fitq_q3k4p5", "fitq_t4", "fitq_plain8"))
def test_a8_decode_route_shared_memory_covers_split_slots(codebook):
    """Every accepted route's CTA shared memory holds its split slots: splits - 1 totals, plus split 0's when one
    warp walks several splits. Planar codes' demoted shared-memory buckets take the usual N16 spw (a serial
    override must not leave spw = splits behind)."""
    from b12x.gemm.trellis_linear._fitq_a8_decode import (
        A8D_MAX_WARPS,
        Fitq2A8Decode,
        a8d_route_smem_bytes,
        a8d_routes,
    )

    for k in (3072, 8192, 22528):
        n = 1024
        for modes in ((None, None, None), (0, 1, True), (0, 1, False), (0, 99, None)):
            routes = a8d_routes(k, n, fused_tb=modes[0], smem_tb=modes[1], smem_serial=modes[2])
            core = Fitq2A8Decode(k, n, codebook, max_rows=64, routes=routes)
            for _, tb_n, b_sub, spw, mode in core.routes:
                if mode == "s":
                    continue
                raw = core.splits * (8 - 8 // b_sub) if b_sub > 1 else 0
                slots = core.splits if spw > 1 else core.splits - 1
                assert a8d_route_smem_bytes(core.splits, tb_n, b_sub, mode=mode, spw=spw) >= (raw + slots) * tb_n * 512
                if not (core.split_code or core.plain8):
                    assert spw == (1 if b_sub > 1 else -(-core.splits // A8D_MAX_WARPS))


# Qwen4's INT8 decode matrices, one per route-table row.
SHARED_INPUT_SHAPES = ((2048, 8192), (2048, 4096), (2048, 512), (4096, 2048), (512, 2048))


def _ptx(tmp_path, launch, pointers: int, minor: int) -> str:
    """The PTX of a raw-pointer launch ``(pointers..., rows, cta_limit, stream)`` for one arch, compiled offline."""
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda
    from cutlass.cute.runtime import make_ptr

    args = [make_ptr(cutlass.Uint32, 16, cute.AddressSpace.gmem, assumed_align=16) for _ in range(pointers)]
    cute.compile(launch, *args, cutlass.Int32(1), cutlass.Int32(1), cuda.CUstream(0),
                 options=f"--keep-ptx --dump-dir={tmp_path} --gpu-arch=sm_12{minor}a")
    files = sorted(tmp_path.glob("*.ptx"))
    assert files, "expected --keep-ptx to write PTX"
    text = "\n".join(f.read_text() for f in files)
    for f in files:
        f.unlink()
    return text


@pytest.mark.parametrize("minor", (0, 1))
@pytest.mark.parametrize("codebook", ("fitq_t4", "fitq_q4k6", "fitq_plain8", "fitq_q3k5"))
def test_a8_decode_only_the_counter_owner_uses_counters(codebook, minor, tmp_path, monkeypatch):
    """The compiled code, not the route table: the arrival counters are the kernel's only atomics, and no program with
    ``counter_owner=False`` has one, at any bucket. The counter owners are the control."""
    pytest.importorskip("cutlass")
    from b12x.gemm.trellis_linear import _sm120_decode
    from b12x.integration.cuteafd import trellis_linear as api

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(_sm120_decode, "resolve_target_cc", lambda: (12, minor))

    def atomics(k: int, n: int, owner: bool) -> bool:
        g = api.geometry(k, n, bits=api.FITQ_BITS[codebook], codebook=codebook, rotation_count=1, max_rows=64,
                         input_dtype="bf16")
        ptx = _ptx(tmp_path, api._FitqA8DecodePrequantPointers(g, owner), 3, minor)
        assert ".entry" in ptx
        return "atom." in ptx

    assert not [shape for shape in SHARED_INPUT_SHAPES if atomics(*shape, False)]
    # RTX: every dense code at N 8192. GB10: K4096. fq5's planar form has no shared-memory route.
    assert atomics(*((2048, 8192) if minor == 0 else (4096, 2048)), True) == (codebook != "fitq_q3k5")


def test_a8_decode_prequant_scratch_fits_any_input_step(monkeypatch):
    """A GEMM that isn't the counter owner declares the activations only: the same bytes at every N, and never more
    than the narrowest input step of its K provides."""
    pytest.importorskip("cutlass")
    from b12x.gemm.trellis_linear._fitq_a8_decode import a8d_scratch_bytes
    from b12x.integration.cuteafd import trellis_linear as api

    monkeypatch.setattr(api, "compile_program", lambda *args, **program: program)

    def declared(program) -> int:
        operand = next(o for o in program["operands"] if o.name == "scratch")
        size = program["scratch"]["scratch"](64)
        assert operand.shape == f"[{size}]"
        return size

    k, codebook = 2048, "fitq_q4k6"
    step = declared(api.compile_trellis_input_a8_decode_aot(input_features=k, output_features=128, codebook=codebook))
    core = lambda n, owner: declared(api.compile_trellis_linear_a8_decode_prequant_aot(
        input_features=k, output_features=n, bits=api.FITQ_BITS[codebook], codebook=codebook, counter_owner=owner))
    assert len({core(n, False) for n in (128, 512, 8192)}) == 1
    assert core(8192, False) < step
    assert core(8192, True) == a8d_scratch_bytes(64, k, 8192)


def test_a8_decode_prequant_refuses_a_fused_route(tmp_path, monkeypatch):
    """A fused route quantizes its own input, which a GEMM after an input step doesn't have."""
    pytest.importorskip("cutlass")
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver as cuda

    from b12x.gemm.trellis_linear import _sm120_decode
    from b12x.gemm.trellis_linear._fitq_a8_decode import Fitq2A8Decode, a8d_routes

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(_sm120_decode, "resolve_target_cc", lambda: (12, 0))
    k, n = 2048, 512

    class Launch:
        def __init__(self, fused_tb: int):
            self.core = Fitq2A8Decode(k, n, "fitq_q4k6", max_rows=64, routes=a8d_routes(k, n, fused_tb=fused_tb))

        @cute.jit
        def __call__(self, payload: cute.Pointer, scratch: cute.Pointer, output: cute.Pointer, rows: cutlass.Int32,
                     cta_limit: cutlass.Int32, stream: cuda.CUstream):
            layout = cute.make_layout(1, stride=1)
            self.core.call_prequant(cute.make_tensor(payload, layout), cute.make_tensor(scratch, layout),
                                    cute.make_tensor(output, layout), rows, cta_limit, stream)

    with pytest.raises(ValueError, match="fused 8-row route"):
        _ptx(tmp_path, Launch(1), 3, 0)
    assert ".entry" in _ptx(tmp_path, Launch(0), 3, 0)


def test_a8_decode_stack_routes_change_only_the_measured_buckets():
    """A stack's own routes: RTX, 2 splits, up to 16 rows. GB10, other K and the shared-memory buckets keep the table,
    and the kernel accepts every route of both core stacks."""
    pytest.importorskip("cutlass")
    from b12x.gemm.trellis_linear._fitq_a8_decode import Fitq2A8Decode, a8d_routes, a8d_stack_routes

    for widths, b_subs in (((512, 512), (8, 8)), ((8192, 512, 512, 640), (2, 1))):
        n = sum(widths)
        table, stack = a8d_routes(2048, n, kind="fq6"), a8d_stack_routes(2048, n, kind="fq6")
        assert stack[2:] == table[2:]
        assert [(r[2], r[4]) for r in stack[:2]] == [(b, "q") for b in b_subs]
        assert a8d_stack_routes(2048, n, sm121=True, kind="fq6") == a8d_routes(2048, n, sm121=True, kind="fq6")
        assert a8d_stack_routes(4096, n, kind="fq6") == a8d_routes(4096, n, kind="fq6")
        Fitq2A8Decode(2048, n, "fitq_q4k6", widths=widths, routes=stack)


@pytest.mark.parametrize("codebook", ("fitq_fq2", "fitq_q3k2p5", "fitq_fq3", "fitq_q2k3p5"))
def test_dense_planar_geometry(codebook):
    pytest.importorskip("cutlass")
    from b12x.gemm.trellis_linear import _fitq
    from b12x.gemm.trellis_linear._fitq_a8 import FitqPrefillA8
    from b12x.gemm.trellis_linear._fitq_a8_decode import Fitq2A8Decode
    from b12x.gemm.trellis_linear._fitq_linear import FitqTrellisLinear
    from b12x.integration.cuteafd.trellis_linear import geometry
    from b12x.moe._shared.trellis_codebooks import FITQ_CODES

    code = ref.DENSE_CODE[codebook]
    spec = ref.CODES[code]
    assert FITQ_CODES[ref.DENSE_BITS[codebook]] == codebook
    assert _fitq.FITQ_BITS[codebook] == ref.DENSE_BITS[codebook]
    k, n = 2048, 1024
    decode = Fitq2A8Decode(k, n, codebook)
    prefill = FitqPrefillA8(k, n, codebook)
    a16 = FitqTrellisLinear(geometry(k, n, codebook=codebook, bits=ref.DENSE_BITS[codebook], input_dtype="bf16"))
    assert a16.planar and a16.output_unit_bits == prefill.output_unit_bits
    assert a16.row_scale_offset == prefill.row_scale_offset
    assert decode.kind == code and decode.centre == spec.centre
    assert decode.tile_bytes == prefill.tile_bytes == 4 * spec.words
    assert decode.row_scale_offset == prefill.row_scale_offset == k * n // 256 * 4 * spec.words
    assert _fitq.fitq_payload_bytes(k, n, codebook) == decode.row_scale_offset + 4 * n
    assert decode.unit_bits == spec.unit_bits
    assert ref.f32(prefill.output_unit_bits) == ref.f32(spec.unit_bits) / 2
    assert not prefill.row_bias
