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


@pytest.mark.parametrize("codebook", ["fitq_t4", "fitq_q4k6", "fitq_plain8", "fitq_q3k4p5", "fitq_q3k5", "fitq_q3k5p5"])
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
