"""RHT_128 (block-128 randomized Walsh-Hadamard) transform: B0 sign/seed
parity, FP64 orthogonality oracle, bit-exact FP32 device emulation,
round-trip bounds, strided/in-place/Int64 addressing and CUDA graph replay."""

from __future__ import annotations

import math

import pytest
import torch

from b12x.attention._shared.rht128 import (
    RHT_LAYOUTS,
    RHT_SCALE,
    clear_rht128_caches,
    compile_rht128_transform,
    rht128_cache_size,
    rht128_fp32_emulate,
    rht128_reference,
    rht128_seed,
    rht128_sign_words,
    rht128_signs,
    rht128_transform,
)
from tests._reference.helpers import require_b12x

U32 = 2.0**-24  # FP32 unit roundoff
# Forward then inverse in FP32: each output is one exact-sign multiply plus a
# depth-7 add tree, so per element |x_hat - x| <= 16 u ||x_block||_1 to first
# order (8 u from each direction; see test_fp32_round_trip_bound).
ROUND_TRIP_FACTOR = 16.0


# =============================================================================
# B0 (#401) definition parity, CPU
# =============================================================================


def _b0_make_rht_signs(dim: int, seed: int) -> torch.Tensor:
    """Verbatim kv_quant_sim.make_rht_signs from the B0 golden simulation."""
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    bits = torch.randint(0, 2, (dim,), generator=g, dtype=torch.int64)
    return bits.to(torch.float32) * 2.0 - 1.0


def _b0_hadamard_128() -> torch.Tensor:
    """Verbatim kv_quant_sim.get_hadamard_128 (Sylvester, normalized), FP64."""
    h = torch.tensor([[1.0, 1.0], [1.0, -1.0]], dtype=torch.float64)
    for _ in range(6):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return h / math.sqrt(128.0)


def _b0_forward(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    xf = x.to(torch.float64) * signs.to(torch.float64)
    return (xf.reshape(-1, 128) @ _b0_hadamard_128()).reshape(x.shape)


def _b0_inverse(y: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    unrot = (y.to(torch.float64).reshape(-1, 128) @ _b0_hadamard_128()).reshape(y.shape)
    return unrot * signs.to(torch.float64)


def test_seed_schedule_matches_b0() -> None:
    assert rht128_seed(0, "k") == 40100
    assert rht128_seed(0, "v") == 40101
    assert rht128_seed(3, "k") == 40100 + 3 * 17
    assert rht128_seed(47, "v") == 40100 + 47 * 17 + 1
    with pytest.raises(ValueError):
        rht128_seed(0, "q")


@pytest.mark.parametrize("dim", [128, 256])
@pytest.mark.parametrize("seed", [401, 40100, 40101, 40100 + 17 * 23])
def test_signs_match_b0_and_are_deterministic(dim: int, seed: int) -> None:
    signs = rht128_signs(dim, seed)
    assert torch.equal(signs, _b0_make_rht_signs(dim, seed))
    assert torch.equal(signs, rht128_signs(dim, seed))
    assert signs.dtype == torch.float32 and signs.shape == (dim,)
    assert bool(((signs == 1) | (signs == -1)).all())


def test_sign_words_frozen() -> None:
    """Pins the device sign table for layer 0 K/V (guards Torch RNG drift)."""
    got = {
        (dim, seed): [w & 0xFFFFFFFF for w in rht128_sign_words(rht128_signs(dim, seed)).tolist()]
        for dim in (128, 256)
        for seed in (40100, 40101)
    }
    assert got == FROZEN_SIGN_WORDS


@pytest.mark.parametrize("dim", [128, 256])
def test_sign_words_round_trip(dim: int) -> None:
    signs = rht128_signs(dim, rht128_seed(5, "k"))
    words = rht128_sign_words(signs)
    assert words.dtype == torch.int32 and words.shape == (dim // 32,)
    unpacked = torch.tensor(
        [-1.0 if (int(words[i // 32]) >> (i % 32)) & 1 else 1.0 for i in range(dim)]
    )
    assert torch.equal(unpacked, signs)


@pytest.mark.parametrize("dim", [128, 256])
def test_reference_matches_b0_and_is_orthogonal(dim: int) -> None:
    torch.manual_seed(0)
    signs = rht128_signs(dim, rht128_seed(2, "k"))
    x = torch.randn(64, 4, dim, dtype=torch.float64)
    y = rht128_reference(x, signs)
    assert torch.allclose(y, _b0_forward(x, signs), rtol=0, atol=1e-12)
    assert torch.allclose(rht128_reference(y, signs, inverse=True), _b0_inverse(y, signs), rtol=0, atol=1e-12)
    # R as a matrix: rows of R are R applied to basis vectors (per block).
    eye = torch.eye(dim, dtype=torch.float64)
    r = rht128_reference(eye, signs).T  # column j = R e_j
    assert (r.T @ r - eye).abs().max().item() < 1e-14
    assert (rht128_reference(rht128_reference(x, signs), signs, inverse=True) - x).abs().max().item() < 1e-12
    q = torch.randn(64, 4, dim, dtype=torch.float64)
    dots = (q * x).sum(-1)
    assert torch.allclose((rht128_reference(q, signs) * y).sum(-1), dots, rtol=0, atol=1e-10)


@pytest.mark.parametrize("layout", RHT_LAYOUTS)
def test_fp32_emulation_tracks_fp64(layout: str) -> None:
    torch.manual_seed(1)
    signs = rht128_signs(256, 40100)
    x = torch.randn(256, 256, dtype=torch.float32)
    ref = rht128_reference(x, signs)
    emu = rht128_fp32_emulate(x, signs, layout=layout).to(torch.float64)
    l1 = x.to(torch.float64).abs().reshape(-1, 2, 128).sum(-1, keepdim=True)
    bound = 8.0 * U32 * RHT_SCALE * l1
    assert bool(((emu - ref).reshape(-1, 2, 128).abs() <= bound).all())


def test_rejects_non_multiple_of_128() -> None:
    for dim in (64, 192, 0):
        with pytest.raises(ValueError):
            rht128_signs(dim, 1)


# =============================================================================
# Device: oracle, reversibility, orthogonality
# =============================================================================


def _signs_and_words(dim: int, layer: int, role: str, device):
    signs = rht128_signs(dim, rht128_seed(layer, role))
    return signs, rht128_sign_words(signs).to(device)


def _emulate_out(x, signs, *, inverse, layout, out_dtype):
    return rht128_fp32_emulate(x, signs, inverse=inverse, layout=layout).to(out_dtype)


@pytest.mark.parametrize("dim", [128, 256])
@pytest.mark.parametrize("layout", RHT_LAYOUTS)
@pytest.mark.parametrize("in_dtype", [torch.bfloat16, torch.float32], ids=["in_bf16", "in_f32"])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32], ids=["out_bf16", "out_f32"])
@pytest.mark.parametrize("mode", ["forward", "inverse"])
def test_device_bit_exact_vs_emulation_and_fp64(dim, layout, in_dtype, out_dtype, mode) -> None:
    device = require_b12x()
    torch.manual_seed(dim + 7)
    signs, words = _signs_and_words(dim, 11, "k" if mode == "forward" else "v", device)
    tokens, heads = 37, 5
    x = (torch.randn(tokens, heads, dim, device=device) * 3.0).to(in_dtype)
    x[0, 0, :7] = 0.0
    x[1, 2, 128 % dim:] *= 1e-3
    out = torch.full((tokens, heads, dim), float("nan"), dtype=out_dtype, device=device)
    rht128_transform(x, out, words, mode=mode, layout=layout)
    torch.cuda.synchronize(device)
    inverse = mode == "inverse"
    expected = _emulate_out(x.cpu(), signs, inverse=inverse, layout=layout, out_dtype=out_dtype)
    assert torch.equal(out.cpu().view(torch.int16 if out_dtype == torch.bfloat16 else torch.int32),
                       expected.view(torch.int16 if out_dtype == torch.bfloat16 else torch.int32))
    ref = rht128_reference(x.cpu(), signs, inverse=inverse)
    l1 = x.cpu().to(torch.float64).abs().reshape(tokens, heads, -1, 128).sum(-1, keepdim=True)
    err = (out.cpu().to(torch.float64) - ref).reshape(tokens, heads, -1, 128).abs()
    tol = 8.0 * U32 * RHT_SCALE * l1
    if out_dtype == torch.bfloat16:
        tol = tol + ref.abs().reshape(tokens, heads, -1, 128) * 2.0**-8
    assert bool((err <= tol).all())


@pytest.mark.parametrize("dim", [128, 256])
@pytest.mark.parametrize("layout", RHT_LAYOUTS)
def test_fp32_round_trip_bound(dim, layout, capsys) -> None:
    device = require_b12x()
    torch.manual_seed(3)
    _, words = _signs_and_words(dim, 0, "k", device)
    x = torch.randn(4096, 2, dim, device=device) * torch.logspace(-3, 3, 4096, device=device)[:, None, None]
    y = torch.empty_like(x)
    back = torch.empty_like(x)
    rht128_transform(x, y, words, mode="forward", layout=layout)
    rht128_transform(y, back, words, mode="inverse", layout=layout)
    torch.cuda.synchronize(device)
    blocks = x.reshape(-1, 128).double()
    err = (back.reshape(-1, 128).double() - blocks).abs()
    l1 = blocks.abs().sum(-1, keepdim=True)
    l2 = blocks.norm(dim=-1, keepdim=True)
    assert bool((err <= ROUND_TRIP_FACTOR * U32 * l1).all())
    with capsys.disabled():
        print(f"\n[rht128] fp32 round trip D={dim} {layout}: max|err|/(u*||x||_2) = "
              f"{(err / (U32 * l2)).max().item():.3f}, max|err|/(u*||x||_1) = "
              f"{(err / (U32 * l1)).max().item():.4f} (bound {ROUND_TRIP_FACTOR})")


@pytest.mark.parametrize("dim", [128, 256])
def test_bf16_round_trip_bitwise(dim, capsys) -> None:
    """BF16 -> R (FP32 out) -> R^T -> BF16 recovers the input bits except
    where the FP32 round-trip error (<= 16 u ||x_block||_1) crosses a BF16
    rounding boundary; those elements are tiny relative to their block."""
    device = require_b12x()
    torch.manual_seed(4)
    _, words = _signs_and_words(dim, 1, "v", device)
    x = torch.randn(8192, 4, dim, device=device).to(torch.bfloat16)
    y = torch.empty(x.shape, dtype=torch.float32, device=device)
    back = torch.empty_like(x)
    rht128_transform(x, y, words, mode="forward")
    rht128_transform(y, back, words, mode="inverse")
    torch.cuda.synchronize(device)
    same = back.view(torch.int16) == x.view(torch.int16)
    frac = same.float().mean().item()
    xb = x.double().reshape(-1, 128)
    err = (back.double().reshape(-1, 128) - xb).abs()
    l1 = xb.abs().sum(-1, keepdim=True)
    allowed = ROUND_TRIP_FACTOR * U32 * l1 + xb.abs() * 2.0**-8
    rel_size = (xb.abs() / l1 * 128)[~same.reshape(-1, 128)]
    with capsys.disabled():
        print(f"\n[rht128] bf16 round trip D={dim}: bitwise {frac * 100:.4f}% of {x.numel()}; "
              f"mismatches have |x_i| <= {rel_size.max().item() if rel_size.numel() else 0:.2e} * mean|x|")
    assert bool((err <= allowed).all())
    assert frac >= 0.9999


@pytest.mark.parametrize("dim", [128, 256])
def test_device_orthogonality(dim, capsys) -> None:
    device = require_b12x()
    signs, words = _signs_and_words(dim, 9, "k", device)
    eye = torch.eye(dim, device=device)
    r_cols = torch.empty_like(eye)
    rht128_transform(eye, r_cols, words, mode="forward")
    rt_cols = torch.empty_like(eye)
    rht128_transform(eye, rt_cols, words, mode="inverse")
    torch.cuda.synchronize(device)
    r = r_cols.T.double().cpu()   # column j = R e_j
    rt = rt_cols.T.double().cpu()  # column j = R^T e_j
    eye64 = torch.eye(dim, dtype=torch.float64)
    orth = (r.T @ r - eye64).abs().max().item()
    transpose = (rt - r.T).abs().max().item()
    exact = (r - rht128_reference(eye64, signs).T).abs().max().item()
    with capsys.disabled():
        print(f"\n[rht128] orthogonality D={dim}: |R^T R - I|_inf={orth:.3e} "
              f"|R_inv - R^T|_inf={transpose:.3e} |R - R64|_inf={exact:.3e}")
    assert orth < 1e-6
    assert transpose == 0.0  # same +/-fl(1/sqrt(128)) entries
    assert exact < 1e-8
    # Inner products survive the rotation (Q.K invariance).
    torch.manual_seed(5)
    q = torch.randn(512, 8, dim, device=device)
    k = torch.randn(512, 8, dim, device=device)
    qr, kr = torch.empty_like(q), torch.empty_like(k)
    rht128_transform(q, qr, words)
    rht128_transform(k, kr, words)
    dots = (q.double() * k.double()).sum(-1)
    rot = (qr.double() * kr.double()).sum(-1)
    scale = q.double().norm(dim=-1) * k.double().norm(dim=-1)
    assert ((rot - dots).abs() / scale).max().item() < 1e-5


# =============================================================================
# Device: addressing, in place, identity, validation
# =============================================================================


def test_strided_q_in_packed_qkv_and_in_place() -> None:
    device = require_b12x()
    torch.manual_seed(6)
    signs, words = _signs_and_words(128, 2, "k", device)
    tokens, hq, hk, d = 19, 6, 2, 128
    qkv = torch.randn(tokens, (hq + 2 * hk) * d, device=device).to(torch.bfloat16)
    q = qkv[:, : hq * d].view(tokens, hq, d)
    k = qkv[:, hq * d: (hq + hk) * d].view(tokens, hk, d)
    expected_q = rht128_fp32_emulate(q.cpu(), signs).to(torch.bfloat16)
    expected_k = rht128_fp32_emulate(k.cpu(), signs).to(torch.bfloat16)
    untouched = qkv[:, (hq + hk) * d:].clone()
    rht128_transform(q, q, words)  # in place, token stride != heads * d
    k_out = torch.empty(tokens, hk, d, dtype=torch.float32, device=device)
    rht128_transform(k, k_out, words)
    torch.cuda.synchronize(device)
    assert torch.equal(q.cpu().view(torch.int16), expected_q.view(torch.int16))
    assert torch.equal(k_out.cpu().to(torch.bfloat16).view(torch.int16), expected_k.view(torch.int16))
    assert torch.equal(qkv[:, (hq + hk) * d:], untouched)
    # 2D [tokens, D] input
    flat = torch.randn(33, 256, device=device)
    flat_out = torch.empty_like(flat)
    signs256, words256 = _signs_and_words(256, 2, "v", device)
    rht128_transform(flat, flat_out, words256, mode="inverse")
    torch.cuda.synchronize(device)
    assert torch.equal(flat_out.cpu(), rht128_fp32_emulate(flat.cpu(), signs256, inverse=True))


def test_int64_offsets_past_2gib() -> None:
    """Tokens parked past the 2^31-byte line exercise Int64 address math."""
    device = require_b12x()
    signs, words = _signs_and_words(128, 0, "k", device)
    token_stride = (2**31 + 4096) // 2  # elements (BF16)
    pool = torch.zeros(token_stride * 2 + 128 * 2, dtype=torch.bfloat16, device=device)
    x = torch.as_strided(pool, (3, 1, 128), (token_stride, 128, 1))
    torch.manual_seed(7)
    vals = torch.randn(3, 1, 128, device=device).to(torch.bfloat16)
    x.copy_(vals)
    out = torch.empty(3, 1, 128, dtype=torch.float32, device=device)
    rht128_transform(x, out, words)
    torch.cuda.synchronize(device)
    assert torch.equal(out.cpu(), rht128_fp32_emulate(vals.cpu(), signs))
    del pool


def test_identity_mode_copies_bits() -> None:
    device = require_b12x()
    _, words = _signs_and_words(256, 0, "k", device)
    x = torch.randn(17, 3, 256, device=device).to(torch.bfloat16)
    out = torch.empty_like(x)
    rht128_transform(x, out, words, mode="identity")
    torch.cuda.synchronize(device)
    assert torch.equal(out.view(torch.int16), x.view(torch.int16))


def test_launcher_validation() -> None:
    device = require_b12x()
    _, words = _signs_and_words(128, 0, "k", device)
    x = torch.randn(4, 2, 128, device=device)
    with pytest.raises(ValueError):
        rht128_transform(torch.randn(4, 2, 192, device=device), torch.empty(4, 2, 192, device=device),
                         torch.zeros(6, dtype=torch.int32, device=device))
    with pytest.raises(ValueError):
        rht128_transform(x, torch.empty(4, 2, 256, device=device), words)
    with pytest.raises(ValueError):
        rht128_transform(x, torch.empty_like(x), words.to(torch.int64))
    with pytest.raises(ValueError):
        rht128_transform(x, torch.empty_like(x), words, mode="sideways")
    misaligned = torch.randn(4 * 2 * 128 + 1, device=device)[1:].view(4, 2, 128)
    with pytest.raises(ValueError):
        rht128_transform(misaligned, torch.empty_like(x), words)


@pytest.mark.parametrize("layout,offset_elems", [("contig4", 4), ("pairs64", 2), ("strided32", 1)])
def test_minimally_aligned_bf16_slices(layout: str, offset_elems: int) -> None:
    """Slices aligned only to the layout's vector width (8/4/2 B, not 16)."""
    device = require_b12x()
    signs, words = _signs_and_words(128, 3, "k", device)
    tokens, heads = 9, 2
    width = offset_elems + heads * 128 + 4  # row bytes stay a multiple of 8
    buf = torch.randn(tokens, width, device=device).to(torch.bfloat16)
    x = buf[:, offset_elems: offset_elems + heads * 128].view(tokens, heads, 128)
    assert x.data_ptr() % 16 != 0 and x.data_ptr() % (2 * offset_elems) == 0
    expected = rht128_fp32_emulate(x.cpu(), signs, layout=layout).to(torch.bfloat16)
    rest = buf[:, :offset_elems].clone()
    rht128_transform(x, x, words, layout=layout)
    torch.cuda.synchronize(device)
    assert torch.equal(x.cpu().view(torch.int16), expected.view(torch.int16))
    assert torch.equal(buf[:, :offset_elems], rest)


def test_zero_tokens_still_validates() -> None:
    device = require_b12x()
    _, words = _signs_and_words(128, 0, "k", device)
    x = torch.empty(0, 2, 128, device=device)
    out = torch.empty_like(x)
    assert rht128_transform(x, out, words) is out
    with pytest.raises(ValueError):
        rht128_transform(x, out, words, mode="sideways")
    with pytest.raises(ValueError):
        rht128_transform(x, out, words, layout="diagonal")
    with pytest.raises(ValueError):
        rht128_transform(x, torch.empty(0, 2, 256, device=device), words)
    with pytest.raises(ValueError):
        rht128_transform(x, out, words.to(torch.int64))
    with pytest.raises(TypeError):
        rht128_transform(x, out.to(torch.float16), words)
    with pytest.raises(ValueError):
        rht128_transform(x, torch.empty(0, 2, 128), words)


def test_launch_uses_tensor_device_context_and_stream(monkeypatch) -> None:
    """Device and stream come from x, not from the current device (TP ranks)."""
    import b12x.attention._shared.rht128 as rht

    device = require_b12x()
    _, words = _signs_and_words(128, 0, "k", device)
    x = torch.randn(5, 3, 128, device=device)
    out = torch.empty_like(x)
    entered, streams, launches = [], [], []
    real_device = torch.cuda.device
    real_stream = torch.cuda.current_stream
    real_run = rht.run_compiled

    class _Device:
        def __init__(self, dev):
            self.inner = real_device(dev)
            self.dev = torch.device(dev)

        def __enter__(self):
            entered.append(self.dev)
            return self.inner.__enter__()

        def __exit__(self, *exc):
            entered.pop()
            return self.inner.__exit__(*exc)

    def _stream(dev=None):
        streams.append(None if dev is None else torch.device(dev))
        return real_stream(dev)

    def _run(compiled, args):
        launches.append(list(entered))
        return real_run(compiled, args)

    monkeypatch.setattr(torch.cuda, "device", _Device)
    monkeypatch.setattr(torch.cuda, "current_stream", _stream)
    monkeypatch.setattr(rht, "run_compiled", _run)
    compile_rht128_transform(x, out, words)
    rht128_transform(x, out, words)
    torch.cuda.synchronize(device)
    assert launches == [[x.device]]
    assert streams and all(s == x.device for s in streams)


def test_second_gpu_while_first_is_current() -> None:
    require_b12x()
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    dev1 = torch.device("cuda:1")
    signs, words = _signs_and_words(128, 6, "k", dev1)
    x = torch.randn(11, 4, 128, device=dev1).to(torch.bfloat16)
    out = torch.empty_like(x)
    with torch.cuda.device(0):
        compile_rht128_transform(x, out, words)
        side = torch.cuda.Stream(dev1)
        with torch.cuda.stream(side):
            rht128_transform(x, out, words)
        side.synchronize()
    assert torch.equal(out.cpu().view(torch.int16),
                       rht128_fp32_emulate(x.cpu(), signs).to(torch.bfloat16).view(torch.int16))


# =============================================================================
# CUDA graphs and frozen kernel resolution
# =============================================================================


def test_cuda_graph_replay_matches_eager_and_reuses_compiled_kernel() -> None:
    device = require_b12x()
    clear_rht128_caches()
    signs, words = _signs_and_words(128, 4, "k", device)
    cap_tokens, heads = 64, 8
    x = torch.randn(cap_tokens, heads, 128, device=device).to(torch.bfloat16)
    y = torch.empty_like(x)

    bad = torch.cuda.CUDAGraph()
    with pytest.raises(RuntimeError, match="compile miss during CUDA graph capture"):
        with torch.cuda.graph(bad):
            rht128_transform(x, y, words)
    del bad

    compile_rht128_transform(x, y, words)
    torch.cuda.synchronize(device)
    assert rht128_cache_size() == 1
    graphs = []
    for live in (1, 7, 64):  # live token counts are launch scalars
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            rht128_transform(x[:live], y[:live], words)
        graphs.append((live, g))
    assert rht128_cache_size() == 1

    for step in range(3):
        torch.manual_seed(100 + step)
        x.copy_(torch.randn(cap_tokens, heads, 128, device=device).to(torch.bfloat16) * (step + 1))
        for live, g in graphs:
            y.fill_(float("nan"))
            g.replay()
            torch.cuda.synchronize(device)
            replayed = y.clone()
            eager = torch.full_like(y, float("nan"))
            rht128_transform(x[:live], eager[:live], words)
            torch.cuda.synchronize(device)
            assert torch.equal(replayed[:live].view(torch.int16), eager[:live].view(torch.int16))
            assert torch.equal(replayed[:live].cpu().view(torch.int16),
                               rht128_fp32_emulate(x[:live].cpu(), signs).to(torch.bfloat16).view(torch.int16))
            assert bool(replayed[live:].isnan().all())
    assert rht128_cache_size() == 1
    del graphs


FROZEN_SIGN_WORDS = {
    (128, 40100): [0x089DE167, 0x653266DA, 0xE5E84EEE, 0xEE2468C5],
    (128, 40101): [0x922769EF, 0xE1F64F82, 0xD07709ED, 0x8729F646],
    (256, 40100): [0x089DE167, 0x653266DA, 0xE5E84EEE, 0xEE2468C5,
                   0x1C3EC6B4, 0xD323BB48, 0xF98DB903, 0xCFAACF41],
    (256, 40101): [0x922769EF, 0xE1F64F82, 0xD07709ED, 0x8729F646,
                   0x6A5ECA13, 0x9E18E850, 0x13F5A4B6, 0xE07AD9C5],
}
