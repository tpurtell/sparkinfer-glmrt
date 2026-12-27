"""The A16 oracle of FITQ 2.0 routed experts (used by the slot tests), and the routed native-lane decoders.

The oracle decodes every expert projection on the CPU with the independent
FITQ 2.0 reference (``tests._reference.fitq2_trellis``: planar U32 ``[C][F]``,
row-major tiles, exact integer fragments ``2q - 2*centre`` / ``q - 120`` and
FP32 row factor ``fp32(s_row) * unit / 2`` / ``fp32(s_row) * unit``). Its GEMMs
accumulate those fragments in Option-C MMA order, multiply each FP32 column by
its row factor and round to FP16, then run the same intermediate and output
rotations as the MCG/MUL1 oracle.
"""

from __future__ import annotations

from types import SimpleNamespace

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import Float32, Int32
import numpy as np
import pytest
import torch

from b12x._lib.intrinsics import f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32
from b12x.moe._shared.kernels.w4a16.mixed_trellis import fitq_row_scale_table
from tests._reference import fitq2_lowbit as lowref
from tests._reference import fitq2_trellis as ref2
from tests.moe.test_mul1_routed_experts import (
    _pack_half2_u32,
    _run_exact_fc2_rot_f32,
    _run_exact_had128_f32,
    _run_exact_inter_rot_act_f16,
    _sm12x_available,
)

CODES = {2020: "fitq_fq2", 2030: "fitq_fq3",
         10325: "fitq_q3k2p5", 10235: "fitq_q2k3p5", 10345: "fitq_q3k4p5", 1035: "fitq_q3k5",
         10355: "fitq_q3k5p5", 4: "fitq_t4", 1046: "fitq_q4k6"}
FITQ2_NAMES = {
    2020: "fq2", 10325: "fq2p5", 2030: "fq3", 10235: "fq3p5",
    4: "fq4", 10345: "fq4p5", 1035: "fq5", 10355: "fq5p5", 1046: "fq6",
}
# Codes below 2 bits (#1052): markers 20000 + 100K (FORMAT_2_DEV.md section 2), decoded by tests/_reference/fitq2_lowbit.py.
LOW_MARKERS = {20050: "fq0p5", 20075: "fq0p75", 20100: "fq1", 20125: "fq1p25", 20150: "fq1p5", 20175: "fq1p75"}
CODES.update({key: f"fitq_{name}" for key, name in LOW_MARKERS.items()})
FITQ2_NAMES.update(LOW_MARKERS)
pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120 or SM121 GPU")


def _ref(code2: str):
    """The CPU oracle of a FITQ 2.0 code: fitq2_lowbit below 2 bits, fitq2_trellis otherwise."""
    return lowref if code2 in lowref.CODES else ref2


class FitqProjection:
    """One FITQ 2.0 projection (planar U32 [C][F], row-major tiles) plus its CPU decode."""

    def __init__(self, k: int, n: int, bits: int, seed: int, device: torch.device, magnitude: bool = False,
                 srow_dtype=torch.float32):
        rng = np.random.default_rng(seed)
        code2 = FITQ2_NAMES[bits]
        ref = _ref(code2)
        spec = ref.CODES[code2]
        # Every bit pattern is a legal native planar tile.
        raw = rng.integers(-32768, 32768, size=(k // 16, n // 16, 2 * spec.words), dtype=np.int16)
        self.trellis = torch.from_numpy(raw).to(device)
        signs = rng.choice([-1.0, 1.0], k)
        # FITQp stores input-channel scales in suh: signs times unit-RMS magnitudes.
        suh = signs * rng.uniform(0.05, 3.0, k) if magnitude else signs
        self.suh = torch.from_numpy(suh.astype(np.float16)).to(device)
        self.svh = torch.from_numpy(rng.choice([-1.0, 1.0], n).astype(np.float16)).to(device)
        self.srow = torch.from_numpy(rng.uniform(0.25, 4.0, n)).to(device=device, dtype=srow_dtype)
        q = ref.decode_codes(raw.tobytes(), code2).reshape(k // 16, n // 16, 256)
        # untile(q) is [N, K]; transpose to [K, N] in natural k-order.
        self.fragments = ref.bf16_fragment(ref.untile(q), code2).T.contiguous().to(torch.float16)
        self.scale = ref.engine_scale(self.srow.cpu(), code2).to(device)


_GEMM_CACHE: dict[tuple[int, int, int, int], object] = {}


def _exact_gemm_f32(a_f16: torch.Tensor, b_f16: torch.Tensor, *, tile_k: int = 64) -> torch.Tensor:
    """The MCG/MUL1 oracle's m16n8k16 chain GEMM, returning FP32 sums."""
    m, k = a_f16.shape
    _, n = b_f16.shape
    chains = tile_k // 32
    rows = ((max(m, 1) + 7) // 8) * 8
    a_work = torch.zeros((rows, k), dtype=torch.float16, device=a_f16.device)
    a_work[:m].copy_(a_f16)
    b_work = b_f16.contiguous()
    c_work = torch.empty((rows, n), dtype=torch.float32, device=a_f16.device)
    a_flat, b_flat, c_flat = a_work.reshape(-1), b_work.reshape(-1), c_work.reshape(-1)
    key = (k, n, chains, rows)
    if key not in _GEMM_CACHE:
        k_iters = k // tile_k

        @cute.kernel
        def _gemm(a_t: cute.Tensor, b_t: cute.Tensor, c_t: cute.Tensor):
            lane, _, _ = cute.arch.thread_idx()
            m_blk, n_tile, _ = cute.arch.block_idx()
            r = Int32(2) * (lane % Int32(4))
            c = lane // Int32(4)
            m_row = m_blk * Int32(8) + c
            n_col0 = n_tile * Int32(16) + c
            n_col1 = n_col0 + Int32(8)
            acc = cute.make_rmem_tensor((chains, 4), Float32)
            for ch in cutlass.range_constexpr(chains):
                for j in cutlass.range_constexpr(4):
                    acc[ch, j] = Float32(0.0)
            for kt in range(k_iters):
                for ch in cutlass.range_constexpr(chains):
                    for sub in cutlass.range_constexpr(2):
                        k0 = Int32((kt * tile_k) + (ch * 32) + (sub * 16)) + r
                        k1, k2, k3 = k0 + Int32(1), k0 + Int32(8), k0 + Int32(9)
                        a0 = _pack_half2_u32(a_t, m_row * Int32(k) + k0, m_row * Int32(k) + k1)
                        a1 = _pack_half2_u32(a_t, m_row * Int32(k) + k2, m_row * Int32(k) + k3)
                        o0 = _pack_half2_u32(b_t, k0 * Int32(n) + n_col0, k1 * Int32(n) + n_col0)
                        o1 = _pack_half2_u32(b_t, k2 * Int32(n) + n_col0, k3 * Int32(n) + n_col0)
                        o2 = _pack_half2_u32(b_t, k0 * Int32(n) + n_col1, k1 * Int32(n) + n_col1)
                        o3 = _pack_half2_u32(b_t, k2 * Int32(n) + n_col1, k3 * Int32(n) + n_col1)
                        d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                            acc[ch, 0], acc[ch, 1], acc[ch, 2], acc[ch, 3], o0, o2, o1, o3, a0, a1)
                        acc[ch, 0] = d0
                        acc[ch, 1] = d1
                        acc[ch, 2] = d2
                        acc[ch, 3] = d3
            if cutlass.const_expr(chains == 4):
                s = [acc[0, j] + ((acc[1, j] + acc[3, j]) + acc[2, j]) for j in range(4)]
            else:
                s = [acc[0, j] + acc[1, j] for j in range(4)]
            out_r0 = m_blk * Int32(8) + Int32(2) * (lane % Int32(4))
            out_r1 = out_r0 + Int32(1)
            c_t[out_r0 * Int32(n) + n_col0] = s[0]
            c_t[out_r1 * Int32(n) + n_col0] = s[1]
            c_t[out_r0 * Int32(n) + n_col1] = s[2]
            c_t[out_r1 * Int32(n) + n_col1] = s[3]

        @cute.jit
        def _launch(a_t: cute.Tensor, b_t: cute.Tensor, c_t: cute.Tensor, stream):
            _gemm(a_t, b_t, c_t).launch(grid=(rows // 8, n // 16, 1), block=(32, 1, 1), stream=stream)

        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        _GEMM_CACHE[key] = cute.compile(
            _launch, from_dlpack(a_flat), from_dlpack(b_flat), from_dlpack(c_flat), stream)
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    _GEMM_CACHE[key](from_dlpack(a_flat), from_dlpack(b_flat), from_dlpack(c_flat), stream)
    return c_work[:m]


def _a16_permute(x: torch.Tensor) -> torch.Tensor:
    k = x.shape[-1]
    perm = (torch.arange(k // 16, device=x.device)[:, None] * 16
            + torch.tensor(ref2.A16_K_PERM, device=x.device)).flatten()
    return x[..., perm]


def _fitq_gemm(a_f16: torch.Tensor, proj: FitqProjection, tile_k: int) -> torch.Tensor:
    """FP16(acc * row factor): the kernel's FITQ 2.0 Option-C A16 store before output Hadamard."""
    a_perm = _a16_permute(a_f16)
    b_perm = ref2.a16_permute(proj.fragments.T).T.contiguous().to(a_f16.device)
    acc = _exact_gemm_f32(a_perm, b_perm, tile_k=tile_k)
    return (acc * proj.scale[None, :]).to(torch.float16)


def reference_fitq_routed_moe(x, topk_ids, topk_weights, gate, up, down, rotations, *,
                              activation, swiglu_limit, output_dtype, tile_k):
    m, hidden = x.shape
    top_k = topk_ids.shape[1]
    routes = torch.zeros((m, top_k, hidden), dtype=torch.float32, device=x.device)
    ids = topk_ids.cpu().numpy()
    for expert in sorted({int(e) for e in ids.reshape(-1) if int(e) >= 0}):
        where = np.argwhere(ids == expert)
        token = torch.from_numpy(where[:, 0]).to(x.device, torch.long)
        slot = torch.from_numpy(where[:, 1]).to(x.device, torch.long)
        x_e = x.index_select(0, token).to(torch.float16).to(torch.float32)
        rot_g = _run_exact_had128_f32(
            (x_e * rotations.gate_suh[expert].float()).half().float()).half()
        rot_u = _run_exact_had128_f32(
            (x_e * rotations.up_suh[expert].float()).half().float()).half()
        act = _run_exact_inter_rot_act_f16(
            _fitq_gemm(rot_g, gate[expert], tile_k), _fitq_gemm(rot_u, up[expert], tile_k),
            rotations.intermediate[expert], activation=activation, swiglu_limit=swiglu_limit)
        fc2 = _fitq_gemm(act, down[expert], tile_k)
        routes[token, slot] = _run_exact_fc2_rot_f32(fc2, rotations.down_svh[expert])
    acc = torch.zeros((m, hidden), dtype=torch.float32, device=x.device)
    for s in range(top_k):
        acc = torch.addcmul(acc, routes[:, s], topk_weights[:, s : s + 1].float())
    return acc.to(output_dtype)


GATE_TIERS, UP_TIERS, DOWN_TIERS = (0, 1, 0, 1), (1, 0, 0, 1), (0, 1, 1, 0)


def test_fitq_row_scale_table_is_the_raw_srow_planes():
    device = torch.device("cuda", torch.cuda.current_device())
    srow = torch.tensor([0.25, 1.0, 3.5, 2.0**-14], dtype=torch.float32)
    table = fitq_row_scale_table([srow, srow[:2]], device=device)
    assert table.dtype == torch.float32 and table.device == device
    assert torch.equal(table.cpu(), torch.cat([srow, srow[:2]]))
    assert fitq_row_scale_table([], device=device).numel() == 0
    with pytest.raises(ValueError, match="FP32"):
        fitq_row_scale_table([srow, srow.half()], device=device)


@pytest.mark.parametrize("marker", [10325, 10235, 10345, 1035])
def test_flat_a16_native_golden_fragments(marker):
    """Exact packed FP16 Option-C fragments for fractional/k5 codes against fitq2_trellis."""
    from b12x._lib.intrinsics import shared_ptr_to_u32
    from b12x.moe._shared.kernels.w4a16.fitq2_routed import (
        fitq2_codes_to_half2x4,
        fitq2_load_lane_codes_shared,
    )

    code = CODES[marker]
    code2 = FITQ2_NAMES[marker]
    width = ref2.CODES[code2].words
    rng = np.random.default_rng(922 + marker)
    tiles = [rng.integers(0, 2**32, size=width, dtype=np.uint64).astype("<u4") for _ in range(14)]
    tiles += [np.zeros(width, "<u4"), np.full(width, 0xFFFFFFFF, "<u4")]
    words_np = np.stack(tiles)
    q = ref2.decode_codes(words_np.tobytes(), code2)
    steps = q.reshape(16, 64, 4)[:, ref2.LANE_STEPS, :]
    expected = ref2.bf16_fragment(steps, code2).to(torch.float16).reshape(16, 32, 8)
    words = torch.from_numpy(words_np.astype(np.int64).astype(np.int32).reshape(-1)).cuda()
    out = torch.empty(16 * 128, dtype=torch.int32, device="cuda")

    @cute.kernel
    def decode(weights: cute.Tensor, output: cute.Tensor):
        lane = cute.arch.thread_idx()[0]
        tile = cute.arch.block_idx()[0]
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(Int32, cute.make_layout(width), byte_alignment=16)
        for i in range(lane, width, 32):
            buf[i] = weights[tile * Int32(width) + i]
        cute.arch.sync_threads()
        r0, r1 = fitq2_load_lane_codes_shared(shared_ptr_to_u32(buf.iterator), lane, code)
        pairs = fitq2_codes_to_half2x4(r0, r1, code)
        for j in cutlass.range_constexpr(4):
            output[tile * Int32(128) + lane * Int32(4) + Int32(j)] = Int32(pairs[j])

    @cute.jit
    def launch(weights: cute.Tensor, output: cute.Tensor, stream):
        decode(weights, output).launch(grid=(16, 1, 1), block=(32, 1, 1), stream=stream)

    launch(from_dlpack(words), from_dlpack(out), cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    assert torch.equal(out.view(torch.float16).cpu().reshape(16, 32, 8), expected)


@pytest.mark.parametrize("marker", [2020, 10325, 2030, 10235, 4, 10345, 1035, 1046])
def test_flat_a8_native_imma(marker):
    """The actual SM120 consumer, one K128 block with unit activation scales.

    The SM12x IMMA instruction and SMEM protocol can run on either chip.
    Check all coordinates, including both output halves and both N tiles,
    against the independent CPU decoder and an integer matrix multiply.
    """
    from cutlass import Uint32
    from b12x._lib.intrinsics import shared_ptr_to_u32
    from b12x.moe._shared.kernels.w4a16.fitq2_routed import fitq2_stage_routed_words
    from b12x.moe._shared.kernels.w4a16.fitq_ws_a8_sm120 import FitqMixedTrellisSM120WSA8Kernel
    from b12x.moe._shared.kernels.w4a16.mixed_trellis_ws import _mbar_init, _mbar_arrive, _fence_mbar_init

    code = CODES[marker]
    words = ref2.CODES[FITQ2_NAMES[marker]].words
    proj = FitqProjection(128, 32, marker, 923, torch.device("cpu"))
    x = torch.randint(-127, 128, (64, 128), generator=torch.Generator().manual_seed(923), dtype=torch.int8)
    expected = x.long() @ proj.fragments.long()
    # FITQ 2.0 Option C uses natural k-order: swizzle each row's 16-byte chunks by row number.
    packed = x.reshape(64, 8, 16)
    rows = torch.arange(64)[:, None]
    payload = packed[rows, (rows ^ torch.arange(8)) % 8].view(torch.int32).flatten()
    meta = torch.stack([torch.ones(64).view(torch.int32), x.sum(1).int()], dim=1)
    w_staged = fitq2_stage_routed_words(proj.trellis.view(torch.int32), code).contiguous().flatten()
    staged = torch.cat([payload, meta.flatten(), w_staged]).cuda()
    out = torch.empty(64 * 32, dtype=torch.float32, device="cuda")
    n = staged.numel()

    class Probe(FitqMixedTrellisSM120WSA8Kernel):
        def __init__(self):
            self.ws_codes = (code, code)
            self.ws_q = marker not in (4, 1046)
            self.ws_flat_t4 = marker == 4
            self.ws_bits = (marker, marker)
            self.ws_native = marker not in (2020, 2030, 4, 1046)
            self.ws_wide = marker == 1035
            self.ws_tile_words = (words, words)
            self.ws_n16 = 2
            self.ws_a_stages, self.ws_bc_stages = 1, 2
            self.ws_a_off, self.ws_a_payload_bytes = 0, 64 * 128
            self.ws_a_slot = self.ws_bc_off = 64 * 136
            self.ws_bc_slot = 8 * words * 4
            self.ws_bar_a_full, self.ws_bar_a_empty = n * 4, n * 4 + 8
            self.ws_bar_bc_full, self.ws_bar_bc_empty = n * 4 + 16, n * 4 + 32

        @cute.kernel
        def dot(self, src: cute.Tensor, dst: cute.Tensor):
            lane = cute.arch.thread_idx()[0]
            smem = cutlass.utils.SmemAllocator()
            buf = smem.allocate_tensor(Int32, cute.make_layout(n + 12), byte_alignment=16)
            base = shared_ptr_to_u32(buf.iterator)
            for i in range(lane, n, 32):
                buf[i] = src[i]
            if lane == Int32(0):
                for j in cutlass.range_constexpr(6):
                    _mbar_init(base + Int32(4 * n + 8 * j), Int32(32))
                _fence_mbar_init()
            cute.arch.sync_threads()
            _mbar_arrive(base + Int32(self.ws_bar_a_full))
            _mbar_arrive(base + Int32(self.ws_bar_bc_full))
            _mbar_arrive(base + Int32(self.ws_bar_bc_full + 8))
            acc = [cute.make_rmem_tensor((1,), Float32) for _ in range(64)]
            iacc = [cute.make_rmem_tensor((1,), Uint32) for _ in range(64)]
            for i in cutlass.range_constexpr(64):
                acc[i][0] = Float32(0.0)
            self._ws_kloop_q_a8(0, 4, 128, acc, iacc, base, lane, Int32(0), Int32(0))
            for i in cutlass.range_constexpr(64):
                row = Int32(i // 16 * 16 + (i // 2 % 2) * 8) + (lane >> Int32(2))
                col = Int32(i // 8 % 2 * 16 + (i % 2) * 2 + (i // 4 % 2)) + (lane & Int32(3)) * Int32(4)
                dst[row * Int32(32) + col] = acc[i][0]

        @cute.jit
        def __call__(self, src: cute.Tensor, dst: cute.Tensor, stream):
            self.dot(src, dst).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)

    Probe()(from_dlpack(staged), from_dlpack(out), cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    torch.testing.assert_close(out.cpu().reshape(64, 32), expected.float(), atol=0, rtol=0)


def test_flat_a8_prerotation_matches_pair_and_exact_sums():
    """Changing the quad assignment must leave every activation byte and scale unchanged."""
    from b12x.moe._shared.kernels.w4a16.fitq_ws_a8 import FitqMixedTrellisWSA8Kernel

    rows, hidden = 129, 2048

    class Rotation(FitqMixedTrellisWSA8Kernel):
        def __init__(self, flat):
            # Skips the driver build, so set every field the kernel reads:
            # gated gate/up planes, as in the (rows, 2, hidden) buffers below.
            self.driver = SimpleNamespace(activation_is_gated=True)
            self.hidden_size = hidden
            self.row_addresses = self.ws_needs_row_sum = False
            self.ws_flat_rotation = flat

        @cute.jit
        def __call__(self, x, data, meta, gate, up, stream):
            self.ws_token_prerotate_a8_kernel(x, data, meta, gate, up, Int32(rows)).launch(
                grid=(5, 1, 1), block=(256, 1, 1), stream=stream)

    rng = torch.Generator().manual_seed(923)
    x = torch.randn(rows, hidden, generator=rng).bfloat16().cuda()
    gate, up = [torch.randn(hidden, generator=rng).half().cuda() for _ in range(2)]

    def run(flat):
        data = torch.empty((rows, 2, hidden), dtype=torch.int8, device="cuda")
        meta = torch.empty((rows, 2, hidden // 128, 2), dtype=torch.int32, device="cuda")
        Rotation(flat)(*(from_dlpack(t.flatten()) for t in (x, data, meta, gate, up)),
                       cuda.CUstream(torch.cuda.current_stream().cuda_stream))
        return data, meta

    orig, pair = run(False)
    actual, flat = run(True)
    assert torch.equal(orig, actual)
    assert torch.equal(pair[..., 0], flat[..., 0])
    assert torch.equal(actual.reshape(rows, 2, -1, 128).sum(-1), flat[..., 1])
