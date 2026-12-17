"""Repeat-under-load bit-for-bit determinism tests for V4.1 MUL1 dense prefill kernels (SM120).

Reproduces the TMA async-proxy WAR hazard class (#938 / #939): repeated HOT-L2 launches over
changing poisoned scratch and output buffers on a dedicated compute stream while a competing
CUDA stream executes concurrent SM Tensor-Core GEMM and L2/DRAM memory traffic.
"""
from __future__ import annotations

from dataclasses import dataclass

import pytest

from tests.conftest import require_b12x

REPEATS = 300
BATCH_SIZE = 10
LOAD_STEPS_PER_REPLAY = 20
GUARD_BYTES = 4096
GUARD_BYTE = 0xEE
TAIL_GUARD_ROWS = 4
POISON_BYTES = (0xA5, 0x5A, 0x3C, 0xC3, 0x7F, 0xFF, 0x81, 0x55, 0xAA, 0x69)
OUT_POISON_BYTES = (0xFF, 0x7F, 0xA5, 0x5A, 0x3C, 0xC3, 0x81, 0x69)


@dataclass(frozen=True)
class DenseCase:
    label: str
    k: int
    n: int
    bits: int
    side: int
    out_f32: bool
    rows: int
    check_oracle: bool = False


@dataclass(frozen=True)
class WoACase:
    label: str
    bits: int
    rows: int


# Plain dense V4.1 prefill coverage:
# - 1..127 rows across K3/K4/K5/K6, side=1/2, BF16/F32 (v41_prefill_a16 tile_mode=1)
# - wkv (5120x512, 4 output blocks) from 1 up to 3,008 rows
# - tile_mode=0 (prefill_256x128_sk) and unpacked BF16/F32 (v41_prefill_unpacked) on both 170 & 188 SMs
DENSE_CASES: tuple[DenseCase, ...] = (
    # wkv (4 output blocks): 1..127 boundary + #938 repro row counts (79, 112)
    DenseCase("wkv_r1", 5120, 512, 5, 1, False, 1),
    DenseCase("wkv_r64", 5120, 512, 5, 1, False, 64),
    DenseCase("wkv_r79", 5120, 512, 5, 1, False, 79, check_oracle=True),
    DenseCase("wkv_r112", 5120, 512, 5, 1, False, 112),
    DenseCase("wkv_r127", 5120, 512, 5, 1, False, 127),
    # wkv up to 3,008 rows
    DenseCase("wkv_r256", 5120, 512, 5, 1, False, 256),
    DenseCase("wkv_r512", 5120, 512, 5, 1, False, 512),
    DenseCase("wkv_r1024", 5120, 512, 5, 1, False, 1024),
    DenseCase("wkv_r2048", 5120, 512, 5, 1, False, 2048),
    DenseCase("wkv_r3008", 5120, 512, 5, 1, False, 3008, check_oracle=True),
    # Other 1..127-row plain projections across K3, K4, K5 (side 1 & 2), K6 (BF16 & F32)
    DenseCase("wq_a_r79", 5120, 1280, 5, 1, False, 79),
    DenseCase("wq_a_r127", 5120, 1280, 5, 1, False, 127),
    DenseCase("shared_down_tp2_r79", 1152, 5120, 5, 2, False, 79),
    DenseCase("mtp_k3_r79", 15360, 5120, 3, 1, False, 79),
    DenseCase("mtp_k4_r79", 15360, 5120, 4, 1, False, 79),
    DenseCase("q_proj_k6_r79", 1280, 4096, 6, 1, False, 79),
    DenseCase("head_tp2_k6_f32_r65", 5120, 64640, 6, 1, True, 65),
    # tile_mode=0 (256x128_sk) and v41_prefill_unpacked (BF16 + F32, side=1 + side=2)
    DenseCase("shared_down_mode0_r1280", 2304, 5120, 5, 1, False, 1280),
    DenseCase("shared_down_unpacked_r1024", 2304, 5120, 5, 1, False, 1024),
    DenseCase("shared_down_tp2_unpacked_r1024", 1152, 5120, 5, 2, False, 1024),
    DenseCase("q_proj_k6_f32_unpacked_r1024", 1280, 4096, 6, 1, True, 1024),
)

# wo_a coverage: TMA-B decode (2 CTAs/SM), prefill_a16 modes 0 & 1 + out_m_off, and unpacked 2048
WO_A_CASES: tuple[WoACase, ...] = (
    WoACase("wo_a_k5_r79_decode_tma", 5, 79),
    WoACase("wo_a_k5_r129_mode1", 5, 129),
    WoACase("wo_a_k5_r847_chunked", 5, 847),
    WoACase("wo_a_k3_r847_chunked", 3, 847),
    WoACase("wo_a_k4_r847_chunked", 4, 847),
    WoACase("wo_a_k5_r2048_unpacked", 5, 2048),
)


def test_determinism_case_matrix_covers_required_prefill_regimes_cpu():
    """CPU contract: case table exercises >= 300 repeats, 1..127 rows, wkv up to 3,008 rows,
    both retained tile modes (0 & 1, never 2), unpacked BF16/F32, side=2, and wo_a."""
    from b12x.gemm.trellis_linear import _v41_routes as routes

    assert REPEATS >= 300
    assert REPEATS % BATCH_SIZE == 0

    wkv_rows = [c.rows for c in DENSE_CASES if (c.k, c.n) == (5120, 512)]
    assert min(wkv_rows) == 1 and max(wkv_rows) == 3008
    assert any(1 <= r <= 127 for r in wkv_rows)
    assert any(c.side == 2 for c in DENSE_CASES)
    assert any(c.out_f32 for c in DENSE_CASES)

    for sms in (170, 188):
        seen_modes = set()
        seen_programs = set()
        for c in DENSE_CASES:
            for launch in routes.dense_launches(c.k, c.n, c.bits, c.side, c.rows, sms, c.out_f32):
                seen_programs.add(launch.program)
                if launch.program.startswith("v41_prefill_a16"):
                    assert launch.scalars[6] in (0, 1), (c, sms, launch)
                    seen_modes.add(launch.scalars[6])
        for c in WO_A_CASES:
            for launch in routes.wo_a_launches(c.bits, c.rows, sms):
                seen_programs.add(launch.program)
                if launch.program.startswith("v41_prefill_a16"):
                    assert launch.scalars[6] in (0, 1), (c, sms, launch)
                    seen_modes.add(launch.scalars[6])
        assert seen_modes == {0, 1}, f"sms={sms} only hit tile modes {seen_modes}"
        for expected in (
            "v41_h128_ingress_bf16",
            "v41_wo_a_ingress_bf16",
            "v41_staged_ingress",
            "v41_wo_a_staged_ingress",
            "v41_prefill_unpacked_bf16",
            "v41_prefill_unpacked_f32",
            "v41_prefill_a16_k3_s1_bf16",
            "v41_prefill_a16_k4_s1_bf16",
            "v41_prefill_a16_k5_s1_bf16",
            "v41_prefill_a16_k5_s2_bf16",
            "v41_prefill_a16_k6_s1_bf16",
            "v41_prefill_a16_k6_s1_f32",
            "v41_prefill_a16_k3_wo_a",
            "v41_prefill_a16_k4_wo_a",
            "v41_prefill_a16_k5_wo_a",
            "v41_wo_a_decode_k5_s8",
        ):
            assert expected in seen_programs, f"sms={sms} missing program {expected}"


class _ConcurrentLoad:
    """Captured competing SM Tensor-Core GEMM + L2/DRAM memory traffic on a dedicated stream."""

    def __init__(self):
        import torch

        self.stream = torch.cuda.Stream()
        gen = torch.Generator("cuda").manual_seed(938001)
        self._a = (torch.randn((256, 1024), device="cuda", generator=gen) * 0.05).bfloat16()
        self._b = (torch.randn((1024, 256), device="cuda", generator=gen) * 0.05).bfloat16()
        self._c = torch.empty((256, 256), device="cuda", dtype=torch.bfloat16)
        self._mem_src = torch.randn((8 * 1024 * 1024,), device="cuda", dtype=torch.float32, generator=gen)
        self._mem_dst = torch.empty_like(self._mem_src)

        with torch.cuda.stream(self.stream):
            for _ in range(3):
                torch.mm(self._a, self._b, out=self._c)
                self._mem_dst.copy_(self._mem_src)
                self._mem_dst.add_(0.001)
        torch.cuda.synchronize()

        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=self.stream):
            for _ in range(LOAD_STEPS_PER_REPLAY):
                torch.mm(self._a, self._b, out=self._c)
                self._mem_dst.copy_(self._mem_src)
                self._mem_dst.add_(0.001)
        torch.cuda.synchronize()

    def launch(self, start_event, replays: int = 1) -> None:
        import torch

        self.stream.wait_event(start_event)
        with torch.cuda.stream(self.stream):
            for _ in range(replays):
                self._graph.replay()

    def synchronize(self) -> None:
        self.stream.synchronize()


@pytest.fixture(scope="module")
def _v41_gpu_env():
    require_b12x()
    import torch

    from b12x.gemm.trellis_linear import (
        _v41_prefill_a16 as a16,
        _v41_prefill_unpacked as unpacked,
        _v41_wo_a as wo_a,
    )

    sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    programs = {}
    for prog in (
        a16.compile_v41_h128_ingress_bf16_aot(),
        a16.compile_v41_wo_a_ingress_bf16_aot(),
        unpacked.compile_v41_staged_ingress_aot(),
        unpacked.compile_v41_wo_a_staged_ingress_aot(),
        unpacked.compile_v41_prefill_unpacked_aot(False),
        unpacked.compile_v41_prefill_unpacked_aot(True),
        unpacked.compile_v41_mul1_unpack_aot(5, 1),
        unpacked.compile_v41_mul1_unpack_aot(5, 2),
        unpacked.compile_v41_mul1_unpack_aot(6, 1),
        a16.compile_v41_prefill_a16_aot(3, 1, False),
        a16.compile_v41_prefill_a16_aot(4, 1, False),
        a16.compile_v41_prefill_a16_aot(5, 1, False),
        a16.compile_v41_prefill_a16_aot(5, 2, False),
        a16.compile_v41_prefill_a16_aot(6, 1, False),
        a16.compile_v41_prefill_a16_aot(6, 1, True),
        a16.compile_v41_prefill_a16_aot(3, 1, False, wo_a_mode=True),
        a16.compile_v41_prefill_a16_aot(4, 1, False, wo_a_mode=True),
        a16.compile_v41_prefill_a16_aot(5, 1, False, wo_a_mode=True),
        wo_a.compile_v41_wo_a_decode_aot(5, splits=8),
    ):
        programs[prog.name] = prog

    compute_stream = torch.cuda.Stream()
    load = _ConcurrentLoad()
    return sms, programs, compute_stream, load


def _assert_300_repeats_bit_identical(
    *,
    label: str,
    rows: int,
    n_out: int,
    out_dtype,
    launches,
    programs: dict,
    tensors: dict,
    slice_payloads: list | None,
    sms: int,
    compute_stream,
    load: _ConcurrentLoad,
    oracle_ref=None,
) -> None:
    """Run 1 clean reference pass then 300 back-to-back poisoned-scratch passes under concurrent
    SM/memory load, asserting 0/300 bit-for-bit mismatches, clean counters, and intact guards."""
    import cuda.bindings.driver as cuda
    import torch

    from b12x.gemm.trellis_linear import _v41_routes as routes

    cu_stream = cuda.CUstream(compute_stream.cuda_stream)
    nbytes = max(routes.launch_scratch_bytes(launches), 256)
    backing = torch.full((nbytes + 2 * GUARD_BYTES,), GUARD_BYTE, dtype=torch.uint8, device="cuda")
    active_scratch = backing[GUARD_BYTES : GUARD_BYTES + nbytes]
    counter = torch.zeros((routes.counter_words(sms),), dtype=torch.int32, device="cuda")
    output = torch.full((rows + TAIL_GUARD_ROWS, n_out), float("nan"), dtype=out_dtype, device="cuda")
    active_out = output[:rows]
    active_out_u8 = active_out.view(torch.uint8)
    raw_dtype = torch.int32 if out_dtype == torch.float32 else torch.int16
    active_out_bits = active_out.view(raw_dtype)

    # Pre-resolve per-launch operand tuples so the inner repeat loop has zero dict/slice churn.
    prepared_launches = []
    for launch in launches:
        program = programs[launch.program]
        bound = {**tensors, "output": output, "counter": counter}
        if launch.slice is not None:
            assert slice_payloads is not None
            bound["payload"] = slice_payloads[launch.slice]
        for name, (at, size) in launch.scratch.items():
            bound[name] = backing[GUARD_BYTES + at : GUARD_BYTES + at + max(size, 1)]
        args = tuple(bound[o.name] for o in program.operands)
        prepared_launches.append((program, args, launch.scalars))

    def _enqueue_once(scratch_poison: int, out_poison: int) -> None:
        active_scratch.fill_(scratch_poison)
        active_out_u8.fill_(out_poison)
        for program, args, scalars in prepared_launches:
            program.launch(*args, scalars=scalars, stream=cu_stream)

    # 1. Clean isolated reference pass (no concurrent load).
    # Wait for default-stream tensor setup (inputs, output NaN guard fill, counter zeroing, oracle).
    compute_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(compute_stream):
        _enqueue_once(POISON_BYTES[0], OUT_POISON_BYTES[0])
    compute_stream.synchronize()

    assert not counter.any(), f"{label}: reference pass left non-zero Stream-K counters"
    assert (backing[:GUARD_BYTES] == GUARD_BYTE).all(), f"{label}: leading scratch guard corrupted"
    assert (backing[GUARD_BYTES + nbytes :] == GUARD_BYTE).all(), f"{label}: trailing scratch guard corrupted"
    assert torch.isnan(output[rows:]).all(), f"{label}: tail rows past rows={rows} written"
    assert torch.isfinite(active_out).all(), f"{label}: reference output contains NaN/Inf"
    assert float(active_out.float().abs().sum()) > 0.0, f"{label}: reference output is all zeros"
    if oracle_ref is not None:
        rel_err = float(
            torch.linalg.vector_norm(active_out.double() - oracle_ref) / torch.linalg.vector_norm(oracle_ref)
        )
        assert rel_err <= 0.003, f"{label}: FP64 oracle rel_err={rel_err:.6f} > 0.003"

    ref_bits = active_out_bits.clone()
    diff_mask = torch.empty_like(ref_bits, dtype=torch.bool)
    counter_nz = torch.empty_like(counter, dtype=torch.bool)
    mismatches = torch.zeros((REPEATS,), dtype=torch.int64, device="cuda")
    counter_dirty = torch.zeros((REPEATS,), dtype=torch.int64, device="cuda")
    start_event = torch.cuda.Event()
    load_replays = 2 if rows >= 1024 else 1

    # 2. 300 back-to-back poisoned-scratch passes overlapped with concurrent SM + L2/DRAM load.
    compute_stream.wait_stream(torch.cuda.current_stream())
    for batch_start in range(0, REPEATS, BATCH_SIZE):
        batch_end = min(REPEATS, batch_start + BATCH_SIZE)
        with torch.cuda.stream(compute_stream):
            start_event.record(compute_stream)
        load.launch(start_event, replays=load_replays)
        with torch.cuda.stream(compute_stream):
            for r in range(batch_start, batch_end):
                _enqueue_once(
                    POISON_BYTES[(r + 1) % len(POISON_BYTES)],
                    OUT_POISON_BYTES[(r + 1) % len(OUT_POISON_BYTES)],
                )
                torch.ne(active_out_bits, ref_bits, out=diff_mask)
                torch.sum(diff_mask.reshape(-1), dim=0, dtype=torch.int64, out=mismatches[r])
                torch.ne(counter, 0, out=counter_nz)
                torch.sum(counter_nz, dim=0, dtype=torch.int64, out=counter_dirty[r])
        compute_stream.synchronize()
        load.synchronize()

        assert (backing[:GUARD_BYTES] == GUARD_BYTE).all(), (
            f"{label}: leading scratch guard corrupted in repeats {batch_start}..{batch_end - 1}"
        )
        assert (backing[GUARD_BYTES + nbytes :] == GUARD_BYTE).all(), (
            f"{label}: trailing scratch guard corrupted in repeats {batch_start}..{batch_end - 1}"
        )
        assert torch.isnan(output[rows:]).all(), (
            f"{label}: tail output rows corrupted in repeats {batch_start}..{batch_end - 1}"
        )

    mismatch_list = mismatches.cpu().tolist()
    dirty_list = counter_dirty.cpu().tolist()
    bad_passes = [(i, cnt) for i, cnt in enumerate(mismatch_list) if cnt != 0]
    bad_counters = [(i, cnt) for i, cnt in enumerate(dirty_list) if cnt != 0]
    assert not bad_counters, (
        f"{label}: Stream-K counters left non-zero on {len(bad_counters)}/{REPEATS} passes "
        f"(first 5: {bad_counters[:5]})"
    )
    assert not bad_passes, (
        f"{label}: non-deterministic output under load on {len(bad_passes)}/{REPEATS} passes "
        f"(first 5 (repeat, diff_elems): {bad_passes[:5]}, "
        f"programs={[l.program for l in launches]})"
    )


def _wkv_fp64_oracle(x, suh, svh, payload_np, bits: int, k: int, n: int):
    """Exact FP64 oracle for a side=1 plain MUL1 projection with distinct per-block weights."""
    import torch

    from tests._reference.native_trellis import Reference

    ref_dec = Reference("mul1")
    unit_bytes = k * 128 * bits // 8
    blocks = n // 128
    units = []
    for b in range(blocks):
        chunk = payload_np[b * unit_bytes : (b + 1) * unit_bytes].tobytes()
        units.append(torch.tensor(ref_dec.decode_unit(chunk, bits, "gate", k), device="cuda").double())
    w = torch.cat(units, dim=1)  # [k, n]

    index = torch.arange(128, device="cuda")
    parity = sum((index[:, None] & index[None]) >> bit & 1 for bit in range(7)) & 1
    hadamard = (1 - 2 * parity).double() / (128**0.5)

    rows = x.shape[0]
    rot = (x.double() * suh.double()).reshape(rows, k // 128, 128) @ hadamard
    rot = rot.float().bfloat16().double().reshape(rows, k)
    y = (rot @ w).reshape(rows, blocks, 128) @ hadamard
    return y.reshape(rows, n) * svh.double()


@pytest.mark.requires_sm120(reason="V4.1 dense prefill programs ship on SM120")
@pytest.mark.parametrize("case", DENSE_CASES, ids=lambda c: c.label)
def test_v41_dense_prefill_determinism_under_load(case: DenseCase, _v41_gpu_env):
    """300 back-to-back poisoned-scratch passes under concurrent SM + L2/DRAM load are bit-identical."""
    import numpy as np
    import torch

    from b12x.gemm.trellis_linear import _v41_routes as routes

    sms, programs, compute_stream, load = _v41_gpu_env
    seed = 938_000 + case.rows * 31 + case.bits * 7 + case.side * 3 + int(case.out_f32)
    rng = np.random.default_rng(seed)
    gen = torch.Generator("cuda").manual_seed(seed)

    x = (torch.randn((case.rows, case.k), device="cuda", generator=gen) * 0.1).bfloat16()
    suh = (0.02 * (0.5 + torch.rand((case.k,), device="cuda", generator=gen))).half()
    svh = (0.02 * (0.5 + torch.rand((case.n,), device="cuda", generator=gen))).half()
    payload_np = rng.integers(0, 256, case.k * case.n * case.bits // 8, dtype=np.uint8)
    payload = torch.from_numpy(payload_np).to(device="cuda")

    launches = routes.dense_launches(case.k, case.n, case.bits, case.side, case.rows, sms, case.out_f32)
    for launch in launches:
        if launch.program.startswith("v41_prefill_a16"):
            assert launch.scalars[6] in (0, 1), launch

    oracle_ref = (
        _wkv_fp64_oracle(x, suh, svh, payload_np, case.bits, case.k, case.n)
        if case.check_oracle
        else None
    )
    _assert_300_repeats_bit_identical(
        label=case.label,
        rows=case.rows,
        n_out=case.n,
        out_dtype=torch.float32 if case.out_f32 else torch.bfloat16,
        launches=launches,
        programs=programs,
        tensors={"x": x, "payload": payload, "suh": suh, "svh": svh},
        slice_payloads=None,
        sms=sms,
        compute_stream=compute_stream,
        load=load,
        oracle_ref=oracle_ref,
    )


@pytest.mark.requires_sm120(reason="V4.1 wo_a prefill programs ship on SM120")
@pytest.mark.parametrize("case", WO_A_CASES, ids=lambda c: c.label)
def test_v41_wo_a_prefill_determinism_under_load(case: WoACase, _v41_gpu_env):
    """300 back-to-back poisoned-scratch passes of wo_a routes under concurrent SM + L2/DRAM load."""
    import numpy as np
    import torch

    from b12x.gemm.trellis_linear import _v41_routes as routes

    sms, programs, compute_stream, load = _v41_gpu_env
    seed = 938_500 + case.rows * 17 + case.bits * 13
    rng = np.random.default_rng(seed)
    gen = torch.Generator("cuda").manual_seed(seed)

    x = (torch.randn((case.rows, 32768), device="cuda", generator=gen) * 0.1).bfloat16()
    angle = torch.rand((case.rows, 32), device="cuda", generator=gen) * 6.28
    frequencies = torch.stack((angle.cos(), angle.sin()), -1).reshape(case.rows, 64)
    slice_bytes = routes.SLICE_K * routes.SLICE_N * case.bits // 8
    payloads = [torch.from_numpy(rng.integers(0, 256, slice_bytes, dtype=np.uint8)).to("cuda") for _ in range(8)]
    suh = (0.02 * (0.5 + torch.rand((8, routes.SLICE_K), device="cuda", generator=gen))).half()
    svh = (0.02 * (0.5 + torch.rand((8, routes.SLICE_N), device="cuda", generator=gen))).half()
    ptr_table = lambda rows: torch.tensor([row.data_ptr() for row in rows], dtype=torch.int64, device="cuda")

    launches = routes.wo_a_launches(case.bits, case.rows, sms)
    for launch in launches:
        if launch.program.startswith("v41_prefill_a16"):
            assert launch.scalars[6] in (0, 1), launch

    _assert_300_repeats_bit_identical(
        label=case.label,
        rows=case.rows,
        n_out=routes.SLICES * routes.SLICE_N,
        out_dtype=torch.bfloat16,
        launches=launches,
        programs=programs,
        tensors={
            "x": x,
            "frequencies": frequencies,
            "payload_ptrs": ptr_table(payloads),
            "suh_ptrs": ptr_table(suh),
            "svh_ptrs": ptr_table(svh),
        },
        slice_payloads=payloads,
        sms=sms,
        compute_stream=compute_stream,
        load=load,
    )


@pytest.mark.requires_sm120(reason="V4.1 dense prefill programs ship on SM120")
def test_v41_prefill_a16_removed_tile_mode_2_fails_closed_gpu(_v41_gpu_env):
    """Removed tile_mode=2 is rejected before launch via validate_scalars AND guarded in the
    compiled host wrapper so a direct raw call cannot corrupt memory or touch output."""
    import cutlass.cute as cute
    import torch

    from b12x._lib.utils import current_cuda_stream, make_ptr

    sms, programs, _, _ = _v41_gpu_env
    prog = programs["v41_prefill_a16_k5_s1_bf16"]
    rows, k, n = 79, 5120, 512
    rot = torch.zeros((rows, k), dtype=torch.bfloat16, device="cuda")
    payload = torch.zeros((k * n * 5 // 8,), dtype=torch.uint8, device="cuda")
    svh = torch.ones((n,), dtype=torch.float16, device="cuda")
    output = torch.full((rows, n), float("nan"), dtype=torch.bfloat16, device="cuda")
    partial = torch.full((256,), GUARD_BYTE, dtype=torch.uint8, device="cuda")
    counter = torch.zeros((sms,), dtype=torch.int32, device="cuda")
    bad_scalars = (rows, k, n, 0, sms, 4 * sms, 2, -4)

    with pytest.raises(ValueError, match="tile_mode"):
        prog.launch(rot, payload, svh, output, partial, counter, scalars=bad_scalars)
    torch.cuda.synchronize()
    assert torch.isnan(output).all()
    assert (partial == GUARD_BYTE).all()
    assert not counter.any()

    # Defense-in-depth: even bypassing validate_scalars, the compiled host wrapper refuses tile_mode=2.
    tensors = (rot, payload, svh, output, partial, counter)
    ptrs = [
        make_ptr(o.cute_dtype, int(t.data_ptr()), cute.AddressSpace.gmem, assumed_align=o.align)
        for o, t in zip(prog.operands, tensors)
    ]
    vals = [s.value(v) for s, v in zip(prog.scalars, bad_scalars)]
    prog.compiled(*ptrs, *vals, current_cuda_stream())
    torch.cuda.synchronize()
    assert torch.isnan(output).all()
    assert (partial == GUARD_BYTE).all()
    assert not counter.any()
