"""Experimental FITQ Q codes (#751 format, #752 kernels) in the routed-expert kernels.

Four codes, taken from the tensor's ``fitq`` marker (the tier key): ``fitq_q2k2`` (1022),
``fitq_q2k3`` (1023), ``fitq_q3k2`` (1032) and ``fitq_q3k3`` (1033). The oracle is the one of
``test_fitq_routed_experts``: the CPU reference decodes every projection to the exact integer
fragments ``2q - 2*centre``, an ``m16n8k16`` chain GEMM accumulates them in the kernel's MMA order,
each FP32 column is multiplied by ``fp32(fitq_srow) * unit / 2`` and rounded to FP16.

``unit`` is runtime data of the bound tier (``bind_mixed_trellis(fitq_units=...)``, default the
``codes.json`` value), so one compiled kernel serves any unit.

With ``FITQ_Q_FORMAT_DIR`` set to the frozen format folder (``FORMAT.md``, ``codes.json``,
``golden.safetensors``), the golden cases build projections from the golden tiles and take their
fragments from the stored golden ``q``: no decoder of this repository is in that oracle.
"""

from __future__ import annotations

import functools
import json
import os
from dataclasses import replace
from pathlib import Path

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import Int32
import numpy as np
import pytest
import torch

from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    bind_mixed_trellis,
    compile_mixed_trellis,
    fitq_q_bound_row_scales,
    fitq_q_default_unit,
    make_mixed_trellis_buffers,
    run_bound_mixed_trellis,
)
from tests._reference import fitq_trellis as ref
from tests.moe import test_fitq_routed_experts as base
from tests.moe.test_mul1_routed_experts import _sm12x_available, assert_bitwise_equal

pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120 or SM121 GPU")

Q2 = (1022, 1023)
Q3 = (1032, 1033)
PAIRS = [Q2, Q3, (1033, 1022), (1023, 1032)]
PAIR_IDS = ["q2k2+q2k3", "q3k2+q3k3", "q3k3+q2k2", "q2k3+q3k2"]
FORMAT_DIR = os.environ.get("FITQ_Q_FORMAT_DIR")


@pytest.fixture(autouse=True)
def _codes_json(monkeypatch, tmp_path):
    """The engine holds no unit: binds without explicit units read the codes.json named by the
    environment. These tests name one with the frozen format's units (the reference decoder's)."""
    path = tmp_path / "codes.json"
    path.write_text(json.dumps(ref.q_codes_json()))
    monkeypatch.setenv("B12X_FITQ_CODES_JSON", str(path))


def _is_sm120() -> bool:
    return tuple(torch.cuda.get_device_capability(torch.cuda.current_device())) == (12, 0)


def _scale(proj, bits: int, unit: float):
    """The kernel's row factor for a non-default unit: fp32(srow) * (fp32(unit) / 2)."""
    half = torch.tensor(unit, dtype=torch.float32) * torch.tensor(0.5, dtype=torch.float32)
    return (proj.srow.to(torch.float32) * half.to(proj.srow.device)).to(proj.srow.device)


class _Golden:
    """Golden tiles of the frozen format folder, handed out in order per code."""

    def __init__(self):
        from safetensors.numpy import load_file

        self.data = load_file(str(Path(FORMAT_DIR) / "golden.safetensors"))
        self.codes = {c["code_id"]: c for c in json.loads((Path(FORMAT_DIR) / "codes.json").read_text())["codes"]}
        self.cursor: dict[int, int] = {}

    def tiles(self, bits: int, count: int):
        name = self.codes[bits]["name"]
        trellis = np.concatenate([self.data[f"{name}.{s}.trellis"] for s in ("random", "real.keep2048", "real.keep128")])
        q = np.concatenate([self.data[f"{name}.{s}.q"] for s in ("random", "real.keep2048", "real.keep128")])
        start = self.cursor.get(bits, 0)
        if start + count > len(trellis):
            return None
        self.cursor[bits] = start + count
        return trellis[start:start + count], q[start:start + count]


def _golden_projection_factory(golden: _Golden, used: list):
    plain = base.FitqProjection

    class GoldenProjection(plain):
        def __init__(self, k, n, bits, seed, device, magnitude=False):
            super().__init__(k, n, bits, seed, device, magnitude)
            got = golden.tiles(bits, (k // 16) * (n // 16))
            if got is None:
                return
            trellis, q = got
            code = golden.codes[bits]
            assert code["name"] == base.CODES[bits] and 2 * code["centre"] == 2 * ref.CENTRE[code["name"]]
            self.trellis = torch.from_numpy(np.ascontiguousarray(trellis).reshape(k // 16, n // 16, -1)).to(device)
            fragments = 2 * torch.from_numpy(q.astype(np.int64)) - int(2 * code["centre"])
            self.fragments = ref.tile_matrix(fragments).reshape(k // 16, n // 16, 16, 16).permute(
                0, 2, 1, 3).reshape(k, n).to(torch.float16)
            unit = torch.tensor(code["unit"], dtype=torch.float32)
            self.scale = (self.srow.cpu().to(torch.float32) * (unit * torch.tensor(0.5, dtype=torch.float32))).to(device)
            used.append((bits, k, n))

    return GoldenProjection


def _check(capacity, block_m, direct, ws, shape, bits, *, k4_decode=None, seed_salt=0, units=None,
           rows_list=None, golden_used=None, assign=None):
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    hidden, intermediate, tile_config = shape
    experts, top_k = 4, 2
    tiers, mapping, descriptor, rotations, gate, up, down, counts = base._tiered_fixture(
        hidden, intermediate, tile_config, "silu", device, seed=752_000 + capacity + block_m + seed_salt, bits=bits,
        assign=assign)
    slots = capacity * top_k if direct else max_packed_route_slots(capacity * top_k, block_m, experts)
    launch = compile_mixed_trellis(
        size_m=capacity, hidden_size=hidden, intermediate_size=intermediate,
        tier0_num_experts=counts[0][0], tier1_num_experts=counts[1][0], route_num_experts=experts, top_k=top_k,
        max_m_blocks=slots if direct else (slots + block_m - 1) // block_m,
        sms=int(props.multi_processor_count), max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=tile_config, tier0_bits=bits[0], tier1_bits=bits[1], trellis_codebook="fitq",
        moe_block_size=block_m, rotation_input_dtype="bf16", full_rotation_output_dtype="bf16",
        direct_topk_routes=direct, warp_specialized=ws is not None,
        ws_dynamic_tiles=ws == "dynamic", _k4_decode_override=k4_decode)
    assert launch.fitq_q_codes == tuple(base.CODES[b] for b in bits)
    assert (launch.tier0_bits, launch.tier1_bits) == tuple(int(ref.BITS[base.CODES[b]]) for b in bits)
    if units is not None:
        tier_of = assign or (base.GATE_TIERS, base.UP_TIERS, base.DOWN_TIERS)
        for projections, tier_ids in zip((gate, up, down), tier_of):
            for proj, tier in zip(projections, tier_ids):
                proj.scale = _scale(proj, bits[tier], units[tier])
    binding = bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, rotations, launch,
                                 gate_experts=(counts[0][1], counts[1][1]), up_experts=(counts[0][2], counts[1][2]),
                                 fitq_units=units)
    buffers = make_mixed_trellis_buffers(launch, device=device, sms=int(props.multi_processor_count))
    rng = torch.Generator(device="cpu").manual_seed(752 + capacity)
    x = (torch.randn((capacity, hidden), generator=rng) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(capacity)])
    weights = torch.softmax(torch.randn((capacity, top_k), generator=rng), dim=-1).to(device)
    ids = ids.to(device=device, dtype=torch.int32)
    first = None
    for rows in rows_list or sorted({1, min(3, capacity), min(capacity // 2 + 1, capacity), capacity}):
        buffers.output.fill_(float("nan"))
        actual = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], binding, buffers).clone()
        torch.cuda.synchronize(device)
        expected = base.reference_fitq_routed_moe(
            x[:rows], ids[:rows], weights[:rows], gate, up, down, rotations,
            activation="silu", swiglu_limit=None, output_dtype=torch.bfloat16, tile_k=tile_config[0])
        assert_bitwise_equal(actual, expected, f"fitq q {bits} m{capacity} b{block_m} rows{rows}")
        # spec == decode: row 0 of any live row count is the m = 1 result, bitwise.
        if first is None:
            first = actual[0].clone()
        assert torch.equal(actual[0], first), f"fitq q {bits} m{capacity} rows{rows}: row 0 differs from the first run"
    return launch


_COOP_CASES = [
    (8, 8, False, (256, 256, (64, 128, 64, 128))),      # decode, M8 store
    (16, 8, True, (256, 256, (64, 128, 64, 128))),      # direct decode routes
    (80, 8, False, (512, 512, (64, 256, 64, 256))),     # 256-wide N tiles
    (256, 16, False, (256, 256, (64, 128, 64, 128))),   # prefill, large-M store
    (512, 64, False, (512, 256, (64, 256, 64, 256))),   # prefill, 64-row blocks
    (16, 8, False, (2048, 512, (128, 128, 128, 128))),  # qwen4moe m16 decode, K128 (4 chains)
]


@pytest.mark.parametrize("bits", PAIRS, ids=PAIR_IDS)
@pytest.mark.parametrize(("capacity", "block_m", "direct", "shape"), _COOP_CASES)
def test_fitq_q_cooperative_bitwise_matches_oracle(capacity, block_m, direct, shape, bits):
    """Every Q code in the cooperative kernel (the fallback of every row count and device)."""
    _check(capacity, block_m, direct, None, shape, bits, k4_decode=False)


_DECODE_CASES = [
    (1, (256, 256, (64, 128, 64, 128))),      # m1 bucket
    (8, (256, 256, (64, 128, 64, 128))),      # persistent small-M
    (16, (512, 512, (64, 256, 64, 256))),     # 256-wide parent tiles
    (1, (2048, 512, (64, 256, 64, 256))),     # qwen4moe widths, m1 bucket
    (8, (2048, 512, (64, 256, 64, 256))),     # qwen4moe widths
    (32, (2048, 512, (64, 256, 64, 256))),    # qwen4moe widths, K64 two-chain
    (64, (2048, 512, (64, 256, 64, 256))),    # the m64 scored cell
    (80, (512, 512, (64, 256, 64, 256))),     # the decode cap
    (16, (2048, 512, (128, 128, 128, 128))),  # K128 four-chain
    (32, (2048, 512, (128, 128, 128, 128))),  # the m10..32 K128 selection
    (64, (2048, 512, (128, 128, 128, 128))),  # K128 at m64
]


@pytest.mark.parametrize("bits", PAIRS, ids=PAIR_IDS)
@pytest.mark.parametrize(("capacity", "shape"), _DECODE_CASES)
def test_fitq_q_decode_kernel_bitwise_matches_oracle(capacity, shape, bits, monkeypatch):
    """Every Q code in the SM120 narrow-tile decode kernel (cooperative elsewhere): bitwise at several
    live row counts of one compiled capacity, row 0 equal across them."""
    from b12x.moe._shared.kernels.w4a16 import mixed_trellis_syav_decode_sm120 as dec

    selected = []
    init = dec.W4A16MixedTrellisSM120SyAvDecode.__init__

    def recorder(self, *args, **kwargs):
        selected.append(type(self).__name__)
        init(self, *args, **kwargs)

    monkeypatch.setattr(dec.W4A16MixedTrellisSM120SyAvDecode, "__init__", recorder)
    rows = sorted({1, min(2, capacity), min(8, capacity), min(capacity // 2 + 1, capacity), capacity})
    _check(capacity, 8, False, None, shape, bits, seed_salt=17, rows_list=rows)
    assert selected == (["W4A16MixedTrellisSM120SyAvDecode"] if _is_sm120() else []), selected


_WS_CASES = [
    (256, 64, "static", (256, 256, (64, 128, 64, 128))),    # WS prefill
    (512, 64, "dynamic", (512, 512, (64, 256, 64, 256))),   # WS, dynamic claims
    (256, 32, "static", (512, 256, (64, 128, 64, 128))),    # WS, 32-row blocks
    (256, 16, "static", (256, 256, (64, 128, 64, 128))),    # WS, 16-row blocks
    (256, 32, "dynamic", (2048, 512, (64, 256, 64, 256))),  # qwen4moe m256 export (32-row blocks)
    (512, 64, "dynamic", (2048, 512, (64, 256, 64, 256))),  # qwen4moe tiles, 64-row blocks
]


@pytest.mark.parametrize("bits", PAIRS, ids=PAIR_IDS)
@pytest.mark.parametrize(("capacity", "block_m", "ws", "shape"), _WS_CASES)
def test_fitq_q_ws_a16_bitwise_matches_oracle(capacity, block_m, ws, shape, bits):
    """Every Q code in the warp-specialized A16 prefill kernel."""
    _check(capacity, block_m, False, ws, shape, bits, seed_salt=29,
           rows_list=sorted({1, 17, capacity // 2 + 1, capacity}))


@pytest.mark.skipif(not _is_sm120() if _sm12x_available() else True, reason="SM120 large prefill policy")
@pytest.mark.parametrize("bits", [Q2, Q3], ids=["q2", "q3"])
@pytest.mark.parametrize("capacity", [1024, 4096])
def test_fitq_q_ws_a16_large_prefill_bitwise_matches_oracle(capacity, bits):
    """The scored A16 prefill sizes at Qwen4 widths (m4096 takes the in-tile rotation and the wide FC1)."""
    _check(capacity, 64, False, "dynamic", (2048, 512, (64, 256, 64, 256)), bits, seed_salt=31,
           rows_list=[capacity - 3, capacity])


@pytest.mark.parametrize("bits", [Q2, Q3], ids=["q2", "q3"])
@pytest.mark.parametrize(
    ("capacity", "block_m", "ws", "shape", "k4_decode"),
    [
        (8, 8, None, (256, 256, (64, 128, 64, 128)), False),     # cooperative
        (8, 8, None, (256, 256, (64, 128, 64, 128)), None),      # decode kernel (SM120)
        (32, 8, None, (2048, 512, (128, 128, 128, 128)), None),  # decode kernel, K128
        (256, 64, "dynamic", (512, 512, (64, 256, 64, 256)), None),  # WS A16
    ],
)
def test_fitq_q_unit_is_runtime_data(capacity, block_m, ws, shape, k4_decode, bits):
    """Two units through one compiled kernel: the second bind reuses the launch (same compiled
    callable) and the output follows the new unit, bitwise."""
    launches = []
    for scale in (1.0, 1.371):
        units = tuple(float(np.float32(fitq_q_default_unit(base.CODES[b]) * scale * (1.0 + 0.11 * t)))
                      for t, b in enumerate(bits))
        launches.append(_check(capacity, block_m, False, ws, shape, bits, k4_decode=k4_decode, seed_salt=41,
                               units=units))
    assert launches[0].compiled is launches[1].compiled


def test_fitq_q_bound_row_scales_layout():
    device = torch.device("cuda", torch.cuda.current_device())
    srow = torch.tensor([0.25, 1.0, 3.5, 2.0**-14], dtype=torch.float16, device=device)
    unit = fitq_q_default_unit("fitq_q3k3")
    table = fitq_q_bound_row_scales(srow, unit)
    assert table.dtype == torch.float16 and table.is_contiguous() and table.data_ptr() % 16 == 0
    assert torch.equal(table, srow)
    header = table.as_strided((8,), (1,), table.storage_offset() - 8)
    assert float(header.view(torch.float32)[3]) == float(np.float32(unit) * np.float32(0.5))
    assert np.float32(unit).view(np.uint32) == ref.UNIT_BITS["fitq_q3k3"]
    with pytest.raises(ValueError, match="FP16"):
        fitq_q_bound_row_scales(srow.float(), unit)


_BASE = dict(size_m=64, hidden_size=512, intermediate_size=256, tier0_num_experts=2,
             tier1_num_experts=2, top_k=2, max_m_blocks=4, sms=48, max_shared_mem=101376,
             force_tile_config=(64, 128, 64, 128), trellis_codebook="fitq", moe_block_size=64)


@pytest.mark.parametrize(("bits", "option", "match"), [
    ((1022, 1032), {}, "differ in bits"),               # same width, two codes
    ((1022, 3), {}, "cannot be mixed"),                 # Q with a SyAv tier
    ((1022, 4), {}, "cannot be mixed"),                 # Q with t4
    (Q2, {"compact_weights": True}, "fitq"),
    (Q2, {"warp_specialized": True, "row_addresses": True}, "fitq"),
    ((1024, 1023), {}, "fitq"),                         # not a code id
])
def test_fitq_q_refuses_unsupported_variants(bits, option, match):
    with pytest.raises(ValueError, match=match):
        compile_mixed_trellis(**{**_BASE, "tier0_bits": bits[0], "tier1_bits": bits[1], **option})


@pytest.mark.skipif(FORMAT_DIR is None, reason="FITQ_Q_FORMAT_DIR (the frozen #751 format folder) is not set")
@pytest.mark.parametrize("bits", [Q2, Q3], ids=["q2", "q3"])
@pytest.mark.parametrize(
    ("capacity", "block_m", "ws", "k4_decode"),
    [
        (8, 8, None, False),        # cooperative
        (8, 8, None, None),         # decode kernel on SM120
        (256, 64, "static", None),  # WS A16
    ],
)
def test_fitq_q_golden_tiles_bitwise(capacity, block_m, ws, k4_decode, bits, monkeypatch):
    """Projections made of the golden tiles (the all-zero and all-ones tiles, 512 random tiles, the
    real-data tiles of both beam widths), fragments from the golden ``q``, units from ``codes.json``."""
    golden, used = _Golden(), []
    for b in bits:
        code = golden.codes[b]
        assert np.float32(code["unit"]) == np.float32(fitq_q_default_unit(code["name"]))
    monkeypatch.setattr(base, "FitqProjection", _golden_projection_factory(golden, used))
    _check(capacity, block_m, False, ws, (256, 256, (64, 128, 64, 128)), bits, k4_decode=k4_decode, seed_salt=53)
    assert {b for b, _, _ in used} == set(bits) and len(used) >= 4, used


# ---------------------------------------------------------------------------
# Lane decode: every decode variant against the reference and the golden codes
# ---------------------------------------------------------------------------

_LANE_VARIANTS = ["half", "half_seq", "codes", "codes_lean", "s8", "s8_lean"]


@pytest.mark.parametrize("variant", _LANE_VARIANTS)
@pytest.mark.parametrize("code_id", [1022, 1023, 1032, 1033])
def test_fitq_q_lane_decode_exact_fragments(code_id, variant):
    """One lane's two steps of every tile, for each decode the kernels use: the FP16 fragments
    (interleaved and sequential), the two-stage code words (hoisted and lean constants) and the INT8
    fragments. All are the exact integers ``2q - 2*centre``: the INT8 weight zero point is exactly zero
    and INT8 loses nothing on the weight side. Tiles: zero, ones, random and (with FITQ_Q_FORMAT_DIR)
    every golden tile, whose expected values come from the stored golden ``q``."""
    from b12x.gemm.trellis_linear._fitq import (
        fitq_q_codes_to_half2x4,
        fitq_q_lane_consts,
        fitq_q_lane_words,
        fitq_q_to_codes,
        fitq_q_to_half2x4,
        fitq_q_to_s8x4x2,
    )

    code = base.CODES[code_id]
    width = int(ref.TILE_WORDS[code])
    rng = np.random.default_rng(752)
    tiles = [rng.integers(0, 2**32, size=width, dtype=np.uint64).astype("<u4") for _ in range(62)]
    tiles += [np.zeros(width, "<u4"), np.full(width, 0xFFFFFFFF, "<u4")]
    golden_q = None
    if FORMAT_DIR is not None:
        from safetensors.numpy import load_file

        data = load_file(str(Path(FORMAT_DIR) / "golden.safetensors"))
        sets = ("random", "real.keep2048", "real.keep128")
        g_tiles = np.concatenate([np.ascontiguousarray(data[f"{code}.{s}.trellis"]).view("<u4").reshape(-1, width)
                                  for s in sets])
        golden_q = np.concatenate([data[f"{code}.{s}.q"] for s in sets]).astype(np.int64).reshape(-1, 256)
        tiles += list(g_tiles)
    words_np = np.stack(tiles)
    count = int(words_np.shape[0])
    centre2 = int(2 * ref.CENTRE[code])
    expected = ref.engine_fragments(words_np.tobytes(), code).reshape(count, 256)
    if golden_q is not None:
        assert torch.equal(expected[-golden_q.shape[0]:], torch.from_numpy(2 * golden_q - centre2))
    assert int(expected.abs().max()) <= centre2 <= 53

    device = torch.device("cuda", torch.cuda.current_device())
    words = torch.from_numpy(words_np.astype(np.int64).astype(np.int32).reshape(-1)).to(device)
    int8 = variant.startswith("s8")
    out = torch.zeros(count * (64 if int8 else 128), dtype=torch.int32, device=device)
    lean = variant.endswith("lean")

    @cute.kernel
    def _decode(w_t: cute.Tensor, o_t: cute.Tensor):
        lane, _, _ = cute.arch.thread_idx()
        tile, _, _ = cute.arch.block_idx()
        wp, wc, wf = fitq_q_lane_words(lane, code)
        first = tile * Int32(width)
        prev = cutlass.Uint32(w_t[first + wp])
        coarse = cutlass.Uint32(w_t[first + wc])
        fine = coarse
        if cutlass.const_expr(wf is not None):
            fine = cutlass.Uint32(w_t[first + wf])
        consts = fitq_q_lane_consts(lane, code, lean=lean)
        if cutlass.const_expr(int8):
            frags = fitq_q_to_s8x4x2(prev, coarse, fine, consts, code)
        elif cutlass.const_expr(variant.startswith("codes")):
            r0, r1 = fitq_q_to_codes(prev, coarse, fine, consts, code, not lean)
            frags = fitq_q_codes_to_half2x4(r0, r1, code)
        else:
            frags = fitq_q_to_half2x4(prev, coarse, fine, consts, code, variant == "half")
        for i in cutlass.range_constexpr(len(frags)):
            o_t[(tile * Int32(32) + lane) * Int32(len(frags)) + Int32(i)] = Int32(frags[i])

    @cute.jit
    def _launch(w_t: cute.Tensor, o_t: cute.Tensor, stream):
        _decode(w_t, o_t).launch(grid=(count, 1, 1), block=(32, 1, 1), stream=stream)

    _launch(from_dlpack(words), from_dlpack(out), cuda.CUstream(torch.cuda.current_stream().cuda_stream))
    torch.cuda.synchronize(device)
    got = out.view(torch.int8 if int8 else torch.float16).cpu().to(torch.int64).reshape(count, 256)
    assert torch.equal(got, expected), f"{code} {variant}"


# ---------------------------------------------------------------------------
# INT8 prefill
# ---------------------------------------------------------------------------

sm120_only = pytest.mark.skipif(not _is_sm120() if _sm12x_available() else True, reason="SM120 policies")


def _a8_metrics(got, want):
    got_f, ref_f = got.float().cpu(), want.float().cpu()
    rel_l2 = float(torch.linalg.norm(got_f - ref_f) / torch.linalg.norm(ref_f))
    cos = float(torch.nn.functional.cosine_similarity(got_f.flatten(), ref_f.flatten(), dim=0))
    scale_t = float(ref_f.std().clamp_min(1e-6))
    p = torch.softmax(ref_f / scale_t, dim=-1)
    q = torch.softmax(got_f / scale_t, dim=-1)
    kl = float((p * (torch.log(p.clamp_min(1e-12)) - torch.log(q.clamp_min(1e-12)))).sum(dim=-1).mean())
    return rel_l2, cos, kl


def _a8_pair(capacity, block_m, ws_dynamic, shape, bits, *, prerotate=None, units=None, seed=0, experts=4, top_k=2,
             assign=None, m128=None):
    """A16 and INT8 launches of one fixture, bound, with buffers and inputs. ``m128`` forces the SM120 M128
    INT8 kernels on or off (None: the kernel's own static choice). ``prerotate="shared"`` gives every
    expert one gate/up SUH and the INT8 kernel one input row per token (the Spark export)."""
    from b12x.moe._shared.kernels.w4a16.fitq_sm120_a8_m128 import sm120_m128_a8_override

    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    hidden, intermediate, tile_config = shape
    tiers, mapping, descriptor, rotations, gate, up, down, counts = base._tiered_fixture(
        hidden, intermediate, tile_config, "silu", device, seed=752_500 + hidden + block_m + seed, bits=bits,
        assign=assign)
    a8_rotations, a8_options = rotations, dict(ws_prerotate=prerotate)
    if prerotate == "shared":
        suh = rotations.gate_suh[:1].contiguous()
        every = suh.expand(rotations.gate_suh.shape).contiguous()  # an empty tier adds a slot
        rotations = replace(rotations, gate_suh=every, up_suh=every)
        a8_rotations = replace(rotations, gate_suh=suh, up_suh=suh)
        a8_options = dict(broadcast_suh=True, ws_shared_fc1_rotation=True)
    slots = max_packed_route_slots(capacity * top_k, block_m, experts)
    common = dict(
        size_m=capacity, hidden_size=hidden, intermediate_size=intermediate,
        tier0_num_experts=counts[0][0], tier1_num_experts=counts[1][0], route_num_experts=experts, top_k=top_k,
        max_m_blocks=(slots + block_m - 1) // block_m,
        sms=int(props.multi_processor_count), max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=tile_config, tier0_bits=bits[0], tier1_bits=bits[1], trellis_codebook="fitq",
        moe_block_size=block_m, rotation_input_dtype="bf16", full_rotation_output_dtype="bf16",
        direct_topk_routes=False, warp_specialized=True, ws_dynamic_tiles=ws_dynamic)
    with sm120_m128_a8_override(None if m128 is None else {"m128_fc1": m128, "m128_fc2": m128}):
        launches = (compile_mixed_trellis(**common, activations="a16"),
                    compile_mixed_trellis(**common, activations="a8", **a8_options))
    assert launches[1].fitq_ws_a8_fused_reduce and launches[1].fitq_q_codes == tuple(base.CODES[b] for b in bits)
    if units is not None:
        for projections, tier_ids in zip(
                (gate, up, down), assign or (base.GATE_TIERS, base.UP_TIERS, base.DOWN_TIERS)):
            for proj, tier in zip(projections, tier_ids):
                proj.scale = _scale(proj, bits[tier], units[tier])
    bound = [bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, rotation, launch,
                                gate_experts=(counts[0][1], counts[1][1]), up_experts=(counts[0][2], counts[1][2]),
                                fitq_units=units) for launch, rotation in zip(launches, (rotations, a8_rotations))]
    buffers = [make_mixed_trellis_buffers(launch, device=device, sms=int(props.multi_processor_count))
               for launch in launches]
    rng = torch.Generator(device="cpu").manual_seed(7521 + hidden + seed)
    x = (torch.randn((capacity, hidden), generator=rng) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(capacity)]).to(
        device=device, dtype=torch.int32)
    weights = torch.softmax(torch.randn((capacity, top_k), generator=rng), dim=-1).to(device)
    return launches, bound, buffers, (x, weights, ids), (gate, up, down, rotations)


_A8_CASES = [
    (256, 64, False, None, (256, 256, (64, 128, 64, 128))),
    (256, 64, True, None, (512, 512, (64, 256, 64, 256))),
    (256, 64, True, False, (512, 512, (64, 256, 64, 256))),   # in-tile INT8 producer
    (256, 64, True, None, (2048, 512, (64, 256, 64, 256))),   # qwen4moe widths
    (256, 32, False, None, (2048, 512, (64, 256, 64, 256))),  # qwen4moe m256 export (32-row blocks)
    (1024, 64, True, None, (2048, 512, (64, 256, 64, 256))),  # the cooperative INT8 FC2 (m >= 1024)
    # The Spark exports: one shared input row, at the widths of 1, 2 and 4 ranks.
    (256, 64, True, "shared", (2048, 512, (64, 256, 64, 256))),
    (1024, 64, True, "shared", (2048, 512, (64, 256, 64, 256))),
    (256, 64, True, "shared", (2048, 256, (64, 256, 64, 256))),
    (256, 64, True, "shared", (2048, 128, (64, 128, 64, 128))),
]


@pytest.mark.parametrize("bits", PAIRS, ids=PAIR_IDS)
@pytest.mark.parametrize(("capacity", "block_m", "ws_dynamic", "prerotate", "shape"), _A8_CASES)
def test_fitq_q_ws_a8_accuracy_and_graph_replay(capacity, block_m, ws_dynamic, prerotate, shape, bits):
    """Every Q code in the INT8 prefill kernels: within the shipped t4/t6 INT8 bounds of the A16 result
    (itself bitwise equal to the oracle), at several live row counts of one compiled capacity, with a
    non-default unit, and stable under CUDA graph replay with no allocation."""
    units = tuple(float(np.float32(fitq_q_default_unit(base.CODES[b]) * (1.0 + 0.07 * t))) for t, b in enumerate(bits))
    launches, bound, buffers, (x, weights, ids), (gate, up, down, rotations) = _a8_pair(
        capacity, block_m, ws_dynamic, shape, bits, prerotate=prerotate, units=units)
    device = x.device
    got = None
    for rows in (17, capacity // 2 + 2, capacity):
        for buf in buffers:
            buf.output.fill_(float("nan"))
        want = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], bound[0], buffers[0]).clone()
        got = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], bound[1], buffers[1]).clone()
        torch.cuda.synchronize(device)
        assert torch.isfinite(got).all()
        if rows == 17:
            expected = base.reference_fitq_routed_moe(
                x[:rows], ids[:rows], weights[:rows], gate, up, down, rotations,
                activation="silu", swiglu_limit=None, output_dtype=torch.bfloat16, tile_k=shape[2][0])
            assert_bitwise_equal(want, expected, f"fitq q a16 {bits} rows{rows}")
        rel_l2, cos, kl = _a8_metrics(got, want)
        label = f"fitq q a8 {bits} m{capacity} b{block_m} dyn={ws_dynamic} pre={prerotate} rows={rows}"
        assert rel_l2 < 2.5e-2, f"{label}: rel_l2={rel_l2}"
        assert cos > 0.9995, f"{label}: cos={cos}"
        assert kl < 5e-3, f"{label}: kl={kl}"
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_bound_mixed_trellis(x, weights, ids, bound[1], buffers[1])
    buffers[1].output.fill_(float("nan"))
    before = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
    graph.replay()
    torch.cuda.synchronize(device)
    assert torch.cuda.memory_stats()["allocated_bytes.all.allocated"] == before
    assert torch.equal(buffers[1].output[:capacity], got)


@pytest.mark.parametrize("bits", [Q2, Q3], ids=["q2", "q3"])
def test_fitq_q_ws_a8_unit_is_runtime_data(bits):
    """One compiled INT8 kernel, two units: the output scales with the bound unit."""
    outs, compiled = [], []
    for scale in (1.0, 2.0):
        units = tuple(float(np.float32(fitq_q_default_unit(base.CODES[b]) * scale)) for b in bits)
        launches, bound, buffers, (x, weights, ids), _ = _a8_pair(
            256, 64, True, (512, 512, (64, 256, 64, 256)), bits, units=units)
        outs.append(run_bound_mixed_trellis(x, weights, ids, bound[1], buffers[1]).clone().float())
        compiled.append(launches[1].compiled)
    assert compiled[0] is compiled[1]
    # Doubling both units doubles FC1 and FC2: SiLU is not homogeneous, so compare against A16 instead.
    launches, bound, buffers, (x, weights, ids), _ = _a8_pair(
        256, 64, True, (512, 512, (64, 256, 64, 256)), bits,
        units=tuple(float(np.float32(fitq_q_default_unit(base.CODES[b]) * 2.0)) for b in bits))
    want = run_bound_mixed_trellis(x, weights, ids, bound[0], buffers[0]).clone()
    rel_l2, cos, _ = _a8_metrics(outs[1], want)
    assert rel_l2 < 2.5e-2 and cos > 0.9995, (rel_l2, cos)
    assert not torch.equal(outs[0], outs[1])


# ---------------------------------------------------------------------------
# Uniform layers: every expert in one tier, the other tier empty (no FC1 row scales at all)
# ---------------------------------------------------------------------------

# A uniform layer is planned either with the empty tier as another code (``sibling``) or as the same marker
# twice, which keeps one decoder (no rematerialized lane constants in the WS kernels).
_UNIFORM = [(code, sibling, home) for code, sibling in ((1022, 1023), (1023, 1022), (1032, 1033), (1033, 1032))
            for home in (0, 1)] + [(code, code, 0) for code in (1022, 1023, 1032, 1033)]
_UNIFORM_IDS = [f"{base.CODES[code]}-same" if code == sibling else f"{base.CODES[code]}-home{home}"
                for code, sibling, home in _UNIFORM]


def _uniform(code, sibling, home):
    bits = (code, sibling) if home == 0 else (sibling, code)
    return bits, ((home,) * 4,) * 3


def test_fitq_q_empty_tier_table_keeps_its_unit_header():
    """An empty tier's bound row-scale table still has an address, 16 bytes into its own allocation,
    with the unit in front of it: kernels read both tiers' units before any tile."""
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import _row_scale_table_address

    empty = fitq_q_bound_row_scales(torch.empty(0, dtype=torch.float16), 0.25)
    assert empty.numel() == 0
    address = _row_scale_table_address(empty)
    assert address != 0 and address % 16 == 0
    assert address == empty.untyped_storage().data_ptr() + 16
    full = fitq_q_bound_row_scales(torch.ones(16, dtype=torch.float16), 0.25)
    assert _row_scale_table_address(full) == full.data_ptr()
    plain = torch.empty(0, dtype=torch.float16)
    assert _row_scale_table_address(plain) == plain.data_ptr()


@pytest.mark.parametrize(("code", "sibling", "home"), _UNIFORM, ids=_UNIFORM_IDS)
@pytest.mark.parametrize(("capacity", "block_m", "ws", "shape"), [
    (8, 8, None, (256, 256, (64, 128, 64, 128))),            # cooperative
    (8, 8, None, (512, 512, (64, 256, 64, 256))),            # SM120 decode kernel
    (256, 64, "dynamic", (512, 512, (64, 256, 64, 256))),
], ids=["coop", "decode", "ws"])
def test_fitq_q_uniform_layer_a16_bitwise(capacity, block_m, ws, shape, code, sibling, home):
    bits, assign = _uniform(code, sibling, home)
    _check(capacity, block_m, False, ws, shape, bits, assign=assign)


@pytest.mark.parametrize(("code", "sibling", "home"), _UNIFORM, ids=_UNIFORM_IDS)
@pytest.mark.parametrize("prerotate", [None, "shared"], ids=["own", "shared"])
@pytest.mark.parametrize(("capacity", "block_m", "shape"), [
    (256, 32, (2048, 512, (64, 256, 64, 256))),
    (1024, 64, (2048, 512, (64, 256, 64, 256))),
], ids=["m256", "m1024"])
def test_fitq_q_uniform_layer_ws_a8(capacity, block_m, shape, prerotate, code, sibling, home):
    """INT8 prefill with one tier empty (the judge's (256, 0) layout): within the INT8 bounds of the A16
    result, which is bitwise equal to the oracle."""
    bits, assign = _uniform(code, sibling, home)
    launches, bound, buffers, (x, weights, ids), (gate, up, down, rotations) = _a8_pair(
        capacity, block_m, True, shape, bits, assign=assign, prerotate=prerotate)
    for rows in (17, capacity):
        for buf in buffers:
            buf.output.fill_(float("nan"))
        want = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], bound[0], buffers[0]).clone()
        got = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], bound[1], buffers[1]).clone()
        torch.cuda.synchronize(x.device)
        if rows == 17:
            expected = base.reference_fitq_routed_moe(
                x[:rows], ids[:rows], weights[:rows], gate, up, down, rotations,
                activation="silu", swiglu_limit=None, output_dtype=torch.bfloat16, tile_k=shape[2][0])
            assert_bitwise_equal(want, expected, f"fitq q uniform a16 {bits} rows{rows}")
        rel_l2, cos, kl = _a8_metrics(got, want)
        assert torch.isfinite(got).all() and rel_l2 < 2.5e-2 and cos > 0.9995 and kl < 5e-3, (bits, rows, rel_l2, cos, kl)


def test_fitq_q_default_unit_reads_the_codes_json_named_by_the_environment(tmp_path, monkeypatch):
    """A bind without explicit units takes them from the codes.json named by B12X_FITQ_CODES_JSON, read
    at every call; without one there is no unit to fall back on."""
    frozen = fitq_q_default_unit("fitq_q2k2")
    assert frozen == float(np.array(ref.Q_UNIT_BITS["fitq_q2k2"], dtype="<u4").view("<f4"))
    path = tmp_path / "other.json"
    path.write_text(json.dumps(ref.q_codes_json({"fitq_q2k2": frozen * 1.05})))
    monkeypatch.setenv("B12X_FITQ_CODES_JSON", str(path))
    assert fitq_q_default_unit("fitq_q2k2") == float(np.float32(frozen * 1.05))
    with pytest.raises(ValueError, match="no unit"):
        fitq_q_default_unit("fitq_q3k3")
    # The entry must describe the code it names (code id, value function, K, delta, centre).
    wrong = ref.q_codes_json({"fitq_q2k2": frozen})
    wrong["codes"][0]["delta"] = 6
    path.write_text(json.dumps(wrong))
    with pytest.raises(ValueError, match="does not describe code 1022"):
        fitq_q_default_unit("fitq_q2k2")
    twice = ref.q_codes_json({"fitq_q2k2": frozen})
    twice["codes"] *= 2
    path.write_text(json.dumps(twice))
    with pytest.raises(ValueError, match="more than one entry"):
        fitq_q_default_unit("fitq_q2k2")
    monkeypatch.delenv("B12X_FITQ_CODES_JSON")
    with pytest.raises(ValueError, match="B12X_FITQ_CODES_JSON"):
        fitq_q_default_unit("fitq_q2k2")


@sm120_only
@pytest.mark.parametrize("bits", PAIRS, ids=PAIR_IDS)
def test_fitq_q_m128_a8_kernels(bits, monkeypatch):
    """The SM120 M128 INT8 kernels (one weight decode shared by two 64-row blocks of an expert) with Q
    codes: within the INT8 bounds of the A16 result and bitwise equal to the M64 INT8 kernels, with
    paired, odd and partial blocks, a non-default unit, and stable under graph replay."""
    from b12x.moe._shared.kernels.w4a16 import fitq_ws_a8

    built = []
    init = fitq_ws_a8.FitqMixedTrellisWSA8Kernel.__init__

    def recorder(self, *args, **kwargs):
        init(self, *args, **kwargs)
        built.append((self.ws_m128_fc1, self.ws_m128_fc2))

    monkeypatch.setattr(fitq_ws_a8.FitqMixedTrellisWSA8Kernel, "__init__", recorder)
    units = tuple(float(np.float32(fitq_q_default_unit(base.CODES[b]) * (1.0 + 0.07 * t))) for t, b in enumerate(bits))
    shape = (2048, 1536, (64, 256, 64, 256))
    outs = {}
    for m128 in (True, False):
        launches, bound, buffers, (x, weights, ids), _ = _a8_pair(
            4096, 64, True, shape, bits, units=units, top_k=4, m128=m128)
        for rows in (17, 131, 320):  # 320 routes per expert: two block pairs and an odd tail
            want = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], bound[0], buffers[0]).clone()
            got = run_bound_mixed_trellis(x[:rows], weights[:rows], ids[:rows], bound[1], buffers[1]).clone()
            torch.cuda.synchronize(x.device)
            rel_l2, cos, kl = _a8_metrics(got, want)
            assert torch.isfinite(got).all() and rel_l2 < 2.5e-2 and cos > 0.9995 and kl < 5e-3, (
                bits, m128, rows, rel_l2, cos, kl)
            outs[m128, rows] = got
        if m128:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run_bound_mixed_trellis(x[:320], weights[:320], ids[:320], bound[1], buffers[1])
            buffers[1].output.fill_(float("nan"))
            before = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
            graph.replay()
            torch.cuda.synchronize(x.device)
            assert torch.cuda.memory_stats()["allocated_bytes.all.allocated"] == before
            assert torch.equal(buffers[1].output[:320], outs[True, 320])
    assert built == [(True, True), (False, False)], built
    for rows in (17, 131, 320):
        assert_bitwise_equal(outs[True, rows], outs[False, rows], f"fitq q {bits} M128 vs M64 rows{rows}")


# ---------------------------------------------------------------------------
# Frozen kernel resolution and CUDA graph replay across live row counts
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bits", [Q2, Q3], ids=["q2", "q3"])
def test_fitq_q_frozen_resolution_and_graph_replay(bits):
    """spec == decode: with kernel resolution frozen after the first launch, every live row count of a
    compiled capacity (decode m1/m8/m32/m64, WS A16, WS INT8) runs the same compiled kernel, bitwise equal
    to the oracle (A16), with row 0 equal to the one-row result; a captured graph replays to the same
    bits with no allocation."""
    from b12x._lib.runtime_control import kernel_resolution_guard

    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    sms, smem = int(props.multi_processor_count), int(props.shared_memory_per_block_optin)
    hidden, intermediate, tile = 512, 512, (64, 256, 64, 256)
    experts, top_k = 4, 2
    tiers, mapping, descriptor, rotations, gate, up, down, counts = base._tiered_fixture(
        hidden, intermediate, tile, "silu", device, seed=752_900, bits=bits)

    def inputs(rows, seed):
        rng = torch.Generator(device="cpu").manual_seed(seed)
        x = (torch.randn((rows, hidden), generator=rng) * 0.05).to(device=device, dtype=torch.bfloat16)
        ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(rows)]).to(
            device=device, dtype=torch.int32)
        return x, torch.softmax(torch.randn((rows, top_k), generator=rng), dim=-1).to(device), ids

    def oracle(x, w, ids):
        return base.reference_fitq_routed_moe(x, ids, w, gate, up, down, rotations, activation="silu",
                                              swiglu_limit=None, output_dtype=torch.bfloat16, tile_k=64)

    def bind(launch):
        return bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, rotations, launch,
                                  gate_experts=(counts[0][1], counts[1][1]), up_experts=(counts[0][2], counts[1][2]))

    def replay(binding, buf, x, w, ids, want, label):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_bound_mixed_trellis(x, w, ids, binding, buf)
        for _ in range(2):
            buf.output.fill_(float("nan"))
            before = torch.cuda.memory_stats()["allocated_bytes.all.allocated"]
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.cuda.memory_stats()["allocated_bytes.all.allocated"] == before, label
            assert torch.equal(buf.output[:x.shape[0]], want), label

    for cap, lives in ((1, (1,)), (8, (1, 3, 8)), (32, (1, 7, 16, 32)), (64, (1, 9, 33, 64))):
        slots = max_packed_route_slots(cap * top_k, 8, experts)
        launch = compile_mixed_trellis(
            size_m=cap, hidden_size=hidden, intermediate_size=intermediate,
            tier0_num_experts=counts[0][0], tier1_num_experts=counts[1][0], route_num_experts=experts, top_k=top_k,
            max_m_blocks=(slots + 7) // 8, sms=sms, max_shared_mem=smem, force_tile_config=tile,
            tier0_bits=bits[0], tier1_bits=bits[1], trellis_codebook="fitq", moe_block_size=8,
            rotation_input_dtype="bf16", full_rotation_output_dtype="bf16")
        binding, buf = bind(launch), make_mixed_trellis_buffers(launch, device=device, sms=sms)
        x, w, ids = inputs(cap, 752_910 + cap)
        one = run_bound_mixed_trellis(x[:1], w[:1], ids[:1], binding, buf).clone()
        torch.cuda.synchronize(device)
        with kernel_resolution_guard(f"fitq q decode cap={cap} live row reuse"):
            for rows in lives:
                buf.output.fill_(float("nan"))
                actual = run_bound_mixed_trellis(x[:rows], w[:rows], ids[:rows], binding, buf).clone()
                torch.cuda.synchronize(device)
                assert_bitwise_equal(actual, oracle(x[:rows], w[:rows], ids[:rows]), f"q decode cap={cap} rows={rows}")
                assert torch.equal(actual[0], one[0]), f"q decode cap={cap} rows={rows}: row 0 != m1"
            replay(binding, buf, x, w, ids, actual, f"q decode graph cap={cap}")

    for cap, blk, lives in ((64, 32, (1, 17, 64)), (256, 64, (1, 17, 65, 256))):
        slots = max_packed_route_slots(cap * top_k, blk, experts)
        common = dict(
            size_m=cap, hidden_size=hidden, intermediate_size=intermediate,
            tier0_num_experts=counts[0][0], tier1_num_experts=counts[1][0], route_num_experts=experts, top_k=top_k,
            max_m_blocks=(slots + blk - 1) // blk, sms=sms, max_shared_mem=smem, force_tile_config=tile,
            tier0_bits=bits[0], tier1_bits=bits[1], trellis_codebook="fitq", moe_block_size=blk,
            rotation_input_dtype="bf16", full_rotation_output_dtype="bf16",
            warp_specialized=True, ws_dynamic_tiles=True)
        x, w, ids = inputs(cap, 752_920 + cap)
        for kind in ("a16", "a8"):
            launch = compile_mixed_trellis(**common, activations=kind)
            binding, buf = bind(launch), make_mixed_trellis_buffers(launch, device=device, sms=sms)
            one = run_bound_mixed_trellis(x[:1], w[:1], ids[:1], binding, buf).clone()
            torch.cuda.synchronize(device)
            with kernel_resolution_guard(f"fitq q ws {kind} cap={cap} blk={blk} live row reuse"):
                for rows in lives:
                    buf.output.fill_(float("nan"))
                    actual = run_bound_mixed_trellis(x[:rows], w[:rows], ids[:rows], binding, buf).clone()
                    torch.cuda.synchronize(device)
                    want = oracle(x[:rows], w[:rows], ids[:rows])
                    if kind == "a16":
                        assert_bitwise_equal(actual, want, f"q ws a16 cap={cap} blk={blk} rows={rows}")
                        assert torch.equal(actual[0], one[0]), f"q ws a16 cap={cap} rows={rows}: row 0 != m1"
                    else:
                        rel_l2, cos, _ = _a8_metrics(actual, want)
                        assert torch.isfinite(actual).all() and rel_l2 < 2.5e-2 and cos > 0.9995, (cap, rows, rel_l2, cos)
                replay(binding, buf, x, w, ids, actual, f"q ws {kind} graph cap={cap}")


# ---------------------------------------------------------------------------
# Int64 addressing: a tier whose weights extend past 2 GiB
# ---------------------------------------------------------------------------

@sm120_only
@pytest.mark.parametrize("bits", [Q2, Q3], ids=["q2", "q3"])
def test_fitq_q_big_offset_int64_addressing(bits):
    """The K = 3 tier's pool is padded with unused slots so its live experts start beyond 2 GiB (W13
    second plane and W2): the decode kernel and WS A16 give the bits of the unpadded pool and of the
    oracle, WS INT8 stays within its bounds of them."""
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import MixedTrellisRotations, build_projection_tiered_maps

    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    sms, smem = int(props.multi_processor_count), int(props.shared_memory_per_block_optin)
    # At most 1024 routed experts: 1020 unused slots of 2.36 MB per plane put the live ones past 2 GiB.
    hidden, inter, tile = 2048, 3072, (64, 256, 64, 256)
    experts, top_k = 4, 2
    tiers, mapping, descriptor, rotations, gate, up, down = base._fixture(
        hidden, inter, tile, "silu", device, seed=752_700, bits=bits)
    big = 1 if ref.BITS[base.CODES[bits[1]]] == 3 else 0
    prefix = 1020
    slots = [2, 2]
    slots[big] = prefix + 2

    def tail(tensor, planes):
        src = tensor.view(planes, 2, -1)
        out = tensor.new_empty((planes, prefix + 2, src.shape[2]))
        out[:, -2:].copy_(src)
        return out.flatten()

    high = tiers[big]
    w13, w2 = tail(high.w13, 2), tail(high.w2, 1)
    assert w13.view(2, prefix + 2, -1)[1, -2].data_ptr() - w13.data_ptr() > 2**31
    assert w2.view(prefix + 2, -1)[-2].data_ptr() - w2.data_ptr() > 2**31
    big_tiers = list(tiers)
    big_tiers[big] = replace(
        high, num_experts=prefix + 2, w13=w13, w2=w2,
        w13_global_scale=high.w13_global_scale.view(2, 2, -1).repeat(1, (prefix + 2) // 2, 1).flatten(),
        w2_global_scale=high.w2_global_scale.repeat((prefix + 2) // 2))
    total = sum(slots)
    rot_big = MixedTrellisRotations(**{
        name: getattr(rotations, name).repeat(total // 4, 1)
        for name in ("intermediate", "gate_suh", "up_suh", "down_svh")})
    pad = (big,) * prefix
    big_mapping, big_descriptor = build_projection_tiered_maps(
        *[pad + row for row in (base.GATE_TIERS, base.UP_TIERS, base.DOWN_TIERS)],
        tier_slots=tuple(slots), device=device)

    rng = torch.Generator().manual_seed(752_701)
    rows = 96
    x = (torch.randn(rows, hidden, generator=rng) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(rows)]).to(device, torch.int32)
    weights = torch.softmax(torch.randn(rows, top_k, generator=rng), dim=-1).to(device)

    def run(cap, block, extra, padded):
        n_exp = total if padded else experts
        packed = max_packed_route_slots(cap * top_k, block, n_exp)
        launch = compile_mixed_trellis(
            size_m=cap, hidden_size=hidden, intermediate_size=inter, top_k=top_k,
            tier0_num_experts=slots[0] if padded else 2, tier1_num_experts=slots[1] if padded else 2,
            route_num_experts=n_exp, max_m_blocks=(packed + block - 1) // block, sms=sms, max_shared_mem=smem,
            force_tile_config=tile, tier0_bits=bits[0], tier1_bits=bits[1], trellis_codebook="fitq",
            moe_block_size=block, rotation_input_dtype="bf16", full_rotation_output_dtype="bf16", **extra)
        if padded:
            binding = bind_mixed_trellis(*big_tiers, big_mapping, big_descriptor, rot_big, launch)
        else:
            binding = bind_mixed_trellis(*tiers, mapping, descriptor, rotations, launch)
        buf = make_mixed_trellis_buffers(launch, device=device, sms=sms)
        live = min(cap, rows)
        out = run_bound_mixed_trellis(x[:live], weights[:live], (ids + prefix if padded else ids)[:live],
                                      binding, buf).clone()
        torch.cuda.synchronize(device)
        return out

    a16 = None
    for label, cap, block, extra in (
        ("decode m8", 8, 8, {}),
        ("ws a16", 256, 64, {"warp_specialized": True, "ws_dynamic_tiles": True}),
        ("ws a8", 256, 64, {"warp_specialized": True, "ws_dynamic_tiles": True, "activations": "a8"}),
    ):
        got = run(cap, block, extra, True)
        assert torch.isfinite(got).all()
        if label == "ws a8":
            # INT8 schedules follow the pool size, so compare with the padded pool's A16 bits.
            rel_l2, cos, kl = _a8_metrics(got, a16)
            assert rel_l2 < 2.5e-2 and cos > 0.9995 and kl < 5e-3, (label, rel_l2, cos, kl)
            continue
        assert_bitwise_equal(got, run(cap, block, extra, False), f"fitq q {bits} >2 GiB pool {label}")
        live = min(cap, rows)
        expected = base.reference_fitq_routed_moe(
            x[:live], ids[:live], weights[:live], gate, up, down, rotations,
            activation="silu", swiglu_limit=None, output_dtype=torch.bfloat16, tile_k=64)
        assert_bitwise_equal(got, expected, f"fitq q {bits} >2 GiB pool {label} vs oracle")
        a16 = got


# ---------------------------------------------------------------------------
# The Spark packages of 2 and 4 ranks (CuteAFD exl3-qwen4moe-k23q3-fitq, tp2-width256 and tp4-width128)
# ---------------------------------------------------------------------------

_LAYER = (2048, 512)
_RANK_TOP_K = 8
# Experts 0-7 are q3k2 throughout (a K2 checkpoint's), 8-15 q3k3 (a K3 checkpoint's): one kernel runs both.
_RANK_TIERS = ((0,) * 8 + (1,) * 8,) * 3
_RANK_FIRST_EXPERT = {"k2": 0, "k3": 8}
_RANK_DECODE = (1, 16, 80, 128)
_RANK_PREFILL = (256, 1024, 2048, 2752, 4096)


def _rank_tile(width, capacity):
    """The exported tile: K128 at m16 of a split layer, else K64 with the widest N up to 256."""
    n = min(width, 256)
    return (128, 128, 128, 128) if capacity == 16 and width < _LAYER[1] else (64, n, 64, n)


def _rank_projection(rank, width):
    """``FitqProjection`` as one rank holds it: its slice of the full layer's intermediate axis."""
    plain, ranks = base.FitqProjection, _LAYER[1] // width
    part = slice(rank * width, (rank + 1) * width)
    tiles = slice(part.start // 16, part.stop // 16)

    class RankProjection:
        def __init__(self, k, n, bits, seed, device, magnitude=False):
            fc1 = k == _LAYER[0]
            full = plain(k if fc1 else k * ranks, n * ranks if fc1 else n, bits, seed, device, magnitude)
            self.zero_point = full.zero_point
            if fc1:
                self.trellis, self.fragments = full.trellis[:, tiles], full.fragments[:, part]
                self.suh, self.svh, self.srow, self.scale = (
                    full.suh, full.svh[part], full.srow[part], full.scale[part])
            else:
                self.trellis, self.fragments = full.trellis[tiles], full.fragments[part]
                self.suh, self.svh, self.srow, self.scale = full.suh[part], full.svh, full.srow, full.scale

    return RankProjection


@functools.lru_cache(maxsize=None)
def _rank_fixture(width, rank, tile, magnitude):
    device = torch.device("cuda", torch.cuda.current_device())
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(base, "FitqProjection", _rank_projection(rank, width))
        return base._tiered_fixture(_LAYER[0], width, tile, "silu", device, seed=830_000, bits=Q3,
                                    assign=_RANK_TIERS, magnitude=magnitude)


@functools.lru_cache(maxsize=None)
def _rank_launch(capacity, width, a8=False):
    """The exported recipe: cooperative decode, warp-specialized prefill with 64-row route blocks; INT8 with
    dynamic tile claims and one shared input row."""
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    block_m = 8 if capacity <= 128 else 64
    slots = max_packed_route_slots(capacity * _RANK_TOP_K, block_m, len(_RANK_TIERS[0]))
    options = dict(warp_specialized=True) if capacity > 128 else {}
    if a8:
        options.update(activations="a8", a8_schedule="fused", ws_dynamic_tiles=True, broadcast_suh=True,
                       ws_shared_fc1_rotation=True)
    return compile_mixed_trellis(
        size_m=capacity, hidden_size=_LAYER[0], intermediate_size=width, tier0_num_experts=8, tier1_num_experts=8,
        route_num_experts=len(_RANK_TIERS[0]), top_k=_RANK_TOP_K, max_m_blocks=(slots + block_m - 1) // block_m,
        sms=int(props.multi_processor_count), max_shared_mem=int(props.shared_memory_per_block_optin),
        force_tile_config=_rank_tile(width, capacity), tier0_bits=Q3[0], tier1_bits=Q3[1], trellis_codebook="fitq",
        moe_block_size=block_m, rotation_input_dtype="bf16", full_rotation_output_dtype="bf16",
        route_ids_dtype=torch.int32, direct_topk_routes=False, force_blocks_per_sm=1, **options)


def _rank_inputs(capacity, code):
    """Small enough that no FC2 value of the random experts nears FP16's 65504 (at 0.05 single values cross it)."""
    device = torch.device("cuda", torch.cuda.current_device())
    rng = torch.Generator(device="cpu").manual_seed(830 + capacity)
    x = (torch.randn((capacity, _LAYER[0]), generator=rng) * 0.03).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(8, generator=rng) for _ in range(capacity)]) + _RANK_FIRST_EXPERT[code]
    weights = torch.softmax(torch.randn((capacity, _RANK_TOP_K), generator=rng), dim=-1).to(device)
    return x, weights, ids.to(device=device, dtype=torch.int32)


def _rank_reference(x, weights, ids, layer, tile, dtype=torch.bfloat16):
    out = base.reference_fitq_routed_moe(x, ids, weights, *layer, activation="silu", swiglu_limit=None,
                                         output_dtype=dtype, tile_k=tile[0])
    assert torch.isfinite(out).all(), "the test's inputs overflow the oracle's FP16 FC2 values; scale them down"
    return out


def _rank_run(capacity, width, rank, *, a8=False):
    """``run(x, weights, ids)`` of one rank's kernel and ``oracle(x, weights, ids, dtype)`` of the same slice."""
    tile = _rank_tile(width, capacity)
    tiers, mapping, descriptor, rotations, gate, up, down, counts = _rank_fixture(width, rank, tile, not a8)
    launch, bound = _rank_launch(capacity, width, a8), rotations
    if a8:
        suh = rotations.gate_suh[:1].contiguous()
        every = suh.expand(rotations.gate_suh.shape).contiguous()
        rotations, bound = (replace(rotations, gate_suh=every, up_suh=every),
                            replace(rotations, gate_suh=suh, up_suh=suh))
    binding = bind_mixed_trellis(tiers[0], tiers[1], mapping, descriptor, bound, launch,
                                 gate_experts=(counts[0][1], counts[1][1]), up_experts=(counts[0][2], counts[1][2]))
    device = torch.device("cuda", torch.cuda.current_device())
    buffers = make_mixed_trellis_buffers(
        launch, device=device, sms=int(torch.cuda.get_device_properties(device).multi_processor_count))

    def run(x, weights, ids):
        buffers.output.fill_(float("nan"))
        out = run_bound_mixed_trellis(x, weights, ids, binding, buffers).clone()
        torch.cuda.synchronize()
        return out

    def oracle(x, weights, ids, dtype=torch.bfloat16):
        return _rank_reference(x, weights, ids, (gate, up, down, rotations), tile, dtype)

    return run, oracle


@pytest.mark.parametrize("width", [256, 128], ids=["tp2", "tp4"])
@pytest.mark.parametrize("capacity", _RANK_DECODE + _RANK_PREFILL)
def test_fitq_q_spark_rank_a16_bitwise_matches_oracle(capacity, width):
    """Every exported A16 capacity at one rank's width: K2 and K3 experts with real input scales, bitwise."""
    run, oracle = _rank_run(capacity, width, rank=0)
    for code in _RANK_FIRST_EXPERT:
        x, weights, ids = _rank_inputs(capacity, code)
        for rows in sorted({1, min(17, capacity), capacity // 2 + 1, capacity}):
            part = x[:rows], weights[:rows], ids[:rows]
            want = oracle(*part)
            assert_bitwise_equal(run(*part), want, f"{code} width {width} m{capacity} rows{rows}")


@pytest.mark.parametrize("width", [256, 128], ids=["tp2", "tp4"])
@pytest.mark.parametrize("capacity", _RANK_PREFILL)
def test_fitq_q_spark_rank_a8_accuracy(capacity, width):
    """Every exported INT8 capacity at one rank's width: the shipped INT8 bounds against the A16 oracle (INT8
    has no bitwise oracle), and the same bits on a second run."""
    run, oracle = _rank_run(capacity, width, rank=0, a8=True)
    for code in _RANK_FIRST_EXPERT:
        x, weights, ids = _rank_inputs(capacity, code)
        for rows in (17, capacity // 2 + 2, capacity):
            part = x[:rows], weights[:rows], ids[:rows]
            want, got = oracle(*part), run(*part)
            label = f"{code} a8 width {width} m{capacity} rows{rows}"
            assert torch.isfinite(got).all(), label
            assert_bitwise_equal(run(*part), got, f"{label}: second run")
            rel_l2, cos, kl = _a8_metrics(got, want)
            assert rel_l2 < 2.5e-2 and cos > 0.9995 and kl < 5e-3, f"{label}: rel_l2={rel_l2} cos={cos} kl={kl}"


@pytest.mark.parametrize("width", [256, 128], ids=["tp2", "tp4"])
@pytest.mark.parametrize("capacity", [16, 80, 2752])
def test_fitq_q_spark_ranks_sum_bitwise_matches_oracle(capacity, width, record_property):
    """One layer split over every rank: each rank's BF16 partial against the oracle, bitwise. ``total`` adds them in
    the coordinator's order (FP32 in rank order, then BF16) for kernel and oracle alike, so equal sums follow from
    equal partials; the coordinator's own reduction is not under test here.

    The unsplit layer differs for three reasons: each rank rounds its partial to BF16, each rank rounds its own FC2
    result to FP16 before the output rotation, and each rank accumulates its own chain. ``bf16_partials`` records
    the distance with all three, ``fp32_partials`` without the BF16 rounding of the partials."""
    def total(partials):
        acc = partials[0].float()
        for partial in partials[1:]:
            acc = acc + partial.float()
        return acc.to(torch.bfloat16)

    ranks = [_rank_run(capacity, width, rank) for rank in range(_LAYER[1] // width)]
    whole_tile = _rank_tile(_LAYER[1], capacity)
    _, _, _, rotations, gate, up, down, _ = _rank_fixture(_LAYER[1], 0, whole_tile, True)
    for code in _RANK_FIRST_EXPERT:
        x, weights, ids = _rank_inputs(capacity, code)
        want = [oracle(x, weights, ids) for _, oracle in ranks]
        got = [run(x, weights, ids) for run, _ in ranks]
        for rank, (a, b) in enumerate(zip(got, want)):
            assert_bitwise_equal(a, b, f"{code} width {width} m{capacity} rank {rank}")
        assert_bitwise_equal(total(got), total(want), f"{code} width {width} m{capacity} sum")
        whole = _rank_reference(x, weights, ids, (gate, up, down, rotations), whole_tile)
        unrounded = total([oracle(x, weights, ids, torch.float32) for _, oracle in ranks])
        for name, value in (("bf16_partials", total(want)), ("fp32_partials", unrounded)):
            record_property(f"{code}.{name}", json.dumps(dict(
                differing=float((value != whole).float().mean()), rel_l2=_a8_metrics(value, whole)[0])))
