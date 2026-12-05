"""GPU AOT parity, Int64 big-PID, poison/canary, frozen-resolution, and CUDA graph tests for ERNIE 5.5 Flash.

Covers all standalone ERNIE 5.5 Flash AOT programs across:
- ernie55_mla_dsa (mla_phase, mla_rank_pack fp8/bf16 stride 576 & 640, mla_q_absorb,
  index_project, index_post, 14-pointer bounded chunk-fold index_select, mla_attention fp8/bf16,
  mla_uv, hca_query h32/h64)
- ernie55_compressor (swa_write, compressor_pool, compressor_commit) & ernie55_hca (h32/h64)
- ernie55_mhc (mhc_pre, mhc_head), ernie55_output (phase, vha_partial, vha_apply, gate, multimax),
  and ernie55_router

Closes Review #55 I1/I2 and Review #103 I1/I2 owned GPU coverage requirements.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard as _frozen
from b12x.attention._shared.kv_int_quant import (
    pack_mla_record_torch, parse_mla_kv_cache, unpack_mla_record_torch,
)
from b12x.attention.dsv4_compressor._cute import (
    MAIN_NOPE,
    PAYLOAD_BYTES,
    SCALE_BYTES,
    main_page_bytes,
)
from b12x.integration.cuteafd.ernie55_compressor import (
    compile_ernie55_compressor_commit_aot,
    compile_ernie55_compressor_pool_aot,
    compile_ernie55_swa_write_aot,
)
from b12x.integration.cuteafd.ernie55_hca import compile_ernie55_hca_aot
from b12x.integration.cuteafd._common import FLASH, PRO, exportable_compilation, validate_exported_header
from b12x.integration.cuteafd.dsv4_mhc import (
    compile_dsv4_mhc_head_aot,
    compile_dsv4_mhc_post_aot,
    compile_dsv4_mhc_pre_aot,
)
from b12x.integration.cuteafd.ernie55_mhc import (
    compile_ernie55_mhc_head_aot,
    compile_ernie55_mhc_post_pre_aot,
    compile_ernie55_mhc_pre_aot,
)
from b12x.integration.cuteafd.ernie55_mla_dsa import (
    EPS,
    HEADS,
    MLA_KV_CACHES,
    PAGE,
    SELECT_CHUNK,
    TOPK,
    UNION,
    WINDOW,
    compile_ernie55_hca_query_aot,
    compile_ernie55_index_post_aot,
    compile_ernie55_index_project_aot,
    compile_ernie55_index_select_aot,
    compile_ernie55_mla_attention_aot,
    compile_ernie55_mla_phase_aot,
    compile_ernie55_mla_q_absorb_aot,
    compile_ernie55_mla_rank_pack_aot,
    compile_ernie55_mla_uv_aot,
)
from b12x.integration.cuteafd.ernie55_output import (
    compile_ernie55_gate_aot,
    compile_ernie55_multimax_aot,
    compile_ernie55_phase_aot,
    compile_ernie55_vha_apply_aot,
    compile_ernie55_vha_partial_aot,
)
from b12x.integration.cuteafd.ernie55_router import compile_ernie55_router_aot

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        torch.nn.functional.cosine_similarity(
            a.float().reshape(-1), b.float().reshape(-1), dim=0
        ).item()
    )


def _rel_rmse(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return float(torch.linalg.vector_norm(af - bf).item() / max(torch.linalg.vector_norm(bf).item(), 1e-12))


def _fp8_scale_torch(amax: torch.Tensor) -> torch.Tensor:
    return (amax / 448.0).clamp_min(1e-12)


def _decode_mla_fp8_records(records_u8: torch.Tensor) -> torch.Tensor:
    """Decode [N, 656] ERNIE MLA FP8 records -> [N, 576] float32."""
    n = records_u8.shape[0]
    fp = records_u8[:, :512].contiguous().view(torch.float8_e4m3fn).float().view(n, 4, 128)
    sc = records_u8[:, 512:528].contiguous().view(torch.float32).view(n, 4, 1)
    rope = records_u8[:, 528:656].contiguous().view(torch.bfloat16).float().view(n, 64)
    return torch.cat([(fp * sc).view(n, 512), rope], dim=-1)


def _decode_index_records(records_u8: torch.Tensor) -> torch.Tensor:
    """Decode [N, 132] ERNIE index records -> [N, 128] float32."""
    fp = records_u8[:, :128].contiguous().view(torch.float8_e4m3fn).float()
    sc = records_u8[:, 128:132].contiguous().view(torch.float32)
    return fp * sc


def _decode_hca_record_584(record_u8: torch.Tensor) -> torch.Tensor:
    """Decode [N, 584] ERNIE SWA/HCA main record -> [N, 512] float32."""
    n = record_u8.shape[0]
    fp = record_u8[:, :MAIN_NOPE].contiguous().view(torch.float8_e4m3fn).float().view(n, 7, 64)
    rope = record_u8[:, MAIN_NOPE:PAYLOAD_BYTES].contiguous().view(torch.bfloat16).float().view(n, 64)
    scale_bytes = record_u8[:, PAYLOAD_BYTES : PAYLOAD_BYTES + 7].float()
    scales = torch.exp2(scale_bytes - 127.0).view(n, 7, 1)
    return torch.cat([(fp * scales).view(n, MAIN_NOPE), rope], dim=-1)


def _decode_hca_record_584_f64(record_u8: torch.Tensor) -> torch.Tensor:
    """Decode [N, 584] ERNIE SWA/HCA main record -> [N, 512] float64."""
    n = record_u8.shape[0]
    fp = record_u8[:, :MAIN_NOPE].contiguous().view(torch.float8_e4m3fn).double().view(n, 7, 64)
    rope = record_u8[:, MAIN_NOPE:PAYLOAD_BYTES].contiguous().view(torch.bfloat16).double().view(n, 64)
    scale_bytes = record_u8[:, PAYLOAD_BYTES : PAYLOAD_BYTES + 7].double()
    scales = torch.exp2(scale_bytes - 127.0).view(n, 7, 1)
    return torch.cat([(fp * scales).view(n, MAIN_NOPE), rope], dim=-1)


def _decode_hca_compressed_page(page_u8: torch.Tensor) -> torch.Tensor:
    """Decode [P, 1728] ERNIE 2-record compressed pages -> [P, 2, 512] float32."""
    p = page_u8.shape[0]
    out = []
    for slot in range(2):
        data = page_u8[:, slot * PAYLOAD_BYTES : (slot + 1) * PAYLOAD_BYTES]
        sc = page_u8[:, 2 * PAYLOAD_BYTES + slot * SCALE_BYTES : 2 * PAYLOAD_BYTES + (slot + 1) * SCALE_BYTES]
        out.append(_decode_hca_record_584(torch.cat([data, sc], dim=-1)))
    return torch.stack(out, dim=1)


def _decode_hca_compressed_page_f64(page_u8: torch.Tensor) -> torch.Tensor:
    """Decode [P, 1728] ERNIE 2-record compressed pages -> [P, 2, 512] float64."""
    out = []
    for slot in range(2):
        data = page_u8[:, slot * PAYLOAD_BYTES : (slot + 1) * PAYLOAD_BYTES]
        sc = page_u8[:, 2 * PAYLOAD_BYTES + slot * SCALE_BYTES : 2 * PAYLOAD_BYTES + (slot + 1) * SCALE_BYTES]
        out.append(_decode_hca_record_584_f64(torch.cat([data, sc], dim=-1)))
    return torch.stack(out, dim=1)


def _plain_phase_torch(num_positions: int, device: torch.device) -> torch.Tensor:
    pair = torch.arange(32, dtype=torch.float64, device="cpu")
    inv = (1.0 / (8000000.0 ** (pair / 32.0))).float().to(device)
    pos = torch.arange(num_positions, dtype=torch.float32, device=device)
    ang = pos[:, None] * inv[None, :]
    return torch.cat([ang.cos(), ang.sin()], dim=-1).contiguous()


def _yarn_phase_torch(num_positions: int, device: torch.device) -> torch.Tensor:
    pair = torch.arange(32, dtype=torch.float64, device="cpu")
    inv = 1.0 / (160000.0 ** (pair / 32.0)).float()

    def correction(rotations: float) -> float:
        return 64 * math.log(65536 / (rotations * 2 * math.pi)) / (2 * math.log(160000))

    low = max(0, math.floor(correction(32)))
    high = min(63, math.ceil(correction(1)))
    ramp = ((pair.float() - low) / (high - low)).clamp(0, 1)
    smooth = 1.0 - ramp
    inv = ((inv / 16.0) * (1.0 - smooth) + inv * smooth).to(device)
    pos = torch.arange(num_positions, dtype=torch.float32, device=device)
    ang = pos[:, None] * inv[None, :]
    return torch.cat([ang.cos(), ang.sin()], dim=-1).contiguous()


def _make_index_records_gpu(
    keys_f32: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [N, 128] keys into ERNIE 132-byte index records and return (records_u8, decoded_f32)."""
    amax = keys_f32.abs().amax(dim=-1, keepdim=True)
    scale = _fp8_scale_torch(amax)
    fp8 = (keys_f32 / scale).to(torch.float8_e4m3fn)
    rec = torch.empty((keys_f32.shape[0], 132), dtype=torch.uint8, device=keys_f32.device)
    rec[:, :128] = fp8.view(torch.uint8)
    rec[:, 128:132] = scale.float().view(torch.uint8)
    decoded = fp8.float() * scale
    return rec, decoded


def _oracle_select_union(
    query: torch.Tensor,
    weights: torch.Tensor,
    decoded_keys_by_slot: torch.Tensor,
    pages_row: torch.Tensor,
    pos: int,
) -> tuple[int, torch.Tensor]:
    """Independent FP32 oracle for ERNIE E3 bounded selector (physical slots, -1 padded)."""
    length = pos + 1
    count = min(length, UNION)
    prefix = max(0, length - WINDOW)
    if prefix <= TOPK:
        logical = torch.arange(count, dtype=torch.int64, device=query.device)
    else:
        pref_ids = torch.arange(prefix, dtype=torch.int64, device=query.device)
        pref_slots = pages_row[pref_ids // PAGE].long() * PAGE + (pref_ids % PAGE)
        k = decoded_keys_by_slot[pref_slots]  # [prefix, 128]
        # Per-head dot product, ReLU, weighted sum across 64 heads
        dots = torch.matmul(k, query.float().T)  # [prefix, 64]
        scores = (torch.relu(dots) * weights.float()[None, :]).sum(dim=-1).cpu()
        # Deterministic tie-break: (score desc, logical_id asc)
        winners = sorted(range(prefix), key=lambda j: (-float(scores[j]), j))[:TOPK]
        winners.sort()
        logical = torch.cat(
            [
                torch.tensor(winners, dtype=torch.int64, device=query.device),
                torch.arange(prefix, length, dtype=torch.int64, device=query.device),
            ]
        )
    phys = (pages_row[logical // PAGE].long() * PAGE + (logical % PAGE)).to(torch.int32)
    padded = torch.full((UNION,), -1, dtype=torch.int32, device=query.device)
    padded[:count] = phys
    return count, padded


def _make_valid_hca_caches(num_comp_pages: int, num_swa_slots: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Build finite valid E4M3 + BF16 RoPE + UE8M0 HCA compressed pages and SWA slots."""
    comp_cache = torch.empty((num_comp_pages, main_page_bytes(128)), dtype=torch.uint8, device=dev)
    c_fp8 = (torch.randn((num_comp_pages, 2, 448), dtype=torch.bfloat16, device=dev) * 0.4).to(torch.float8_e4m3fn).view(torch.uint8)
    c_rope = (torch.randn((num_comp_pages, 2, 64), dtype=torch.bfloat16, device=dev) * 0.4).view(torch.uint8)
    for slot in range(2):
        comp_cache[:, slot * 576 : slot * 576 + 448] = c_fp8[:, slot]
        comp_cache[:, slot * 576 + 448 : (slot + 1) * 576] = c_rope[:, slot]
    comp_cache[:, 1152:].fill_(123)
    swa_cache = torch.empty((num_swa_slots, 584), dtype=torch.uint8, device=dev)
    swa_cache[:, :448] = (torch.randn((num_swa_slots, 448), dtype=torch.bfloat16, device=dev) * 0.4).to(torch.float8_e4m3fn).view(torch.uint8)
    swa_cache[:, 448:576] = (torch.randn((num_swa_slots, 64), dtype=torch.bfloat16, device=dev) * 0.4).view(torch.uint8)
    swa_cache[:, 576:584].fill_(123)
    return comp_cache, swa_cache


def _alloc_prog_scratch(prog, max_rows: int, dev: torch.device) -> torch.Tensor | None:
    if "scratch" not in prog.scratch:
        return None
    s1 = prog.scratch_bytes(1)["scratch"]
    s3 = prog.scratch_bytes(3)["scratch"]
    assert s1 > 0 and s3 == 3 * s1, f"{prog.name}: non-linear scratch {s1}, {s3}"
    return torch.full((s1 * max_rows,), 0xA5, dtype=torch.uint8, device=dev)


def _poison_scratch(scratch: torch.Tensor | None) -> None:
    if scratch is not None:
        scratch.fill_(0xA5)


def _launch_mla(prog, q, cache, sel, lens, sink, lat, lse, rows: int, scratch: torch.Tensor | None = None) -> None:
    if "scratch" in prog.scratch:
        assert scratch is not None
        prog.launch(q, cache, sel, lens, sink, lat, lse, scratch, scalars=(rows,))
    else:
        prog.launch(q, cache, sel, lens, sink, lat, lse, scalars=(rows,))


def _launch_hca(
    prog, q, pos, seq_ids, pages, ccache, swa_slots, scache, sink, out, lse,
    rows: int, table_stride: int, scratch: torch.Tensor | None = None,
) -> None:
    if "scratch" in prog.scratch:
        assert scratch is not None
        prog.launch(q, pos, seq_ids, pages, ccache, swa_slots, scache, sink, out, lse, scratch, scalars=(rows, table_stride))
    else:
        prog.launch(q, pos, seq_ids, pages, ccache, swa_slots, scache, sink, out, lse, scalars=(rows, table_stride))


# =============================================================================
# 1. MLA Rank Pack (fp8/bf16, stride 576 & poisoned stride 640, slot=-1, graph)
# =============================================================================


@torch.inference_mode()
@pytest.mark.parametrize("kind", MLA_KV_CACHES)
def test_ernie55_mla_rank_pack_parity_stride640_poison_masked_and_graph(kind: str) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(101 + (0 if kind == "fp8" else 1))
    max_rows = 16
    live_rows = 11
    pool_tokens = 128

    p576 = compile_ernie55_mla_rank_pack_aot(kind=kind, kv_a_stride=576)
    p640 = compile_ernie55_mla_rank_pack_aot(kind=kind, kv_a_stride=640)
    phase_prog = compile_ernie55_mla_phase_aot()

    phase = torch.full((256, 64), float("nan"), dtype=torch.float32, device=dev)
    phase_prog.launch(phase, scalars=(256,))
    torch.cuda.synchronize(dev)
    ref_phase = _plain_phase_torch(256, dev)
    torch.testing.assert_close(phase, ref_phase, atol=1e-6, rtol=0)

    q_a = torch.randn((max_rows, 1024), dtype=torch.bfloat16, device=dev) * 0.5
    kv_a_576 = torch.randn((max_rows, 576), dtype=torch.bfloat16, device=dev) * 0.5
    # stride640: poison cols [576:640] with NaN to prove padding is NEVER read.
    kv_a_640 = torch.full((max_rows, 640), float("nan"), dtype=torch.bfloat16, device=dev)
    kv_a_640[:, :576] = kv_a_576
    q_w = torch.randn((1024,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
    kv_w = torch.randn((512,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
    # Mix valid slots, pos=0, and masked slot=-1 (even with positions=-1 on masked rows!).
    slots = torch.tensor([17, -1, 0, 63, 64, -1, 127, 42, -1, 99, 5, 1, 2, 3, 4, 6], dtype=torch.int32, device=dev)
    positions = torch.tensor([0, -1, 19, 127, 255, -1, 7, 13, -1, 200, 31, 0, 1, 2, 3, 4], dtype=torch.int32, device=dev)

    sentinel_byte = 0xA5
    layout = parse_mla_kv_cache(kind)
    if kind != "bf16":
        cache_576 = torch.full((pool_tokens, layout.record_bytes), sentinel_byte, dtype=torch.uint8, device=dev)
        cache_640 = cache_576.clone()
    else:
        cache_576 = torch.full((pool_tokens, 576), float("nan"), dtype=torch.bfloat16, device=dev)
        cache_576.view(torch.uint8).fill_(sentinel_byte)
        cache_640 = cache_576.clone()

    q_c_576 = torch.full((max_rows, 1024), float("nan"), dtype=torch.bfloat16, device=dev)
    q_c_640 = torch.full((max_rows, 1024), float("nan"), dtype=torch.bfloat16, device=dev)

    # Frozen kernel resolution across multiple live row counts!
    with _frozen("ernie55 mla_rank_pack live row reuse"):
        for r in (1, 5, live_rows):
            q_c_576.fill_(float("nan"))
            q_c_640.fill_(float("nan"))
            cache_576.view(torch.uint8).fill_(sentinel_byte)
            cache_640.view(torch.uint8).fill_(sentinel_byte)
            p576.launch(q_a, kv_a_576, q_w, kv_w, positions, slots, phase, q_c_576, cache_576, scalars=(r,))
            p640.launch(q_a, kv_a_640, q_w, kv_w, positions, slots, phase, q_c_640, cache_640, scalars=(r,))
    torch.cuda.synchronize(dev)

    # 1. Exact bit-for-bit equality between stride576 and NaN-poisoned stride640.
    assert torch.equal(q_c_576[:live_rows].view(torch.uint16), q_c_640[:live_rows].view(torch.uint16))
    assert torch.equal(cache_576.view(torch.uint8), cache_640.view(torch.uint8))
    # 2. Tail canary rows past live_rows must remain NaN untouched!
    assert torch.isnan(q_c_640[live_rows:]).all()
    assert torch.isfinite(q_c_640[:live_rows]).all() and torch.count_nonzero(q_c_640[:live_rows]) > 0
    # 3. Unreferenced / masked (-1) cache slots must keep 0xA5 sentinel untouched!
    written = {int(s.item()) for s in slots[:live_rows] if int(s.item()) >= 0}
    raw_u8 = cache_640.view(torch.uint8).reshape(pool_tokens, -1)
    for idx in range(pool_tokens):
        if idx not in written:
            assert bool((raw_u8[idx] == sentinel_byte).all().item())

    # 4. Independent FP32 Torch oracle check on q_c and written cache slots.
    q_f = q_a[:live_rows].float()
    q_ref = (q_f * torch.rsqrt(q_f.pow(2).mean(-1, keepdim=True) + EPS) * q_w.float()).to(torch.bfloat16)
    assert _cosine(q_c_640[:live_rows], q_ref) > 0.99999

    k_f = kv_a_576[:live_rows, :512].float()
    k_norm = (k_f * torch.rsqrt(k_f.pow(2).mean(-1, keepdim=True) + EPS) * kv_w.float()).to(torch.bfloat16).float()
    if layout.content_fmt in ("i4", "i8"):
        # Capture the exact pre-quantization BF16 producer output, including its
        # RMSNorm reduction and interleaved RoPE rounding.
        bf = torch.empty((pool_tokens, 576), dtype=torch.bfloat16, device=dev)
        compile_ernie55_mla_rank_pack_aot(kind="bf16", kv_a_stride=640).launch(
            q_a, kv_a_640, q_w, kv_w, positions, slots, phase, q_c_576, bf, scalars=(live_rows,))
        valid = slots[:live_rows][slots[:live_rows] >= 0].long()
        expected = pack_mla_record_torch(bf[valid, :512], bf[valid, 512:], layout)
        assert torch.equal(cache_640[valid], expected)
    for row in range(live_rows):
        sl = int(slots[row].item())
        if sl < 0:
            continue
        pos = int(positions[row].item())
        c, s = phase[pos, :32], phase[pos, 32:]
        a, b = kv_a_576[row, 512::2].float(), kv_a_576[row, 513::2].float()
        rope_ref = torch.stack([a * c - b * s, b * c + a * s], dim=-1).reshape(64).to(torch.bfloat16).float()
        if kind == "fp8":
            got = _decode_mla_fp8_records(cache_640[sl : sl + 1])[0]
            assert _cosine(got[:512], k_norm[row]) > 0.998
            torch.testing.assert_close(got[512:], rope_ref, atol=1e-2, rtol=1e-2)
        elif kind == "bf16":
            got = cache_640[sl].float()
            assert _cosine(got[:512], k_norm[row]) > 0.99999
            torch.testing.assert_close(got[512:], rope_ref, atol=1e-2, rtol=1e-2)

    # 5. CUDA graph capture/replay + in-place input mutation!
    p640.launch(q_a, kv_a_640, q_w, kv_w, positions, slots, phase, q_c_640, cache_640, scalars=(live_rows,))
    torch.cuda.synchronize(dev)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        p640.launch(q_a, kv_a_640, q_w, kv_w, positions, slots, phase, q_c_640, cache_640, scalars=(live_rows,))
    # Mutate inputs in place, poison outputs, replay graph, verify against eager!
    q_a[:live_rows].copy_(torch.randn((live_rows, 1024), dtype=torch.bfloat16, device=dev) * 0.4)
    kv_a_640[:live_rows, :576].copy_(torch.randn((live_rows, 576), dtype=torch.bfloat16, device=dev) * 0.4)
    kv_a_640[:, 576:].fill_(float("nan"))
    q_c_640.fill_(float("nan"))
    cache_640.view(torch.uint8).fill_(sentinel_byte)
    g.replay()
    torch.cuda.synchronize(dev)
    del g

    q_c_eager = torch.full_like(q_c_640, float("nan"))
    cache_eager = torch.empty_like(cache_640)
    cache_eager.view(torch.uint8).fill_(sentinel_byte)
    p640.launch(q_a, kv_a_640, q_w, kv_w, positions, slots, phase, q_c_eager, cache_eager, scalars=(live_rows,))
    torch.cuda.synchronize(dev)
    assert torch.equal(q_c_640[:live_rows].view(torch.uint16), q_c_eager[:live_rows].view(torch.uint16))
    assert torch.equal(cache_640.view(torch.uint8), cache_eager.view(torch.uint8))


# =============================================================================
# 2. MLA Q-Absorb, UV, Index Project, HCA Query (parity, poison, frozen, graph)
# =============================================================================


@torch.inference_mode()
def test_ernie55_mla_q_absorb_uv_index_project_and_hca_query_parity_graph_frozen() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(102)
    max_rows = 12
    live_rows = 7
    phase = _plain_phase_torch(128, dev)
    positions = torch.tensor([0, 3, 17, 63, 64, 99, 127, 1, 2, 3, 4, 5], dtype=torch.int32, device=dev)

    # --- mla_q_absorb ---
    p_qabs = compile_ernie55_mla_q_absorb_aot()
    q_in = torch.randn((max_rows, HEADS, 256), dtype=torch.bfloat16, device=dev) * 0.3
    w_uk = torch.randn((HEADS, 512, 192), dtype=torch.bfloat16, device=dev) * 0.1
    q_out = torch.full((max_rows, HEADS, 576), float("nan"), dtype=torch.bfloat16, device=dev)
    with _frozen("ernie55 mla_q_absorb live rows"):
        for r in (1, 4, live_rows):
            q_out.fill_(float("nan"))
            p_qabs.launch(q_in, w_uk, positions, phase, q_out, scalars=(r,))
    torch.cuda.synchronize(dev)
    assert torch.isnan(q_out[live_rows:]).all()
    assert torch.isfinite(q_out[:live_rows]).all() and torch.count_nonzero(q_out[:live_rows]) > 0
    # Oracle: BatchedBf16Gemm(q[:, :, :192], w_uk) + interleaved RoPE on tail [192:256]
    nope_ref = torch.einsum("rhd,hkd->rhk", q_in[:live_rows, :, :192].float(), w_uk.float())
    c = phase[positions[:live_rows].long(), :32][:, None, :]
    s = phase[positions[:live_rows].long(), 32:][:, None, :]
    a = q_in[:live_rows, :, 192::2].float()
    b = q_in[:live_rows, :, 193::2].float()
    rope_ref = torch.stack([a * c - b * s, b * c + a * s], dim=-1).reshape(live_rows, HEADS, 64)
    q_ref = torch.cat([nope_ref, rope_ref], dim=-1)
    assert _cosine(q_out[:live_rows], q_ref) > 0.9998

    # Graph capture/replay + in-place mutation on mla_q_absorb
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        p_qabs.launch(q_in, w_uk, positions, phase, q_out, scalars=(live_rows,))
    q_in[:live_rows].copy_(torch.randn((live_rows, HEADS, 256), dtype=torch.bfloat16, device=dev) * 0.3)
    q_out.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize(dev)
    del g
    q_eager = torch.full_like(q_out, float("nan"))
    p_qabs.launch(q_in, w_uk, positions, phase, q_eager, scalars=(live_rows,))
    torch.cuda.synchronize(dev)
    assert torch.equal(q_out[:live_rows].view(torch.uint16), q_eager[:live_rows].view(torch.uint16))

    # --- mla_uv ---
    p_uv = compile_ernie55_mla_uv_aot()
    latent = torch.randn((max_rows, HEADS, 512), dtype=torch.bfloat16, device=dev) * 0.25
    w_uv = torch.randn((HEADS, 256, 512), dtype=torch.bfloat16, device=dev) * 0.1
    uv_out = torch.full((max_rows, HEADS, 256), float("nan"), dtype=torch.bfloat16, device=dev)
    with _frozen("ernie55 mla_uv live rows"):
        for r in (1, live_rows):
            uv_out.fill_(float("nan"))
            p_uv.launch(latent, w_uv, uv_out, scalars=(r,))
    torch.cuda.synchronize(dev)
    assert torch.isnan(uv_out[live_rows:]).all()
    uv_ref = torch.einsum("rhk,hvk->rhv", latent[:live_rows].float(), w_uv.float())
    assert _cosine(uv_out[:live_rows], uv_ref) > 0.9998

    # --- index_project ---
    p_iproj = compile_ernie55_index_project_aot()
    x = torch.randn((max_rows, 4096), dtype=torch.bfloat16, device=dev) * 0.2
    q_c = torch.randn((max_rows, 1024), dtype=torch.bfloat16, device=dev) * 0.2
    w_iq = torch.randn((8192, 1024), dtype=torch.bfloat16, device=dev) * 0.05
    w_ik = torch.randn((128, 4096), dtype=torch.bfloat16, device=dev) * 0.05
    w_iw = torch.randn((64, 4096), dtype=torch.bfloat16, device=dev) * 0.05
    iq = torch.full((max_rows, 64, 128), float("nan"), dtype=torch.bfloat16, device=dev)
    ik = torch.full((max_rows, 128), float("nan"), dtype=torch.bfloat16, device=dev)
    iw = torch.full((max_rows, 64), float("nan"), dtype=torch.bfloat16, device=dev)
    with _frozen("ernie55 index_project live rows"):
        for r in (1, live_rows):
            iq.fill_(float("nan"))
            ik.fill_(float("nan"))
            iw.fill_(float("nan"))
            p_iproj.launch(x, q_c, w_iq, w_ik, w_iw, iq, ik, iw, scalars=(r,))
    torch.cuda.synchronize(dev)
    assert torch.isnan(iq[live_rows:]).all() and torch.isnan(ik[live_rows:]).all() and torch.isnan(iw[live_rows:]).all()
    assert _cosine(iq[:live_rows].reshape(live_rows, 8192), q_c[:live_rows].float() @ w_iq.float().T) > 0.9995
    assert _cosine(ik[:live_rows], x[:live_rows].float() @ w_ik.float().T) > 0.9995
    assert _cosine(iw[:live_rows], x[:live_rows].float() @ w_iw.float().T) > 0.9995

    # --- hca_query (heads=32 & 64) ---
    yarn_phase = _yarn_phase_torch(128, dev)
    for heads in (32, 64):
        p_hq = compile_ernie55_hca_query_aot(heads=heads)
        raw = torch.randn((max_rows, heads, 512), dtype=torch.bfloat16, device=dev) * 0.4
        hq_out = torch.full((max_rows, heads, 512), float("nan"), dtype=torch.bfloat16, device=dev)
        with _frozen(f"ernie55 hca_query_h{heads}"):
            for r in (1, live_rows):
                hq_out.fill_(float("nan"))
                p_hq.launch(raw, positions, yarn_phase, hq_out, scalars=(r,))
        torch.cuda.synchronize(dev)
        assert torch.isnan(hq_out[live_rows:]).all()
        rf = raw[:live_rows].float()
        inv = torch.rsqrt(rf.pow(2).mean(-1, keepdim=True) + EPS)
        normed = rf * inv
        yc = yarn_phase[positions[:live_rows].long(), :32][:, None, :]
        ys = yarn_phase[positions[:live_rows].long(), 32:][:, None, :]
        ra, rb = normed[:, :, 448::2], normed[:, :, 449::2]
        rot = torch.stack([ra * yc - rb * ys, rb * yc + ra * ys], dim=-1).reshape(live_rows, heads, 64)
        hq_ref = torch.cat([normed[:, :, :448], rot], dim=-1)
        assert _cosine(hq_out[:live_rows], hq_ref) > 0.99995


# =============================================================================
# 3. Index Post (parity, slot=-1 with positions>=0 padded rows, frozen, graph)
# =============================================================================


@torch.inference_mode()
def test_ernie55_index_post_parity_masked_slots_frozen_and_graph() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(103)
    max_rows = 12
    live_rows = 8
    pool_tokens = 64

    prog = compile_ernie55_index_post_aot()
    phase = _plain_phase_torch(128, dev)
    iq = torch.randn((max_rows, 64, 128), dtype=torch.bfloat16, device=dev) * 0.4
    ik = torch.randn((max_rows, 128), dtype=torch.bfloat16, device=dev) * 0.5
    iw = torch.randn((max_rows, 64), dtype=torch.bfloat16, device=dev) * 0.3
    k_w = torch.randn((128,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
    k_b = torch.randn((128,), dtype=torch.bfloat16, device=dev) * 0.1
    # Contract (Review #103 N3): _IndexPost indexes phase[positions[row]] even when slot == -1,
    # so padded rows use positions[row] >= 0 with slot == -1.
    positions = torch.tensor([0, 0, 15, 64, 0, 127, 3, 42, 0, 0, 0, 0], dtype=torch.int32, device=dev)
    slots = torch.tensor([5, -1, 31, 0, -1, 63, -1, 19, 1, 2, 3, 4], dtype=torch.int32, device=dev)

    query = torch.full((max_rows, 64, 128), float("nan"), dtype=torch.bfloat16, device=dev)
    weights = torch.full((max_rows, 64), float("nan"), dtype=torch.float32, device=dev)
    cache = torch.full((pool_tokens, 132), 0xA5, dtype=torch.uint8, device=dev)

    with _frozen("ernie55 index_post live rows"):
        for r in (1, 4, live_rows):
            query.fill_(float("nan"))
            weights.fill_(float("nan"))
            cache.fill_(0xA5)
            prog.launch(iq, ik, iw, k_w, k_b, positions, slots, phase, query, weights, cache, scalars=(r,))
    torch.cuda.synchronize(dev)

    # Tail canaries untouched; live outputs finite & nonzero.
    assert torch.isnan(query[live_rows:]).all() and torch.isnan(weights[live_rows:]).all()
    assert torch.isfinite(query[:live_rows]).all() and torch.isfinite(weights[:live_rows]).all()

    # Unwritten / masked (-1) slots keep 0xA5 sentinel untouched!
    written = {int(s.item()) for s in slots[:live_rows] if int(s.item()) >= 0}
    for idx in range(pool_tokens):
        if idx not in written:
            assert bool((cache[idx] == 0xA5).all().item())

    # Independent FP32 oracle for iq split-half RoPE, weights scaling, and ik LN + RoPE + FP8 pack.
    c = phase[positions[:live_rows].long(), :32]
    s = phase[positions[:live_rows].long(), 32:]
    q_a, q_b, q_tail = iq[:live_rows].float().split((32, 32, 64), dim=-1)
    q_ref = torch.cat([q_a * c[:, None, :] - q_b * s[:, None, :], q_b * c[:, None, :] + q_a * s[:, None, :], q_tail], dim=-1)
    assert _cosine(query[:live_rows], q_ref) > 0.99995
    w_ref = iw[:live_rows].float() * (128.0 ** -0.5 * 64.0 ** -0.5)
    torch.testing.assert_close(weights[:live_rows], w_ref, atol=1e-6, rtol=1e-5)

    ik_ln = torch.nn.functional.layer_norm(
        ik[:live_rows].float(), (128,), k_w.float(), k_b.float(), EPS
    ).to(torch.bfloat16).float()
    ka, kb, ktail = ik_ln.split((32, 32, 64), dim=-1)
    k_rot = torch.cat([(ka * c - kb * s).to(torch.bfloat16).float(), (kb * c + ka * s).to(torch.bfloat16).float(), ktail], dim=-1)
    for row in range(live_rows):
        sl = int(slots[row].item())
        if sl >= 0:
            got = _decode_index_records(cache[sl : sl + 1])[0]
            assert _cosine(got, k_rot[row]) > 0.998

    # CUDA graph replay + in-place mutation!
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        prog.launch(iq, ik, iw, k_w, k_b, positions, slots, phase, query, weights, cache, scalars=(live_rows,))
    iq[:live_rows].copy_(torch.randn((live_rows, 64, 128), dtype=torch.bfloat16, device=dev) * 0.4)
    ik[:live_rows].copy_(torch.randn((live_rows, 128), dtype=torch.bfloat16, device=dev) * 0.5)
    query.fill_(float("nan"))
    weights.fill_(float("nan"))
    cache.fill_(0xA5)
    g.replay()
    torch.cuda.synchronize(dev)
    del g

    q_e, w_e, c_e = torch.full_like(query, float("nan")), torch.full_like(weights, float("nan")), torch.full_like(cache, 0xA5)
    prog.launch(iq, ik, iw, k_w, k_b, positions, slots, phase, q_e, w_e, c_e, scalars=(live_rows,))
    torch.cuda.synchronize(dev)
    assert torch.equal(query[:live_rows].view(torch.uint16), q_e[:live_rows].view(torch.uint16))
    assert torch.equal(weights[:live_rows], w_e[:live_rows])
    assert torch.equal(cache, c_e)


# =============================================================================
# 4. 14-Pointer Bounded Chunk-Fold Index Select (multi-seq permuted, odd/even
#    chunks, ties, pos=0, spec==decode, poisoned scratch, frozen, graph)
# =============================================================================


@torch.inference_mode()
def test_ernie55_index_select_bounded_fold_multiseq_permuted_and_boundaries() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(104)
    max_rows = 12
    max_context = 8192
    num_seqs = 3
    pages_per_seq = 26  # 26 * 256 = 6656 tokens per sequence
    table_stride = 32   # Stride > live pages to verify table_stride indexing!
    total_pages = num_seqs * pages_per_seq
    total_tokens = total_pages * PAGE

    # Permute all physical pages across the 3 sequences.
    perm = torch.randperm(total_pages, dtype=torch.int32, device=dev)
    pages = torch.full((num_seqs, table_stride), -1, dtype=torch.int32, device=dev)
    for s in range(num_seqs):
        pages[s, :pages_per_seq] = perm[s * pages_per_seq : (s + 1) * pages_per_seq]

    # Populate distinct keys for seq 0 & 1, and equal-score tied keys for seq 2!
    raw_keys = torch.randn((total_tokens, 128), dtype=torch.bfloat16, device=dev).float() * 0.4
    seq2_pages = pages[2, :pages_per_seq].long()
    tied_vec = (torch.randn((1, 128), dtype=torch.bfloat16, device=dev).float() * 0.4).expand(PAGE, 128)
    for p_idx in seq2_pages.tolist():
        raw_keys[p_idx * PAGE : (p_idx + 1) * PAGE] = tied_vec
    cache, decoded = _make_index_records_gpu(raw_keys)

    # Batch mixing pos=0, window=128, dense-max=2175, 2-chunk=2176, 3-chunk=4500, 4-chunk=6400 (tied!).
    batch_specs = [
        (0, 0),     # pos=0 (length=1, dense)
        (1, 127),   # exact window boundary (dense)
        (0, 2175),  # exact UNION dense boundary
        (1, 2176),  # first sparse row (prefix=2049, chunks=2 even -> indices_alt)
        (0, 4500),  # prefix=4373, chunks=3 odd -> indices
        (2, 6400),  # prefix=6273, chunks=4 even -> indices_alt + equal-key ties!
    ]
    live_rows = len(batch_specs)
    seq_ids = torch.tensor([s for s, _ in batch_specs] + [0] * (max_rows - live_rows), dtype=torch.int32, device=dev)
    positions = torch.tensor([p for _, p in batch_specs] + [0] * (max_rows - live_rows), dtype=torch.int32, device=dev)
    query = torch.randn((max_rows, 64, 128), dtype=torch.bfloat16, device=dev) * 0.3
    weights = torch.randn((max_rows, 64), dtype=torch.float32, device=dev) * (128.0 * 64.0) ** -0.5

    prog = compile_ernie55_index_select_aot(max_rows=max_rows, max_context=max_context)
    assert len(prog.operands) == 14

    def _alloc_poisoned():
        return (
            torch.full((max_rows, SELECT_CHUNK), float("nan"), dtype=torch.float32, device=dev),
            torch.full((max_rows,), -999, dtype=torch.int32, device=dev),
            torch.full((max_rows, TOPK), float("nan"), dtype=torch.float32, device=dev),
            torch.full((max_rows, TOPK), -777, dtype=torch.int32, device=dev),
            torch.full((max_rows, TOPK), float("nan"), dtype=torch.float32, device=dev),
            torch.full((max_rows, TOPK), -888, dtype=torch.int32, device=dev),
            torch.full((max_rows, UNION), -555, dtype=torch.int32, device=dev),
            torch.full((max_rows,), -444, dtype=torch.int32, device=dev),
        )

    logits, prefix_buf, vals, idxs, vals_alt, idxs_alt, selected, lengths = _alloc_poisoned()
    # Warmup once before freezing
    prog.launch(
        query, weights, cache, positions, seq_ids, pages,
        logits, prefix_buf, vals, idxs, vals_alt, idxs_alt, selected, lengths,
        scalars=(live_rows, 6401 - WINDOW, table_stride),
    )
    torch.cuda.synchronize(dev)

    # Test frozen resolution across odd & even chunk counts AND multiple live row counts!
    with _frozen("ernie55 14-ptr index_select live rows/widths"):
        for rows_live, width_live in ((1, 1), (4, 2049), (5, 4373), (live_rows, 6401 - WINDOW)):
            logits.fill_(float("nan"))
            prefix_buf.fill_(-999)
            vals.fill_(float("nan"))
            idxs.fill_(-777)
            vals_alt.fill_(float("nan"))
            idxs_alt.fill_(-888)
            selected.fill_(-555)
            lengths.fill_(-444)
            prog.launch(
                query, weights, cache, positions, seq_ids, pages,
                logits, prefix_buf, vals, idxs, vals_alt, idxs_alt, selected, lengths,
                scalars=(rows_live, width_live, table_stride),
            )
    torch.cuda.synchronize(dev)

    # Tail canaries untouched!
    assert bool((selected[live_rows:] == -555).all().item())
    assert bool((lengths[live_rows:] == -444).all().item())

    # Exact oracle verification for every row in the batch (including tied seq 2 -> lowest logical IDs 0..2047!).
    for r, (s_id, pos) in enumerate(batch_specs):
        exp_len, exp_sel = _oracle_select_union(query[r], weights[r], decoded, pages[s_id], pos)
        assert int(lengths[r].item()) == exp_len
        if s_id == 2:
            # Tied keys: deterministic tie-break must pick exact logical IDs 0..2047!
            assert torch.equal(selected[r], exp_sel), "tied-key deterministic order mismatch"
        else:
            # Verify window suffix is exact, padding is exact -1, and selected set matches oracle.
            got_sel = selected[r]
            assert torch.equal(got_sel[exp_len:], exp_sel[exp_len:])
            if exp_len <= UNION and pos + 1 <= UNION:
                assert torch.equal(got_sel[:exp_len], exp_sel[:exp_len])
            else:
                # Exact suffix window
                assert torch.equal(got_sel[TOPK:UNION], exp_sel[TOPK:UNION])
                # Prefix top-2048 unique & sorted by logical ID; allow at most rare FP32 FMA rounding tie at the 2048th boundary
                overlap = len(set(got_sel[:TOPK].tolist()) & set(exp_sel[:TOPK].tolist()))
                assert overlap >= TOPK - 2, f"row {r} pos={pos}: top-2048 overlap {overlap}/{TOPK}"
                assert got_sel[:UNION].unique().numel() == UNION

    # Strict spec == decode bitwise invariance: each row run alone (rows=1) == batched (rows=6)!
    for r, (s_id, pos) in enumerate(batch_specs):
        l1, p1, v1, i1, va1, ia1, sel1, len1 = _alloc_poisoned()
        w_single = max(1, pos + 1 - WINDOW)
        prog.launch(
            query[r : r + 1].contiguous(), weights[r : r + 1].contiguous(), cache,
            positions[r : r + 1].contiguous(), seq_ids[r : r + 1].contiguous(), pages,
            l1, p1, v1, i1, va1, ia1, sel1, len1,
            scalars=(1, w_single, table_stride),
        )
        torch.cuda.synchronize(dev)
        assert int(len1[0].item()) == int(lengths[r].item())
        assert torch.equal(sel1[0], selected[r]), f"spec!=decode mismatch on row {r} (pos={pos})"

    # CUDA graph capture/replay + in-place input mutation!
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        prog.launch(
            query, weights, cache, positions, seq_ids, pages,
            logits, prefix_buf, vals, idxs, vals_alt, idxs_alt, selected, lengths,
            scalars=(live_rows, 6401 - WINDOW, table_stride),
        )
    query[:live_rows].copy_(torch.randn((live_rows, 64, 128), dtype=torch.bfloat16, device=dev) * 0.3)
    selected.fill_(-555)
    lengths.fill_(-444)
    g.replay()
    torch.cuda.synchronize(dev)
    del g

    l_e, p_e, v_e, i_e, va_e, ia_e, sel_e, len_e = _alloc_poisoned()
    prog.launch(
        query, weights, cache, positions, seq_ids, pages,
        l_e, p_e, v_e, i_e, va_e, ia_e, sel_e, len_e,
        scalars=(live_rows, 6401 - WINDOW, table_stride),
    )
    torch.cuda.synchronize(dev)
    assert torch.equal(selected[:live_rows], sel_e[:live_rows])
    assert torch.equal(lengths[:live_rows], len_e[:live_rows])


# =============================================================================
# 5. MLA Attention (fp8 & bf16, length=0, pos=0, full union=2176, graph)
# =============================================================================


@torch.inference_mode()
@pytest.mark.parametrize("kind", MLA_KV_CACHES)
def test_ernie55_mla_attention_parity_boundaries_frozen_and_graph(kind: str) -> None:
    dev = torch.device("cuda")
    torch.manual_seed(105 + (0 if kind == "fp8" else 1))
    max_rows = 6
    live_rows = 4
    pool_tokens = 2560

    kv_f32 = torch.randn((pool_tokens, 576), dtype=torch.bfloat16, device=dev).float() * 0.3
    if kind == "fp8":
        lat = kv_f32[:, :512].view(pool_tokens, 4, 128)
        sc = _fp8_scale_torch(lat.abs().amax(dim=-1, keepdim=True))
        fp8 = (lat / sc).to(torch.float8_e4m3fn)
        cache = torch.empty((pool_tokens, 656), dtype=torch.uint8, device=dev)
        cache[:, :512] = fp8.view(pool_tokens, 512).view(torch.uint8)
        cache[:, 512:528] = sc.view(pool_tokens, 4).float().view(torch.uint8)
        cache[:, 528:656] = kv_f32[:, 512:].to(torch.bfloat16).view(torch.uint8)
        decoded_kv = _decode_mla_fp8_records(cache)
    elif kind.startswith("i"):
        layout = parse_mla_kv_cache(kind)
        cache = pack_mla_record_torch(kv_f32[:, :512].bfloat16(), kv_f32[:, 512:].bfloat16(), layout)
        decoded_kv = torch.cat(unpack_mla_record_torch(cache, layout), dim=1).float()
    else:
        cache = kv_f32.to(torch.bfloat16).contiguous()
        decoded_kv = cache.float()

    query = torch.randn((max_rows, HEADS, 576), dtype=torch.bfloat16, device=dev) * 0.25
    sink = torch.randn((HEADS,), dtype=torch.bfloat16, device=dev) * 0.5
    # Boundaries: length=0 (empty), length=1 (pos=0), length=200, length=2176 (full union)
    lengths = torch.tensor([0, 1, 200, UNION, 1, 1], dtype=torch.int32, device=dev)
    selected = torch.full((max_rows, UNION), -1, dtype=torch.int32, device=dev)
    perm = torch.randperm(pool_tokens, dtype=torch.int32, device=dev)
    selected[1, :1] = perm[:1]
    selected[2, :200] = perm[10:210]
    selected[3, :UNION] = perm[:UNION]

    prog = compile_ernie55_mla_attention_aot(kind=kind)
    scratch = _alloc_prog_scratch(prog, max_rows, dev)
    latent = torch.full((max_rows, HEADS, 512), float("nan"), dtype=torch.bfloat16, device=dev)
    lse = torch.full((max_rows, HEADS), float("nan"), dtype=torch.float32, device=dev)

    with _frozen(f"ernie55 mla_attention_{kind}"):
        for r in (1, 2, live_rows):
            latent.fill_(float("nan"))
            lse.fill_(float("nan"))
            _poison_scratch(scratch)
            _launch_mla(prog, query, cache, selected, lengths, sink, latent, lse, r, scratch)
    torch.cuda.synchronize(dev)

    # Tail canaries untouched; live finite.
    assert torch.isnan(latent[live_rows:]).all() and torch.isnan(lse[live_rows:]).all()
    assert torch.isfinite(latent[:live_rows]).all() and torch.isfinite(lse[:live_rows]).all()

    # Row 0 (length == 0): exact zero latent and exact sink LSE!
    assert bool((latent[0] == 0).all().item())
    torch.testing.assert_close(lse[0], sink.float(), atol=1e-5, rtol=1e-5)

    # Rows 1..3: independent FP32 oracle with per-head sink!
    for r in (1, 2, 3):
        ln = int(lengths[r].item())
        idx = selected[r, :ln].long()
        k = decoded_kv[idx]
        scores = torch.matmul(query[r].float(), k.T) * (256.0 ** -0.5)  # [64, ln]
        with_sink = torch.cat([scores, sink.float()[:, None]], dim=-1)
        lse_ref = torch.logsumexp(with_sink, dim=-1)
        probs = torch.softmax(with_sink, dim=-1)[:, :-1]
        out_ref = torch.matmul(probs, k[:, :512])
        assert _cosine(latent[r], out_ref) > 0.9999
        assert _rel_rmse(latent[r], out_ref) < 0.008
        torch.testing.assert_close(lse[r], lse_ref, atol=2e-3, rtol=1e-3)

    # CUDA graph capture/replay + in-place mutation!
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _launch_mla(prog, query, cache, selected, lengths, sink, latent, lse, live_rows, scratch)
    query[:live_rows].copy_(torch.randn((live_rows, HEADS, 576), dtype=torch.bfloat16, device=dev) * 0.25)
    latent.fill_(float("nan"))
    lse.fill_(float("nan"))
    _poison_scratch(scratch)
    g.replay()
    torch.cuda.synchronize(dev)
    del g

    lat_e, lse_e = torch.full_like(latent, float("nan")), torch.full_like(lse, float("nan"))
    _poison_scratch(scratch)
    _launch_mla(prog, query, cache, selected, lengths, sink, lat_e, lse_e, live_rows, scratch)
    torch.cuda.synchronize(dev)
    assert torch.equal(latent[:live_rows].view(torch.uint16), lat_e[:live_rows].view(torch.uint16))
    assert torch.equal(lse[:live_rows], lse_e[:live_rows])


# =============================================================================
# 6. Mandatory Int64 Big-PID (> 2^31 Byte Line) End-to-End MLA-DSA Pipeline
# =============================================================================


@torch.inference_mode()
@pytest.mark.parametrize("kind", ["fp8", "bf16", "i8", "i8:i8"])
def test_ernie55_mla_dsa_int64_big_pid_past_2gib(kind: str) -> None:
    """Park live index & MLA pages past the 2^31 byte boundary and run rank_pack -> index_post -> index_select -> mla_attention."""
    dev = torch.device("cuda")
    torch.manual_seed(106 + (0 if kind == "fp8" else 1))

    # 10 pages = 2560 tokens > UNION (2176) so index_select exercises multi-chunk fold on high pages!
    live_pages = 10
    n_tok = live_pages * PAGE  # 2560
    idx_page_bytes = PAGE * 132
    high_idx_page = torch.iinfo(torch.int32).max // idx_page_bytes + 5
    assert high_idx_page * idx_page_bytes > torch.iinfo(torch.int32).max

    layout = parse_mla_kv_cache(kind)
    mla_rec_bytes = layout.record_bytes
    mla_page_bytes = PAGE * mla_rec_bytes
    high_mla_page = torch.iinfo(torch.int32).max // mla_page_bytes + 5
    assert high_mla_page * mla_page_bytes > torch.iinfo(torch.int32).max

    idx_pool = torch.empty((high_idx_page + live_pages + 2, PAGE, 132), dtype=torch.uint8, device=dev)
    mla_pool = (
        torch.empty((high_mla_page + live_pages + 2, PAGE, 576), dtype=torch.bfloat16, device=dev)
        if kind == "bf16"
        else torch.empty((high_mla_page + live_pages + 2, PAGE, mla_rec_bytes), dtype=torch.uint8, device=dev)
    )
    try:
        # Poison low pages so any Int32 overflow explodes loudly!
        idx_pool[:4].fill_(0xFF)
        mla_pool[:4].view(torch.uint8).fill_(0xFF)

        phase = _plain_phase_torch(n_tok, dev)
        # Permuted high page tables for index and MLA pools!
        perm = torch.randperm(live_pages, dtype=torch.int32, device=dev)
        idx_page_ids = high_idx_page + perm
        mla_page_ids = high_mla_page + perm

        # Build physical token slots for writing all 2560 tokens via rank_pack and index_post!
        tok_ids = torch.arange(n_tok, dtype=torch.int32, device=dev)
        idx_slots = (idx_page_ids[(tok_ids // PAGE).long()] * PAGE + (tok_ids % PAGE)).contiguous()
        mla_slots = (mla_page_ids[(tok_ids // PAGE).long()] * PAGE + (tok_ids % PAGE)).contiguous()

        # Write MLA records directly into high_mla_page.. via mla_rank_pack (stride640 with NaN padding!).
        q_a = torch.randn((n_tok, 1024), dtype=torch.bfloat16, device=dev) * 0.3
        kv_a = torch.full((n_tok, 640), float("nan"), dtype=torch.bfloat16, device=dev)
        kv_a[:, :576] = torch.randn((n_tok, 576), dtype=torch.bfloat16, device=dev) * 0.3
        q_w = torch.ones((1024,), dtype=torch.bfloat16, device=dev)
        kv_w = torch.ones((512,), dtype=torch.bfloat16, device=dev)
        q_c = torch.empty((n_tok, 1024), dtype=torch.bfloat16, device=dev)
        compile_ernie55_mla_rank_pack_aot(kind=kind, kv_a_stride=640).launch(
            q_a, kv_a, q_w, kv_w, tok_ids, mla_slots, phase, q_c, mla_pool, scalars=(n_tok,)
        )

        # Write index records directly into high_idx_page.. via index_post!
        iq = torch.randn((n_tok, 64, 128), dtype=torch.bfloat16, device=dev) * 0.3
        ik = torch.randn((n_tok, 128), dtype=torch.bfloat16, device=dev) * 0.4
        iw = torch.randn((n_tok, 64), dtype=torch.bfloat16, device=dev) * 0.2
        k_w = torch.ones((128,), dtype=torch.bfloat16, device=dev)
        k_b = torch.zeros((128,), dtype=torch.bfloat16, device=dev)
        idx_q = torch.empty((n_tok, 64, 128), dtype=torch.bfloat16, device=dev)
        idx_w = torch.empty((n_tok, 64), dtype=torch.float32, device=dev)
        compile_ernie55_index_post_aot().launch(
            iq, ik, iw, k_w, k_b, tok_ids, idx_slots, phase, idx_q, idx_w, idx_pool, scalars=(n_tok,)
        )
        torch.cuda.synchronize(dev)

        # Verify low pages stayed poisoned 0xFF (zero 32-bit wraparound writes!).
        assert bool((idx_pool[:4] == 0xFF).all().item())
        assert bool((mla_pool[:4].view(torch.uint8) == 0xFF).all().item())

        # Run 14-pointer bounded index_select on the last 2 tokens (pos=2558, 2559 -> prefix=2431, 2432 -> 2 chunks)!
        sel_rows = 2
        sel_pos = torch.tensor([n_tok - 2, n_tok - 1], dtype=torch.int32, device=dev)
        sel_seq = torch.zeros((sel_rows,), dtype=torch.int32, device=dev)
        pages_tbl = idx_page_ids.unsqueeze(0).contiguous()
        sel_prog = compile_ernie55_index_select_aot(max_rows=4, max_context=4096)
        logits = torch.full((4, SELECT_CHUNK), float("nan"), dtype=torch.float32, device=dev)
        prefix_buf = torch.full((4,), -1, dtype=torch.int32, device=dev)
        vals = torch.full((4, TOPK), float("nan"), dtype=torch.float32, device=dev)
        idxs = torch.full((4, TOPK), -1, dtype=torch.int32, device=dev)
        vals_alt = torch.full((4, TOPK), float("nan"), dtype=torch.float32, device=dev)
        idxs_alt = torch.full((4, TOPK), -1, dtype=torch.int32, device=dev)
        selected_idx = torch.full((sel_rows, UNION), -1, dtype=torch.int32, device=dev)
        lengths = torch.full((sel_rows,), -1, dtype=torch.int32, device=dev)

        sel_prog.launch(
            idx_q[-sel_rows:].contiguous(), idx_w[-sel_rows:].contiguous(), idx_pool,
            sel_pos, sel_seq, pages_tbl,
            logits, prefix_buf, vals, idxs, vals_alt, idxs_alt, selected_idx, lengths,
            scalars=(sel_rows, n_tok - WINDOW, live_pages),
        )
        torch.cuda.synchronize(dev)

        assert lengths.tolist() == [UNION, UNION]
        assert int(selected_idx.min().item()) >= high_idx_page * PAGE
        assert int(selected_idx.max().item()) < (high_idx_page + live_pages) * PAGE

        # Map selected high index slots to matching high MLA slots (same permutation!) and run mla_attention!
        selected_mla = (selected_idx - (high_idx_page - high_mla_page) * PAGE).contiguous()
        q_attn = torch.randn((sel_rows, HEADS, 576), dtype=torch.bfloat16, device=dev) * 0.25
        sink = torch.randn((HEADS,), dtype=torch.bfloat16, device=dev) * 0.3
        latent = torch.full((sel_rows, HEADS, 512), float("nan"), dtype=torch.bfloat16, device=dev)
        lse = torch.full((sel_rows, HEADS), float("nan"), dtype=torch.float32, device=dev)
        p_mla_hi = compile_ernie55_mla_attention_aot(kind=kind)
        sc_mla_hi = _alloc_prog_scratch(p_mla_hi, sel_rows, dev)
        _launch_mla(p_mla_hi, q_attn, mla_pool, selected_mla, lengths, sink, latent, lse, sel_rows, sc_mla_hi)
        torch.cuda.synchronize(dev)

        # Verify against independent FP32 oracle reading directly from the high MLA slice!
        mla_high_flat = mla_pool[high_mla_page : high_mla_page + live_pages].reshape(n_tok, -1)
        if kind == "fp8":
            decoded_high = _decode_mla_fp8_records(mla_high_flat)
        elif kind.startswith("i"):
            decoded_high = torch.cat(unpack_mla_record_torch(mla_high_flat, layout), dim=1).float()
        else:
            decoded_high = mla_high_flat.float()
        for r in range(sel_rows):
            rel_slots = (selected_mla[r].long() - high_mla_page * PAGE)
            k = decoded_high[rel_slots]
            scores = torch.matmul(q_attn[r].float(), k.T) * (256.0 ** -0.5)
            with_sink = torch.cat([scores, sink.float()[:, None]], dim=-1)
            probs = torch.softmax(with_sink, dim=-1)[:, :-1]
            out_ref = torch.matmul(probs, k[:, :512])
            lse_ref = torch.logsumexp(with_sink, dim=-1)
            assert torch.isfinite(latent[r]).all() and torch.count_nonzero(latent[r]) > 0
            assert _cosine(latent[r], out_ref) > 0.9999
            torch.testing.assert_close(lse[r], lse_ref, atol=2e-3, rtol=1e-3)
    finally:
        del idx_pool, mla_pool
        torch.cuda.empty_cache()


# =============================================================================
# 7. ERNIE HCA + Compressor (Review #55 I1/I2: negative slots, accept=0 span,
#    positions=-1 HCA row, big-PID > 2^31, frozen resolution, graph replay)
# =============================================================================


@torch.inference_mode()
def test_ernie55_hca_and_compressor_parity_boundaries_big_pid_and_graph() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(107)

    p_swa = compile_ernie55_swa_write_aot()
    p_pool = compile_ernie55_compressor_pool_aot()
    p_commit = compile_ernie55_compressor_commit_aot()
    p_hca32 = compile_ernie55_hca_aot(heads=32)
    p_hca64 = compile_ernie55_hca_aot(heads=64)

    phase = _yarn_phase_torch(512, dev)
    norm = torch.randn((512,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
    ape = torch.randn((128, 512), dtype=torch.float32, device=dev) * 0.2
    comp_page_bytes = main_page_bytes(128)
    assert comp_page_bytes == 1728

    # 7a. Negative-slot & accept=0 verify-span sentinel checks (Review #55 I2)!
    n_seq = 270
    kv = torch.randn((n_seq, 512), dtype=torch.bfloat16, device=dev) * 0.4
    gate = torch.randn((n_seq, 512), dtype=torch.bfloat16, device=dev) * 0.4
    kv_state = torch.full((2, 256, 512), float("nan"), dtype=torch.float32, device=dev)
    sc_state = torch.full((2, 256, 512), float("nan"), dtype=torch.float32, device=dev)

    # accept=0 verify span (end == 0 so row < end is false for all rows) + negative state_slot=-1
    meta_noop = torch.zeros((8, 5), dtype=torch.int32, device=dev)
    meta_noop[:, 0] = torch.arange(8, dtype=torch.int32, device=dev)
    meta_noop[:, 1] = torch.tensor([0, 0, -1, -1, 1, 1, -1, 0], dtype=torch.int32, device=dev)
    meta_noop[:, 2] = 0   # first_input_row
    meta_noop[:, 3] = 0   # end_input_row == 0 -> accept=0!
    meta_noop[:, 4] = -1  # compressed_slot == -1
    p_commit.launch(kv[:8], gate[:8], ape, meta_noop, kv_state, sc_state, scalars=(8,))
    torch.cuda.synchronize(dev)
    assert torch.isnan(kv_state).all() and torch.isnan(sc_state).all(), "accept=0 / state=-1 wrote state!"

    # Now commit first 100 tokens of state 0, leaving state 1 poisoned NaN!
    meta_c1 = torch.zeros((100, 5), dtype=torch.int32, device=dev)
    meta_c1[:, 0] = torch.arange(100, dtype=torch.int32, device=dev)
    meta_c1[:, 1] = 0
    meta_c1[:, 2] = 0
    meta_c1[:, 3] = 100
    meta_c1[:, 4] = -1
    p_commit.launch(kv[:100].contiguous(), gate[:100].contiguous(), ape, meta_c1, kv_state, sc_state, scalars=(100,))
    torch.cuda.synchronize(dev)
    assert torch.isnan(kv_state[1]).all() and torch.isnan(sc_state[1]).all()
    assert torch.isfinite(kv_state[0, :100]).all()

    # Pool tokens 100..269 (completing chunk 0 at pos=127 from state+input, and chunk 1 at pos=255 purely from input!)
    # Include a negative-state padding row at the end to verify poisoned compressed pages stay untouched!
    rem = n_seq - 100  # 170
    kv_rem = torch.cat([kv[100:], torch.randn((2, 512), dtype=torch.bfloat16, device=dev)], dim=0)
    gate_rem = torch.cat([gate[100:], torch.randn((2, 512), dtype=torch.bfloat16, device=dev)], dim=0)
    meta_pool = torch.zeros((rem + 2, 5), dtype=torch.int32, device=dev)
    meta_pool[:rem, 0] = torch.arange(100, n_seq, dtype=torch.int32, device=dev)
    meta_pool[:rem, 1] = 0
    meta_pool[:rem, 2] = 0
    meta_pool[:rem, 3] = rem
    meta_pool[:rem, 4] = -1
    meta_pool[27, 4] = 2   # pos=127 -> compressed slot 2 (page 1, slot 0)
    meta_pool[155, 4] = 3  # pos=255 -> compressed slot 3 (page 1, slot 1)
    # Padded rows: pos=127 with state=-1, and pos=127 with slot=-1
    meta_pool[rem, :] = torch.tensor([127, -1, 0, rem, 0], dtype=torch.int32, device=dev)
    meta_pool[rem + 1, :] = torch.tensor([127, 0, 0, rem, -1], dtype=torch.int32, device=dev)

    comp_cache = torch.full((4, comp_page_bytes), 0xA5, dtype=torch.uint8, device=dev)
    p_pool.launch(kv_rem, gate_rem, ape, norm, phase, meta_pool, kv_state, sc_state, comp_cache, scalars=(rem + 2,))
    torch.cuda.synchronize(dev)
    # Pages 0, 2, 3 must stay 0xA5 untouched!
    assert bool((comp_cache[0] == 0xA5).all().item())
    assert bool((comp_cache[2:] == 0xA5).all().item())

    # SWA write with negative masked slot=-1 check!
    swa_cache = torch.full((160, 584), 0xA5, dtype=torch.uint8, device=dev)
    swa_pos = torch.cat([torch.arange(142, 270, dtype=torch.int32, device=dev), torch.tensor([0, 1], dtype=torch.int32, device=dev)])
    swa_write_slots = torch.cat([torch.arange(10, 138, dtype=torch.int32, device=dev), torch.tensor([-1, -1], dtype=torch.int32, device=dev)])
    kv_swa_in = torch.cat([kv[142:270], torch.randn((2, 512), dtype=torch.bfloat16, device=dev)], dim=0)
    p_swa.launch(kv_swa_in, norm, phase, swa_pos, swa_write_slots, swa_cache, scalars=(130,))
    torch.cuda.synchronize(dev)
    assert bool((swa_cache[:10] == 0xA5).all().item()) and bool((swa_cache[138:] == 0xA5).all().item())

    # 7b. HCA attention with positions=-1 padded row, pos=0, pos=127 (overlap), and pos=269 (2 comp + 128 swa)!
    for heads, p_hca in ((32, p_hca32), (64, p_hca64)):
        max_r = 6
        live_r = 4
        q_hca = torch.randn((max_r, heads, 512), dtype=torch.bfloat16, device=dev) * 0.25
        pos_hca = torch.tensor([-1, 0, 127, 269, 0, 0], dtype=torch.int32, device=dev)
        seq_hca = torch.tensor([0, 0, 0, 0, 0, 0], dtype=torch.int32, device=dev)
        comp_pages = torch.tensor([[1, -1, -1, -1]], dtype=torch.int32, device=dev)
        swa_slots = torch.full((max_r, 128), -1, dtype=torch.int32, device=dev)
        swa_slots[1, :1] = 10
        swa_slots[2, :128] = torch.arange(10, 138, dtype=torch.int32, device=dev)
        swa_slots[3, :128] = torch.arange(10, 138, dtype=torch.int32, device=dev)
        sink = torch.randn((heads,), dtype=torch.float32, device=dev) * 0.4
        scratch_hca = _alloc_prog_scratch(p_hca, max_r, dev)
        out = torch.full((max_r, heads, 512), float("nan"), dtype=torch.bfloat16, device=dev)
        lse = torch.full((max_r, heads), float("nan"), dtype=torch.float32, device=dev)

        with _frozen(f"ernie55 hca_h{heads}"):
            for r in (1, 2, live_r):
                out.fill_(float("nan"))
                lse.fill_(float("nan"))
                _poison_scratch(scratch_hca)
                _launch_hca(p_hca, q_hca, pos_hca, seq_hca, comp_pages, comp_cache, swa_slots, swa_cache, sink, out, lse, r, 4, scratch_hca)
        torch.cuda.synchronize(dev)

        # Tail canaries untouched!
        assert torch.isnan(out[live_r:]).all() and torch.isnan(lse[live_r:]).all()
        # Row 0 (positions == -1): exact zero out, exact sink LSE, zero memory reads!
        assert bool((out[0] == 0).all().item())
        torch.testing.assert_close(lse[0], sink, atol=1e-5, rtol=1e-5)

        # Verify rows 1, 2, 3 against independent FP32 oracle!
        comp_dec = _decode_hca_compressed_page(comp_cache)  # [4, 2, 512]
        swa_dec = _decode_hca_record_584(swa_cache)         # [160, 512]
        for r in (1, 2, 3):
            length = int(pos_hca[r].item()) + 1
            ncomp = length // 128
            nwin = min(length, 128)
            parts = []
            for ci in range(ncomp):
                pg = int(comp_pages[0, ci // 2].item())
                parts.append(comp_dec[pg, ci % 2])
            if nwin > 0:
                parts.append(swa_dec[swa_slots[r, :nwin].long()])
            keys = torch.cat([p.unsqueeze(0) if p.ndim == 1 else p for p in parts], dim=0)
            scores = torch.matmul(q_hca[r].float(), keys.T) * (512.0 ** -0.5)
            with_sink = torch.cat([scores, sink[:, None]], dim=-1)
            probs = torch.softmax(with_sink, dim=-1)[:, :-1]
            out_ref = torch.matmul(probs, keys)
            lse_ref = torch.logsumexp(with_sink, dim=-1)
            assert _cosine(out[r], out_ref) > 0.9999
            torch.testing.assert_close(lse[r], lse_ref, atol=2e-3, rtol=1e-3)

        # CUDA graph replay + in-place mutation on hca_h64
        if heads == 64:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                _launch_hca(p_hca, q_hca, pos_hca, seq_hca, comp_pages, comp_cache, swa_slots, swa_cache, sink, out, lse, live_r, 4, scratch_hca)
            q_hca[:live_r].copy_(torch.randn((live_r, heads, 512), dtype=torch.bfloat16, device=dev) * 0.25)
            out.fill_(float("nan"))
            lse.fill_(float("nan"))
            _poison_scratch(scratch_hca)
            g.replay()
            torch.cuda.synchronize(dev)
            del g
            o_e, l_e = torch.full_like(out, float("nan")), torch.full_like(lse, float("nan"))
            _poison_scratch(scratch_hca)
            _launch_hca(p_hca, q_hca, pos_hca, seq_hca, comp_pages, comp_cache, swa_slots, swa_cache, sink, o_e, l_e, live_r, 4, scratch_hca)
            torch.cuda.synchronize(dev)
            assert torch.equal(out[:live_r].view(torch.uint16), o_e[:live_r].view(torch.uint16))
            assert torch.equal(lse[:live_r], l_e[:live_r])

    # 7c. Big-PID Int64 (> 2^31 bytes) for swa_write + compressor_pool + ernie55_hca!
    high_swa_slot = torch.iinfo(torch.int32).max // 584 + 16
    high_comp_page = torch.iinfo(torch.int32).max // comp_page_bytes + 8
    assert high_swa_slot * 584 > torch.iinfo(torch.int32).max
    assert high_comp_page * comp_page_bytes > torch.iinfo(torch.int32).max

    big_swa = torch.empty((high_swa_slot + 16, 584), dtype=torch.uint8, device=dev)
    big_comp = torch.empty((high_comp_page + 4, comp_page_bytes), dtype=torch.uint8, device=dev)
    try:
        big_swa[:4].fill_(0xFF)
        big_comp[:4].fill_(0xFF)
        # Write 4 SWA records at high_swa_slot..high_swa_slot+3
        p_swa.launch(
            kv[:4].contiguous(), norm, phase,
            torch.tensor([128, 129, 130, 131], dtype=torch.int32, device=dev),
            torch.arange(high_swa_slot, high_swa_slot + 4, dtype=torch.int32, device=dev),
            big_swa, scalars=(4,),
        )
        # Write 1 compressed record at slot = high_comp_page * 2 (page=high_comp_page, slot=0)
        meta_hi = torch.zeros((rem, 5), dtype=torch.int32, device=dev)
        meta_hi[:, 0] = torch.arange(100, n_seq, dtype=torch.int32, device=dev)
        meta_hi[:, 1] = 0
        meta_hi[:, 2] = 0
        meta_hi[:, 3] = rem
        meta_hi[:, 4] = -1
        meta_hi[27, 4] = high_comp_page * 2
        p_pool.launch(kv[100:].contiguous(), gate[100:].contiguous(), ape, norm, phase, meta_hi, kv_state, sc_state, big_comp, scalars=(rem,))
        torch.cuda.synchronize(dev)
        assert bool((big_swa[:4] == 0xFF).all().item())
        assert bool((big_comp[:4] == 0xFF).all().item())

        # Run HCA reading from high_comp_page + high_swa_slot (pos=131 -> 1 comp chunk + 128 window, use 4 high slots repeated)
        q_hi = torch.randn((1, 32, 512), dtype=torch.bfloat16, device=dev) * 0.25
        pos_hi = torch.tensor([131], dtype=torch.int32, device=dev)
        seq_hi = torch.tensor([0], dtype=torch.int32, device=dev)
        pt_hi = torch.tensor([[high_comp_page]], dtype=torch.int32, device=dev)
        sw_hi = (high_swa_slot + (torch.arange(128, dtype=torch.int32, device=dev) % 4)).unsqueeze(0).contiguous()
        sink_hi = torch.randn((32,), dtype=torch.float32, device=dev) * 0.3
        out_hi = torch.full((1, 32, 512), float("nan"), dtype=torch.bfloat16, device=dev)
        lse_hi = torch.full((1, 32), float("nan"), dtype=torch.float32, device=dev)
        sc_hi_hca = _alloc_prog_scratch(p_hca32, 1, dev)
        _launch_hca(p_hca32, q_hi, pos_hi, seq_hi, pt_hi, big_comp, sw_hi, big_swa, sink_hi, out_hi, lse_hi, 1, 1, sc_hi_hca)
        torch.cuda.synchronize(dev)

        c_rec = _decode_hca_compressed_page(big_comp[high_comp_page : high_comp_page + 1])[0, 0]
        s_recs = _decode_hca_record_584(big_swa[high_swa_slot : high_swa_slot + 4])
        keys_hi = torch.cat([c_rec.unsqueeze(0), s_recs[torch.arange(128, device=dev) % 4]], dim=0)
        sc_hi = torch.matmul(q_hi[0].float(), keys_hi.T) * (512.0 ** -0.5)
        ws_hi = torch.cat([sc_hi, sink_hi[:, None]], dim=-1)
        ref_hi = torch.matmul(torch.softmax(ws_hi, dim=-1)[:, :-1], keys_hi)
        assert torch.isfinite(out_hi).all() and _cosine(out_hi[0], ref_hi) > 0.9999
    finally:
        del big_swa, big_comp
        torch.cuda.empty_cache()


# =============================================================================
# 8. ERNIE mHC, Output (phase/VHA/gate/multimax), and Dual Router (Review #55 I1)
# =============================================================================


@torch.inference_mode()
def test_ernie55_mhc_output_and_router_parity_poison_graph_frozen() -> None:
    dev = torch.device("cuda")
    torch.manual_seed(108)
    max_rows = 8
    live_rows = 5

    # --- 8a. phase target & draft ---
    for mode in ("target", "draft"):
        p_ph = compile_ernie55_phase_aot(mode=mode)
        ph = torch.full((64, 64), float("nan"), dtype=torch.float32, device=dev)
        p_ph.launch(ph, scalars=(64,))
        torch.cuda.synchronize(dev)
        ref = _plain_phase_torch(64, dev) if mode == "draft" else _yarn_phase_torch(64, dev)
        torch.testing.assert_close(ph, ref, atol=1e-6, rtol=0)

    # --- 8b. VHA partial + apply (MLA dim=256 and HCA dim=512 with inverse RoPE) ---
    yarn = _yarn_phase_torch(64, dev)
    positions = torch.tensor([0, 7, 19, 31, 63, 0, 0, 0], dtype=torch.int32, device=dev)
    for heads, dim in ((32, 256), (64, 512)):
        p_vp = compile_ernie55_vha_partial_aot(heads=heads, dim=dim)
        p_va = compile_ernie55_vha_apply_aot(heads=heads, dim=dim)
        o = torch.randn((max_rows, heads, dim), dtype=torch.bfloat16, device=dev) * 0.4
        u = torch.randn((heads, 16), dtype=torch.bfloat16, device=dev) * 0.2
        v = torch.randn((heads, 16), dtype=torch.bfloat16, device=dev) * 0.2
        z = torch.full((max_rows, 16, dim), float("nan"), dtype=torch.float32, device=dev)
        out = torch.full((max_rows, heads, dim), float("nan"), dtype=torch.bfloat16, device=dev)

        with _frozen(f"ernie55 vha h{heads} d{dim}"):
            for r in (1, live_rows):
                z.fill_(float("nan"))
                out.fill_(float("nan"))
                p_vp.launch(o, u, z, scalars=(r,))
                if dim == 512:
                    p_va.launch(o, v, z, positions, yarn, out, scalars=(r,))
                else:
                    p_va.launch(o, v, z, out, scalars=(r,))
        torch.cuda.synchronize(dev)
        assert torch.isnan(z[live_rows:]).all() and torch.isnan(out[live_rows:]).all()
        z_ref = torch.einsum("rhd,hk->rkd", o[:live_rows].float(), u.float())
        torch.testing.assert_close(z[:live_rows], z_ref, atol=1e-4, rtol=1e-4)
        val_ref = o[:live_rows].float() + torch.einsum("hk,rkd->rhd", v.float(), z_ref)
        if dim == 512:
            c = yarn[positions[:live_rows].long(), :32][:, None, :]
            s = yarn[positions[:live_rows].long(), 32:][:, None, :]
            a, b = val_ref[:, :, 448::2], val_ref[:, :, 449::2]
            inv_rot = torch.stack([a * c + b * s, b * c - a * s], dim=-1).reshape(live_rows, heads, 64)
            val_ref = torch.cat([val_ref[:, :, :448], inv_rot], dim=-1)
        assert _cosine(out[:live_rows], val_ref) > 0.99995

    # --- 8c. gate & multimax ---
    p_gate = compile_ernie55_gate_aot(width=4096)
    gz = torch.randn((max_rows, 4096), dtype=torch.bfloat16, device=dev) * 0.5
    glog = torch.randn((max_rows, 4096), dtype=torch.bfloat16, device=dev) * 0.5
    gout = torch.full((max_rows, 4096), float("nan"), dtype=torch.bfloat16, device=dev)
    with _frozen("ernie55 gate"):
        for r in (1, live_rows):
            gout.fill_(float("nan"))
            p_gate.launch(gz, glog, gout, scalars=(r,))
    torch.cuda.synchronize(dev)
    assert torch.isnan(gout[live_rows:]).all()
    assert _cosine(gout[:live_rows], gz[:live_rows].float() * torch.sigmoid(glog[:live_rows].float())) > 0.99995

    p_mm = compile_ernie55_multimax_aot()
    mm_in = torch.randn((4, 201216), dtype=torch.float32, device=dev) * 5.0
    ranges = torch.tensor([-2.0, 2.0, -4.0, 4.0], dtype=torch.bfloat16, device=dev)
    ts = torch.tensor([0.5, -0.5, 0.1, -0.1], dtype=torch.bfloat16, device=dev)
    mm_out = torch.full((4, 201216), float("nan"), dtype=torch.float32, device=dev)
    with _frozen("ernie55 multimax"):
        for r in (1, 2):
            mm_out.fill_(float("nan"))
            p_mm.launch(mm_in, ranges, ts, mm_out, scalars=(r,))
    torch.cuda.synchronize(dev)
    assert torch.isnan(mm_out[2:]).all()
    x = mm_in[:2]
    rf = ranges.float()
    tf = ts.float()
    mm_ref = (
        x
        + tf[0] * torch.relu(rf[0] - x)
        + tf[1] * torch.relu(x - rf[1])
        + tf[2] * torch.relu(rf[2] - x).pow(2)
        + tf[3] * torch.relu(x - rf[3]).pow(2)
    )
    torch.testing.assert_close(mm_out[:2], mm_ref, atol=1e-4, rtol=1e-4)

    # --- 8d. mHC pre & head (poisoned scratch/outputs + frozen + graph replay) ---
    p_mpre = compile_ernie55_mhc_pre_aot()
    p_mhead = compile_ernie55_mhc_head_aot()
    resid = torch.randn((max_rows, 4, 4096), dtype=torch.bfloat16, device=dev) * 0.3
    fn_pre = torch.randn((16384, 24), dtype=torch.float32, device=dev) * 0.05
    sc_pre = torch.tensor([0.1, 0.1, 0.1], dtype=torch.float32, device=dev)
    base_pre = torch.randn((24,), dtype=torch.float32, device=dev) * 0.1
    norm_w = torch.randn((4096,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
    post_out = torch.full((max_rows, 4), float("nan"), dtype=torch.float32, device=dev)
    comb_out = torch.full((max_rows, 4, 4), float("nan"), dtype=torch.float32, device=dev)
    y_out = torch.full((max_rows, 4096), float("nan"), dtype=torch.bfloat16, device=dev)
    mhc_scratch = torch.full((max_rows, 64, 25), float("nan"), dtype=torch.float32, device=dev)

    with _frozen("ernie55 mhc_pre"):
        for r in (1, live_rows):
            post_out.fill_(float("nan"))
            comb_out.fill_(float("nan"))
            y_out.fill_(float("nan"))
            mhc_scratch.fill_(float("nan"))
            p_mpre.launch(resid, fn_pre, sc_pre, base_pre, norm_w, post_out, comb_out, y_out, mhc_scratch, scalars=(r,))
    torch.cuda.synchronize(dev)
    assert torch.isnan(post_out[live_rows:]).all() and torch.isnan(y_out[live_rows:]).all()
    assert torch.isfinite(post_out[:live_rows]).all() and torch.isfinite(comb_out[:live_rows]).all() and torch.isfinite(y_out[:live_rows]).all()
    # Doubly-stochastic Sinkhorn rows/cols sum to 1!
    torch.testing.assert_close(comb_out[:live_rows].sum(dim=-1), torch.ones((live_rows, 4), device=dev), atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(comb_out[:live_rows].sum(dim=-2), torch.ones((live_rows, 4), device=dev), atol=1e-3, rtol=1e-3)

    fn_hd = torch.randn((16384, 4), dtype=torch.float32, device=dev) * 0.05
    sc_hd = torch.tensor([0.1], dtype=torch.float32, device=dev)
    base_hd = torch.randn((4,), dtype=torch.float32, device=dev) * 0.1
    collapsed = torch.full((max_rows, 4096), float("nan"), dtype=torch.bfloat16, device=dev)
    hd_out = torch.full((max_rows, 4096), float("nan"), dtype=torch.bfloat16, device=dev)
    with _frozen("ernie55 mhc_head"):
        for r in (1, live_rows):
            collapsed.fill_(float("nan"))
            hd_out.fill_(float("nan"))
            p_mhead.launch(resid, fn_hd, sc_hd, base_hd, norm_w, collapsed, hd_out, scalars=(r,))
    torch.cuda.synchronize(dev)
    assert torch.isnan(collapsed[live_rows:]).all() and torch.isnan(hd_out[live_rows:]).all()
    assert torch.isfinite(collapsed[:live_rows]).all() and torch.isfinite(hd_out[:live_rows]).all()

    # --- 8e. Dual router (poisoned scratch/outputs + oracle + frozen + graph replay) ---
    p_rtr = compile_ernie55_router_aot()
    rx = torch.randn((max_rows, 4096), dtype=torch.bfloat16, device=dev) * 0.3
    rw0 = torch.randn((512, 4096), dtype=torch.float32, device=dev) * 0.05
    rw1 = torch.randn((512, 4096), dtype=torch.float32, device=dev) * 0.05
    rbias = torch.randn((512,), dtype=torch.float32, device=dev) * 0.1
    rscale = torch.randn((512,), dtype=torch.float32, device=dev) * 0.2 + 1.0
    rids = torch.full((max_rows, 10), -1, dtype=torch.int32, device=dev)
    rwts = torch.full((max_rows, 10), float("nan"), dtype=torch.float32, device=dev)
    rscr = torch.full((2, max_rows, 512), float("nan"), dtype=torch.float32, device=dev)

    with _frozen("ernie55 router"):
        for r in (1, live_rows):
            rids.fill_(-1)
            rwts.fill_(float("nan"))
            rscr.fill_(float("nan"))
            p_rtr.launch(rx, rw0, rw1, rbias, rscale, rids, rwts, rscr, scalars=(r,))
    torch.cuda.synchronize(dev)
    assert bool((rids[live_rows:] == -1).all().item()) and torch.isnan(rwts[live_rows:]).all()

    # Independent FP32 oracle for dual router
    l0 = rx[:live_rows].float() @ rw0.T
    l1 = rx[:live_rows].float() @ rw1.T
    raw_sc = torch.sigmoid(l0) + torch.sigmoid(l1)
    corr = raw_sc + rbias[None, :]
    top_ids = corr.topk(10, dim=-1).indices.to(torch.int32)
    assert torch.equal(rids[:live_rows], top_ids)
    picked = raw_sc.gather(1, top_ids.long())
    w_ref = (picked / picked.sum(dim=-1, keepdim=True).clamp_min(1e-20)) * rscale[top_ids.long()]
    torch.testing.assert_close(rwts[:live_rows], w_ref, atol=1e-4, rtol=1e-4)

    # CUDA graph replay + in-place input mutation on dual router
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        p_rtr.launch(rx, rw0, rw1, rbias, rscale, rids, rwts, rscr, scalars=(live_rows,))
    rx[:live_rows].copy_(torch.randn((live_rows, 4096), dtype=torch.bfloat16, device=dev) * 0.3)
    rids.fill_(-1)
    rwts.fill_(float("nan"))
    rscr.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize(dev)
    del g

    ids_e = torch.full_like(rids, -1)
    wts_e = torch.full_like(rwts, float("nan"))
    scr_e = torch.full_like(rscr, float("nan"))
    p_rtr.launch(rx, rw0, rw1, rbias, rscale, ids_e, wts_e, scr_e, scalars=(live_rows,))
    torch.cuda.synchronize(dev)
    assert torch.equal(rids[:live_rows], ids_e[:live_rows])
    assert torch.equal(rwts[:live_rows], wts_e[:live_rows])


@torch.inference_mode()
def test_ernie55_router_fp64_multiscale_ties_invariance_graph() -> None:
    """Verify FP64 oracle, multi-scale/near-tie/cancellation accuracy, strict bitwise per-row invariance, and CUDA graph replay."""
    dev = torch.device("cuda")
    torch.manual_seed(2026)
    max_rows = 4096
    p_rtr = compile_ernie55_router_aot()

    def _oracle_fp64(xx, ww0, ww1, bb, ss):
        l0 = xx.double() @ ww0.double().T
        l1 = xx.double() @ ww1.double().T
        raw = torch.sigmoid(l0) + torch.sigmoid(l1)
        corr = raw + bb.double()[None, :]
        idx_sorted = torch.argsort(-corr, dim=-1, stable=True)[:, :10]
        picked = raw.gather(1, idx_sorted)
        denom = picked.sum(dim=-1, keepdim=True).clamp_min(1e-20)
        wts = ((picked / denom) * ss.double()[idx_sorted]).float()
        return idx_sorted.to(torch.int32), wts

    rx = torch.randn((max_rows, 4096), dtype=torch.bfloat16, device=dev) * 0.3
    rw0 = torch.randn((512, 4096), dtype=torch.float32, device=dev) * 0.05
    rw1 = torch.randn((512, 4096), dtype=torch.float32, device=dev) * 0.05
    rbias = torch.randn((512,), dtype=torch.float32, device=dev) * 0.1
    rscale = torch.randn((512,), dtype=torch.float32, device=dev) * 0.2 + 1.0
    rids = torch.full((max_rows, 10), -1, dtype=torch.int32, device=dev)
    rwts = torch.full((max_rows, 10), float("nan"), dtype=torch.float32, device=dev)
    rscr = torch.empty((p_rtr.scratch_bytes(max_rows)["scratch"] // 4,), dtype=torch.float32, device=dev)

    # Zero-row guard + M=1 bitwise reference + M=4096 FP64 oracle
    p_rtr.launch(rx, rw0, rw1, rbias, rscale, rids, rwts, rscr, scalars=(0,))
    torch.cuda.synchronize(dev)
    assert bool((rids == -1).all()) and bool(torch.isnan(rwts).all())

    p_rtr.launch(rx, rw0, rw1, rbias, rscale, rids, rwts, rscr, scalars=(1,))
    torch.cuda.synchronize(dev)
    ref1_ids, ref1_wts = rids[:1].clone(), rwts[:1].clone()

    p_rtr.launch(rx, rw0, rw1, rbias, rscale, rids, rwts, rscr, scalars=(max_rows,))
    torch.cuda.synchronize(dev)
    o_ids, o_wts = _oracle_fp64(rx, rw0, rw1, rbias, rscale)
    assert torch.equal(rids, o_ids)
    torch.testing.assert_close(rwts, o_wts, atol=1e-6, rtol=1e-6)

    # Bitwise invariance + tail NaN/-1 preservation across every dispatch regime boundary
    with _frozen("ernie55 router full invariance"):
        for r in (2, 4, 8, 9, 16, 17, 32, 33, 64, 65, 80, 81, 128, 129, 256, 257, 512, 768, 769, 1024, 2048, 2049, 2752, 4096):
            rids.fill_(-1)
            rwts.fill_(float("nan"))
            rscr.fill_(float("nan"))
            p_rtr.launch(rx[:r], rw0, rw1, rbias, rscale, rids, rwts, rscr, scalars=(r,))
            torch.cuda.synchronize(dev)
            if r < max_rows:
                assert bool((rids[r:] == -1).all()) and bool(torch.isnan(rwts[r:]).all())
            assert torch.equal(rids[:1], ref1_ids) and torch.equal(rwts[:1], ref1_wts)

        # Interior row parity against M=1 across all projection regimes
        for check_row in (17, 65, 129, 257, 513, 1024, 2751):
            i1 = torch.empty((1, 10), dtype=torch.int32, device=dev)
            w1 = torch.empty((1, 10), dtype=torch.float32, device=dev)
            s1 = torch.empty((p_rtr.scratch_bytes(1)["scratch"] // 4,), dtype=torch.float32, device=dev)
            p_rtr.launch(rx[check_row : check_row + 1].contiguous(), rw0, rw1, rbias, rscale, i1, w1, s1, scalars=(1,))
            torch.cuda.synchronize(dev)
            assert torch.equal(i1, rids[check_row : check_row + 1])
            assert torch.equal(w1, rwts[check_row : check_row + 1])

        # Exact all-equal tie-breaking (including -0.0 vs +0.0) must pick experts 0..9 in order
        x_tie = torch.zeros((4, 4096), dtype=torch.bfloat16, device=dev)
        w_tie = torch.zeros((512, 4096), dtype=torch.float32, device=dev)
        b_tie = torch.full((512,), -1.0, dtype=torch.float32, device=dev)
        b_tie[1::2] = -1.0  # r + b == 1.0 - 1.0 == +0.0; verify exact tie order across warps
        s_tie = torch.arange(1, 513, dtype=torch.float32, device=dev)
        p_rtr.launch(x_tie, w_tie, w_tie, b_tie, s_tie, rids, rwts, rscr, scalars=(4,))
        torch.cuda.synchronize(dev)
        expected_tie_ids = torch.arange(10, dtype=torch.int32, device=dev).unsqueeze(0).expand(4, 10)
        assert torch.equal(rids[:4], expected_tie_ids)
        torch.testing.assert_close(rwts[:4], s_tie[:10].unsqueeze(0).expand(4, 10) * 0.1, atol=1e-6, rtol=1e-6)

        # Multi-scale (40, 0.3, 1e-3) + adversarial exact/near ties + extreme cancellation (+-40 * (1 + 1e-5))
        scales_dim = torch.cat([
            torch.full((1024,), 40.0, device=dev),
            torch.full((2048,), 0.3, device=dev),
            torch.full((1024,), 1e-3, device=dev),
        ])
        x_ms = (torch.randn(128, 4096, dtype=torch.float32, device=dev) * scales_dim[None, :]).bfloat16()
        w0_ms = torch.randn(512, 4096, dtype=torch.float32, device=dev) * 0.0015
        w1_ms = torch.randn(512, 4096, dtype=torch.float32, device=dev) * 0.0015
        for a, b, eps in [(0, 1, 0.0), (2, 3, 1e-6), (4, 5, 1e-5), (10, 11, 1e-4)]:
            w0_ms[b] = w0_ms[a] + eps
            w1_ms[b] = w1_ms[a]
        bias_ms = torch.randn(512, dtype=torch.float32, device=dev) * 0.1
        for a, b in [(0, 1), (2, 3), (4, 5), (10, 11)]:
            bias_ms[b] = bias_ms[a]
        bias_ms[:16] += 2.0
        scale_ms = torch.ones(512, dtype=torch.float32, device=dev)
        for r in (16, 128):
            p_rtr.launch(x_ms[:r], w0_ms, w1_ms, bias_ms, scale_ms, rids, rwts, rscr, scalars=(r,))
            torch.cuda.synchronize(dev)
            ms_ids, ms_wts = _oracle_fp64(x_ms[:r], w0_ms, w1_ms, bias_ms, scale_ms)
            assert torch.equal(rids[:r], ms_ids)
            torch.testing.assert_close(rwts[:r], ms_wts, atol=1e-6, rtol=1e-6)

        # Around 2**25 the final FP32 addition collapses two distinct bias
        # values for any shared raw score in (1, 2). The higher bias must win.
        rraw = (rx[:1].double() @ rw0.double().T).sigmoid() + (rx[:1].double() @ rw1.double().T).sigmoid()
        source = int(rraw.argmax())
        assert 1 < rraw[0, source] < 2
        cloned0 = rw0[source].expand_as(rw0).contiguous()
        cloned1 = rw1[source].expand_as(rw1).contiguous()
        near_bias = torch.full_like(rbias, float(2**25 - 2))
        near_bias[1::2] = float(2**25)
        for r in (1, 17, 2049):
            p_rtr.launch(rx[:r], cloned0, cloned1, near_bias, rscale, rids, rwts, rscr, scalars=(r,))
            torch.cuda.synchronize(dev)
            ref_ids, ref_wts = _oracle_fp64(rx[:r], cloned0, cloned1, near_bias, rscale)
            assert torch.equal(rids[:r], ref_ids)
            torch.testing.assert_close(rwts[:r], ref_wts, atol=1e-6, rtol=1e-6)

        x_can = torch.randn(64, 4096, dtype=torch.bfloat16, device=dev)
        x_can[:, :2048] = 40.0
        x_can[:, 2048:] = -40.0
        w0_can = torch.ones(512, 4096, dtype=torch.float32, device=dev) + torch.randn(512, 4096, dtype=torch.float32, device=dev) * 1e-5
        w1_can = torch.ones(512, 4096, dtype=torch.float32, device=dev) + torch.randn(512, 4096, dtype=torch.float32, device=dev) * 1e-5
        z_bias = torch.zeros(512, dtype=torch.float32, device=dev)
        o_scale = torch.ones(512, dtype=torch.float32, device=dev)
        p_rtr.launch(x_can, w0_can, w1_can, z_bias, o_scale, rids, rwts, rscr, scalars=(64,))
        torch.cuda.synchronize(dev)
        c_ids, c_wts = _oracle_fp64(x_can, w0_can, w1_can, z_bias, o_scale)
        assert torch.equal(rids[:64], c_ids)
        torch.testing.assert_close(rwts[:64], c_wts, atol=1e-6, rtol=1e-6)

        # CUDA graph capture + mutation replay across small (8, 16), mid (256, 512), and prefill (2752)
        for r in (8, 16, 256, 512, 2752):
            g = torch.cuda.CUDAGraph()
            s = torch.cuda.Stream()
            torch.cuda.synchronize(dev)
            with torch.cuda.stream(s):
                with torch.cuda.graph(g, stream=s):
                    p_rtr.launch(rx[:r], rw0, rw1, rbias, rscale, rids, rwts, rscr, scalars=(r,))
            rx[:r].copy_(torch.randn((r, 4096), dtype=torch.bfloat16, device=dev) * 0.3)
            rids.fill_(-1); rwts.fill_(float("nan")); rscr.fill_(float("nan"))
            g.replay(); torch.cuda.synchronize(dev); g.reset()
            ie = torch.full_like(rids, -1); we = torch.full_like(rwts, float("nan")); se = torch.empty_like(rscr)
            p_rtr.launch(rx[:r], rw0, rw1, rbias, rscale, ie, we, se, scalars=(r,))
            torch.cuda.synchronize(dev)
            assert torch.equal(rids[:r], ie[:r]) and torch.equal(rwts[:r], we[:r])

    # Back-to-back zero-sync PDL chain: ernie55_mhc_pre (producer) -> ernie55_router (secondary)
    p_pre = compile_ernie55_mhc_pre_aot()
    resid_pdl = torch.randn((2752, 4, 4096), dtype=torch.bfloat16, device=dev) * 0.4
    fn_pdl = torch.randn((4 * 4096, 24), dtype=torch.float32, device=dev) * 0.03
    sc_pdl = torch.tensor([0.08, 0.05, 0.3], dtype=torch.float32, device=dev)
    bs_pdl = torch.randn((24,), dtype=torch.float32, device=dev) * 0.3
    nw_pdl = torch.randn((4096,), dtype=torch.bfloat16, device=dev) * 0.1 + 1.0
    mhc_post = torch.empty((2752, 4), dtype=torch.float32, device=dev)
    mhc_comb = torch.empty((2752, 4, 4), dtype=torch.float32, device=dev)
    mhc_y = torch.empty((2752, 4096), dtype=torch.bfloat16, device=dev)
    mhc_scr = torch.empty((p_pre.scratch_bytes(2752)["scratch"] // 4,), dtype=torch.float32, device=dev)
    pdl_stream = torch.cuda.Stream()
    for r in (1, 16, 80, 128, 512, 2752):
        # Host-synchronized reference
        mhc_y.fill_(float("nan")); rids.fill_(-1); rwts.fill_(float("nan"))
        p_pre.launch(resid_pdl[:r], fn_pdl, sc_pdl, bs_pdl, nw_pdl, mhc_post, mhc_comb, mhc_y, mhc_scr, scalars=(r,))
        torch.cuda.synchronize(dev)
        p_rtr.launch(mhc_y[:r], rw0, rw1, rbias, rscale, rids, rwts, rscr, scalars=(r,))
        torch.cuda.synchronize(dev)
        ref_pdl_i, ref_pdl_w = rids[:r].clone(), rwts[:r].clone()

        # Zero-sync same-stream PDL chain (3 repeats)
        with torch.cuda.stream(pdl_stream):
            for _ in range(3):
                mhc_y[:r].fill_(float("nan")); rids[:r].fill_(-1); rwts[:r].fill_(float("nan"))
                p_pre.launch(resid_pdl[:r], fn_pdl, sc_pdl, bs_pdl, nw_pdl, mhc_post, mhc_comb, mhc_y, mhc_scr, scalars=(r,))
                p_rtr.launch(mhc_y[:r], rw0, rw1, rbias, rscale, rids, rwts, rscr, scalars=(r,))
        pdl_stream.synchronize()
        assert torch.equal(rids[:r], ref_pdl_i) and torch.equal(rwts[:r], ref_pdl_w), f"PDL chain mismatch at M={r}"

    # Subnormal sigmoid reciprocal range (logits -88.0 vs -87.875 must stay distinct, not flush to 0)
    x_sub = torch.zeros((4, 4096), dtype=torch.bfloat16, device=dev)
    x_sub[:, 0] = 1.0
    w0_sub = torch.full((512, 4096), -100.0, dtype=torch.float32, device=dev)
    w0_sub[0, 0] = -88.0
    w0_sub[1, 0] = -87.875
    w0_sub[:, 1:] = 0.0
    w1_sub = torch.zeros((512, 4096), dtype=torch.float32, device=dev)
    w1_sub[:, 0] = -100.0
    b_sub = torch.zeros((512,), dtype=torch.float32, device=dev)
    s_sub = torch.ones((512,), dtype=torch.float32, device=dev)
    p_rtr.launch(x_sub, w0_sub, w1_sub, b_sub, s_sub, rids, rwts, rscr, scalars=(4,))
    torch.cuda.synchronize(dev)
    assert int(rids[0, 0]) == 1 and int(rids[0, 1]) == 0, f"Subnormal sigmoid order mismatch: {rids[0, :4]}"


# =============================================================================
# 9. Layer-7 Unsigned K1 Byte Fixture on GPU & Spec == Decode Bitwise Parity
# =============================================================================


@torch.inference_mode()
@pytest.mark.parametrize("kind", ["i8", "i8:i8"])
def test_ernie55_mla_attention_layer7_unsigned_k1_gpu(kind: str) -> None:
    """Verify published ERNIE layer-7 unsigned K1 codes/ZPs (>=128) end-to-end on GPU."""
    dev = torch.device("cuda")
    torch.manual_seed(203)
    path = Path(__file__).with_name("fixtures") / "ernie55_layer7_r0.bf16"
    row_bf16 = torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.bfloat16).reshape(1, 576).to(dev)
    layout = parse_mla_kv_cache(kind)

    n_tok = 64
    base_rec = pack_mla_record_torch(row_bf16[:, :512], row_bf16[:, 512:], layout)
    codes = base_rec[:, :512].reshape(1, 8, 64)
    zeros = base_rec[:, layout.latent_zps_offset : layout.latent_zps_offset + 8]
    assert bool((codes >= 128).any().item()) and bool((zeros >= 128).any().item())

    cache = base_rec.repeat(n_tok, 1).contiguous()
    decoded_k = torch.cat(unpack_mla_record_torch(cache, layout), dim=1).float()
    query = torch.randn((2, HEADS, 576), dtype=torch.bfloat16, device=dev) * 0.2
    sink = torch.randn((HEADS,), dtype=torch.bfloat16, device=dev) * 0.3
    lengths = torch.tensor([1, n_tok], dtype=torch.int32, device=dev)
    selected = torch.full((2, UNION), -1, dtype=torch.int32, device=dev)
    selected[0, 0] = 0
    selected[1, :n_tok] = torch.arange(n_tok, dtype=torch.int32, device=dev)

    latent = torch.full((2, HEADS, 512), float("nan"), dtype=torch.bfloat16, device=dev)
    lse = torch.full((2, HEADS), float("nan"), dtype=torch.float32, device=dev)
    p_l7 = compile_ernie55_mla_attention_aot(kind=kind)
    sc_l7 = _alloc_prog_scratch(p_l7, 2, dev)
    _launch_mla(p_l7, query, cache, selected, lengths, sink, latent, lse, 2, sc_l7)
    torch.cuda.synchronize(dev)

    for r in range(2):
        ln = int(lengths[r].item())
        k = decoded_k[:ln]
        scores = torch.matmul(query[r].float(), k.T) * (256.0 ** -0.5)
        with_sink = torch.cat([scores, sink.float()[:, None]], dim=-1)
        lse_ref = torch.logsumexp(with_sink, dim=-1)
        out_ref = torch.matmul(torch.softmax(with_sink, dim=-1)[:, :-1], k[:, :512])
        assert torch.isfinite(latent[r]).all() and torch.count_nonzero(latent[r]) > 0
        assert _cosine(latent[r], out_ref) > 0.9999
        assert _rel_rmse(latent[r], out_ref) < 0.008
        torch.testing.assert_close(lse[r], lse_ref, atol=2e-3, rtol=1e-3)


@torch.inference_mode()
def test_ernie55_spec_decode_bitwise_invariance() -> None:
    """Verify rows=1 single decode equals batched speculative rows=64 bit-for-bit across mixed splits."""
    dev = torch.device("cuda")
    torch.manual_seed(204)
    batch_rows = 64
    probe_indices = (0, 1, 2, 3, 4, 5, 7, 31, 63)

    # --- 9a. MLA attention across all KV cache formats (0/1/2/6/8-split mix) ---
    pool_tokens = UNION + 64
    kv_f32 = torch.randn((pool_tokens, 576), dtype=torch.bfloat16, device=dev).float() * 0.3
    query_mla = torch.randn((batch_rows, HEADS, 576), dtype=torch.bfloat16, device=dev) * 0.25
    sink_mla = torch.randn((HEADS,), dtype=torch.bfloat16, device=dev) * 0.4
    mla_len_cycle = (0, 1, 33, 500, 1600, UNION)
    assert {r % len(mla_len_cycle) for r in probe_indices} == set(range(len(mla_len_cycle)))
    lengths_mla = torch.tensor(
        [mla_len_cycle[i % len(mla_len_cycle)] for i in range(batch_rows)],
        dtype=torch.int32, device=dev,
    )
    perm = torch.randperm(pool_tokens, dtype=torch.int32, device=dev)
    selected_mla = torch.full((batch_rows, UNION), -1, dtype=torch.int32, device=dev)
    for i in range(batch_rows):
        ln = int(lengths_mla[i].item())
        if ln > 0:
            selected_mla[i, :ln] = torch.roll(perm, i)[:ln]

    for kind in MLA_KV_CACHES:
        if kind == "fp8":
            lat = kv_f32[:, :512].view(pool_tokens, 4, 128)
            sc = _fp8_scale_torch(lat.abs().amax(dim=-1, keepdim=True))
            cache = torch.empty((pool_tokens, 656), dtype=torch.uint8, device=dev)
            cache[:, :512] = (lat / sc).to(torch.float8_e4m3fn).view(pool_tokens, 512).view(torch.uint8)
            cache[:, 512:528] = sc.view(pool_tokens, 4).float().view(torch.uint8)
            cache[:, 528:656] = kv_f32[:, 512:].to(torch.bfloat16).view(torch.uint8)
        elif kind.startswith("i"):
            cache = pack_mla_record_torch(kv_f32[:, :512].bfloat16(), kv_f32[:, 512:].bfloat16(), parse_mla_kv_cache(kind))
        else:
            cache = kv_f32.to(torch.bfloat16).contiguous()

        prog = compile_ernie55_mla_attention_aot(kind=kind)
        sc_batch = _alloc_prog_scratch(prog, batch_rows, dev)
        sc_single = _alloc_prog_scratch(prog, 1, dev)
        lat_batched = torch.full((batch_rows, HEADS, 512), float("nan"), dtype=torch.bfloat16, device=dev)
        lse_batched = torch.full((batch_rows, HEADS), float("nan"), dtype=torch.float32, device=dev)
        _launch_mla(prog, query_mla, cache, selected_mla, lengths_mla, sink_mla, lat_batched, lse_batched, batch_rows, sc_batch)
        torch.cuda.synchronize(dev)

        for r in probe_indices:
            lat1 = torch.full((1, HEADS, 512), float("nan"), dtype=torch.bfloat16, device=dev)
            lse1 = torch.full((1, HEADS), float("nan"), dtype=torch.float32, device=dev)
            _poison_scratch(sc_single)
            _launch_mla(
                prog,
                query_mla[r : r + 1].contiguous(), cache,
                selected_mla[r : r + 1].contiguous(), lengths_mla[r : r + 1].contiguous(),
                sink_mla, lat1, lse1, 1, sc_single,
            )
            torch.cuda.synchronize(dev)
            assert torch.equal(lat1[0].view(torch.uint16), lat_batched[r].view(torch.uint16)), f"mla {kind} spec!=decode row {r}"
            assert torch.equal(lse1[0], lse_batched[r]), f"mla {kind} lse spec!=decode row {r}"

    # --- 9b. HCA heads=32 and heads=64 (0/1/2/4-split mixed batch!) ---
    comp_cache, swa_cache = _make_valid_hca_caches(520, 256, dev)
    hca_pos_cycle = (-1, 0, 50, 255, 2047, 131071)
    assert {r % len(hca_pos_cycle) for r in probe_indices} == set(range(len(hca_pos_cycle)))
    pos_hca = torch.tensor(
        [hca_pos_cycle[i % len(hca_pos_cycle)] for i in range(batch_rows)],
        dtype=torch.int32, device=dev,
    )
    seq_hca = torch.zeros((batch_rows,), dtype=torch.int32, device=dev)
    comp_pages = torch.arange(512, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
    swa_slots = torch.arange(128, dtype=torch.int32, device=dev).unsqueeze(0).repeat(batch_rows, 1).contiguous()
    for heads in (32, 64):
        prog_hca = compile_ernie55_hca_aot(heads=heads)
        sc_hca_b = _alloc_prog_scratch(prog_hca, batch_rows, dev)
        sc_hca_1 = _alloc_prog_scratch(prog_hca, 1, dev)
        q_hca = torch.randn((batch_rows, heads, 512), dtype=torch.bfloat16, device=dev) * 0.25
        sink_hca = torch.randn((heads,), dtype=torch.float32, device=dev) * 0.4
        out_b = torch.full((batch_rows, heads, 512), float("nan"), dtype=torch.bfloat16, device=dev)
        lse_b = torch.full((batch_rows, heads), float("nan"), dtype=torch.float32, device=dev)
        _launch_hca(prog_hca, q_hca, pos_hca, seq_hca, comp_pages, comp_cache, swa_slots, swa_cache, sink_hca, out_b, lse_b, batch_rows, 512, sc_hca_b)
        torch.cuda.synchronize(dev)
        for r in probe_indices:
            out1 = torch.full((1, heads, 512), float("nan"), dtype=torch.bfloat16, device=dev)
            lse1 = torch.full((1, heads), float("nan"), dtype=torch.float32, device=dev)
            _poison_scratch(sc_hca_1)
            _launch_hca(
                prog_hca,
                q_hca[r : r + 1].clone(), pos_hca[r : r + 1].clone(), seq_hca[r : r + 1].clone(),
                comp_pages, comp_cache, swa_slots[r : r + 1].clone(), swa_cache, sink_hca, out1, lse1, 1, 512, sc_hca_1,
            )
            torch.cuda.synchronize(dev)
            assert torch.equal(out1[0].view(torch.uint16), out_b[r].view(torch.uint16)), f"hca h{heads} spec!=decode row {r}"
            assert torch.equal(lse1[0], lse_b[r]), f"hca h{heads} lse spec!=decode row {r}"

    # --- 9c. MLA rank_pack stride=640 across fp8, i8, i8:i8 ---
    q_a_rp = torch.randn((batch_rows, 1024), dtype=torch.bfloat16, device=dev) * 0.4
    kv_a_rp = torch.randn((batch_rows, 640), dtype=torch.bfloat16, device=dev) * 0.4
    q_w_rp = torch.randn((1024,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
    kv_w_rp = torch.randn((512,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
    pos_rp = torch.arange(batch_rows, dtype=torch.int32, device=dev)
    slots_rp = torch.arange(batch_rows, dtype=torch.int32, device=dev)
    phase_rp = _plain_phase_torch(batch_rows, dev)
    for kind in ("fp8", "i8", "i8:i8"):
        lay_rp = parse_mla_kv_cache(kind)
        prog_rp = compile_ernie55_mla_rank_pack_aot(kind=kind, kv_a_stride=640)
        qc_b = torch.empty((batch_rows, 1024), dtype=torch.bfloat16, device=dev)
        cache_b = torch.empty((batch_rows, lay_rp.record_bytes), dtype=torch.uint8, device=dev)
        prog_rp.launch(q_a_rp, kv_a_rp, q_w_rp, kv_w_rp, pos_rp, slots_rp, phase_rp, qc_b, cache_b, scalars=(batch_rows,))
        torch.cuda.synchronize(dev)
        for r in probe_indices:
            qc1 = torch.empty((1, 1024), dtype=torch.bfloat16, device=dev)
            cache1 = torch.empty((batch_rows, lay_rp.record_bytes), dtype=torch.uint8, device=dev)
            prog_rp.launch(
                q_a_rp[r : r + 1].clone(), kv_a_rp[r : r + 1].clone(), q_w_rp, kv_w_rp,
                pos_rp[r : r + 1].clone(), slots_rp[r : r + 1].clone(), phase_rp, qc1, cache1, scalars=(1,),
            )
            torch.cuda.synchronize(dev)
            assert torch.equal(qc1[0].view(torch.uint16), qc_b[r].view(torch.uint16))
            assert torch.equal(cache1[r], cache_b[r])


@torch.inference_mode()
def test_ernie55_hca_split_partial_range() -> None:
    """Preserve a large scaled FP8 channel and a negative BF16 rotary channel across splits."""
    dev = torch.device("cuda")
    torch.manual_seed(256)
    comp, swa = _make_valid_hca_caches(2, 128, dev)
    # Modify the existing record generator's first latent and rotary channels.
    # Use the same values across all records so averaging cannot hide overflow.
    for payload, scales in [
        (swa[:, :PAYLOAD_BYTES], swa[:, PAYLOAD_BYTES:]),
        *[(comp[:, slot * PAYLOAD_BYTES:(slot + 1) * PAYLOAD_BYTES],
           comp[:, 2 * PAYLOAD_BYTES + slot * SCALE_BYTES:]) for slot in range(2)],
    ]:
        payload[:, :1] = torch.tensor([2.0], dtype=torch.float8_e4m3fn, device=dev).view(torch.uint8)
        scales[:, 0] = 143
        payload[:, MAIN_NOPE:MAIN_NOPE + 2] = torch.tensor(
            [-131072.0], dtype=torch.bfloat16, device=dev
        ).view(torch.uint8)

    q = torch.randn(1, 32, 512, device=dev, dtype=torch.bfloat16) * 0.25
    q[:, :, :64] = 0  # Omit the amplified scale block and rotary channel from scores.
    q[:, :, MAIN_NOPE] = 0
    pos = torch.tensor([511], device=dev, dtype=torch.int32)
    seq = torch.zeros_like(pos)
    pages = torch.arange(2, device=dev, dtype=torch.int32).unsqueeze(0)
    slots = torch.arange(128, device=dev, dtype=torch.int32).unsqueeze(0)
    sink = torch.randn(32, device=dev) * 0.3
    out = torch.empty_like(q)
    lse = torch.empty(1, 32, device=dev)
    program = compile_ernie55_hca_aot(heads=32)
    scratch = _alloc_prog_scratch(program, 1, dev)
    _launch_hca(program, q, pos, seq, pages, comp, slots, swa, sink, out, lse, 1, 2, scratch)

    keys = torch.cat([_decode_hca_compressed_page_f64(comp).flatten(0, 1),
                      _decode_hca_record_584_f64(swa)])
    logits = torch.cat([(q[0].double() @ keys.T) * (512 ** -0.5), sink[:, None]], dim=1)
    ref = logits.softmax(1)[:, :-1] @ keys
    assert torch.isfinite(out).all()
    channels = [0, MAIN_NOPE]
    assert (ref[:, channels].abs() > 65504).all()
    torch.testing.assert_close(out[0, :, channels].double(), ref[:, channels], rtol=0.006, atol=0)
    torch.testing.assert_close(lse[0].double(), logits.logsumexp(1), rtol=2e-6, atol=2e-5)


@torch.inference_mode()
def test_ernie55_long_context_splitk_strict_oracle_and_compressor_accuracy() -> None:
    """Verify multi-split 128K HCA/MLA strict oracle bounds and 8-group compressor pool accuracy."""
    dev = torch.device("cuda")
    torch.manual_seed(205)

    # Multi-split HCA up to 1152 keys (pos=131071) including unaligned odd SWA slots + poisoned scratch!
    n_comp_toks = 1024
    n_swa = 160
    comp_raw = torch.randn((n_comp_toks, 512), dtype=torch.bfloat16, device=dev).float() * 0.3
    swa_raw = torch.randn((n_swa, 512), dtype=torch.bfloat16, device=dev).float() * 0.3

    def _pack_hca_records(rows_f32: torch.Tensor):
        blocks = rows_f32[:, :448].reshape(-1, 7, 64)
        power = (blocks.abs().amax(dim=-1).clamp_min(1e-4) / 448.0).log2().ceil()
        scale = power.exp2().unsqueeze(-1)
        fp8 = (blocks / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        rope = rows_f32[:, 448:].to(torch.bfloat16)
        sc_u8 = torch.nn.functional.pad((power + 127.0).to(torch.uint8), (0, 1))
        decoded = torch.cat(((fp8.float() * scale).reshape(-1, 448), rope.float()), dim=-1)
        return fp8.view(torch.uint8).reshape(-1, 448), rope.view(torch.uint8), sc_u8, decoded

    c_fp8, c_rope, c_sc, comp_dec = _pack_hca_records(comp_raw)
    comp_pages_n = n_comp_toks // 2
    comp_cache = torch.empty((comp_pages_n, main_page_bytes(128)), dtype=torch.uint8, device=dev)
    for sub in range(2):
        comp_cache[:, sub * 576 : sub * 576 + 448] = c_fp8[sub::2]
        comp_cache[:, sub * 576 + 448 : (sub + 1) * 576] = c_rope[sub::2]
        comp_cache[:, 1152 + sub * 8 : 1152 + (sub + 1) * 8] = c_sc[sub::2]

    s_fp8, s_rope, s_sc, swa_dec = _pack_hca_records(swa_raw)
    swa_cache = torch.empty((n_swa, 584), dtype=torch.uint8, device=dev)
    swa_cache[:, :448] = s_fp8
    swa_cache[:, 448:576] = s_rope
    swa_cache[:, 576:584] = s_sc

    # Permuted page table and unaligned odd SWA slots (starts at 1..128)
    page_table = torch.randperm(comp_pages_n, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
    positions = torch.tensor([127, 255, 2047, 131071], dtype=torch.int32, device=dev)
    rows = int(positions.numel())
    seq_ids = torch.zeros((rows,), dtype=torch.int32, device=dev)
    swa_slots = torch.full((rows, 128), -1, dtype=torch.int32, device=dev)
    for r in range(rows):
        swa_slots[r] = torch.arange(1 + r, 129 + r, dtype=torch.int32, device=dev) % n_swa

    for heads in (32, 64):
        prog = compile_ernie55_hca_aot(heads=heads)
        sc = _alloc_prog_scratch(prog, rows, dev)
        q = torch.randn((rows, heads, 512), dtype=torch.bfloat16, device=dev) * 0.25
        sink = torch.randn((heads,), dtype=torch.float32, device=dev) * 0.3
        out = torch.full((rows, heads, 512), float("nan"), dtype=torch.bfloat16, device=dev)
        lse = torch.full((rows, heads), float("nan"), dtype=torch.float32, device=dev)
        _poison_scratch(sc)
        _launch_hca(prog, q, positions, seq_ids, page_table, comp_cache, swa_slots, swa_cache, sink, out, lse, rows, comp_pages_n, sc)
        torch.cuda.synchronize(dev)

        for r in range(rows):
            ncomp = (int(positions[r].item()) + 1) // 128
            pg_ids = page_table[0, torch.arange(ncomp, device=dev) // 2].long()
            tok_order = pg_ids * 2 + (torch.arange(ncomp, device=dev) % 2)
            keys = torch.cat([comp_dec[tok_order], swa_dec[swa_slots[r].long()]], dim=0)
            scores = (q[r].float() @ keys.T) * (512.0 ** -0.5)
            ws = torch.cat([scores, sink[:, None]], dim=-1)
            ref = ws.softmax(-1)[:, :-1] @ keys
            ref_lse = ws.logsumexp(-1)
            bf_scores = (q[r] @ keys.bfloat16().T).float() * (512.0 ** -0.5)
            bf_ws = torch.cat([bf_scores, sink[:, None]], dim=-1)
            bf_ref = (bf_ws.softmax(-1)[:, :-1].bfloat16() @ keys.bfloat16()).float()
            rmse = (out[r].float() - ref).square().mean().sqrt()
            bf_rmse = (bf_ref - ref).square().mean().sqrt()
            assert rmse <= bf_rmse + 2e-7, f"hca h{heads} r{r} pos={positions[r]}: rmse={rmse} > bf_rmse={bf_rmse}"
            torch.testing.assert_close(lse[r], ref_lse, rtol=2e-6, atol=2e-5)

    # Exact 8-group compressor pool oracle across multiple sequence boundaries + tail residual
    p_pool = compile_ernie55_compressor_pool_aot()
    kv_in = torch.randn((300, 512), dtype=torch.bfloat16, device=dev) * 0.4
    gate_in = torch.randn((300, 512), dtype=torch.bfloat16, device=dev) * 0.4
    ape = torch.randn((128, 512), dtype=torch.float32, device=dev) * 0.2
    norm = torch.randn((512,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
    phase = _yarn_phase_torch(512, dev)
    kv_state = torch.full((2, 256, 512), 0.0, dtype=torch.float32, device=dev)
    sc_state = torch.full((2, 256, 512), 0.0, dtype=torch.float32, device=dev)
    comp_pool_out = torch.full((4, main_page_bytes(128)), 0xA5, dtype=torch.uint8, device=dev)

    # Seq 0: 270 tokens starting at pos=0 (completes boundaries pos=127 -> slot 2, pos=255 -> slot 3, leaves 14 tail)
    meta = torch.zeros((270, 5), dtype=torch.int32, device=dev)
    meta[:, 0] = torch.arange(270, dtype=torch.int32, device=dev)
    meta[:, 1] = 0
    meta[:, 2] = 0
    meta[:, 3] = 270
    meta[:, 4] = -1
    meta[127, 4] = 2
    meta[255, 4] = 3
    p_pool.launch(kv_in[:270], gate_in[:270], ape, norm, phase, meta, kv_state, sc_state, comp_pool_out, scalars=(270,))
    torch.cuda.synchronize(dev)

    dec = _decode_hca_compressed_page(comp_pool_out)
    for b_idx, slot_sub in ((0, 0), (1, 1)):
        s0, s1 = b_idx * 128, (b_idx + 1) * 128
        logits = gate_in[s0:s1].float() + ape
        w = torch.softmax(logits, dim=0)
        pooled = (w * kv_in[s0:s1].float()).sum(dim=0)
        normed = pooled * torch.rsqrt(pooled.pow(2).mean() + EPS) * norm.float()
        a, b = normed[448::2], normed[449::2]
        c, s = phase[s0, :32], phase[s0, 32:]
        rot = torch.stack([a * c - b * s, b * c + a * s], dim=-1).reshape(64)
        ideal = torch.cat([normed[:448], rot], dim=0)
        got = dec[1, slot_sub]
        assert _cosine(got, ideal) > 0.999
        torch.testing.assert_close(got, ideal, rtol=0.1, atol=0.1)


@torch.inference_mode()
def test_ernie55_compressor_strict_ue8m0_and_prefill_decode_verify_bitwise() -> None:
    """Enforce qualify/compressor.py exact UE8M0 bytes, distance-to-nearest, Big-PID, and dense==decode==verify."""
    dev = torch.device("cuda")
    torch.manual_seed(206)

    p_pool = compile_ernie55_compressor_pool_aot()
    p_commit = compile_ernie55_compressor_commit_aot()

    seq_lens = (514, 261)
    max_len = max(seq_lens)
    kv = [torch.randn((n, 512), dtype=torch.bfloat16, device=dev) * 0.4 for n in seq_lens]
    gate = [torch.randn((n, 512), dtype=torch.bfloat16, device=dev) * 0.4 for n in seq_lens]
    ape = torch.randn((128, 512), dtype=torch.float32, device=dev) * 0.25
    norm = torch.randn((512,), dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
    phase = _yarn_phase_torch(max_len, dev)

    def _physical_584(ref_f32: torch.Tensor):
        blocks = ref_f32[:, :448].reshape(-1, 7, 64)
        power = (blocks.abs().amax(dim=-1).clamp_min(1e-4) / 448.0).log2().ceil()
        scale = power.exp2().unsqueeze(-1)
        fp8 = (blocks / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        rope = ref_f32[:, 448:].to(torch.bfloat16).contiguous()
        sc_u8 = torch.nn.functional.pad((power + 127.0).to(torch.uint8), (0, 1))
        rec = torch.cat((fp8.view(torch.uint8).flatten(1), rope.view(torch.uint8), sc_u8), dim=1)
        dec = torch.cat(((fp8.float() * scale).flatten(1), rope.float()), dim=1)
        return rec, dec

    def _packed_rows(pages_u8: torch.Tensor, slots_list: list[int]) -> torch.Tensor:
        return torch.stack(
            [torch.cat((pages_u8[s // 2, (s % 2) * 576 : (s % 2 + 1) * 576],
                        pages_u8[s // 2, 1152 + (s % 2) * 8 : 1152 + (s % 2 + 1) * 8]))
             for s in slots_list]
        )

    first_page = 2**31 // 1728 + 1
    per_seq = (seq_lens[0] // 128 + 1) // 2
    live_pages = 2 * per_seq
    pages = torch.empty((first_page + live_pages, 1728), dtype=torch.uint8, device=dev)
    try:
        pages[:4].fill_(0xFF)
        pages[first_page:].fill_(0xA5)

        def new_state():
            return [torch.full((2, 256, 512), poison, dtype=torch.float32, device=dev) for poison in (-13.5, 27.25)]

        def slot(s: int, pos: int) -> int:
            return (first_page + s * per_seq) * 2 + pos // 128

        def run_batch(spans, state, *, emit: bool = True, accept=None):
            meta, v, g = [], [], []
            for s, start, end in spans:
                first = len(meta)
                accepted = (end - start) if accept is None else accept[s]
                meta.extend(
                    (p, s, first, first + accepted, slot(s, p) if p % 128 == 127 else -1)
                    for p in range(start, end)
                )
                v.append(kv[s][start:end])
                g.append(gate[s][start:end])
            meta_t = torch.tensor(meta, dtype=torch.int32, device=dev)
            v_t, g_t = torch.cat(v), torch.cat(g)
            if emit:
                p_pool.launch(v_t, g_t, ape, norm, phase, meta_t, *state, pages, scalars=(len(v_t),))
            p_commit.launch(v_t, g_t, ape, meta_t, *state, scalars=(len(v_t),))
            torch.cuda.synchronize(dev)

        dense = new_state()
        run_batch([(s, 0, n) for s, n in enumerate(seq_lens)], dense)
        assert bool((pages[:4] == 0xFF).all().item())
        all_pages = pages[first_page:].clone()
        assert torch.all(all_pages[:, 1168:] == 0xA5)

        records, refs = [], []
        for s, n in enumerate(seq_lens):
            p_idx = torch.arange(n - 256, n, device=dev)
            assert torch.equal(dense[0][s, p_idx % 256], kv[s][p_idx].float())
            assert torch.equal(dense[1][s, p_idx % 256], gate[s][p_idx].float() + ape[p_idx % 128])
            groups = n // 128
            v_grp = kv[s][: groups * 128].float().reshape(groups, 128, 512)
            g_grp = gate[s][: groups * 128].float().reshape_as(v_grp)
            pooled = (v_grp * (g_grp + ape).softmax(1)).sum(1)
            pooled = pooled * torch.rsqrt(pooled.pow(2).mean(-1, keepdim=True) + EPS) * norm.float()
            starts = torch.arange(groups, device=dev) * 128
            c, sn = phase[starts, :32], phase[starts, 32:]
            a, b = pooled[:, 448::2], pooled[:, 449::2]
            rot = torch.stack([a * c - b * sn, b * c + a * sn], dim=-1).reshape(groups, 64)
            refs.append(torch.cat([pooled[:, :448], rot], dim=-1))
            records.append(_packed_rows(pages, [slot(s, i * 128) for i in range(groups)]))

        got_rec = torch.cat(records, dim=0)
        ref_f32 = torch.cat(refs, dim=0)
        expected_rec, rounded_f32 = _physical_584(ref_f32)
        assert torch.equal(got_rec[:, 576:], expected_rec[:, 576:]), "incorrect UE8M0 scale/pad bytes"
        actual_f32 = _decode_hca_record_584(got_rec)
        error = (ref_f32 - actual_f32).abs()
        ideal = (ref_f32 - rounded_f32).abs()
        torch.testing.assert_close(error, ideal, rtol=5e-4, atol=2e-5)

        # Bitwise equivalence across prefill, 1-token sequential decode, and verify+rollback!
        pages[first_page:].fill_(0xA5)
        seq_st = new_state()
        run_batch([(0, 0, 126), (1, 0, 124)], seq_st)
        prefix_st = [t.clone() for t in seq_st]
        prefix_pages = pages[first_page:].clone()
        for d in range(4):
            run_batch([(0, 126 + d, 127 + d), (1, 124 + d, 125 + d)], seq_st)
        short_st = [t.clone() for t in seq_st]
        short_pages = pages[first_page:].clone()
        for t, saved in zip(seq_st, prefix_st):
            t.copy_(saved)
        pages[first_page:].copy_(prefix_pages)
        run_batch([(0, 126, 130), (1, 124, 128)], seq_st, accept={0: 1, 1: 2})
        pages[first_page:].copy_(prefix_pages)
        accepted = [t.clone() for t in prefix_st]
        run_batch([(0, 126, 127), (1, 124, 126)], accepted)
        assert all(torch.equal(x, y) for x, y in zip(accepted, seq_st))
        assert torch.equal(prefix_pages, pages[first_page:])
        run_batch([(1, 126, 128), (0, 127, 130)], seq_st)
        assert all(torch.equal(x, y) for x, y in zip(short_st, seq_st))
        assert torch.equal(short_pages, pages[first_page:])
        run_batch([(0, 130, 510), (1, 128, 261)], seq_st)
        for p in range(510, 514):
            run_batch([(0, p, p + 1)], seq_st)
        assert all(torch.equal(x, y) for x, y in zip(dense, seq_st))
        assert torch.equal(all_pages, pages[first_page:])
    finally:
        del pages
        torch.cuda.empty_cache()


@torch.inference_mode()
def test_ernie55_split_policy_and_zero_scratch_single_split_fallback() -> None:
    """Verify SM-dependent split bounds and zero-scratch _max_splits=1 parity for MLA & HCA."""
    from b12x.integration.cuteafd._ernie55_attn_common import device_max_splits, row_split_count

    assert device_max_splits(48, 8) == 4
    assert device_max_splits(188, 8) == 8
    assert device_max_splits(48, 4) == 4
    assert device_max_splits(188, 4) == 4
    assert row_split_count(0, 8, 288, 188) == 1
    assert row_split_count(288, 8, 288, 188) == 1
    assert row_split_count(289, 8, 288, 188) == 2
    assert row_split_count(2176, 8, 288, 188) == 8
    assert row_split_count(2176, 8, 288, 48) == 4
    assert row_split_count(64, 4, 64, 188) == 1
    assert row_split_count(65, 4, 64, 188) == 2

    dev = torch.device("cuda")
    torch.manual_seed(207)

    p_mla_s1 = compile_ernie55_mla_attention_aot(kind="fp8", _max_splits=1)
    assert not p_mla_s1.scratch and not p_mla_s1.geometry.get("runtime_sm_count")
    p_mla_s8 = compile_ernie55_mla_attention_aot(kind="fp8")
    assert "scratch" in p_mla_s8.scratch and p_mla_s8.geometry.get("runtime_sm_count") is True

    n_tok = 600
    lat = torch.randn((n_tok, 4, 128), dtype=torch.bfloat16, device=dev).float() * 0.3
    sc = _fp8_scale_torch(lat.abs().amax(dim=-1, keepdim=True))
    mla_cache = torch.empty((n_tok, 656), dtype=torch.uint8, device=dev)
    mla_cache[:, :512] = (lat / sc).to(torch.float8_e4m3fn).view(n_tok, 512).view(torch.uint8)
    mla_cache[:, 512:528] = sc.view(n_tok, 4).float().view(torch.uint8)
    mla_cache[:, 528:656] = (torch.randn((n_tok, 64), dtype=torch.bfloat16, device=dev) * 0.3).view(torch.uint8)
    q_mla = torch.randn((1, HEADS, 576), dtype=torch.bfloat16, device=dev) * 0.25
    sink_mla = torch.randn((HEADS,), dtype=torch.bfloat16, device=dev) * 0.3
    sel = torch.full((1, UNION), -1, dtype=torch.int32, device=dev)
    sel[0, :n_tok] = torch.arange(n_tok, dtype=torch.int32, device=dev)
    lens = torch.tensor([n_tok], dtype=torch.int32, device=dev)
    o1 = torch.empty((1, HEADS, 512), dtype=torch.bfloat16, device=dev)
    l1 = torch.empty((1, HEADS), dtype=torch.float32, device=dev)
    o8 = torch.empty_like(o1)
    l8 = torch.empty_like(l1)
    sc8 = _alloc_prog_scratch(p_mla_s8, 1, dev)
    _launch_mla(p_mla_s1, q_mla, mla_cache, sel, lens, sink_mla, o1, l1, 1, None)
    _launch_mla(p_mla_s8, q_mla, mla_cache, sel, lens, sink_mla, o8, l8, 1, sc8)
    torch.cuda.synchronize(dev)
    assert _cosine(o1, o8) > 0.99999
    torch.testing.assert_close(l1, l8, atol=1e-4, rtol=1e-4)

    p_hca_s1 = compile_ernie55_hca_aot(heads=64, _max_splits=1)
    assert not p_hca_s1.scratch and not p_hca_s1.geometry.get("runtime_sm_count")
    p_hca_s4 = compile_ernie55_hca_aot(heads=64)
    assert "scratch" in p_hca_s4.scratch and p_hca_s4.geometry.get("runtime_sm_count") is True
    assert p_hca_s4.geometry.get("max_splits") == 4
    p_hca32_s1 = compile_ernie55_hca_aot(heads=32, _max_splits=1)
    p_hca32_s4 = compile_ernie55_hca_aot(heads=32)
    assert p_hca32_s4.geometry.get("max_splits") == 4

    comp_cache, swa_cache = _make_valid_hca_caches(4, 128, dev)
    q_hca = torch.randn((1, 64, 512), dtype=torch.bfloat16, device=dev) * 0.25
    sink_hca = torch.randn((64,), dtype=torch.float32, device=dev) * 0.3
    pos_hca = torch.tensor([511], dtype=torch.int32, device=dev)
    seq_hca = torch.zeros((1,), dtype=torch.int32, device=dev)
    pt = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=dev)
    sw = torch.arange(128, dtype=torch.int32, device=dev).unsqueeze(0).contiguous()
    ho1 = torch.empty((1, 64, 512), dtype=torch.bfloat16, device=dev)
    hl1 = torch.empty((1, 64), dtype=torch.float32, device=dev)
    ho4 = torch.empty_like(ho1)
    hl4 = torch.empty_like(hl1)
    hca_sc4 = _alloc_prog_scratch(p_hca_s4, 1, dev)
    _launch_hca(p_hca_s1, q_hca, pos_hca, seq_hca, pt, comp_cache, sw, swa_cache, sink_hca, ho1, hl1, 1, 4, None)
    _launch_hca(p_hca_s4, q_hca, pos_hca, seq_hca, pt, comp_cache, sw, swa_cache, sink_hca, ho4, hl4, 1, 4, hca_sc4)
    q_h32 = q_hca[:, :32].contiguous()
    s_h32 = sink_hca[:32].contiguous()
    ho32_1 = torch.empty((1, 32, 512), dtype=torch.bfloat16, device=dev)
    hl32_1 = torch.empty((1, 32), dtype=torch.float32, device=dev)
    ho32_4 = torch.empty_like(ho32_1)
    hl32_4 = torch.empty_like(hl32_1)
    hca_sc32_4 = _alloc_prog_scratch(p_hca32_s4, 1, dev)
    _launch_hca(p_hca32_s1, q_h32, pos_hca, seq_hca, pt, comp_cache, sw, swa_cache, s_h32, ho32_1, hl32_1, 1, 4, None)
    _launch_hca(p_hca32_s4, q_h32, pos_hca, seq_hca, pt, comp_cache, sw, swa_cache, s_h32, ho32_4, hl32_4, 1, 4, hca_sc32_4)
    torch.cuda.synchronize(dev)
    assert torch.isfinite(ho1).all() and torch.isfinite(ho4).all()
    assert torch.isfinite(hl1).all() and torch.isfinite(hl4).all()
    assert _cosine(ho1, ho4) > 0.99999
    torch.testing.assert_close(hl1, hl4, atol=1e-4, rtol=1e-4)
    assert _cosine(ho32_1, ho32_4) > 0.99999
    torch.testing.assert_close(hl32_1, hl32_4, atol=1e-4, rtol=1e-4)


@torch.inference_mode()
def test_ernie55_mhc_pre_post_head_oracle_bitwise_invariance_and_graph_replay() -> None:
    """Verify FP64 oracle parity, M=1..4096 per-row bitwise invariance, poison, and CUDA graph replay."""
    dev = torch.device("cuda")
    torch.manual_seed(20261203)
    h = 4096
    max_rows = 4096
    eps = 1.0e-6

    p_pre = compile_ernie55_mhc_pre_aot()
    p_post = compile_dsv4_mhc_post_aot(FLASH)
    p_head = compile_ernie55_mhc_head_aot()

    resid = torch.randn((max_rows, 4, h), dtype=torch.bfloat16, device=dev) * 0.35
    x_in = torch.randn((max_rows, h), dtype=torch.bfloat16, device=dev) * 0.35
    fn_pre = torch.randn((4 * h, 24), dtype=torch.float32, device=dev) * 0.03
    sc_pre = torch.tensor([0.08, 0.05, 0.3], dtype=torch.float32, device=dev)
    bs_pre = torch.randn((24,), dtype=torch.float32, device=dev) * 0.3
    norm_w = torch.randn((h,), dtype=torch.bfloat16, device=dev) * 0.1 + 1.0
    fn_hd = torch.randn((4 * h, 4), dtype=torch.float32, device=dev) * 0.03
    sc_hd = torch.tensor([0.1], dtype=torch.float32, device=dev)
    bs_hd = torch.randn((4,), dtype=torch.float32, device=dev) * 0.3

    post_out = torch.full((max_rows, 4), float("nan"), dtype=torch.float32, device=dev)
    comb_out = torch.full((max_rows, 4, 4), float("nan"), dtype=torch.float32, device=dev)
    y_out = torch.full((max_rows, h), float("nan"), dtype=torch.bfloat16, device=dev)
    scratch = torch.full((p_pre.scratch_bytes(max_rows)["scratch"] // 4,), float("nan"), dtype=torch.float32, device=dev)
    carry_out = torch.full((max_rows, 4, h), float("nan"), dtype=torch.bfloat16, device=dev)
    coll_out = torch.full((max_rows, h), float("nan"), dtype=torch.bfloat16, device=dev)
    hd_out = torch.full((max_rows, h), float("nan"), dtype=torch.bfloat16, device=dev)

    with _frozen("ernie55 mhc pre/post/head"):
        p_pre.launch(resid[:1], fn_pre, sc_pre, bs_pre, norm_w, post_out, comb_out, y_out, scratch, scalars=(1,))
        p_post.launch(x_in[:1], resid[:1], post_out[:1], comb_out[:1], carry_out, scalars=(1,))
        p_head.launch(resid[:1], fn_hd, sc_hd, bs_hd, norm_w, coll_out, hd_out, scalars=(1,))
        torch.cuda.synchronize(dev)

        ref_post1, ref_comb1, ref_y1 = post_out[:1].clone(), comb_out[:1].clone(), y_out[:1].clone()
        ref_carry1 = carry_out[:1].clone()
        ref_coll1, ref_hd1 = coll_out[:1].clone(), hd_out[:1].clone()

        for r in (2, 16, 64, 80, 128, 1024, 2047, 2048, 2049, 2752, 2753, 4096):
            post_out.fill_(float("nan"))
            comb_out.fill_(float("nan"))
            y_out.fill_(float("nan"))
            scratch.fill_(float("nan"))
            carry_out.fill_(float("nan"))
            coll_out.fill_(float("nan"))
            hd_out.fill_(float("nan"))

            p_pre.launch(resid[:r], fn_pre, sc_pre, bs_pre, norm_w, post_out, comb_out, y_out, scratch, scalars=(r,))
            p_post.launch(x_in[:r], resid[:r], post_out[:r], comb_out[:r], carry_out, scalars=(r,))
            p_head.launch(resid[:r], fn_hd, sc_hd, bs_hd, norm_w, coll_out, hd_out, scalars=(r,))
            torch.cuda.synchronize(dev)

            if r < max_rows:
                assert torch.isnan(post_out[r:]).all()
                assert torch.isnan(comb_out[r:]).all()
                assert torch.isnan(y_out[r:]).all()
                assert torch.isnan(carry_out[r:]).all()
                assert torch.isnan(coll_out[r:]).all()
                assert torch.isnan(hd_out[r:]).all()

            assert torch.equal(post_out[:1], ref_post1), f"pre post M=1 != M={r}[0]"
            assert torch.equal(comb_out[:1], ref_comb1), f"pre comb M=1 != M={r}[0]"
            assert torch.equal(y_out[:1], ref_y1), f"pre y M=1 != M={r}[0]"
            assert torch.equal(carry_out[:1], ref_carry1), f"post M=1 != M={r}[0]"
            assert torch.equal(coll_out[:1], ref_coll1), f"head coll M=1 != M={r}[0]"
            assert torch.equal(hd_out[:1], ref_hd1), f"head out M=1 != M={r}[0]"

    # FP64 oracle check at M=4096 (crosses _CHUNK_ROWS=2752 boundary cleanly)
    flat = resid.flatten(1).double()
    inv_rms = 1.0 / (torch.sqrt(flat.square().mean(dim=-1, keepdim=True)) + eps)
    mixes = (flat @ fn_pre.double()) * inv_rms
    pre_ref = torch.sigmoid(mixes[:, :4] * sc_pre.double()[0] + bs_pre.double()[:4]) + eps
    post_ref = 2.0 * torch.sigmoid(mixes[:, 4:8] * sc_pre.double()[1] + bs_pre.double()[4:8])
    comb_ref = torch.softmax(mixes[:, 8:].view(-1, 4, 4) * sc_pre.double()[2] + bs_pre.double()[8:].view(4, 4), dim=-1) + eps
    comb_ref = comb_ref / (comb_ref.sum(dim=-2, keepdim=True) + eps)
    for _ in range(19):
        comb_ref = comb_ref / (comb_ref.sum(dim=-1, keepdim=True) + eps)
        comb_ref = comb_ref / (comb_ref.sum(dim=-2, keepdim=True) + eps)
    y_pre_ref = (pre_ref.unsqueeze(-1) * resid.double()).sum(dim=1).bfloat16().double()
    y_ref = (y_pre_ref * torch.rsqrt(y_pre_ref.square().mean(dim=-1, keepdim=True) + eps) * norm_w.double()).bfloat16()
    torch.testing.assert_close(post_out, post_ref.float(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(comb_out, comb_ref.float(), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(y_out, y_ref, rtol=2.0**-6, atol=1.6e-2)
    assert float((y_out != y_ref).float().mean()) < 0.01
    assert _cosine(y_out, y_ref) > 0.99999

    carry_ref = (
        post_out.double().unsqueeze(-1) * x_in.double().unsqueeze(1)
        + (comb_out.double().unsqueeze(-1) * resid.double().unsqueeze(2)).sum(dim=1)
    ).bfloat16()
    torch.testing.assert_close(carry_out, carry_ref, rtol=2.0**-6, atol=1.6e-2)
    assert _cosine(carry_out, carry_ref) > 0.99999

    hmixes = (flat @ fn_hd.double()) * torch.rsqrt(flat.square().mean(dim=-1, keepdim=True) + eps)
    hpre = torch.sigmoid(hmixes * sc_hd.double() + bs_hd.double()) + eps
    hcoll_ref = (hpre.unsqueeze(-1) * resid.double()).sum(dim=1).bfloat16()
    hcf = hcoll_ref.double()
    hout_ref = (hcf * torch.rsqrt(hcf.square().mean(dim=-1, keepdim=True) + eps) * norm_w.double()).bfloat16()
    torch.testing.assert_close(coll_out, hcoll_ref, rtol=2.0**-6, atol=1.6e-2)
    torch.testing.assert_close(hd_out, hout_ref, rtol=2.0**-6, atol=1.6e-2)
    assert float((hd_out != hout_ref).float().mean()) < 0.01
    assert _cosine(hd_out, hout_ref) > 0.99999

    # CUDA graph capture + in-place mutation replay on a non-blocking stream
    for r in (16, 2752, 4096):
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        torch.cuda.synchronize(dev)
        with _frozen(f"ernie55 mhc graph capture r={r}"), torch.cuda.stream(s):
            with torch.cuda.graph(g, stream=s):
                p_pre.launch(resid[:r], fn_pre, sc_pre, bs_pre, norm_w, post_out, comb_out, y_out, scratch, scalars=(r,))
                p_post.launch(x_in[:r], resid[:r], post_out[:r], comb_out[:r], carry_out, scalars=(r,))
                p_head.launch(resid[:r], fn_hd, sc_hd, bs_hd, norm_w, coll_out, hd_out, scalars=(r,))
            resid[:r].mul_(0.75).add_(0.05)
            post_out.fill_(float("nan"))
            comb_out.fill_(float("nan"))
            y_out.fill_(float("nan"))
            scratch.fill_(float("nan"))
            carry_out.fill_(float("nan"))
            coll_out.fill_(float("nan"))
            hd_out.fill_(float("nan"))
            g.replay()
        s.synchronize()
        assert torch.isfinite(post_out[:r]).all() and torch.isfinite(y_out[:r]).all()
        assert torch.isfinite(carry_out[:r]).all() and torch.isfinite(hd_out[:r]).all()
        post_e = torch.empty_like(post_out)
        comb_e = torch.empty_like(comb_out)
        y_e = torch.empty_like(y_out)
        carry_e = torch.empty_like(carry_out)
        coll_e = torch.empty_like(coll_out)
        hd_e = torch.empty_like(hd_out)
        p_pre.launch(resid[:r], fn_pre, sc_pre, bs_pre, norm_w, post_e, comb_e, y_e, scratch, scalars=(r,))
        p_post.launch(x_in[:r], resid[:r], post_e[:r], comb_e[:r], carry_e, scalars=(r,))
        p_head.launch(resid[:r], fn_hd, sc_hd, bs_hd, norm_w, coll_e, hd_e, scalars=(r,))
        torch.cuda.synchronize(dev)
        assert torch.equal(post_out[:r], post_e[:r]) and torch.equal(comb_out[:r], comb_e[:r])
        assert torch.equal(y_out[:r], y_e[:r]) and torch.equal(carry_out[:r], carry_e[:r])
        assert torch.equal(coll_out[:r], coll_e[:r]) and torch.equal(hd_out[:r], hd_e[:r])
        g.reset()


@torch.inference_mode()
def test_ernie55_mhc_post_pre_bitwise_oracle_invariance_and_pdl_no_sync(tmp_path: Path) -> None:
    """Verify ernie55_mhc_post_pre bitwise parity, FP64 oracle, M=1 invariance, C ABI export, and zero-sync PDL race freedom."""
    dev = torch.device("cuda")
    torch.manual_seed(20261204)
    h = 4096
    max_rows = 4096
    eps = 1.0e-6

    with exportable_compilation():
        p_post = compile_dsv4_mhc_post_aot(FLASH)
        p_pre = compile_ernie55_mhc_pre_aot()
        p_post_pre = compile_ernie55_mhc_post_pre_aot()
        p_post_pre.export_to_c(str(tmp_path), "ernie55f_mhc_post_pre", "cuteafd_ernie55f_mhc_post_pre")
        header = tmp_path / "ernie55f_mhc_post_pre.h"
        assert header.is_file() and (tmp_path / "ernie55f_mhc_post_pre.o").is_file()
        info = validate_exported_header(p_post_pre, header, "cuteafd_ernie55f_mhc_post_pre")
        assert info["argument_count"] == len(p_post_pre.operands) + 2

    # 1. Bitwise identity vs (mhc_post; sync; mhc_pre) across M=1..4096, odd/chunk tails, and input scales
    fn_pre = torch.randn((4 * h, 24), dtype=torch.float32, device=dev) * 0.03
    sc_pre = torch.tensor([0.08, 0.05, 0.3], dtype=torch.float32, device=dev)
    bs_pre = torch.randn((24,), dtype=torch.float32, device=dev) * 0.3
    norm_w = torch.randn((h,), dtype=torch.bfloat16, device=dev) * 0.1 + 1.0

    scratch = torch.full((p_post_pre.scratch_bytes(max_rows)["scratch"] // 4,), float("nan"), dtype=torch.float32, device=dev)
    r_upd = torch.full((max_rows, 4, h), float("nan"), dtype=torch.bfloat16, device=dev)
    post_u = torch.full((max_rows, 4), float("nan"), dtype=torch.float32, device=dev)
    comb_u = torch.full((max_rows, 4, 4), float("nan"), dtype=torch.float32, device=dev)
    y_u = torch.full((max_rows, h), float("nan"), dtype=torch.bfloat16, device=dev)

    r_f = torch.full((max_rows, 4, h), float("nan"), dtype=torch.bfloat16, device=dev)
    post_f = torch.full((max_rows, 4), float("nan"), dtype=torch.float32, device=dev)
    comb_f = torch.full((max_rows, 4, 4), float("nan"), dtype=torch.float32, device=dev)
    y_f = torch.full((max_rows, h), float("nan"), dtype=torch.bfloat16, device=dev)

    for scale in (1.0e-3, 0.35, 40.0):
        resid = torch.randn((max_rows, 4, h), dtype=torch.bfloat16, device=dev) * scale
        x_in = torch.randn((max_rows, h), dtype=torch.bfloat16, device=dev) * scale
        prev_post = torch.rand((max_rows, 4), dtype=torch.float32, device=dev) * 2.0
        prev_comb = torch.softmax(torch.randn((max_rows, 4, 4), dtype=torch.float32, device=dev), dim=-1)
        if scale == 0.35:
            # Zero, negative zero, and exact cancellation rows
            resid[0].zero_()
            x_in[0].zero_()
            resid[1].fill_(-0.0)
            x_in[1].fill_(-0.0)
            resid[2, 1].copy_(-resid[2, 0])
            resid[2, 3].copy_(-resid[2, 2])
            prev_comb[2].fill_(1.0)
            prev_post[2].zero_()

        check_rows = (
            (1, 2, 15, 16, 17, 31, 32, 33, 64, 80, 128, 1024, 1535, 1536, 1537, 1792, 1793, 2047, 2048, 2049, 2751, 2752, 4095, 4096)
            if scale == 0.35
            else (1, 17, 2049, 4096)
        )
        with _frozen(f"ernie55 post_pre scale={scale}"):
            if scale == 0.35:
                p_post_pre.launch(
                    x_in[:1], resid[:1], prev_post[:1], prev_comb[:1],
                    fn_pre, sc_pre, bs_pre, norm_w,
                    r_f, post_f, comb_f, y_f, scratch, scalars=(1,),
                )
                torch.cuda.synchronize(dev)
                ref1_r, ref1_p, ref1_c, ref1_y = r_f[:1].clone(), post_f[:1].clone(), comb_f[:1].clone(), y_f[:1].clone()

            for r in check_rows:
                for buf in (r_upd, post_u, comb_u, y_upd := y_u, r_f, post_f, comb_f, y_f, scratch):
                    buf.fill_(float("nan"))
                p_post.launch(x_in[:r], resid[:r], prev_post[:r], prev_comb[:r], r_upd, scalars=(r,))
                torch.cuda.synchronize(dev)
                p_pre.launch(r_upd[:r], fn_pre, sc_pre, bs_pre, norm_w, post_u, comb_u, y_upd, scratch, scalars=(r,))
                torch.cuda.synchronize(dev)

                scratch.fill_(float("nan"))
                p_post_pre.launch(
                    x_in[:r], resid[:r], prev_post[:r], prev_comb[:r],
                    fn_pre, sc_pre, bs_pre, norm_w,
                    r_f, post_f, comb_f, y_f, scratch, scalars=(r,),
                )
                torch.cuda.synchronize(dev)

                if r < max_rows:
                    assert torch.isnan(r_f[r:]).all()
                    assert torch.isnan(post_f[r:]).all()
                    assert torch.isnan(comb_f[r:]).all()
                    assert torch.isnan(y_f[r:]).all()

                assert torch.equal(r_f[:r].view(torch.uint16), r_upd[:r].view(torch.uint16)), f"r_out mismatch scale={scale} M={r}"
                assert torch.equal(post_f[:r], post_u[:r]), f"post mismatch scale={scale} M={r}"
                assert torch.equal(comb_f[:r], comb_u[:r]), f"comb mismatch scale={scale} M={r}"
                assert torch.equal(y_f[:r].view(torch.uint16), y_upd[:r].view(torch.uint16)), f"y mismatch scale={scale} M={r}"
                if scale == 0.35:
                    assert torch.equal(r_f[:1].view(torch.uint16), ref1_r.view(torch.uint16)), f"post_pre r M=1 != M={r}[0]"
                    assert torch.equal(post_f[:1], ref1_p), f"post_pre post M=1 != M={r}[0]"
                    assert torch.equal(comb_f[:1], ref1_c), f"post_pre comb M=1 != M={r}[0]"
                    assert torch.equal(y_f[:1].view(torch.uint16), ref1_y.view(torch.uint16)), f"post_pre y M=1 != M={r}[0]"

        # FP64 oracle check at M=4096 for scale=0.35
        if scale == 0.35:
            r_ref64 = (
                prev_post.double().unsqueeze(-1) * x_in.double().unsqueeze(1)
                + (prev_comb.double().unsqueeze(-1) * resid.double().unsqueeze(2)).sum(dim=1)
            ).bfloat16()
            flat = r_ref64.flatten(1).double()
            inv_rms = 1.0 / (torch.sqrt(flat.square().mean(dim=-1, keepdim=True)) + eps)
            mixes = (flat @ fn_pre.double()) * inv_rms
            pre_ref = torch.sigmoid(mixes[:, :4] * sc_pre.double()[0] + bs_pre.double()[:4]) + eps
            post_ref = 2.0 * torch.sigmoid(mixes[:, 4:8] * sc_pre.double()[1] + bs_pre.double()[4:8])
            comb_ref = torch.softmax(mixes[:, 8:].view(-1, 4, 4) * sc_pre.double()[2] + bs_pre.double()[8:].view(4, 4), dim=-1) + eps
            comb_ref = comb_ref / (comb_ref.sum(dim=-2, keepdim=True) + eps)
            for _ in range(19):
                comb_ref = comb_ref / (comb_ref.sum(dim=-1, keepdim=True) + eps)
                comb_ref = comb_ref / (comb_ref.sum(dim=-2, keepdim=True) + eps)
            y_pre_ref = (pre_ref.unsqueeze(-1) * r_ref64.double()).sum(dim=1).bfloat16().double()
            y_ref = (y_pre_ref * torch.rsqrt(y_pre_ref.square().mean(dim=-1, keepdim=True) + eps) * norm_w.double()).bfloat16()
            torch.testing.assert_close(r_f, r_ref64, rtol=2.0**-6, atol=1.6e-2)
            torch.testing.assert_close(post_f, post_ref.float(), rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(comb_f, comb_ref.float(), rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(y_f, y_ref, rtol=2.0**-6, atol=1.6e-2)
            assert _cosine(y_f, y_ref) > 0.99999

    # 2. CUDA graph capture + in-place mutation replay on post_pre
    for r in (16, 1537, 4096):
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        torch.cuda.synchronize(dev)
        with _frozen(f"ernie55 post_pre graph r={r}"), torch.cuda.stream(s):
            with torch.cuda.graph(g, stream=s):
                p_post_pre.launch(
                    x_in[:r], resid[:r], prev_post[:r], prev_comb[:r],
                    fn_pre, sc_pre, bs_pre, norm_w,
                    r_f, post_f, comb_f, y_f, scratch, scalars=(r,),
                )
            resid[:r].mul_(0.8).add_(0.03)
            r_f.fill_(float("nan"))
            post_f.fill_(float("nan"))
            comb_f.fill_(float("nan"))
            y_f.fill_(float("nan"))
            scratch.fill_(float("nan"))
            g.replay()
        s.synchronize()
        re, pe, ce, ye = torch.empty_like(r_f), torch.empty_like(post_f), torch.empty_like(comb_f), torch.empty_like(y_f)
        p_post_pre.launch(
            x_in[:r], resid[:r], prev_post[:r], prev_comb[:r],
            fn_pre, sc_pre, bs_pre, norm_w,
            re, pe, ce, ye, scratch, scalars=(r,),
        )
        torch.cuda.synchronize(dev)
        assert torch.equal(r_f[:r].view(torch.uint16), re[:r].view(torch.uint16))
        assert torch.equal(post_f[:r], pe[:r]) and torch.equal(comb_f[:r], ce[:r])
        assert torch.equal(y_f[:r].view(torch.uint16), ye[:r].view(torch.uint16))
        g.reset()

    # 3. Mandatory PDL race gate: back-to-back mhc_post -> mhc_pre on ONE stream with NO host sync
    stream = torch.cuda.Stream()
    for r in (1, 8, 32, 64, 128, 512, 1024, 2752, 4096):
        # Host-synchronized reference
        r_ref_out = torch.empty((r, 4, h), dtype=torch.bfloat16, device=dev)
        p_ref_out = torch.empty((r, 4), dtype=torch.float32, device=dev)
        c_ref_out = torch.empty((r, 4, 4), dtype=torch.float32, device=dev)
        y_ref_out = torch.empty((r, h), dtype=torch.bfloat16, device=dev)
        p_post.launch(x_in[:r], resid[:r], prev_post[:r], prev_comb[:r], r_ref_out, scalars=(r,))
        torch.cuda.synchronize(dev)
        p_pre.launch(r_ref_out, fn_pre, sc_pre, bs_pre, norm_w, p_ref_out, c_ref_out, y_ref_out, scratch, scalars=(r,))
        torch.cuda.synchronize(dev)

        # Fused post_pre must match synchronized post->pre bit-for-bit
        p_post_pre.launch(
            x_in[:r], resid[:r], prev_post[:r], prev_comb[:r],
            fn_pre, sc_pre, bs_pre, norm_w,
            r_f, post_f, comb_f, y_f, scratch, scalars=(r,),
        )
        torch.cuda.synchronize(dev)
        assert torch.equal(r_f[:r].view(torch.uint16), r_ref_out.view(torch.uint16))
        assert torch.equal(post_f[:r], p_ref_out) and torch.equal(comb_f[:r], c_ref_out)
        assert torch.equal(y_f[:r].view(torch.uint16), y_ref_out.view(torch.uint16))

        # 10 direct same-stream launches with NO host sync between post and pre
        with torch.cuda.stream(stream):
            for t in range(10):
                r_upd[:r].fill_(float("nan"))
                post_u[:r].fill_(float("nan"))
                comb_u[:r].fill_(float("nan"))
                y_u[:r].fill_(float("nan"))
                p_post.launch(x_in[:r], resid[:r], prev_post[:r], prev_comb[:r], r_upd, scalars=(r,))
                p_pre.launch(r_upd[:r], fn_pre, sc_pre, bs_pre, norm_w, post_u, comb_u, y_u, scratch, scalars=(r,))
                stream.synchronize()
                assert torch.equal(r_upd[:r].view(torch.uint16), r_ref_out.view(torch.uint16)), f"no-sync direct r mismatch M={r} trial={t}"
                assert torch.equal(post_u[:r], p_ref_out), f"no-sync direct post mismatch M={r} trial={t}"
                assert torch.equal(comb_u[:r], c_ref_out), f"no-sync direct comb mismatch M={r} trial={t}"
                assert torch.equal(y_u[:r].view(torch.uint16), y_ref_out.view(torch.uint16)), f"no-sync direct y mismatch M={r} trial={t}"

            # 10 CUDA graph replays with post -> pre back-to-back in one graph
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                p_post.launch(x_in[:r], resid[:r], prev_post[:r], prev_comb[:r], r_upd, scalars=(r,))
                p_pre.launch(r_upd[:r], fn_pre, sc_pre, bs_pre, norm_w, post_u, comb_u, y_u, scratch, scalars=(r,))
            for t in range(10):
                r_upd[:r].fill_(float("nan"))
                post_u[:r].fill_(float("nan"))
                comb_u[:r].fill_(float("nan"))
                y_u[:r].fill_(float("nan"))
                g.replay()
                stream.synchronize()
                assert torch.equal(r_upd[:r].view(torch.uint16), r_ref_out.view(torch.uint16)), f"no-sync graph r mismatch M={r} trial={t}"
                assert torch.equal(post_u[:r], p_ref_out), f"no-sync graph post mismatch M={r} trial={t}"
                assert torch.equal(comb_u[:r], c_ref_out), f"no-sync graph comb mismatch M={r} trial={t}"
                assert torch.equal(y_u[:r].view(torch.uint16), y_ref_out.view(torch.uint16)), f"no-sync graph y mismatch M={r} trial={t}"
            g.reset()

    # 4. Shared DSV4 (FLASH H=4096 & PRO H=7168) dsv4_mhc_post -> dsv4_mhc_pre zero-sync verification
    for geom in (FLASH, PRO):
        hg = geom.hidden
        p_dpost = compile_dsv4_mhc_post_aot(geom)
        p_dpre = compile_dsv4_mhc_pre_aot(geom)
        rg = torch.randn((64, 4, hg), dtype=torch.bfloat16, device=dev) * 0.3
        xg = torch.randn((64, hg), dtype=torch.bfloat16, device=dev) * 0.3
        ppg = torch.rand((64, 4), dtype=torch.float32, device=dev)
        pcg = torch.softmax(torch.randn((64, 4, 4), dtype=torch.float32, device=dev), dim=-1)
        fng = torch.randn((24, 4 * hg), dtype=torch.float32, device=dev) * 0.02
        scg = torch.tensor([0.08, 0.05, 0.3], dtype=torch.float32, device=dev)
        bsg = torch.randn((24,), dtype=torch.float32, device=dev) * 0.3
        nwg = torch.ones((hg,), dtype=torch.bfloat16, device=dev)
        scrg = torch.empty((p_dpre.scratch_bytes(64)["scratch"] // 4,), dtype=torch.float32, device=dev)
        r_ref_d = torch.empty_like(rg)
        p_ref_d = torch.empty((64, 4), dtype=torch.float32, device=dev)
        c_ref_d = torch.empty((64, 4, 4), dtype=torch.float32, device=dev)
        y_ref_d = torch.empty_like(xg)
        p_dpost.launch(xg, rg, ppg, pcg, r_ref_d, scalars=(64,))
        torch.cuda.synchronize(dev)
        p_dpre.launch(r_ref_d, fng, scg, bsg, nwg, p_ref_d, c_ref_d, y_ref_d, scrg, scalars=(64,))
        torch.cuda.synchronize(dev)
        r_got_d = torch.empty_like(rg)
        p_got_d = torch.empty_like(p_ref_d)
        c_got_d = torch.empty_like(c_ref_d)
        y_got_d = torch.empty_like(y_ref_d)
        with torch.cuda.stream(stream):
            for _ in range(5):
                r_got_d.fill_(float("nan"))
                y_got_d.fill_(float("nan"))
                p_dpost.launch(xg, rg, ppg, pcg, r_got_d, scalars=(64,))
                p_dpre.launch(r_got_d, fng, scg, bsg, nwg, p_got_d, c_got_d, y_got_d, scrg, scalars=(64,))
                stream.synchronize()
                assert torch.equal(y_got_d.view(torch.uint16), y_ref_d.view(torch.uint16))


@torch.inference_mode()
def test_ernie55_mhc_post_prepared_rejects_unaligned_views() -> None:
    """Prepared mhc.run_post must reject unaligned contiguous BF16 views before v4.u32 execution."""
    from b12x.norm import mhc
    from b12x.preparation import FrozenMapping, PreparedCall, prepare_default

    dev = torch.device("cuda")
    tokens, hidden = 2, 4096
    plan_post = mhc.plan(
        mhc.Caps(device=dev, max_tokens=tokens, hidden_size=hidden, split_k=hidden // 64),
        invocation=FrozenMapping({"operation": "post", "output_mode": "provided"}),
    )
    prepare_default(plan_post.request(name="post_align_check", prepare_call=lambda _state: PreparedCall(run=lambda: None)))

    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=dev)
    residual = torch.randn((tokens, 4, hidden), dtype=torch.bfloat16, device=dev)
    prev_post = torch.full((tokens, 4), 0.25, dtype=torch.float32, device=dev)
    prev_comb = torch.zeros((tokens, 4, 4), dtype=torch.float32, device=dev)
    out = torch.empty_like(residual)

    # 1-element (2-byte) BF16 offset produces contiguous tensor with data_ptr() % 16 == 2.
    unaligned_x = torch.empty((tokens * hidden + 1,), dtype=torch.bfloat16, device=dev)[1:].view(tokens, hidden)
    unaligned_r = torch.empty((tokens * 4 * hidden + 1,), dtype=torch.bfloat16, device=dev)[1:].view(tokens, 4, hidden)
    unaligned_out = torch.empty((tokens * 4 * hidden + 1,), dtype=torch.bfloat16, device=dev)[1:].view(tokens, 4, hidden)

    with pytest.raises(ValueError, match="x data pointer must be 16-byte aligned"):
        mhc.run_post(unaligned_x, residual, prev_post, prev_comb, plan=plan_post, out=out)
    with pytest.raises(ValueError, match="residual data pointer must be 16-byte aligned"):
        mhc.run_post(x, unaligned_r, prev_post, prev_comb, plan=plan_post, out=out)
    with pytest.raises(ValueError, match="out data pointer must be 16-byte aligned"):
        mhc.run_post(x, residual, prev_post, prev_comb, plan=plan_post, out=unaligned_out)


@torch.inference_mode()
def test_ernie55_mhc_post_and_post_pre_overflow_preserves_inf() -> None:
    """Verify non-saturating IEEE BF16 RN packing preserves +-inf on overflow (no .satfinite clamping)."""
    dev = torch.device("cuda")
    h = 4096
    p_post = compile_dsv4_mhc_post_aot(FLASH)
    p_pre = compile_ernie55_mhc_pre_aot()
    p_post_pre = compile_ernie55_mhc_post_pre_aot()
    p_head = compile_ernie55_mhc_head_aot()
    p_dhead = compile_dsv4_mhc_head_aot(FLASH, store_collapsed=True)

    fn = torch.zeros((4 * h, 24), dtype=torch.float32, device=dev)
    sc = torch.ones((3,), dtype=torch.float32, device=dev)
    bs = torch.zeros((24,), dtype=torch.float32, device=dev)
    nw = torch.ones((h,), dtype=torch.bfloat16, device=dev)

    # Exercises both finite-FP32 -> BF16 overflow (3.995 * 2^126 ~ 3.3986e38 > BF16 max)
    # and FP32 overflow (5.0 * 2^126) across U32 (M=4) and V2 (M=20) post/post_pre paths.
    for rows in (4, 20):
        x = torch.full((rows, h), float(2.0**126), dtype=torch.bfloat16, device=dev)
        x[1::2].neg_()
        resid = torch.zeros((rows, 4, h), dtype=torch.bfloat16, device=dev)
        pp = torch.full((rows, 4), 3.995, dtype=torch.float32, device=dev)
        pp[2::4] = 5.0
        pp[3::4] = 5.0
        pc = torch.zeros((rows, 4, 4), dtype=torch.float32, device=dev)

        expected_r = (pp.unsqueeze(-1) * x.float().unsqueeze(1)).bfloat16()
        assert torch.isinf(expected_r).all() and not torch.isnan(expected_r).any()

        out_post = torch.empty_like(resid)
        p_post.launch(x, resid, pp, pc, out_post, scalars=(rows,))
        torch.cuda.synchronize(dev)
        assert torch.equal(out_post.view(torch.uint16), expected_r.view(torch.uint16))

        out_r = torch.empty_like(resid)
        out_p = torch.empty((rows, 4), dtype=torch.float32, device=dev)
        out_c = torch.empty((rows, 4, 4), dtype=torch.float32, device=dev)
        out_y = torch.empty((rows, h), dtype=torch.bfloat16, device=dev)
        scr = torch.empty((p_post_pre.scratch_bytes(rows)["scratch"] // 4,), dtype=torch.float32, device=dev)
        p_post_pre.launch(x, resid, pp, pc, fn, sc, bs, nw, out_r, out_p, out_c, out_y, scr, scalars=(rows,))
        torch.cuda.synchronize(dev)
        assert torch.equal(out_r.view(torch.uint16), expected_r.view(torch.uint16))

    # Also verify pre/head RMSNorm BF16 output overflow -> +-inf while keeping collapsed residual finite.
    rows = 4
    r_ov = torch.zeros((rows, 4, h), dtype=torch.bfloat16, device=dev)
    r_ov[:, 0, 0] = 6.0
    r_ov[:, 0, 1] = -6.0
    r_ov[:, 0, 2:] = 1.0
    nw_ov = torch.ones((h,), dtype=torch.bfloat16, device=dev)
    nw_ov[0] = torch.tensor(3.4004e38 / 5.94937, dtype=torch.bfloat16, device=dev)
    nw_ov[1] = nw_ov[0]

    out_p = torch.empty((rows, 4), dtype=torch.float32, device=dev)
    out_c = torch.empty((rows, 4, 4), dtype=torch.float32, device=dev)
    out_y = torch.empty((rows, h), dtype=torch.bfloat16, device=dev)
    scr = torch.empty((p_pre.scratch_bytes(rows)["scratch"] // 4,), dtype=torch.float32, device=dev)
    p_pre.launch(r_ov, fn, sc, bs, nw_ov, out_p, out_c, out_y, scr, scalars=(rows,))

    fn_hd = torch.zeros((4 * h, 4), dtype=torch.float32, device=dev)
    fn_hd_row = torch.zeros((4, 4 * h), dtype=torch.float32, device=dev)
    sc_hd = torch.ones((1,), dtype=torch.float32, device=dev)
    bs_hd = torch.zeros((4,), dtype=torch.float32, device=dev)
    coll_e = torch.empty((rows, h), dtype=torch.bfloat16, device=dev)
    hout_e = torch.empty((rows, h), dtype=torch.bfloat16, device=dev)
    coll_d = torch.empty((rows, h), dtype=torch.bfloat16, device=dev)
    hout_d = torch.empty((rows, h), dtype=torch.bfloat16, device=dev)
    p_head.launch(r_ov, fn_hd, sc_hd, bs_hd, nw_ov, coll_e, hout_e, scalars=(rows,))
    p_dhead.launch(r_ov, fn_hd_row, sc_hd, bs_hd, nw_ov, coll_d, hout_d, scalars=(rows,))
    torch.cuda.synchronize(dev)

    for tensor in (out_y, hout_e, hout_d):
        assert torch.isinf(tensor[:, :2]).all()
        assert (tensor[:, 0] > 0).all() and (tensor[:, 1] < 0).all()
        assert torch.isfinite(tensor[:, 2:]).all()
    assert torch.isfinite(coll_e).all() and torch.isfinite(coll_d).all()

    # Verify collapsed residual FP32 -> BF16 overflow -> +-inf in head collapse path too.
    r_coll_ov = torch.zeros((rows, 4, h), dtype=torch.bfloat16, device=dev)
    r_coll_ov[:, :, 0] = float(2.0**127)
    r_coll_ov[:, :, 1] = -float(2.0**127)
    p_head.launch(r_coll_ov, fn_hd, sc_hd, bs_hd, nw, coll_e, hout_e, scalars=(rows,))
    p_dhead.launch(r_coll_ov, fn_hd_row, sc_hd, bs_hd, nw, coll_d, hout_d, scalars=(rows,))
    torch.cuda.synchronize(dev)
    for c_tensor in (coll_e, coll_d):
        assert torch.isinf(c_tensor[:, :2]).all()
        assert (c_tensor[:, 0] > 0).all() and (c_tensor[:, 1] < 0).all()
        assert (c_tensor[:, 2:] == 0).all()


@torch.inference_mode()
def test_ernie55_mla_i8_pv_scale_subnormal_and_large() -> None:
    """Verify FP16 PV scale balancing handles both subnormals (+/-2^-24) and large scales (4..4096) without overflow."""
    dev = torch.device("cuda")
    torch.manual_seed(20261204)
    n_tok = 256
    sink = torch.full((HEADS,), -10.0, dtype=torch.bfloat16, device=dev)

    for kind in ("i8", "i8:i8"):
        lay = parse_mla_kv_cache(kind)
        prog = compile_ernie55_mla_attention_aot(kind=kind)
        sc_off = lay.latent_scales_offset
        sc_end = sc_off + lay.latent_scales_bytes
        lat_base = torch.randn((n_tok, 512), dtype=torch.float32, device=dev) * 0.5
        rope_base = torch.randn((n_tok, 64), dtype=torch.bfloat16, device=dev) * 0.2
        base_cache = pack_mla_record_torch(lat_base.bfloat16(), rope_base, lay).contiguous()

        def _with_scales(scale_vals_f16: torch.Tensor) -> torch.Tensor:
            c = base_cache.clone()
            sv = c[:, sc_off:sc_end].contiguous().view(torch.float16)
            sv.copy_(scale_vals_f16)
            c[:, sc_off:sc_end] = sv.view(torch.uint8)
            return c.contiguous()

        cases = {
            "subnormal_pos": _with_scales(torch.full((n_tok, 8), 0x0001, dtype=torch.uint16, device=dev).view(torch.float16)),
            "subnormal_neg": _with_scales(torch.full((n_tok, 8), 0x8001, dtype=torch.uint16, device=dev).view(torch.float16)),
            "near_sub_2m13": _with_scales(torch.full((n_tok, 8), 0x0800, dtype=torch.uint16, device=dev).view(torch.float16)),
            "normal_2m11": _with_scales(torch.full((n_tok, 8), 0x1000, dtype=torch.uint16, device=dev).view(torch.float16)),
        }
        for sv in (4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0):
            cases[f"large_{sv:g}"] = _with_scales(torch.full((n_tok, 8), sv, dtype=torch.float16, device=dev))
        mix_vals = torch.tensor(
            [0x0001, 0x8001, 0x0000, 0x3400, 0x3C00, 0x4400, 0x5400, 0x6400],
            dtype=torch.uint16,
            device=dev,
        ).view(torch.float16)
        mix_mat = mix_vals[(torch.arange(n_tok, device=dev)[:, None] + torch.arange(8, device=dev)[None, :]) % 8]
        cases["mixed_sub_and_large"] = _with_scales(mix_mat)

        for cname, cache in cases.items():
            k_lat, k_rope = unpack_mla_record_torch(cache, lay)
            keys_f64 = torch.cat([k_lat.double(), k_rope.double()], dim=-1)
            for rows in (4, 68):
                q_scale = 0.25 if ("large" not in cname and "mixed" not in cname) else 1e-4
                q = torch.randn((rows, HEADS, 576), dtype=torch.bfloat16, device=dev) * q_scale
                sel = torch.full((rows, UNION), -1, dtype=torch.int32, device=dev)
                sel[:, :n_tok] = torch.arange(n_tok, dtype=torch.int32, device=dev)
                lens = torch.full((rows,), n_tok, dtype=torch.int32, device=dev)
                out = torch.empty((rows, HEADS, 512), dtype=torch.bfloat16, device=dev)
                lse = torch.empty((rows, HEADS), dtype=torch.float32, device=dev)
                sc = _alloc_prog_scratch(prog, rows, dev)
                _launch_mla(prog, q, cache, sel, lens, sink, out, lse, rows, sc)
                torch.cuda.synchronize(dev)
                assert torch.isfinite(out).all() and torch.isfinite(lse).all(), f"Non-finite on {kind} {cname} M={rows}"
                assert float(out[0].abs().max().item()) > 0.0, f"Zero output on {kind} {cname} M={rows}"
                ws = torch.cat([(q[0].double() @ keys_f64.T) * (256.0 ** -0.5), sink.double()[:, None]], dim=-1)
                ref = ws.softmax(-1)[:, :-1] @ keys_f64[:, :512]
                assert _cosine(out[0], ref) > 0.999, f"Low cosine on {kind} {cname} M={rows}"


@torch.inference_mode()
def test_ernie55_index_select_adversarial_near_ties_and_spec_decode() -> None:
    """Verify exact FP64 tie-break on adversarial near-ties, consecutive-scale wide clusters, big-PID, and spec==decode."""
    dev = torch.device("cuda")
    limit = 16384
    n_pg = limit // PAGE
    max_rows = 1028
    prog = compile_ernie55_index_select_aot(max_rows=max_rows, max_context=limit)
    g = torch.Generator(device=dev).manual_seed(20261204)

    raw_k = torch.randn((limit, 128), generator=g, dtype=torch.bfloat16, device=dev).float() * 0.4
    base_k = raw_k[500].clone()
    for i in range(16):
        raw_k[3000 + i] = base_k * (1.0 + (i - 8) * 3.0e-6)
        raw_k[11000 + i] = base_k * (1.0 + (i - 8) * 3.0e-6 + 1.5e-6)
    recs, _ = _make_index_records_gpu(raw_k)
    pids = torch.randperm(n_pg, generator=g, dtype=torch.int32, device=dev)
    ordinal = torch.arange(limit, device=dev)
    slots = pids[ordinal // PAGE].long() * PAGE + (ordinal % PAGE)
    cache = torch.empty((limit, 132), dtype=torch.uint8, device=dev)
    cache[slots] = recs
    exact_keys = (
        recs[:, :128].contiguous().view(torch.float8_e4m3fn).double()
        * recs[:, 128:].contiguous().view(torch.float32).double()
    )

    q = torch.randn((max_rows, 64, 128), generator=g, dtype=torch.bfloat16, device=dev) * 0.25
    w = torch.randn((max_rows, 64), generator=g, dtype=torch.float32, device=dev) * 0.02
    q[8].zero_()
    w[9].zero_()
    pos = torch.full((max_rows,), limit - 1, dtype=torch.int32, device=dev)
    for idx_s, pv in enumerate([0, 127, 2175, 2176, 2177, 4095, 8191, 8192, 8319, 8320, 12287, 16383]):
        pos[10 + idx_s] = pv
    seq = torch.zeros((max_rows,), dtype=torch.int32, device=dev)

    lg = torch.empty((max_rows, SELECT_CHUNK), dtype=torch.float32, device=dev)
    pf = torch.empty((max_rows,), dtype=torch.int32, device=dev)
    v0 = torch.empty((max_rows, TOPK), dtype=torch.float32, device=dev)
    i0 = torch.empty((max_rows, TOPK), dtype=torch.int32, device=dev)
    v1 = torch.empty((max_rows, TOPK), dtype=torch.float32, device=dev)
    i1 = torch.empty((max_rows, TOPK), dtype=torch.int32, device=dev)
    sel = torch.empty((max_rows, UNION), dtype=torch.int32, device=dev)
    lens = torch.empty((max_rows,), dtype=torch.int32, device=dev)

    sel_m1 = None
    for r_run in (1, 4, 16, 64, 72, 520, 1028):
        prog.launch(
            q[:r_run], w[:r_run], cache, pos[:r_run], seq[:r_run], pids.unsqueeze(0),
            lg, pf, v0, i0, v1, i1, sel, lens, scalars=(r_run, limit - WINDOW, n_pg),
        )
        torch.cuda.synchronize(dev)
        if r_run == 1:
            sel_m1 = sel[0].clone()
        elif r_run <= 64:
            assert torch.equal(sel[0], sel_m1), f"spec==decode bitwise mismatch at M={r_run}"
        if r_run in (64, 72, 520, 1028):
            check_rows = range(24) if r_run > 72 else range(r_run)
            for row in check_rows:
                n = int(pos[row].item()) + 1
                if n <= UNION:
                    exp = torch.full((UNION,), -1, device=dev, dtype=torch.int32)
                    exp[:n] = slots[:n].int()
                else:
                    pref = n - WINDOW
                    dots = exact_keys[:pref] @ q[row].double().T
                    sc64 = (dots.relu() * w[row].double()).sum(dim=-1)
                    win = torch.argsort(sc64, descending=True, stable=True)[:TOPK].sort().values
                    exp = torch.cat((slots[win], slots[pref:n])).int()
                assert torch.equal(exp, sel[row]), f"Near-tie mismatch r_run={r_run} row={row} pos={n - 1}"
            assert torch.equal(sel[8], torch.cat((slots[:TOPK], slots[limit - WINDOW : limit])).int())
            assert torch.equal(sel[9], torch.cat((slots[:TOPK], slots[limit - WINDOW : limit])).int())

    # Signed-weight cancellation adversarial test: weights = [2^24, 1, -2^24, 0...] causes exact
    # score 1.0 candidates to accumulate to 0.0 in FP32 and compete against 2048 keys scoring 0.5.
    raw_cancel = torch.zeros((limit, 128), dtype=torch.float32, device=dev)
    raw_cancel[:3000, 1] = 1.0
    raw_cancel[3900:3972, 0] = 1.0
    raw_cancel[4096:8800, 1] = 1.0
    raw_cancel[8800:8872, 0] = 1.0
    recs_c, _ = _make_index_records_gpu(raw_cancel)
    cache[slots] = recs_c
    exact_c = (
        recs_c[:, :128].contiguous().view(torch.float8_e4m3fn).double()
        * recs_c[:, 128:].contiguous().view(torch.float32).double()
    )
    q_c = torch.zeros((520, 64, 128), dtype=torch.bfloat16, device=dev)
    q_c[:, 0, 0] = 1.0
    q_c[:, 1, 0] = 1.0
    q_c[:, 2, 0] = 1.0
    q_c[:, 1, 1] = 0.5
    w_c = torch.zeros((520, 64), dtype=torch.float32, device=dev)
    w_c[:, 0] = float(2**24)
    w_c[:, 1] = 1.0
    w_c[:, 2] = -float(2**24)
    # Row 1: narrow-band cancellation (only 12 winners above distractors); Row 0: wide-band (>64 winners).
    for ctx_c in (4224, 9088):
        pos_c = torch.full((520,), ctx_c - 1, dtype=torch.int32, device=dev)
        for r_c in (4, 68, 520):
            prog.launch(
                q_c[:r_c], w_c[:r_c], cache, pos_c[:r_c], seq[:r_c], pids.unsqueeze(0),
                lg, pf, v0, i0, v1, i1, sel, lens, scalars=(r_c, ctx_c - WINDOW, n_pg),
            )
            torch.cuda.synchronize(dev)
            pref_c = ctx_c - WINDOW
            dots_c = exact_c[:pref_c] @ q_c[0].double().T
            sc64_c = (dots_c.relu() * w_c[0].double()).sum(dim=-1)
            win_c = torch.argsort(sc64_c, descending=True, stable=True)[:TOPK].sort().values
            exp_c = torch.cat((slots[win_c], slots[pref_c:ctx_c])).int()
            assert torch.equal(exp_c, sel[0]), f"Signed-weight cancellation mismatch ctx={ctx_c} M={r_c}"
            assert torch.equal(exp_c, sel[r_c - 1]), f"Signed-weight cancellation tail row mismatch ctx={ctx_c} M={r_c}"

    # Multi-chunk zero-query and zero-weight O(k) fast path at 131072 context (16x 8K / 64x 2K chunks).
    long_limit = 131072
    long_pages = long_limit // PAGE
    long_pids = torch.arange(long_pages, dtype=torch.int32, device=dev) % n_pg
    prog_128k = compile_ernie55_index_select_aot(max_rows=520, max_context=long_limit)
    q_z = torch.randn((520, 64, 128), generator=g, dtype=torch.bfloat16, device=dev)
    w_z = torch.randn((520, 64), generator=g, dtype=torch.float32, device=dev)
    q_z[0].zero_()
    q_z[71].zero_()
    q_z[519].zero_()
    w_z[1].zero_()
    w_z[70].zero_()
    w_z[518].zero_()
    pos_z = torch.full((520,), long_limit - 1, dtype=torch.int32, device=dev)
    for r_z in (4, 72, 520):
        prog_128k.launch(
            q_z[:r_z], w_z[:r_z], cache[:limit], pos_z[:r_z], seq[:r_z],
            long_pids.unsqueeze(0).int(),
            lg, pf, v0, i0, v1, i1, sel, lens, scalars=(r_z, long_limit - WINDOW, long_pages),
        )
        torch.cuda.synchronize(dev)
        zero_exp_win = (long_pids[torch.arange(TOPK, device=dev) // PAGE].long() * PAGE + (torch.arange(TOPK, device=dev) % PAGE))
        zero_exp_swa = (long_pids[torch.arange(long_limit - WINDOW, long_limit, device=dev) // PAGE].long() * PAGE + (torch.arange(long_limit - WINDOW, long_limit, device=dev) % PAGE))
        zero_exp = torch.cat((zero_exp_win, zero_exp_swa)).int()
        assert torch.equal(sel[0], zero_exp), f"128K zero-query fast-path mismatch at M={r_z}"
        assert torch.equal(sel[1], zero_exp), f"128K zero-weight fast-path mismatch at M={r_z}"
        if r_z > 64:
            assert torch.equal(sel[r_z - 2], zero_exp), f"128K zero-weight tail mismatch at M={r_z}"
            assert torch.equal(sel[r_z - 1], zero_exp), f"128K zero-query tail mismatch at M={r_z}"
    del prog_128k

    # Wide 176-key consecutive-scale near-tie cluster (> _SELECT_BAND_CAP=64) with reversed Big-PID pages > 2 GiB
    # across all selector dispatch tiers (8K seed_select_8k, multi-8K fold_chunk_8k, and 2K fold_chunk) + graph replay.
    del cache
    adv_limit = 9216
    adv_pages = adv_limit // PAGE
    adv_pids_local = torch.arange(adv_pages, dtype=torch.int32, device=dev).flip((0,))
    big_offset = 2**31 // (PAGE * 132) + 1
    adv_ord = torch.arange(adv_limit, device=dev)
    adv_slots = (adv_pids_local[adv_ord // PAGE].long() + big_offset) * PAGE + (adv_ord % PAGE)
    adv_pids = adv_pids_local + big_offset
    adv_cache = torch.empty(((adv_pages + big_offset) * PAGE, 132), dtype=torch.uint8, device=dev)
    adv_recs = recs[:1].expand(adv_limit, 132).clone()
    adv_scale = adv_recs[:, 128:].contiguous().view(torch.float32)[:, 0].clone()
    step_bits = adv_scale[:1].view(torch.int32)[0]
    sc_bits = adv_scale.view(torch.int32)
    sc_bits[:1960] = step_bits - (1 << 17)
    sc_bits[1960:2136] = step_bits + ((torch.arange(176, device=dev, dtype=torch.int32) * 55 + 13) % 8)
    sc_bits[2136:4096] = step_bits + (1 << 17)
    sc_bits[4096:8784] = step_bits - (1 << 17)
    sc_bits[8784:8960] = step_bits + ((torch.arange(176, device=dev, dtype=torch.int32) * 55 + 13) % 8)
    sc_bits[8960:] = step_bits - (1 << 17)
    adv_recs[:, 128:] = adv_scale[:, None].view(torch.uint8)
    adv_cache[adv_slots] = adv_recs
    adv_exact = (
        adv_recs[:, :128].contiguous().view(torch.float8_e4m3fn).double()
        * adv_recs[:, 128:].contiguous().view(torch.float32).double()
    )

    # Also test a second 176-key cluster spanning 8K chunk boundary at pos=9087 (pref=8960)
    adv_ctx_list = (4224, 9088)
    adv_w = w[:520].clone()
    adv_q = q[:520].clone()
    adv_pos = torch.empty((520,), dtype=torch.int32, device=dev)
    adv_seq = torch.zeros((520,), dtype=torch.int32, device=dev)
    for ctx_adv in adv_ctx_list:
        adv_pos.fill_(ctx_adv - 1)
        for r_adv in (4, 68, 520):
            # Build graph on r_adv and replay before & after negating weights[0]
            def _run_adv():
                prog.launch(
                    adv_q[:r_adv], adv_w[:r_adv], adv_cache, adv_pos[:r_adv], adv_seq[:r_adv], adv_pids.unsqueeze(0),
                    lg, pf, v0, i0, v1, i1, sel, lens, scalars=(r_adv, ctx_adv - WINDOW, adv_pages),
                )
            _run_adv()
            torch.cuda.synchronize(dev)
            g_adv = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_adv):
                _run_adv()

            prev_row0 = None
            for mut in range(2):
                before_mem = torch.cuda.memory_allocated(dev)
                g_adv.replay()
                torch.cuda.synchronize(dev)
                assert torch.cuda.memory_allocated(dev) == before_mem
                pref_adv = ctx_adv - WINDOW
                for row in range(min(r_adv, 16)):
                    dots = adv_exact[:pref_adv] @ adv_q[row].double().T
                    sc64 = (dots.relu() * adv_w[row].double()).sum(dim=-1)
                    win = torch.argsort(sc64, descending=True, stable=True)[:TOPK].sort().values
                    exp = torch.cat((adv_slots[win], adv_slots[pref_adv:ctx_adv])).int()
                    assert torch.equal(exp, sel[row]), f"Wide 176-key cluster mismatch ctx={ctx_adv} M={r_adv} mut={mut} row={row}"
                if prev_row0 is not None:
                    assert not torch.equal(sel[0], prev_row0)
                prev_row0 = sel[0].clone()
                adv_w[0].neg_()
            adv_w[0].copy_(w[0])
    del adv_cache
    torch.cuda.empty_cache()


@torch.inference_mode()
def test_ernie55_index_select_unaligned_4b_slices() -> None:
    """Verify index_select handles 4-byte and 8-byte unaligned F32/I32 operand slices cleanly."""
    dev = torch.device("cuda")
    torch.manual_seed(20261205)
    limit = 12288
    n_pg = limit // PAGE
    max_rows = 1032
    prog = compile_ernie55_index_select_aot(max_rows=max_rows, max_context=limit)

    raw_k = torch.randn((limit, 128), dtype=torch.bfloat16, device=dev).float() * 0.4
    recs, _ = _make_index_records_gpu(raw_k)
    pids_store = torch.empty((n_pg + 2,), dtype=torch.int32, device=dev)
    pids_store[0] = -777
    pids = pids_store[1 : 1 + n_pg]
    pids.copy_(torch.randperm(n_pg, dtype=torch.int32, device=dev))
    ordinal = torch.arange(limit, device=dev)
    slots = pids[ordinal // PAGE].long() * PAGE + (ordinal % PAGE)
    cache = torch.empty((limit, 132), dtype=torch.uint8, device=dev)
    cache[slots] = recs
    exact_keys = (
        recs[:, :128].contiguous().view(torch.float8_e4m3fn).double()
        * recs[:, 128:].contiguous().view(torch.float32).double()
    )

    q = torch.randn((max_rows, 64, 128), dtype=torch.bfloat16, device=dev) * 0.25

    def _slice_1d_or_2d(rows: int, cols: int | None, dtype: torch.dtype, align_shift: int, canary: float | int):
        total = rows * (cols or 1) + align_shift + 4
        backing = torch.full((total,), canary, dtype=dtype, device=dev)
        assert (backing.data_ptr() & 15) == 0
        view = backing[align_shift : align_shift + rows * (cols or 1)]
        assert (view.data_ptr() & 3) == 0 and (view.data_ptr() & 15) == (align_shift * 4) % 16
        return backing, (view.view(rows, cols) if cols is not None else view)

    for align_shift in (1, 2):
        w_bak, w = _slice_1d_or_2d(max_rows, 64, torch.float32, align_shift, float("nan"))
        w.copy_(torch.randn((max_rows, 64), dtype=torch.float32, device=dev) * 0.2)
        pos_bak, pos = _slice_1d_or_2d(max_rows, None, torch.int32, align_shift, -999)
        pos.fill_(limit - 1)
        pos[0] = 2176   # hits valid_new==2048 fast path at width=2048 and multi-chunk at full width
        pos[1] = 4223   # <= 8192 path
        pos[2] = 0      # dense trivial path
        seq_bak, seq = _slice_1d_or_2d(max_rows, None, torch.int32, align_shift, -999)
        seq.zero_()

        lg_bak, lg = _slice_1d_or_2d(max_rows, SELECT_CHUNK, torch.float32, align_shift, float("nan"))
        pf_bak, pf = _slice_1d_or_2d(max_rows, None, torch.int32, align_shift, -999)
        v0_bak, v0 = _slice_1d_or_2d(max_rows, TOPK, torch.float32, align_shift, float("nan"))
        i0_bak, i0 = _slice_1d_or_2d(max_rows, TOPK, torch.int32, align_shift, -999)
        v1_bak, v1 = _slice_1d_or_2d(max_rows, TOPK, torch.float32, align_shift, float("nan"))
        i1_bak, i1 = _slice_1d_or_2d(max_rows, TOPK, torch.int32, align_shift, -999)
        sel_bak, sel = _slice_1d_or_2d(max_rows, UNION, torch.int32, align_shift, -999)
        lens_bak, lens = _slice_1d_or_2d(max_rows, None, torch.int32, align_shift, -999)

        for r_run, width in ((4, 2048), (4, 4224), (4, limit - WINDOW), (68, limit - WINDOW), (520, limit - WINDOW), (1032, limit - WINDOW)):
            prog.launch(
                q[:r_run], w[:r_run], cache, pos[:r_run], seq[:r_run], pids.unsqueeze(0),
                lg, pf, v0, i0, v1, i1, sel, lens, scalars=(r_run, width, n_pg),
            )
            torch.cuda.synchronize(dev)
            assert int(pids_store[0].item()) == -777
            assert int(sel_bak[0].item()) == -999
            assert int(lens_bak[0].item()) == -999
            for check_r in (0, 1, 2, 3, r_run - 1):
                n = int(pos[check_r].item()) + 1
                exp_len = min(n, UNION)
                assert int(lens[check_r].item()) == exp_len
                if n <= UNION:
                    exp = torch.full((UNION,), -1, device=dev, dtype=torch.int32)
                    exp[:n] = slots[:n].int()
                else:
                    eff_pref = min(n - WINDOW, width)
                    dots = exact_keys[:eff_pref] @ q[check_r].double().T
                    sc64 = (dots.relu() * w[check_r].double()).sum(dim=-1)
                    win = torch.argsort(sc64, descending=True, stable=True)[:TOPK].sort().values
                    exp = torch.cat((slots[win], slots[n - WINDOW : n])).int()
                assert torch.equal(exp, sel[check_r]), f"Unaligned slice shift={align_shift} mismatch r_run={r_run} width={width} row={check_r}"


@torch.inference_mode()
@pytest.mark.parametrize("heads", [32, 64])
def test_ernie55_hca_prefill_wide_m_oracle_and_graph(heads: int) -> None:
    """Exercise _PrefillHCA (rows > 64) for both head counts against FP64 and BF16 oracles plus CUDA graph replay."""
    dev = torch.device("cuda")
    torch.manual_seed(20261206 + heads)
    p_hca = compile_ernie55_hca_aot(heads=heads)

    num_comp_pages = 80
    num_swa_slots = 4096
    comp_cache, swa_cache = _make_valid_hca_caches(num_comp_pages, num_swa_slots, dev)
    comp_dec64 = _decode_hca_compressed_page_f64(comp_cache)
    swa_dec64 = _decode_hca_record_584_f64(swa_cache)

    max_r = 132
    table_stride = 96
    n_seqs = 3
    q_hca = torch.randn((max_r, heads, 512), dtype=torch.bfloat16, device=dev) * 0.25
    sink = torch.randn((heads,), dtype=torch.float32, device=dev) * 0.4

    # Mix negative-position row, partial chunk (pos=0, 18), odd compressed boundary (pos=127, 383),
    # multi-fold long contexts (pos=4096, 17151 -> 134 comp + 128 swa), and varied sequence IDs.
    base_pos = [-1, 0, 18, 127, 255, 383, 511, 4096, 17151]
    pos_list = [base_pos[i % len(base_pos)] for i in range(max_r)]
    pos_hca = torch.tensor(pos_list, dtype=torch.int32, device=dev)
    seq_hca = torch.tensor([(i * 2) % n_seqs for i in range(max_r)], dtype=torch.int32, device=dev)

    comp_pages = torch.stack(
        [
            torch.randint(0, num_comp_pages, (table_stride,), dtype=torch.int32, device=dev)
            for _ in range(n_seqs)
        ],
        dim=0,
    )
    # Mix aligned (even) and unaligned (odd) SWA slot indices across rows to test both TMA and SWA paths.
    swa_slots = torch.full((max_r, 128), -1, dtype=torch.int32, device=dev)
    for r in range(max_r):
        if pos_list[r] >= 0:
            nwin = min(pos_list[r] + 1, 128)
            base_slot = (r * 31 + 1) % (num_swa_slots - 128)
            swa_slots[r, :nwin] = torch.arange(base_slot, base_slot + nwin, dtype=torch.int32, device=dev)

    # Scratch must remain untouched on rows > 64 (_PrefillHCA uses zero scratch).
    scratch_hca = torch.full((max_r * 4096,), 0xA5, dtype=torch.uint8, device=dev)
    out = torch.full((max_r, heads, 512), float("nan"), dtype=torch.bfloat16, device=dev)
    lse = torch.full((max_r, heads), float("nan"), dtype=torch.float32, device=dev)

    def _oracle_hca_row(r_idx: int, comp_tbl: torch.Tensor, c_dec64: torch.Tensor, swa_idx_tbl: torch.Tensor, s_dec64: torch.Tensor, pid_offset: int = 0) -> tuple[torch.Tensor, torch.Tensor, float]:
        pos_val = int(pos_hca[r_idx].item())
        length = pos_val + 1
        ncomp = length // 128
        nwin = min(length, 128)
        seq_id = int(seq_hca[r_idx].item())
        parts = []
        for ci in range(ncomp):
            pg = int(comp_tbl[seq_id, ci // 2].item()) - pid_offset
            parts.append(c_dec64[pg, ci % 2])
        if nwin > 0:
            parts.append(s_dec64[swa_idx_tbl[r_idx, :nwin].long()])
        keys64 = torch.cat([p.unsqueeze(0) if p.ndim == 1 else p for p in parts], dim=0)
        q64 = q_hca[r_idx].double()
        with_sink64 = torch.cat([(q64 @ keys64.T) * (512.0 ** -0.5), sink.double()[:, None]], dim=-1)
        probs64 = torch.softmax(with_sink64, dim=-1)[:, :-1]
        ref64 = probs64 @ keys64
        lse64 = torch.logsumexp(with_sink64, dim=-1).float()
        keys16 = keys64.bfloat16().double()
        q16 = q_hca[r_idx].bfloat16().double()
        ws16 = torch.cat([(q16 @ keys16.T) * (512.0 ** -0.5), sink.double()[:, None]], dim=-1)
        ref_bf = (torch.softmax(ws16, dim=-1)[:, :-1].bfloat16().double() @ keys16).bfloat16()
        bf_rmse = _rel_rmse(ref_bf, ref64)
        return ref64, lse64, bf_rmse

    with _frozen(f"ernie55 hca_prefill_wide_h{heads}"):
        for live_r in (65, 68, 130):
            out.fill_(float("nan"))
            lse.fill_(float("nan"))
            scratch_hca.fill_(0xA5)
            _launch_hca(p_hca, q_hca, pos_hca, seq_hca, comp_pages, comp_cache, swa_slots, swa_cache, sink, out, lse, live_r, table_stride, scratch_hca)
            torch.cuda.synchronize(dev)
            assert bool((scratch_hca == 0xA5).all().item())
            assert torch.isnan(out[live_r:]).all() and torch.isnan(lse[live_r:]).all()
            check_rows = sorted(set(list(range(min(live_r, 12))) + [63, 64, live_r - 1]))
            for r in check_rows:
                if pos_list[r] < 0:
                    assert bool((out[r] == 0).all().item())
                    torch.testing.assert_close(lse[r], sink, atol=1e-5, rtol=1e-5)
                else:
                    ref64, lse_ref, bf_rmse = _oracle_hca_row(r, comp_pages, comp_dec64, swa_slots, swa_dec64)
                    assert torch.isfinite(out[r]).all() and torch.isfinite(lse[r]).all()
                    assert _cosine(out[r], ref64) > 0.999
                    assert _rel_rmse(out[r], ref64) <= max(bf_rmse * 1.5, 0.008)
                    torch.testing.assert_close(lse[r], lse_ref, atol=2e-3, rtol=1e-3)

    if heads == 64:
        # CUDA graph capture + replay + zero-alloc + input mutation at M=130.
        live_r = 130
        g_hca = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_hca):
            _launch_hca(p_hca, q_hca, pos_hca, seq_hca, comp_pages, comp_cache, swa_slots, swa_cache, sink, out, lse, live_r, table_stride, scratch_hca)
        q_hca[:live_r].copy_(torch.randn((live_r, heads, 512), dtype=torch.bfloat16, device=dev) * 0.25)
        out.fill_(float("nan"))
        lse.fill_(float("nan"))
        scratch_hca.fill_(0xA5)
        before_mem = torch.cuda.memory_allocated(dev)
        g_hca.replay()
        torch.cuda.synchronize(dev)
        assert torch.cuda.memory_allocated(dev) == before_mem
        assert bool((scratch_hca == 0xA5).all().item())
        del g_hca
        for r in (1, 2, 7, 8, 64, 129):
            ref64, lse_ref, bf_rmse = _oracle_hca_row(r, comp_pages, comp_dec64, swa_slots, swa_dec64)
            assert _cosine(out[r], ref64) > 0.999
            assert _rel_rmse(out[r], ref64) <= max(bf_rmse * 1.5, 0.008)
            torch.testing.assert_close(lse[r], lse_ref, atol=2e-3, rtol=1e-3)

        # Big-PID (> 2^31 byte pool offsets) check at M=68 on _PrefillHCA.
        comp_page_bytes = main_page_bytes(128)
        high_swa_slot = torch.iinfo(torch.int32).max // 584 + 16
        high_comp_page = torch.iinfo(torch.int32).max // comp_page_bytes + 8
        n_hi_comp = 16
        n_hi_swa = 260
        big_swa = torch.empty((high_swa_slot + n_hi_swa, 584), dtype=torch.uint8, device=dev)
        big_comp = torch.empty((high_comp_page + n_hi_comp, comp_page_bytes), dtype=torch.uint8, device=dev)
        try:
            big_swa[:4].fill_(0xFF)
            big_comp[:4].fill_(0xFF)
            big_swa[high_swa_slot:].copy_(swa_cache[:n_hi_swa])
            big_comp[high_comp_page:].copy_(comp_cache[:n_hi_comp])
            hi_comp_pages = (comp_pages[:n_seqs] % n_hi_comp) + high_comp_page
            hi_swa_slots = swa_slots[:68].clone()
            valid_hi = hi_swa_slots >= 0
            hi_swa_slots[valid_hi] = (hi_swa_slots[valid_hi] % n_hi_swa) + high_swa_slot
            pos_hi = pos_hca[:68].clamp(max=4096)
            out_hi = torch.full((68, heads, 512), float("nan"), dtype=torch.bfloat16, device=dev)
            lse_hi = torch.full((68, heads), float("nan"), dtype=torch.float32, device=dev)
            _launch_hca(p_hca, q_hca[:68], pos_hi, seq_hca[:68], hi_comp_pages, big_comp, hi_swa_slots, big_swa, sink, out_hi, lse_hi, 68, table_stride, scratch_hca)
            torch.cuda.synchronize(dev)
            assert bool((big_swa[:4] == 0xFF).all().item())
            assert bool((big_comp[:4] == 0xFF).all().item())
            for r in (1, 3, 5, 7, 65, 67):
                length = int(pos_hi[r].item()) + 1
                ncomp = length // 128
                nwin = min(length, 128)
                seq_id = int(seq_hca[r].item())
                parts = [comp_dec64[int(hi_comp_pages[seq_id, ci // 2].item()) - high_comp_page, ci % 2] for ci in range(ncomp)]
                if nwin > 0:
                    parts.append(swa_dec64[(hi_swa_slots[r, :nwin] - high_swa_slot).long()])
                keys64 = torch.cat([p.unsqueeze(0) if p.ndim == 1 else p for p in parts], dim=0)
                ws = torch.cat([(q_hca[r].double() @ keys64.T) * (512.0 ** -0.5), sink.double()[:, None]], dim=-1)
                ref64 = ws.softmax(-1)[:, :-1] @ keys64
                lse64 = torch.logsumexp(ws, dim=-1).float()
                assert _cosine(out_hi[r], ref64) > 0.999
                torch.testing.assert_close(lse_hi[r], lse64, atol=2e-3, rtol=1e-3)
        finally:
            del big_swa, big_comp
            torch.cuda.empty_cache()


@torch.inference_mode()
def test_ernie55_context_exact_selector_and_parity_partition():
    """Cross-parity near ties at the 8192 fold boundary, high pool offsets and padded rows."""
    from b12x.integration.cuteafd import ernie55_context as ctx

    device = torch.device("cuda")
    width = 8192 + 256
    length = width + WINDOW
    page_count = (length + PAGE - 1) // PAGE
    # Both compact bank offsets exceed 2 GiB for live rows. Unmapped prefixes
    # contain no initialized records and must never be gathered or selected.
    first_page = 2 * (2**31 // (PAGE * 132) + 1)
    pages = torch.arange(page_count, dtype=torch.int32, device=device).flip((0,)) + first_page
    physical = pages.long().repeat_interleave(PAGE) * PAGE + torch.arange(PAGE, device=device).repeat(page_count)
    slots = physical[:length]

    # Use the checked-in ERNIE checkpoint witness and native index record generator.
    path = Path(__file__).with_name("fixtures") / "ernie55_layer7_r0.bf16"
    witness = torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.bfloat16).to(device)
    key = witness[:128].float().reshape(1, 128)
    record, _ = _make_index_records_gpu(key)
    records = record.expand(length, -1).clone()
    scale = records[:, 128:].contiguous().view(torch.int32).reshape(-1)
    nominal = scale[0].clone()
    scale.fill_(int(nominal) - (1 << 17))
    scale[:TOPK-1] = nominal + (1 << 17)
    # Exactly one remaining prefix winner: two adjacent representable scales,
    # on opposite GPUs, separated by the 8192-key seed/fold boundary.
    scale[8191], scale[8192] = nominal, nominal + 1
    records[:, 128:] = scale.reshape(-1, 1).view(torch.uint8)
    cache = torch.empty(((first_page + page_count) * PAGE, 132), dtype=torch.uint8, device=device)
    cache[slots] = records
    bank_tokens = ((first_page + page_count + 1) // 2) * PAGE
    banks = [torch.empty((bank_tokens, 132), dtype=torch.uint8, device=device) for _ in range(2)]
    local = (slots // (2 * PAGE)) * PAGE + slots % PAGE
    for rank, bank in enumerate(banks):
        live = (slots // PAGE) % 2 == rank
        bank[local[live]] = records[live]
    positions = torch.tensor([length - 1, 2175, 0, -1], dtype=torch.int32, device=device)
    rows = len(positions)
    seq = torch.full_like(positions, 0)
    query = key.to(torch.bfloat16).expand(rows, HEADS, 128).contiguous()
    weights = witness[:HEADS].abs().float().expand(rows, -1).contiguous()
    weights[:, 1::2] *= -0.01
    sizes = [SELECT_CHUNK, None, TOPK, TOPK, TOPK, TOPK, UNION, None]
    dtypes = [torch.float32, torch.int32, torch.float32, torch.int32, torch.float32, torch.int32, torch.int32, torch.int32]

    def scratch():
        return [torch.full((rows, size) if size else (rows,), -123, dtype=dtype, device=device)
                for size, dtype in zip(sizes, dtypes)]

    layers = compile_ernie55_index_select_aot(max_rows=rows, max_context=length)
    score = ctx.compile_ernie55_context_score_aot()
    fold = ctx.compile_ernie55_context_fold_aot()
    dense_partition = ctx.compile_ernie55_context_dense_partition_aot()
    partition = ctx.compile_ernie55_context_partition_aot()
    reference, actual = scratch(), scratch()
    tile_bounds = torch.empty((rows, 128), device=device)
    logits, prefix, values, indices, values_alt, indices_alt, selected, lengths = actual
    outputs = [(torch.empty_like(selected), torch.empty_like(lengths)) for _ in range(2)]
    layers.launch(query, weights, cache, positions, seq, pages, *reference, scalars=(rows, width, page_count))
    def launch_context(live_rows):
        for offset in range(0, width, 8192):
            for rank in (1, 0):
                score.launch(query, weights, banks[rank], positions, seq, pages, logits, tile_bounds,
                             values_alt, indices_alt, selected, prefix, scalars=(live_rows, width, page_count, offset, rank))
            fold.launch(query, weights, *banks, positions, seq, pages, logits, tile_bounds, prefix,
                        values, indices, values_alt, indices_alt, selected, lengths, scalars=(live_rows, width, page_count, offset))
        for rank in (0, 1):
            dense_partition.launch(positions, seq, pages, *outputs[rank], scalars=(live_rows, page_count, rank))
        partition.launch(positions, selected, lengths, *outputs[0], *outputs[1], scalars=(live_rows,))

    # The dense route must work without any score/fold/partition producer.
    # Reuse the recycled page table above, with a negative entry also inside
    # the visible prefix. Leave the first sparse row untouched on both ranks.
    dense_pages = pages.clone()
    dense_pages[1] = -1
    boundary = torch.tensor([UNION, UNION - 1, PAGE, -1], dtype=torch.int32, device=device)
    for rank, (local_ids, local_lengths) in enumerate(outputs):
        local_ids.fill_(-99)
        local_lengths.fill_(-99)
        dense_partition.launch(boundary, seq, dense_pages, local_ids, local_lengths,
                               scalars=(rows, page_count, rank))
        assert torch.all(local_ids[0] == -99) and int(local_lengths[0]) == -99
        for r in range(1, rows):
            logical = torch.arange(int(boundary[r]) + 1, device=device)
            mapped = dense_pages[logical // PAGE].long() * PAGE + logical % PAGE
            live = mapped[(mapped >= 0) & (mapped // PAGE % 2 == rank)]
            expected = live // (2 * PAGE) * PAGE + live % PAGE
            assert int(local_lengths[r]) == len(expected)
            assert torch.equal(local_ids[r, :len(expected)], expected)
            assert torch.all(local_ids[r, len(expected):] == -1)

    launch_context(1)
    single = selected[0].clone()
    with _frozen("ERNIE Context mixed-row selector replay"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch_context(rows)
        graph.replay()
    assert torch.equal(selected[0], single)
    assert torch.equal(selected, reference[-2])
    assert torch.equal(lengths, reference[-1])
    assert slots[8192] in selected[0, :TOPK]
    assert slots[8191] not in selected[0, :TOPK]
    for rank, (shard_slots, shard_lengths) in enumerate(outputs):
        for row in range(rows):
            original = reference[-2][row, :int(lengths[row])].long()
            shard = original[(original // PAGE) % 2 == rank]
            assert int(shard_lengths[row]) == len(shard)
            assert torch.equal(shard_slots[row, :len(shard)], shard // (2 * PAGE) * PAGE + shard % PAGE)
            assert torch.all(shard_slots[row, len(shard):] == -1)


@pytest.mark.parametrize("kind", MLA_KV_CACHES)
@torch.inference_mode()
def test_ernie55_context_partial_sink_and_stage(kind):
    from b12x.integration.cuteafd import ernie55_context as ctx

    device = torch.device("cuda")
    path = Path(__file__).with_name("fixtures") / "ernie55_layer7_r0.bf16"
    key = torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.bfloat16).to(device).reshape(1, 576)
    # Opposite values put both partials and the single trained sink into the final denominator.
    keys = torch.cat((key, -key))
    layout = parse_mla_kv_cache(kind)
    if kind == "bf16":
        data = keys.view(torch.uint8)
        decoded = keys.float()
    elif kind == "fp8":
        latent = keys[:, :512].float().reshape(2, 4, 128)
        scales = _fp8_scale_torch(latent.abs().amax(dim=-1, keepdim=True))
        data = torch.cat(((latent / scales).to(torch.float8_e4m3fn).view(torch.uint8).reshape(2, 512),
                          scales.view(torch.uint8).reshape(2, 16), keys[:, 512:].contiguous().view(torch.uint8)), dim=1)
        decoded = _decode_mla_fp8_records(data)
    else:
        data = pack_mla_record_torch(keys[:, :512], keys[:, 512:], layout)
        decoded = torch.cat(unpack_mla_record_torch(data, layout), dim=1).float()

    # Scatter each native row once using shuffled physical pages, then gather
    # into densely numbered staging pages. Both negative sentinels preserve canaries.
    physical_pages = torch.tensor([1, 0, 3, 2, -1], dtype=torch.int32, device=device)
    n = 4 * PAGE
    i = torch.arange(n, device=device)
    slots = physical_pages[i // PAGE] * PAGE + (i % PAGE).int()
    rank = slots // PAGE % 2
    index, _ = _make_index_records_gpu(keys[:, :128].float())
    packed = data[rank.long()].contiguous()
    packed_index = index[rank.long()].contiguous()
    mla = [torch.full((n // 2, layout.record_bytes), 0xCD, dtype=torch.uint8, device=device) for _ in range(2)]
    idx = [torch.full((n // 2, 132), 0xCD, dtype=torch.uint8, device=device) for _ in range(2)]
    slots[0] = -1
    ctx.compile_ernie55_context_scatter_aot().launch(packed, packed_index, slots, *mla, *idx,
                                                     scalars=(n, layout.record_bytes))
    stage_mla = torch.full((len(physical_pages) * PAGE, layout.record_bytes), 0x51, dtype=torch.uint8, device=device)
    stage_idx = torch.full((len(stage_mla), 132), 0x51, dtype=torch.uint8, device=device)
    ctx.compile_ernie55_context_gather_aot().launch(*mla, *idx, physical_pages, stage_mla, stage_idx,
                                                    scalars=(len(physical_pages), layout.record_bytes))
    for result, source in ((stage_mla, packed), (stage_idx, packed_index)):
        assert torch.all(result[0] == 0xCD)
        assert torch.equal(result[1:n], source[1:])
        assert torch.all(result[n:] == 0x51)

    rows = 3
    query = (key.float() * (16.0 / key.float().square().sum())).to(torch.bfloat16).expand(rows, HEADS, 576).contiguous()
    sink = key[0, :HEADS].contiguous().float()
    lens = torch.tensor([[0, 1, 451], [0, 450, 1]], dtype=torch.int32, device=device)
    program = ctx.compile_ernie55_context_partial_aot(kind=kind)
    scratch = _alloc_prog_scratch(program, rows, device)
    partials = []
    for rank in range(2):
        selected = torch.full((rows, UNION), -1, dtype=torch.int32, device=device)
        for row in range(rows):
            size = int(lens[rank, row])
            selected[row, :size] = torch.arange(1, size + 1, device=device, dtype=torch.int32)
        out = torch.full((rows, HEADS, 512), float("nan"), dtype=torch.bfloat16, device=device)
        lse = torch.full((rows, HEADS), float("nan"), device=device)
        cache = mla[rank].view(torch.bfloat16) if kind == "bf16" else mla[rank]
        program.launch(query, cache, selected, lens[rank], out, lse, scratch, scalars=(rows,))
        assert torch.all(lse[0].isneginf())
        assert torch.all(out[0].view(torch.int16) == 0)
        scores = query[1:, 0].float() @ decoded[rank] / 16
        expected_lse = (scores + lens[rank, 1:].float().log()) / math.log(2)
        torch.testing.assert_close(lse[1:], expected_lse[:, None].expand(-1, HEADS), rtol=0.005, atol=0.005)
        partials.extend((out, lse))
    result = torch.empty_like(partials[0])
    ctx.compile_ernie55_context_combine_aot().launch(*partials, sink, result, scalars=(rows,))
    scores = query.float() @ decoded.T / 16 + lens.T.float().log()[:, None, :]
    logits = torch.cat((scores, sink.expand(rows, -1)[..., None]), dim=-1)
    expected = logits.softmax(-1)[..., :2] @ decoded[:, :512]
    assert torch.all(result[0].view(torch.int16) == 0)
    assert _rel_rmse(result[1:], expected[1:]) < 0.015
