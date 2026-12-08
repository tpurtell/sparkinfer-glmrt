"""Comprehensive CPU, offline SM120/SM121 AOT, and GPU verification for #420 Kimi K3 / K3.1 BMS.

Covers:
1. CPU contracts: geometry canonicalization, fail-closed checks (rotated ``i4mr*``,
   ``MlaDraftGeometry`` / ``CausalMlaDraftGeometry`` BMS refusal, ``g.is_bms`` +
   ``bms=False`` refusal), host ``validate_scalars`` positive/negative checks, opt-in
   inventory default-empty contract (``include_bms=False`` vs ``True``), and offline
   SM120 (``x86_64``) + SM121 (``aarch64``) AOT export with header validation, ELF/cubin
   checks, and ``cuobjdump -res-usage`` asserting ``STACK == 0, LOCAL == 0`` on 100% of
   exported BMS kernels.
2. GPU correctness (SM120 ``maxq``):
   - Torch oracles & G3 bitwise K1 parity for ``compile_kimi_mla_packed_rank_norm_aot``,
     ``compile_kimi_mla_rank_norm_aot`` (``kv_stride=576/640``), and
     ``compile_kimi_mla_producer_aot`` (``i4m:bf16`` & ``i4m:i8``, ``norm_eps=1e-6/1e-5``,
     ``live_rows=False/True``, ``staging=None``, ``launch_rows=None``, ``rows=0``).
   - I1 page-crossing staging overwrite negative proof vs split+seal positive proof.
   - I2 Option (a) mixed prefill + decode E2E (1 persistent staging slot + ``BmsLaunchRows``)
     into Kimi K3 dense MLA (``decode``/``verify``/``extend``, ``h48``/``h96``), Kimi K3
     dense ContextSplit partials (``h0``/``h48``, ``t8``/``t16``, ``device_splits``,
     ``live_rows``, ``lse_combine2``), Kimi K3.1 sparse MLA-DSA whole (``h48``/``h96``,
     ``row_chunk_size=None/64``, ``live_rows``, padded ``page_table_width=2052``,
     ``lse_base="e"``), and Kimi K3.1 sparse MLA-DSA ContextSplit partials (``h0``/``h48``,
     ``row_chunk_size=None/64``, ``live_rows``, empty shard ``length=0``, ``lse_base=2``,
     ``dsa_candidate_merge`` + ``lse_combine2``).
   - Full-page BMS staging gather & page commit roundtrip + OOB ``page_id >= num_pages``
     & ``count == 0`` safety.
   - Big-PID ``> 4 GiB`` ``Int64`` addressing across writers, sealers, dense & sparse
     readers/partials, gather, and commit.
   - Strict ``spec == decode`` bitwise invariance under ``kernel_resolution_guard`` and
     CUDA graph capture/replay with ``0`` replay allocations.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from b12x.attention._shared import kv_int_quant as k1
from b12x.attention._shared.mla.bms import MLA_BMS_HEADER_BYTES, mla_bms_page_stride

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Reference helpers (Torch FP32 / BF16 oracles matching Kimi K3 / K3.1 math)
# ---------------------------------------------------------------------------


def _rms_norm_bf16(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    # Match Kimi rank-norm rounding order: bf16(w * bf16(x * rsqrt(...)))
    scaled = (xf * inv).to(torch.bfloat16).float()
    return (weight.float() * scaled).to(torch.bfloat16)


def _dequant_bms_pool_all(
    pool: torch.Tensor,
    lay: k1.MlaRecordLayout,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize every page in ``pool`` [P, page_stride] -> (latent [P*64, 512], tail [P*64, 64]) fp32."""
    pages = pool.shape[0]
    lat_out = torch.empty((pages, 64, 512), dtype=torch.float32, device=pool.device)
    tail_out = torch.empty((pages, 64, 64), dtype=torch.float32, device=pool.device)
    for p in range(pages):
        lat_p, tail_p = k1.unpack_mla_bms_page_torch(pool[p], lay)
        lat_out[p] = lat_p.float()
        assert tail_p is not None
        tail_out[p] = tail_p.float()
    return lat_out.reshape(pages * 64, 512), tail_out.reshape(pages * 64, 64)


def _mla_attention_oracle(
    q: torch.Tensor,
    lat_pool: torch.Tensor,
    tail_pool: torch.Tensor,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    softmax_scale: float,
    *,
    lse_base: str = "e",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 reference MLA attention over dequantized BMS pool rows.

    q: [R, H, 576], lat_pool: [T, 512], tail_pool: [T, 64],
    indices: [R, K] int32 (-1 masked), lengths: [R] int32.
    """
    rows, heads, _ = q.shape
    out = torch.zeros((rows, heads, 512), dtype=torch.float32, device=q.device)
    lse = torch.full((rows, heads), float("-inf"), dtype=torch.float32, device=q.device)
    for r in range(rows):
        n = int(lengths[r].item())
        if n <= 0:
            continue
        idx = indices[r, :n]
        valid = idx >= 0
        if not valid.any():
            continue
        slots = idx[valid].long()
        k_lat = lat_pool[slots]
        k_tail = tail_pool[slots]
        k = torch.cat([k_lat, k_tail], dim=-1)  # [M, 576]
        logits = (q[r].float() @ k.T) * softmax_scale  # [H, M]
        probs = torch.softmax(logits, dim=-1)
        out[r] = probs @ k_lat
        lse_e = torch.logsumexp(logits, dim=-1)
        lse[r] = lse_e / math.log(2.0) if lse_base == "2" else lse_e
    return out, lse


def _rel_rmse(actual: torch.Tensor, ref: torch.Tensor) -> float:
    a = actual.float()
    r = ref.float()
    denom = r.pow(2).mean().sqrt().clamp_min(1e-8)
    return float((a - r).pow(2).mean().sqrt() / denom)


# ---------------------------------------------------------------------------
# 1. Pure CPU contracts & fail-closed validation
# ---------------------------------------------------------------------------


def test_kimi_bms_geometry_and_fail_closed():
    from b12x.integration.cuteafd.kimi_dsa import (
        compile_kimi_sparse_mla_aot,
        compile_kimi_sparse_mla_partial_aot,
    )
    from b12x.integration.cuteafd.kimi_mla import (
        CausalMlaDraftGeometry,
        KimiMlaGeometry,
        MlaDraftGeometry,
        compile_kimi_bms_page_commit_aot,
        compile_kimi_bms_page_gather_aot,
        compile_kimi_dense_mla_aot,
        compile_kimi_mla_partial_aot,
    )

    g_bf16 = KimiMlaGeometry(kv_cache="i4m")
    assert g_bf16 == KimiMlaGeometry(kv_cache="i4m:bf16")
    assert g_bf16.kv_cache == "i4m:bf16"
    assert g_bf16.is_bms is True
    assert g_bf16.record_bytes == 416
    assert g_bf16.page_stride_bytes == 27712

    g_i8 = KimiMlaGeometry(kv_cache="i4m:i8")
    assert g_i8.is_bms is True
    assert g_i8.record_bytes == 352
    assert g_i8.page_stride_bytes == 23616

    # Non-BMS geometries keep is_bms == False and exact K1 page_stride_bytes.
    for fmt, rec in (("bf16", 1152), ("fp8", 656), ("i8:bf16", 672), ("i8:i8", 608), ("i4:bf16", 416), ("i4:i8", 352)):
        g = KimiMlaGeometry(kv_cache=fmt)
        assert g.is_bms is False
        assert g.record_bytes == rec
        assert g.page_stride_bytes == 64 * rec

    # Rotated i4mr* refused everywhere.
    for bad in ("i4mr", "i4mr:bf16", "i4mr:i8"):
        with pytest.raises(ValueError, match="rotated BMS"):
            KimiMlaGeometry(kv_cache=bad)
        with pytest.raises(ValueError, match="rotated BMS"):
            MlaDraftGeometry(kv_cache=bad)
        with pytest.raises(ValueError, match="rotated BMS"):
            CausalMlaDraftGeometry(kv_cache=bad)
        with pytest.raises(ValueError, match="rotated BMS"):
            compile_kimi_bms_page_commit_aot(bad)
        with pytest.raises(ValueError, match="rotated BMS"):
            compile_kimi_bms_page_gather_aot(bad)

    # Windowed MLA block drafters refuse BMS formats and bms=True.
    for fmt in ("i4m", "i4m:bf16", "i4m:i8"):
        with pytest.raises(ValueError, match="does not support BMS"):
            MlaDraftGeometry(kv_cache=fmt)
        with pytest.raises(ValueError, match="does not support BMS"):
            CausalMlaDraftGeometry(kv_cache=fmt)
    for draft in (MlaDraftGeometry(kv_cache="i4:bf16"), CausalMlaDraftGeometry(kv_cache="i4:i8")):
        with pytest.raises(ValueError, match="BMS"):
            compile_kimi_dense_mla_aot(draft, max_rows=8, max_context=256, mode="verify", bms=True)
        with pytest.raises(ValueError, match="BMS|target geometry"):
            compile_kimi_mla_partial_aot(draft, max_rows=8, max_context=256, bms=True)
        with pytest.raises(ValueError, match="BMS"):
            compile_kimi_sparse_mla_aot(draft, max_rows=8, bms=True)
        with pytest.raises(ValueError, match="BMS|h96"):
            compile_kimi_sparse_mla_partial_aot(draft, max_rows=8, bms=True)

    # Contradictory g.is_bms + bms=False must fail closed on all readers.
    for g_bms in (g_bf16, g_i8):
        with pytest.raises(ValueError, match="cannot be compiled with bms=False"):
            compile_kimi_dense_mla_aot(g_bms, max_rows=8, max_context=256, mode="decode", bms=False)
        with pytest.raises(ValueError, match="cannot be compiled with bms=False"):
            compile_kimi_mla_partial_aot(g_bms, max_rows=8, max_context=256, bms=False)
        with pytest.raises(ValueError, match="cannot be compiled with bms=False"):
            compile_kimi_sparse_mla_aot(g_bms, max_rows=8, bms=False)
        with pytest.raises(ValueError, match="cannot be compiled with bms=False"):
            compile_kimi_sparse_mla_partial_aot(g_bms, max_rows=8, bms=False)

    # Non-i4 formats refuse bms=True.
    for non_i4 in ("bf16", "fp8", "i8:bf16", "i8:i8"):
        g = KimiMlaGeometry(kv_cache=non_i4)
        with pytest.raises(ValueError, match="BMS requires"):
            compile_kimi_dense_mla_aot(g, max_rows=8, max_context=256, mode="decode", bms=True)
        with pytest.raises(ValueError, match="BMS requires"):
            compile_kimi_mla_partial_aot(g, max_rows=8, max_context=256, bms=True)
        with pytest.raises(ValueError, match="BMS requires"):
            compile_kimi_sparse_mla_aot(g, max_rows=8, bms=True)
        with pytest.raises(ValueError, match="BMS requires"):
            compile_kimi_sparse_mla_partial_aot(g, max_rows=8, bms=True)
        with pytest.raises(ValueError, match="Kimi BMS page helper requires"):
            compile_kimi_bms_page_commit_aot(non_i4)
        with pytest.raises(ValueError, match="Kimi BMS page helper requires"):
            compile_kimi_bms_page_gather_aot(non_i4)


def test_kimi_bms_host_validate_scalars(monkeypatch):
    from b12x.integration.cuteafd import kimi_mla, kimi_split, mla_bms

    monkeypatch.setattr(kimi_mla, "compile_program", lambda launch, **kw: kw)
    monkeypatch.setattr(kimi_split, "compile_program", lambda launch, **kw: kw)
    monkeypatch.setattr(mla_bms, "compile_program", lambda launch, **kw: kw)

    for kv_cache in ("i4m:bf16", "i4m:i8"):
        g = kimi_mla.KimiMlaGeometry(kv_cache=kv_cache)
        writers = [
            kimi_mla.compile_kimi_mla_packed_rank_norm_aot(g, max_rows=64),
            kimi_mla.compile_kimi_mla_packed_rank_norm_aot(g, max_rows=64, live_rows=True),
            kimi_split.compile_kimi_mla_rank_norm_aot(g, max_rows=64, kv_stride=576),
            kimi_split.compile_kimi_mla_rank_norm_aot(g, max_rows=64, kv_stride=640, live_rows=True),
            kimi_mla.compile_kimi_mla_producer_aot(g, max_rows=64),
            kimi_mla.compile_kimi_mla_producer_aot(g, max_rows=64, live_rows=True),
        ]
        for w in writers:
            v = w["validate_scalars"]
            assert v is not None
            assert [s.name for s in w["scalars"]] == ["rows", "staging_slot_stride", "launch_rows_stride"]
            # Positive Option (a) scalar combinations:
            # staging_slot_stride == 0 explicitly disables staging (staging_slots < 0);
            # enabled strides must cover a full 64x512 = 32768-element slot and be 8-aligned.
            for ok in (
                (0, 0, 0),
                (8, 64 * 512, 0),
                (8, 64 * 512 + 8, 0),
                (8, 0, 512),
                (8, 64 * 512, 512),
            ):
                v(ok)
            # Negative staging_slot_stride (including positive overlapping strides < 64*512)
            for bad_ss in (-8, -1, 1, 7, 8, 9, 512, 513, 4096, 64 * 512 - 8, 64 * 512 + 1, True, False):
                with pytest.raises(ValueError):
                    v((8, bad_ss, 0))
            # Negative launch_rows_stride (must be exact 0 or 512)
            for bad_lr in (-1, 1, 8, 256, 504, 520, 1024, True, False):
                with pytest.raises(ValueError):
                    v((8, 64 * 512, bad_lr))

        # Page commit host validator
        c = kimi_mla.compile_kimi_bms_page_commit_aot(kv_cache)
        vc = c["validate_scalars"]
        assert vc is not None
        assert [s.name for s in c["scalars"]] == ["num_pages", "count"]
        vc((0, 0))
        vc((1024, 4))
        with pytest.raises(ValueError):
            vc((-1, 1))
        with pytest.raises(ValueError):
            vc((1024, -1))
        with pytest.raises(ValueError):
            vc((1024, True))

    # Shared open_write vs staging sealer host validators (Review #1207):
    # - open_write allows staging_slot_stride == 0 for nonzero rows (staging disabled via staging_slots < 0),
    #   while requiring full 64x512=32768-element 8-aligned stride whenever positive.
    # - staging sealer requires full 32768-element stride whenever count > 0 (0 allowed only for count == 0).
    for rope_fmt in ("bf16", "i8", None):
        ow = mla_bms.compile_mla_bms_open_write_aot(rope_fmt=rope_fmt)
        vow = ow["validate_scalars"]
        assert vow is not None
        for ok in ((0, 0, 0), (0, 16, 8), (64 * 512, 16, 8), (64 * 512 + 8, 16, 8)):
            vow(ok)
        for bad_ss in (-8, -1, 1, 8, 512, 4096, 64 * 512 - 8, 64 * 512 + 1, True, False):
            with pytest.raises(ValueError):
                vow((bad_ss, 16, 8))
        for bad_args in ((0, -1, 8), (0, 16, -1), (0, 16, True)):
            with pytest.raises(ValueError):
                vow(bad_args)

        seal = mla_bms.compile_mla_bms_seal_aot(rope_fmt=rope_fmt)
        vs = seal["validate_scalars"]
        assert vs is not None
        for ok in ((0, 0, 0), (0, 16, 0), (64 * 512, 16, 4), (64 * 512 + 8, 16, 4)):
            vs(ok)
        for bad_ss in (0, -8, -1, 1, 8, 512, 4096, 64 * 512 - 8, 64 * 512 + 1, True, False):
            with pytest.raises(ValueError):
                vs((bad_ss, 16, 4))
        for bad_args in ((64 * 512, -1, 4), (64 * 512, 16, -1), (64 * 512, 16, True)):
            with pytest.raises(ValueError):
                vs(bad_args)


def test_kimi_bms_inventory_opt_in_default_empty():
    from b12x.integration.cuteafd.kimi_dsa import kimi_k31_bms_program_inventory
    from b12x.integration.cuteafd.kimi_mla import kimi_bms_program_inventory

    assert kimi_bms_program_inventory() == {}
    assert kimi_bms_program_inventory(include_bms=False) == {}
    assert kimi_k31_bms_program_inventory() == {}
    assert kimi_k31_bms_program_inventory(include_bms=False) == {}

    k3 = kimi_bms_program_inventory(include_bms=True)
    k31 = kimi_k31_bms_program_inventory(include_bms=True)
    assert len(k3) > 0 and len(k31) > len(k3)

    # Required K3 entries
    for required in (
        "kimik3_mla_bms_open_write_kvi4m",
        "kimik3_mla_bms_seal_kvi4m",
        "kimik3_mla_bms_seal_from_kvi4m",
        "kimik3_mla_bms_open_write_kvi4m_i8",
        "kimik3_mla_bms_seal_kvi4m_i8",
        "kimik3_mla_bms_seal_from_kvi4m_i8",
        "kimik3_paged_staging_gather_i4m",
        "kimik3_paged_staging_gather_i4m_i8",
        "kimik3_bms_page_commit_i4m",
        "kimik3_bms_page_commit_i4m_i8",
        "kimik3_mla_packed_rank_norm_i4m_m4096",
        "kimik3_mla_packed_rank_norm_i4m_i8_m4096_live",
        "kimik3_mla_rank_norm_i4m_kv576_m4096",
        "kimik3_mla_rank_norm_i4m_i8_kv640_m4096_live",
        "kimik3_mla_producer_i4m_m64",
        "kimik3_mla_producer_h96_i4m_i8_m64_live",
        "kimik3_dense_mla_decode_i4m_m64",
        "kimik3_dense_mla_verify_h96_i4m_i8_m64_live",
        "kimik3_dense_mla_extend_h96_i4m_i8_m4096",
        "kimik3_mla_partial_i4m_h0_t8_m64",
        "kimik3_mla_partial_i4m_i8_h48_t16_m64_live",
    ):
        assert required in k3, f"missing K3 BMS entry: {required}"

    # Required K3.1 sparse entries
    for required in (
        "kimik31_mla_bms_seal_from_kvi4m_i8",
        "kimik31_sparse_mla_i4m_m64",
        "kimik31_sparse_mla_h96_i4m_i8_m64_live",
        "kimik31_sparse_mla_h96_i4m_m4096",
        "kimik31_sparse_mla_partial_i4m_h0_m64",
        "kimik31_sparse_mla_partial_i4m_i8_h48_m64_live",
        "kimik31_sparse_mla_partial_i4m_i8_h48_m4096",
    ):
        assert required in k31, f"missing K3.1 BMS entry: {required}"


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_kimi_bms_offline_export_and_cuobjdump_zero_spill(arch: str, tmp_path: Path):
    """Pure-CPU SM120/SM121 offline AOT export, header/ELF/arch validation, and STACK=0, LOCAL=0."""
    script = f"""
import os
from pathlib import Path
import torch

from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header
from b12x.integration.cuteafd import kimi_dsa, kimi_mla, kimi_split, mla_bms
from scripts.export_lfm3 import cuda_elf_flags, parse_resource_usage

arch = {arch!r}
arch_num = 120 if arch == "sm120" else 121
host = "x86_64" if arch == "sm120" else "aarch64"
e_machine = 62 if arch == "sm120" else 183
target = describe_target(arch)
assert not torch.cuda.is_initialized()

cases = [
    ("kimik3_mla_bms_open_write_kvi4m", lambda: mla_bms.compile_mla_bms_open_write_aot("bf16")),
    ("kimik3_mla_bms_open_write_kvi4m_i8", lambda: mla_bms.compile_mla_bms_open_write_aot("i8")),
    ("kimik3_mla_bms_seal_kvi4m", lambda: mla_bms.compile_mla_bms_seal_aot("bf16")),
    ("kimik3_mla_bms_seal_kvi4m_i8", lambda: mla_bms.compile_mla_bms_seal_aot("i8")),
    ("kimik3_mla_bms_seal_from_kvi4m", lambda: mla_bms.compile_mla_bms_seal_from_launch_rows_aot("bf16")),
    ("kimik3_mla_bms_seal_from_kvi4m_i8", lambda: mla_bms.compile_mla_bms_seal_from_launch_rows_aot("i8")),
]
for fmt, tag in (("i4m:bf16", "i4m"), ("i4m:i8", "i4m_i8")):
    g96 = kimi_mla.KimiMlaGeometry(name="kimi_k31_mla", heads=96, norm_eps=1e-5, kv_cache=fmt)
    g48 = kimi_mla.KimiMlaGeometry(name="kimi_k3_mla", heads=48, norm_eps=1e-6, kv_cache=fmt)
    cases.extend([
        (f"kimik3_packed_rn_{{tag}}", lambda g=g96: kimi_mla.compile_kimi_mla_packed_rank_norm_aot(g, max_rows=64)),
        (f"kimik3_packed_rn_{{tag}}_live", lambda g=g96: kimi_mla.compile_kimi_mla_packed_rank_norm_aot(g, max_rows=64, live_rows=True)),
        (f"kimik3_split_rn_{{tag}}_kv576", lambda g=g96: kimi_split.compile_kimi_mla_rank_norm_aot(g, max_rows=64, kv_stride=576)),
        (f"kimik3_split_rn_{{tag}}_kv640_live", lambda g=g96: kimi_split.compile_kimi_mla_rank_norm_aot(g, max_rows=64, kv_stride=640, live_rows=True)),
        (f"kimik3_producer_{{tag}}", lambda g=g48: kimi_mla.compile_kimi_mla_producer_aot(g, max_rows=64)),
        (f"kimik3_producer_{{tag}}_live", lambda g=g48: kimi_mla.compile_kimi_mla_producer_aot(g, max_rows=64, live_rows=True)),
        (f"kimik3_dense_decode_{{tag}}", lambda g=g48: kimi_mla.compile_kimi_dense_mla_aot(g, max_rows=64, mode="decode")),
        (f"kimik3_dense_verify_{{tag}}_live", lambda g=g96: kimi_mla.compile_kimi_dense_mla_aot(g, max_rows=64, mode="verify", live_rows=True)),
        (f"kimik3_dense_extend_{{tag}}", lambda g=g48: kimi_mla.compile_kimi_dense_mla_aot(g, max_rows=4096, mode="extend")),
        (f"kimik3_dense_partial_{{tag}}_h0_t8", lambda g=g96: kimi_mla.compile_kimi_mla_partial_aot(g, max_rows=64, head_begin=0, heads_per_tile=8)),
        (f"kimik3_dense_partial_{{tag}}_h48_t16_live", lambda g=g96: kimi_mla.compile_kimi_mla_partial_aot(g, max_rows=64, head_begin=48, heads_per_tile=16, live_rows=True)),
        (f"kimik3_dense_partial_{{tag}}_devsplits_live", lambda g=g96: kimi_mla.compile_kimi_mla_partial_aot(g, max_rows=64, head_begin=0, heads_per_tile=16, device_splits=True, live_rows=True)),
        (f"kimik31_sparse_whole_{{tag}}_h48", lambda g=g48: kimi_dsa.compile_kimi_sparse_mla_aot(g, max_rows=64)),
        (f"kimik31_sparse_whole_{{tag}}_h96_c64_live", lambda g=g96: kimi_dsa.compile_kimi_sparse_mla_aot(g, max_rows=128, row_chunk_size=64, live_rows=True)),
        (f"kimik31_sparse_partial_{{tag}}_h0", lambda g=g96: kimi_dsa.compile_kimi_sparse_mla_partial_aot(g, max_rows=64, head_begin=0)),
        (f"kimik31_sparse_partial_{{tag}}_h48_c64_live", lambda g=g96: kimi_dsa.compile_kimi_sparse_mla_partial_aot(g, max_rows=128, head_begin=48, row_chunk_size=64, live_rows=True)),
        (f"kimik3_gather_{{tag}}", lambda f=fmt: kimi_mla.compile_kimi_bms_page_gather_aot(f)),
        (f"kimik3_commit_{{tag}}", lambda f=fmt: kimi_mla.compile_kimi_bms_page_commit_aot(f)),
    ])

out_dir = Path({str(tmp_path)!r}) / arch
out_dir.mkdir(parents=True, exist_ok=True)
kernel_count = 0

for stem, build in cases:
    with exportable_compilation():
        prog = build()
        prog.export_to_c(str(out_dir), stem, stem, host_machine=host)
    h = out_dir / f"{{stem}}.h"
    o_path = out_dir / f"{{stem}}.o"
    meta = validate_exported_header(prog, h, stem)
    assert meta["argument_count"] == len(prog.operands) + len(prog.scalars) + 1, stem

    geom = prog.geometry
    if "gather" in stem:
        assert geom["page_rows"] == 64 and geom["page_bytes"] in (27712, 23616), (stem, geom)
    else:
        assert geom["page_stride_bytes"] in (27712, 23616), (stem, geom)
        assert geom["header_bytes"] == 272 and geom["kv_bms_page_version"] == 1 and geom["bms_version"] == 1, (stem, geom)
        assert geom["kv_cache"] in ("i4m:bf16", "i4m:i8"), (stem, geom)

    blob = o_path.read_bytes()
    assert int.from_bytes(blob[18:20], "little") == e_machine, f"{{stem}}: bad host ELF"
    flags_list = cuda_elf_flags(blob)
    assert flags_list and all(((fl >> 8) & 255) == arch_num for fl in flags_list), f"{{stem}}: wrong SM arch"
    records = parse_resource_usage(o_path)
    assert records, f"{{stem}}: cuobjdump found no kernels"
    for rec in records:
        assert int(rec.get("local", 0)) == 0, f"{{stem}} ({{arch}}): LOCAL spill {{rec}}"
        assert int(rec.get("stack", 0)) == 0, f"{{stem}} ({{arch}}): STACK spill {{rec}}"
    kernel_count += len(records)

# Non-BMS non-regression: K1 writers/readers retain original operands & geometry.
with exportable_compilation():
    g_k1 = kimi_mla.KimiMlaGeometry(heads=96, kv_cache="i4:i8")
    p_prn = kimi_mla.compile_kimi_mla_packed_rank_norm_aot(g_k1, max_rows=64)
    p_srn = kimi_split.compile_kimi_mla_rank_norm_aot(g_k1, max_rows=64, kv_stride=576)
    p_dp = kimi_mla.compile_kimi_mla_partial_aot(g_k1, max_rows=64, head_begin=0, heads_per_tile=16)
    p_sw = kimi_dsa.compile_kimi_sparse_mla_aot(g_k1, max_rows=64)
    p_sp = kimi_dsa.compile_kimi_sparse_mla_partial_aot(g_k1, max_rows=64, head_begin=0)
for p in (p_prn, p_srn, p_dp, p_sw, p_sp):
    names = [o.name for o in p.operands]
    assert "staging" not in names and "staging_slots" not in names and "launch_rows" not in names, (p.name, names)
    assert "bms_version" not in p.geometry and "page_stride_bytes" not in p.geometry, (p.name, p.geometry)
print(f"OK {{arch}}: {{len(cases)}} programs, {{kernel_count}} kernels, STACK=0 LOCAL=0")
"""
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "NVIDIA_VISIBLE_DEVICES": "void",
        "B12X_AOT_TARGET": arch,
        "PYTHONPATH": str(REPO_ROOT),
    }
    res = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Offline export failed for {arch}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert f"OK {arch}:" in res.stdout


# ---------------------------------------------------------------------------
# 2. GPU Verification (SM120 maxq)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("kv_cache", ["i4m:bf16", "i4m:i8"])
@pytest.mark.parametrize("norm_eps", [1e-6, 1e-5])
def test_kimi_bms_writers_oracle_and_g3_k1_parity(kv_cache: str, norm_eps: float):
    """Verify packed_rank_norm, split rank_norm (576/640), and producer BMS writers.

    Checks:
    - G3 bitwise K1 open-page parity vs non-BMS i4:* writers and Torch pack_mla_record_torch.
    - Row-0 zeroes all 1088 BMS header bytes; non-zero in-page row preserves existing headers.
    - Option (a) persistent staging (staging_slots < 0 / staging=None skips) and launch_rows
      (launch_rows_stride == 0 / launch_rows=None skips).
    - Negative kv_slots skips cache, staging, launch_rows, and headers.
    - live_rows=True bitwise equality and sentinel-protected padded tail.
    - rows == 0 safe no-op.
    """
    from b12x.integration.cuteafd.kimi_mla import (
        KimiMlaGeometry,
        compile_kimi_mla_packed_rank_norm_aot,
        compile_kimi_mla_producer_aot,
    )
    from b12x.integration.cuteafd.kimi_split import compile_kimi_mla_rank_norm_aot

    device = torch.device("cuda")
    lay = k1.parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    k1_fmt = f"i4:{lay.rope_fmt}"
    stride = mla_bms_page_stride(64, lay.record_bytes)
    token_bytes = 64 * lay.record_bytes

    g_bms = KimiMlaGeometry(heads=48, norm_eps=norm_eps, kv_cache=kv_cache)
    g_k1 = KimiMlaGeometry(heads=48, norm_eps=norm_eps, kv_cache=k1_fmt)

    p_prn_bms = compile_kimi_mla_packed_rank_norm_aot(g_bms, max_rows=64)
    p_prn_live = compile_kimi_mla_packed_rank_norm_aot(g_bms, max_rows=64, live_rows=True)
    p_prn_k1 = compile_kimi_mla_packed_rank_norm_aot(g_k1, max_rows=64)
    p_srn_576 = compile_kimi_mla_rank_norm_aot(g_bms, max_rows=64, kv_stride=576)
    p_srn_640 = compile_kimi_mla_rank_norm_aot(g_bms, max_rows=64, kv_stride=640)
    p_srn_640_live = compile_kimi_mla_rank_norm_aot(g_bms, max_rows=64, kv_stride=640, live_rows=True)
    p_prod_bms = compile_kimi_mla_producer_aot(g_bms, max_rows=64)
    p_prod_live = compile_kimi_mla_producer_aot(g_bms, max_rows=64, live_rows=True)
    p_prod_k1 = compile_kimi_mla_producer_aot(g_k1, max_rows=64)

    gen = torch.Generator(device=device).manual_seed(4201 + int(norm_eps * 1e6))
    rows = 12
    num_pages = 4
    qkv = (torch.randn((rows, 2112), generator=gen, device=device) * 0.4).bfloat16()
    q_norm = (torch.randn((1536,), generator=gen, device=device) * 0.5 + 1.0).bfloat16()
    kv_norm = (torch.randn((512,), generator=gen, device=device) * 0.5 + 1.0).bfloat16()

    # Mix page-0 row-0 (zeros headers), non-zero in-page on page 2 (preserves headers),
    # masked slot -1, and multiple rows on page 1.
    slots_list = [0, 1, 64, 65, 131, -1, 135, 192, 193, 66, 2, -1]
    slots = torch.tensor(slots_list, dtype=torch.int64, device=device)
    # Only page-0 rows use staging_slot 0; page-1 uses staging_slot 1; others skip staging (-1).
    stage_slots_list = [0, 0, 1, 1, -1, 0, -1, -1, -1, 1, 0, 1]
    stage_slots = torch.tensor(stage_slots_list, dtype=torch.int32, device=device)
    stage_stride = 64 * 512

    # Reference K1 run
    k1_pool = torch.full((num_pages, 64, lay.record_bytes), 0xA5, dtype=torch.uint8, device=device)
    q_resid_k1 = torch.empty((rows, 1536), dtype=torch.bfloat16, device=device)
    p_prn_k1.launch(qkv, q_norm, kv_norm, slots, q_resid_k1, k1_pool, scalars=(rows,))

    # 1) Packed rank-norm BMS (both staging & launch_rows enabled)
    bms_pool = torch.full((num_pages, stride), 0xA5, dtype=torch.uint8, device=device)
    bms_pool[:, token_bytes:].fill_(0xFF)
    staging = torch.full((2, 64, 512), -7.0, dtype=torch.bfloat16, device=device)
    launch_rows = torch.full((rows, 512), -9.0, dtype=torch.bfloat16, device=device)
    q_resid_bms = torch.empty_like(q_resid_k1)
    p_prn_bms.launch(
        qkv, q_norm, kv_norm, slots, q_resid_bms, bms_pool, staging, stage_slots, launch_rows,
        scalars=(rows, stage_stride, 512),
    )
    torch.cuda.synchronize()

    # G3 bitwise K1 parity on q_resid and record payload
    assert torch.equal(q_resid_bms.view(torch.uint8), q_resid_k1.view(torch.uint8))
    assert torch.equal(bms_pool[:, :token_bytes], k1_pool.reshape(num_pages, token_bytes))
    # Header zeroing: pages 0, 1, 3 received in_page==0 -> zeroed; page 2 did not -> 0xFF preserved!
    for p in (0, 1, 3):
        assert torch.count_nonzero(bms_pool[p, token_bytes:]) == 0, f"page {p} header not zeroed"
    assert torch.all(bms_pool[2, token_bytes:] == 0xFF), "page 2 header should be untouched"

    # Torch oracle check for staging & launch_rows & open K1 records
    ref_lat = _rms_norm_bf16(qkv[:, 1536:2048], kv_norm, norm_eps)
    for r, (s, ss) in enumerate(zip(slots_list, stage_slots_list)):
        if s < 0:
            assert torch.all(launch_rows[r] == -9.0)
            continue
        p, ip = divmod(s, 64)
        # Allow 1-ULP or exact BF16 match against PyTorch rsqrt (exact against BF16 pack)
        torch.testing.assert_close(launch_rows[r].float(), ref_lat[r].float(), rtol=1e-2, atol=1e-2)
        if ss >= 0:
            assert torch.equal(staging[ss, ip].view(torch.uint8), launch_rows[r].view(torch.uint8))
        # Exact match against Torch K1 packer using kernel's own post-norm BF16 latent!
        rec_ref = k1.pack_mla_record_torch(launch_rows[r : r + 1], qkv[r : r + 1, 2048:], lay)
        rec_got = bms_pool[p, ip * lay.record_bytes : (ip + 1) * lay.record_bytes]
        assert torch.equal(rec_got, rec_ref[0])

    # 2) Split rank-norm (kv_stride=576 and 640) must be bit-for-bit identical to packed_rank_norm!
    qa = qkv[:, :1536].contiguous()
    kva576 = qkv[:, 1536:].contiguous()
    kva640 = torch.full((rows, 640), -33.0, dtype=torch.bfloat16, device=device)
    kva640[:, :576] = kva576
    scr_split = torch.empty(p_srn_640.scratch_bytes(rows)["scratch"], dtype=torch.uint8, device=device)
    for prog, kva in ((p_srn_576, kva576), (p_srn_640, kva640)):
        pool_s = torch.full((num_pages, stride), 0xA5, dtype=torch.uint8, device=device)
        pool_s[:, token_bytes:].fill_(0xFF)
        stg_s = torch.full((2, 64, 512), -7.0, dtype=torch.bfloat16, device=device)
        lr_s = torch.full((rows, 512), -9.0, dtype=torch.bfloat16, device=device)
        qr_s = torch.empty_like(q_resid_k1)
        prog.launch(
            qa, kva, q_norm, kv_norm, slots, qr_s, pool_s, scr_split, stg_s, stage_slots, lr_s,
            scalars=(rows, stage_stride, 512),
        )
        torch.cuda.synchronize()
        assert torch.equal(qr_s.view(torch.uint8), q_resid_bms.view(torch.uint8))
        assert torch.equal(pool_s, bms_pool)
        assert torch.equal(stg_s.view(torch.uint8), staging.view(torch.uint8))
        assert torch.equal(lr_s.view(torch.uint8), launch_rows.view(torch.uint8))

    # 3) Option (a) NULL pointer safety: staging=None (staging_slots=-1) & launch_rows=None (stride=0) & rows=0
    pool_null = torch.full((num_pages, stride), 0xA5, dtype=torch.uint8, device=device)
    pool_null[:, token_bytes:].fill_(0xFF)
    qr_null = torch.empty_like(q_resid_k1)
    all_neg = torch.full((rows,), -1, dtype=torch.int32, device=device)
    p_prn_bms.launch(
        qkv, q_norm, kv_norm, slots, qr_null, pool_null, None, all_neg, None,
        scalars=(rows, 0, 0),
    )
    torch.cuda.synchronize()
    assert torch.equal(pool_null, bms_pool)
    assert torch.equal(qr_null.view(torch.uint8), q_resid_bms.view(torch.uint8))

    # rows == 0 safe no-op across all three writers
    pool_zero = pool_null.clone()
    p_prn_bms.launch(qkv, q_norm, kv_norm, slots, qr_null, pool_zero, None, all_neg, None, scalars=(0, 0, 0))
    p_srn_640.launch(qa, kva640, q_norm, kv_norm, slots, qr_null, pool_zero, scr_split, None, all_neg, None, scalars=(0, 0, 0))
    torch.cuda.synchronize()
    assert torch.equal(pool_zero, pool_null)

    # 4) live_rows=True bitwise equality + padded tail sentinel preservation
    live_n = 5
    live_ptr = torch.tensor([live_n], dtype=torch.int32, device=device)
    pool_ref_l = torch.full((num_pages, stride), 0x5A, dtype=torch.uint8, device=device)
    pool_ref_l[:, token_bytes:].fill_(0xFF)
    qr_ref_l = torch.full((rows, 1536), -11.0, dtype=torch.bfloat16, device=device)
    lr_ref_l = torch.full((rows, 512), -13.0, dtype=torch.bfloat16, device=device)
    stg_ref_l = torch.full((2, 64, 512), -15.0, dtype=torch.bfloat16, device=device)
    p_prn_bms.launch(
        qkv[:live_n], q_norm, kv_norm, slots[:live_n], qr_ref_l[:live_n], pool_ref_l,
        stg_ref_l, stage_slots[:live_n], lr_ref_l[:live_n], scalars=(live_n, stage_stride, 512),
    )

    for is_split in (False, True):
        pool_l = torch.full((num_pages, stride), 0x5A, dtype=torch.uint8, device=device)
        pool_l[:, token_bytes:].fill_(0xFF)
        qr_l = torch.full((rows, 1536), -11.0, dtype=torch.bfloat16, device=device)
        lr_l = torch.full((rows, 512), -13.0, dtype=torch.bfloat16, device=device)
        stg_l = torch.full((2, 64, 512), -15.0, dtype=torch.bfloat16, device=device)
        if not is_split:
            p_prn_live.launch(
                qkv, q_norm, kv_norm, slots, qr_l, pool_l, stg_l, stage_slots, lr_l, live_ptr,
                scalars=(rows, stage_stride, 512),
            )
        else:
            p_srn_640_live.launch(
                qa, kva640, q_norm, kv_norm, slots, qr_l, pool_l, scr_split, stg_l, stage_slots, lr_l, live_ptr,
                scalars=(rows, stage_stride, 512),
            )
        torch.cuda.synchronize()
        assert torch.equal(pool_l, pool_ref_l)
        assert torch.equal(qr_l.view(torch.uint8), qr_ref_l.view(torch.uint8))
        assert torch.equal(lr_l.view(torch.uint8), lr_ref_l.view(torch.uint8))
        assert torch.equal(stg_l.view(torch.uint8), stg_ref_l.view(torch.uint8))

    # 5) Fused producer BMS vs K1 producer + live_rows + rows=0
    x = (torch.randn((rows, 7168), generator=gen, device=device) * 0.1).bfloat16()
    w_qkv_a = (torch.randn((2112, 7168), generator=gen, device=device) * 0.02).bfloat16()
    w_q_b = (torch.randn((48 * 192, 1536), generator=gen, device=device) * 0.02).bfloat16()
    w_uk = (torch.randn((48, 512, 128), generator=gen, device=device) * 0.05).bfloat16()
    scr_p = torch.empty(p_prod_bms.scratch_bytes(rows)["scratch"], dtype=torch.uint8, device=device)
    q_k1 = torch.empty((rows, 48, 576), dtype=torch.bfloat16, device=device)
    qr_pk1 = torch.empty((rows, 1536), dtype=torch.bfloat16, device=device)
    k1_pool_p = torch.full((num_pages, 64, lay.record_bytes), 0x33, dtype=torch.uint8, device=device)
    p_prod_k1.launch(x, slots, w_qkv_a, q_norm, kv_norm, w_q_b, w_uk, k1_pool_p, q_k1, qr_pk1, scr_p, scalars=(rows,))

    q_bms = torch.empty_like(q_k1)
    qr_pbms = torch.empty_like(qr_pk1)
    bms_pool_p = torch.full((num_pages, stride), 0x33, dtype=torch.uint8, device=device)
    bms_pool_p[:, token_bytes:].fill_(0xFF)
    stg_p = torch.full((2, 64, 512), -7.0, dtype=torch.bfloat16, device=device)
    lr_p = torch.full((rows, 512), -9.0, dtype=torch.bfloat16, device=device)
    p_prod_bms.launch(
        x, slots, w_qkv_a, q_norm, kv_norm, w_q_b, w_uk, bms_pool_p, q_bms, qr_pbms, scr_p,
        stg_p, stage_slots, lr_p, scalars=(rows, stage_stride, 512),
    )
    # Also test rows=0 no-op on fused producer
    p_prod_bms.launch(
        x, slots, w_qkv_a, q_norm, kv_norm, w_q_b, w_uk, bms_pool_p, q_bms, qr_pbms, scr_p,
        None, all_neg, None, scalars=(0, 0, 0),
    )
    torch.cuda.synchronize()
    assert torch.equal(q_bms.view(torch.uint8), q_k1.view(torch.uint8))
    assert torch.equal(qr_pbms.view(torch.uint8), qr_pk1.view(torch.uint8))
    assert torch.equal(bms_pool_p[:, :token_bytes], k1_pool_p.reshape(num_pages, token_bytes))
    assert torch.count_nonzero(bms_pool_p[0, token_bytes:]) == 0
    assert torch.all(bms_pool_p[2, token_bytes:] == 0xFF)

    # Producer live_rows=True check
    q_pl = torch.full_like(q_k1, -5.0)
    qr_pl = torch.full_like(qr_pk1, -5.0)
    pool_pl = torch.full((num_pages, stride), 0x33, dtype=torch.uint8, device=device)
    pool_pl[:, token_bytes:].fill_(0xFF)
    lr_pl = torch.full((rows, 512), -9.0, dtype=torch.bfloat16, device=device)
    p_prod_live.launch(
        x, slots, w_qkv_a, q_norm, kv_norm, w_q_b, w_uk, pool_pl, q_pl, qr_pl, scr_p,
        None, all_neg, lr_pl, live_ptr, scalars=(rows, 0, 512),
    )
    torch.cuda.synchronize()
    assert torch.equal(q_pl[:live_n].view(torch.uint8), q_bms[:live_n].view(torch.uint8))
    assert torch.all(q_pl[live_n:] == -5.0)
    assert torch.all(lr_pl[live_n:] == -9.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_kimi_bms_i1_page_crossing_staging_vs_split_seal():
    """Review #1152 I1: prove page-crossing reuse of 1 staging slot overwrites vs split+seal exact."""
    from b12x.integration.cuteafd.kimi_mla import KimiMlaGeometry, compile_kimi_mla_packed_rank_norm_aot
    from b12x.integration.cuteafd.mla_bms import compile_mla_bms_seal_aot

    device = torch.device("cuda")
    lay = k1.parse_mla_kv_cache("i4m:i8", latent_dim=512, rope_dim=64)
    stride = mla_bms_page_stride(64, lay.record_bytes)
    writer = compile_kimi_mla_packed_rank_norm_aot(KimiMlaGeometry(kv_cache="i4m:i8"), max_rows=128)
    sealer = compile_mla_bms_seal_aot("i8")

    gen = torch.Generator(device=device).manual_seed(4202)
    qkv = (torch.randn((70, 2112), generator=gen, device=device) * 0.4).bfloat16()
    q_norm = torch.ones((1536,), dtype=torch.bfloat16, device=device)
    kv_norm = torch.ones((512,), dtype=torch.bfloat16, device=device)
    qr = torch.empty((70, 1536), dtype=torch.bfloat16, device=device)

    # Negative I1 proof: single launch crossing 63 -> 64 into same staging slot 0 clobbers rows 0..5.
    pool_bad = torch.zeros((2, stride), dtype=torch.uint8, device=device)
    stg_bad = torch.zeros((1, 64, 512), dtype=torch.bfloat16, device=device)
    slots_all = torch.arange(70, dtype=torch.int64, device=device)
    ss_all = torch.zeros((70,), dtype=torch.int32, device=device)
    writer.launch(qkv, q_norm, kv_norm, slots_all, qr, pool_bad, stg_bad, ss_all, None, scalars=(70, 64 * 512, 0))
    sealer.launch(stg_bad, pool_bad, torch.tensor([0], dtype=torch.int32, device=device),
                  torch.tensor([0], dtype=torch.int32, device=device), scalars=(64 * 512, 2, 1))

    # Positive I1 proof: split at boundary 64, seal page 0, then write page 1 rows 64..69.
    pool_ok = torch.zeros((2, stride), dtype=torch.uint8, device=device)
    stg_ok = torch.zeros((1, 64, 512), dtype=torch.bfloat16, device=device)
    lr_p0 = torch.empty((64, 512), dtype=torch.bfloat16, device=device)
    writer.launch(qkv[:64], q_norm, kv_norm, slots_all[:64], qr[:64], pool_ok, stg_ok, ss_all[:64], lr_p0,
                  scalars=(64, 64 * 512, 512))
    sealer.launch(stg_ok, pool_ok, torch.tensor([0], dtype=torch.int32, device=device),
                  torch.tensor([0], dtype=torch.int32, device=device), scalars=(64 * 512, 2, 1))
    writer.launch(qkv[64:], q_norm, kv_norm, slots_all[64:], qr[64:], pool_ok, stg_ok, ss_all[64:], None,
                  scalars=(6, 64 * 512, 0))
    torch.cuda.synchronize()

    expected_p0 = k1.seal_mla_bms_page_torch(lr_p0, qkv[:64, 2048:], lay)
    assert torch.equal(pool_ok[0], expected_p0)
    assert not torch.equal(pool_bad[0], expected_p0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("kv_cache", ["i4m:bf16", "i4m:i8"])
def test_kimi_bms_i2_option_a_e2e_dense_and_partial(kv_cache: str):
    """I2 Option (a) mixed prefill + decode -> Kimi K3 dense MLA & dense ContextSplit partials."""
    from b12x.integration.cuteafd.context_split import compile_lse_combine2_aot
    from b12x.integration.cuteafd.kimi_mla import (
        KimiMlaGeometry,
        compile_kimi_dense_mla_aot,
        compile_kimi_mla_packed_rank_norm_aot,
        compile_kimi_mla_partial_aot,
    )
    from b12x.integration.cuteafd.mla_bms import (
        compile_mla_bms_seal_aot,
        compile_mla_bms_seal_from_launch_rows_aot,
    )

    device = torch.device("cuda")
    lay = k1.parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    stride = mla_bms_page_stride(64, lay.record_bytes)
    num_pages = 5
    prefill_rows = 210  # 3 full pages (192) + 18 open rows on page 3
    decode_rows = 5     # appends 5 rows -> 215 total (still open on page 3)
    total = prefill_rows + decode_rows

    g96 = KimiMlaGeometry(heads=96, norm_eps=1e-6, kv_cache=kv_cache)
    g48 = KimiMlaGeometry(heads=48, norm_eps=1e-6, kv_cache=kv_cache)
    writer = compile_kimi_mla_packed_rank_norm_aot(g96, max_rows=256)
    seal_stg = compile_mla_bms_seal_aot(lay.rope_fmt)
    seal_lr = compile_mla_bms_seal_from_launch_rows_aot(lay.rope_fmt)

    gen = torch.Generator(device=device).manual_seed(4203 + lay.record_bytes)
    qkv = (torch.randn((total, 2112), generator=gen, device=device) * 0.35).bfloat16()
    q_norm = (torch.randn((1536,), generator=gen, device=device) * 0.3 + 1.0).bfloat16()
    kv_norm = (torch.randn((512,), generator=gen, device=device) * 0.3 + 1.0).bfloat16()

    # Non-sequential physical page table to verify page indirection
    phys_pages = [3, 1, 4, 0]
    pool = torch.full((num_pages, stride), 0xCC, dtype=torch.uint8, device=device)
    staging = torch.zeros((1, 64, 512), dtype=torch.bfloat16, device=device)
    launch_rows = torch.empty((prefill_rows, 512), dtype=torch.bfloat16, device=device)
    qr = torch.empty((total, 1536), dtype=torch.bfloat16, device=device)

    slots_pre = torch.tensor(
        [phys_pages[t // 64] * 64 + (t % 64) for t in range(prefill_rows)],
        dtype=torch.int64, device=device,
    )
    # Option (a): pages 0..2 skip staging (-1) and seal from launch_rows; open tail page 3 uses staging[0].
    ss_pre = torch.tensor([-1] * 192 + [0] * (prefill_rows - 192), dtype=torch.int32, device=device)
    writer.launch(qkv[:prefill_rows], q_norm, kv_norm, slots_pre, qr[:prefill_rows],
                  pool, staging, ss_pre, launch_rows, scalars=(prefill_rows, 64 * 512, 512))
    seal_lr.launch(
        launch_rows, pool,
        torch.tensor([0, 64, 128], dtype=torch.int32, device=device),
        torch.tensor(phys_pages[:3], dtype=torch.int32, device=device),
        scalars=(num_pages, 3),
    )

    # Decode step: appends 5 rows to open page 3 via persistent staging[0], launch_rows=None
    slots_dec = torch.tensor(
        [phys_pages[3] * 64 + (18 + i) for i in range(decode_rows)],
        dtype=torch.int64, device=device,
    )
    ss_dec = torch.zeros((decode_rows,), dtype=torch.int32, device=device)
    writer.launch(qkv[prefill_rows:], q_norm, kv_norm, slots_dec, qr[prefill_rows:],
                  pool, staging, ss_dec, None, scalars=(decode_rows, 64 * 512, 0))
    torch.cuda.synchronize()

    # Verify sealed pages 0..2 match seal_mla_bms_page_torch and open page 3 has zero headers
    for lp in range(3):
        want = k1.seal_mla_bms_page_torch(
            launch_rows[lp * 64 : (lp + 1) * 64], qkv[lp * 64 : (lp + 1) * 64, 2048:], lay
        )
        assert torch.equal(pool[phys_pages[lp]], want)
    assert torch.count_nonzero(pool[phys_pages[3], 64 * lay.record_bytes :]) == 0

    lat_pool, tail_pool = _dequant_bms_pool_all(pool, lay)
    all_slots = torch.cat([slots_pre, slots_dec]).int()

    # 1) Dense MLA readers: decode (h48, h96), verify (h96, live_rows), extend (h48) + dual-compat i4:* bms=True
    for geom, mode, q_rows, live in (
        (g48, "decode", 1, False),
        (g96, "decode", 1, True),
        (g96, "verify", 4, False),
        (g48, "extend", 8, False),
        (replace(g48, kv_cache=f"i4:{lay.rope_fmt}"), "decode", 1, False),
    ):
        bms_kw = {"bms": True} if not geom.is_bms else {}
        reader = compile_kimi_dense_mla_aot(geom, max_rows=max(8, q_rows), max_context=512,
                                            mode=mode, live_rows=live, **bms_kw)
        q = (torch.randn((q_rows, geom.heads, 576), generator=gen, device=device) * 0.3).bfloat16()
        table = torch.tensor([phys_pages], dtype=torch.int32, device=device)
        lengths = torch.tensor([total], dtype=torch.int32, device=device)
        cu = torch.tensor([0, q_rows], dtype=torch.int32, device=device)
        out = torch.empty((q_rows, geom.heads, 512), dtype=torch.bfloat16, device=device)
        lse = torch.empty((q_rows, geom.heads), dtype=torch.float32, device=device)
        scr = torch.empty(max(16, reader.scratch_bytes(q_rows)["scratch"]), dtype=torch.uint8, device=device)
        args = (q, pool, table, lengths, cu, out, lse, scr)
        if live:
            args = args + (torch.tensor([q_rows], dtype=torch.int32, device=device),)
        reader.launch(*args, scalars=(q_rows, 1, 4, reader.geometry["num_splits"]))
        torch.cuda.synchronize()
        # Causal oracle per query row
        idx_mat = torch.full((q_rows, total), -1, dtype=torch.int32, device=device)
        len_vec = torch.empty((q_rows,), dtype=torch.int32, device=device)
        for r in range(q_rows):
            vis = total - q_rows + r + 1
            idx_mat[r, :vis] = all_slots[:vis]
            len_vec[r] = vis
        ref_out, ref_lse = _mla_attention_oracle(q, lat_pool, tail_pool, idx_mat, len_vec, geom.softmax_scale)
        assert torch.isfinite(out).all() and out.abs().max() > 0
        assert _rel_rmse(out, ref_out) < 0.015, (kv_cache, mode, geom.heads, live)
        torch.testing.assert_close(lse, ref_lse, rtol=5e-3, atol=5e-3)

    # 2) Dense ContextSplit partials: parity-split 4 logical pages -> rank0 [p0, p2] (128 tok), rank1 [p1, p3] (87 tok)
    # Include a row whose rank-1 shard is empty (length == 0)!
    q_p = (torch.randn((3, 96, 576), generator=gen, device=device) * 0.3).bfloat16()
    combine = compile_lse_combine2_aot(heads=48)
    sink = torch.zeros((48,), dtype=torch.float32, device=device)
    # Row 0: rank0=128, rank1=87 (full 215); Row 1: rank0=64, rank1=0 (empty shard); Row 2: rank0=64, rank1=64 (128)
    r0_tables = torch.tensor([[phys_pages[0], phys_pages[2]],
                              [phys_pages[0], phys_pages[2]],
                              [phys_pages[0], phys_pages[2]]], dtype=torch.int32, device=device)
    r1_tables = torch.tensor([[phys_pages[1], phys_pages[3]],
                              [phys_pages[1], phys_pages[3]],
                              [phys_pages[1], phys_pages[3]]], dtype=torch.int32, device=device)
    r0_lens = torch.tensor([128, 64, 64], dtype=torch.int32, device=device)
    r1_lens = torch.tensor([87, 0, 64], dtype=torch.int32, device=device)
    cu_p = torch.arange(4, dtype=torch.int32, device=device)

    for head_begin, tile, dev_splits, live in (
        (0, 8, False, False),
        (48, 16, False, True),
        (0, 16, True, True),
    ):
        part = compile_kimi_mla_partial_aot(
            g96, max_rows=8, max_context=512, head_begin=head_begin,
            heads_per_tile=tile, device_splits=dev_splits, live_rows=live,
        )
        outs, lses = [], []
        for tbl, lens in ((r0_tables, r0_lens), (r1_tables, r1_lens)):
            o = torch.full((3, 48, 512), float("nan"), dtype=torch.bfloat16, device=device)
            l = torch.full((3, 48), float("nan"), dtype=torch.float32, device=device)
            scr = torch.full((part.scratch_bytes(3)["scratch"],), 0xFF, dtype=torch.uint8, device=device)
            args = (q_p, pool, tbl, lens, cu_p, o, l, scr)
            if dev_splits:
                args = args + (torch.tensor([4], dtype=torch.int32, device=device),)
                scalars = (3, 2)
            else:
                scalars = (3, 2, 4)
            if live:
                args = args + (torch.tensor([3], dtype=torch.int32, device=device),)
            part.launch(*args, scalars=scalars)
            outs.append(o)
            lses.append(l)
        combined = torch.empty_like(outs[0])
        combine.launch(outs[0], lses[0], outs[1], lses[1], sink, combined, scalars=(3,))
        torch.cuda.synchronize()
        # Empty rank-1 shard on row 1 must be exact 0.0 / -inf
        assert torch.count_nonzero(outs[1][1]) == 0
        assert torch.isneginf(lses[1][1]).all()
        # Compare combined output against exact Torch oracle over union of shards
        shard_slots = [
            all_slots[:215],
            all_slots[:64],
            all_slots[:128],
        ]
        for r, sl in enumerate(shard_slots):
            ref_o, _ = _mla_attention_oracle(
                q_p[r : r + 1, head_begin : head_begin + 48],
                lat_pool, tail_pool, sl.unsqueeze(0),
                torch.tensor([len(sl)], dtype=torch.int32, device=device),
                g96.softmax_scale,
            )
            assert _rel_rmse(combined[r], ref_o[0]) < 0.015, (kv_cache, head_begin, tile, dev_splits, live, r)

    # Also test seal_stg on page 3 after completing it to 64 rows
    rem = 64 - (total - 192)
    qkv_rem = (torch.randn((rem, 2112), generator=gen, device=device) * 0.35).bfloat16()
    slots_rem = torch.tensor([phys_pages[3] * 64 + (total - 192) + i for i in range(rem)], dtype=torch.int64, device=device)
    writer.launch(qkv_rem, q_norm, kv_norm, slots_rem, torch.empty((rem, 1536), dtype=torch.bfloat16, device=device),
                  pool, staging, torch.zeros((rem,), dtype=torch.int32, device=device), None,
                  scalars=(rem, 64 * 512, 0))
    seal_stg.launch(staging, pool, torch.tensor([0], dtype=torch.int32, device=device),
                    torch.tensor([phys_pages[3]], dtype=torch.int32, device=device),
                    scalars=(64 * 512, num_pages, 1))
    torch.cuda.synchronize()
    assert torch.count_nonzero(pool[phys_pages[3], 64 * lay.record_bytes :]) > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("kv_cache", ["i4m:bf16", "i4m:i8"])
def test_kimi_bms_i2_option_a_e2e_sparse_whole_and_partial(kv_cache: str):
    """I2 Option (a) mixed sealed+open BMS pool -> Kimi K3.1 sparse MLA-DSA whole & partial."""
    from b12x.integration.cuteafd.context_split import (
        compile_dsa_candidate_merge_aot,
        compile_lse_combine2_aot,
    )
    from b12x.integration.cuteafd.kimi_dsa import (
        compile_kimi_sparse_mla_aot,
        compile_kimi_sparse_mla_partial_aot,
    )
    from b12x.integration.cuteafd.kimi_mla import (
        KimiMlaGeometry,
        compile_kimi_mla_packed_rank_norm_aot,
    )
    from b12x.integration.cuteafd.mla_bms import compile_mla_bms_seal_from_launch_rows_aot

    device = torch.device("cuda")
    lay = k1.parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    stride = mla_bms_page_stride(64, lay.record_bytes)

    # Build 40 pages (2560 tokens): first 36 pages sealed via Option (a) launch_rows, last 4 open!
    num_pages = 40
    total_tokens = num_pages * 64
    sealed_pages = 36
    g96 = KimiMlaGeometry(name="kimi_k31_mla", heads=96, norm_eps=1e-5, kv_cache=kv_cache)
    g48 = KimiMlaGeometry(name="kimi_k31_mla", heads=48, norm_eps=1e-5, kv_cache=kv_cache)

    writer = compile_kimi_mla_packed_rank_norm_aot(g96, max_rows=total_tokens)
    sealer = compile_mla_bms_seal_from_launch_rows_aot(lay.rope_fmt)

    gen = torch.Generator(device=device).manual_seed(4204 + lay.record_bytes)
    qkv = (torch.randn((total_tokens, 2112), generator=gen, device=device) * 0.3).bfloat16()
    q_norm = (torch.randn((1536,), generator=gen, device=device) * 0.2 + 1.0).bfloat16()
    kv_norm = (torch.randn((512,), generator=gen, device=device) * 0.2 + 1.0).bfloat16()
    pool = torch.zeros((num_pages, stride), dtype=torch.uint8, device=device)
    launch_rows = torch.empty((total_tokens, 512), dtype=torch.bfloat16, device=device)
    qr = torch.empty((total_tokens, 1536), dtype=torch.bfloat16, device=device)
    slots = torch.arange(total_tokens, dtype=torch.int64, device=device)
    writer.launch(
        qkv, q_norm, kv_norm, slots, qr, pool, None,
        torch.full((total_tokens,), -1, dtype=torch.int32, device=device), launch_rows,
        scalars=(total_tokens, 0, 512),
    )
    sealer.launch(
        launch_rows, pool,
        torch.arange(0, sealed_pages * 64, 64, dtype=torch.int32, device=device),
        torch.arange(0, sealed_pages, dtype=torch.int32, device=device),
        scalars=(num_pages, sealed_pages),
    )
    torch.cuda.synchronize()
    lat_pool, tail_pool = _dequant_bms_pool_all(pool, lay)

    # 1) Whole sparse MLA-DSA: ragged lengths (including 0, 1, 63, 65, 777, 2048), interior -1,
    #    padded page_table_width=2052, h48/h96, row_chunk_size=None/64, live_rows=False/True,
    #    and dual-compat i4:* + bms=True.
    rows = 6
    table_width = 2052
    lengths_list = [0, 1, 63, 65, 777, 2048]
    lengths = torch.tensor(lengths_list, dtype=torch.int32, device=device)
    table = torch.full((rows, table_width), -1, dtype=torch.int32, device=device)
    for r, n in enumerate(lengths_list):
        if n > 0:
            sel = torch.randperm(total_tokens, generator=gen, device=device)[:n].sort().values.int()
            table[r, :n] = sel
            if n >= 65:
                # Interior -1 mask inside active chunk
                table[r, 17] = -1
                table[r, 64] = -1
    cu = torch.arange(rows + 1, dtype=torch.int32, device=device)

    for geom, chunk, live, live_n, bms_kw in (
        (g48, None, False, rows, {}),
        (g96, 64, False, rows, {}),
        (g96, 4, True, 5, {}),  # multi-chunk (4 + 2) with live_rows=5 < rows=6!
        (replace(g48, kv_cache=f"i4:{lay.rope_fmt}"), None, False, rows, {"bms": True}),
    ):
        prog = compile_kimi_sparse_mla_aot(geom, max_rows=16, row_chunk_size=chunk, live_rows=live, **bms_kw)
        q = (torch.randn((rows, geom.heads, 576), generator=gen, device=device) * 0.25).bfloat16()
        out = torch.full((rows, geom.heads, 512), float("nan"), dtype=torch.bfloat16, device=device)
        lse = torch.full((rows, geom.heads), float("nan"), dtype=torch.float32, device=device)
        scr = torch.full((prog.scratch_bytes(rows)["scratch"],), 0xFF, dtype=torch.uint8, device=device)
        args = (q, pool, table, lengths, cu, out, lse, scr)
        if live:
            args = args + (torch.tensor([live_n], dtype=torch.int32, device=device),)
        prog.launch(*args, scalars=(rows, rows, table_width, 16))
        torch.cuda.synchronize()

        ref_out, ref_lse = _mla_attention_oracle(
            q[:live_n], lat_pool, tail_pool, table[:live_n, :2048], lengths[:live_n],
            geom.softmax_scale, lse_base="e",
        )
        # Row 0 (length == 0): exact 0.0 output and -inf LSE
        assert torch.count_nonzero(out[0]) == 0
        assert torch.isneginf(lse[0]).all()
        for r in range(1, live_n):
            assert torch.isfinite(out[r]).all() and out[r].abs().max() > 0
            assert _rel_rmse(out[r], ref_out[r]) < 0.015, (kv_cache, geom.heads, chunk, live, r)
            torch.testing.assert_close(lse[r], ref_lse[r], rtol=5e-3, atol=5e-3)
        if live and live_n < rows:
            assert torch.isnan(out[live_n:]).all() and torch.isnan(lse[live_n:]).all()

    # 2) Sparse MLA-DSA ContextSplit partial + dsa_candidate_merge + lse_combine2
    merge = compile_dsa_candidate_merge_aot(topk=2048)
    combine = compile_lse_combine2_aot(heads=48)
    p_rows = 5
    q_part = (torch.randn((p_rows, 96, 576), generator=gen, device=device) * 0.25).bfloat16()
    sel_lens = [1, 63, 777, 2048, 1200]
    candidates = torch.full((p_rows, 4096), -1, dtype=torch.int32, device=device)
    scores = torch.full((p_rows, 4096), -float("inf"), dtype=torch.float32, device=device)
    selected_ids = []
    for r, n in enumerate(sel_lens):
        if r < 2:
            ids = torch.arange(n, dtype=torch.int32, device=device)  # page 0 only -> empty rank-1 shard!
        else:
            ids = torch.randperm(total_tokens, generator=gen, device=device)[:n].int()
        selected_ids.append(ids)
        candidates[r, :n] = ids
        scores[r, :n] = torch.arange(n, 0, -1, dtype=torch.float32, device=device)

    # Split 40 logical pages into 2 parity pools of 20 local pages each
    rank_pools = []
    rank_tables = []
    for rank in (0, 1):
        local_n = num_pages // 2
        perm = torch.randperm(local_n + 4, generator=gen, device=device)[:local_n].int()
        rpool = torch.zeros((local_n + 4, stride), dtype=torch.uint8, device=device)
        for lp in range(rank, num_pages, 2):
            rpool[int(perm[lp // 2])] = pool[lp]
        rank_pools.append(rpool)
        rank_tables.append(perm.repeat(p_rows, 1).contiguous())

    sink = torch.zeros((48,), dtype=torch.float32, device=device)
    cu_p = torch.arange(p_rows + 1, dtype=torch.int32, device=device)
    for head_begin, chunk, live in ((0, None, False), (48, 3, True)):
        spart = compile_kimi_sparse_mla_partial_aot(
            g96, max_rows=16, head_begin=head_begin, row_chunk_size=chunk, live_rows=live,
        )
        outs, lses = [], []
        for rank in (0, 1):
            out_idx = torch.empty((p_rows, 2048), dtype=torch.int32, device=device)
            out_sc = torch.empty((p_rows, 2048), dtype=torch.float32, device=device)
            local_slots = torch.full((p_rows, 2048), -7, dtype=torch.int32, device=device)
            local_lens = torch.full((p_rows,), -7, dtype=torch.int32, device=device)
            merge.launch(scores, candidates, out_sc, out_idx, rank_tables[rank], local_slots, local_lens,
                         scalars=(p_rows, num_pages // 2, rank))
            # Pad local_slots width to 2052 to verify runtime page_table_width stride
            padded_slots = torch.full((p_rows, table_width), -1, dtype=torch.int32, device=device)
            padded_slots[:, :2048] = local_slots
            o = torch.full((p_rows, 48, 512), float("nan"), dtype=torch.bfloat16, device=device)
            l = torch.full((p_rows, 48), float("nan"), dtype=torch.float32, device=device)
            scr = torch.full((spart.scratch_bytes(p_rows)["scratch"],), 0xFF, dtype=torch.uint8, device=device)
            args = (q_part, rank_pools[rank], padded_slots, local_lens, cu_p, o, l, scr)
            if live:
                args = args + (torch.tensor([p_rows], dtype=torch.int32, device=device),)
            spart.launch(*args, scalars=(p_rows, table_width, 16))
            outs.append(o)
            lses.append(l)
        combined = torch.empty_like(outs[0])
        combine.launch(outs[0], lses[0], outs[1], lses[1], sink, combined, scalars=(p_rows,))
        torch.cuda.synchronize()
        # Rank 1 empty on rows 0, 1 -> exact 0.0 and -inf
        for r in (0, 1):
            assert torch.count_nonzero(outs[1][r]) == 0
            assert torch.isneginf(lses[1][r]).all()
        # Combined output matches full-pool Torch oracle!
        for r, ids in enumerate(selected_ids):
            ref_o, _ = _mla_attention_oracle(
                q_part[r : r + 1, head_begin : head_begin + 48],
                lat_pool, tail_pool, ids.sort().values.unsqueeze(0),
                torch.tensor([len(ids)], dtype=torch.int32, device=device),
                g96.softmax_scale,
            )
            assert _rel_rmse(combined[r], ref_o[0]) < 0.015, (kv_cache, head_begin, chunk, live, r)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("kv_cache", ["i4m:bf16", "i4m:i8"])
def test_kimi_bms_gather_and_commit_roundtrip_and_oob(kv_cache: str):
    """Full-page BMS gather & commit preserve all 64 records + 1088 header bytes and guard OOB."""
    from b12x.integration.cuteafd.kimi_mla import (
        compile_kimi_bms_page_commit_aot,
        compile_kimi_bms_page_gather_aot,
    )

    device = torch.device("cuda")
    lay = k1.parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    stride = mla_bms_page_stride(64, lay.record_bytes)

    gather = compile_kimi_bms_page_gather_aot(kv_cache)
    commit = compile_kimi_bms_page_commit_aot(kv_cache)

    gen = torch.Generator(device=device).manual_seed(4205 + lay.record_bytes)
    # 2 parity pools of 6 pages each; gather 3 pages from rank0 and 3 pages from rank1 -> 6 staging pages
    pool0 = torch.randint(0, 256, (6, stride), generator=gen, dtype=torch.uint8, device=device)
    pool1 = torch.randint(0, 256, (6, stride), generator=gen, dtype=torch.uint8, device=device)
    tbl0 = torch.tensor([4, 1, 5], dtype=torch.int32, device=device)
    tbl1 = torch.tensor([2, 0, 3], dtype=torch.int32, device=device)
    staging = torch.zeros((6, stride), dtype=torch.uint8, device=device)

    gather.launch(pool0, tbl0, staging, scalars=(3 * 64, 2, 0))
    gather.launch(pool1, tbl1, staging, scalars=(3 * 64, 2, 1))
    torch.cuda.synchronize()

    for i in range(3):
        assert torch.equal(staging[2 * i], pool0[int(tbl0[i])])
        assert torch.equal(staging[2 * i + 1], pool1[int(tbl1[i])])

    # Mutate staging pages (including BMS header bytes) and commit back to dst_pool with OOB guards
    staging_new = torch.randint(0, 256, (6, stride), generator=gen, dtype=torch.uint8, device=device)
    # Allocate 8 pages: pages 0..5 live (num_pages=6), pages 6..7 canary guards!
    dst_pool = torch.full((8, stride), 0xEE, dtype=torch.uint8, device=device)
    log_ids = torch.tensor([0, 2, 4, -1, 1, 3], dtype=torch.int32, device=device)
    phys_ids = torch.tensor([5, 2, 0, 1, 6, 7], dtype=torch.int32, device=device)  # 6, 7 >= num_pages=6!
    commit.launch(staging_new, dst_pool, log_ids, phys_ids, scalars=(6, 6))
    # count == 0 safe no-op
    commit.launch(staging_new, dst_pool, log_ids, phys_ids, scalars=(6, 0))
    torch.cuda.synchronize()

    assert torch.equal(dst_pool[5], staging_new[0])
    assert torch.equal(dst_pool[2], staging_new[2])
    assert torch.equal(dst_pool[0], staging_new[4])
    # Skipped (-1) and OOB (>= num_pages) pages stay exact 0xEE canary!
    for untouched in (1, 3, 4, 6, 7):
        assert torch.all(dst_pool[untouched] == 0xEE), f"page {untouched} corrupted"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_kimi_bms_big_pid_over_4gib_int64():
    """Big-PID > 4 GiB Int64 addressing across all Kimi BMS writers, sealers, readers, partials, gather, commit."""
    from b12x.integration.cuteafd.kimi_dsa import (
        compile_kimi_sparse_mla_aot,
        compile_kimi_sparse_mla_partial_aot,
    )
    from b12x.integration.cuteafd.kimi_mla import (
        KimiMlaGeometry,
        compile_kimi_bms_page_commit_aot,
        compile_kimi_bms_page_gather_aot,
        compile_kimi_dense_mla_aot,
        compile_kimi_mla_packed_rank_norm_aot,
        compile_kimi_mla_partial_aot,
    )
    from b12x.integration.cuteafd.kimi_split import compile_kimi_mla_rank_norm_aot
    from b12x.integration.cuteafd.mla_bms import compile_mla_bms_seal_from_launch_rows_aot

    device = torch.device("cuda")
    kv_cache = "i4m:i8"
    lay = k1.parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    stride = mla_bms_page_stride(64, lay.record_bytes)
    high_pid = (1 << 32) // stride + 1
    assert high_pid * stride > (1 << 32)

    pool = torch.empty((high_pid + 1, stride), dtype=torch.uint8, device=device)
    pool[0].fill_(0xFF)
    pool[high_pid].fill_(0xFF)

    gen = torch.Generator(device=device).manual_seed(4206)
    g96 = KimiMlaGeometry(name="kimi_k31_mla", heads=96, norm_eps=1e-5, kv_cache=kv_cache)
    qkv = (torch.randn((64, 2112), generator=gen, device=device) * 0.35).bfloat16()
    q_norm = torch.ones((1536,), dtype=torch.bfloat16, device=device)
    kv_norm = torch.ones((512,), dtype=torch.bfloat16, device=device)
    qr = torch.empty((64, 1536), dtype=torch.bfloat16, device=device)
    lr = torch.empty((64, 512), dtype=torch.bfloat16, device=device)
    slots_hi = torch.arange(high_pid * 64, high_pid * 64 + 64, dtype=torch.int64, device=device)
    all_neg = torch.full((64,), -1, dtype=torch.int32, device=device)

    # 1) Packed rank-norm writer + launch_rows sealer at > 4 GiB
    w_prn = compile_kimi_mla_packed_rank_norm_aot(g96, max_rows=64)
    sealer = compile_mla_bms_seal_from_launch_rows_aot("i8")
    w_prn.launch(qkv, q_norm, kv_norm, slots_hi, qr, pool, None, all_neg, lr, scalars=(64, 0, 512))
    assert torch.count_nonzero(pool[high_pid, 64 * lay.record_bytes :]) == 0
    sealer.launch(lr, pool, torch.tensor([0], dtype=torch.int32, device=device),
                  torch.tensor([high_pid], dtype=torch.int32, device=device),
                  scalars=(high_pid + 1, 1))
    torch.cuda.synchronize()
    expected_page = k1.seal_mla_bms_page_torch(lr, qkv[:, 2048:], lay)
    assert torch.equal(pool[high_pid], expected_page)

    # 2) Split rank-norm writer (kv_stride=640) at > 4 GiB
    w_srn = compile_kimi_mla_rank_norm_aot(g96, max_rows=64, kv_stride=640)
    kva640 = torch.zeros((64, 640), dtype=torch.bfloat16, device=device)
    kva640[:, :576] = qkv[:, 1536:]
    scr_s = torch.empty(w_srn.scratch_bytes(64)["scratch"], dtype=torch.uint8, device=device)
    pool[high_pid].fill_(0xFF)
    w_srn.launch(qkv[:, :1536].contiguous(), kva640, q_norm, kv_norm, slots_hi, qr, pool, scr_s,
                 None, all_neg, lr, scalars=(64, 0, 512))
    sealer.launch(lr, pool, torch.tensor([0], dtype=torch.int32, device=device),
                  torch.tensor([high_pid], dtype=torch.int32, device=device),
                  scalars=(high_pid + 1, 1))
    torch.cuda.synchronize()
    assert torch.equal(pool[high_pid], expected_page)

    # 3) Gather from > 4 GiB and commit back to > 4 GiB
    gather = compile_kimi_bms_page_gather_aot(kv_cache)
    commit = compile_kimi_bms_page_commit_aot(kv_cache)
    stg = torch.zeros((1, stride), dtype=torch.uint8, device=device)
    gather.launch(pool, torch.tensor([high_pid], dtype=torch.int32, device=device), stg, scalars=(64, 1, 0))
    torch.cuda.synchronize()
    assert torch.equal(stg[0], expected_page)
    pool[high_pid].fill_(0x00)
    commit.launch(stg, pool, torch.tensor([0], dtype=torch.int32, device=device),
                  torch.tensor([high_pid], dtype=torch.int32, device=device),
                  scalars=(high_pid + 1, 1))
    torch.cuda.synchronize()
    assert torch.equal(pool[high_pid], expected_page)

    # Mirror exact same page into page 0 and verify exact bitwise parity across all 4 readers!
    pool[0].copy_(pool[high_pid])
    q = (torch.randn((1, 96, 576), generator=gen, device=device) * 0.3).bfloat16()
    cu = torch.tensor([0, 1], dtype=torch.int32, device=device)
    lens = torch.tensor([64], dtype=torch.int32, device=device)

    # 4a) Dense decode & extend
    for mode in ("decode", "extend"):
        r = compile_kimi_dense_mla_aot(g96, max_rows=1, max_context=64, mode=mode)
        scr = torch.empty(max(16, r.scratch_bytes(1)["scratch"]), dtype=torch.uint8, device=device)
        o0, l0 = torch.empty((1, 96, 512), dtype=torch.bfloat16, device=device), torch.empty((1, 96), dtype=torch.float32, device=device)
        o1, l1 = torch.empty_like(o0), torch.empty_like(l0)
        r.launch(q, pool, torch.tensor([[0]], dtype=torch.int32, device=device), lens, cu, o0, l0, scr,
                 scalars=(1, 1, 1, r.geometry["num_splits"]))
        r.launch(q, pool, torch.tensor([[high_pid]], dtype=torch.int32, device=device), lens, cu, o1, l1, scr,
                 scalars=(1, 1, 1, r.geometry["num_splits"]))
        torch.cuda.synchronize()
        assert torch.equal(o0, o1) and torch.equal(l0, l1)

    # 4b) Dense ContextSplit partial
    rp = compile_kimi_mla_partial_aot(g96, max_rows=1, max_context=64, head_begin=0, heads_per_tile=16)
    scr_p = torch.empty(rp.scratch_bytes(1)["scratch"], dtype=torch.uint8, device=device)
    po0, pl0 = torch.empty((1, 48, 512), dtype=torch.bfloat16, device=device), torch.empty((1, 48), dtype=torch.float32, device=device)
    po1, pl1 = torch.empty_like(po0), torch.empty_like(pl0)
    rp.launch(q, pool, torch.tensor([[0]], dtype=torch.int32, device=device), lens, cu, po0, pl0, scr_p, scalars=(1, 1, 2))
    rp.launch(q, pool, torch.tensor([[high_pid]], dtype=torch.int32, device=device), lens, cu, po1, pl1, scr_p, scalars=(1, 1, 2))
    torch.cuda.synchronize()
    assert torch.equal(po0, po1) and torch.equal(pl0, pl1)

    # 4c) Sparse whole & sparse partial
    idx0 = torch.full((1, 2048), -1, dtype=torch.int32, device=device)
    idx0[0, :64] = torch.arange(0, 64, dtype=torch.int32, device=device)
    idx_hi = torch.full((1, 2048), -1, dtype=torch.int32, device=device)
    idx_hi[0, :64] = torch.arange(high_pid * 64, high_pid * 64 + 64, dtype=torch.int32, device=device)

    sw = compile_kimi_sparse_mla_aot(g96, max_rows=1)
    scr_sw = torch.empty(sw.scratch_bytes(1)["scratch"], dtype=torch.uint8, device=device)
    so0, sl0 = torch.empty((1, 96, 512), dtype=torch.bfloat16, device=device), torch.empty((1, 96), dtype=torch.float32, device=device)
    so1, sl1 = torch.empty_like(so0), torch.empty_like(sl0)
    sw.launch(q, pool, idx0, lens, cu, so0, sl0, scr_sw, scalars=(1, 1, 2048, 16))
    sw.launch(q, pool, idx_hi, lens, cu, so1, sl1, scr_sw, scalars=(1, 1, 2048, 16))
    torch.cuda.synchronize()
    assert torch.equal(so0, so1) and torch.equal(sl0, sl1)

    sp = compile_kimi_sparse_mla_partial_aot(g96, max_rows=1, head_begin=48)
    scr_sp = torch.empty(sp.scratch_bytes(1)["scratch"], dtype=torch.uint8, device=device)
    spo0, spl0 = torch.empty((1, 48, 512), dtype=torch.bfloat16, device=device), torch.empty((1, 48), dtype=torch.float32, device=device)
    spo1, spl1 = torch.empty_like(spo0), torch.empty_like(spl0)
    sp.launch(q, pool, idx0, lens, cu, spo0, spl0, scr_sp, scalars=(1, 2048, 16))
    sp.launch(q, pool, idx_hi, lens, cu, spo1, spl1, scr_sp, scalars=(1, 2048, 16))
    torch.cuda.synchronize()
    assert torch.equal(spo0, spo1) and torch.equal(spl0, spl1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("kv_cache", ["i4m:bf16", "i4m:i8"])
def test_kimi_bms_spec_decode_invariance_and_cuda_graph_zero_alloc(kv_cache: str):
    """Strict spec == decode bitwise invariance across live row counts + CUDA graph replay with 0 allocs."""
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.kimi_dsa import (
        compile_kimi_sparse_mla_aot,
        compile_kimi_sparse_mla_partial_aot,
    )
    from b12x.integration.cuteafd.kimi_mla import (
        KimiMlaGeometry,
        compile_kimi_bms_page_commit_aot,
        compile_kimi_dense_mla_aot,
        compile_kimi_mla_packed_rank_norm_aot,
        compile_kimi_mla_partial_aot,
    )
    from b12x.integration.cuteafd.mla_bms import compile_mla_bms_seal_from_launch_rows_aot

    device = torch.device("cuda")
    lay = k1.parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=64)
    stride = mla_bms_page_stride(64, lay.record_bytes)
    g96 = KimiMlaGeometry(name="kimi_k31_mla", heads=96, norm_eps=1e-5, kv_cache=kv_cache)

    # Precompile everything before entering kernel_resolution_guard!
    writer = compile_kimi_mla_packed_rank_norm_aot(g96, max_rows=128)
    sealer = compile_mla_bms_seal_from_launch_rows_aot(lay.rope_fmt)
    commit = compile_kimi_bms_page_commit_aot(kv_cache)
    dense_dec = compile_kimi_dense_mla_aot(g96, max_rows=64, max_context=512, mode="decode")
    dense_part = compile_kimi_mla_partial_aot(g96, max_rows=64, max_context=512, head_begin=0, heads_per_tile=16)
    sparse_w = compile_kimi_sparse_mla_aot(g96, max_rows=128, row_chunk_size=64)
    sparse_p = compile_kimi_sparse_mla_partial_aot(g96, max_rows=128, head_begin=48, row_chunk_size=64)

    gen = torch.Generator(device=device).manual_seed(4207 + lay.record_bytes)
    num_pages = 8
    pool = torch.zeros((num_pages, stride), dtype=torch.uint8, device=device)
    qkv = (torch.randn((256, 2112), generator=gen, device=device) * 0.3).bfloat16()
    q_norm = torch.ones((1536,), dtype=torch.bfloat16, device=device)
    kv_norm = torch.ones((512,), dtype=torch.bfloat16, device=device)
    qr = torch.empty((256, 1536), dtype=torch.bfloat16, device=device)
    lr = torch.empty((256, 512), dtype=torch.bfloat16, device=device)
    writer.launch(qkv[:128], q_norm, kv_norm, torch.arange(128, dtype=torch.int64, device=device),
                  qr[:128], pool, None, torch.full((128,), -1, dtype=torch.int32, device=device), lr[:128],
                  scalars=(128, 0, 512))
    sealer.launch(lr[:128], pool, torch.tensor([0, 64], dtype=torch.int32, device=device),
                  torch.tensor([0, 1], dtype=torch.int32, device=device), scalars=(num_pages, 2))
    writer.launch(qkv[128:150], q_norm, kv_norm, torch.arange(128, 150, dtype=torch.int64, device=device),
                  qr[128:150], pool, None, torch.full((22,), -1, dtype=torch.int32, device=device), None,
                  scalars=(22, 0, 0))
    torch.cuda.synchronize()

    max_r = 128
    q_all = (torch.randn((max_r, 96, 576), generator=gen, device=device) * 0.25).bfloat16()
    shared_q = q_all[0].clone()
    dense_tbl = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=device).repeat(max_r, 1).contiguous()
    dense_lens = torch.full((max_r,), 150, dtype=torch.int32, device=device)
    cu = torch.arange(max_r + 1, dtype=torch.int32, device=device)
    sparse_tbl = torch.full((max_r, 2048), -1, dtype=torch.int32, device=device)
    shared_idx = torch.randperm(150, generator=gen, device=device)[:97].sort().values.int()
    sparse_tbl[:, :97] = shared_idx
    sparse_lens = torch.full((max_r,), 97, dtype=torch.int32, device=device)

    out96 = torch.empty((max_r, 96, 512), dtype=torch.bfloat16, device=device)
    lse96 = torch.empty((max_r, 96), dtype=torch.float32, device=device)
    out48 = torch.empty((max_r, 48, 512), dtype=torch.bfloat16, device=device)
    lse48 = torch.empty((max_r, 48), dtype=torch.float32, device=device)
    scr_dd = torch.empty(dense_dec.scratch_bytes(64)["scratch"], dtype=torch.uint8, device=device)
    scr_dp = torch.empty(dense_part.scratch_bytes(64)["scratch"], dtype=torch.uint8, device=device)
    scr_sw = torch.empty(sparse_w.scratch_bytes(128)["scratch"], dtype=torch.uint8, device=device)
    scr_sp = torch.empty(sparse_p.scratch_bytes(128)["scratch"], dtype=torch.uint8, device=device)

    with kernel_resolution_guard("all Kimi BMS programs precompiled"):
        # Spec == decode bitwise invariance across row counts (1, 5, 16, 64) for dense & (1, 5, 64, 96, 128) for sparse
        canon_dd = canon_dp = canon_sw = canon_sp = None
        for rows, probe in ((1, 0), (5, 4), (16, 15), (64, 63)):
            q_all[probe].copy_(shared_q)
            dense_dec.launch(q_all[:rows], pool, dense_tbl[:rows], dense_lens[:rows], cu[: rows + 1],
                             out96[:rows], lse96[:rows], scr_dd,
                             scalars=(rows, rows, 3, dense_dec.geometry["num_splits"]))
            torch.cuda.synchronize()
            cur = (out96[probe].clone(), lse96[probe].clone())
            if canon_dd is None:
                canon_dd = cur
            else:
                assert torch.equal(cur[0].view(torch.uint8), canon_dd[0].view(torch.uint8))
                assert torch.equal(cur[1].view(torch.uint8), canon_dd[1].view(torch.uint8))

            dense_part.launch(q_all[:rows], pool, dense_tbl[:rows], dense_lens[:rows], cu[: rows + 1],
                              out48[:rows], lse48[:rows], scr_dp, scalars=(rows, 3, 4))
            torch.cuda.synchronize()
            cur = (out48[probe].clone(), lse48[probe].clone())
            if canon_dp is None:
                canon_dp = cur
            else:
                assert torch.equal(cur[0].view(torch.uint8), canon_dp[0].view(torch.uint8))
                assert torch.equal(cur[1].view(torch.uint8), canon_dp[1].view(torch.uint8))

        for rows, probe in ((1, 0), (5, 4), (64, 63), (96, 70), (128, 127)):
            q_all[probe].copy_(shared_q)
            sparse_w.launch(q_all[:rows], pool, sparse_tbl[:rows], sparse_lens[:rows], cu[: rows + 1],
                            out96[:rows], lse96[:rows], scr_sw, scalars=(rows, rows, 2048, 16))
            torch.cuda.synchronize()
            cur = (out96[probe].clone(), lse96[probe].clone())
            if canon_sw is None:
                canon_sw = cur
            else:
                assert torch.equal(cur[0].view(torch.uint8), canon_sw[0].view(torch.uint8))
                assert torch.equal(cur[1].view(torch.uint8), canon_sw[1].view(torch.uint8))

            sparse_p.launch(q_all[:rows], pool, sparse_tbl[:rows], sparse_lens[:rows], cu[: rows + 1],
                            out48[:rows], lse48[:rows], scr_sp, scalars=(rows, 2048, 16))
            torch.cuda.synchronize()
            cur = (out48[probe].clone(), lse48[probe].clone())
            if canon_sp is None:
                canon_sp = cur
            else:
                assert torch.equal(cur[0].view(torch.uint8), canon_sp[0].view(torch.uint8))
                assert torch.equal(cur[1].view(torch.uint8), canon_sp[1].view(torch.uint8))

        # CUDA graph capture & replay with ZERO replay allocations!
        pool_dst = torch.zeros_like(pool)
        log_p = torch.tensor([0, 1], dtype=torch.int32, device=device)
        phys_p = torch.tensor([3, 4], dtype=torch.int32, device=device)
        dec_slots = torch.tensor([150, 151, 152, 153], dtype=torch.int64, device=device)
        dec_ss = torch.full((4,), -1, dtype=torch.int32, device=device)
        g_out_sw = torch.empty((4, 96, 512), dtype=torch.bfloat16, device=device)
        g_lse_sw = torch.empty((4, 96), dtype=torch.float32, device=device)
        g_out_dp = torch.empty((4, 48, 512), dtype=torch.bfloat16, device=device)
        g_lse_dp = torch.empty((4, 48), dtype=torch.float32, device=device)
        g_out_sp = torch.empty((4, 48, 512), dtype=torch.bfloat16, device=device)
        g_lse_sp = torch.empty((4, 48), dtype=torch.float32, device=device)

        def run_step():
            writer.launch(qkv[:4], q_norm, kv_norm, dec_slots, qr[:4], pool, None, dec_ss, None, scalars=(4, 0, 0))
            commit.launch(pool, pool_dst, log_p, phys_p, scalars=(num_pages, 2))
            dense_part.launch(q_all[:4], pool, dense_tbl[:4], dense_lens[:4], cu[:5],
                              g_out_dp, g_lse_dp, scr_dp, scalars=(4, 3, 4))
            sparse_w.launch(q_all[:4], pool, sparse_tbl[:4], sparse_lens[:4], cu[:5],
                            g_out_sw, g_lse_sw, scr_sw, scalars=(4, 4, 2048, 16))
            sparse_p.launch(q_all[:4], pool, sparse_tbl[:4], sparse_lens[:4], cu[:5],
                            g_out_sp, g_lse_sp, scr_sp, scalars=(4, 2048, 16))

        # Eager reference
        run_step()
        torch.cuda.synchronize()
        ref_sw, ref_dp, ref_sp = g_out_sw.clone(), g_out_dp.clone(), g_out_sp.clone()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run_step()
        torch.cuda.synchronize()

        g_out_sw.zero_()
        g_out_dp.zero_()
        g_out_sp.zero_()
        pool_dst.zero_()

        before_allocs = torch.cuda.memory_stats(device).get("allocation.all.allocated", 0)
        graph.replay()
        torch.cuda.synchronize()
        after_allocs = torch.cuda.memory_stats(device).get("allocation.all.allocated", 0)
        assert after_allocs == before_allocs, f"CUDA graph replay allocated {after_allocs - before_allocs} blocks"
        assert torch.equal(g_out_sw.view(torch.uint8), ref_sw.view(torch.uint8))
        assert torch.equal(g_out_dp.view(torch.uint8), ref_dp.view(torch.uint8))
        assert torch.equal(g_out_sp.view(torch.uint8), ref_sp.view(torch.uint8))
        assert torch.equal(pool_dst[3], pool[0]) and torch.equal(pool_dst[4], pool[1])
