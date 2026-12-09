"""CPU-only contracts for Ling-3.2-flash (#503) KDA + Gated MLA AOT programs.

Validates geometries, frozen L1b (#514) defaults, fail-closed checks, native FP8
weight packing (`w_qkv_a [2176, 4096]` and `kv_b -> w_uk / w_uv`), scratch formulas
against `cuteafd-loader`, opt-in BMS inventory isolation, and zero regression to
existing `KDAGeometry` / `GLMFGeometry` contracts.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]


def _load_kda_contract():
    spec = importlib.util.spec_from_file_location(
        "_test_ling3_kda_contract", ROOT / "b12x/integration/cuteafd/_kda_contract.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_ling3_kda_geometry_and_zero_legacy_mutation():
    c = _load_kda_contract()
    KDAGeometry, LingKdaGeometry = c.KDAGeometry, c.LingKdaGeometry
    kda_layout, kda_round_qk = c.kda_layout, c.kda_round_qk

    # Existing KDAGeometry and GLMFGeometry contracts remain 100% untouched.
    kimi = KDAGeometry(hidden=7168, kda_heads=96)
    assert list(vars(kimi).keys()) == [
        "hidden", "kda_heads", "kda_head_dim", "conv_kernel",
        "gate_lower_bound", "norm_eps", "output_gate", "o_norm_dtype",
    ]
    assert kda_round_qk(kimi) is False
    glmf_like = SimpleNamespace(kda_width=8192, kda_head_dim=128, kda_in_width=3 * 8192 + 256 + 64)
    assert kda_layout(glmf_like) == {
        "full_rank_gate": False, "fg_batch": 2, "fg_stride": 16384,
        "gate_offset": 8192, "gate_stride": 16384, "beta_offset": 3 * 8192 + 256,
        "o_norm_dtype": "bfloat16", "round_recurrent_beta": True,
    }
    assert kda_round_qk(glmf_like) is False

    # Ling-3.2-flash frozen L1b defaults (TP1 64H and TP2 32H).
    ling = LingKdaGeometry()
    assert isinstance(ling, KDAGeometry)
    assert ling.hidden == 4096
    assert ling.kda_heads == 64
    assert ling.kda_head_dim == 128
    assert ling.kda_width == 8192
    assert ling.kda_in_width == 32960
    assert ling.conv_kernel == 4
    assert ling.gate_lower_bound == -5.0
    assert ling.norm_eps == 1.0e-6
    assert ling.output_gate == "full_rank"
    assert ling.o_norm_dtype == "bfloat16"
    assert ling.round_qk is True
    assert kda_round_qk(ling) is True
    lay = kda_layout(ling)
    assert lay["full_rank_gate"] is True
    assert lay["round_recurrent_beta"] is False
    assert lay["o_norm_dtype"] == "bfloat16"
    assert lay["gate_offset"] == 3 * 8192 + 128
    assert lay["beta_offset"] == 4 * 8192 + 128

    tp2 = ling.head_split(2)
    assert isinstance(tp2, LingKdaGeometry)
    assert tp2.kda_heads == 32
    assert tp2.kda_width == 4096
    assert tp2.kda_in_width == 16544
    assert tp2.round_qk is True

    # Fail-closed validation.
    with pytest.raises(ValueError, match="full_rank"):
        LingKdaGeometry(output_gate="low_rank")
    with pytest.raises(ValueError, match="bfloat16"):
        LingKdaGeometry(o_norm_dtype="float32")
    with pytest.raises(ValueError, match="round_qk"):
        LingKdaGeometry(round_qk=1)  # type: ignore[arg-type]


def test_ling3_kda_scratch_and_inventory_contracts():
    from b12x.integration.cuteafd.glmf import kda_scratch_bytes
    from b12x.integration.cuteafd.ling3_kda import (
        LING3_KDA,
        LING3_KDA_TP2,
        compile_ling3_kda_commit_aot,
        compile_ling3_kda_core_aot,
        ling3_kda_program_inventory,
    )

    # Exact Prong A decode scratch bytes matching cuteafd-loader/src/families/ling3/cache.rs.
    assert kda_scratch_bytes(LING3_KDA, 64) == 11_558_912
    assert kda_scratch_bytes(LING3_KDA, 128) == 23_117_824
    assert kda_scratch_bytes(LING3_KDA_TP2, 64) == 5_787_648
    assert kda_scratch_bytes(LING3_KDA_TP2, 128) == 11_575_296

    inv1 = ling3_kda_program_inventory(tp=1, include_bf16_state=True, include_live=True)
    for required in (
        "ling3_kda_core_m64", "ling3_kda_core_m64_live",
        "ling3_kda_core_m128", "ling3_kda_core_m128_live",
        "ling3_kda_core_m4096",
        "ling3_kda_core_m64_bf16", "ling3_kda_core_m64_bf16_live",
        "ling3_kda_core_m128_bf16", "ling3_kda_core_m128_bf16_live",
        "ling3_kda_core_m4096_bf16",
        "ling3_kda_commit_m64", "ling3_kda_commit_m128",
        "ling3_kda_commit_m64_bf16", "ling3_kda_commit_m128_bf16",
    ):
        assert required in inv1, f"missing {required} in TP1 KDA inventory"

    inv2 = ling3_kda_program_inventory(tp=2, include_bf16_state=True, include_live=True)
    assert "ling32_kda_core_m64_live" in inv2
    assert "ling32_kda_core_m128_live" in inv2
    assert "ling32_kda_core_m4096" in inv2
    assert "ling32_kda_commit_m128_bf16" in inv2

    with pytest.raises(ValueError, match="LingKdaGeometry"):
        compile_ling3_kda_core_aot(object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="replay_rows"):
        compile_ling3_kda_commit_aot(LING3_KDA, replay_rows=32)
    with pytest.raises(ValueError, match="tp must be 1 or 2"):
        ling3_kda_program_inventory(tp=4)


def test_ling3_mla_geometry_formats_and_fail_closed():
    from b12x.integration.cuteafd.ling3_mla import (
        LING3_MLA,
        LING3_MLA_ALL_KV_FORMATS,
        LING3_MLA_BASE_KV_FORMATS,
        LingMlaGeometry,
        compile_ling3_dense_mla_aot,
        compile_ling3_mla_bms_seal_aot,
        compile_ling3_mla_gate_uv_fp8_aot,
        compile_ling3_mla_q_absorb_fp8_aot,
        compile_ling3_mla_rank_norm_pack_aot,
        compile_ling3_mla_uv_fp8_aot,
        ling3_attention_layout,
        ling3_mla_program_inventory,
    )

    assert LING3_MLA.hidden == 4096
    assert LING3_MLA.heads == 64
    assert LING3_MLA.q_lora_rank == 1536
    assert LING3_MLA.kv_lora_rank == 512
    assert LING3_MLA.qk_nope_dim == 128
    assert LING3_MLA.qk_rope_dim == 64
    assert LING3_MLA.v_head_dim == 128
    assert LING3_MLA.qkv_a_stride == 2176
    assert LING3_MLA.norm_eps == 1.0e-6
    assert LING3_MLA.mrope_section == (8, 12, 12)
    assert LING3_MLA.softmax_scale == pytest.approx(192.0 ** -0.5)

    expected_sizes = {
        "bf16": (1152, 73728, False),
        "fp8": (656, 41984, False),
        "i8": (672, 43008, False),
        "i8:bf16": (672, 43008, False),
        "i8:i8": (608, 38912, False),
        "i4": (416, 26624, False),
        "i4:bf16": (416, 26624, False),
        "i4:i8": (352, 22528, False),
        "i4m": (416, 27712, True),
        "i4m:bf16": (416, 27712, True),
        "i4m:i8": (352, 23616, True),
    }
    for fmt, (rec, page, is_bms) in expected_sizes.items():
        g = LingMlaGeometry(kv_cache=fmt)
        assert g.record_bytes == rec, fmt
        assert g.page_stride_bytes == page, fmt
        assert g.is_bms is is_bms, fmt

    # 2M context layout support.
    lay2m = ling3_attention_layout(LING3_MLA, 128, max_context=2097152, mode="decode")
    assert lay2m["num_splits"] == 16
    assert lay2m["chunks_per_split"] == 2048
    assert lay2m["scratch_bytes"] == 128 * 64 * 16 * 512 * 2 + 128 * 64 * 16 * 4

    # Fail-closed checks.
    for bad_fmt in ("i4mr", "i4mr:bf16", "i4mr:i8"):
        with pytest.raises(ValueError, match="rotated BMS"):
            LingMlaGeometry(kv_cache=bad_fmt)
    with pytest.raises(ValueError, match="heads"):
        LingMlaGeometry(heads=48)
    with pytest.raises(ValueError, match="qkv_a_stride"):
        LingMlaGeometry(qkv_a_stride=2048)
    with pytest.raises(ValueError, match="mrope_section"):
        LingMlaGeometry(mrope_section=(8, 10, 14))
    with pytest.raises(ValueError, match="mrope_section"):
        LingMlaGeometry(mrope_section=(8, 12, 10))
    # BMS decode strictly capped at 64 rows.
    for bms_fmt in ("i4m", "i4m:i8"):
        with pytest.raises(ValueError, match="max_rows <= 64"):
            compile_ling3_dense_mla_aot(LingMlaGeometry(kv_cache=bms_fmt), max_rows=128, mode="decode")
    with pytest.raises(ValueError, match="live_rows"):
        compile_ling3_dense_mla_aot(LING3_MLA, max_rows=4096, mode="extend", live_rows=True)
    with pytest.raises(ValueError, match="live_rows"):
        compile_ling3_mla_q_absorb_fp8_aot(LING3_MLA, mode="prefill", live_rows=True)
    with pytest.raises(ValueError, match="live_rows"):
        compile_ling3_mla_uv_fp8_aot(LING3_MLA, mode="prefill", live_rows=True)
    with pytest.raises(ValueError, match="live_rows"):
        compile_ling3_mla_gate_uv_fp8_aot(LING3_MLA, mode="prefill", live_rows=True)
    with pytest.raises(ValueError, match="i4m"):
        compile_ling3_mla_bms_seal_aot(LING3_MLA)
    with pytest.raises(ValueError, match="LingMlaGeometry"):
        compile_ling3_mla_rank_norm_pack_aot(object())  # type: ignore[arg-type]

    # Inventory checks: base has 6 KV formats (m64 + m128 + m4096), BMS is opt-in (m64 + m4096 only).
    base_inv = ling3_mla_program_inventory(heads=64, include_bms=False, include_live=True)
    assert not any("i4m" in k or "bms" in k for k in base_inv)
    for fmt in LING3_MLA_BASE_KV_FORMATS:
        tag = LingMlaGeometry(kv_cache=fmt).kv_cache_tag
        assert f"ling3_mla_rank_norm_pack_{tag}" in base_inv
        assert f"ling3_mla_rank_norm_pack_{tag}_live" in base_inv
        assert f"ling3_dense_mla_decode_h64_{tag}_m64" in base_inv
        assert f"ling3_dense_mla_decode_h64_{tag}_m64_live" in base_inv
        assert f"ling3_dense_mla_decode_h64_{tag}_m128" in base_inv
        assert f"ling3_dense_mla_decode_h64_{tag}_m128_live" in base_inv
        assert f"ling3_dense_mla_extend_h64_{tag}_m4096" in base_inv

    full_inv = ling3_mla_program_inventory(heads=64, include_bms=True, include_live=True)
    assert "ling3_mla_bms_latent" in full_inv
    assert "ling3_mla_bms_latent_live" in full_inv
    for fmt in ("i4m:bf16", "i4m:i8"):
        tag = LingMlaGeometry(kv_cache=fmt).kv_cache_tag
        assert f"ling3_mla_rank_norm_pack_{tag}" in full_inv
        assert f"ling3_mla_rank_norm_pack_{tag}_live" in full_inv
        assert f"ling3_mla_bms_open_write_{tag}" in full_inv
        assert f"ling3_mla_bms_seal_{tag}" in full_inv
        assert f"ling3_mla_bms_seal_from_{tag}" in full_inv
        assert f"ling3_dense_mla_decode_h64_{tag}_m64" in full_inv
        assert f"ling3_dense_mla_decode_h64_{tag}_m64_live" in full_inv
        assert f"ling3_dense_mla_decode_h64_{tag}_m128" not in full_inv
        assert f"ling3_dense_mla_extend_h64_{tag}_m4096" in full_inv
    assert len(LING3_MLA_ALL_KV_FORMATS) == 8


def test_ling3_native_fp8_packing_is_exact():
    from b12x.integration.cuteafd.ling3_mla import pack_ling3_kv_b_fp8, pack_ling3_qkv_a_fp8

    gen = torch.Generator().manual_seed(503)

    def dequant128(w_u8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        r, c = w_u8.shape
        s = scale.repeat_interleave(128, 0)[:r].repeat_interleave(128, 1)[:, :c]
        return w_u8.view(torch.float8_e4m3fn).float() * s

    q_a_w = (torch.randn((1536, 4096), generator=gen) * 0.5).to(torch.float8_e4m3fn)
    q_a_s = (torch.rand((12, 32), generator=gen) * 0.1 + 0.01).float()
    kv_a_w = (torch.randn((576, 4096), generator=gen) * 0.5).to(torch.float8_e4m3fn)
    kv_a_s = (torch.rand((5, 32), generator=gen) * 0.1 + 0.01).float()

    w_qkv_a, s_qkv_a = pack_ling3_qkv_a_fp8(q_a_w, q_a_s, kv_a_w, kv_a_s)
    assert w_qkv_a.shape == (2176, 4096) and w_qkv_a.dtype == torch.uint8
    assert s_qkv_a.shape == (17, 32) and s_qkv_a.dtype == torch.float32
    full_dq = dequant128(w_qkv_a, s_qkv_a)
    assert torch.equal(full_dq[:1536], dequant128(q_a_w.view(torch.uint8), q_a_s))
    assert torch.equal(full_dq[1536:2112], dequant128(kv_a_w.view(torch.uint8), kv_a_s))
    assert torch.count_nonzero(full_dq[2112:]) == 0

    for heads in (64, 32):
        kv_b_w = (torch.randn((heads * 256, 512), generator=gen) * 0.5).to(torch.float8_e4m3fn)
        kv_b_s = (torch.rand((heads * 2, 4), generator=gen) * 0.1 + 0.01).float()
        w_uk, s_uk, w_uv, s_uv = pack_ling3_kv_b_fp8(kv_b_w, kv_b_s, heads=heads)
        assert w_uk.shape == (heads, 512, 128) and w_uk.dtype == torch.uint8
        assert s_uk.shape == (heads, 512, 2) and s_uk.dtype == torch.float32
        assert w_uv.shape == (heads, 128, 512) and w_uv.dtype == torch.uint8
        assert s_uv.shape == (heads, 128, 8) and s_uv.dtype == torch.float32

        kv_b_dq = dequant128(kv_b_w.view(torch.uint8), kv_b_s).reshape(heads, 256, 512)
        uk_dq = w_uk.view(torch.float8_e4m3fn).float() * s_uk.repeat_interleave(64, dim=-1)
        uv_dq = w_uv.view(torch.float8_e4m3fn).float() * s_uv.repeat_interleave(64, dim=-1)
        assert torch.equal(uk_dq, kv_b_dq[:, :128, :].transpose(-1, -2))
        assert torch.equal(uv_dq, kv_b_dq[:, 128:, :])


def test_delta_prefill_prepare_defaults_unchanged():
    """Ensure adding ``round_qk: bool = False`` leaves all legacy callers untouched."""
    source = ROOT / "b12x/sequence/_shared/delta_prefill/_cute_kernels.py"
    tree = ast.parse(source.read_text())
    prepare = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_PrepareKernel")
    init = next(n for n in prepare.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    defaults = dict(zip((a.arg for a in init.args.kwonlyargs), init.args.kw_defaults))
    assert ast.literal_eval(defaults["round_beta"]) is False
    assert ast.literal_eval(defaults["round_qk"]) is False
