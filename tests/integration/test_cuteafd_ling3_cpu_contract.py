"""CPU-only contracts for Ling-3.2-flash (#503) KDA + Gated MLA AOT programs.

Validates geometries, frozen L1b (#514) defaults, fail-closed checks, native FP8
weight packing (`w_qkv_a [2176, 4096]` and `kv_b -> w_uk / w_uv`), scratch formulas
against `cuteafd-loader`, opt-in BMS inventory isolation, and zero regression to
existing `KDAGeometry` / `GLMFGeometry` contracts.
"""

from __future__ import annotations

import ast
import importlib.util
import math
import os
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


def _stub_compile_program(launch, *, name, operands, scalars, key, geometry=None, scratch=None,
                          doc="", version=1, validate_scalars=None):
    from b12x.integration.cuteafd._common import AotProgram

    return AotProgram(
        name=name,
        compiled=launch,
        operands=tuple(operands),
        scalars=tuple(scalars),
        geometry=dict(geometry or {}),
        scratch=dict(scratch or {}),
        doc=doc,
        validate_scalars=validate_scalars,
    )


def _abi_with_align(prog) -> tuple[list[tuple[str, str, str, str, int]], list[tuple[str, str]]]:
    pointers = [
        (o.name, str(o.dtype).removeprefix("torch."), o.shape, o.role, o.align)
        for o in prog.operands
    ]
    scalars = [(s.name, s.ctype) for s in prog.scalars]
    return pointers, scalars


def test_ling3_kda_exported_program_abi_pinned(monkeypatch):
    """Pin complete exported ABI (operand order, dtypes, shapes, roles, alignment, scalars) for Ling KDA."""
    from b12x.integration.cuteafd import glmf, kimi_split
    from b12x.integration.cuteafd._glmf_kernels import kda_replay_layout
    from b12x.integration.cuteafd.ling3_kda import (
        LING3_KDA,
        LING3_KDA_TP2,
        compile_ling3_kda_commit_aot,
        compile_ling3_kda_core_aot,
    )

    monkeypatch.setattr(kimi_split, "compile_program", _stub_compile_program)
    monkeypatch.setattr(glmf, "compile_program", _stub_compile_program)
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    for g in (LING3_KDA, LING3_KDA_TP2):
        h, d = g.kda_heads, g.kda_width
        for state_dtype in ("float32", "bfloat16"):
            for max_rows, decode, live_rows in (
                (64, True, False),
                (64, True, True),
                (128, True, False),
                (128, True, True),
                (4096, False, False),
            ):
                prog = compile_ling3_kda_core_aot(
                    g, max_rows=max_rows, decode=decode, state_dtype=state_dtype, live_rows=live_rows
                )
                replay_rows = max(64, max_rows) if decode else 64
                replay_elems = kda_replay_layout(h, 3 * d, replay_rows)[2] // 4
                expected_ptrs = [
                    ("q", "bfloat16", f"[rows,{d}]", "in", 16),
                    ("k", "bfloat16", f"[rows,{d}]", "in", 16),
                    ("v", "bfloat16", f"[rows,{d}]", "in", 16),
                    ("decay", "bfloat16", f"[rows,{d}]", "in", 16),
                    ("gate", "bfloat16", f"[rows,{d}]", "in", 16),
                    ("beta", "bfloat16", f"[rows,{h}]", "in", 16),
                    ("conv_w", "float32", f"[{3 * d},4]", "in", 4),
                    ("a_log", "float32", f"[{h}]", "in", 4),
                    ("dt_bias", "float32", f"[{d}]", "in", 4),
                    ("o_norm", "bfloat16", "[128]", "in", 16),
                    ("conv_state", "bfloat16", f"[slots,3,{3 * d}]", "inout", 2),
                    ("state", state_dtype, f"[slots,{h},128,128]", "inout", 16),
                    ("slots", "int32", "[rows]", "in", 4),
                    ("seq_first", "int32", "[rows]", "in", 4),
                    ("out", "bfloat16", f"[rows,{d}]", "out", 16),
                    ("replay", "float32", f"[{replay_elems}]", "inout", 16),
                    ("scratch", "uint8", "[projected_kda_scratch_bytes]", "scratch", 16),
                ]
                if live_rows:
                    expected_ptrs.append(("live_rows_ptr", "int32", "[1]", "in", 4))
                ptrs, scalars = _abi_with_align(prog)
                assert ptrs == expected_ptrs, (g, state_dtype, max_rows, decode, live_rows)
                assert scalars == [("rows", "int32"), ("spec", "int32")]
                assert prog.geometry["family"] == "ling3"
                assert prog.geometry["kda_beta"] == "f32"
                assert prog.geometry["kda_qk_round"] == "bf16"
                assert prog.geometry["kda_gate"] == "lower_bound"
                assert prog.geometry["kda_onorm_eps"] == 1.0e-6
                assert prog.geometry["kda_onorm_gate"] == "sigmoid"

            for replay_rows in (64, 128):
                cprog = compile_ling3_kda_commit_aot(g, state_dtype=state_dtype, replay_rows=replay_rows)
                replay_elems = kda_replay_layout(h, 3 * d, replay_rows)[2] // 4
                ptrs, scalars = _abi_with_align(cprog)
                assert ptrs == [
                    ("state", state_dtype, f"[layers,slots,{h},128,128]", "inout", 16),
                    ("conv_state", "bfloat16", f"[layers,slots,3,{3 * d}]", "inout", 2),
                    ("replay", "float32", f"[layers,{replay_elems}]", "in", 16),
                    ("tables", "int32", "[3,sequences]", "in", 4),
                ]
                assert scalars == [("sequences", "int32"), ("layers", "int32"), ("slots", "int32")]


def test_ling3_kda_chunked_all_rows_prefill_is_opt_in_and_attested(monkeypatch):
    """#1023: ``chunked_all_rows`` gives the Ling prefill core one recurrence route at every
    unit size. It keeps the ABI, attests ``exact_row_cap``, extends only its own key, and
    leaves the default inventory (and every other family's ``_Kda``) unchanged."""
    from b12x.integration.cuteafd import glmf, kimi_split
    from b12x.integration.cuteafd.ling3_kda import (
        LING3_KDA,
        LING3_KDA_TP2,
        compile_ling3_kda_core_aot,
        ling3_kda_program_inventory,
    )

    keys = []

    def stub(launch, *, name, operands, scalars, key, geometry=None, scratch=None, doc="", version=1,
             validate_scalars=None):
        prog = _stub_compile_program(launch, name=name, operands=operands, scalars=scalars, key=key,
                                     geometry=geometry, scratch=scratch, doc=doc, version=version,
                                     validate_scalars=validate_scalars)
        keys.append(key)
        return prog

    monkeypatch.setattr(kimi_split, "compile_program", stub)
    monkeypatch.setattr(glmf, "compile_program", stub)
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    for g in (LING3_KDA, LING3_KDA_TP2):
        for state_dtype in ("float32", "bfloat16"):
            base = compile_ling3_kda_core_aot(g, max_rows=4096, decode=False, state_dtype=state_dtype)
            fixed = compile_ling3_kda_core_aot(g, max_rows=4096, decode=False, state_dtype=state_dtype,
                                               chunked_all_rows=True)
            base_key, fixed_key = keys[-2:]
            assert fixed.name == base.name == "ling3_kda_core"
            assert _abi_with_align(fixed) == _abi_with_align(base)
            assert fixed.scratch.keys() == base.scratch.keys()
            assert all(fixed.scratch[k](r) == base.scratch[k](r) for k in base.scratch for r in (1, 44, 4096))
            assert "exact_row_cap" not in base.geometry and "chunked_all_rows" not in base.geometry
            assert fixed.geometry["exact_row_cap"] == 4096 and fixed.geometry["chunked_all_rows"] is True
            assert {k: v for k, v in fixed.geometry.items() if k not in ("exact_row_cap", "chunked_all_rows")} \
                == base.geometry
            assert fixed_key == base_key + (("chunked_all_rows",),)
        # Decode cores keep the token-sequential recurrence (replay records for verify).
        with pytest.raises(ValueError, match="chunked_all_rows"):
            compile_ling3_kda_core_aot(g, max_rows=64, decode=True, chunked_all_rows=True)

    # The default inventory is unchanged; the opt-in reaches only the prefill cores.
    for tp in (1, 2):
        default = ling3_kda_program_inventory(tp=tp)
        fixed = ling3_kda_program_inventory(tp=tp, prefill_chunked_all_rows=True)
        assert default.keys() == fixed.keys()
        for name, (cap, factory) in fixed.items():
            assert default[name][0] == cap
            expect = cap == 4096 and "_kda_core_" in name
            assert factory.keywords.get("chunked_all_rows", False) is expect, name
            assert default[name][1].keywords.get("chunked_all_rows", False) is False, name


def test_ling3_mla_exported_program_abi_and_validate_scalars_pinned(monkeypatch):
    """Pin complete exported ABI for every Ling Gated MLA program AND validate_scalars contracts."""
    from b12x.integration.cuteafd import ling3_mla, mla_bms
    from b12x.integration.cuteafd.ling3_mla import (
        LING3_MLA,
        LING3_MLA_ALL_KV_FORMATS,
        LingMlaGeometry,
        compile_ling3_dense_mla_aot,
        compile_ling3_mla_bms_latent_aot,
        compile_ling3_mla_bms_open_write_aot,
        compile_ling3_mla_bms_seal_aot,
        compile_ling3_mla_bms_seal_from_launch_rows_aot,
        compile_ling3_mla_gate_uv_fp8_aot,
        compile_ling3_mla_q_absorb_fp8_aot,
        compile_ling3_mla_rank_norm_pack_aot,
        compile_ling3_mla_uv_fp8_aot,
        make_ling3_dense_mla_scalar_validator,
    )

    monkeypatch.setattr(ling3_mla, "compile_program", _stub_compile_program)
    monkeypatch.setattr(mla_bms, "compile_program", _stub_compile_program)

    def _expected_kv_operand(g: LingMlaGeometry, role: str) -> tuple[str, str, str, str, int]:
        if g.is_bms:
            return ("kv_cache", "uint8", f"[pages,{g.page_stride_bytes}]", role, 16)
        if g.kv_cache == "bf16":
            return ("kv_cache", "bfloat16", "[pages,64,576]", role, 16)
        return ("kv_cache", "uint8", f"[pages,64,{g.record_bytes}]", role, 16)

    yarn_1m_mscale = 0.1 * math.log(4.0) + 1.0
    bad_mscales = (
        float("nan"),
        float("inf"),
        float("-inf"),
        0.0,
        -0.0,
        -1.0,
        -0.25,
        1e39,   # finite float64, overflows to +inf in float32
        1e-46,  # positive float64, flushes to 0.0 in float32
        True,
        False,
        "1.0",
        None,
    )

    def _check_rope_validator_2(prog):
        v = prog.validate_scalars
        assert v is not None
        v((0, 1.0))
        v((8, 1.0))
        v((8, 1))
        v((8, yarn_1m_mscale))
        for bad in bad_mscales:
            with pytest.raises(ValueError, match="rope_mscale"):
                v((8, bad))
        for bad_rows in (-1, True, False, 1.5):
            with pytest.raises(ValueError, match="rows"):
                v((bad_rows, 1.0))
        for bad_arity in ((8,), (8, 1.0, 2.0)):
            with pytest.raises(ValueError):
                v(bad_arity)

    # 0. Non-Ling mla_bms.py writer contract stays 100% untouched (2 scalars, no rope_mscale).
    assert [(s.name, s.ctype) for s in mla_bms.mla_bms_writer_scalars()] == [
        ("staging_slot_stride", "int64"),
        ("launch_rows_stride", "int64"),
    ]
    mla_bms.validate_mla_bms_writer_scalars((8, 0, 0))
    mla_bms.validate_mla_bms_writer_scalars((8, 64 * 512, 512))
    with pytest.raises(ValueError):
        mla_bms.validate_mla_bms_writer_scalars((8, 512, 0))

    # 1. rank_norm_pack across all 8 KV formats (+ live_rows + rope_mscale/BMS validate_scalars).
    for fmt in LING3_MLA_ALL_KV_FORMATS:
        g = LingMlaGeometry(kv_cache=fmt)
        for live_rows in (False, True):
            prog = compile_ling3_mla_rank_norm_pack_aot(g, live_rows=live_rows)
            expected_ptrs = [
                ("qkv_a", "bfloat16", "[rows,2176]", "in", 16),
                ("q_norm", "bfloat16", "[1536]", "in", 16),
                ("kv_norm", "bfloat16", "[512]", "in", 16),
                ("slots", "int64", "[rows]", "in", 8),
                ("positions", "int64", "[rows,3]", "in", 8),
                ("inv_freq", "float32", "[32]", "in", 4),
                ("q_resid", "bfloat16", "[rows,1536]", "out", 16),
                _expected_kv_operand(g, "inout"),
            ]
            if g.is_bms:
                expected_ptrs.extend([
                    ("staging", "bfloat16", "[staging_slots,64,512]", "inout", 16),
                    ("staging_slots", "int32", "[rows]", "in", 4),
                    ("launch_rows", "bfloat16", "[rows,512]", "out", 16),
                ])
            if live_rows:
                expected_ptrs.append(("live_rows_ptr", "int32", "[1]", "in", 4))
            ptrs, scalars = _abi_with_align(prog)
            assert ptrs == expected_ptrs, (fmt, live_rows)
            assert prog.geometry["rope_mscale"] == "runtime_float32"
            if g.is_bms:
                assert scalars == [
                    ("rows", "int32"),
                    ("staging_slot_stride", "int64"),
                    ("launch_rows_stride", "int64"),
                    ("rope_mscale", "float32"),
                ]
                assert prog.validate_scalars is not None
                prog.validate_scalars((0, 0, 0, 1.0))
                prog.validate_scalars((8, 0, 0, 1.0))
                prog.validate_scalars((8, 64 * 512, 512, yarn_1m_mscale))
                with pytest.raises(ValueError):
                    prog.validate_scalars((8, 512, 0, 1.0))
                with pytest.raises(ValueError):
                    prog.validate_scalars((8, 64 * 512, 256, 1.0))
                for bad in bad_mscales:
                    with pytest.raises(ValueError, match="rope_mscale"):
                        prog.validate_scalars((8, 0, 0, bad))
                for bad_rows in (-1, True, False, 1.5):
                    with pytest.raises(ValueError, match="rows"):
                        prog.validate_scalars((bad_rows, 0, 0, 1.0))
                for bad_arity in ((8, 0, 0), (8, 0, 0, 1.0, 2.0)):
                    with pytest.raises(ValueError):
                        prog.validate_scalars(bad_arity)
            else:
                assert scalars == [("rows", "int32"), ("rope_mscale", "float32")]
                _check_rope_validator_2(prog)

    # 2. Split BMS latent pre-pass + open_write / seal / seal_from_launch_rows.
    for live_rows in (False, True):
        prog = compile_ling3_mla_bms_latent_aot(LING3_MLA, live_rows=live_rows)
        expected_ptrs = [
            ("qkv_a", "bfloat16", "[rows,2176]", "in", 16),
            ("q_norm", "bfloat16", "[1536]", "in", 16),
            ("kv_norm", "bfloat16", "[512]", "in", 16),
            ("positions", "int64", "[rows,3]", "in", 8),
            ("inv_freq", "float32", "[32]", "in", 4),
            ("q_resid", "bfloat16", "[rows,1536]", "out", 16),
            ("latent", "bfloat16", "[rows,512]", "out", 16),
            ("rope", "bfloat16", "[rows,64]", "out", 16),
        ]
        if live_rows:
            expected_ptrs.append(("live_rows_ptr", "int32", "[1]", "in", 4))
        ptrs, scalars = _abi_with_align(prog)
        assert ptrs == expected_ptrs
        assert scalars == [("rows", "int32"), ("rope_mscale", "float32")]
        assert prog.geometry["rope_mscale"] == "runtime_float32"
        _check_rope_validator_2(prog)

    for bms_fmt in ("i4m:bf16", "i4m:i8"):
        g = LingMlaGeometry(kv_cache=bms_fmt)
        ow = compile_ling3_mla_bms_open_write_aot(g)
        ptrs, scalars = _abi_with_align(ow)
        assert ptrs == [
            ("latent", "bfloat16", "[rows,512]", "in", 16),
            ("rope", "bfloat16", "[rows,64]", "in", 16),
            ("cache", "uint8", f"[pages,{g.page_stride_bytes}]", "inout", 16),
            ("staging", "bfloat16", "[staging_slots,64,512]", "inout", 16),
            ("physical_slots", "int64", "[rows]", "in", 8),
            ("staging_slots", "int32", "[rows]", "in", 4),
        ]
        assert scalars == [("staging_slot_stride", "int64"), ("num_pages", "int64"), ("rows", "int32")]
        assert ow.validate_scalars is not None
        ow.validate_scalars((64 * 512, 16, 8))
        with pytest.raises(ValueError):
            ow.validate_scalars((512, 16, 8))

        seal = compile_ling3_mla_bms_seal_aot(g)
        ptrs, scalars = _abi_with_align(seal)
        assert ptrs == [
            ("staging", "bfloat16", "[staging_slots,64,512]", "in", 16),
            ("cache", "uint8", f"[pages,{g.page_stride_bytes}]", "inout", 16),
            ("source_slots", "int32", "[count]", "in", 4),
            ("page_ids", "int32", "[count]", "in", 4),
        ]
        assert scalars == [("staging_slot_stride", "int64"), ("num_pages", "int64"), ("count", "int32")]
        assert seal.validate_scalars is not None
        seal.validate_scalars((64 * 512, 16, 2))
        with pytest.raises(ValueError):
            seal.validate_scalars((0, 16, 2))

        seal_from = compile_ling3_mla_bms_seal_from_launch_rows_aot(g)
        ptrs, scalars = _abi_with_align(seal_from)
        assert ptrs == [
            ("launch_rows", "bfloat16", "[rows,512]", "in", 16),
            ("cache", "uint8", f"[pages,{g.page_stride_bytes}]", "inout", 16),
            ("token_starts", "int32", "[count]", "in", 4),
            ("page_ids", "int32", "[count]", "in", 4),
        ]
        assert scalars == [("num_pages", "int64"), ("count", "int32")]
        assert seal_from.validate_scalars is not None
        seal_from.validate_scalars((16, 2))
        with pytest.raises(ValueError):
            seal_from.validate_scalars((-1, 2))

    # 3. Native FP8 q_absorb, uv, and fused gate_uv (64H and 32H, decode/live/prefill).
    for heads in (64, 32):
        g = LingMlaGeometry(heads=heads, kv_cache="fp8")
        for mode, live_rows in (("decode", False), ("decode", True), ("prefill", False)):
            qa = compile_ling3_mla_q_absorb_fp8_aot(g, mode=mode, live_rows=live_rows)
            expected_qa = [
                ("q_raw", "bfloat16", f"[rows,{heads},192]", "in", 16),
                ("w_uk", "uint8", f"[{heads},512,128]", "in", 16),
                ("s_uk", "float32", f"[{heads},512,2]", "in", 4),
                ("positions", "int64", "[rows,3]", "in", 8),
                ("inv_freq", "float32", "[32]", "in", 4),
                ("query", "bfloat16", f"[rows,{heads},576]", "out", 16),
            ]
            if live_rows:
                expected_qa.append(("live_rows_ptr", "int32", "[1]", "in", 4))
            assert _abi_with_align(qa) == (expected_qa, [("rows", "int32"), ("rope_mscale", "float32")])
            assert qa.geometry["rope_mscale"] == "runtime_float32"
            _check_rope_validator_2(qa)

            uv = compile_ling3_mla_uv_fp8_aot(g, mode=mode, live_rows=live_rows)
            expected_uv = [
                ("attn", "bfloat16", f"[rows,{heads},512]", "in", 16),
                ("w_uv", "uint8", f"[{heads},128,512]", "in", 16),
                ("s_uv", "float32", f"[{heads},128,8]", "in", 4),
                ("out", "bfloat16", f"[rows,{heads},128]", "out", 16),
            ]
            if live_rows:
                expected_uv.append(("live_rows_ptr", "int32", "[1]", "in", 4))
            assert _abi_with_align(uv) == (expected_uv, [("rows", "int32")])

            guv = compile_ling3_mla_gate_uv_fp8_aot(g, mode=mode, live_rows=live_rows)
            expected_guv = [
                ("attn", "bfloat16", f"[rows,{heads},512]", "in", 16),
                ("w_uv", "uint8", f"[{heads},128,512]", "in", 16),
                ("s_uv", "float32", f"[{heads},128,8]", "in", 4),
                ("g_logits", "bfloat16", f"[rows,{heads}]", "in", 16),
                ("out", "bfloat16", f"[rows,{heads},128]", "out", 16),
            ]
            if live_rows:
                expected_guv.append(("live_rows_ptr", "int32", "[1]", "in", 4))
            assert _abi_with_align(guv) == (expected_guv, [("rows", "int32")])

    # 4. Dense MLA decode & extend across ALL 8 KV formats + strict active_splits validate_scalars!
    expected_dense_scalars = [
        ("rows", "int32"),
        ("batch", "int32"),
        ("page_table_width", "int64"),
        ("active_splits", "int32"),
    ]
    for fmt in LING3_MLA_ALL_KV_FORMATS:
        g = LingMlaGeometry(heads=64, kv_cache=fmt)
        # Decode (m64 + live_rows=True; plus m128 for non-BMS)
        dec_cases = [(64, False), (64, True)] + ([] if g.is_bms else [(128, False), (128, True)])
        for cap, live_rows in dec_cases:
            prog = compile_ling3_dense_mla_aot(g, max_rows=cap, max_context=1048576, mode="decode", live_rows=live_rows)
            expected_ptrs = [
                ("query", "bfloat16", "[rows,64,576]", "in", 16),
                _expected_kv_operand(g, "in"),
                ("page_table", "int32", "[batch,page_table_width]", "in", 4),
                ("cache_seqlens", "int32", "[batch]", "in", 4),
                ("cu_seqlens_q", "int32", "[batch+1]", "in", 4),
                ("attn", "bfloat16", "[rows,64,512]", "out", 16),
                ("lse", "float32", "[rows,64]", "out", 4),
                ("scratch", "uint8", "[attention_scratch_bytes]", "scratch", 16),
            ]
            if live_rows:
                expected_ptrs.append(("live_rows_ptr", "int32", "[1]", "in", 4))
            assert _abi_with_align(prog) == (expected_ptrs, expected_dense_scalars)
            num_splits = prog.geometry["num_splits"]
            assert num_splits == 16
            v = prog.validate_scalars
            assert v is not None
            v((0, 0, 0, 1))
            v((cap, 1, 16, 1))
            v((cap, 1, 16, num_splits))
            for bad_splits in (0, -1, num_splits + 1, 32, True, False):
                with pytest.raises(ValueError, match="active_splits"):
                    v((1, 1, 1, bad_splits))
            for bad_vals in ((-1, 1, 1, 1), (cap + 1, 1, 1, 1), (1, -1, 1, 1), (1, 1, -1, 1), (1, 1, 1)):
                with pytest.raises(ValueError):
                    v(bad_vals)

        # Extend (all 3 backend branches: bf16, fp8, int/bms) -> active_splits MUST be == 1!
        ext = compile_ling3_dense_mla_aot(g, max_rows=4096, max_context=1048576, mode="extend", live_rows=False)
        expected_ext_ptrs = [
            ("query", "bfloat16", "[rows,64,576]", "in", 16),
            _expected_kv_operand(g, "in"),
            ("page_table", "int32", "[batch,page_table_width]", "in", 4),
            ("cache_seqlens", "int32", "[batch]", "in", 4),
            ("cu_seqlens_q", "int32", "[batch+1]", "in", 4),
            ("attn", "bfloat16", "[rows,64,512]", "out", 16),
            ("lse", "float32", "[rows,64]", "out", 4),
            ("scratch", "uint8", "[attention_scratch_bytes]", "scratch", 16),
        ]
        assert _abi_with_align(ext) == (expected_ext_ptrs, expected_dense_scalars)
        assert ext.geometry["num_splits"] == 1
        ve = ext.validate_scalars
        assert ve is not None
        ve((0, 0, 0, 1))
        ve((4096, 1, 64, 1))
        for bad_splits in (0, -1, 2, 16, True, False):
            with pytest.raises(ValueError, match="active_splits"):
                ve((16, 1, 1, bad_splits))
        with pytest.raises(ValueError, match="rows"):
            ve((4097, 1, 1, 1))

    # Decode with small max_context (num_splits == 2) rejects active_splits == 3!
    small_dec = compile_ling3_dense_mla_aot(LING3_MLA, max_rows=64, max_context=128, mode="decode")
    assert small_dec.geometry["num_splits"] == 2
    small_dec.validate_scalars((4, 1, 2, 1))
    small_dec.validate_scalars((4, 1, 2, 2))
    with pytest.raises(ValueError, match="active_splits"):
        small_dec.validate_scalars((4, 1, 2, 3))

    # Direct validator constructor fail-closed checks.
    with pytest.raises(ValueError):
        make_ling3_dense_mla_scalar_validator(mode="bad", num_splits=1, max_rows=64)
    with pytest.raises(ValueError):
        make_ling3_dense_mla_scalar_validator(mode="decode", num_splits=0, max_rows=64)


def test_ling3_positions_3t_to_rows3_contract_cpu():
    """Verify explicit [3, T] -> [rows, 3] Int64 transpose (including negative H/W min=-3)."""
    # Always verify the transpose contract on CPU, and when CUTEAFD_REPO_DIR (or sibling checkout)
    # is available, cross-check directly against frozen python/reference/families/ling3/model.py!
    candidates: list[Path] = []
    env_dir = os.environ.get("CUTEAFD_REPO_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend([
        Path("/cuteafd"),
        Path("/home/tj/Developer/cuteafd/peerswarm.state/peers/agy/main"),
        ROOT.parent / "cuteafd",
    ])
    ref_dir = next((p / "python/reference" for p in candidates if (p / "python/reference/families/ling3/model.py").is_file()), None)
    if ref_dir is not None:
        if str(ref_dir) not in sys.path:
            sys.path.insert(0, str(ref_dir))
        from families.ling3 import model as ling3_ref

        # 1 image (16x16 grid with merge=2 -> 8x8=64 vision tokens, centred H/W min == -3) + 32 text tokens = 96.
        token_types = [1] * 64 + [0] * 32
        pos_3t = ling3_ref.vllm_mrope_positions(token_types, image_grids=[(1, 16, 16)])
        assert pos_3t.shape == (3, 96) and pos_3t.dtype == torch.int64
        assert int(pos_3t.min()) == -3
    else:
        t = torch.arange(96, dtype=torch.int64)
        h = t - 3
        w = t - 3
        pos_3t = torch.stack((t, h, w), dim=0)
        assert pos_3t.shape == (3, 96) and int(pos_3t.min()) == -3

    pos_r3 = pos_3t.transpose(0, 1).contiguous()
    assert pos_r3.shape == (96, 3)
    assert pos_r3.dtype == torch.int64
    assert pos_r3.is_contiguous()
    assert int(pos_r3.min()) == -3
    assert torch.equal(pos_r3[:, 0], pos_3t[0])
    assert torch.equal(pos_r3[:, 1], pos_3t[1])
    assert torch.equal(pos_r3[:, 2], pos_3t[2])
