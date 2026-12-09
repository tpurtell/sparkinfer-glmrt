"""CPU-only geometry and real CuTe export contracts for the official Qwen4 MoE core."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]


def test_checkpoint_family_and_unsupported_programs():
    from b12x.integration.cuteafd._common import QWEN4_MOE as g, QWEN38_FLASH_NEXT
    from b12x.integration.cuteafd import qwen4, qwen4_attention, qwen4_gdn
    from b12x.integration.cuteafd.qwen4moe_core import compile_qwen4moe_core, program_inventory

    assert (g.hc_width, g.hc_lowrank, g.gdn_in_width, g.attn_in_width) == (8192, 256, 12352, 9856)
    assert (g.ple_row_dim, g.ple_state_rows, qwen4._shared_rows(g)) == (128, 9, 1025)
    assert qwen4._shared_rows(QWEN38_FLASH_NEXT) == 1296
    assert all(name.startswith("qwen4moe_") for name in program_inventory())
    for name in ("qwen4_shared", "qwen4moe_gdn_m65", "qwen4moe_gdn_w8_m65", "qwen4moe_head_fp8_m128",
                 "qwen4moe_expert_input_quant"):
        with pytest.raises(ValueError, match="no Qwen4 MoE nonexpert export"):
            compile_qwen4moe_core(name)
    # FP8 copies made at load are FP8-only programs: never the dual BF16 + E4M3 operand layout.
    with pytest.raises(ValueError, match="BF16 or FP8-only"):
        qwen4_gdn.compile_qwen4_gdn_aot(g, max_rows=64, fp8=True)
    with pytest.raises(ValueError, match="BF16 or FP8-only"):
        qwen4_attention.compile_qwen4_attn_o_aot(g, max_rows=64, fp8=True)
    with pytest.raises(ValueError, match="BF16 or FP8-only"):
        qwen4_attention.compile_qwen4_attn_projection_aot(g, max_rows=64, fp8=True)
    # One FP8 part needs an FP8-only program; the part names are closed.
    with pytest.raises(ValueError, match="fp8_parts selects"):
        qwen4_gdn.compile_qwen4_gdn_aot(g, max_rows=64, fp8_parts="in")
    for parts in ("both ", "gate", "", None):
        with pytest.raises(ValueError, match="w8_parts must be one of"):
            qwen4_gdn.compile_qwen4_gdn_aot(g, max_rows=64, fp8_only="decode", fp8_parts=parts)
    with pytest.raises(ValueError, match="fp8_only must be"):
        qwen4_gdn.compile_qwen4_gdn_aot(g, max_rows=64, fp8_only="verify")
    # Prefill capacities have no live-rows twin, FP8-only ones included.
    for name in ("qwen4moe_gdn_w8_m4096", "qwen4moe_gdn_w8in_m4096", "qwen4moe_gdn_w8out_m4096",
                 "qwen4moe_attn_projection_w8_m4096", "qwen4moe_attn_o_w8_m4096"):
        with pytest.raises(ValueError, match="live_rows"):
            compile_qwen4moe_core(name, live_rows=True)
    with pytest.raises(ValueError, match="E4M3"):
        qwen4.compile_qwen4_ple_aot(g, fp8=False)


@pytest.mark.parametrize("arch", (120, 121))
def test_exact_gate_up_tail_and_gdn_replay_abi(tmp_path, arch):
    ops = ("qwen4moe_shared", "qwen4moe_gdn_m64", "qwen4moe_attn_post_kv_fp8")
    subprocess.run([sys.executable, str(ROOT / "scripts/export_qwen4moe_core.py"),
                    "--arch", str(arch), "--output", str(tmp_path),
                    *(arg for name in ops for arg in ("--program", name))], check=True,
                   env={**os.environ, "PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": ""})
    shared, gdn, post = (json.loads((tmp_path / f"{name}.json").read_text()) for name in ops)
    assert shared["geometry"] == {"hidden": 2048, "inter": 512, "rows": 1025}
    assert shared["abi"]["pointers"][1] == ["w_gate_up", "bfloat16", "[1025,2048]", "in"]
    assert gdn["abi"]["pointers"][1] == ["w_in", "bfloat16", "[12352,2048]", "in"]
    assert gdn["abi"]["scalars"] == [["rows", "int32"], ["spec", "int32"]]
    assert (gdn["geometry"]["replay_rows"], gdn["geometry"]["replay_bytes"]) == (64, 2_637_824)
    assert (post["geometry"]["heads"], post["geometry"]["kv_heads"], post["geometry"]["record_bytes"]) == (16, 2, 1040)
    for name, record in zip(ops, (shared, gdn, post), strict=True):
        assert record["arch"] == arch and record["name"] == name
        assert record["host_machine"] == ("x86_64" if arch == 120 else "aarch64")
        assert int.from_bytes((tmp_path / f"{name}.o").read_bytes()[18:20], "little") == (62 if arch == 120 else 183)
        assert record["header"]["argument_count"] == len(record["abi"]["pointers"]) + len(record["abi"]["scalars"]) + 1


@pytest.mark.parametrize("arch", (120, 121))
def test_split_k_router_scratch_abi_and_workspace_scratch(tmp_path, arch):
    """#552 stage 2: the split-K router takes the step scratch; HC and shared scratch hold their partials."""
    ops = ("qwen4moe_router_scores", "qwen4moe_hc_pre", "qwen4moe_shared")
    subprocess.run([sys.executable, str(ROOT / "scripts/export_qwen4moe_core.py"),
                    "--arch", str(arch), "--output", str(tmp_path),
                    *(arg for name in ops for arg in ("--program", name))], check=True,
                   env={**os.environ, "PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": ""})
    router, hc_pre, shared = (json.loads((tmp_path / f"{name}.json").read_text()) for name in ops)
    assert [p[0] for p in router["abi"]["pointers"]] == ["x", "w", "logits", "scratch"]
    assert router["abi"]["pointers"][2] == ["logits", "float32", "[rows,256]", "out"]
    assert router["geometry"]["splits"] == 4
    assert router["geometry"]["logits_rounding"] == "bf16_before_fp32_softmax"
    # Rows 4096: router partials 4 x 4096 x 256 F32; HC partials share u; shared adds logit + partials.
    assert router["scratch_bytes"] == {"scratch": 16_777_216}
    assert hc_pre["scratch_bytes"] == {"scratch": 139_493_376}
    assert shared["scratch_bytes"] == {"scratch": 96_550_912}


FP8_PROGRAMS = {
    "qwen4moe_head_fp8",
    *(f"qwen4moe_{stem}_m{cap}" for stem in ("gdn_w8", "gdn_w8in", "gdn_w8out", "attn_projection_w8", "attn_o_w8")
      for cap in (64, 128, 4096)),
}


def test_fp8_load_programs_join_every_inventory_once():
    """The FP8-at-load group: 16 programs (5 projection stems x 3 capacities + the head), in the
    base inventory and so in the BMS and RHT_128 ones; nothing else changed size."""
    from b12x.integration.cuteafd import qwen4moe_core as core

    assert len(FP8_PROGRAMS) == 16
    base = core.program_inventory()
    bms = core.program_inventory(include_bms=True)
    rht = core.program_inventory(include_bms=True, include_rht128=True)
    assert (len(base), len(bms), len(rht)) == (62, 72, 78)
    assert FP8_PROGRAMS <= base.keys() and base.keys() <= bms.keys() <= rht.keys()
    assert len(base.keys() - FP8_PROGRAMS) == 46
    assert set(core.FP8_CORE_STEMS) == {"gdn_w8", "gdn_w8in", "gdn_w8out", "attn_projection_w8", "attn_o_w8"}
    caps = {name: cap for name, (cap, _) in base.items() if name in FP8_PROGRAMS}
    assert caps.pop("qwen4moe_head_fp8") == 64
    assert caps == {name: int(name.rsplit("_m", 1)[1]) for name in caps}


def test_fp8_decode_projections_cover_their_whole_capacity():
    """Qwen4 MoE FP8-only decode projections run the FP8 GEMV to the program capacity (m128 too),
    so no decode width crosses to the W8A16 GEMM's K order; Flash Next keeps the 64-row GEMV."""
    from b12x.integration.cuteafd._common import QWEN38_FLASH_NEXT, QWEN4_MOE
    from b12x.integration.cuteafd import qwen4_attention as attn, qwen4_gdn as gdn

    for g, cap, rows in ((QWEN4_MOE, 64, 64), (QWEN4_MOE, 128, 128), (QWEN38_FLASH_NEXT, 64, 64),
                         (QWEN38_FLASH_NEXT, 128, 64)):
        parts = ("both", "in", "out") if g is QWEN4_MOE else ("both",)
        for part in parts:
            decode_cls = gdn._W8_LAUNCH[part][0]()
            layer = decode_cls(g, cap, w8="decode", decode=True, w8_parts=part)
            assert layer.fp8_decode_rows == rows, (g, cap, part)
            fp8 = [proj for proj, side in ((layer.in_proj, "in"), (layer.o_proj, "out")) if part in ("both", side)]
            assert fp8 and all(proj.max_gemv_rows == rows for proj in fp8), (g, cap, part)
        for launch in (attn._AttentionProjectionW8Decode(g, cap, False), attn._AttnOW8Decode(g, cap, False)):
            proj = getattr(launch, "proj", None) or launch.o_proj
            assert launch.fp8_decode_rows == rows and proj.max_gemv_rows == rows, (g, cap, type(launch))


def _export(tmp_path, arch, ops):
    subprocess.run([sys.executable, str(ROOT / "scripts/export_qwen4moe_core.py"),
                    "--arch", str(arch), "--output", str(tmp_path),
                    *(arg for name in ops for arg in ("--program", name))], check=True,
                   env={**os.environ, "PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": ""})
    return [json.loads((tmp_path / f"{name}.json").read_text()) for name in ops]


@pytest.mark.parametrize("arch", (120, 121))
def test_fp8_load_program_abi_and_scratch(tmp_path, arch):
    """Offline export of the FP8-at-load programs: E4M3 operands with the checkpoint's 128x128
    FP32 block-scale grid where the BF16 weight was, the BF16 part kept in a mixed GDN, the BF16
    programs' scalars (plus fp8_rows in prefill) and scratch (plus W8A8 quantized rows)."""
    ops = ("qwen4moe_gdn_m4096", "qwen4moe_gdn_w8_m4096", "qwen4moe_gdn_w8in_m4096", "qwen4moe_gdn_w8out_m4096",
           "qwen4moe_gdn_w8in_m128", "qwen4moe_gdn_w8out_m64", "qwen4moe_attn_projection_w8_m128",
           "qwen4moe_attn_o_w8_m4096", "qwen4moe_head_fp8")
    gdn_bf16, gdn_w8, gdn_in, gdn_out, gdn_in128, gdn_out64, proj128, o4096, head = _export(tmp_path, arch, ops)
    for name, record in zip(ops, (gdn_bf16, gdn_w8, gdn_in, gdn_out, gdn_in128, gdn_out64, proj128, o4096, head),
                            strict=True):
        assert record["arch"] == arch and record["name"] == name
        assert record["host_machine"] == ("x86_64" if arch == 120 else "aarch64")
        assert record["header"]["argument_count"] == len(record["abi"]["pointers"]) + len(record["abi"]["scalars"]) + 1

    def ptrs(record):
        return {p[0]: p[1:] for p in record["abi"]["pointers"]}

    w_in8 = ["float8_e4m3fn", "[12352,2048]", "in"]
    w_in_s = ["float32", "[97,16]", "in"]  # ceil(12352/128) = 97 row blocks: a half block at the tail
    w_out8 = ["float8_e4m3fn", "[2048,4096]", "in"]
    w_out_s = ["float32", "[16,32]", "in"]
    bf16 = ptrs(gdn_bf16)
    for record, fp8_in, fp8_out in ((gdn_w8, True, True), (gdn_in, True, False), (gdn_out, False, True),
                                    (gdn_in128, True, False), (gdn_out64, False, True)):
        p = ptrs(record)
        assert (p.get("w_in_fp8"), p.get("w_in_scale")) == ((w_in8, w_in_s) if fp8_in else (None, None))
        assert (p.get("w_out_fp8"), p.get("w_out_scale")) == ((w_out8, w_out_s) if fp8_out else (None, None))
        assert p.get("w_in") == (None if fp8_in else bf16["w_in"])
        assert p.get("w_out") == (None if fp8_out else bf16["w_out"])
        for shared in ("x", "conv_w", "a_log", "dt_bias", "norm_w", "conv_state", "state", "slots", "seq_first",
                       "out", "scratch"):
            assert p[shared] == bf16[shared], (record["name"], shared)
        assert record["geometry"]["fp8_weights"] == {(True, True): "only", (True, False): "in",
                                                     (False, True): "out"}[fp8_in, fp8_out]
    for record in (gdn_w8, gdn_in, gdn_out):
        assert record["abi"]["scalars"] == [["rows", "int32"], ["fp8_rows", "int32"]]
        assert "replay" not in ptrs(record) and record["geometry"]["fp8_gemv_rows"] == 0
    for record, cap in ((gdn_in128, 128), (gdn_out64, 64)):
        assert record["abi"]["scalars"] == [["rows", "int32"], ["spec", "int32"]]
        assert record["geometry"]["fp8_gemv_rows"] == cap and record["geometry"]["replay_rows"] == cap
    # Prefill scratch: the BF16 layout, plus W8A8 quantized rows only where an FP8 GEMM can take
    # them (out_proj; the 12352-row in_proj is not whole 128-row blocks and runs W8A16 only).
    base = gdn_bf16["scratch_bytes"]["scratch"]
    assert gdn_in["scratch_bytes"]["scratch"] == base
    assert gdn_w8["scratch_bytes"]["scratch"] == gdn_out["scratch_bytes"]["scratch"] > base
    assert ptrs(proj128) == {"x": ["bfloat16", "[rows,2048]", "in"], "w_in_fp8": ["float8_e4m3fn", "[9856,2048]", "in"],
                             "w_in_scale": ["float32", "[77,16]", "in"],
                             "scratch": ["uint8", "[attn_producer_scratch_bytes]", "scratch"]}
    assert proj128["abi"]["scalars"] == [["rows", "int32"]]
    o = ptrs(o4096)
    assert (o["w_o_fp8"], o["w_o_scale"]) == (["float8_e4m3fn", "[2048,4096]", "in"], ["float32", "[16,32]", "in"])
    assert "w_o" not in o and o4096["abi"]["scalars"] == [["rows", "int32"], ["fp8_rows", "int32"]]
    assert ptrs(head) == {"x": ["bfloat16", "[rows,2048]", "in"], "w_fp8": ["float8_e4m3fn", "[248320,2048]", "in"],
                          "scale": ["float32", "[248320,16]", "in"], "logits": ["float32", "[rows,248320]", "out"]}
    assert head["geometry"]["max_rows"] == 64 and head["capacity_rows"] == 64
