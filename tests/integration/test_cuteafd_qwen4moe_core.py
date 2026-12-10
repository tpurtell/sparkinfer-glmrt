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
    for name in ("qwen4_shared", "qwen4moe_gdn_m65", "qwen4moe_gdn_w8_m64", "qwen4moe_expert_input_quant"):
        with pytest.raises(ValueError, match="no Qwen4 MoE nonexpert export"):
            compile_qwen4moe_core(name)
    with pytest.raises(ValueError, match="BF16"):
        qwen4_gdn.compile_qwen4_gdn_aot(g, max_rows=64, fp8_only="decode")
    with pytest.raises(ValueError, match="BF16"):
        qwen4_attention.compile_qwen4_attn_o_aot(g, max_rows=64, fp8=True)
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
    ops = ("qwen4moe_router_scores", "qwen4moe_hc_pre", "qwen4moe_shared", "qwen4moe_router_partials")
    subprocess.run([sys.executable, str(ROOT / "scripts/export_qwen4moe_core.py"),
                    "--arch", str(arch), "--output", str(tmp_path),
                    *(arg for name in ops for arg in ("--program", name))], check=True,
                   env={**os.environ, "PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": ""})
    router, hc_pre, shared, partials = (json.loads((tmp_path / f"{name}.json").read_text()) for name in ops)
    assert [p[0] for p in router["abi"]["pointers"]] == ["x", "w", "logits", "scratch"]
    assert router["abi"]["pointers"][2] == ["logits", "float32", "[rows,256]", "out"]
    assert router["geometry"]["splits"] == 4
    assert router["geometry"]["logits_rounding"] == "bf16_before_fp32_softmax"
    # Rows 4096: router partials 4 x 4096 x 256 F32; HC partials share u; shared adds logit + partials.
    assert router["scratch_bytes"] == {"scratch": 16_777_216}
    assert hc_pre["scratch_bytes"] == {"scratch": 139_493_376}
    assert shared["scratch_bytes"] == {"scratch": 96_550_912}
    # Stage 3: the same projection without FoldScores; its parts stay in the router's scratch.
    assert [p[0] for p in partials["abi"]["pointers"]] == ["x", "w", "scratch"]
    assert partials["abi"]["scalars"] == router["abi"]["scalars"] == [["rows", "int32"]]
    assert partials["geometry"]["splits"] == 4 and partials["scratch_bytes"] == router["scratch_bytes"]


@pytest.mark.parametrize("arch", (120, 121))
def test_add_post_norm_and_hc_normed_abi(tmp_path, arch):
    """#552 stage 3 (c1): the MoE output's add, post and norm in one program, then the site's rest."""
    ops = ("qwen4moe_add_post_norm", "qwen4moe_hc_normed", "qwen4moe_hc_post_pre")
    subprocess.run([sys.executable, str(ROOT / "scripts/export_qwen4moe_core.py"),
                    "--arch", str(arch), "--output", str(tmp_path),
                    *(arg for name in ops for arg in ("--program", name))], check=True,
                   env={**os.environ, "PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": ""})
    fused, normed, post_pre = (json.loads((tmp_path / f"{name}.json").read_text()) for name in ops)
    assert [p[0] for p in fused["abi"]["pointers"]] == ["a", "b", "residual", "inject", "norm", "out", "residual_out", "normed"]
    assert fused["abi"]["pointers"][7] == ["normed", "bfloat16", "[rows,4,2048]", "out"]
    assert fused.get("scratch_bytes", {}) in ({}, {"scratch": 0})
    assert [p[0] for p in normed["abi"]["pointers"]] == ["normed", "inject", "w_di", "w_up", "y", "scratch"]
    assert normed["scratch_bytes"] == post_pre["scratch_bytes"]
    assert fused["abi"]["scalars"] == normed["abi"]["scalars"] == [["rows", "int32"]]
