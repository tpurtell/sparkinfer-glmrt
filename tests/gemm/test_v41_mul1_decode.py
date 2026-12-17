"""CPU and SM120 GPU tests for SM120 MUL1 dense decode (Duel #898-B winner, ABI v16, max_rows 1..128).

Covers all 28 V4.1 shapes (K=3/4/5/6, side=1/2, bf16/f32) plus Wave 2b/2c cross-family
rollout (K=6 & K=8, side=1 & side=2 raw_f32 pre-egress for TP2 F32 all-reduce).
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import require_b12x

pytest.importorskip("torch")
pytest.importorskip("cutlass")

ROOT = Path(__file__).resolve().parents[2]

# Representative cross-family dense MUL1 decode shapes from AUDIT_MATRIX.md (#912).
# (label, k, n, bits, side, output_dtype)
CROSS_FAMILY_DECODE_SHAPES = (
    # qwen4_moe (K6, all side=1)
    ("qwen4_head_k6_s1", 2048, 248320, 6, 1, "f32"),
    ("qwen4_qkv_k6_s1", 2048, 8192, 6, 1, "bf16"),
    ("qwen4_shdn_k6_s1", 512, 2048, 6, 1, "bf16"),
    # hy4_flash / ernie55_flash / glm5_flash / hy4 (K6 side=2 raw_f32 + hy4 K8 lm_head)
    ("hy4f_o_k6_s2_raw", 3072, 3072, 6, 2, "raw_f32"),
    ("glmf_o_k6_s2_raw", 4096, 4096, 6, 2, "raw_f32"),
    ("hy4_o_k6_s2_raw", 6144, 6144, 6, 2, "raw_f32"),
    ("hy4_head_k8_s1", 6144, 120832, 8, 1, "f32"),
    # ergo (K6 & K8 side=2 raw_f32 + lm_head)
    ("ergo_o_k6_s2_raw", 4096, 8192, 6, 2, "raw_f32"),
    ("ergo_o_k8_s2_raw", 4096, 8192, 8, 2, "raw_f32"),
    ("ergo_head_k6_s1", 8192, 262144, 6, 1, "f32"),
    ("ergo_head_k8_s1", 8192, 262144, 8, 1, "f32"),
)


def test_v41_mul1_decode_policy_table_and_scratch_formulas():
    from b12x.gemm.trellis_linear._v41_mul1_fused import (
        FusedMul1Decode,
        v41_fused_counter_ints,
        v41_fused_partial_floats,
        v41_fused_xrot_elems,
    )
    from b12x.integration.cuteafd.v41_mul1_decode import (
        ABI_VERSION,
        V41_MUL1_DECODE_MAX_ROWS,
        V41_MUL1_DECODE_POLICY,
        v41_mul1_decode_policy,
        v41_mul1_decode_scratch_bytes,
    )

    assert ABI_VERSION == 16
    assert V41_MUL1_DECODE_MAX_ROWS == 128
    assert len(V41_MUL1_DECODE_POLICY) == 28

    bf16_f32_keys = []
    for (k, n, bits, side, odt), policy in V41_MUL1_DECODE_POLICY.items():
        assert v41_mul1_decode_policy(k, n, bits, side, odt) == policy
        assert bits in (3, 4, 5, 6)
        assert side in (1, 2)
        assert odt in ("bf16", "f32")
        if policy.mma_mode == "bf16_f32":
            bf16_f32_keys.append((k, n, bits, side, odt))
        else:
            assert policy.mma_mode == "f16_f16_k128"

        for cap in (64, 128):
            core = FusedMul1Decode(
                k=k,
                n=n,
                bits=bits,
                sharded_side=side,
                output_dtype=odt,
                max_rows=cap,
                splits=policy.splits,
                k_granularity=policy.k_granularity,
                pre_rot_thresh=policy.pre_rot_thresh,
                par_red_thresh=policy.par_red_thresh,
                mma_mode=policy.mma_mode,
            )
            assert core.exact_row_cap == cap
            scratch = v41_mul1_decode_scratch_bytes(
                input_features=k,
                output_features=n,
                bits=bits,
                sharded_side=side,
                output_dtype=odt,
                max_rows=cap,
            )
            assert scratch == {
                "x_rot": v41_fused_xrot_elems(cap, k, policy.pre_rot_thresh) * 2,
                "partial": v41_fused_partial_floats(cap, n, policy.splits, 8, 8) * 4,
                "counters": v41_fused_counter_ints(n, policy.splits, 8, 8, 1) * 4,
            }
            if policy.splits > 1:
                assert scratch["counters"] == (n // 128) * 256
            else:
                assert scratch["counters"] == 4
                assert scratch["partial"] == 4

    assert bf16_f32_keys == [(5120, 129280, 6, 1, "f32")]

    # Sanity-check exact headline scratch footprints at cap=128
    head_128 = v41_mul1_decode_scratch_bytes(
        input_features=5120, output_features=129280, bits=6, sharded_side=1, output_dtype="f32", max_rows=128
    )
    assert head_128 == {"x_rot": 128 * 5120 * 2, "partial": 4, "counters": 4}
    head_tp2_128 = v41_mul1_decode_scratch_bytes(
        input_features=5120, output_features=64640, bits=6, sharded_side=1, output_dtype="f32", max_rows=128
    )
    assert head_tp2_128 == {
        "x_rot": 128 * 5120 * 2,
        "partial": (64640 // 128) * 128 * 2 * 128 * 4,
        "counters": (64640 // 128) * 256,
    }
    # Custom par_red_thresh >= 65 at cap > 64 reserves 2x counters for m_split=2 fused_reduce
    fr_128 = v41_mul1_decode_scratch_bytes(
        input_features=5120, output_features=1280, bits=5, max_rows=128, par_red_thresh=128
    )
    assert fr_128["counters"] == 2 * (1280 // 128) * 256

    # Cross-family shapes (qwen4_moe, hy4_flash, hy4, ernie55_flash, glm5_flash, ergo)
    for label, k, n, bits, side, odt in CROSS_FAMILY_DECODE_SHAPES:
        policy = v41_mul1_decode_policy(k, n, bits, side, odt)
        core = FusedMul1Decode(
            k=k,
            n=n,
            bits=bits,
            sharded_side=side,
            output_dtype=odt,
            max_rows=128,
            splits=policy.splits,
            k_granularity=policy.k_granularity,
            pre_rot_thresh=policy.pre_rot_thresh,
            par_red_thresh=policy.par_red_thresh,
            mma_mode=policy.mma_mode,
        )
        assert core.raw_f32 == (odt == "raw_f32"), label
        assert core.out_bf16 == (odt == "bf16"), label
        scratch = v41_mul1_decode_scratch_bytes(
            input_features=k,
            output_features=n,
            bits=bits,
            sharded_side=side,
            output_dtype=odt,
            max_rows=128,
        )
        assert scratch == {
            "x_rot": v41_fused_xrot_elems(128, k, policy.pre_rot_thresh) * 2,
            "partial": v41_fused_partial_floats(128, n, policy.splits, 8, 8) * 4,
            "counters": v41_fused_counter_ints(n, policy.splits, 8, 8, 1) * 4,
        }, label
        if n >= 120832:
            assert policy.splits == 1, label
            assert scratch == {"x_rot": 128 * k * 2, "partial": 4, "counters": 4}, label


def test_v41_mul1_decode_rejects_rows_above_bitwise_cap_and_bad_args():
    from b12x.gemm.trellis_linear._v41_mul1_fused import FusedMul1Decode
    from b12x.integration.cuteafd.v41_mul1_decode import (
        compile_v41_mul1_fused_aot,
        v41_mul1_decode_scratch_bytes,
    )

    for bad_rows in (0, 129, 256):
        with pytest.raises(ValueError, match="1..128"):
            FusedMul1Decode(k=5120, n=1280, bits=5, max_rows=bad_rows)
        with pytest.raises(ValueError, match="1..128"):
            v41_mul1_decode_scratch_bytes(
                input_features=5120, output_features=1280, bits=5, max_rows=bad_rows
            )
        with pytest.raises(ValueError, match="1..128"):
            compile_v41_mul1_fused_aot(
                input_features=5120, output_features=1280, bits=5, max_rows=bad_rows
            )
    for bad_bits in (2, 7, 9):
        with pytest.raises(ValueError, match="bits"):
            FusedMul1Decode(k=5120, n=1280, bits=bad_bits, max_rows=128)
        with pytest.raises(ValueError, match="bits"):
            v41_mul1_decode_scratch_bytes(
                input_features=5120, output_features=1280, bits=bad_bits, max_rows=128
            )
        with pytest.raises(ValueError, match="bits"):
            compile_v41_mul1_fused_aot(
                input_features=5120, output_features=1280, bits=bad_bits, max_rows=128
            )
    with pytest.raises(ValueError, match="sharded_side"):
        FusedMul1Decode(k=5120, n=1280, bits=5, sharded_side=3, max_rows=128)
    with pytest.raises(ValueError, match="sharded_side"):
        compile_v41_mul1_fused_aot(input_features=5120, output_features=1280, bits=5, sharded_side=3)
    with pytest.raises(ValueError, match="output_dtype"):
        FusedMul1Decode(k=5120, n=1280, bits=5, output_dtype="f16", max_rows=128)
    with pytest.raises(ValueError, match="output_dtype"):
        compile_v41_mul1_fused_aot(input_features=5120, output_features=1280, bits=5, output_dtype="f16")

    # Positive validation for bits=8 and output_dtype="raw_f32"
    core_raw = FusedMul1Decode(k=4096, n=8192, bits=8, sharded_side=2, output_dtype="raw_f32", max_rows=128)
    assert core_raw.bits == 8 and core_raw.raw_f32 and not core_raw.out_bf16
    assert v41_mul1_decode_scratch_bytes(
        input_features=4096, output_features=8192, bits=8, sharded_side=2, output_dtype="raw_f32"
    )["counters"] == (8192 // 128) * 256


def test_v41_mul1_decode_offline_sm120_export_and_zero_spills(tmp_path: Path):
    """Offline SM120 AOT export verifies ABI v16 headers, scratch sizes, and 0 spills across all 28 V4.1 shapes + cross-family K6/K8 raw_f32."""
    code = f"""
import concurrent.futures
import os
import re
import shutil
import struct
import subprocess
from pathlib import Path
import torch
from b12x._lib.aot_target import describe_target
describe_target(120)
from b12x.integration.cuteafd import exportable_compilation, validate_exported_header
from b12x.integration.cuteafd.v41_mul1_decode import (
    V41_MUL1_DECODE_POLICY,
    compile_v41_mul1_fused_aot,
    v41_mul1_decode_scratch_bytes,
)

def extract_cubins(data: bytes) -> list[bytes]:
    out_imgs = []
    off = 0
    while (off := data.find(b"\\x7fELF", off)) >= 0:
        start = off
        off += 4
        if len(data) - start < 64:
            continue
        blob = memoryview(data)[start:]
        if bytes(blob[:6]) != b"\\x7fELF\\x02\\x01" or struct.unpack_from("<H", blob, 18)[0] != 190:
            continue
        phoff, shoff = struct.unpack_from("<QQ", blob, 32)
        phsize, phcount, shsize, shcount = struct.unpack_from("<HHHH", blob, 54)
        end = max(64, phoff + phsize * phcount, shoff + shsize * shcount)
        for i in range(shcount):
            entry = shoff + i * shsize
            kind = struct.unpack_from("<I", blob, entry + 4)[0]
            pos, size = struct.unpack_from("<QQ", blob, entry + 24)
            if kind != 8:
                end = max(end, pos + size)
        for i in range(phcount):
            entry = phoff + i * phsize
            pos = struct.unpack_from("<Q", blob, entry + 8)[0]
            size = struct.unpack_from("<Q", blob, entry + 32)[0]
            end = max(end, pos + size)
        out_imgs.append(bytes(blob[:end]))
        off = start + end
    return out_imgs

cuobjdump = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
out_root = Path({str(tmp_path)!r})

# (stem, k, n, bits, side, odt, cap, live, xrot_dt, nargs, mma_mode_override)
cases = []
for (k, n, bits, side, odt), pol in V41_MUL1_DECODE_POLICY.items():
    xrot_dt = "bfloat16" if pol.mma_mode == "bf16_f32" else "float16"
    cases.append((f"k{{bits}}_s{{side}}_i{{k}}_o{{n}}_{{odt}}_c128", k, n, bits, side, odt, 128, False, xrot_dt, 11, None))

extra_reps = (
    # Existing V4.1 live_rows & cap=64 regression checks (ABI v16 untouched)
    ("head_c128_live", 5120, 129280, 6, 1, "f32", 128, True, "bfloat16", 12, None),
    ("head_tp2_c128_live", 5120, 64640, 6, 1, "f32", 128, True, "float16", 12, None),
    ("q_a_k5_c128_live", 5120, 1280, 5, 1, "bf16", 128, True, "float16", 12, None),
    ("shared_down_tp2_k5_c128_live", 1152, 5120, 5, 2, "bf16", 128, True, "float16", 12, None),
    ("mtp_main_proj_k4_c128_live", 15360, 5120, 4, 1, "bf16", 128, True, "float16", 12, None),
    ("mtp_q_a_k3_c128_live", 5120, 1280, 3, 1, "bf16", 128, True, "float16", 12, None),
    ("head_c64", 5120, 129280, 6, 1, "f32", 64, False, "bfloat16", 11, None),
    ("head_tp2_c64", 5120, 64640, 6, 1, "f32", 64, False, "float16", 11, None),
    ("q_a_k5_c64", 5120, 1280, 5, 1, "bf16", 64, False, "float16", 11, None),
    ("q_a_k5_c64_live", 5120, 1280, 5, 1, "bf16", 64, True, "float16", 12, None),
    ("shared_down_tp2_k5_c64", 1152, 5120, 5, 2, "bf16", 64, False, "float16", 11, None),
    ("mtp_main_proj_k4_c64", 15360, 5120, 4, 1, "bf16", 64, False, "float16", 11, None),
    ("mtp_q_a_k3_c64", 5120, 1280, 3, 1, "bf16", 64, False, "float16", 11, None),
    # Cross-family qwen4_moe (K6 side=1)
    ("qwen4_head_k6_s1", 2048, 248320, 6, 1, "f32", 128, False, "float16", 11, None),
    ("qwen4_head_k6_s1_live", 2048, 248320, 6, 1, "f32", 128, True, "float16", 12, None),
    ("qwen4_qkv_k6_s1", 2048, 8192, 6, 1, "bf16", 128, False, "float16", 11, None),
    ("qwen4_shdn_k6_s1", 512, 2048, 6, 1, "bf16", 128, False, "float16", 11, None),
    # Cross-family hy4_flash / ernie55_flash / glm5_flash / hy4 (K6 side=2 raw_f32 + hy4 K8 lm_head)
    ("hy4f_o_k6_s2_raw", 3072, 3072, 6, 2, "raw_f32", 128, False, "float16", 10, None),
    ("hy4f_o_k6_s2_raw_live", 3072, 3072, 6, 2, "raw_f32", 128, True, "float16", 11, None),
    ("glmf_o_k6_s2_raw", 4096, 4096, 6, 2, "raw_f32", 128, False, "float16", 10, None),
    ("glmf_o_k6_s2_raw_live", 4096, 4096, 6, 2, "raw_f32", 128, True, "float16", 11, None),
    ("hy4_o_k6_s2_raw", 6144, 6144, 6, 2, "raw_f32", 128, False, "float16", 10, None),
    ("hy4_o_k6_s2_raw_live", 6144, 6144, 6, 2, "raw_f32", 128, True, "float16", 11, None),
    ("hy4_head_k8_s1", 6144, 120832, 8, 1, "f32", 128, False, "float16", 11, None),
    ("hy4_head_k8_s1_live", 6144, 120832, 8, 1, "f32", 128, True, "float16", 12, None),
    ("hy4_head_k8_s1_bf16f32", 6144, 120832, 8, 1, "f32", 128, False, "bfloat16", 11, "bf16_f32"),
    ("hy4_head_k8_s1_bf16f32_live", 6144, 120832, 8, 1, "f32", 128, True, "bfloat16", 12, "bf16_f32"),
    # Cross-family ergo (K6 & K8 side=2 raw_f32 + K8 lm_head)
    ("ergo_o_k6_s2_raw", 4096, 8192, 6, 2, "raw_f32", 128, False, "float16", 10, None),
    ("ergo_o_k6_s2_raw_live", 4096, 8192, 6, 2, "raw_f32", 128, True, "float16", 11, None),
    ("ergo_o_k8_s2_raw", 4096, 8192, 8, 2, "raw_f32", 128, False, "float16", 10, None),
    ("ergo_o_k8_s2_raw_live", 4096, 8192, 8, 2, "raw_f32", 128, True, "float16", 11, None),
    ("ergo_head_k8_s1", 8192, 262144, 8, 1, "f32", 128, False, "float16", 11, None),
    ("ergo_head_k8_s1_live", 8192, 262144, 8, 1, "f32", 128, True, "float16", 12, None),
)
cases.extend(extra_reps)

def run_one(case):
    stem, k, n, bits, side, odt, cap, live, xrot_dt, nargs, mm_override = case
    out = out_root / stem
    out.mkdir(parents=True, exist_ok=True)
    kwargs = dict(
        input_features=k,
        output_features=n,
        bits=bits,
        sharded_side=side,
        output_dtype=odt,
        max_rows=cap,
        live_rows=live,
    )
    if mm_override is not None:
        kwargs["mma_mode"] = mm_override
    with exportable_compilation():
        prog = compile_v41_mul1_fused_aot(**kwargs)
    if odt == "raw_f32":
        expected_ops = ["x", "suh", "x_rot", "payload", "partial", "counters", "output"]
    else:
        expected_ops = ["x", "suh", "x_rot", "payload", "svh", "partial", "counters", "output"]
    if live:
        expected_ops.append("live_rows_ptr")
    assert [o.name for o in prog.operands] == expected_ops, (stem, [o.name for o in prog.operands])
    assert [s.name for s in prog.scalars] == ["rows", "cta_limit"]
    by_name = {{o.name: o for o in prog.operands}}
    assert str(by_name["x_rot"].dtype).removeprefix("torch.") == xrot_dt
    assert by_name["counters"].dtype == torch.int32
    assert by_name["output"].dtype == (torch.bfloat16 if odt == "bf16" else torch.float32)
    assert prog.geometry["abi_version"] == 16
    assert prog.geometry["output_dtype"] == odt
    assert prog.geometry["exact_row_cap"] == cap
    assert prog.geometry["decode_route_thresholds"] == []
    assert prog.geometry["x_rot_dtype"] == xrot_dt
    assert prog.geometry["counters_zero_on_create"] is True
    assert prog.geometry["neighbour_fusion"] is None
    assert prog.geometry.get("live_rows", False) == live
    assert prog.scratch_bytes(cap) == v41_mul1_decode_scratch_bytes(
        input_features=k, output_features=n, bits=bits, sharded_side=side, output_dtype=odt, max_rows=cap
    )
    prog.export_to_c(str(out), stem, "cuteafd_" + stem)
    hdr = validate_exported_header(prog, out / f"{{stem}}.h", "cuteafd_" + stem)
    assert hdr["argument_count"] == nargs
    cubins = extract_cubins((out / f"{{stem}}.o").read_bytes())
    assert cubins, f"{{stem}}: no embedded CUDA ELF cubins"
    for idx, cubin in enumerate(cubins):
        cpath = out / f"{{stem}}.{{idx}}.cubin"
        cpath.write_bytes(cubin)
        res = subprocess.run([cuobjdump, "--dump-resource-usage", str(cpath)],
                             capture_output=True, text=True, check=True).stdout
        found = list(re.finditer(r"REG:(\\d+)\\s+STACK:(\\d+)\\s+SHARED:(\\d+)\\s+LOCAL:(\\d+)", res))
        assert found, (stem, idx, res)
        for m in found:
            assert int(m.group(2)) == 0, (stem, m.group(0))
            assert int(m.group(4)) == 0, (stem, m.group(0))
        sass = subprocess.run([cuobjdump, "--dump-sass", str(cpath)],
                              capture_output=True, text=True, check=True).stdout
        for sline in sass.splitlines():
            if "/*" in sline and "*/" in sline:
                assert not re.search(r"\\b(?:LDL|STL)(?:\\.[A-Z0-9]+)*\\b", sline), (stem, sline)
    return stem

workers = min(4, os.cpu_count() or 1)
with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
    done = list(ex.map(run_one, cases))
assert len(done) == len(cases)
assert not torch.cuda.is_initialized()
"""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=900
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]


def _hadamard128(device):
    import torch

    idx = torch.arange(128, device=device)
    parity = sum((idx[:, None] & idx[None]) >> bit & 1 for bit in range(7)) & 1
    return (1 - 2 * parity).double() / (128.0 ** 0.5)


def _make_mul1_matrix(rng, k: int, n: int, bits: int, side: int, *, num_unique_blocks: int = 11):
    """Build a non-uniform asymmetric [K, N] MUL1 payload and independent FP64 weight oracle.

    Uses ``num_unique_blocks`` distinct random 128x128 MUL1 blocks placed at
    ``idx(kb, nb) = (kb + 3 * nb) % num_unique_blocks``, so any confusion between
    ``side=1`` and ``side=2`` or tile-coordinate mis-indexing fails the oracle immediately.
    """
    import numpy as np
    import torch

    from tests._reference.native_trellis import Reference

    ref = Reference("mul1")
    blk_bytes = 64 * 32 * bits
    raw_blocks = [rng.integers(0, 256, blk_bytes, dtype=np.uint8) for _ in range(num_unique_blocks)]
    dec_blocks = []
    for raw in raw_blocks:
        # Reference.decode_unit("gate", 128) decodes one 128x128 block (64 16x16 tiles)
        dec_blocks.append(ref.decode_unit(raw.tobytes(), bits, "gate", 128))
    dec_t = torch.tensor(np.stack(dec_blocks, axis=0), device="cuda", dtype=torch.float64)

    kb_cnt, nb_cnt = k // 128, n // 128
    if side == 1:
        order = [raw_blocks[(kb + 3 * nb) % num_unique_blocks] for nb in range(nb_cnt) for kb in range(kb_cnt)]
    else:
        order = [raw_blocks[(kb + 3 * nb) % num_unique_blocks] for kb in range(kb_cnt) for nb in range(nb_cnt)]
    payload = torch.tensor(np.concatenate(order), device="cuda", dtype=torch.uint8)

    kb_idx = torch.arange(kb_cnt, device="cuda")[:, None]
    nb_idx = torch.arange(nb_cnt, device="cuda")[None, :]
    b_idx = (kb_idx + 3 * nb_idx) % num_unique_blocks
    # [kb_cnt, nb_cnt, 128, 128] -> [k, n]
    w_f64 = dec_t[b_idx].permute(0, 2, 1, 3).reshape(k, n).contiguous()
    return payload, w_f64


def _launch_decode(prog, *, x, suh, payload, svh, scratch, output, rows, cta_limit, live_rows_buf=None):
    import torch

    by_name = {
        "x": x,
        "suh": suh,
        "x_rot": scratch["x_rot"],
        "payload": payload,
        "partial": scratch["partial"],
        "counters": scratch["counters"],
        "output": output,
    }
    if svh is not None:
        by_name["svh"] = svh
    if live_rows_buf is not None:
        by_name["live_rows_ptr"] = live_rows_buf
    prog.launch(*(by_name[o.name] for o in prog.operands), scalars=(rows, cta_limit))
    torch.cuda.synchronize()


def _alloc_decode_scratch(prog, max_rows: int):
    import torch

    by_name = {o.name: o for o in prog.operands}
    sb = prog.scratch_bytes(max_rows)
    return {
        "x_rot": torch.empty(sb["x_rot"] // 2, dtype=by_name["x_rot"].dtype, device="cuda"),
        "partial": torch.empty(sb["partial"] // 4, dtype=torch.float32, device="cuda"),
        "counters": torch.zeros(sb["counters"] // 4, dtype=torch.int32, device="cuda"),
    }


@pytest.mark.requires_sm120(reason="MUL1 dense decode is SM120-only")
@pytest.mark.parametrize(
    "k,n,bits,side,odt,splits,mma_mode",
    [
        # hy4_flash K6 side=2 raw_f32
        (3072, 3072, 6, 2, "raw_f32", None, None),
        # ernie55_flash / glm5_flash K6 side=2 raw_f32
        (4096, 4096, 6, 2, "raw_f32", None, None),
        # ergo K8 side=2 raw_f32
        (4096, 8192, 8, 2, "raw_f32", None, None),
        # side=2 raw_f32 single-split (splits=1) path
        (1024, 2048, 8, 2, "raw_f32", 1, None),
        # qwen4_moe K6 side=1 (wide + narrow K)
        (2048, 8192, 6, 1, "bf16", None, None),
        (512, 2048, 6, 1, "bf16", None, None),
        # K8 side=1 f32 (lm_head paths: f16_f16_k128 split-K and bf16_f32 splits=1)
        (2048, 2048, 8, 1, "f32", None, None),
        (1024, 1024, 8, 1, "f32", 1, "bf16_f32"),
    ],
)
def test_v41_mul1_decode_raw_f32_and_k8_fp64_oracle(k, n, bits, side, odt, splits, mma_mode):
    """Independent FP64 oracle for cross-family side=2 raw_f32 and K=8 decode.

    For ``raw_f32``, checks BOTH direct equality against FP64 pre-H128 matmul AND that
    chaining ``trellis_output`` (post-reduce H128 + ``svh``) matches the full ``side=2``
    FP64 oracle and ``FusedMul1Decode(..., output_dtype="f32")``.
    """
    require_b12x()
    import numpy as np
    import torch

    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_fused_aot
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_output_aot
    from b12x.integration.cuteafd.v41_mul1_decode import compile_v41_mul1_fused_aot

    sms = torch.cuda.get_device_properties(0).multi_processor_count
    cta_limit = 4 * sms
    cap = 128
    kwargs = dict(
        input_features=k,
        output_features=n,
        bits=bits,
        sharded_side=side,
        output_dtype=odt,
        max_rows=cap,
    )
    if splits is not None:
        kwargs["splits"] = splits
    if mma_mode is not None:
        kwargs["mma_mode"] = mma_mode
    prog = compile_v41_mul1_fused_aot(**kwargs)
    scratch = _alloc_decode_scratch(prog, cap)

    rng = np.random.default_rng(9120 + k + n + bits * 17 + side * 3)
    gen = torch.Generator("cuda").manual_seed(9120 + k + n + bits * 17 + side * 3)
    x = (torch.randn(cap, k, device="cuda", generator=gen) * 0.15).bfloat16()
    suh = (0.5 + torch.rand(k, device="cuda", generator=gen)).half() * 0.05
    svh = (0.5 + torch.rand(n, device="cuda", generator=gen)).half() * 0.05
    payload, w_f64 = _make_mul1_matrix(rng, k, n, bits, side)
    h128 = _hadamard128(x.device)

    # Independent FP64 pre-egress & post-egress oracles
    x_rot_f64 = (x.double() * suh.double()).reshape(cap, k // 128, 128) @ h128
    pre_egress_f64 = x_rot_f64.reshape(cap, k) @ w_f64
    post_egress_f64 = (pre_egress_f64.reshape(cap, n // 128, 128) @ h128).reshape(cap, n) * svh.double()

    out_dt = torch.bfloat16 if odt == "bf16" else torch.float32
    output = torch.empty(cap, n, dtype=out_dt, device="cuda")

    # Optional chained post-reduce trellis_output + full f32 + _fused_k8 raw_f32 comparison
    out_xfm = None
    full_f32_prog = None
    full_f32_scratch = None
    k8_ref_prog = None
    k8_ref_scratch = None
    if odt == "raw_f32":
        out_xfm = compile_trellis_output_aot(features=n, max_rows=cap, output_dtype="f32")
        full_kwargs = {**kwargs, "output_dtype": "f32"}
        full_f32_prog = compile_v41_mul1_fused_aot(**full_kwargs)
        full_f32_scratch = _alloc_decode_scratch(full_f32_prog, cap)
        if bits == 8:
            k8_ref_prog = compile_trellis_linear_fused_aot(
                input_features=k,
                output_features=n,
                bits=8,
                codebook="mul1",
                sharded_side=side,
                max_rows=cap,
                output_dtype="raw_f32",
            )
            k8_ref_scratch = torch.empty(
                k8_ref_prog.scratch_bytes(cap)["scratch"], dtype=torch.uint8, device="cuda"
            )

    test_rows = (1, 2, 4, 8, 16, 17, 32, 33, 64, 65, 96, 128)
    for r in test_rows:
        scratch["x_rot"].fill_(float("nan"))
        scratch["partial"].fill_(float("nan"))
        output.fill_(float("nan"))
        _launch_decode(
            prog,
            x=x,
            suh=suh,
            payload=payload,
            svh=None if odt == "raw_f32" else svh,
            scratch=scratch,
            output=output,
            rows=r,
            cta_limit=cta_limit,
        )
        assert not scratch["counters"].any(), f"non-zero counters at rows={r}"
        if r < cap:
            assert torch.isnan(output[r:]).all(), f"tail rows corrupted at rows={r}"
        got = output[:r]
        assert torch.isfinite(got).all() and got.abs().max() > 0

        want = pre_egress_f64[:r] if odt == "raw_f32" else post_egress_f64[:r]
        rel = float(torch.linalg.vector_norm(got.double() - want) / torch.linalg.vector_norm(want))
        tol = 0.004 if odt == "bf16" else 0.0025
        assert rel <= tol, f"({k},{n},K={bits},s={side},{odt}) rows={r}: rel={rel:.6e} > {tol}"

        if odt == "raw_f32" and r in (1, 16, 65, 128):
            # Chain post-reduce trellis_output (H128 + svh) onto raw_f32 and verify against FP64 + full f32 kernel
            post_out = torch.empty(cap, n, dtype=torch.float32, device="cuda")
            post_out.fill_(float("nan"))
            out_xfm.launch(output, svh, post_out, scalars=(r, cta_limit))
            torch.cuda.synchronize()
            rel_post = float(
                torch.linalg.vector_norm(post_out[:r].double() - post_egress_f64[:r])
                / torch.linalg.vector_norm(post_egress_f64[:r])
            )
            assert rel_post <= 0.0025, f"raw_f32+trellis_output rows={r}: rel={rel_post:.6e}"

            full_out = torch.empty(cap, n, dtype=torch.float32, device="cuda")
            full_out.fill_(float("nan"))
            _launch_decode(
                full_f32_prog,
                x=x,
                suh=suh,
                payload=payload,
                svh=svh,
                scratch=full_f32_scratch,
                output=full_out,
                rows=r,
                cta_limit=cta_limit,
            )
            assert not full_f32_scratch["counters"].any()
            rel_vs_full = float(
                torch.linalg.vector_norm(post_out[:r].double() - full_out[:r].double())
                / torch.linalg.vector_norm(full_out[:r].double())
            )
            assert rel_vs_full <= 5e-5, f"raw_f32+trellis_output vs full_f32 rows={r}: rel={rel_vs_full:.6e}"

            if k8_ref_prog is not None:
                k8_ref_out = torch.empty(cap, n, dtype=torch.float32, device="cuda")
                k8_ref_out.fill_(float("nan"))
                k8_ref_prog.launch(x, payload, suh, k8_ref_scratch, k8_ref_out, scalars=(r, cta_limit))
                torch.cuda.synchronize()
                rel_vs_k8 = float(
                    torch.linalg.vector_norm(got.double() - k8_ref_out[:r].double())
                    / torch.linalg.vector_norm(k8_ref_out[:r].double())
                )
                assert rel_vs_k8 <= 0.0025, f"raw_f32 vs trellis_linear_fused K8 rows={r}: rel={rel_vs_k8:.6e}"


@pytest.mark.requires_sm120(reason="MUL1 dense decode is SM120-only")
@pytest.mark.parametrize(
    "k,n,bits,side,odt,splits,mma_mode",
    [
        # hy4_flash K6 side=2 raw_f32 (split-K, f16_f16_k128)
        (3072, 3072, 6, 2, "raw_f32", None, None),
        # ergo K8 side=2 raw_f32 (split-K, f16_f16_k128)
        (4096, 8192, 8, 2, "raw_f32", None, None),
        # K8 side=1 f32 (lm_head bf16_f32 splits=1)
        (1024, 1024, 8, 1, "f32", 1, "bf16_f32"),
    ],
)
def test_v41_mul1_decode_raw_f32_and_k8_bitwise_invariance_1_to_128(k, n, bits, side, odt, splits, mma_mode):
    """Exhaustive 1..=128 IEEE-754 bitwise invariance vs rows=1 (both exact and live_rows=True)."""
    require_b12x()
    import numpy as np
    import torch

    from b12x.integration.cuteafd.v41_mul1_decode import compile_v41_mul1_fused_aot

    sms = torch.cuda.get_device_properties(0).multi_processor_count
    cta_limit = 4 * sms
    cap = 128
    base_kwargs = dict(
        input_features=k,
        output_features=n,
        bits=bits,
        sharded_side=side,
        output_dtype=odt,
        max_rows=cap,
    )
    if splits is not None:
        base_kwargs["splits"] = splits
    if mma_mode is not None:
        base_kwargs["mma_mode"] = mma_mode

    prog_exact = compile_v41_mul1_fused_aot(**base_kwargs, live_rows=False)
    prog_live = compile_v41_mul1_fused_aot(**base_kwargs, live_rows=True)
    scratch_exact = _alloc_decode_scratch(prog_exact, cap)
    scratch_live = _alloc_decode_scratch(prog_live, cap)

    rng = np.random.default_rng(7700 + k + n + bits * 19 + side)
    gen = torch.Generator("cuda").manual_seed(7700 + k + n + bits * 19 + side)
    x = (torch.randn(cap, k, device="cuda", generator=gen) * 0.15).bfloat16()
    suh = (0.5 + torch.rand(k, device="cuda", generator=gen)).half() * 0.05
    svh = None if odt == "raw_f32" else (0.5 + torch.rand(n, device="cuda", generator=gen)).half() * 0.05
    payload, _ = _make_mul1_matrix(rng, k, n, bits, side)

    # Canonical row-by-row baseline computed strictly at rows=1
    ref_rows = torch.empty(cap, n, dtype=torch.float32, device="cuda")
    one_out = torch.empty(1, n, dtype=torch.float32, device="cuda")
    for r_idx in range(cap):
        scratch_exact["x_rot"].fill_(float("nan"))
        scratch_exact["partial"].fill_(float("nan"))
        one_out.fill_(float("nan"))
        _launch_decode(
            prog_exact,
            x=x[r_idx : r_idx + 1].contiguous(),
            suh=suh,
            payload=payload,
            svh=svh,
            scratch=scratch_exact,
            output=one_out,
            rows=1,
            cta_limit=cta_limit,
        )
        assert not scratch_exact["counters"].any()
        ref_rows[r_idx].copy_(one_out[0])
    ref_bits = ref_rows.view(torch.int32)

    # 1. Exact rows = 1..=128
    out_buf = torch.empty(cap, n, dtype=torch.float32, device="cuda")
    for r in range(1, cap + 1):
        scratch_exact["x_rot"].fill_(float("nan"))
        scratch_exact["partial"].fill_(float("nan"))
        out_buf.fill_(float("nan"))
        _launch_decode(
            prog_exact,
            x=x,
            suh=suh,
            payload=payload,
            svh=svh,
            scratch=scratch_exact,
            output=out_buf,
            rows=r,
            cta_limit=cta_limit,
        )
        assert not scratch_exact["counters"].any(), f"exact counters dirty at rows={r}"
        assert torch.equal(out_buf[:r].view(torch.int32), ref_bits[:r]), f"exact bit mismatch at rows={r}"
        if r < cap:
            assert torch.isnan(out_buf[r:]).all(), f"exact tail dirty at rows={r}"

    # 2. live_rows=True across live = 0..=128 (launched with static bucket rows=cap)
    live_ptr_buf = torch.zeros(1, dtype=torch.int32, device="cuda")
    for r in range(0, cap + 1):
        scratch_live["x_rot"].fill_(float("nan"))
        scratch_live["partial"].fill_(float("nan"))
        out_buf.fill_(float("nan"))
        live_ptr_buf.fill_(r)
        _launch_decode(
            prog_live,
            x=x,
            suh=suh,
            payload=payload,
            svh=svh,
            scratch=scratch_live,
            output=out_buf,
            rows=cap,
            cta_limit=cta_limit,
            live_rows_buf=live_ptr_buf,
        )
        assert not scratch_live["counters"].any(), f"live counters dirty at live={r}"
        if r > 0:
            assert torch.equal(out_buf[:r].view(torch.int32), ref_bits[:r]), f"live bit mismatch at live={r}"
        if r < cap:
            assert torch.isnan(out_buf[r:]).all(), f"live tail dirty at live={r}"
