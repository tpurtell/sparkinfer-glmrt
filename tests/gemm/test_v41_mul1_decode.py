"""Pure-CPU tests for SM120 V4.1 MUL1 dense decode (Duel #898-B winner, ABI v16, max_rows 1..128)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("cutlass")

ROOT = Path(__file__).resolve().parents[2]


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
    with pytest.raises(ValueError, match="bits"):
        FusedMul1Decode(k=5120, n=1280, bits=8, max_rows=128)
    with pytest.raises(ValueError, match="sharded_side"):
        FusedMul1Decode(k=5120, n=1280, bits=5, sharded_side=3, max_rows=128)
    with pytest.raises(ValueError, match="output_dtype"):
        FusedMul1Decode(k=5120, n=1280, bits=5, output_dtype="f16", max_rows=128)


def test_v41_mul1_decode_offline_sm120_export_and_zero_spills(tmp_path: Path):
    """Offline SM120 AOT export verifies ABI v16 headers, scratch sizes, and 0 spills across all 28 shapes."""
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

# Audit ALL 28 V4.1 policy shapes at max_rows=128 (exact), plus representative live_rows=True & max_rows=64.
cases = []
for (k, n, bits, side, odt), pol in V41_MUL1_DECODE_POLICY.items():
    xrot_dt = "bfloat16" if pol.mma_mode == "bf16_f32" else "float16"
    cases.append((f"k{{bits}}_s{{side}}_i{{k}}_o{{n}}_{{odt}}_c128", k, n, bits, side, odt, 128, False, xrot_dt, 11))

extra_reps = (
    ("head_c128_live", 5120, 129280, 6, 1, "f32", 128, True, "bfloat16", 12),
    ("head_tp2_c128_live", 5120, 64640, 6, 1, "f32", 128, True, "float16", 12),
    ("q_a_k5_c128_live", 5120, 1280, 5, 1, "bf16", 128, True, "float16", 12),
    ("shared_down_tp2_k5_c128_live", 1152, 5120, 5, 2, "bf16", 128, True, "float16", 12),
    ("mtp_main_proj_k4_c128_live", 15360, 5120, 4, 1, "bf16", 128, True, "float16", 12),
    ("mtp_q_a_k3_c128_live", 5120, 1280, 3, 1, "bf16", 128, True, "float16", 12),
    ("head_c64", 5120, 129280, 6, 1, "f32", 64, False, "bfloat16", 11),
    ("head_tp2_c64", 5120, 64640, 6, 1, "f32", 64, False, "float16", 11),
    ("q_a_k5_c64", 5120, 1280, 5, 1, "bf16", 64, False, "float16", 11),
    ("q_a_k5_c64_live", 5120, 1280, 5, 1, "bf16", 64, True, "float16", 12),
    ("shared_down_tp2_k5_c64", 1152, 5120, 5, 2, "bf16", 64, False, "float16", 11),
    ("mtp_main_proj_k4_c64", 15360, 5120, 4, 1, "bf16", 64, False, "float16", 11),
    ("mtp_q_a_k3_c64", 5120, 1280, 3, 1, "bf16", 64, False, "float16", 11),
)
cases.extend(extra_reps)

def run_one(case):
    stem, k, n, bits, side, odt, cap, live, xrot_dt, nargs = case
    out = out_root / stem
    out.mkdir(parents=True, exist_ok=True)
    with exportable_compilation():
        prog = compile_v41_mul1_fused_aot(
            input_features=k,
            output_features=n,
            bits=bits,
            sharded_side=side,
            output_dtype=odt,
            max_rows=cap,
            live_rows=live,
        )
    expected_ops = ["x", "suh", "x_rot", "payload", "svh", "partial", "counters", "output"]
    if live:
        expected_ops.append("live_rows_ptr")
    assert [o.name for o in prog.operands] == expected_ops
    assert [s.name for s in prog.scalars] == ["rows", "cta_limit"]
    by_name = {{o.name: o for o in prog.operands}}
    assert str(by_name["x_rot"].dtype).removeprefix("torch.") == xrot_dt
    assert by_name["counters"].dtype == torch.int32
    assert prog.geometry["abi_version"] == 16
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
