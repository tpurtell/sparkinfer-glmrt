"""Pure-CPU tests for SM120 V4.1 MUL1 dense decode (Duel #898-B winner, ABI v16)."""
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
    assert V41_MUL1_DECODE_MAX_ROWS == 64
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
        core = FusedMul1Decode(
            k=k,
            n=n,
            bits=bits,
            sharded_side=side,
            output_dtype=odt,
            max_rows=V41_MUL1_DECODE_MAX_ROWS,
            splits=policy.splits,
            k_granularity=policy.k_granularity,
            pre_rot_thresh=policy.pre_rot_thresh,
            par_red_thresh=policy.par_red_thresh,
            mma_mode=policy.mma_mode,
        )
        assert core.exact_row_cap == 64
        scratch = v41_mul1_decode_scratch_bytes(
            input_features=k,
            output_features=n,
            bits=bits,
            sharded_side=side,
            output_dtype=odt,
            max_rows=64,
        )
        assert scratch == {
            "x_rot": v41_fused_xrot_elems(64, k, policy.pre_rot_thresh) * 2,
            "partial": v41_fused_partial_floats(64, n, policy.splits, 8, 8) * 4,
            "counters": v41_fused_counter_ints(n, policy.splits, 8, 8, 1) * 4,
        }
        if policy.splits > 1:
            assert scratch["counters"] == (n // 128) * 256
        else:
            assert scratch["counters"] == 4
            assert scratch["partial"] == 4

    assert bf16_f32_keys == [(5120, 129280, 6, 1, "f32")]


def test_v41_mul1_decode_rejects_rows_above_bitwise_cap_and_bad_args():
    from b12x.gemm.trellis_linear._v41_mul1_fused import FusedMul1Decode
    from b12x.integration.cuteafd.v41_mul1_decode import v41_mul1_decode_scratch_bytes

    for bad_rows in (0, 65, 128):
        with pytest.raises(ValueError, match="1..64"):
            FusedMul1Decode(k=5120, n=1280, bits=5, max_rows=bad_rows)
        with pytest.raises(ValueError, match="1..64"):
            v41_mul1_decode_scratch_bytes(
                input_features=5120, output_features=1280, bits=5, max_rows=bad_rows
            )
    with pytest.raises(ValueError, match="bits"):
        FusedMul1Decode(k=5120, n=1280, bits=8, max_rows=64)
    with pytest.raises(ValueError, match="sharded_side"):
        FusedMul1Decode(k=5120, n=1280, bits=5, sharded_side=3, max_rows=64)
    with pytest.raises(ValueError, match="output_dtype"):
        FusedMul1Decode(k=5120, n=1280, bits=5, output_dtype="f16", max_rows=64)


def test_v41_mul1_decode_offline_sm120_export_and_zero_spills(tmp_path: Path):
    """Offline SM120 AOT export verifies ABI v16 headers, metadata, scratch sizes, and 0 spills."""
    code = f"""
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
out = Path({str(tmp_path)!r})
cases = (
    # (stem, k, n, bits, side, odt, live, expected_xrot_dt, expected_args)
    # exact = 8 pointers + 2 scalars + stream = 11; live = +live_rows_ptr = 12
    ("head", 5120, 129280, 6, 1, "f32", False, "bfloat16", 11),
    ("head_tp2", 5120, 64640, 6, 1, "f32", False, "float16", 11),
    ("q_a_k5", 5120, 1280, 5, 1, "bf16", False, "float16", 11),
    ("q_a_k5_live", 5120, 1280, 5, 1, "bf16", True, "float16", 12),
    ("shared_down_tp2_k5", 1152, 5120, 5, 2, "bf16", False, "float16", 11),
    ("shared_down_tp2_k5_live", 1152, 5120, 5, 2, "bf16", True, "float16", 12),
    ("mtp_main_proj_k4", 15360, 5120, 4, 1, "bf16", False, "float16", 11),
    ("mtp_q_a_k3", 5120, 1280, 3, 1, "bf16", False, "float16", 11),
    ("mtp_q_a_k3_live", 5120, 1280, 3, 1, "bf16", True, "float16", 12),
)
for stem, k, n, bits, side, odt, live, xrot_dt, nargs in cases:
    with exportable_compilation():
        prog = compile_v41_mul1_fused_aot(
            input_features=k,
            output_features=n,
            bits=bits,
            sharded_side=side,
            output_dtype=odt,
            max_rows=64,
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
    assert prog.geometry["exact_row_cap"] == 64
    assert prog.geometry["decode_route_thresholds"] == []
    assert prog.geometry["x_rot_dtype"] == xrot_dt
    assert prog.geometry["counters_zero_on_create"] is True
    assert prog.geometry["neighbour_fusion"] is None
    assert prog.geometry.get("live_rows", False) == live
    assert prog.scratch_bytes(64) == v41_mul1_decode_scratch_bytes(
        input_features=k, output_features=n, bits=bits, sharded_side=side, output_dtype=odt, max_rows=64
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
assert not torch.cuda.is_initialized()
"""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=900
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
