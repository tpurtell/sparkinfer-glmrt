"""Deterministic offline CPU cubin resource & spill guard for routed INT8 decode (#1053 Ticket (n) / Review #3839).

Compiles representative FITQ 2.0 routed INT8 decode pairs offline for both ``sm_120a`` and ``sm_121a``
under both ``option_c_input_major`` and ``option_c_n64_major`` (covering cooperative ``nt=2/4/8``,
split-K, ``live_rows=True``, non-power-of-two ``H=5120, I=1152``, and ungated NemoChonk ``H=4096, I=1536``)
with ``CUDA_VISIBLE_DEVICES=""`` and ``CUTE_DSL_KEEP=cubin``, then audits every emitted cubin with
``cuobjdump -res-usage`` and ``cuobjdump -sass``:

- ``STACK == 0``
- ``LOCAL == 0``
- ``LDL == 0`` and ``STL == 0`` in SASS
- ``REG <= a8r_route_reg_cap(min_blocks_per_mp, threads)`` preserving full target occupancy
- ``MixedTrellisCompileResult.tile_order`` and ``fitq2_routed_layout`` match the requested compile axis.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]

_WORKER_CODE = r'''
import glob
import json
import os
import re
import subprocess
import sys

arch = sys.argv[1]
out_path = sys.argv[2]

from b12x._lib.aot_target import describe_target

target = describe_target(arch)

from b12x.moe._shared.kernels.w4a16 import fitq2_routed_a8_decode as a8r
from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt
from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots
from b12x.moe._shared.trellis_codebooks import (
    FITQ2_ROUTED_LAYOUT_INPUT_MAJOR,
    FITQ2_ROUTED_LAYOUT_N64_MAJOR,
    FITQ2_TILE_ORDER_INPUT_MAJOR,
    FITQ2_TILE_ORDER_N64_MAJOR,
    trellis_tile_u32,
)

RES_RE = re.compile(r"Function (\S+):\s*\n\s*REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)")


def _suffix(name: str) -> int:
    m = re.search(r"_(\d+)$", name)
    return int(m.group(1)) if m else -1


def _ctas_per_sm(reg: int, threads: int, smem: int) -> int:
    warps = (threads + 31) // 32
    regs_per_warp = ((max(reg, 1) * 32 + 255) // 256) * 256
    by_reg = ((16384 // regs_per_warp) * 4) // warps
    by_smem = 102400 // (((smem + 1024 + 127) // 128) * 128)
    by_thr = 1536 // threads
    return min(by_reg, by_smem, by_thr, 32)


def _audit_cubins(dump_dir: str) -> list[dict]:
    entries = []
    for cub in sorted(glob.glob(os.path.join(dump_dir, "**", "*.cubin"), recursive=True)):
        res = subprocess.run(["cuobjdump", "-res-usage", cub], capture_output=True, text=True, check=True).stdout
        sass = subprocess.run(["cuobjdump", "-sass", cub], capture_output=True, text=True, check=True).stdout
        sass_blocks = {}
        for block in re.split(r"\n\s+Function : ", sass)[1:]:
            sass_blocks[block.split("\n", 1)[0].strip()] = block
        for fn, reg, stack, shared, local in RES_RE.findall(res):
            body = sass_blocks.get(fn, "")
            entries.append(
                {
                    "fn": fn,
                    "reg": int(reg),
                    "stack": int(stack),
                    "shared": int(shared),
                    "local": int(local),
                    "ldl": len(re.findall(r"\bLDL\b", body)),
                    "stl": len(re.findall(r"\bSTL\b", body)),
                }
            )
        os.unlink(cub)
    return entries


def _run_case(
    label: str,
    b0: int,
    b1: int,
    order: str,
    *,
    hidden: int = 2048,
    inter: int = 512,
    experts: int = 256,
    top_k: int = 8,
    activation: str = "silu",
    live_rows: bool = False,
    route_override=None,
) -> dict:
    dump_dir = os.environ["CUTE_DSL_DUMP_DIR"]
    for stale in glob.glob(os.path.join(dump_dir, "**", "*.cubin"), recursive=True):
        os.unlink(stale)
    mt._CACHE.clear()
    slots = max_packed_route_slots(64 * top_k, 8, experts)
    tile_n = 256 if (inter % 256 == 0 and hidden % 256 == 0) else 128
    with a8r.a8r_route_override(route_override):
        launch = mt.compile_mixed_trellis(
            size_m=64,
            hidden_size=hidden,
            intermediate_size=inter,
            tier0_num_experts=experts // 2,
            tier1_num_experts=experts - experts // 2,
            route_num_experts=experts,
            top_k=top_k,
            max_m_blocks=(slots + 7) // 8,
            sms=target.multi_processor_count,
            max_shared_mem=target.shared_memory_per_block_optin,
            force_tile_config=(64, tile_n, 64, tile_n),
            tier0_bits=b0,
            tier1_bits=b1,
            trellis_codebook="fitq",
            tile_order=order,
            rotation_input_dtype="bf16",
            full_rotation_output_dtype="bf16",
            moe_block_size=8,
            activation=activation,
            activations="a8",
            a8_decode=True,
            live_rows=live_rows,
        )
    expected_order = (
        FITQ2_TILE_ORDER_N64_MAJOR if "n64" in order else FITQ2_TILE_ORDER_INPUT_MAJOR
    )
    expected_layout = (
        FITQ2_ROUTED_LAYOUT_N64_MAJOR if "n64" in order else FITQ2_ROUTED_LAYOUT_INPUT_MAJOR
    )
    assert launch.tile_order == expected_order, (label, launch.tile_order, expected_order)
    assert launch.fitq2_routed_layout == expected_layout, (label, launch.fitq2_routed_layout, expected_layout)
    assert launch.fitq_a8_decode and launch.activations == "a8"

    funcs = _audit_cubins(dump_dir)
    sm121 = target.compute_capability == (12, 1)
    tws = (trellis_tile_u32(b0), trellis_tile_u32(b1))
    routes = route_override if route_override is not None else a8r.a8r_routes(
        hidden, inter, max_rows=64, sm121=sm121, tile_words=max(tws)
    )
    fc1_routes = a8r.W4A16MixedTrellisFitqA8Decode._dedup_gemm_routes(routes, idx=1)
    fc2_routes = a8r.W4A16MixedTrellisFitqA8Decode._dedup_gemm_routes(routes, idx=2)
    route_meta = []
    for is_fc1, rlist in ((True, fc1_routes), (False, fc2_routes)):
        k = hidden if is_fc1 else inter
        splits = (k + 1023) // 1024
        for rows_max, (nt, b_sub) in rlist:
            threads = 32 * nt if b_sub == 0 else 32 * nt * splits * b_sub
            smem = (
                max(a8r.a8r_coop_smem_layout(nt, w)[4] for w in tws)
                if b_sub == 0
                else a8r.a8r_gemm_smem_bytes(k, nt, b_sub, max(tws))
            )
            mb = a8r.a8r_route_min_blocks_per_mp(k, nt, b_sub, tws)
            cap = a8r.a8r_route_reg_cap(mb, threads)
            route_meta.append(
                {
                    "gemm": "FC1" if is_fc1 else "FC2",
                    "rows_max": rows_max,
                    "nt": nt,
                    "b_sub": b_sub,
                    "threads": threads,
                    "smem": smem,
                    "min_blocks": mb,
                    "reg_cap": cap,
                }
            )
    gemm_fns = sorted((f for f in funcs if "gemm_" in f["fn"]), key=lambda f: _suffix(f["fn"]))
    assert len(gemm_fns) == len(route_meta), (label, len(gemm_fns), len(route_meta))
    for fn_rec, meta in zip(gemm_fns, route_meta):
        fn_rec.update(meta)
        fn_rec["ctas_per_sm"] = _ctas_per_sm(fn_rec["reg"], meta["threads"], meta["smem"])
    return {"arch": arch, "label": label, "order": order, "funcs": funcs}


CASES = [
    ("fq0p5+fq1", 20050, 20100),
    ("fq1p75+fq2p5", 20175, 10325),
    ("fq2+fq3", 2020, 2030),
    ("fq4+fq6", 4, 1046),
    ("fq3p5+fq4p5", 10235, 10345),
]
records = []
for label, b0, b1 in CASES:
    for order in ("option_c_input_major", "option_c_n64_major"):
        records.append(_run_case(label, b0, b1, order))

# Non-pow2 H=5120/I=1152 (live_rows=True), NemoChonk ungated H=4096/I=1536 (live_rows=True), and
# explicit split-K + coop nt=2/4/8 coverage on both SM120 and SM121.
records.append(
    _run_case(
        "fq1p75+fq2p5_h5120_i1152", 20175, 10325, "option_c_n64_major",
        hidden=5120, inter=1152, experts=128, top_k=8, live_rows=True,
    )
)
records.append(
    _run_case(
        "fq2+fq3_nemo_ungated", 2020, 2030, "option_c_n64_major",
        hidden=4096, inter=1536, experts=128, top_k=8, activation="clamped_relu2", live_rows=True,
    )
)
records.append(
    _run_case(
        "fq1p75+fq2p5_split_and_coop", 20175, 10325, "option_c_n64_major",
        route_override=((1, (2, 2), (2, 1)), (8, (2, 0), (4, 0)), (64, (4, 0), (8, 0))),
    )
)

with open(out_path, "w") as f:
    json.dump(records, f, indent=2)
'''


@pytest.mark.parametrize("arch", ["sm_120a", "sm_121a"])
def test_a8_decode_offline_cubin_resources_zero_spills_and_full_occupancy(arch):
    """Offline cubin resource guard across representative low/mid/high pairs, both tile orders,
    and both SM120/SM121: zero spills (STACK=0, LOCAL=0, LDL=0, STL=0) and REG <= occupancy cap."""
    if shutil.which("cuobjdump") is None:
        pytest.skip("cuobjdump not found in PATH")

    with tempfile.TemporaryDirectory(prefix=f"a8r_res_{arch}_") as tmp:
        dump_dir = os.path.join(tmp, "cubins")
        out_path = os.path.join(tmp, "report.json")
        os.makedirs(dump_dir, exist_ok=True)
        env = dict(os.environ)
        env.update(
            {
                "CUDA_VISIBLE_DEVICES": "",
                "CUTE_DSL_KEEP": "cubin",
                "CUTE_DSL_DUMP_DIR": dump_dir,
                "B12X_COMPILE_DISK_CACHE": "0",
                "B12X_COMPILE_MEMORY_CACHE": "0",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONPATH": str(_REPO_ROOT),
            }
        )
        proc = subprocess.run(
            [sys.executable, "-c", _WORKER_CODE, arch, out_path],
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert proc.returncode == 0, f"{arch} offline cubin audit failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        records = json.loads(Path(out_path).read_text())

    assert len(records) == 13
    saw_nt4 = saw_nt8 = saw_split = False
    for rec in records:
        assert rec["funcs"], f"no cubin functions dumped for {rec['arch']} {rec['label']} {rec['order']}"
        for fn in rec["funcs"]:
            tag = f"{rec['arch']} {rec['label']} {rec['order']} {fn['fn']}"
            assert fn["stack"] == 0, f"{tag}: STACK={fn['stack']}"
            assert fn["local"] == 0, f"{tag}: LOCAL={fn['local']}"
            assert fn["ldl"] == 0, f"{tag}: LDL={fn['ldl']}"
            assert fn["stl"] == 0, f"{tag}: STL={fn['stl']}"
            if "gemm" in fn:
                assert fn["reg"] <= fn["reg_cap"], (
                    f"{tag} ({fn['gemm']} nt={fn['nt']} b_sub={fn['b_sub']} mb={fn['min_blocks']}): "
                    f"REG={fn['reg']} > cap={fn['reg_cap']}"
                )
                assert fn["ctas_per_sm"] >= fn["min_blocks"], (
                    f"{tag}: ctas_per_sm={fn['ctas_per_sm']} < min_blocks={fn['min_blocks']}"
                )
                if fn["b_sub"] == 0 and fn["nt"] == 4:
                    saw_nt4 = True
                elif fn["b_sub"] == 0 and fn["nt"] == 8:
                    saw_nt8 = True
                elif fn["b_sub"] > 0:
                    saw_split = True
    assert saw_nt4 and saw_nt8 and saw_split, (arch, saw_nt4, saw_nt8, saw_split)
