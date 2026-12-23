"""Deterministic offline CPU cubin resource & spill guard for routed INT8 decode (#1053 Ticket (n) / Review #3839 & #3874).

Compiles representative FITQ 2.0 routed INT8 decode pairs offline for both ``sm_120a`` and ``sm_121a``
under both ``option_c_input_major`` and ``option_c_n64_major`` (covering cooperative ``nt=2/4/8``,
split-K, ``live_rows=True``, non-power-of-two ``H=5120, I=1152``, and ungated NemoChonk ``H=4096, I=1536``)
with ``CUDA_VISIBLE_DEVICES=""`` and ``CUTE_DSL_KEEP=cubin``, then audits every emitted cubin with
``cuobjdump -res-usage``, ``cuobjdump -elf``, and ``cuobjdump -sass``:

- Deterministic 1-to-1 route matching by ``(gemm, mode, threads)`` parsed from kernel symbol name and
  ELF ``EIATTR_REQNTID`` (fails on any unmatched or duplicated route signature; never zips suffixes).
- ``STACK == 0``, ``LOCAL == 0``, ``LDL == 0``, ``STL == 0``.
- ``ELF EIATTR_MAXREG_COUNT == a8r_route_reg_cap(min_blocks_per_mp, threads)`` and ``REG <= reg_cap``.
- ``ctas_per_sm >= GOLDEN_CTAS_PER_SM[(arch, label)][(gemm, mode, threads)]`` (exact per-case measured
  golden residency; dropping even 1 CTA/SM — e.g. 7 -> 6 on ``fq0p5+fq1`` / ``fq1p75+fq2`` ``coop4`` — fails).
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

# Exact measured golden CTAs/SM per (arch, label) -> {(gemm, mode, threads, npw): golden_ctas_per_sm}.
# Dropping even 1 CTA/SM on any route fails the test (e.g. fq0p5+fq1 & fq1p75+fq2 coop4 = 7 CTAs/SM).
_ALL_ROUTES_GOLDEN_SM120: dict[tuple[str, str, int, int], int] = {
    ("FC1", "split", 256, 1): 3,
    ("FC1", "coop", 64, 1): 9,
    ("FC1", "coop", 128, 1): 6,
    ("FC2", "split", 64, 1): 12,
    ("FC2", "coop", 128, 1): 6,
    ("FC2", "coop", 128, 2): 4,
}
_ALL_ROUTES_GOLDEN_SM121: dict[tuple[str, str, int, int], int] = {
    ("FC1", "split", 256, 1): 3,
    ("FC1", "coop", 64, 1): 9,
    ("FC1", "coop", 128, 1): 6,
    ("FC2", "split", 64, 1): 12,
    ("FC2", "coop", 128, 1): 6,
    ("FC2", "coop", 256, 1): 3,
}

GOLDEN_CTAS_PER_SM: dict[tuple[str, str], dict[tuple[str, str, int, int], int]] = {
    # ------------------------------------------------------------------ sm_120a
    ("sm_120a", "fq0p5+fq1"): {
        ("FC1", "split", 256, 1): 3,
        ("FC1", "coop", 128, 1): 7,
        ("FC1", "coop", 128, 2): 4,
        ("FC2", "coop", 128, 1): 9,
        ("FC2", "coop", 128, 2): 4,
    },
    ("sm_120a", "fq1p75+fq2"): {
        ("FC1", "split", 256, 1): 3,
        ("FC1", "coop", 128, 1): 7,
        ("FC1", "coop", 128, 2): 4,
        ("FC2", "coop", 128, 1): 7,
        ("FC2", "coop", 128, 2): 4,
    },
    ("sm_120a", "fq1p75+fq2p5"): {
        ("FC1", "split", 256, 1): 3,
        ("FC1", "coop", 128, 1): 6,
        ("FC1", "coop", 128, 2): 4,
        ("FC2", "coop", 128, 1): 6,
        ("FC2", "coop", 128, 2): 4,
    },
    ("sm_120a", "fq2+fq3"): {
        ("FC1", "split", 256, 1): 3,
        ("FC1", "coop", 128, 1): 5,
        ("FC1", "coop", 128, 2): 4,
        ("FC2", "coop", 128, 1): 5,
        ("FC2", "coop", 128, 2): 4,
    },
    ("sm_120a", "fq4+fq6"): {
        ("FC1", "split", 256, 1): 2,
        ("FC1", "coop", 128, 1): 4,
        ("FC1", "coop", 128, 2): 3,
        ("FC2", "coop", 128, 1): 4,
        ("FC2", "coop", 128, 2): 3,
    },
    ("sm_120a", "fq3p5+fq4p5"): {
        ("FC1", "split", 256, 1): 2,
        ("FC1", "coop", 128, 1): 5,
        ("FC1", "coop", 128, 2): 3,
        ("FC2", "coop", 128, 1): 5,
        ("FC2", "coop", 128, 2): 3,
    },
    ("sm_120a", "fq1p75+fq2p5_h5120_i1152"): {
        ("FC1", "coop", 128, 1): 6,
        ("FC1", "coop", 128, 2): 4,
        ("FC2", "coop", 128, 1): 6,
        ("FC2", "coop", 128, 2): 4,
    },
    ("sm_120a", "fq2+fq3_nemo_ungated"): {
        ("FC1", "coop", 128, 1): 5,
        ("FC1", "coop", 128, 2): 4,
        ("FC2", "coop", 128, 1): 5,
        ("FC2", "coop", 128, 2): 4,
    },
    ("sm_120a", "fq1p75+fq2p5_split_and_coop"): _ALL_ROUTES_GOLDEN_SM120,
    # ------------------------------------------------------------------ sm_121a
    ("sm_121a", "fq0p5+fq1"): {
        ("FC1", "coop", 128, 1): 7,
        ("FC1", "coop", 128, 2): 4,
        ("FC2", "coop", 128, 2): 4,
    },
    ("sm_121a", "fq1p75+fq2"): {
        ("FC1", "coop", 128, 1): 7,
        ("FC1", "coop", 256, 1): 3,
        ("FC2", "coop", 256, 1): 4,
    },
    ("sm_121a", "fq1p75+fq2p5"): {
        ("FC1", "coop", 128, 1): 6,
        ("FC1", "coop", 256, 1): 3,
        ("FC2", "coop", 256, 1): 3,
    },
    ("sm_121a", "fq2+fq3"): {
        ("FC1", "coop", 128, 1): 5,
        ("FC1", "coop", 256, 1): 3,
        ("FC2", "coop", 256, 1): 3,
    },
    ("sm_121a", "fq4+fq6"): {
        ("FC1", "coop", 128, 1): 4,
        ("FC2", "coop", 128, 1): 4,
    },
    ("sm_121a", "fq3p5+fq4p5"): {
        ("FC1", "coop", 128, 1): 5,
        ("FC2", "coop", 128, 1): 5,
    },
    ("sm_121a", "fq1p75+fq2p5_h5120_i1152"): {
        ("FC1", "coop", 256, 1): 3,
        ("FC2", "coop", 256, 1): 3,
    },
    ("sm_121a", "fq2+fq3_nemo_ungated"): {
        ("FC1", "coop", 256, 1): 3,
        ("FC2", "coop", 256, 1): 3,
    },
    ("sm_121a", "fq1p75+fq2p5_split_and_coop"): _ALL_ROUTES_GOLDEN_SM121,
}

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
REQNTID_RE = re.compile(
    r"Attribute:\s+EIATTR_REQNTID\s*\n(?:\s*Format:[^\n]*\n)?\s*Value:\s+(0x[0-9a-fA-F]+)\s+(0x[0-9a-fA-F]+)\s+(0x[0-9a-fA-F]+)"
)
MAXREG_RE = re.compile(
    r"Attribute:\s+EIATTR_MAXREG_COUNT\s*\n(?:\s*Format:[^\n]*\n)?\s*Value:\s+(0x[0-9a-fA-F]+)"
)


def _ctas_per_sm(reg: int, threads: int, smem: int) -> int:
    warps = (threads + 31) // 32
    regs_per_warp = ((max(reg, 1) * 32 + 255) // 256) * 256
    by_reg = ((16384 // regs_per_warp) * 4) // warps
    by_smem = 102400 // (((smem + 1024 + 127) // 128) * 128)
    by_thr = 1536 // threads
    return min(by_reg, by_smem, by_thr, 32)


def _parse_elf_info(elf: str) -> dict[str, dict]:
    info: dict[str, dict] = {}
    for sec in elf.split("\n.nv.info.")[1:]:
        fn, _, body = sec.partition("\n")
        fn = fn.strip()
        if not fn or fn in info:
            continue
        req_m = REQNTID_RE.search(body)
        maxreg_m = MAXREG_RE.search(body)
        threads = (
            int(req_m.group(1), 16) * int(req_m.group(2), 16) * int(req_m.group(3), 16)
            if req_m
            else None
        )
        elf_maxreg = int(maxreg_m.group(1), 16) if maxreg_m else None
        info[fn] = {"elf_threads": threads, "elf_maxreg": elf_maxreg}
    return info


def _parse_gemm_signature(fn: str, elf_threads: int | None, sass_body: str) -> tuple[str, str, int, int]:
    if "gemm_coop_kernel" in fn:
        mode = "coop"
    elif "gemm_split_kernel" in fn:
        mode = "split"
    else:
        raise AssertionError(f"Unrecognized GEMM kernel name: {fn}")
    if "_object_at__True_" in fn:
        gemm = "FC1"
    elif "_object_at__False_" in fn:
        gemm = "FC2"
    else:
        raise AssertionError(f"Could not parse is_fc1 from GEMM kernel name: {fn}")
    if elf_threads is None or elf_threads <= 0:
        raise AssertionError(f"Missing ELF EIATTR_REQNTID for GEMM kernel: {fn}")
    # Cooperative 4w x 2 N16 (npw == 2) is the only coop kernel that stashes srow*unit via STS.128.
    npw = 2 if (mode == "coop" and re.search(r"\bSTS\.128\b", sass_body)) else 1
    return (gemm, mode, int(elf_threads), npw)


def _audit_cubins(dump_dir: str) -> list[dict]:
    entries = []
    for cub in sorted(glob.glob(os.path.join(dump_dir, "**", "*.cubin"), recursive=True)):
        res = subprocess.run(["cuobjdump", "-res-usage", cub], capture_output=True, text=True, check=True).stdout
        sass = subprocess.run(["cuobjdump", "-sass", cub], capture_output=True, text=True, check=True).stdout
        elf = subprocess.run(["cuobjdump", "-elf", cub], capture_output=True, text=True, check=True).stdout
        elf_info = _parse_elf_info(elf)
        sass_blocks = {}
        for block in re.split(r"\n\s+Function : ", sass)[1:]:
            sass_blocks[block.split("\n", 1)[0].strip()] = block
        for fn, reg, stack, shared, local in RES_RE.findall(res):
            body = sass_blocks.get(fn, "")
            einfo = elf_info.get(fn, {})
            entries.append(
                {
                    "fn": fn,
                    "reg": int(reg),
                    "stack": int(stack),
                    "shared": int(shared),
                    "local": int(local),
                    "ldl": len(re.findall(r"\bLDL\b", body)),
                    "stl": len(re.findall(r"\bSTL\b", body)),
                    "sass_ins": len(re.findall(r"/\*[0-9a-f]+\*/", body)),
                    "elf_threads": einfo.get("elf_threads"),
                    "elf_maxreg": einfo.get("elf_maxreg"),
                    "has_sts128": bool(re.search(r"\bSTS\.128\b", body)),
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
    expected_by_sig: dict[tuple[str, str, int, int], dict] = {}
    for is_fc1, rlist in ((True, fc1_routes), (False, fc2_routes)):
        gemm = "FC1" if is_fc1 else "FC2"
        k = hidden if is_fc1 else inter
        for rows_max, (nt, b_sub) in rlist:
            mode = "coop" if b_sub == 0 else "split"
            threads, mb, smem = a8r.a8r_paired_launch_shape(k, nt, b_sub, tws, sm121=sm121)
            npw = (
                a8r.a8r_coop_config(nt, max(tws), k // 128, sm121=sm121, max_tile_words=max(tws))[0]
                if b_sub == 0
                else 1
            )
            cap = a8r.a8r_route_reg_cap(mb, threads)
            sig = (gemm, mode, threads, npw)
            assert sig not in expected_by_sig, (label, f"duplicate expected route signature {sig}")
            expected_by_sig[sig] = {
                "gemm": gemm,
                "mode": mode,
                "rows_max": rows_max,
                "nt": nt,
                "b_sub": b_sub,
                "npw": npw,
                "threads": threads,
                "smem": smem,
                "min_blocks": mb,
                "reg_cap": cap,
            }

    gemm_fns = [f for f in funcs if "gemm_" in f["fn"]]
    matched_sigs: set[tuple[str, str, int, int]] = set()
    for fn_rec in gemm_fns:
        sig = _parse_gemm_signature(
            fn_rec["fn"], fn_rec["elf_threads"], "STS.128" if fn_rec.get("has_sts128") else ""
        )
        assert sig in expected_by_sig, (
            label, order, f"unmatched GEMM kernel sig {sig} (expected {sorted(expected_by_sig)})"
        )
        assert sig not in matched_sigs, (
            label, order, f"duplicate GEMM kernel for route signature {sig}: {fn_rec['fn']}"
        )
        matched_sigs.add(sig)
        meta = expected_by_sig[sig]
        fn_rec.update(meta)
        fn_rec["sig"] = list(sig)
        fn_rec["ctas_per_sm"] = _ctas_per_sm(fn_rec["reg"], meta["threads"], meta["smem"])
    assert matched_sigs == set(expected_by_sig), (
        label, order, f"missing GEMM routes: {sorted(set(expected_by_sig) - matched_sigs)}"
    )
    return {"arch": arch, "label": label, "order": order, "funcs": funcs}


CASES = [
    ("fq0p5+fq1", 20050, 20100),
    ("fq1p75+fq2", 20175, 2020),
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
    and both SM120/SM121: deterministic route-signature matching, zero spills (STACK=0, LOCAL=0,
    LDL=0, STL=0), ELF launch-bound verification, and exact golden CTAs/SM occupancy."""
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

    assert len(records) == 15
    saw_nt4 = saw_nt8 = saw_split = saw_coop4_7cta = False
    for rec in records:
        assert rec["funcs"], f"no cubin functions dumped for {rec['arch']} {rec['label']} {rec['order']}"
        golden_map = GOLDEN_CTAS_PER_SM[(rec["arch"], rec["label"])]
        seen_sigs: set[tuple[str, str, int]] = set()
        for fn in rec["funcs"]:
            tag = f"{rec['arch']} {rec['label']} {rec['order']} {fn['fn']}"
            assert fn["stack"] == 0, f"{tag}: STACK={fn['stack']}"
            assert fn["local"] == 0, f"{tag}: LOCAL={fn['local']}"
            assert fn["ldl"] == 0, f"{tag}: LDL={fn['ldl']}"
            assert fn["stl"] == 0, f"{tag}: STL={fn['stl']}"
            if "gemm" in fn:
                sig = tuple(fn["sig"])
                assert sig in golden_map, f"{tag}: sig {sig} missing from GOLDEN_CTAS_PER_SM"
                assert sig not in seen_sigs, f"{tag}: duplicate sig {sig}"
                seen_sigs.add(sig)
                golden_ctas = golden_map[sig]
                assert fn["elf_maxreg"] == fn["reg_cap"], (
                    f"{tag} ({sig}): ELF EIATTR_MAXREG_COUNT={fn['elf_maxreg']} != reg_cap={fn['reg_cap']}"
                )
                assert fn["reg"] <= fn["reg_cap"], (
                    f"{tag} ({sig} nt={fn['nt']} b_sub={fn['b_sub']} mb={fn['min_blocks']}): "
                    f"REG={fn['reg']} > cap={fn['reg_cap']}"
                )
                hw_smem_ctas = 102400 // (((fn["smem"] + 1024 + 127) // 128) * 128)
                assert fn["ctas_per_sm"] >= min(fn["min_blocks"], hw_smem_ctas), (
                    f"{tag} ({sig}): ctas_per_sm={fn['ctas_per_sm']} < min(min_blocks={fn['min_blocks']}, "
                    f"hw_smem_ctas={hw_smem_ctas})"
                )
                assert fn["ctas_per_sm"] >= golden_ctas, (
                    f"{tag} ({sig}): ctas_per_sm={fn['ctas_per_sm']} < golden={golden_ctas} "
                    f"(REG={fn['reg']}, SMEM={fn['smem']})"
                )
                if fn["b_sub"] == 0 and fn["nt"] == 4:
                    saw_nt4 = True
                    if fn["ctas_per_sm"] >= 7:
                        saw_coop4_7cta = True
                elif fn["b_sub"] == 0 and fn["nt"] == 8:
                    saw_nt8 = True
                elif fn["b_sub"] > 0:
                    saw_split = True
        assert seen_sigs == set(golden_map), (
            f"{rec['arch']} {rec['label']} {rec['order']}: route sig mismatch "
            f"seen={sorted(seen_sigs)} expected={sorted(golden_map)}"
        )
    assert saw_nt4 and saw_nt8 and saw_split and saw_coop4_7cta, (
        arch, saw_nt4, saw_nt8, saw_split, saw_coop4_7cta
    )
