"""Offline cubin goldens of the #1053 (b) slot INT8 decode class binaries (CPU only, both arches).

Compiles the L / M / H class binaries for Qwen4 (H2048 I512), GLM Flash (H4096 I2048) and NemoChonk (H768 I4096,
ungated) and class X for GLM Flash (I2048, I1024) and Hy4-flash (H1536, I1536 and I768), both tile orders, with
``CUDA_VISIBLE_DEVICES=""`` and ``CUTE_DSL_KEEP=cubin``, and audits every GEMM function with ``cuobjdump``:
- STACK == LOCAL == 0 and no LDL / STL;
- the CTAs/SM the registers, threads and shared bytes allow equal the GOLDEN of the route exactly (review #3874 I4):
  each golden is the best paired residency among the layers the class serves (the paired pinned launch bounds), so a
  register or shared-memory drift in either direction fails;
- one dispatch-tree trap leaf per menu code in every GEMM function.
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

# (arch, geometry, class, GEMM, nt, b_sub) -> CTAs/SM; measured 2026-12-26 (#1361: the 8-tile routes of SM120's L and M have 128 threads now).
GOLDEN = {
    **{("sm_120a", g, c, fc, 8, 0): n for g in ("q4", "glmf", "nemo") for c, n in (("L", 4), ("M", 4), ("H", 3))
       for fc in ("FC1", "FC2")},
    **{("sm_120a", g, "L", fc, 4, 0): 6 for g in ("q4", "glmf", "nemo") for fc in ("FC1", "FC2")},
    **{("sm_120a", g, c, fc, 4, 0): 5 for g in ("q4", "glmf", "nemo") for c in "MH" for fc in ("FC1", "FC2")},
    ("sm_120a", "q4", "L", "FC1", 2, 2): 3, ("sm_120a", "q4", "M", "FC1", 2, 2): 3,
    ("sm_120a", "q4", "H", "FC1", 2, 2): 2,
    **{("sm_120a", "nemo", c, "FC2", 2, 1): 3 for c in "LMH"},
    # SM121: every class takes the routes of tiles below 32 words (#1477), so H and X have the residency of L and M.
    # H has one route per GEMM and geometry there: Qwen4's FC1 (32 N16 tiles) stays on 4 tiles at every row count.
    **{("sm_121a", g, c, fc, 8, 0): 3 for g in ("q4", "glmf", "nemo") for c in "LMH" for fc in ("FC1", "FC2")
       if (g, c, fc) != ("q4", "H", "FC1")},
    ("sm_121a", "q4", "L", "FC1", 4, 0): 6, ("sm_121a", "q4", "M", "FC1", 4, 0): 5,
    ("sm_121a", "q4", "H", "FC1", 4, 0): 5,
    # Class X (#1193): class H's residency on every route.
    **{("sm_120a", g, "X", fc, nt, 0): n for g in ("glmf", "glmf2", "hy4f", "hy4f2") for fc in ("FC1", "FC2")
       for nt, n in ((4, 5), (8, 3))},
    ("sm_120a", "glmf2", "X", "FC1", 2, 1): 3, ("sm_120a", "hy4f2", "X", "FC1", 2, 2): 2,
    **{("sm_121a", g, "X", fc, 8, 0): 3 for g in ("glmf", "glmf2", "hy4f", "hy4f2") for fc in ("FC1", "FC2")},
}

_WORKER = r'''
import glob, json, os, re, subprocess, sys
arch, out_path = sys.argv[1:3]
from b12x._lib.aot_target import describe_target
target = describe_target(arch)
from b12x.moe._shared.kernels.w4a16 import fitq2_slots as slots
from b12x.moe._shared.kernels.w4a16 import fitq2_slots_a8_decode as a8s
from b12x.moe._shared.kernels.w4a16.host import max_packed_route_slots

RES = re.compile(r"Function (\S+):\s*\n\s*REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)")
GEOMS = {"q4": (2048, 512, 256, 8, "silu"), "glmf": (4096, 2048, 288, 8, "silu"),
         "nemo": (768, 4096, 512, 10, "clamped_relu2"), "glmf2": (4096, 1024, 288, 8, "silu"),
         "hy4f": (1536, 1536, 512, 16, "silu"), "hy4f2": (1536, 768, 512, 16, "silu")}
CASES = [("q4", c, o) for c in "LMH" for o in ("input_major", "n64_major")] + [
    ("glmf", "L", "input_major"), ("glmf", "M", "n64_major"), ("glmf", "H", "input_major"),
    ("nemo", "L", "n64_major"), ("nemo", "M", "input_major"), ("nemo", "H", "n64_major"),
    ("glmf", "X", "input_major"), ("glmf2", "X", "n64_major"),
    ("hy4f", "X", "n64_major"), ("hy4f2", "X", "input_major")]
dump = os.environ["CUTE_DSL_DUMP_DIR"]
records = []
for geom, cls, order in CASES:
    for stale in glob.glob(os.path.join(dump, "**", "*.cubin"), recursive=True):
        os.unlink(stale)
    slots._CACHE.clear()
    hidden, inter, experts, top_k, act = GEOMS[geom]
    n = max_packed_route_slots(64 * top_k, 8, experts)
    launch = slots.compile_fitq2_slots(
        size_m=64, hidden_size=hidden, intermediate_size=inter, route_num_experts=experts, top_k=top_k,
        max_m_blocks=(n + 7) // 8, sms=target.multi_processor_count,
        max_shared_mem=target.shared_memory_per_block_optin, force_tile_config=(64, 256, 64, 256),
        trellis_codebook="fitq", moe_block_size=8, rotation_input_dtype="bf16", full_rotation_output_dtype="bf16",
        activations="a8", a8_decode=True, live_rows=True, tile_order=order, activation=act,
        swiglu_limit=None if act == "silu" else 16.0, slot_class=cls)
    assert launch.slot_class == cls and launch.tile_order == order
    funcs = []
    for cub in glob.glob(os.path.join(dump, "**", "*.cubin"), recursive=True):
        res = subprocess.run(["cuobjdump", "-res-usage", cub], capture_output=True, text=True, check=True).stdout
        sass = subprocess.run(["cuobjdump", "-sass", cub], capture_output=True, text=True, check=True).stdout
        text = {b.split("\n", 1)[0].strip(): b for b in re.split(r"\n\s+Function : ", sass)[1:]}
        for fn, reg, stack, shared, local in RES.findall(res):
            body = text.get(fn, "")
            funcs.append(dict(fn=fn, reg=int(reg), stack=int(stack), local=int(local),
                              ldl=len(re.findall(r"\bLDL\b", body)), stl=len(re.findall(r"\bSTL\b", body)),
                              traps=len(re.findall(r"\bBPT\.TRAP\b", body))))
    gemm = sorted((f for f in funcs if "gemm_" in f["fn"]), key=lambda f: int(re.search(r"_(\d+)$", f["fn"]).group(1)))
    assert len(gemm) == len(launch.route_launches), (geom, cls, order, len(gemm), launch.route_launches)
    for f, (is_fc1, nt, b_sub, threads, lb, smem) in zip(gemm, launch.route_launches):
        kind = "coop" if "gemm_coop" in f["fn"] else "split"
        assert (kind == "coop") == (b_sub == 0), (f["fn"], b_sub)
        f.update(gemm="FC1" if is_fc1 else "FC2", nt=nt, b_sub=b_sub, threads=threads, lb=lb, smem=smem,
                 ctas=a8s.a8s_ctas(threads, smem, f["reg"]))
    records.append(dict(geom=geom, cls=cls, order=order, menu=len(launch.code_menu), funcs=funcs))
json.dump(records, open(out_path, "w"))
'''


@pytest.mark.parametrize("arch", ["sm_120a", "sm_121a"])
def test_slot_a8_decode_cubin_goldens(arch):
    if shutil.which("cuobjdump") is None:
        pytest.skip("cuobjdump not found in PATH")
    with tempfile.TemporaryDirectory(prefix=f"a8s_res_{arch}_") as tmp:
        dump = os.path.join(tmp, "cubins")
        out = os.path.join(tmp, "report.json")
        os.makedirs(dump)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", CUTE_DSL_KEEP="cubin", CUTE_DSL_DUMP_DIR=dump,
                   B12X_COMPILE_DISK_CACHE="0", B12X_COMPILE_MEMORY_CACHE="0", PYTHONDONTWRITEBYTECODE="1",
                   PYTHONPATH=str(_REPO_ROOT))
        proc = subprocess.run([sys.executable, "-c", _WORKER, arch, out], env=env, capture_output=True, text=True,
                              timeout=1200)
        assert proc.returncode == 0, f"{arch} audit failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-6000:]}"
        records = json.loads(Path(out).read_text())
    seen = set()
    for rec in records:
        for f in rec["funcs"]:
            tag = f"{arch} {rec['geom']} {rec['cls']} {rec['order']} {f['fn'][-24:]}"
            assert f["stack"] == 0 and f["local"] == 0 and f["ldl"] == 0 and f["stl"] == 0, (tag, f)
            if "gemm" not in f:
                continue
            key = (arch, rec["geom"], rec["cls"], f["gemm"], f["nt"], f["b_sub"])
            assert key in GOLDEN, f"{tag}: route {key} has no golden"
            assert f["lb"] == GOLDEN[key], f"{tag}: pinned launch bound {f['lb']} != golden {GOLDEN[key]}"
            assert f["ctas"] == GOLDEN[key], f"{tag}: {f['reg']} regs, {f['smem']} B give {f['ctas']} CTAs/SM, " \
                                             f"golden {GOLDEN[key]}"
            assert f["traps"] == rec["menu"], f"{tag}: {f['traps']} trap leaves for a {rec['menu']}-code menu"
            seen.add(key)
    assert seen == {k for k in GOLDEN if k[0] == arch}, sorted({k for k in GOLDEN if k[0] == arch} - seen)
