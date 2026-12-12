"""CPU offline AOT checks for #650 Inkling 2 Mini ``live_rows`` decode twins.

The Mini decode programs that gain a ``live_rows_ptr`` twin (export parameters from
CuteAFD's ``inkling2_mini_producer_programs``):

- ``inkling2_mini_glue``: fast norm, AttnRes + norm, fast loop blend norm, residual pair
  norm, attention cross-pass pair norm, attention prep (Q/R clip, K/V FIR + history commit
  + KV pack), post-attention and post-MLP FIR residuals
- ``inkling2_loop_controller``: loop pair norm, loop blend norm, controller down (split-K)
  and up projections
- ``inkling2_mini_projections``: fused local/global attention-input projections

A twin keeps the exact program's operands plus a trailing ``live_rows_ptr``, its scalars and
its geometry plus ``live_rows: true``; ``live_rows=False`` keeps every exact program in the
three files byte-identical to the 87f67050 baseline.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
cutlass = pytest.importorskip("cutlass")

ROOT = Path(__file__).resolve().parents[2]
BASELINE_COMMIT = "87f670501b006620586f8f0e4810f516fac4a3e8"


def _run_cpu_py(code: str, tmp_path: Path, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "NVIDIA_VISIBLE_DEVICES": "void",
        "PYTHONPATH": str(ROOT),
        "TMPDIR": str(tmp_path),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if extra_env:
        env.update(extra_env)
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True,
                          timeout=5400)


_CASES_SNIPPET = r"""
import torch
from b12x.integration.cuteafd import inkling2_loop_controller as ctl
from b12x.integration.cuteafd import inkling2_mini_glue as glue
from b12x.integration.cuteafd import inkling2_mini_projections as proj

PREFILL_ROWS = 4096


def build_cases(include_live: bool):
    def kw(live, rows=PREFILL_ROWS):
        return {"max_rows": rows, **({"live_rows": live} if include_live else {})}

    cases = [("fast_norm_h2304_bf16", lambda live: glue.compile_inkling2_mini_fast_norm_aot(width=2304, **kw(live)))]
    for queries in (1, 3):
        cases.append((f"residual_norm_q{queries}_c5", lambda live, q=queries: glue.compile_inkling2_mini_residual_norm_aot(
            hidden=2304, queries=q, max_candidates=5, **kw(live))))
    for slots, bcast in ((1, False), (3, True), (3, False)):
        tag = f"s{slots}{'_bcast' if bcast else ''}"
        cases.append((f"loop_blend_norm_fast_{tag}", lambda live, s=slots, b=bcast:
                      glue.compile_inkling2_mini_loop_blend_norm_aot(hidden=2304, slots=s, broadcast_dest=b,
                                                                     broadcast_weight=b, **kw(live))))
        cases.append((f"loop_pair_norm_{tag}", lambda live, s=slots, b=bcast:
                      ctl.compile_inkling2_loop_pair_norm_aot(hidden=2304, slots=s, broadcast_dest=b, **kw(live))))
        cases.append((f"loop_blend_norm_{tag}", lambda live, s=slots, b=bcast:
                      ctl.compile_inkling2_loop_blend_norm_aot(hidden=2304, slots=s, broadcast_dest=b,
                                                               broadcast_weight=b, **kw(live))))
    cases.append(("residual_pair_norm_s1", lambda live: glue.compile_inkling2_mini_residual_pair_norm_aot(
        hidden=2304, max_candidates=5, **kw(live))))
    for bcast in (True, False):
        cases.append((f"attn_cross_pair_norm{'_bcast' if bcast else ''}", lambda live, b=bcast:
                      glue.compile_inkling2_mini_attn_cross_pair_norm_aot(hidden=2304, broadcast_dest=b,
                                                                          max_candidates=5, **kw(live))))
    for local, fp8 in ((True, False), (False, True), (False, False)):
        for replay in (True, False):
            tag = f"{'local' if local else 'global'}_{'fp8' if fp8 else 'bf16'}_{'replay' if replay else 'strided'}"
            cases.append((f"attn_prep_{tag}", lambda live, l=local, f=fp8, r=replay:
                          glue.compile_inkling2_mini_attn_prep_aot(local=l, fp8=f, replay=r, **kw(live, 64))))
    for starts_block in (True, False):
        for replay in (True, False):
            tag = f"{'start' if starts_block else 'cont'}_{'replay' if replay else 'strided'}"
            cases.append((f"post_attn_conv_{tag}", lambda live, s=starts_block, r=replay:
                          glue.compile_inkling2_mini_post_attn_conv_aot(starts_block=s, replay=r, **kw(live, 64))))
    for replay in (True, False):
        cases.append((f"post_mlp_conv_residual_{'replay' if replay else 'strided'}", lambda live, r=replay:
                      glue.compile_inkling2_mini_post_mlp_conv_residual_aot(replay=r, **kw(live, 64))))
    cases.append(("controller_down", lambda live: ctl.compile_inkling2_mini_controller_down_aot(**kw(live))))
    cases.append(("controller_up", lambda live: ctl.compile_inkling2_mini_controller_up_aot(**kw(live))))
    cases.append(("attn_in_proj_local", lambda live: proj.compile_inkling2_mini_attn_in_proj_local_aot(**kw(live))))
    cases.append(("attn_in_proj_global", lambda live: proj.compile_inkling2_mini_attn_in_proj_global_aot(**kw(live))))
    return cases


def exact_only_cases():
    # Programs in the touched files that have no twin (prefill-only routes) stay byte-exact too.
    return [
        ("fast_router_e128_k8", lambda: glue.compile_inkling2_mini_fast_router_aot(
            experts=128, topk=8, route_scale=8., max_rows=PREFILL_ROWS)),
        ("router_proj", lambda: proj.compile_inkling2_mini_router_proj_aot(max_rows=PREFILL_ROWS)),
    ]
"""

_CUBIN_SNIPPET = r"""
import re
import struct
import subprocess


def extract_cuda_cubins(blob: bytes) -> list[bytes]:
    elf_magic = bytes((0x7F, 0x45, 0x4C, 0x46))
    elf64_le = bytes((0x7F, 0x45, 0x4C, 0x46, 0x02, 0x01))
    images = []
    offset = 0
    while (offset := blob.find(elf_magic, offset)) != -1:
        start = offset
        offset += 4
        if len(blob) - start < 64:
            continue
        view = memoryview(blob)[start:]
        if bytes(view[:6]) != elf64_le or struct.unpack_from("<H", view, 18)[0] != 190:
            continue
        phoff, shoff = struct.unpack_from("<QQ", view, 32)
        phsize, phcount, shsize, shcount = struct.unpack_from("<HHHH", view, 54)
        end = max(64, phoff + phsize * phcount, shoff + shsize * shcount)
        for idx in range(shcount):
            entry = shoff + idx * shsize
            kind = struct.unpack_from("<I", view, entry + 4)[0]
            pos, size = struct.unpack_from("<QQ", view, entry + 24)
            if kind != 8:
                end = max(end, pos + size)
        for idx in range(phcount):
            entry = phoff + idx * phsize
            pos = struct.unpack_from("<Q", view, entry + 8)[0]
            size = struct.unpack_from("<Q", view, entry + 32)[0]
            end = max(end, pos + size)
        images.append(bytes(view[:end]))
        offset = start + end
    return images


def res_usage(obj_path, scratch_dir):
    rows = []
    for idx, cubin in enumerate(extract_cuda_cubins(obj_path.read_bytes())):
        path = scratch_dir / f"{obj_path.stem}_{idx}.cubin"
        path.write_bytes(cubin)
        fn = None
        for line in subprocess.check_output(["cuobjdump", "-res-usage", str(path)], text=True).splitlines():
            s = line.strip()
            if s.startswith("Function "):
                fn = s.split()[1].rstrip(":")
            elif s.startswith("REG:") and fn is not None:
                vals = dict(tok.split(":", 1) for tok in s.split() if ":" in tok)
                rows.append((fn, int(vals["REG"]), int(vals.get("STACK", "0")), int(vals.get("LOCAL", "0"))))
                fn = None
    assert rows, f"no GPU functions in {obj_path}"
    return rows


def wrapper_params(header_path, sym):
    text = header_path.read_text()
    m = re.search(rf"int32_t\s+cute_dsl_{re.escape(sym)}_wrapper\s*\(([^)]*)\)", text, re.S)
    assert m is not None, text
    return [p.strip() for p in m.group(1).split(",") if p.strip()]
"""


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_inkling2_mini_live_rows_aot_abi_and_zero_local(tmp_path: Path, arch: str):
    """Pure-CPU AOT export of every Mini exact/live pair: ABI, LOCAL/STACK no worse, bool-only flag."""
    out_dir = tmp_path / f"out_{arch}"
    code = (
        "from pathlib import Path\n"
        "import torch\n"
        "from b12x._lib.aot_target import describe_target\n"
        "from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header\n"
        + _CASES_SNIPPET + _CUBIN_SNIPPET + f"""
describe_target({arch!r})
assert not torch.cuda.is_initialized()
out_dir = Path({str(out_dir)!r})
cubins = out_dir / "cubins"
cubins.mkdir(parents=True, exist_ok=True)
with exportable_compilation():
    for label, build in build_cases(include_live=True):
        base, live = build(False), build(True)
        assert "live_rows" not in base.geometry and "live_rows_ptr" not in [o.name for o in base.operands], label
        assert [o.name for o in live.operands] == [o.name for o in base.operands] + ["live_rows_ptr"], label
        assert live.operands[-1].dtype == torch.int32 and live.operands[-1].align == 4, label
        assert live.scalars == base.scalars, label
        assert live.geometry.pop("live_rows") is True, label
        assert live.geometry == base.geometry, label
        for prog, sym in ((base, f"{{label}}_base"), (live, f"{{label}}_live")):
            prog.export_to_c(str(out_dir), sym, sym)
            validate_exported_header(prog, out_dir / f"{{sym}}.h", sym)
        bp = wrapper_params(out_dir / f"{{label}}_base.h", f"{{label}}_base")
        lp = wrapper_params(out_dir / f"{{label}}_live.h", f"{{label}}_live")
        n = len(base.operands)
        assert len(lp) == len(bp) + 1 and bp[1:1 + n] == lp[1:1 + n] and bp[1 + n:] == lp[2 + n:], (label, bp, lp)
        b = res_usage(out_dir / f"{{label}}_base.o", cubins)
        l = res_usage(out_dir / f"{{label}}_live.o", cubins)
        assert len(l) == len(b), (label, b, l)
        for fn, reg, stack, local in l:
            assert local <= max(r[3] for r in b) and stack <= max(r[2] for r in b), (label, fn, reg, stack, local)
        print(f"AUDIT {{label}}: kernels={{len(b)}} reg={{max(r[1] for r in b)}}->{{max(r[1] for r in l)}} "
              f"LOCAL={{max(r[3] for r in b)}}->{{max(r[3] for r in l)}} "
              f"STACK={{max(r[2] for r in b)}}->{{max(r[2] for r in l)}}")
for bad in (1, 0, "true", None):
    for fn in (lambda b=bad: glue.compile_inkling2_mini_fast_norm_aot(live_rows=b),
               lambda b=bad: glue.compile_inkling2_mini_attn_prep_aot(local=True, live_rows=b),
               lambda b=bad: glue.compile_inkling2_mini_post_mlp_conv_residual_aot(live_rows=b),
               lambda b=bad: ctl.compile_inkling2_loop_pair_norm_aot(live_rows=b),
               lambda b=bad: ctl.compile_inkling2_mini_controller_down_aot(live_rows=b),
               lambda b=bad: ctl.compile_inkling2_mini_controller_up_aot(live_rows=b),
               lambda b=bad: proj.compile_inkling2_mini_attn_in_proj_local_aot(live_rows=b)):
        try:
            fn()
        except ValueError:
            pass
        else:
            raise AssertionError(f"non-bool live_rows={{bad!r}} accepted")
assert not torch.cuda.is_initialized()
print("OK")
""")
    res = _run_cpu_py(code, tmp_path, {"B12X_AOT_CACHE_DIR": str(tmp_path / "cache"),
                                       "CUTE_DSL_CACHE_DIR": str(tmp_path / "cute")})
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    print(res.stdout)
    assert res.stdout.strip().endswith("OK")


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_inkling2_mini_non_live_aot_byte_exact_vs_baseline(tmp_path: Path, arch: str):
    """``live_rows=False`` (and every pre-#650 call) exports byte-identical headers and cubins."""
    if subprocess.run(["git", "-c", "safe.directory=*", "cat-file", "-e", f"{BASELINE_COMMIT}^{{commit}}"],
                      cwd=ROOT, capture_output=True).returncode != 0:
        pytest.skip(f"baseline {BASELINE_COMMIT} not in the object store")
    base_repo = tmp_path / "baseline_repo"
    base_repo.mkdir()
    archive = subprocess.run(["git", "-c", "safe.directory=*", "archive", BASELINE_COMMIT, "b12x"],
                             cwd=ROOT, capture_output=True, check=True)
    subprocess.run(["tar", "-x", "-C", str(base_repo)], input=archive.stdout, check=True)

    def export(out_dir: Path) -> str:
        return (
            "from pathlib import Path\n"
            "import torch\n"
            "from b12x._lib.aot_target import describe_target\n"
            "from b12x.integration.cuteafd._common import exportable_compilation\n"
            + _CASES_SNIPPET + _CUBIN_SNIPPET + f"""
describe_target({arch!r})
out_dir = Path({str(out_dir)!r})
out_dir.mkdir(parents=True, exist_ok=True)
with exportable_compilation():
    for label, build in build_cases(include_live=False) + [(n, lambda _live, f=f: f()) for n, f in exact_only_cases()]:
        prog = build(False)
        prog.export_to_c(str(out_dir), label, label)
        for idx, cubin in enumerate(extract_cuda_cubins((out_dir / f"{{label}}.o").read_bytes())):
            (out_dir / f"{{label}}_{{idx}}.cubin").write_bytes(cubin)
print("OK")
""")

    outs = {}
    for tag, path in (("base", base_repo), ("head", ROOT)):
        outs[tag] = tmp_path / f"{tag}_{arch}"
        res = _run_cpu_py(export(outs[tag]), tmp_path, {
            "PYTHONPATH": str(path), "B12X_AOT_CACHE_DIR": str(tmp_path / f"{tag}_cache"),
            "CUTE_DSL_CACHE_DIR": str(tmp_path / f"{tag}_cute")})
        assert res.returncode == 0, f"{tag}:\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    for suffix in ("*.h", "*.cubin"):
        names = sorted(p.name for p in outs["base"].glob(suffix))
        assert names == sorted(p.name for p in outs["head"].glob(suffix)) and len(names) >= 29, suffix
        for name in names:
            assert (outs["head"] / name).read_bytes() == (outs["base"] / name).read_bytes(), f"{arch} drift: {name}"
    print(f"BYTE_EXACT {arch}: programs={len(list(outs['base'].glob('*.h')))}")
