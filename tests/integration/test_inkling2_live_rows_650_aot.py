"""CPU offline AOT + SM12x GPU verification for #650 Inkling 2 ``*d_live_rows`` decode programs.

The Inkling 2 (Small, one GPU and the TP2 head split) and Inkling 2 Mini decode programs
that gain a ``live_rows_ptr`` twin:

- ``inkling2_glue``: RMSNorm (``live_rows``; the KV pack twin predates #650)
- ``inkling2_clip``: per-head L2 clip
- ``inkling2_router``: router (padded rows publish id -1, weight 0) and the sigmoid gate
- ``inkling2_residual``: attention-residual mix
- ``inkling2_convolution_strided`` / ``inkling2_convolution_replay``: the FIR short conv,
  whose history commit ends the last sequence at the last live row
- ``inkling2_attention``: decode attention (tile exit, split merge, local ring commit) for BF16,
  FP8 and K1 integer records (the i8:i8 global verify kernel included)

A twin keeps the exact program's operands plus a trailing ``live_rows_ptr``, its scalars and
its geometry plus ``live_rows: true``; ``live_rows=False`` keeps every exact program
byte-identical to the 87f67050 baseline.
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
                          timeout=3600)


_CASES_SNIPPET = r"""
import dataclasses
import torch
from b12x.integration.cuteafd import INKLING2_MINI, INKLING2_SMALL
from b12x.integration.cuteafd.inkling2_attention import compile_inkling2_attention_aot
from b12x.integration.cuteafd.inkling2_clip import compile_inkling2_clip_aot
from b12x.integration.cuteafd.inkling2_convolution_replay import compile_inkling2_convolution_replay_aot
from b12x.integration.cuteafd.inkling2_convolution_strided import compile_inkling2_convolution_strided_aot
from b12x.integration.cuteafd.inkling2_glue import compile_inkling2_kv_pack_aot, compile_inkling2_norm_aot
from b12x.integration.cuteafd.inkling2_residual import compile_inkling2_residual_aot
from b12x.integration.cuteafd.inkling2_router import compile_inkling2_gate_aot, compile_inkling2_router_aot

SMALL_TP2 = dataclasses.replace(INKLING2_SMALL, heads=24, kv_heads=4)


def build_cases(include_live: bool):
    def kw(live):
        return {"live_rows": live} if include_live else {}

    f32, bf16 = torch.float32, torch.bfloat16
    cases = []
    for out, tag in ((bf16, "bf16"), (f32, "f32")):
        cases.append((f"norm_h4608_{tag}", lambda live, out=out: compile_inkling2_norm_aot(output_dtype=out, **kw(live))))
        cases.append((f"norm_h2304_{tag}", lambda live, out=out: compile_inkling2_norm_aot(width=2304, output_dtype=out, **kw(live))))
    for heads in (8, 4):
        cases.append((f"norm_v_h{heads}_f32", lambda live, h=heads: compile_inkling2_norm_aot(
            width=128, heads=h, weighted=False, output_dtype=f32, **kw(live))))
    for parts in (1, 2):
        q, k = 48 // parts, 8 // parts
        for local in (True, False):
            for name, heads, dim, threshold, scaled in (("q", q, 128, 128**.5*2, True), ("k", k, 128, 128**.5*2, False),
                                                        ("r", q, 16, 8., True)):
                if name == "k" and not local:
                    continue
                cases.append((f"clip_{'local' if local else 'global'}_{name}_p{parts}", lambda live, h=heads, d=dim, t=threshold,
                              s=scaled, l=local: compile_inkling2_clip_aot(
                                  heads=h, dim=d, threshold=t, scaled=s, dtype=f32,
                                  log_floor=0 if l else 128000, log_alpha=0. if l else 0.1, **kw(live))))
    for width, dtype, tag in ((6144, f32, "f32"), (3072, f32, "f32"), (3072, bf16, "bf16")):
        cases.append((f"gate_h{width}_{tag}", lambda live, w=width, d=dtype: compile_inkling2_gate_aot(width=w, dtype=d, **kw(live))))
    cases.append(("router_e384_k8", lambda live: compile_inkling2_router_aot(route_scale=8., **kw(live))))
    cases.append(("router_e128_k8", lambda live: compile_inkling2_router_aot(experts=128, route_scale=8., **kw(live))))
    for queries in (1, 3):
        cases.append((f"residual_q{queries}_keep", lambda live, q=queries: compile_inkling2_residual_aot(queries=q, **kw(live))))
    cases.append(("residual_q1_c5_h2304", lambda live: compile_inkling2_residual_aot(
        hidden=2304, queries=1, max_candidates=5, **kw(live))))
    for width, dynamic in ((4608, False), (2304, False), (1024, False), (1024, True), (512, False), (512, True)):
        heads = width // 128 if dynamic else 1
        tag = f"{'dynamic' if dynamic else 'static'}_h{width}"
        cases.append((f"conv_{tag}_strided", lambda live, w=width, h=heads, d=dynamic:
                      compile_inkling2_convolution_strided_aot(width=w, heads=h, dynamic=d, **kw(live))))
        for rows in (64, 128):
            cases.append((f"conv_{tag}_replay_m{rows}", lambda live, w=width, h=heads, d=dynamic, r=rows:
                          compile_inkling2_convolution_replay_aot(width=w, heads=h, dynamic=d, max_rows=r, **kw(live))))
    for gname, g in (("small", INKLING2_SMALL), ("small_tp2", SMALL_TP2), ("mini", INKLING2_MINI)):
        for kind, kv_format in (("local", "bf16"), ("local", "i8"), ("global", "bf16"), ("global", "fp8"),
                                ("global", "i8"), ("global", "i8:i4"), ("global", "i4")):
            for rows in (64, 128):
                cases.append((f"attn_{gname}_{kind}_{kv_format.replace(':', '_')}_m{rows}", lambda live, g=g, k=kind, f=kv_format, r=rows:
                              compile_inkling2_attention_aot(g, kind=k, route="decode", max_rows=r, kv_format=f, **kw(live))))
    for heads in (8, 4):
        for kv_format in ("bf16", "fp8", "i8", "i8:i4", "i4"):
            cases.append((f"kv_pack_{kv_format.replace(':', '_')}_h{heads}_f32", lambda live, h=heads, f=kv_format:
                          compile_inkling2_kv_pack_aot(heads=h, input_dtype=f32, kv_format=f, **kw(live))))
    return cases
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
def test_inkling2_live_rows_aot_abi_and_zero_local(tmp_path: Path, arch: str):
    """Pure-CPU AOT export of every Inkling exact/live pair: ABI, LOCAL/STACK no worse, fail closed."""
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
        live.geometry.pop("masked_route_id", None)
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
              f"LOCAL={{max(r[3] for r in b)}}->{{max(r[3] for r in l)}}")
for desc, fn in (
    ("prefill attention", lambda: compile_inkling2_attention_aot(kind="global", route="prefill", max_rows=4096, live_rows=True)),
    ("BMS attention", lambda: compile_inkling2_attention_aot(kind="global", route="decode", max_rows=64, kv_format="i4m", live_rows=True)),
    ("BMS attention", lambda: compile_inkling2_attention_aot(kind="global", route="decode", max_rows=64, kv_format="i8:i4m", live_rows=True)),
):
    try:
        fn()
    except ValueError:
        pass
    else:
        raise AssertionError(f"{{desc}} with live_rows=True did not fail closed")
for bad in (1, 0, "true", None):
    for fn in (lambda b=bad: compile_inkling2_norm_aot(live_rows=b),
               lambda b=bad: compile_inkling2_router_aot(live_rows=b),
               lambda b=bad: compile_inkling2_convolution_strided_aot(width=4608, live_rows=b)):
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
def test_inkling2_non_live_aot_byte_exact_vs_baseline(tmp_path: Path, arch: str):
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
    for label, build in build_cases(include_live=False):
        prog = build(False)
        prog.export_to_c(str(out_dir), label, label)
        for idx, cubin in enumerate(extract_cuda_cubins((out_dir / f"{{label}}.o").read_bytes())):
            (out_dir / f"{{label}}_{{idx}}.cubin").write_bytes(cubin)
    for kind, route, rows, fmt in (("global", "prefill", 4096, "fp8"), ("local", "prefill", 4096, "bf16"),
                                   ("global", "decode", 64, "i8")):
        prog = compile_inkling2_attention_aot(kind=kind, route=route, max_rows=rows, kv_format=fmt)
        label = f"attn_{{kind}}_{{route}}_{{fmt}}"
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
        assert names == sorted(p.name for p in outs["head"].glob(suffix)) and len(names) >= 50, suffix
        for name in names:
            assert (outs["head"] / name).read_bytes() == (outs["base"] / name).read_bytes(), f"{arch} drift: {name}"
    print(f"BYTE_EXACT {arch}: programs={len(list(outs['base'].glob('*.h')))}")
