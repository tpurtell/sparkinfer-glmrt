"""CPU offline AOT + SM12x GPU verification for #369 Ergo ``*d_live_rows`` decode kernels."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("cutlass")

ROOT = Path(__file__).resolve().parents[2]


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
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_ergo_live_rows_aot_export_and_zero_spill(tmp_path: Path, arch: str):
    """Pure-CPU SM120/SM121 AOT export, ABI/header validation, zero-spill cubin audit, and fail-closed checks."""
    code = rf"""
import inspect
import re
import struct
import subprocess
from pathlib import Path
import torch

from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header
from b12x.integration.cuteafd import ergo_attention as ea
from b12x.integration.cuteafd import ergo_residual as er
from b12x.integration.cuteafd import ergo_tp as et
from b12x.integration.cuteafd import ergo_mxfp4 as em
from b12x.integration.cuteafd import ergo_exl3_grouped as eg
from b12x.integration.cuteafd import ergo_exl3_rank as ex

arch = {arch!r}
describe_target(arch)
assert not torch.cuda.is_initialized()

# 1. Verify non-live __call__ signatures stayed completely unchanged.
for cls in (
    ea.ErgoQkvPost,
    ea._Paged,
    ea._Sliding,
    er.ErgoNorm,
    er.ErgoResidualGate,
    et.ErgoTpCombine,
    em._ErgoPrep,
    em.ErgoMxfp4Partials,
    eg._Rank,
    ex._Rank,
    ex._RouteRows,
):
    call_sig = inspect.signature(cls.__call__)
    assert "live_rows_ptr" not in call_sig.parameters, (
        f"{{cls.__name__}}.__call__ must remain unchanged for byte-exact non-live preservation"
    )

# 2. Representative matrix covering every Ergo compiler, format, head count, width regime, and branch.
cases = []
for heads in (32, 64):
    for kv in ("bf16", "fp8", "i8"):
        for kind in ("full", "swa"):
            cases.append((f"qkv_post_h{{heads}}_{{kind}}_{{kv}}",
                          lambda live, h=heads, k=kind, c=kv: ea.compile_ergo_qkv_post_aot(
                              heads=h, kind=k, kv_cache=c, live_rows=live)))
            cases.append((f"attn_h{{heads}}_{{kind}}_{{kv}}",
                          lambda live, h=heads, k=kind, c=kv: ea.compile_ergo_attention_aot(
                              heads=h, kind=k, kv_cache=c, live_rows=live)))
        cases.append((f"swa_commit_h{{heads}}_{{kv}}",
                      lambda live, h=heads, c=kv: ea.compile_ergo_swa_commit_aot(
                          heads=h, kv_cache=c, live_rows=live)))

for op in ("pre", "post"):
    cases.append((f"norm_{{op}}", lambda live, o=op: er.compile_ergo_norm_aot(op=o, live_rows=live)))
cases.append(("residual_gate", lambda live: er.compile_ergo_residual_gate_aot(live_rows=live)))

for fmt in ("bf16", "fp8", "nvfp4", "nvfp4r", "i8", "i8r"):
    cases.append((f"tp_combine_{{fmt}}", lambda live, f=fmt: et.compile_ergo_tp_combine_aot(format=f, live_rows=live)))

for w, inp, fmt in (
    (4096, "bf16", "bf16"),
    (2048, "bf16", "bf16"),
    (1024, "fp8", "nvfp4"),
    (704, "fp8", "fp8"),
    (704, "fp8", "i8"),
    (1024, "fp8", "i8"),
    (672, "fp8", "bf16"),
    (32, "fp8", "bf16"),
):
    cases.append((f"mxfp4_{{inp}}_w{{w}}_{{fmt}}",
                  lambda live, w=w, i=inp, f=fmt: em.compile_ergo_mxfp4_partials_aot(
                      slice_width=w, input_format=i, format=f, max_rows=4096, live_rows=live)))

for w in (2048, 4096):
    cases.append((f"exl3_grouped_{{w}}",
                  lambda live, w=w: eg.compile_ergo_exl3_grouped_aot(width=w, max_rows=4096, live_rows=live)))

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
        for idx_s in range(shcount):
            entry = shoff + idx_s * shsize
            kind = struct.unpack_from("<I", view, entry + 4)[0]
            pos, size = struct.unpack_from("<QQ", view, entry + 24)
            if kind != 8:
                end = max(end, pos + size)
        for idx_p in range(phcount):
            entry = phoff + idx_p * phsize
            pos = struct.unpack_from("<Q", view, entry + 8)[0]
            size = struct.unpack_from("<Q", view, entry + 32)[0]
            end = max(end, pos + size)
        images.append(bytes(view[:end]))
        offset = start + end
    return images

def audit_object_res_usage(obj_path: Path, scratch_dir: Path) -> list[tuple[str, int, int, int, int]]:
    cubins = extract_cuda_cubins(obj_path.read_bytes())
    assert cubins, f"no embedded CUDA cubins found in {{obj_path}}"
    rows = []
    for ci, cubin in enumerate(cubins):
        cubin_path = scratch_dir / f"{{obj_path.stem}}_{{ci}}.cubin"
        cubin_path.write_bytes(cubin)
        out = subprocess.check_output(["cuobjdump", "-res-usage", str(cubin_path)], text=True)
        cur_fn = None
        for line in out.splitlines():
            s = line.strip()
            if s.startswith("Function "):
                cur_fn = s.split()[1].rstrip(":")
            elif s.startswith("REG:") and cur_fn is not None:
                vals = dict(tok.split(":", 1) for tok in s.split() if ":" in tok)
                rows.append((
                    cur_fn,
                    int(vals["REG"]),
                    int(vals.get("STACK", "0")),
                    int(vals.get("SHARED", "0")),
                    int(vals.get("LOCAL", "0")),
                ))
                cur_fn = None
    assert rows, f"no GPU functions found in {{obj_path}}"
    return rows

def extract_wrapper_params(header_path: Path, sym: str) -> list[str]:
    text = header_path.read_text()
    m = re.search(rf"int32_t\s+cute_dsl_{{re.escape(sym)}}_wrapper\s*\(([^)]*)\)", text, re.S)
    assert m is not None, f"wrapper declaration not found in {{header_path}}"
    return [p.strip() for p in m.group(1).split(",") if p.strip()]

out_dir = Path({str(tmp_path)!r}) / arch
out_dir.mkdir(parents=True, exist_ok=True)
cubin_dir = out_dir / "cubins"
cubin_dir.mkdir(parents=True, exist_ok=True)

with exportable_compilation():
    for label, build in cases:
        base = build(False)
        live = build(True)

        assert "live_rows_ptr" not in [o.name for o in base.operands], label
        assert "live_rows" not in base.geometry, label

        assert [o.name for o in live.operands] == [o.name for o in base.operands] + ["live_rows_ptr"], label
        assert live.operands[-1].role == "in", label
        assert live.operands[-1].align == 4, label
        assert live.operands[-1].dtype == torch.int32, label
        assert live.scalars == base.scalars, label
        assert live.geometry.get("live_rows") is True, label
        assert {{k: v for k, v in live.geometry.items() if k != "live_rows"}} == base.geometry, label

        sym_base = f"{{label}}_base"
        sym_live = f"{{label}}_live"
        base.export_to_c(str(out_dir), sym_base, sym_base)
        live.export_to_c(str(out_dir), sym_live, sym_live)
        validate_exported_header(base, out_dir / f"{{sym_base}}.h", sym_base)
        validate_exported_header(live, out_dir / f"{{sym_live}}.h", sym_live)
        assert "_None(" not in (out_dir / f"{{sym_base}}.h").read_text(), label

        base_params = extract_wrapper_params(out_dir / f"{{sym_base}}.h", sym_base)
        live_params = extract_wrapper_params(out_dir / f"{{sym_live}}.h", sym_live)
        n_base_ops = len(base.operands)
        assert len(live_params) == len(base_params) + 1, (label, base_params, live_params)
        assert base_params[1 : 1 + n_base_ops] == live_params[1 : 1 + n_base_ops], label
        assert base_params[1 + n_base_ops :] == live_params[2 + n_base_ops :], label
        assert "*" in live_params[1 + n_base_ops], (label, live_params[1 + n_base_ops])

        base_res = audit_object_res_usage(out_dir / f"{{sym_base}}.o", cubin_dir)
        live_res = audit_object_res_usage(out_dir / f"{{sym_live}}.o", cubin_dir)
        assert len(live_res) <= len(base_res), f"{{label}}: duplicate kernels ({{len(live_res)}} > {{len(base_res)}})"
        base_max_stack = max(r[2] for r in base_res)
        live_max_stack = max(r[2] for r in live_res)
        for fn, reg, stack, shared, local in live_res:
            assert local == 0, (
                f"{{arch}} {{label}} live {{fn}}: REG={{reg}} STACK={{stack}} SHARED={{shared}} LOCAL={{local}}"
            )
            assert stack <= base_max_stack, (
                f"{{arch}} {{label}} live {{fn}}: STACK={{stack}} > base={{base_max_stack}}"
            )
            if base_max_stack == 0:
                assert stack == 0, (
                    f"{{arch}} {{label}} live {{fn}}: REG={{reg}} STACK={{stack}} SHARED={{shared}} LOCAL={{local}}"
                )
        print(
            f"AUDIT {{arch}} {{label}}: base_k={{len(base_res)}} live_k={{len(live_res)}} "
            f"base_reg={{max(r[1] for r in base_res)}} live_reg={{max(r[1] for r in live_res)}} "
            f"base_stack={{base_max_stack}} live_stack={{live_max_stack}} LOCAL=0",
            flush=True,
        )

# 2b. The Spark reply writer (host-grouped, no live twin): every format exports with no spill.
with exportable_compilation():
    for fmt in ("bf16", "fp8", "nvfp4", "nvfp4r", "i8", "i8r"):
        sym = f"exl3_partial_{{fmt}}"
        program = ex.compile_ergo_exl3_partial_aot(format=fmt)
        program.export_to_c(str(out_dir), sym, sym)
        validate_exported_header(program, out_dir / f"{{sym}}.h", sym)
        for fn, reg, stack, shared, local in audit_object_res_usage(out_dir / f"{{sym}}.o", cubin_dir):
            assert stack == 0 and local == 0, (
                f"{{arch}} {{sym}} {{fn}}: REG={{reg}} STACK={{stack}} SHARED={{shared}} LOCAL={{local}}"
            )
        print(f"AUDIT {{arch}} {{sym}}: STACK=0 LOCAL=0", flush=True)

# 3. Host-grouped Spark-worker-only EXL3 rank/route compilers must fail closed on live_rows=True.
for desc, fn in (
    *((f"exl3_rank_{{w}}", lambda w=w: ex.compile_ergo_exl3_rank_aot(width=w, max_rows=2048, live_rows=True))
      for w in (512, 640, 768, 1024, 2048, 4096)),
    ("exl3_gather", lambda: ex.compile_ergo_exl3_route_rows_aot(ingress=True, max_rows=2048, live_rows=True)),
    ("exl3_scatter", lambda: ex.compile_ergo_exl3_route_rows_aot(ingress=False, max_rows=2048, live_rows=True)),
):
    try:
        fn()
    except ValueError:
        pass
    else:
        raise AssertionError(f"{{desc}} did not reject live_rows=True")

# 4. Fail-closed on non-bool live_rows across all 10 Ergo compilers.
for bad in (1, 0, "true", None):
    for desc, fn in (
        ("qkv_post", lambda b=bad: ea.compile_ergo_qkv_post_aot(heads=64, kind="full", kv_cache="bf16", live_rows=b)),
        ("attention", lambda b=bad: ea.compile_ergo_attention_aot(heads=64, kind="full", kv_cache="bf16", live_rows=b)),
        ("swa_commit", lambda b=bad: ea.compile_ergo_swa_commit_aot(heads=64, kv_cache="bf16", live_rows=b)),
        ("norm", lambda b=bad: er.compile_ergo_norm_aot(op="pre", live_rows=b)),
        ("residual_gate", lambda b=bad: er.compile_ergo_residual_gate_aot(live_rows=b)),
        ("tp_combine", lambda b=bad: et.compile_ergo_tp_combine_aot(format="bf16", live_rows=b)),
        ("mxfp4_partials", lambda b=bad: em.compile_ergo_mxfp4_partials_aot(
            slice_width=2048, input_format="bf16", format="bf16", live_rows=b)),
        ("exl3_grouped", lambda b=bad: eg.compile_ergo_exl3_grouped_aot(width=2048, live_rows=b)),
        ("exl3_rank", lambda b=bad: ex.compile_ergo_exl3_rank_aot(width=2048, live_rows=b)),
        ("exl3_route", lambda b=bad: ex.compile_ergo_exl3_route_rows_aot(ingress=True, live_rows=b)),
    ):
        try:
            fn()
        except ValueError:
            pass
        else:
            raise AssertionError(f"{{desc}} did not reject non-bool live_rows={{bad!r}}")

assert not torch.cuda.is_initialized()
print("OK")
"""
    res = _run_cpu_py(code, tmp_path)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    print(res.stdout)
    assert res.stdout.strip().endswith("OK")


def test_ergo_warm_cache_and_non_live_determinism(tmp_path: Path):
    """Verify cold vs warm disk-cache AOT exports produce byte-identical .h and .cubin files."""
    cache_dir = tmp_path / "b12x_cache"
    cache_dir.mkdir()
    out_cold = tmp_path / "cold"
    out_warm = tmp_path / "warm"
    out_cold.mkdir()
    out_warm.mkdir()

    def _run_export(out_dir: Path) -> subprocess.CompletedProcess:
        code = rf"""
import hashlib, json, struct
from pathlib import Path
from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd._common import exportable_compilation
from b12x.integration.cuteafd import ergo_attention as ea
from b12x.integration.cuteafd import ergo_residual as er
from b12x.integration.cuteafd import ergo_tp as et
from b12x.integration.cuteafd import ergo_mxfp4 as em
from b12x.integration.cuteafd import ergo_exl3_grouped as eg
from b12x.integration.cuteafd import ergo_exl3_rank as ex

describe_target("sm121")
out = Path({str(out_dir)!r})

def extract_cubins(blob: bytes) -> list[bytes]:
    magic, hdr = b"\x7fELF", b"\x7fELF\x02\x01"
    imgs, off = [], 0
    while (off := blob.find(magic, off)) != -1:
        start = off
        off += 4
        if len(blob) - start < 64:
            continue
        v = memoryview(blob)[start:]
        if bytes(v[:6]) != hdr or struct.unpack_from("<H", v, 18)[0] != 190:
            continue
        phoff, shoff = struct.unpack_from("<QQ", v, 32)
        phsz, phn, shsz, shn = struct.unpack_from("<HHHH", v, 54)
        end = max(64, phoff + phsz * phn, shoff + shsz * shn)
        for i in range(shn):
            e = shoff + i * shsz
            if struct.unpack_from("<I", v, e + 4)[0] != 8:
                p, s = struct.unpack_from("<QQ", v, e + 24)
                end = max(end, p + s)
        for i in range(phn):
            e = phoff + i * phsz
            p = struct.unpack_from("<Q", v, e + 8)[0]
            s = struct.unpack_from("<Q", v, e + 32)[0]
            end = max(end, p + s)
        imgs.append(bytes(v[:end]))
        off = start + end
    return imgs

progs = [
    ("qkv_post_full_i8", lambda live: ea.compile_ergo_qkv_post_aot(heads=64, kind="full", kv_cache="i8", live_rows=live)),
    ("attn_swa_bf16", lambda live: ea.compile_ergo_attention_aot(heads=64, kind="swa", kv_cache="bf16", live_rows=live)),
    ("swa_commit_fp8", lambda live: ea.compile_ergo_swa_commit_aot(heads=64, kv_cache="fp8", live_rows=live)),
    ("norm_pre", lambda live: er.compile_ergo_norm_aot(op="pre", live_rows=live)),
    ("residual_gate", lambda live: er.compile_ergo_residual_gate_aot(live_rows=live)),
    ("tp_combine_nvfp4", lambda live: et.compile_ergo_tp_combine_aot(format="nvfp4", live_rows=live)),
    ("mxfp4_bf16_w2048_bf16", lambda live: em.compile_ergo_mxfp4_partials_aot(
        slice_width=2048, input_format="bf16", format="bf16", max_rows=4096, live_rows=live)),
    ("exl3_grouped_2048", lambda live: eg.compile_ergo_exl3_grouped_aot(width=2048, max_rows=4096, live_rows=live)),
]

for _, build in progs:
    for live in (False, True):
        build(live)
        build(live)

digests = {{}}
with exportable_compilation():
    for name, build in progs:
        for live in (False, True):
            tag = f"{{name}}_{{'live' if live else 'base'}}"
            prog = build(live)
            prog.export_to_c(str(out), tag, tag)
            h_bytes = (out / f"{{tag}}.h").read_bytes()
            cubins = extract_cubins((out / f"{{tag}}.o").read_bytes())
            assert cubins, tag
            digests[tag] = {{
                "h": hashlib.sha256(h_bytes).hexdigest(),
                "cubins": [hashlib.sha256(c).hexdigest() for c in cubins],
            }}

(out / "digests.json").write_text(json.dumps(digests, sort_keys=True))
print("OK")
"""
        return _run_cpu_py(
            code,
            tmp_path,
            extra_env={
                "B12X_COMPILE_DISK_CACHE": "1",
                "B12X_CACHE_DIR": str(cache_dir),
            },
        )

    cold = _run_export(out_cold)
    assert cold.returncode == 0, f"cold failed:\n{cold.stdout}\n{cold.stderr}"
    warm = _run_export(out_warm)
    assert warm.returncode == 0, f"warm failed:\n{warm.stdout}\n{warm.stderr}"
    assert (out_cold / "digests.json").read_text() == (out_warm / "digests.json").read_text()


# ---------------------------------------------------------------------------
# SM12x GPU verification: bitwise parity, pad-row & sentinel isolation,
# active -1 slot skip, >2 GiB 64-bit addressing, frozen CUDA graph replay,
# and compute-sanitizer memcheck/synccheck sweep.
# ---------------------------------------------------------------------------


def _has_sm12x_gpu() -> bool:
    import torch

    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major >= 12


def _launch_with_null_live(prog, *tensors, scalars):
    import cutlass.cute as cute
    from b12x._lib.utils import current_cuda_stream, make_ptr

    stream = current_cuda_stream()
    ptrs = []
    for op, t in zip(prog.operands, tensors):
        if t is None:
            addr = 0 if op.name == "live_rows_ptr" else 16
        else:
            addr = int(t.data_ptr())
        ptrs.append(make_ptr(op.cute_dtype, addr, cute.AddressSpace.gmem, assumed_align=op.align))
    vals = [s.value(v) for s, v in zip(prog.scalars, scalars)]
    prog.compiled(*ptrs, *vals, stream)


def _gpu_alloc_count() -> int:
    import torch

    stats = torch.cuda.memory_stats()
    return int(stats.get("allocation.all.allocated", 0))


def _assert_bits_equal(a, b, msg: str = ""):
    import torch

    if a.dtype == torch.bfloat16:
        assert torch.equal(a.view(torch.uint16), b.view(torch.uint16)), msg
    elif a.dtype == torch.float32:
        assert torch.equal(a.view(torch.int32), b.view(torch.int32)), msg
    elif a.dtype == torch.float8_e4m3fn:
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), msg
    else:
        assert torch.equal(a, b), msg


def _assert_finite_nonzero(t, msg: str = ""):
    import torch

    f = t.float()
    assert torch.isfinite(f).all(), f"non-finite values in {msg}"
    assert float(f.abs().max().item()) > 0.0, f"all-zero output in {msg}"


def _kv_record_tensor(slots: int, rec_bytes: int, kv_cache: str, device, fill_byte: int = 0xA5):
    import torch

    raw = torch.full((slots, rec_bytes), fill_byte, dtype=torch.uint8, device=device)
    if kv_cache == "bf16":
        return raw.view(torch.bfloat16).view(slots, rec_bytes // 2)
    return raw


def _encode_wire_input_fp8(x_bf16):
    """Encode BF16 [M, 8192] into Ergo FP8 UE8M0 K32 wire records [M, 8448] uint8."""
    import torch

    m, h = x_bf16.shape
    blocks = x_bf16.float().view(m, h // 32, 32)
    amax = blocks.abs().amax(dim=-1).clamp_min(1e-4)
    exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-126, 127)
    scale = torch.pow(2.0, exp)
    codes = (exp.to(torch.int32) + 127).to(torch.uint8)
    q = (blocks / scale.unsqueeze(-1)).to(torch.float8_e4m3fn).view(torch.uint8).reshape(m, h)
    return torch.cat([q, codes], dim=-1).contiguous()


def _make_mxfp4_weights(experts: int, width: int, *, gen, device):
    """Deterministic valid non-zero MXFP4 packed weights + UE8M0 scales for Ergo experts."""
    import torch

    h = 8192
    up = torch.randint(0, 256, (experts, width, h // 2), generator=gen, dtype=torch.uint8).to(device)
    # Valid UE8M0 exponents centered near 2^-4 .. 2^-1 so activations stay well-scaled and finite.
    up_sf = torch.randint(122, 127, (experts, width, h // 32), generator=gen, dtype=torch.uint8).to(device)
    down = torch.randint(0, 256, (experts, h, width // 2), generator=gen, dtype=torch.uint8).to(device)
    down_sf = torch.randint(122, 127, (experts, h, width // 32), generator=gen, dtype=torch.uint8).to(device)
    return up, up_sf, down, down_sf


def _make_exl3_expert_bank(n_experts: int, width: int, *, gen, device):
    """Build compact K4 MUL1 expert payloads + [256, 6] device address table (reusing bank across 256 IDs)."""
    import torch

    h = 8192
    payload_bytes = h * width // 2  # 4 bits/weight
    up_t = [torch.randint(0, 256, (payload_bytes,), generator=gen, dtype=torch.uint8).to(device) for _ in range(n_experts)]
    up_suh = [(torch.randn((h,), generator=gen) * 0.25).half().to(device) for _ in range(n_experts)]
    up_svh = [(torch.randn((width,), generator=gen) * 0.25).half().to(device) for _ in range(n_experts)]
    dn_t = [torch.randint(0, 256, (payload_bytes,), generator=gen, dtype=torch.uint8).to(device) for _ in range(n_experts)]
    dn_suh = [(torch.randn((width,), generator=gen) * 0.25).half().to(device) for _ in range(n_experts)]
    dn_svh = [(torch.randn((h,), generator=gen) * 0.25).half().to(device) for _ in range(n_experts)]

    table = torch.empty((256, 6), dtype=torch.int64)
    for e in range(256):
        idx = e % n_experts
        table[e, 0] = up_t[idx].data_ptr()
        table[e, 1] = up_suh[idx].data_ptr()
        table[e, 2] = up_svh[idx].data_ptr()
        table[e, 3] = dn_t[idx].data_ptr()
        table[e, 4] = dn_suh[idx].data_ptr()
        table[e, 5] = dn_svh[idx].data_ptr()
    refs = (up_t, up_suh, up_svh, dn_t, dn_suh, dn_svh)
    return table.to(device), refs


BUCKETS = (4, 8, 16, 32, 64, 96)
LIVE_TARGETS = (0, 1, 3, 4, 7, 16, 31, 64, 96)


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_ergo_norm_and_residual_gate_live_rows_gpu():
    """GPU oracle: ergo_norm_{pre,post} & ergo_residual_gate bitwise parity, in-place isolation, clamping, NULL."""
    import torch
    from b12x.integration.cuteafd.ergo_residual import (
        compile_ergo_norm_aot,
        compile_ergo_residual_gate_aot,
        residual_gate_coefficients,
    )

    dev = torch.device("cuda")
    h = 8192
    gen = torch.Generator(device="cpu").manual_seed(36901)

    norm_pre_ex = compile_ergo_norm_aot(op="pre", live_rows=False)
    norm_pre_lv = compile_ergo_norm_aot(op="pre", live_rows=True)
    norm_post_ex = compile_ergo_norm_aot(op="post", live_rows=False)
    norm_post_lv = compile_ergo_norm_aot(op="post", live_rows=True)
    gate_ex = compile_ergo_residual_gate_aot(live_rows=False)
    gate_lv = compile_ergo_residual_gate_aot(live_rows=True)

    x_f32_clean = (torch.randn((96, h), generator=gen) * 1.5).float().to(dev)
    x_bf16_clean = (torch.randn((96, h), generator=gen) * 1.5).bfloat16().to(dev)
    br_clean = (torch.randn((96, h), generator=gen) * 0.75).float().to(dev)
    w_pre = (0.5 + torch.rand((h,), generator=gen)).float().to(dev)
    w_post = (0.5 + torch.rand((h,), generator=gen)).float().to(dev)
    b_coef, r_coef = residual_gate_coefficients((torch.randn((h,), generator=gen) * 0.5).float().to(dev))

    for bucket in BUCKETS:
        for live in [x for x in LIVE_TARGETS if x <= bucket]:
            d_live = torch.tensor([live], dtype=torch.int32, device=dev)

            # 1) ergo_norm_pre (F32 -> BF16)
            xp = x_f32_clean[:bucket].clone()
            if live < bucket:
                xp[live:].fill_(float("nan"))
            out_p = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
            norm_pre_lv.launch(xp, w_pre, out_p, d_live, scalars=(bucket,))

            # 2) ergo_norm_post (BF16 -> F32)
            xq = x_bf16_clean[:bucket].clone()
            if live < bucket:
                xq[live:].fill_(float("nan"))
            out_q = torch.full((bucket, h), float("nan"), dtype=torch.float32, device=dev)
            norm_post_lv.launch(xq, w_post, out_q, d_live, scalars=(bucket,))

            # 3) ergo_residual_gate (disjoint AND in-place out == residual)
            br = br_clean[:bucket].clone()
            res_disj = x_f32_clean[:bucket].clone()
            res_inp = x_f32_clean[:bucket].clone()
            if live < bucket:
                br[live:].fill_(float("nan"))
                res_disj[live:].fill_(float("nan"))
                res_inp[live:].fill_(float("nan"))
            out_g = torch.full((bucket, h), float("nan"), dtype=torch.float32, device=dev)
            gate_lv.launch(br, res_disj, b_coef, r_coef, out_g, d_live, scalars=(bucket,))
            gate_lv.launch(br, res_inp, b_coef, r_coef, res_inp, d_live, scalars=(bucket,))
            torch.cuda.synchronize()

            if live > 0:
                ref_p = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                ref_q = torch.empty((live, h), dtype=torch.float32, device=dev)
                ref_g = torch.empty((live, h), dtype=torch.float32, device=dev)
                norm_pre_ex.launch(x_f32_clean[:live], w_pre, ref_p, scalars=(live,))
                norm_post_ex.launch(x_bf16_clean[:live], w_post, ref_q, scalars=(live,))
                gate_ex.launch(br_clean[:live], x_f32_clean[:live], b_coef, r_coef, ref_g, scalars=(live,))
                torch.cuda.synchronize()
                _assert_finite_nonzero(out_p[:live], f"norm_pre b={bucket} l={live}")
                _assert_finite_nonzero(out_q[:live], f"norm_post b={bucket} l={live}")
                _assert_finite_nonzero(out_g[:live], f"gate b={bucket} l={live}")
                _assert_bits_equal(out_p[:live], ref_p, f"norm_pre b={bucket} l={live}")
                _assert_bits_equal(out_q[:live], ref_q, f"norm_post b={bucket} l={live}")
                _assert_bits_equal(out_g[:live], ref_g, f"gate disj b={bucket} l={live}")
                _assert_bits_equal(res_inp[:live], ref_g, f"gate inplace b={bucket} l={live}")
            if live < bucket:
                assert torch.isnan(out_p[live:].float()).all()
                assert torch.isnan(out_q[live:]).all()
                assert torch.isnan(out_g[live:]).all()
                assert torch.isnan(res_inp[live:]).all()

    # Clamping (> bucket -> bucket, negative -> 0) and NULL fallback (-> bucket).
    bucket = 16
    ref_p = torch.empty((bucket, h), dtype=torch.bfloat16, device=dev)
    ref_q = torch.empty((bucket, h), dtype=torch.float32, device=dev)
    ref_g = torch.empty((bucket, h), dtype=torch.float32, device=dev)
    norm_pre_ex.launch(x_f32_clean[:bucket], w_pre, ref_p, scalars=(bucket,))
    norm_post_ex.launch(x_bf16_clean[:bucket], w_post, ref_q, scalars=(bucket,))
    gate_ex.launch(br_clean[:bucket], x_f32_clean[:bucket], b_coef, r_coef, ref_g, scalars=(bucket,))
    torch.cuda.synchronize()

    for tag, d_val in (("gt_bucket", torch.tensor([999], dtype=torch.int32, device=dev)), ("null", None)):
        op = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
        oq = torch.full((bucket, h), float("nan"), dtype=torch.float32, device=dev)
        og = torch.full((bucket, h), float("nan"), dtype=torch.float32, device=dev)
        if d_val is None:
            _launch_with_null_live(norm_pre_lv, x_f32_clean[:bucket], w_pre, op, None, scalars=(bucket,))
            _launch_with_null_live(norm_post_lv, x_bf16_clean[:bucket], w_post, oq, None, scalars=(bucket,))
            _launch_with_null_live(gate_lv, br_clean[:bucket], x_f32_clean[:bucket], b_coef, r_coef, og, None,
                                   scalars=(bucket,))
        else:
            norm_pre_lv.launch(x_f32_clean[:bucket], w_pre, op, d_val, scalars=(bucket,))
            norm_post_lv.launch(x_bf16_clean[:bucket], w_post, oq, d_val, scalars=(bucket,))
            gate_lv.launch(br_clean[:bucket], x_f32_clean[:bucket], b_coef, r_coef, og, d_val, scalars=(bucket,))
        torch.cuda.synchronize()
        _assert_bits_equal(op, ref_p, f"norm_pre {tag}")
        _assert_bits_equal(oq, ref_q, f"norm_post {tag}")
        _assert_bits_equal(og, ref_g, f"gate {tag}")

    d_neg = torch.tensor([-7], dtype=torch.int32, device=dev)
    op = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
    oq = torch.full((bucket, h), float("nan"), dtype=torch.float32, device=dev)
    og = torch.full((bucket, h), float("nan"), dtype=torch.float32, device=dev)
    norm_pre_lv.launch(x_f32_clean[:bucket], w_pre, op, d_neg, scalars=(bucket,))
    norm_post_lv.launch(x_bf16_clean[:bucket], w_post, oq, d_neg, scalars=(bucket,))
    gate_lv.launch(br_clean[:bucket], x_f32_clean[:bucket], b_coef, r_coef, og, d_neg, scalars=(bucket,))
    torch.cuda.synchronize()
    assert torch.isnan(op.float()).all() and torch.isnan(oq).all() and torch.isnan(og).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("heads", [32, 64])
@pytest.mark.parametrize("kv_cache", ["bf16", "fp8", "i8"])
def test_ergo_qkv_post_attention_and_swa_commit_live_rows_gpu(heads: int, kv_cache: str):
    """GPU oracle: ergo_qkv_post, ergo_attention (full/swa), ergo_swa_commit across buckets, sentinels, -1 skips."""
    import torch
    from b12x.integration.cuteafd import ergo_attention as ea

    dev = torch.device("cuda")
    kv_heads = heads // 8
    qkv_width = (heads + 2 * kv_heads) * 128
    gen = torch.Generator(device="cpu").manual_seed(36910 + heads + hash(kv_cache) % 97)

    fpost_ex = ea.compile_ergo_qkv_post_aot(heads=heads, kind="full", kv_cache=kv_cache, live_rows=False)
    fpost_lv = ea.compile_ergo_qkv_post_aot(heads=heads, kind="full", kv_cache=kv_cache, live_rows=True)
    spost_ex = ea.compile_ergo_qkv_post_aot(heads=heads, kind="swa", kv_cache=kv_cache, live_rows=False)
    spost_lv = ea.compile_ergo_qkv_post_aot(heads=heads, kind="swa", kv_cache=kv_cache, live_rows=True)
    fattn_ex = ea.compile_ergo_attention_aot(heads=heads, kind="full", kv_cache=kv_cache, live_rows=False)
    fattn_lv = ea.compile_ergo_attention_aot(heads=heads, kind="full", kv_cache=kv_cache, live_rows=True)
    sattn_ex = ea.compile_ergo_attention_aot(heads=heads, kind="swa", kv_cache=kv_cache, live_rows=False)
    sattn_lv = ea.compile_ergo_attention_aot(heads=heads, kind="swa", kv_cache=kv_cache, live_rows=True)
    commit_ex = ea.compile_ergo_swa_commit_aot(heads=heads, kv_cache=kv_cache, live_rows=False)
    commit_lv = ea.compile_ergo_swa_commit_aot(heads=heads, kv_cache=kv_cache, live_rows=True)

    rec_bytes = int(fpost_ex.geometry["record_bytes"])
    qw = (0.5 + torch.rand((128,), generator=gen)).float().to(dev)
    kw = (0.5 + torch.rand((128,), generator=gen)).float().to(dev)
    qkv_clean = (torch.randn((96, qkv_width), generator=gen) * 0.5).bfloat16().to(dev)
    pos_table = torch.arange(1024, dtype=torch.int64, device=dev)
    cos_t, sin_t = ea.rotary_tables(pos_table)

    # Pre-populate a 4-page full KV pool and 2-ring SWA pool (with sentinel guard page/ring at tail).
    full_pool_init = _kv_record_tensor(4 * 64, rec_bytes, kv_cache, dev, fill_byte=0xA5)
    seed_pos = torch.arange(192, dtype=torch.int64, device=dev)
    seed_qkv = (torch.randn((192, qkv_width), generator=gen) * 0.5).bfloat16().to(dev)
    seed_q = torch.empty((192, heads, 128), dtype=torch.bfloat16, device=dev)
    fpost_ex.launch(seed_qkv, qw, kw, seed_pos, cos_t, sin_t, seed_pos, seed_q, full_pool_init, scalars=(192,))

    ring_init = _kv_record_tensor(2 * 576, rec_bytes, kv_cache, dev, fill_byte=0xA5)
    seed_ring_qkv = (torch.randn((576, qkv_width), generator=gen) * 0.5).bfloat16().to(dev)
    seed_ring_pos = torch.arange(576, dtype=torch.int64, device=dev)
    spost_ex.launch(seed_ring_qkv, qw, kw, seed_ring_pos, cos_t, sin_t, seed_ring_pos,
                    torch.empty((576, heads, 128), dtype=torch.bfloat16, device=dev), ring_init, scalars=(576,))
    torch.cuda.synchronize()

    # Decode batch rows at positions 96..191 (full: writing slots 96..191, attending 0..pos).
    pos_full_clean = torch.arange(96, 192, dtype=torch.int64, device=dev)
    slots_full_clean = pos_full_clean.clone()
    slots_full_clean[0] = -1  # verify active -1 slot skip on row 0
    pt_per_row_clean = torch.tensor([[0, 1, 2]] * 96, dtype=torch.int32, device=dev)
    pt_shared = torch.tensor([0, 1, 2], dtype=torch.int32, device=dev)

    # SWA batch rows past ring wrap (positions 580..675, ring 0).
    pos_swa_clean = torch.arange(580, 580 + 96, dtype=torch.int64, device=dev)
    step_slots_clean = torch.arange(96, dtype=torch.int64, device=dev)
    ring_slots_clean = pos_swa_clean % 576
    seq_first_clean = torch.zeros((96,), dtype=torch.int32, device=dev)

    for bucket in (4, 16, 32, 64, 96):
        for live in [x for x in (0, 1, 3, 7, 16, 31, 64, 96) if x <= bucket]:
            d_live = torch.tensor([live], dtype=torch.int32, device=dev)

            # ---- Full qkv_post + full attention (per-row and shared page table) ----
            qkv_in = qkv_clean[:bucket].clone()
            pos_in = pos_full_clean[:bucket].clone()
            slots_in = slots_full_clean[:bucket].clone()
            pt_in = pt_per_row_clean[:bucket].clone()
            if live < bucket:
                qkv_in[live:].fill_(float("nan"))
                pos_in[live:].fill_(999_999)
                slots_in[live:].fill_(999_999_999)
                pt_in[live:].fill_(999_999_999)

            q_lv = torch.full((bucket, heads, 128), float("nan"), dtype=torch.bfloat16, device=dev)
            pool_lv = full_pool_init.clone()
            fpost_lv.launch(qkv_in, qw, kw, pos_in, cos_t, sin_t, slots_in, q_lv, pool_lv, d_live, scalars=(bucket,))
            out_per = torch.full((bucket, heads, 128), float("nan"), dtype=torch.bfloat16, device=dev)
            out_shr = torch.full((bucket, heads, 128), float("nan"), dtype=torch.bfloat16, device=dev)
            fattn_lv.launch(q_lv, pool_lv, pos_in, pt_in, out_per, d_live, scalars=(bucket, 3))
            fattn_lv.launch(q_lv, pool_lv, pos_in, pt_shared, out_shr, d_live, scalars=(bucket, 0))

            # ---- SWA qkv_post + SWA attention + SWA commit ----
            pos_s = pos_swa_clean[:bucket].clone()
            ss_in = step_slots_clean[:bucket].clone()
            rs_in = ring_slots_clean[:bucket].clone()
            commit_rs_in = ring_slots_clean[:bucket].clone()
            sf_in = seq_first_clean[:bucket].clone()
            if live > 0:
                commit_rs_in[0] = -1  # active -1 ring slot skip on row 0 for commit
            if live < bucket:
                pos_s[live:].fill_(999_999)
                ss_in[live:].fill_(999_999_999)
                rs_in[live:].fill_(999_999_999)
                commit_rs_in[live:].fill_(999_999_999)
                sf_in[live:].fill_(-999)

            qs_lv = torch.full((bucket, heads, 128), float("nan"), dtype=torch.bfloat16, device=dev)
            step_lv = _kv_record_tensor(bucket, rec_bytes, kv_cache, dev, fill_byte=0xA5)
            spost_lv.launch(qkv_in, qw, kw, pos_s, cos_t, sin_t, ss_in, qs_lv, step_lv, d_live, scalars=(bucket,))
            ring_lv = ring_init.clone()
            outs_lv = torch.full((bucket, heads, 128), float("nan"), dtype=torch.bfloat16, device=dev)
            sattn_lv.launch(qs_lv, step_lv, ring_lv, pos_s, rs_in, sf_in, outs_lv, d_live, scalars=(bucket,))
            commit_lv.launch(step_lv, ring_lv, commit_rs_in, sf_in, d_live, scalars=(bucket,))
            torch.cuda.synchronize()

            if live > 0:
                q_rf = torch.empty((live, heads, 128), dtype=torch.bfloat16, device=dev)
                pool_rf = full_pool_init.clone()
                fpost_ex.launch(qkv_clean[:live], qw, kw, pos_full_clean[:live], cos_t, sin_t,
                                slots_full_clean[:live], q_rf, pool_rf, scalars=(live,))
                out_per_rf = torch.empty((live, heads, 128), dtype=torch.bfloat16, device=dev)
                out_shr_rf = torch.empty((live, heads, 128), dtype=torch.bfloat16, device=dev)
                fattn_ex.launch(q_rf, pool_rf, pos_full_clean[:live], pt_per_row_clean[:live], out_per_rf,
                                scalars=(live, 3))
                fattn_ex.launch(q_rf, pool_rf, pos_full_clean[:live], pt_shared, out_shr_rf, scalars=(live, 0))

                qs_rf = torch.empty((live, heads, 128), dtype=torch.bfloat16, device=dev)
                step_rf = _kv_record_tensor(live, rec_bytes, kv_cache, dev, fill_byte=0xA5)
                spost_ex.launch(qkv_clean[:live], qw, kw, pos_swa_clean[:live], cos_t, sin_t,
                                step_slots_clean[:live], qs_rf, step_rf, scalars=(live,))
                ring_rf = ring_init.clone()
                commit_rs_rf = ring_slots_clean[:live].clone()
                commit_rs_rf[0] = -1
                outs_rf = torch.empty((live, heads, 128), dtype=torch.bfloat16, device=dev)
                sattn_ex.launch(qs_rf, step_rf, ring_rf, pos_swa_clean[:live], ring_slots_clean[:live],
                                seq_first_clean[:live], outs_rf, scalars=(live,))
                commit_ex.launch(step_rf, ring_rf, commit_rs_rf, seq_first_clean[:live], scalars=(live,))
                torch.cuda.synchronize()

                _assert_finite_nonzero(q_lv[:live], f"fpost q h={heads} kv={kv_cache} b={bucket} l={live}")
                _assert_finite_nonzero(out_per[:live], f"fattn per h={heads} kv={kv_cache} b={bucket} l={live}")
                _assert_finite_nonzero(outs_lv[:live], f"sattn h={heads} kv={kv_cache} b={bucket} l={live}")
                _assert_bits_equal(q_lv[:live], q_rf, f"fpost q b={bucket} l={live}")
                assert torch.equal(pool_lv.view(torch.uint8), pool_rf.view(torch.uint8)), f"fpost pool b={bucket} l={live}"
                # Row 0 had slot=-1 so slot 96 in pool_lv must equal full_pool_init[96].
                assert torch.equal(pool_lv.view(torch.uint8)[96], full_pool_init.view(torch.uint8)[96])
                _assert_bits_equal(out_per[:live], out_per_rf, f"fattn per b={bucket} l={live}")
                _assert_bits_equal(out_shr[:live], out_shr_rf, f"fattn shr b={bucket} l={live}")
                _assert_bits_equal(qs_lv[:live], qs_rf, f"spost q b={bucket} l={live}")
                assert torch.equal(step_lv.view(torch.uint8)[:live], step_rf.view(torch.uint8))
                _assert_bits_equal(outs_lv[:live], outs_rf, f"sattn b={bucket} l={live}")
                assert torch.equal(ring_lv.view(torch.uint8), ring_rf.view(torch.uint8)), f"commit b={bucket} l={live}"
                # Row 0 had commit_rs=-1 so ring slot 4 must equal ring_init[4].
                assert torch.equal(ring_lv.view(torch.uint8)[4], ring_init.view(torch.uint8)[4])
            else:
                assert torch.equal(pool_lv.view(torch.uint8), full_pool_init.view(torch.uint8))
                assert torch.equal(ring_lv.view(torch.uint8), ring_init.view(torch.uint8))

            if live < bucket:
                assert torch.isnan(q_lv[live:].float()).all()
                assert torch.isnan(out_per[live:].float()).all()
                assert torch.isnan(out_shr[live:].float()).all()
                assert torch.isnan(qs_lv[live:].float()).all()
                assert torch.isnan(outs_lv[live:].float()).all()
                assert (step_lv.view(torch.uint8)[live:] == 0xA5).all()
                assert (pool_lv.view(torch.uint8)[3 * 64 :] == 0xA5).all()
                assert (ring_lv.view(torch.uint8)[576:] == 0xA5).all()

    # Verify active negative query position (-1) skips RoPE cleanly on SWA qkv_post.
    if heads == 64:
        pos_neg = pos_swa_clean[:16].clone()
        pos_neg[0] = -1
        pos_neg[4:].fill_(999_999)
        qs_n_lv = torch.full((16, heads, 128), float("nan"), dtype=torch.bfloat16, device=dev)
        st_n_lv = _kv_record_tensor(16, rec_bytes, kv_cache, dev, fill_byte=0xA5)
        qs_n_rf = torch.empty((4, heads, 128), dtype=torch.bfloat16, device=dev)
        st_n_rf = _kv_record_tensor(4, rec_bytes, kv_cache, dev, fill_byte=0xA5)
        spost_lv.launch(qkv_clean[:16], qw, kw, pos_neg, cos_t, sin_t, step_slots_clean[:16], qs_n_lv, st_n_lv,
                        torch.tensor([4], dtype=torch.int32, device=dev), scalars=(16,))
        spost_ex.launch(qkv_clean[:4], qw, kw, pos_neg[:4], cos_t, sin_t, step_slots_clean[:4], qs_n_rf, st_n_rf,
                        scalars=(4,))
        torch.cuda.synchronize()
        _assert_bits_equal(qs_n_lv[:4], qs_n_rf, f"spost neg_pos {kv_cache}")
        assert torch.equal(st_n_lv.view(torch.uint8)[:4], st_n_rf.view(torch.uint8))
        assert torch.isnan(qs_n_lv[4:].float()).all()

    # SWA commit shadow-prevention check: active row 0 (live=4) must NOT be shadowed by padded row 576 (bucket=580).
    if heads == 64 and kv_cache == "bf16":
        bucket_sh = 580
        live_sh = 4
        step_sh = _kv_record_tensor(bucket_sh, rec_bytes, kv_cache, dev, fill_byte=0x3C)
        step_sh.view(torch.uint8)[:live_sh].fill_(0x77)
        ring_sh = _kv_record_tensor(576, rec_bytes, kv_cache, dev, fill_byte=0xA5)
        rslots_sh = torch.arange(bucket_sh, dtype=torch.int64, device=dev) % 576
        sf_sh = torch.zeros((bucket_sh,), dtype=torch.int32, device=dev)
        commit_lv.launch(step_sh, ring_sh, rslots_sh, sf_sh,
                         torch.tensor([live_sh], dtype=torch.int32, device=dev), scalars=(bucket_sh,))
        torch.cuda.synchronize()
        assert (ring_sh.view(torch.uint8)[:live_sh] == 0x77).all(), "padded row at r+576 shadowed active commit"
        assert (ring_sh.view(torch.uint8)[live_sh:] == 0xA5).all()

    # Clamping (> bucket, negative) and NULL fallback on full attention + SWA commit.
    bucket = 16
    q_rf = torch.empty((bucket, heads, 128), dtype=torch.bfloat16, device=dev)
    pool_rf = full_pool_init.clone()
    fpost_ex.launch(qkv_clean[:bucket], qw, kw, pos_full_clean[:bucket], cos_t, sin_t,
                    slots_full_clean[:bucket], q_rf, pool_rf, scalars=(bucket,))
    out_rf = torch.empty((bucket, heads, 128), dtype=torch.bfloat16, device=dev)
    fattn_ex.launch(q_rf, pool_rf, pos_full_clean[:bucket], pt_shared, out_rf, scalars=(bucket, 0))
    torch.cuda.synchronize()

    for tag, d_val in (("gt_bucket", torch.tensor([999], dtype=torch.int32, device=dev)), ("null", None)):
        q_t = torch.full((bucket, heads, 128), float("nan"), dtype=torch.bfloat16, device=dev)
        pool_t = full_pool_init.clone()
        out_t = torch.full((bucket, heads, 128), float("nan"), dtype=torch.bfloat16, device=dev)
        if d_val is None:
            _launch_with_null_live(fpost_lv, qkv_clean[:bucket], qw, kw, pos_full_clean[:bucket], cos_t, sin_t,
                                   slots_full_clean[:bucket], q_t, pool_t, None, scalars=(bucket,))
            _launch_with_null_live(fattn_lv, q_t, pool_t, pos_full_clean[:bucket], pt_shared, out_t, None,
                                   scalars=(bucket, 0))
        else:
            fpost_lv.launch(qkv_clean[:bucket], qw, kw, pos_full_clean[:bucket], cos_t, sin_t,
                            slots_full_clean[:bucket], q_t, pool_t, d_val, scalars=(bucket,))
            fattn_lv.launch(q_t, pool_t, pos_full_clean[:bucket], pt_shared, out_t, d_val, scalars=(bucket, 0))
        torch.cuda.synchronize()
        _assert_bits_equal(q_t, q_rf, f"fpost {tag}")
        _assert_bits_equal(out_t, out_rf, f"fattn {tag}")
        assert torch.equal(pool_t.view(torch.uint8), pool_rf.view(torch.uint8))

    # Negative live_rows clamps to 0.
    d_neg = torch.tensor([-9], dtype=torch.int32, device=dev)
    q_n = torch.full((bucket, heads, 128), float("nan"), dtype=torch.bfloat16, device=dev)
    pool_n = full_pool_init.clone()
    out_n = torch.full((bucket, heads, 128), float("nan"), dtype=torch.bfloat16, device=dev)
    fpost_lv.launch(qkv_clean[:bucket], qw, kw, pos_full_clean[:bucket], cos_t, sin_t,
                    slots_full_clean[:bucket], q_n, pool_n, d_neg, scalars=(bucket,))
    fattn_lv.launch(q_n, pool_n, pos_full_clean[:bucket], pt_shared, out_n, d_neg, scalars=(bucket, 0))
    torch.cuda.synchronize()
    assert torch.isnan(q_n.float()).all() and torch.isnan(out_n.float()).all()
    assert torch.equal(pool_n.view(torch.uint8), full_pool_init.view(torch.uint8))


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("kv_cache", ["bf16", "fp8", "i8"])
def test_ergo_attention_big_pid_64bit_addressing_live_rows_gpu(kv_cache: str):
    """Big-pid >2 GiB 64-bit addressing check for live full KV (qkv_post + attention) and SWA ring (+ commit)."""
    import gc
    import torch
    from b12x.integration.cuteafd import ergo_attention as ea

    dev = torch.device("cuda")
    heads = 64
    kv_heads = heads // 8
    qkv_width = (heads + 2 * kv_heads) * 128
    gen = torch.Generator(device="cpu").manual_seed(36920 + hash(kv_cache) % 97)

    fpost_ex = ea.compile_ergo_qkv_post_aot(heads=heads, kind="full", kv_cache=kv_cache, live_rows=False)
    fpost_lv = ea.compile_ergo_qkv_post_aot(heads=heads, kind="full", kv_cache=kv_cache, live_rows=True)
    fattn_ex = ea.compile_ergo_attention_aot(heads=heads, kind="full", kv_cache=kv_cache, live_rows=False)
    fattn_lv = ea.compile_ergo_attention_aot(heads=heads, kind="full", kv_cache=kv_cache, live_rows=True)
    spost_ex = ea.compile_ergo_qkv_post_aot(heads=heads, kind="swa", kv_cache=kv_cache, live_rows=False)
    spost_lv = ea.compile_ergo_qkv_post_aot(heads=heads, kind="swa", kv_cache=kv_cache, live_rows=True)
    sattn_ex = ea.compile_ergo_attention_aot(heads=heads, kind="swa", kv_cache=kv_cache, live_rows=False)
    sattn_lv = ea.compile_ergo_attention_aot(heads=heads, kind="swa", kv_cache=kv_cache, live_rows=True)
    commit_lv = ea.compile_ergo_swa_commit_aot(heads=heads, kv_cache=kv_cache, live_rows=True)

    rec_bytes = int(fpost_ex.geometry["record_bytes"])
    page_bytes = 64 * rec_bytes
    pages_past_2gb = (2**31) // page_bytes + 32
    assert pages_past_2gb * page_bytes > 2**31

    qw = (0.5 + torch.rand((128,), generator=gen)).float().to(dev)
    kw = (0.5 + torch.rand((128,), generator=gen)).float().to(dev)
    n_tok = 70
    qkv_all = (torch.randn((n_tok, qkv_width), generator=gen) * 0.5).bfloat16().to(dev)
    pos_all = torch.arange(n_tok, dtype=torch.int64, device=dev)
    cos_t, sin_t = ea.rotary_tables(pos_all)

    # Low-pool exact reference (2 pages).
    low_pool = _kv_record_tensor(2 * 64, rec_bytes, kv_cache, dev, fill_byte=0)
    low_pages = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    q_low = torch.empty((n_tok, heads, 128), dtype=torch.bfloat16, device=dev)
    fpost_ex.launch(qkv_all, qw, kw, pos_all, cos_t, sin_t, pos_all, q_low, low_pool, scalars=(n_tok,))
    out_low = torch.empty_like(q_low)
    fattn_ex.launch(q_low, low_pool, pos_all, low_pages, out_low, scalars=(n_tok, 0))
    torch.cuda.synchronize()

    # Big-pool (>2 GiB): write prefix 0..64 then run live padded decode bucket=16, live=5 (rows 65..69) with poisoned tail!
    high_pages = torch.tensor([pages_past_2gb, pages_past_2gb + 3], dtype=torch.int32, device=dev)
    total_slots = (pages_past_2gb + 6) * 64
    big_pool = torch.empty((total_slots, rec_bytes // 2), dtype=torch.bfloat16, device=dev) if kv_cache == "bf16" else \
        torch.empty((total_slots, rec_bytes), dtype=torch.uint8, device=dev)
    prefix_n = 65
    prefix_slots = high_pages[pos_all[:prefix_n] // 64].to(torch.int64) * 64 + (pos_all[:prefix_n] % 64)
    fpost_ex.launch(qkv_all[:prefix_n], qw, kw, pos_all[:prefix_n], cos_t, sin_t, prefix_slots,
                    torch.empty((prefix_n, heads, 128), dtype=torch.bfloat16, device=dev), big_pool, scalars=(prefix_n,))

    bucket, live = 16, 5
    qkv_b = torch.full((bucket, qkv_width), float("nan"), dtype=torch.bfloat16, device=dev)
    qkv_b[:live].copy_(qkv_all[prefix_n:prefix_n + live])
    pos_b = torch.full((bucket,), 999_999, dtype=torch.int64, device=dev)
    pos_b[:live].copy_(pos_all[prefix_n:prefix_n + live])
    slots_b = torch.full((bucket,), 999_999_999, dtype=torch.int64, device=dev)
    slots_b[:live].copy_(high_pages[pos_all[prefix_n:prefix_n + live] // 64].to(torch.int64) * 64 +
                         (pos_all[prefix_n:prefix_n + live] % 64))
    q_b = torch.full((bucket, heads, 128), float("nan"), dtype=torch.bfloat16, device=dev)
    out_b = torch.full((bucket, heads, 128), float("nan"), dtype=torch.bfloat16, device=dev)
    d_live = torch.tensor([live], dtype=torch.int32, device=dev)
    fpost_lv.launch(qkv_b, qw, kw, pos_b, cos_t, sin_t, slots_b, q_b, big_pool, d_live, scalars=(bucket,))
    fattn_lv.launch(q_b, big_pool, pos_b, high_pages, out_b, d_live, scalars=(bucket, 0))
    torch.cuda.synchronize()
    _assert_bits_equal(q_b[:live], q_low[prefix_n:prefix_n + live], f"big-pid full qkv_post {kv_cache}")
    _assert_bits_equal(out_b[:live], out_low[prefix_n:prefix_n + live], f"big-pid full attn {kv_cache}")
    assert torch.isnan(q_b[live:].float()).all() and torch.isnan(out_b[live:].float()).all()

    # SWA ring >2 GiB using the same allocated big_pool storage (park ring past 2^31 / rec_bytes).
    ring_idx_past_2gb = (2**31) // (576 * rec_bytes) + 2
    ring_base_slot = ring_idx_past_2gb * 576
    assert ring_base_slot * rec_bytes > 2**31
    assert ring_base_slot + 576 <= total_slots

    low_ring = _kv_record_tensor(576, rec_bytes, kv_cache, dev, fill_byte=0)
    step_all = _kv_record_tensor(n_tok, rec_bytes, kv_cache, dev, fill_byte=0)
    qs_low = torch.empty((n_tok, heads, 128), dtype=torch.bfloat16, device=dev)
    spost_ex.launch(qkv_all, qw, kw, pos_all, cos_t, sin_t, pos_all, qs_low, step_all, scalars=(n_tok,))
    # Commit prefix 0..64 into both low_ring and big_pool[ring_base_slot..].
    low_ring.view(torch.uint8)[:prefix_n].copy_(step_all.view(torch.uint8)[:prefix_n])
    big_pool.view(torch.uint8)[ring_base_slot : ring_base_slot + prefix_n].copy_(step_all.view(torch.uint8)[:prefix_n])

    outs_low = torch.empty((live, heads, 128), dtype=torch.bfloat16, device=dev)
    sattn_ex.launch(qs_low[prefix_n:prefix_n + live], step_all[prefix_n:prefix_n + live], low_ring,
                    pos_all[prefix_n:prefix_n + live], pos_all[prefix_n:prefix_n + live],
                    torch.zeros((live,), dtype=torch.int32, device=dev), outs_low, scalars=(live,))

    step_b = _kv_record_tensor(bucket, rec_bytes, kv_cache, dev, fill_byte=0xA5)
    step_slots_b = torch.full((bucket,), 999_999_999, dtype=torch.int64, device=dev)
    step_slots_b[:live].copy_(torch.arange(live, dtype=torch.int64, device=dev))
    rslots_b = torch.full((bucket,), 999_999_999, dtype=torch.int64, device=dev)
    rslots_b[:live].copy_(ring_base_slot + pos_all[prefix_n:prefix_n + live])
    sf_b = torch.full((bucket,), -999, dtype=torch.int32, device=dev)
    sf_b[:live].zero_()
    qs_b = torch.full((bucket, heads, 128), float("nan"), dtype=torch.bfloat16, device=dev)
    outs_b = torch.full((bucket, heads, 128), float("nan"), dtype=torch.bfloat16, device=dev)
    spost_lv.launch(qkv_b, qw, kw, pos_b, cos_t, sin_t, step_slots_b, qs_b, step_b, d_live, scalars=(bucket,))
    sattn_lv.launch(qs_b, step_b, big_pool, pos_b, rslots_b, sf_b, outs_b, d_live, scalars=(bucket,))
    commit_lv.launch(step_b, big_pool, rslots_b, sf_b, d_live, scalars=(bucket,))
    torch.cuda.synchronize()
    _assert_bits_equal(qs_b[:live], qs_low[prefix_n:prefix_n + live], f"big-pid swa qkv_post {kv_cache}")
    _assert_bits_equal(outs_b[:live], outs_low, f"big-pid swa attn {kv_cache}")
    assert torch.equal(
        big_pool.view(torch.uint8)[ring_base_slot + prefix_n : ring_base_slot + prefix_n + live],
        step_all.view(torch.uint8)[prefix_n : prefix_n + live],
    )
    assert torch.isnan(outs_b[live:].float()).all()
    del big_pool
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("fmt", ["bf16", "fp8", "nvfp4", "nvfp4r", "i8", "i8r"])
def test_ergo_tp_combine_live_rows_gpu(fmt: str):
    """GPU oracle: ergo_tp_combine across formats, ranks=1/2/6, permuted row_map, masked slots, sentinels, clamping."""
    import torch
    from b12x.integration.cuteafd.ergo_tp import compile_ergo_tp_combine_aot

    dev = torch.device("cuda")
    h, topk = 8192, 8
    gen = torch.Generator(device="cpu").manual_seed(36930 + hash(fmt) % 97)
    prog_ex = compile_ergo_tp_combine_aot(format=fmt, live_rows=False)
    prog_lv = compile_ergo_tp_combine_aot(format=fmt, live_rows=True)

    # Record geometry per rank partial.
    if fmt == "bf16":
        dtype_p, cols_p = torch.bfloat16, h
    elif fmt == "fp8":
        dtype_p, cols_p = torch.uint8, h + h // 32
    elif fmt in ("nvfp4r", "i8", "i8r"):
        from b12x.moe._shared.kernels.w4a16.expert_partial import partial_row_bytes
        from .test_cuteafd_tp_replies import _encode
        dtype_p, cols_p = torch.uint8, partial_row_bytes(h, fmt)
    else:
        dtype_p, cols_p = torch.uint8, h // 2 + h // 16

    max_b = 96
    max_ranks = 6
    rank_clean = []
    for _ in range(max_ranks):
        if fmt == "bf16":
            rank_clean.append((torch.randn((max_b, topk, cols_p), generator=gen) * 0.5).bfloat16().to(dev))
        elif fmt == "fp8":
            p_raw = (torch.randn((max_b, topk, h), generator=gen) * 0.5).bfloat16().to(dev)
            rank_clean.append(_encode_wire_input_fp8(p_raw.reshape(-1, h)).view(max_b, topk, cols_p))
        elif fmt in ("nvfp4r", "i8", "i8r"):
            # Real records from the CPU reference codec; routes span 2^0..2^-21 (row scales).
            p_raw = torch.randn((max_b, topk, h), generator=gen) * torch.exp2(-3.0 * torch.arange(topk))[:, None]
            rank_clean.append(_encode(p_raw, fmt).to(dev))
        else:
            # Valid E2M1 payload bytes + valid E4M3 positive scales.
            pay = torch.randint(0, 256, (max_b, topk, h // 2), generator=gen, dtype=torch.uint8).to(dev)
            sc = torch.randint(0x20, 0x48, (max_b, topk, h // 16), generator=gen, dtype=torch.uint8).to(dev)
            rank_clean.append(torch.cat([pay, sc], dim=-1).contiguous())

    ids_clean = torch.randint(0, 256, (max_b, topk), generator=gen, dtype=torch.int32).to(dev)
    ids_clean[0, 0] = -1  # active masked slot (0xFFFFFFFF when viewed as uint32)
    ids_clean[0, 7] = 256  # active OOB masked slot
    w_clean = (torch.rand((max_b, topk), generator=gen) * 0.5 + 0.1).float().to(dev)
    scale = (0.5 + torch.rand((256, h), generator=gen)).float().to(dev)

    for ranks in (1, 2, 6):
        for bucket in (4, 16, 32, 64, 96):
            for live in [x for x in (0, 1, 3, 16, 31, 64, 96) if x <= bucket]:
                # Build permuted row_map on 0..live and zero-padded poison on live..bucket (would alias row 0 if read!).
                rm_lv = torch.zeros((bucket,), dtype=torch.int32, device=dev)
                if live > 0:
                    perm = torch.arange(live - 1, -1, -1, dtype=torch.int32, device=dev)
                    rm_lv[:live].copy_(perm)
                rank_lv = [r[:bucket].clone() for r in rank_clean[:ranks]]
                ids_lv = ids_clean[:bucket].clone()
                w_lv = w_clean[:bucket].clone()
                if live < bucket:
                    for r in rank_lv:
                        if fmt == "bf16":
                            r[live:].fill_(float("nan"))
                        else:
                            r[live:].fill_(0xFF)
                    ids_lv[live:].fill_(999_999)
                    w_lv[live:].fill_(float("nan"))
                table_lv = torch.tensor([r.data_ptr() for r in rank_lv], dtype=torch.int64, device=dev)
                out_lv = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
                d_live = torch.tensor([live], dtype=torch.int32, device=dev)
                prog_lv.launch(table_lv, rm_lv.view(torch.uint32), ids_lv.view(torch.uint32), w_lv, scale, out_lv,
                               d_live, scalars=(ranks, bucket, bucket))
                torch.cuda.synchronize()

                if live > 0:
                    rank_rf = [r[:live].contiguous() for r in rank_clean[:ranks]]
                    table_rf = torch.tensor([r.data_ptr() for r in rank_rf], dtype=torch.int64, device=dev)
                    out_rf = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                    prog_ex.launch(table_rf, rm_lv[:live].view(torch.uint32), ids_clean[:live].view(torch.uint32),
                                   w_clean[:live], scale, out_rf, scalars=(ranks, live, live))
                    torch.cuda.synchronize()
                    _assert_finite_nonzero(out_lv[:live], f"tp_combine {fmt} r={ranks} b={bucket} l={live}")
                    _assert_bits_equal(out_lv[:live], out_rf, f"tp_combine {fmt} r={ranks} b={bucket} l={live}")
                if live < bucket:
                    assert torch.isnan(out_lv[live:].float()).all()

    # Clamping (> bucket, negative) and NULL fallback.
    bucket, ranks = 16, 2
    rm = torch.arange(bucket, dtype=torch.int32, device=dev).view(torch.uint32)
    table = torch.tensor([r[:bucket].data_ptr() for r in rank_clean[:ranks]], dtype=torch.int64, device=dev)
    out_rf = torch.empty((bucket, h), dtype=torch.bfloat16, device=dev)
    prog_ex.launch(table, rm, ids_clean[:bucket].view(torch.uint32), w_clean[:bucket], scale, out_rf,
                   scalars=(ranks, bucket, bucket))
    torch.cuda.synchronize()

    for tag, d_val in (("gt_bucket", torch.tensor([999], dtype=torch.int32, device=dev)), ("null", None)):
        out_t = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
        if d_val is None:
            _launch_with_null_live(prog_lv, table, rm, ids_clean[:bucket].view(torch.uint32), w_clean[:bucket], scale,
                                   out_t, None, scalars=(ranks, bucket, bucket))
        else:
            prog_lv.launch(table, rm, ids_clean[:bucket].view(torch.uint32), w_clean[:bucket], scale, out_t, d_val,
                           scalars=(ranks, bucket, bucket))
        torch.cuda.synchronize()
        _assert_bits_equal(out_t, out_rf, f"tp_combine {fmt} {tag}")

    out_neg = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
    prog_lv.launch(table, rm, ids_clean[:bucket].view(torch.uint32), w_clean[:bucket], scale, out_neg,
                   torch.tensor([-5], dtype=torch.int32, device=dev), scalars=(ranks, bucket, bucket))
    torch.cuda.synchronize()
    assert torch.isnan(out_neg.float()).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("width,input_format,fmt", [
    (4096, "bf16", "bf16"),
    (2048, "bf16", "bf16"),
    (1024, "fp8", "nvfp4"),
    (704, "fp8", "fp8"),
    (704, "fp8", "i8"),
    (1024, "fp8", "i8"),
    (672, "fp8", "bf16"),
    (32, "fp8", "bf16"),
])
def test_ergo_mxfp4_partials_live_rows_gpu(width: int, input_format: str, fmt: str):
    """GPU oracle: ergo_mxfp4_partials across all up/down regimes, concentrated buckets, masked slots, clamping, NULL."""
    import torch
    from b12x.integration.cuteafd.ergo_mxfp4 import compile_ergo_mxfp4_partials_aot

    dev = torch.device("cuda")
    h, topk = 8192, 8
    gen = torch.Generator(device="cpu").manual_seed(36940 + width)

    prog_ex = compile_ergo_mxfp4_partials_aot(slice_width=width, input_format=input_format, format=fmt,
                                              max_rows=4096, live_rows=False)
    prog_lv = compile_ergo_mxfp4_partials_aot(slice_width=width, input_format=input_format, format=fmt,
                                              max_rows=4096, live_rows=True)
    record_cols = h if fmt == "bf16" else int(prog_ex.geometry["row_bytes"])
    out_dtype = torch.bfloat16 if fmt == "bf16" else torch.uint8

    # Compact weight bank with 16 experts (route IDs stay in 0..15).
    n_exp = 16
    up, up_sf, down, down_sf = _make_mxfp4_weights(n_exp, width, gen=gen, device=dev)
    max_b = 96
    x_bf16 = (torch.randn((max_b, h), generator=gen) * 0.5).bfloat16().to(dev)
    src_clean = _encode_wire_input_fp8(x_bf16) if input_format == "fp8" else x_bf16

    # Diverse routing across 0..15 plus concentrated routing on expert 0 so mid/wide buckets fire at larger live counts.
    ids_clean = torch.randint(0, n_exp, (max_b, topk), generator=gen, dtype=torch.int32).to(dev)
    ids_clean[:, :2] = 0  # ensures expert 0 hits mid (>=17) at live>=9 and wide (>=129) at live>=65
    ids_clean[0, 2] = -1  # active masked slot must be zeroed on row 0

    scratch_lv = torch.full((prog_lv.scratch_bytes(max_b)["scratch"],), 0xA5, dtype=torch.uint8, device=dev)
    scratch_ex = torch.full((prog_ex.scratch_bytes(max_b)["scratch"],), 0xA5, dtype=torch.uint8, device=dev)

    for bucket in (4, 16, 32, 64, 96):
        for live in [x for x in (0, 1, 3, 16, 31, 64, 96) if x <= bucket]:
            src_lv = src_clean[:bucket].clone()
            ids_lv = ids_clean[:bucket].clone()
            # Zero-padded row_map tail proves padded regions never alias row 0!
            rm_lv = torch.zeros((bucket,), dtype=torch.int32, device=dev)
            if live > 0:
                rm_lv[:live].copy_(torch.arange(live, dtype=torch.int32, device=dev))
            if live < bucket:
                if input_format == "bf16":
                    src_lv[live:].fill_(float("nan"))
                else:
                    src_lv[live:].fill_(0xFF)
                ids_lv[live:].fill_(999_999)
            sentinel = 0xA5 if out_dtype == torch.uint8 else float("nan")
            out_lv = torch.full((bucket, topk, record_cols), sentinel, dtype=out_dtype, device=dev)
            scratch_lv.fill_(0xA5)
            d_live = torch.tensor([live], dtype=torch.int32, device=dev)
            prog_lv.launch(src_lv, ids_lv, up, up_sf, down, down_sf, rm_lv.view(torch.uint32), out_lv,
                           scratch_lv, d_live, scalars=(bucket, bucket))
            torch.cuda.synchronize()

            if live > 0:
                out_rf = torch.full((live, topk, record_cols), sentinel, dtype=out_dtype, device=dev)
                scratch_ex.fill_(0x5A)
                prog_ex.launch(src_clean[:live], ids_clean[:live], up, up_sf, down, down_sf,
                               rm_lv[:live].view(torch.uint32), out_rf, scratch_ex, scalars=(live, live))
                torch.cuda.synchronize()
                if out_dtype == torch.bfloat16:
                    _assert_finite_nonzero(out_lv[:live], f"mxfp4 w={width} b={bucket} l={live}")
                else:
                    assert out_lv[:live].count_nonzero() > 0
                _assert_bits_equal(out_lv[:live], out_rf, f"mxfp4 w={width} {input_format}->{fmt} b={bucket} l={live}")
                # Active masked slot (row 0, slot 2) must be exactly zeroed.
                assert out_lv[0, 2].view(torch.uint8).count_nonzero() == 0
            if live < bucket:
                if out_dtype == torch.uint8:
                    assert (out_lv[live:] == 0xA5).all()
                else:
                    assert torch.isnan(out_lv[live:].float()).all()

    # Clamping (> bucket, negative) and NULL fallback.
    bucket = 16
    rm = torch.arange(bucket, dtype=torch.int32, device=dev).view(torch.uint32)
    sentinel = 0xA5 if out_dtype == torch.uint8 else float("nan")
    out_rf = torch.full((bucket, topk, record_cols), sentinel, dtype=out_dtype, device=dev)
    prog_ex.launch(src_clean[:bucket], ids_clean[:bucket], up, up_sf, down, down_sf, rm, out_rf,
                   scratch_ex, scalars=(bucket, bucket))
    torch.cuda.synchronize()

    for tag, d_val in (("gt_bucket", torch.tensor([999], dtype=torch.int32, device=dev)), ("null", None)):
        out_t = torch.full((bucket, topk, record_cols), sentinel, dtype=out_dtype, device=dev)
        if d_val is None:
            _launch_with_null_live(prog_lv, src_clean[:bucket], ids_clean[:bucket], up, up_sf, down, down_sf, rm,
                                   out_t, scratch_lv, None, scalars=(bucket, bucket))
        else:
            prog_lv.launch(src_clean[:bucket], ids_clean[:bucket], up, up_sf, down, down_sf, rm, out_t,
                           scratch_lv, d_val, scalars=(bucket, bucket))
        torch.cuda.synchronize()
        _assert_bits_equal(out_t, out_rf, f"mxfp4 w={width} {tag}")

    out_neg = torch.full((bucket, topk, record_cols), sentinel, dtype=out_dtype, device=dev)
    prog_lv.launch(src_clean[:bucket], ids_clean[:bucket], up, up_sf, down, down_sf, rm, out_neg,
                   scratch_lv, torch.tensor([-3], dtype=torch.int32, device=dev), scalars=(bucket, bucket))
    torch.cuda.synchronize()
    if out_dtype == torch.uint8:
        assert (out_neg == 0xA5).all()
    else:
        assert torch.isnan(out_neg.float()).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("width", [2048, 4096])
def test_ergo_exl3_grouped_live_rows_gpu(width: int):
    """GPU oracle: ergo_exl3_grouped bitwise parity, active masked zeroing, sentinel isolation, clamping, NULL."""
    import torch
    from b12x.integration.cuteafd.ergo_exl3_grouped import compile_ergo_exl3_grouped_aot, scratch_extents

    dev = torch.device("cuda")
    h, topk = 8192, 8
    cta_limit = torch.cuda.get_device_properties(dev).multi_processor_count * 4
    gen = torch.Generator(device="cpu").manual_seed(36950 + width)

    prog_ex = compile_ergo_exl3_grouped_aot(width=width, max_rows=4096, live_rows=False)
    prog_lv = compile_ergo_exl3_grouped_aot(width=width, max_rows=4096, live_rows=True)

    addresses, _refs = _make_exl3_expert_bank(4, width, gen=gen, device=dev)
    max_b = 96
    x_clean = (torch.randn((max_b, h), generator=gen) * 0.5).bfloat16().to(dev)
    ids_clean = torch.randint(0, 256, (max_b, topk), generator=gen, dtype=torch.int32).to(dev)
    ids_clean[0, 3] = -1  # active masked slot must be zeroed

    ext = scratch_extents(width, max_b)

    def _alloc_scratch():
        return (
            torch.full((ext["meta"] // 4,), 0x5A5A5A5A, dtype=torch.int32, device=dev),
            torch.full((ext["pair_indices"] // 4,), -7, dtype=torch.int32, device=dev),
            torch.full((ext["pair_pos"] // 4,), -7, dtype=torch.int32, device=dev),
            torch.full((ext["rotated"] // 2,), float("nan"), dtype=torch.float16, device=dev),
            torch.full((ext["partial"] // 4,), float("nan"), dtype=torch.float32, device=dev),
            torch.full((ext["accum"] // 4,), float("nan"), dtype=torch.float32, device=dev),
            torch.full((ext["activation"] // 2,), float("nan"), dtype=torch.bfloat16, device=dev),
        )

    sc_lv = _alloc_scratch()
    sc_ex = _alloc_scratch()

    for bucket in (4, 16, 32, 64, 96):
        for live in [x for x in (0, 1, 3, 16, 31, 64, 96) if x <= bucket]:
            x_lv = x_clean[:bucket].clone()
            ids_lv = ids_clean[:bucket].clone()
            if live < bucket:
                x_lv[live:].fill_(float("nan"))
                ids_lv[live:].fill_(-1)
            out_lv = torch.full((bucket, topk, h), float("nan"), dtype=torch.bfloat16, device=dev)
            d_live = torch.tensor([live], dtype=torch.int32, device=dev)
            prog_lv.launch(x_lv, ids_lv, addresses, *sc_lv, out_lv, d_live, scalars=(bucket, cta_limit))
            torch.cuda.synchronize()

            if live > 0:
                out_rf = torch.full((live, topk, h), float("nan"), dtype=torch.bfloat16, device=dev)
                prog_ex.launch(x_clean[:live], ids_clean[:live], addresses, *sc_ex, out_rf, scalars=(live, cta_limit))
                torch.cuda.synchronize()
                _assert_finite_nonzero(out_lv[:live], f"exl3_grouped w={width} b={bucket} l={live}")
                _assert_bits_equal(out_lv[:live], out_rf, f"exl3_grouped w={width} b={bucket} l={live}")
                assert (out_lv[0, 3] == 0).all()
            if live < bucket:
                assert torch.isnan(out_lv[live:].float()).all()

    # Clamping & NULL fallback.
    bucket = 16
    out_rf = torch.empty((bucket, topk, h), dtype=torch.bfloat16, device=dev)
    prog_ex.launch(x_clean[:bucket], ids_clean[:bucket], addresses, *sc_ex, out_rf, scalars=(bucket, cta_limit))
    torch.cuda.synchronize()
    for tag, d_val in (("gt_bucket", torch.tensor([999], dtype=torch.int32, device=dev)), ("null", None)):
        out_t = torch.full((bucket, topk, h), float("nan"), dtype=torch.bfloat16, device=dev)
        if d_val is None:
            _launch_with_null_live(prog_lv, x_clean[:bucket], ids_clean[:bucket], addresses, *sc_lv, out_t, None,
                                   scalars=(bucket, cta_limit))
        else:
            prog_lv.launch(x_clean[:bucket], ids_clean[:bucket], addresses, *sc_lv, out_t, d_val,
                           scalars=(bucket, cta_limit))
        torch.cuda.synchronize()
        _assert_bits_equal(out_t, out_rf, f"exl3_grouped w={width} {tag}")

    out_neg = torch.full((bucket, topk, h), float("nan"), dtype=torch.bfloat16, device=dev)
    prog_lv.launch(x_clean[:bucket], ids_clean[:bucket], addresses, *sc_lv, out_neg,
                   torch.tensor([-4], dtype=torch.int32, device=dev), scalars=(bucket, cta_limit))
    torch.cuda.synchronize()
    assert torch.isnan(out_neg.float()).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_ergo_frozen_cuda_graph_replay_live_rows_gpu():
    """Capture ONE frozen bucket=64 CUDA graph containing all 8 decode-captured Ergo *_live kernels and replay across dynamic live_rows."""
    import torch
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd import ergo_attention as ea
    from b12x.integration.cuteafd import ergo_exl3_grouped as eg
    from b12x.integration.cuteafd import ergo_mxfp4 as em
    from b12x.integration.cuteafd import ergo_residual as er
    from b12x.integration.cuteafd import ergo_tp as et

    dev = torch.device("cuda")
    h, heads, topk, bucket = 8192, 64, 8, 64
    kv_heads = heads // 8
    qkv_width = (heads + 2 * kv_heads) * 128
    cta_limit = torch.cuda.get_device_properties(dev).multi_processor_count * 4
    gen = torch.Generator(device="cpu").manual_seed(36970)

    # Compile all base and live programs BEFORE entering kernel_resolution_guard.
    p_npre_ex = er.compile_ergo_norm_aot(op="pre", live_rows=False)
    p_npre_lv = er.compile_ergo_norm_aot(op="pre", live_rows=True)
    p_npost_ex = er.compile_ergo_norm_aot(op="post", live_rows=False)
    p_npost_lv = er.compile_ergo_norm_aot(op="post", live_rows=True)
    p_gate_ex = er.compile_ergo_residual_gate_aot(live_rows=False)
    p_gate_lv = er.compile_ergo_residual_gate_aot(live_rows=True)
    p_fp_ex = ea.compile_ergo_qkv_post_aot(heads=heads, kind="full", kv_cache="i8", live_rows=False)
    p_fp_lv = ea.compile_ergo_qkv_post_aot(heads=heads, kind="full", kv_cache="i8", live_rows=True)
    p_fa_ex = ea.compile_ergo_attention_aot(heads=heads, kind="full", kv_cache="i8", live_rows=False)
    p_fa_lv = ea.compile_ergo_attention_aot(heads=heads, kind="full", kv_cache="i8", live_rows=True)
    p_sp_ex = ea.compile_ergo_qkv_post_aot(heads=heads, kind="swa", kv_cache="bf16", live_rows=False)
    p_sp_lv = ea.compile_ergo_qkv_post_aot(heads=heads, kind="swa", kv_cache="bf16", live_rows=True)
    p_sa_ex = ea.compile_ergo_attention_aot(heads=heads, kind="swa", kv_cache="bf16", live_rows=False)
    p_sa_lv = ea.compile_ergo_attention_aot(heads=heads, kind="swa", kv_cache="bf16", live_rows=True)
    p_sc_ex = ea.compile_ergo_swa_commit_aot(heads=heads, kv_cache="bf16", live_rows=False)
    p_sc_lv = ea.compile_ergo_swa_commit_aot(heads=heads, kv_cache="bf16", live_rows=True)
    p_mx_ex = em.compile_ergo_mxfp4_partials_aot(slice_width=2048, input_format="bf16", format="bf16",
                                                 max_rows=4096, live_rows=False)
    p_mx_lv = em.compile_ergo_mxfp4_partials_aot(slice_width=2048, input_format="bf16", format="bf16",
                                                 max_rows=4096, live_rows=True)
    p_tp_ex = et.compile_ergo_tp_combine_aot(format="bf16", live_rows=False)
    p_tp_lv = et.compile_ergo_tp_combine_aot(format="bf16", live_rows=True)
    p_eg_ex = eg.compile_ergo_exl3_grouped_aot(width=2048, max_rows=4096, live_rows=False)
    p_eg_lv = eg.compile_ergo_exl3_grouped_aot(width=2048, max_rows=4096, live_rows=True)

    # Persistent graph buffers.
    d_live = torch.tensor([bucket], dtype=torch.int32, device=dev)
    res_clean = (torch.randn((bucket, h), generator=gen) * 1.2).float().to(dev)
    br_bf16_clean = (torch.randn((bucket, h), generator=gen) * 0.7).bfloat16().to(dev)
    w_pre = (0.5 + torch.rand((h,), generator=gen)).float().to(dev)
    w_post = (0.5 + torch.rand((h,), generator=gen)).float().to(dev)
    b_c, r_c = er.residual_gate_coefficients((torch.randn((h,), generator=gen) * 0.3).float().to(dev))

    qw = (0.5 + torch.rand((128,), generator=gen)).float().to(dev)
    kw = (0.5 + torch.rand((128,), generator=gen)).float().to(dev)
    qkv_clean = (torch.randn((bucket, qkv_width), generator=gen) * 0.5).bfloat16().to(dev)
    pos_tbl = torch.arange(256, dtype=torch.int64, device=dev)
    cos_t, sin_t = ea.rotary_tables(pos_tbl)
    pos_clean = torch.arange(bucket, dtype=torch.int64, device=dev)
    slots_clean = pos_clean.clone()
    slots_clean[0] = -1
    pt_shared = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    sf_clean = torch.zeros((bucket,), dtype=torch.int32, device=dev)

    rec_i8 = int(p_fp_ex.geometry["record_bytes"])
    rec_bf16 = int(p_sp_ex.geometry["record_bytes"])
    full_pool_init = _kv_record_tensor(2 * 64, rec_i8, "i8", dev, fill_byte=0xA5)
    p_fp_ex.launch(qkv_clean, qw, kw, pos_clean, cos_t, sin_t, pos_clean,
                   torch.empty((bucket, heads, 128), dtype=torch.bfloat16, device=dev),
                   full_pool_init, scalars=(bucket,))
    ring_init = _kv_record_tensor(576, rec_bf16, "bf16", dev, fill_byte=0xA5)

    up, up_sf, dn, dn_sf = _make_mxfp4_weights(8, 2048, gen=gen, device=dev)
    ids_clean = torch.randint(0, 8, (bucket, topk), generator=gen, dtype=torch.int32).to(dev)
    ids_clean[0, 1] = -1
    weights_clean = (torch.rand((bucket, topk), generator=gen) * 0.5 + 0.1).float().to(dev)
    exp_scale = (0.5 + torch.rand((256, h), generator=gen)).float().to(dev)
    rm_clean = torch.arange(bucket, dtype=torch.int32, device=dev)
    mx_scratch = torch.empty((p_mx_lv.scratch_bytes(bucket)["scratch"],), dtype=torch.uint8, device=dev)

    exl3_addrs, _exl3_refs = _make_exl3_expert_bank(4, 2048, gen=gen, device=dev)
    eg_ext = eg.scratch_extents(2048, bucket)
    eg_sc = (
        torch.empty((eg_ext["meta"] // 4,), dtype=torch.int32, device=dev),
        torch.empty((eg_ext["pair_indices"] // 4,), dtype=torch.int32, device=dev),
        torch.empty((eg_ext["pair_pos"] // 4,), dtype=torch.int32, device=dev),
        torch.empty((eg_ext["rotated"] // 2,), dtype=torch.float16, device=dev),
        torch.empty((eg_ext["partial"] // 4,), dtype=torch.float32, device=dev),
        torch.empty((eg_ext["accum"] // 4,), dtype=torch.float32, device=dev),
        torch.empty((eg_ext["activation"] // 2,), dtype=torch.bfloat16, device=dev),
    )

    # Persistent mutable input/output buffers bound into the graph.
    g_res = res_clean.clone()
    g_normed = torch.empty((bucket, h), dtype=torch.bfloat16, device=dev)
    g_br_bf16 = br_bf16_clean.clone()
    g_post = torch.empty((bucket, h), dtype=torch.float32, device=dev)
    g_gate = torch.empty((bucket, h), dtype=torch.float32, device=dev)
    g_qkv = qkv_clean.clone()
    g_pos = pos_clean.clone()
    g_slots = slots_clean.clone()
    g_sf = sf_clean.clone()
    g_qf = torch.empty((bucket, heads, 128), dtype=torch.bfloat16, device=dev)
    g_fpool = full_pool_init.clone()
    g_fa = torch.empty((bucket, heads, 128), dtype=torch.bfloat16, device=dev)
    g_qs = torch.empty((bucket, heads, 128), dtype=torch.bfloat16, device=dev)
    g_step = _kv_record_tensor(bucket, rec_bf16, "bf16", dev, fill_byte=0xA5)
    g_ring = ring_init.clone()
    g_sa = torch.empty((bucket, heads, 128), dtype=torch.bfloat16, device=dev)
    g_ids = ids_clean.clone()
    g_weights = weights_clean.clone()
    g_rm = rm_clean.clone()
    g_mx = torch.empty((bucket, topk, h), dtype=torch.bfloat16, device=dev)
    g_tp_tbl = torch.tensor([g_mx.data_ptr()], dtype=torch.int64, device=dev)
    g_tp = torch.empty((bucket, h), dtype=torch.bfloat16, device=dev)
    g_eg = torch.empty((bucket, topk, h), dtype=torch.bfloat16, device=dev)

    def _run_graph_body():
        p_npre_lv.launch(g_res, w_pre, g_normed, d_live, scalars=(bucket,))
        p_npost_lv.launch(g_br_bf16, w_post, g_post, d_live, scalars=(bucket,))
        p_gate_lv.launch(g_post, g_res, b_c, r_c, g_gate, d_live, scalars=(bucket,))
        p_fp_lv.launch(g_qkv, qw, kw, g_pos, cos_t, sin_t, g_slots, g_qf, g_fpool, d_live, scalars=(bucket,))
        p_fa_lv.launch(g_qf, g_fpool, g_pos, pt_shared, g_fa, d_live, scalars=(bucket, 0))
        p_sp_lv.launch(g_qkv, qw, kw, g_pos, cos_t, sin_t, g_pos, g_qs, g_step, d_live, scalars=(bucket,))
        p_sa_lv.launch(g_qs, g_step, g_ring, g_pos, g_pos, g_sf, g_sa, d_live, scalars=(bucket,))
        p_sc_lv.launch(g_step, g_ring, g_pos, g_sf, d_live, scalars=(bucket,))
        p_mx_lv.launch(g_normed, g_ids, up, up_sf, dn, dn_sf, g_rm.view(torch.uint32), g_mx, mx_scratch,
                       d_live, scalars=(bucket, bucket))
        p_tp_lv.launch(g_tp_tbl, g_rm.view(torch.uint32), g_ids.view(torch.uint32), g_weights, exp_scale, g_tp,
                       d_live, scalars=(1, bucket, bucket))
        p_eg_lv.launch(g_normed, g_ids, exl3_addrs, *eg_sc, g_eg, d_live, scalars=(bucket, cta_limit))

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        _run_graph_body()
    stream.synchronize()

    with kernel_resolution_guard("ergo_live_rows_frozen_graph"):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            _run_graph_body()
        stream.synchronize()

        for req_live in (1, 7, 0, 16, 3, 64, 1, 999, -5):
            clamped = max(0, min(req_live, bucket))
            # Reset inputs with poisoned tails and output sentinels.
            g_res.copy_(res_clean)
            g_br_bf16.copy_(br_bf16_clean)
            g_qkv.copy_(qkv_clean)
            g_pos.copy_(pos_clean)
            g_slots.copy_(slots_clean)
            g_sf.copy_(sf_clean)
            g_ids.copy_(ids_clean)
            g_weights.copy_(weights_clean)
            g_rm.copy_(rm_clean)
            if clamped < bucket:
                g_res[clamped:].fill_(float("nan"))
                g_br_bf16[clamped:].fill_(float("nan"))
                g_qkv[clamped:].fill_(float("nan"))
                g_pos[clamped:].fill_(999_999)
                g_slots[clamped:].fill_(999_999_999)
                g_sf[clamped:].fill_(-999)
                g_ids[clamped:].fill_(999_999)
                g_weights[clamped:].fill_(float("nan"))
                g_rm[clamped:].zero_()
            g_normed.fill_(float("nan"))
            g_post.fill_(float("nan"))
            g_gate.fill_(float("nan"))
            g_qf.fill_(float("nan"))
            g_fpool.copy_(full_pool_init)
            g_fa.fill_(float("nan"))
            g_qs.fill_(float("nan"))
            g_step.view(torch.uint8).fill_(0xA5)
            g_ring.copy_(ring_init)
            g_sa.fill_(float("nan"))
            g_mx.fill_(float("nan"))
            g_tp.fill_(float("nan"))
            g_eg.fill_(float("nan"))

            d_live.fill_(req_live)
            torch.cuda.synchronize()
            alloc_before = _gpu_alloc_count()
            with torch.cuda.stream(stream):
                graph.replay()
            stream.synchronize()
            alloc_after = _gpu_alloc_count()
            assert alloc_after == alloc_before, f"replay allocated GPU memory for live={req_live}"

            if clamped > 0:
                ref_normed = torch.empty((clamped, h), dtype=torch.bfloat16, device=dev)
                ref_post = torch.empty((clamped, h), dtype=torch.float32, device=dev)
                ref_gate = torch.empty((clamped, h), dtype=torch.float32, device=dev)
                ref_qf = torch.empty((clamped, heads, 128), dtype=torch.bfloat16, device=dev)
                ref_fpool = full_pool_init.clone()
                ref_fa = torch.empty((clamped, heads, 128), dtype=torch.bfloat16, device=dev)
                ref_qs = torch.empty((clamped, heads, 128), dtype=torch.bfloat16, device=dev)
                ref_step = _kv_record_tensor(clamped, rec_bf16, "bf16", dev, fill_byte=0xA5)
                ref_ring = ring_init.clone()
                ref_sa = torch.empty((clamped, heads, 128), dtype=torch.bfloat16, device=dev)
                ref_mx = torch.empty((clamped, topk, h), dtype=torch.bfloat16, device=dev)
                ref_tp_tbl = torch.tensor([ref_mx.data_ptr()], dtype=torch.int64, device=dev)
                ref_tp = torch.empty((clamped, h), dtype=torch.bfloat16, device=dev)
                ref_eg = torch.empty((clamped, topk, h), dtype=torch.bfloat16, device=dev)

                p_npre_ex.launch(res_clean[:clamped], w_pre, ref_normed, scalars=(clamped,))
                p_npost_ex.launch(br_bf16_clean[:clamped], w_post, ref_post, scalars=(clamped,))
                p_gate_ex.launch(ref_post, res_clean[:clamped], b_c, r_c, ref_gate, scalars=(clamped,))
                p_fp_ex.launch(qkv_clean[:clamped], qw, kw, pos_clean[:clamped], cos_t, sin_t,
                               slots_clean[:clamped], ref_qf, ref_fpool, scalars=(clamped,))
                p_fa_ex.launch(ref_qf, ref_fpool, pos_clean[:clamped], pt_shared, ref_fa, scalars=(clamped, 0))
                p_sp_ex.launch(qkv_clean[:clamped], qw, kw, pos_clean[:clamped], cos_t, sin_t,
                               pos_clean[:clamped], ref_qs, ref_step, scalars=(clamped,))
                p_sa_ex.launch(ref_qs, ref_step, ref_ring, pos_clean[:clamped], pos_clean[:clamped],
                               sf_clean[:clamped], ref_sa, scalars=(clamped,))
                p_sc_ex.launch(ref_step, ref_ring, pos_clean[:clamped], sf_clean[:clamped], scalars=(clamped,))
                p_mx_ex.launch(ref_normed, ids_clean[:clamped], up, up_sf, dn, dn_sf,
                               rm_clean[:clamped].view(torch.uint32), ref_mx, mx_scratch, scalars=(clamped, clamped))
                p_tp_ex.launch(ref_tp_tbl, rm_clean[:clamped].view(torch.uint32),
                               ids_clean[:clamped].view(torch.uint32), weights_clean[:clamped], exp_scale, ref_tp,
                               scalars=(1, clamped, clamped))
                p_eg_ex.launch(ref_normed, ids_clean[:clamped], exl3_addrs, *eg_sc, ref_eg,
                               scalars=(clamped, cta_limit))
                torch.cuda.synchronize()

                _assert_bits_equal(g_normed[:clamped], ref_normed, f"graph norm_pre l={req_live}")
                _assert_bits_equal(g_post[:clamped], ref_post, f"graph norm_post l={req_live}")
                _assert_bits_equal(g_gate[:clamped], ref_gate, f"graph gate l={req_live}")
                _assert_bits_equal(g_qf[:clamped], ref_qf, f"graph fpost l={req_live}")
                assert torch.equal(g_fpool.view(torch.uint8), ref_fpool.view(torch.uint8))
                _assert_bits_equal(g_fa[:clamped], ref_fa, f"graph fattn l={req_live}")
                _assert_bits_equal(g_qs[:clamped], ref_qs, f"graph spost l={req_live}")
                _assert_bits_equal(g_sa[:clamped], ref_sa, f"graph sattn l={req_live}")
                assert torch.equal(g_ring.view(torch.uint8), ref_ring.view(torch.uint8))
                _assert_bits_equal(g_mx[:clamped], ref_mx, f"graph mxfp4 l={req_live}")
                _assert_bits_equal(g_tp[:clamped], ref_tp, f"graph tp_combine l={req_live}")
                _assert_bits_equal(g_eg[:clamped], ref_eg, f"graph exl3_grouped l={req_live}")
            else:
                assert torch.equal(g_fpool.view(torch.uint8), full_pool_init.view(torch.uint8))
                assert torch.equal(g_ring.view(torch.uint8), ring_init.view(torch.uint8))
            if clamped < bucket:
                assert torch.isnan(g_normed[clamped:].float()).all()
                assert torch.isnan(g_post[clamped:]).all()
                assert torch.isnan(g_gate[clamped:]).all()
                assert torch.isnan(g_qf[clamped:].float()).all()
                assert torch.isnan(g_fa[clamped:].float()).all()
                assert torch.isnan(g_qs[clamped:].float()).all()
                assert torch.isnan(g_sa[clamped:].float()).all()
                assert (g_step.view(torch.uint8)[clamped:] == 0xA5).all()
                assert torch.isnan(g_mx[clamped:].float()).all()
                assert torch.isnan(g_tp[clamped:].float()).all()
                assert torch.isnan(g_eg[clamped:].float()).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_ergo_live_rows_gpu_sanitizer_sweep():
    """Focused sweep launching every new decode-captured Ergo *_live kernel family for compute-sanitizer memcheck & synccheck."""
    import torch
    from b12x.integration.cuteafd import ergo_attention as ea
    from b12x.integration.cuteafd import ergo_exl3_grouped as eg
    from b12x.integration.cuteafd import ergo_mxfp4 as em
    from b12x.integration.cuteafd import ergo_residual as er
    from b12x.integration.cuteafd import ergo_tp as et

    dev = torch.device("cuda")
    h, heads, topk, bucket = 8192, 64, 8, 64
    kv_heads = heads // 8
    qkv_width = (heads + 2 * kv_heads) * 128
    cta_limit = torch.cuda.get_device_properties(dev).multi_processor_count * 4
    gen = torch.Generator(device="cpu").manual_seed(36999)

    p_npre = er.compile_ergo_norm_aot(op="pre", live_rows=True)
    p_npost = er.compile_ergo_norm_aot(op="post", live_rows=True)
    p_gate = er.compile_ergo_residual_gate_aot(live_rows=True)
    kvs = ("bf16", "fp8", "i8")
    p_fp = {kv: ea.compile_ergo_qkv_post_aot(heads=heads, kind="full", kv_cache=kv, live_rows=True) for kv in kvs}
    p_fa = {kv: ea.compile_ergo_attention_aot(heads=heads, kind="full", kv_cache=kv, live_rows=True) for kv in kvs}
    p_sp = {kv: ea.compile_ergo_qkv_post_aot(heads=heads, kind="swa", kv_cache=kv, live_rows=True) for kv in kvs}
    p_sa = {kv: ea.compile_ergo_attention_aot(heads=heads, kind="swa", kv_cache=kv, live_rows=True) for kv in kvs}
    p_sc = {kv: ea.compile_ergo_swa_commit_aot(heads=heads, kv_cache=kv, live_rows=True) for kv in kvs}
    fmts = ("bf16", "fp8", "nvfp4", "nvfp4r", "i8", "i8r")
    p_tp = {f: et.compile_ergo_tp_combine_aot(format=f, live_rows=True) for f in fmts}
    mx_specs = ((2048, "bf16", "bf16"), (1024, "fp8", "nvfp4"), (672, "fp8", "fp8"))
    p_mx = {s: em.compile_ergo_mxfp4_partials_aot(slice_width=s[0], input_format=s[1], format=s[2],
                                                  max_rows=4096, live_rows=True) for s in mx_specs}
    p_eg = eg.compile_ergo_exl3_grouped_aot(width=2048, max_rows=4096, live_rows=True)

    d_live = torch.zeros((1,), dtype=torch.int32, device=dev)
    xf_clean = (torch.randn((bucket, h), generator=gen) * 0.5).float().to(dev)
    xb_clean = (torch.randn((bucket, h), generator=gen) * 0.5).bfloat16().to(dev)
    xfp8_clean = _encode_wire_input_fp8(xb_clean)
    w_f32 = (0.5 + torch.rand((h,), generator=gen)).float().to(dev)
    b_c, r_c = er.residual_gate_coefficients((torch.randn((h,), generator=gen) * 0.3).float().to(dev))
    qw = (0.5 + torch.rand((128,), generator=gen)).float().to(dev)
    kw = (0.5 + torch.rand((128,), generator=gen)).float().to(dev)
    qkv_clean = (torch.randn((bucket, qkv_width), generator=gen) * 0.5).bfloat16().to(dev)
    pos_tbl = torch.arange(256, dtype=torch.int64, device=dev)
    cos_t, sin_t = ea.rotary_tables(pos_tbl)
    pos_clean = torch.arange(bucket, dtype=torch.int64, device=dev)
    slots_clean = pos_clean.clone()
    slots_clean[0] = -1
    pt_clean = torch.tensor([[0, 1]] * bucket, dtype=torch.int32, device=dev)
    sf_clean = torch.zeros((bucket,), dtype=torch.int32, device=dev)

    full_pools = {kv: _kv_record_tensor(2 * 64, int(p_fp[kv].geometry["record_bytes"]), kv, dev, 0) for kv in kvs}
    swa_steps = {kv: _kv_record_tensor(bucket, int(p_sp[kv].geometry["record_bytes"]), kv, dev, 0) for kv in kvs}
    swa_rings = {kv: _kv_record_tensor(576, int(p_sp[kv].geometry["record_bytes"]), kv, dev, 0) for kv in kvs}

    mx_w = {s[0]: _make_mxfp4_weights(8, s[0], gen=gen, device=dev) for s in mx_specs}
    mx_sc = torch.empty((max(p.scratch_bytes(bucket)["scratch"] for p in p_mx.values()),), dtype=torch.uint8, device=dev)
    ids_clean = torch.randint(0, 8, (bucket, topk), generator=gen, dtype=torch.int32).to(dev)
    ids_clean[0, 0] = -1
    weights_clean = (torch.rand((bucket, topk), generator=gen) * 0.5 + 0.1).float().to(dev)
    exp_scale = (0.5 + torch.rand((256, h), generator=gen)).float().to(dev)
    rm_clean = torch.arange(bucket, dtype=torch.int32, device=dev)

    exl3_addrs, _exl3_refs = _make_exl3_expert_bank(4, 2048, gen=gen, device=dev)
    from .test_cuteafd_tp_replies import _encode
    reply_records = {f: _encode(torch.randn((bucket, topk, h), generator=gen), f).to(dev)
                     for f in ("nvfp4r", "i8", "i8r")}
    eg_ext = eg.scratch_extents(2048, bucket)
    eg_sc = (
        torch.empty((eg_ext["meta"] // 4,), dtype=torch.int32, device=dev),
        torch.empty((eg_ext["pair_indices"] // 4,), dtype=torch.int32, device=dev),
        torch.empty((eg_ext["pair_pos"] // 4,), dtype=torch.int32, device=dev),
        torch.empty((eg_ext["rotated"] // 2,), dtype=torch.float16, device=dev),
        torch.empty((eg_ext["partial"] // 4,), dtype=torch.float32, device=dev),
        torch.empty((eg_ext["accum"] // 4,), dtype=torch.float32, device=dev),
        torch.empty((eg_ext["activation"] // 2,), dtype=torch.bfloat16, device=dev),
    )

    for live in (0, 1, 7, 64):
        d_live.fill_(live)
        xf = xf_clean.clone()
        xb = xb_clean.clone()
        xfp8 = xfp8_clean.clone()
        qkv = qkv_clean.clone()
        pos = pos_clean.clone()
        slots = slots_clean.clone()
        pt = pt_clean.clone()
        sf = sf_clean.clone()
        ids = ids_clean.clone()
        wts = weights_clean.clone()
        rm = rm_clean.clone()
        if live < bucket:
            xf[live:].fill_(float("nan"))
            xb[live:].fill_(float("nan"))
            xfp8[live:].fill_(0xFF)
            qkv[live:].fill_(float("nan"))
            pos[live:].fill_(999_999)
            slots[live:].fill_(999_999_999)
            pt[live:].fill_(999_999_999)
            sf[live:].fill_(-999)
            ids[live:].fill_(999_999)
            wts[live:].fill_(float("nan"))
            rm[live:].zero_()

        p_npre.launch(xf, w_f32, torch.empty_like(xb), d_live, scalars=(bucket,))
        p_npost.launch(xb, w_f32, torch.empty_like(xf), d_live, scalars=(bucket,))
        p_gate.launch(xf, xf.clone(), b_c, r_c, torch.empty_like(xf), d_live, scalars=(bucket,))

        q_tmp = torch.empty((bucket, heads, 128), dtype=torch.bfloat16, device=dev)
        a_tmp = torch.empty_like(q_tmp)
        for kv in kvs:
            p_fp[kv].launch(qkv, qw, kw, pos, cos_t, sin_t, slots, q_tmp, full_pools[kv], d_live, scalars=(bucket,))
            p_fa[kv].launch(q_tmp, full_pools[kv], pos, pt, a_tmp, d_live, scalars=(bucket, 2))
            p_sp[kv].launch(qkv, qw, kw, pos, cos_t, sin_t, pos, q_tmp, swa_steps[kv], d_live, scalars=(bucket,))
            p_sa[kv].launch(q_tmp, swa_steps[kv], swa_rings[kv], pos, pos, sf, a_tmp, d_live, scalars=(bucket,))
            p_sc[kv].launch(swa_steps[kv], swa_rings[kv], slots, sf, d_live, scalars=(bucket,))

        for s in mx_specs:
            w, inp, fmt = s
            prog = p_mx[s]
            rc = h if fmt == "bf16" else int(prog.geometry["row_bytes"])
            odt = torch.bfloat16 if fmt == "bf16" else torch.uint8
            out_m = torch.empty((bucket, topk, rc), dtype=odt, device=dev)
            prog.launch(xb if inp == "bf16" else xfp8, ids, *mx_w[w], rm.view(torch.uint32), out_m, mx_sc,
                        d_live, scalars=(bucket, bucket))
            tbl = torch.tensor([out_m.data_ptr(), out_m.data_ptr()], dtype=torch.int64, device=dev)
            p_tp[fmt].launch(tbl, rm.view(torch.uint32), ids.view(torch.uint32), wts, exp_scale,
                             torch.empty_like(xb), d_live, scalars=(2, bucket, bucket))

        for fmt, records in reply_records.items():
            tbl = torch.tensor([records.data_ptr(), records.data_ptr()], dtype=torch.int64, device=dev)
            p_tp[fmt].launch(tbl, rm.view(torch.uint32), ids.view(torch.uint32), wts, exp_scale,
                             torch.empty_like(xb), d_live, scalars=(2, bucket, bucket))

        p_eg.launch(xb, ids, exl3_addrs, *eg_sc, torch.empty((bucket, topk, h), dtype=torch.bfloat16, device=dev),
                    d_live, scalars=(bucket, cta_limit))
        torch.cuda.synchronize()
