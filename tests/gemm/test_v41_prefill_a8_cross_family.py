"""Cross-family SM120 MUL1 Core INT8 (A8) dense prefill tests: side=2 raw_f32 & K=8 (#912)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import require_b12x

ROOT = Path(__file__).resolve().parents[2]

SMS = (170, 188)

# Representative cross-family dense MUL1 projections (#912):
# (family, K, N, bits, side, out_f32, out_raw_f32)
CROSS_FAMILY_A8_DENSE = (
    # qwen4_moe (K6 side=1)
    ("qwen4_moe_lmhead", 2048, 248320, 6, 1, True, False),
    ("qwen4_moe_proj", 2048, 8192, 6, 1, False, False),
    ("qwen4_moe_small", 512, 2048, 6, 1, False, False),
    # hy4_flash / ernie55_flash / glm5_flash / hy4 (K6 side=2 raw_f32 + hy4 K8 side=1 f32)
    ("hy4_flash", 3072, 3072, 6, 2, False, True),
    ("glm5_flash", 4096, 4096, 6, 2, False, True),
    ("hy4_k6_s2", 6144, 6144, 6, 2, False, True),
    ("hy4_k8_s1", 6144, 6144, 8, 1, True, False),
    ("hy4_k8_lmhead", 6144, 120832, 8, 1, True, False),
    # ergo (K6 & K8 side=2 raw_f32 + K8 side=2 bf16 + K8 side=1 f32 lm_head)
    ("ergo_k6_s2_raw", 4096, 8192, 6, 2, False, True),
    ("ergo_k8_s2_raw", 4096, 8192, 8, 2, False, True),
    ("ergo_k8_s2_bf16", 4096, 8192, 8, 2, False, False),
    ("ergo_k8_lmhead", 8192, 262144, 8, 1, True, False),
)

ROUTE_ROWS = (1, 64, 127, 128, 129, 191, 192, 256, 768, 1024, 1777, 1778, 1920, 2048, 2304, 3264, 4096)


def _classify_a8_launch(k: int, n: int, rows: int, mode: int, sms: int) -> tuple[str, int, int]:
    """Mirror V41PrefillA8.run() tile/Stream-K split decision to verify mode coverage."""
    if mode == 2:
        return "64x128", 0, 0
    tile = 192 if mode == 0 else 128
    m_tiles = -(-rows // tile)
    n128 = n // 128
    num_kb = k // 128
    total = m_tiles * n128
    waves, tail = divmod(total, sms)
    dp, sk = total, 0
    if tail > 0 and num_kb >= 2:
        if waves == 0:
            if tail * 4 < sms * 3:
                dp, sk = 0, total
        elif num_kb >= 24:
            if (waves <= 4 and num_kb >= 32 and tail * 4 < sms * 3) or (tail * 2 < sms):
                dp, sk = waves * sms, tail
    return (f"{tile}x128_sk" if sk > 0 else f"{tile}x128_dp"), dp, sk


def _split_slots(num_kb: int, n128: int, rows: int, tile: int, sms: int) -> tuple[int, int]:
    """(slots written, counters used) by the prefill GEMM, matching its CTA K ranges."""
    total = -(-rows // tile) * n128
    waves, tail = divmod(total, sms)
    split = 0
    if tail and num_kb >= 2:
        if waves == 0:
            split = total if tail * 4 < sms * 3 else 0
        elif num_kb >= 24 and ((waves <= 4 and num_kb >= 32 and tail * 4 < sms * 3) or tail * 2 < sms):
            split = tail
    if not split:
        return 0, 0
    work = split * num_kb
    grid = sms if split < total else min(sms, work, split * 6)
    ctas = min(grid, work, split * 6)
    slots, counters = [0], [0]
    for cta in range(ctas):
        at, end = cta * work // ctas, (cta + 1) * work // ctas
        while at < end:
            block, low = divmod(at, num_kb)
            high = min(num_kb, low + end - at)
            if (low, high) != (0, num_kb):
                slots.append((ctas + cta if low == 0 else cta) + 1)
                counters.append(block + 1)
            at += high - low
    return max(slots), max(counters)


@pytest.mark.parametrize("sms", SMS)
@pytest.mark.parametrize("family,k,n,bits,side,out_f32,out_raw_f32", CROSS_FAMILY_A8_DENSE)
def test_a8_cross_family_launches_and_scratch(family, k, n, bits, side, out_f32, out_raw_f32, sms):
    from b12x.gemm.trellis_linear import _v41_routes as routes

    dtype_tag = "raw_f32" if out_raw_f32 else ("f32" if out_f32 else "bf16")
    expected_gemm = f"v41_prefill_a8_k{bits}_s{side}_{dtype_tag}"
    cap_scratch = routes.dense_scratch_bytes_a8(k, n, bits, side, 1, 4096, sms)

    for rows in ROUTE_ROWS:
        launches = routes.dense_launches_a8(
            k, n, bits, side, rows, sms, out_f32=out_f32, out_raw_f32=out_raw_f32
        )
        assert [l.program for l in launches] == ["v41_h128_quant_a8", expected_gemm]
        assert routes.launch_scratch_bytes(launches) <= cap_scratch
        for launch in launches:
            spans = sorted(span for span in launch.scratch.values() if span[1])
            assert all(at % routes.SCRATCH_ALIGN == 0 for at, _ in spans)
            assert all(a + size <= b for (a, size), (b, _) in zip(spans, spans[1:])), launch
        gemm = launches[1]
        r_s, k_s, n_s, _, ctas, limit, mode, _ = gemm.scalars
        assert (r_s, k_s, n_s) == (rows, k, n)
        assert mode in (0, 1, 2), (family, rows, gemm)
        assert 0 < ctas <= sms and limit == 4 * sms, (family, rows, gemm)
        # The GEMM runs on ``ctas`` CTAs, chosen so that no tile's K range is split: a row's result never depends
        # on the rows sharing its launch, and nothing lands in the partial scratch.
        tile = (192, 128, 64)[mode]
        assert mode == 2 or _split_slots(k // 128, n // 128, rows, tile, ctas) == (0, 0), (family, rows, gemm)
        assert gemm.scratch["partial"][1] == 0, (family, rows, gemm)

    if sms == 188 and family in ("hy4_k8_s1", "ergo_k8_s2_raw"):
        # m=1778 is the boundary of the 8% tile-waste rule: 192-row tiles, data-parallel on the unsplit CTA count.
        l_1777 = routes.dense_launches_a8(k, n, bits, side, 1777, sms, out_f32=out_f32, out_raw_f32=out_raw_f32)[1]
        l_1778 = routes.dense_launches_a8(k, n, bits, side, 1778, sms, out_f32=out_f32, out_raw_f32=out_raw_f32)[1]
        assert l_1777.scalars[6] == 1
        assert l_1778.scalars[6] == 0
        tag, dp, sk = _classify_a8_launch(k, n, 1778, 0, l_1778.scalars[4])
        assert tag == "192x128_dp" and dp > 0 and sk == 0, (family, tag, dp, sk)


def test_a8_entry_points_match_abi_table(monkeypatch):
    """Every A8 entry point's __call__ parameter names match its AOT operand + scalar table,
    and raw_f32 programs strictly omit svh."""
    import inspect

    from b12x.gemm.trellis_linear import _v41_prefill_a8, _v41_routes as routes

    seen = {}

    def record(launch, *, name, operands, scalars, **_):
        names = list(inspect.signature(type(launch).__call__).parameters)
        assert names[0] == "self" and names[-1] == "stream", name
        seen[name] = names[1:-1]
        assert seen[name] == [o.name for o in operands] + [s.name for s in scalars], name

    monkeypatch.setattr(_v41_prefill_a8, "compile_program", record)

    _v41_prefill_a8.compile_v41_h128_quant_a8_aot()
    _v41_prefill_a8.compile_v41_wo_a_quant_a8_aot()
    for bits in (3, 4, 5):
        _v41_prefill_a8.compile_v41_prefill_a8_aot(bits, 1, False, wo_a_mode=True)
        with pytest.raises(ValueError, match="wo_a_mode"):
            _v41_prefill_a8.compile_v41_prefill_a8_aot(bits, 1, False, wo_a_mode=True, out_raw_f32=True)
    for bits in (3, 4, 5, 6, 8):
        for side in (1, 2):
            for out_f32 in (False, True):
                _v41_prefill_a8.compile_v41_prefill_a8_aot(bits, side, out_f32)
            _v41_prefill_a8.compile_v41_prefill_a8_aot(bits, side, out_raw_f32=True)
            assert "svh" not in seen[f"v41_prefill_a8_k{bits}_s{side}_raw_f32"]

    launches = [
        launch
        for rows in (1, 64, 128, 129, 1778, 2304, 4096)
        for launch in (
            *(one for bits in (3, 4, 5) for one in routes.wo_a_launches_a8(bits, rows, 188)),
            *(
                one
                for _, k, n, bits, side, out_f32, out_raw_f32 in CROSS_FAMILY_A8_DENSE
                for one in routes.dense_launches_a8(
                    k, n, bits, side, rows, 188, out_f32=out_f32, out_raw_f32=out_raw_f32
                )
            ),
        )
    ]
    assert {launch.program for launch in launches} <= set(seen)
    tensors = {"x", "frequencies", "payload", "suh", "svh", "payload_ptrs", "suh_ptrs", "svh_ptrs", "output", "counter"}
    for launch in launches:
        names = seen[launch.program]
        pointers = names[: len(names) - len(launch.scalars)]
        assert set(pointers) <= tensors | set(launch.scratch), launch
        assert not set(names[len(pointers) :]) & (tensors | set(launch.scratch)), launch


def test_v41_prefill_a8_raw_constructor_unconditional_and_scalar_validation(monkeypatch):
    """Direct construction of V41PrefillA8Raw forces raw FP32 / non-wo_a mode, and A8 AOT
    factories reject invalid rows/k/n/tile_mode at the AOT scalar boundary."""
    from b12x.gemm.trellis_linear import _v41_prefill_a8 as a8

    for bits in (3, 4, 5, 6, 8):
        for side in (1, 2):
            raw = a8.V41PrefillA8Raw(bits, side)
            assert raw.bits == bits
            assert raw.side == side
            assert raw.input_units is (side == 2)
            assert raw.out_f32 is True
            assert raw.out_raw_f32 is True
            assert raw.wo_a_mode is False
    for bad_kw in ({"out_f32": False}, {"out_raw_f32": False}, {"wo_a_mode": True}):
        with pytest.raises(TypeError):
            a8.V41PrefillA8Raw(5, 1, **bad_kw)

    validators = {}

    def record(launch, *, name, validate_scalars=None, **_):
        validators[name] = validate_scalars
        return name

    monkeypatch.setattr(a8, "compile_program", record)
    a8.compile_v41_h128_quant_a8_aot()
    a8.compile_v41_prefill_a8_aot(5, 1, False)
    a8.compile_v41_prefill_a8_aot(5, 1, True)
    a8.compile_v41_prefill_a8_aot(5, 1, False, wo_a_mode=True)
    a8.compile_v41_prefill_a8_aot(8, 2, False, out_raw_f32=True)

    q_val = validators["v41_h128_quant_a8"]
    assert q_val is not None
    q_val((0, 128, 752))
    for _, k, _, _, _, _, _ in CROSS_FAMILY_A8_DENSE:
        q_val((64, k, 752))
    with pytest.raises(ValueError, match="rows"):
        q_val((-1, 128, 752))
    for bad_k in (-128, 0, 1, 64, 127, 129, 192, 255):
        with pytest.raises(ValueError, match="k"):
            q_val((16, bad_k, 752))

    for gemm_name in (
        "v41_prefill_a8_k5_s1_bf16",
        "v41_prefill_a8_k5_s1_f32",
        "v41_prefill_a8_k5_wo_a",
        "v41_prefill_a8_k8_s2_raw_f32",
    ):
        g_val = validators[gemm_name]
        assert g_val is not None, gemm_name
        g_val((0, 128, 128, 0, 188, 752, 1, -4))
        for mode in (0, 1, 2):
            g_val((128, 4096, 8192, 0, 188, 752, mode, -4))
        for _, k, n, _, _, _, _ in CROSS_FAMILY_A8_DENSE:
            g_val((64, k, n, 0, 188, 752, 2, 4))
        with pytest.raises(ValueError, match="rows"):
            g_val((-1, 512, 512, 0, 188, 752, 1, -4))
        for bad_k in (-128, 0, 1, 64, 127, 129, 192):
            with pytest.raises(ValueError, match="k"):
                g_val((64, bad_k, 512, 0, 188, 752, 1, -4))
        for bad_n in (-128, 0, 1, 64, 127, 129, 192):
            with pytest.raises(ValueError, match="n"):
                g_val((64, 512, bad_n, 0, 188, 752, 1, -4))
        for bad_mode in (-1, 3):
            with pytest.raises(ValueError, match="tile_mode"):
                g_val((64, 512, 512, 0, 188, 752, bad_mode, -4))


def test_prefill_a8_offline_sm120_zero_spills(tmp_path: Path):
    """Offline SM120 AOT export verifies header ABI and 0 spills (STACK=0, LOCAL=0, LDL/STL=0)
    across ALL 35 A8 programs: (K in {3,4,5,6,8} x side in {1,2} x {bf16,f32,raw_f32}),
    wo_a K3/4/5, and both A8 quantizers."""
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
from b12x.gemm.trellis_linear._v41_prefill_a8 import (
    compile_v41_h128_quant_a8_aot,
    compile_v41_prefill_a8_aot,
    compile_v41_wo_a_quant_a8_aot,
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

cases = [
    ("q_h128", 0, 0, False, False, False, 8),
    ("q_wo_a", 0, 0, False, False, False, 9),
]
for bits in (3, 4, 5, 6, 8):
    for side in (1, 2):
        cases.append(("a8", bits, side, False, False, False, 16))
        cases.append(("a8", bits, side, True, False, False, 16))
        cases.append(("a8", bits, side, False, False, True, 15))
for bits in (3, 4, 5):
    cases.append(("a8", bits, 1, False, True, False, 16))

def run_one(case):
    kind, bits, side, out_f32, wo_a, out_raw, nargs = case
    with exportable_compilation():
        if kind == "q_h128":
            prog = compile_v41_h128_quant_a8_aot()
        elif kind == "q_wo_a":
            prog = compile_v41_wo_a_quant_a8_aot()
        else:
            prog = compile_v41_prefill_a8_aot(bits, side, out_f32, wo_a_mode=wo_a, out_raw_f32=out_raw)
    stem = prog.name
    out = out_root / stem
    out.mkdir(parents=True, exist_ok=True)
    prog.export_to_c(str(out), stem, "cuteafd_" + stem)
    hdr = validate_exported_header(prog, out / f"{{stem}}.h", "cuteafd_" + stem)
    assert hdr["argument_count"] == nargs, (stem, hdr["argument_count"], nargs)
    if out_raw:
        assert "svh" not in [o.name for o in prog.operands], stem
        assert prog.geometry["output_dtype"] == "raw_f32", stem
    cubins = extract_cubins((out / f"{{stem}}.o").read_bytes())
    assert cubins, f"{{stem}}: no embedded cubins"
    summary = []
    for idx, cubin in enumerate(cubins):
        cpath = out / f"{{stem}}.{{idx}}.cubin"
        cpath.write_bytes(cubin)
        res = subprocess.run([cuobjdump, "--dump-resource-usage", str(cpath)],
                             capture_output=True, text=True, check=True).stdout
        funcs = list(re.finditer(r"Function\\s+(\\S+):.*?REG:(\\d+)\\s+STACK:(\\d+)\\s+SHARED:(\\d+)\\s+LOCAL:(\\d+)", res, re.S))
        assert funcs, (stem, idx, res)
        for m in funcs:
            reg, stack, shared, local = int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5))
            assert stack == 0, (stem, m.group(1), m.group(0))
            assert local == 0, (stem, m.group(1), m.group(0))
            assert shared <= 101376, (stem, m.group(1), shared)
            summary.append((m.group(1), reg, stack, shared, local))
        sass = subprocess.run([cuobjdump, "--dump-sass", str(cpath)],
                              capture_output=True, text=True, check=True).stdout
        for sline in sass.splitlines():
            if "/*" in sline and "*/" in sline:
                assert not re.search(r"\\b(?:LDL|STL)(?:\\.[A-Z0-9]+)*\\b", sline), (stem, sline)
        for fn_blk in sass.split("Function : ")[1:]:
            fn = fn_blk.splitlines()[0].strip()
            insns = re.findall(
                r"/\\*([0-9a-f]+)\\*/\\s+(.+?)\\s*;\\s*/\\*\\s*0x[0-9a-f]+\\s*\\*/\\s*/\\*\\s*0x([0-9a-f]+)\\s*\\*/",
                fn_blk, re.S,
            )
            if not any("UBLKCP" in op for _, op, _ in insns):
                continue
            a1t0_sites = [i for i, (_, op, _) in enumerate(insns) if "SYNCS.ARRIVE.TRANS64.A1T0" in op]
            assert a1t0_sites, (stem, fn, "TMA kernel missing consumer SYNCS.ARRIVE.TRANS64.A1T0")
            for idx_a in a1t0_sites:
                f_idx = next(
                    (j for j in range(idx_a - 1, max(-1, idx_a - 128), -1) if "FENCE.VIEW.ASYNC.S" in insns[j][1]),
                    None,
                )
                assert f_idx is not None, (stem, fn, insns[idx_a], "missing FENCE.VIEW.ASYNC.S before TMA release")
                wr = (int(insns[f_idx][2], 16) >> 46) & 7
                assert wr < 6, (stem, fn, insns[f_idx])
                waited = False
                for k_i in range(f_idx + 1, idx_a + 1):
                    _, kop, kctrl = insns[k_i]
                    assert not re.search(r"\\b(?:BRA|BRX|CALL|RET|EXIT|LDS|LDSM|FENCE|BSSY|BSYNC)\\b", kop), (stem, fn, kop)
                    if not waited:
                        if ((int(kctrl, 16) >> 52) & (1 << wr)) and not kop.startswith("@"):
                            waited = True
                        else:
                            assert ((int(kctrl, 16) >> 46) & 7) != wr, (stem, fn, kop)
                assert waited, (stem, fn, insns[f_idx], insns[idx_a], "FENCE.VIEW.ASYNC.S barrier not drained before SYNCS.ARRIVE")
    return stem, nargs, summary

workers = min(4, os.cpu_count() or 1)
with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
    done = list(ex.map(run_one, cases))
assert len(done) == len(cases)
assert not torch.cuda.is_initialized()
for stem, nargs, summary in done:
    parts = ", ".join(f"{{fn.split('_')[-1]}}:REG={{r}}/SMEM={{sh}}" for fn, r, st, sh, lo in summary)
    print(f"OK {{stem}} (nargs={{nargs}}): {{parts}}")
"""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=900
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    if result.stdout:
        print(result.stdout)


def _make_dense_mul1_matrix_a8(rng, k: int, n: int, bits: int, side: int, *, num_unique_blocks: int = 11):
    """Asymmetric non-uniform [K, N] MUL1 payload + independent FP64 true & single-HFMA2 INT8 weight oracles."""
    import numpy as np
    import torch

    from tests._reference.native_trellis import Reference

    ref = Reference("mul1")
    blk_bytes = 64 * 32 * bits
    raw_blocks = [rng.integers(0, 256, blk_bytes, dtype=np.uint8) for _ in range(num_unique_blocks)]

    dec_true_blocks = []
    dec_q8_blocks = []
    k32 = np.array([0x32ED], dtype="<u2").view("<f2").astype(np.float64)[0]
    b32 = np.array([0x6368], dtype="<u2").view("<f2").astype(np.float64)[0]

    for raw in raw_blocks:
        raw_bytes = raw.tobytes()
        dec_true_blocks.append(ref.decode_unit(raw_bytes, bits, "gate", 128))
        # Independent exact single-HFMA2 INT8 weight reconstruction from codewords (no kernel imports):
        states = ref.codewords(raw_bytes, bits)  # [64, 256]
        prod = states * np.uint32(0x83DCD12D)
        summed = sum((prod >> sh) & 255 for sh in (0, 8, 16, 24))
        acc_f16 = (summed + 0x6400).astype("<u2").view("<f2").astype(np.float64)
        # Exact fused multiply-add rounded once to FP16: low byte is two's complement int8 = round(32*w).
        fma_f16 = np.float16(acc_f16 * k32 + b32).view(np.uint16)
        w_s8 = (fma_f16 & np.uint16(0xFF)).astype(np.int8).astype(np.float64) / 32.0
        tiles = np.empty((len(states), 16, 16), dtype=np.float64)
        for lane in range(32):
            r, c = 2 * (lane % 4), lane // 4
            positions = ((r, c), (r + 1, c), (r + 8, c), (r + 9, c), (r, c + 8), (r + 1, c + 8), (r + 8, c + 8), (r + 9, c + 8))
            for j, (row, col) in enumerate(positions):
                tiles[:, row, col] = w_s8[:, 8 * lane + j]
        dec_q8_blocks.append(tiles.reshape(8, 8, 16, 16).transpose(0, 2, 1, 3).reshape(128, 128))

    dec_true_t = torch.tensor(np.stack(dec_true_blocks, axis=0), device="cuda", dtype=torch.float64)
    dec_q8_t = torch.tensor(np.stack(dec_q8_blocks, axis=0), device="cuda", dtype=torch.float64)

    kb_cnt, nb_cnt = k // 128, n // 128
    if side == 1:
        order = [raw_blocks[(kb + 3 * nb) % num_unique_blocks] for nb in range(nb_cnt) for kb in range(kb_cnt)]
    else:
        order = [raw_blocks[(kb + 3 * nb) % num_unique_blocks] for kb in range(kb_cnt) for nb in range(nb_cnt)]
    payload = torch.tensor(np.concatenate(order), device="cuda", dtype=torch.uint8)

    kb_idx = torch.arange(kb_cnt, device="cuda")[:, None]
    nb_idx = torch.arange(nb_cnt, device="cuda")[None, :]
    b_idx = (kb_idx + 3 * nb_idx) % num_unique_blocks
    w_true_f64 = dec_true_t[b_idx].permute(0, 2, 1, 3).reshape(k, n).contiguous()
    w_q8_f64 = dec_q8_t[b_idx].permute(0, 2, 1, 3).reshape(k, n).contiguous()
    return payload, w_true_f64, w_q8_f64


@pytest.mark.requires_sm120(reason="MUL1 Core INT8 A8 prefill is SM120-only")
@pytest.mark.parametrize(
    "family,k,n,bits,side,out_f32,out_raw_f32,row_list,required_modes",
    [
        # qwen4_moe K6 side=1 bf16: exercises 64x128, 128x128_sk, 128x128_dp, 192x128_dp
        ("qwen4_moe_k6_s1", 2048, 8192, 6, 1, False, False, (64, 130, 768, 2304), {"64x128", "128x128_sk", "128x128_dp", "192x128_dp"}),
        # hy4_flash K6 side=2 raw_f32: exercises 64x128, 128x128_sk, 128x128_dp
        ("hy4_flash_k6_s2_raw", 3072, 3072, 6, 2, False, True, (64, 130, 768, 2304), {"64x128", "128x128_sk", "128x128_dp"}),
        # glm5_flash / ernie55_flash K6 side=2 raw_f32: exercises 64x128, 128x128_sk, 192x128_sk (m=2304 & m=4096), 192x128_dp (m=3264)
        ("glm5_flash_k6_s2_raw", 4096, 4096, 6, 2, False, True, (64, 130, 2304, 3264, 4096), {"64x128", "128x128_sk", "192x128_dp", "192x128_sk"}),
        # hy4 K8 side=1 f32: exercises 64x128, 128x128_sk, 192x128_sk at m=1778 boundary, 192x128_dp at m=4096
        ("hy4_k8_s1_f32", 6144, 6144, 8, 1, True, False, (64, 130, 1778, 4096), {"64x128", "128x128_sk", "192x128_dp", "192x128_sk"}),
        # ergo K8 side=2 raw_f32: exercises 64x128, 128x128_sk, 192x128_sk at m=1778 & m=4096, 192x128_dp at m=3264
        ("ergo_k8_s2_raw", 4096, 8192, 8, 2, False, True, (64, 130, 1778, 3264, 4096), {"64x128", "128x128_sk", "192x128_dp", "192x128_sk"}),
        # ergo K8 side=2 bf16: verifies K8 bf16 epilogue across 64x128, 128x128_sk, 192x128_sk (m=1778), 192x128_dp (m=3264)
        ("ergo_k8_s2_bf16", 4096, 8192, 8, 2, False, False, (64, 130, 1778, 3264), {"64x128", "128x128_sk", "192x128_dp", "192x128_sk"}),
    ],
)
def test_prefill_a8_cross_family_fp64_oracle_and_raw_f32(
    family, k, n, bits, side, out_f32, out_raw_f32, row_list, required_modes
):
    """End-to-end dense_launches_a8 GPU verification across 64x128, 128x128, 192x128_dp, and
    192x128_sk (including m=1778 SK boundary and m=4096) against an independent FP64
    INT8-quantized-activation oracle, plus raw_f32 + trellis_output vs full f32 (~1e-7) check."""
    require_b12x()
    import numpy as np
    import torch

    from b12x.gemm.trellis_linear import _v41_prefill_a8 as a8, _v41_routes as routes
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_output_aot

    sms = torch.cuda.get_device_properties(0).multi_processor_count
    quant_prog = a8.compile_v41_h128_quant_a8_aot()
    gemm_prog = a8.compile_v41_prefill_a8_aot(bits, side, out_f32, out_raw_f32=out_raw_f32)
    full_f32_prog = a8.compile_v41_prefill_a8_aot(bits, side, out_f32=True) if out_raw_f32 else None
    out_xfm = compile_trellis_output_aot(features=n, max_rows=max(row_list), output_dtype="f32") if out_raw_f32 else None

    capacity = max(row_list)
    seed = 91280 + k + n + bits * 17 + side * 11
    rng = np.random.default_rng(seed)
    gen = torch.Generator("cuda").manual_seed(seed)
    x = (torch.randn(capacity, k, device="cuda", generator=gen) * 0.1).bfloat16()
    suh = (0.5 + torch.rand(k, device="cuda", generator=gen)).half() * 0.05
    svh = (0.5 + torch.rand(n, device="cuda", generator=gen)).half() * 0.05
    payload, w_true_f64, w_q8_f64 = _make_dense_mul1_matrix_a8(rng, k, n, bits, side)

    # Independent FP64 H128 + per-(row, K128) INT8 activation quantization oracle.
    idx = torch.arange(128, device="cuda")
    parity = sum((idx[:, None] & idx[None]) >> bit & 1 for bit in range(7)) & 1
    h128 = (1 - 2 * parity).double() / (128.0 ** 0.5)
    x_rot_f64 = (x.double() * suh.double()).reshape(capacity, k // 128, 128) @ h128
    amax = x_rot_f64.abs().amax(dim=-1, keepdim=True)
    inv = torch.where(amax > 0, 127.0 / amax, torch.zeros_like(amax))
    xq_int = torch.round(x_rot_f64 * inv).clamp(-127.0, 127.0)
    x_q8_f64 = (xq_int * (amax / 127.0)).reshape(capacity, k)

    pre_q8_f64 = x_q8_f64 @ w_q8_f64
    post_q8_f64 = (pre_q8_f64.reshape(capacity, n // 128, 128) @ h128).reshape(capacity, n) * svh.double()
    pre_true_f64 = x_rot_f64.reshape(capacity, k) @ w_true_f64
    post_true_f64 = (pre_true_f64.reshape(capacity, n // 128, 128) @ h128).reshape(capacity, n) * svh.double()

    guard = 4096
    nbytes = max(
        routes.launch_scratch_bytes(
            routes.dense_launches_a8(k, n, bits, side, r, sms, out_f32=out_f32, out_raw_f32=out_raw_f32)
        )
        for r in row_list
    )
    backing = torch.empty(nbytes + 2 * guard, dtype=torch.uint8, device="cuda")
    counter = torch.zeros(routes.counter_words(sms), dtype=torch.int32, device="cuda")
    out_dt = torch.float32 if (out_f32 or out_raw_f32) else torch.bfloat16
    output = torch.empty(capacity, n, dtype=out_dt, device="cuda")
    post_out = torch.empty(capacity, n, dtype=torch.float32, device="cuda") if out_raw_f32 else None
    full_f32_out = torch.empty(capacity, n, dtype=torch.float32, device="cuda") if out_raw_f32 else None

    programs = {quant_prog.name: quant_prog, gemm_prog.name: gemm_prog}
    seen_modes = set()

    for r in row_list:
        backing.fill_(0xFF)
        output.fill_(float("nan"))
        launches = routes.dense_launches_a8(k, n, bits, side, r, sms, out_f32=out_f32, out_raw_f32=out_raw_f32)
        mode_tag, _, _ = _classify_a8_launch(k, n, r, launches[1].scalars[6], sms)
        seen_modes.add(mode_tag)

        for launch in launches:
            prog = programs[launch.program]
            bound = {"x": x, "suh": suh, "payload": payload, "svh": svh, "output": output, "counter": counter}
            for name, (at, size) in launch.scratch.items():
                bound[name] = backing[guard + at : guard + at + max(size, 1)]
            prog.launch(*(bound[o.name] for o in prog.operands), scalars=launch.scalars)
        torch.cuda.synchronize()

        assert not counter.any(), f"{family} rows={r}: non-zero counters left"
        assert (backing[:guard] == 0xFF).all() and (backing[guard + nbytes :] == 0xFF).all(), f"{family} rows={r}: guard corrupted"
        if r < capacity:
            assert torch.isnan(output[r:]).all(), f"{family} rows={r}: tail rows corrupted"

        got = output[:r]
        assert torch.isfinite(got).all() and got.abs().max() > 0

        # 1) Independent FP64 INT8-quantized-activation oracle
        want_q8 = pre_q8_f64[:r] if out_raw_f32 else post_q8_f64[:r]
        rel_q8 = float(torch.linalg.vector_norm(got.double() - want_q8) / torch.linalg.vector_norm(want_q8))
        tol_q8 = 0.004 if out_dt == torch.bfloat16 else 0.001
        assert rel_q8 <= tol_q8, f"{family} rows={r} ({mode_tag}): q8_oracle rel={rel_q8:.6e} > {tol_q8}"

        # 2) Independent unquantized true-MUL1 FP64 oracle
        want_true = pre_true_f64[:r] if out_raw_f32 else post_true_f64[:r]
        rel_true = float(torch.linalg.vector_norm(got.double() - want_true) / torch.linalg.vector_norm(want_true))
        assert rel_true <= 0.02, f"{family} rows={r} ({mode_tag}): true_oracle rel={rel_true:.6e}"

        # 3) For raw_f32: raw_f32 + trellis_output vs full fused f32 must match to ~1e-7!
        rel_eq = None
        if out_raw_f32:
            post_out.fill_(float("nan"))
            out_xfm.launch(output, svh, post_out, scalars=(r, 4 * sms))
            full_f32_out.fill_(float("nan"))
            gemm_launch = launches[1]
            # Freshly poison partial scratch while keeping quantized (aq, asc) intact.
            p_at, p_sz = gemm_launch.scratch["partial"]
            if p_sz > 0:
                backing[guard + p_at : guard + p_at + p_sz].fill_(0xFF)
            bound_f32 = {
                "payload": payload,
                "svh": svh,
                "output": full_f32_out,
                "counter": counter,
            }
            for name, (at, size) in gemm_launch.scratch.items():
                bound_f32[name] = backing[guard + at : guard + at + max(size, 1)]
            full_f32_prog.launch(*(bound_f32[o.name] for o in full_f32_prog.operands), scalars=gemm_launch.scalars)
            torch.cuda.synchronize()
            assert not counter.any(), f"{family} rows={r}: non-zero counters after full_f32"
            rel_eq = float(
                torch.linalg.vector_norm(post_out[:r].double() - full_f32_out[:r].double())
                / torch.linalg.vector_norm(full_f32_out[:r].double())
            )
            assert rel_eq <= 1e-6, f"{family} rows={r} ({mode_tag}): raw_f32+trellis_output vs full f32 rel={rel_eq:.6e}"

        eq_str = f" raw+xfm_vs_f32={rel_eq:.2e}" if rel_eq is not None else ""
        print(
            f"[ORACLE] {family:20s} r={r:4d} {mode_tag:10s} "
            f"q8_rel={rel_q8:.2e} true_rel={rel_true:.2e}{eq_str} scratch={nbytes / (1 << 20):.2f}MiB"
        )

    if sms == 188:
        assert required_modes <= seen_modes, f"{family}: saw {seen_modes}, required {required_modes}"
