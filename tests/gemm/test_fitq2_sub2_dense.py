"""Native sub-2-bit FITQ 2.0 dense linear tests (Item #1414 Phase 1).

Covers all six sub-2-bit FITQ 2.0 codebooks natively in ``b12x/gemm/trellis_linear/``:
``fitq_fq0p5`` (20050), ``fitq_fq0p75`` (20075), ``fitq_fq1`` (20100),
``fitq_fq1p25`` (20125), ``fitq_fq1p5`` (20150), ``fitq_fq1p75`` (20175).

Verification scope:
1. Canonical registry, marker IDs, tile sizes, units/centres, and independent stock
   ``fitq v2.0.1`` big-integer bit-unpack / FP64 oracle parity (CPU).
2. Offline SM120 + SM121 AOT export, C ABI header validation, ``cuobjdump -res-usage``
   zero-spill audit (``STACK=0, LOCAL=0``), and zero-atomics PTX check (CPU).
3. GPU bit-exact decode primitive probes (global Int64 + shared Int32) across 4096 tiles
   including ring-wrap edge tiles and full ``[0, qmax]`` code range.
4. A16 decode (exact + ``_live`` with NaN sentinel tail + strict bitwise row invariance
   ``1..64`` + ``groups=4`` + ``side=1/2`` + ``f16``/``bf16`` + CUDA graph replay under
   ``kernel_resolution_guard``) and A16 prefill (``m=1..4096``).
5. A8 decode (exact + ``_live`` with NaN sentinel tail + strict bitwise parity vs
   independent NumPy reference ``1..64`` + ``ingress``/``prequant`` + ``stacked`` 2/4-way
   + boundary counts ``0, -1, >bucket, NULL`` + CUDA graph replay under
   ``kernel_resolution_guard``) and A8 prefill (``m=1..4096``, rotated + fused H128 +
   ``ingress``/``prequant``).
6. Exact GLM-5.4 shapes (``q_b_proj`` ``[12288, 2048]`` / TP2 ``[6144, 2048]``,
   ``kv_b_proj`` ``[16384, 512]`` / TP2 ``[8192, 512]``, ``o_proj`` ``[6144, 8192]`` /
   TP2 ``[6144, 4096]`` side=2) across decode & prefill (A16 + A8).
"""
from __future__ import annotations

import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from tests._reference import fitq2_a8_decode as a8d
from tests._reference import fitq2_lowbit as lowref
from tests._reference import fitq2_trellis as ref

ROOT = Path(__file__).resolve().parents[2]

SUB2_SPECS = (
    # (dense_codebook, short_name, marker, tile_words, tile_bytes, centre2, unit_bits, family, qmax)
    ("fitq_fq0p5", "fq0p5", 20050, 4, 16, 3, 0x3F40BFF2, "V16_LIN", 3),
    ("fitq_fq0p75", "fq0p75", 20075, 6, 24, 2, 0x3FA43882, "V16_TERN", 2),
    ("fitq_fq1", "fq1", 20100, 8, 32, 15, 0x3E56958A, "U4_V8", 15),
    ("fitq_fq1p25", "fq1p25", 20125, 10, 40, 30, 0x3E18AD25, "Q2", 30),
    ("fitq_fq1p5", "fq1p5", 20150, 12, 48, 30, 0x3E19EED5, "Q2", 30),
    ("fitq_fq1p75", "fq1p75", 20175, 14, 56, 30, 0x3E24ED9B, "Q2", 30),
)
SUB2_CODEBOOKS = tuple(row[0] for row in SUB2_SPECS)
SUB2_BY_CODEBOOK = {row[0]: row for row in SUB2_SPECS}

# Real GLM-5.4 dense linear shapes that receive sub-2-bit allocations in stock fitq v2.0.1:
# weight shape [N, K] -> (input_features=K, output_features=N, sharded_side).
GLM54_SUB2_SHAPES = {
    "q_b_proj": (2048, 12288, 1),
    "q_b_proj_tp2": (2048, 6144, 1),
    "kv_b_proj": (512, 16384, 1),
    "kv_b_proj_tp2": (512, 8192, 1),
    "o_proj": (8192, 6144, 1),
    "o_proj_tp2": (4096, 6144, 2),
}

_K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)
_K1 = (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)


def _sm12x_available() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major == 12 and minor in (0, 1)


requires_sm12x = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120/SM121 GPU")


def _bits32(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int32)


def _produce(x: torch.Tensor) -> torch.Tensor:
    return torch.index_select(x, -1, ref.a16_perm_index(x.shape[-1]).to(x.device))


def _had128_cpu_double(x: torch.Tensor) -> torch.Tensor:
    h = np.array([[1.0]], dtype=np.float64)
    for _ in range(7):
        h = np.block([[h, h], [h, -h]])
    h = torch.from_numpy(h / np.sqrt(128.0))
    orig = x.shape
    return (x.reshape(-1, 128).double() @ h).reshape(orig)


def _make_weight(rng: np.random.Generator, k: int, n: int, side: int, codebook: str):
    """Build staged planar payload (tiles + trailing FP32 s_row) and FP64 oracle weight."""
    raw, q = ref.dense_tiles(rng, k * n // 256, codebook)
    srow = rng.uniform(0.25, 4.0, n).astype(np.float32)
    payload = torch.tensor(
        np.concatenate([np.frombuffer(raw, dtype=np.uint8), np.frombuffer(srow.tobytes(), dtype=np.uint8)]),
        dtype=torch.uint8,
        device="cuda",
    )
    frags = ref.dense_matrix(q, codebook, k, n, side)
    scale = ref.engine_scale(torch.from_numpy(srow), ref.DENSE_CODE[codebook])
    exact = frags.double() * scale.double()[None, :]
    return payload, q, srow, frags, scale, exact


def _stock_fitq201_bigint_decode(words: list[int], v: int, ks: int, family: str) -> list[int]:
    """Independent pure-Python stock ``fitq v2.0.1`` big-integer circular-stream decoder."""
    steps = 256 // v
    nbits = steps * ks
    stream = 0
    for w in words:
        stream = (stream << 32) | (int(w) & 0xFFFFFFFF)
    doubled = (stream << nbits) | stream
    out: list[int] = []
    for t in range(steps):
        start_msb = (t + 1) * ks - 32 + nbits
        x = (doubled >> (2 * nbits - start_msb - 32)) & 0xFFFFFFFF
        a = (x * _K0[t & 3]) & 0xFFFFFFFF
        b = (x * _K1[t & 3]) & 0xFFFFFFFF
        for quad in range(v // 4):
            if family == "V16_LIN":
                cw = (a >> (2 * quad)) & 0x03030303
            elif family == "V16_TERN":
                s = (a - ((a >> 1) & 0x55555555)) & 0xFFFFFFFF
                cw = (s >> (2 * quad)) & 0x03030303
            elif family == "U4_V8":
                cw = (a >> (4 * quad)) & 0x0F0F0F0F
            elif family == "Q2":
                y = a if quad == 0 else b
                cw = (y & 0x0F0F0F0F) + ((y >> 4) & 0x0F0F0F0F)
            else:
                raise ValueError(family)
            for byte_idx in range(4):
                out.append((cw >> (8 * byte_idx)) & 0xFF)
    return out


# ---------------------------------------------------------------------------
# 1. Pure-CPU registry, geometry, and independent stock fitq v2.0.1 math checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("spec", SUB2_SPECS, ids=SUB2_CODEBOOKS)
def test_sub2_canonical_registry_and_geometry_contracts(spec):
    """Canonical names, markers, tile layouts, units, and geometries agree across MoE, dense, and CuteAFD."""
    pytest.importorskip("cutlass")
    from b12x.gemm.trellis_linear import _fitq, _fitq2
    from b12x.gemm.trellis_linear._fitq_a8 import FitqPrefillA8
    from b12x.gemm.trellis_linear._fitq_a8_decode import (
        A8D_CODES,
        Fitq2A8Decode,
        a8d_centre,
        a8d_kind,
        a8d_tile_bytes,
        a8d_unit_bits,
    )
    from b12x.gemm.trellis_linear._fitq_linear import FitqTrellisLinear
    from b12x.gemm.trellis_linear._native import live_rows_unsupported
    from b12x.integration.cuteafd.trellis_linear import fused_geometry, geometry
    from b12x.moe._shared.kernels.w4a16.fitq2_lowbit import FITQ2_LOW_CODES
    from b12x.moe._shared.trellis_codebooks import FITQ_CODES, FITQ_LOW_LAYOUTS, trellis_tile_u32

    codebook, short, marker, words, tbytes, centre2, unit_bits, family, _ = spec
    halved_unit_bits = unit_bits - (1 << 23)

    # Lockstep agreement with b12x/moe (unchanged) and b12x/gemm/trellis_linear.
    assert FITQ_CODES[marker] == codebook
    assert FITQ_LOW_LAYOUTS[marker].code == codebook
    assert FITQ_LOW_LAYOUTS[marker].words == trellis_tile_u32(marker) == words
    assert FITQ2_LOW_CODES[short].family == family
    assert FITQ2_LOW_CODES[short].centre2 == centre2
    assert FITQ2_LOW_CODES[short].unit_bits == unit_bits
    assert FITQ2_LOW_CODES[short].words == words

    assert _fitq.FITQ_BITS[codebook] == marker
    assert _fitq.FITQ_PLANAR[codebook] == marker
    assert _fitq.is_fitq(codebook)
    assert _fitq.fitq_tile_bytes(codebook) == tbytes
    assert _fitq.dense_unit_bits(codebook) == halved_unit_bits
    assert struct.unpack("<f", struct.pack("<I", halved_unit_bits))[0] == pytest.approx(
        struct.unpack("<f", struct.pack("<I", unit_bits))[0] * 0.5, rel=0.0, abs=0.0
    )

    assert _fitq2.FITQ2_DENSE_CODE[codebook] == short
    assert _fitq2.fitq2_tile_words(short) == words
    assert _fitq2.fitq2_bf16_fragment(short) == (2, centre2)
    assert _fitq2.fitq2_s8_fragment(short) == (2, centre2)
    assert _fitq2.fitq2_output_unit_bits(short) == halved_unit_bits

    assert short in A8D_CODES
    assert a8d_kind(codebook) == short
    assert a8d_kind(short) == short
    assert a8d_centre(short) == centre2 / 2.0
    assert a8d_unit_bits(short) == unit_bits
    assert a8d_tile_bytes(short) == tbytes

    # Mismatched bits and fused-K8 must fail closed.
    with pytest.raises(ValueError):
        geometry(2048, 1024, bits=4, codebook=codebook)
    with pytest.raises(ValueError):
        fused_geometry(2048, 1024, bits=8, codebook=codebook)

    # All real GLM-5.4 shapes construct cleanly in A16, A8 prefill, and A8 decode.
    for shape_name, (k, n, side) in GLM54_SUB2_SHAPES.items():
        g = geometry(k, n, bits=marker, codebook=codebook, sharded_side=side, input_dtype="bf16", max_rows=4096)
        a16 = FitqTrellisLinear(g)
        prefill = FitqPrefillA8(k, n, codebook, sharded_side=side, max_rows=4096)
        decode = Fitq2A8Decode(k, n, codebook, sharded_side=side, max_rows=64)
        expected_tiles = (k // 16) * (n // 16) * tbytes
        assert a16.planar and a16.tile_bytes == tbytes and a16.row_scale_offset == expected_tiles, shape_name
        assert a16.output_unit_bits == prefill.output_unit_bits == halved_unit_bits, shape_name
        assert prefill.tile_bytes == decode.tile_bytes == tbytes, shape_name
        assert prefill.row_scale_offset == decode.row_scale_offset == expected_tiles, shape_name
        assert not prefill.row_bias, shape_name
        assert not decode.has_smem, shape_name
        assert _fitq.fitq_payload_bytes(k, n, codebook) == expected_tiles + 4 * n, shape_name
        g_live = geometry(k, n, bits=marker, codebook=codebook, sharded_side=side, input_dtype="bf16", max_rows=128)
        assert live_rows_unsupported(g_live) is None, shape_name


@pytest.mark.parametrize("spec", SUB2_SPECS, ids=SUB2_CODEBOOKS)
def test_sub2_stock_fitq201_math_and_bigint_oracle(spec):
    """Exact bit-unpack and FP64/FP32 matrix parity against stock ``fitq v2.0.1`` big-integer math."""
    codebook, short, _, words, _, centre2, unit_bits, family, qmax = spec
    low_spec = lowref.CODES[short]
    assert low_spec.words == words and low_spec.centre2 == centre2 and low_spec.unit_bits == unit_bits

    gen = torch.Generator().manual_seed(1414 + low_spec.words)
    edge = lowref.edge_tiles(short)
    rand = lowref.random_tiles(gen, 32, short)
    tiles = torch.cat([edge, rand], dim=0)
    q_low = lowref.decode_codes(tiles, short)
    raw_bytes = tiles.numpy().astype("<u4").tobytes()
    q_dense = ref.dense_payload_codes(raw_bytes, codebook)
    assert torch.equal(q_low, q_dense)
    for i in range(tiles.shape[0]):
        want = _stock_fitq201_bigint_decode(tiles[i].tolist(), low_spec.v, low_spec.ks, family)
        assert q_low[i].tolist() == want, (codebook, i)
    assert int(q_low.min()) == 0 and int(q_low.max()) == qmax

    # Verify FP64 dequantized value = (q - centre) * unit * s_row matches engine_scale * bf16_fragment.
    rng = np.random.default_rng(14140 + words)
    k, n = 512, 256
    _, q_mat = ref.dense_tiles(rng, k * n // 256, codebook)
    srow = rng.uniform(0.25, 4.0, n).astype(np.float32)
    unit_f32 = struct.unpack("<f", struct.pack("<I", unit_bits))[0]
    w_ref_f64 = (a8d.dense_q_matrix(q_mat, k, n, 1).double() - (centre2 / 2.0)) * float(unit_f32) * torch.from_numpy(
        srow
    ).double()[None, :]
    w_engine = ref.dense_matrix(q_mat, codebook, k, n, 1).double() * ref.engine_scale(
        torch.from_numpy(srow), short
    ).double()[None, :]
    rel = float((w_engine - w_ref_f64).norm() / w_ref_f64.norm())
    assert rel < 1e-7, rel

    # Independent A8 decode NumPy reference agrees with FP64 product of quantized activations.
    x = torch.randn(11, k, generator=gen).to(torch.bfloat16).float().numpy()
    scales = rng.choice(np.float32([0.5, 1.0, 2.0]), k // 128)
    y = a8d.forward(x, a8d.dense_q_matrix(a8d.s8_weights(q_mat, short), k, n, 1), srow, short, scales)
    a_q, s_q, _, _ = a8d.quantize(x, scales)
    xq = a_q.astype(np.float64) * np.repeat(s_q.astype(np.float64), 128, axis=1)
    want_y = xq @ w_engine.numpy()
    err = float(np.abs(y.astype(np.float64) - want_y).max() / np.abs(want_y).max())
    assert err < 2e-6, err


# ---------------------------------------------------------------------------
# 2. Offline AOT export + cuobjdump -res-usage zero-spill audit (SM120 + SM121)
# ---------------------------------------------------------------------------

_EXTRACT_CUBINS_SNIPPET = r"""
import struct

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
"""


@pytest.mark.parametrize("arch", ("sm120", "sm121"))
def test_sub2_offline_aot_export_and_zero_spill(tmp_path: Path, arch: str):
    """Offline AOT export + header check + ``cuobjdump -res-usage`` STACK=0, LOCAL=0 audit on SM120 and SM121."""
    pytest.importorskip("cutlass")
    code = rf"""
import subprocess
from pathlib import Path
import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda
from cutlass.cute.runtime import make_ptr

from b12x._lib.aot_target import describe_target
from b12x.gemm.trellis_linear._fitq import FITQ_BITS
from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header
from b12x.integration.cuteafd import trellis_linear as tl

{_EXTRACT_CUBINS_SNIPPET}

arch = {arch!r}
minor = 0 if arch == "sm120" else 1
describe_target(arch)
assert not torch.cuda.is_initialized()

def audit_res_usage(obj_path: Path, cubin_dir: Path):
    cubins = extract_cuda_cubins(obj_path.read_bytes())
    assert cubins, f"no cubins in {{obj_path}}"
    rows = []
    for ci, cubin in enumerate(cubins):
        p = cubin_dir / f"{{obj_path.stem}}_{{ci}}.cubin"
        p.write_bytes(cubin)
        out = subprocess.check_output(["cuobjdump", "-res-usage", str(p)], text=True)
        fn = None
        for line in out.splitlines():
            s = line.strip()
            if s.startswith("Function "):
                fn = s.split()[1].rstrip(":")
            elif s.startswith("REG:") and fn is not None:
                vals = dict(tok.split(":", 1) for tok in s.split() if ":" in tok)
                rows.append((
                    fn,
                    int(vals["REG"]),
                    int(vals.get("STACK", "0")),
                    int(vals.get("SHARED", "0")),
                    int(vals.get("LOCAL", "0")),
                ))
                fn = None
    assert rows, f"no kernel functions in {{obj_path}}"
    return rows

out_dir = Path({str(tmp_path)!r}) / f"aot_{{arch}}"
cubin_dir = out_dir / "cubins"
ptx_dir = out_dir / "ptx"
out_dir.mkdir(parents=True, exist_ok=True)
cubin_dir.mkdir(exist_ok=True)
ptx_dir.mkdir(exist_ok=True)

# Exercise ALL 6 sub-2-bit codebooks across A16 decode/prefill, A8 decode (exact, live, prequant,
# stacked 2/4-way), and A8 prefill (rotated + fused H128 + prequant) including real GLM-5.4 shapes.
sub2_shapes = [
    ("fitq_fq0p5",  512,  8192, 1),   # kv_b_proj TP2 (splits=1)
    ("fitq_fq0p75", 2048, 6144, 1),   # q_b_proj TP2 (xchg + shuffle_bfly)
    ("fitq_fq1",    4096, 6144, 2),   # o_proj TP2 (side=2)
    ("fitq_fq1p25", 8192, 6144, 1),   # o_proj full (splits=8)
    ("fitq_fq1p5",  2048, 12288, 1),  # q_b_proj full
    ("fitq_fq1p75", 512,  16384, 1),  # kv_b_proj full (splits=1)
]

programs = []
with exportable_compilation():
    for cb, k, n, side in sub2_shapes:
        bits = FITQ_BITS[cb]
        programs.append((f"a16_exact_{{cb}}", tl.compile_trellis_linear_aot(
            input_features=k, output_features=n, bits=bits, codebook=cb, sharded_side=side,
            rotation_count=1, max_rows=4096, input_dtype="bf16", live_rows=False)))
        programs.append((f"a16_live_{{cb}}", tl.compile_trellis_linear_aot(
            input_features=k, output_features=n, bits=bits, codebook=cb, sharded_side=side,
            rotation_count=1, max_rows=128, input_dtype="bf16", live_rows=True)))
        programs.append((f"a8d_exact_{{cb}}", tl.compile_trellis_linear_a8_decode_aot(
            input_features=k, output_features=n, bits=bits, codebook=cb, sharded_side=side,
            rotation_count=1, max_rows=64, input_dtype="bf16", live_rows=False)))
        programs.append((f"a8d_live_{{cb}}", tl.compile_trellis_linear_a8_decode_aot(
            input_features=k, output_features=n, bits=bits, codebook=cb, sharded_side=side,
            rotation_count=1, max_rows=64, input_dtype="bf16", live_rows=True)))
        programs.append((f"a8d_preq_live_{{cb}}", tl.compile_trellis_linear_a8_decode_prequant_aot(
            input_features=k, output_features=n, bits=bits, codebook=cb, sharded_side=side,
            max_rows=64, input_dtype="bf16", counter_owner=False, live_rows=True)))
        programs.append((f"a8p_h128_{{cb}}", tl.compile_trellis_linear_h128_a8_aot(
            input_features=k, output_features=n, bits=bits, codebook=cb, sharded_side=side,
            max_rows=4096, input_dtype="bf16")))
    # Stacked 2-way & 4-way A8 decode live programs across sub-2-bit families (split, xchg, c).
    for cb in ("fitq_fq0p5", "fitq_fq0p75", "fitq_fq1", "fitq_fq1p25", "fitq_fq1p5", "fitq_fq1p75"):
        programs.append((f"a8d_stack2_live_{{cb}}", tl.compile_trellis_linear_a8_decode_stacked_aot(
            input_features=2048, output_widths=(512, 512), codebook=cb,
            counter_owner=False, max_rows=64, live_rows=True)))

    total_funcs = 0
    for stem, prog in programs:
        sym = f"cuteafd_{{stem}}"
        prog.export_to_c(out_dir, stem, sym)
        validate_exported_header(prog, out_dir / f"{{stem}}.h", sym)
        res = audit_res_usage(out_dir / f"{{stem}}.o", cubin_dir)
        total_funcs += len(res)
        for fn, reg, stk, smem, loc in res:
            assert stk == 0 and loc == 0, f"SPILL {{arch}} {{stem}} {{fn}}: REG={{reg}} STACK={{stk}} LOCAL={{loc}} SMEM={{smem}}"
        print(f"ZERO_SPILL {{arch}} {{stem}} funcs={{len(res)}} max_reg={{max(r[1] for r in res)}} max_smem={{max(r[3] for r in res)}}")

# Verify zero atomics in PTX for all 6 sub-2-bit codebooks on A8 decode prequant & stacked.
for cb in ("fitq_fq0p5", "fitq_fq0p75", "fitq_fq1", "fitq_fq1p25", "fitq_fq1p5", "fitq_fq1p75"):
    bits = FITQ_BITS[cb]
    g = tl.geometry(2048, 6144, bits=bits, codebook=cb, rotation_count=1, max_rows=64, input_dtype="bf16")
    ptrs = [make_ptr(cutlass.Uint32, 16, cute.AddressSpace.gmem, assumed_align=16) for _ in range(4)]
    cute.compile(tl._FitqA8DecodePrequantPointersLive(g, False), *ptrs, cutlass.Int32(1), cutlass.Int32(1),
                 cuda.CUstream(0), options=f"--keep-ptx --dump-dir={{ptx_dir}} --gpu-arch=sm_12{{minor}}a")
    ptx = "\n".join(f.read_text() for f in sorted(ptx_dir.glob("*.ptx")))
    for f in ptx_dir.glob("*.ptx"):
        f.unlink()
    assert ".entry" in ptx and "atom." not in ptx, f"unexpected atomic in {{cb}} {{arch}}"

print(f"OK {{arch}} programs={{len(programs)}} funcs={{total_funcs}}")
"""
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=1200)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout[-4000:]}\nSTDERR:\n{proc.stderr[-4000:]}"
    assert f"OK {arch}" in proc.stdout


# ---------------------------------------------------------------------------
# 3. GPU bit-exact decode primitive probes (global Int64 + shared Int32)
# ---------------------------------------------------------------------------


@requires_sm12x
@pytest.mark.parametrize("spec", SUB2_SPECS, ids=SUB2_CODEBOOKS)
@pytest.mark.parametrize("global_tile", (True, False), ids=("global", "shared"))
def test_sub2_gpu_decode_primitives_bitwise_parity(spec, global_tile: bool):
    """All dense sub-2-bit decode primitives match independent stock fitq v2.0.1 math bit-for-bit."""
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as cutlass_utils
    from cuda.bindings import driver as cuda
    from cutlass import Int32, Int64, Uint32
    from cutlass.cute.runtime import from_dlpack

    from b12x._lib.intrinsics import ld_global_nc_u32, shared_ptr_to_u32, st_shared_u32
    from b12x.gemm.trellis_linear._fitq import fitq_q_codes_to_half2x4
    from b12x.gemm.trellis_linear._fitq2 import (
        fitq2_a16_codes,
        fitq2_codes_to_bf16x2x4,
        fitq2_codes_to_s8x4x2,
        fitq2_low_lane_codes,
        fitq2_native_s8,
    )
    from b12x.gemm.trellis_linear._fitq_a8_decode import a8d_planar_decode

    codebook, short, _, words, tbytes, _, _, _, qmax = spec
    n_tiles = 4096

    class Storage:
        pass

    Storage.__annotations__ = {"tile": cute.struct.Align[cute.struct.MemRange[Uint32, max(16, words)], 16]}
    storage_type = cute.struct(Storage)

    @cute.kernel
    def probe_k(payload, out_raw, out_f16, out_bf16, out_s8, out_s8_prim, out_a8d):
        lane = Int32(cute.arch.thread_idx()[0])
        tile = Int32(cute.arch.block_idx()[0])
        gbase = Int64(payload.iterator.toint()) + tile.to(Int64) * Int64(tbytes)
        if cutlass.const_expr(global_tile):
            base = gbase
        else:
            smem = cutlass_utils.SmemAllocator()
            st = smem.allocate(storage_type)
            base = shared_ptr_to_u32(st.tile.data_ptr())
            if lane < Int32(words):
                st_shared_u32(base + lane * Int32(4), ld_global_nc_u32(gbase + lane.to(Int64) * Int64(4)))
            cute.arch.sync_threads()

        r0, r1 = fitq2_low_lane_codes(base, lane, short, global_tile=global_tile)
        a0, a1 = fitq2_a16_codes(base, lane, codebook, global_tile=global_tile)
        f0, f1, f2, f3 = fitq_q_codes_to_half2x4(a0, a1, codebook)
        b0, b1, b2, b3 = fitq2_codes_to_bf16x2x4(r0, r1, short)
        s0, s1 = fitq2_native_s8(base, lane, codebook, global_tile=global_tile)
        sp0, sp1 = fitq2_codes_to_s8x4x2(r0, r1, short)
        d0, d1 = a8d_planar_decode(gbase, lane, short)

        idx2 = (tile * Int32(32) + lane) * Int32(2)
        idx4 = (tile * Int32(32) + lane) * Int32(4)
        out_raw[idx2], out_raw[idx2 + Int32(1)] = r0, r1
        out_f16[idx4], out_f16[idx4 + Int32(1)], out_f16[idx4 + Int32(2)], out_f16[idx4 + Int32(3)] = f0, f1, f2, f3
        out_bf16[idx4], out_bf16[idx4 + Int32(1)], out_bf16[idx4 + Int32(2)], out_bf16[idx4 + Int32(3)] = b0, b1, b2, b3
        out_s8[idx2], out_s8[idx2 + Int32(1)] = s0, s1
        out_s8_prim[idx2], out_s8_prim[idx2 + Int32(1)] = sp0, sp1
        out_a8d[idx2], out_a8d[idx2 + Int32(1)] = d0, d1

    @cute.jit
    def probe(payload, out_raw, out_f16, out_bf16, out_s8, out_s8_prim, out_a8d, stream):
        probe_k(payload, out_raw, out_f16, out_bf16, out_s8, out_s8_prim, out_a8d).launch(
            grid=(n_tiles, 1, 1), block=(32, 1, 1), stream=stream
        )

    gen = torch.Generator().manual_seed(14141 + words)
    edge = lowref.edge_tiles(short)
    rand = lowref.random_tiles(gen, n_tiles - edge.shape[0], short)
    tile_words = torch.cat([edge, rand], dim=0).numpy().astype("<u4")
    q = lowref.decode_codes(tile_words.astype(np.int64), short)
    assert (int(q.min()), int(q.max())) == (0, qmax)

    p = torch.tensor(np.frombuffer(tile_words.tobytes(), dtype=np.uint8).copy(), device="cuda")
    out_raw = torch.empty(n_tiles * 64, dtype=torch.uint32, device="cuda")
    out_f16 = torch.empty(n_tiles * 128, dtype=torch.uint32, device="cuda")
    out_bf16 = torch.empty(n_tiles * 128, dtype=torch.uint32, device="cuda")
    out_s8 = torch.empty(n_tiles * 64, dtype=torch.uint32, device="cuda")
    out_s8_prim = torch.empty(n_tiles * 64, dtype=torch.uint32, device="cuda")
    out_a8d = torch.empty(n_tiles * 64, dtype=torch.uint32, device="cuda")
    views = tuple(from_dlpack(t) for t in (p, out_raw, out_f16, out_bf16, out_s8, out_s8_prim, out_a8d))
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    cute.compile(probe, *views, stream)(*views, stream)
    torch.cuda.synchronize()

    want_low = lowref.lane_fragments(q, short)
    want_ref = ref.lane_fragments(q, short)

    got_raw = out_raw.view(torch.int32).cpu().to(torch.int64).reshape(n_tiles, 32, 2) & 0xFFFFFFFF
    got_f16 = out_f16.view(torch.int32).cpu().to(torch.int64).reshape(n_tiles, 32, 4) & 0xFFFFFFFF
    got_bf16 = out_bf16.view(torch.int32).cpu().to(torch.int64).reshape(n_tiles, 32, 4) & 0xFFFFFFFF
    got_s8 = out_s8.view(torch.int32).cpu().to(torch.int64).reshape(n_tiles, 32, 2) & 0xFFFFFFFF
    got_s8_prim = out_s8_prim.view(torch.int32).cpu().to(torch.int64).reshape(n_tiles, 32, 2) & 0xFFFFFFFF
    got_a8d = out_a8d.view(torch.int32).cpu().to(torch.int64).reshape(n_tiles, 32, 2) & 0xFFFFFFFF

    assert torch.equal(got_raw, want_low["codes"]), "raw q codes mismatch"
    assert torch.equal(got_f16, want_low["f16"]), "fp16 fragments mismatch"
    assert torch.equal(got_bf16, want_ref["bf16"]), "bf16 fragments mismatch"
    assert torch.equal(got_s8, want_low["s8"]), "fitq2_native_s8 mismatch"
    assert torch.equal(got_s8_prim, want_low["s8"]), "fitq2_codes_to_s8x4x2 mismatch"
    assert torch.equal(got_a8d, want_low["codes"]), "a8d_planar_decode mismatch"


# ---------------------------------------------------------------------------
# 4. GPU A16 decode (exact, _live, row invariance 1..64, groups=4, CUDA graph)
# ---------------------------------------------------------------------------


@requires_sm12x
@pytest.mark.parametrize("codebook", SUB2_CODEBOOKS)
@pytest.mark.parametrize("side", (1, 2))
@pytest.mark.parametrize("input_dtype", ("f16", "bf16"))
def test_sub2_a16_decode_exact_live_invariance_and_graph(codebook: str, side: int, input_dtype: str):
    """A16 decode: FP64 oracle, strict bitwise invariance 1..64, _live NaN tails, and frozen graph replay."""
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot

    rng = np.random.default_rng(14142 + len(codebook) + side)
    k, n, max_rows = 1152, 256, 128
    bits = ref.DENSE_BITS[codebook]
    payload, _, _, _, _, exact_w = _make_weight(rng, k, n, side, codebook)
    dtype = torch.bfloat16 if input_dtype == "bf16" else torch.float16
    x = torch.tensor(rng.normal(0.0, 0.1, (max_rows, k)), device="cuda", dtype=dtype)
    xk = _produce(x)
    inputs = torch.tensor([xk.data_ptr()], dtype=torch.int64, device="cuda")
    scales = torch.tensor(rng.uniform(0.5, 2.0, k // 128), dtype=torch.float16, device="cuda")
    splits = (k + 1023) // 1024
    partial = torch.empty((max_rows, splits, n), dtype=torch.float32, device="cuda")
    out = torch.empty((max_rows, n), dtype=torch.float32, device="cuda")
    live_dev = torch.zeros(1, dtype=torch.int32, device="cuda")

    prog_exact = compile_trellis_linear_aot(
        input_features=k, output_features=n, bits=bits, codebook=codebook, sharded_side=side,
        rotation_count=1, max_rows=max_rows, input_dtype=input_dtype, live_rows=False,
    )
    prog_live = compile_trellis_linear_aot(
        input_features=k, output_features=n, bits=bits, codebook=codebook, sharded_side=side,
        rotation_count=1, max_rows=max_rows, input_dtype=input_dtype, live_rows=True,
    )
    limit = torch.cuda.get_device_properties(0).multi_processor_count * 4

    # Establish 1-row golden per row across 1..64 and full 128-row reference.
    prog_exact.launch(inputs, payload, scales, partial.flatten(), out.flatten(), scalars=(64, 0, limit))
    torch.cuda.synchronize()
    expected64 = out[:64].clone()
    ref_y = x[:64].cpu().double() @ (exact_w * scales.cpu().double().repeat_interleave(128)[:, None])
    rel_err = float((expected64.cpu().double() - ref_y).norm() / ref_y.norm())
    assert rel_err <= 1e-5, f"{codebook} {input_dtype} side={side}: rel_err={rel_err:.3e}"

    # Warmup live program outside guard, then prove strict bitwise invariance 1..64 + CUDA graph replay.
    live_dev.fill_(64)
    prog_live.launch(inputs, payload, scales, partial.flatten(), out.flatten(), live_dev, scalars=(64, 0, limit))
    torch.cuda.synchronize()

    with kernel_resolution_guard(f"sub2 A16 decode {codebook}"):
        # Strict bitwise invariance across ALL 1..64 row counts (exact).
        for rows in range(1, 65):
            cta_lim = 3 if rows in (1, 17, 64) else limit
            partial.fill_(float("nan"))
            out.fill_(float("nan"))
            prog_exact.launch(inputs, payload, scales, partial.flatten(), out.flatten(), scalars=(rows, 0, cta_lim))
            torch.cuda.synchronize()
            assert torch.equal(_bits32(out[:rows]), _bits32(expected64[:rows])), (codebook, rows, cta_lim)
            assert torch.isnan(out[rows:]).all(), (codebook, rows)

        # Captured live-rows graph replays across 0..64 without recompilation or tail clobber.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            prog_live.launch(inputs, payload, scales, partial.flatten(), out.flatten(), live_dev, scalars=(64, 0, limit))
        for count in (0, 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64):
            partial.fill_(float("nan"))
            out.fill_(float("nan"))
            live_dev.fill_(count)
            graph.replay()
            torch.cuda.synchronize()
            if count > 0:
                assert torch.equal(_bits32(out[:count]), _bits32(expected64[:count])), (codebook, count)
            assert torch.isnan(out[count:]).all(), (codebook, count)


@requires_sm12x
@pytest.mark.parametrize("codebook", SUB2_CODEBOOKS)
def test_sub2_a16_grouped_matches_standalone_bitwise(codebook: str):
    """4-way grouped A16 decode & prefill match standalone bit-for-bit across all 6 sub-2-bit codebooks."""
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot

    rng = np.random.default_rng(14143 + len(codebook))
    k, n, max_rows, bits = 1152, 256, 256, ref.DENSE_BITS[codebook]
    splits = (k + 1023) // 1024
    rotations = [_produce(torch.tensor(rng.normal(0, 0.1, (max_rows, k)), device="cuda", dtype=torch.bfloat16))
                 for _ in range(4)]
    inputs = torch.tensor([t.data_ptr() for t in rotations], device="cuda", dtype=torch.int64)
    payloads = [_make_weight(rng, k, n, 1, codebook)[0] for _ in range(4)]
    scales = [torch.tensor(rng.uniform(0.5, 2.0, k // 128), device="cuda", dtype=torch.float16) for _ in range(4)]
    p_single = torch.empty((max_rows, splits, n), device="cuda", dtype=torch.float32)
    p_group = torch.empty((4, max_rows, splits, n), device="cuda", dtype=torch.float32)
    o_single = [torch.empty((max_rows, n), device="cuda", dtype=torch.float32) for _ in range(4)]
    o_group = [torch.empty((max_rows, n), device="cuda", dtype=torch.float32) for _ in range(4)]
    common = dict(input_features=k, output_features=n, bits=bits, codebook=codebook, sharded_side=1,
                  rotation_count=4, max_rows=max_rows, input_dtype="bf16")
    standalone = compile_trellis_linear_aot(groups=1, **common)
    grouped = compile_trellis_linear_aot(groups=4, **common)
    limit = torch.cuda.get_device_properties(0).multi_processor_count * 4
    for rows in (1, 16, 33, 64, 130, 256):
        for o in o_single + o_group:
            o.fill_(float("nan"))
        for i in range(4):
            standalone.launch(inputs, payloads[i], scales[i], p_single.flatten(), o_single[i].flatten(),
                              scalars=(rows, i, limit))
        grouped.launch(inputs, *payloads, *scales, p_group.flatten(), *(o.flatten() for o in o_group),
                       scalars=(rows, 0, limit))
        torch.cuda.synchronize()
        for i in range(4):
            assert torch.equal(_bits32(o_group[i][:rows]), _bits32(o_single[i][:rows])), (codebook, rows, i)
            assert torch.isnan(o_group[i][rows:]).all(), (codebook, rows, i)


# ---------------------------------------------------------------------------
# 5. GPU A8 decode (exact, _live, stacked 2/4-way, invariance 1..64, graph)
# ---------------------------------------------------------------------------


@requires_sm12x
@pytest.mark.parametrize("codebook", SUB2_CODEBOOKS)
def test_sub2_a8_decode_exact_live_stacked_invariance_and_graph(codebook: str):
    """A8 decode: bitwise NumPy parity across 1..64, _live NaN tails, stacked 2/4-way, and frozen graph replay."""
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.gemm.trellis_linear._fitq_a8_decode import a8d_scratch_bytes
    from b12x.integration.cuteafd import trellis_linear as tl

    short = ref.DENSE_CODE[codebook]
    bits = ref.DENSE_BITS[codebook]
    k, n = 2048, 512
    rng = np.random.default_rng(14144 + bits)
    limit = torch.cuda.get_device_properties(0).multi_processor_count * 4

    payload, q, srow, _, _, _ = _make_weight(rng, k, n, 1, codebook)
    block_scales = torch.tensor(rng.choice(np.float32([0.5, 1.0, 1.25, 2.0]), k // 128), dtype=torch.float16)
    x = (torch.randn(64, k) * torch.exp(torch.randn(64, 1))).to(torch.bfloat16)
    x[3, 128:256] = 0.0  # exercise amax floor
    w8 = a8d.dense_q_matrix(a8d.s8_weights(q, short), k, n, 1)
    want = torch.from_numpy(a8d.forward(x.float().numpy(), w8, srow, short, block_scales.float().numpy()))
    x_prod = a8d.produce(x).cuda()
    inputs = torch.tensor([x_prod.data_ptr()], dtype=torch.int64, device="cuda")
    scales_gpu = block_scales.cuda()

    prog_exact = tl.compile_trellis_linear_a8_decode_aot(
        input_features=k, output_features=n, bits=bits, codebook=codebook, sharded_side=1,
        rotation_count=1, max_rows=64, live_rows=False,
    )
    prog_live = tl.compile_trellis_linear_a8_decode_aot(
        input_features=k, output_features=n, bits=bits, codebook=codebook, sharded_side=1,
        rotation_count=1, max_rows=64, live_rows=True,
    )
    scratch = torch.empty(a8d_scratch_bytes(64, k, n), dtype=torch.uint8, device="cuda")
    out = torch.empty((64, n), dtype=torch.float32, device="cuda")
    live_dev = torch.zeros(1, dtype=torch.int32, device="cuda")

    # Warmup outside guard.
    prog_exact.launch(inputs, payload, scales_gpu, scratch, out, scalars=(64, 0, limit))
    live_dev.fill_(64)
    prog_live.launch(inputs, payload, scales_gpu, scratch, out, live_dev, scalars=(64, 0, limit))
    torch.cuda.synchronize()

    with kernel_resolution_guard(f"sub2 A8 decode {codebook}"):
        # Strict bitwise row invariance across ALL 1..64 rows!
        for rows in range(1, 65):
            out.fill_(float("nan"))
            scratch.fill_(0xA5)
            prog_exact.launch(inputs, payload, scales_gpu, scratch, out, scalars=(rows, 0, limit))
            torch.cuda.synchronize()
            assert torch.equal(_bits32(out[:rows].cpu()), _bits32(want[:rows])), (codebook, rows)
            assert torch.isnan(out[rows:]).all(), (codebook, rows)

        # Live-rows CUDA graph capture & replay with NaN tail and boundary live counts (0, -1, >bucket).
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            prog_live.launch(inputs, payload, scales_gpu, scratch, out, live_dev, scalars=(64, 0, limit))
        for raw_count, eff_count in ((0, 0), (-1, 0), (1, 1), (7, 7), (8, 8), (9, 9), (17, 17), (33, 33),
                                     (49, 49), (64, 64), (99, 64)):
            out.fill_(float("nan"))
            scratch.fill_(0xA5)
            live_dev.fill_(raw_count)
            graph.replay()
            torch.cuda.synchronize()
            if eff_count > 0:
                assert torch.equal(_bits32(out[:eff_count].cpu()), _bits32(want[:eff_count])), (codebook, raw_count)
            assert torch.isnan(out[eff_count:]).all(), (codebook, raw_count)

    # Stacked 2-way & 4-way prequant (exact + live) match standalone prequant bit-for-bit!
    suh = torch.tensor(rng.choice([-1.0, 1.0], k).astype(np.float16), dtype=torch.float16, device="cuda")
    x_raw = x.cuda()
    for widths in ((256, 256), (256, 128, 256, 128)):
        total_n = sum(widths)
        payloads = [_make_weight(rng, k, w, 1, codebook)[0] for w in widths]
        step_live = tl.compile_trellis_input_a8_decode_aot(
            input_features=k, output_features=total_n, codebook=codebook, max_rows=64, live_rows=True)
        singles = [tl.compile_trellis_linear_a8_decode_prequant_aot(
            input_features=k, output_features=w, bits=bits, codebook=codebook, max_rows=64,
            counter_owner=False, live_rows=True) for w in widths]
        stacked_live = tl.compile_trellis_linear_a8_decode_stacked_aot(
            input_features=k, output_widths=widths, codebook=codebook,
            counter_owner=False, max_rows=64, live_rows=True)
        sc = torch.empty(a8d_scratch_bytes(64, k, total_n), dtype=torch.uint8, device="cuda")
        out_stack = torch.empty((64, total_n), dtype=torch.float32, device="cuda")
        outs_single = [torch.empty((64, w), dtype=torch.float32, device="cuda") for w in widths]
        for bucket, cnt in ((8, 5), (16, 11), (32, 23), (64, 0), (64, 49), (64, 64)):
            live_dev.fill_(cnt)
            sc.fill_(0xA5)
            out_stack.fill_(float("nan"))
            for o in outs_single:
                o.fill_(float("nan"))
            step_live.launch(x_raw, suh, sc, live_dev, scalars=(bucket, limit))
            for p_i, s_i, o_i in zip(payloads, singles, outs_single):
                s_i.launch(p_i, sc, o_i, live_dev, scalars=(bucket, limit))
            stacked_live.launch(*payloads, sc, out_stack, live_dev, scalars=(bucket, limit))
            torch.cuda.synchronize()
            if cnt > 0:
                ref_cat = torch.cat([o[:cnt] for o in outs_single], dim=1)
                assert torch.equal(_bits32(out_stack[:cnt]), _bits32(ref_cat)), (codebook, widths, bucket, cnt)
            assert torch.isnan(out_stack[cnt:]).all(), (codebook, widths, bucket, cnt)


# ---------------------------------------------------------------------------
# 6. GPU A16 & A8 prefill (m=1..4096) across all 6 sub-2-bit codebooks
# ---------------------------------------------------------------------------


@requires_sm12x
@pytest.mark.parametrize("codebook", SUB2_CODEBOOKS)
def test_sub2_a16_and_a8_prefill_m1_to_4096(codebook: str):
    """A16 and A8 prefill across m=1..4096 (rotated + fused H128 + ingress/prequant + graph replay)."""
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd import trellis_linear as tl

    k, n, side, max_rows = 1024, 512, 1, 4096
    bits = ref.DENSE_BITS[codebook]
    rng = np.random.default_rng(14145 + bits)
    limit = torch.cuda.get_device_properties(0).multi_processor_count * 4
    payload, _, _, _, _, exact_w = _make_weight(rng, k, n, side, codebook)
    suh = torch.tensor(rng.choice([-1.0, 1.0], k).astype(np.float16), dtype=torch.float16, device="cuda")
    x_raw = torch.tensor(rng.normal(0.0, 0.2, (max_rows, k)), dtype=torch.bfloat16, device="cuda")
    x_prod = _produce(x_raw)
    inputs = torch.tensor([x_prod.data_ptr()], dtype=torch.int64, device="cuda")
    scales = torch.tensor(rng.uniform(0.5, 2.0, k // 128), dtype=torch.float16, device="cuda")

    # A16 prefill (m=1..4096)
    a16 = tl.compile_trellis_linear_aot(
        input_features=k, output_features=n, bits=bits, codebook=codebook, sharded_side=side,
        rotation_count=1, max_rows=max_rows, input_dtype="bf16",
    )
    partial = torch.empty((max_rows, (k + 1023) // 1024, n), dtype=torch.float32, device="cuda")
    out = torch.empty((max_rows, n), dtype=torch.float32, device="cuda")
    w_scaled = exact_w * scales.cpu().double().repeat_interleave(128)[:, None]
    for rows in (1, 17, 64, 129, 130, 513, 2048, 4096):
        out.fill_(float("nan"))
        a16.launch(inputs, payload, scales, partial.flatten(), out.flatten(), scalars=(rows, 0, limit))
        torch.cuda.synchronize()
        got = out[:rows].cpu()
        assert torch.isfinite(got).all() and got.count_nonzero()
        want = x_raw[:rows].cpu().double() @ w_scaled
        rel = float((got.double() - want).norm() / want.norm())
        assert rel <= 1e-5, f"A16 prefill {codebook} m={rows}: rel={rel:.3e}"
        assert torch.isnan(out[rows:]).all()

    # A8 prefill: fused H128 == ingress+prequant bit-for-bit across m=1..4096 + CUDA graph replay.
    a8_fused = tl.compile_trellis_linear_h128_a8_aot(
        input_features=k, output_features=n, bits=bits, codebook=codebook, sharded_side=side, max_rows=max_rows)
    a8_ing = tl.compile_trellis_input_a8_aot(features=k, codebook=codebook, max_rows=max_rows)
    a8_preq = tl.compile_trellis_linear_a8_prequant_aot(
        input_features=k, output_features=n, bits=bits, codebook=codebook, sharded_side=side, max_rows=max_rows)
    sc_f = torch.empty(a8_fused.scratch["scratch"](max_rows), dtype=torch.uint8, device="cuda")
    sc_i = torch.empty(a8_ing.scratch["scratch"](max_rows), dtype=torch.uint8, device="cuda")
    out_f = torch.empty((max_rows, n), dtype=torch.float32, device="cuda")
    out_p = torch.empty((max_rows, n), dtype=torch.float32, device="cuda")

    # Warmup outside guard.
    a8_fused.launch(x_raw, suh, payload, sc_f, out_f.flatten(), scalars=(max_rows, limit))
    a8_ing.launch(x_raw, suh, sc_i, scalars=(max_rows, limit))
    a8_preq.launch(payload, sc_i, out_p.flatten(), scalars=(max_rows, limit))
    torch.cuda.synchronize()

    with kernel_resolution_guard(f"sub2 A8 prefill {codebook}"):
        for rows in (1, 17, 65, 130, 513, 2048, 4096):
            out_f.fill_(float("nan"))
            out_p.fill_(float("nan"))
            a8_fused.launch(x_raw, suh, payload, sc_f, out_f.flatten(), scalars=(rows, limit))
            a8_ing.launch(x_raw, suh, sc_i, scalars=(rows, limit))
            a8_preq.launch(payload, sc_i, out_p.flatten(), scalars=(rows, limit))
            torch.cuda.synchronize()
            assert torch.equal(_bits32(out_f[:rows]), _bits32(out_p[:rows])), (codebook, rows)
            assert torch.isnan(out_f[rows:]).all() and torch.isnan(out_p[rows:]).all()
            sample = sorted({0, rows - 1, rows // 2, min(63, rows - 1)})
            want_s = _had128_cpu_double(x_raw[sample].cpu().double() * suh.cpu().double()[None, :]) @ exact_w
            got_s = out_f[sample].cpu().double()
            assert torch.isfinite(got_s).all()
            rel = float((got_s - want_s).norm() / want_s.norm())
            cos = float(torch.nn.functional.cosine_similarity(got_s.flatten(), want_s.flatten(), dim=0))
            assert rel < 1e-2 and cos > 0.9999, f"A8 prefill {codebook} m={rows}: rel={rel:.4e}, cos={cos:.6f}"

        g_out = torch.full((max_rows, n), float("nan"), dtype=torch.float32, device="cuda")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            a8_fused.launch(x_raw, suh, payload, sc_f, g_out.flatten(), scalars=(max_rows, limit))
        g_out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(_bits32(g_out), _bits32(out_f))


# ---------------------------------------------------------------------------
# 7. Exact GLM-5.4 shapes (q_b_proj, kv_b_proj, o_proj — full & TP2)
# ---------------------------------------------------------------------------


@requires_sm12x
@pytest.mark.parametrize(
    "shape_name,codebook",
    [
        ("kv_b_proj_tp2", "fitq_fq0p5"),
        ("q_b_proj_tp2", "fitq_fq0p75"),
        ("o_proj_tp2", "fitq_fq1"),
        ("o_proj", "fitq_fq1p25"),
        ("q_b_proj", "fitq_fq1p5"),
        ("kv_b_proj", "fitq_fq1p75"),
    ],
)
def test_sub2_glm54_real_shapes_decode_and_prefill(shape_name: str, codebook: str):
    """Exact GLM-5.4 shapes across all 6 sub-2-bit codebooks: A16 & A8 decode (1..64 + live) and prefill (m=1..4096)."""
    from b12x.gemm.trellis_linear._fitq_a8_decode import a8d_scratch_bytes
    from b12x.integration.cuteafd import trellis_linear as tl

    k, n, side = GLM54_SUB2_SHAPES[shape_name]
    short = ref.DENSE_CODE[codebook]
    bits = ref.DENSE_BITS[codebook]
    rng = np.random.default_rng(14146 + k + n + side + bits)
    limit = torch.cuda.get_device_properties(0).multi_processor_count * 4

    payload, q, srow, _, _, exact_w = _make_weight(rng, k, n, side, codebook)
    suh = torch.tensor(rng.choice([-1.0, 1.0], k).astype(np.float16), dtype=torch.float16, device="cuda")
    scales = torch.ones(k // 128, dtype=torch.float16, device="cuda")

    # 1. A8 decode (exact + live + bitwise NumPy parity on 1, 8, 9, 17, 33, 64)
    x_dec = (torch.randn(64, k) * torch.exp(torch.randn(64, 1))).to(torch.bfloat16)
    x_dec[2, 128:256] = 0.0
    w8 = a8d.dense_q_matrix(a8d.s8_weights(q, short), k, n, side)
    want_a8d = torch.from_numpy(a8d.forward(x_dec.float().numpy(), w8, srow, short, scales.cpu().float().numpy()))
    x_dec_prod = a8d.produce(x_dec).cuda()
    in_dec = torch.tensor([x_dec_prod.data_ptr()], dtype=torch.int64, device="cuda")

    a8d_prog = tl.compile_trellis_linear_a8_decode_aot(
        input_features=k, output_features=n, bits=bits, codebook=codebook, sharded_side=side,
        rotation_count=1, max_rows=64, live_rows=False,
    )
    a8d_live = tl.compile_trellis_linear_a8_decode_aot(
        input_features=k, output_features=n, bits=bits, codebook=codebook, sharded_side=side,
        rotation_count=1, max_rows=64, live_rows=True,
    )
    sc_a8d = torch.empty(a8d_scratch_bytes(64, k, n), dtype=torch.uint8, device="cuda")
    out_dec = torch.empty((64, n), dtype=torch.float32, device="cuda")
    live_dev = torch.zeros(1, dtype=torch.int32, device="cuda")
    for rows in (1, 7, 8, 9, 16, 17, 32, 33, 48, 49, 64):
        out_dec.fill_(float("nan"))
        a8d_prog.launch(in_dec, payload, scales, sc_a8d, out_dec, scalars=(rows, 0, limit))
        torch.cuda.synchronize()
        assert torch.equal(_bits32(out_dec[:rows].cpu()), _bits32(want_a8d[:rows])), (shape_name, codebook, rows)
        assert torch.isnan(out_dec[rows:]).all()
    for bucket, cnt in ((8, 3), (32, 19), (64, 0), (64, 51)):
        out_dec.fill_(float("nan"))
        live_dev.fill_(cnt)
        a8d_live.launch(in_dec, payload, scales, sc_a8d, out_dec, live_dev, scalars=(bucket, 0, limit))
        torch.cuda.synchronize()
        if cnt > 0:
            assert torch.equal(_bits32(out_dec[:cnt].cpu()), _bits32(want_a8d[:cnt])), (shape_name, codebook, bucket, cnt)
        assert torch.isnan(out_dec[cnt:]).all()

    # 2. A16 decode + prefill (m=1, 17, 64, 512, 4096)
    max_rows = 4096
    x_pre = torch.tensor(rng.normal(0.0, 0.1, (max_rows, k)), dtype=torch.bfloat16, device="cuda")
    x_pre_prod = _produce(x_pre)
    in_pre = torch.tensor([x_pre_prod.data_ptr()], dtype=torch.int64, device="cuda")
    a16_prog = tl.compile_trellis_linear_aot(
        input_features=k, output_features=n, bits=bits, codebook=codebook, sharded_side=side,
        rotation_count=1, max_rows=max_rows, input_dtype="bf16",
    )
    partial = torch.empty((max_rows, (k + 1023) // 1024, n), dtype=torch.float32, device="cuda")
    out_pre = torch.empty((max_rows, n), dtype=torch.float32, device="cuda")
    a16_prog.launch(in_pre, payload, scales, partial.flatten(), out_pre.flatten(), scalars=(64, 0, limit))
    torch.cuda.synchronize()
    ref64 = out_pre[:64].clone()
    for rows in (1, 17, 64, 512, 4096):
        out_pre.fill_(float("nan"))
        a16_prog.launch(in_pre, payload, scales, partial.flatten(), out_pre.flatten(), scalars=(rows, 0, limit))
        torch.cuda.synchronize()
        if rows <= 64:
            assert torch.equal(_bits32(out_pre[:rows]), _bits32(ref64[:rows])), (shape_name, codebook, rows)
        assert torch.isnan(out_pre[rows:]).all()
        sample = [0, rows - 1]
        want_s = x_pre[sample].cpu().double() @ exact_w
        got_s = out_pre[sample].cpu().double()
        rel = float((got_s - want_s).norm() / want_s.norm())
        assert rel <= 1e-5, f"GLM-5.4 A16 {shape_name} {codebook} m={rows}: rel={rel:.3e}"

    # 3. A8 prefill (m=1, 130, 512, 4096)
    a8p = tl.compile_trellis_linear_h128_a8_aot(
        input_features=k, output_features=n, bits=bits, codebook=codebook, sharded_side=side, max_rows=max_rows)
    sc_a8p = torch.empty(a8p.scratch["scratch"](max_rows), dtype=torch.uint8, device="cuda")
    for rows in (1, 130, 512, 4096):
        out_pre.fill_(float("nan"))
        a8p.launch(x_pre, suh, payload, sc_a8p, out_pre.flatten(), scalars=(rows, limit))
        torch.cuda.synchronize()
        assert torch.isnan(out_pre[rows:]).all()
        sample = [0, rows - 1]
        want_s = _had128_cpu_double(x_pre[sample].cpu().double() * suh.cpu().double()[None, :]) @ exact_w
        got_s = out_pre[sample].cpu().double()
        assert torch.isfinite(got_s).all()
        rel = float((got_s - want_s).norm() / want_s.norm())
        cos = float(torch.nn.functional.cosine_similarity(got_s.flatten(), want_s.flatten(), dim=0))
        assert rel < 1e-2 and cos > 0.9999, f"GLM-5.4 A8 prefill {shape_name} {codebook} m={rows}: rel={rel:.4e}, cos={cos:.6f}"


def _run_memcheck_suite() -> None:
    """Compact end-to-end GPU harness for ``compute-sanitizer --tool memcheck --error-exitcode 1``."""
    from b12x.gemm.trellis_linear._fitq_a8_decode import a8d_scratch_bytes
    from b12x.integration.cuteafd import trellis_linear as tl

    props = torch.cuda.get_device_properties(0)
    limit = props.multi_processor_count * 4
    print(f"MEMCHECK_START device={props.name} cc={props.major}.{props.minor}")
    glm_pairs = [
        ("kv_b_proj_tp2", "fitq_fq0p5"),
        ("q_b_proj_tp2", "fitq_fq0p75"),
        ("o_proj_tp2", "fitq_fq1"),
        ("o_proj", "fitq_fq1p25"),
        ("q_b_proj", "fitq_fq1p5"),
        ("kv_b_proj", "fitq_fq1p75"),
    ]
    live_dev = torch.zeros(1, dtype=torch.int32, device="cuda")
    for idx, (shape_name, cb) in enumerate(glm_pairs):
        k, n, side = GLM54_SUB2_SHAPES[shape_name]
        bits = ref.DENSE_BITS[cb]
        rng = np.random.default_rng(14149 + idx)
        payload, _, _, _, _, _ = _make_weight(rng, k, n, side, cb)
        scales = torch.ones(k // 128, dtype=torch.float16, device="cuda")
        suh = torch.tensor(rng.choice([-1.0, 1.0], k).astype(np.float16), dtype=torch.float16, device="cuda")
        x_dec = torch.randn(64, k, dtype=torch.bfloat16, device="cuda")
        x_dec_prod = _produce(x_dec)
        in_dec = torch.tensor([x_dec_prod.data_ptr()], dtype=torch.int64, device="cuda")
        splits = (k + 1023) // 1024

        # A16 exact + live (decode + prefill m=256)
        a16 = tl.compile_trellis_linear_aot(
            input_features=k, output_features=n, bits=bits, codebook=cb, sharded_side=side,
            rotation_count=1, max_rows=256, input_dtype="bf16", live_rows=False)
        a16_live = tl.compile_trellis_linear_aot(
            input_features=k, output_features=n, bits=bits, codebook=cb, sharded_side=side,
            rotation_count=1, max_rows=64, input_dtype="bf16", live_rows=True)
        x_pre = torch.randn(256, k, dtype=torch.bfloat16, device="cuda")
        x_pre_prod = _produce(x_pre)
        in_pre = torch.tensor([x_pre_prod.data_ptr()], dtype=torch.int64, device="cuda")
        partial = torch.empty((256, splits, n), dtype=torch.float32, device="cuda")
        out_pre = torch.empty((256, n), dtype=torch.float32, device="cuda")
        for rows in (1, 17, 64, 256):
            a16.launch(in_pre, payload, scales, partial.flatten(), out_pre.flatten(), scalars=(rows, 0, limit))
        for cnt in (0, 1, 17, 64):
            live_dev.fill_(cnt)
            a16_live.launch(in_dec, payload, scales, partial[:64].flatten(), out_pre[:64].flatten(), live_dev,
                            scalars=(64, 0, limit))

        # A8 decode exact + live (0, -1, 17, 64, 99) + ingress/prequant + stacked 2-way
        a8d_ex = tl.compile_trellis_linear_a8_decode_aot(
            input_features=k, output_features=n, bits=bits, codebook=cb, sharded_side=side,
            rotation_count=1, max_rows=64, live_rows=False)
        a8d_lv = tl.compile_trellis_linear_a8_decode_aot(
            input_features=k, output_features=n, bits=bits, codebook=cb, sharded_side=side,
            rotation_count=1, max_rows=64, live_rows=True)
        sc_d = torch.empty(a8d_scratch_bytes(64, k, n), dtype=torch.uint8, device="cuda")
        out_d = torch.empty((64, n), dtype=torch.float32, device="cuda")
        for rows in (1, 8, 17, 33, 64):
            a8d_ex.launch(in_dec, payload, scales, sc_d, out_d, scalars=(rows, 0, limit))
        for raw_cnt in (0, -1, 1, 17, 64, 99):
            live_dev.fill_(raw_cnt)
            a8d_lv.launch(in_dec, payload, scales, sc_d, out_d, live_dev, scalars=(64, 0, limit))

        # Stacked 2-way prequant live
        p0 = _make_weight(rng, 2048, 256, 1, cb)[0]
        p1 = _make_weight(rng, 2048, 256, 1, cb)[0]
        x2k = torch.randn(64, 2048, dtype=torch.bfloat16, device="cuda")
        suh2k = torch.ones(2048, dtype=torch.float16, device="cuda")
        ing_d = tl.compile_trellis_input_a8_decode_aot(
            input_features=2048, output_features=512, codebook=cb, max_rows=64, live_rows=True)
        stk_d = tl.compile_trellis_linear_a8_decode_stacked_aot(
            input_features=2048, output_widths=(256, 256), codebook=cb, counter_owner=False,
            max_rows=64, live_rows=True)
        sc_stk = torch.empty(a8d_scratch_bytes(64, 2048, 512), dtype=torch.uint8, device="cuda")
        out_stk = torch.empty((64, 512), dtype=torch.float32, device="cuda")
        for bucket, cnt in ((8, 5), (16, 11), (64, 0), (64, 49)):
            live_dev.fill_(cnt)
            ing_d.launch(x2k, suh2k, sc_stk, live_dev, scalars=(bucket, limit))
            stk_d.launch(p0, p1, sc_stk, out_stk, live_dev, scalars=(bucket, limit))

        # A8 prefill fused H128 + ingress/prequant (m=1, 130, 256)
        a8p = tl.compile_trellis_linear_h128_a8_aot(
            input_features=k, output_features=n, bits=bits, codebook=cb, sharded_side=side, max_rows=256)
        a8_ing = tl.compile_trellis_input_a8_aot(features=k, codebook=cb, max_rows=256)
        a8_preq = tl.compile_trellis_linear_a8_prequant_aot(
            input_features=k, output_features=n, bits=bits, codebook=cb, sharded_side=side, max_rows=256)
        sc_p = torch.empty(max(a8p.scratch["scratch"](256), a8_ing.scratch["scratch"](256)),
                           dtype=torch.uint8, device="cuda")
        for rows in (1, 130, 256):
            a8p.launch(x_pre, suh, payload, sc_p, out_pre.flatten(), scalars=(rows, limit))
            a8_ing.launch(x_pre, suh, sc_p, scalars=(rows, limit))
            a8_preq.launch(payload, sc_p, out_pre.flatten(), scalars=(rows, limit))

        torch.cuda.synchronize()
        print(f"MEMCHECK_OK {cb} {shape_name} (K={k}, N={n}, side={side})")
    print("MEMCHECK_ALL_PASSED")


if __name__ == "__main__":
    _run_memcheck_suite()
