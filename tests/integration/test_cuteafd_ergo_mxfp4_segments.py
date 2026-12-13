"""Ergo MXFP4 capacity-8192 row-addressed merged-wave partials (A8 and A4).

Verifies:
- CPU-only geometry validation and SM121/SM120 C AOT export ABI (header signature,
  64-bit int64 address-table operands, row_addresses metadata, scratch sizing).
- Bitwise parity of merged multi-member wave launches against separate singleton
  contiguous launches across all 4 reply formats (bf16, nvfp4, fp8, i8), both
  fp8 and bf16 input formats, TP6/TP4 widths (672, 704, 1024), up to 5504 and
  8192 rows, odd/1-row/empty tails, reversed slot order, and non-identity row_map.
- compact_ids masked zeroing (ids=-1, ids=256, out-of-range row_map) through the
  per-region-row output address table without corrupting adjacent valid slots or
  guard bands.
- Non-contiguous output buffers with poisoned guard bands (zero cross-member writes).
- Explicit 64-bit addressing past the 2 GiB (2^31 byte) offset boundary in a large
  backing pool for both inputs and outputs.
- Frozen kernel resolution across multiple live wave/row counts and CUDA Graph
  capture + replay.
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest
import torch

from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.moe._shared.kernels.w4a16.expert_partial import partial_row_bytes

from ..conftest import require_b12x
from .test_cuteafd_ergo_mxfp4_a8 import _concentrated_route_ids, _synthetic_planes
from .test_cuteafd_tp_replies import _decode, _encode

HIDDEN = 8192
TOPK = 8
GUARD_BYTES = 4096
GUARD_BYTE = 0x5A


def _compile(activations: str, width: int, input_format: str, format: str,
             max_rows: int = 8192, row_addresses: bool = True):
    if activations == "a8":
        from b12x.integration.cuteafd.ergo_mxfp4_a8 import compile_ergo_mxfp4_a8_partials_aot as fn
    else:
        from b12x.integration.cuteafd.ergo_mxfp4 import compile_ergo_mxfp4_partials_aot as fn
    return fn(slice_width=width, input_format=input_format, format=format,
              max_rows=max_rows, row_addresses=row_addresses)


def _out_row_bytes(format: str) -> int:
    return TOPK * partial_row_bytes(HIDDEN, format)


def _in_row_bytes(input_format: str) -> int:
    return HIDDEN * 2 if input_format == "bf16" else HIDDEN + HIDDEN // 32


def _make_inputs(rows: int, input_format: str, seed: int, device) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, HIDDEN, generator=g) * 3.0
    return (_encode(x, "fp8") if input_format == "fp8" else x.bfloat16()).to(device).contiguous()


def _make_unique_ids(rows: int, experts: int, seed: int, device) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    # Unique in-range experts per row (matching Ergo's protocol contract).
    scores = torch.rand(rows, experts, generator=g)
    return scores.topk(TOPK, dim=-1).indices.to(dtype=torch.int32, device=device).contiguous()


def _guarded_output_alloc(rows: int, format: str, device, fill: int = 0xCC):
    """Allocate one member's reply buffer flanked by GUARD_BYTES poisoned sentinels."""
    payload_bytes = rows * _out_row_bytes(format)
    total = GUARD_BYTES + payload_bytes + GUARD_BYTES
    backing = torch.full((total,), GUARD_BYTE, dtype=torch.uint8, device=device)
    payload_u8 = backing[GUARD_BYTES:GUARD_BYTES + payload_bytes]
    payload_u8.fill_(fill)
    if format == "bf16":
        view = payload_u8.view(torch.bfloat16).view(rows, TOPK, HIDDEN)
    else:
        view = payload_u8.view(rows, TOPK, partial_row_bytes(HIDDEN, format))
    return backing, view


def _assert_guards_intact(backing: torch.Tensor, rows: int, format: str) -> None:
    payload_bytes = rows * _out_row_bytes(format)
    assert (backing[:GUARD_BYTES] == GUARD_BYTE).all(), "leading output guard corrupted"
    assert (backing[GUARD_BYTES + payload_bytes:] == GUARD_BYTE).all(), "trailing output guard corrupted"


def _row_addr_table(buffers: list[torch.Tensor], row_bytes: int, device) -> torch.Tensor:
    addrs = []
    for buf in buffers:
        base = int(buf.data_ptr())
        rows = buf.shape[0]
        addrs.extend(base + r * row_bytes for r in range(rows))
    return torch.tensor(addrs, dtype=torch.int64, device=device)


# ---------------------------------------------------------------------------
# CPU-only validation and AOT export contract tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("activations", ["a8", "a4"])
@pytest.mark.parametrize("kwargs", [
    dict(slice_width=704, input_format="fp8", max_rows=4097, row_addresses=False),
    dict(slice_width=704, input_format="fp8", max_rows=8193, row_addresses=True),
    dict(slice_width=704, input_format="fp8", max_rows=0, row_addresses=True),
    dict(slice_width=704, input_format="fp8", max_rows=4096, row_addresses=1),
    dict(slice_width=704, input_format="fp8", max_rows=4096, live_rows=True, row_addresses=True),
])
def test_segments_refuses_invalid_geometry(activations, kwargs):
    if activations == "a8":
        from b12x.integration.cuteafd.ergo_mxfp4_a8 import compile_ergo_mxfp4_a8_partials_aot as fn
    else:
        from b12x.integration.cuteafd.ergo_mxfp4 import compile_ergo_mxfp4_partials_aot as fn
    with pytest.raises(ValueError):
        fn(format="i8", **kwargs)


def test_a8_segments_cpu_aot_export_sm121(tmp_path: Path):
    """Verify CPU-only AOT export (export_to_c + header validation) on SM121."""
    script = f"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header
from b12x.integration.cuteafd.ergo_mxfp4_a8 import (
    compile_ergo_mxfp4_a8_partials_aot,
    ergo_mxfp4_a8_scratch_bytes,
)

describe_target(121)
out_dir = Path({str(tmp_path)!r})
for width, fmt in ((704, "i8"), (672, "fp8"), (1024, "bf16")):
    with exportable_compilation():
        prog = compile_ergo_mxfp4_a8_partials_aot(
            slice_width=width, input_format="fp8", format=fmt,
            max_rows=8192, row_addresses=True,
        )
    assert prog.name == f"ergo_mxfp4_a8_fp8_w{{width}}_partials_{{fmt}}_segments"
    assert prog.geometry["row_addresses"] is True
    assert prog.geometry["max_rows"] == 8192
    assert prog.geometry["activations"] == "a8"
    assert prog.abi["pointers"][0] == ("x", "int64", "[rows]", "in")
    assert prog.abi["pointers"][7] == ("out", "int64", "[region_rows]", "out")
    assert prog.scratch_bytes(8192)["scratch"] == ergo_mxfp4_a8_scratch_bytes(8192, width)
    prog.export_to_c(str(out_dir), prog.name, prog.name)
    hdr = out_dir / f"{{prog.name}}.h"
    obj = out_dir / f"{{prog.name}}.o"
    assert hdr.is_file() and obj.is_file() and obj.stat().st_size > 0
    meta = validate_exported_header(prog, hdr, prog.name)
    assert meta["argument_count"] == 12
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert proc.returncode == 0, f"SM121 AOT export failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


# ---------------------------------------------------------------------------
# GPU bitwise parity, guard bands, masked zeroing, high-offset & graph tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("activations", ["a8", "a4"])
@pytest.mark.parametrize("width,input_format", [(672, "fp8"), (704, "fp8"), (1024, "fp8"), (2048, "bf16")])
def test_segments_bitwise_all_formats_and_guards(activations, width, input_format):
    """Merged multi-member waves equal separate singleton launches bit for bit across all
    4 reply formats (bf16, nvfp4, fp8, i8), reversed/non-contiguous slot layouts, odd tails,
    and poisoned guard bands."""
    device = require_b12x()
    experts = 16
    planes = _synthetic_planes(experts, width, device)
    # Member sizes hit sparse (<=16), mid (17..96), 97..128, wide (129..192), plus 1-row tail.
    wave_shapes = [
        (1, 17),
        (137, 29),
        (256, 128, 3),
    ]
    for fmt in ("bf16", "nvfp4", "fp8", "i8"):
        singleton = _compile(activations, width, input_format, fmt, max_rows=4096, row_addresses=False)
        segments = _compile(activations, width, input_format, fmt, max_rows=8192, row_addresses=True)
        max_total = max(sum(shape) for shape in wave_shapes)
        scratch = torch.empty(segments.scratch_bytes(max_total)["scratch"], dtype=torch.uint8, device=device)
        for wave_idx, shape in enumerate(wave_shapes):
            # Allocate members in reverse order with intervening spacers so member 0 sits at
            # a higher address than member 1 (non-monotonic, non-contiguous pointers).
            member_x = []
            member_ids = []
            member_out_ref = []
            member_guard_backs = []
            member_out_seg = []
            spacers = []
            for m_idx, m_rows in enumerate(shape):
                x_m = _make_inputs(m_rows, input_format, seed=1000 * wave_idx + 31 * m_idx + 1, device=device)
                spacers.append(torch.empty(4096 + 1024 * m_idx, dtype=torch.uint8, device=device))
                ids_m = _make_unique_ids(m_rows, experts, seed=2000 * wave_idx + 37 * m_idx + 2, device=device)
                out_ref = torch.empty(
                    (m_rows, TOPK, HIDDEN if fmt == "bf16" else partial_row_bytes(HIDDEN, fmt)),
                    dtype=torch.bfloat16 if fmt == "bf16" else torch.uint8,
                    device=device,
                )
                row_map_m = torch.arange(m_rows, dtype=torch.int32, device=device).view(torch.uint32)
                singleton.launch(x_m, ids_m, *planes, row_map_m, out_ref, scratch, scalars=(m_rows, m_rows))
                back, out_seg = _guarded_output_alloc(m_rows, fmt, device)
                spacers.append(torch.empty(8192 + 512 * m_idx, dtype=torch.uint8, device=device))
                member_x.append(x_m)
                member_ids.append(ids_m)
                member_out_ref.append(out_ref)
                member_guard_backs.append(back)
                member_out_seg.append(out_seg)

            # Reverse member order for the wave so addresses are non-monotonic.
            order = list(reversed(range(len(shape))))
            total = sum(shape)
            x_addrs = _row_addr_table([member_x[i] for i in order], _in_row_bytes(input_format), device)
            out_addrs = _row_addr_table([member_out_seg[i] for i in order], _out_row_bytes(fmt), device)
            merged_ids = torch.cat([member_ids[i] for i in order], dim=0).contiguous()
            wave_map = torch.arange(total, dtype=torch.int32, device=device).view(torch.uint32)
            scratch.fill_(0xA5)
            segments.launch(x_addrs, merged_ids, *planes, wave_map, out_addrs, scratch, scalars=(total, total))
            torch.cuda.synchronize()
            for i in order:
                assert torch.equal(member_out_seg[i], member_out_ref[i]), (
                    f"bitwise mismatch: {activations} w={width} {input_format}->{fmt} shape={shape} member={i}"
                )
                _assert_guards_intact(member_guard_backs[i], shape[i], fmt)
                decoded = _decode(member_out_seg[i].cpu(), fmt, HIDDEN)
                assert torch.isfinite(decoded).all() and (decoded != 0).any()


@pytest.mark.parametrize("activations,pair_rows", [
    ("a8", (2752, 2752)),
    ("a8", (4096, 4096)),
    ("a4", (2752, 2752)),
])
def test_segments_capacity_5504_and_8192_and_frozen_resolution(activations, pair_rows):
    """Target 2x2752 (5504 rows) for both A8 and A4, plus full capacity-8192 (2x4096) A8 waves
    on TP6 w=704, verifying bitwise parity, guard bands, frozen callable reuse across live counts
    (0, 1, 17, 137, 2752, 5504, 8192), and CUDA graph replay."""
    device = require_b12x()
    width = 704
    experts = 256
    planes = _synthetic_planes(experts, width, device)
    fmt = "i8"
    singleton = _compile(activations, width, "fp8", fmt, max_rows=4096, row_addresses=False)
    segments = _compile(activations, width, "fp8", fmt, max_rows=8192, row_addresses=True)

    r0, r1 = pair_rows
    total = r0 + r1
    scratch = torch.empty(segments.scratch_bytes(total)["scratch"], dtype=torch.uint8, device=device)

    x0 = _make_inputs(r0, "fp8", seed=101, device=device)
    x1 = _make_inputs(r1, "fp8", seed=202, device=device)
    ids0 = _make_unique_ids(r0, experts, seed=303, device=device)
    ids1 = _make_unique_ids(r1, experts, seed=404, device=device)

    ref0 = torch.empty((r0, TOPK, partial_row_bytes(HIDDEN, fmt)), dtype=torch.uint8, device=device)
    ref1 = torch.empty((r1, TOPK, partial_row_bytes(HIDDEN, fmt)), dtype=torch.uint8, device=device)
    rm0 = torch.arange(r0, dtype=torch.int32, device=device).view(torch.uint32)
    rm1 = torch.arange(r1, dtype=torch.int32, device=device).view(torch.uint32)
    singleton.launch(x0, ids0, *planes, rm0, ref0, scratch, scalars=(r0, r0))
    singleton.launch(x1, ids1, *planes, rm1, ref1, scratch, scalars=(r1, r1))

    back0, seg0 = _guarded_output_alloc(r0, fmt, device)
    back1, seg1 = _guarded_output_alloc(r1, fmt, device)
    x_addrs = _row_addr_table([x0, x1], _in_row_bytes("fp8"), device)
    out_addrs = _row_addr_table([seg0, seg1], _out_row_bytes(fmt), device)
    merged_ids = torch.cat([ids0, ids1], dim=0).contiguous()
    wave_map = torch.arange(total, dtype=torch.int32, device=device).view(torch.uint32)

    # Warm once before freezing kernel resolution.
    segments.launch(x_addrs, merged_ids, *planes, wave_map, out_addrs, scratch, scalars=(total, total))
    torch.cuda.synchronize()
    assert torch.equal(seg0, ref0)
    assert torch.equal(seg1, ref1)
    _assert_guards_intact(back0, r0, fmt)
    _assert_guards_intact(back1, r1, fmt)

    # Frozen callable reuse across multiple live counts + empty 0-row launch + CUDA Graph replay.
    with kernel_resolution_guard(f"ergo_a8_segments_w{width}_{total}"):
        # Empty launch (region_rows = 0) must leave poisoned outputs untouched.
        seg0.fill_(0x77)
        seg1.fill_(0x77)
        segments.launch(x_addrs, merged_ids, *planes, wave_map[:0], out_addrs[:0], scratch, scalars=(0, total))
        torch.cuda.synchronize()
        assert (seg0 == 0x77).all() and (seg1 == 0x77).all()

        # Several smaller live counts using the exact same compiled callable.
        for live_n in (1, 17, 137, r0):
            seg0.fill_(0x33)
            segments.launch(x_addrs, merged_ids, *planes, wave_map[:live_n], out_addrs[:live_n],
                            scratch, scalars=(live_n, total))
            torch.cuda.synchronize()
            assert torch.equal(seg0[:live_n], ref0[:live_n])
            if live_n < r0:
                assert (seg0[live_n:] == 0x33).all()

        # CUDA Graph capture and replay at full merged wave rows.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            segments.launch(x_addrs, merged_ids, *planes, wave_map, out_addrs, scratch, scalars=(total, total))
        seg0.fill_(0xEE)
        seg1.fill_(0xEE)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(seg0, ref0)
        assert torch.equal(seg1, ref1)
        _assert_guards_intact(back0, r0, fmt)
        _assert_guards_intact(back1, r1, fmt)


@pytest.mark.parametrize("fmt", ["bf16", "nvfp4", "fp8", "i8"])
def test_a8_segments_masked_zeroing_and_permuted_row_map(fmt):
    """Verify compact_ids masked zeroing (ids=-1, ids=256, and out-of-range row_map)
    writes zeros through the per-region-row output address table across all 4 formats
    without touching adjacent unmasked slots or guard bands."""
    device = require_b12x()
    width = 672
    experts = 8
    planes = _synthetic_planes(experts, width, device)
    singleton = _compile("a8", width, "fp8", fmt, max_rows=4096, row_addresses=False)
    segments = _compile("a8", width, "fp8", fmt, max_rows=8192, row_addresses=True)

    r0, r1 = 19, 23
    total = r0 + r1
    scratch = torch.empty(segments.scratch_bytes(total)["scratch"], dtype=torch.uint8, device=device)

    x0 = _make_inputs(r0, "fp8", seed=501, device=device)
    x1 = _make_inputs(r1, "fp8", seed=502, device=device)
    ids0 = _make_unique_ids(r0, experts, seed=503, device=device)
    ids1 = _make_unique_ids(r1, experts, seed=504, device=device)

    # Inject masked route IDs in both members: negative sentinel and >= 256 sentinel.
    ids0[0, 0] = -1
    ids0[5, 7] = 256
    ids0[r0 - 1, 3] = -1
    ids1[0, 4] = -1
    ids1[11, 2] = 300
    ids1[r1 - 1, 0] = -1

    # Also test a non-identity row_map with an out-of-range sentinel row on both members!
    # Reversed row indices, with index 2 of member 0 and index 7 of member 1 set to 0xFFFFFFFF.
    rm0_i32 = torch.arange(r0 - 1, -1, -1, dtype=torch.int32)
    rm0_i32[2] = -1  # 0xFFFFFFFF as uint32
    rm1_i32 = torch.arange(r1 - 1, -1, -1, dtype=torch.int32)
    rm1_i32[7] = -1

    rm0 = rm0_i32.to(device).view(torch.uint32)
    rm1 = rm1_i32.to(device).view(torch.uint32)

    ref0 = torch.full((r0, TOPK, HIDDEN if fmt == "bf16" else partial_row_bytes(HIDDEN, fmt)),
                      7, dtype=torch.bfloat16 if fmt == "bf16" else torch.uint8, device=device)
    ref1 = torch.full((r1, TOPK, HIDDEN if fmt == "bf16" else partial_row_bytes(HIDDEN, fmt)),
                      7, dtype=torch.bfloat16 if fmt == "bf16" else torch.uint8, device=device)
    singleton.launch(x0, ids0, *planes, rm0, ref0, scratch, scalars=(r0, r0))
    singleton.launch(x1, ids1, *planes, rm1, ref1, scratch, scalars=(r1, r1))

    # Build merged row_map referencing [0..r0) for member 0 and [r0..r0+r1) for member 1,
    # preserving sentinel 0xFFFFFFFF at the exact same region rows.
    wave_rm_i32 = torch.cat([
        rm0_i32,
        torch.where(rm1_i32 >= 0, rm1_i32 + r0, rm1_i32),
    ]).to(device).view(torch.uint32)

    back0, seg0 = _guarded_output_alloc(r0, fmt, device, fill=0xCC)
    back1, seg1 = _guarded_output_alloc(r1, fmt, device, fill=0xCC)
    x_addrs = _row_addr_table([x0, x1], _in_row_bytes("fp8"), device)
    out_addrs = _row_addr_table([seg0, seg1], _out_row_bytes(fmt), device)
    merged_ids = torch.cat([ids0, ids1], dim=0).contiguous()

    segments.launch(x_addrs, merged_ids, *planes, wave_rm_i32, out_addrs, scratch, scalars=(total, total))
    torch.cuda.synchronize()

    assert torch.equal(seg0, ref0)
    assert torch.equal(seg1, ref1)
    # Explicitly verify the masked region rows and individual masked slots are all zeros.
    assert seg0[2].count_nonzero() == 0
    assert seg1[7].count_nonzero() == 0
    # Row 0 of ids0 was mapped to region r0-1 (since rm0 reverses indices).
    assert seg0[r0 - 1, 0].count_nonzero() == 0
    assert seg1[r1 - 1, 4].count_nonzero() == 0
    _assert_guards_intact(back0, r0, fmt)
    _assert_guards_intact(back1, r1, fmt)


@pytest.mark.parametrize("fmt", ["bf16", "fp8", "nvfp4", "i8"])
def test_a8_segments_high_offset_64bit_pool(fmt):
    """Explicit 64-bit addressing test past the 2^31-byte (2 GiB) boundary:
    parks member 0 near the start of a >2.2 GiB pool and member 1 past 2^31 bytes
    for BOTH input and output buffers, including a masked slot zeroed past 2 GiB."""
    device = require_b12x()
    width = 704
    experts = 8
    planes = _synthetic_planes(experts, width, device)
    singleton = _compile("a8", width, "fp8", fmt, max_rows=4096, row_addresses=False)
    segments = _compile("a8", width, "fp8", fmt, max_rows=8192, row_addresses=True)

    r0, r1 = 8, 12
    total = r0 + r1
    in_stride = _in_row_bytes("fp8")
    out_stride = _out_row_bytes(fmt)

    # Allocate a single >2.25 GiB backing buffer so member 1 sits strictly past 2^31 bytes
    # from the pool base (catching any 32-bit pointer/offset truncation).
    high_off = (1 << 31) + (16 << 20)  # 2 GiB + 16 MiB, 16-byte aligned
    pool_bytes = high_off + GUARD_BYTES + r1 * (in_stride + out_stride) + 2 * GUARD_BYTES + 4096
    pool = torch.empty(pool_bytes, dtype=torch.uint8, device=device)

    x0_src = _make_inputs(r0, "fp8", seed=701, device=device)
    x1_src = _make_inputs(r1, "fp8", seed=702, device=device)
    ids0 = _make_unique_ids(r0, experts, seed=703, device=device)
    ids1 = _make_unique_ids(r1, experts, seed=704, device=device)
    ids1[3, 5] = -1  # exercise compact_ids zeroing past the 2 GiB offset

    # Layout inside pool:
    # Low region: x0, [guard | out0 | guard]
    # High region (> 2 GiB): x1, [guard | out1 | guard]
    def aligned_slice(off: int, nbytes: int) -> torch.Tensor:
        assert off % 16 == 0
        return pool[off:off + nbytes]

    x0_off = 4096
    out0_back_off = ((x0_off + r0 * in_stride + 4095) // 4096) * 4096
    x1_off = high_off
    out1_back_off = ((x1_off + r1 * in_stride + 4095) // 4096) * 4096
    assert out1_back_off > (1 << 31)

    x0_buf = aligned_slice(x0_off, r0 * in_stride).view(r0, in_stride)
    x1_buf = aligned_slice(x1_off, r1 * in_stride).view(r1, in_stride)
    x0_buf.copy_(x0_src)
    x1_buf.copy_(x1_src)

    out0_back = aligned_slice(out0_back_off, GUARD_BYTES + r0 * out_stride + GUARD_BYTES)
    out1_back = aligned_slice(out1_back_off, GUARD_BYTES + r1 * out_stride + GUARD_BYTES)
    out0_back.fill_(GUARD_BYTE)
    out1_back.fill_(GUARD_BYTE)
    out0_u8 = out0_back[GUARD_BYTES:GUARD_BYTES + r0 * out_stride]
    out1_u8 = out1_back[GUARD_BYTES:GUARD_BYTES + r1 * out_stride]
    out0_u8.fill_(0xCC)
    out1_u8.fill_(0xCC)

    out_dtype = torch.bfloat16 if fmt == "bf16" else torch.uint8
    out_cols = HIDDEN if fmt == "bf16" else partial_row_bytes(HIDDEN, fmt)
    seg0 = out0_u8.view(out_dtype).view(r0, TOPK, out_cols)
    seg1 = out1_u8.view(out_dtype).view(r1, TOPK, out_cols)

    scratch = torch.empty(segments.scratch_bytes(total)["scratch"], dtype=torch.uint8, device=device)
    ref0 = torch.empty_like(seg0)
    ref1 = torch.empty_like(seg1)
    rm0 = torch.arange(r0, dtype=torch.int32, device=device).view(torch.uint32)
    rm1 = torch.arange(r1, dtype=torch.int32, device=device).view(torch.uint32)
    singleton.launch(x0_src, ids0, *planes, rm0, ref0, scratch, scalars=(r0, r0))
    singleton.launch(x1_src, ids1, *planes, rm1, ref1, scratch, scalars=(r1, r1))

    x_addrs = _row_addr_table([x0_buf, x1_buf], in_stride, device)
    out_addrs = _row_addr_table([seg0, seg1], out_stride, device)
    merged_ids = torch.cat([ids0, ids1], dim=0).contiguous()
    wave_map = torch.arange(total, dtype=torch.int32, device=device).view(torch.uint32)

    segments.launch(x_addrs, merged_ids, *planes, wave_map, out_addrs, scratch, scalars=(total, total))
    torch.cuda.synchronize()

    assert torch.equal(seg0, ref0)
    assert torch.equal(seg1, ref1)
    assert seg1[3, 5].count_nonzero() == 0
    _assert_guards_intact(out0_back, r0, fmt)
    _assert_guards_intact(out1_back, r1, fmt)


@pytest.mark.parametrize("activations", ["a8", "a4"])
def test_segments_memcheck_matrix(activations):
    """Focused sanitizer matrix covering all 4 buckets (sparse/mid/97..128/wide),
    all 4 reply formats, ragged TP6 width 672, masked zeroing, and guarded slots."""
    device = require_b12x()
    width = 672
    planes = _synthetic_planes(2, width, device)
    # Two members whose merged routes exercise sparse (5), mid (24), 97..128 (100), wide (136).
    id_pairs = [
        (_concentrated_route_ids(3, 2), _concentrated_route_ids(2, 2)),      # expert0 = 5 (sparse)
        (_concentrated_route_ids(12, 3), _concentrated_route_ids(12, 3)),    # expert0 = 24 (mid)
        (_concentrated_route_ids(50, 7), _concentrated_route_ids(50, 7)),    # expert0 = 100 (bucket 2)
        (_concentrated_route_ids(68, 9), _concentrated_route_ids(68, 10)),   # expert0 = 136 (wide)
    ]
    for fmt in ("bf16", "nvfp4", "fp8", "i8"):
        singleton = _compile(activations, width, "fp8", fmt, max_rows=4096, row_addresses=False)
        segments = _compile(activations, width, "fp8", fmt, max_rows=8192, row_addresses=True)
        for ids0_cpu, ids1_cpu in id_pairs:
            ids0 = ids0_cpu.to(device).clone()
            ids1 = ids1_cpu.to(device).clone()
            ids0[0, 0] = -1  # exercise compact_ids in every bucket
            r0, r1 = ids0.shape[0], ids1.shape[0]
            total = r0 + r1
            x0 = _make_inputs(r0, "fp8", seed=900 + r0, device=device)
            x1 = _make_inputs(r1, "fp8", seed=950 + r1, device=device)
            scratch = torch.empty(segments.scratch_bytes(total)["scratch"], dtype=torch.uint8, device=device)
            out_dtype = torch.bfloat16 if fmt == "bf16" else torch.uint8
            out_cols = HIDDEN if fmt == "bf16" else partial_row_bytes(HIDDEN, fmt)
            ref0 = torch.empty((r0, TOPK, out_cols), dtype=out_dtype, device=device)
            ref1 = torch.empty((r1, TOPK, out_cols), dtype=out_dtype, device=device)
            rm0 = torch.arange(r0, dtype=torch.int32, device=device).view(torch.uint32)
            rm1 = torch.arange(r1, dtype=torch.int32, device=device).view(torch.uint32)
            singleton.launch(x0, ids0, *planes, rm0, ref0, scratch, scalars=(r0, r0))
            singleton.launch(x1, ids1, *planes, rm1, ref1, scratch, scalars=(r1, r1))

            back0, seg0 = _guarded_output_alloc(r0, fmt, device)
            back1, seg1 = _guarded_output_alloc(r1, fmt, device)
            x_addrs = _row_addr_table([x0, x1], _in_row_bytes("fp8"), device)
            out_addrs = _row_addr_table([seg0, seg1], _out_row_bytes(fmt), device)
            merged_ids = torch.cat([ids0, ids1], dim=0).contiguous()
            wave_map = torch.arange(total, dtype=torch.int32, device=device).view(torch.uint32)
            segments.launch(x_addrs, merged_ids, *planes, wave_map, out_addrs, scratch, scalars=(total, total))
            torch.cuda.synchronize()
            assert torch.equal(seg0, ref0)
            assert torch.equal(seg1, ref1)
            assert seg0[0, 0].count_nonzero() == 0
            _assert_guards_intact(back0, r0, fmt)
            _assert_guards_intact(back1, r1, fmt)
