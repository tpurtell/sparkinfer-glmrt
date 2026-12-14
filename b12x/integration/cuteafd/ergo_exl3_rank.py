"""Two-projection MUL1 W4A16 per-expert rank candidate for Ergo.

Consumes compact H128-unit-major payloads (up N-unit-major, down K-unit-major),
in ascending owned-unit order. Uses the shared native K4 multiply/reduce
route with a fixed M16 tile for every row count, and H128 rotations. No gate
plane, dense weight or padded intermediate exists. The caller groups routed
rows by expert and width class; this is an allocation-free building block,
not a fused all-expert scheduler. The output is an unweighted F32 rank partial
in the restored output basis; use the expert_partial(rotated=False) epilogue
(compile_ergo_exl3_partial_aot) on the final [rows, topk, 8192] buffer. No RMS
or route weights enter the rank computation.
"""
from __future__ import annotations

from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64
from cuda.bindings import driver as cuda
import torch

from ._common import Operand, Scalar, compile_program
from .trellis_linear import geometry
from .trellis_transform import _Transform, _Output
from b12x.gemm.trellis_linear._native import NativeTrellisLinear

HIDDEN = 8192
INTERMEDIATE = 4096
EXPERTS = 256
TOPK = 8
UNIT = 128
BITS = 4
MUL1 = 0x83DCD12D
WIDTHS = (512, 640, 768, 1024, 2048, 4096)


@dataclass(frozen=True)
class RankGeometry:
    width: int
    max_rows: int = 2048

    def __post_init__(self):
        if type(self.width) is not int or self.width not in WIDTHS:
            raise ValueError("Ergo EXL3 width must be an exact H128 rank width")
        if type(self.max_rows) is not int or not 1 <= self.max_rows <= 4096:
            raise ValueError("Ergo EXL3 capacity must be 1--4096 rows")

    @property
    def payload_bytes(self):
        return HIDDEN * self.width * BITS // 8

    @property
    def unit_bytes(self):
        return HIDDEN * UNIT * BITS // 8

    @property
    def units(self):
        return self.width // UNIT


def packed_unit_spans(units):
    """Native checkpoint tile windows in bytes, before unit-major packing.

    One 16x16 tile is 128 bytes. Source layout is K16 outer/N16 inner.
    Return up/down spans in destination order, and compact rotation slices.
    Every listed span is copied verbatim (no decode, widened tile or padding).
    """
    units = tuple(units)
    RankGeometry(len(units) * UNIT)
    if tuple(sorted(set(units))) != units or not all(
            type(u) is int and 0 <= u < INTERMEDIATE // UNIT for u in units):
        raise ValueError("expected sorted distinct owned Ergo H128 unit IDs")
    tile = 32 * BITS
    h16, i16 = HIDDEN // 16, INTERMEDIATE // 16
    u16 = UNIT // 16
    # Up: one output H128, then all input K16 rows.
    up = tuple((k * i16 * tile + u * u16 * tile, u16 * tile)
               for u in units for k in range(h16))
    # Down: one input H128, then each output H128 and its constituent K16 rows.
    down = tuple((((u * u16 + k) * h16 + n * u16) * tile, u16 * tile)
                 for u in units for n in range(HIDDEN // UNIT) for k in range(u16))
    scales = tuple((u * UNIT * 2, UNIT * 2) for u in units)
    return dict(up=up, down=down, up_svh=scales, down_suh=scales)


class _Rank:
    def __init__(self, g):
        self.g = g
        w, cap = g.width, g.max_rows
        self.up_in = _Transform(HIDDEN, cap, True, fixed_schedule=True)
        self.up_out = _Transform(w, cap, False, relu2=True)
        self.down_in = _Transform(w, cap, True, fixed_schedule=True)
        self.down_out = _Output(HIDDEN, cap, fixed_schedule=True)
        self.up = NativeTrellisLinear(geometry(HIDDEN, w, bits=BITS,
            codebook="mul1", max_rows=cap, sharded_side=1, rotation_count=1))
        self.down = NativeTrellisLinear(geometry(w, HIDDEN, bits=BITS,
            codebook="mul1", max_rows=cap, sharded_side=2, rotation_count=1))

    @cute.jit
    def __call__(self, x: cute.Pointer,
                 up_trellis: cute.Pointer, up_suh: cute.Pointer, up_svh: cute.Pointer,
                 down_trellis: cute.Pointer, down_suh: cute.Pointer, down_svh: cute.Pointer,
                 up_rotated: cute.Pointer, down_rotated: cute.Pointer,
                 rotation_table: cute.Pointer, up_scales: cute.Pointer, down_scales: cute.Pointer,
                 partial: cute.Pointer, up_accum: cute.Pointer, activation: cute.Pointer,
                 down_accum: cute.Pointer, output: cute.Pointer,
                 rows: Int32, cta_limit: Int32, stream: cuda.CUstream):
        if rows > Int32(0) and rows <= Int32(self.g.max_rows) and cta_limit > Int32(0):
            self.addresses(rotation_table, up_rotated, down_rotated).launch(
                grid=(1, 1, 1), block=(1, 1, 1), stream=stream)
            flat = cute.make_layout(1, stride=1)
            self.up_in(x, up_suh, up_rotated, up_scales, rows, cta_limit, stream)
            # Shared original K4 M16 route, pinned for every live row count.
            self.up._legacy(cute.make_tensor(rotation_table, flat),
                cute.make_tensor(up_trellis, flat), cute.make_tensor(up_scales, flat),
                cute.make_tensor(partial, flat), cute.make_tensor(up_accum, flat),
                rows, Int32(0), cta_limit, stream)
            self.up_out(up_accum, up_svh, activation, up_svh, rows, cta_limit, stream)
            self.down_in(activation, down_suh, down_rotated, down_scales, rows, cta_limit, stream)
            self.down._legacy(cute.make_tensor(rotation_table + 1, flat),
                cute.make_tensor(down_trellis, flat), cute.make_tensor(down_scales, flat),
                cute.make_tensor(partial, flat), cute.make_tensor(down_accum, flat),
                rows, Int32(0), cta_limit, stream)
            self.down_out(down_accum, down_svh, output, rows, cta_limit, stream)

    @cute.kernel
    def addresses(self, table: cute.Pointer, up: cute.Pointer, down: cute.Pointer):
        a = cute.make_tensor(table, cute.make_layout(2))
        a[0], a[1] = Int64(up.toint()), Int64(down.toint())


def compile_ergo_exl3_rank_aot(*, width, max_rows=2048, live_rows: bool = False):
    if not isinstance(live_rows, bool):
        raise ValueError("live_rows must be a bool")
    if live_rows:
        raise ValueError(
            "live_rows is not supported for host-grouped Spark worker ergo_exl3_rank programs "
            "(use ergo_exl3_grouped for decode-graph execution)"
        )
    g = RankGeometry(width, max_rows)
    w, h = width, HIDDEN
    # K-split scratch may be reused after the preceding projection reduction.
    stride = max(8 * w, ((w + 1023) // 1024) * h)
    op = (
        Operand("x", torch.bfloat16, f"[rows,{h}]"),
        Operand("up_trellis", torch.uint8, f"[{g.payload_bytes}]"),
        Operand("up_suh", torch.float16, f"[{h}]"),
        Operand("up_svh", torch.float16, f"[{w}]"),
        Operand("down_trellis", torch.uint8, f"[{g.payload_bytes}]"),
        Operand("down_suh", torch.float16, f"[{w}]"),
        Operand("down_svh", torch.float16, f"[{h}]"),
        Operand("up_rotated", torch.float16, f"[rows,{h}]", "scratch"),
        Operand("down_rotated", torch.float16, f"[rows,{w}]", "scratch"),
        Operand("rotation_table", torch.int64, "[2]", "scratch"),
        Operand("up_scales", torch.float16, f"[{h//128}]", "scratch"),
        Operand("down_scales", torch.float16, f"[{w//128}]", "scratch"),
        Operand("partial", torch.float32, f"[rows,{stride}]", "scratch"),
        Operand("up_accum", torch.float32, f"[rows,{w}]", "scratch"),
        Operand("activation", torch.bfloat16, f"[rows,{w}]", "scratch"),
        Operand("down_accum", torch.float32, f"[rows,{h}]", "scratch"),
        Operand("output", torch.float32, f"[rows,{h}]", "out"),
    )
    return compile_program(_Rank(g), name="ergo_exl3_rank", operands=op,
        scalars=(Scalar("rows"), Scalar("cta_limit")), key=(w, max_rows),
        geometry=dict(hidden=h, intermediate=INTERMEDIATE, width=w, units=g.units,
                      experts=EXPERTS, topk=TOPK, max_rows=max_rows, codebook="mul1",
                      multiplier=MUL1, bits=BITS, activation="relu2", projections=["up", "down"],
                      packed_unit_bytes=g.unit_bytes, payload_bytes=g.payload_bytes,
                      arithmetic_route="native_legacy_m16", output_dtype="f32"),
        scratch=dict(up_rotated=lambda n: n*h*2, down_rotated=lambda n: n*w*2,
            rotation_table=lambda _: 16, up_scales=lambda _: h//128*2,
            down_scales=lambda _: w//128*2, partial=lambda n: n*stride*4,
            up_accum=lambda n: n*w*4, activation=lambda n: n*w*2,
            down_accum=lambda n: n*h*4), doc=__doc__)


class _RouteRows:
    def __init__(self, max_rows, ingress):
        self.max_rows, self.ingress = max_rows, ingress

    @cute.jit
    def __call__(self, source: cute.Pointer, slots: cute.Pointer, output: cute.Pointer,
                 rows: Int32, region_rows: Int32, cta_limit: Int32, stream: cuda.CUstream):
        if (rows > Int32(0) and rows <= Int32(self.max_rows)
                and region_rows > Int32(0) and region_rows <= Int32(self.max_rows)
                and cta_limit > Int32(0)):
            self.kernel(source, slots, output, rows, region_rows).launch(
                grid=(min(rows * Int32(HIDDEN//128), cta_limit), 1, 1),
                block=(128,1,1), stream=stream)

    @cute.kernel
    def kernel(self, source: cute.Pointer, slots: cute.Pointer, output: cute.Pointer,
               rows: Int32, region_rows: Int32):
        layout = cute.make_layout(1, stride=1)
        source, slots, output = (cute.make_tensor(p, layout) for p in (source,slots,output))
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        while task < rows * Int32(HIDDEN//128):
            group_row = task // Int32(HIDDEN//128)
            col = (task % Int32(HIDDEN//128)) * Int32(128) + tid
            slot = Int32(slots[group_row])
            if slot >= Int32(0) and slot < region_rows * Int32(TOPK):
                group = Int64(group_row) * Int64(HIDDEN) + Int64(col)
                if cutlass.const_expr(self.ingress):
                    source_row = slot // Int32(TOPK)
                    output[group] = source[Int64(source_row)*Int64(HIDDEN)+Int64(col)]
                else:
                    output[Int64(slot)*Int64(HIDDEN)+Int64(col)] = source[group]
            task += step


def compile_ergo_exl3_route_rows_aot(*, ingress, max_rows=2048, live_rows: bool = False):
    """Gather BF16 route inputs or scatter restored F32 unweighted partials.

    Slot IDs are flattened [region_row, topk] positions grouped by one expert
    (thus at most one route per original row). Caller owns the grouping and
    guarantees unique slots/complete coverage. Invalid slots never write.
    """
    if not isinstance(live_rows, bool):
        raise ValueError("live_rows must be a bool")
    if live_rows:
        raise ValueError(
            "live_rows is not supported for host-grouped Spark worker ergo_exl3 route programs "
            "(use ergo_exl3_grouped for decode-graph execution)"
        )
    RankGeometry(INTERMEDIATE, max_rows)
    if type(ingress) is not bool:
        raise ValueError("ingress must be a static bool")
    if ingress:
        name, dtype = "ergo_exl3_gather", torch.bfloat16
        source_shape, out_shape = f"[region_rows,{HIDDEN}]", f"[rows,{HIDDEN}]"
    else:
        name, dtype = "ergo_exl3_scatter", torch.float32
        source_shape, out_shape = f"[rows,{HIDDEN}]", f"[region_rows,{TOPK},{HIDDEN}]"
    return compile_program(_RouteRows(max_rows, ingress), name=name,
        operands=(Operand("source",dtype,source_shape),
                  Operand("slots",torch.int32,"[rows]",align=4),
                  Operand("output",dtype,out_shape,"out" if ingress else "inout")),
        scalars=(Scalar("rows"),Scalar("region_rows"),Scalar("cta_limit")),
        key=(ingress,max_rows),geometry=dict(hidden=HIDDEN,topk=TOPK,max_rows=max_rows,ingress=ingress))


def compile_ergo_exl3_partial_aot(*, format):
    """The reply epilogue over the restored [rows, 8, 8192] F32 rank partials."""
    if format == "i6":
        from b12x.moe._shared.kernels.w4a16.expert_partial_ref import compile_expert_partial_ref_aot
        return compile_expert_partial_ref_aot(width=HIDDEN, topk=TOPK, format="i6", reference=False)
    from b12x.moe._shared.kernels.w4a16.expert_partial import compile_expert_partial_aot
    return compile_expert_partial_aot(width=HIDDEN, topk=TOPK, format=format, rotated=False)


def compile_ergo_exl3_partial_ref_aot(*, format):
    """The referenced reply epilogue (CuteAFD RFC #573): ``expert_partial_{format}_ref`` over the
    same F32 partials, with the route's canonical BF16 direction (``q``, per local expert)."""
    from b12x.moe._shared.kernels.w4a16.expert_partial_ref import compile_expert_partial_ref_aot
    return compile_expert_partial_ref_aot(width=HIDDEN, topk=TOPK, format=format, reference=True)


_ERGO_ROT_PARTIAL_FORMATS = ("bf16", "nvfp4r", "fp8", "i8", "i6")


def compile_ergo_exl3_rot_partial_aot(*, format, fc2_dtype="bf16"):
    """Rotated fail-closed reply epilogue over grouped Ergo [rows, 8, 8192] fc2 partials.

    Accepts canonical wire record formats ``bf16``, ``nvfp4r``, ``fp8``, and ``i8``, plus ``i6`` for BF16 fc2.
    Uses ``rotated=True`` and permanent fail-closed ``check_nonfinite=True`` (7-pointer
    ABI with ``nonfinite_flag``). Legacy ``compile_ergo_exl3_partial_aot`` and
    ``compile_ergo_exl3_partial_ref_aot`` remain unchanged.
    """
    fmt = str(format).strip().lower()
    if fmt == "i6":
        from b12x.moe._shared.kernels.w4a16.expert_partial_rot_i6_fused import (
            compile_expert_partial_rot_i6_fused_aot,
        )
        return compile_expert_partial_rot_i6_fused_aot(width=HIDDEN, topk=TOPK, fc2_dtype=fc2_dtype, mean=False)
    if fmt not in _ERGO_ROT_PARTIAL_FORMATS:
        raise ValueError(
            f"unsupported rotated Ergo EXL3 partial format {format!r}; "
            "expected one of bf16, nvfp4r, fp8, i8, i6"
        )
    from b12x.moe._shared.kernels.w4a16.expert_partial import compile_expert_partial_aot
    return compile_expert_partial_aot(
        width=HIDDEN,
        topk=TOPK,
        format=fmt,
        rotated=True,
        fc2_dtype=fc2_dtype,
        check_nonfinite=True,
    )


def compile_ergo_exl3_rot_partial_i6_ref_aot():
    """Grouped BF16 FC2 -> i6 with the RFC #573 direction and gain (the fused production writer)."""
    from b12x.moe._shared.kernels.w4a16.expert_partial_rot_i6_fused import compile_expert_partial_rot_i6_fused_aot
    return compile_expert_partial_rot_i6_fused_aot(width=HIDDEN, topk=TOPK, fc2_dtype="bf16", mean=True)


def compile_ergo_exl3_rot_partial_i6_check_aot(*, fc2_dtype="bf16"):
    """The checked plain grouped i6 writer: the oracle of the production ``format="i6"`` writer."""
    from b12x.moe._shared.kernels.w4a16.expert_partial_rot_i6 import compile_expert_partial_rot_i6_aot
    return compile_expert_partial_rot_i6_aot(width=HIDDEN, topk=TOPK, fc2_dtype=fc2_dtype)


def compile_ergo_exl3_rot_partial_i6_ref_check_aot():
    """The checked grouped i6 writer with the direction and gain: the oracle of
    ``compile_ergo_exl3_rot_partial_i6_ref_aot``."""
    from b12x.moe._shared.kernels.w4a16.expert_partial_rot_i6_ref import compile_expert_partial_rot_i6_ref_aot
    return compile_expert_partial_rot_i6_ref_aot(width=HIDDEN, topk=TOPK, fc2_dtype="bf16")
