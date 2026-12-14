"""Standalone Ergo EXL3 down projection and the svd fallback's dequantize/Gram programs
(CuteAFD RFC #573 §2), for a Spark rank's reply-reference derivation at load.

``ergo_exl3_down_{width}`` is ``ergo_exl3_rank``'s exact ``down_in -> down -> down_out``
chain (H128 + ``down_suh`` into F16, the MUL1 K4 trellis on the shared native M16 route,
H128 + ``down_svh`` out), with an F32 input in place of the up projection's BF16
activation: ``output = W_r x`` in the rank's restored F32 output basis. The caller
prescales ``x`` by a power of two (``max|x|`` in [1, 2)) for the F16 rotation and undoes it
on the output, and launches per expert with ``rows = 1`` and the expert's own width (one
TP6 rank mixes 640 and 768 inside a layer).

``ergo_exl3_dequant_{width}`` is the same chain on the identity: ``wt[j] = W_r e_j``, the
dense map as the production program computes it, as ``wt [width, 8192]`` F32 (24 MiB at
width 768).

``ergo_exl3_gram_{width}`` reduces ``wt`` to the Gram matrix ``G = W_r^T W_r`` and the
power-iteration start ``W_r^T 1``, each in one fixed order (deterministic, symmetric):
``G[a][b] = fma(wt[a][n], wt[b][n], .)`` over ``n = 0..8191`` ascending from 0.0, and
``ones[a] = wt[a][0] + wt[a][1] + ...`` ascending from 0.0.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import Float32, Int32, Int64
from cuda.bindings import driver as cuda

from ._common import Operand, Scalar, compile_program
from .ergo_exl3_rank import BITS, HIDDEN, MUL1, RankGeometry
from .pointwise import _add, _fma, _view
from .trellis_linear import geometry
from .trellis_transform import _Output, _Transform
from b12x.gemm.trellis_linear._native import NativeTrellisLinear

# The svd fallback derives directions for Spark TP4/6/8 rank widths only.
GRAM_WIDTHS = (512, 640, 768, 1024)


def _partial_stride(width):
    return max(8 * width, ((width + 1023) // 1024) * HIDDEN)


class _GroupedDownM16(NativeTrellisLinear):
    # Only the tile address changes. Use the same rank M16 K fold and F32 output.
    legacy_k16_n16 = True


class _Down:
    def __init__(self, g, identity=False, grouped=False):
        self.g, self.identity = g, identity
        w, cap = g.width, g.max_rows
        self.down_in = _Transform(w, cap, True, fixed_schedule=True)
        self.down_out = _Output(HIDDEN, cap, fixed_schedule=True)
        linear = _GroupedDownM16 if grouped else NativeTrellisLinear
        self.down = linear(geometry(w, HIDDEN, bits=BITS,
            codebook="mul1", max_rows=cap, sharded_side=2, rotation_count=1))

    @cute.jit
    def __call__(self, x: cute.Pointer, down_trellis: cute.Pointer, down_suh: cute.Pointer,
                 down_svh: cute.Pointer, down_rotated: cute.Pointer, rotation_table: cute.Pointer,
                 down_scales: cute.Pointer, partial: cute.Pointer, down_accum: cute.Pointer,
                 output: cute.Pointer, rows: Int32, cta_limit: Int32, stream: cuda.CUstream):
        # The identity program covers the whole width in one launch: any other row count is refused.
        launch_rows = rows == Int32(self.g.width) if cutlass.const_expr(self.identity) else rows > Int32(0)
        if launch_rows and rows <= Int32(self.g.max_rows) and cta_limit > Int32(0):
            self.addresses(rotation_table, down_rotated).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream)
            if cutlass.const_expr(self.identity):
                self.eye(x).launch(grid=(self.g.width, 1, 1), block=(128, 1, 1), stream=stream)
            flat = cute.make_layout(1, stride=1)
            self.down_in(x, down_suh, down_rotated, down_scales, rows, cta_limit, stream)
            self.down._legacy(cute.make_tensor(rotation_table, flat),
                cute.make_tensor(down_trellis, flat), cute.make_tensor(down_scales, flat),
                cute.make_tensor(partial, flat), cute.make_tensor(down_accum, flat),
                rows, Int32(0), cta_limit, stream)
            self.down_out(down_accum, down_svh, output, rows, cta_limit, stream)

    @cute.kernel
    def addresses(self, table: cute.Pointer, down: cute.Pointer):
        a = cute.make_tensor(table, cute.make_layout(1))
        a[0] = Int64(down.toint())

    @cute.kernel
    def eye(self, x: cute.Pointer):
        row = Int32(cute.arch.block_idx()[0])
        tid = Int32(cute.arch.thread_idx()[0])
        out = _view(x)
        col = tid
        while col < Int32(self.g.width):
            value = Float32(0.0)
            if col == row:
                value = Float32(1.0)
            out[Int64(row) * Int64(self.g.width) + Int64(col)] = value
            col += Int32(128)


def _down_program(width, max_rows, identity, grouped=False):
    if grouped and (identity or width not in (640, 768)):
        raise ValueError("grouped down requires a TP6 width (640 or 768) and a mean input")
    g = RankGeometry(width, max_rows)
    w, h = width, HIDDEN
    stride = _partial_stride(w)
    # The identity (dequant) program has one fixed launch shape, rows == width: its operand
    # shapes and scratch sizes are fixed, and the host helper and the kernel refuse other rows.
    r = str(w) if identity else "rows"
    op = (
        Operand("x", torch.float32, f"[{r},{w}]", "scratch" if identity else "in",
                note="the identity (written here)" if identity else "power-of-two prescaled input"),
        Operand("down_trellis", torch.uint8, f"[{g.payload_bytes}]"),
        Operand("down_suh", torch.float16, f"[{w}]"),
        Operand("down_svh", torch.float16, f"[{h}]"),
        Operand("down_rotated", torch.float16, f"[{r},{w}]", "scratch"),
        Operand("rotation_table", torch.int64, "[1]", "scratch"),
        Operand("down_scales", torch.float16, f"[{w//128}]", "scratch"),
        Operand("partial", torch.float32, f"[{r},{stride}]", "scratch"),
        Operand("down_accum", torch.float32, f"[{r},{h}]", "scratch"),
        Operand("output", torch.float32, f"[{r},{h}]", "out"),
    )
    if identity:
        scratch = dict(x=lambda _: w*w*4, down_rotated=lambda _: w*w*2, rotation_table=lambda _: 16,
                       down_scales=lambda _: w//128*2, partial=lambda _: w*stride*4,
                       down_accum=lambda _: w*h*4)
    else:
        scratch = dict(down_rotated=lambda n: n*w*2, rotation_table=lambda _: 16,
                       down_scales=lambda _: w//128*2, partial=lambda n: n*stride*4,
                       down_accum=lambda n: n*h*4)

    def _validate_scalars(scalars):
        rows = int(scalars[0])
        if identity and rows != w:
            raise ValueError(f"ergo_exl3_dequant_{w}: launch rows must be the full width {w}, got {rows}")
        if not 0 < rows <= max_rows:
            raise ValueError(f"ergo_exl3_down_{w}: rows {rows} outside 1..={max_rows}")

    name = "ergo_exl3_dequant" if identity else "ergo_exl3_down_grouped" if grouped else "ergo_exl3_down"
    return compile_program(_Down(g, identity, grouped), name=name,
        operands=op, scalars=(Scalar("rows"), Scalar("cta_limit")), key=(w, max_rows, identity, grouped),
        geometry=dict(hidden=h, width=w, units=g.units, max_rows=max_rows, codebook="mul1",
                      multiplier=MUL1, bits=BITS, projections=["down"], payload_bytes=g.payload_bytes,
                      arithmetic_route="native_legacy_m16_k16n16" if grouped else "native_legacy_m16",
                      input_dtype="f32", output_dtype="f32",
                      identity=identity, **({"launch_rows": w} if identity else {})),
        scratch=scratch, doc=__doc__, validate_scalars=_validate_scalars)


def compile_ergo_exl3_down_aot(*, width, max_rows=256, grouped=False):
    """``ergo_exl3_down``: output [rows, 8192] F32 = W_r x for x [rows, width] F32."""
    return _down_program(width, max_rows, False, grouped)


def compile_ergo_exl3_dequant_aot(*, width):
    """``ergo_exl3_dequant``: wt [width, 8192] F32, row j = W_r e_j. One fixed launch, rows ==
    width (geometry ``launch_rows``); any other row count is refused."""
    if width not in GRAM_WIDTHS:
        raise ValueError(f"the svd fallback dequantizes Spark rank widths {GRAM_WIDTHS}, not {width}")
    return _down_program(width, width, True)


class _Gram:
    TILE = 32

    def __init__(self, width):
        self.width = width

    def _storage(self):
        n = self.TILE * (self.TILE + 1)

        class Storage:
            pass

        Storage.__annotations__ = {
            "a": cute.struct.Align[cute.struct.MemRange[Float32, n], 16],
            "b": cute.struct.Align[cute.struct.MemRange[Float32, n], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def __call__(self, wt: cute.Pointer, gram: cute.Pointer, ones: cute.Pointer, stream: cuda.CUstream):
        tiles = self.width // self.TILE
        self.gram_kernel(wt, gram, self._storage()).launch(grid=(tiles, tiles, 1), block=(256, 1, 1), stream=stream)
        self.ones_kernel(wt, ones).launch(grid=(self.width // 128, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def gram_kernel(self, wt_ptr: cute.Pointer, gram_ptr: cute.Pointer, Storage: cutlass.Constexpr):
        ta, tb, _ = cute.arch.block_idx()
        thread = Int32(cute.arch.thread_idx()[0])
        storage = cutlass_utils.SmemAllocator().allocate(Storage)
        pitch = self.TILE + 1
        sa = storage.a.get_tensor(cute.make_layout((self.TILE * pitch,)))
        sb = storage.b.get_tensor(cute.make_layout((self.TILE * pitch,)))
        wt, gram = _view(wt_ptr), _view(gram_ptr)
        a0, b0 = Int64(ta) * Int64(self.TILE), Int64(tb) * Int64(self.TILE)
        mine = thread // Int32(8)              # output row inside the tile
        first = (thread % Int32(8)) * Int32(4)  # four output columns inside the tile
        acc = cute.make_rmem_tensor((4,), Float32)
        acc.fill(0.0)
        for n0 in cutlass.range(HIDDEN // self.TILE, unroll=1):
            for k in cutlass.range_constexpr(self.TILE * self.TILE // 256):
                flat = thread + Int32(256 * k)
                i, j = flat // Int32(self.TILE), flat % Int32(self.TILE)
                col = Int64(n0) * Int64(self.TILE) + Int64(j)
                sa[i * Int32(pitch) + j] = Float32(wt[(a0 + Int64(i)) * Int64(HIDDEN) + col])
                sb[i * Int32(pitch) + j] = Float32(wt[(b0 + Int64(i)) * Int64(HIDDEN) + col])
            cute.arch.sync_threads()
            for j in cutlass.range_constexpr(self.TILE):
                av = Float32(sa[mine * Int32(pitch) + Int32(j)])
                for c in cutlass.range_constexpr(4):
                    acc[c] = _fma(av, Float32(sb[(first + Int32(c)) * Int32(pitch) + Int32(j)]), acc[c])
            cute.arch.sync_threads()
        for c in cutlass.range_constexpr(4):
            gram[(a0 + Int64(mine)) * Int64(self.width) + b0 + Int64(first + Int32(c))] = acc[c]

    @cute.kernel
    def ones_kernel(self, wt_ptr: cute.Pointer, ones_ptr: cute.Pointer):
        a = Int64(cute.arch.block_idx()[0]) * Int64(128) + Int64(cute.arch.thread_idx()[0])
        wt, ones = _view(wt_ptr), _view(ones_ptr)
        total = Float32(0.0)
        for n in cutlass.range(HIDDEN, unroll=8):
            total = _add(total, Float32(wt[a * Int64(HIDDEN) + Int64(n)]))
        ones[a] = total


def compile_ergo_exl3_gram_aot(*, width):
    """``ergo_exl3_gram``: G [width, width] = W_r^T W_r and W_r^T 1 [width], from ``wt``."""
    if width not in GRAM_WIDTHS:
        raise ValueError(f"the svd fallback reduces Spark rank widths {GRAM_WIDTHS}, not {width}")
    return compile_program(_Gram(width), name="ergo_exl3_gram",
        operands=(Operand("wt", torch.float32, f"[{width},{HIDDEN}]"),
                  Operand("gram", torch.float32, f"[{width},{width}]", "out"),
                  Operand("ones", torch.float32, f"[{width}]", "out")),
        scalars=(), key=(width,),
        geometry=dict(hidden=HIDDEN, width=width, order="fma over n ascending; ones: add over n ascending"))
