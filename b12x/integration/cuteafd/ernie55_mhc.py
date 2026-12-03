"""ERNIE 5.5 Flash pre, fused post + pre, and terminal mHC AOTs.

The checkpoint stores the F32 projection matrices as [4H, mixes]. The
programs read that storage directly. For pre, place the three one-element
alphas consecutively (pre, post, res) in the weight arena. Scratch is shared
across layer calls on a stream. Post uses compile_dsv4_mhc_post_aot(FLASH).

``compile_ernie55_mhc_post_pre_aot`` is that post followed by pre on its
output in one launch pair per row chunk: ``residual_out``, ``post``, ``comb``
and ``y`` carry the bits the two separate programs produce.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64

from b12x.norm.mhc._ernie_kernels import (
    ErnieMhcPreFinalizeKernel,
    ErnieMhcPrePartialKernel,
)
from b12x.norm.mhc._head_cute import MhcHeadKernel

from ._common import Operand, Scalar, compile_program

_H = 4096
_SPLITS = 64
_EPS = 1.0e-6
# Rows per projection + finalize launch pair. The finalizer re-reads the chunk's
# streams and partials; a chunk small enough that both are still in L2 keeps that
# second pass off DRAM at prefill widths. The fused program also writes the
# streams, so its chunk is smaller.
_CHUNK_ROWS = 2752
_POST_PRE_CHUNK_ROWS = 1024


def _project(fused_post: bool, block_m: int | None):
    return ErnieMhcPrePartialKernel(
        block_m=block_m, split_first=False, use_pdl=True, fn_stages=2, fused_post=fused_post,
    )


def _finish():
    return ErnieMhcPreFinalizeKernel(
        threads=256, rms_eps=_EPS, hc_eps=_EPS, sinkhorn_iters=20,
        norm_eps=_EPS, eps_outside_sqrt=True, use_pdl=True,
        preload_r=False, sinkhorn_at_end=True,
    )


def _check_chunk(chunk_rows: int) -> int:
    chunk_rows = int(chunk_rows)
    if chunk_rows < 32 or chunk_rows % 32 != 0:
        raise ValueError(f"chunk_rows must be a positive multiple of 32, got {chunk_rows}")
    return chunk_rows


class _Pre:
    def __init__(self, chunk_rows: int, block_m: int | None):
        self.chunk_rows = _check_chunk(chunk_rows)
        self.project = _project(False, block_m)
        self.finish = _finish()

    @cute.jit
    def __call__(self, residual: cute.Pointer, fn: cute.Pointer, scale: cute.Pointer,
                 base: cute.Pointer, norm: cute.Pointer, post: cute.Pointer,
                 comb: cute.Pointer, y: cute.Pointer, scratch: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        chunk_cap = Int32(self.chunk_rows)
        offset = Int32(0)
        while offset < rows:
            rem = rows - offset
            c_rows = chunk_cap if rem > chunk_cap else rem
            off64 = Int64(offset)
            r_ptr = residual + off64 * Int64(4 * _H)
            p_ptr = scratch + off64 * Int64(_SPLITS * 25)
            po_ptr = post + off64 * Int64(4)
            co_ptr = comb + off64 * Int64(16)
            y_ptr = y + off64 * Int64(_H)
            self.project(r_ptr, fn, p_ptr, c_rows, stream)
            self.finish(r_ptr, p_ptr, scale, base, norm, po_ptr, co_ptr, y_ptr, c_rows, stream)
            offset = offset + c_rows


class _PostPre:
    def __init__(self, chunk_rows: int, block_m: int | None):
        self.chunk_rows = _check_chunk(chunk_rows)
        self.project = _project(True, block_m)
        self.finish = _finish()

    @cute.jit
    def __call__(self, x: cute.Pointer, residual: cute.Pointer, prev_post: cute.Pointer,
                 prev_comb: cute.Pointer, fn: cute.Pointer, scale: cute.Pointer,
                 base: cute.Pointer, norm: cute.Pointer, residual_out: cute.Pointer,
                 post: cute.Pointer, comb: cute.Pointer, y: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        chunk_cap = Int32(self.chunk_rows)
        offset = Int32(0)
        while offset < rows:
            rem = rows - offset
            c_rows = chunk_cap if rem > chunk_cap else rem
            off64 = Int64(offset)
            out_ptr = residual_out + off64 * Int64(4 * _H)
            p_ptr = scratch + off64 * Int64(_SPLITS * 25)
            self.project.post_pre(
                x + off64 * Int64(_H), residual + off64 * Int64(4 * _H),
                prev_post + off64 * Int64(4), prev_comb + off64 * Int64(16),
                fn, p_ptr, out_ptr, c_rows, stream,
            )
            self.finish(
                out_ptr, p_ptr, scale, base, norm, post + off64 * Int64(4),
                comb + off64 * Int64(16), y + off64 * Int64(_H), c_rows, stream,
            )
            offset = offset + c_rows


_STREAM_OPERANDS = (
    Operand("fn", torch.float32, "[16384,24]"),
    Operand("scale", torch.float32, "[3]", align=4),
    Operand("base", torch.float32, "[24]", align=4),
    Operand("norm", torch.bfloat16, "[4096]"),
)
_RESULT_OPERANDS = (
    Operand("post", torch.float32, "[rows,4]", "out"),
    Operand("comb", torch.float32, "[rows,4,4]", "out"),
    Operand("y", torch.bfloat16, "[rows,4096]", "out"),
    Operand("scratch", torch.float32, "[rows,64,25]", "scratch"),
)
_GEOMETRY = {"hidden": _H, "eps_outside_sqrt": True, "eps": _EPS, "sinkhorn_iters": 20}


def compile_ernie55_mhc_pre_aot(*, chunk_rows: int = _CHUNK_ROWS, block_m: int | None = None):
    """Fuse mapping, pre/post gates, Sinkhorn, contraction, and layer input RMSNorm."""
    return compile_program(
        _Pre(chunk_rows, block_m),
        name="ernie55_mhc_pre",
        operands=(
            Operand("residual", torch.bfloat16, "[rows,4,4096]"),
            *_STREAM_OPERANDS, *_RESULT_OPERANDS,
        ),
        scalars=(Scalar("rows"),),
        key=(_H, _SPLITS, _EPS, 20, "ernie_v6_cold_overlap", int(chunk_rows), block_m),
        geometry=_GEOMETRY,
        scratch={"scratch": lambda rows: rows * _SPLITS * 25 * 4},
        doc=__doc__,
    )


def compile_ernie55_mhc_post_pre_aot(*, chunk_rows: int = _POST_PRE_CHUNK_ROWS,
                                     block_m: int | None = None):
    """Stream update (post * x + comb^T residual) fused with the next site's pre.

    ``prev_post`` and ``prev_comb`` keep the 4-byte alignment of the post program,
    so a call site swaps post + pre for this program with the same buffers.
    Inputs, outputs and scratch must be disjoint.
    """
    return compile_program(
        _PostPre(chunk_rows, block_m),
        name="ernie55_mhc_post_pre",
        operands=(
            Operand("x", torch.bfloat16, "[rows,4096]"),
            Operand("residual", torch.bfloat16, "[rows,4,4096]"),
            Operand("prev_post", torch.float32, "[rows,4]", align=4),
            Operand("prev_comb", torch.float32, "[rows,4,4]", align=4),
            *_STREAM_OPERANDS,
            Operand("residual_out", torch.bfloat16, "[rows,4,4096]", "out"),
            *_RESULT_OPERANDS,
        ),
        scalars=(Scalar("rows"),),
        key=(_H, _SPLITS, _EPS, 20, "ernie_post_pre_v2", int(chunk_rows), block_m),
        geometry=_GEOMETRY,
        scratch={"scratch": lambda rows: rows * _SPLITS * 25 * 4},
        doc=__doc__,
    )


def compile_ernie55_mhc_head_aot():
    """Collapse with eps inside the projection RMS and apply the terminal RMSNorm."""
    kernel = MhcHeadKernel(
        hidden_size=_H,
        rms_eps=_EPS,
        hc_eps=_EPS,
        norm_eps=_EPS,
        store_collapsed=True,
        fn_col_major=True,
        threads=256,
        vec_elems=2,
        use_pdl=False,
        cache_r=True,
    )
    return compile_program(
        kernel, name="ernie55_mhc_head",
        operands=(
            Operand("residual", torch.bfloat16, "[rows,4,4096]"),
            Operand("fn", torch.float32, "[16384,4]"),
            Operand("scale", torch.float32, "[1]", align=4),
            Operand("base", torch.float32, "[4]", align=4),
            Operand("norm", torch.bfloat16, "[4096]"),
            Operand("collapsed", torch.bfloat16, "[rows,4096]", "out"),
            Operand("out", torch.bfloat16, "[rows,4096]", "out"),
        ),
        scalars=(Scalar("rows"),), key=(_H, _EPS, "ernie_head_v2"),
        geometry={"hidden": _H, "eps_outside_sqrt": False, "eps": _EPS},
        doc=__doc__,
    )
