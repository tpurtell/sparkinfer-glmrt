"""ERNIE 5.5 Flash pre, fused post + pre, and terminal mHC AOTs.

The checkpoint stores the F32 projection matrices as [4H, mixes]. The
programs read that storage directly. For pre, place the three one-element
alphas consecutively (pre, post, res) in the weight arena. Scratch is shared
across layer calls on a stream. Post uses compile_dsv4_mhc_post_aot(FLASH).

``compile_ernie55_mhc_post_pre_aot`` is that post followed by pre on its
output in one launch pair: ``residual_out`` and ``post``/``comb``/``y`` carry
the bits the two separate programs produce.

Pre and post + pre project 32 rows per CTA, one row per lane. A row's bits do
not depend on the live row count, and they equal the bits of the per-row
partial kernel these programs used before.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64

from b12x.norm.mhc._head_cute import MhcHeadKernel, _HEAD_THREADS
from b12x.norm.mhc._kernels import MHCFinalizeGramKernel
from b12x.norm.mhc._row_lane import MHCRowLanePartialKernel

from ._common import Operand, Scalar, compile_program

_H = 4096
_K = 4 * _H
_SPLITS = 64
_MIXES = 24
_EPS = 1.0e-6
_VARIANT = (8, 8)  # columns per thread, mixes per CTA


def _finish():
    return MHCFinalizeGramKernel(
        hidden_size=_H, split_k=_SPLITS, rms_eps=_EPS, hc_eps=_EPS,
        sinkhorn_iters=20, norm_eps=_EPS, fuse_norm=True, eps_outside_sqrt=True,
    )


def _project(variant: tuple, pre_only: bool):
    columns, group_mixes = variant
    return MHCRowLanePartialKernel(hidden_size=_H, split_k=_SPLITS, pre_only=pre_only,
                                   columns=columns, group_mixes=group_mixes)


def _fn_tensor(fn: cute.Pointer):
    return cute.make_tensor(fn, cute.make_layout((_K, _MIXES), stride=(_MIXES, 1)))


class _Pre:
    def __init__(self, variant: tuple):
        self.variant = variant
        self.project = _project(variant, True)
        self.finish = _finish()

    @cute.jit
    def __call__(self, residual: cute.Pointer, fn: cute.Pointer, scale: cute.Pointer,
                 base: cute.Pointer, norm: cute.Pointer, post: cute.Pointer,
                 comb: cute.Pointer, y: cute.Pointer, scratch: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        m = Int64(rows)
        r = cute.make_tensor(residual, cute.make_layout((m, 4, _H), stride=(_K, _H, 1)))
        w = _fn_tensor(fn)
        p = cute.make_tensor(scratch, cute.make_layout((m, _SPLITS, 25), stride=(_SPLITS * 25, 25, 1)))
        out = cute.make_tensor(y, cute.make_layout((m, _H), stride=(_H, 1)))
        sc = cute.make_tensor(scale, cute.make_layout((3,)))
        bias = cute.make_tensor(base, cute.make_layout((_MIXES,)))
        # Pre-only projection reads r, w and writes p. No residual copy.
        self.project(r, r, p, p, w, p, r, rows, stream)
        self.finish(
            r, p, sc, bias, out,
            cute.make_tensor(post, cute.make_layout((m, 4), stride=(4, 1))),
            cute.make_tensor(comb, cute.make_layout((m, 4, 4), stride=(16, 4, 1))),
            cute.make_tensor(norm, cute.make_layout((_H,))),
            sc, bias, rows, stream,
        )


class _PostPre:
    def __init__(self, variant: tuple):
        self.variant = variant
        self.project = _project(variant, False)
        self.finish = _finish()

    @cute.jit
    def __call__(self, x: cute.Pointer, residual: cute.Pointer, prev_post: cute.Pointer,
                 prev_comb: cute.Pointer, fn: cute.Pointer, scale: cute.Pointer,
                 base: cute.Pointer, norm: cute.Pointer, residual_out: cute.Pointer,
                 post: cute.Pointer, comb: cute.Pointer, y: cute.Pointer,
                 scratch: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        m = Int64(rows)
        streams = cute.make_layout((m, 4, _H), stride=(_K, _H, 1))
        updated = cute.make_tensor(residual_out, streams)
        p = cute.make_tensor(scratch, cute.make_layout((m, _SPLITS, 25), stride=(_SPLITS * 25, 25, 1)))
        out = cute.make_tensor(y, cute.make_layout((m, _H), stride=(_H, 1)))
        sc = cute.make_tensor(scale, cute.make_layout((3,)))
        bias = cute.make_tensor(base, cute.make_layout((_MIXES,)))
        self.project(
            cute.make_tensor(x, cute.make_layout((m, _H), stride=(_H, 1))),
            cute.make_tensor(residual, streams),
            cute.make_tensor(prev_post, cute.make_layout((m, 4), stride=(4, 1))),
            cute.make_tensor(prev_comb, cute.make_layout((m, 4, 4), stride=(16, 4, 1))),
            _fn_tensor(fn),
            p, updated, rows, stream,
        )
        self.finish(
            updated, p, sc, bias, out,
            cute.make_tensor(post, cute.make_layout((m, 4), stride=(4, 1))),
            cute.make_tensor(comb, cute.make_layout((m, 4, 4), stride=(16, 4, 1))),
            cute.make_tensor(norm, cute.make_layout((_H,))),
            sc, bias, rows, stream,
        )


class _Head(MhcHeadKernel):
    @cute.jit
    def __call__(self, residual: cute.Pointer, fn: cute.Pointer, scale: cute.Pointer,
                 base: cute.Pointer, norm: cute.Pointer, collapsed: cute.Pointer,
                 out: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        m = Int64(rows)
        output_layout = cute.make_layout((m, _H), stride=(_H, 1))
        self.kernel(
            cute.make_tensor(residual, cute.make_layout((m, 4, _H), stride=(_K, _H, 1))),
            cute.make_tensor(fn, cute.make_layout((4, _K), stride=(1, 4))),
            cute.make_tensor(scale, cute.make_layout((1,))),
            cute.make_tensor(base, cute.make_layout((4,))),
            cute.make_tensor(norm, cute.make_layout((_H,))),
            cute.make_tensor(collapsed, output_layout),
            cute.make_tensor(out, output_layout),
        ).launch(grid=(rows, 1, 1), block=(_HEAD_THREADS, 1, 1), stream=stream)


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


def _geometry(variant: tuple) -> dict:
    return {"hidden": _H, "eps_outside_sqrt": True, "eps": _EPS, "sinkhorn_iters": 20,
            "columns": variant[0], "group_mixes": variant[1]}


def compile_ernie55_mhc_pre_aot(*, variant: tuple = _VARIANT):
    """Fuse mapping, pre/post gates, Sinkhorn, contraction, and layer input RMSNorm."""
    return compile_program(
        _Pre(tuple(variant)), name="ernie55_mhc_pre",
        operands=(
            Operand("residual", torch.bfloat16, "[rows,4,4096]"),
            *_STREAM_OPERANDS, *_RESULT_OPERANDS,
        ),
        scalars=(Scalar("rows"),), key=(_H, _SPLITS, _EPS, 20, *variant),
        geometry=_geometry(variant),
        scratch={"scratch": lambda rows: rows * _SPLITS * 25 * 4},
        doc=__doc__,
    )


def compile_ernie55_mhc_post_pre_aot(*, variant: tuple = _VARIANT):
    """Stream update (post * x + comb^T residual) fused with the next site's pre."""
    return compile_program(
        _PostPre(tuple(variant)), name="ernie55_mhc_post_pre",
        operands=(
            Operand("x", torch.bfloat16, "[rows,4096]"),
            Operand("residual", torch.bfloat16, "[rows,4,4096]"),
            Operand("prev_post", torch.float32, "[rows,4]"),
            Operand("prev_comb", torch.float32, "[rows,4,4]"),
            *_STREAM_OPERANDS,
            Operand("residual_out", torch.bfloat16, "[rows,4,4096]", "out"),
            *_RESULT_OPERANDS,
        ),
        scalars=(Scalar("rows"),), key=(_H, _SPLITS, _EPS, 20, *variant),
        geometry=_geometry(variant),
        scratch={"scratch": lambda rows: rows * _SPLITS * 25 * 4},
        doc=__doc__,
    )


def compile_ernie55_mhc_head_aot():
    """Collapse with eps inside the projection RMS and apply the terminal RMSNorm."""
    kernel = _Head(hidden_size=_H, rms_eps=_EPS, hc_eps=_EPS, norm_eps=_EPS, store_collapsed=True)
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
        scalars=(Scalar("rows"),), key=(_H, _EPS),
        geometry={"hidden": _H, "eps_outside_sqrt": False, "eps": _EPS},
        doc=__doc__,
    )
