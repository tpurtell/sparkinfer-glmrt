"""ERNIE 5.5 Flash pre and terminal mHC AOTs.

The checkpoint stores the F32 projection matrices as [4H, mixes]. Both
programs read that storage directly. For pre, place the three one-element
alphas consecutively (pre, post, res) in the weight arena. Scratch is shared
across layer calls on a stream. Post uses compile_dsv4_mhc_post_aot(FLASH).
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
_CHUNK_ROWS = 2752  # keeps residual + scratch within L2 across prefill widths


class _Pre:
    def __init__(self):
        self.project = ErnieMhcPrePartialKernel(
            block_m=32, split_first=False, use_pdl=True, fn_stages=2,
        )
        self.finish = ErnieMhcPreFinalizeKernel(
            threads=256, rms_eps=_EPS, hc_eps=_EPS, sinkhorn_iters=20,
            norm_eps=_EPS, eps_outside_sqrt=True, use_pdl=True,
            preload_r=False, sinkhorn_at_end=True,
        )

    @cute.jit
    def __call__(self, residual: cute.Pointer, fn: cute.Pointer, scale: cute.Pointer,
                 base: cute.Pointer, norm: cute.Pointer, post: cute.Pointer,
                 comb: cute.Pointer, y: cute.Pointer, scratch: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        chunk_cap = Int32(_CHUNK_ROWS)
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


def compile_ernie55_mhc_pre_aot():
    """Fuse mapping, pre/post gates, Sinkhorn, contraction, and layer input RMSNorm."""
    return compile_program(
        _Pre(),
        name="ernie55_mhc_pre",
        operands=(
            Operand("residual", torch.bfloat16, "[rows,4,4096]"),
            Operand("fn", torch.float32, "[16384,24]"),
            Operand("scale", torch.float32, "[3]", align=4),
            Operand("base", torch.float32, "[24]", align=4),
            Operand("norm", torch.bfloat16, "[4096]"),
            Operand("post", torch.float32, "[rows,4]", "out"),
            Operand("comb", torch.float32, "[rows,4,4]", "out"),
            Operand("y", torch.bfloat16, "[rows,4096]", "out"),
            Operand("scratch", torch.float32, "[rows,64,25]", "scratch"),
        ),
        scalars=(Scalar("rows"),),
        key=(_H, _SPLITS, _EPS, 20, "ernie_v3_final", _CHUNK_ROWS),
        geometry={"hidden": _H, "eps_outside_sqrt": True, "eps": _EPS, "sinkhorn_iters": 20},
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
