"""ERNIE 5.5 Flash pre, fused post + pre, and terminal mHC AOTs.

The checkpoint stores the F32 projection matrices as [4H, mixes]. The
programs read that storage directly. For pre and post_pre, place the three
one-element alphas consecutively (pre, post, res) in the weight arena. Scratch
is shared across layer calls on a stream. Post uses
compile_dsv4_mhc_post_aot(FLASH).

``compile_ernie55_mhc_post_pre_aot`` fuses ``mhc_post`` and ``mhc_pre`` in one
launch pair while preserving exact FP32 FMA order and BF16 rounding boundaries,
matching ``mhc_post`` followed by ``mhc_pre`` bit-for-bit across all row counts.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64, const_expr

from b12x.norm.mhc._ernie_kernels import (
    ErnieMhcPostPreStepKernel,
    ErnieMhcPostPreV2PartialKernel,
    ErnieMhcPreFinalizeKernel,
    ErnieMhcPrePartialKernel,
    ErnieMhcPreStepKernel,
)
from b12x.norm.mhc._head_cute import MhcHeadKernel

from ._common import Operand, Scalar, compile_program

__all__ = [
    "compile_ernie55_mhc_head_aot",
    "compile_ernie55_mhc_post_pre_aot",
    "compile_ernie55_mhc_pre_aot",
]

_H = 4096
_SPLITS = 64
_EPS = 1.0e-6
_PRE_CHUNK_ROWS = 2048
_POST_PRE_CHUNK_ROWS = 2048


def _make_finalize(
    *,
    threads: int = 288,
    overlap_sinkhorn: bool = True,
    prefetch_nw: bool = True,
    use_pdl: bool = True,
) -> ErnieMhcPreFinalizeKernel:
    return ErnieMhcPreFinalizeKernel(
        threads=threads,
        rms_eps=_EPS,
        hc_eps=_EPS,
        sinkhorn_iters=20,
        norm_eps=_EPS,
        eps_outside_sqrt=True,
        use_pdl=use_pdl,
        preload_r=False,
        sinkhorn_at_end=True,
        overlap_sinkhorn=overlap_sinkhorn,
        prefetch_nw=prefetch_nw,
    )


class _Pre:
    def __init__(
        self,
        *,
        max_m_tiles: int = 11,
        fn_stages: int = 2,
        double_buf: bool = True,
        finalize_threads: int = 288,
        overlap_sinkhorn: bool = True,
        prefetch_nw: bool = True,
        use_pdl: bool = True,
        chunk_rows: int = _PRE_CHUNK_ROWS,
        single_rows: int = 0,
        pipeline_rows: int = 0,
        step_rows: int = 1024,
        step_m_tiles: int = 5,
    ):
        self.project = ErnieMhcPrePartialKernel(
            max_m_tiles=max_m_tiles,
            block_m=8,
            split_first=False,
            use_pdl=use_pdl,
            fn_stages=fn_stages,
            double_buf=double_buf,
        )
        # Launches of more than ``pipeline_rows`` rows run as chunks of ``step_rows`` with each
        # chunk's finalizer in one launch with the next chunk's projection (0: never).
        self.pipeline_rows = int(pipeline_rows)
        self.step_rows = int(step_rows)
        if self.pipeline_rows:
            if not use_pdl or self.step_rows <= 0 or self.pipeline_rows < self.step_rows:
                raise ValueError("pipelined chunks need PDL and 0 < step_rows <= pipeline_rows")
            self.step = ErnieMhcPreStepKernel(
                ErnieMhcPrePartialKernel(
                    max_m_tiles=step_m_tiles, block_m=8, split_first=False, use_pdl=True,
                    fn_stages=fn_stages, double_buf=double_buf,
                ),
                _make_finalize(threads=256, overlap_sinkhorn=False, prefetch_nw=prefetch_nw),
            )
        self.finish = _make_finalize(
            threads=finalize_threads,
            overlap_sinkhorn=overlap_sinkhorn,
            prefetch_nw=prefetch_nw,
            use_pdl=use_pdl,
        )
        self.chunk_rows = int(chunk_rows)
        # Launches of at most ``single_rows`` rows are one launch pair; longer ones are cut
        # into chunks of ``chunk_rows``.
        self.single_rows = int(single_rows)

    @cute.jit
    def __call__(
        self,
        residual: cute.Pointer,
        fn: cute.Pointer,
        scale: cute.Pointer,
        base: cute.Pointer,
        norm: cute.Pointer,
        post: cute.Pointer,
        comb: cute.Pointer,
        y: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        piped = False
        if const_expr(self.pipeline_rows > 0):
            piped = rows > Int32(self.pipeline_rows)
        if piped:
            if const_expr(self.pipeline_rows > 0):
                step_cap = Int32(self.step_rows)
                self.project(residual, fn, scratch, step_cap, stream)
                done = Int32(0)
                done_rows = step_cap
                offset = step_cap
                while offset < rows:
                    rem = rows - offset
                    c_rows = step_cap if rem > step_cap else rem
                    done64 = Int64(done)
                    off64 = Int64(offset)
                    self.step(
                        residual + done64 * Int64(4 * _H),
                        scratch + done64 * Int64(_SPLITS * 25),
                        scale,
                        base,
                        norm,
                        post + done64 * Int64(4),
                        comb + done64 * Int64(16),
                        y + done64 * Int64(_H),
                        done_rows,
                        residual + off64 * Int64(4 * _H),
                        fn,
                        scratch + off64 * Int64(_SPLITS * 25),
                        c_rows,
                        stream,
                    )
                    done = offset
                    done_rows = c_rows
                    offset = offset + c_rows
                done64 = Int64(done)
                self.finish(
                    residual + done64 * Int64(4 * _H),
                    scratch + done64 * Int64(_SPLITS * 25),
                    scale,
                    base,
                    norm,
                    post + done64 * Int64(4),
                    comb + done64 * Int64(16),
                    y + done64 * Int64(_H),
                    done_rows,
                    stream,
                )
        elif const_expr(self.chunk_rows <= 0):
            self.project(residual, fn, scratch, rows, stream)
            self.finish(residual, scratch, scale, base, norm, post, comb, y, rows, stream)
        else:
            chunk_cap = Int32(self.chunk_rows)
            if const_expr(self.single_rows > self.chunk_rows):
                if rows <= Int32(self.single_rows):
                    chunk_cap = rows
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
    def __init__(
        self,
        *,
        max_m_tiles: int = 8,
        fn_stages: int = 2,
        finalize_threads: int = 288,
        overlap_sinkhorn: bool = True,
        prefetch_nw: bool = True,
        use_pdl: bool = True,
        chunk_rows: int = _POST_PRE_CHUNK_ROWS,
        single_rows: int = 0,
        short_rows: int = 0,
        pipeline_rows: int = 0,
        step_rows: int = 1024,
        step_m_tiles: int = 4,
    ):
        self.pipeline_rows = int(pipeline_rows)
        self.step_rows = int(step_rows)
        if self.pipeline_rows:
            if not use_pdl or self.step_rows <= 0 or self.pipeline_rows < self.step_rows:
                raise ValueError("pipelined chunks need PDL and 0 < step_rows <= pipeline_rows")
            self.step = ErnieMhcPostPreStepKernel(
                ErnieMhcPostPreV2PartialKernel(
                    max_m_tiles=step_m_tiles, split_first=False, use_pdl=True, fn_stages=fn_stages,
                ),
                _make_finalize(threads=256, overlap_sinkhorn=False, prefetch_nw=prefetch_nw),
            )
        self.project = ErnieMhcPostPreV2PartialKernel(
            max_m_tiles=max_m_tiles,
            split_first=False,
            use_pdl=use_pdl,
            fn_stages=fn_stages,
        )
        # Launches of 9..``short_rows`` rows give every 8 rows their own CTA per column split.
        self.short_rows = int(short_rows)
        if self.short_rows:
            if self.short_rows <= 8 or self.short_rows % 8 != 0:
                raise ValueError(f"short_rows must be a multiple of 8 above 8, got {self.short_rows}")
            self.project_short = ErnieMhcPostPreV2PartialKernel(
                max_m_tiles=self.short_rows // 8,
                split_first=False,
                use_pdl=use_pdl,
                fn_stages=fn_stages,
                tile_rows=8,
            )
        self.finish = _make_finalize(
            threads=finalize_threads,
            overlap_sinkhorn=overlap_sinkhorn,
            prefetch_nw=prefetch_nw,
            use_pdl=use_pdl,
        )
        self.chunk_rows = int(chunk_rows)
        # Launches of at most ``single_rows`` rows are one launch pair; longer ones are cut
        # into chunks of ``chunk_rows``.
        self.single_rows = int(single_rows)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        residual: cute.Pointer,
        prev_post: cute.Pointer,
        prev_comb: cute.Pointer,
        fn: cute.Pointer,
        scale: cute.Pointer,
        base: cute.Pointer,
        norm: cute.Pointer,
        residual_out: cute.Pointer,
        post: cute.Pointer,
        comb: cute.Pointer,
        y: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        short = False
        if const_expr(self.short_rows > 0):
            short = rows > Int32(8) and rows <= Int32(self.short_rows)
        piped = False
        if const_expr(self.pipeline_rows > 0):
            piped = rows > Int32(self.pipeline_rows)
        if short:
            if const_expr(self.short_rows > 0):
                self.project_short(
                    x, residual, prev_post, prev_comb, fn, scratch, residual_out, rows, stream
                )
                self.finish(residual_out, scratch, scale, base, norm, post, comb, y, rows, stream)
        elif piped:
            if const_expr(self.pipeline_rows > 0):
                step_cap = Int32(self.step_rows)
                self.project(
                    x, residual, prev_post, prev_comb, fn, scratch, residual_out, step_cap, stream
                )
                done = Int32(0)
                done_rows = step_cap
                offset = step_cap
                while offset < rows:
                    rem = rows - offset
                    c_rows = step_cap if rem > step_cap else rem
                    done64 = Int64(done)
                    off64 = Int64(offset)
                    self.step(
                        residual_out + done64 * Int64(4 * _H),
                        scratch + done64 * Int64(_SPLITS * 25),
                        scale,
                        base,
                        norm,
                        post + done64 * Int64(4),
                        comb + done64 * Int64(16),
                        y + done64 * Int64(_H),
                        done_rows,
                        x + off64 * Int64(_H),
                        residual + off64 * Int64(4 * _H),
                        prev_post + off64 * Int64(4),
                        prev_comb + off64 * Int64(16),
                        fn,
                        scratch + off64 * Int64(_SPLITS * 25),
                        residual_out + off64 * Int64(4 * _H),
                        c_rows,
                        stream,
                    )
                    done = offset
                    done_rows = c_rows
                    offset = offset + c_rows
                done64 = Int64(done)
                self.finish(
                    residual_out + done64 * Int64(4 * _H),
                    scratch + done64 * Int64(_SPLITS * 25),
                    scale,
                    base,
                    norm,
                    post + done64 * Int64(4),
                    comb + done64 * Int64(16),
                    y + done64 * Int64(_H),
                    done_rows,
                    stream,
                )
        elif const_expr(self.chunk_rows <= 0):
            self.project(
                x, residual, prev_post, prev_comb, fn, scratch, residual_out, rows, stream
            )
            self.finish(residual_out, scratch, scale, base, norm, post, comb, y, rows, stream)
        else:
            chunk_cap = Int32(self.chunk_rows)
            if const_expr(self.single_rows > self.chunk_rows):
                if rows <= Int32(self.single_rows):
                    chunk_cap = rows
            offset = Int32(0)
            while offset < rows:
                rem = rows - offset
                c_rows = chunk_cap if rem > chunk_cap else rem
                off64 = Int64(offset)
                x_ptr = x + off64 * Int64(_H)
                r_ptr = residual + off64 * Int64(4 * _H)
                pp_ptr = prev_post + off64 * Int64(4)
                pc_ptr = prev_comb + off64 * Int64(16)
                ro_ptr = residual_out + off64 * Int64(4 * _H)
                p_ptr = scratch + off64 * Int64(_SPLITS * 25)
                po_ptr = post + off64 * Int64(4)
                co_ptr = comb + off64 * Int64(16)
                y_ptr = y + off64 * Int64(_H)
                self.project(
                    x_ptr, r_ptr, pp_ptr, pc_ptr, fn, p_ptr, ro_ptr, c_rows, stream
                )
                self.finish(ro_ptr, p_ptr, scale, base, norm, po_ptr, co_ptr, y_ptr, c_rows, stream)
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


def compile_ernie55_mhc_pre_aot(**opts):
    """Fuse mapping, pre/post gates, Sinkhorn, contraction, and layer input RMSNorm."""
    key_opts = tuple(sorted(opts.items()))
    return compile_program(
        _Pre(**opts),
        name="ernie55_mhc_pre",
        operands=(
            Operand("residual", torch.bfloat16, "[rows,4,4096]"),
            *_STREAM_OPERANDS,
            *_RESULT_OPERANDS,
        ),
        scalars=(Scalar("rows"),),
        key=(_H, _SPLITS, _EPS, 20, "ernie_r2_pre", _PRE_CHUNK_ROWS, key_opts),
        geometry={"hidden": _H, "eps_outside_sqrt": True, "eps": _EPS, "sinkhorn_iters": 20},
        scratch={"scratch": lambda rows: rows * _SPLITS * 25 * 4},
        doc=__doc__,
    )


def compile_ernie55_mhc_post_pre_aot(**opts):
    """Stream update (post * x + comb^T residual) fused with the next site's pre."""
    key_opts = tuple(sorted(opts.items()))
    return compile_program(
        _PostPre(**opts),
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
        key=(_H, _SPLITS, _EPS, 20, "ernie_r2_post_pre", _POST_PRE_CHUNK_ROWS, key_opts),
        geometry={"hidden": _H, "eps_outside_sqrt": True, "eps": _EPS, "sinkhorn_iters": 20},
        scratch={"scratch": lambda rows: rows * _SPLITS * 25 * 4},
        doc=__doc__,
    )


def compile_ernie55_mhc_head_aot(
    *,
    threads: int = 256,
    vec_elems: int = 2,
    use_pdl: bool = False,
    cache_r: bool = True,
    coalesced_fn: bool = True,
):
    """Collapse with eps inside the projection RMS and apply the terminal RMSNorm."""
    kernel = MhcHeadKernel(
        hidden_size=_H,
        rms_eps=_EPS,
        hc_eps=_EPS,
        norm_eps=_EPS,
        store_collapsed=True,
        fn_col_major=True,
        threads=threads,
        vec_elems=vec_elems,
        use_pdl=use_pdl,
        cache_r=cache_r,
        coalesced_fn=coalesced_fn,
    )
    return compile_program(
        kernel,
        name="ernie55_mhc_head",
        operands=(
            Operand("residual", torch.bfloat16, "[rows,4,4096]"),
            Operand("fn", torch.float32, "[16384,4]"),
            Operand("scale", torch.float32, "[1]", align=4),
            Operand("base", torch.float32, "[4]", align=4),
            Operand("norm", torch.bfloat16, "[4096]"),
            Operand("collapsed", torch.bfloat16, "[rows,4096]", "out"),
            Operand("out", torch.bfloat16, "[rows,4096]", "out"),
        ),
        scalars=(Scalar("rows"),),
        key=(_H, _EPS, "ernie_head_r2_v2", threads, vec_elems, use_pdl, cache_r, coalesced_fn),
        geometry={"hidden": _H, "eps_outside_sqrt": False, "eps": _EPS},
        doc=__doc__,
    )
