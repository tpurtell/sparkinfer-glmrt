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
    ErnieMhcPostPreU32PartialKernel,
    ErnieMhcPostPreV2PartialKernel,
    ErnieMhcPreFinalizeKernel,
    ErnieMhcPrePartialKernel,
)
from b12x.norm.mhc._head_cute import (
    MhcHeadKernel,
    MhcHeadSplitFinalizeKernel,
    MhcHeadSplitPartialKernel,
)

from ._common import Operand, Scalar, compile_program
from ._live_rows import with_live_rows


def _validate_live_rows(live_rows: object) -> bool:
    if not isinstance(live_rows, bool):
        raise ValueError(f"live_rows must be a bool, got {type(live_rows).__name__}")
    return live_rows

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
_HEAD_SINGLE_MAX_ROWS = 2752
_HEAD_LARGE_CHUNK_ROWS = 1376


def _make_finalize(
    *,
    threads: int = 288,
    overlap_sinkhorn: bool = True,
    prefetch_nw: bool = True,
    use_pdl: bool = True,
    early_part_sync: bool = True,
    drop_r_vecs: bool = False,
    early_nw: bool = False,
    evict_r_min_rows: int = -1,
    evict_y_min_rows: int = -1,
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
        early_part_sync=early_part_sync,
        drop_r_vecs=drop_r_vecs,
        early_nw=early_nw,
        evict_r_min_rows=evict_r_min_rows,
        evict_y_min_rows=evict_y_min_rows,
    )


class _Pre:
    def __init__(
        self,
        *,
        max_m_tiles: int = 11,
        fn_stages: int = 2,
        double_buf: bool = True,
        pre_pdl_fn: bool = True,
        finalize_threads: int = 288,
        overlap_sinkhorn: bool = True,
        prefetch_nw: bool = True,
        use_pdl: bool = True,
        chunk_rows: int = _PRE_CHUNK_ROWS,
        early_part_sync: bool = True,
        drop_r_vecs: bool = False,
        early_nw: bool = False,
        evict_r_min_rows: int = -1,
        evict_y_min_rows: int = -1,
    ):
        self.project = ErnieMhcPrePartialKernel(
            max_m_tiles=max_m_tiles,
            block_m=8,
            split_first=False,
            use_pdl=use_pdl,
            fn_stages=fn_stages,
            double_buf=double_buf,
            pre_pdl_fn=pre_pdl_fn,
        )
        self.finish = _make_finalize(
            threads=finalize_threads,
            overlap_sinkhorn=overlap_sinkhorn,
            prefetch_nw=prefetch_nw,
            use_pdl=use_pdl,
            early_part_sync=early_part_sync,
            drop_r_vecs=drop_r_vecs,
            early_nw=early_nw,
            evict_r_min_rows=evict_r_min_rows,
            evict_y_min_rows=evict_y_min_rows,
        )
        self.chunk_rows = int(chunk_rows)

    @cute.jit
    def _launch(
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
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if const_expr(self.chunk_rows <= 0):
            if const_expr(live_rows_ptr is None):
                self.project(residual, fn, scratch, rows, stream)
                self.finish(residual, scratch, scale, base, norm, post, comb, y, rows, stream)
            else:
                self.project._launch(
                    residual, fn, scratch, rows, stream,
                    live_rows_ptr=live_rows_ptr, total_rows=rows, row_offset=Int32(0),
                )
                self.finish._launch(
                    residual, scratch, scale, base, norm, post, comb, y, rows, stream,
                    live_rows_ptr=live_rows_ptr, total_rows=rows, row_offset=Int32(0),
                )
        else:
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
                if const_expr(live_rows_ptr is None):
                    self.project(r_ptr, fn, p_ptr, c_rows, stream)
                    self.finish(r_ptr, p_ptr, scale, base, norm, po_ptr, co_ptr, y_ptr, c_rows, stream)
                else:
                    self.project._launch(
                        r_ptr, fn, p_ptr, c_rows, stream,
                        live_rows_ptr=live_rows_ptr, total_rows=rows, row_offset=offset,
                    )
                    self.finish._launch(
                        r_ptr, p_ptr, scale, base, norm, po_ptr, co_ptr, y_ptr, c_rows, stream,
                        live_rows_ptr=live_rows_ptr, total_rows=rows, row_offset=offset,
                    )
                offset = offset + c_rows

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
        self._launch(residual, fn, scale, base, norm, post, comb, y, scratch, rows, stream)


class _PreLive:
    def __init__(self, inner: _Pre):
        self.inner = inner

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
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            residual, fn, scale, base, norm, post, comb, y, scratch, rows, stream,
            live_rows_ptr=live_rows_ptr,
        )


class _PostPre:
    def __init__(
        self,
        *,
        max_m_tiles: int = 8,
        fn_stages: int = 2,
        pre_pdl_fn: bool = True,
        evict_src_min_rows: int = 1535,
        prefetch_next: bool = False,
        u32_max_rows: int = 16,
        u32_max_m_tiles: int = 11,
        u32_fn_stages: int = 2,
        u32_pre_pdl_fn: bool = True,
        finalize_threads: int = 288,
        overlap_sinkhorn: bool = True,
        prefetch_nw: bool = True,
        use_pdl: bool = True,
        chunk_rows: int = _POST_PRE_CHUNK_ROWS,
        early_part_sync: bool = True,
        drop_r_vecs: bool = False,
        early_nw: bool = False,
        evict_r_min_rows: int = 1535,
        evict_y_min_rows: int = 1535,
    ):
        self.project = ErnieMhcPostPreV2PartialKernel(
            max_m_tiles=max_m_tiles,
            split_first=False,
            use_pdl=use_pdl,
            fn_stages=fn_stages,
            pre_pdl_fn=pre_pdl_fn,
            evict_src_min_rows=evict_src_min_rows,
            prefetch_next=prefetch_next,
        )
        self.u32_max_rows = int(u32_max_rows)
        self.project_u32 = (
            ErnieMhcPostPreU32PartialKernel(
                max_m_tiles=u32_max_m_tiles,
                split_first=False,
                use_pdl=use_pdl,
                fn_stages=u32_fn_stages,
                pre_pdl_fn=u32_pre_pdl_fn,
            )
            if self.u32_max_rows >= 0
            else None
        )
        self.finish = _make_finalize(
            threads=finalize_threads,
            overlap_sinkhorn=overlap_sinkhorn,
            prefetch_nw=prefetch_nw,
            use_pdl=use_pdl,
            early_part_sync=early_part_sync,
            drop_r_vecs=drop_r_vecs,
            early_nw=early_nw,
            evict_r_min_rows=evict_r_min_rows,
            evict_y_min_rows=evict_y_min_rows,
        )
        self.chunk_rows = int(chunk_rows)

    @cute.jit
    def _launch(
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
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if const_expr(self.chunk_rows <= 0):
            if const_expr(self.u32_max_rows >= 0):
                if rows <= Int32(self.u32_max_rows):
                    if const_expr(live_rows_ptr is None):
                        self.project_u32(
                            x, residual, prev_post, prev_comb, fn, scratch, residual_out, rows, stream
                        )
                    else:
                        self.project_u32._launch(
                            x, residual, prev_post, prev_comb, fn, scratch, residual_out, rows, stream,
                            live_rows_ptr=live_rows_ptr, total_rows=rows, row_offset=Int32(0),
                        )
                else:
                    if const_expr(live_rows_ptr is None):
                        self.project(
                            x, residual, prev_post, prev_comb, fn, scratch, residual_out, rows, stream
                        )
                    else:
                        self.project._launch(
                            x, residual, prev_post, prev_comb, fn, scratch, residual_out, rows, stream,
                            live_rows_ptr=live_rows_ptr, total_rows=rows, row_offset=Int32(0),
                        )
            else:
                if const_expr(live_rows_ptr is None):
                    self.project(
                        x, residual, prev_post, prev_comb, fn, scratch, residual_out, rows, stream
                    )
                else:
                    self.project._launch(
                        x, residual, prev_post, prev_comb, fn, scratch, residual_out, rows, stream,
                        live_rows_ptr=live_rows_ptr, total_rows=rows, row_offset=Int32(0),
                    )
            if const_expr(live_rows_ptr is None):
                self.finish(residual_out, scratch, scale, base, norm, post, comb, y, rows, stream)
            else:
                self.finish._launch(
                    residual_out, scratch, scale, base, norm, post, comb, y, rows, stream,
                    live_rows_ptr=live_rows_ptr, total_rows=rows, row_offset=Int32(0),
                )
        else:
            chunk_cap = Int32(self.chunk_rows)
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
                if const_expr(self.u32_max_rows >= 0):
                    if c_rows <= Int32(self.u32_max_rows):
                        if const_expr(live_rows_ptr is None):
                            self.project_u32(
                                x_ptr, r_ptr, pp_ptr, pc_ptr, fn, p_ptr, ro_ptr, c_rows, stream
                            )
                        else:
                            self.project_u32._launch(
                                x_ptr, r_ptr, pp_ptr, pc_ptr, fn, p_ptr, ro_ptr, c_rows, stream,
                                live_rows_ptr=live_rows_ptr, total_rows=rows, row_offset=offset,
                            )
                    else:
                        if const_expr(live_rows_ptr is None):
                            self.project(
                                x_ptr, r_ptr, pp_ptr, pc_ptr, fn, p_ptr, ro_ptr, c_rows, stream
                            )
                        else:
                            self.project._launch(
                                x_ptr, r_ptr, pp_ptr, pc_ptr, fn, p_ptr, ro_ptr, c_rows, stream,
                                live_rows_ptr=live_rows_ptr, total_rows=rows, row_offset=offset,
                            )
                else:
                    if const_expr(live_rows_ptr is None):
                        self.project(
                            x_ptr, r_ptr, pp_ptr, pc_ptr, fn, p_ptr, ro_ptr, c_rows, stream
                        )
                    else:
                        self.project._launch(
                            x_ptr, r_ptr, pp_ptr, pc_ptr, fn, p_ptr, ro_ptr, c_rows, stream,
                            live_rows_ptr=live_rows_ptr, total_rows=rows, row_offset=offset,
                        )
                if const_expr(live_rows_ptr is None):
                    self.finish(ro_ptr, p_ptr, scale, base, norm, po_ptr, co_ptr, y_ptr, c_rows, stream)
                else:
                    self.finish._launch(
                        ro_ptr, p_ptr, scale, base, norm, po_ptr, co_ptr, y_ptr, c_rows, stream,
                        live_rows_ptr=live_rows_ptr, total_rows=rows, row_offset=offset,
                    )
                offset = offset + c_rows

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
        self._launch(
            x, residual, prev_post, prev_comb, fn, scale, base, norm,
            residual_out, post, comb, y, scratch, rows, stream,
        )


class _PostPreLive:
    def __init__(self, inner: _PostPre):
        self.inner = inner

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
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            x, residual, prev_post, prev_comb, fn, scale, base, norm,
            residual_out, post, comb, y, scratch, rows, stream,
            live_rows_ptr=live_rows_ptr,
        )


class _HeadSplit:
    def __init__(
        self,
        *,
        max_m_tiles: int = 8,
        split_first: bool = False,
        use_pdl: bool = True,
        wait_pdl: bool = True,
        double_buf: bool = True,
        finalize_threads: int = 512,
        finalize_vec_elems: int = 8,
        preload_r: bool = True,
        evict_out_min_rows: int = 1535,
        evict_r_min_rows: int = 1535,
        chunk_rows: int = _HEAD_SINGLE_MAX_ROWS,
        large_chunk_rows: int = _HEAD_LARGE_CHUNK_ROWS,
    ):
        if use_pdl and not wait_pdl:
            raise ValueError("use_pdl=True requires wait_pdl=True in _HeadSplit")
        self.partial = MhcHeadSplitPartialKernel(
            hidden_size=_H,
            fn_col_major=True,
            max_m_tiles=max_m_tiles,
            split_first=split_first,
            use_pdl=use_pdl,
            wait_pdl=wait_pdl,
            double_buf=double_buf,
        )
        self.finish = MhcHeadSplitFinalizeKernel(
            hidden_size=_H,
            rms_eps=_EPS,
            hc_eps=_EPS,
            norm_eps=_EPS,
            store_collapsed=True,
            threads=finalize_threads,
            vec_elems=finalize_vec_elems,
            use_pdl=use_pdl,
            preload_r=preload_r,
            evict_out_min_rows=evict_out_min_rows,
            evict_r_min_rows=evict_r_min_rows,
        )
        self.chunk_rows = int(chunk_rows)
        self.large_chunk_rows = int(large_chunk_rows)

    @cute.jit
    def _launch(
        self,
        residual: cute.Pointer,
        fn: cute.Pointer,
        scale: cute.Pointer,
        base: cute.Pointer,
        norm: cute.Pointer,
        collapsed: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if const_expr(self.chunk_rows <= 0):
            if const_expr(live_rows_ptr is None):
                self.partial(residual, fn, out, rows, stream)
                self.finish(residual, scale, base, norm, collapsed, out, rows, rows, stream)
            else:
                self.partial._launch(
                    residual, fn, out, rows, stream,
                    live_rows_ptr=live_rows_ptr, total_rows=rows, row_offset=Int32(0),
                )
                self.finish._launch(
                    residual, scale, base, norm, collapsed, out, rows, rows, stream,
                    live_rows_ptr=live_rows_ptr, row_offset=Int32(0),
                )
        elif rows <= Int32(self.chunk_rows):
            if const_expr(live_rows_ptr is None):
                self.partial(residual, fn, out, rows, stream)
                self.finish(residual, scale, base, norm, collapsed, out, rows, rows, stream)
            else:
                self.partial._launch(
                    residual, fn, out, rows, stream,
                    live_rows_ptr=live_rows_ptr, total_rows=rows, row_offset=Int32(0),
                )
                self.finish._launch(
                    residual, scale, base, norm, collapsed, out, rows, rows, stream,
                    live_rows_ptr=live_rows_ptr, row_offset=Int32(0),
                )
        else:
            chunk_cap = Int32(
                self.large_chunk_rows if self.large_chunk_rows > 0 else self.chunk_rows
            )
            offset = Int32(0)
            while offset < rows:
                rem = rows - offset
                c_rows = chunk_cap if rem > chunk_cap else rem
                off64 = Int64(offset)
                r_ptr = residual + off64 * Int64(4 * _H)
                c_ptr = collapsed + off64 * Int64(_H)
                o_ptr = out + off64 * Int64(_H)
                if const_expr(live_rows_ptr is None):
                    self.partial(r_ptr, fn, o_ptr, c_rows, stream)
                    self.finish(r_ptr, scale, base, norm, c_ptr, o_ptr, c_rows, rows, stream)
                else:
                    self.partial._launch(
                        r_ptr, fn, o_ptr, c_rows, stream,
                        live_rows_ptr=live_rows_ptr, total_rows=rows, row_offset=offset,
                    )
                    self.finish._launch(
                        r_ptr, scale, base, norm, c_ptr, o_ptr, c_rows, rows, stream,
                        live_rows_ptr=live_rows_ptr, row_offset=offset,
                    )
                offset = offset + c_rows

    @cute.jit
    def __call__(
        self,
        residual: cute.Pointer,
        fn: cute.Pointer,
        scale: cute.Pointer,
        base: cute.Pointer,
        norm: cute.Pointer,
        collapsed: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(residual, fn, scale, base, norm, collapsed, out, rows, stream)


class _HeadSplitLive:
    def __init__(self, inner: _HeadSplit):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        residual: cute.Pointer,
        fn: cute.Pointer,
        scale: cute.Pointer,
        base: cute.Pointer,
        norm: cute.Pointer,
        collapsed: cute.Pointer,
        out: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            residual, fn, scale, base, norm, collapsed, out, rows, stream,
            live_rows_ptr=live_rows_ptr,
        )


class _HeadSingleLive:
    def __init__(self, inner: MhcHeadKernel):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        residual: cute.Pointer,
        fn: cute.Pointer,
        scale: cute.Pointer,
        base: cute.Pointer,
        norm: cute.Pointer,
        collapsed: cute.Pointer,
        out: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.inner(
            residual, fn, scale, base, norm, collapsed, out, rows, stream,
            live_rows_ptr=live_rows_ptr,
        )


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


def compile_ernie55_mhc_pre_aot(*, live_rows: bool = False, **opts):
    """Fuse mapping, pre/post gates, Sinkhorn, contraction, and layer input RMSNorm.

    PDL contract (``use_pdl=True`` default): static weight matrix ``fn`` may be
    prefetched ahead of ``griddepcontrol_wait()`` and must be static/ready before
    the preceding PDL-enabled launch; dynamic activation operands (``residual``)
    are accessed strictly after ``griddepcontrol_wait()``.
    """
    _validate_live_rows(live_rows)
    key_opts = tuple(sorted(opts.items()))
    inner = _Pre(**opts)
    launch = _PreLive(inner) if live_rows else inner
    operands = with_live_rows((
        Operand("residual", torch.bfloat16, "[rows,4,4096]"),
        *_STREAM_OPERANDS,
        *_RESULT_OPERANDS,
    ), live_rows)
    return compile_program(
        launch,
        name="ernie55_mhc_pre",
        operands=operands,
        scalars=(Scalar("rows"),),
        key=(_H, _SPLITS, _EPS, 20, "ernie_pre_final_v3", _PRE_CHUNK_ROWS, key_opts)
        + (("live_rows",) if live_rows else ()),
        geometry={
            "hidden": _H, "eps_outside_sqrt": True, "eps": _EPS, "sinkhorn_iters": 20,
            **({"live_rows": True} if live_rows else {}),
        },
        scratch={"scratch": lambda rows: rows * _SPLITS * 25 * 4},
        doc=__doc__,
    )


def compile_ernie55_mhc_post_pre_aot(*, live_rows: bool = False, **opts):
    """Stream update (post * x + comb^T residual) fused with the next site's pre.

    PDL contract (``use_pdl=True`` default): static weight matrix ``fn`` may be
    prefetched ahead of ``griddepcontrol_wait()`` and must be static/ready before
    the preceding PDL-enabled launch; dynamic operands (``x``, ``residual``,
    ``prev_post``, ``prev_comb``) are read strictly after ``griddepcontrol_wait()``.
    """
    _validate_live_rows(live_rows)
    key_opts = tuple(sorted(opts.items()))
    inner = _PostPre(**opts)
    launch = _PostPreLive(inner) if live_rows else inner
    operands = with_live_rows((
        Operand("x", torch.bfloat16, "[rows,4096]"),
        Operand("residual", torch.bfloat16, "[rows,4,4096]"),
        Operand("prev_post", torch.float32, "[rows,4]", align=4),
        Operand("prev_comb", torch.float32, "[rows,4,4]", align=4),
        *_STREAM_OPERANDS,
        Operand("residual_out", torch.bfloat16, "[rows,4,4096]", "out"),
        *_RESULT_OPERANDS,
    ), live_rows)
    return compile_program(
        launch,
        name="ernie55_mhc_post_pre",
        operands=operands,
        scalars=(Scalar("rows"),),
        key=(_H, _SPLITS, _EPS, 20, "ernie_post_pre_final_v3", _POST_PRE_CHUNK_ROWS, key_opts)
        + (("live_rows",) if live_rows else ()),
        geometry={
            "hidden": _H, "eps_outside_sqrt": True, "eps": _EPS, "sinkhorn_iters": 20,
            **({"live_rows": True} if live_rows else {}),
        },
        scratch={"scratch": lambda rows: rows * _SPLITS * 25 * 4},
        doc=__doc__,
    )


_HEAD_SPLIT_OPTS = frozenset(
    {
        "max_m_tiles",
        "split_first",
        "wait_pdl",
        "double_buf",
        "finalize_threads",
        "finalize_vec_elems",
        "preload_r",
        "evict_out_min_rows",
        "evict_r_min_rows",
        "chunk_rows",
        "large_chunk_rows",
    }
)
_HEAD_SINGLE_OPTS = frozenset({"threads", "vec_elems", "cache_r", "coalesced_fn"})


def compile_ernie55_mhc_head_aot(
    *,
    mode: str = "split",
    use_pdl: bool | None = None,
    live_rows: bool = False,
    **opts,
):
    """Collapse with eps inside the projection RMS and apply the terminal RMSNorm.

    PDL contract (``use_pdl=True`` default for ``mode='split'``): static weight
    matrix ``fn`` is prefetched ahead of ``griddepcontrol_wait()`` and must be
    static/ready before the preceding PDL-enabled launch; dynamic activation
    ``residual`` is loaded strictly after ``griddepcontrol_wait()``.
    """
    _validate_live_rows(live_rows)
    resolved_pdl = (mode == "split") if use_pdl is None else bool(use_pdl)
    if mode == "split":
        unsupported = set(opts) - _HEAD_SPLIT_OPTS
        if unsupported:
            raise ValueError(
                f"Unsupported options for mode='split': {sorted(unsupported)}"
            )
        inner = _HeadSplit(use_pdl=resolved_pdl, **opts)
        kernel = _HeadSplitLive(inner) if live_rows else inner
        threads, vec_elems, cache_r, coalesced_fn = 256, 2, True, True
        key_opts = tuple(sorted(opts.items()))
    elif mode == "single":
        unsupported = set(opts) - _HEAD_SINGLE_OPTS
        if unsupported:
            raise ValueError(
                f"Unsupported options for mode='single': {sorted(unsupported)}"
            )
        threads = int(opts.get("threads", 256))
        vec_elems = int(opts.get("vec_elems", 2))
        cache_r = bool(opts.get("cache_r", True))
        coalesced_fn = bool(opts.get("coalesced_fn", True))
        inner = MhcHeadKernel(
            hidden_size=_H,
            rms_eps=_EPS,
            hc_eps=_EPS,
            norm_eps=_EPS,
            store_collapsed=True,
            fn_col_major=True,
            threads=threads,
            vec_elems=vec_elems,
            use_pdl=resolved_pdl,
            cache_r=cache_r,
            coalesced_fn=coalesced_fn,
        )
        kernel = _HeadSingleLive(inner) if live_rows else inner
        key_opts = ()
    else:
        raise ValueError(f"Unknown head mode: {mode!r}")
    operands = with_live_rows((
        Operand("residual", torch.bfloat16, "[rows,4,4096]"),
        Operand("fn", torch.float32, "[16384,4]"),
        Operand("scale", torch.float32, "[1]", align=4),
        Operand("base", torch.float32, "[4]", align=4),
        Operand("norm", torch.bfloat16, "[4096]"),
        Operand("collapsed", torch.bfloat16, "[rows,4096]", "out"),
        Operand("out", torch.bfloat16, "[rows,4096]", "out"),
    ), live_rows)
    return compile_program(
        kernel,
        name="ernie55_mhc_head",
        operands=operands,
        scalars=(Scalar("rows"),),
        key=(_H, _EPS, "ernie_head_final_v3", mode, threads, vec_elems, resolved_pdl, cache_r, coalesced_fn, key_opts)
        + (("live_rows",) if live_rows else ()),
        geometry={
            "hidden": _H, "eps_outside_sqrt": False, "eps": _EPS,
            **({"live_rows": True} if live_rows else {}),
        },
        doc=__doc__,
    )
