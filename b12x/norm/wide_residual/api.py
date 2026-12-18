"""Public API for 3-stream Wide Residual CuTe DSL kernels."""

from __future__ import annotations

import torch

from b12x._lib.gating import has_cutlass_dsl
from b12x.preparation import Plan
from b12x.preparation.types import require_prepared

from . import _cute, reference
from ._preparation import Caps
from ._preparation import plan_wide_residual as plan
from ._tuning import WideResidualConfig, WideResidualQuery


def _validate_streams(streams: torch.Tensor, *, expected_streams: int, expected_hidden: int, device: torch.device) -> int:
    if streams.device != device:
        raise ValueError(f"streams device {streams.device} != plan device {device}")
    if streams.dtype != torch.bfloat16:
        raise TypeError(f"streams must be torch.bfloat16, got {streams.dtype}")
    if streams.ndim != 2 or int(streams.stride(1)) != 1:
        raise ValueError(f"streams must be rank-2 with unit inner stride, got {tuple(streams.shape)} {streams.stride()}")
    if int(streams.shape[1]) != expected_streams * expected_hidden:
        raise ValueError(
            f"streams width {streams.shape[1]} != streams * hidden_size ({expected_streams * expected_hidden})"
        )
    return int(streams.shape[0])


def _validate_logit(logit: torch.Tensor, *, name: str, expected_streams: int, expected_dtype: torch.dtype, device: torch.device) -> None:
    if logit.device != device or logit.dtype != expected_dtype or not logit.is_contiguous():
        raise ValueError(f"{name} must be contiguous {expected_dtype} on {device}")
    if tuple(logit.shape) != (expected_streams,):
        raise ValueError(f"{name} must have shape ({expected_streams},), got {tuple(logit.shape)}")


def _validate_weight(weight: torch.Tensor, *, name: str, expected_hidden: int, device: torch.device) -> None:
    if weight.device != device or weight.dtype != torch.bfloat16 or not weight.is_contiguous():
        raise ValueError(f"{name} must be contiguous bfloat16 on {device}")
    if tuple(weight.shape) != (expected_hidden,):
        raise ValueError(f"{name} must have shape ({expected_hidden},), got {tuple(weight.shape)}")


def _validate_read_outputs(
    *,
    rows: int,
    hidden: int,
    device: torch.device,
    out: torch.Tensor | None,
    q: torch.Tensor | None,
    scale_rows: torch.Tensor | None,
    scale_mma: torch.Tensor | None,
    store_normed: bool,
    quantize: bool,
    store_scale_rows: bool,
    store_scale_mma: bool,
    suffix: str = "",
) -> None:
    if store_normed:
        if out is None or out.device != device or out.dtype != torch.bfloat16 or out.ndim != 2 or int(out.stride(1)) != 1:
            raise ValueError(f"out{suffix} must be bfloat16 [rows, hidden] with unit inner stride")
        if tuple(out.shape) != (rows, hidden):
            raise ValueError(f"out{suffix} shape {tuple(out.shape)} != {(rows, hidden)}")
    elif out is not None:
        raise ValueError(f"out{suffix} passed for plan with store_normed{suffix}=False")

    if quantize:
        if q is None or q.device != device or q.dtype != torch.float8_e4m3fn or not q.is_contiguous():
            raise ValueError(f"q{suffix} must be contiguous float8_e4m3fn [rows, hidden]")
        if tuple(q.shape) != (rows, hidden):
            raise ValueError(f"q{suffix} shape {tuple(q.shape)} != {(rows, hidden)}")
        groups = hidden // 32
        if store_scale_rows:
            if (
                scale_rows is None
                or scale_rows.device != device
                or scale_rows.dtype not in (torch.uint8, torch.float8_e8m0fnu)
                or not scale_rows.is_contiguous()
                or tuple(scale_rows.shape) != (rows, groups)
            ):
                raise ValueError(f"scale_rows{suffix} must be contiguous uint8/e8m0 [{rows}, {groups}]")
        elif scale_rows is not None:
            raise ValueError(f"scale_rows{suffix} passed for plan with store_scale_rows{suffix}=False")
        if store_scale_mma:
            m_tiles = (rows + 127) // 128
            k_tiles = (groups + 3) // 4
            min_bytes = m_tiles * k_tiles * 512
            if (
                scale_mma is None
                or scale_mma.device != device
                or scale_mma.dtype not in (torch.uint8, torch.float8_e8m0fnu)
                or not scale_mma.is_contiguous()
                or scale_mma.ndim != 1
                or int(scale_mma.numel()) < min_bytes
            ):
                raise ValueError(f"scale_mma{suffix} must be contiguous 1D uint8/e8m0 with >= {min_bytes} bytes")
        elif scale_mma is not None:
            raise ValueError(f"scale_mma{suffix} passed for plan with store_scale_mma{suffix}=False")
    else:
        if q is not None or scale_rows is not None or scale_mma is not None:
            raise ValueError(f"quantized outputs passed for plan with quantize{suffix}=False")


def write(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    *,
    max_forget: float = 0.1,
    extra_update: torch.Tensor | None = None,
    out_streams: torch.Tensor | None = None,
    plan: Plan | None = None,
) -> torch.Tensor:
    """Update multi-stream residual state (`streams'[s] = ret_s * streams[s] + write_s * update`)."""
    if streams.ndim != 2:
        raise ValueError(f"streams must be rank-2 [T, S*D], got {tuple(streams.shape)}")
    hidden = int(update.shape[1])
    num_streams = int(streams.shape[1]) // hidden
    if out_streams is None:
        out_streams = torch.empty_like(streams)

    if plan is not None:
        state = require_prepared(plan, "norm.wide_residual", streams.device)
        q = state.query
        if q.operation != "write":
            raise ValueError(f"Plan operation is {q.operation!r}, expected 'write'")
        if bool(extra_update is not None) != q.has_extra_update:
            raise ValueError("extra_update presence must match planned has_extra_update")
        compiled = state.compiled
        logit_dtype = getattr(torch, q.logit_dtype)
        expected_streams, expected_hidden, device = q.streams, q.hidden_size, state.caps.device
    else:
        device = streams.device
        logit_dtype = write_logit.dtype
        expected_streams, expected_hidden = num_streams, hidden
        compiled = _cute.compile_write(
            streams=expected_streams,
            hidden_size=expected_hidden,
            logit_dtype=logit_dtype,
            has_extra_update=(extra_update is not None),
            device=device,
        )

    rows = _validate_streams(streams, expected_streams=expected_streams, expected_hidden=expected_hidden, device=device)
    _validate_streams(out_streams, expected_streams=expected_streams, expected_hidden=expected_hidden, device=device)
    if int(out_streams.shape[0]) != rows:
        raise ValueError("out_streams rows differ from streams")
    if (
        update.device != device
        or update.dtype != torch.bfloat16
        or tuple(update.shape) != (rows, expected_hidden)
        or int(update.stride(1)) != 1
    ):
        raise ValueError("update must be bfloat16 [rows, hidden] with unit inner stride")
    if extra_update is not None and (
        extra_update.device != device
        or extra_update.dtype != torch.bfloat16
        or tuple(extra_update.shape) != (rows, expected_hidden)
        or int(extra_update.stride(1)) != 1
    ):
        raise ValueError("extra_update must be bfloat16 [rows, hidden] with unit inner stride")
    _validate_logit(write_logit, name="write_logit", expected_streams=expected_streams, expected_dtype=logit_dtype, device=device)
    _validate_logit(retention_logit, name="retention_logit", expected_streams=expected_streams, expected_dtype=logit_dtype, device=device)

    _cute.run_write_compiled(
        compiled,
        streams=streams,
        update=update,
        extra_update=extra_update,
        write_logit=write_logit,
        retention_logit=retention_logit,
        new_streams=out_streams,
        max_forget=float(max_forget),
    )
    return out_streams


def read_norm(
    streams: torch.Tensor,
    read_logit: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    eps: float = 1e-5,
    out: torch.Tensor | None = None,
    q: torch.Tensor | None = None,
    scale_rows: torch.Tensor | None = None,
    scale_mma: torch.Tensor | None = None,
    read_logit2: torch.Tensor | None = None,
    norm_weight2: torch.Tensor | None = None,
    eps2: float | None = None,
    out2: torch.Tensor | None = None,
    q2: torch.Tensor | None = None,
    scale_rows2: torch.Tensor | None = None,
    scale_mma2: torch.Tensor | None = None,
    plan: Plan | None = None,
):
    """Fused 3-stream wide residual read + BF16 rounding + FP32 RMSNorm (+ optional dual-read / MXFP8 quant)."""
    dual_read = read_logit2 is not None
    if dual_read and norm_weight2 is None:
        raise ValueError("norm_weight2 is required when read_logit2 is provided")
    if not dual_read and any(x is not None for x in (norm_weight2, out2, q2, scale_rows2, scale_mma2)):
        raise ValueError("second-read tensors require read_logit2")

    hidden = int(norm_weight.shape[0])
    num_streams = int(streams.shape[1]) // hidden
    rows = int(streams.shape[0])

    if plan is not None:
        state = require_prepared(plan, "norm.wide_residual", streams.device)
        qry = state.query
        if qry.operation != "read_norm":
            raise ValueError(f"Plan operation is {qry.operation!r}, expected 'read_norm'")
        if dual_read != qry.dual_read:
            raise ValueError("dual_read presence must match plan")
        compiled = state.compiled
        logit_dtype = getattr(torch, qry.logit_dtype)
        expected_streams, expected_hidden, device = qry.streams, qry.hidden_size, state.caps.device
        store_normed, quantize, sr1, smma1 = qry.store_normed, qry.quantize, qry.store_scale_rows, qry.store_scale_mma
        store_normed2, quantize2, sr2, smma2 = qry.store_normed2, qry.quantize2, qry.store_scale_rows2, qry.store_scale_mma2
        if store_normed and out is None:
            out = torch.empty((rows, expected_hidden), dtype=torch.bfloat16, device=device)
        if dual_read and store_normed2 and out2 is None:
            out2 = torch.empty((rows, expected_hidden), dtype=torch.bfloat16, device=device)
    else:
        device = streams.device
        logit_dtype = read_logit.dtype
        expected_streams, expected_hidden = num_streams, hidden
        quantize = q is not None
        store_normed = (out is not None) or (not quantize)
        if store_normed and out is None:
            out = torch.empty((rows, expected_hidden), dtype=torch.bfloat16, device=device)
        sr1 = scale_rows is not None
        smma1 = scale_mma is not None
        quantize2 = q2 is not None
        store_normed2 = dual_read and ((out2 is not None) or (not quantize2))
        if store_normed2 and out2 is None:
            out2 = torch.empty((rows, expected_hidden), dtype=torch.bfloat16, device=device)
        sr2 = scale_rows2 is not None
        smma2 = scale_mma2 is not None
        compiled = _cute.compile_fused(
            streams=expected_streams,
            hidden_size=expected_hidden,
            logit_dtype=logit_dtype,
            do_write=False,
            has_extra_update=False,
            dual_read=dual_read,
            store_normed=store_normed,
            quantize=quantize,
            store_scale_rows=sr1,
            store_scale_mma=smma1,
            store_normed2=store_normed2,
            quantize2=quantize2,
            store_scale_rows2=sr2,
            store_scale_mma2=smma2,
            device=device,
        )

    _validate_streams(streams, expected_streams=expected_streams, expected_hidden=expected_hidden, device=device)
    _validate_logit(read_logit, name="read_logit", expected_streams=expected_streams, expected_dtype=logit_dtype, device=device)
    _validate_weight(norm_weight, name="norm_weight", expected_hidden=expected_hidden, device=device)
    _validate_read_outputs(
        rows=rows, hidden=expected_hidden, device=device,
        out=out, q=q, scale_rows=scale_rows, scale_mma=scale_mma,
        store_normed=store_normed, quantize=quantize, store_scale_rows=sr1, store_scale_mma=smma1,
    )
    if dual_read:
        assert read_logit2 is not None and norm_weight2 is not None
        _validate_logit(read_logit2, name="read_logit2", expected_streams=expected_streams, expected_dtype=logit_dtype, device=device)
        _validate_weight(norm_weight2, name="norm_weight2", expected_hidden=expected_hidden, device=device)
        _validate_read_outputs(
            rows=rows, hidden=expected_hidden, device=device,
            out=out2, q=q2, scale_rows=scale_rows2, scale_mma=scale_mma2,
            store_normed=store_normed2, quantize=quantize2, store_scale_rows=sr2, store_scale_mma=smma2,
            suffix="2",
        )

    _cute.run_fused_compiled(
        compiled,
        streams=streams,
        read_logit=read_logit,
        weight=norm_weight,
        out=out,
        q=q,
        scale_rows=scale_rows,
        scale_mma=scale_mma,
        eps=float(eps),
        read_logit2=read_logit2,
        weight2=norm_weight2,
        out2=out2,
        q2=q2,
        scale_rows2=scale_rows2,
        scale_mma2=scale_mma2,
        eps2=float(eps if eps2 is None else eps2),
    )
    if dual_read:
        return out, out2
    return out


def write_read_norm(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    read_logit: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    max_forget: float = 0.1,
    eps: float = 1e-5,
    extra_update: torch.Tensor | None = None,
    out_streams: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    q: torch.Tensor | None = None,
    scale_rows: torch.Tensor | None = None,
    scale_mma: torch.Tensor | None = None,
    read_logit2: torch.Tensor | None = None,
    norm_weight2: torch.Tensor | None = None,
    eps2: float | None = None,
    out2: torch.Tensor | None = None,
    q2: torch.Tensor | None = None,
    scale_rows2: torch.Tensor | None = None,
    scale_mma2: torch.Tensor | None = None,
    plan: Plan | None = None,
):
    """Fused boundary kernel: wide residual write (+ optional extra_update) + 1 or 2 read-RMSNorm (+ optional MXFP8)."""
    dual_read = read_logit2 is not None
    if dual_read and norm_weight2 is None:
        raise ValueError("norm_weight2 is required when read_logit2 is provided")
    if not dual_read and any(x is not None for x in (norm_weight2, out2, q2, scale_rows2, scale_mma2)):
        raise ValueError("second-read tensors require read_logit2")

    hidden = int(norm_weight.shape[0])
    num_streams = int(streams.shape[1]) // hidden
    rows = int(streams.shape[0])
    if out_streams is None:
        out_streams = torch.empty_like(streams)

    if plan is not None:
        state = require_prepared(plan, "norm.wide_residual", streams.device)
        qry = state.query
        if qry.operation != "write_read_norm":
            raise ValueError(f"Plan operation is {qry.operation!r}, expected 'write_read_norm'")
        if dual_read != qry.dual_read:
            raise ValueError("dual_read presence must match plan")
        if bool(extra_update is not None) != qry.has_extra_update:
            raise ValueError("extra_update presence must match plan")
        compiled = state.compiled
        logit_dtype = getattr(torch, qry.logit_dtype)
        expected_streams, expected_hidden, device = qry.streams, qry.hidden_size, state.caps.device
        store_normed, quantize, sr1, smma1 = qry.store_normed, qry.quantize, qry.store_scale_rows, qry.store_scale_mma
        store_normed2, quantize2, sr2, smma2 = qry.store_normed2, qry.quantize2, qry.store_scale_rows2, qry.store_scale_mma2
        if store_normed and out is None:
            out = torch.empty((rows, expected_hidden), dtype=torch.bfloat16, device=device)
        if dual_read and store_normed2 and out2 is None:
            out2 = torch.empty((rows, expected_hidden), dtype=torch.bfloat16, device=device)
    else:
        device = streams.device
        logit_dtype = read_logit.dtype
        expected_streams, expected_hidden = num_streams, hidden
        quantize = q is not None
        store_normed = (out is not None) or (not quantize)
        if store_normed and out is None:
            out = torch.empty((rows, expected_hidden), dtype=torch.bfloat16, device=device)
        sr1 = scale_rows is not None
        smma1 = scale_mma is not None
        quantize2 = q2 is not None
        store_normed2 = dual_read and ((out2 is not None) or (not quantize2))
        if store_normed2 and out2 is None:
            out2 = torch.empty((rows, expected_hidden), dtype=torch.bfloat16, device=device)
        sr2 = scale_rows2 is not None
        smma2 = scale_mma2 is not None
        compiled = _cute.compile_fused(
            streams=expected_streams,
            hidden_size=expected_hidden,
            logit_dtype=logit_dtype,
            do_write=True,
            has_extra_update=(extra_update is not None),
            dual_read=dual_read,
            store_normed=store_normed,
            quantize=quantize,
            store_scale_rows=sr1,
            store_scale_mma=smma1,
            store_normed2=store_normed2,
            quantize2=quantize2,
            store_scale_rows2=sr2,
            store_scale_mma2=smma2,
            device=device,
        )

    _validate_streams(streams, expected_streams=expected_streams, expected_hidden=expected_hidden, device=device)
    _validate_streams(out_streams, expected_streams=expected_streams, expected_hidden=expected_hidden, device=device)
    if int(out_streams.shape[0]) != rows:
        raise ValueError("out_streams rows differ from streams")
    if (
        update.device != device
        or update.dtype != torch.bfloat16
        or tuple(update.shape) != (rows, expected_hidden)
        or int(update.stride(1)) != 1
    ):
        raise ValueError("update must be bfloat16 [rows, hidden] with unit inner stride")
    if extra_update is not None and (
        extra_update.device != device
        or extra_update.dtype != torch.bfloat16
        or tuple(extra_update.shape) != (rows, expected_hidden)
        or int(extra_update.stride(1)) != 1
    ):
        raise ValueError("extra_update must be bfloat16 [rows, hidden] with unit inner stride")
    _validate_logit(write_logit, name="write_logit", expected_streams=expected_streams, expected_dtype=logit_dtype, device=device)
    _validate_logit(retention_logit, name="retention_logit", expected_streams=expected_streams, expected_dtype=logit_dtype, device=device)
    _validate_logit(read_logit, name="read_logit", expected_streams=expected_streams, expected_dtype=logit_dtype, device=device)
    _validate_weight(norm_weight, name="norm_weight", expected_hidden=expected_hidden, device=device)
    _validate_read_outputs(
        rows=rows, hidden=expected_hidden, device=device,
        out=out, q=q, scale_rows=scale_rows, scale_mma=scale_mma,
        store_normed=store_normed, quantize=quantize, store_scale_rows=sr1, store_scale_mma=smma1,
    )
    if dual_read:
        assert read_logit2 is not None and norm_weight2 is not None
        _validate_logit(read_logit2, name="read_logit2", expected_streams=expected_streams, expected_dtype=logit_dtype, device=device)
        _validate_weight(norm_weight2, name="norm_weight2", expected_hidden=expected_hidden, device=device)
        _validate_read_outputs(
            rows=rows, hidden=expected_hidden, device=device,
            out=out2, q=q2, scale_rows=scale_rows2, scale_mma=scale_mma2,
            store_normed=store_normed2, quantize=quantize2, store_scale_rows=sr2, store_scale_mma=smma2,
            suffix="2",
        )

    _cute.run_fused_compiled(
        compiled,
        streams=streams,
        read_logit=read_logit,
        weight=norm_weight,
        out=out,
        q=q,
        scale_rows=scale_rows,
        scale_mma=scale_mma,
        eps=float(eps),
        read_logit2=read_logit2,
        weight2=norm_weight2,
        out2=out2,
        q2=q2,
        scale_rows2=scale_rows2,
        scale_mma2=scale_mma2,
        eps2=float(eps if eps2 is None else eps2),
        update=update,
        extra_update=extra_update,
        write_logit=write_logit,
        retention_logit=retention_logit,
        new_streams=out_streams,
        max_forget=float(max_forget),
    )
    if dual_read:
        return out_streams, out, out2
    return out_streams, out


def is_supported(device=None) -> bool:
    del device
    return has_cutlass_dsl()


def clear_caches() -> None:
    _cute.clear_caches()


__all__ = [
    "Caps",
    "Plan",
    "WideResidualConfig",
    "WideResidualQuery",
    "plan",
    "read_norm",
    "write",
    "write_read_norm",
    "reference",
    "is_supported",
    "clear_caches",
]
