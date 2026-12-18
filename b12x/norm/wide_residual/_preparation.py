"""Prepared plan lowering and execution state for 3-stream Wide Residual."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import torch

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compile_pool import CompileJob
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan

from ._tuning import TUNING, WideResidualConfig, WideResidualQuery


def _resolve_device(device: torch.device | str) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


@dataclass(frozen=True, kw_only=True)
class Caps:
    """Static geometry and dtype contract for a Wide Residual plan.

    Contains ONLY static model geometry and dtype — never live token counts.
    """

    device: torch.device | str
    hidden_size: int
    streams: int = 3
    dtype: torch.dtype = torch.bfloat16
    logit_dtype: torch.dtype = torch.float32

    def __post_init__(self) -> None:
        dev = _resolve_device(self.device)
        object.__setattr__(self, "device", dev)
        if dev.type != "cuda":
            raise ValueError("wide_residual requires a CUDA device")
        if int(self.hidden_size) <= 0:
            raise ValueError(f"hidden_size must be positive, got {self.hidden_size}")
        if int(self.streams) <= 0:
            raise ValueError(f"streams must be positive, got {self.streams}")
        if self.dtype != torch.bfloat16:
            raise TypeError(f"wide_residual requires torch.bfloat16 streams, got {self.dtype}")
        if self.logit_dtype not in (torch.float32, torch.bfloat16):
            raise TypeError(
                f"wide_residual logit_dtype must be float32 or bfloat16, got {self.logit_dtype}"
            )
        object.__setattr__(self, "hidden_size", int(self.hidden_size))
        object.__setattr__(self, "streams", int(self.streams))


@dataclass(frozen=True)
class _WideResidualState:
    caps: Caps
    query: WideResidualQuery
    compiled: object


def compile_wide_residual(query_payload, ordinal: int):
    """Compile the exact CuTe DSL wide-residual program from metadata only."""
    from . import _cute as native

    query = WideResidualQuery(**dict(query_payload))
    logit_dtype = getattr(torch, query.logit_dtype)
    if query.operation == "write":
        return native.compile_write(
            streams=query.streams,
            hidden_size=query.hidden_size,
            logit_dtype=logit_dtype,
            has_extra_update=query.has_extra_update,
            device=ordinal,
            has_live_rows=query.has_live_rows,
        )
    if query.operation in ("read_norm", "write_read_norm"):
        return native.compile_fused(
            streams=query.streams,
            hidden_size=query.hidden_size,
            logit_dtype=logit_dtype,
            do_write=(query.operation == "write_read_norm"),
            has_extra_update=query.has_extra_update,
            dual_read=query.dual_read,
            store_normed=query.store_normed,
            quantize=query.quantize,
            store_scale_rows=query.store_scale_rows,
            store_scale_mma=query.store_scale_mma,
            store_normed2=query.store_normed2,
            quantize2=query.quantize2,
            store_scale_rows2=query.store_scale_rows2,
            store_scale_mma2=query.store_scale_mma2,
            device=ordinal,
            has_live_rows=query.has_live_rows,
        )
    raise ValueError(f"Unknown wide_residual operation {query.operation!r}")


def _materialize(caps: Caps, query: WideResidualQuery, selection, device):
    del selection
    compiled = compile_wide_residual(TUNING.encode_query(query), device.ordinal)
    return attach_programs(_WideResidualState(caps=caps, query=query, compiled=compiled), compiled)


_ALLOWED_INVOCATION_FIELDS = frozenset(
    {
        "operation",
        "dual_read",
        "has_extra_update",
        "store_normed",
        "quantize",
        "store_scale_rows",
        "store_scale_mma",
        "store_normed2",
        "quantize2",
        "store_scale_rows2",
        "store_scale_mma2",
        "has_live_rows",
    }
)


def plan_wide_residual(
    caps: Caps,
    *,
    invocation: FrozenMapping = FrozenMapping(),
    override: WideResidualConfig | None = None,
) -> Plan:
    if not isinstance(caps, Caps):
        raise TypeError("caps must be wide_residual.Caps")
    invocation = FrozenMapping(invocation)
    if set(invocation) - _ALLOWED_INVOCATION_FIELDS or "operation" not in invocation:
        raise ValueError(
            "wide_residual plan requires 'operation' ('read_norm', 'write', or 'write_read_norm') "
            "and valid invocation fields"
        )
    opts = invocation.to_dict()
    op = str(opts["operation"])
    if op not in ("read_norm", "write", "write_read_norm"):
        raise ValueError(f"Unsupported wide_residual operation {op!r}")

    dual_read = bool(opts.get("dual_read", False)) if op != "write" else False
    has_extra_update = bool(opts.get("has_extra_update", False)) if op != "read_norm" else False
    store_normed = bool(opts.get("store_normed", True)) if op != "write" else False
    quantize = bool(opts.get("quantize", False)) if op != "write" else False
    store_scale_rows = bool(opts.get("store_scale_rows", quantize)) if quantize else False
    store_scale_mma = bool(opts.get("store_scale_mma", False)) if quantize else False
    store_normed2 = bool(opts.get("store_normed2", dual_read)) if dual_read else False
    quantize2 = bool(opts.get("quantize2", False)) if dual_read else False
    store_scale_rows2 = bool(opts.get("store_scale_rows2", quantize2)) if quantize2 else False
    store_scale_mma2 = bool(opts.get("store_scale_mma2", False)) if quantize2 else False
    has_live_rows = bool(opts.get("has_live_rows", False))

    if (quantize or quantize2) and (caps.hidden_size % 128 != 0):
        raise ValueError("MXFP8 activation quantization requires hidden_size divisible by 128")

    query = WideResidualQuery(
        operation=op,
        hidden_size=caps.hidden_size,
        streams=caps.streams,
        dtype=str(caps.dtype).removeprefix("torch."),
        logit_dtype=str(caps.logit_dtype).removeprefix("torch."),
        dual_read=dual_read,
        has_extra_update=has_extra_update,
        store_normed=store_normed,
        quantize=quantize,
        store_scale_rows=store_scale_rows,
        store_scale_mma=store_scale_mma,
        store_normed2=store_normed2,
        quantize2=quantize2,
        store_scale_rows2=store_scale_rows2,
        store_scale_mma2=store_scale_mma2,
        has_live_rows=has_live_rows,
    )
    return Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=override,
        shared=True,
        _device=caps.device,
        _compile_jobs=lambda config, device: (
            CompileJob.create(
                "b12x.norm.wide_residual._preparation:compile_wide_residual",
                TUNING.encode_query(query),
                device.ordinal,
            ),
        ),
        _memory_requirements=lambda config, device: MemoryRequirements(),
        _materialize=partial(_materialize, caps, query),
    )


__all__ = ["Caps", "_WideResidualState", "compile_wide_residual", "plan_wide_residual"]
