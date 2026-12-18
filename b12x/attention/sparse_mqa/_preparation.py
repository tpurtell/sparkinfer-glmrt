"""Prepared plan lowering, scratch sizing, and execution state for Sparse MQA."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Literal

import torch

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.scratch import ScratchBufferSpec, scratch_buffer_spec, scratch_tensor
from b12x._lib.scratch_layout import (
    SCRATCH_ALIGN_BYTES,
    align_up,
    materialize_scratch_view,
)
from b12x.preparation import FrozenMapping, MemoryRequirements, Plan

from ._cute import HEAD_DIM
from ._tuning import SparseMqaConfig, SparseMqaQuery, TUNING

_DEFAULT_DECODE_SPLITS = 8


def _resolve_device(device: torch.device | str) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


@dataclass(frozen=True, kw_only=True)
class Caps:
    """Capacity & static geometry contract for one immutable Sparse MQA plan.

    Decode split count depends strictly on static geometry (`mode`, `num_splits`),
    NEVER on `max_q_rows` or live batch size — guaranteeing `m64 == m128` bitwise
    invariance across `1..=128` decode/verify rows.
    """

    device: torch.device | str
    num_q_heads: int
    max_q_rows: int
    kv_format: Literal["bf16", "fp8"] = "bf16"
    mode: Literal["decode", "prefill"] = "decode"
    selection_mode: Literal["sparse", "dense"] = "sparse"
    page_size: int = 64
    topk: int = 2048
    num_splits: int | None = None
    tile_n: int = 64
    has_cache_seqlens: bool = True
    store_lse: bool = False
    has_live_rows: bool = False

    def __post_init__(self) -> None:
        dev = _resolve_device(self.device)
        object.__setattr__(self, "device", dev)
        if dev.type != "cuda":
            raise ValueError("sparse_mqa requires a CUDA device")
        if not 1 <= int(self.num_q_heads) <= 128:
            raise ValueError(f"num_q_heads must be in [1, 128], got {self.num_q_heads}")
        if int(self.max_q_rows) <= 0:
            raise ValueError(f"max_q_rows must be positive, got {self.max_q_rows}")
        if self.kv_format not in ("bf16", "fp8"):
            raise ValueError(f"kv_format must be 'bf16' or 'fp8', got {self.kv_format!r}")
        if self.mode not in ("decode", "prefill"):
            raise ValueError(f"mode must be 'decode' or 'prefill', got {self.mode!r}")
        if self.selection_mode not in ("sparse", "dense"):
            raise ValueError(
                f"selection_mode must be 'sparse' or 'dense', got {self.selection_mode!r}"
            )
        if int(self.page_size) <= 0:
            raise ValueError(f"page_size must be positive, got {self.page_size}")
        if int(self.topk) <= 0:
            raise ValueError(f"topk must be positive, got {self.topk}")
        if int(self.tile_n) not in (32, 64):
            raise ValueError(f"tile_n must be 32 or 64, got {self.tile_n}")

        default_splits = _DEFAULT_DECODE_SPLITS if self.mode == "decode" else 1
        splits = default_splits if self.num_splits is None else int(self.num_splits)
        if splits <= 0:
            raise ValueError(f"num_splits must be positive, got {splits}")
        object.__setattr__(self, "num_q_heads", int(self.num_q_heads))
        object.__setattr__(self, "max_q_rows", int(self.max_q_rows))
        object.__setattr__(self, "page_size", int(self.page_size))
        object.__setattr__(self, "topk", int(self.topk))
        object.__setattr__(self, "num_splits", splits)
        object.__setattr__(self, "tile_n", int(self.tile_n))


@dataclass(frozen=True)
class _ScratchLayout:
    partial_out_offset: int
    partial_lse_offset: int
    total_nbytes: int
    specs: tuple[ScratchBufferSpec, ...]


def _build_scratch_layout(caps: Caps) -> _ScratchLayout:
    if caps.num_splits <= 1:
        return _ScratchLayout(0, 0, 0, ())
    pout_nbytes = (
        caps.max_q_rows * caps.num_splits * caps.num_q_heads * HEAD_DIM * 4
    )
    plse_offset = align_up(pout_nbytes, SCRATCH_ALIGN_BYTES)
    plse_nbytes = caps.max_q_rows * caps.num_splits * caps.num_q_heads * 4
    total_nbytes = align_up(plse_offset + plse_nbytes, SCRATCH_ALIGN_BYTES)
    spec = scratch_buffer_spec(
        "attention.sparse_mqa.scratch", nbytes=total_nbytes, device=caps.device
    )
    return _ScratchLayout(0, plse_offset, total_nbytes, (spec,))


@dataclass(frozen=True)
class _SparseMqaState:
    caps: Caps
    query: SparseMqaQuery
    scratch_layout: _ScratchLayout
    forward_compiled: object
    merge_compiled: object | None

    def slice_scratch(
        self, scratch, *, rows: int
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if self.caps.num_splits <= 1:
            return None, None
        buf = scratch_tensor(
            scratch,
            specs=self.scratch_layout.specs,
            owner="attention.sparse_mqa",
        )
        if buf.data_ptr() % 16 != 0:
            raise ValueError(
                "attention.sparse_mqa.scratch requires 16-byte aligned data_ptr for "
                f"partial_output, got ptr={buf.data_ptr():#x}"
            )
        pout, _ = materialize_scratch_view(
            buf,
            offset_bytes=self.scratch_layout.partial_out_offset,
            shape=(rows, self.caps.num_splits, self.caps.num_q_heads, HEAD_DIM),
            dtype=torch.float32,
        )
        plse, _ = materialize_scratch_view(
            buf,
            offset_bytes=self.scratch_layout.partial_lse_offset,
            shape=(rows, self.caps.num_splits, self.caps.num_q_heads),
            dtype=torch.float32,
        )
        return pout, plse


def compile_sparse_mqa(query_payload, ordinal: int, store_lse: bool = False):
    """Compile the exact CuTe DSL Sparse MQA forward (+ merge if split-K) programs."""
    from . import _cute as native

    q = SparseMqaQuery(**dict(query_payload))
    direct = q.num_splits <= 1
    fwd = native.compile_forward(
        num_q_heads=q.num_q_heads,
        page_size=q.page_size,
        is_fp8=(q.kv_format == "fp8"),
        is_dense=(q.selection_mode == "dense"),
        direct_output=direct,
        tile_n=q.tile_n,
        has_cache_seqlens=q.has_cache_seqlens,
        store_lse=store_lse,
        has_live_rows=q.has_live_rows,
        device=ordinal,
    )
    merge = (
        None
        if direct
        else native.compile_merge(
            num_q_heads=q.num_q_heads,
            num_splits=q.num_splits,
            store_lse=store_lse,
            has_live_rows=q.has_live_rows,
            device=ordinal,
        )
    )
    return {"forward": fwd, "merge": merge}


def _materialize(caps: Caps, query: SparseMqaQuery, selection, device):
    del selection
    compiled = compile_sparse_mqa(
        TUNING.encode_query(query), device.ordinal, store_lse=caps.store_lse
    )
    layout = _build_scratch_layout(caps)
    state = _SparseMqaState(
        caps=caps,
        query=query,
        scratch_layout=layout,
        forward_compiled=compiled["forward"],
        merge_compiled=compiled["merge"],
    )
    programs = (
        (compiled["forward"],)
        if compiled["merge"] is None
        else (compiled["forward"], compiled["merge"])
    )
    return attach_programs(state, programs)


def plan_sparse_mqa(
    caps: Caps,
    *,
    invocation: FrozenMapping = FrozenMapping(),
    override: SparseMqaConfig | None = None,
) -> Plan:
    if not isinstance(caps, Caps):
        raise TypeError("caps must be sparse_mqa.Caps")
    invocation = FrozenMapping(invocation)
    if invocation:
        raise ValueError("sparse_mqa plan takes all static configuration via Caps")
    query = SparseMqaQuery(
        mode=caps.mode,
        kv_format=caps.kv_format,
        selection_mode=caps.selection_mode,
        num_q_heads=caps.num_q_heads,
        head_dim=HEAD_DIM,
        page_size=caps.page_size,
        topk=caps.topk,
        num_splits=caps.num_splits,
        tile_n=caps.tile_n,
        has_cache_seqlens=caps.has_cache_seqlens,
        has_live_rows=caps.has_live_rows,
    )
    layout = _build_scratch_layout(caps)
    return Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=override,
        shared=False,
        _device=caps.device,
        _compile_jobs=lambda config, device: (
            CompileJob.create(
                "b12x.attention.sparse_mqa._preparation:compile_sparse_mqa",
                TUNING.encode_query(query),
                device.ordinal,
                caps.store_lse,
            ),
        ),
        _memory_requirements=lambda config, device: MemoryRequirements(
            scratch=layout.specs
        ),
        _materialize=partial(_materialize, caps, query),
    )


__all__ = [
    "Caps",
    "_ScratchLayout",
    "_SparseMqaState",
    "compile_sparse_mqa",
    "plan_sparse_mqa",
]
