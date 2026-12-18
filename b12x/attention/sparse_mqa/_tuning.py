"""Typed fixed tuning contract for NoPE DSA Sparse MQA."""

from __future__ import annotations

from dataclasses import dataclass

from b12x.preparation import make_fixed_contract


@dataclass(frozen=True, kw_only=True)
class SparseMqaQuery:
    mode: str  # "decode" | "prefill"
    kv_format: str  # "bf16" | "fp8"
    selection_mode: str  # "sparse" | "dense"
    num_q_heads: int
    head_dim: int = 256
    page_size: int = 64
    topk: int = 2048
    num_splits: int = 8
    tile_n: int = 64
    has_cache_seqlens: bool = True
    has_live_rows: bool = False


@dataclass(frozen=True, kw_only=True)
class SparseMqaConfig:
    backend: str = "cute"

    @classmethod
    def from_config(cls, payload):
        return cls(backend=str(payload["backend"]))

    def to_dict(self):
        return {"backend": self.backend}


TUNING = make_fixed_contract(
    component_id="attention.sparse_mqa",
    query_type=SparseMqaQuery,
    backend="cute",
)

__all__ = ["SparseMqaConfig", "SparseMqaQuery", "TUNING"]
