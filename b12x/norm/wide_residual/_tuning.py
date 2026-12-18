"""Typed fixed tuning contract for 3-stream Wide Residual CuTe DSL kernels."""

from __future__ import annotations

from dataclasses import dataclass

from b12x.preparation import make_fixed_contract


@dataclass(frozen=True, kw_only=True)
class WideResidualQuery:
    operation: str
    hidden_size: int
    streams: int = 3
    dtype: str = "bfloat16"
    logit_dtype: str = "float32"
    dual_read: bool = False
    has_extra_update: bool = False
    store_normed: bool = True
    quantize: bool = False
    store_scale_rows: bool = False
    store_scale_mma: bool = False
    store_normed2: bool = False
    quantize2: bool = False
    store_scale_rows2: bool = False
    store_scale_mma2: bool = False
    has_live_rows: bool = False


@dataclass(frozen=True, kw_only=True)
class WideResidualConfig:
    backend: str = "cute"

    @classmethod
    def from_config(cls, payload):
        return cls(backend=str(payload["backend"]))

    def to_dict(self):
        return {"backend": self.backend}


TUNING = make_fixed_contract(
    component_id="norm.wide_residual",
    query_type=WideResidualQuery,
    backend="cute",
)

__all__ = ["TUNING", "WideResidualConfig", "WideResidualQuery"]
