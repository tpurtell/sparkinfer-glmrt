"""3-stream Wide Residual read/write + RMSNorm (+ optional MXFP8 activation quant).

Matches the Mistral 5 NemoChonk 3-stream wide residual contract (``S=3``,
``max_forget=0.1``) in pure CuTe DSL: FP32 ``write``/``retention`` coefficients
and FP32 ``update + extra_update`` folded via explicit IEEE ``fma.rn.f32`` to a
single BF16 stream store, exact BF16 pre-RMSNorm rounding with explicit FMA read
accumulation, optional fused dual-read (mixer + ``shortcut_moe`` pre-attention
read), optional fused write + read-norm boundary execution, device-scalar
``live_rows`` graph replay, and optional dynamic 1x32 MXFP8 activation
quantization (requiring ``hidden_size % 128 == 0``, emitting linear
``scale_rows`` and/or 128x4 swizzled ``scale_mma``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..._lib.meta import OpMeta, Provenance, install_lazy_api

META = OpMeta(
    name="wide_residual",
    group="norm",
    api_style="planned",
    entry_points=(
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
    ),
    dtypes=("bf16",),
    requires=(),
    provenance=Provenance(
        repo="https://github.com/mistral/Mistral5-NemoChonk-Preview",
        commit="16916ca8d880553d3fa46e40715654c1b6d2f2c3",
        paths=("vllm/models/mistral/mistral_large5/nvidia/wide_residual.py",),
    ),
    test_path="tests/norm/test_wide_residual.py",
    since="1.4.0",
    notes=(
        "Pure CuTe DSL 3-stream (and general S-stream) wide residual kernels "
        "with FP32 write/retention explicit FMA, exact BF16 pre-RMSNorm "
        "rounding, fused dual-read, fused write+read+norm, device live_rows "
        "graph replay, and optional dynamic 1x32 MXFP8 activation quantization "
        "(hidden_size % 128 == 0)."
    ),
)

if TYPE_CHECKING:
    from .api import (  # noqa: F401
        Caps,
        Plan,
        WideResidualConfig,
        WideResidualQuery,
        clear_caches,
        is_supported,
        plan,
        read_norm,
        reference,
        write,
        write_read_norm,
    )

install_lazy_api(globals(), META)
