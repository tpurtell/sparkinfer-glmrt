"""NoPE DSA Sparse MQA (BF16 1024B & native FP8 528B KV) CuTe DSL op.

Implements Mistral 5 NemoChonk NoPE Sparse MQA (`H_q=16` Nano / `H_q=32` Flash,
`H_kv=1`, `head_dim=256`, `topk=2048`, `sm_scale=1/16`) over paged BF16
(`1024 B/tok`) and native 528-byte FP8 (`[K e4m3 (256) | V e4m3 (256) | 4 FP32
upward-pow2 scales]`) KV caches, plus causal dense MQA (`sharing="off"`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..._lib.meta import OpMeta, Provenance, install_lazy_api

META = OpMeta(
    name="sparse_mqa",
    group="attention",
    api_style="planned",
    entry_points=(
        "Caps",
        "Plan",
        "Binding",
        "SparseMqaConfig",
        "SparseMqaQuery",
        "FP8_KV_ROW_BYTES",
        "HEAD_DIM",
        "plan",
        "bind",
        "run",
        "scratch_specs",
        "write_bf16_kv_cache",
        "write_fp8_kv_cache",
        "warm_kv_writers",
        "reference",
        "is_supported",
        "clear_caches",
    ),
    dtypes=("bf16", "fp8_e4m3fn"),
    requires=(),
    provenance=Provenance(
        repo="https://github.com/mistral/Mistral5-NemoChonk-Preview",
        commit="16916ca8d880553d3fa46e40715654c1b6d2f2c3",
        paths=(
            "vllm/models/mistral/mistral_large5/nvidia/sparse_mqa.py",
            "vllm/models/mistral/mistral_large5/nvidia/sparse_mqa_fp8_cache.py",
        ),
    ),
    test_path="tests/attention/test_sparse_mqa.py",
    since="1.4.0",
    notes=(
        "Pure CuTe DSL paged Sparse MQA (and causal dense MQA fallback) for "
        "head_dim=256, H_kv=1 over BF16 (1024 B/tok) and 528-byte native FP8 "
        "KV rows with Int64 pool addressing and strict m64==m128 decode invariance."
    ),
)

if TYPE_CHECKING:
    from .api import (  # noqa: F401
        FP8_KV_ROW_BYTES,
        HEAD_DIM,
        Binding,
        Caps,
        Plan,
        SparseMqaConfig,
        SparseMqaQuery,
        bind,
        clear_caches,
        is_supported,
        plan,
        reference,
        run,
        scratch_specs,
        warm_kv_writers,
        write_bf16_kv_cache,
        write_fp8_kv_cache,
    )

install_lazy_api(globals(), META)
