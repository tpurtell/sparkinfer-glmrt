"""CPU offline AOT + SM12x GPU verification for #354 HY4 + HY4-Flash ``*d_live_rows`` decode kernels.

Covers all 22 HY4 / HY4-Flash / DFly2 decode AOT compilers across:
- ``hy4_engram.py`` (2): ``engram_head_norm``, ``engram_gate_add``
- ``hy4_ihc.py`` (6): ``ihc_pre``, ``ihc_post_pre``, ``ihc_post``, ``ihc_norm_post_pre``, ``ihc_norm_post``, ``hc_head``
- ``hy4_indexer.py`` (8): ``indexer_query_rope``, ``indexer_pool_group``, ``indexer_score_groups``,
  ``indexer_topk_expand``, ``indexer_scored_topk``, ``indexer_merge_expand_owned``,
  ``indexer_expand_slots``, ``index_post``
- ``hy4_mla.py`` (6): ``mla_rank_norm_pack``, ``mla_q_absorb``, ``mla_sink_gate_uv``,
  ``mla_gate_uv``, ``mla_dsa_partial``, ``mla_attention`` (DSA decode, SWA decode, DFly2 draft)
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("cutlass")

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.live_rows import ld_global_u32_coherent

ROOT = Path(__file__).resolve().parents[2]


@dsl_user_op
def _pdl_clock64(*, loc=None, ip=None) -> Int64:
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [],
            "mov.u64 $0, %clock64;",
            "=l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pdl_st_u32_ordered(addr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.global.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class _DelayedPdlProducer:
    """PDL producer that triggers dependent launch early, spins, then publishes payload + ``*d_live_rows``."""

    @cute.jit
    def __call__(
        self,
        live_ptr: cute.Pointer,
        dst_buf: cute.Pointer,
        src_buf: cute.Pointer,
        new_live: Int32,
        n_u32: Int32,
        delay_cycles: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(live_ptr, dst_buf, src_buf, new_live, n_u32, delay_cycles).launch(
            grid=(1, 1, 1), block=(128, 1, 1), use_pdl=True, stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        live_ptr: cute.Pointer,
        dst_buf: cute.Pointer,
        src_buf: cute.Pointer,
        new_live: Int32,
        n_u32: Int32,
        delay_cycles: Int32,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        cute.arch.griddepcontrol_launch_dependents()
        if tid == Int32(0):
            t0 = _pdl_clock64()
            while (_pdl_clock64() - t0) < Int64(delay_cycles):
                pass
        cute.arch.sync_threads()
        dst_addr = Int64(dst_buf.toint())
        src_addr = Int64(src_buf.toint())
        idx = tid
        while idx < n_u32:
            v = ld_global_u32_coherent(src_addr + Int64(idx) * Int64(4))
            _pdl_st_u32_ordered(dst_addr + Int64(idx) * Int64(4), v)
            idx = idx + Int32(128)
        cute.arch.sync_threads()
        if tid == Int32(0):
            _pdl_st_u32_ordered(Int64(live_ptr.toint()), Uint32(new_live))


class _NoWaitPdlProbeConsumer:
    """Negative-control PDL consumer WITHOUT ``griddepcontrol_wait()`` to prove hardware PDL overlap is active."""

    @cute.jit
    def __call__(
        self,
        live_ptr: cute.Pointer,
        observed_out: cute.Pointer,
        stream: cuda.CUstream,
    ):
        self.kernel(live_ptr, observed_out).launch(
            grid=(1, 1, 1), block=(32, 1, 1), use_pdl=True, stream=stream,
        )

    @cute.kernel
    def kernel(self, live_ptr: cute.Pointer, observed_out: cute.Pointer):
        if Int32(cute.arch.thread_idx()[0]) == Int32(0):
            v = ld_global_u32_coherent(Int64(live_ptr.toint()))
            _pdl_st_u32_ordered(Int64(observed_out.toint()), v)


def _run_cpu_py(code: str, tmp_path: Path, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "NVIDIA_VISIBLE_DEVICES": "void",
        "PYTHONPATH": str(ROOT),
        "TMPDIR": str(tmp_path),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )


def _has_sm12x_gpu() -> bool:
    import torch

    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(0)
    return major == 12


def _assert_bits_equal(actual, expected, label: str) -> None:
    import torch

    assert actual.shape == expected.shape and actual.dtype == expected.dtype, (
        f"{label}: shape/dtype mismatch {actual.shape}/{actual.dtype} vs {expected.shape}/{expected.dtype}"
    )
    if actual.dtype == torch.bfloat16:
        assert torch.equal(actual.view(torch.uint16), expected.view(torch.uint16)), f"{label}: BF16 bit mismatch"
    elif actual.dtype == torch.float32:
        assert torch.equal(actual.view(torch.uint32), expected.view(torch.uint32)), f"{label}: FP32 bit mismatch"
    elif actual.dtype == torch.float8_e4m3fn:
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)), f"{label}: FP8 bit mismatch"
    else:
        assert torch.equal(actual, expected), f"{label}: tensor mismatch"


def _gpu_alloc_count() -> int:
    import torch

    stats = torch.cuda.memory_stats()
    return int(stats.get("allocation.all.allocated", 0))


def _thw(pos):
    import torch

    return pos.to(torch.int64).unsqueeze(-1).expand(*pos.shape, 3).contiguous()


def _inv_freq(theta: float, device):
    import torch

    return (1.0 / (theta ** (torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64.0))).contiguous()


class _NullPtr:
    """Explicit 0x0 NULL device pointer for ``prog.launch`` (since ``None`` maps to dummy address 16)."""

    def data_ptr(self) -> int:
        return 0


def _null_u32_ptr():
    return _NullPtr()


# ===========================================================================
# 1. Pure-CPU SM120 / SM121 Offline AOT Export, ABI, Spill & PDL SASS Audit
# ===========================================================================


@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_hy4_live_rows_aot_export_zero_spill_and_pdl_sass(tmp_path: Path, arch: str):
    """Pure-CPU SM120/SM121 AOT export, ABI/header check, zero-spill cubin audit, PDL SASS check & fail-closed."""
    code = rf"""
import inspect
import re
import struct
import subprocess
from pathlib import Path
import torch

from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header
from b12x.integration.cuteafd import hy4_engram as eg
from b12x.integration.cuteafd import hy4_ihc as ihc
from b12x.integration.cuteafd import hy4_indexer as idx
from b12x.integration.cuteafd import hy4_mla as mla

arch = {arch!r}
describe_target(arch)
assert not torch.cuda.is_initialized()

# 1. Internal _launch / kernel signatures have live_rows_ptr=None and non-live __call__ is untouched.
for cls, method in (
    (eg._Hy4EngramHeadNormKernel, "_launch"),
    (eg._Hy4EngramHeadNormKernel, "kernel"),
    (eg._Hy4EngramGateAddKernel, "_launch"),
    (eg._Hy4EngramGateAddKernel, "kernel"),
    (ihc._Hy4IhcTile64PartialKernel, "_launch"),
    (ihc._Hy4IhcTile64PartialKernel, "kernel"),
    (ihc._Hy4IhcFinalizeKernel, "_launch"),
    (ihc._Hy4IhcFinalizeKernel, "kernel"),
    (ihc._Hy4IhcPostTiledKernel, "_launch"),
    (ihc._Hy4IhcPostTiledKernel, "kernel"),
    (ihc._Hy4IhcNormPostImpl, "_launch"),
    (ihc._Hy4IhcNormPostImpl, "kernel"),
    (idx._Hy4IndexerQueryRope, "_launch"),
    (idx._Hy4IndexerQueryRope, "kernel"),
    (idx._Hy4IndexerPoolGroup, "_launch"),
    (idx._Hy4IndexerPoolGroup, "kernel"),
    (idx._Hy4IndexerScoreGroups, "_launch"),
    (idx._Hy4IndexerTopkExpand, "_launch"),
    (idx._Hy4IndexerScoredTopk, "_launch"),
    (idx._Hy4IndexerMergeExpandOwned, "_launch"),
    (idx._Hy4IndexerExpandSlots, "_launch"),
    (idx.Hy4IndexPost, "_launch"),
    (idx.Hy4IndexPost, "kernel"),
    (mla._Hy4RankNormPack, "_launch"),
    (mla._Hy4RankNormPack, "kernel"),
    (mla._Hy4QAbsorbCoalescedMma, "_launch"),
    (mla._Hy4QAbsorbMmaFused, "_launch"),
    (mla._Hy4SinkGateUvCoalescedMma, "_launch"),
    (mla._Hy4SinkGateUvMmaFused, "_launch"),
    (mla._Hy4GateMul, "_launch"),
    (mla._Hy4Fp8MlaForward, "_launch"),
    (mla._Hy4I8MlaForward, "_launch"),
    (mla._Hy4I8MergeKernel, "_launch"),
    (mla._Hy4Attention, "_launch"),
):
    sig = inspect.signature(getattr(cls, method))
    assert "live_rows_ptr" in sig.parameters, f"{{cls.__name__}}.{{method}} missing live_rows_ptr"
    assert sig.parameters["live_rows_ptr"].default is None, f"{{cls.__name__}}.{{method}} default not None"

for cls in (
    eg._Hy4EngramHeadNormKernel,
    eg._Hy4EngramGateAddKernel,
    ihc._Hy4IhcTile64PartialKernel,
    ihc._Hy4IhcFinalizeKernel,
    ihc._Hy4IhcPostTiledKernel,
    ihc._Hy4IhcNormPostImpl,
    idx._Hy4IndexerQueryRope,
    idx._Hy4IndexerPoolGroup,
    idx._Hy4IndexerScoreGroups,
    idx.Hy4IndexPost,
    mla._Hy4RankNormPack,
    mla._Hy4QAbsorbCoalescedMma,
    mla._Hy4SinkGateUvCoalescedMma,
    mla._Hy4Fp8MlaForward,
    mla._Hy4I8MlaForward,
    mla._Hy4Attention,
):
    call_sig = inspect.signature(cls.__call__)
    assert "live_rows_ptr" not in call_sig.parameters, (
        f"{{cls.__name__}}.__call__ must stay unchanged for byte-exact non-live .h preservation"
    )

h1024_ihc = ihc.Hy4IhcGeometry(hidden=1024)
dsa16_i8 = mla.Hy4MlaGeometry(heads=16, window_size=None, kv_cache="i8")
dsa32_bf16 = mla.Hy4MlaGeometry(heads=32, window_size=None, kv_cache="bf16")
dsa32_fp8 = mla.Hy4MlaGeometry(heads=32, window_size=None, kv_cache="fp8")
dsa32_i8 = mla.Hy4MlaGeometry(heads=32, window_size=None, kv_cache="i8")
dsa32_i8i8 = mla.Hy4MlaGeometry(heads=32, window_size=None, kv_cache="i8:i8")
dsa32_i4 = mla.Hy4MlaGeometry(heads=32, window_size=None, kv_cache="i4")
dsa32_i4i8 = mla.Hy4MlaGeometry(heads=32, window_size=None, kv_cache="i4:i8")
hy4_dsa64_i8 = mla.Hy4MlaGeometry(heads=64, q_lora_rank=2048, norm_eps=1e-6, window_size=None, kv_cache="i8")
hy4_dsa32_bf16 = mla.Hy4MlaGeometry(heads=32, q_lora_rank=2048, norm_eps=1e-6, window_size=None, kv_cache="bf16")
swa64_bf16 = mla.Hy4MlaGeometry(heads=64, window_size=512, kv_cache="bf16")
swa64_fp8 = mla.Hy4MlaGeometry(heads=64, window_size=512, kv_cache="fp8")
swa64_i8 = mla.Hy4MlaGeometry(heads=64, window_size=512, kv_cache="i8")
swa64_i8i8 = mla.Hy4MlaGeometry(heads=64, window_size=512, kv_cache="i8:i8")
fallback_dsa64 = mla.Hy4MlaGeometry(heads=64, q_lora_rank=1024, window_size=None, kv_cache="bf16")

cases = [
    # Engram (2)
    ("engram_head_norm", lambda lv: eg.compile_hy4_engram_head_norm_aot(eg.HY4_FLASH_ENGRAM, live_rows=lv)),
    ("engram_gate_add", lambda lv: eg.compile_hy4_engram_gate_add_aot(eg.HY4_FLASH_ENGRAM, live_rows=lv)),
    # iHC (11)
    ("ihc_pre_3072", lambda lv: ihc.compile_hy4_ihc_pre_aot(ihc.HY4_FLASH_IHC, live_rows=lv)),
    ("ihc_pre_6144", lambda lv: ihc.compile_hy4_ihc_pre_aot(ihc.HY4_IHC, live_rows=lv)),
    ("ihc_pre_1024", lambda lv: ihc.compile_hy4_ihc_pre_aot(h1024_ihc, live_rows=lv)),
    ("ihc_post_pre_3072", lambda lv: ihc.compile_hy4_ihc_post_pre_aot(ihc.HY4_FLASH_IHC, live_rows=lv)),
    ("ihc_post_pre_6144", lambda lv: ihc.compile_hy4_ihc_post_pre_aot(ihc.HY4_IHC, live_rows=lv)),
    ("ihc_post_3072", lambda lv: ihc.compile_hy4_ihc_post_aot(ihc.HY4_FLASH_IHC, live_rows=lv)),
    ("ihc_post_6144", lambda lv: ihc.compile_hy4_ihc_post_aot(ihc.HY4_IHC, live_rows=lv)),
    ("ihc_norm_post_pre_3072", lambda lv: ihc.compile_hy4_ihc_norm_post_pre_aot(ihc.HY4_FLASH_IHC, live_rows=lv)),
    ("ihc_norm_post_3072", lambda lv: ihc.compile_hy4_ihc_norm_post_aot(ihc.HY4_FLASH_IHC, live_rows=lv)),
    ("hc_head_3072", lambda lv: ihc.compile_hy4_hc_head_aot(ihc.HY4_FLASH_IHC, live_rows=lv)),
    ("hc_head_6144_sc", lambda lv: ihc.compile_hy4_hc_head_aot(ihc.HY4_IHC, store_collapsed=True, live_rows=lv)),
    # Indexer (8)
    ("indexer_query_rope", lambda lv: idx.compile_hy4_indexer_query_rope_aot(idx.HY4_FLASH_INDEXER, live_rows=lv)),
    ("indexer_pool_group", lambda lv: idx.compile_hy4_indexer_pool_group_aot(idx.HY4_FLASH_INDEXER, live_rows=lv)),
    ("indexer_score_groups", lambda lv: idx.compile_hy4_indexer_score_groups_aot(idx.HY4_FLASH_INDEXER, live_rows=lv)),
    ("indexer_topk_expand", lambda lv: idx.compile_hy4_indexer_topk_expand_aot(idx.HY4_FLASH_INDEXER, live_rows=lv)),
    ("indexer_scored_topk", lambda lv: idx.compile_hy4_indexer_scored_topk_aot(idx.HY4_FLASH_INDEXER, live_rows=lv)),
    ("indexer_merge_expand_owned", lambda lv: idx.compile_hy4_indexer_merge_expand_owned_aot(idx.HY4_FLASH_INDEXER, live_rows=lv)),
    ("indexer_expand_slots", lambda lv: idx.compile_hy4_indexer_expand_slots_aot(idx.HY4_FLASH_INDEXER, live_rows=lv)),
    ("index_post_32h", lambda lv: idx.compile_hy4_index_post_aot(idx.HY4_INDEXER, live_rows=lv)),
    # MLA rank_norm_pack (7)
    ("mla_pack_1024_bf16", lambda lv: mla.compile_hy4_mla_rank_norm_pack_aot(dsa32_bf16, live_rows=lv)),
    ("mla_pack_1024_fp8", lambda lv: mla.compile_hy4_mla_rank_norm_pack_aot(dsa32_fp8, live_rows=lv)),
    ("mla_pack_1024_i8", lambda lv: mla.compile_hy4_mla_rank_norm_pack_aot(dsa32_i8, live_rows=lv)),
    ("mla_pack_1024_i8i8", lambda lv: mla.compile_hy4_mla_rank_norm_pack_aot(dsa32_i8i8, live_rows=lv)),
    ("mla_pack_1024_i4", lambda lv: mla.compile_hy4_mla_rank_norm_pack_aot(dsa32_i4, live_rows=lv)),
    ("mla_pack_1024_i4i8", lambda lv: mla.compile_hy4_mla_rank_norm_pack_aot(dsa32_i4i8, live_rows=lv)),
    ("mla_pack_2048_i8", lambda lv: mla.compile_hy4_mla_rank_norm_pack_aot(hy4_dsa64_i8, live_rows=lv)),
    # MLA Q-absorb / Sink-Gate-UV / Gate-UV (7)
    ("mla_q_absorb_h32", lambda lv: mla.compile_hy4_mla_q_absorb_aot(dsa32_bf16, live_rows=lv)),
    ("mla_q_absorb_h64_fast", lambda lv: mla.compile_hy4_mla_q_absorb_aot(hy4_dsa64_i8, live_rows=lv)),
    ("mla_q_absorb_h64_fallback", lambda lv: mla.compile_hy4_mla_q_absorb_aot(fallback_dsa64, live_rows=lv)),
    ("mla_sink_gate_uv_h32", lambda lv: mla.compile_hy4_mla_sink_gate_uv_aot(dsa32_bf16, live_rows=lv)),
    ("mla_sink_gate_uv_h64_fast", lambda lv: mla.compile_hy4_mla_sink_gate_uv_aot(hy4_dsa64_i8, live_rows=lv)),
    ("mla_sink_gate_uv_h64_fallback", lambda lv: mla.compile_hy4_mla_sink_gate_uv_aot(fallback_dsa64, live_rows=lv)),
    ("mla_gate_uv_h16", lambda lv: mla.compile_hy4_mla_gate_uv_aot(dsa16_i8, live_rows=lv)),
    ("mla_gate_uv_h32", lambda lv: mla.compile_hy4_mla_gate_uv_aot(hy4_dsa32_bf16, live_rows=lv)),
    # MLA DSA / SWA / DFly2 decode & ContextSplit partial (16)
    ("mla_dsa_dec_h32_bf16", lambda lv: mla.compile_hy4_mla_attention_aot(dsa32_bf16, max_rows=64, max_context=2048, mode="decode", page_size=1, live_rows=lv)),
    ("mla_dsa_dec_h32_fp8", lambda lv: mla.compile_hy4_mla_attention_aot(dsa32_fp8, max_rows=64, max_context=2048, mode="decode", page_size=1, live_rows=lv)),
    ("mla_dsa_dec_h32_i8", lambda lv: mla.compile_hy4_mla_attention_aot(dsa32_i8, max_rows=64, max_context=2048, mode="decode", page_size=1, live_rows=lv)),
    ("mla_dsa_dec_h32_i8i8", lambda lv: mla.compile_hy4_mla_attention_aot(dsa32_i8i8, max_rows=64, max_context=2048, mode="decode", page_size=1, live_rows=lv)),
    ("mla_dsa_dec_h32_i4", lambda lv: mla.compile_hy4_mla_attention_aot(dsa32_i4, max_rows=64, max_context=2048, mode="decode", page_size=1, live_rows=lv)),
    ("mla_dsa_dec_h32_i4i8", lambda lv: mla.compile_hy4_mla_attention_aot(dsa32_i4i8, max_rows=64, max_context=2048, mode="decode", page_size=1, live_rows=lv)),
    ("mla_dsa_dec_h16_i8", lambda lv: mla.compile_hy4_mla_attention_aot(dsa16_i8, max_rows=64, max_context=2048, mode="decode", page_size=1, live_rows=lv)),
    ("mla_dsa_dec_h64_i8", lambda lv: mla.compile_hy4_mla_attention_aot(hy4_dsa64_i8, max_rows=64, max_context=2048, mode="decode", page_size=1, live_rows=lv)),
    ("mla_draft_h32_i8", lambda lv: mla.compile_hy4_mla_attention_aot(dsa32_i8, max_rows=384, max_context=2054, mode="decode", page_size=1, live_rows=lv)),
    ("mla_swa_dec_h64_bf16", lambda lv: mla.compile_hy4_mla_attention_aot(swa64_bf16, max_rows=64, max_context=512, mode="decode", page_size=64, live_rows=lv)),
    ("mla_swa_dec_h64_fp8", lambda lv: mla.compile_hy4_mla_attention_aot(swa64_fp8, max_rows=64, max_context=512, mode="decode", page_size=64, live_rows=lv)),
    ("mla_swa_dec_h64_i8", lambda lv: mla.compile_hy4_mla_attention_aot(swa64_i8, max_rows=64, max_context=512, mode="decode", page_size=64, live_rows=lv)),
    ("mla_swa_dec_h64_i8i8", lambda lv: mla.compile_hy4_mla_attention_aot(swa64_i8i8, max_rows=64, max_context=512, mode="decode", page_size=64, live_rows=lv)),
    ("mla_dsa_part_h32_bf16_h0", lambda lv: mla.compile_hy4_mla_dsa_partial_aot(dsa32_bf16, max_rows=64, head_begin=0, head_count=16, num_splits=16, row_chunk_size=64, live_rows=lv)),
    ("mla_dsa_part_h32_fp8_h0", lambda lv: mla.compile_hy4_mla_dsa_partial_aot(dsa32_fp8, max_rows=64, head_begin=0, head_count=16, num_splits=16, row_chunk_size=64, live_rows=lv)),
    ("mla_dsa_part_h32_i8_h0", lambda lv: mla.compile_hy4_mla_dsa_partial_aot(dsa32_i8, max_rows=64, head_begin=0, head_count=16, num_splits=16, row_chunk_size=64, live_rows=lv)),
    ("mla_dsa_part_h32_i8i8_h0", lambda lv: mla.compile_hy4_mla_dsa_partial_aot(dsa32_i8i8, max_rows=64, head_begin=0, head_count=16, num_splits=16, row_chunk_size=64, live_rows=lv)),
    ("mla_dsa_part_h32_i4_h0", lambda lv: mla.compile_hy4_mla_dsa_partial_aot(dsa32_i4, max_rows=64, head_begin=0, head_count=16, num_splits=16, row_chunk_size=64, live_rows=lv)),
    ("mla_dsa_part_h64_i8_h32", lambda lv: mla.compile_hy4_mla_dsa_partial_aot(hy4_dsa64_i8, max_rows=128, head_begin=32, head_count=32, num_splits=16, row_chunk_size=64, live_rows=lv)),
]

def extract_cuda_cubins(blob: bytes) -> list[bytes]:
    elf_magic = b"\x7fELF"
    elf64_le = b"\x7fELF\x02\x01"
    images = []
    offset = 0
    while (offset := blob.find(elf_magic, offset)) != -1:
        start = offset
        offset += 4
        if len(blob) - start < 64:
            continue
        view = memoryview(blob)[start:]
        if bytes(view[:6]) != elf64_le or struct.unpack_from("<H", view, 18)[0] != 190:
            continue
        phoff, shoff = struct.unpack_from("<QQ", view, 32)
        phsize, phcount, shsize, shcount = struct.unpack_from("<HHHH", view, 54)
        end = max(64, phoff + phsize * phcount, shoff + shsize * shcount)
        for idx_s in range(shcount):
            entry = shoff + idx_s * shsize
            if struct.unpack_from("<I", view, entry + 4)[0] != 8:
                pos, size = struct.unpack_from("<QQ", view, entry + 24)
                end = max(end, pos + size)
        for idx_p in range(phcount):
            entry = phoff + idx_p * phsize
            pos = struct.unpack_from("<Q", view, entry + 8)[0]
            size = struct.unpack_from("<Q", view, entry + 32)[0]
            end = max(end, pos + size)
        images.append(bytes(view[:end]))
        offset = start + end
    return images

def audit_object(obj_path: Path, scratch_dir: Path, check_pdl: bool):
    cubins = extract_cuda_cubins(obj_path.read_bytes())
    assert cubins, f"no embedded cubins in {{obj_path}}"
    rows = []
    seen = set()
    pdl_checked = 0
    for ci, cubin in enumerate(cubins):
        cp = scratch_dir / f"{{obj_path.stem}}_{{ci}}.cubin"
        cp.write_bytes(cubin)
        out = subprocess.check_output(["cuobjdump", "-res-usage", str(cp)], text=True)
        cur_fn = None
        for line in out.splitlines():
            s = line.strip()
            if s.startswith("Function "):
                cur_fn = s.split()[1].rstrip(":")
                assert cur_fn not in seen, f"duplicate kernel {{cur_fn}} in {{obj_path}}"
                seen.add(cur_fn)
            elif s.startswith("REG:") and cur_fn is not None:
                vals = dict(tok.split(":", 1) for tok in s.split() if ":" in tok)
                rows.append((cur_fn, int(vals["REG"]), int(vals.get("STACK", "0")), int(vals.get("LOCAL", "0"))))
                cur_fn = None
        if check_pdl:
            sass = subprocess.check_output(["cuobjdump", "-sass", str(cp)], text=True)
            for blk in re.split(r"(?=Function\s+:)", sass):
                m_fn = re.search(r"Function\s+:\s+(\S+)", blk)
                if not m_fn:
                    continue
                lines = blk.splitlines()
                acq_idx = next((i for i, l in enumerate(lines) if "ACQBULK" in l), None)
                if acq_idx is None:
                    continue
                nonconst = [i for i, l in enumerate(lines) if "LDG.E" in l and ".CONSTANT" not in l]
                assert nonconst and all(i > acq_idx for i in nonconst), (
                    f"PDL ordering violation in {{obj_path.stem}} {{m_fn.group(1)}}: acq={{acq_idx}} nonconst={{nonconst[:5]}}"
                )
                pdl_checked += 1
    assert rows, f"no GPU functions in {{obj_path}}"
    return rows, pdl_checked

def extract_wrapper_params(header_path: Path, sym: str) -> list[str]:
    text = header_path.read_text()
    m = re.search(rf"int32_t\s+cute_dsl_{{re.escape(sym)}}_wrapper\s*\(([^)]*)\)", text, re.S)
    assert m is not None, f"wrapper declaration missing in {{header_path}}"
    return [p.strip() for p in m.group(1).split(",") if p.strip()]

out_dir = Path({str(tmp_path)!r}) / arch
cubin_dir = out_dir / "cubins"
cubin_dir.mkdir(parents=True, exist_ok=True)

total_pdl = 0
with exportable_compilation():
    for label, build in cases:
        base = build(False)
        live = build(True)
        assert "live_rows_ptr" not in [o.name for o in base.operands], label
        assert "live_rows" not in base.geometry, label
        assert [o.name for o in live.operands] == [o.name for o in base.operands] + ["live_rows_ptr"], label
        assert live.operands[-1].role == "in" and live.operands[-1].align == 4 and live.operands[-1].dtype == torch.int32, label
        assert live.scalars == base.scalars, label
        assert live.geometry.get("live_rows") is True, label
        assert {{k: v for k, v in live.geometry.items() if k != "live_rows"}} == base.geometry, label
        assert live.scratch.keys() == base.scratch.keys(), label
        for sk in base.scratch:
            assert live.scratch[sk](64) == base.scratch[sk](64), (label, sk)

        sym_b = f"{{label}}_base"
        sym_l = f"{{label}}_live"
        base.export_to_c(str(out_dir), sym_b, sym_b)
        live.export_to_c(str(out_dir), sym_l, sym_l)
        validate_exported_header(base, out_dir / f"{{sym_b}}.h", sym_b)
        validate_exported_header(live, out_dir / f"{{sym_l}}.h", sym_l)

        pb = extract_wrapper_params(out_dir / f"{{sym_b}}.h", sym_b)
        pl = extract_wrapper_params(out_dir / f"{{sym_l}}.h", sym_l)
        assert len(pl) == len(pb) + 1, f"{{label}}: wrapper params {{len(pl)}} != {{len(pb)}}+1"

        res_b, _ = audit_object(out_dir / f"{{sym_b}}.o", cubin_dir, False)
        res_l, pdl_n = audit_object(out_dir / f"{{sym_l}}.o", cubin_dir, label.startswith("ihc_") and not label.endswith("_1024"))
        total_pdl += pdl_n
        base_max_stack = max(r[2] for r in res_b)
        base_max_local = max(r[3] for r in res_b)
        for fn, reg, stk, loc in res_l:
            assert stk <= base_max_stack and loc <= base_max_local, (
                f"{{arch}} {{label}} {{fn}}: spill regression REG={{reg}} STACK={{stk}} (base {{base_max_stack}}) "
                f"LOCAL={{loc}} (base {{base_max_local}})"
            )

assert total_pdl >= 20, f"expected >= 20 audited PDL kernels in hy4_ihc, got {{total_pdl}}"

# Fail-closed checks: prefill mode="extend", non-3072 norm_post(_pre), non-bool live_rows
for ext_g in (swa64_bf16, swa64_fp8, swa64_i8, swa64_i8i8):
    try:
        mla.compile_hy4_mla_attention_aot(ext_g, max_rows=64, max_context=512, mode="extend", page_size=64, live_rows=True)
        raise AssertionError(f"expected ValueError for extend {{ext_g.kv_cache}}")
    except ValueError:
        pass

for bad_fn in (
    lambda: ihc.compile_hy4_ihc_norm_post_pre_aot(ihc.HY4_IHC, live_rows=True),
    lambda: ihc.compile_hy4_ihc_norm_post_aot(ihc.HY4_IHC, live_rows=True),
):
    try:
        bad_fn()
        raise AssertionError("expected ValueError for hidden=6144 norm_post(_pre) live_rows=True")
    except ValueError:
        pass

for bad in (1, 0, "true", None):
    for fn in (
        lambda b: eg.compile_hy4_engram_head_norm_aot(live_rows=b),
        lambda b: eg.compile_hy4_engram_gate_add_aot(live_rows=b),
        lambda b: ihc.compile_hy4_ihc_pre_aot(live_rows=b),
        lambda b: ihc.compile_hy4_ihc_post_pre_aot(live_rows=b),
        lambda b: ihc.compile_hy4_ihc_post_aot(live_rows=b),
        lambda b: ihc.compile_hy4_ihc_norm_post_pre_aot(live_rows=b),
        lambda b: ihc.compile_hy4_ihc_norm_post_aot(live_rows=b),
        lambda b: ihc.compile_hy4_hc_head_aot(live_rows=b),
        lambda b: idx.compile_hy4_indexer_query_rope_aot(live_rows=b),
        lambda b: idx.compile_hy4_indexer_pool_group_aot(live_rows=b),
        lambda b: idx.compile_hy4_indexer_score_groups_aot(live_rows=b),
        lambda b: idx.compile_hy4_indexer_topk_expand_aot(live_rows=b),
        lambda b: idx.compile_hy4_indexer_scored_topk_aot(live_rows=b),
        lambda b: idx.compile_hy4_indexer_merge_expand_owned_aot(live_rows=b),
        lambda b: idx.compile_hy4_indexer_expand_slots_aot(live_rows=b),
        lambda b: idx.compile_hy4_index_post_aot(live_rows=b),
        lambda b: mla.compile_hy4_mla_rank_norm_pack_aot(dsa32_bf16, live_rows=b),
        lambda b: mla.compile_hy4_mla_q_absorb_aot(dsa32_bf16, live_rows=b),
        lambda b: mla.compile_hy4_mla_sink_gate_uv_aot(dsa32_bf16, live_rows=b),
        lambda b: mla.compile_hy4_mla_gate_uv_aot(dsa16_i8, live_rows=b),
        lambda b: mla.compile_hy4_mla_dsa_partial_aot(dsa32_bf16, max_rows=64, head_begin=0, head_count=16, live_rows=b),
        lambda b: mla.compile_hy4_mla_attention_aot(dsa32_bf16, max_rows=64, max_context=2048, mode="decode", page_size=1, live_rows=b),
    ):
        try:
            fn(bad)
            raise AssertionError(f"expected ValueError for non-bool {{bad!r}}")
        except ValueError:
            pass

assert not torch.cuda.is_initialized()
print(f"OK arch={{arch}} cases={{len(cases)}} pdl_kernels={{total_pdl}}")
"""
    res = _run_cpu_py(code, tmp_path, extra_env={"B12X_AOT_CACHE_DIR": str(tmp_path / f"cache_{arch}")})
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert f"OK arch={arch}" in res.stdout


def test_hy4_live_rows_cold_vs_warm_cache_determinism(tmp_path: Path):
    """Cold empty disk cache and warm disk cache produce byte-identical .h and .o exports."""
    cache_dir = tmp_path / "shared_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    worker = r"""
from pathlib import Path
import sys
from b12x._lib.aot_target import describe_target
from b12x.integration.cuteafd._common import exportable_compilation
from b12x.integration.cuteafd import hy4_engram as eg, hy4_ihc as ihc, hy4_indexer as idx, hy4_mla as mla

describe_target("sm121")
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
g_i8 = mla.Hy4MlaGeometry(heads=32, window_size=None, kv_cache="i8")
with exportable_compilation():
    progs = [
        ("eg", eg.compile_hy4_engram_head_norm_aot(eg.HY4_FLASH_ENGRAM, live_rows=True)),
        ("ihc", ihc.compile_hy4_ihc_post_pre_aot(ihc.HY4_FLASH_IHC, live_rows=True)),
        ("idx", idx.compile_hy4_indexer_score_groups_aot(idx.HY4_FLASH_INDEXER, live_rows=True)),
        ("mla", mla.compile_hy4_mla_attention_aot(g_i8, max_rows=64, max_context=2048, mode="decode", page_size=1, live_rows=True)),
    ]
for name, prog in progs:
    prog.export_to_c(str(out), name, f"sym_{name}")
"""
    for run in ("cold", "warm"):
        res = _run_cpu_py(
            f"import sys; sys.argv=['w', {str(tmp_path / run)!r}]\n" + worker,
            tmp_path,
            extra_env={"B12X_AOT_CACHE_DIR": str(cache_dir)},
        )
        assert res.returncode == 0, f"{run} failed:\n{res.stdout}\n{res.stderr}"
    for name in ("eg", "ihc", "idx", "mla"):
        for ext in (".h", ".o"):
            assert (tmp_path / "cold" / f"{name}{ext}").read_bytes() == (
                tmp_path / "warm" / f"{name}{ext}"
            ).read_bytes(), f"cold vs warm mismatch on {name}{ext}"


# ===========================================================================
# 2. SM12x GPU Tests: Bitwise Parity, Padded-Row Isolation, Clamping, PDL,
#    Big-PID > 2 GiB, Frozen CUDA Graph Replay & Compute-Sanitizer Sweep
# ===========================================================================


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_hy4_engram_live_rows_gpu_bitwise_and_clamping():
    """Bitwise 0.0 parity, active masked==1 skip, padded sentinel preservation, and clamping on hy4_engram."""
    import torch
    from b12x.integration.cuteafd.hy4_engram import (
        HY4_FLASH_ENGRAM,
        compile_hy4_engram_gate_add_aot,
        compile_hy4_engram_head_norm_aot,
    )

    dev = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(35401)
    g = HY4_FLASH_ENGRAM
    bucket = 16
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    hn_ex = compile_hy4_engram_head_norm_aot(g, live_rows=False)
    hn_lv = compile_hy4_engram_head_norm_aot(g, live_rows=True)
    ga_ex = compile_hy4_engram_gate_add_aot(g, live_rows=False)
    ga_lv = compile_hy4_engram_gate_add_aot(g, live_rows=True)

    raw_c = (torch.randn((bucket, g.heads, g.head_dim), generator=gen) * 0.5).bfloat16().to(dev)
    w_hn = (0.5 + torch.rand((g.heads, g.head_dim), generator=gen)).bfloat16().to(dev)
    res_c = (torch.randn((bucket, 4, g.hidden), generator=gen) * 0.5).bfloat16().to(dev)
    keys_c = (torch.randn((bucket, 4, g.hidden), generator=gen) * 0.5).bfloat16().to(dev)
    kb = (torch.randn((4, g.hidden), generator=gen) * 0.2).bfloat16().to(dev)
    val_c = (torch.randn((bucket, g.hidden), generator=gen) * 0.5).bfloat16().to(dev)
    vb = (torch.randn((g.hidden,), generator=gen) * 0.2).bfloat16().to(dev)
    nk = (0.5 + torch.rand((4, g.hidden), generator=gen)).bfloat16().to(dev)
    nq = (0.5 + torch.rand((4, g.hidden), generator=gen)).bfloat16().to(dev)
    pg = (0.5 + torch.rand((g.hidden,), generator=gen)).bfloat16().to(dev)
    hs = (torch.randn((4, g.hidden), generator=gen) * 0.2).bfloat16().to(dev)
    masked_c = torch.zeros((bucket,), dtype=torch.uint8, device=dev)
    masked_c[0] = 1
    masked_c[3] = 1

    for live in (0, 1, 5, bucket):
        d_live.fill_(live)
        raw = raw_c.clone()
        res = res_c.clone()
        keys = keys_c.clone()
        val = val_c.clone()
        masked = masked_c.clone()
        if live < bucket:
            raw[live:].fill_(float("nan"))
            keys[live:].fill_(float("nan"))
            val[live:].fill_(float("nan"))
            res[live:].fill_(float("nan"))
            masked[live:].fill_(0)  # Active-looking masked=0 on padded rows MUST still be skipped!
        out_hn = torch.full((bucket, g.heads * g.head_dim), float("nan"), dtype=torch.bfloat16, device=dev)
        hn_lv.launch(raw, w_hn, out_hn, d_live, scalars=(bucket,))
        ga_lv.launch(res, keys, kb, val, vb, nk, nq, pg, hs, masked, d_live, scalars=(bucket,))
        torch.cuda.synchronize()
        if live > 0:
            ref_hn = torch.empty((live, g.heads * g.head_dim), dtype=torch.bfloat16, device=dev)
            hn_ex.launch(raw_c[:live], w_hn, ref_hn, scalars=(live,))
            ref_res = res_c[:live].clone()
            ga_ex.launch(ref_res, keys_c[:live], kb, val_c[:live], vb, nk, nq, pg, hs, masked_c[:live], scalars=(live,))
            torch.cuda.synchronize()
            _assert_bits_equal(out_hn[:live], ref_hn, f"engram_head_norm live={live}")
            _assert_bits_equal(res[:live], ref_res, f"engram_gate_add live={live}")
            _assert_bits_equal(res[0], res_c[0], f"engram_gate_add masked=1 row0 live={live}")
        if live < bucket:
            assert torch.isnan(out_hn[live:].float()).all(), f"engram_head_norm touched tail live={live}"
            assert torch.isnan(res[live:].float()).all(), f"engram_gate_add touched tail live={live}"

    # Clamping: > bucket -> bucket, negative (as int32) -> 0, NULL -> bucket
    ref_hn_full = torch.empty((bucket, g.heads * g.head_dim), dtype=torch.bfloat16, device=dev)
    hn_ex.launch(raw_c, w_hn, ref_hn_full, scalars=(bucket,))
    for label, ptr_arg in (
        ("gt_bucket", torch.tensor([999], dtype=torch.int32, device=dev)),
        ("null", _null_u32_ptr()),
    ):
        out_hn = torch.full_like(ref_hn_full, float("nan"))
        hn_lv.launch(raw_c, w_hn, out_hn, ptr_arg, scalars=(bucket,))
        torch.cuda.synchronize()
        _assert_bits_equal(out_hn, ref_hn_full, f"engram_head_norm clamp {label}")

    out_neg = torch.full_like(ref_hn_full, float("nan"))
    hn_lv.launch(raw_c, w_hn, out_neg, torch.tensor([-7], dtype=torch.int32, device=dev), scalars=(bucket,))
    torch.cuda.synchronize()
    assert torch.isnan(out_neg.float()).all(), "negative live_rows must clamp to 0"


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_hy4_ihc_live_rows_gpu_bitwise_and_clamping():
    """Bitwise 0.0 parity, sentinel preservation, chunked H=6144 & clamping across all 6 hy4_ihc compilers."""
    import torch
    from b12x.integration.cuteafd.hy4_ihc import (
        HY4_FLASH_IHC,
        HY4_IHC,
        Hy4IhcGeometry,
        compile_hy4_hc_head_aot,
        compile_hy4_ihc_norm_post_aot,
        compile_hy4_ihc_norm_post_pre_aot,
        compile_hy4_ihc_post_aot,
        compile_hy4_ihc_post_pre_aot,
        compile_hy4_ihc_pre_aot,
    )

    dev = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(35402)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    # 1. ihc_pre, ihc_post_pre, ihc_post, hc_head across H=3072 (tiled), H=6144 (tiled+chunked), H=1024 (fallback)
    for g_ihc, buckets, live_sets in (
        (HY4_FLASH_IHC, (16, 80), ((0, 1, 5, 16), (0, 1, 17, 64, 73, 80))),
        (HY4_IHC, (16, 80), ((0, 1, 5, 16), (0, 1, 17, 64, 73, 80))),
        (Hy4IhcGeometry(hidden=1024), (16,), ((0, 1, 5, 16),)),
    ):
        h = g_ihc.hidden
        pre_ex = compile_hy4_ihc_pre_aot(g_ihc, live_rows=False)
        pre_lv = compile_hy4_ihc_pre_aot(g_ihc, live_rows=True)
        pp_ex = compile_hy4_ihc_post_pre_aot(g_ihc, live_rows=False)
        pp_lv = compile_hy4_ihc_post_pre_aot(g_ihc, live_rows=True)
        post_ex = compile_hy4_ihc_post_aot(g_ihc, live_rows=False)
        post_lv = compile_hy4_ihc_post_aot(g_ihc, live_rows=True)
        hd_ex = compile_hy4_hc_head_aot(g_ihc, store_collapsed=(h == 6144), live_rows=False)
        hd_lv = compile_hy4_hc_head_aot(g_ihc, store_collapsed=(h == 6144), live_rows=True)

        fn = (torch.randn((8, 4 * h), generator=gen) * 0.02).float().to(dev)
        scale = torch.tensor([0.3, 0.7], dtype=torch.float32, device=dev)
        base = (torch.randn((8,), generator=gen) * 0.2).float().to(dev)
        norm = (0.5 + torch.rand((h,), generator=gen)).bfloat16().to(dev)
        hfn = (torch.randn((4, 4 * h), generator=gen) * 0.02).float().to(dev)
        hscale = torch.tensor([0.5], dtype=torch.float32, device=dev)
        hbase = (torch.randn((4,), generator=gen) * 0.2).float().to(dev)

        for bucket, lives in zip(buckets, live_sets):
            r_c = (torch.randn((bucket, 4, h), generator=gen) * 0.5).bfloat16().to(dev)
            d_c = (torch.randn((bucket, h), generator=gen) * 0.5).bfloat16().to(dev)
            pp_c = (0.5 + torch.rand((bucket, 4), generator=gen)).float().to(dev)

            for live in lives:
                d_live.fill_(live)
                r = r_c.clone()
                d = d_c.clone()
                pp = pp_c.clone()
                if live < bucket:
                    r[live:].fill_(float("nan"))
                    d[live:].fill_(float("nan"))
                    pp[live:].fill_(float("nan"))

                p_out = torch.full((bucket, 4), float("nan"), dtype=torch.float32, device=dev)
                y_out = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
                pre_lv.launch(r, fn, scale, base, norm, p_out, y_out, d_live, scalars=(bucket,))

                r_pp = torch.full((bucket, 4, h), float("nan"), dtype=torch.bfloat16, device=dev)
                p_pp = torch.full((bucket, 4), float("nan"), dtype=torch.float32, device=dev)
                y_pp = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
                pp_lv.launch(d, r, pp, fn, scale, base, norm, r_pp, p_pp, y_pp, d_live, scalars=(bucket,))

                r_po = torch.full((bucket, 4, h), float("nan"), dtype=torch.bfloat16, device=dev)
                post_lv.launch(d, r, pp, r_po, d_live, scalars=(bucket,))

                col_h = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
                out_h = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
                hd_lv.launch(r, hfn, hscale, hbase, norm, col_h, out_h, d_live, scalars=(bucket,))
                torch.cuda.synchronize()

                if live > 0:
                    p_rf = torch.empty((live, 4), dtype=torch.float32, device=dev)
                    y_rf = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                    pre_ex.launch(r_c[:live], fn, scale, base, norm, p_rf, y_rf, scalars=(live,))

                    r_pp_rf = torch.empty((live, 4, h), dtype=torch.bfloat16, device=dev)
                    p_pp_rf = torch.empty((live, 4), dtype=torch.float32, device=dev)
                    y_pp_rf = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                    pp_ex.launch(d_c[:live], r_c[:live], pp_c[:live], fn, scale, base, norm, r_pp_rf, p_pp_rf, y_pp_rf, scalars=(live,))

                    r_po_rf = torch.empty((live, 4, h), dtype=torch.bfloat16, device=dev)
                    post_ex.launch(d_c[:live], r_c[:live], pp_c[:live], r_po_rf, scalars=(live,))

                    col_rf = torch.full((live, h), float("nan"), dtype=torch.bfloat16, device=dev)
                    out_rf = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                    hd_ex.launch(r_c[:live], hfn, hscale, hbase, norm, col_rf, out_rf, scalars=(live,))
                    torch.cuda.synchronize()

                    tag = f"h={h} b={bucket} live={live}"
                    _assert_bits_equal(p_out[:live], p_rf, f"ihc_pre post {tag}")
                    _assert_bits_equal(y_out[:live], y_rf, f"ihc_pre y {tag}")
                    _assert_bits_equal(r_pp[:live], r_pp_rf, f"ihc_post_pre r {tag}")
                    _assert_bits_equal(p_pp[:live], p_pp_rf, f"ihc_post_pre post {tag}")
                    _assert_bits_equal(y_pp[:live], y_pp_rf, f"ihc_post_pre y {tag}")
                    _assert_bits_equal(r_po[:live], r_po_rf, f"ihc_post r {tag}")
                    _assert_bits_equal(out_h[:live], out_rf, f"hc_head out {tag}")
                    if h == 6144:
                        _assert_bits_equal(col_h[:live], col_rf, f"hc_head collapsed {tag}")
                if live < bucket:
                    assert torch.isnan(p_out[live:]).all() and torch.isnan(y_out[live:].float()).all()
                    assert torch.isnan(r_pp[live:].float()).all() and torch.isnan(p_pp[live:]).all() and torch.isnan(y_pp[live:].float()).all()
                    assert torch.isnan(r_po[live:].float()).all()
                    assert torch.isnan(out_h[live:].float()).all()
                    if h == 6144:
                        assert torch.isnan(col_h[live:].float()).all()

    # 2. ihc_norm_post_pre & ihc_norm_post (H=3072) across ALL dispatch boundaries (1 / 2 / 3..6 / 7+ / >64)
    h = 3072
    npp_ex = compile_hy4_ihc_norm_post_pre_aot(HY4_FLASH_IHC, live_rows=False)
    npp_lv = compile_hy4_ihc_norm_post_pre_aot(HY4_FLASH_IHC, live_rows=True)
    np_ex = compile_hy4_ihc_norm_post_aot(HY4_FLASH_IHC, live_rows=False)
    np_lv = compile_hy4_ihc_norm_post_aot(HY4_FLASH_IHC, live_rows=True)

    fn = (torch.randn((8, 4 * h), generator=gen) * 0.02).float().to(dev)
    scale = torch.tensor([0.3, 0.7], dtype=torch.float32, device=dev)
    base = (torch.randn((8,), generator=gen) * 0.2).float().to(dev)
    norm = (0.5 + torch.rand((h,), generator=gen)).bfloat16().to(dev)
    dnw = (0.5 + torch.rand((h,), generator=gen)).bfloat16().to(dev)

    for bucket, lives in (
        (4, (0, 1, 2, 3, 4)),
        (8, (0, 1, 2, 3, 5, 6, 7, 8)),
        (16, (0, 1, 2, 3, 5, 6, 7, 16)),
        (64, (0, 1, 2, 3, 5, 6, 7, 16, 64)),
        (80, (0, 1, 2, 6, 7, 17, 64, 80)),
    ):
        r_c = (torch.randn((bucket, 4, h), generator=gen) * 0.5).bfloat16().to(dev)
        d_c = (torch.randn((bucket, h), generator=gen) * 0.5).bfloat16().to(dev)
        pp_c = (0.5 + torch.rand((bucket, 4), generator=gen)).float().to(dev)
        for live in lives:
            d_live.fill_(live)
            r, d, pp = r_c.clone(), d_c.clone(), pp_c.clone()
            if live < bucket:
                r[live:].fill_(float("nan"))
                d[live:].fill_(float("nan"))
                pp[live:].fill_(float("nan"))

            r_npp = torch.full((bucket, 4, h), float("nan"), dtype=torch.bfloat16, device=dev)
            p_npp = torch.full((bucket, 4), float("nan"), dtype=torch.float32, device=dev)
            y_npp = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
            sc = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
            npp_lv.launch(d, dnw, r, pp, fn, scale, base, norm, r_npp, p_npp, y_npp, sc, d_live, scalars=(bucket,))

            r_np = torch.full((bucket, 4, h), float("nan"), dtype=torch.bfloat16, device=dev)
            np_lv.launch(d, dnw, r, pp, r_np, d_live, scalars=(bucket,))
            torch.cuda.synchronize()

            if live > 0:
                r_np_rf = torch.empty((live, 4, h), dtype=torch.bfloat16, device=dev)
                np_ex.launch(d_c[:live], dnw, r_c[:live], pp_c[:live], r_np_rf, scalars=(live,))
                r_npp_rf = torch.empty((live, 4, h), dtype=torch.bfloat16, device=dev)
                p_npp_rf = torch.empty((live, 4), dtype=torch.float32, device=dev)
                y_npp_rf = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                sc_rf = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                npp_ex.launch(
                    d_c[:live], dnw, r_c[:live], pp_c[:live], fn, scale, base, norm,
                    r_npp_rf, p_npp_rf, y_npp_rf, sc_rf, scalars=(live,),
                )
                torch.cuda.synchronize()
                _assert_bits_equal(r_np[:live], r_np_rf, f"ihc_norm_post b={bucket} live={live}")
                _assert_bits_equal(r_npp[:live], r_npp_rf, f"ihc_norm_post_pre r b={bucket} live={live}")
                _assert_bits_equal(p_npp[:live], p_npp_rf, f"ihc_norm_post_pre post b={bucket} live={live}")
                _assert_bits_equal(y_npp[:live], y_npp_rf, f"ihc_norm_post_pre y b={bucket} live={live}")
            if live < bucket:
                assert torch.isnan(r_np[live:].float()).all()
                assert torch.isnan(r_npp[live:].float()).all() and torch.isnan(p_npp[live:]).all() and torch.isnan(y_npp[live:].float()).all()
                assert torch.isnan(sc[live:].float()).all()

    # 2b. Non-vacuous adversarial BF16 rounding-midpoint test across 1 / 2 / 3..6 / 7+ boundaries:
    # x[0]=4096.0 + x[1]=x1 puts warp-0 sum in [2^24, 2^25) (ULP=2.0, even tie-to-0 at 1.0) while
    # warps 1..11 hold 0.0625 (warp sum = 1.0 exact): eff=7 swallows all 11 warps (+0), eff=3..6
    # accumulates +8, eff=1 accumulates +10, eff=2 accumulates +12. Placing 248 tiny (x, w) BF16
    # pairs (~1e-4, zero effect on sum-of-squares) nearest to BF16 half-ULP midpoints in cols 8..255
    # forces all 4 exact non-live groupings (1, 2, 3..6, 7+) to produce 4 distinct BF16 outputs!
    adv_b = 16
    xs_cand = torch.tensor(
        [0x3880 + m for m in range(128)], dtype=torch.uint16
    ).view(torch.bfloat16).float()
    ws_cand = torch.tensor(
        [0x3F80 + m for m in range(128)], dtype=torch.uint16
    ).view(torch.bfloat16).float()
    group_sigs: dict[int, list[bytes]] = {L: [] for L in (1, 2, 3, 7)}
    for x1_val in (792.0, 1536.0, 1776.0, 2912.0):
        adv_d = torch.zeros((adv_b, h), dtype=torch.bfloat16, device=dev)
        row0 = torch.full((h,), 0.0625, dtype=torch.bfloat16)
        row0[0] = 4096.0
        row0[1] = x1_val
        row0[2:256] = 0.0
        inv_est = torch.rsqrt(torch.tensor((4096.0 * 4096.0 + x1_val * x1_val) / float(h) + HY4_FLASH_IHC.rms_eps, dtype=torch.float32))
        prod_u32 = ((xs_cand[:, None] * inv_est) * ws_cand[None, :]).view(torch.int32)
        low16 = prod_u32 & 0xFFFF
        dist = (low16 - 0x8000).abs().reshape(-1)
        top = torch.argsort(dist)[:248]
        row0[8:256] = xs_cand[top // 128].bfloat16()
        adv_dnw = torch.ones((h,), dtype=torch.bfloat16)
        adv_dnw[8:256] = ws_cand[top % 128].bfloat16()
        adv_dnw = adv_dnw.to(dev)
        adv_d[0] = row0.to(dev)
        adv_d[1:] = (torch.randn((adv_b - 1, h), generator=gen) * 0.5).bfloat16().to(dev)
        adv_r = torch.zeros((adv_b, 4, h), dtype=torch.bfloat16, device=dev)
        adv_pp = torch.ones((adv_b, 4), dtype=torch.float32, device=dev)
        exact_refs_adv = {}
        for L in (1, 2, 3, 5, 6, 7):
            rr = torch.empty((L, 4, h), dtype=torch.bfloat16, device=dev)
            pr = torch.empty((L, 4), dtype=torch.float32, device=dev)
            yr = torch.empty((L, h), dtype=torch.bfloat16, device=dev)
            sr = torch.empty((L, h), dtype=torch.bfloat16, device=dev)
            npp_ex.launch(adv_d[:L], adv_dnw, adv_r[:L], adv_pp[:L], fn, scale, base, norm, rr, pr, yr, sr, scalars=(L,))
            torch.cuda.synchronize()
            exact_refs_adv[L] = (rr, pr, yr)
        for L in (1, 2, 3, 7):
            group_sigs[L].append(exact_refs_adv[L][0][0, 0].view(torch.uint16).cpu().numpy().tobytes())
        for bucket in (4, 8, 16, 64, 80):
            d_pad = torch.cat([adv_d, torch.zeros((max(0, bucket - adv_b), h), dtype=torch.bfloat16, device=dev)], dim=0)[:bucket]
            r_pad = torch.zeros((bucket, 4, h), dtype=torch.bfloat16, device=dev)
            pp_pad = torch.ones((bucket, 4), dtype=torch.float32, device=dev)
            for L in (1, 2, 3, 5, 6, 7):
                if L > bucket:
                    continue
                d_live.fill_(L)
                d_in, r_in, pp_in = d_pad.clone(), r_pad.clone(), pp_pad.clone()
                if L < bucket:
                    d_in[L:].fill_(float("nan"))
                    r_in[L:].fill_(float("nan"))
                    pp_in[L:].fill_(float("nan"))
                rr_lv = torch.full((bucket, 4, h), float("nan"), dtype=torch.bfloat16, device=dev)
                pr_lv = torch.full((bucket, 4), float("nan"), dtype=torch.float32, device=dev)
                yr_lv = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
                sc_lv = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
                npp_lv.launch(d_in, adv_dnw, r_in, pp_in, fn, scale, base, norm, rr_lv, pr_lv, yr_lv, sc_lv, d_live, scalars=(bucket,))
                torch.cuda.synchronize()
                rr_ex, pr_ex, yr_ex = exact_refs_adv[L]
                _assert_bits_equal(rr_lv[:L], rr_ex, f"adv({x1_val}) ihc_norm_post_pre r b={bucket} live={L}")
                _assert_bits_equal(pr_lv[:L], pr_ex, f"adv({x1_val}) ihc_norm_post_pre post b={bucket} live={L}")
                _assert_bits_equal(yr_lv[:L], yr_ex, f"adv({x1_val}) ihc_norm_post_pre y b={bucket} live={L}")
                if L < bucket:
                    assert torch.isnan(rr_lv[L:].float()).all() and torch.isnan(pr_lv[L:]).all() and torch.isnan(yr_lv[L:].float()).all()
                    assert torch.isnan(sc_lv[L:].float()).all()
    distinct_groups = {tuple(group_sigs[L]) for L in (1, 2, 3, 7)}
    assert len(distinct_groups) == 4, (
        f"adversarial RMSNorm midpoint test must distinguish all 4 non-live groupings (1/2/3..6/7+), got {len(distinct_groups)}"
    )

    # Clamping (> bucket, negative, NULL) on ihc_norm_post
    r_c = (torch.randn((16, 4, h), generator=gen) * 0.5).bfloat16().to(dev)
    d_c = (torch.randn((16, h), generator=gen) * 0.5).bfloat16().to(dev)
    pp_c = (0.5 + torch.rand((16, 4), generator=gen)).float().to(dev)
    r_ref = torch.empty_like(r_c)
    np_ex.launch(d_c, dnw, r_c, pp_c, r_ref, scalars=(16,))
    for label, ptr_arg in (("gt", torch.tensor([500], dtype=torch.int32, device=dev)), ("null", _null_u32_ptr())):
        out = torch.full_like(r_c, float("nan"))
        np_lv.launch(d_c, dnw, r_c, pp_c, out, ptr_arg, scalars=(16,))
        torch.cuda.synchronize()
        _assert_bits_equal(out, r_ref, f"ihc_norm_post clamp {label}")
    out_neg = torch.full_like(r_c, float("nan"))
    np_lv.launch(d_c, dnw, r_c, pp_c, out_neg, torch.tensor([-9], dtype=torch.int32, device=dev), scalars=(16,))
    torch.cuda.synchronize()
    assert torch.isnan(out_neg.float()).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_hy4_ihc_live_rows_pdl_producer_ordering_gpu():
    """Non-vacuous PDL producer-ordering regression test for all 5 use_pdl=True hy4_ihc *_live kernels.

    A PDL producer calls ``griddepcontrol_launch_dependents()`` immediately, spins via ``%clock64``
    while ``*d_live_rows`` and input payload still contain stale/poison values, then publishes the
    real payload and real ``*d_live_rows``. Every PDL ``hy4_ihc`` consumer must block at
    ``griddepcontrol_wait()`` before reading ``*d_live_rows`` and produce 0.0-diff output on
    both ``stale 0 -> 7`` and ``stale 16 -> 3`` transitions.
    """
    import torch

    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
    from b12x.integration.cuteafd.hy4_ihc import (
        HY4_FLASH_IHC,
        compile_hy4_ihc_norm_post_aot,
        compile_hy4_ihc_norm_post_pre_aot,
        compile_hy4_ihc_post_aot,
        compile_hy4_ihc_post_pre_aot,
        compile_hy4_ihc_pre_aot,
    )

    prod = compile_program(
        _DelayedPdlProducer(),
        name="test_hy4_pdl_delayed_producer_354",
        operands=(
            Operand("live_ptr", torch.uint32, "[1]", "inout", align=4),
            Operand("dst_buf", torch.uint32, "[n_u32]", "out", align=4),
            Operand("src_buf", torch.uint32, "[n_u32]", align=4),
        ),
        scalars=(Scalar("new_live"), Scalar("n_u32"), Scalar("delay_cycles")),
        key=("test_hy4_pdl_delayed_producer_354_v2",),
        geometry={},
    )
    probe_nowait = compile_program(
        _NoWaitPdlProbeConsumer(),
        name="test_hy4_pdl_nowait_probe_354",
        operands=(
            Operand("live_ptr", torch.uint32, "[1]", align=4),
            Operand("observed_out", torch.uint32, "[1]", "out", align=4),
        ),
        scalars=(),
        key=("test_hy4_pdl_nowait_probe_354_v1",),
        geometry={},
    )

    dev = torch.device("cuda")
    # Non-vacuous positive control (skipped only when compute-sanitizer serializes PDL launches):
    # prove _DelayedPdlProducer genuinely triggers concurrent dependent launch on SM12x so a consumer
    # missing griddepcontrol_wait() DOES observe the stale *d_live_rows=0!
    if not os.environ.get("HY4_UNDER_SANITIZER"):
        probe_live = torch.zeros((1,), dtype=torch.uint32, device=dev)
        probe_obs = torch.full((1,), 99, dtype=torch.uint32, device=dev)
        probe_buf = torch.zeros((64,), dtype=torch.uint32, device=dev)
        saw_stale = False
        for _ in range(16):
            probe_live.fill_(0)
            probe_obs.fill_(99)
            prod.launch(probe_live, probe_buf, probe_buf, scalars=(7, 64, 4_000_000))
            probe_nowait.launch(probe_live, probe_obs, scalars=())
            torch.cuda.synchronize()
            if int(probe_obs.item()) == 0:
                saw_stale = True
                break
        assert saw_stale, (
            "PDL control probe never observed stale *d_live_rows=0; PDL concurrent launch did not trigger"
        )
    gen = torch.Generator(device="cpu").manual_seed(35403)
    h = 3072
    bucket = 16
    delay_cycles = 1_500_000  # ~0.75 ms spin after griddepcontrol_launch_dependents()

    pre_ex = compile_hy4_ihc_pre_aot(HY4_FLASH_IHC, live_rows=False)
    pre_lv = compile_hy4_ihc_pre_aot(HY4_FLASH_IHC, live_rows=True)
    pp_ex = compile_hy4_ihc_post_pre_aot(HY4_FLASH_IHC, live_rows=False)
    pp_lv = compile_hy4_ihc_post_pre_aot(HY4_FLASH_IHC, live_rows=True)
    post_ex = compile_hy4_ihc_post_aot(HY4_FLASH_IHC, live_rows=False)
    post_lv = compile_hy4_ihc_post_aot(HY4_FLASH_IHC, live_rows=True)
    npp_ex = compile_hy4_ihc_norm_post_pre_aot(HY4_FLASH_IHC, live_rows=False)
    npp_lv = compile_hy4_ihc_norm_post_pre_aot(HY4_FLASH_IHC, live_rows=True)
    np_ex = compile_hy4_ihc_norm_post_aot(HY4_FLASH_IHC, live_rows=False)
    np_lv = compile_hy4_ihc_norm_post_aot(HY4_FLASH_IHC, live_rows=True)

    r_clean = (torch.randn((bucket, 4, h), generator=gen) * 0.5).bfloat16().to(dev)
    d_clean = (torch.randn((bucket, h), generator=gen) * 0.5).bfloat16().to(dev)
    pp_clean = (0.5 + torch.rand((bucket, 4), generator=gen)).float().to(dev)
    fn = (torch.randn((8, 4 * h), generator=gen) * 0.02).float().to(dev)
    scale = torch.tensor([0.3, 0.7], dtype=torch.float32, device=dev)
    base = (torch.randn((8,), generator=gen) * 0.2).float().to(dev)
    norm = (0.5 + torch.rand((h,), generator=gen)).bfloat16().to(dev)
    dnw = (0.5 + torch.rand((h,), generator=gen)).bfloat16().to(dev)

    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)
    r_work = torch.empty_like(r_clean)
    d_work = torch.empty_like(d_clean)
    r_u32 = r_clean.view(torch.uint32).reshape(-1)
    d_u32 = d_clean.view(torch.uint32).reshape(-1)

    for stale, target in ((0, 7), (16, 3)):
        r_src = r_clean.clone()
        d_src = d_clean.clone()
        r_src[target:].fill_(float("nan"))
        d_src[target:].fill_(float("nan"))
        r_src_u32 = r_src.view(torch.uint32).reshape(-1)
        d_src_u32 = d_src.view(torch.uint32).reshape(-1)
        pp_in = pp_clean.clone()
        pp_in[target:].fill_(float("nan"))

        # Exact references for target rows
        p_rf = torch.empty((target, 4), dtype=torch.float32, device=dev)
        y_rf = torch.empty((target, h), dtype=torch.bfloat16, device=dev)
        pre_ex.launch(r_clean[:target], fn, scale, base, norm, p_rf, y_rf, scalars=(target,))

        r_pp_rf = torch.empty((target, 4, h), dtype=torch.bfloat16, device=dev)
        p_pp_rf = torch.empty((target, 4), dtype=torch.float32, device=dev)
        y_pp_rf = torch.empty((target, h), dtype=torch.bfloat16, device=dev)
        pp_ex.launch(d_clean[:target], r_clean[:target], pp_clean[:target], fn, scale, base, norm, r_pp_rf, p_pp_rf, y_pp_rf, scalars=(target,))

        r_po_rf = torch.empty((target, 4, h), dtype=torch.bfloat16, device=dev)
        post_ex.launch(d_clean[:target], r_clean[:target], pp_clean[:target], r_po_rf, scalars=(target,))

        r_npp_rf = torch.empty((target, 4, h), dtype=torch.bfloat16, device=dev)
        p_npp_rf = torch.empty((target, 4), dtype=torch.float32, device=dev)
        y_npp_rf = torch.empty((target, h), dtype=torch.bfloat16, device=dev)
        sc_rf = torch.empty((target, h), dtype=torch.bfloat16, device=dev)
        npp_ex.launch(
            d_clean[:target], dnw, r_clean[:target], pp_clean[:target], fn, scale, base, norm,
            r_npp_rf, p_npp_rf, y_npp_rf, sc_rf, scalars=(target,),
        )

        r_np_rf = torch.empty((target, 4, h), dtype=torch.bfloat16, device=dev)
        np_ex.launch(d_clean[:target], dnw, r_clean[:target], pp_clean[:target], r_np_rf, scalars=(target,))
        torch.cuda.synchronize()

        for rep in range(3):
            # 1. ihc_pre (producer publishes r_work + d_live)
            d_live.fill_(stale)
            r_work.fill_(float("nan"))
            p_out = torch.full((bucket, 4), float("nan"), dtype=torch.float32, device=dev)
            y_out = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
            prod.launch(d_live, r_work.view(torch.uint32).reshape(-1), r_src_u32, scalars=(target, r_u32.numel(), delay_cycles))
            pre_lv.launch(r_work, fn, scale, base, norm, p_out, y_out, d_live, scalars=(bucket,))
            torch.cuda.synchronize()
            _assert_bits_equal(p_out[:target], p_rf, f"pdl ihc_pre post {stale}->{target} rep={rep}")
            _assert_bits_equal(y_out[:target], y_rf, f"pdl ihc_pre y {stale}->{target} rep={rep}")
            assert torch.isnan(p_out[target:]).all() and torch.isnan(y_out[target:].float()).all()

            # 2. ihc_post_pre (producer publishes d_work + d_live)
            d_live.fill_(stale)
            d_work.fill_(float("nan"))
            r_out = torch.full((bucket, 4, h), float("nan"), dtype=torch.bfloat16, device=dev)
            p_out.fill_(float("nan"))
            y_out.fill_(float("nan"))
            prod.launch(d_live, d_work.view(torch.uint32).reshape(-1), d_src_u32, scalars=(target, d_u32.numel(), delay_cycles))
            pp_lv.launch(d_work, r_src, pp_in, fn, scale, base, norm, r_out, p_out, y_out, d_live, scalars=(bucket,))
            torch.cuda.synchronize()
            _assert_bits_equal(r_out[:target], r_pp_rf, f"pdl ihc_post_pre r {stale}->{target} rep={rep}")
            _assert_bits_equal(p_out[:target], p_pp_rf, f"pdl ihc_post_pre post {stale}->{target} rep={rep}")
            _assert_bits_equal(y_out[:target], y_pp_rf, f"pdl ihc_post_pre y {stale}->{target} rep={rep}")
            assert torch.isnan(r_out[target:].float()).all() and torch.isnan(p_out[target:]).all() and torch.isnan(y_out[target:].float()).all()

            # 3. ihc_post
            d_live.fill_(stale)
            d_work.fill_(float("nan"))
            r_out.fill_(float("nan"))
            prod.launch(d_live, d_work.view(torch.uint32).reshape(-1), d_src_u32, scalars=(target, d_u32.numel(), delay_cycles))
            post_lv.launch(d_work, r_src, pp_in, r_out, d_live, scalars=(bucket,))
            torch.cuda.synchronize()
            _assert_bits_equal(r_out[:target], r_po_rf, f"pdl ihc_post r {stale}->{target} rep={rep}")
            assert torch.isnan(r_out[target:].float()).all()

            # 4. ihc_norm_post_pre
            d_live.fill_(stale)
            d_work.fill_(float("nan"))
            r_out.fill_(float("nan"))
            p_out.fill_(float("nan"))
            y_out.fill_(float("nan"))
            sc = torch.full((bucket, h), float("nan"), dtype=torch.bfloat16, device=dev)
            prod.launch(d_live, d_work.view(torch.uint32).reshape(-1), d_src_u32, scalars=(target, d_u32.numel(), delay_cycles))
            npp_lv.launch(d_work, dnw, r_src, pp_in, fn, scale, base, norm, r_out, p_out, y_out, sc, d_live, scalars=(bucket,))
            torch.cuda.synchronize()
            _assert_bits_equal(r_out[:target], r_npp_rf, f"pdl ihc_norm_post_pre r {stale}->{target} rep={rep}")
            _assert_bits_equal(p_out[:target], p_npp_rf, f"pdl ihc_norm_post_pre post {stale}->{target} rep={rep}")
            _assert_bits_equal(y_out[:target], y_npp_rf, f"pdl ihc_norm_post_pre y {stale}->{target} rep={rep}")
            assert torch.isnan(r_out[target:].float()).all() and torch.isnan(p_out[target:]).all() and torch.isnan(y_out[target:].float()).all()

            # 5. ihc_norm_post
            d_live.fill_(stale)
            d_work.fill_(float("nan"))
            r_out.fill_(float("nan"))
            prod.launch(d_live, d_work.view(torch.uint32).reshape(-1), d_src_u32, scalars=(target, d_u32.numel(), delay_cycles))
            np_lv.launch(d_work, dnw, r_src, pp_in, r_out, d_live, scalars=(bucket,))
            torch.cuda.synchronize()
            _assert_bits_equal(r_out[:target], r_np_rf, f"pdl ihc_norm_post r {stale}->{target} rep={rep}")
            assert torch.isnan(r_out[target:].float()).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_hy4_indexer_live_rows_gpu_bitwise_and_clamping():
    """Bitwise 0.0 parity, negative-slot skips, 0-candidate rows, kernel_1row/8row & clamping across all 8 indexer kernels."""
    import torch
    from b12x.integration.cuteafd.hy4_indexer import (
        HY4_FLASH_INDEXER,
        HY4_INDEXER,
        compile_hy4_index_post_aot,
        compile_hy4_indexer_expand_slots_aot,
        compile_hy4_indexer_merge_expand_owned_aot,
        compile_hy4_indexer_pool_group_aot,
        compile_hy4_indexer_query_rope_aot,
        compile_hy4_indexer_score_groups_aot,
        compile_hy4_indexer_scored_topk_aot,
        compile_hy4_indexer_topk_expand_aot,
    )

    dev = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(35404)
    g = HY4_FLASH_INDEXER
    inv_freq = _inv_freq(10_000_000.0, dev)
    bucket = 16
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    # 1. query_rope
    qr_ex = compile_hy4_indexer_query_rope_aot(g, live_rows=False)
    qr_lv = compile_hy4_indexer_query_rope_aot(g, live_rows=True)
    q_raw_c = (torch.randn((bucket, 16, 128), generator=gen) * 0.4).bfloat16().to(dev)
    w_raw_c = (torch.randn((bucket, 16), generator=gen) * 0.4).bfloat16().to(dev)
    pos_c = _thw(torch.arange(10, 10 + bucket, dtype=torch.int64, device=dev))
    for live in (0, 1, 5, bucket):
        d_live.fill_(live)
        q_raw, w_raw, pos = q_raw_c.clone(), w_raw_c.clone(), pos_c.clone()
        if live < bucket:
            q_raw[live:].fill_(float("nan"))
            w_raw[live:].fill_(float("nan"))
            pos[live:].fill_(999_999_999)
        qo = torch.full((bucket, 16, 128), float("nan"), dtype=torch.bfloat16, device=dev)
        wo = torch.full((bucket, 16), float("nan"), dtype=torch.float32, device=dev)
        qr_lv.launch(q_raw, w_raw, pos, inv_freq, qo, wo, d_live, scalars=(bucket,))
        torch.cuda.synchronize()
        if live > 0:
            qo_rf = torch.empty((live, 16, 128), dtype=torch.bfloat16, device=dev)
            wo_rf = torch.empty((live, 16), dtype=torch.float32, device=dev)
            qr_ex.launch(q_raw_c[:live], w_raw_c[:live], pos_c[:live], inv_freq, qo_rf, wo_rf, scalars=(live,))
            torch.cuda.synchronize()
            _assert_bits_equal(qo[:live], qo_rf, f"indexer_query_rope q live={live}")
            _assert_bits_equal(wo[:live], wo_rf, f"indexer_query_rope w live={live}")
        if live < bucket:
            assert torch.isnan(qo[live:].float()).all() and torch.isnan(wo[live:]).all()

    # 2. pool_group (with active slot==-1 skip + padded sentinel page)
    pg_ex = compile_hy4_indexer_pool_group_aot(g, live_rows=False)
    pg_lv = compile_hy4_indexer_pool_group_aot(g, live_rows=True)
    tokens_c = (torch.randn((bucket, 4, 128), generator=gen) * 0.4).bfloat16().to(dev)
    w_kv = (torch.randn((128, 128), generator=gen) * 0.1).float().to(dev)
    w_kg = (torch.randn((128, 128), generator=gen) * 0.1).float().to(dev)
    ape = (torch.randn((4, 128), generator=gen) * 0.2).float().to(dev)
    kn = (0.5 + torch.rand((128,), generator=gen)).float().to(dev)
    gpos_c = _thw(torch.arange(bucket, dtype=torch.int64, device=dev) * 4)
    gslots_c = torch.arange(bucket, dtype=torch.int64, device=dev)
    gslots_c[0] = -1  # Active negative-slot skip must be preserved!
    for live in (0, 1, 5, bucket):
        d_live.fill_(live)
        toks, gp, gs = tokens_c.clone(), gpos_c.clone(), gslots_c.clone()
        if live < bucket:
            toks[live:].fill_(float("nan"))
            gs[live:] = 2 * (g.page_rows // g.compress_ratio) + torch.arange(bucket - live, dtype=torch.int64, device=dev)
        cache_lv = torch.full((4, g.page_bytes), 0xA5, dtype=torch.uint8, device=dev)
        pg_lv.launch(toks, w_kv, w_kg, ape, kn, gp, gs, inv_freq, cache_lv, d_live, scalars=(bucket,))
        cache_ex = torch.full((4, g.page_bytes), 0xA5, dtype=torch.uint8, device=dev)
        if live > 0:
            pg_ex.launch(tokens_c[:live], w_kv, w_kg, ape, kn, gpos_c[:live], gslots_c[:live], inv_freq, cache_ex, scalars=(live,))
        torch.cuda.synchronize()
        assert torch.equal(cache_lv, cache_ex), f"indexer_pool_group live={live}"
        if live < bucket:
            assert (cache_lv[2] == 0xA5).all(), f"indexer_pool_group padded touched sentinel page live={live}"

    # Build a populated group cache for score_groups (4 pages = 64 groups)
    n_groups = 64
    gc_tokens = (torch.randn((n_groups, 4, 128), generator=gen) * 0.4).bfloat16().to(dev)
    group_cache = torch.zeros((4, g.page_bytes), dtype=torch.uint8, device=dev)
    pg_ex.launch(
        gc_tokens, w_kv, w_kg, ape, kn, _thw(torch.arange(n_groups, dtype=torch.int64, device=dev) * 4),
        torch.arange(n_groups, dtype=torch.int64, device=dev), inv_freq, group_cache, scalars=(n_groups,),
    )
    torch.cuda.synchronize()

    # 3. score_groups (BOTH bucket=1 -> kernel_1row AND bucket=16 -> kernel_8row + live=1 cross-kernel match + max_lim==0!)
    sg_ex = compile_hy4_indexer_score_groups_aot(g, live_rows=False)
    sg_lv = compile_hy4_indexer_score_groups_aot(g, live_rows=True)
    q_rot_c = (torch.randn((bucket, 16, 128), generator=gen) * 0.4).bfloat16().to(dev)
    wts_c = (torch.randn((bucket, 16), generator=gen) * 0.4).float().to(dev)
    pt_c = torch.tensor([[0, 1, 2, 3]] * bucket, dtype=torch.int32, device=dev)
    lims_c = torch.tensor([0, 7, 16, 31, 48, 64, 0, 19, 32, 5, 64, 12, 0, 44, 63, 25], dtype=torch.int32, device=dev)
    # 3a. bucket=1 (kernel_1row)
    for live in (0, 1):
        d_live.fill_(live)
        sc_lv = torch.full((1, n_groups), float("nan"), dtype=torch.float32, device=dev)
        q1 = q_rot_c[:1].clone()
        pt1 = pt_c[:1].clone()
        lim1 = torch.tensor([31], dtype=torch.int32, device=dev)
        if live == 0:
            q1.fill_(float("nan"))
            pt1.fill_(999_999)
            lim1.fill_(999_999)
        sg_lv.launch(q1, wts_c[:1], group_cache, pt1, lim1, sc_lv, d_live, scalars=(1, n_groups, 4))
        torch.cuda.synchronize()
        if live == 0:
            assert torch.isnan(sc_lv).all()
        else:
            sc_ex = torch.empty((1, n_groups), dtype=torch.float32, device=dev)
            sg_ex.launch(q_rot_c[:1], wts_c[:1], group_cache, pt_c[:1], lim1, sc_ex, scalars=(1, n_groups, 4))
            torch.cuda.synchronize()
            _assert_bits_equal(sc_lv, sc_ex, "indexer_score_groups bucket=1 live=1")
    # 3b. bucket=16 (kernel_8row) across live in (0, 1, 5, 9, 16), plus all-zero active limits
    for live in (0, 1, 5, 9, bucket):
        d_live.fill_(live)
        qr = q_rot_c.clone()
        wt = wts_c.clone()
        pt = pt_c.clone()
        lim = lims_c.clone()
        if live < bucket:
            qr[live:].fill_(float("nan"))
            wt[live:].fill_(float("nan"))
            pt[live:].fill_(999_999)
            lim[live:].fill_(n_groups)
        sc_lv = torch.full((bucket, n_groups), float("nan"), dtype=torch.float32, device=dev)
        sg_lv.launch(qr, wt, group_cache, pt, lim, sc_lv, d_live, scalars=(bucket, n_groups, 4))
        torch.cuda.synchronize()
        if live > 0:
            sc_ex = torch.empty((live, n_groups), dtype=torch.float32, device=dev)
            sg_ex.launch(q_rot_c[:live], wts_c[:live], group_cache, pt_c[:live], lims_c[:live], sc_ex, scalars=(live, n_groups, 4))
            torch.cuda.synchronize()
            _assert_bits_equal(sc_lv[:live], sc_ex, f"indexer_score_groups b=16 live={live}")
        if live < bucket:
            assert torch.isnan(sc_lv[live:]).all(), f"indexer_score_groups touched tail live={live}"

    # 4. topk_expand, scored_topk, merge_expand_owned, expand_slots
    te_ex = compile_hy4_indexer_topk_expand_aot(g, live_rows=False)
    te_lv = compile_hy4_indexer_topk_expand_aot(g, live_rows=True)
    st_ex = compile_hy4_indexer_scored_topk_aot(g, live_rows=False)
    st_lv = compile_hy4_indexer_scored_topk_aot(g, live_rows=True)
    me_ex = compile_hy4_indexer_merge_expand_owned_aot(g, live_rows=False)
    me_lv = compile_hy4_indexer_merge_expand_owned_aot(g, live_rows=True)
    es_ex = compile_hy4_indexer_expand_slots_aot(g, live_rows=False)
    es_lv = compile_hy4_indexer_expand_slots_aot(g, live_rows=True)

    max_g = 700
    pages = 48
    perm = torch.randperm(pages, generator=gen, dtype=torch.int32).to(dev)
    pt_big_c = perm.unsqueeze(0).expand(bucket, pages).contiguous()
    # Mix short (<=2047), boundary (2048), long (>2048), and 0-group positions
    pos_i32_c = torch.tensor(
        [0, 127, 2047, 2048, 2619, 3, 2500, 15, 2200, 64, 2400, 511, 2051, 2, 2600, 99],
        dtype=torch.int32, device=dev,
    )
    scores_c = torch.randn((bucket, max_g), generator=gen, dtype=torch.float32).to(dev)
    local_lims_c = torch.tensor(
        [0, 16, 256, 256, 320, 0, 310, 2, 270, 8, 300, 64, 256, 0, 320, 12],
        dtype=torch.int32, device=dev,
    )
    rec_c = torch.randint(0, 64, (bucket, 16), generator=gen, dtype=torch.int32).to(dev)

    # Precompute valid merge inputs using scored_topk_ex for two ranks
    os0 = torch.empty((bucket, g.group_topk), dtype=torch.float32, device=dev)
    oi0 = torch.empty((bucket, g.group_topk), dtype=torch.int32, device=dev)
    os1 = torch.empty((bucket, g.group_topk), dtype=torch.float32, device=dev)
    oi1 = torch.empty((bucket, g.group_topk), dtype=torch.int32, device=dev)
    st_ex.launch(scores_c, pos_i32_c, local_lims_c, os0, oi0, scalars=(bucket, max_g, 2, 0))
    st_ex.launch(scores_c, pos_i32_c, local_lims_c, os1, oi1, scalars=(bucket, max_g, 2, 1))
    m_scores_c = torch.cat([os0, os1], dim=1).contiguous()
    m_indices_c = torch.cat([oi0, oi1], dim=1).contiguous()
    torch.cuda.synchronize()

    for live in (0, 1, 5, bucket):
        d_live.fill_(live)
        sc_in, pi_in, pt_in, ll_in = scores_c.clone(), pos_i32_c.clone(), pt_big_c.clone(), local_lims_c.clone()
        ms_in, mi_in, rec_in = m_scores_c.clone(), m_indices_c.clone(), rec_c.clone()
        if live < bucket:
            sc_in[live:].fill_(float("nan"))
            pi_in[live:].fill_(999_999)
            pt_in[live:].fill_(999_999)
            ll_in[live:].fill_(999_999)
            ms_in[live:].fill_(float("nan"))
            mi_in[live:].fill_(999_999)
            rec_in[live:].fill_(999_999)

        te_s = torch.full((bucket, 2048), -77, dtype=torch.int32, device=dev)
        te_l = torch.full((bucket,), -77, dtype=torch.int32, device=dev)
        te_lv.launch(sc_in, pi_in, pt_in, te_s, te_l, d_live, scalars=(bucket, max_g, pages))

        st_s = torch.full((bucket, g.group_topk), float("nan"), dtype=torch.float32, device=dev)
        st_i = torch.full((bucket, g.group_topk), -77, dtype=torch.int32, device=dev)
        st_lv.launch(sc_in, pi_in, ll_in, st_s, st_i, d_live, scalars=(bucket, max_g, 2, 0))

        me_ls = torch.full((bucket, 2048), -77, dtype=torch.int32, device=dev)
        me_ll = torch.full((bucket,), -77, dtype=torch.int32, device=dev)
        me_ds = torch.full((bucket, 2048), -77, dtype=torch.int32, device=dev)
        me_lv.launch(ms_in, mi_in, pi_in, pt_in, me_ls, me_ll, me_ds, d_live, scalars=(bucket, pages, 0, 1))

        es_s = torch.full((bucket, 2048), -77, dtype=torch.int32, device=dev)
        es_l = torch.full((bucket,), -77, dtype=torch.int32, device=dev)
        es_lv.launch(rec_in, pi_in, pt_in, es_s, es_l, d_live, scalars=(bucket, 16, pages))
        torch.cuda.synchronize()

        if live > 0:
            te_sr = torch.empty((live, 2048), dtype=torch.int32, device=dev)
            te_lr = torch.empty((live,), dtype=torch.int32, device=dev)
            te_ex.launch(scores_c[:live], pos_i32_c[:live], pt_big_c[:live], te_sr, te_lr, scalars=(live, max_g, pages))

            st_sr = torch.empty((live, g.group_topk), dtype=torch.float32, device=dev)
            st_ir = torch.empty((live, g.group_topk), dtype=torch.int32, device=dev)
            st_ex.launch(scores_c[:live], pos_i32_c[:live], local_lims_c[:live], st_sr, st_ir, scalars=(live, max_g, 2, 0))

            me_lsr = torch.empty((live, 2048), dtype=torch.int32, device=dev)
            me_llr = torch.empty((live,), dtype=torch.int32, device=dev)
            me_dsr = torch.empty((live, 2048), dtype=torch.int32, device=dev)
            me_ex.launch(m_scores_c[:live], m_indices_c[:live], pos_i32_c[:live], pt_big_c[:live], me_lsr, me_llr, me_dsr, scalars=(live, pages, 0, 1))

            es_sr = torch.empty((live, 2048), dtype=torch.int32, device=dev)
            es_lr = torch.empty((live,), dtype=torch.int32, device=dev)
            es_ex.launch(rec_c[:live], pos_i32_c[:live], pt_big_c[:live], es_sr, es_lr, scalars=(live, 16, pages))
            torch.cuda.synchronize()

            _assert_bits_equal(te_s[:live], te_sr, f"topk_expand slots live={live}")
            _assert_bits_equal(te_l[:live], te_lr, f"topk_expand lens live={live}")
            _assert_bits_equal(st_s[:live], st_sr, f"scored_topk scores live={live}")
            _assert_bits_equal(st_i[:live], st_ir, f"scored_topk idx live={live}")
            _assert_bits_equal(me_ls[:live], me_lsr, f"merge_expand local_slots live={live}")
            _assert_bits_equal(me_ll[:live], me_llr, f"merge_expand local_lens live={live}")
            _assert_bits_equal(me_ds[:live], me_dsr, f"merge_expand draft_slots live={live}")
            _assert_bits_equal(es_s[:live], es_sr, f"expand_slots slots live={live}")
            _assert_bits_equal(es_l[:live], es_lr, f"expand_slots lens live={live}")
        if live < bucket:
            assert (te_s[live:] == -77).all() and (te_l[live:] == -77).all()
            assert torch.isnan(st_s[live:]).all() and (st_i[live:] == -77).all()
            assert (me_ls[live:] == -77).all() and (me_ll[live:] == -77).all() and (me_ds[live:] == -77).all()
            assert (es_s[live:] == -77).all() and (es_l[live:] == -77).all()

    # 5. index_post (HY4_INDEXER 32H, active slot==-1 skip + padded sentinel page + clamping)
    ig = HY4_INDEXER
    ip_ex = compile_hy4_index_post_aot(ig, live_rows=False)
    ip_lv = compile_hy4_index_post_aot(ig, live_rows=True)
    iq_c = (torch.randn((bucket, ig.heads, 128), generator=gen) * 0.4).bfloat16().to(dev)
    kr_c = (torch.randn((bucket, 128), generator=gen) * 0.4).bfloat16().to(dev)
    wr_c = (torch.randn((bucket, ig.heads), generator=gen) * 0.4).bfloat16().to(dev)
    kw = (0.5 + torch.rand((128,), generator=gen)).bfloat16().to(dev)
    kb = (torch.randn((128,), generator=gen) * 0.1).bfloat16().to(dev)
    islots_c = torch.arange(bucket, dtype=torch.int64, device=dev)
    islots_c[0] = -1
    for live in (0, 1, 5, bucket):
        d_live.fill_(live)
        iq, kr, wr, sl, po = iq_c.clone(), kr_c.clone(), wr_c.clone(), islots_c.clone(), pos_c.clone()
        if live < bucket:
            iq[live:].fill_(float("nan"))
            kr[live:].fill_(float("nan"))
            wr[live:].fill_(float("nan"))
            sl[live:] = 2 * ig.page_rows + torch.arange(bucket - live, dtype=torch.int64, device=dev)
        qf = torch.full((bucket, ig.heads, 128), 0xA5, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
        hw = torch.full((bucket, ig.heads), float("nan"), dtype=torch.float32, device=dev)
        ic = torch.full((4, ig.page_bytes), 0xA5, dtype=torch.uint8, device=dev)
        ip_lv.launch(iq, kr, wr, po, sl, inv_freq, kw, kb, qf, hw, ic, d_live, scalars=(bucket,))
        ic_rf = torch.full((4, ig.page_bytes), 0xA5, dtype=torch.uint8, device=dev)
        if live > 0:
            qf_rf = torch.empty((live, ig.heads, 128), dtype=torch.float8_e4m3fn, device=dev)
            hw_rf = torch.empty((live, ig.heads), dtype=torch.float32, device=dev)
            ip_ex.launch(iq_c[:live], kr_c[:live], wr_c[:live], pos_c[:live], islots_c[:live], inv_freq, kw, kb, qf_rf, hw_rf, ic_rf, scalars=(live,))
        torch.cuda.synchronize()
        assert torch.equal(ic, ic_rf), f"index_post cache live={live}"
        if live > 0:
            _assert_bits_equal(qf[:live], qf_rf, f"index_post q_fp8 live={live}")
            _assert_bits_equal(hw[:live], hw_rf, f"index_post hw live={live}")
        if live < bucket:
            assert (qf[live:].view(torch.uint8) == 0xA5).all() and torch.isnan(hw[live:]).all()
            assert (ic[2] == 0xA5).all()

    # Clamping (> bucket, negative, NULL) on indexer_query_rope
    qo_full = torch.empty((bucket, 16, 128), dtype=torch.bfloat16, device=dev)
    wo_full = torch.empty((bucket, 16), dtype=torch.float32, device=dev)
    qr_ex.launch(q_raw_c, w_raw_c, pos_c, inv_freq, qo_full, wo_full, scalars=(bucket,))
    for label, ptr_arg in (("gt", torch.tensor([200], dtype=torch.int32, device=dev)), ("null", _null_u32_ptr())):
        qo = torch.full_like(qo_full, float("nan"))
        wo = torch.full_like(wo_full, float("nan"))
        qr_lv.launch(q_raw_c, w_raw_c, pos_c, inv_freq, qo, wo, ptr_arg, scalars=(bucket,))
        torch.cuda.synchronize()
        _assert_bits_equal(qo, qo_full, f"indexer_query_rope clamp {label}")
        _assert_bits_equal(wo, wo_full, f"indexer_query_rope clamp w {label}")
    qo_neg = torch.full_like(qo_full, float("nan"))
    wo_neg = torch.full_like(wo_full, float("nan"))
    qr_lv.launch(q_raw_c, w_raw_c, pos_c, inv_freq, qo_neg, wo_neg, torch.tensor([-3], dtype=torch.int32, device=dev), scalars=(bucket,))
    torch.cuda.synchronize()
    assert torch.isnan(qo_neg.float()).all() and torch.isnan(wo_neg).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_hy4_mla_prep_and_uv_live_rows_gpu_bitwise_and_clamping():
    """Bitwise 0.0 parity, sentinel preservation & clamping on rank_norm_pack, q_absorb, sink_gate_uv & gate_uv."""
    import torch
    from b12x.integration.cuteafd.hy4_mla import (
        Hy4MlaGeometry,
        compile_hy4_mla_gate_uv_aot,
        compile_hy4_mla_q_absorb_aot,
        compile_hy4_mla_rank_norm_pack_aot,
        compile_hy4_mla_sink_gate_uv_aot,
    )

    dev = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(35405)
    inv_freq = _inv_freq(10_000_000.0, dev)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    # 1. rank_norm_pack across all 6 KV formats (q_lora=1024) + q_lora=2048 (bf16, i8)
    bucket = 16
    kv_a_c = (torch.randn((bucket, 576), generator=gen) * 0.3).bfloat16().to(dev)
    kv_norm = (0.5 + torch.rand((512,), generator=gen)).bfloat16().to(dev)
    pos_c = _thw(torch.arange(bucket, dtype=torch.int64, device=dev))
    slots_c = torch.arange(bucket, dtype=torch.int64, device=dev)
    slots_c[0] = -1  # Active negative-slot skip preserved
    for q_rank, kv_fmt in (
        (1024, "bf16"), (1024, "fp8"), (1024, "i8"), (1024, "i8:i8"), (1024, "i4"), (1024, "i4:i8"),
        (2048, "bf16"), (2048, "i8"),
    ):
        g = Hy4MlaGeometry(heads=32, q_lora_rank=q_rank, norm_eps=(1e-6 if q_rank == 2048 else 1e-5), window_size=None, kv_cache=kv_fmt)
        ex = compile_hy4_mla_rank_norm_pack_aot(g, live_rows=False)
        lv = compile_hy4_mla_rank_norm_pack_aot(g, live_rows=True)
        q_a_c = (torch.randn((bucket, q_rank), generator=gen) * 0.3).bfloat16().to(dev)
        q_norm = (0.5 + torch.rand((q_rank,), generator=gen)).bfloat16().to(dev)
        is_bf16 = (kv_fmt == "bf16")
        cache_shape = (4, 64, 576) if is_bf16 else (4, 64, g.record_bytes)
        cache_dtype = torch.bfloat16 if is_bf16 else torch.uint8
        fill_val = float("nan") if is_bf16 else 0xA5

        for live in (0, 1, 5, bucket):
            d_live.fill_(live)
            qa, kva, sl, po = q_a_c.clone(), kv_a_c.clone(), slots_c.clone(), pos_c.clone()
            if live < bucket:
                qa[live:].fill_(float("nan"))
                kva[live:].fill_(float("nan"))
                sl[live:] = 2 * 64 + torch.arange(bucket - live, dtype=torch.int64, device=dev)
            qr = torch.full((bucket, q_rank), float("nan"), dtype=torch.bfloat16, device=dev)
            cache_lv = torch.full(cache_shape, fill_val, dtype=cache_dtype, device=dev)
            lv.launch(qa, kva, q_norm, kv_norm, sl, po, inv_freq, qr, cache_lv, d_live, scalars=(bucket,))
            cache_ex = torch.full(cache_shape, fill_val, dtype=cache_dtype, device=dev)
            if live > 0:
                qr_rf = torch.empty((live, q_rank), dtype=torch.bfloat16, device=dev)
                ex.launch(q_a_c[:live], kv_a_c[:live], q_norm, kv_norm, slots_c[:live], pos_c[:live], inv_freq, qr_rf, cache_ex, scalars=(live,))
            torch.cuda.synchronize()
            if live > 0:
                _assert_bits_equal(qr[:live], qr_rf, f"rank_norm_pack {q_rank}/{kv_fmt} q_resid live={live}")
            if is_bf16:
                _assert_bits_equal(cache_lv[0, :bucket], cache_ex[0, :bucket], f"rank_norm_pack bf16 page0 live={live}")
                if live < bucket:
                    assert torch.isnan(cache_lv[2].float()).all()
            else:
                assert torch.equal(cache_lv, cache_ex), f"rank_norm_pack {kv_fmt} cache live={live}"
            if live < bucket:
                assert torch.isnan(qr[live:].float()).all()

    # 2. q_absorb & sink_gate_uv across fast (h16/h32/h64) buckets (16, 32, 64, AND DFly2 80 > 64) + fallback (h64)
    for g, buckets_lives in (
        (Hy4MlaGeometry(heads=16, window_size=None, kv_cache="bf16"), ((16, (0, 1, 5, 16)),)),
        (Hy4MlaGeometry(heads=32, window_size=None, kv_cache="bf16"), ((16, (0, 1, 5, 16)), (32, (0, 1, 17, 32)), (64, (0, 1, 33, 64)), (80, (0, 1, 7, 16, 64, 65, 80)))),
        (Hy4MlaGeometry(heads=64, q_lora_rank=2048, window_size=None, kv_cache="bf16"), ((16, (0, 1, 5, 16)), (80, (0, 1, 64, 65, 80)))),
        (Hy4MlaGeometry(heads=64, q_lora_rank=1024, window_size=None, kv_cache="bf16"), ((16, (0, 1, 5, 16)),)),
    ):
        qa_ex = compile_hy4_mla_q_absorb_aot(g, live_rows=False)
        qa_lv = compile_hy4_mla_q_absorb_aot(g, live_rows=True)
        sg_ex = compile_hy4_mla_sink_gate_uv_aot(g, live_rows=False)
        sg_lv = compile_hy4_mla_sink_gate_uv_aot(g, live_rows=True)
        w_uk = (torch.randn((g.heads, 512, 192), generator=gen) * 0.05).bfloat16().to(dev)
        w_uv = (torch.randn((g.heads, 256, 512), generator=gen) * 0.05).bfloat16().to(dev)
        sink = (torch.randn((g.heads,), generator=gen) * 0.5).float().to(dev)
        for b, lives in buckets_lives:
            q_raw_c = (torch.randn((b, g.heads, 256), generator=gen) * 0.3).bfloat16().to(dev)
            pos_b = _thw(torch.arange(b, dtype=torch.int64, device=dev))
            attn_c = (torch.randn((b, g.heads, 512), generator=gen) * 0.3).bfloat16().to(dev)
            gate_c = (torch.randn((b, g.heads, 256), generator=gen) * 0.5).bfloat16().to(dev)
            lse_c = (torch.randn((b, g.heads), generator=gen) * 2.0).float().to(dev)
            for live in lives:
                d_live.fill_(live)
                qr_in, po_in, at_in, gt_in, ls_in = q_raw_c.clone(), pos_b.clone(), attn_c.clone(), gate_c.clone(), lse_c.clone()
                if live < b:
                    qr_in[live:].fill_(float("nan"))
                    at_in[live:].fill_(float("nan"))
                    gt_in[live:].fill_(float("nan"))
                    ls_in[live:].fill_(float("nan"))
                q_out = torch.full((b, g.heads, 576), float("nan"), dtype=torch.bfloat16, device=dev)
                uv_out = torch.full((b, g.heads, 256), float("nan"), dtype=torch.bfloat16, device=dev)
                qa_lv.launch(qr_in, w_uk, po_in, inv_freq, q_out, d_live, scalars=(b,))
                sg_lv.launch(at_in, w_uv, gt_in, ls_in, sink, uv_out, d_live, scalars=(b,))
                torch.cuda.synchronize()
                if live > 0:
                    q_rf = torch.empty((live, g.heads, 576), dtype=torch.bfloat16, device=dev)
                    uv_rf = torch.empty((live, g.heads, 256), dtype=torch.bfloat16, device=dev)
                    qa_ex.launch(q_raw_c[:live], w_uk, pos_b[:live], inv_freq, q_rf, scalars=(live,))
                    sg_ex.launch(attn_c[:live], w_uv, gate_c[:live], lse_c[:live], sink, uv_rf, scalars=(live,))
                    torch.cuda.synchronize()
                    _assert_bits_equal(q_out[:live], q_rf, f"q_absorb h={g.heads} b={b} live={live}")
                    _assert_bits_equal(uv_out[:live], uv_rf, f"sink_gate_uv h={g.heads} b={b} live={live}")
                if live < b:
                    assert torch.isnan(q_out[live:].float()).all(), f"q_absorb tail touched h={g.heads} b={b} live={live}"
                    assert torch.isnan(uv_out[live:].float()).all(), f"sink_gate_uv tail touched h={g.heads} b={b} live={live}"

    # 2b. Non-vacuous adversarial 64-row boundary test for sink_gate_uv (bucket=80, live in {1, 7, 16, 64, 65, 80}):
    # Large opposing K-halves (even 64-K tiles positive, odd 64-K tiles negative, plus small perturbations)
    # force coalesced 2-way K-split (rows<=64) and TMA sequential prefill (rows>64) to differ in BF16 bits,
    # proving the disjoint guard across the 64-row boundary is non-vacuously tested bitwise 0.0!
    g_adv = Hy4MlaGeometry(heads=32, window_size=None, kv_cache="bf16")
    sg_ex_adv = compile_hy4_mla_sink_gate_uv_aot(g_adv, live_rows=False)
    sg_lv_adv = compile_hy4_mla_sink_gate_uv_aot(g_adv, live_rows=True)
    b_adv = 80
    attn_adv = (torch.randn((b_adv, 32, 512), generator=gen) * 0.25).float()
    w_uv_adv = (torch.randn((32, 256, 512), generator=gen) * 0.25).float()
    for kt in range(8):
        sign = 1.0 if (kt % 2 == 0) else -1.0
        attn_adv[:, :, kt * 64 : (kt + 1) * 64] += sign * 16.0
        w_uv_adv[:, :, kt * 64 : (kt + 1) * 64] += 16.0
    attn_adv = attn_adv.bfloat16().to(dev)
    w_uv_adv = w_uv_adv.bfloat16().to(dev)
    gate_adv = torch.zeros((b_adv, 32, 256), dtype=torch.bfloat16, device=dev)
    lse_adv = torch.full((b_adv, 32), 4.0, dtype=torch.float32, device=dev)
    sink_adv = torch.zeros((32,), dtype=torch.float32, device=dev)
    ref64 = torch.empty((64, 32, 256), dtype=torch.bfloat16, device=dev)
    ref65 = torch.empty((65, 32, 256), dtype=torch.bfloat16, device=dev)
    sg_ex_adv.launch(attn_adv[:64], w_uv_adv, gate_adv[:64], lse_adv[:64], sink_adv, ref64, scalars=(64,))
    sg_ex_adv.launch(attn_adv[:65], w_uv_adv, gate_adv[:65], lse_adv[:65], sink_adv, ref65, scalars=(65,))
    torch.cuda.synchronize()
    assert not torch.equal(ref64[0].view(torch.uint16), ref65[0].view(torch.uint16)), (
        "adversarial 64-row boundary test is vacuous: non-live rows=64 and rows=65 produced identical BF16 bits"
    )
    for live in (0, 1, 7, 16, 64, 65, 80):
        d_live.fill_(live)
        at_in = attn_adv.clone()
        gt_in = gate_adv.clone()
        ls_in = lse_adv.clone()
        if live < b_adv:
            at_in[live:].fill_(float("nan"))
            gt_in[live:].fill_(float("nan"))
            ls_in[live:].fill_(float("nan"))
        uv_out = torch.full((b_adv, 32, 256), float("nan"), dtype=torch.bfloat16, device=dev)
        sg_lv_adv.launch(at_in, w_uv_adv, gt_in, ls_in, sink_adv, uv_out, d_live, scalars=(b_adv,))
        torch.cuda.synchronize()
        if live > 0:
            uv_rf = torch.empty((live, 32, 256), dtype=torch.bfloat16, device=dev)
            sg_ex_adv.launch(attn_adv[:live], w_uv_adv, gate_adv[:live], lse_adv[:live], sink_adv, uv_rf, scalars=(live,))
            torch.cuda.synchronize()
            _assert_bits_equal(uv_out[:live], uv_rf, f"adv sink_gate_uv b=80 live={live}")
        if live < b_adv:
            assert torch.isnan(uv_out[live:].float()).all(), f"adv sink_gate_uv tail touched b=80 live={live}"
    # Clamping at bucket=80 (> bucket -> 80 prefill, NULL -> 80 prefill, negative -> 0)
    ref80 = torch.empty((b_adv, 32, 256), dtype=torch.bfloat16, device=dev)
    sg_ex_adv.launch(attn_adv, w_uv_adv, gate_adv, lse_adv, sink_adv, ref80, scalars=(b_adv,))
    for label, ptr_arg in (("gt", torch.tensor([999], dtype=torch.int32, device=dev)), ("null", _null_u32_ptr())):
        uv_out = torch.full_like(ref80, float("nan"))
        sg_lv_adv.launch(attn_adv, w_uv_adv, gate_adv, lse_adv, sink_adv, uv_out, ptr_arg, scalars=(b_adv,))
        torch.cuda.synchronize()
        _assert_bits_equal(uv_out, ref80, f"sink_gate_uv b=80 clamp {label}")
    uv_neg = torch.full_like(ref80, float("nan"))
    sg_lv_adv.launch(attn_adv, w_uv_adv, gate_adv, lse_adv, sink_adv, uv_neg, torch.tensor([-5], dtype=torch.int32, device=dev), scalars=(b_adv,))
    torch.cuda.synchronize()
    assert torch.isnan(uv_neg.float()).all()

    # 3. gate_uv (h16, h32) + clamping
    for heads in (16, 32):
        g = Hy4MlaGeometry(heads=heads, window_size=None, kv_cache="bf16")
        gu_ex = compile_hy4_mla_gate_uv_aot(g, live_rows=False)
        gu_lv = compile_hy4_mla_gate_uv_aot(g, live_rows=True)
        w_uv = (torch.randn((heads, 256, 512), generator=gen) * 0.05).bfloat16().to(dev)
        attn_c = (torch.randn((bucket, heads, 512), generator=gen) * 0.3).bfloat16().to(dev)
        gate_c = (torch.randn((bucket, heads, 256), generator=gen) * 0.5).bfloat16().to(dev)
        for live in (0, 1, 5, bucket):
            d_live.fill_(live)
            at_in, gt_in = attn_c.clone(), gate_c.clone()
            if live < bucket:
                at_in[live:].fill_(float("nan"))
                gt_in[live:].fill_(float("nan"))
            out = torch.full((bucket, heads, 256), float("nan"), dtype=torch.bfloat16, device=dev)
            gu_lv.launch(at_in, w_uv, gt_in, out, d_live, scalars=(bucket,))
            torch.cuda.synchronize()
            if live > 0:
                ref = torch.empty((live, heads, 256), dtype=torch.bfloat16, device=dev)
                gu_ex.launch(attn_c[:live], w_uv, gate_c[:live], ref, scalars=(live,))
                torch.cuda.synchronize()
                _assert_bits_equal(out[:live], ref, f"gate_uv h={heads} live={live}")
            if live < bucket:
                assert torch.isnan(out[live:].float()).all()

        # Clamping (> bucket, negative, NULL)
        ref_full = torch.empty((bucket, heads, 256), dtype=torch.bfloat16, device=dev)
        gu_ex.launch(attn_c, w_uv, gate_c, ref_full, scalars=(bucket,))
        for label, ptr_arg in (("gt", torch.tensor([999], dtype=torch.int32, device=dev)), ("null", _null_u32_ptr())):
            out = torch.full_like(ref_full, float("nan"))
            gu_lv.launch(attn_c, w_uv, gate_c, out, ptr_arg, scalars=(bucket,))
            torch.cuda.synchronize()
            _assert_bits_equal(out, ref_full, f"gate_uv h={heads} clamp {label}")
        out_neg = torch.full_like(ref_full, float("nan"))
        gu_lv.launch(attn_c, w_uv, gate_c, out_neg, torch.tensor([-5], dtype=torch.int32, device=dev), scalars=(bucket,))
        torch.cuda.synchronize()
        assert torch.isnan(out_neg.float()).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_hy4_mla_attention_and_partial_live_rows_gpu_bitwise_and_clamping():
    """Bitwise 0.0 parity, 0-candidate DSA rows, negative slots, multi-chunk partial & clamping across MLA decode."""
    import torch
    from b12x.integration.cuteafd.hy4_mla import (
        Hy4MlaGeometry,
        compile_hy4_mla_attention_aot,
        compile_hy4_mla_dsa_partial_aot,
        compile_hy4_mla_rank_norm_pack_aot,
        hy4_attention_layout,
        hy4_dsa_partial_scratch_bytes,
    )

    dev = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(35406)
    inv_dsa = _inv_freq(10_000_000.0, dev)
    inv_swa = _inv_freq(10_000.0, dev)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    def make_packed_pool(g: Hy4MlaGeometry, total_tokens: int, inv_f):
        pages = (total_tokens + 63) // 64
        kv_a = (torch.randn((total_tokens, 576), generator=gen) * 0.25).bfloat16().to(dev)
        q_a = torch.zeros((total_tokens, g.q_lora_rank), dtype=torch.bfloat16, device=dev)
        q_n = torch.ones((g.q_lora_rank,), dtype=torch.bfloat16, device=dev)
        kv_n = (0.5 + torch.rand((512,), generator=gen)).bfloat16().to(dev)
        pos = torch.arange(total_tokens, dtype=torch.int64, device=dev)
        slots = pos.clone()
        is_bf16 = (g.kv_cache == "bf16")
        cache = torch.zeros(
            (pages, 64, 576 if is_bf16 else g.record_bytes),
            dtype=(torch.bfloat16 if is_bf16 else torch.uint8),
            device=dev,
        )
        qr = torch.empty((total_tokens, g.q_lora_rank), dtype=torch.bfloat16, device=dev)
        compile_hy4_mla_rank_norm_pack_aot(g).launch(q_a, kv_a, q_n, kv_n, slots, _thw(pos), inv_f, qr, cache, scalars=(total_tokens,))
        torch.cuda.synchronize()
        return cache, pages

    # 1. DSA decode across ALL 6 KV formats (h32) + h16 i8 + h64 i8 + DFly2 max_rows=384 (bucket=80)
    dsa_configs = [
        (Hy4MlaGeometry(heads=32, window_size=None, kv_cache="bf16"), 64, 16, (0, 1, 5, 16), 4),
        (Hy4MlaGeometry(heads=32, window_size=None, kv_cache="fp8"), 64, 16, (0, 1, 5, 16), 4),
        (Hy4MlaGeometry(heads=32, window_size=None, kv_cache="i8"), 64, 16, (0, 1, 5, 16), 4),
        (Hy4MlaGeometry(heads=32, window_size=None, kv_cache="i8:i8"), 64, 16, (0, 1, 5, 16), 4),
        (Hy4MlaGeometry(heads=32, window_size=None, kv_cache="i4"), 64, 16, (0, 1, 5, 16), 4),
        (Hy4MlaGeometry(heads=32, window_size=None, kv_cache="i4:i8"), 64, 16, (0, 1, 5, 16), 4),
        (Hy4MlaGeometry(heads=16, window_size=None, kv_cache="i8"), 64, 16, (0, 1, 5, 16), 4),
        (Hy4MlaGeometry(heads=64, q_lora_rank=2048, window_size=None, kv_cache="i8"), 64, 16, (0, 1, 5, 16), 4),
        (Hy4MlaGeometry(heads=32, window_size=None, kv_cache="i8"), 384, 80, (0, 1, 17, 80), 4),
    ]
    for g, max_r, bucket, lives, splits in dsa_configs:
        total_toks = 256
        cache, _ = make_packed_pool(g, total_toks, inv_dsa)
        ex = compile_hy4_mla_attention_aot(g, max_rows=max_r, max_context=2048, mode="decode", page_size=1, live_rows=False)
        lv = compile_hy4_mla_attention_aot(g, max_rows=max_r, max_context=2048, mode="decode", page_size=1, live_rows=True)
        sc_bytes = max(1024, hy4_attention_layout(g, bucket, max_context=2048, mode="decode")["scratch_bytes"])
        scratch = torch.empty((sc_bytes,), dtype=torch.uint8, device=dev)

        q_c = (torch.randn((bucket, g.heads, 576), generator=gen) * 0.25).bfloat16().to(dev)
        pt_c = torch.full((bucket, total_toks), -1, dtype=torch.int32, device=dev)
        sl_c = torch.zeros((bucket,), dtype=torch.int32, device=dev)
        for r in range(bucket):
            if r == 2:
                # Active 0-candidate DSA row! Must match non-live (0 output / -inf LSE) safely!
                sl_c[r] = 0
            else:
                n = 1 + ((r * 37 + 19) % total_toks)
                sl_c[r] = n
                pt_c[r, :n] = torch.arange(n, dtype=torch.int32, device=dev)
                if n > 4:
                    pt_c[r, 3] = -1  # Active negative slot skip inside candidate list
        cu_c = torch.arange(bucket + 1, dtype=torch.int32, device=dev)

        for live in lives:
            d_live.fill_(live)
            q_in, pt_in, sl_in, cu_in = q_c.clone(), pt_c.clone(), sl_c.clone(), cu_c.clone()
            if live < bucket:
                q_in[live:].fill_(float("nan"))
                pt_in[live:].fill_(999_999_999)
                sl_in[live:].fill_(total_toks)
                cu_in[live + 1 :].fill_(999_999)
            out = torch.full((bucket, g.heads, 512), float("nan"), dtype=torch.bfloat16, device=dev)
            lse = torch.full((bucket, g.heads), float("nan"), dtype=torch.float32, device=dev)
            lv.launch(q_in, cache, pt_in, sl_in, cu_in, out, lse, scratch, d_live, scalars=(bucket, bucket, total_toks, splits))
            torch.cuda.synchronize()
            if live > 0:
                out_rf = torch.empty((live, g.heads, 512), dtype=torch.bfloat16, device=dev)
                lse_rf = torch.empty((live, g.heads), dtype=torch.float32, device=dev)
                ex.launch(q_c[:live], cache, pt_c[:live], sl_c[:live], cu_c[: live + 1], out_rf, lse_rf, scratch, scalars=(live, live, total_toks, splits))
                torch.cuda.synchronize()
                _assert_bits_equal(out[:live], out_rf, f"dsa_dec h={g.heads} {g.kv_cache} b={bucket} live={live} out")
                _assert_bits_equal(lse[:live], lse_rf, f"dsa_dec h={g.heads} {g.kv_cache} b={bucket} live={live} lse")
            if live < bucket:
                assert torch.isnan(out[live:].float()).all(), f"dsa_dec tail out touched {g.kv_cache} live={live}"
                assert torch.isnan(lse[live:]).all(), f"dsa_dec tail lse touched {g.kv_cache} live={live}"

    # 2. SWA decode (page_size=64, single-token AND multi-token speculative verify) across bf16, fp8, i8, i8:i8
    for g in (
        Hy4MlaGeometry(heads=64, window_size=512, kv_cache="bf16"),
        Hy4MlaGeometry(heads=64, window_size=512, kv_cache="fp8"),
        Hy4MlaGeometry(heads=64, window_size=512, kv_cache="i8"),
        Hy4MlaGeometry(heads=64, window_size=512, kv_cache="i8:i8"),
        Hy4MlaGeometry(heads=32, window_size=512, kv_cache="i8"),
    ):
        total_toks = 256
        cache, pages = make_packed_pool(g, total_toks, inv_swa)
        ex = compile_hy4_mla_attention_aot(g, max_rows=64, max_context=512, mode="decode", page_size=64, live_rows=False)
        lv = compile_hy4_mla_attention_aot(g, max_rows=64, max_context=512, mode="decode", page_size=64, live_rows=True)
        bucket = 16
        sc_bytes = max(1024, hy4_attention_layout(g, bucket, max_context=512, mode="decode")["scratch_bytes"])
        scratch = torch.empty((sc_bytes,), dtype=torch.uint8, device=dev)
        q_c = (torch.randn((bucket, g.heads, 576), generator=gen) * 0.25).bfloat16().to(dev)
        # Multi-token verify: batch=4, 4 tokens per request -> 16 rows total!
        batch = 4
        pt_c = torch.tensor([[0, 1, 2, 3]] * batch, dtype=torch.int32, device=dev)
        sl_c = torch.tensor([64, 128, 192, 256], dtype=torch.int32, device=dev)
        cu_c = torch.tensor([0, 4, 8, 12, 16], dtype=torch.int32, device=dev)
        for live in (0, 1, 7, bucket):
            d_live.fill_(live)
            q_in = q_c.clone()
            if live < bucket:
                q_in[live:].fill_(float("nan"))
            out = torch.full((bucket, g.heads, 512), float("nan"), dtype=torch.bfloat16, device=dev)
            lse = torch.full((bucket, g.heads), float("nan"), dtype=torch.float32, device=dev)
            lv.launch(q_in, cache, pt_c, sl_c, cu_c, out, lse, scratch, d_live, scalars=(bucket, batch, pages, 4))
            torch.cuda.synchronize()
            if live > 0:
                # Reference: run exact non-live at full 16 rows on clean inputs (same cu_seqlens_q/seqlens!)
                # and verify rows 0..live match bitwise 0.0!
                out_rf = torch.empty((bucket, g.heads, 512), dtype=torch.bfloat16, device=dev)
                lse_rf = torch.empty((bucket, g.heads), dtype=torch.float32, device=dev)
                ex.launch(q_c, cache, pt_c, sl_c, cu_c, out_rf, lse_rf, scratch, scalars=(bucket, batch, pages, 4))
                torch.cuda.synchronize()
                _assert_bits_equal(out[:live], out_rf[:live], f"swa_dec h={g.heads} {g.kv_cache} live={live} out")
                _assert_bits_equal(lse[:live], lse_rf[:live], f"swa_dec h={g.heads} {g.kv_cache} live={live} lse")
            if live < bucket:
                assert torch.isnan(out[live:].float()).all(), f"swa_dec tail out touched {g.kv_cache} live={live}"
                assert torch.isnan(lse[live:]).all(), f"swa_dec tail lse touched {g.kv_cache} live={live}"

    # 3. ContextSplit DSA partial (including multi-chunk bucket=80 > row_chunk_size=64 + active 0-candidate row!)
    for g, head_begin, head_count, max_r, bucket, lives in (
        (Hy4MlaGeometry(heads=32, window_size=None, kv_cache="bf16"), 0, 16, 64, 16, (0, 1, 5, 16)),
        (Hy4MlaGeometry(heads=32, window_size=None, kv_cache="fp8"), 0, 16, 64, 16, (0, 1, 5, 16)),
        (Hy4MlaGeometry(heads=32, window_size=None, kv_cache="i8"), 16, 16, 64, 16, (0, 1, 5, 16)),
        (Hy4MlaGeometry(heads=32, window_size=None, kv_cache="i8:i8"), 0, 16, 64, 16, (0, 1, 5, 16)),
        (Hy4MlaGeometry(heads=32, window_size=None, kv_cache="i4"), 0, 16, 64, 16, (0, 1, 5, 16)),
        (Hy4MlaGeometry(heads=64, q_lora_rank=2048, window_size=None, kv_cache="i8"), 32, 32, 128, 80, (0, 1, 17, 64, 73, 80)),
    ):
        total_toks = 256
        cache, _ = make_packed_pool(g, total_toks, inv_dsa)
        ex = compile_hy4_mla_dsa_partial_aot(g, max_rows=max_r, head_begin=head_begin, head_count=head_count, num_splits=16, row_chunk_size=64, live_rows=False)
        lv = compile_hy4_mla_dsa_partial_aot(g, max_rows=max_r, head_begin=head_begin, head_count=head_count, num_splits=16, row_chunk_size=64, live_rows=True)
        sc_bytes = hy4_dsa_partial_scratch_bytes(bucket, head_count=head_count, num_splits=16, row_chunk_size=64)
        scratch = torch.empty((sc_bytes,), dtype=torch.uint8, device=dev)

        q_c = (torch.randn((bucket, g.heads, 576), generator=gen) * 0.25).bfloat16().to(dev)
        pt_c = torch.full((bucket, total_toks), -1, dtype=torch.int32, device=dev)
        sl_c = torch.zeros((bucket,), dtype=torch.int32, device=dev)
        for r in range(bucket):
            if r in (2, 66):
                sl_c[r] = 0
            else:
                n = 1 + ((r * 29 + 11) % total_toks)
                sl_c[r] = n
                pt_c[r, :n] = torch.arange(n, dtype=torch.int32, device=dev)
        cu_c = torch.arange(bucket + 1, dtype=torch.int32, device=dev)

        for live in lives:
            d_live.fill_(live)
            q_in, pt_in, sl_in, cu_in = q_c.clone(), pt_c.clone(), sl_c.clone(), cu_c.clone()
            if live < bucket:
                q_in[live:].fill_(float("nan"))
                pt_in[live:].fill_(999_999_999)
                sl_in[live:].fill_(total_toks)
            out = torch.full((bucket, head_count, 512), float("nan"), dtype=torch.bfloat16, device=dev)
            lse = torch.full((bucket, head_count), float("nan"), dtype=torch.float32, device=dev)
            lv.launch(q_in, cache, pt_in, sl_in, cu_in, out, lse, scratch, d_live, scalars=(bucket, total_toks, 4))
            torch.cuda.synchronize()
            if live > 0:
                out_rf = torch.empty((live, head_count, 512), dtype=torch.bfloat16, device=dev)
                lse_rf = torch.empty((live, head_count), dtype=torch.float32, device=dev)
                ex.launch(q_c[:live], cache, pt_c[:live], sl_c[:live], cu_c[: live + 1], out_rf, lse_rf, scratch, scalars=(live, total_toks, 4))
                torch.cuda.synchronize()
                _assert_bits_equal(out[:live], out_rf, f"dsa_partial {g.kv_cache} h{head_begin} b={bucket} live={live} out")
                _assert_bits_equal(lse[:live], lse_rf, f"dsa_partial {g.kv_cache} h{head_begin} b={bucket} live={live} lse")
            if live < bucket:
                assert torch.isnan(out[live:].float()).all()
                assert torch.isnan(lse[live:]).all()

    # Clamping (> bucket, negative, NULL) on mla_dsa_decode i8
    g_i8 = Hy4MlaGeometry(heads=32, window_size=None, kv_cache="i8")
    cache, _ = make_packed_pool(g_i8, 128, inv_dsa)
    ex = compile_hy4_mla_attention_aot(g_i8, max_rows=64, max_context=2048, mode="decode", page_size=1, live_rows=False)
    lv = compile_hy4_mla_attention_aot(g_i8, max_rows=64, max_context=2048, mode="decode", page_size=1, live_rows=True)
    bucket = 8
    sc = torch.empty((max(1024, hy4_attention_layout(g_i8, bucket, max_context=2048, mode="decode")["scratch_bytes"]),), dtype=torch.uint8, device=dev)
    q_c = (torch.randn((bucket, 32, 576), generator=gen) * 0.25).bfloat16().to(dev)
    pt_c = torch.arange(128, dtype=torch.int32, device=dev).unsqueeze(0).expand(bucket, 128).contiguous()
    sl_c = torch.full((bucket,), 128, dtype=torch.int32, device=dev)
    cu_c = torch.arange(bucket + 1, dtype=torch.int32, device=dev)
    o_rf = torch.empty((bucket, 32, 512), dtype=torch.bfloat16, device=dev)
    l_rf = torch.empty((bucket, 32), dtype=torch.float32, device=dev)
    ex.launch(q_c, cache, pt_c, sl_c, cu_c, o_rf, l_rf, sc, scalars=(bucket, bucket, 128, 4))
    for label, ptr_arg in (("gt", torch.tensor([999], dtype=torch.int32, device=dev)), ("null", _null_u32_ptr())):
        o = torch.full_like(o_rf, float("nan"))
        l = torch.full_like(l_rf, float("nan"))
        lv.launch(q_c, cache, pt_c, sl_c, cu_c, o, l, sc, ptr_arg, scalars=(bucket, bucket, 128, 4))
        torch.cuda.synchronize()
        _assert_bits_equal(o, o_rf, f"dsa_dec clamp {label} out")
        _assert_bits_equal(l, l_rf, f"dsa_dec clamp {label} lse")
    o_neg = torch.full_like(o_rf, float("nan"))
    l_neg = torch.full_like(l_rf, float("nan"))
    lv.launch(q_c, cache, pt_c, sl_c, cu_c, o_neg, l_neg, sc, torch.tensor([-4], dtype=torch.int32, device=dev), scalars=(bucket, bucket, 128, 4))
    torch.cuda.synchronize()
    assert torch.isnan(o_neg.float()).all() and torch.isnan(l_neg).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_hy4_live_rows_gpu_big_pid_64bit_addressing():
    """Verify Int64 pool-scaled page addressing past 2^31 bytes on EVERY HY4 paged-pool *_live kernel."""
    import torch
    from b12x.integration.cuteafd.hy4_indexer import (
        HY4_FLASH_INDEXER,
        HY4_INDEXER,
        compile_hy4_index_post_aot,
        compile_hy4_indexer_pool_group_aot,
        compile_hy4_indexer_score_groups_aot,
    )
    from b12x.integration.cuteafd.hy4_mla import (
        Hy4MlaGeometry,
        compile_hy4_mla_attention_aot,
        compile_hy4_mla_dsa_partial_aot,
        compile_hy4_mla_rank_norm_pack_aot,
        hy4_attention_layout,
        hy4_dsa_partial_scratch_bytes,
    )

    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 3 * 1024**3:
        pytest.skip(f"Need >=3 GiB free GPU memory for >2 GiB big-pid test, have {free_bytes}")

    dev = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(35407)
    inv_dsa = _inv_freq(10_000_000.0, dev)
    inv_swa = _inv_freq(10_000.0, dev)
    bucket, live = 16, 5
    d_live = torch.tensor([live], dtype=torch.uint32, device=dev)

    # 1. MLA rank_norm_pack + dsa_decode + swa_decode + dsa_partial past 2^31 bytes (bf16, fp8, i8, i4)
    for kv_fmt in ("bf16", "fp8", "i8", "i4"):
        g_dsa = Hy4MlaGeometry(heads=32, window_size=None, kv_cache=kv_fmt)
        is_bf16 = (kv_fmt == "bf16")
        page_bytes = 64 * (576 * 2 if is_bf16 else g_dsa.record_bytes)
        high_page = (1 << 31) // page_bytes + 4
        pool_pages = high_page + 4
        pool_shape = (pool_pages, 64, 576) if is_bf16 else (pool_pages, 64, g_dsa.record_bytes)
        pool_dtype = torch.bfloat16 if is_bf16 else torch.uint8
        pool = torch.empty(pool_shape, dtype=pool_dtype, device=dev)
        if is_bf16:
            pool[high_page : high_page + 4].fill_(0.0)
            pool[high_page + 2].fill_(float("nan"))
        else:
            pool[high_page : high_page + 4].fill_(0xA5)

        q_a = (torch.randn((bucket, 1024), generator=gen) * 0.3).bfloat16().to(dev)
        kv_a = (torch.randn((bucket, 576), generator=gen) * 0.3).bfloat16().to(dev)
        q_norm = (0.5 + torch.rand((1024,), generator=gen)).bfloat16().to(dev)
        kv_norm = (0.5 + torch.rand((512,), generator=gen)).bfloat16().to(dev)
        pos = _thw(torch.arange(bucket, dtype=torch.int64, device=dev))
        slots_hi = torch.tensor([high_page * 64 + r for r in range(bucket)], dtype=torch.int64, device=dev)
        slots_hi[live:] = (high_page + 2) * 64 + torch.arange(bucket - live, dtype=torch.int64, device=dev)
        q_a_in, kv_a_in = q_a.clone(), kv_a.clone()
        q_a_in[live:].fill_(float("nan"))
        kv_a_in[live:].fill_(float("nan"))

        # 1a. rank_norm_pack into high_page (> 2 GiB)
        rp_ex = compile_hy4_mla_rank_norm_pack_aot(g_dsa, live_rows=False)
        rp_lv = compile_hy4_mla_rank_norm_pack_aot(g_dsa, live_rows=True)
        qr_lv = torch.full((bucket, 1024), float("nan"), dtype=torch.bfloat16, device=dev)
        rp_lv.launch(q_a_in, kv_a_in, q_norm, kv_norm, slots_hi, pos, inv_dsa, qr_lv, pool, d_live, scalars=(bucket,))

        small = torch.empty((2, 64, 576) if is_bf16 else (2, 64, g_dsa.record_bytes), dtype=pool_dtype, device=dev)
        if is_bf16:
            small.fill_(0.0)
        else:
            small.fill_(0xA5)
        qr_rf = torch.empty((live, 1024), dtype=torch.bfloat16, device=dev)
        rp_ex.launch(q_a[:live], kv_a[:live], q_norm, kv_norm, torch.arange(live, dtype=torch.int64, device=dev), pos[:live], inv_dsa, qr_rf, small, scalars=(live,))
        torch.cuda.synchronize()
        _assert_bits_equal(qr_lv[:live], qr_rf, f"big-pid pack {kv_fmt} q_resid")
        _assert_bits_equal(pool[high_page], small[0], f"big-pid pack {kv_fmt} page bytes")
        if is_bf16:
            assert torch.isnan(pool[high_page + 2].float()).all()
        else:
            assert (pool[high_page + 2] == 0xA5).all()

        # 1b. dsa_decode reading from high_page (> 2 GiB)
        dsa_ex = compile_hy4_mla_attention_aot(g_dsa, max_rows=64, max_context=2048, mode="decode", page_size=1, live_rows=False)
        dsa_lv = compile_hy4_mla_attention_aot(g_dsa, max_rows=64, max_context=2048, mode="decode", page_size=1, live_rows=True)
        q_mla = (torch.randn((bucket, 32, 576), generator=gen) * 0.25).bfloat16().to(dev)
        q_mla_in = q_mla.clone()
        q_mla_in[live:].fill_(float("nan"))
        pt_hi = torch.full((bucket, 16), -1, dtype=torch.int32, device=dev)
        pt_lo = torch.full((live, 16), -1, dtype=torch.int32, device=dev)
        for r in range(live):
            pt_hi[r, :live] = torch.tensor([high_page * 64 + k for k in range(live)], dtype=torch.int32, device=dev)
            pt_lo[r, :live] = torch.arange(live, dtype=torch.int32, device=dev)
        pt_hi[live:].fill_(999_999_999)
        seqlens_hi = torch.full((bucket,), live, dtype=torch.int32, device=dev)
        cu_hi = torch.arange(bucket + 1, dtype=torch.int32, device=dev)
        sc = torch.empty((max(1024, hy4_attention_layout(g_dsa, bucket, max_context=2048, mode="decode")["scratch_bytes"]),), dtype=torch.uint8, device=dev)
        o_lv = torch.full((bucket, 32, 512), float("nan"), dtype=torch.bfloat16, device=dev)
        l_lv = torch.full((bucket, 32), float("nan"), dtype=torch.float32, device=dev)
        o_rf = torch.empty((live, 32, 512), dtype=torch.bfloat16, device=dev)
        l_rf = torch.empty((live, 32), dtype=torch.float32, device=dev)
        dsa_lv.launch(q_mla_in, pool, pt_hi, seqlens_hi, cu_hi, o_lv, l_lv, sc, d_live, scalars=(bucket, bucket, 16, 4))
        dsa_ex.launch(q_mla[:live], small, pt_lo, seqlens_hi[:live], cu_hi[: live + 1], o_rf, l_rf, sc, scalars=(live, live, 16, 4))
        torch.cuda.synchronize()
        _assert_bits_equal(o_lv[:live], o_rf, f"big-pid dsa_decode {kv_fmt} out")
        _assert_bits_equal(l_lv[:live], l_rf, f"big-pid dsa_decode {kv_fmt} lse")
        assert torch.isnan(o_lv[live:].float()).all() and torch.isnan(l_lv[live:]).all()

        # 1c. dsa_partial reading from high_page (bf16, i8)
        if kv_fmt in ("bf16", "i8"):
            dp_ex = compile_hy4_mla_dsa_partial_aot(g_dsa, max_rows=64, head_begin=0, head_count=16, num_splits=16, row_chunk_size=64, live_rows=False)
            dp_lv = compile_hy4_mla_dsa_partial_aot(g_dsa, max_rows=64, head_begin=0, head_count=16, num_splits=16, row_chunk_size=64, live_rows=True)
            sc_p = torch.empty((hy4_dsa_partial_scratch_bytes(bucket, head_count=16, num_splits=16, row_chunk_size=64),), dtype=torch.uint8, device=dev)
            po_lv = torch.full((bucket, 16, 512), float("nan"), dtype=torch.bfloat16, device=dev)
            pl_lv = torch.full((bucket, 16), float("nan"), dtype=torch.float32, device=dev)
            po_rf = torch.empty((live, 16, 512), dtype=torch.bfloat16, device=dev)
            pl_rf = torch.empty((live, 16), dtype=torch.float32, device=dev)
            dp_lv.launch(q_mla_in, pool, pt_hi, seqlens_hi, cu_hi, po_lv, pl_lv, sc_p, d_live, scalars=(bucket, 16, 4))
            dp_ex.launch(q_mla[:live], small, pt_lo, seqlens_hi[:live], cu_hi[: live + 1], po_rf, pl_rf, sc_p, scalars=(live, 16, 4))
            torch.cuda.synchronize()
            _assert_bits_equal(po_lv[:live], po_rf, f"big-pid dsa_partial {kv_fmt} out")
            _assert_bits_equal(pl_lv[:live], pl_rf, f"big-pid dsa_partial {kv_fmt} lse")
            assert torch.isnan(po_lv[live:].float()).all() and torch.isnan(pl_lv[live:]).all()

        # 1d. swa_decode (page_size=64) reading from high_page (bf16, fp8, i8)
        if kv_fmt in ("bf16", "fp8", "i8"):
            g_swa = Hy4MlaGeometry(heads=32, window_size=512, kv_cache=kv_fmt)
            swa_ex = compile_hy4_mla_attention_aot(g_swa, max_rows=64, max_context=512, mode="decode", page_size=64, live_rows=False)
            swa_lv = compile_hy4_mla_attention_aot(g_swa, max_rows=64, max_context=512, mode="decode", page_size=64, live_rows=True)
            pt_swa_hi = torch.full((bucket, 2), high_page, dtype=torch.int32, device=dev)
            pt_swa_lo = torch.zeros((live, 2), dtype=torch.int32, device=dev)
            sc_s = torch.empty((max(1024, hy4_attention_layout(g_swa, bucket, max_context=512, mode="decode")["scratch_bytes"]),), dtype=torch.uint8, device=dev)
            so_lv = torch.full((bucket, 32, 512), float("nan"), dtype=torch.bfloat16, device=dev)
            sl_lv = torch.full((bucket, 32), float("nan"), dtype=torch.float32, device=dev)
            so_rf = torch.empty((live, 32, 512), dtype=torch.bfloat16, device=dev)
            sl_rf = torch.empty((live, 32), dtype=torch.float32, device=dev)
            swa_lv.launch(q_mla_in, pool, pt_swa_hi, seqlens_hi, cu_hi, so_lv, sl_lv, sc_s, d_live, scalars=(bucket, bucket, 2, 4))
            swa_ex.launch(q_mla[:live], small, pt_swa_lo, seqlens_hi[:live], cu_hi[: live + 1], so_rf, sl_rf, sc_s, scalars=(live, live, 2, 4))
            torch.cuda.synchronize()
            _assert_bits_equal(so_lv[:live], so_rf, f"big-pid swa_decode {kv_fmt} out")
            _assert_bits_equal(sl_lv[:live], sl_rf, f"big-pid swa_decode {kv_fmt} lse")
            assert torch.isnan(so_lv[live:].float()).all() and torch.isnan(sl_lv[live:]).all()

        del pool
        torch.cuda.empty_cache()

    # 2. indexer_pool_group + indexer_score_groups past 2^31 bytes
    igf = HY4_FLASH_INDEXER
    ig_high = (1 << 31) // igf.page_bytes + 4
    ig_pool = torch.empty((ig_high + 4, igf.page_bytes), dtype=torch.uint8, device=dev)
    ig_pool[ig_high : ig_high + 4].fill_(0xA5)
    pg_ex = compile_hy4_indexer_pool_group_aot(igf, live_rows=False)
    pg_lv = compile_hy4_indexer_pool_group_aot(igf, live_rows=True)
    sg_ex = compile_hy4_indexer_score_groups_aot(igf, live_rows=False)
    sg_lv = compile_hy4_indexer_score_groups_aot(igf, live_rows=True)

    toks = (torch.randn((bucket, 4, 128), generator=gen) * 0.4).bfloat16().to(dev)
    w_kv = (torch.randn((128, 128), generator=gen) * 0.1).float().to(dev)
    w_kg = (torch.randn((128, 128), generator=gen) * 0.1).float().to(dev)
    ape = (torch.randn((4, 128), generator=gen) * 0.2).float().to(dev)
    kn = (0.5 + torch.rand((128,), generator=gen)).float().to(dev)
    gpos = _thw(torch.arange(bucket, dtype=torch.int64, device=dev) * 4)
    gpp = igf.page_rows // igf.compress_ratio
    gslots_hi = torch.tensor([ig_high * gpp + r for r in range(bucket)], dtype=torch.int64, device=dev)
    gslots_hi[live:] = (ig_high + 2) * gpp + torch.arange(bucket - live, dtype=torch.int64, device=dev)
    toks_in = toks.clone()
    toks_in[live:].fill_(float("nan"))
    pg_lv.launch(toks_in, w_kv, w_kg, ape, kn, gpos, gslots_hi, inv_dsa, ig_pool, d_live, scalars=(bucket,))

    ig_small = torch.full((2, igf.page_bytes), 0xA5, dtype=torch.uint8, device=dev)
    pg_ex.launch(toks[:live], w_kv, w_kg, ape, kn, gpos[:live], torch.arange(live, dtype=torch.int64, device=dev), inv_dsa, ig_small, scalars=(live,))
    torch.cuda.synchronize()
    assert torch.equal(ig_pool[ig_high], ig_small[0]), "big-pid indexer_pool_group page bytes mismatch"
    assert (ig_pool[ig_high + 2] == 0xA5).all(), "big-pid indexer_pool_group padded touched sentinel page"

    q_rot = (torch.randn((bucket, 16, 128), generator=gen) * 0.4).bfloat16().to(dev)
    wts = (torch.randn((bucket, 16), generator=gen) * 0.4).float().to(dev)
    q_rot_in, wts_in = q_rot.clone(), wts.clone()
    q_rot_in[live:].fill_(float("nan"))
    wts_in[live:].fill_(float("nan"))
    pt_ig_hi = torch.full((bucket, 1), ig_high, dtype=torch.int32, device=dev)
    pt_ig_lo = torch.zeros((live, 1), dtype=torch.int32, device=dev)
    lims = torch.full((bucket,), live, dtype=torch.int32, device=dev)
    sc_lv = torch.full((bucket, 16), float("nan"), dtype=torch.float32, device=dev)
    sc_rf = torch.empty((live, 16), dtype=torch.float32, device=dev)
    sg_lv.launch(q_rot_in, wts_in, ig_pool, pt_ig_hi, lims, sc_lv, d_live, scalars=(bucket, 16, 1))
    sg_ex.launch(q_rot[:live], wts[:live], ig_small, pt_ig_lo, lims[:live], sc_rf, scalars=(live, 16, 1))
    torch.cuda.synchronize()
    _assert_bits_equal(sc_lv[:live], sc_rf, "big-pid indexer_score_groups")
    assert torch.isnan(sc_lv[live:]).all()
    del ig_pool
    torch.cuda.empty_cache()

    # 3. index_post (HY4_INDEXER 32H) past 2^31 bytes
    ig = HY4_INDEXER
    ip_high = (1 << 31) // ig.page_bytes + 4
    ip_pool = torch.empty((ip_high + 4, ig.page_bytes), dtype=torch.uint8, device=dev)
    ip_pool[ip_high : ip_high + 4].fill_(0xA5)
    ip_ex = compile_hy4_index_post_aot(ig, live_rows=False)
    ip_lv = compile_hy4_index_post_aot(ig, live_rows=True)
    iq = (torch.randn((bucket, ig.heads, 128), generator=gen) * 0.4).bfloat16().to(dev)
    kr = (torch.randn((bucket, 128), generator=gen) * 0.4).bfloat16().to(dev)
    wr = (torch.randn((bucket, ig.heads), generator=gen) * 0.4).bfloat16().to(dev)
    kw = (0.5 + torch.rand((128,), generator=gen)).bfloat16().to(dev)
    kb = (torch.randn((128,), generator=gen) * 0.1).bfloat16().to(dev)
    pos_ip = _thw(torch.arange(bucket, dtype=torch.int64, device=dev))
    islots_hi = torch.tensor([ip_high * ig.page_rows + r for r in range(bucket)], dtype=torch.int64, device=dev)
    islots_hi[live:] = (ip_high + 2) * ig.page_rows + torch.arange(bucket - live, dtype=torch.int64, device=dev)
    iq_in, kr_in, wr_in = iq.clone(), kr.clone(), wr.clone()
    iq_in[live:].fill_(float("nan"))
    kr_in[live:].fill_(float("nan"))
    wr_in[live:].fill_(float("nan"))
    qf_lv = torch.full((bucket, ig.heads, 128), 0xA5, dtype=torch.uint8, device=dev).view(torch.float8_e4m3fn)
    hw_lv = torch.full((bucket, ig.heads), float("nan"), dtype=torch.float32, device=dev)
    ip_lv.launch(iq_in, kr_in, wr_in, pos_ip, islots_hi, inv_dsa, kw, kb, qf_lv, hw_lv, ip_pool, d_live, scalars=(bucket,))

    ip_small = torch.full((2, ig.page_bytes), 0xA5, dtype=torch.uint8, device=dev)
    qf_rf = torch.empty((live, ig.heads, 128), dtype=torch.float8_e4m3fn, device=dev)
    hw_rf = torch.empty((live, ig.heads), dtype=torch.float32, device=dev)
    ip_ex.launch(iq[:live], kr[:live], wr[:live], pos_ip[:live], torch.arange(live, dtype=torch.int64, device=dev), inv_dsa, kw, kb, qf_rf, hw_rf, ip_small, scalars=(live,))
    torch.cuda.synchronize()
    _assert_bits_equal(qf_lv[:live], qf_rf, "big-pid index_post q_fp8")
    _assert_bits_equal(hw_lv[:live], hw_rf, "big-pid index_post hw")
    assert torch.equal(ip_pool[ip_high], ip_small[0]), "big-pid index_post page bytes mismatch"
    assert (ip_pool[ip_high + 2] == 0xA5).all(), "big-pid index_post padded touched sentinel page"
    del ip_pool
    torch.cuda.empty_cache()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_hy4_live_rows_gpu_frozen_cuda_graph_replay():
    """Capture ONE CUDA graph at bucket=64 across all 4 HY4 modules and replay dynamic *d_live_rows with 0 allocs."""
    import torch
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.integration.cuteafd.hy4_engram import (
        HY4_FLASH_ENGRAM,
        compile_hy4_engram_gate_add_aot,
        compile_hy4_engram_head_norm_aot,
    )
    from b12x.integration.cuteafd.hy4_ihc import (
        HY4_FLASH_IHC,
        compile_hy4_hc_head_aot,
        compile_hy4_ihc_norm_post_aot,
        compile_hy4_ihc_norm_post_pre_aot,
        compile_hy4_ihc_post_aot,
        compile_hy4_ihc_post_pre_aot,
        compile_hy4_ihc_pre_aot,
    )
    from b12x.integration.cuteafd.hy4_indexer import (
        HY4_FLASH_INDEXER,
        HY4_INDEXER,
        compile_hy4_index_post_aot,
        compile_hy4_indexer_expand_slots_aot,
        compile_hy4_indexer_pool_group_aot,
        compile_hy4_indexer_query_rope_aot,
        compile_hy4_indexer_score_groups_aot,
        compile_hy4_indexer_topk_expand_aot,
    )
    from b12x.integration.cuteafd.hy4_mla import (
        Hy4MlaGeometry,
        compile_hy4_mla_attention_aot,
        compile_hy4_mla_dsa_partial_aot,
        compile_hy4_mla_gate_uv_aot,
        compile_hy4_mla_q_absorb_aot,
        compile_hy4_mla_rank_norm_pack_aot,
        compile_hy4_mla_sink_gate_uv_aot,
        hy4_attention_layout,
        hy4_dsa_partial_scratch_bytes,
    )

    dev = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(35408)
    bucket = 64
    h = 3072
    d_live = torch.tensor([16], dtype=torch.uint32, device=dev)
    inv_dsa = _inv_freq(10_000_000.0, dev)
    inv_swa = _inv_freq(10_000.0, dev)

    eg_g = HY4_FLASH_ENGRAM
    ihc_g = HY4_FLASH_IHC
    idx_g = HY4_FLASH_INDEXER
    ig_g = HY4_INDEXER
    dsa_g = Hy4MlaGeometry(heads=32, window_size=None, kv_cache="i8")
    swa_g = Hy4MlaGeometry(heads=32, window_size=512, kv_cache="i8")
    h16_g = Hy4MlaGeometry(heads=16, window_size=None, kv_cache="bf16")

    # Precompile exact + live programs BEFORE graph capture
    hn_ex, hn_lv = compile_hy4_engram_head_norm_aot(eg_g, live_rows=False), compile_hy4_engram_head_norm_aot(eg_g, live_rows=True)
    ga_ex, ga_lv = compile_hy4_engram_gate_add_aot(eg_g, live_rows=False), compile_hy4_engram_gate_add_aot(eg_g, live_rows=True)
    pre_ex, pre_lv = compile_hy4_ihc_pre_aot(ihc_g, live_rows=False), compile_hy4_ihc_pre_aot(ihc_g, live_rows=True)
    pp_ex, pp_lv = compile_hy4_ihc_post_pre_aot(ihc_g, live_rows=False), compile_hy4_ihc_post_pre_aot(ihc_g, live_rows=True)
    po_ex, po_lv = compile_hy4_ihc_post_aot(ihc_g, live_rows=False), compile_hy4_ihc_post_aot(ihc_g, live_rows=True)
    np_ex, np_lv = compile_hy4_ihc_norm_post_aot(ihc_g, live_rows=False), compile_hy4_ihc_norm_post_aot(ihc_g, live_rows=True)
    npp_ex, npp_lv = compile_hy4_ihc_norm_post_pre_aot(ihc_g, live_rows=False), compile_hy4_ihc_norm_post_pre_aot(ihc_g, live_rows=True)
    hd_ex, hd_lv = compile_hy4_hc_head_aot(ihc_g, live_rows=False), compile_hy4_hc_head_aot(ihc_g, live_rows=True)
    qr_ex, qr_lv = compile_hy4_indexer_query_rope_aot(idx_g, live_rows=False), compile_hy4_indexer_query_rope_aot(idx_g, live_rows=True)
    pg_ex, pg_lv = compile_hy4_indexer_pool_group_aot(idx_g, live_rows=False), compile_hy4_indexer_pool_group_aot(idx_g, live_rows=True)
    sg_ex, sg_lv = compile_hy4_indexer_score_groups_aot(idx_g, live_rows=False), compile_hy4_indexer_score_groups_aot(idx_g, live_rows=True)
    te_ex, te_lv = compile_hy4_indexer_topk_expand_aot(idx_g, live_rows=False), compile_hy4_indexer_topk_expand_aot(idx_g, live_rows=True)
    es_ex, es_lv = compile_hy4_indexer_expand_slots_aot(idx_g, live_rows=False), compile_hy4_indexer_expand_slots_aot(idx_g, live_rows=True)
    ip_ex, ip_lv = compile_hy4_index_post_aot(ig_g, live_rows=False), compile_hy4_index_post_aot(ig_g, live_rows=True)
    rp_ex, rp_lv = compile_hy4_mla_rank_norm_pack_aot(dsa_g, live_rows=False), compile_hy4_mla_rank_norm_pack_aot(dsa_g, live_rows=True)
    qa_ex, qa_lv = compile_hy4_mla_q_absorb_aot(dsa_g, live_rows=False), compile_hy4_mla_q_absorb_aot(dsa_g, live_rows=True)
    da_ex = compile_hy4_mla_attention_aot(dsa_g, max_rows=64, max_context=2048, mode="decode", page_size=1, live_rows=False)
    da_lv = compile_hy4_mla_attention_aot(dsa_g, max_rows=64, max_context=2048, mode="decode", page_size=1, live_rows=True)
    sw_ex = compile_hy4_mla_attention_aot(swa_g, max_rows=64, max_context=512, mode="decode", page_size=64, live_rows=False)
    sw_lv = compile_hy4_mla_attention_aot(swa_g, max_rows=64, max_context=512, mode="decode", page_size=64, live_rows=True)
    su_ex, su_lv = compile_hy4_mla_sink_gate_uv_aot(dsa_g, live_rows=False), compile_hy4_mla_sink_gate_uv_aot(dsa_g, live_rows=True)
    dp_ex = compile_hy4_mla_dsa_partial_aot(dsa_g, max_rows=64, head_begin=0, head_count=16, num_splits=16, row_chunk_size=64, live_rows=False)
    dp_lv = compile_hy4_mla_dsa_partial_aot(dsa_g, max_rows=64, head_begin=0, head_count=16, num_splits=16, row_chunk_size=64, live_rows=True)
    gu_ex, gu_lv = compile_hy4_mla_gate_uv_aot(h16_g, live_rows=False), compile_hy4_mla_gate_uv_aot(h16_g, live_rows=True)

    # Static weights
    w_hn = (0.5 + torch.rand((16, 96), generator=gen)).bfloat16().to(dev)
    kb_eg = (torch.randn((4, h), generator=gen) * 0.2).bfloat16().to(dev)
    vb_eg = (torch.randn((h,), generator=gen) * 0.2).bfloat16().to(dev)
    nk_eg = (0.5 + torch.rand((4, h), generator=gen)).bfloat16().to(dev)
    nq_eg = (0.5 + torch.rand((4, h), generator=gen)).bfloat16().to(dev)
    pg_eg = (0.5 + torch.rand((h,), generator=gen)).bfloat16().to(dev)
    hs_eg = (torch.randn((4, h), generator=gen) * 0.2).bfloat16().to(dev)
    fn = (torch.randn((8, 4 * h), generator=gen) * 0.02).float().to(dev)
    scale = torch.tensor([0.3, 0.7], dtype=torch.float32, device=dev)
    base = (torch.randn((8,), generator=gen) * 0.2).float().to(dev)
    norm = (0.5 + torch.rand((h,), generator=gen)).bfloat16().to(dev)
    dnw = (0.5 + torch.rand((h,), generator=gen)).bfloat16().to(dev)
    hfn = (torch.randn((4, 4 * h), generator=gen) * 0.02).float().to(dev)
    hscale = torch.tensor([0.5], dtype=torch.float32, device=dev)
    hbase = (torch.randn((4,), generator=gen) * 0.2).float().to(dev)
    w_kv = (torch.randn((128, 128), generator=gen) * 0.1).float().to(dev)
    w_kg = (torch.randn((128, 128), generator=gen) * 0.1).float().to(dev)
    ape = (torch.randn((4, 128), generator=gen) * 0.2).float().to(dev)
    kn = (0.5 + torch.rand((128,), generator=gen)).float().to(dev)
    ip_kw = (0.5 + torch.rand((128,), generator=gen)).bfloat16().to(dev)
    ip_kb = (torch.randn((128,), generator=gen) * 0.1).bfloat16().to(dev)
    q_norm = (0.5 + torch.rand((1024,), generator=gen)).bfloat16().to(dev)
    kv_norm = (0.5 + torch.rand((512,), generator=gen)).bfloat16().to(dev)
    w_uk = (torch.randn((32, 512, 192), generator=gen) * 0.05).bfloat16().to(dev)
    w_uv = (torch.randn((32, 256, 512), generator=gen) * 0.05).bfloat16().to(dev)
    sink = (torch.randn((32,), generator=gen) * 0.5).float().to(dev)

    # Clean inputs & pre-packed read-only KV/group pools for attention/scoring
    raw_c = (torch.randn((bucket, 16, 96), generator=gen) * 0.4).bfloat16().to(dev)
    res_c = (torch.randn((bucket, 4, h), generator=gen) * 0.4).bfloat16().to(dev)
    keys_c = (torch.randn((bucket, 4, h), generator=gen) * 0.4).bfloat16().to(dev)
    val_c = (torch.randn((bucket, h), generator=gen) * 0.4).bfloat16().to(dev)
    delta_c = (torch.randn((bucket, h), generator=gen) * 0.4).bfloat16().to(dev)
    pp_c = (0.5 + torch.rand((bucket, 4), generator=gen)).float().to(dev)
    masked_c = torch.zeros((bucket,), dtype=torch.uint8, device=dev)
    masked_c[2] = 1
    q_idx_c = (torch.randn((bucket, 16, 128), generator=gen) * 0.4).bfloat16().to(dev)
    w_idx_c = (torch.randn((bucket, 16), generator=gen) * 0.4).bfloat16().to(dev)
    pos_c = _thw(torch.arange(bucket, dtype=torch.int64, device=dev))
    pos_i32_c = torch.arange(16, 16 + bucket, dtype=torch.int32, device=dev)
    toks_c = (torch.randn((bucket, 4, 128), generator=gen) * 0.4).bfloat16().to(dev)
    gslots_c = torch.arange(bucket, dtype=torch.int64, device=dev)
    iq_c = (torch.randn((bucket, 32, 128), generator=gen) * 0.4).bfloat16().to(dev)
    kr_c = (torch.randn((bucket, 128), generator=gen) * 0.4).bfloat16().to(dev)
    wr_c = (torch.randn((bucket, 32), generator=gen) * 0.4).bfloat16().to(dev)
    q_a_c = (torch.randn((bucket, 1024), generator=gen) * 0.3).bfloat16().to(dev)
    kv_a_c = (torch.randn((bucket, 576), generator=gen) * 0.3).bfloat16().to(dev)
    q_raw_c = (torch.randn((bucket, 32, 256), generator=gen) * 0.3).bfloat16().to(dev)
    gate_c = (torch.randn((bucket, 32, 256), generator=gen) * 0.5).bfloat16().to(dev)
    slots_c = torch.arange(bucket, dtype=torch.int64, device=dev)

    # Pre-packed read pools (page 0..1)
    kv_pool_ro = torch.zeros((2, 64, dsa_g.record_bytes), dtype=torch.uint8, device=dev)
    rp_ex.launch(
        torch.zeros((128, 1024), dtype=torch.bfloat16, device=dev),
        (torch.randn((128, 576), generator=gen) * 0.25).bfloat16().to(dev),
        q_norm, kv_norm, torch.arange(128, dtype=torch.int64, device=dev), _thw(torch.arange(128, dtype=torch.int64, device=dev)),
        inv_dsa, torch.empty((128, 1024), dtype=torch.bfloat16, device=dev), kv_pool_ro, scalars=(128,),
    )
    gc_ro = torch.zeros((2, idx_g.page_bytes), dtype=torch.uint8, device=dev)
    pg_ex.launch(
        (torch.randn((32, 4, 128), generator=gen) * 0.4).bfloat16().to(dev),
        w_kv, w_kg, ape, kn, _thw(torch.arange(32, dtype=torch.int64, device=dev) * 4),
        torch.arange(32, dtype=torch.int64, device=dev), inv_dsa, gc_ro, scalars=(32,),
    )
    torch.cuda.synchronize()

    pt_idx_c = torch.tensor([[0, 1]] * bucket, dtype=torch.int32, device=dev)
    lims_c = torch.full((bucket,), 32, dtype=torch.int32, device=dev)
    rec_c = torch.zeros((bucket, 4), dtype=torch.int32, device=dev)
    pt_dsa_c = torch.arange(128, dtype=torch.int32, device=dev).unsqueeze(0).expand(bucket, 128).contiguous()
    sl_dsa_c = torch.full((bucket,), 128, dtype=torch.int32, device=dev)
    sl_dsa_c[3] = 0  # active 0-candidate DSA row inside graph!
    pt_swa_c = torch.tensor([[0, 1]] * bucket, dtype=torch.int32, device=dev)
    sl_swa_c = torch.full((bucket,), 128, dtype=torch.int32, device=dev)
    cu_c = torch.arange(bucket + 1, dtype=torch.int32, device=dev)

    # Fixed graph buffers
    raw_b, res_b, keys_b, val_b, delta_b, pp_b = raw_c.clone(), res_c.clone(), keys_c.clone(), val_c.clone(), delta_c.clone(), pp_c.clone()
    q_idx_b, w_idx_b, pos_b, pos_i32_b, toks_b = q_idx_c.clone(), w_idx_c.clone(), pos_c.clone(), pos_i32_c.clone(), toks_c.clone()
    iq_b, kr_b, wr_b, q_a_b, kv_a_b, q_raw_b, gate_b = iq_c.clone(), kr_c.clone(), wr_c.clone(), q_a_c.clone(), kv_a_c.clone(), q_raw_c.clone(), gate_c.clone()
    slots_b, gslots_b = slots_c.clone(), gslots_c.clone()
    pt_dsa_b, sl_dsa_b = pt_dsa_c.clone(), sl_dsa_c.clone()

    hn_o = torch.empty((bucket, 16 * 96), dtype=torch.bfloat16, device=dev)
    pre_p = torch.empty((bucket, 4), dtype=torch.float32, device=dev)
    pre_y = torch.empty((bucket, h), dtype=torch.bfloat16, device=dev)
    pp_r = torch.empty((bucket, 4, h), dtype=torch.bfloat16, device=dev)
    pp_p = torch.empty((bucket, 4), dtype=torch.float32, device=dev)
    pp_y = torch.empty((bucket, h), dtype=torch.bfloat16, device=dev)
    po_r = torch.empty((bucket, 4, h), dtype=torch.bfloat16, device=dev)
    np_r = torch.empty((bucket, 4, h), dtype=torch.bfloat16, device=dev)
    npp_r = torch.empty((bucket, 4, h), dtype=torch.bfloat16, device=dev)
    npp_p = torch.empty((bucket, 4), dtype=torch.float32, device=dev)
    npp_y = torch.empty((bucket, h), dtype=torch.bfloat16, device=dev)
    npp_sc = torch.empty((bucket, h), dtype=torch.bfloat16, device=dev)
    hd_col = torch.empty((bucket, h), dtype=torch.bfloat16, device=dev)
    hd_o = torch.empty((bucket, h), dtype=torch.bfloat16, device=dev)
    qrot_o = torch.empty((bucket, 16, 128), dtype=torch.bfloat16, device=dev)
    wrot_o = torch.empty((bucket, 16), dtype=torch.float32, device=dev)
    gc_wr = torch.full((6, idx_g.page_bytes), 0xA5, dtype=torch.uint8, device=dev)
    sg_o = torch.empty((bucket, 32), dtype=torch.float32, device=dev)
    te_s = torch.empty((bucket, 2048), dtype=torch.int32, device=dev)
    te_l = torch.empty((bucket,), dtype=torch.int32, device=dev)
    es_s = torch.empty((bucket, 2048), dtype=torch.int32, device=dev)
    es_l = torch.empty((bucket,), dtype=torch.int32, device=dev)
    ip_qf = torch.empty((bucket, 32, 128), dtype=torch.float8_e4m3fn, device=dev)
    ip_hw = torch.empty((bucket, 32), dtype=torch.float32, device=dev)
    ip_ic = torch.full((4, ig_g.page_bytes), 0xA5, dtype=torch.uint8, device=dev)
    rp_qr = torch.empty((bucket, 1024), dtype=torch.bfloat16, device=dev)
    rp_kv = torch.full((4, 64, dsa_g.record_bytes), 0xA5, dtype=torch.uint8, device=dev)
    qa_q = torch.empty((bucket, 32, 576), dtype=torch.bfloat16, device=dev)
    da_o = torch.empty((bucket, 32, 512), dtype=torch.bfloat16, device=dev)
    da_l = torch.empty((bucket, 32), dtype=torch.float32, device=dev)
    da_sc = torch.empty((max(1024, hy4_attention_layout(dsa_g, bucket, max_context=2048, mode="decode")["scratch_bytes"]),), dtype=torch.uint8, device=dev)
    sw_o = torch.empty((bucket, 32, 512), dtype=torch.bfloat16, device=dev)
    sw_l = torch.empty((bucket, 32), dtype=torch.float32, device=dev)
    sw_sc = torch.empty((max(1024, hy4_attention_layout(swa_g, bucket, max_context=512, mode="decode")["scratch_bytes"]),), dtype=torch.uint8, device=dev)
    su_o = torch.empty((bucket, 32, 256), dtype=torch.bfloat16, device=dev)
    dp_o = torch.empty((bucket, 16, 512), dtype=torch.bfloat16, device=dev)
    dp_l = torch.empty((bucket, 16), dtype=torch.float32, device=dev)
    dp_sc = torch.empty((hy4_dsa_partial_scratch_bytes(bucket, head_count=16, num_splits=16, row_chunk_size=64),), dtype=torch.uint8, device=dev)
    gu_o = torch.empty((bucket, 16, 256), dtype=torch.bfloat16, device=dev)

    def body():
        hn_lv.launch(raw_b, w_hn, hn_o, d_live, scalars=(bucket,))
        ga_lv.launch(res_b, keys_b, kb_eg, val_b, vb_eg, nk_eg, nq_eg, pg_eg, hs_eg, masked_c, d_live, scalars=(bucket,))
        pre_lv.launch(res_b, fn, scale, base, norm, pre_p, pre_y, d_live, scalars=(bucket,))
        pp_lv.launch(delta_b, res_b, pp_b, fn, scale, base, norm, pp_r, pp_p, pp_y, d_live, scalars=(bucket,))
        po_lv.launch(delta_b, res_b, pp_b, po_r, d_live, scalars=(bucket,))
        np_lv.launch(delta_b, dnw, res_b, pp_b, np_r, d_live, scalars=(bucket,))
        npp_lv.launch(delta_b, dnw, res_b, pp_b, fn, scale, base, norm, npp_r, npp_p, npp_y, npp_sc, d_live, scalars=(bucket,))
        hd_lv.launch(res_b, hfn, hscale, hbase, norm, hd_col, hd_o, d_live, scalars=(bucket,))
        qr_lv.launch(q_idx_b, w_idx_b, pos_b, inv_dsa, qrot_o, wrot_o, d_live, scalars=(bucket,))
        pg_lv.launch(toks_b, w_kv, w_kg, ape, kn, pos_b, gslots_b, inv_dsa, gc_wr, d_live, scalars=(bucket,))
        sg_lv.launch(qrot_o, wrot_o, gc_ro, pt_idx_c, lims_c, sg_o, d_live, scalars=(bucket, 32, 2))
        te_lv.launch(sg_o, pos_i32_b, pt_idx_c, te_s, te_l, d_live, scalars=(bucket, 32, 2))
        es_lv.launch(rec_c, pos_i32_b, pt_idx_c, es_s, es_l, d_live, scalars=(bucket, 4, 2))
        ip_lv.launch(iq_b, kr_b, wr_b, pos_b, slots_b, inv_dsa, ip_kw, ip_kb, ip_qf, ip_hw, ip_ic, d_live, scalars=(bucket,))
        rp_lv.launch(q_a_b, kv_a_b, q_norm, kv_norm, slots_b, pos_b, inv_dsa, rp_qr, rp_kv, d_live, scalars=(bucket,))
        qa_lv.launch(q_raw_b, w_uk, pos_b, inv_dsa, qa_q, d_live, scalars=(bucket,))
        da_lv.launch(qa_q, kv_pool_ro, pt_dsa_b, sl_dsa_b, cu_c, da_o, da_l, da_sc, d_live, scalars=(bucket, bucket, 128, 4))
        sw_lv.launch(qa_q, kv_pool_ro, pt_swa_c, sl_swa_c, cu_c, sw_o, sw_l, sw_sc, d_live, scalars=(bucket, bucket, 2, 4))
        su_lv.launch(da_o, w_uv, gate_b, da_l, sink, su_o, d_live, scalars=(bucket,))
        dp_lv.launch(qa_q, kv_pool_ro, pt_dsa_b, sl_dsa_b, cu_c, dp_o, dp_l, dp_sc, d_live, scalars=(bucket, 128, 4))
        gu_lv.launch(dp_o, w_uv[:16].contiguous(), gate_b[:, :16].contiguous(), gu_o, d_live, scalars=(bucket,))

    cap_stream = torch.cuda.Stream()
    cap_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cap_stream):
        body()
    torch.cuda.current_stream().wait_stream(cap_stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with kernel_resolution_guard():
        with torch.cuda.graph(graph, stream=cap_stream):
            body()
        torch.cuda.synchronize()

        for live in (0, 1, 2, 3, 6, 7, 17, 33, 64, 5, 0):
            raw_b.copy_(raw_c); res_b.copy_(res_c); keys_b.copy_(keys_c); val_b.copy_(val_c)
            delta_b.copy_(delta_c); pp_b.copy_(pp_c); q_idx_b.copy_(q_idx_c); w_idx_b.copy_(w_idx_c)
            pos_b.copy_(pos_c); pos_i32_b.copy_(pos_i32_c); toks_b.copy_(toks_c)
            iq_b.copy_(iq_c); kr_b.copy_(kr_c); wr_b.copy_(wr_c)
            q_a_b.copy_(q_a_c); kv_a_b.copy_(kv_a_c); q_raw_b.copy_(q_raw_c); gate_b.copy_(gate_c)
            slots_b.copy_(slots_c); gslots_b.copy_(gslots_c); pt_dsa_b.copy_(pt_dsa_c); sl_dsa_b.copy_(sl_dsa_c)
            if live < bucket:
                raw_b[live:].fill_(float("nan")); res_b[live:].fill_(float("nan")); delta_b[live:].fill_(float("nan"))
                q_a_b[live:].fill_(float("nan")); kv_a_b[live:].fill_(float("nan")); q_raw_b[live:].fill_(float("nan"))
                slots_b[live:] = 2 * 64 + torch.arange(bucket - live, dtype=torch.int64, device=dev)
                gslots_b[live:] = 4 * (idx_g.page_rows // idx_g.compress_ratio) + torch.arange(bucket - live, dtype=torch.int64, device=dev)
                pt_dsa_b[live:].fill_(999_999_999); sl_dsa_b[live:].fill_(128)
            for t in (hn_o, pre_p, pre_y, pp_r, pp_p, pp_y, po_r, np_r, npp_r, npp_p, npp_y, hd_o, qrot_o, wrot_o, sg_o, ip_hw, rp_qr, qa_q, da_o, da_l, sw_o, sw_l, su_o, dp_o, dp_l, gu_o):
                t.fill_(float("nan"))
            te_s.fill_(-77); te_l.fill_(-77); es_s.fill_(-77); es_l.fill_(-77)
            gc_wr.fill_(0xA5); ip_ic.fill_(0xA5); rp_kv.fill_(0xA5)
            d_live.fill_(live)

            alloc_before = _gpu_alloc_count()
            graph.replay()
            torch.cuda.synchronize()
            assert _gpu_alloc_count() == alloc_before, f"CUDA graph replay allocated GPU memory at live={live}"

            if live > 0:
                hn_rf = torch.empty((live, 16 * 96), dtype=torch.bfloat16, device=dev)
                res_rf = res_c[:live].clone()
                pre_pr = torch.empty((live, 4), dtype=torch.float32, device=dev)
                pre_yr = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                po_rr = torch.empty((live, 4, h), dtype=torch.bfloat16, device=dev)
                np_rr = torch.empty((live, 4, h), dtype=torch.bfloat16, device=dev)
                npp_rr = torch.empty((live, 4, h), dtype=torch.bfloat16, device=dev)
                npp_pr = torch.empty((live, 4), dtype=torch.float32, device=dev)
                npp_yr = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                npp_scr = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                hd_cr = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                hd_or = torch.empty((live, h), dtype=torch.bfloat16, device=dev)
                qr_rf = torch.empty((live, 1024), dtype=torch.bfloat16, device=dev)
                rp_kvr = torch.full((4, 64, dsa_g.record_bytes), 0xA5, dtype=torch.uint8, device=dev)
                qa_qr = torch.empty((live, 32, 576), dtype=torch.bfloat16, device=dev)
                da_or = torch.empty((live, 32, 512), dtype=torch.bfloat16, device=dev)
                da_lr = torch.empty((live, 32), dtype=torch.float32, device=dev)
                sw_or = torch.empty((live, 32, 512), dtype=torch.bfloat16, device=dev)
                sw_lr = torch.empty((live, 32), dtype=torch.float32, device=dev)
                su_or = torch.empty((live, 32, 256), dtype=torch.bfloat16, device=dev)
                dp_or = torch.empty((live, 16, 512), dtype=torch.bfloat16, device=dev)
                dp_lr = torch.empty((live, 16), dtype=torch.float32, device=dev)
                gu_or = torch.empty((live, 16, 256), dtype=torch.bfloat16, device=dev)

                hn_ex.launch(raw_c[:live], w_hn, hn_rf, scalars=(live,))
                ga_ex.launch(res_rf, keys_c[:live], kb_eg, val_c[:live], vb_eg, nk_eg, nq_eg, pg_eg, hs_eg, masked_c[:live], scalars=(live,))
                pre_ex.launch(res_rf, fn, scale, base, norm, pre_pr, pre_yr, scalars=(live,))
                po_ex.launch(delta_c[:live], res_rf, pp_c[:live], po_rr, scalars=(live,))
                np_ex.launch(delta_c[:live], dnw, res_rf, pp_c[:live], np_rr, scalars=(live,))
                npp_ex.launch(delta_c[:live], dnw, res_rf, pp_c[:live], fn, scale, base, norm, npp_rr, npp_pr, npp_yr, npp_scr, scalars=(live,))
                hd_ex.launch(res_rf, hfn, hscale, hbase, norm, hd_cr, hd_or, scalars=(live,))
                rp_ex.launch(q_a_c[:live], kv_a_c[:live], q_norm, kv_norm, slots_c[:live], pos_c[:live], inv_dsa, qr_rf, rp_kvr, scalars=(live,))
                qa_ex.launch(q_raw_c[:live], w_uk, pos_c[:live], inv_dsa, qa_qr, scalars=(live,))
                da_ex.launch(qa_qr, kv_pool_ro, pt_dsa_c[:live], sl_dsa_c[:live], cu_c[: live + 1], da_or, da_lr, da_sc, scalars=(live, live, 128, 4))
                sw_ex.launch(qa_qr, kv_pool_ro, pt_swa_c[:live], sl_swa_c[:live], cu_c[: live + 1], sw_or, sw_lr, sw_sc, scalars=(live, live, 2, 4))
                su_ex.launch(da_or, w_uv, gate_c[:live], da_lr, sink, su_or, scalars=(live,))
                dp_ex.launch(qa_qr, kv_pool_ro, pt_dsa_c[:live], sl_dsa_c[:live], cu_c[: live + 1], dp_or, dp_lr, dp_sc, scalars=(live, 128, 4))
                gu_ex.launch(dp_or, w_uv[:16].contiguous(), gate_c[:live, :16].contiguous(), gu_or, scalars=(live,))
                torch.cuda.synchronize()

                _assert_bits_equal(hn_o[:live], hn_rf, f"graph engram_hn live={live}")
                _assert_bits_equal(res_b[:live], res_rf, f"graph engram_ga live={live}")
                _assert_bits_equal(pre_y[:live], pre_yr, f"graph ihc_pre live={live}")
                _assert_bits_equal(po_r[:live], po_rr, f"graph ihc_post live={live}")
                _assert_bits_equal(np_r[:live], np_rr, f"graph ihc_norm_post live={live}")
                _assert_bits_equal(npp_r[:live], npp_rr, f"graph ihc_norm_post_pre r live={live}")
                _assert_bits_equal(npp_p[:live], npp_pr, f"graph ihc_norm_post_pre post live={live}")
                _assert_bits_equal(npp_y[:live], npp_yr, f"graph ihc_norm_post_pre y live={live}")
                _assert_bits_equal(hd_o[:live], hd_or, f"graph hc_head live={live}")
                _assert_bits_equal(rp_qr[:live], qr_rf, f"graph rank_norm_pack live={live}")
                assert torch.equal(rp_kv, rp_kvr), f"graph kv_cache live={live}"
                _assert_bits_equal(qa_q[:live], qa_qr, f"graph q_absorb live={live}")
                _assert_bits_equal(da_o[:live], da_or, f"graph dsa_decode live={live}")
                _assert_bits_equal(sw_o[:live], sw_or, f"graph swa_decode live={live}")
                _assert_bits_equal(su_o[:live], su_or, f"graph sink_gate_uv live={live}")
                _assert_bits_equal(dp_o[:live], dp_or, f"graph dsa_partial live={live}")
                _assert_bits_equal(gu_o[:live], gu_or, f"graph gate_uv live={live}")
            if live < bucket:
                for name, t in (
                    ("hn_o", hn_o), ("pre_y", pre_y), ("pp_y", pp_y), ("po_r", po_r), ("np_r", np_r),
                    ("npp_y", npp_y), ("hd_o", hd_o), ("qrot_o", qrot_o), ("sg_o", sg_o),
                    ("rp_qr", rp_qr), ("qa_q", qa_q), ("da_o", da_o), ("sw_o", sw_o),
                    ("su_o", su_o), ("dp_o", dp_o), ("gu_o", gu_o),
                ):
                    assert torch.isnan(t[live:].float()).all(), f"graph {name} touched tail live={live}"
                assert (te_s[live:] == -77).all() and (te_l[live:] == -77).all()
                assert (es_s[live:] == -77).all() and (es_l[live:] == -77).all()
                assert (gc_wr[4] == 0xA5).all() and (ip_ic[2] == 0xA5).all() and (rp_kv[2] == 0xA5).all()

    # Frozen CUDA graph replay at bucket=80 across the 64-row boundary (mma64 vs mma_prefill)
    b80 = 80
    q_raw80_c = (torch.randn((b80, 32, 256), generator=gen) * 0.3).bfloat16().to(dev)
    pos80_c = _thw(torch.arange(b80, dtype=torch.int64, device=dev))
    attn80_c = (torch.randn((b80, 32, 512), generator=gen) * 0.3).bfloat16().to(dev)
    gate80_c = (torch.randn((b80, 32, 256), generator=gen) * 0.5).bfloat16().to(dev)
    lse80_c = (torch.randn((b80, 32), generator=gen) * 2.0).float().to(dev)
    q_raw80_b, attn80_b, gate80_b, lse80_b = q_raw80_c.clone(), attn80_c.clone(), gate80_c.clone(), lse80_c.clone()
    qa80_o = torch.empty((b80, 32, 576), dtype=torch.bfloat16, device=dev)
    su80_o = torch.empty((b80, 32, 256), dtype=torch.bfloat16, device=dev)

    def body80():
        qa_lv.launch(q_raw80_b, w_uk, pos80_c, inv_dsa, qa80_o, d_live, scalars=(b80,))
        su_lv.launch(attn80_b, w_uv, gate80_b, lse80_b, sink, su80_o, d_live, scalars=(b80,))

    cap_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(cap_stream):
        body80()
    torch.cuda.current_stream().wait_stream(cap_stream)
    torch.cuda.synchronize()
    graph80 = torch.cuda.CUDAGraph()
    with kernel_resolution_guard():
        with torch.cuda.graph(graph80, stream=cap_stream):
            body80()
        torch.cuda.synchronize()
        for live in (0, 1, 16, 64, 65, 80, 7, 0):
            q_raw80_b.copy_(q_raw80_c); attn80_b.copy_(attn80_c); gate80_b.copy_(gate80_c); lse80_b.copy_(lse80_c)
            if live < b80:
                q_raw80_b[live:].fill_(float("nan")); attn80_b[live:].fill_(float("nan"))
                gate80_b[live:].fill_(float("nan")); lse80_b[live:].fill_(float("nan"))
            qa80_o.fill_(float("nan")); su80_o.fill_(float("nan"))
            d_live.fill_(live)
            alloc_before = _gpu_alloc_count()
            graph80.replay()
            torch.cuda.synchronize()
            assert _gpu_alloc_count() == alloc_before, f"bucket=80 graph replay allocated at live={live}"
            if live > 0:
                qa_rf = torch.empty((live, 32, 576), dtype=torch.bfloat16, device=dev)
                su_rf = torch.empty((live, 32, 256), dtype=torch.bfloat16, device=dev)
                qa_ex.launch(q_raw80_c[:live], w_uk, pos80_c[:live], inv_dsa, qa_rf, scalars=(live,))
                su_ex.launch(attn80_c[:live], w_uv, gate80_c[:live], lse80_c[:live], sink, su_rf, scalars=(live,))
                torch.cuda.synchronize()
                _assert_bits_equal(qa80_o[:live], qa_rf, f"graph80 q_absorb live={live}")
                _assert_bits_equal(su80_o[:live], su_rf, f"graph80 sink_gate_uv live={live}")
            if live < b80:
                assert torch.isnan(qa80_o[live:].float()).all() and torch.isnan(su80_o[live:].float()).all()


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
def test_hy4_live_rows_gpu_sanitizer_sweep():
    """Focused sweep launching EVERY distinct HY4 + HY4-Flash *_live kernel for memcheck & synccheck."""
    import torch
    from b12x.integration.cuteafd.hy4_engram import (
        HY4_FLASH_ENGRAM,
        compile_hy4_engram_gate_add_aot,
        compile_hy4_engram_head_norm_aot,
    )
    from b12x.integration.cuteafd.hy4_ihc import (
        HY4_FLASH_IHC,
        HY4_IHC,
        Hy4IhcGeometry,
        compile_hy4_hc_head_aot,
        compile_hy4_ihc_norm_post_aot,
        compile_hy4_ihc_norm_post_pre_aot,
        compile_hy4_ihc_post_aot,
        compile_hy4_ihc_post_pre_aot,
        compile_hy4_ihc_pre_aot,
    )
    from b12x.integration.cuteafd.hy4_indexer import (
        HY4_FLASH_INDEXER,
        HY4_INDEXER,
        compile_hy4_index_post_aot,
        compile_hy4_indexer_expand_slots_aot,
        compile_hy4_indexer_merge_expand_owned_aot,
        compile_hy4_indexer_pool_group_aot,
        compile_hy4_indexer_query_rope_aot,
        compile_hy4_indexer_score_groups_aot,
        compile_hy4_indexer_scored_topk_aot,
        compile_hy4_indexer_topk_expand_aot,
    )
    from b12x.integration.cuteafd.hy4_mla import (
        Hy4MlaGeometry,
        compile_hy4_mla_attention_aot,
        compile_hy4_mla_dsa_partial_aot,
        compile_hy4_mla_gate_uv_aot,
        compile_hy4_mla_q_absorb_aot,
        compile_hy4_mla_rank_norm_pack_aot,
        compile_hy4_mla_sink_gate_uv_aot,
        hy4_attention_layout,
        hy4_dsa_partial_scratch_bytes,
    )

    dev = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(35499)
    inv_dsa = _inv_freq(10_000_000.0, dev)
    d_live = torch.zeros((1,), dtype=torch.uint32, device=dev)

    bucket = 16
    h3 = 3072
    h6 = 6144
    h1 = 1024
    eg_g, ihc3, ihc6, ihc1 = HY4_FLASH_ENGRAM, HY4_FLASH_IHC, HY4_IHC, Hy4IhcGeometry(hidden=h1)
    idx_g, ig_g = HY4_FLASH_INDEXER, HY4_INDEXER
    g_bf16 = Hy4MlaGeometry(heads=32, window_size=None, kv_cache="bf16")
    g_fp8 = Hy4MlaGeometry(heads=32, window_size=None, kv_cache="fp8")
    g_i8 = Hy4MlaGeometry(heads=32, window_size=None, kv_cache="i8")
    g_i8i8 = Hy4MlaGeometry(heads=32, window_size=None, kv_cache="i8:i8")
    g_i4 = Hy4MlaGeometry(heads=32, window_size=None, kv_cache="i4")
    g_swa_i8 = Hy4MlaGeometry(heads=32, window_size=512, kv_cache="i8")
    g_swa_fp8 = Hy4MlaGeometry(heads=32, window_size=512, kv_cache="fp8")
    g_fb64 = Hy4MlaGeometry(heads=64, q_lora_rank=1024, window_size=None, kv_cache="bf16")
    g_h16 = Hy4MlaGeometry(heads=16, window_size=None, kv_cache="bf16")

    # Compile all distinct live kernel families
    p_hn = compile_hy4_engram_head_norm_aot(eg_g, live_rows=True)
    p_ga = compile_hy4_engram_gate_add_aot(eg_g, live_rows=True)
    p_pre3 = compile_hy4_ihc_pre_aot(ihc3, live_rows=True)
    p_pp3 = compile_hy4_ihc_post_pre_aot(ihc3, live_rows=True)
    p_po3 = compile_hy4_ihc_post_aot(ihc3, live_rows=True)
    p_npp3 = compile_hy4_ihc_norm_post_pre_aot(ihc3, live_rows=True)
    p_np3 = compile_hy4_ihc_norm_post_aot(ihc3, live_rows=True)
    p_hd3 = compile_hy4_hc_head_aot(ihc3, live_rows=True)
    p_pre6 = compile_hy4_ihc_pre_aot(ihc6, live_rows=True)
    p_pp6 = compile_hy4_ihc_post_pre_aot(ihc6, live_rows=True)
    p_po6 = compile_hy4_ihc_post_aot(ihc6, live_rows=True)
    p_pre1 = compile_hy4_ihc_pre_aot(ihc1, live_rows=True)
    p_po1 = compile_hy4_ihc_post_aot(ihc1, live_rows=True)
    p_qr = compile_hy4_indexer_query_rope_aot(idx_g, live_rows=True)
    p_pg = compile_hy4_indexer_pool_group_aot(idx_g, live_rows=True)
    p_sg = compile_hy4_indexer_score_groups_aot(idx_g, live_rows=True)
    p_te = compile_hy4_indexer_topk_expand_aot(idx_g, live_rows=True)
    p_st = compile_hy4_indexer_scored_topk_aot(idx_g, live_rows=True)
    p_me = compile_hy4_indexer_merge_expand_owned_aot(idx_g, live_rows=True)
    p_es = compile_hy4_indexer_expand_slots_aot(idx_g, live_rows=True)
    p_ip = compile_hy4_index_post_aot(ig_g, live_rows=True)
    p_rp_bf16 = compile_hy4_mla_rank_norm_pack_aot(g_bf16, live_rows=True)
    p_rp_fp8 = compile_hy4_mla_rank_norm_pack_aot(g_fp8, live_rows=True)
    p_rp_i8 = compile_hy4_mla_rank_norm_pack_aot(g_i8, live_rows=True)
    p_rp_i4 = compile_hy4_mla_rank_norm_pack_aot(g_i4, live_rows=True)
    p_qa = compile_hy4_mla_q_absorb_aot(g_i8, live_rows=True)
    p_qa_fb = compile_hy4_mla_q_absorb_aot(g_fb64, live_rows=True)
    p_su = compile_hy4_mla_sink_gate_uv_aot(g_i8, live_rows=True)
    p_su_fb = compile_hy4_mla_sink_gate_uv_aot(g_fb64, live_rows=True)
    p_gu = compile_hy4_mla_gate_uv_aot(g_h16, live_rows=True)
    p_dsa_bf16 = compile_hy4_mla_attention_aot(g_bf16, max_rows=64, max_context=2048, mode="decode", page_size=1, live_rows=True)
    p_dsa_fp8 = compile_hy4_mla_attention_aot(g_fp8, max_rows=64, max_context=2048, mode="decode", page_size=1, live_rows=True)
    p_dsa_i8 = compile_hy4_mla_attention_aot(g_i8, max_rows=64, max_context=2048, mode="decode", page_size=1, live_rows=True)
    p_dsa_i8i8 = compile_hy4_mla_attention_aot(g_i8i8, max_rows=64, max_context=2048, mode="decode", page_size=1, live_rows=True)
    p_dsa_i4 = compile_hy4_mla_attention_aot(g_i4, max_rows=64, max_context=2048, mode="decode", page_size=1, live_rows=True)
    p_swa_i8 = compile_hy4_mla_attention_aot(g_swa_i8, max_rows=64, max_context=512, mode="decode", page_size=64, live_rows=True)
    p_swa_fp8 = compile_hy4_mla_attention_aot(g_swa_fp8, max_rows=64, max_context=512, mode="decode", page_size=64, live_rows=True)
    p_dp_bf16 = compile_hy4_mla_dsa_partial_aot(g_bf16, max_rows=128, head_begin=0, head_count=16, num_splits=16, row_chunk_size=64, live_rows=True)
    p_dp_i8 = compile_hy4_mla_dsa_partial_aot(g_i8, max_rows=128, head_begin=0, head_count=16, num_splits=16, row_chunk_size=64, live_rows=True)

    # Shared tensors
    w3 = torch.ones((h3,), dtype=torch.bfloat16, device=dev)
    w6 = torch.ones((h6,), dtype=torch.bfloat16, device=dev)
    w1 = torch.ones((h1,), dtype=torch.bfloat16, device=dev)
    fn3 = torch.zeros((8, 4 * h3), dtype=torch.float32, device=dev)
    fn6 = torch.zeros((8, 4 * h6), dtype=torch.float32, device=dev)
    fn1 = torch.zeros((8, 4 * h1), dtype=torch.float32, device=dev)
    sc2 = torch.tensor([0.3, 0.7], dtype=torch.float32, device=dev)
    bs8 = torch.zeros((8,), dtype=torch.float32, device=dev)
    hfn3 = torch.zeros((4, 4 * h3), dtype=torch.float32, device=dev)
    hsc1 = torch.tensor([0.5], dtype=torch.float32, device=dev)
    hbs4 = torch.zeros((4,), dtype=torch.float32, device=dev)
    big_sc = torch.empty((32 * 1024 * 1024,), dtype=torch.uint8, device=dev)

    w_kv = torch.zeros((128, 128), dtype=torch.float32, device=dev)
    ape = torch.zeros((4, 128), dtype=torch.float32, device=dev)
    kn = torch.ones((128,), dtype=torch.float32, device=dev)
    kw = torch.ones((128,), dtype=torch.bfloat16, device=dev)
    kb = torch.zeros((128,), dtype=torch.bfloat16, device=dev)
    qn = torch.ones((1024,), dtype=torch.bfloat16, device=dev)
    kvn = torch.ones((512,), dtype=torch.bfloat16, device=dev)
    w_uk32 = torch.zeros((32, 512, 192), dtype=torch.bfloat16, device=dev)
    w_uk64 = torch.zeros((64, 512, 192), dtype=torch.bfloat16, device=dev)
    w_uv32 = torch.zeros((32, 256, 512), dtype=torch.bfloat16, device=dev)
    w_uv64 = torch.zeros((64, 256, 512), dtype=torch.bfloat16, device=dev)
    sink32 = torch.zeros((32,), dtype=torch.float32, device=dev)
    sink64 = torch.zeros((64,), dtype=torch.float32, device=dev)
    kv_bf16 = torch.zeros((2, 64, 576), dtype=torch.bfloat16, device=dev)
    kv_fp8 = torch.zeros((2, 64, g_fp8.record_bytes), dtype=torch.uint8, device=dev)
    kv_i8 = torch.zeros((2, 64, g_i8.record_bytes), dtype=torch.uint8, device=dev)
    kv_i8i8 = torch.zeros((2, 64, g_i8i8.record_bytes), dtype=torch.uint8, device=dev)
    kv_i4 = torch.zeros((2, 64, g_i4.record_bytes), dtype=torch.uint8, device=dev)
    gc = torch.zeros((2, idx_g.page_bytes), dtype=torch.uint8, device=dev)
    ic = torch.zeros((2, ig_g.page_bytes), dtype=torch.uint8, device=dev)

    for live in (0, 1, 2, 3, 7, bucket):
        d_live.fill_(live)
        pos = _thw(torch.arange(bucket, dtype=torch.int64, device=dev))
        slots = torch.arange(bucket, dtype=torch.int64, device=dev)
        slots[0] = -1
        if live < bucket:
            slots[live:] = 999_999_999

        # Engram
        p_hn.launch(torch.zeros((bucket, 16, 96), dtype=torch.bfloat16, device=dev), torch.ones((16, 96), dtype=torch.bfloat16, device=dev), torch.empty((bucket, 16 * 96), dtype=torch.bfloat16, device=dev), d_live, scalars=(bucket,))
        p_ga.launch(torch.zeros((bucket, 4, h3), dtype=torch.bfloat16, device=dev), torch.zeros((bucket, 4, h3), dtype=torch.bfloat16, device=dev), torch.zeros((4, h3), dtype=torch.bfloat16, device=dev), torch.zeros((bucket, h3), dtype=torch.bfloat16, device=dev), torch.zeros((h3,), dtype=torch.bfloat16, device=dev), torch.ones((4, h3), dtype=torch.bfloat16, device=dev), torch.ones((4, h3), dtype=torch.bfloat16, device=dev), w3, torch.zeros((4, h3), dtype=torch.bfloat16, device=dev), torch.zeros((bucket,), dtype=torch.uint8, device=dev), d_live, scalars=(bucket,))

        # iHC (H=3072, H=6144, H=1024)
        r3 = torch.zeros((bucket, 4, h3), dtype=torch.bfloat16, device=dev)
        d3 = torch.zeros((bucket, h3), dtype=torch.bfloat16, device=dev)
        pp = torch.ones((bucket, 4), dtype=torch.float32, device=dev)
        p_pre3.launch(r3, fn3, sc2, bs8, w3, torch.empty((bucket, 4), dtype=torch.float32, device=dev), torch.empty((bucket, h3), dtype=torch.bfloat16, device=dev), d_live, scalars=(bucket,))
        p_pp3.launch(d3, r3, pp, fn3, sc2, bs8, w3, torch.empty_like(r3), torch.empty((bucket, 4), dtype=torch.float32, device=dev), torch.empty_like(d3), d_live, scalars=(bucket,))
        p_po3.launch(d3, r3, pp, torch.empty_like(r3), d_live, scalars=(bucket,))
        p_npp3.launch(d3, w3, r3, pp, fn3, sc2, bs8, w3, torch.empty_like(r3), torch.empty((bucket, 4), dtype=torch.float32, device=dev), torch.empty_like(d3), torch.empty_like(d3), d_live, scalars=(bucket,))
        p_np3.launch(d3, w3, r3, pp, torch.empty_like(r3), d_live, scalars=(bucket,))
        p_hd3.launch(r3, hfn3, hsc1, hbs4, w3, torch.empty_like(d3), torch.empty_like(d3), d_live, scalars=(bucket,))
        r6 = torch.zeros((bucket, 4, h6), dtype=torch.bfloat16, device=dev)
        d6 = torch.zeros((bucket, h6), dtype=torch.bfloat16, device=dev)
        p_pre6.launch(r6, fn6, sc2, bs8, w6, torch.empty((bucket, 4), dtype=torch.float32, device=dev), torch.empty_like(d6), d_live, scalars=(bucket,))
        p_pp6.launch(d6, r6, pp, fn6, sc2, bs8, w6, torch.empty_like(r6), torch.empty((bucket, 4), dtype=torch.float32, device=dev), torch.empty_like(d6), d_live, scalars=(bucket,))
        p_po6.launch(d6, r6, pp, torch.empty_like(r6), d_live, scalars=(bucket,))
        r1 = torch.zeros((bucket, 4, h1), dtype=torch.bfloat16, device=dev)
        d1 = torch.zeros((bucket, h1), dtype=torch.bfloat16, device=dev)
        p_pre1.launch(r1, fn1, sc2, bs8, w1, torch.empty((bucket, 4), dtype=torch.float32, device=dev), torch.empty_like(d1), d_live, scalars=(bucket,))
        p_po1.launch(d1, r1, pp, torch.empty_like(r1), d_live, scalars=(bucket,))

        # Indexer (all 8, including kernel_1row and kernel_8row)
        p_qr.launch(torch.zeros((bucket, 16, 128), dtype=torch.bfloat16, device=dev), torch.zeros((bucket, 16), dtype=torch.bfloat16, device=dev), pos, inv_dsa, torch.empty((bucket, 16, 128), dtype=torch.bfloat16, device=dev), torch.empty((bucket, 16), dtype=torch.float32, device=dev), d_live, scalars=(bucket,))
        p_pg.launch(torch.zeros((bucket, 4, 128), dtype=torch.bfloat16, device=dev), w_kv, w_kv, ape, kn, pos, slots, inv_dsa, gc, d_live, scalars=(bucket,))
        pt_idx = torch.zeros((bucket, 2), dtype=torch.int32, device=dev)
        lims = torch.full((bucket,), 16, dtype=torch.int32, device=dev)
        if live < bucket:
            pt_idx[live:].fill_(999_999)
        p_sg.launch(torch.zeros((1, 16, 128), dtype=torch.bfloat16, device=dev), torch.zeros((1, 16), dtype=torch.float32, device=dev), gc, pt_idx[:1], lims[:1], torch.empty((1, 32), dtype=torch.float32, device=dev), d_live, scalars=(1, 32, 2))
        p_sg.launch(torch.zeros((bucket, 16, 128), dtype=torch.bfloat16, device=dev), torch.zeros((bucket, 16), dtype=torch.float32, device=dev), gc, pt_idx, lims, torch.empty((bucket, 32), dtype=torch.float32, device=dev), d_live, scalars=(bucket, 32, 2))
        pi32 = torch.full((bucket,), 63, dtype=torch.int32, device=dev)
        if live < bucket:
            pi32[live:].fill_(999_999)
        p_te.launch(torch.zeros((bucket, 32), dtype=torch.float32, device=dev), pi32, pt_idx, torch.empty((bucket, 2048), dtype=torch.int32, device=dev), torch.empty((bucket,), dtype=torch.int32, device=dev), d_live, scalars=(bucket, 32, 2))
        p_st.launch(torch.zeros((bucket, 32), dtype=torch.float32, device=dev), pi32, lims, torch.empty((bucket, idx_g.group_topk), dtype=torch.float32, device=dev), torch.empty((bucket, idx_g.group_topk), dtype=torch.int32, device=dev), d_live, scalars=(bucket, 32, 2, 0))
        p_me.launch(torch.zeros((bucket, 2 * idx_g.group_topk), dtype=torch.float32, device=dev), torch.zeros((bucket, 2 * idx_g.group_topk), dtype=torch.int32, device=dev), pi32, pt_idx, torch.empty((bucket, 2048), dtype=torch.int32, device=dev), torch.empty((bucket,), dtype=torch.int32, device=dev), torch.empty((bucket, 2048), dtype=torch.int32, device=dev), d_live, scalars=(bucket, 2, 0, 1))
        p_es.launch(torch.zeros((bucket, 4), dtype=torch.int32, device=dev), pi32, pt_idx, torch.empty((bucket, 2048), dtype=torch.int32, device=dev), torch.empty((bucket,), dtype=torch.int32, device=dev), d_live, scalars=(bucket, 4, 2))
        p_ip.launch(torch.zeros((bucket, 32, 128), dtype=torch.bfloat16, device=dev), torch.zeros((bucket, 128), dtype=torch.bfloat16, device=dev), torch.zeros((bucket, 32), dtype=torch.bfloat16, device=dev), pos, slots, inv_dsa, kw, kb, torch.empty((bucket, 32, 128), dtype=torch.float8_e4m3fn, device=dev), torch.empty((bucket, 32), dtype=torch.float32, device=dev), ic, d_live, scalars=(bucket,))

        # MLA prep + UV (fast + fallback + DFly2 rows=80)
        qa1024 = torch.zeros((bucket, 1024), dtype=torch.bfloat16, device=dev)
        kva = torch.zeros((bucket, 576), dtype=torch.bfloat16, device=dev)
        p_rp_bf16.launch(qa1024, kva, qn, kvn, slots, pos, inv_dsa, torch.empty_like(qa1024), kv_bf16, d_live, scalars=(bucket,))
        p_rp_fp8.launch(qa1024, kva, qn, kvn, slots, pos, inv_dsa, torch.empty_like(qa1024), kv_fp8, d_live, scalars=(bucket,))
        p_rp_i8.launch(qa1024, kva, qn, kvn, slots, pos, inv_dsa, torch.empty_like(qa1024), kv_i8, d_live, scalars=(bucket,))
        p_rp_i4.launch(qa1024, kva, qn, kvn, slots, pos, inv_dsa, torch.empty_like(qa1024), kv_i4, d_live, scalars=(bucket,))
        p_qa.launch(torch.zeros((bucket, 32, 256), dtype=torch.bfloat16, device=dev), w_uk32, pos, inv_dsa, torch.empty((bucket, 32, 576), dtype=torch.bfloat16, device=dev), d_live, scalars=(bucket,))
        p_qa.launch(torch.zeros((80, 32, 256), dtype=torch.bfloat16, device=dev), w_uk32, _thw(torch.arange(80, dtype=torch.int64, device=dev)), inv_dsa, torch.empty((80, 32, 576), dtype=torch.bfloat16, device=dev), d_live, scalars=(80,))
        p_qa_fb.launch(torch.zeros((bucket, 64, 256), dtype=torch.bfloat16, device=dev), w_uk64, pos, inv_dsa, torch.empty((bucket, 64, 576), dtype=torch.bfloat16, device=dev), d_live, scalars=(bucket,))
        p_su.launch(torch.zeros((bucket, 32, 512), dtype=torch.bfloat16, device=dev), w_uv32, torch.zeros((bucket, 32, 256), dtype=torch.bfloat16, device=dev), torch.zeros((bucket, 32), dtype=torch.float32, device=dev), sink32, torch.empty((bucket, 32, 256), dtype=torch.bfloat16, device=dev), d_live, scalars=(bucket,))
        p_su.launch(torch.zeros((80, 32, 512), dtype=torch.bfloat16, device=dev), w_uv32, torch.zeros((80, 32, 256), dtype=torch.bfloat16, device=dev), torch.zeros((80, 32), dtype=torch.float32, device=dev), sink32, torch.empty((80, 32, 256), dtype=torch.bfloat16, device=dev), d_live, scalars=(80,))
        p_su_fb.launch(torch.zeros((bucket, 64, 512), dtype=torch.bfloat16, device=dev), w_uv64, torch.zeros((bucket, 64, 256), dtype=torch.bfloat16, device=dev), torch.zeros((bucket, 64), dtype=torch.float32, device=dev), sink64, torch.empty((bucket, 64, 256), dtype=torch.bfloat16, device=dev), d_live, scalars=(bucket,))
        p_gu.launch(torch.zeros((bucket, 16, 512), dtype=torch.bfloat16, device=dev), w_uv32[:16].contiguous(), torch.zeros((bucket, 16, 256), dtype=torch.bfloat16, device=dev), torch.empty((bucket, 16, 256), dtype=torch.bfloat16, device=dev), d_live, scalars=(bucket,))

        # MLA DSA decode (all formats + 0-cand + -1 slot), SWA decode, chunked DSA partial (80 rows)
        q_mla = torch.zeros((bucket, 32, 576), dtype=torch.bfloat16, device=dev)
        pt_dsa = torch.arange(64, dtype=torch.int32, device=dev).unsqueeze(0).expand(bucket, 64).contiguous()
        pt_dsa[:, 2] = -1
        sl_dsa = torch.full((bucket,), 64, dtype=torch.int32, device=dev)
        sl_dsa[0] = 0
        cu = torch.arange(bucket + 1, dtype=torch.int32, device=dev)
        if live < bucket:
            pt_dsa[live:].fill_(999_999_999)
        o32 = torch.empty((bucket, 32, 512), dtype=torch.bfloat16, device=dev)
        l32 = torch.empty((bucket, 32), dtype=torch.float32, device=dev)
        p_dsa_bf16.launch(q_mla, kv_bf16, pt_dsa, sl_dsa, cu, o32, l32, big_sc, d_live, scalars=(bucket, bucket, 64, 4))
        p_dsa_fp8.launch(q_mla, kv_fp8, pt_dsa, sl_dsa, cu, o32, l32, big_sc, d_live, scalars=(bucket, bucket, 64, 4))
        p_dsa_i8.launch(q_mla, kv_i8, pt_dsa, sl_dsa, cu, o32, l32, big_sc, d_live, scalars=(bucket, bucket, 64, 4))
        p_dsa_i8i8.launch(q_mla, kv_i8i8, pt_dsa, sl_dsa, cu, o32, l32, big_sc, d_live, scalars=(bucket, bucket, 64, 4))
        p_dsa_i4.launch(q_mla, kv_i4, pt_dsa, sl_dsa, cu, o32, l32, big_sc, d_live, scalars=(bucket, bucket, 64, 4))

        pt_swa = torch.zeros((bucket, 2), dtype=torch.int32, device=dev)
        sl_swa = torch.full((bucket,), 64, dtype=torch.int32, device=dev)
        p_swa_i8.launch(q_mla, kv_i8, pt_swa, sl_swa, cu, o32, l32, big_sc, d_live, scalars=(bucket, bucket, 2, 4))
        p_swa_fp8.launch(q_mla, kv_fp8, pt_swa, sl_swa, cu, o32, l32, big_sc, d_live, scalars=(bucket, bucket, 2, 4))

        # Multi-chunk DSA partial (80 rows > chunk 64)
        q80 = torch.zeros((80, 32, 576), dtype=torch.bfloat16, device=dev)
        pt80 = torch.arange(64, dtype=torch.int32, device=dev).unsqueeze(0).expand(80, 64).contiguous()
        sl80 = torch.full((80,), 64, dtype=torch.int32, device=dev)
        sl80[0] = 0
        cu80 = torch.arange(81, dtype=torch.int32, device=dev)
        if live < 80:
            pt80[live:].fill_(999_999_999)
        o80 = torch.empty((80, 16, 512), dtype=torch.bfloat16, device=dev)
        l80 = torch.empty((80, 16), dtype=torch.float32, device=dev)
        p_dp_bf16.launch(q80, kv_bf16, pt80, sl80, cu80, o80, l80, big_sc, d_live, scalars=(80, 64, 4))
        p_dp_i8.launch(q80, kv_i8, pt80, sl80, cu80, o80, l80, big_sc, d_live, scalars=(80, 64, 4))
        torch.cuda.synchronize()

    # Exercise bucket=80 across the 64-row boundary (mma64 active + mma_prefill active) under sanitizer
    for live80 in (0, 1, 64, 65, 80):
        d_live.fill_(live80)
        p_qa.launch(torch.zeros((80, 32, 256), dtype=torch.bfloat16, device=dev), w_uk32, _thw(torch.arange(80, dtype=torch.int64, device=dev)), inv_dsa, torch.empty((80, 32, 576), dtype=torch.bfloat16, device=dev), d_live, scalars=(80,))
        p_su.launch(torch.zeros((80, 32, 512), dtype=torch.bfloat16, device=dev), w_uv32, torch.zeros((80, 32, 256), dtype=torch.bfloat16, device=dev), torch.zeros((80, 32), dtype=torch.float32, device=dev), sink32, torch.empty((80, 32, 256), dtype=torch.bfloat16, device=dev), d_live, scalars=(80,))
        torch.cuda.synchronize()
