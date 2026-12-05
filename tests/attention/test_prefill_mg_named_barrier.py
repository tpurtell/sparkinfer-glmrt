"""Regression tests for unaligned named barriers in UnifiedPrefillMGKernel.

In PTX ISA, ``bar.sync id, count`` (emitted by ``cute.arch.barrier``) is
implicitly ``.aligned`` and requires every participating thread to reach the
identical textual instruction. ``UnifiedPrefillMGKernel`` synchronizes its
warp-specialized IO producer branch and math consumer branch across distinct
PCs on ``barrier_id=1`` (``number_of_threads=self.block_threads``) for both
``n_buf == 1`` and ``n_buf > 1``. Those calls must emit unaligned
``barrier.sync 1, <block_threads>`` via ``sync_named_barrier``
(``nvvm.barrier_cta_sync(..., aligned=False)``); otherwise
``compute-sanitizer --tool synccheck`` aborts on SM121 with divergent-thread
barrier errors and ``cudaErrorLaunchFailure (719)``.
"""

from __future__ import annotations

import pathlib
import re

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass.cute.runtime import make_fake_compact_tensor

from b12x.attention._shared.mla import prefill_mg
from b12x.attention._shared.mla.prefill_mg import UnifiedPrefillMGKernel
from b12x.attention._shared.mla.smem_mg import make_smem_layout_mg
from b12x.attention._shared.mla.traits import (
    ComputeMode,
    ModelType,
    ScaleFormat,
    make_unified_traits,
)
from tests._reference.helpers import require_b12x


def test_prefill_mg_uses_unaligned_cta_barrier_1():
    src = pathlib.Path(prefill_mg.__file__).read_text()
    assert "cute.arch.barrier(barrier_id=1, number_of_threads=self.block_threads)" not in src, (
        "UnifiedPrefillMGKernel must use sync_named_barrier (unaligned barrier.cta.sync) "
        "for split-PC IO/math barrier_id=1"
    )
    assert src.count("sync_named_barrier(barrier_id=1, number_of_threads=self.block_threads)") == 3


@pytest.mark.parametrize("arch", (120, 121))
@pytest.mark.parametrize(
    ("case_id", "model_type", "compute_mode", "scale_format", "expected_bufs"),
    [
        ("dsv4_fp8_nbuf2", ModelType.DSV4, ComputeMode.FP8, ScaleFormat.UE8M0_BYTE, 2),
        ("glm_fp8_nbuf2", ModelType.GLM_NSA, ComputeMode.FP8, ScaleFormat.ARBITRARY_FP32, 2),
        ("glm_i8_nbuf1", ModelType.GLM_NSA, ComputeMode.BF16, ScaleFormat.INT8_ASYM_G64, 1),
    ],
)
def test_prefill_mg_ptx_uses_unaligned_barrier_1(
    tmp_path, monkeypatch, arch, case_id, model_type, compute_mode, scale_format, expected_bufs
):
    del case_id
    monkeypatch.chdir(tmp_path)

    traits = make_unified_traits(model_type, compute_mode, scale_format)
    layout = make_smem_layout_mg(traits, 2)
    assert layout.kv_bufs == expected_bufs

    q_dim = traits.d_nope + traits.d_rope
    num_heads = 32
    topk = 512
    kernel = UnifiedPrefillMGKernel(
        traits,
        layout,
        page_block_size=64,
        num_tiles=topk // 64,
        replicate_h=num_heads // layout.heads_per_cta,
        num_heads=num_heads,
        q_stride=(num_heads * q_dim, q_dim, 1),
        indices_stride0=topk,
        output_stride=(num_heads * traits.d_v, traits.d_v, 1),
        out_lse_stride=(num_heads, 1),
        has_sink=False,
        topk=topk,
        has_extra=False,
    )
    block_threads = kernel.block_threads

    q = make_fake_compact_tensor(
        cutlass.BFloat16, (cute.sym_int(), num_heads, q_dim), stride_order=(2, 1, 0), assumed_align=16
    )
    kv = make_fake_compact_tensor(
        cutlass.Uint8, (64 * 64 * traits.kv_gmem_stride,), assumed_align=16
    )
    idx = make_fake_compact_tensor(
        cutlass.Int32, (cute.sym_int(), topk), stride_order=(1, 0), assumed_align=4
    )
    tlen = make_fake_compact_tensor(cutlass.Int32, (cute.sym_int(),), assumed_align=4)
    sink = make_fake_compact_tensor(cutlass.Float32, (1,), assumed_align=4)
    out = make_fake_compact_tensor(
        cutlass.BFloat16, (cute.sym_int(), num_heads, traits.d_v), stride_order=(2, 1, 0), assumed_align=16
    )
    lse = make_fake_compact_tensor(
        cutlass.Float32, (cute.sym_int(), num_heads), stride_order=(1, 0), assumed_align=4
    )

    cute.compile(
        kernel,
        q,
        kv,
        idx,
        tlen,
        sink,
        out,
        lse,
        cutlass.Float32(1.0),
        cutlass.Float32(1.0),
        cutlass.Int64(64 * traits.kv_gmem_stride),
        cutlass.Int32(4),
        cuda.CUstream(0),
        options=f"--keep-ptx --dump-dir={tmp_path} --gpu-arch=sm_{arch}a",
    )
    ptx_files = sorted(tmp_path.glob("*.ptx"))
    assert ptx_files, "expected --keep-ptx to write PTX"
    ptx = "\n".join(p.read_text() for p in ptx_files)

    unaligned = re.findall(rf"\bbarrier\.sync\s+1,\s*{block_threads};", ptx)
    assert len(unaligned) == 2, (
        f"expected 2 unaligned barrier.sync 1, {block_threads} ops (IO + math), got {unaligned}"
    )
    assert not re.search(rf"\bbar\.sync\s+1,\s*{block_threads};", ptx)
    assert not re.search(rf"\bbarrier\.sync\.aligned\s+1,\s*{block_threads};", ptx)


@pytest.mark.parametrize("kv_cache", ("fp8", "i8:bf16"))
def test_prefill_mg_named_barrier_gpu_oracle(kv_cache):
    require_b12x()
    from b12x.attention._shared.kv_int_quant import pack_mla_record_torch, parse_mla_kv_cache
    from b12x.attention._shared.mla.reference import (
        pack_mla_kv_cache_reference,
        unpack_mla_kv_cache_reference,
    )
    from b12x.integration.cuteafd._common import GLM53
    from b12x.integration.cuteafd.glm_sparse_mla import compile_glm_sparse_mla_aot
    from tests.integration.test_cuteafd_mla_k2_int_bf16 import (
        _cosine,
        _rel_rmse,
        _sparse_mla_fp32_oracle,
    )

    g = GLM53
    rope_dim = 64
    topk = int(getattr(g, "sparse_topk", g.index_topk))
    pages = 16
    slots = pages * g.page_rows
    rows = 4

    gen = torch.Generator(device="cuda").manual_seed(29401)
    lat = (torch.randn((slots, 512), generator=gen, device="cuda") * 0.5).to(torch.bfloat16)
    rope = (torch.randn((slots, rope_dim), generator=gen, device="cuda") * 0.5).to(torch.bfloat16)
    q = (torch.randn((rows, g.heads, 512 + rope_dim), generator=gen, device="cuda") * 0.3).to(
        torch.bfloat16
    )

    if kv_cache == "fp8":
        cache = pack_mla_kv_cache_reference(lat, rope).view(pages, g.page_rows * 656).contiguous()
        rec_bytes = 656
    else:
        lay = parse_mla_kv_cache(kv_cache, latent_dim=512, rope_dim=rope_dim)
        cache = pack_mla_record_torch(lat, rope, lay).view(pages, g.page_rows * lay.record_bytes).contiguous()
        rec_bytes = lay.record_bytes
    cache[0, :rec_bytes].fill_(0xFF)

    indices = torch.full((rows, topk), -1, dtype=torch.int32, device="cuda")
    lengths = torch.tensor([512, 192, 64, 137], dtype=torch.int32, device="cuda")
    for r in range(rows):
        ln = int(lengths[r].item())
        indices[r, :ln] = torch.randint(1, slots, (ln,), generator=gen, dtype=torch.int32, device="cuda")
        indices[r, 3] = -1

    prog = compile_glm_sparse_mla_aot(g, route="prefill", max_rows=8, kv_cache=kv_cache)
    scratch = torch.empty((max(1024, prog.scratch_bytes(8)["scratch"]),), dtype=torch.uint8, device="cuda")
    out = torch.full((rows, g.heads, 512), float("nan"), dtype=torch.bfloat16, device="cuda")

    prog.launch(q, cache, indices, lengths, out, scratch, scalars=(rows,))
    torch.cuda.synchronize()

    assert torch.isfinite(out).all()
    assert int(torch.count_nonzero(out).item()) > 0

    if kv_cache == "fp8":
        vals = unpack_mla_kv_cache_reference(cache.view(slots, 656)).squeeze(1).float()
        torch.backends.cuda.matmul.allow_tf32 = False
        oracle = torch.zeros((rows, g.heads, 512), dtype=torch.float32, device="cuda")
        for r in range(rows):
            ln = int(lengths[r].item())
            idx_r = indices[r, :ln]
            valid = idx_r >= 0
            kv_r = vals[idx_r[valid].long()]
            scores = (q[r].float() @ kv_r.T) * g.softmax_scale
            oracle[r] = scores.softmax(dim=-1) @ kv_r[:, :512]
    else:
        oracle = _sparse_mla_fp32_oracle(
            q,
            cache,
            indices,
            lengths,
            kv_cache=kv_cache,
            page_rows=g.page_rows,
            softmax_scale=g.softmax_scale,
            rope_dim=rope_dim,
        )

    assert _cosine(out, oracle) > 0.9999
    assert _rel_rmse(out, oracle) < 0.01
