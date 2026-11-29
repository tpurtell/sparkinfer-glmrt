"""CPU-only contracts and exact-byte parity layout oracle for K4.

These checks construct real launchers but do not execute CUDA kernels. The
Torch oracle models ownership/gather/attention; it is not a GPU writer gate.
"""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.attention._shared.kv_int_quant import (
    pack_mla_record_torch, parse_mla_kv_cache, unpack_mla_record_torch,
)
from b12x.attention._shared.mla.traits import ComputeMode
from b12x.integration.cuteafd import GLM53, GLM53_FLASH, FLASH
from b12x.integration.cuteafd import (
    context_split as cs, glm_attention, glmf_split, hy4_mla, kimi_dsa,
    kimi_mla, kimi_split, mistral_large4 as ml4,
)

ROPE = {"bf16": 1152, "fp8": 656, "i8:bf16": 672, "i8:i8": 608,
        "i4:bf16": 416, "i4:i8": 352}
NOPE = {"bf16": 1024, "fp8": 528, "i8": 544, "i4": 288}
CASES = [(g, tag, width) for g, formats in
         ((GLM53, ROPE), (GLM53_FLASH, NOPE), (ml4.rope_attention(), ROPE),
          (ml4.nope_attention(), NOPE)) for tag, width in formats.items()]


def descriptor(monkeypatch, module):
    monkeypatch.setattr(module, "compile_program",
                        lambda launch, **kw: SimpleNamespace(launch=launch, **kw))


def operand(p, name):
    return next(o for o in p.operands if o.name == name)


@pytest.mark.parametrize("g,tag,width", CASES)
def test_glm_family_partial_and_gather(monkeypatch, g, tag, width):
    descriptor(monkeypatch, cs)
    keys = []
    for begin in (0, 32):
        p = cs.compile_sparse_mla_partial_aot(g, max_rows=64, head_begin=begin,
                                             head_count=32, num_splits=4, kv_cache=tag)
        keys.append(p.key)
        assert p.launch.record_bytes == width
        assert p.launch.page_bytes == 64 * width
        assert p.launch.decode.traits.kv_gmem_stride == width
        if tag != "fp8":
            assert p.launch.decode.traits.compute_mode == ComputeMode.BF16
        assert operand(p, "cache").shape == f"[pages,{64 * width}]"
        assert operand(p, "out").shape == "[rows,32,512]"
        assert operand(p, "lse").dtype == torch.float32
        assert [(s.name, s.ctype) for s in p.scalars] == [("rows", "int32")]
        assert p.scratch["scratch"](1) <= p.scratch["scratch"](64)
    assert keys[0] != keys[1]
    gather = cs.compile_mla_paged_staging_gather_aot(kv_cache=tag, rope_dim=g.qk_rope_dim)
    legacy = cs.compile_paged_staging_gather_aot(row_bytes=width, page_rows=64)
    assert gather.key == legacy.key == (width, 64, 64 * width)
    assert gather.operands == legacy.operands
    assert [s.name for s in gather.scalars] == ["rows", "page_stride", "page_offset"]


def test_native_and_alias_keys(monkeypatch):
    descriptor(monkeypatch, cs)
    kw = dict(max_rows=64, head_count=32, num_splits=4)
    for g in (GLM53, ml4.rope_attention(), FLASH):
        p = cs.compile_sparse_mla_partial_aot(g, **kw)
        assert p.key[-1] == p.launch.scale  # old default key shape
        assert "kv_cache" not in p.geometry
    def key(tag, precision="fp8"):
        return cs.compile_sparse_mla_partial_aot(GLM53, kv_cache=tag,
                                                 precision=precision, **kw).key
    assert key("i8") == key("i8:bf16") == key("i8", "bf16")
    assert key("i4") == key("i4:bf16")
    assert key("fp8") == key("fp8:bf16")
    assert key("fp8") != key("fp8", "bf16")
    assert len({key(tag) for tag in ROPE}) == len(ROPE)
    for g, tag in ((GLM53_FLASH, "i8:i8"), (GLM53, "fp8:i8"), (FLASH, "i4")):
        with pytest.raises(ValueError):
            cs.compile_sparse_mla_partial_aot(g, kv_cache=tag, **kw)


@pytest.mark.parametrize("tag,width", ROPE.items())
@pytest.mark.parametrize("chunk", [None, 64])
def test_kimi_sparse_partial(monkeypatch, tag, width, chunk):
    descriptor(monkeypatch, kimi_dsa)
    g = kimi_mla.KimiMlaGeometry(name="kimi_k31_mla", norm_eps=1e-5, kv_cache=tag)
    for begin in (0, 48):
        p = kimi_dsa.compile_kimi_sparse_mla_partial_aot(
            g, max_rows=128, head_begin=begin, row_chunk_size=chunk)
        assert operand(p, "kv_cache").dtype == torch.uint8
        assert operand(p, "kv_cache").shape == f"[pool_tokens,{width}]"
        assert p.geometry["record_bytes"] == width and p.geometry["lse_base"] == 2
        assert p.launch.page_size == 1
        if tag.startswith("i"):
            assert p.launch.forward.kv_record_layout == parse_mla_kv_cache(tag)
        if chunk:
            assert p.scratch["scratch"](64) == p.scratch["scratch"](128)


@pytest.mark.parametrize("tag,width", ROPE.items())
@pytest.mark.parametrize("heads", [32, 64])
def test_hy4_partial(monkeypatch, tag, width, heads):
    descriptor(monkeypatch, hy4_mla)
    g = hy4_mla.Hy4MlaGeometry(heads=heads, window_size=None, kv_cache=tag)
    for begin in (0, heads // 2):
        p = hy4_mla.compile_hy4_mla_dsa_partial_aot(
            g, head_begin=begin, head_count=heads // 2, max_rows=128)
        assert operand(p, "kv_cache").shape == (
            "[pool_tokens,576]" if tag == "bf16" else f"[pool_tokens,{width}]")
        assert operand(p, "kv_cache").dtype == (torch.bfloat16 if tag == "bf16" else torch.uint8)
        assert p.geometry["lse_base"] == 2
        assert ":" not in p.name
        if tag.startswith("i"):
            assert p.launch.forward.kv_record_layout == g.kv_layout
        assert p.scratch["scratch"](64) == p.scratch["scratch"](128)


@pytest.mark.parametrize("tag,width", ROPE.items())
def test_tp2_writer_record_is_not_head_sharded(monkeypatch, tag, width):
    for module in (glm_attention, kimi_split, hy4_mla, ml4):
        descriptor(monkeypatch, module)
    for heads in (32, 64):
        p = glm_attention.compile_glm_attention_stage_aot(
            replace(GLM53, heads=heads), stage="rank_pack", max_rows=64, kv_cache=tag)
        assert operand(p, "cache").shape == f"[pages,{width * 64}]"
        p = ml4.compile_rank_pack_aot(replace(ml4.ML4, heads=heads), rope=True,
                                     max_rows=64, kv_cache=tag)
        assert operand(p, "cache").shape == f"[pages,{width * 64}]"
    for heads in (48, 96):
        g = kimi_mla.KimiMlaGeometry(heads=heads, kv_cache=tag)
        p = kimi_split.compile_kimi_mla_rank_norm_aot(g, max_rows=64)
        assert operand(p, "kv_cache").shape == (
            "[pages,64,576]" if tag == "bf16" else f"[pages,64,{width}]")
    for heads in (16, 32, 64):
        g = hy4_mla.Hy4MlaGeometry(heads=heads, window_size=None, kv_cache=tag)
        p = hy4_mla.compile_hy4_mla_rank_norm_pack_aot(g)
        assert operand(p, "kv_cache").shape == (
            "[pages,64,576]" if tag == "bf16" else f"[pages,64,{width}]")


@pytest.mark.parametrize("tag,width", NOPE.items())
def test_tp2_nope_writer(monkeypatch, tag, width):
    descriptor(monkeypatch, glmf_split)
    descriptor(monkeypatch, ml4)
    for heads in (32, 64):
        p = glmf_split.compile_glmf_stage_aot(replace(GLM53_FLASH, heads=heads),
                                               stage="rank_norm", max_rows=64, kv_cache=tag)
        assert operand(p, "kv_cache").shape == f"[pages,{width * 64}]"
        p = ml4.compile_rank_pack_aot(replace(ml4.ML4, heads=heads), rope=False,
                                     max_rows=64, kv_cache=tag)
        assert operand(p, "cache").shape == f"[pages,{width * 64}]"


@pytest.mark.parametrize("rope_dim,tag,width", [(64, k, v) for k, v in ROPE.items() if k.startswith("i")]
                         + [(0, k, v) for k, v in NOPE.items() if k.startswith("i")])
def test_k1_oracle_rank_partition_and_page_reassembly(rope_dim, tag, width):
    """Exact CPU bytes, including padding; finite valid data, no CUDA accesses."""
    rng = torch.Generator().manual_seed(12)
    n = 5 * 64
    latent = torch.randn(n, 512, generator=rng).bfloat16()
    rope = torch.randn(n, rope_dim, generator=rng).bfloat16() if rope_dim else None
    layout = parse_mla_kv_cache(tag, rope_dim=rope_dim)
    records = pack_mla_record_torch(latent, rope, layout)
    # Different row batches of identical inputs must produce identical records.
    for batch in (1, 4, 64):
        pieces = [pack_mla_record_torch(latent[i:i+batch],
                  None if rope is None else rope[i:i+batch], layout)
                  for i in range(0, 8, batch)]
        packed = torch.cat(pieces)
        assert torch.equal(packed, records[:len(packed)])
    pages = records.reshape(5, width * 64)
    staging = torch.empty_like(pages)
    # Independently permuted physical pages, compact local tables, partial last
    # live page copied in full. This is the CPU model of the existing gather.
    for rank in (0, 1):
        owned = pages[rank::2]
        table = torch.arange(len(owned) - 1, -1, -1)
        pool = owned[table].clone()
        staging[rank::2] = pool[table]
    assert torch.equal(staging, pages)
    decoded, decoded_rope = unpack_mla_record_torch(staging.reshape(n, width), layout)
    assert torch.isfinite(decoded).all() and decoded.count_nonzero() > 0
    keys = decoded if decoded_rope is None else torch.cat((decoded, decoded_rope), dim=-1)
    q = torch.randn(2, keys.shape[1], generator=rng)
    scores = q @ keys.float().T / keys.shape[1] ** 0.5
    # Two independently normalized partials with base-2 LSE, then combine.
    partials, lse = [], []
    for rank in (0, 1):
        ids = torch.arange(n)[(torch.arange(n) // 64) % 2 == rank]
        local = scores[:, ids]
        partials.append(local.softmax(-1) @ decoded[ids].float())
        lse.append(local.logsumexp(-1) / torch.log(torch.tensor(2.0)))
    weights = torch.stack(lse).mul(torch.log(torch.tensor(2.0))).softmax(0)
    combined = sum(partials[r] * weights[r, :, None] for r in (0, 1))
    reference = scores.softmax(-1) @ decoded.float()
    torch.testing.assert_close(combined, reference, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("width", sorted(set(ROPE.values()) | set(NOPE.values())))
def test_cpu_gather_full_allocated_page_bytes(width):
    # Test both the compact parity list and GLMF's logical masked record
    # gather with the same physical width. Every page is fully allocated.
    pages = (torch.arange(12 * 64 * width, dtype=torch.int64) % 251).byte().reshape(12, -1)
    interleaved = torch.empty_like(pages)
    masked = torch.empty_like(pages)
    for rank in (0, 1):
        logical = torch.arange(rank, 12, 2)
        table = torch.arange(len(logical) - 1, -1, -1)
        pool = pages[logical[table]].clone()
        interleaved[rank::2] = pool[table]

        # GLMF uses 256-token units, four record pages in each unit, and
        # a logical table with -1 for pages belonging to the other rank.
        logical = torch.arange(12)[(torch.arange(12) // 4) % 2 == rank]
        table = torch.arange(len(logical) - 1, -1, -1)
        pool = pages[logical[table]].clone()
        masked_table = torch.full((12,), -1, dtype=torch.int64)
        masked_table[logical] = table
        valid = masked_table >= 0
        masked[valid] = pool[masked_table[valid]]
    assert torch.equal(interleaved, pages)
    assert torch.equal(masked, pages)
