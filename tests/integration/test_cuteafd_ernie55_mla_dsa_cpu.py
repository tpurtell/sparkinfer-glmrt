"""CPU math/ABI witnesses, not GPU kernel execution or parity qualification.

Set ERNIE55_REFERENCE_ROOT to the pinned CuteAFD python/reference directory.
The generated fixture uses the target attention geometry, with small input
projection width to keep the independent reference test inexpensive.
"""
import importlib
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture(scope="module")
def ref():
    path = os.environ.get("ERNIE55_REFERENCE_ROOT")
    if not path:
        pytest.skip("set ERNIE55_REFERENCE_ROOT to the pinned reference")
    sys.path.insert(0, path)
    try:
        yield importlib.import_module("families.ernie55_flash.model")
    finally:
        sys.path.remove(path)


def _geometry():
    return SimpleNamespace(index_n_heads=64, index_head_dim=128, index_topk=2048,
        sliding_window=128, hybrid_mla_qk_rope_head_dim=64, rope_theta=8e6,
        hybrid_mla_num_attention_heads=64, hybrid_mla_kv_lora_rank=512,
        hybrid_mla_qk_nope_head_dim=192, hybrid_mla_v_head_dim=256,
        rms_norm_eps=1e-6)


def test_reference_prefix_selection(ref):
    g = torch.Generator().manual_seed(89)
    n = 2304
    x, qc = torch.randn(n, 8, generator=g), torch.randn(n, 8, generator=g)
    p = "self_attn.core_attention.indexer."
    weights = {p+"wq_b.weight": torch.randn(8192, 8, generator=g)*0.2,
               p+"wk.weight": torch.randn(128, 8, generator=g)*0.2,
               p+"weights_proj.weight": torch.randn(64, 8, generator=g)*0.2,
               p+"k_norm.weight": torch.ones(128),
               p+"k_norm.bias": torch.randn(128, generator=g)*0.1}
    positions = torch.arange(n)
    ids = ref.dsa_select_topk(x, qc, weights, _geometry(), positions)
    assert (ids[:2176] == -1).all()
    assert ids.shape == (n, 2048)

    # Independent direct matmul + split-half rotation at real absolute positions.
    theta = (8e6 ** (-torch.arange(32, dtype=torch.float64)/32)).float()
    angle = positions[:, None]*theta
    c, s = angle.cos(), angle.sin()
    def rotate_leading(v, c, s):
        a, b, tail = v.split((32,32,64), dim=-1)
        return torch.cat((a*c-b*s,b*c+a*s,tail), dim=-1)
    iq = rotate_leading((qc[-2:] @ weights[p+"wq_b.weight"].T).reshape(2,64,128),
                         c[-2:,None], s[-2:,None])
    ik = torch.nn.functional.layer_norm(x @ weights[p+"wk.weight"].T, (128,),
            weights[p+"k_norm.weight"], weights[p+"k_norm.bias"], 1e-6)
    ik = rotate_leading(ik,c,s)
    iw = x[-2:] @ weights[p+"weights_proj.weight"].T * (128*64)**-0.5
    for i in range(2):
        pos = n-2+i
        prefix = pos+1-128
        score = (torch.relu(iq[i] @ ik[:prefix].T)*iw[i,:,None]).sum(0)
        expected = score.topk(2048).indices.sort().values
        torch.testing.assert_close(ids[pos].sort().values, expected)
        union = torch.cat((expected, torch.arange(prefix,pos+1)))
        assert union.numel() == union.unique().numel() == 2176
        assert union.max() == pos


def test_absorbed_attention_reference(ref):
    g = torch.Generator().manual_seed(13)
    n, hidden, rank = 5, 8, 16
    x = torch.randn(n,hidden,generator=g)
    def w(*shape):
        return (torch.randn(*shape,generator=g)*0.07).bfloat16().float()
    p = "self_attn."
    weights = {p+"q_a_proj.weight":w(rank,hidden), p+"q_a_layernorm.weight":torch.ones(rank),
        p+"q_b_proj.weight":w(64*256,rank), p+"kv_a_proj_with_mqa.weight":w(576,hidden),
        p+"kv_a_layernorm.weight":torch.ones(512), p+"kv_b_proj.weight":w(64*448,512),
        p+"core_attention.softmax_offset":w(64), p+"vha_postmix_U":torch.zeros(64,16),
        p+"vha_postmix_V":torch.zeros(64,16), p+"gate_proj.weight":torch.zeros(64*256,rank),
        p+"o_proj.weight":w(hidden,64*256)}
    pos = torch.arange(n)
    expected = ref.mla_dsa_attention(x, weights, _geometry(), pos)
    qc = ref.norm(x @ weights[p+"q_a_proj.weight"].T, weights[p+"q_a_layernorm.weight"],1e-6)
    q = (qc @ weights[p+"q_b_proj.weight"].T).reshape(n,64,256)
    kv, kr = (x @ weights[p+"kv_a_proj_with_mqa.weight"].T).split((512,64),-1)
    kv = ref.norm(kv, weights[p+"kv_a_layernorm.weight"],1e-6)
    cos,sin = ref.phase(pos,64,8e6)
    q = ref.rotate_tail(q,cos,sin)
    kr = ref.rotate(kr[:,None],cos,sin).squeeze(1)
    wk,wv = weights[p+"kv_b_proj.weight"].reshape(64,448,512).split((192,256),1)
    # W_UK is the transposed K plane; W_UV is the original V plane.
    query = torch.cat((torch.einsum("thd,hdk->thk",q[:,:,:192],wk), q[:,:,192:]),-1)
    key = torch.cat((kv,kr),-1)
    scores = torch.einsum("thd,sd->hts",query,key)*256**-0.5
    scores = scores.masked_fill(torch.arange(n)[None,:]>pos[:,None],-torch.inf)
    sink = weights[p+"core_attention.softmax_offset"][:,None,None].expand(-1,n,1)
    probs = torch.cat((scores,sink),-1).softmax(-1)[...,:-1]
    latent = torch.einsum("hts,sk->thk",probs,kv)
    out = torch.einsum("thk,hvk->thv",latent,wv)
    actual = (out.reshape(n,-1)*0.5) @ weights[p+"o_proj.weight"].T
    assert torch.isfinite(actual).all() and torch.count_nonzero(actual)
    torch.testing.assert_close(actual,expected,atol=2e-5,rtol=2e-4)


def test_native_record_geometry():
    from b12x.integration.cuteafd import ernie55_mla_dsa as m
    assert (m.PAGE,m.TOPK,m.WINDOW,m.UNION)==(256,2048,128,2176)
    expected = {"fp8": 656, "bf16": 1152, "i8": 672, "i8:i8": 608, "i4": 416, "i4:i8": 352}
    assert set(m.MLA_KV_CACHES) == set(expected)
    for kind, size in expected.items():
        layout, dtype, shape = m._cache_kind(kind)
        assert layout.record_bytes == size
        assert dtype == (torch.bfloat16 if kind == "bf16" else torch.uint8)
        assert shape == f"[pool_tokens,{576 if kind == 'bf16' else size}]"
        assert m.mla_kv_cache_tag(layout) == kind.replace(":", "_")
        if ":" not in kind:
            assert m._cache_kind(kind + ":bf16") == (layout, dtype, shape)
    for invalid in ("fp8:i8", "bf16:i8", "i8:i4", "i4:i4"):
        with pytest.raises(ValueError):
            m._cache_kind(invalid)
    # Ordinary physical page permutation, no unallocated records.
    pages = torch.tensor([3,1,4,0,2,6,5,8,7])
    logical = torch.arange(2176)
    slots = pages[logical//m.PAGE]*m.PAGE+logical%m.PAGE
    assert slots.unique().numel()==2176
    assert slots.min()>=0 and slots.max()<9*m.PAGE
    # FP8 record's independent native K128 groups and BF16 tail.
    g = torch.Generator().manual_seed(1)
    x = torch.randn(4,128,generator=g).bfloat16().float()
    scale = x.abs().amax(-1)/448
    payload = (x/scale[:,None]).to(torch.float8_e4m3fn)
    decoded = payload.float()*scale[:,None]
    assert payload.numel()+scale.numel()*4+64*2==656
    assert torch.isfinite(decoded).all()
    assert torch.nn.functional.cosine_similarity(decoded.flatten(),x.flatten(),dim=0)>0.999


@pytest.mark.parametrize("kind", ("i8", "i8:i8"))
def test_native_i8_record_unsigned_affine_values(kind):
    from b12x.attention._shared.kv_int_quant import (
        fma_rn_f32_torch, pack_mla_record_torch, parse_mla_kv_cache, unpack_mla_record_torch,
    )

    # Row 0 of the E2 layer-7 fixture (sha256 dc2643d9e5cb553282b4fb228271f55f7bf13d52017f1abbb007d55195aca001).
    # Source: baidu/ERNIE-5.5-Flash-Preview-BF16@33a9925b17506c5ff57accac2b31a6520c951c4e.
    # Stored after KV-A projection, BF16 latent RMSNorm, and position-zero interleaved RoPE.
    path = Path(__file__).with_name("fixtures") / "ernie55_layer7_r0.bf16"
    row = torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.bfloat16).reshape(1, 576)
    layout = parse_mla_kv_cache(kind)
    record = pack_mla_record_torch(row[:, :512], row[:, 512:], layout)
    expected, expected_rope = unpack_mla_record_torch(record, layout)
    codes = record[:, :512].reshape(1, 8, 64)
    scales = record[:, layout.latent_scales_offset:layout.latent_scales_offset + 16].view(torch.float16)
    zeros = record[:, layout.latent_zps_offset:layout.latent_zps_offset + 8]
    opposite = (codes >= 128) != (zeros[:, :, None] >= 128)
    assert (zeros >= 128).any() and (codes >= 128).any() and opposite.any()
    def latent(q, z):
        return ((q.float() - z[:, :, None].float()) * scales[:, :, None]).reshape(1, 512).bfloat16()
    assert torch.equal(latent(codes, zeros), expected)
    # Reproduce the old sign extension. Exactly the opposite-high-bit pairs break.
    assert torch.equal(latent(codes.view(torch.int8), zeros.view(torch.int8)) != expected, opposite.flatten(1))

    if kind == "i8:i8":
        tail = record[:, layout.rope_payload_offset:layout.rope_payload_offset + 64]
        meta = record[:, layout.rope_meta_offset:layout.rope_meta_offset + 8].view(torch.float32)
        assert (tail >= 128).any()
        assert torch.equal(fma_rn_f32_torch(tail.float(), meta[:, :1], meta[:, 1:]).bfloat16(), expected_rope)
        assert not torch.equal(fma_rn_f32_torch(tail.view(torch.int8).float(), meta[:, :1], meta[:, 1:]).bfloat16(), expected_rope)


@pytest.mark.parametrize("kind", ("i8", "i8_i8"))
def test_native_i8_attention_widens_unsigned_codes(tmp_path, kind):
    """Check compiled SM120/121 readers on a CPU host with an offline export."""
    directory = os.environ.get("ERNIE55_MLA_EXPORT_DIR")
    inspector = os.environ.get("CUTEAFD_INSPECT_OBJECT")
    if not directory or not inspector:
        pytest.skip("requires ERNIE55_MLA_EXPORT_DIR and CUTEAFD_INSPECT_OBJECT")
    obj = Path(directory) / f"ernie55_mla_attention_{kind}.o"
    images = runpy.run_path(inspector)["cuda_images"]
    [(_, image)] = images(obj.read_bytes())
    cubin = tmp_path / f"{kind}.cubin"
    cubin.write_bytes(image)
    sass = subprocess.check_output(["nvdisasm", "-c", cubin], text=True)
    has_direct_u8 = bool(re.search(r"\bLDG\.[^ ;]*\.U8\b", sass))
    has_smem_u8 = bool(
        re.search(r"\bUBLKCP\b", sass)
        and re.search(r"\bLDS\.U8\b", sass)
        and re.search(r"\bPRMT\b", sass)
    )
    assert has_direct_u8 or has_smem_u8, f"missing unsigned K1 byte widen path in {obj}"
    assert not re.search(r"\b(?:LDG|LDS)\.[^ ;]*\.S8\b", sass), f"signed K1 byte load in {obj}"


def test_phase_tables_against_reference(ref):
    from b12x.integration.cuteafd.ernie55_output import _Phase
    positions = torch.tensor([0,1,127,128,2176,4096])
    for plain in (True,False):
        angle = positions[:,None].float()*torch.tensor(_Phase(plain).inverse)
        if plain:
            cos,sin = ref.phase(positions,64,8e6)
            nc,ns = ref.phase_split_half(positions,64,8e6)
            torch.testing.assert_close(angle.cos(),nc[:,0,:32],atol=1e-6,rtol=0)
            torch.testing.assert_close(angle.sin(),ns[:,0,:32],atol=1e-6,rtol=0)
        else:
            cos,sin = ref.yarn_phase(positions,64,160000.,65536,16.,32.,1.)
        torch.testing.assert_close(angle.cos(),cos[:,0,::2],atol=1e-6,rtol=0)
        torch.testing.assert_close(angle.sin(),sin[:,0,::2],atol=1e-6,rtol=0)


def _row_scores(query, weights, keys):
    # Fixed per-token CPU reductions, independent of the enclosing extent.
    # A GEMM may round its last column differently for a partial tile, which
    # would introduce spurious differences in the equal-key tie witness.
    return torch.cat([
        ((k[:, None, :] * query[None, :, :]).sum(-1).relu() * weights).sum(-1)
        for k in keys.split(256)
    ])


def _chunked_cpu_union(query, weights, records, pages, position, width):
    """Numerical witness for the row-local fold, not a runtime implementation."""
    from b12x.integration.cuteafd import ernie55_mla_dsa as m

    prefix = max(0, position + 1 - m.WINDOW)
    if prefix <= m.TOPK:
        logical = torch.arange(position + 1)
    else:
        carry_ids = torch.zeros(0, dtype=torch.long)
        carry_values = torch.zeros(0, dtype=torch.float32)
        for offset in range(0, width, m.SELECT_CHUNK):
            end = min(offset + m.SELECT_CHUNK, width, prefix)
            ids = torch.arange(offset, max(offset, end))
            slots = pages[ids // m.PAGE] * m.PAGE + ids % m.PAGE
            # Ordinary 132-byte interleaved record: FP8 payload, then F32 scale.
            record = records[slots]
            keys = record[:, :128].contiguous().view(torch.float8_e4m3fn).float()
            scales = record[:, 128:].contiguous().view(torch.float32)
            scores = _row_scores(query, weights, keys * scales)
            ids = torch.cat((carry_ids, ids))
            scores = torch.cat((carry_values, scores))
            # Input IDs are ordered, so stable score ranking breaks ties by ID.
            picks = scores.argsort(descending=True, stable=True)[:m.TOPK].sort().values
            carry_ids, carry_values = ids[picks], scores[picks]
        logical = torch.cat((carry_ids, torch.arange(prefix, position + 1)))
    physical = pages[logical // m.PAGE] * m.PAGE + logical % m.PAGE
    return torch.nn.functional.pad(physical, (0, m.UNION - physical.numel()), value=-1)


@pytest.mark.parametrize("context", [2304, 4096, 8192])
def test_bounded_chunk_fold_native_records(context):
    from b12x.integration.cuteafd import ernie55_mla_dsa as m

    g = torch.Generator().manual_seed(120 + context)
    # Repeated, finite initialized keys exercise logical-ID ties across chunks.
    # The ordinary random sequence exercises unequal scores and signed weights.
    pages = torch.randperm(context // m.PAGE, generator=g)
    tokens = torch.arange(context)
    slots = pages[tokens // m.PAGE] * m.PAGE + tokens % m.PAGE
    for tied in (False, True):
        keys = torch.randn(1 if tied else context, 128, generator=g).bfloat16().float()
        keys = keys.expand(context, -1)
        scales = keys.abs().amax(-1, keepdim=True) / 448
        payload = (keys / scales).to(torch.float8_e4m3fn)
        records = torch.zeros(context, 132, dtype=torch.uint8)
        records[slots, :128] = payload.contiguous().view(torch.uint8)
        records[slots, 128:] = scales.contiguous().view(torch.uint8)
        decoded = payload.float() * scales
        assert torch.isfinite(decoded).all() and torch.count_nonzero(decoded)
        positions = (127, 2175, 2176, context - 1)
        queries = torch.randn(len(positions), 64, 128, generator=g).bfloat16().float()
        weights = torch.randn(len(positions), 64, generator=g) * (128 * 64)**-0.5
        for pos, query, weight in zip(positions, queries, weights):
            prefix = max(0, pos + 1 - m.WINDOW)
            if prefix <= m.TOPK:
                logical = torch.arange(pos + 1)
                own_width = 1
            else:
                scores = _row_scores(query, weight, decoded[:prefix])
                assert torch.isfinite(scores).all() and torch.count_nonzero(scores)
                if tied:
                    # Equal keys have equal scores; select the lowest IDs.
                    torch.testing.assert_close(scores, scores[0].expand_as(scores), rtol=0, atol=0)
                # Independent full-prefix oracle: rank by score then logical ID.
                ids = sorted(range(prefix), key=lambda j: (-float(scores[j]), j))[:m.TOPK]
                if tied:
                    assert ids == list(range(m.TOPK))
                logical = torch.cat((torch.tensor(sorted(ids)), torch.arange(prefix, pos + 1)))
                own_width = prefix
            want = torch.nn.functional.pad(slots[logical], (0, m.UNION-logical.numel()), value=-1)
            single = _chunked_cpu_union(query, weight, records, pages, pos, own_width)
            # Shared-batch width may add partial or entirely empty chunks for this row.
            batched = _chunked_cpu_union(query, weight, records, pages, pos, context)
            assert torch.equal(single, want) and torch.equal(batched, want)
            assert single[:logical.numel()].unique().numel() == logical.numel()
            assert torch.equal(single[logical.numel()-min(m.WINDOW, pos+1):logical.numel()],
                               slots[max(0, pos+1-m.WINDOW):pos+1])


def test_selector_capacity_contract(monkeypatch):
    from b12x.integration.cuteafd import ernie55_mla_dsa as m

    # Inspect factory metadata without resolving or loading a CUDA callable.
    def capture(launch, name, operands, **kwargs):
        return name, operands, kwargs

    monkeypatch.setattr(m, "_compile", capture)
    for rows in (1, 64):
        for context in (4096, 8192):
            name, operands, spec = m.compile_ernie55_index_select_aot(
                max_rows=rows, max_context=context)
            assert name == "index_select"
            assert [op.name for op in operands] == [
                "query", "weights", "cache", "positions", "sequence_ids", "pages",
                "logits", "prefix", "values", "indices", "values_alt", "indices_alt",
                "selected", "lengths",
            ]
            assert spec["scalars"] == ("rows", "width", "table_stride")
            assert spec["geometry"]["score_chunk"] == 2048
            assert spec["geometry"]["deterministic"] is True
            assert spec["geometry"]["carry_banks"] == 2
            for live_rows in (1, rows):
                sizes = {name: fn(live_rows) for name, fn in spec["scratch"].items()}
                assert sizes == {"logits": 8192*rows, "prefix": 4*rows,
                                 "values": 8192*rows, "indices": 8192*rows,
                                 "values_alt": 8192*rows, "indices_alt": 8192*rows}
                assert sum(sizes.values()) == 40964*rows


def test_quad_prefill_mbarriers_stay_outside_the_staged_output():
    """CuteAFD #492: the Quad prefill kernels stage finished heads over the dead Q rows.

    The gather mbarriers used to sit in row 0's pad, which is the staged slot of head 1 of each
    16-head group, dims 72..79. A context switch between the staging stores and the emit restored
    the mbarrier words over that slot and published non-finite latent values.
    """
    import inspect

    from b12x.integration.cuteafd import ernie55_mla_dsa as m

    # The failure shape: head h is staged at h * 1024 and dim chunk c at ((c ^ (h & 7)) * 16).
    head, offset = divmod(m._QUAD_MBAR_OFF, 1024)
    assert (head, ((offset // 16) ^ (head & 7)) * 8) == (1, 72)
    assert m._QUAD_MBAR_OFF + 16 <= m._QUAD_STAGE_BYTES == 16 * 512 * 2

    mbar = range(m._QUAD_MBAR_BASE, m._QUAD_MBAR_BASE + 2 * 8)
    assert mbar.start >= m._QUAD_STAGE_BYTES
    assert mbar.stop <= m._QUAD_Q_BYTES and mbar.start % 16 == 0
    assert mbar.start == m._QUAD_MBAR_ROW * m._QUAD_Q_ROW_BYTES + m._QUAD_MBAR_OFF
    # Pad rows already taken: 1..16 Q scales, 17 token masks, 18..33 running max, 34..49 sums.
    users = {
        "scales": range(m._QUAD_SCALE_ROW, m._QUAD_SCALE_ROW + m._QUAD_PAD_HEAD_ROWS),
        "masks": range(m._QUAD_MASK_ROW, m._QUAD_MASK_ROW + 1),
        "max": range(m._QUAD_GMAX_ROW, m._QUAD_GMAX_ROW + m._QUAD_PAD_HEAD_ROWS),
        "sum": range(m._QUAD_GSUM_ROW, m._QUAD_GSUM_ROW + m._QUAD_PAD_HEAD_ROWS),
    }
    assert [(r.start, r.stop) for r in users.values()] == [(1, 17), (17, 18), (18, 34), (34, 50)]
    assert m._QUAD_MBAR_ROW == max(r.stop for r in users.values()) == 50
    # Every pad-row user derives its row from the named bases, so a moved array moves the bound.
    source = inspect.getsource(m)
    for literal in ("Int32(1) + hg", "Int32(18) + hg", "Int32(34) + hg", "Int32(17 * _QUAD_Q_ROW_BYTES"):
        assert literal not in source
    assert source.count("Int32(_QUAD_MASK_ROW * _QUAD_Q_ROW_BYTES + _QUAD_MBAR_OFF)") == 2

    for kernel in (m._PrefillQuadHG, m._PrefillQuadHGBf16):
        source = inspect.getsource(kernel)
        assert source.count("mbar_base = ") == 1
        assert "mbar_base = cute.recast_ptr(st.q.data_ptr() + Int32(_QUAD_MBAR_BASE), dtype=Uint64)" in source
        assert "coalesced_emit_16x512_u16_from_smem(q_addr, " in source
