"""Checkpoint-backed Ergo attention qualification.

Set ERGO_CHECKPOINT to the pinned MXFP4 snapshot, ERGO_WINDOWS to the #178
fidelity window set, and install the pinned Transformers source. CPU exercises
load-time coefficients and rotary tables. The CUDA tests run the native AOT
kernels on the same layer-zero projection as the vendor.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from b12x.attention._shared.gqa_int_cache import integer_record_layout
from b12x.attention._shared.kv_int_quant import pack_gqa_record_torch, unpack_gqa_record_torch
from b12x.integration.cuteafd import ergo_attention as attention
from b12x.integration.cuteafd import ergo_residual as residual


@pytest.fixture(scope="module")
def source():
    if not os.environ.get("ERGO_CHECKPOINT") or not os.environ.get("ERGO_WINDOWS"):
        pytest.skip("requires pinned Ergo snapshot and #178 reference windows")
    root = Path(os.environ["ERGO_CHECKPOINT"])
    panel = Path(os.environ["ERGO_WINDOWS"])
    assert root.name == "746d7568105afa62f08e88f7632cef007897e1be"
    assert hashlib.sha256(panel.read_bytes()).hexdigest() == (
        "9c77ff969b48c77730bcacb8e48aa4dc00ccf9423961b8ffa9b1d426fea1ef88")
    from transformers.models.ergo import configuration_ergo, modeling_ergo as vendor
    from safetensors import safe_open

    assert hashlib.sha256(Path(vendor.__file__).read_bytes()).hexdigest() == (
        "66b912cc4ecb335f084195253c9a402552aa177e2eb42ba7510ebce67d92e9d3")
    config = configuration_ergo.ErgoConfig.from_dict(json.loads((root / "config.json").read_bytes()))
    assert config.layer_types == ["full_attention" if i % 4 == 3 else "sliding_attention" for i in range(64)]
    window = next(w for w in json.loads(panel.read_bytes())["windows"] if len(w["tokens"]) >= 580)
    tokens = window["tokens"][:580]
    with safe_open(root / "model-00001-of-00065.safetensors", framework="pt") as sf:
        embedding = sf.get_slice("tok_embeddings.weight")
        rows = torch.stack([embedding[token] for token in tokens])
    with safe_open(root / "model-00002-of-00065.safetensors", framework="pt") as sf:
        weights = {name: sf.get_tensor("layers.0." + name) for name in (
            "attention_norm.weight", "attention.q_norm.weight", "attention.k_norm.weight",
            "attention.wqkv.weight", "post_attention_residual.scale", "post_attention_norm.weight")}
    return vendor, config, rows, weights


def test_ergo_native_load_time_coefficients(source):
    vendor, config, rows, w = source
    weight = w["post_attention_residual.scale"]
    gate = vendor.ErgoResidualGate(config)
    gate.weight = torch.nn.Parameter(weight, requires_grad=False)
    b, r = residual.residual_gate_coefficients(weight)
    torch.testing.assert_close(b * rows[:8] + r * rows[8:16], gate(rows[:8], rows[8:16]), rtol=0, atol=0)
    # Exercise a full ring wrap and the checkpoint's largest supported position.
    positions = torch.tensor([0, 63, 64, 511, 512, 575, 576, config.max_position_embeddings - 1])
    c, s = attention.rotary_tables(positions)
    vc, vs = vendor.ErgoRotaryEmbedding(config)(rows[:8], positions, "sliding_attention")
    assert torch.equal(c.repeat_interleave(2, -1), vc) and torch.equal(s.repeat_interleave(2, -1), vs)


@pytest.fixture(scope="module")
def cuda_inputs(source):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    vendor, config, rows, weights = source
    rows = rows.cuda()
    weights = {k: w.cuda() for k, w in weights.items()}
    def norm(x, key):
        op = vendor.ErgoRMSNorm(weights[key].numel(), config.rms_norm_eps)
        op.weight = torch.nn.Parameter(weights[key], requires_grad=False)
        return op(x)
    normalized = norm(rows, "attention_norm.weight").bfloat16()
    fused = F.linear(normalized, weights["attention.wqkv.weight"])
    return vendor, config, rows, weights, norm, normalized, fused


def test_ergo_native_norm_and_residual(cuda_inputs):
    vendor, config, rows, w, norm, normalized, fused = cuda_inputs
    out = torch.empty_like(normalized)
    residual.compile_ergo_norm_aot(op="pre").launch(rows, w["attention_norm.weight"], out, scalars=[len(rows)])
    assert torch.equal(out, normalized)
    # Real BF16 activation at the post norm's input dtype.
    branch = fused[:, :8192].contiguous()
    expected = norm(branch.float(), "post_attention_norm.weight")
    post = torch.empty_like(expected)
    residual.compile_ergo_norm_aot(op="post").launch(branch, w["post_attention_norm.weight"], post, scalars=[len(rows)])
    assert torch.equal(post, expected)
    weight = w["post_attention_residual.scale"]
    b, r = residual.residual_gate_coefficients(weight)
    gate = vendor.ErgoResidualGate(config)
    gate.weight = torch.nn.Parameter(weight, requires_grad=False)
    result = rows.clone()
    residual.compile_ergo_residual_gate_aot().launch(post, result, b, r, result, scalars=[len(rows)])
    assert torch.equal(result, gate(expected, rows))


def pack_reference(k, v, fmt):
    g = k.size(1)
    if fmt == "bf16":
        return torch.cat((k.flatten(1), v.flatten(1)), 1), k, v
    if fmt == "i8":
        layout = integer_record_layout(g, 128, 128, fmt)
        records = pack_gqa_record_torch(k, v, layout)
        return (records, *unpack_gqa_record_torch(records, layout))
    kv = torch.stack((k, v), 1).float()
    amax = kv.abs().amax(-1, keepdim=True)
    scale = torch.where(amax > 0, amax / 448, 1.)
    payload = (kv / scale).to(torch.float8_e4m3fn)
    wide = (payload.float() * scale).bfloat16()
    records = torch.cat((payload.view(torch.uint8).flatten(1), scale.view(torch.uint8).flatten(1)), 1)
    return records, wide[:, 0], wide[:, 1]


@pytest.mark.parametrize("heads", [32, 64])
@pytest.mark.parametrize("kind", ["full", "swa"])
@pytest.mark.parametrize("fmt", ["bf16", "fp8", "i8"])
def test_ergo_native_attention_and_restore(cuda_inputs, heads, kind, fmt):
    vendor, config, rows, w, norm, _, fused = cuda_inputs
    n = len(rows)
    g = heads // 8
    q, k, v = fused.reshape(n, 80, 128).split([64, 8, 8], dim=1)
    # Test the second TP shard (Q32..63, KV4..7) as well as the whole projection.
    q, k, v = q[:, -heads:], k[:, -g:], v[:, -g:]
    x = torch.cat((q, k, v), 1).flatten(1)
    q, k = norm(q, "attention.q_norm.weight"), norm(k, "attention.k_norm.weight")
    pos = torch.arange(n, device="cuda")
    cos, sin = attention.rotary_tables(pos)
    if kind == "swa":
        vc, vs = vendor.ErgoRotaryEmbedding(config)(rows, pos, "sliding_attention")
        q, k = vendor.apply_rotary_pos_emb(q, k, vc, vs, unsqueeze_dim=1)
    ref, k, v = pack_reference(k.contiguous(), v.contiguous(), fmt)
    post = attention.compile_ergo_qkv_post_aot(heads=heads, kind=kind, kv_cache=fmt)
    attn = attention.compile_ergo_attention_aot(heads=heads, kind=kind, kv_cache=fmt)
    query, records = torch.empty_like(q), torch.empty_like(ref)
    post.launch(x, w["attention.q_norm.weight"], w["attention.k_norm.weight"], pos, cos, sin, pos, query, records,
                scalars=[n])
    assert torch.equal(q, query) and torch.equal(records, ref)
    out = torch.empty_like(query)
    if kind == "full":
        table = torch.arange((n + 63) // 64, device="cuda", dtype=torch.int32)
        pool = records.new_empty((len(table) * 64, records.shape[1]))
        pool[:n].copy_(records)
        attn.launch(query, pool, pos, table, out, scalars=[n, 0])
        restored = pool.clone()
        for t in (63, 64, 511, 512, 575, 576, n - 1):
            one = torch.empty_like(out[t:t+1])
            attn.launch(query[t:], restored, pos[t:], table, one, scalars=[1, 0])
            assert torch.equal(one[0], out[t])
    else:
        commit = attention.compile_ergo_swa_commit_aot(heads=heads, kv_cache=fmt)
        slots = pos % 576
        first = torch.full((n,), 0, device="cuda", dtype=torch.int32)
        ring = torch.empty_like(ref[:576])
        attn.launch(query, records, ring, pos, slots, first, out, scalars=[n])
        # Append chunks across window onset and ring wrap. Save and restore the
        # exact cache bytes before continuing the same sequence.
        for lo, hi in zip((0, 511, 512, 575, 576), (511, 512, 575, 576, n)):
            chunk = torch.empty_like(out[lo:hi])
            attn.launch(query[lo:], records[lo:], ring, pos[lo:], slots[lo:], first, chunk, scalars=[hi - lo])
            assert torch.equal(chunk, out[lo:hi])
            commit.launch(records[lo:], ring, slots[lo:], first, scalars=[hi - lo])
            if hi == 576:
                ring = ring.clone()
        assert torch.equal(ring[slots[-576:]], records[-576:])
    # Compare the last query to the locked F32 score/softmax, BF16-PV oracle.
    lo = max(0, n - 512) if kind == "swa" else 0
    keys = k[lo:].repeat_interleave(8, 1).transpose(0, 1).float()
    values = v[lo:].repeat_interleave(8, 1).transpose(0, 1).float()
    scores = (query[-1].float().unsqueeze(1) @ keys.transpose(1, 2)) * (128 ** -0.5)
    probability = scores.softmax(-1).bfloat16().float()
    direct = (probability @ values).squeeze(1).bfloat16()
    # One-key attention has unit probability and provides an exact V-layout gate.
    assert torch.equal(out[0], v[0].repeat_interleave(8, dim=0))
    # Compare online BF16-PV against materialized BF16-PV, including regions
    # with near-zero output where per-element relative error is ill-conditioned.
    relative_l2 = (direct.float() - out[-1].float()).norm() / direct.float().norm()
    assert relative_l2 < 1 / 128, (kind, fmt, heads, relative_l2.item())
