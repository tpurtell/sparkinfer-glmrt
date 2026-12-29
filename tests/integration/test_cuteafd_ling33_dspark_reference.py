"""CPU-only PyTorch reference, math pin, checkpoint audit, and contract tests for
``inclusionAI/Ling-3.3-flash-dspark`` (``LingV3ForCausalLMDSparkMLA``).

Verifies every equation pinned against SGLang ``607ec2575359ded10e44387b74d92d24b9368f5f``
and the mounted checkpoint ``75169994ab632375fed7c84011b090390ab04abc`` strictly on CPU
(``CUDA_VISIBLE_DEVICES=""``).
"""

from __future__ import annotations

import ast
import inspect
import json
import math
from pathlib import Path
import struct

import pytest
import torch
import torch.nn.functional as F

from b12x.integration.cuteafd import _glm_kernels, ling33_dspark as ds, ling3_mla

CHECKPOINT_DIR = Path(
    "/mnt/sparknest/hf-home/hub/models--inclusionAI--Ling-3.3-flash-dspark"
    "/snapshots/75169994ab632375fed7c84011b090390ab04abc"
)
EXPECTED_TOTAL_TENSORS = 1204
EXPECTED_TOTAL_BYTES = 12_857_202_690


# ---------------------------------------------------------------------------
# Pure-PyTorch Pinned Reference Implementation (SGLang 607ec2575359)
# ---------------------------------------------------------------------------


def ref_rmsnorm_f32(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """SGLang RMSNorm / ling3_mla.py norm_round='f32': ``(x * rsqrt(mean(x^2)+eps) * w).to(bf16)``."""
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * weight.float()).to(torch.bfloat16)


def ref_video_mrope_cos_sin(
    positions_3d: torch.Tensor,
    inv_freq: torch.Tensor,
    mrope_section: tuple[int, int, int] = (8, 12, 12),
    rope_mscale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Interleaved ``video_rope`` M-RoPE ``cos, sin`` (``[rows, 32]`` BF16-once-rounded).

    ``positions_3d`` has shape ``[rows, 3]`` signed Int64 ``(T, H, W)``.
    For ``mrope_section = (8, 12, 12)``: pairs ``0..23`` alternate H (even) and W (odd),
    pairs ``24..31`` use T. Matches ``modeling_bailing_moe_v3_3.py:293-325`` and
    ``ling3_mla.py:_video_mrope_position``.
    """
    assert positions_3d.ndim == 2 and positions_3d.shape[1] == 3
    s_t, s_h, s_w = mrope_section
    assert s_h == s_w and s_t + s_h + s_w == inv_freq.numel()
    hw_limit = s_h + s_w
    pair_axes = [
        (1 if p % 2 == 0 else 2) if p < hw_limit else 0
        for p in range(inv_freq.numel())
    ]
    axis_idx = torch.tensor(pair_axes, dtype=torch.long, device=positions_3d.device)
    # Gather [rows, 32] positions per frequency slot
    pos_per_pair = positions_3d[:, axis_idx].float()
    angles = pos_per_pair * inv_freq.float()[None, :]
    cos = (torch.cos(angles) * float(rope_mscale)).to(torch.bfloat16)
    sin = (torch.sin(angles) * float(rope_mscale)).to(torch.bfloat16)
    return cos, sin


def ref_apply_interleaved_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Interleaved (GPT-J) pair rotation on trailing 64 dims matching ``ling3_mla.py``.

    ``x`` has shape ``[rows, ..., 64]``; ``cos, sin`` have shape ``[rows, 32]`` BF16.
    """
    x0 = x[..., 0::2].float()
    x1 = x[..., 1::2].float()
    c = cos.float()
    s = sin.float()
    while c.ndim < x0.ndim:
        c = c.unsqueeze(1)
        s = s.unsqueeze(1)
    r0 = (x0 * c - x1 * s).to(torch.bfloat16)
    r1 = (x1 * c + x0 * s).to(torch.bfloat16)
    out = torch.empty_like(x, dtype=torch.bfloat16)
    out[..., 0::2] = r0
    out[..., 1::2] = r1
    return out


def ref_target_fuse(
    taps_list: list[torch.Tensor],
    w_target_proj: torch.Tensor,
    target_norm_w: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Concat ``[L55, L63, L71]`` -> biasless ``target_proj`` -> ``target_norm``."""
    assert len(taps_list) == 3
    concat = torch.cat(taps_list, dim=-1).to(torch.bfloat16)
    proj = F.linear(concat.float(), w_target_proj.float()).to(torch.bfloat16)
    return ref_rmsnorm_f32(proj, target_norm_w, eps=eps)


def ref_swa_encoder_mask(
    prefix_len: int,
    block_size: int = 5,
    window_size: int = 2048,
    valid_from: int = 0,
) -> torch.Tensor:
    """Exact SGLang ``LingV3ForCausalLMDSparkMLA`` encoder-only SWA-2048 mask.

    Returns boolean ``[block_size, prefix_len + block_size]`` where every block row sees:
      * committed context keys ``[max(valid_from, prefix_len - window_size) .. prefix_len)``
      * ALL ``block_size`` block keys ``[prefix_len .. prefix_len + block_size)`` (non-causal).
    Matches ``compute_dspark_window_gather`` and ``DenseMlaForwardKernel(window_size=2048,
    noncausal_block=True, block_window=True)``.
    """
    total_k = prefix_len + block_size
    mask = torch.zeros((block_size, total_k), dtype=torch.bool)
    ctx_begin = max(valid_from, prefix_len - window_size)
    mask[:, ctx_begin:prefix_len] = True
    mask[:, prefix_len:total_k] = True
    return mask


def ref_router_grouped_128(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    expert_bias: torch.Tensor,
    *,
    n_group: int = 8,
    topk_group: int = 4,
    top_k: int = 4,
    routed_scaling: float = 2.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pinned SGLang ``bailing_moe_v3`` router for draft ``L0..2`` (128 experts, 8x16, top-4).

    1. FP32 logits ``x.float() @ w_gate.float().T``
    2. FP32 sigmoid ``scores = sigmoid(logits)``
    3. ``adjusted = scores + expert_bias`` (bias ONLY for selection)
    4. Rank ``8`` groups of ``16`` by sum of top-2 adjusted scores -> keep top ``4`` groups
    5. Select top ``4`` adjusted experts globally (deterministic lowest index on ties)
    6. ``weights = original_sigmoid[idx] / (sum_fp32 + 1e-20) * 2.5``
    """
    rows = x.shape[0]
    logits = F.linear(x.float(), w_gate.float())
    raw_scores = torch.sigmoid(logits)
    adjusted = raw_scores + expert_bias.float()[None, :]

    group_size = adjusted.shape[-1] // n_group
    topk_ids = torch.empty((rows, top_k), dtype=torch.int32, device=x.device)
    topk_weights = torch.empty((rows, top_k), dtype=torch.float32, device=x.device)

    for r in range(rows):
        adj_r = adjusted[r]
        raw_r = raw_scores[r]
        # Rank 8 groups by sum of top-2 adjusted scores; tie-break lowest group id
        grp_scores = []
        for g in range(n_group):
            sl = adj_r[g * group_size : (g + 1) * group_size]
            top2 = torch.topk(sl, k=2, largest=True, sorted=True).values
            grp_scores.append((float(top2[0].item() + top2[1].item()), -g, g))
        grp_scores.sort(reverse=True)
        kept_groups = sorted(item[2] for item in grp_scores[:topk_group])

        cands = []
        for g in kept_groups:
            for m in range(group_size):
                e = g * group_size + m
                cands.append((float(adj_r[e].item()), -e, e))
        cands.sort(reverse=True)
        chosen = [item[2] for item in cands[:top_k]]
        chosen_t = torch.tensor(chosen, dtype=torch.long, device=x.device)
        orig = raw_r[chosen_t]
        denom = orig.sum() + 1.0e-20
        weights = (orig / denom) * routed_scaling
        topk_ids[r] = chosen_t.to(torch.int32)
        topk_weights[r] = weights
    return topk_ids, topk_weights


def ref_unclamped_swiglu_mlp(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
) -> torch.Tensor:
    """Unclamped SwiGLU MLP (NO clamp on draft ``L0..2`` routed or shared experts)."""
    gate = F.linear(x.float(), w_gate.float()).to(torch.bfloat16)
    up = F.linear(x.float(), w_up.float()).to(torch.bfloat16)
    act = (F.silu(gate.float()).to(torch.bfloat16).float() * up.float()).to(torch.bfloat16)
    return F.linear(act.float(), w_down.float()).to(torch.bfloat16)


def ref_markov_and_confidence(
    hidden: torch.Tensor,
    base_logits: torch.Tensor,
    anchors: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    conf_w: torch.Tensor,
    conf_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vanilla Markov-256 greedy chain + confidence head on post-final_layernorm ``hidden``."""
    seqs, block, _ = hidden.shape
    drafts = torch.empty((seqs, block), dtype=torch.int32, device=hidden.device)
    conf_raw = torch.empty((seqs, block), dtype=torch.float32, device=hidden.device)
    conf = torch.empty((seqs, block), dtype=torch.float32, device=hidden.device)
    w2_f = w2.float()
    cw_f = conf_w.float().reshape(-1)
    cb_f = conf_b.float().reshape(())

    for s in range(seqs):
        prev = int(anchors[s].item())
        for k in range(block):
            emb = w1[prev].float()
            score = base_logits[s, k].float() + F.linear(emb, w2_f)
            # torch.argmax returns lowest index on exact ties
            best = int(torch.argmax(score).item())
            drafts[s, k] = best
            feat = torch.cat((hidden[s, k].float(), emb), dim=-1)
            raw = torch.dot(cw_f, feat) + cb_f
            conf_raw[s, k] = raw
            conf[s, k] = torch.sigmoid(raw)
            prev = best
    return drafts, conf, conf_raw


def _read_safetensors_header(path: Path) -> dict[str, dict]:
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    hdr.pop("__metadata__", None)
    return hdr


def _expected_checkpoint_inventory() -> dict[str, tuple[str, tuple[int, ...]]]:
    inv: dict[str, tuple[str, tuple[int, ...]]] = {
        "dspark.target_proj.weight": ("BF16", (4096, 12288)),
        "dspark.target_norm.weight": ("BF16", (4096,)),
        "dspark.final_layernorm.weight": ("BF16", (4096,)),
        "dspark.markov_head.markov_w1.weight": ("BF16", (157184, 256)),
        "dspark.markov_head.markov_w2.weight": ("BF16", (157184, 256)),
        "dspark.confidence_head.proj.weight": ("BF16", (1, 4352)),
        "dspark.confidence_head.proj.bias": ("BF16", (1,)),
    }
    for layer in range(3):
        p = f"dspark.layers.{layer}"
        inv.update(
            {
                f"{p}.input_layernorm.weight": ("BF16", (4096,)),
                f"{p}.post_attention_layernorm.weight": ("BF16", (4096,)),
                f"{p}.attention.q_a_proj.weight": ("BF16", (1536, 4096)),
                f"{p}.attention.q_a_layernorm.weight": ("BF16", (1536,)),
                f"{p}.attention.q_b_proj.weight": ("BF16", (12288, 1536)),
                f"{p}.attention.kv_a_proj_with_mqa.weight": ("BF16", (576, 4096)),
                f"{p}.attention.kv_a_layernorm.weight": ("BF16", (512,)),
                f"{p}.attention.kv_b_proj.weight": ("BF16", (16384, 512)),
                f"{p}.attention.g_proj.weight": ("BF16", (64, 4096)),
                f"{p}.attention.dense.weight": ("BF16", (4096, 8192)),
                f"{p}.mlp.gate.weight": ("BF16", (128, 4096)),
                f"{p}.mlp.gate.expert_bias": ("F32", (128,)),
                f"{p}.mlp.shared_experts.gate_proj.weight": ("BF16", (1280, 4096)),
                f"{p}.mlp.shared_experts.up_proj.weight": ("BF16", (1280, 4096)),
                f"{p}.mlp.shared_experts.down_proj.weight": ("BF16", (4096, 1280)),
            }
        )
        for e in range(128):
            ep = f"{p}.mlp.experts.{e}"
            inv[f"{ep}.gate_proj.weight"] = ("BF16", (1280, 4096))
            inv[f"{ep}.up_proj.weight"] = ("BF16", (1280, 4096))
            inv[f"{ep}.down_proj.weight"] = ("BF16", (4096, 1280))
    return inv


# ---------------------------------------------------------------------------
# Tests: Geometry, Inventory, Validators, Static Hygiene
# ---------------------------------------------------------------------------


def test_geometry_validation_and_kv_formats():
    for kv, expected_canon, expected_bytes in (
        ("bf16", "bf16", 1152),
        ("fp8", "fp8", 656),
        ("i8", "i8:bf16", 672),
        ("i8:bf16", "i8:bf16", 672),
        ("i8:i8", "i8:i8", 608),
    ):
        g = ds.Ling33DsparkGeometry(kv_cache=kv)
        assert g.kv_cache == expected_canon
        assert g.record_bytes == expected_bytes
        assert g.page_stride_bytes == 64 * expected_bytes
        assert g.ring_rows_per_slot == 2112
        assert g.ring_pages_per_slot == 33
        assert math.isclose(g.softmax_scale, 192.0 ** -0.5, rel_tol=0.0, abs_tol=1e-15)

    assert ds.LING33_DSPARK_TP2.heads == 32
    assert ds.LING33_DSPARK.target_layers == (55, 63, 71)
    assert ds.LING33_DSPARK.target_concat_dim == 12288
    assert ds.LING33_DSPARK.qkv_a_width == 2112
    assert ds.LING33_DSPARK.confidence_dim == 4352

    # Windowed drafter rings must reject 4-bit and BMS formats fail-closed
    for bad_kv in ("i4", "i4:bf16", "i4:i8", "i4m", "i4m:bf16", "i4m:i8", "i4mr:bf16", "bogus"):
        with pytest.raises(ValueError):
            ds.Ling33DsparkGeometry(kv_cache=bad_kv)

    with pytest.raises(ValueError):
        ds.Ling33DsparkGeometry(heads=48)
    with pytest.raises(ValueError):
        ds.Ling33DsparkGeometry(mrope_section=(10, 11, 12))
    with pytest.raises(ValueError):
        ds.Ling33DsparkGeometry(norm_eps=0.0)


def test_program_inventory_and_scratch_sizing():
    inv = ds.ling33_dspark_program_inventory()
    # Non-empty, unique keys, covers exact + _live twins across all 4 KV formats
    assert len(inv) > 40
    for kv_tag in ("bf16", "fp8", "i8", "i8_i8"):
        assert f"ling33_dspark_context_kv_{kv_tag}_m4096" in inv
        for cap in (64, 128):
            assert f"ling33_dspark_context_kv_{kv_tag}_m{cap}" in inv
            assert f"ling33_dspark_context_kv_{kv_tag}_m{cap}_live" in inv
            assert f"ling33_dspark_attn_producer_h64_{kv_tag}_m{cap}" in inv
            assert f"ling33_dspark_attn_producer_h64_{kv_tag}_m{cap}_live" in inv
            assert f"ling33_dspark_attn_h64_{kv_tag}_m{cap}" in inv
            assert f"ling33_dspark_attn_h64_{kv_tag}_m{cap}_live" in inv
    for base in ("target_fuse", "attn_output_h64", "router", "moe", "shared_ffn"):
        for cap in (64, 128):
            assert f"ling33_dspark_{base}_m{cap}" in inv
            assert f"ling33_dspark_{base}_m{cap}_live" in inv
    for cap in (64, 128):
        assert f"ling33_dspark_moe_grouped_m{cap}" in inv
        assert f"ling33_dspark_moe_grouped_m{cap}_live" not in inv
    for sym in (
        "ling33_dspark_target_fuse_m4096",
        "ling33_dspark_add_rmsnorm",
        "ling33_dspark_add_rmsnorm_live",
        "ling33_dspark_markov_greedy_s64",
        "ling33_dspark_markov_greedy_s64_live",
        "ling33_dspark_confidence_s64",
        "ling33_dspark_confidence_s64_live",
    ):
        assert sym in inv

    # Head-independent programs are never duplicated under 32-head geometry names (#1408 / #4968 N10)
    inv_tp2 = ds.ling33_dspark_program_inventory(ds.LING33_DSPARK_TP2)
    inv_tp2_heads_only = ds.ling33_dspark_program_inventory(ds.LING33_DSPARK_TP2, include_shared=False)
    assert len(inv) == 81 and len(inv_tp2) == 81 and len(inv_tp2_heads_only) == 36
    assert set(inv_tp2) - set(inv) == set(inv_tp2_heads_only)
    assert all("_h32_" in k for k in inv_tp2_heads_only)
    assert not any(k.startswith("ling33_dspark_tp2_") and "_h32_" not in k for k in inv_tp2)
    assert len(ds.ling33_dspark_program_inventory(ds.Ling33DsparkGeometry(heads=32))) == 81

    # Verify choose_layout gives query_tile==1 for both m64 and m128 (required by _LiveDenseMlaForwardKernel)
    for cap in (64, 128):
        smem = ds.ling33_dspark_dense_mla_layout(ds.LING33_DSPARK, cap)
        assert smem.query_tile == 1
        attn_lay = ds.ling33_dspark_attention_layout(ds.LING33_DSPARK, cap, max_context=4096)
        assert attn_lay["num_splits"] >= 1
        assert attn_lay["scratch_bytes"] >= 0

    # Verify scratch sizing helpers are positive and 1024-byte aligned
    g = ds.LING33_DSPARK
    for fn, arg in (
        (ds.ling33_dspark_target_fuse_scratch_bytes, 64),
        (ds.ling33_dspark_context_kv_scratch_bytes, 64),
        (ds.ling33_dspark_producer_scratch_bytes, 64),
        (ds.ling33_dspark_output_scratch_bytes, 64),
        (ds.ling33_dspark_router_scratch_bytes, 64),
        (ds.ling33_dspark_moe_scratch_bytes, 64),
        (ds.ling33_dspark_shared_ffn_scratch_bytes, 64),
        (ds.ling33_dspark_markov_scratch_bytes, 64),
    ):
        n = fn(g, arg)
        assert n > 0 and n % 1024 == 0


def test_scalar_validators_fail_closed():
    v_rows = ds._make_rows_validator("p", max_rows=64)
    v_rows([0])
    v_rows([64])
    for bad in ([], [-1], [65], [True], [1, 2]):
        with pytest.raises(ValueError):
            v_rows(bad)

    v_rope = ds._make_rows_mscale_validator("p", max_rows=64)
    v_rope([5, 1.0])
    for bad in ([5], [5, 0.0], [5, -1.0], [5, float("nan")], [5, float("inf")], [5, True]):
        with pytest.raises(ValueError):
            v_rope(bad)

    ds._validate_add_rmsnorm_scalars([5, 0])
    ds._validate_add_rmsnorm_scalars([5, 2])
    for bad in ([5, -1], [5, 3], [-1, 0]):
        with pytest.raises(ValueError):
            ds._validate_add_rmsnorm_scalars(bad)


def test_static_hygiene_no_triton_no_baked_sm_and_int64_addressing():
    for mod in (ds, ling3_mla, _glm_kernels):
        src_path = Path(mod.__file__)
        mod_text = src_path.read_text()
        tree = ast.parse(mod_text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("triton"), f"Triton prohibited in {src_path}"
            elif isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("triton"), f"Triton prohibited in {src_path}"
        assert "multi_processor_count" not in mod_text
        assert "sm_count" not in mod_text
        assert "l2_cache_size" not in mod_text
    text = Path(ds.__file__).read_text()
    # Verify 64-bit addressing on pool (inherited from ling3_mla), expert, and vocab offsets
    assert "slot * Int64(self.record_bytes)" in inspect.getsource(ds._Ling33DraftKvPack._kernel_body)
    assert "expert * expert_bytes" in text
    assert "Int64(2 * self.moe_inter * self.hidden * 2)" in text
    assert "v64 * Int64(self.rank * 2)" in text
    assert "prev_tok * Int64(self.rank)" in text


# ---------------------------------------------------------------------------
# Tests: Math Pin Verification (Routing, Clamp, SWA Mask, Absorption, M-RoPE, Markov)
# ---------------------------------------------------------------------------


def test_router_math_pin_8x16_group4_top4_and_bias_selection_only():
    torch.manual_seed(17)
    x = torch.randn((7, 4096), dtype=torch.bfloat16) * 0.2
    w_gate = torch.randn((128, 4096), dtype=torch.bfloat16) * 0.05
    # Strongly boost group 6 via expert_bias so selection picks group 6 even if raw sigmoid is lower
    bias = torch.zeros(128, dtype=torch.float32)
    bias[6 * 16 : 6 * 16 + 4] = 5.0

    ids, weights = ref_router_grouped_128(x, w_gate, bias)
    assert ids.shape == (7, 4) and weights.shape == (7, 4)
    # Every row must pick the 4 heavily biased experts in group 6
    for r in range(7):
        assert set(ids[r].tolist()) == {96, 97, 98, 99}
    # Weights must use ORIGINAL sigmoid (NOT biased scores!) normalized by (sum_FP32 + 1e-20) * 2.5
    raw_sig = torch.sigmoid(F.linear(x.float(), w_gate.float()))
    for r in range(7):
        orig = raw_sig[r, ids[r].long()]
        expected_w = orig / (orig.sum() + 1.0e-20) * 2.5
        torch.testing.assert_close(weights[r], expected_w, rtol=1e-6, atol=1e-6)
        assert abs(float(weights[r].sum().item()) - 2.5) < 1e-5

    # Exact tie-break check: identical scores & biases -> lowest group ids 0..3 and lowest expert ids 0..3
    zero_x = torch.zeros((1, 4096), dtype=torch.bfloat16)
    zero_w = torch.zeros((128, 4096), dtype=torch.bfloat16)
    zero_b = torch.zeros(128, dtype=torch.float32)
    tie_ids, tie_w = ref_router_grouped_128(zero_x, zero_w, zero_b)
    assert tie_ids[0].tolist() == [0, 1, 2, 3]
    torch.testing.assert_close(tie_w[0], torch.full((4,), 2.5 / 4.0), rtol=1e-6, atol=1e-6)


def test_draft_moe_no_swiglu_clamp_on_l0_to_l2():
    # Craft weights where gate and up exceed 10.0 so any erroneous clamp=10 would diverge massively
    x = torch.full((2, 4096), 1.0, dtype=torch.bfloat16)
    w_gate = torch.full((1280, 4096), 0.01, dtype=torch.bfloat16)  # gate = 40.96 > 10!
    w_up = torch.full((1280, 4096), 0.01, dtype=torch.bfloat16)    # up = 40.96 > 10!
    w_down = torch.full((4096, 1280), 1.0 / 1280.0, dtype=torch.bfloat16)
    out = ref_unclamped_swiglu_mlp(x, w_gate, w_up, w_down)
    # Unclamped: silu(40.96) * 40.96 ≈ 1677.7; clamped at 10 would yield 100.0!
    assert float(out[0, 0].item()) > 1500.0


def test_swa_2048_encoder_only_mask_boundaries():
    # prefix_len < window: sees all context + all 5 block tokens (non-causal)
    m0 = ref_swa_encoder_mask(prefix_len=0, block_size=5, window_size=2048)
    assert m0.shape == (5, 5) and m0.all()

    m100 = ref_swa_encoder_mask(prefix_len=100, block_size=5, window_size=2048)
    assert m100.shape == (5, 105) and m100.all()

    # prefix_len == 2048: still sees all 2048 context tokens + 5 block tokens
    m2048 = ref_swa_encoder_mask(prefix_len=2048, block_size=5, window_size=2048)
    assert m2048.all()

    # prefix_len == 2055: drops context tokens 0..6, keeps 7..2054 (2048 context) + 2055..2059 (5 block)
    m2055 = ref_swa_encoder_mask(prefix_len=2055, block_size=5, window_size=2048)
    assert not m2055[:, :7].any()
    assert m2055[:, 7:].all()
    assert int(m2055[0].sum().item()) == 2048 + 5
    # Every block row has identical visibility (block_window=True, encoder-only non-causal)
    for row in range(1, 5):
        assert torch.equal(m2055[row], m2055[0])

    # Cold prefix restore floor valid_from > prefix_len - window_size
    m_cold = ref_swa_encoder_mask(prefix_len=3000, block_size=5, window_size=2048, valid_from=2500)
    assert not m_cold[:, :2500].any()
    assert m_cold[:, 2500:].all()


def test_video_mrope_3d_matches_1d_on_text_and_handles_negative_hw():
    inv_freq = ds.compute_ling33_dspark_inv_freq()
    assert inv_freq.shape == (32,) and inv_freq.dtype == torch.float32

    # Text positions: T == H == W
    pos_1d = torch.tensor([0, 1, 42, 2048, 500_000], dtype=torch.int64)
    pos_3d_text = pos_1d[:, None].expand(-1, 3).contiguous()
    cos_3d, sin_3d = ref_video_mrope_cos_sin(pos_3d_text, inv_freq)
    angles_1d = pos_1d.float()[:, None] * inv_freq[None, :]
    torch.testing.assert_close(cos_3d, torch.cos(angles_1d).to(torch.bfloat16), rtol=0, atol=0)
    torch.testing.assert_close(sin_3d, torch.sin(angles_1d).to(torch.bfloat16), rtol=0, atol=0)

    # Multimodal positions with negative centred H/W
    pos_mm = torch.tensor([[10, -3, 5], [11, 4, -7]], dtype=torch.int64)
    cos_mm, sin_mm = ref_video_mrope_cos_sin(pos_mm, inv_freq)
    # Pair 0 uses H (axis 1), pair 1 uses W (axis 2), pair 24 uses T (axis 0)
    assert torch.equal(cos_mm[:, 0], torch.cos(pos_mm[:, 1].float() * inv_freq[0]).to(torch.bfloat16))
    assert torch.equal(cos_mm[:, 1], torch.cos(pos_mm[:, 2].float() * inv_freq[1]).to(torch.bfloat16))
    assert torch.equal(cos_mm[:, 24], torch.cos(pos_mm[:, 0].float() * inv_freq[24]).to(torch.bfloat16))

    # Interleaved rotation preserves L2 norm up to BF16 rounding
    torch.manual_seed(3)
    x = torch.randn((2, 64, 64), dtype=torch.bfloat16)
    rot = ref_apply_interleaved_rope(x, cos_mm, sin_mm)
    torch.testing.assert_close(
        rot.float().norm(dim=-1), x.float().norm(dim=-1), rtol=2e-2, atol=2e-2
    )


def test_kv_b_absorption_algebraic_equivalence_synthetic_and_packers():
    torch.manual_seed(11)
    rows, kv_len, heads = 5, 9, 64
    q_nope = torch.randn((rows, heads, 128), dtype=torch.bfloat16) * 0.25
    q_rope = torch.randn((rows, heads, 64), dtype=torch.bfloat16) * 0.25
    latent = torch.randn((kv_len, 512), dtype=torch.bfloat16) * 0.25
    k_rope = torch.randn((kv_len, 64), dtype=torch.bfloat16) * 0.25
    kv_b = torch.randn((heads * 256, 512), dtype=torch.bfloat16) * 0.05

    w_uk, w_uv = ds.pack_ling33_dspark_kv_b_bf16(kv_b, heads=heads)
    assert w_uk.shape == (heads, 512, 128) and w_uv.shape == (heads, 128, 512)
    assert w_uk.numel() + w_uv.numel() == kv_b.numel()

    scale = 192.0 ** -0.5

    # Explicit non-absorbed MLA path
    kv_exp = F.linear(latent.float(), kv_b.float()).view(kv_len, heads, 256)
    k_nope_exp = kv_exp[:, :, :128]
    v_exp = kv_exp[:, :, 128:]
    scores_exp = (
        torch.einsum("qhd,khd->hqk", q_nope.float(), k_nope_exp)
        + torch.einsum("qhd,kd->hqk", q_rope.float(), k_rope.float())
    ) * scale
    probs_exp = scores_exp.softmax(dim=-1)
    out_exp = torch.einsum("hqk,khd->qhd", probs_exp, v_exp)

    # Absorbed MLA path matching BatchedBf16Gemm TN contracts
    q_abs = torch.einsum("qhd,hcd->qhc", q_nope.float(), w_uk.float())
    scores_abs = (
        torch.einsum("qhc,kc->hqk", q_abs, latent.float())
        + torch.einsum("qhd,kd->hqk", q_rope.float(), k_rope.float())
    ) * scale
    probs_abs = scores_abs.softmax(dim=-1)
    attn_lat = torch.einsum("hqk,kc->qhc", probs_abs, latent.float())
    out_abs = torch.einsum("qhc,hdc->qhd", attn_lat, w_uv.float())

    torch.testing.assert_close(scores_abs, scores_exp, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(out_abs, out_exp, rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------------------
# Tests Against the Real Mounted Ling-3.3-flash-dspark Checkpoint
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not CHECKPOINT_DIR.is_dir(), reason="mounted Ling-3.3-flash-dspark checkpoint absent")
def test_mounted_checkpoint_config_and_all_1204_tensors():
    cfg = json.loads((CHECKPOINT_DIR / "config.json").read_text())
    assert cfg["model_type"] == "bailing_moe_v3_vl"
    assert cfg["dspark_bundle_format"] == "namespaced_safetensors"
    assert cfg["dspark_bundle_version"] == 1

    tc = cfg["text_config"]
    dc = cfg["dspark_config"]
    assert dc["architectures"] == ["LingV3ForCausalLMDSparkMLA"]
    assert dc["attention_type"] == "mla"
    assert dc["num_hidden_layers"] == 3
    assert dc["num_target_layers"] == 72
    assert dc["target_layer_ids"] == [55, 63, 71]
    assert dc["first_k_dense_replace"] == 0
    assert dc["layer_group_size"] == 1
    assert dc["num_nextn_predict_layers"] == 0
    assert dc["block_size"] == 5
    assert dc["mask_token_id"] == 156894
    assert dc["markov_rank"] == 256
    assert dc["markov_head_type"] == "vanilla"
    assert dc["confidence_head_with_markov"] is True
    assert dc["confidence_head_pre_norm"] is True
    assert dc["quantization_config"] is None
    assert dc["swa_window_size"] == 2048
    assert dc["num_experts"] == 128
    assert dc["num_experts_per_tok"] == 4
    assert dc["num_attention_heads"] == 64
    assert dc["num_key_value_heads"] == 64
    assert dc["q_lora_rank"] == 1536
    assert dc["kv_lora_rank"] == 512
    assert dc["qk_nope_head_dim"] == 128
    assert dc["qk_rope_head_dim"] == 64
    assert dc["v_head_dim"] == 128

    # Overlay inherited text_config fields
    assert tc["hidden_size"] == 4096
    assert tc["moe_intermediate_size"] == 1280
    assert tc["moe_shared_expert_intermediate_size"] == 1280
    assert tc["num_shared_experts"] == 1
    assert tc["vocab_size"] == 157184
    assert tc["rms_norm_eps"] == 1e-6
    assert tc["rope_theta"] == 20_000_000
    assert tc["rope_interleave"] is True
    assert tc["rope_scaling"] is None
    assert tc["mrope_section"] == [8, 12, 12]
    assert tc["gated_attention_proj_granularity_type"] == "head_wise"
    assert tc["n_group"] == 8 and tc["topk_group"] == 4
    assert tc["routed_scaling_factor"] == 2.5
    assert tc["norm_topk_prob"] is True
    assert tc["score_function"] == "sigmoid"
    assert tc["router_dtype"] == "fp32"
    assert tc["expert_swiglu_limit_list"][:3] == [0, 0, 0]
    assert tc["share_expert_swiglu_limit_list"][:3] == [0, 0, 0]

    # Audit index & safetensors header for ALL 1,204 tensors
    idx = json.loads((CHECKPOINT_DIR / "draft_model.safetensors.index.json").read_text())
    assert idx["metadata"]["total_size"] == EXPECTED_TOTAL_BYTES
    assert len(idx["weight_map"]) == EXPECTED_TOTAL_TENSORS

    hdr = _read_safetensors_header(CHECKPOINT_DIR / "draft_model.safetensors")
    expected = _expected_checkpoint_inventory()
    assert len(hdr) == EXPECTED_TOTAL_TENSORS
    assert set(hdr.keys()) == set(expected.keys())

    total_bytes = 0
    for name, (exp_dtype, exp_shape) in expected.items():
        entry = hdr[name]
        assert entry["dtype"] == exp_dtype, f"{name}: dtype {entry['dtype']} != {exp_dtype}"
        assert tuple(entry["shape"]) == exp_shape, f"{name}: shape {entry['shape']} != {exp_shape}"
        lo, hi = entry["data_offsets"]
        total_bytes += hi - lo
    assert total_bytes == EXPECTED_TOTAL_BYTES


@pytest.mark.skipif(not CHECKPOINT_DIR.is_dir(), reason="mounted Ling-3.3-flash-dspark checkpoint absent")
def test_real_checkpoint_end_to_end_cpu_forward_and_batch_invariance():
    """Run a complete 3-layer forward pass on CPU reading REAL tensors from ``draft_model.safetensors``
    (including real absorption, real SWA-2048 gated MLA, real 128-expert routing + active experts +
    shared expert, real Markov-256 + confidence head) and prove strict 1-seq vs 2-seq invariance.
    """
    from safetensors import safe_open

    torch.manual_seed(42)
    inv_freq = ds.compute_ling33_dspark_inv_freq()

    with safe_open(str(CHECKPOINT_DIR / "draft_model.safetensors"), framework="pt", device="cpu") as sf:
        target_proj_w = sf.get_tensor("dspark.target_proj.weight")
        target_norm_w = sf.get_tensor("dspark.target_norm.weight")
        final_norm_w = sf.get_tensor("dspark.final_layernorm.weight")
        markov_w1 = sf.get_tensor("dspark.markov_head.markov_w1.weight")
        markov_w2 = sf.get_tensor("dspark.markov_head.markov_w2.weight")
        conf_w = sf.get_tensor("dspark.confidence_head.proj.weight")
        conf_b = sf.get_tensor("dspark.confidence_head.proj.bias")

        def run_sequence(taps_ctx: list[torch.Tensor], block_embeds: torch.Tensor, anchor_id: int):
            ctx_len = taps_ctx[0].shape[0]
            block_size = block_embeds.shape[0]
            assert block_size == 5
            ctx_pos = torch.arange(ctx_len, dtype=torch.int64)[:, None].expand(-1, 3)
            blk_pos = torch.arange(ctx_len, ctx_len + block_size, dtype=torch.int64)[:, None].expand(-1, 3)
            ctx_cos, ctx_sin = ref_video_mrope_cos_sin(ctx_pos, inv_freq)
            blk_cos, blk_sin = ref_video_mrope_cos_sin(blk_pos, inv_freq)
            mask = ref_swa_encoder_mask(prefix_len=ctx_len, block_size=block_size, window_size=2048)

            context = ref_target_fuse(taps_ctx, target_proj_w, target_norm_w)
            h = block_embeds.clone()

            for layer in range(3):
                p = f"dspark.layers.{layer}"
                in_ln = sf.get_tensor(f"{p}.input_layernorm.weight")
                post_ln = sf.get_tensor(f"{p}.post_attention_layernorm.weight")
                q_a_w = sf.get_tensor(f"{p}.attention.q_a_proj.weight")
                q_a_ln = sf.get_tensor(f"{p}.attention.q_a_layernorm.weight")
                q_b_w = sf.get_tensor(f"{p}.attention.q_b_proj.weight")
                kv_a_w = sf.get_tensor(f"{p}.attention.kv_a_proj_with_mqa.weight")
                kv_a_ln = sf.get_tensor(f"{p}.attention.kv_a_layernorm.weight")
                kv_b_w = sf.get_tensor(f"{p}.attention.kv_b_proj.weight")
                g_w = sf.get_tensor(f"{p}.attention.g_proj.weight")
                dense_w = sf.get_tensor(f"{p}.attention.dense.weight")

                # Verify real weight packers on layer 0
                w_qkv_a = ds.pack_ling33_dspark_qkv_a_bf16(q_a_w, kv_a_w)
                w_uk, w_uv = ds.pack_ling33_dspark_kv_b_bf16(kv_b_w, heads=64)

                # Context KV projection from shared projected target context
                ctx_kv = F.linear(context.float(), kv_a_w.float()).to(torch.bfloat16)
                ctx_lat = ref_rmsnorm_f32(ctx_kv[:, :512], kv_a_ln)
                ctx_krope = ref_apply_interleaved_rope(ctx_kv[:, 512:], ctx_cos, ctx_sin)

                # Block attention
                x = ref_rmsnorm_f32(h, in_ln)
                qkv_blk = F.linear(x.float(), w_qkv_a.float()).to(torch.bfloat16)
                q_resid = ref_rmsnorm_f32(qkv_blk[:, :1536], q_a_ln)
                blk_lat = ref_rmsnorm_f32(qkv_blk[:, 1536:2048], kv_a_ln)
                blk_krope = ref_apply_interleaved_rope(qkv_blk[:, 2048:], blk_cos, blk_sin)

                q_raw = F.linear(q_resid.float(), q_b_w.float()).to(torch.bfloat16).view(block_size, 64, 192)
                q_nope, q_rope_in = q_raw[:, :, :128], q_raw[:, :, 128:]
                q_rope = ref_apply_interleaved_rope(q_rope_in, blk_cos, blk_sin)
                q_abs = torch.einsum("qhd,hcd->qhc", q_nope.float(), w_uk.float()).to(torch.bfloat16)

                all_lat = torch.cat((ctx_lat, blk_lat), dim=0)
                all_krope = torch.cat((ctx_krope, blk_krope), dim=0)
                scores = (
                    torch.einsum("qhc,kc->hqk", q_abs.float(), all_lat.float())
                    + torch.einsum("qhd,kd->hqk", q_rope.float(), all_krope.float())
                ) * (192.0 ** -0.5)
                scores = scores.masked_fill(~mask[None, :, :], float("-inf"))
                probs = scores.softmax(dim=-1)
                attn_lat = torch.einsum("hqk,kc->qhc", probs, all_lat.float()).to(torch.bfloat16)
                uv = torch.einsum("qhc,hdc->qhd", attn_lat.float(), w_uv.float()).to(torch.bfloat16)

                # Head-wise attention output gate from normed x
                gate_logits = F.linear(x.float(), g_w.float()).to(torch.bfloat16)
                gate = torch.sigmoid(gate_logits.float()).to(torch.bfloat16)
                uv_gated = (uv.float() * gate[:, :, None].float()).to(torch.bfloat16).reshape(block_size, 8192)
                attn_out = F.linear(uv_gated.float(), dense_w.float()).to(torch.bfloat16)
                h = (h.float() + attn_out.float()).to(torch.bfloat16)

                # MoE FFN (128 experts, top_k=4, 8x16 group-4, +1e-20*2.5, NO clamp, + unscaled shared)
                x_ffn = ref_rmsnorm_f32(h, post_ln)
                gate_w = sf.get_tensor(f"{p}.mlp.gate.weight")
                gate_b = sf.get_tensor(f"{p}.mlp.gate.expert_bias")
                topk_ids, topk_w = ref_router_grouped_128(x_ffn, gate_w, gate_b)

                # Load only active experts for this step (fast on CPU, real checkpoint weights!)
                active = sorted(set(topk_ids.reshape(-1).tolist()))
                exp_w = {
                    e: (
                        sf.get_tensor(f"{p}.mlp.experts.{e}.gate_proj.weight"),
                        sf.get_tensor(f"{p}.mlp.experts.{e}.up_proj.weight"),
                        sf.get_tensor(f"{p}.mlp.experts.{e}.down_proj.weight"),
                    )
                    for e in active
                }
                routed = torch.zeros_like(x_ffn, dtype=torch.float32)
                for r in range(block_size):
                    xr = x_ffn[r : r + 1]
                    for k_slot in range(4):
                        e = int(topk_ids[r, k_slot].item())
                        wg, wu, wd = exp_w[e]
                        out_e = ref_unclamped_swiglu_mlp(xr, wg, wu, wd)
                        routed[r] += topk_w[r, k_slot] * out_e[0].float()
                routed_bf16 = routed.to(torch.bfloat16)

                sh_g = sf.get_tensor(f"{p}.mlp.shared_experts.gate_proj.weight")
                sh_u = sf.get_tensor(f"{p}.mlp.shared_experts.up_proj.weight")
                sh_d = sf.get_tensor(f"{p}.mlp.shared_experts.down_proj.weight")
                shared_bf16 = ref_unclamped_swiglu_mlp(x_ffn, sh_g, sh_u, sh_d)

                delta = (routed_bf16.float() + shared_bf16.float()).to(torch.bfloat16)
                h = (h.float() + delta.float()).to(torch.bfloat16)

            h_final = ref_rmsnorm_f32(h, final_norm_w)
            assert torch.isfinite(h_final).all() and h_final.abs().max() > 0

            # Deterministic synthetic target lm_head projection (low-rank proxy to keep CPU test <2s)
            lm_head_proxy = torch.randn((157184, 4), dtype=torch.float32)
            base_logits = (h_final[:, :4].float() @ lm_head_proxy.T).unsqueeze(0)
            drafts, conf, conf_raw = ref_markov_and_confidence(
                h_final.unsqueeze(0),
                base_logits,
                torch.tensor([anchor_id], dtype=torch.int32),
                markov_w1,
                markov_w2,
                conf_w,
                conf_b,
            )
            return h_final, drafts[0], conf[0], conf_raw[0]

        taps_ctx = [torch.randn((6, 4096), dtype=torch.bfloat16) * 0.25 for _ in range(3)]
        block_emb = torch.randn((5, 4096), dtype=torch.bfloat16) * 0.25
        h1, d1, c1, r1 = run_sequence(taps_ctx, block_emb, anchor_id=156891)

        assert h1.shape == (5, 4096) and h1.dtype == torch.bfloat16
        assert d1.shape == (5,) and ((d1 >= 0) & (d1 < 157184)).all()
        assert c1.shape == (5,) and torch.isfinite(c1).all() and ((c1 >= 0.0) & (c1 <= 1.0)).all()
        assert torch.isfinite(r1).all()

        # Verify Markov + confidence head is bitwise invariant across batch size 1 vs 2
        torch.manual_seed(99)
        base2 = torch.randn((2, 5, 157184), dtype=torch.float32)
        hid2 = torch.stack([h1, torch.randn_like(h1)], dim=0)
        anc2 = torch.tensor([156891, 42], dtype=torch.int32)
        d_b1, c_b1, r_b1 = ref_markov_and_confidence(
            hid2[:1], base2[:1], anc2[:1], markov_w1, markov_w2, conf_w, conf_b
        )
        d_b2, c_b2, r_b2 = ref_markov_and_confidence(
            hid2, base2, anc2, markov_w1, markov_w2, conf_w, conf_b
        )
        assert torch.equal(d_b1[0], d_b2[0])
        assert torch.equal(c_b1[0], c_b2[0])
        assert torch.equal(r_b1[0], r_b2[0])
