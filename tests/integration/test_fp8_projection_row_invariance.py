"""Production FP8 decode projections keep one canonical reduction through 64 rows.

Requires SM120/SM121. Historical s16/s32 case tags identify the old defect,
not current routing: constructors now cover canonical decode widths through 64.
The same row embedded at different offsets must preserve its integer output
bits. HQA stages additionally gate every width 1..64, BF16/F32 output, poisoned
CUDA graph replay and tails. At 128/2048 rows TmaFp8Gemm changes reduction;
those widths are checked against their own dequantized FP32 product oracle,
not against decode bits. Kernel tests pass fp8_rows from the projection cap;
the exported/host scalar contract needs its separate admission tests.
"""

from __future__ import annotations

import pytest

try:
    from ..conftest import require_b12x
except ImportError:  # collected from scripts/qualify, not the fork package
    def require_b12x():
        pytest.skip("drop-in for third_party/sparkinfer/tests/integration/; needs SM120/SM121")


_PROGRAMS: dict = {}
_WIDTHS = (1, 4, 8, 16, 17, 32, 64)
_SENTINEL = 0x7FFF


# (id, tag, kind, N, K). kind selects the production constructor:
#   w8       glmf._w8, block scales, no wide GEMV
#   w8row    glmf._w8, per-row K-major scales, no wide GEMV
#   w8row32  glmf._w8, per-row K-major scales, wide_rows=32 (half-head o)
#   half_in  _KdaW8's replaced in-projection: (8, 2) on both GEMV tiles
#   rows     GlmfOutputRows.proj (wide 32, route cap 32)
#   shard    GlmfOutputShard.proj (wide 32, fp8_rows baked at 32)
#   plain    Fp8Projection defaults (GLM 5.3 and Qwen W8 decode)
#   mimo     mimo_w8 (per-row scales, wide_rows=32, same warps on both tiles)
#   routed   RoutedFp8Projection (BF16 TMA above 16)
#   switch   glmf._Fp8Switch decode (BF16 glm_projection above 16)
_CASES = (
    # GLM 5.3 Flash W8, full heads. fp8_rows 16. Certain at 17.
    ("glmf_kda_in", "s16", "w8row", 24896, 4096),
    ("glmf_kda_o", "s16", "w8row", 4096, 8192),
    ("glmf_mla_qkv_a", "s16", "w8", 2048, 4096),
    ("glmf_mla_q_b", "s16", "w8", 16384, 1536),
    ("glmf_mla_o", "s16", "w8", 4096, 16384),
    ("glmf_dense_gu", "s16", "w8", 24576, 4096),
    ("glmf_dense_down", "s16", "w8", 4096, 12288),
    ("glmf_shared_gu", "s16", "w8", 4096, 4096),
    ("glmf_shared_down", "s16", "w8", 4096, 2048),
    # Head-split (2× RTX). q_b / o / dense / shared are halved; fp8_rows stays 16.
    ("glmf_mla_q_b_half", "s16", "w8", 8192, 1536),
    ("glmf_mla_o_half", "s16", "w8", 4096, 8192),
    ("glmf_mla_output_rows", "s16", "w8", 4096, 16384),
    ("glmf_dense_gu_half", "s16", "w8", 12288, 4096),
    ("glmf_dense_down_half", "s16", "w8", 4096, 6144),
    ("glmf_shared_gu_half", "s16", "w8", 2048, 4096),
    ("glmf_shared_down_half", "s16", "w8", 4096, 1024),
    # Half-head KDA and the output projections: GEMV through 32, TMA above.
    ("glmf_kda_in_half", "s32", "half_in", 12576, 4096),
    ("glmf_kda_o_half", "s32", "w8row32", 4096, 4096),
    ("glmf_output_rows", "s32", "rows", 4096, 8192),
    ("glmf_output_shard", "s32", "shard", 2048, 8192),
    # GLM 5.3 W8 decode. Block scales, fp8_rows baked to 16. Short buckets include 20.
    ("glm_qkv_a", "s16", "plain", 2624, 6144),
    ("glm_q_b", "s16", "plain", 16384, 2048),
    ("glm_o", "s16", "plain", 6144, 16384),
    ("glm_index_wq", "s16", "plain", 4096, 2048),
    ("glm_dense_gu", "s16", "plain", 24576, 6144),
    ("glm_dense_down", "s16", "plain", 6144, 12288),
    ("glm_shared_gu", "s16", "plain", 4096, 6144),
    ("glm_shared_down", "s16", "plain", 6144, 2048),
    # Qwen 3.8 W8 decode. Plain buckets stop at 16; speculative buckets are 24/32/64.
    ("qwen_gdn_in", "s16", "plain", 16480, 2560),
    ("qwen_gdn_o", "s16", "plain", 2560, 6144),
    ("qwen_attn_in", "s16", "plain", 13952, 2560),
    ("qwen_attn_o", "s16", "plain", 2560, 6144),
    # MiMo V2 Flash and V2.6 Pro. fp8_rows 32, verify captures 1..=64.
    ("mimo_qkv_full", "s32", "mimo", 13568, 4096),
    ("mimo_qkv_swa", "s32", "mimo", 14848, 4096),
    ("mimo_o", "s32", "mimo", 4096, 8192),
    ("mimo_dense_gu", "s32", "mimo", 32768, 4096),
    ("mimo_dense_down", "s32", "mimo", 4096, 16384),
    ("mimo_pro_qkv", "s32", "mimo", 27648, 6144),
    ("mimo_pro_o", "s32", "mimo", 6144, 16384),
    ("mimo_pro_dense_gu", "s32", "mimo", 32768, 6144),
    ("mimo_pro_dense_down", "s32", "mimo", 6144, 16384),
    # Dual-copy equivalents. Large path is BF16 TMA, not TmaFp8Gemm.
    ("routed_glm_q_b", "copy", "routed", 16384, 2048),
    ("switch_glmf_kda_in", "copy", "switch", 24896, 4096),
)


# Checkpoint-native [N,K] shapes, including contiguous TP2 head slices.
_NATIVE_SHAPES = (
    ('ml4_q', 8192, 6144), ('ml4_q_half', 4096, 6144),
    ('ml4_o', 6144, 8192), ('ml4_o_half', 6144, 4096),
    ('ml4_dense_gate', 24576, 6144), ('ml4_dense_gate_half', 12288, 6144),
    ('ml4_dense_up', 24576, 6144), ('ml4_dense_up_half', 12288, 6144),
    ('ml4_dense_down', 6144, 24576), ('ml4_dense_down_half', 6144, 12288),
    ('ml4_shared_gate', 6144, 6144), ('ml4_shared_gate_half', 3072, 6144),
    ('ml4_shared_up', 6144, 6144), ('ml4_shared_up_half', 3072, 6144),
    ('ml4_shared_down', 6144, 6144), ('ml4_shared_down_half', 6144, 3072),
    ('kimi_q_b', 18432, 1536), ('kimi_q_b_half', 9216, 1536),
    ('kimi_o', 7168, 12288), ('kimi_o_half', 7168, 6144),
    ('step_o', 4096, 12288), ('step_o_half', 4096, 6144),
    ('muse_o', 8192, 8192), ('muse_o_half', 8192, 4096),
    ('muse_q', 8192, 8192), ('muse_q_half', 4096, 8192),
    ('muse_kv', 1024, 8192), ('muse_kv_half', 512, 8192),
    ('muse_pre_expert', 4096, 8192), ('muse_pre_expert_half', 2048, 8192),
    ('muse_post_expert', 8192, 4096), ('muse_post_expert_half', 8192, 2048),
    ('muse_head', 202112, 8192),
    ('glm_q_b', 16384, 2048), ('glm_q_b_half', 8192, 2048),
    ('glm_o', 6144, 16384), ('glm_o_half', 6144, 8192),
    ('hy4f_dense_down', 3072, 13824), ('hy4f_dense_down_half', 3072, 6912),
    ('hy4f_shared_down_half', 3072, 768),
)
_CASES += tuple((f'native_{name}', 'native', 'plain', n, k) for name, n, k in _NATIVE_SHAPES)


def _ids():
    seen = set()
    for case_id, tag, kind, n, k in _CASES:
        assert case_id not in seen, case_id
        seen.add(case_id)
        assert tag in ("s16", "s32", "copy", "native")
        assert n > 0 and k > 0 and k % 128 == 0
        # GEMV legality is checked against the built kernel. Reject shapes that
        # cannot be a 4-warp, 4-group tile either, so a typo fails at import.
        assert n % 8 == 0, (case_id, n)


_ids()


@pytest.fixture(scope="module", autouse=True)
def _b12x():
    require_b12x()


def _program(key, make):
    if key not in _PROGRAMS:
        _PROGRAMS[key] = make()
    return _PROGRAMS[key]


def _build(kind, n, k, out_dtype=None):
    """The production decode projection, not a retuned stand-in."""
    if kind == "w8":
        from b12x.integration.cuteafd.glmf import _w8
        return _w8(n, k, None)
    if kind == "w8row":
        from b12x.integration.cuteafd.glmf import _w8
        return _w8(n, k, None, row_scales=True)
    if kind == "w8row32":
        from b12x.integration.cuteafd.glmf import _w8
        return _w8(n, k, None, row_scales=True, wide_rows=32)
    if kind == "half_in":
        # _KdaW8 replaces _w8 for the half-head in-projection so both tiles
        # keep the full-head (8, 2) K split. glmf.py _KdaW8.__init__.
        from b12x.integration.cuteafd._fp8_weights import Fp8Projection
        return Fp8Projection(n, k, row_scales=True, kmajor=True, warps=8, groups=2,
                             wide_rows=32, wide_warps=8, wide_groups=2)
    if kind == "rows":
        from b12x.integration.cuteafd._glmf_output_rows import GlmfOutputRows
        return GlmfOutputRows(n, k, 64, False, False).proj
    if kind == "shard":
        from b12x.integration.cuteafd._glmf_output_shard import GlmfOutputShard
        return GlmfOutputShard(n, k, 64, False, False).proj
    if kind == "plain":
        from b12x.integration.cuteafd._fp8_weights import Fp8Projection
        import cutlass
        return Fp8Projection(n, k, out_dtype=cutlass.BFloat16 if out_dtype is None else out_dtype)
    if kind == "mimo":
        from b12x.integration.cuteafd.mimo_attention import mimo_w8
        return mimo_w8(n, k, None)
    if kind == "routed":
        from b12x.integration.cuteafd._fp8_weights import RoutedFp8Projection
        return RoutedFp8Projection(n, k)
    if kind == "switch":
        from b12x.integration.cuteafd.glmf import _Fp8Switch
        return _Fp8Switch(n, k, fp8=True, row_scales=True)
    raise AssertionError(kind)


def _scale_kind(proj, kind):
    if kind == "routed":
        return "block"
    if kind == "switch":
        return "row"
    if not proj.row_scales:
        return "block"
    return "kmajor" if proj.kmajor else "row"


def _cap(proj, kind):
    """The projection's own cap, passed as ``fp8_rows``.

    On this pin that equals the baked decode scalar at the four widths.
    The test does not execute the Rust scalar or the output-row wrappers.
    """
    if kind == "routed":
        return None
    if kind == "switch":
        return int(proj.max_fp8_rows)
    return int(proj.max_gemv_rows)


def _check_shape(proj, kind):
    """A wide GEMV must split K the same way as the thin tile.

    The integer-bit compare is the contract. Today's 16/32 cap is not
    frozen, so a same-order GEMV through the verify range and a single
    TMA route both stay green. A mixed switch stays red.
    """
    if kind in ("routed", "switch"):
        gemv = getattr(proj, "fp8", None)
        wide = getattr(proj, "fp8_wide", None) if kind == "switch" else None
    else:
        gemv = getattr(proj, "gemv", None)
        wide = getattr(proj, "gemv_wide", None)
    if gemv is not None:
        assert gemv.warps > 1
    if wide is not None:
        assert gemv is not None
        # Groups partition output columns; only warps change the K reduction.
        assert wide.warps == gemv.warps


def _compile(case_id, kind, n, k, proj, out_dtype=None):
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program

    scale = _scale_kind(proj, kind)

    class Launch:
        def __init__(self):
            self.p = proj

        def key(self):
            return (kind, n, k, scale, str(out_dtype), self.p.key())

        @__import__("cutlass").cute.jit
        def __call__(self, x, w, s, o, rows, fp8_rows, stream):
            from cutlass import Int64
            self.p(x, w, s, o, rows, fp8_rows, Int64(0), stream)

    class Routed:
        def __init__(self):
            self.p = proj

        def key(self):
            return ("routed", n, k, self.p.key())

        @__import__("cutlass").cute.jit
        def __call__(self, x, wb, w, s, o, rows, stream):
            self.p(x, wb, w, s, o, rows, stream)

    class Switch:
        def __init__(self):
            self.p = proj

        def key(self):
            return ("switch", n, k, self.p.key())

        @__import__("cutlass").cute.jit
        def __call__(self, x, wb, w, s, o, rows, fp8_rows, stream):
            self.p(x, wb, w, s, o, rows, fp8_rows, stream)

    if kind == "routed":
        body, ops, scalars = Routed(), (
            Operand("x", __import__("torch").bfloat16, "x"),
            Operand("wb", __import__("torch").bfloat16, "wb"),
            Operand("w", __import__("torch").float8_e4m3fn, "w"),
            Operand("s", __import__("torch").float32, "s", align=16),
            Operand("o", __import__("torch").bfloat16, "o", "out"),
        ), (Scalar("rows"),)
    elif kind == "switch":
        torch = __import__("torch")
        body, ops, scalars = Switch(), (
            Operand("x", torch.bfloat16, "x"),
            Operand("wb", torch.bfloat16, "wb"),
            Operand("w", torch.float8_e4m3fn, "w"),
            Operand("s", torch.float32, "s", align=16),
            Operand("o", torch.bfloat16, "o", "out"),
        ), (Scalar("rows"), Scalar("fp8_rows"))
    else:
        torch = __import__("torch")
        body, ops, scalars = Launch(), (
            Operand("x", torch.bfloat16, "x"),
            Operand("w", torch.float8_e4m3fn, "w"),
            Operand("s", torch.float32, "s", align=16),
            Operand("o", torch.bfloat16 if out_dtype is None else out_dtype, "o", "out"),
        ), (Scalar("rows"), Scalar("fp8_rows"))
    return _program(body.key(), lambda: compile_program(
        body, name=f"inv_{case_id}", operands=ops, scalars=scalars, key=body.key()))


def _weights(n, k, scale_kind, seed, dequant):
    """E4M3 weight and the scale layout the kernel reads.

    ``dequant`` builds the BF16 copy the dual-copy large path multiplies, so
    both of its routes are the same product. FP8-only cases never read it.
    """
    import torch
    gen = torch.Generator(device="cuda").manual_seed(seed)
    w8 = (torch.randn((n, k), generator=gen, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    kb = k // 128
    if scale_kind == "block":
        scale = torch.rand(((n + 127) // 128, kb), generator=gen, device="cuda") * 0.01 + 1e-3
        grown = scale.repeat_interleave(128, 0)[:n].repeat_interleave(128, 1) if dequant else None
    else:
        rows = torch.rand((n, kb), generator=gen, device="cuda") * 0.01 + 1e-3
        grown = rows.repeat_interleave(128, 1) if dequant else None
        scale = rows.t().contiguous() if scale_kind == "kmajor" else rows
    bf16 = (w8.float() * grown).bfloat16() if dequant else None
    return w8, scale, bf16


def _rows(k, rows, seed):
    """Row 0 is stable across M. Every other row is a finite poison."""
    import torch
    gen = torch.Generator(device="cuda").manual_seed(seed)
    row0 = torch.randn((k,), generator=gen, device="cuda").bfloat16()
    x = torch.empty((rows, k), dtype=torch.bfloat16, device="cuda")
    if rows == 1:
        x[0] = row0
        return x, row0
    poison = torch.randn((rows, k), generator=torch.Generator(device="cuda").manual_seed(seed + 1),
                         device="cuda").bfloat16()
    poison.add_(1)
    x.copy_(poison)
    x[0] = row0
    return x, row0


def _launch(program, kind, x, w8, scale, bf16, out, rows, cap):
    if kind == "routed":
        program.launch(x, bf16, w8, scale, out, scalars=(rows,))
    elif kind == "switch":
        program.launch(x, bf16, w8, scale, out, scalars=(rows, cap))
    else:
        program.launch(x, w8, scale, out, scalars=(rows, cap))


def _fresh(rows, n):
    import torch
    out = torch.empty((rows, n), dtype=torch.bfloat16, device="cuda")
    out.view(torch.int16).fill_(_SENTINEL)
    return out


@pytest.mark.parametrize("rows", _WIDTHS)
@pytest.mark.parametrize("case", [c for c in _CASES if c[1] != "native"],
                         ids=[c[0] for c in _CASES if c[1] != "native"])
def test_fp8_projection_row_invariance(case, rows):
    """Row 0 at M=1 matches the same row embedded at ``rows``, as integer bits."""
    import torch
    case_id, tag, kind, n, k = case
    proj = _build(kind, n, k)
    _check_shape(proj, kind)
    program = _compile(case_id, kind, n, k, proj)
    scale_kind = _scale_kind(proj, kind)
    cap = _cap(proj, kind)
    seed = 20_000 + (n * 131 + k * 17 + sum(ord(ch) for ch in case_id)) % 50_000
    w8, scale, bf16 = _weights(n, k, scale_kind, seed, dequant=kind in ("routed", "switch"))
    lone, row0 = _rows(k, 1, seed + 3)
    wide, _ = _rows(k, rows, seed + 3)
    assert torch.equal(wide[0], row0)
    if rows > 1:
        assert not torch.equal(wide[1], wide[0])
    one = _fresh(1, n)
    many = _fresh(rows, n)
    _launch(program, kind, lone, w8, scale, bf16, one, 1, cap)
    _launch(program, kind, wide, w8, scale, bf16, many, rows, cap)
    torch.cuda.synchronize()
    bits_one = one.view(torch.int16)[0]
    bits_row0 = many.view(torch.int16)[0]
    assert (bits_one != _SENTINEL).all(), f"{case_id}: M=1 left the sentinel in place"
    assert (bits_row0 != _SENTINEL).all(), f"{case_id}: M={rows} row 0 left the sentinel in place"
    if rows > 1:
        written = (many.view(torch.int16)[1:] != _SENTINEL).any(dim=1)
        assert bool(written.all()), f"{case_id}: M={rows} left a poison row unwritten"
    assert torch.equal(bits_one, bits_row0), (
        f"{case_id} [{tag}] M=1 vs embedded M={rows}: row 0 BF16 bits differ "
        f"({int((bits_one != bits_row0).sum())} of {n} columns)"
    )


# Exported decode contracts: (N, K, warps, row_scales, kmajor, output).
# Sources are exporter group/stem names, not an external runtime manifest.
_EXPORTED_DECODE_VARIANTS = (
    # glmf/mla_producer_m64, glmf2/ffn_i1024_m64 (and shared stems)
    (2048, 4096, 8, False, False, 'bf16'),
    # glm2/ffn_i1024_m64
    (2048, 6144, 8, False, False, 'bf16'),
    # qwen4/attn_o_fp8_m64, qwen4/attn_o_w8_m64 (and shared stems)
    (2560, 6144, 8, False, False, 'bf16'),
    # glm/producer_m64, glm2/producer_m64
    (2624, 6144, 8, False, False, 'bf16'),
    # native-attention-fp8/n3072_k6144_m4096, native-attention-fp8/n3072_k6144_m64
    (3072, 6144, 8, False, False, 'bf16'),
    # glmf2/ffn_i1024_m64
    (4096, 1024, 4, False, False, 'bf16'),
    # glmf/ffn_i2048_m64
    (4096, 2048, 2, False, False, 'bf16'),
    # glm/index_producer_m64
    (4096, 2048, 4, False, False, 'bf16'),
    # glmf/ffn_i2048_m64
    (4096, 4096, 8, False, False, 'bf16'),
    # glmf2/kda_m64, mimo2/o_m64 (and shared stems)
    (4096, 4096, 8, True, False, 'bf16'),
    # glmf2/kda_w8_m64, glmf2/kda_w8_norm_m64
    (4096, 4096, 8, True, True, 'bf16'),
    # glmf2/kda_w8_f32_m64
    (4096, 4096, 8, True, True, 'f32'),
    # glm/ffn_i2048_m64, glmf2/ffn_i6144_m64 (and shared stems)
    (4096, 6144, 8, False, False, 'bf16'),
    # native-attention-fp8/n4096_k6144_m4096_f32, native-attention-fp8/n4096_k6144_m64_f32
    (4096, 6144, 8, False, False, 'f32'),
    # glmf2/o_m64
    (4096, 8192, 8, False, False, 'bf16'),
    # glmf/kda_m64, glmf/kda_s16_m64 (and shared stems)
    (4096, 8192, 8, True, False, 'bf16'),
    # glmf/kda_w8_m64, glmf/kda_w8_s16_m64 (and shared stems)
    (4096, 8192, 8, True, True, 'bf16'),
    # native-attention-fp8/n4096_k12288_m4096, native-attention-fp8/n4096_k12288_m64
    (4096, 12288, 4, False, False, 'bf16'),
    # glmf/ffn_i12288_m64
    (4096, 12288, 8, False, False, 'bf16'),
    # glmf/o_m64
    (4096, 16384, 4, False, False, 'bf16'),
    # mimo/ffn_m64, mimof/ffn_m64
    (4096, 16384, 4, True, False, 'bf16'),
    # qwen38/attn_o_fp8_m64, qwen38/gdn_fp8_m64
    (5120, 6144, 8, False, False, 'bf16'),
    # qwen38/ffn_fp8_m64
    (5120, 17408, 4, False, False, 'bf16'),
    # glm2/ffn_i1024_m64
    (6144, 1024, 4, False, False, 'bf16'),
    # glm/ffn_i2048_m64
    (6144, 2048, 4, False, False, 'bf16'),
    # native-attention-fp8/n6144_k3072_m4096, native-attention-fp8/n6144_k3072_m64
    (6144, 3072, 4, False, False, 'bf16'),
    # native-attention-fp8/n6144_k3072_m4096_f32, native-attention-fp8/n6144_k3072_m64_f32
    (6144, 3072, 4, False, False, 'f32'),
    # native-attention-fp8/n6144_k4096_m4096, native-attention-fp8/n6144_k4096_m64
    (6144, 4096, 4, False, False, 'bf16'),
    # native-attention-fp8/n6144_k4096_m4096_f32, native-attention-fp8/n6144_k4096_m64_f32
    (6144, 4096, 4, False, False, 'f32'),
    # glm2/ffn_i6144_m64, native-attention-fp8/n6144_k6144_m4096 (and shared stems)
    (6144, 6144, 8, False, False, 'bf16'),
    # glm2/o_m64, native-attention-fp8/n6144_k8192_m4096 (and shared stems)
    (6144, 8192, 4, False, False, 'bf16'),
    # native-attention-fp8/n6144_k8192_m4096_f32, native-attention-fp8/n6144_k8192_m64_f32
    (6144, 8192, 4, False, False, 'f32'),
    # mimop2/ffn_m64, mimop2/o_m64 (and shared stems)
    (6144, 8192, 4, True, False, 'bf16'),
    # glm/ffn_i12288_m64, native-attention-fp8/n6144_k12288_m4096 (and shared stems)
    (6144, 12288, 4, False, False, 'bf16'),
    # native-attention-fp8/n6144_k12288_m4096_f32, native-attention-fp8/n6144_k12288_m64_f32
    (6144, 12288, 4, False, False, 'f32'),
    # glm/o_m64, native-attention-fp8/n6144_k16384_m4096 (and shared stems)
    (6144, 16384, 4, False, False, 'bf16'),
    # mimop/ffn_m64, mimop/o_m64 (and shared stems)
    (6144, 16384, 4, True, False, 'bf16'),
    # native-attention-fp8/n6144_k24576_m4096, native-attention-fp8/n6144_k24576_m64
    (6144, 24576, 4, False, False, 'bf16'),
    # mimo2/full_producer_kvint8_m64, mimo2/full_producer_m64 (and shared stems)
    (6784, 4096, 4, True, False, 'bf16'),
    # native-attention-fp8/n7168_k6144_m4096, native-attention-fp8/n7168_k6144_m64
    (7168, 6144, 8, False, False, 'bf16'),
    # native-attention-fp8/n7168_k6144_m4096_f32, native-attention-fp8/n7168_k6144_m64_f32
    (7168, 6144, 8, False, False, 'f32'),
    # native-attention-fp8/n7168_k12288_m4096, native-attention-fp8/n7168_k12288_m64
    (7168, 12288, 4, False, False, 'bf16'),
    # mimo2/swa_producer_kvfp8_m64, mimo2/swa_producer_kvint8_m64 (and shared stems)
    (7424, 4096, 4, True, False, 'bf16'),
    # glmf2/mla_producer_m64
    (8192, 1536, 4, False, False, 'bf16'),
    # glm2/producer_m64, native-attention-fp8/n8192_k2048_m4096 (and shared stems)
    (8192, 2048, 4, False, False, 'bf16'),
    # native-attention-fp8/n8192_k4096_m4096, native-attention-fp8/n8192_k4096_m64
    (8192, 4096, 4, False, False, 'bf16'),
    # native-attention-fp8/n8192_k4096_m4096_f32, native-attention-fp8/n8192_k4096_m64_f32
    (8192, 4096, 4, False, False, 'f32'),
    # native-attention-fp8/n8192_k6144_m4096, native-attention-fp8/n8192_k6144_m64
    (8192, 6144, 8, False, False, 'bf16'),
    # native-attention-fp8/n8192_k8192_m4096, native-attention-fp8/n8192_k8192_m64
    (8192, 8192, 4, False, False, 'bf16'),
    # native-attention-fp8/n9216_k1536_m4096, native-attention-fp8/n9216_k1536_m64
    (9216, 1536, 4, False, False, 'bf16'),
    # glmf2/ffn_i6144_m64
    (12288, 4096, 4, False, False, 'bf16'),
    # glm2/ffn_i6144_m64, native-attention-fp8/n12288_k6144_m4096 (and shared stems)
    (12288, 6144, 8, False, False, 'bf16'),
    # glmf2/kda_m64
    (12576, 4096, 4, True, False, 'bf16'),
    # glmf2/kda_w8_f32_m64, glmf2/kda_w8_m64 (and shared stems)
    (12576, 4096, 8, True, True, 'bf16'),
    # mimo/full_producer_kvint8_m64, mimo/full_producer_m64 (and shared stems)
    (13568, 4096, 2, True, False, 'bf16'),
    # mimop2/full_producer_kvint8_m64, mimop2/full_producer_m64 (and shared stems)
    (13824, 6144, 8, True, False, 'bf16'),
    # qwen4/attn_producer_fp8_kv_fp8_m64, qwen4/attn_producer_fp8_m64 (and shared stems)
    (13952, 2560, 4, False, False, 'bf16'),
    # qwen38/attn_producer_fp8_kv_fp8_m64, qwen38/attn_producer_fp8_m64
    (14336, 5120, 4, False, False, 'bf16'),
    # mimo/swa_producer_kvfp8_m64, mimo/swa_producer_kvint8_m64 (and shared stems)
    (14848, 4096, 2, True, False, 'bf16'),
    # glmf/mla_producer_m64
    (16384, 1536, 2, False, False, 'bf16'),
    # glm/producer_m64, native-attention-fp8/n16384_k2048_m4096 (and shared stems)
    (16384, 2048, 4, False, False, 'bf16'),
    # mimo2/ffn_m64, mimof2/ffn_m64
    (16384, 4096, 4, True, False, 'bf16'),
    # qwen38/gdn_fp8_m64
    (16384, 5120, 4, False, False, 'bf16'),
    # mimop2/ffn_m64
    (16384, 6144, 8, True, False, 'bf16'),
    # qwen4/gdn_fp8_m64, qwen4/gdn_w8_m64
    (16480, 2560, 4, False, False, 'bf16'),
    # native-attention-fp8/n18432_k1536_m4096, native-attention-fp8/n18432_k1536_m64
    (18432, 1536, 4, False, False, 'bf16'),
    # glmf/ffn_i12288_m64
    (24576, 4096, 8, False, False, 'bf16'),
    # glm/ffn_i12288_m64, native-attention-fp8/n24576_k6144_m4096 (and shared stems)
    (24576, 6144, 8, False, False, 'bf16'),
    # glmf/kda_m64, glmf/kda_s16_m64
    (24896, 4096, 8, True, False, 'bf16'),
    # glmf/kda_w8_m64, glmf/kda_w8_s16_m64
    (24896, 4096, 8, True, True, 'bf16'),
    # mimop/full_producer_kvint8_m64, mimop/full_producer_m64 (and shared stems)
    (27648, 6144, 8, True, False, 'bf16'),
    # mimo/ffn_m64, mimof/ffn_m64
    (32768, 4096, 8, True, False, 'bf16'),
    # mimop/ffn_m64
    (32768, 6144, 8, True, False, 'bf16'),
    # qwen38/ffn_fp8_m64
    (34816, 5120, 4, False, False, 'bf16'),
    # mimo/head_fp8, mimof/head_fp8
    (152576, 4096, 8, True, False, 'f32'),
    # mimop/head_fp8
    (152576, 6144, 4, True, False, 'f32'),
    # glmf/head_block_fp8
    (154880, 4096, 8, False, False, 'f32'),
    # glmf/head_fp8
    (154880, 4096, 8, True, False, 'f32'),
    # qwen4/head_fp8
    (248320, 2560, 4, True, False, 'f32'),
    # Additional K-major target coverage retained from the original duel gate.
    (4096, 16384, 4, True, True, 'bf16'),
)


@pytest.mark.parametrize('variant', _EXPORTED_DECODE_VARIANTS,
    ids=[f'{n}x{k}-w{w}-{int(row)}-{int(km)}-{out}'
         for n, k, w, row, km, out in _EXPORTED_DECODE_VARIANTS])
def test_selected_wide_fp8_projection_row_offsets(variant):
    """Every distinct row must match its own thin launch at every live width."""
    import cutlass
    import torch
    from b12x.integration.cuteafd._fp8_weights import (
        Fp8Projection)

    n, k, warps, row_scales, kmajor, output = variant
    dtype = torch.bfloat16 if output == 'bf16' else torch.float32
    cute_dtype = cutlass.BFloat16 if output == 'bf16' else cutlass.Float32
    bits_dtype = torch.int16 if output == 'bf16' else torch.int32
    sentinel = _SENTINEL if output == 'bf16' else 0x7FFFFFFF

    def fresh(rows):
        tensor = torch.empty((rows, n), dtype=dtype, device='cuda')
        tensor.view(bits_dtype).fill_(sentinel)
        return tensor
    case_id = f'selected_wide_{n}x{k}_{warps}_{int(row_scales)}_{int(kmajor)}_{output}'
    proj = Fp8Projection(n, k, warps=warps, out_dtype=cute_dtype,
                         row_scales=row_scales, kmajor=kmajor, decode_rows=64)
    _check_shape(proj, 'plain')
    assert proj.gemv_wide is not None
    assert proj.gemv.native_scale == proj.gemv_wide.native_scale
    program = _compile(case_id, 'plain', n, k, proj, out_dtype=dtype)
    seed = 20_057 + n + k
    scale_kind = 'kmajor' if kmajor else 'row' if row_scales else 'block'
    w8, scale, _ = _weights(n, k, scale_kind, seed, dequant=False)
    generator = torch.Generator(device='cuda').manual_seed(seed + 3)
    x = torch.randn(64, k, generator=generator, device='cuda').bfloat16()
    reference = fresh(64)
    for offset in range(64):
        _launch(program, 'plain', x[offset:offset + 1], w8, scale, None,
                reference[offset:offset + 1], 1, 64)
    torch.cuda.synchronize()
    assert torch.isfinite(reference).all() and torch.count_nonzero(reference)
    for rows in _WIDTHS:
        out = fresh(rows + 1)
        _launch(program, 'plain', x, w8, scale, None, out, rows, 64)
        torch.cuda.synchronize()
        expected = reference[:rows].view(bits_dtype)
        assert torch.equal(out[:rows].view(bits_dtype), expected), (variant, rows, 'row offsets')
        assert (out[rows:].view(bits_dtype) == sentinel).all(), (variant, rows, 'tail')
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _launch(program, 'plain', x, w8, scale, None, out, rows, 64)
        out.view(bits_dtype).fill_(sentinel)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out[:rows].view(bits_dtype), expected), (variant, rows, 'graph replay')
        assert (out[rows:].view(bits_dtype) == sentinel).all(), (variant, rows, 'graph tail')


@pytest.mark.parametrize('output', ('bf16', 'f32'))
@pytest.mark.parametrize('case', [c for c in _CASES if c[1] == 'native'],
                         ids=[c[0] for c in _CASES if c[1] == 'native'])
def test_native_attention_fp8_projection(case, output):
    import cutlass
    import torch
    case_id, _, kind, n, k = case
    dtype = torch.bfloat16 if output == 'bf16' else torch.float32
    cute_dtype = cutlass.BFloat16 if output == 'bf16' else cutlass.Float32
    bits_dtype = torch.int16 if output == 'bf16' else torch.int32
    sentinel = 0x7FFF if output == 'bf16' else 0x7FFFFFFF
    proj = _build(kind, n, k, out_dtype=cute_dtype)
    _check_shape(proj, kind)
    program = _compile(case_id + '_' + output, kind, n, k, proj, out_dtype=dtype)
    seed = 31_027 + n + k
    w8, scale, dequant = _weights(n, k, 'block', seed, dequant=True)
    # Vocabulary heads are called in at most64-row microbatches by the engine.
    capacity = 64 if case_id == 'native_muse_head' else (4096 if case_id.startswith('native_hy4f_') else 2048)
    x, row0 = _rows(k, capacity, seed + 3)
    offsets = tuple(i for i in (0, 1, 17, 63, 64, 65, 127, 139, 511, 1023, 2047) if i < capacity)
    for offset in offsets:
        x[offset].copy_(row0)
    # Disable TF32 for the independent FP32 accumulation oracle, restoring it for other tests.
    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        reference = x.float() @ dequant.float().T
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_tf32
    out = torch.empty((capacity + 1, n), device='cuda', dtype=dtype)
    first = None
    row_counts = tuple(range(1, 65)) + (() if capacity == 64 else (128, capacity))
    for rows in row_counts:
        out.view(bits_dtype).fill_(sentinel)
        _launch(program, kind, x, w8, scale, None, out, rows, 64)
        torch.cuda.synchronize()
        expected = out[:rows].clone()
        assert torch.isfinite(expected).all() and torch.count_nonzero(expected)
        torch.testing.assert_close(expected.float(), reference[:rows], rtol=1e-2, atol=1e-2)
        if first is None:
            first = expected[0].clone()
        if rows <= 64:
            for offset in offsets:
                if offset < rows:
                    assert torch.equal(first.view(bits_dtype), expected[offset].view(bits_dtype)), (
                        case_id, output, rows, offset, 'decode row invariance')
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            _launch(program, kind, x, w8, scale, None, out, rows, 64)
        out.view(bits_dtype).fill_(sentinel)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out[:rows].view(bits_dtype), expected.view(bits_dtype)), (
            case_id, output, rows, 'poisoned graph replay')
        assert (out[rows:].view(bits_dtype) == sentinel).all(), (case_id, output, rows, 'tail')
