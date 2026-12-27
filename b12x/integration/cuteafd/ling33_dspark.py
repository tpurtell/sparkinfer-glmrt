"""Native AOT Ling-3.3-flash official ``dSpark`` drafter (``LingV3ForCausalLMDSparkMLA``) programs.

Pinned against upstream SGLang ``607ec2575359ded10e44387b74d92d24b9368f5f``
(``models/ling_v3_dspark.py``, ``speculative/dspark_components/dspark_config.py``,
``models/bailing_moe_v3.py``, ``models/dspark.py``) and the mounted checkpoint
``inclusionAI/Ling-3.3-flash-dspark`` @ ``75169994ab632375fed7c84011b090390ab04abc``
(1,204 tensors, 12,857,202,690 bytes / 11.974203 GiB native BF16 + F32 router bias):

* Target feature taps: zero-based post-residual pre-final-norm outputs of target CSA
  layers ``[55, 63, 71]`` concatenated in order ``[rows, 12288]`` -> biasless
  ``target_proj [4096, 12288]`` -> ``target_norm`` (RMSNorm, ``eps=1e-6``) ->
  projected into each of the 3 draft layers' MLA KV ring via ``kv_a_proj_with_mqa``
  + ``kv_a_layernorm`` + interleaved 3D ``video_rope`` M-RoPE (``mrope_section=(8,12,12)``,
  ``rope_theta=20_000_000``, BF16 once-rounded ``cos/sin * rope_mscale``).
* 3 draft layers (``L0..2``), all encoder-only SWA-2048 gated MLA
  (``AttentionType.ENCODER_ONLY``: non-causal within the 5-token block, every block
  row attends the last ``2048`` committed context keys before the block plus all 5
  block keys, ``softmax_scale = 192^-0.5``, head-wise ``bf16(sigmoid(f32(g_proj(x))))``
  gate on normed ``x``). Supports ring KV formats ``bf16``, ``fp8``, ``i8:bf16``,
  ``i8:i8`` (BMS ``i4m*`` and ``i4*`` refused fail-closed on windowed rings).
* Load-time absorption split of checkpoint BF16 ``kv_b_proj [16384, 512]`` into
  contiguous ``w_uk [H, 512, 128]`` and ``w_uv [H, 128, 512]`` (zero weight
  expansion; exact byte-preserving split matching BF16 checkpoint storage).
* Draft MoE on all 3 layers (``first_k_dense_replace=0``, ``E=128``, ``top_k=4``,
  ``I=1280``, 1 unscaled shared expert ``I=1280``, ``swiglu_limit=0`` -> NO clamp on
  routed or shared experts). Routing: FP32 dot product -> FP32 sigmoid -> add F32
  ``expert_bias`` ONLY for selection -> rank 8 groups of 16 by sum of top-2 adjusted
  scores -> retain top 4 groups -> select top 4 adjusted experts globally ->
  ``original_sigmoid / (sum_FP32 + 1e-20) * 2.5`` + unscaled shared expert.
* Final norm (``final_layernorm``, RMSNorm ``eps=1e-6``) -> shared target ``lm_head``
  -> vanilla rank-256 Markov greedy chain (``markov_w1 [157184, 256]``,
  ``markov_w2 [157184, 256]``) + Markov confidence head (``proj.weight [1, 4352]``,
  ``proj.bias [1]``, evaluated on post-``final_layernorm`` hidden concatenated with
  ``markov_w1[prev]``).
* Strict 64-bit ``Int64`` addressing on every pool-scaled, expert-scaled, and
  vocab-scaled offset; zero baked SM/L2 assumptions; zero live request counts in
  compile keys; strict bitwise ``spec == decode`` batch invariance across ``1..=128``
  rows and ``*_live`` twins.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
import math
import numbers
import struct

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
import torch

from b12x._lib.intrinsics import (
    cvt_f32x4_to_e4m3x4,
    div_rn_f32,
    fabs_f32,
    fmax_f32,
    ld_global_v4_u32,
    pack_f32x2_to_bfloat2,
    shared_ptr_to_u32,
    st_global_v4_u32,
)
from b12x.attention._shared.kv_int_quant import (
    MlaRecordLayout,
    canonical_mla_kv_cache,
    mla_kv_cache_tag,
    parse_mla_kv_cache,
    store_mla_int_latent_group64,
    store_mla_rope_and_pad,
)
from b12x.attention.dense_mla._forward import DenseMlaForwardKernel
from b12x.attention.dense_mla._layout import choose_layout
from b12x.attention.dense_mla._merge import DenseMlaMergeKernel
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo, _ld_cached, _ld_stream

from ._common import AotProgram, Operand, Scalar, compile_program
from ._glm_kernels import (
    BatchedBf16Gemm,
    _bf16,
    _block_sum,
    _fp8_scale,
    _reduction_storage,
    _rsqrt,
    _warp_max,
    _warp_sum,
    glm_projection,
)
from ._glmf_kernels import _sigmoid
from ._live_rows import exit_thread, load_live_rows, with_live_rows
from .kimi_mla import _LiveDenseMlaForwardKernel, _LiveDenseMlaMergeKernel
from .ling3_mla import _bf16_cos_sin, _video_mrope_position
from .pointwise import HeadGate

__all__ = [
    "LING33_DSPARK",
    "LING33_DSPARK_KV_FORMATS",
    "LING33_DSPARK_TARGET_LAYERS",
    "LING33_DSPARK_TP2",
    "Ling33DsparkGeometry",
    "compute_ling33_dspark_inv_freq",
    "compile_ling33_dspark_add_rmsnorm_aot",
    "compile_ling33_dspark_attn_aot",
    "compile_ling33_dspark_attn_output_aot",
    "compile_ling33_dspark_attn_producer_aot",
    "compile_ling33_dspark_confidence_aot",
    "compile_ling33_dspark_context_kv_aot",
    "compile_ling33_dspark_markov_greedy_aot",
    "compile_ling33_dspark_moe_aot",
    "compile_ling33_dspark_moe_grouped_aot",
    "compile_ling33_dspark_router_aot",
    "compile_ling33_dspark_shared_ffn_aot",
    "compile_ling33_dspark_target_fuse_aot",
    "ling33_dspark_attention_layout",
    "ling33_dspark_context_kv_scratch_bytes",
    "ling33_dspark_markov_scratch_bytes",
    "ling33_dspark_moe_scratch_bytes",
    "ling33_dspark_output_scratch_bytes",
    "ling33_dspark_producer_scratch_bytes",
    "ling33_dspark_program_inventory",
    "ling33_dspark_router_scratch_bytes",
    "ling33_dspark_shared_ffn_scratch_bytes",
    "ling33_dspark_target_fuse_scratch_bytes",
    "pack_ling33_dspark_gate_up_bf16",
    "pack_ling33_dspark_kv_b_bf16",
    "pack_ling33_dspark_qkv_a_bf16",
]

LING33_DSPARK_KV_FORMATS = ("bf16", "fp8", "i8:bf16", "i8:i8")
LING33_DSPARK_TARGET_LAYERS = (55, 63, 71)
_MARKOV_VOCAB_CHUNK = 512  # 157184 / 512 == 307 exact


def _check_live_rows(live_rows: object) -> None:
    if not isinstance(live_rows, bool):
        raise ValueError(f"live_rows must be a boolean, got {live_rows!r}")


def _align(n: int) -> int:
    return (int(n) + 1023) // 1024 * 1024


@cute.jit
def _offset(n: Int64) -> Int64:
    return (n + Int64(1023)) // Int64(1024) * Int64(1024)


def _validate_non_negative_int(value: object, *, name: str, prog: str, upper: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{prog} {name} must be an int, got {value!r}")
    if value < 0 or (upper is not None and value > upper):
        bound = f"0..{upper}" if upper is not None else ">= 0"
        raise ValueError(f"{prog} {name} must be {bound}, got {value}")
    return value


def _validate_positive_f32(value: object, *, name: str, prog: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{prog} {name} must be a finite positive float, got {value!r}")
    v = float(value)
    if not math.isfinite(v) or v <= 0.0:
        raise ValueError(f"{prog} {name} must be finite and > 0.0, got {value!r}")
    try:
        v32 = struct.unpack("<f", struct.pack("<f", v))[0]
    except OverflowError as exc:
        raise ValueError(f"{prog} {name} overflows float32, got {value!r}") from exc
    if not math.isfinite(v32) or v32 <= 0.0:
        raise ValueError(f"{prog} {name} must be finite and > 0.0 in float32, got {value!r}")
    return v32


def _make_rows_validator(prog: str, *, max_rows: int | None = None) -> Callable[[Sequence[object]], None]:
    def _validate(scalars: Sequence[object]) -> None:
        if len(scalars) != 1:
            raise ValueError(f"{prog} expects 1 scalar (rows), got {len(scalars)}")
        _validate_non_negative_int(scalars[0], name="rows", prog=prog, upper=max_rows)

    return _validate


def _make_rows_mscale_validator(prog: str, *, max_rows: int | None = None) -> Callable[[Sequence[object]], None]:
    def _validate(scalars: Sequence[object]) -> None:
        if len(scalars) != 2:
            raise ValueError(f"{prog} expects 2 scalars (rows, rope_mscale), got {len(scalars)}")
        _validate_non_negative_int(scalars[0], name="rows", prog=prog, upper=max_rows)
        _validate_positive_f32(scalars[1], name="rope_mscale", prog=prog)

    return _validate


def _validate_add_rmsnorm_scalars(scalars: Sequence[object]) -> None:
    if len(scalars) != 2:
        raise ValueError(f"ling33_dspark_add_rmsnorm expects 2 scalars (rows, deltas), got {len(scalars)}")
    _validate_non_negative_int(scalars[0], name="rows", prog="ling33_dspark_add_rmsnorm")
    _validate_non_negative_int(scalars[1], name="deltas", prog="ling33_dspark_add_rmsnorm", upper=2)


def _make_sequences_validator(prog: str, *, max_sequences: int) -> Callable[[Sequence[object]], None]:
    def _validate(scalars: Sequence[object]) -> None:
        if len(scalars) != 1:
            raise ValueError(f"{prog} expects 1 scalar (sequences), got {len(scalars)}")
        _validate_non_negative_int(scalars[0], name="sequences", prog=prog, upper=max_sequences)

    return _validate


_ROPE_MSCALE_SCALAR = Scalar(
    "rope_mscale",
    "float32",
    "RoPE cos/sin attention_scaling (finite > 0.0; 1.0 for native 1M default RoPE)",
)


@dataclass(frozen=True)
class Ling33DsparkGeometry:
    """Static geometry of ``inclusionAI/Ling-3.3-flash-dspark`` (``LingV3ForCausalLMDSparkMLA``)."""

    name: str = "ling33_dspark"
    hidden: int = 4096
    num_layers: int = 3
    target_layers: tuple[int, ...] = LING33_DSPARK_TARGET_LAYERS
    heads: int = 64
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512
    qk_nope_dim: int = 128
    qk_rope_dim: int = 64
    v_head_dim: int = 128
    window_size: int = 2048
    page_rows: int = 64
    block_size: int = 5
    mask_token_id: int = 156894
    vocab_size: int = 157184
    num_experts: int = 128
    top_k: int = 4
    n_group: int = 8
    topk_group: int = 4
    moe_inter: int = 1280
    shared_inter: int = 1280
    routed_scaling: float = 2.5
    markov_rank: int = 256
    norm_eps: float = 1.0e-6
    rope_theta: float = 20_000_000.0
    mrope_section: tuple[int, int, int] = (8, 12, 12)
    kv_cache: str = "fp8"

    def __post_init__(self) -> None:
        if not isinstance(self.kv_cache, str):
            raise ValueError(f"Ling-3.3 dSpark kv_cache must be a string, got {self.kv_cache!r}")
        if "i4" in self.kv_cache:
            raise ValueError(
                f"Ling-3.3 dSpark SWA-2048 ring does not support 4-bit/BMS KV format {self.kv_cache!r}; "
                f"supported formats are {LING33_DSPARK_KV_FORMATS}"
            )
        if self.kv_cache not in ("bf16", "fp8"):
            try:
                canon = canonical_mla_kv_cache(self.kv_cache, latent_dim=512, rope_dim=64)
            except ValueError as exc:
                raise ValueError(
                    f"Ling-3.3 dSpark kv_cache must be one of {LING33_DSPARK_KV_FORMATS}; {exc}"
                ) from exc
            if canon not in LING33_DSPARK_KV_FORMATS:
                raise ValueError(
                    f"Ling-3.3 dSpark kv_cache must be one of {LING33_DSPARK_KV_FORMATS}, got {canon!r}"
                )
            object.__setattr__(self, "kv_cache", canon)
        if self.heads not in (32, 64):
            raise ValueError(f"Ling-3.3 dSpark heads must be 64 or 32, got {self.heads!r}")
        if (
            self.hidden,
            self.num_layers,
            self.target_layers,
            self.q_lora_rank,
            self.kv_lora_rank,
            self.qk_nope_dim,
            self.qk_rope_dim,
            self.v_head_dim,
            self.window_size,
            self.page_rows,
            self.block_size,
            self.mask_token_id,
            self.vocab_size,
            self.num_experts,
            self.top_k,
            self.n_group,
            self.topk_group,
            self.moe_inter,
            self.shared_inter,
            self.markov_rank,
        ) != (
            4096,
            3,
            (55, 63, 71),
            1536,
            512,
            128,
            64,
            128,
            2048,
            64,
            5,
            156894,
            157184,
            128,
            4,
            8,
            4,
            1280,
            1280,
            256,
        ):
            raise ValueError("unsupported Ling-3.3 dSpark geometry")
        if not math.isfinite(self.norm_eps) or self.norm_eps <= 0.0:
            raise ValueError("Ling-3.3 dSpark norm_eps must be finite and positive")
        if not math.isfinite(self.routed_scaling) or self.routed_scaling <= 0.0:
            raise ValueError("Ling-3.3 dSpark routed_scaling must be finite and positive")
        if not math.isfinite(self.rope_theta) or self.rope_theta <= 1.0:
            raise ValueError("Ling-3.3 dSpark rope_theta must be finite and > 1.0")
        sec = self.mrope_section
        if (
            not isinstance(sec, tuple)
            or len(sec) != 3
            or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in sec)
            or sum(sec) != self.qk_rope_dim // 2
            or sec[1] != sec[2]
        ):
            raise ValueError(
                f"Ling-3.3 dSpark mrope_section must be (t, h, w) with h == w and sum == 32, got {sec!r}"
            )

    @property
    def num_taps(self) -> int:
        return len(self.target_layers)

    @property
    def target_concat_dim(self) -> int:
        return self.num_taps * self.hidden

    @property
    def qkv_a_width(self) -> int:
        return self.q_lora_rank + self.kv_lora_rank + self.qk_rope_dim  # 2112

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_dim + self.qk_rope_dim  # 192

    @property
    def latent_dim(self) -> int:
        return self.kv_lora_rank + self.qk_rope_dim  # 576

    @property
    def softmax_scale(self) -> float:
        return self.qk_head_dim ** -0.5

    @property
    def confidence_dim(self) -> int:
        return self.hidden + self.markov_rank  # 4352

    @property
    def kv_layout(self) -> MlaRecordLayout:
        return parse_mla_kv_cache(self.kv_cache, latent_dim=self.kv_lora_rank, rope_dim=self.qk_rope_dim)

    @property
    def kv_cache_tag(self) -> str:
        return mla_kv_cache_tag(self.kv_cache, rope_dim=self.qk_rope_dim)

    @property
    def record_bytes(self) -> int:
        return self.kv_layout.record_bytes

    @property
    def page_stride_bytes(self) -> int:
        return self.page_rows * self.record_bytes

    @property
    def ring_rows_per_slot(self) -> int:
        """Exact page-aligned SWA-2048 ring rows per slot: ceil_64(2048 + 5) = 2112 (33 pages)."""
        return (self.window_size + self.block_size + self.page_rows - 1) // self.page_rows * self.page_rows

    @property
    def ring_pages_per_slot(self) -> int:
        return self.ring_rows_per_slot // self.page_rows


LING33_DSPARK = Ling33DsparkGeometry()
LING33_DSPARK_TP2 = replace(LING33_DSPARK, name="ling33_dspark_tp2", heads=32)


def _check_geom(g: Ling33DsparkGeometry) -> None:
    if not isinstance(g, Ling33DsparkGeometry):
        raise ValueError(f"Ling-3.3 dSpark programs require Ling33DsparkGeometry, got {type(g).__name__}")


def _kv_cache_operand(g: Ling33DsparkGeometry, direction: str = "in") -> Operand:
    if g.kv_cache == "bf16":
        return Operand("kv_cache", torch.bfloat16, "[pages,64,576]", direction)
    return Operand("kv_cache", torch.uint8, f"[pages,64,{g.record_bytes}]", direction)


# ---------------------------------------------------------------------------
# Load-Time Weight Packers & Rotary Table (Zero Expansion)
# ---------------------------------------------------------------------------


def compute_ling33_dspark_inv_freq(
    *, rope_theta: float = 20_000_000.0, rope_dim: int = 64, device: torch.device | str = "cpu"
) -> torch.Tensor:
    """FP32 inverse frequencies matching ``modeling_bailing_moe_v3_3.py:59``."""
    if rope_dim <= 0 or rope_dim % 2 != 0:
        raise ValueError(f"rope_dim must be positive and even, got {rope_dim}")
    exponents = torch.arange(0, rope_dim, 2, dtype=torch.int64, device=device).float() / float(rope_dim)
    return 1.0 / (float(rope_theta) ** exponents)


def pack_ling33_dspark_qkv_a_bf16(
    q_a_weight: torch.Tensor,
    kv_a_weight: torch.Tensor,
) -> torch.Tensor:
    """Concatenate checkpoint BF16 ``q_a_proj [1536, 4096]`` and ``kv_a_proj_with_mqa [576, 4096]``
    into ``w_qkv_a [2112, 4096]`` (exact byte count preserved; matches SGLang ``ling_v3_dspark.py:303``).
    """
    if tuple(q_a_weight.shape) != (1536, 4096) or tuple(kv_a_weight.shape) != (576, 4096):
        raise ValueError(
            f"expected q_a [1536,4096] and kv_a [576,4096], got {tuple(q_a_weight.shape)} and {tuple(kv_a_weight.shape)}"
        )
    if q_a_weight.dtype != torch.bfloat16 or kv_a_weight.dtype != torch.bfloat16:
        raise ValueError(f"expected BF16 weights, got {q_a_weight.dtype} and {kv_a_weight.dtype}")
    return torch.cat((q_a_weight, kv_a_weight), dim=0).contiguous()


def pack_ling33_dspark_kv_b_bf16(
    kv_b_weight: torch.Tensor,
    *,
    heads: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split checkpoint BF16 ``kv_b_proj [heads*256, 512]`` into absorbed TN GEMM weights
    ``w_uk [heads, 512, 128]`` and ``w_uv [heads, 128, 512]`` (zero expansion, exact byte total).

    Algebraic contract matching SGLang ``ling_v3_dspark.py:382-388``:
      * ``kv_b_proj`` computes ``y = latent @ kv_b_weight.T``, so ``W_k = kv_b[:, :128, :]`` has
        shape ``[H, 128, 512]`` and ``W_v = kv_b[:, 128:, :]`` has shape ``[H, 128, 512]``.
      * ``q_absorbed[r, h, c] = sum_d q_nope[r, h, d] * W_k[h, d, c] = (q_nope[r, h] @ w_uk[h].T)[c]``
        with ``w_uk = W_k.transpose(1, 2).contiguous()`` (``[H, N=512, K=128]``).
      * ``uv[r, h, d] = sum_c attn[r, h, c] * W_v[h, d, c] = (attn[r, h] @ w_uv[h].T)[d]``
        with ``w_uv = W_v.contiguous()`` (``[H, N=128, K=512]``).
    """
    if heads not in (32, 64):
        raise ValueError(f"heads must be 32 or 64, got {heads!r}")
    if tuple(kv_b_weight.shape) != (heads * 256, 512):
        raise ValueError(f"expected kv_b_weight [{heads * 256}, 512], got {tuple(kv_b_weight.shape)}")
    if kv_b_weight.dtype != torch.bfloat16:
        raise ValueError(f"expected BF16 kv_b_weight, got {kv_b_weight.dtype}")
    view = kv_b_weight.reshape(heads, 256, 512)
    w_uk = view[:, :128, :].transpose(1, 2).contiguous()
    w_uv = view[:, 128:, :].contiguous()
    return w_uk, w_uv


def pack_ling33_dspark_gate_up_bf16(
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
) -> torch.Tensor:
    """Stack BF16 ``gate_proj [..., 1280, 4096]`` and ``up_proj [..., 1280, 4096]`` along the
    output dimension into ``[..., 2560, 4096]`` (supports both shared ``[1280, 4096]`` and
    stacked routed experts ``[128, 1280, 4096]``).
    """
    if gate_weight.shape != up_weight.shape or gate_weight.ndim not in (2, 3):
        raise ValueError(f"expected matching 2D/3D gate/up weights, got {tuple(gate_weight.shape)} and {tuple(up_weight.shape)}")
    if gate_weight.shape[-2:] != (1280, 4096):
        raise ValueError(f"expected trailing shape (1280, 4096), got {tuple(gate_weight.shape[-2:])}")
    if gate_weight.dtype != torch.bfloat16 or up_weight.dtype != torch.bfloat16:
        raise ValueError(f"expected BF16 weights, got {gate_weight.dtype} and {up_weight.dtype}")
    return torch.cat((gate_weight, up_weight), dim=-2).contiguous()


# ---------------------------------------------------------------------------
# Scratch Sizing & Attention Layout Helpers
# ---------------------------------------------------------------------------


def ling33_dspark_target_fuse_scratch_bytes(g: Ling33DsparkGeometry, rows: int) -> int:
    _check_geom(g)
    return _align(int(rows) * g.hidden * 2)


def ling33_dspark_context_kv_scratch_bytes(g: Ling33DsparkGeometry, rows: int) -> int:
    _check_geom(g)
    return _align(int(rows) * g.latent_dim * 2)


def ling33_dspark_producer_scratch_bytes(g: Ling33DsparkGeometry, rows: int) -> int:
    _check_geom(g)
    return _align(int(rows) * g.qkv_a_width * 2) + _align(int(rows) * g.heads * g.qk_head_dim * 2)


def ling33_dspark_output_scratch_bytes(g: Ling33DsparkGeometry, rows: int) -> int:
    _check_geom(g)
    return _align(int(rows) * g.heads * g.v_head_dim * 2)


def ling33_dspark_router_scratch_bytes(g: Ling33DsparkGeometry, rows: int) -> int:
    _check_geom(g)
    return _align(int(rows) * g.num_experts * 4)


def ling33_dspark_moe_scratch_bytes(g: Ling33DsparkGeometry, rows: int) -> int:
    _check_geom(g)
    return _align(int(rows) * g.top_k * g.moe_inter * 2)


def ling33_dspark_shared_ffn_scratch_bytes(g: Ling33DsparkGeometry, rows: int) -> int:
    _check_geom(g)
    return _align(int(rows) * 2 * g.shared_inter * 2) + _align(int(rows) * g.shared_inter * 2)


def ling33_dspark_markov_scratch_bytes(g: Ling33DsparkGeometry, sequences: int) -> int:
    _check_geom(g)
    chunks = g.vocab_size // _MARKOV_VOCAB_CHUNK
    return _align(int(sequences) * chunks * 4) + _align(int(sequences) * chunks * 4)


def ling33_dspark_dense_mla_layout(g: Ling33DsparkGeometry, rows: int):
    return choose_layout(
        mode="verify",
        fp8=False,
        qk_dim=576,
        value_dim=512,
        single_request=True,
        windowed=True,
        query_rows=rows,
    )


def ling33_dspark_attention_layout(
    g: Ling33DsparkGeometry,
    rows: int,
    *,
    max_context: int = 4096,
) -> dict:
    _check_geom(g)
    if isinstance(rows, bool) or not isinstance(rows, int) or rows <= 0:
        raise ValueError(f"Ling-3.3 dSpark rows must be positive int, got {rows!r}")
    if isinstance(max_context, bool) or not isinstance(max_context, int) or not 1 <= max_context <= 1048576:
        raise ValueError(f"Ling-3.3 dSpark max_context must be in 1..1048576, got {max_context!r}")
    smem = ling33_dspark_dense_mla_layout(g, rows)
    chunk = smem.candidates_per_chunk
    chunks_total = (max_context + chunk - 1) // chunk
    splits = min(16, chunks_total)
    chunks = (chunks_total + splits - 1) // splits
    part = _align(rows * g.heads * splits * 512 * 2) if splits > 1 else 0
    lse = _align(rows * g.heads * splits * 4) if splits > 1 else 0
    return dict(
        num_splits=splits,
        chunks_per_split=chunks,
        partial_output_bytes=part,
        partial_lse_bytes=lse,
        scratch_bytes=part + lse,
    )


# ---------------------------------------------------------------------------
# Fused Residual Add + RMSNorm (H=4096, eps=1e-6, norm_round="f32")
# ---------------------------------------------------------------------------


class _Ling33DraftAddRmsNorm:
    """``residual += delta0 (+ delta1)`` (``deltas in {0, 1, 2}``), then
    ``out = (residual * inv_rms * weight).to(bf16)`` (matching SGLang ``RMSNorm``
    and ``ling3_mla.py`` ``norm_round='f32'``).
    """

    threads = 256

    def __init__(self, width: int = 4096, eps: float = 1.0e-6):
        self.width = int(width)
        self.eps = float(eps)
        if self.width % (8 * self.threads):
            raise ValueError("RMSNorm width must be a multiple of 8 * CTA width (2048)")
        self.vectors = self.width // (8 * self.threads)
        self.warps = self.threads // 32

    @cute.jit
    def _load(self, address: Int64, values: cute.Tensor, cached: cutlass.Constexpr):
        tidx = Int64(cute.arch.thread_idx()[0])
        for j in cutlass.range_constexpr(self.vectors):
            at = address + (Int64(j * self.threads) + tidx) * Int64(16)
            words = _ld_cached(at) if cutlass.const_expr(cached) else ld_global_v4_u32(at)
            for i in cutlass.range_constexpr(4):
                values[8 * j + 2 * i] = _bf16_lo(words[i])
                values[8 * j + 2 * i + 1] = _bf16_hi(words[i])

    @cute.jit
    def _store(self, address: Int64, values: cute.Tensor):
        tidx = Int64(cute.arch.thread_idx()[0])
        for j in cutlass.range_constexpr(self.vectors):
            at = address + (Int64(j * self.threads) + tidx) * Int64(16)
            st_global_v4_u32(
                at,
                pack_f32x2_to_bfloat2(values[8 * j], values[8 * j + 1]),
                pack_f32x2_to_bfloat2(values[8 * j + 2], values[8 * j + 3]),
                pack_f32x2_to_bfloat2(values[8 * j + 4], values[8 * j + 5]),
                pack_f32x2_to_bfloat2(values[8 * j + 6], values[8 * j + 7]),
            )

    @cute.jit
    def _launch(
        self,
        residual: cute.Pointer,
        delta0: cute.Pointer,
        delta1: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        deltas: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            if cutlass.const_expr(live_rows_ptr is None):
                self.kernel(residual, delta0, delta1, weight, out, deltas).launch(
                    grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream
                )
            else:
                self.kernel(residual, delta0, delta1, weight, out, deltas, rows, live_rows_ptr).launch(
                    grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream
                )

    @cute.jit
    def __call__(
        self,
        residual: cute.Pointer,
        delta0: cute.Pointer,
        delta1: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        deltas: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(residual, delta0, delta1, weight, out, rows, deltas, stream)

    @cute.kernel
    def kernel(
        self,
        residual: cute.Pointer,
        delta0: cute.Pointer,
        delta1: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        deltas: Int32,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int64(cute.arch.block_idx()[0]) >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        row = Int64(cute.arch.block_idx()[0]) * Int64(self.width * 2)
        storage = utils.SmemAllocator().allocate(_reduction_storage(1, self.warps))
        sums = storage.sums.get_tensor(cute.make_layout((1, self.warps), stride=(self.warps, 1)))
        count = 8 * self.vectors
        values = cute.make_rmem_tensor(cute.make_layout((count,), stride=(1,)), Float32)
        self._load(Int64(residual.toint()) + row, values, False)
        if deltas > Int32(0):
            add = cute.make_rmem_tensor(cute.make_layout((count,), stride=(1,)), Float32)
            self._load(Int64(delta0.toint()) + row, add, True)
            if deltas > Int32(1):
                other = cute.make_rmem_tensor(cute.make_layout((count,), stride=(1,)), Float32)
                self._load(Int64(delta1.toint()) + row, other, True)
                for k in cutlass.range_constexpr(count):
                    add[k] = _bf16(add[k] + other[k])
            for k in cutlass.range_constexpr(count):
                values[k] = _bf16(values[k] + add[k])
            self._store(Int64(residual.toint()) + row, values)
        square = Float32(0.0)
        for k in cutlass.range_constexpr(count):
            square = square + values[k] * values[k]
        total = _block_sum(square, sums, Int32(0), self.warps)
        inv = _rsqrt(total / Float32(float(self.width)) + Float32(self.eps))
        w = cute.make_rmem_tensor(cute.make_layout((count,), stride=(1,)), Float32)
        self._load(Int64(weight.toint()), w, True)
        for k in cutlass.range_constexpr(count):
            values[k] = values[k] * inv * w[k]
        self._store(Int64(out.toint()) + row, values)


class _Ling33DraftAddRmsNormLive:
    def __init__(self, inner: _Ling33DraftAddRmsNorm):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        residual: cute.Pointer,
        delta0: cute.Pointer,
        delta1: cute.Pointer,
        weight: cute.Pointer,
        out: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        deltas: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(residual, delta0, delta1, weight, out, rows, deltas, stream, live_rows_ptr=live_rows_ptr)


# ---------------------------------------------------------------------------
# Stage A: Target Tap Fusion (target_proj -> target_norm) & Context KV Pack
# ---------------------------------------------------------------------------


class _Ling33DraftTargetFuse:
    """``context = target_norm(target_proj(concat([L55, L63, L71])))``."""

    def __init__(self, g: Ling33DsparkGeometry):
        self.g = g
        self.proj = glm_projection(g.hidden, g.target_concat_dim)
        self.norm = _Ling33DraftAddRmsNorm(g.hidden, g.norm_eps)

    @cute.jit
    def _launch(
        self,
        taps: cute.Pointer,
        w_target_proj: cute.Pointer,
        target_norm_w: cute.Pointer,
        context: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            projected = cute.recast_ptr(scratch, dtype=BFloat16)
            self.proj(taps, w_target_proj, projected, rows, stream, live_rows_ptr=live_rows_ptr)
            self.norm._launch(
                projected, projected, projected, target_norm_w, context,
                rows, Int32(0), stream, live_rows_ptr=live_rows_ptr,
            )

    @cute.jit
    def __call__(
        self,
        taps: cute.Pointer,
        w_target_proj: cute.Pointer,
        target_norm_w: cute.Pointer,
        context: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(taps, w_target_proj, target_norm_w, context, scratch, rows, stream)


class _Ling33DraftTargetFuseLive:
    def __init__(self, inner: _Ling33DraftTargetFuse):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        taps: cute.Pointer,
        w_target_proj: cute.Pointer,
        target_norm_w: cute.Pointer,
        context: cute.Pointer,
        scratch: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            taps, w_target_proj, target_norm_w, context, scratch, rows, stream, live_rows_ptr=live_rows_ptr
        )


class _Ling33DraftKvPack:
    """Pack ``kv_a [rows, stride]`` starting at ``kv_offset`` into the layer's MLA KV ring
    with RMSNorm on ``c_kv [512]`` and 3D ``video_rope`` interleaved M-RoPE on ``k_rope [64]``.

    When ``has_q_norm=True`` (block producer), also RMSNorms ``q_a [1536]`` at offset 0 into
    ``q_resid [rows, 1536]``. Uses strict 64-bit ``Int64`` pool-scaled slot offsets.
    """

    def __init__(self, g: Ling33DsparkGeometry, *, has_q_norm: bool):
        self.g = g
        self.has_q_norm = bool(has_q_norm)
        self.kv_layout = g.kv_layout
        self.q_rank = int(g.q_lora_rank) if self.has_q_norm else 0
        self.q_iters = self.q_rank // 256
        self.in_stride = int(g.qkv_a_width) if self.has_q_norm else int(g.latent_dim)
        self.record_bytes = int(g.record_bytes)

    @cute.jit
    def _launch(
        self,
        kv_in: cute.Pointer,
        q_norm: cute.Pointer,
        kv_norm: cute.Pointer,
        slots: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        q_resid: cute.Pointer,
        cache: cute.Pointer,
        rows: Int32,
        rope_mscale: Float32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            if cutlass.const_expr(live_rows_ptr is None):
                self.kernel(
                    kv_in, q_norm, kv_norm, slots, positions, inv_freq, q_resid, cache, rope_mscale
                ).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)
            else:
                self.kernel(
                    kv_in, q_norm, kv_norm, slots, positions, inv_freq, q_resid, cache, rope_mscale,
                    rows, live_rows_ptr,
                ).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        kv_in: cute.Pointer,
        q_norm: cute.Pointer,
        kv_norm: cute.Pointer,
        slots: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        q_resid: cute.Pointer,
        cache: cute.Pointer,
        rope_mscale: Float32,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(cute.arch.block_idx()[0]) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        row = Int64(cute.arch.block_idx()[0])
        tid = Int32(cute.arch.thread_idx()[0])
        in_base = row * Int64(self.in_stride)
        storage = utils.SmemAllocator().allocate(_reduction_storage(2, 8))
        sums = storage.sums.get_tensor(cute.make_layout((2, 8), stride=(8, 1)))

        if cutlass.const_expr(self.has_q_norm):
            q = cute.make_rmem_tensor((self.q_iters,), Float32)
            qs = Float32(0.0)
            for j in cutlass.range_constexpr(self.q_iters):
                d = Int64(j * 256) + Int64(tid)
                q[j] = Float32(kv_in[in_base + d])
                qs = qs + q[j] * q[j]
            qi = _rsqrt(_block_sum(qs, sums, Int32(0), 8) / Float32(float(self.q_rank)) + Float32(self.g.norm_eps))
            for j in cutlass.range_constexpr(self.q_iters):
                d = Int64(j * 256) + Int64(tid)
                q_resid[row * Int64(self.q_rank) + d] = (q[j] * qi * Float32(q_norm[d])).to(BFloat16)

        kv = cute.make_rmem_tensor((2,), Float32)
        ks = Float32(0.0)
        for j in cutlass.range_constexpr(2):
            d = Int64(j * 256) + Int64(tid)
            kv[j] = Float32(kv_in[in_base + Int64(self.q_rank) + d])
            ks = ks + kv[j] * kv[j]
        ki = _rsqrt(_block_sum(ks, sums, Int32(1), 8) / Float32(512.0) + Float32(self.g.norm_eps))

        slot = Int64(slots[row])
        if slot >= Int64(0):
            record = Int64(cache.toint()) + slot * Int64(self.record_bytes)
            if cutlass.const_expr(self.kv_layout.content_fmt == "bf16"):
                rec = cute.make_ptr(BFloat16, record, cute.AddressSpace.gmem, assumed_align=16)
                for j in cutlass.range_constexpr(2):
                    d = Int64(j * 256) + Int64(tid)
                    rec[d] = (kv[j] * ki * Float32(kv_norm[d])).to(BFloat16)
                if tid < Int32(32):
                    pair = Int64(tid)
                    angle = _video_mrope_position(
                        positions, row, pair, self.g.mrope_section[1], self.g.mrope_section[2]
                    ) * Float32(inv_freq[pair])
                    c, s = _bf16_cos_sin(angle, rope_mscale)
                    x0 = Float32(kv_in[in_base + Int64(self.q_rank + 512) + pair * Int64(2)])
                    x1 = Float32(kv_in[in_base + Int64(self.q_rank + 512) + pair * Int64(2) + Int64(1)])
                    rec[Int64(512) + pair * Int64(2)] = (x0 * c - x1 * s).to(BFloat16)
                    rec[Int64(512) + pair * Int64(2) + Int64(1)] = (x1 * c + x0 * s).to(BFloat16)
            elif cutlass.const_expr(self.kv_layout.content_fmt == "fp8"):
                if tid < Int32(128):
                    normalized = cute.make_rmem_tensor((4,), Float32)
                    local = Float32(0.0)
                    for j in cutlass.range_constexpr(4):
                        d = Int64(4) * Int64(tid) + Int64(j)
                        value = Float32(kv_in[in_base + Int64(self.q_rank) + d])
                        normalized[j] = _bf16(value * ki * Float32(kv_norm[d]))
                        local = fmax_f32(local, fabs_f32(normalized[j]))
                    scale = _fp8_scale(_warp_max(local))
                    words = cute.make_ptr(Uint32, record, cute.AddressSpace.gmem, assumed_align=4)
                    words[tid] = cvt_f32x4_to_e4m3x4(
                        div_rn_f32(normalized[0], scale), div_rn_f32(normalized[1], scale),
                        div_rn_f32(normalized[2], scale), div_rn_f32(normalized[3], scale),
                    )
                    if tid % Int32(32) == Int32(0):
                        scales = cute.make_ptr(Float32, record + Int64(512), cute.AddressSpace.gmem, assumed_align=4)
                        scales[tid // Int32(32)] = scale
                if tid < Int32(32):
                    pair = Int64(tid)
                    angle = _video_mrope_position(
                        positions, row, pair, self.g.mrope_section[1], self.g.mrope_section[2]
                    ) * Float32(inv_freq[pair])
                    c, s = _bf16_cos_sin(angle, rope_mscale)
                    x0 = Float32(kv_in[in_base + Int64(self.q_rank + 512) + pair * Int64(2)])
                    x1 = Float32(kv_in[in_base + Int64(self.q_rank + 512) + pair * Int64(2) + Int64(1)])
                    tail = cute.make_ptr(BFloat16, record + Int64(528), cute.AddressSpace.gmem, assumed_align=2)
                    tail[pair * Int64(2)] = (x0 * c - x1 * s).to(BFloat16)
                    tail[pair * Int64(2) + Int64(1)] = (x1 * c + x0 * s).to(BFloat16)
            else:
                warp_id = tid >> Int32(5)
                lane = tid & Int32(31)
                d0 = warp_id.to(Int64) * Int64(64) + lane.to(Int64) * Int64(2)
                d1 = d0 + Int64(1)
                v0 = _bf16(Float32(kv_in[in_base + Int64(self.q_rank) + d0]) * ki * Float32(kv_norm[d0]))
                v1 = _bf16(Float32(kv_in[in_base + Int64(self.q_rank) + d1]) * ki * Float32(kv_norm[d1]))
                zp_smem = shared_ptr_to_u32(storage.sums.data_ptr())
                store_mla_int_latent_group64(record, v0, v1, warp_id, lane, zp_smem, layout=self.kv_layout)
                if warp_id == Int32(0):
                    pair = Int64(lane)
                    angle = _video_mrope_position(
                        positions, row, pair, self.g.mrope_section[1], self.g.mrope_section[2]
                    ) * Float32(inv_freq[pair])
                    c, s = _bf16_cos_sin(angle, rope_mscale)
                    x0 = Float32(kv_in[in_base + Int64(self.q_rank + 512) + pair * Int64(2)])
                    x1 = Float32(kv_in[in_base + Int64(self.q_rank + 512) + pair * Int64(2) + Int64(1)])
                    r0 = _bf16(x0 * c - x1 * s)
                    r1 = _bf16(x1 * c + x0 * s)
                    store_mla_rope_and_pad(record, r0, r1, lane, layout=self.kv_layout, strided32=False)


class _Ling33DraftContextKv:
    """Inject projected target context ``[rows, 4096]`` into one draft layer's MLA KV ring."""

    def __init__(self, g: Ling33DsparkGeometry):
        self.g = g
        self.kv_a = glm_projection(g.latent_dim, g.hidden)
        self.pack = _Ling33DraftKvPack(g, has_q_norm=False)

    @cute.jit
    def _launch(
        self,
        context: cute.Pointer,
        w_kv_a: cute.Pointer,
        kv_a_norm: cute.Pointer,
        kv_slots: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        kv_cache: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        rope_mscale: Float32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            kv = cute.recast_ptr(scratch, dtype=BFloat16)
            self.kv_a(context, w_kv_a, kv, rows, stream, live_rows_ptr=live_rows_ptr)
            self.pack._launch(
                kv, kv_a_norm, kv_a_norm, kv_slots, positions, inv_freq, kv, kv_cache,
                rows, rope_mscale, stream, live_rows_ptr=live_rows_ptr,
            )

    @cute.jit
    def __call__(
        self,
        context: cute.Pointer,
        w_kv_a: cute.Pointer,
        kv_a_norm: cute.Pointer,
        kv_slots: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        kv_cache: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        rope_mscale: Float32,
        stream: cuda.CUstream,
    ):
        self._launch(
            context, w_kv_a, kv_a_norm, kv_slots, positions, inv_freq, kv_cache,
            scratch, rows, rope_mscale, stream,
        )


class _Ling33DraftContextKvLive:
    def __init__(self, inner: _Ling33DraftContextKv):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        context: cute.Pointer,
        w_kv_a: cute.Pointer,
        kv_a_norm: cute.Pointer,
        kv_slots: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        kv_cache: cute.Pointer,
        scratch: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        rope_mscale: Float32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            context, w_kv_a, kv_a_norm, kv_slots, positions, inv_freq, kv_cache,
            scratch, rows, rope_mscale, stream, live_rows_ptr=live_rows_ptr,
        )


# ---------------------------------------------------------------------------
# Stage B: Draft Layer Gated SWA-2048 MLA (Producer, Attention, Output)
# ---------------------------------------------------------------------------


class _Ling33DraftQueryTailRope:
    """Interleaved ``video_rope`` M-RoPE-64 on ``q_raw [rows, H, 128..192]`` -> ``query [rows, H, 512..576]``."""

    def __init__(self, heads: int, mrope_section: tuple[int, int, int] = (8, 12, 12)):
        self.heads = int(heads)
        self.mrope_section = mrope_section

    @cute.jit
    def _launch(
        self,
        q_raw: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        query: cute.Pointer,
        rows: Int32,
        rope_mscale: Float32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            if cutlass.const_expr(live_rows_ptr is None):
                self.kernel(q_raw, positions, inv_freq, query, rope_mscale).launch(
                    grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream
                )
            else:
                self.kernel(q_raw, positions, inv_freq, query, rope_mscale, rows, live_rows_ptr).launch(
                    grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream
                )

    @cute.kernel
    def kernel(
        self,
        q_raw: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        query: cute.Pointer,
        rope_mscale: Float32,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        row, head, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        pair = Int64(cute.arch.thread_idx()[0])
        angle = _video_mrope_position(
            positions, Int64(row), pair, self.mrope_section[1], self.mrope_section[2]
        ) * Float32(inv_freq[pair])
        c, s = _bf16_cos_sin(angle, rope_mscale)
        h = Int64(row) * Int64(self.heads) + Int64(head)
        src = h * Int64(192) + Int64(128) + pair * Int64(2)
        dst = h * Int64(576) + Int64(512) + pair * Int64(2)
        x0 = Float32(q_raw[src])
        x1 = Float32(q_raw[src + Int64(1)])
        query[dst] = (x0 * c - x1 * s).to(BFloat16)
        query[dst + Int64(1)] = (x1 * c + x0 * s).to(BFloat16)


class _Ling33DraftAttnProducer:
    """One draft layer's absorbed MLA query, block KV write, and head-wise attention gate logits."""

    def __init__(self, g: Ling33DsparkGeometry):
        self.g = g
        self.qkv_a = glm_projection(g.qkv_a_width, g.hidden)
        self.pack = _Ling33DraftKvPack(g, has_q_norm=True)
        self.q_b = glm_projection(g.heads * g.qk_head_dim, g.q_lora_rank)
        self.uk = BatchedBf16Gemm(
            n=512,
            k=128,
            batch=g.heads,
            a_row=g.heads * 192,
            a_batch=192,
            o_row=g.heads * 576,
            o_batch=576,
        )
        self.tail = _Ling33DraftQueryTailRope(g.heads, g.mrope_section)
        self.g_proj = glm_projection(g.heads, g.hidden)

    @cute.jit
    def _launch(
        self,
        x: cute.Pointer,
        kv_slots: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        w_qkv_a: cute.Pointer,
        q_a_norm: cute.Pointer,
        kv_a_norm: cute.Pointer,
        w_q_b: cute.Pointer,
        w_uk: cute.Pointer,
        w_g: cute.Pointer,
        kv_cache: cute.Pointer,
        query: cute.Pointer,
        q_resid: cute.Pointer,
        g_logits: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        rope_mscale: Float32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            qkv = cute.recast_ptr(scratch, dtype=BFloat16)
            q_raw = cute.make_ptr(
                BFloat16,
                Int64(scratch.toint()) + _offset(Int64(rows) * Int64(self.g.qkv_a_width * 2)),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            self.qkv_a(x, w_qkv_a, qkv, rows, stream, live_rows_ptr=live_rows_ptr)
            self.pack._launch(
                qkv, q_a_norm, kv_a_norm, kv_slots, positions, inv_freq, q_resid, kv_cache,
                rows, rope_mscale, stream, live_rows_ptr=live_rows_ptr,
            )
            self.q_b(q_resid, w_q_b, q_raw, rows, stream, live_rows_ptr=live_rows_ptr)
            self.uk(q_raw, w_uk, query, rows, stream, live_rows_ptr=live_rows_ptr)
            self.tail._launch(
                q_raw, positions, inv_freq, query, rows, rope_mscale, stream, live_rows_ptr=live_rows_ptr
            )
            self.g_proj(x, w_g, g_logits, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        kv_slots: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        w_qkv_a: cute.Pointer,
        q_a_norm: cute.Pointer,
        kv_a_norm: cute.Pointer,
        w_q_b: cute.Pointer,
        w_uk: cute.Pointer,
        w_g: cute.Pointer,
        kv_cache: cute.Pointer,
        query: cute.Pointer,
        q_resid: cute.Pointer,
        g_logits: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        rope_mscale: Float32,
        stream: cuda.CUstream,
    ):
        self._launch(
            x, kv_slots, positions, inv_freq, w_qkv_a, q_a_norm, kv_a_norm,
            w_q_b, w_uk, w_g, kv_cache, query, q_resid, g_logits, scratch,
            rows, rope_mscale, stream,
        )


class _Ling33DraftAttnProducerLive:
    def __init__(self, inner: _Ling33DraftAttnProducer):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        kv_slots: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        w_qkv_a: cute.Pointer,
        q_a_norm: cute.Pointer,
        kv_a_norm: cute.Pointer,
        w_q_b: cute.Pointer,
        w_uk: cute.Pointer,
        w_g: cute.Pointer,
        kv_cache: cute.Pointer,
        query: cute.Pointer,
        q_resid: cute.Pointer,
        g_logits: cute.Pointer,
        scratch: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        rope_mscale: Float32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            x, kv_slots, positions, inv_freq, w_qkv_a, q_a_norm, kv_a_norm,
            w_q_b, w_uk, w_g, kv_cache, query, q_resid, g_logits, scratch,
            rows, rope_mscale, stream, live_rows_ptr=live_rows_ptr,
        )


class _Ling33DraftSwaMlaAttention:
    """Encoder-only SWA-2048 MLA draft attention (``noncausal_block=True, block_window=True``)."""

    def __init__(
        self,
        g: Ling33DsparkGeometry,
        max_rows: int,
        max_context: int,
        *,
        live_rows: bool = False,
    ):
        self.g = g
        self.page_size = int(g.page_rows)
        self.page_stride = int(g.page_stride_bytes)
        self.layout = ling33_dspark_attention_layout(g, max_rows, max_context=max_context)
        self.splits = self.layout["num_splits"]
        self.smem = ling33_dspark_dense_mla_layout(g, max_rows)
        kv_lay = g.kv_layout
        forward_cls = _LiveDenseMlaForwardKernel if live_rows else DenseMlaForwardKernel
        merge_cls = _LiveDenseMlaMergeKernel if live_rows else DenseMlaMergeKernel
        self.forward = forward_cls(
            layout=self.smem,
            page_size=self.page_size,
            num_heads=g.heads,
            num_splits=self.splits,
            chunks_per_split=self.layout["chunks_per_split"],
            query_tile=self.smem.query_tile,
            fp8=False,
            qk_dim=576,
            value_dim=512,
            window_size=g.window_size,
            noncausal_block=True,
            ds_mla_record=(kv_lay.content_fmt == "fp8"),
            kv_record_layout=(kv_lay if kv_lay.content_fmt == "i8" else None),
            block_window=True,
        )
        self.merge = merge_cls(num_splits=self.splits, value_dim=512) if self.splits > 1 else None

    @cute.jit
    def _launch(
        self,
        query: cute.Pointer,
        kv_cache: cute.Pointer,
        page_table: cute.Pointer,
        cache_seqlens: cute.Pointer,
        cu_seqlens_q: cute.Pointer,
        attn: cute.Pointer,
        lse: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        batch: Int32,
        page_table_width: Int64,
        active_splits: Int32,
        attention_scale: Float32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0) and active_splits >= Int32(1) and active_splits <= Int32(self.splits):
            g = self.g
            score_scale_log2 = attention_scale * Float32(math.log2(math.e))
            q = cute.make_tensor(cute.recast_ptr(query, dtype=cutlass.Uint8), cute.make_layout((1,)))
            kv = cute.make_tensor(cute.recast_ptr(kv_cache, dtype=cutlass.Uint8), cute.make_layout((1,)))
            table = cute.make_tensor(page_table, cute.make_layout((Int64(batch) * page_table_width,)))
            lengths = cute.make_tensor(cache_seqlens, cute.make_layout((batch,)))
            cu = cute.make_tensor(cu_seqlens_q, cute.make_layout((batch + Int32(1),)))
            out = cute.make_tensor(attn, cute.make_layout((rows, g.heads, 512), stride=(g.heads * 512, 512, 1)))
            lse_out = cute.make_tensor(lse, cute.make_layout((rows, g.heads), stride=(g.heads, 1)))
            if cutlass.const_expr(self.splits > 1):
                po = cute.make_tensor(
                    cute.recast_ptr(scratch, dtype=BFloat16),
                    cute.make_layout(
                        (rows, g.heads, self.splits, 512),
                        stride=(g.heads * self.splits * 512, self.splits * 512, 512, 1),
                    ),
                )
                pl_ptr = cute.make_ptr(
                    Float32,
                    Int64(scratch.toint()) + _offset(Int64(rows) * Int64(g.heads * self.splits * 512 * 2)),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                pl = cute.make_tensor(
                    pl_ptr,
                    cute.make_layout((rows, g.heads, self.splits), stride=(g.heads * self.splits, self.splits, 1)),
                )
            else:
                po, pl = out, lse_out
            if cutlass.const_expr(live_rows_ptr is None):
                self.forward(
                    q, kv, table, lengths, cu, out, lse_out, po, pl, lse_out, lse_out,
                    score_scale_log2, Int64(g.heads * 576 * 2), Int64(576 * 2),
                    Int64(self.page_stride), Int64(g.record_bytes), page_table_width,
                    rows, batch, active_splits, stream,
                )
                if cutlass.const_expr(self.splits > 1):
                    if active_splits > Int32(1):
                        self.merge(po, pl, out, lse_out, active_splits, stream)
            else:
                self.forward(
                    q, kv, table, lengths, cu, out, lse_out, po, pl, lse_out, lse_out,
                    score_scale_log2, Int64(g.heads * 576 * 2), Int64(576 * 2),
                    Int64(self.page_stride), Int64(g.record_bytes), page_table_width,
                    rows, batch, active_splits, rows, Int32(0), live_rows_ptr, stream,
                )
                if cutlass.const_expr(self.splits > 1):
                    if active_splits > Int32(1):
                        self.merge(po, pl, out, lse_out, active_splits, rows, Int32(0), live_rows_ptr, stream)

    @cute.jit
    def __call__(
        self,
        query: cute.Pointer,
        kv_cache: cute.Pointer,
        page_table: cute.Pointer,
        cache_seqlens: cute.Pointer,
        cu_seqlens_q: cute.Pointer,
        attn: cute.Pointer,
        lse: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        batch: Int32,
        page_table_width: Int64,
        active_splits: Int32,
        attention_scale: Float32,
        stream: cuda.CUstream,
    ):
        self._launch(
            query, kv_cache, page_table, cache_seqlens, cu_seqlens_q,
            attn, lse, scratch, rows, batch, page_table_width, active_splits, attention_scale, stream,
        )


class _Ling33DraftSwaMlaAttentionLive:
    def __init__(self, inner: _Ling33DraftSwaMlaAttention):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        query: cute.Pointer,
        kv_cache: cute.Pointer,
        page_table: cute.Pointer,
        cache_seqlens: cute.Pointer,
        cu_seqlens_q: cute.Pointer,
        attn: cute.Pointer,
        lse: cute.Pointer,
        scratch: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        batch: Int32,
        page_table_width: Int64,
        active_splits: Int32,
        attention_scale: Float32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            query, kv_cache, page_table, cache_seqlens, cu_seqlens_q,
            attn, lse, scratch, rows, batch, page_table_width, active_splits, attention_scale, stream,
            live_rows_ptr=live_rows_ptr,
        )


class _Ling33DraftAttnOutput:
    """``uv = attn @ w_uv^T`` -> head-wise ``bf16(sigmoid(f32(g_logits)))`` gate -> ``dense(uv)``."""

    def __init__(self, g: Ling33DsparkGeometry):
        self.g = g
        self.uv = BatchedBf16Gemm(
            n=128,
            k=512,
            batch=g.heads,
            a_row=g.heads * 512,
            a_batch=512,
            o_row=g.heads * 128,
            o_batch=128,
        )
        self.gate = HeadGate(g.heads, 128)
        self.o_proj = glm_projection(g.hidden, g.heads * 128)

    @cute.jit
    def _launch(
        self,
        attn: cute.Pointer,
        g_logits: cute.Pointer,
        w_uv: cute.Pointer,
        w_o: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            values = cute.recast_ptr(scratch, dtype=BFloat16)
            self.uv(attn, w_uv, values, rows, stream, live_rows_ptr=live_rows_ptr)
            self.gate._launch(values, g_logits, values, rows, stream, live_rows_ptr=live_rows_ptr)
            self.o_proj(values, w_o, out, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(
        self,
        attn: cute.Pointer,
        g_logits: cute.Pointer,
        w_uv: cute.Pointer,
        w_o: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(attn, g_logits, w_uv, w_o, out, scratch, rows, stream)


class _Ling33DraftAttnOutputLive:
    def __init__(self, inner: _Ling33DraftAttnOutput):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        attn: cute.Pointer,
        g_logits: cute.Pointer,
        w_uv: cute.Pointer,
        w_o: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            attn, g_logits, w_uv, w_o, out, scratch, rows, stream, live_rows_ptr=live_rows_ptr
        )


# ---------------------------------------------------------------------------
# Stage C: Draft MoE Router (128E, 8x16 Group-4 Top-4, +1e-20 * 2.5)
# ---------------------------------------------------------------------------


def _router_select_storage():
    class Storage:
        pass

    Storage.__annotations__ = {
        "raw_s": cute.struct.Align[cute.struct.MemRange[Float32, 128], 16],
        "adj_s": cute.struct.Align[cute.struct.MemRange[Float32, 128], 16],
        "grp_score": cute.struct.Align[cute.struct.MemRange[Float32, 8], 16],
        "grp_keep": cute.struct.Align[cute.struct.MemRange[Int32, 8], 16],
        "out_ids": cute.struct.Align[cute.struct.MemRange[Int32, 4], 16],
    }
    return cute.struct(Storage)


class _Ling33DraftRouterGemv:
    """Bitwise batch-invariant FP32 router logits: ``logits[r, e] = sum_k f32(x[r, k]) * f32(w[e, k])``.

    Each CTA owns 1 row and 8 experts (`grid=(rows, 16, 1)`, `block=(128, 1, 1)`), with fixed
    K-partition and fixed 4-warp reduction order so every row is bitwise independent of batch width.
    """

    threads = 128
    warps = 4
    cols = 8

    def __init__(self, hidden: int = 4096, experts: int = 128):
        self.hidden = int(hidden)
        self.experts = int(experts)
        if self.hidden != 4096 or self.experts != 128:
            raise ValueError("Ling-3.3 dSpark router GEMV requires H=4096, E=128")
        self.steps = self.hidden // (self.threads * 8)  # 4096 / 1024 == 4

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "partial": cute.struct.Align[cute.struct.MemRange[Float32, self.warps * self.cols], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def _launch(
        self,
        x: cute.Pointer,
        w_gate: cute.Pointer,
        logits: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            if cutlass.const_expr(live_rows_ptr is None):
                self.kernel(x, w_gate, logits).launch(
                    grid=(rows, self.experts // self.cols, 1),
                    block=(self.threads, 1, 1),
                    stream=stream,
                )
            else:
                self.kernel(x, w_gate, logits, rows, live_rows_ptr).launch(
                    grid=(rows, self.experts // self.cols, 1),
                    block=(self.threads, 1, 1),
                    stream=stream,
                )

    @cute.kernel
    def kernel(
        self,
        x: cute.Pointer,
        w_gate: cute.Pointer,
        logits: cute.Pointer,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        row_idx, col_tile, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row_idx) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        tid = Int32(cute.arch.thread_idx()[0])
        warp_id = tid // Int32(32)
        lane = tid % Int32(32)
        row = Int64(row_idx)
        col0 = Int64(col_tile) * Int64(self.cols)

        storage = utils.SmemAllocator().allocate(self._storage())
        partial = storage.partial.get_tensor(
            cute.make_layout((self.warps, self.cols), stride=(self.cols, 1))
        )

        xv = cute.make_rmem_tensor((32,), Float32)
        x_row_addr = Int64(x.toint()) + row * Int64(self.hidden * 2)
        for step in cutlass.range_constexpr(self.steps):
            v_off = (Int64(step * self.threads) + Int64(tid)) * Int64(16)
            words = _ld_cached(x_row_addr + v_off)
            for i in cutlass.range_constexpr(4):
                xv[8 * step + 2 * i] = _bf16_lo(words[i])
                xv[8 * step + 2 * i + 1] = _bf16_hi(words[i])

        w_base = Int64(w_gate.toint()) + col0 * Int64(self.hidden * 2)
        for c in cutlass.range_constexpr(self.cols):
            acc = Float32(0.0)
            w_col_addr = w_base + Int64(c) * Int64(self.hidden * 2)
            for step in cutlass.range_constexpr(self.steps):
                v_off = (Int64(step * self.threads) + Int64(tid)) * Int64(16)
                words = _ld_stream(w_col_addr + v_off)
                for i in cutlass.range_constexpr(4):
                    acc = acc + xv[8 * step + 2 * i] * _bf16_lo(words[i])
                    acc = acc + xv[8 * step + 2 * i + 1] * _bf16_hi(words[i])
            acc = _warp_sum(acc)
            if lane == Int32(0):
                partial[warp_id, Int32(c)] = acc
        cute.arch.sync_threads()
        if tid < Int32(self.cols):
            total = Float32(0.0)
            for w in cutlass.range_constexpr(self.warps):
                total = total + partial[Int32(w), tid]
            logits[row * Int64(self.experts) + col0 + Int64(tid)] = total


class _Ling33DraftRouterSelect:
    """Exact SGLang ``bailing_moe_v3`` grouped router selection over 128 experts:
    FP32 sigmoid -> + F32 ``expert_bias`` ONLY for selection -> 8 groups of 16 ranked by
    sum of top-2 adjusted -> keep top 4 groups -> global top 4 adjusted (lower index wins
    ties) -> ``original_sigmoid / (sum_FP32 + 1e-20) * 2.5``.
    """

    def __init__(self, routed_scaling: float = 2.5):
        self.routed_scaling = float(routed_scaling)

    @cute.jit
    def _launch(
        self,
        logits: cute.Pointer,
        expert_bias: cute.Pointer,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            if cutlass.const_expr(live_rows_ptr is None):
                self.kernel(logits, expert_bias, topk_ids, topk_weights).launch(
                    grid=(rows, 1, 1), block=(128, 1, 1), stream=stream
                )
            else:
                self.kernel(logits, expert_bias, topk_ids, topk_weights, rows, live_rows_ptr).launch(
                    grid=(rows, 1, 1), block=(128, 1, 1), stream=stream
                )

    @cute.kernel
    def kernel(
        self,
        logits: cute.Pointer,
        expert_bias: cute.Pointer,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        row_idx = Int32(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if row_idx >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        row = Int64(row_idx)
        tid = Int32(cute.arch.thread_idx()[0])

        storage = utils.SmemAllocator().allocate(_router_select_storage())
        raw_s = storage.raw_s.get_tensor(cute.make_layout((128,)))
        adj_s = storage.adj_s.get_tensor(cute.make_layout((128,)))
        grp_score = storage.grp_score.get_tensor(cute.make_layout((8,)))
        grp_keep = storage.grp_keep.get_tensor(cute.make_layout((8,)))
        out_ids = storage.out_ids.get_tensor(cute.make_layout((4,)))

        raw = _sigmoid(Float32(logits[row * Int64(128) + Int64(tid)]))
        adj = raw + Float32(expert_bias[Int64(tid)])
        raw_s[tid] = raw
        adj_s[tid] = adj
        cute.arch.sync_threads()

        # 8 groups of 16: sum of top-2 adjusted scores per group
        if tid < Int32(8):
            g_base = tid * Int32(16)
            best1 = Float32(-Float32.inf)
            best2 = Float32(-Float32.inf)
            for m in cutlass.range_constexpr(16):
                v = adj_s[g_base + Int32(m)]
                if v > best1:
                    best2 = best1
                    best1 = v
                elif v > best2:
                    best2 = v
            grp_score[tid] = best1 + best2
            grp_keep[tid] = Int32(0)
        cute.arch.sync_threads()

        if tid == Int32(0):
            # Retain top-4 groups (strict '>' => lower group index wins ties)
            for _ in cutlass.range_constexpr(4):
                best_g = Int32(-1)
                best_v = Float32(-Float32.inf)
                for g in cutlass.range_constexpr(8):
                    if grp_keep[Int32(g)] == Int32(0):
                        v = grp_score[Int32(g)]
                        if best_g < Int32(0) or v > best_v:
                            best_v = v
                            best_g = Int32(g)
                grp_keep[best_g] = Int32(1)

            # Global top-4 experts across the 64 surviving experts (lower expert id wins ties)
            for k in cutlass.range_constexpr(4):
                best_e = Int32(-1)
                best_v = Float32(-Float32.inf)
                for g in cutlass.range_constexpr(8):
                    if grp_keep[Int32(g)] != Int32(0):
                        for m in cutlass.range_constexpr(16):
                            e = Int32(g * 16 + m)
                            already = Int32(0)
                            for prev_k in cutlass.range_constexpr(k):
                                if out_ids[Int32(prev_k)] == e:
                                    already = Int32(1)
                            if already == Int32(0):
                                v = adj_s[e]
                                if best_e < Int32(0) or v > best_v:
                                    best_v = v
                                    best_e = e
                out_ids[Int32(k)] = best_e

            # Normalize ORIGINAL (unbiased) sigmoid scores in FP32 and scale by 2.5
            s0 = raw_s[out_ids[Int32(0)]]
            s1 = raw_s[out_ids[Int32(1)]]
            s2 = raw_s[out_ids[Int32(2)]]
            s3 = raw_s[out_ids[Int32(3)]]
            denom = (((s0 + s1) + s2) + s3) + Float32(1.0e-20)
            scale = Float32(self.routed_scaling)
            out_base = row * Int64(4)
            topk_ids[out_base + Int64(0)] = out_ids[Int32(0)]
            topk_ids[out_base + Int64(1)] = out_ids[Int32(1)]
            topk_ids[out_base + Int64(2)] = out_ids[Int32(2)]
            topk_ids[out_base + Int64(3)] = out_ids[Int32(3)]
            topk_weights[out_base + Int64(0)] = div_rn_f32(s0, denom) * scale
            topk_weights[out_base + Int64(1)] = div_rn_f32(s1, denom) * scale
            topk_weights[out_base + Int64(2)] = div_rn_f32(s2, denom) * scale
            topk_weights[out_base + Int64(3)] = div_rn_f32(s3, denom) * scale


class _Ling33DraftRouter:
    def __init__(self, g: Ling33DsparkGeometry):
        self.g = g
        self.gemv = _Ling33DraftRouterGemv(g.hidden, g.num_experts)
        self.select = _Ling33DraftRouterSelect(g.routed_scaling)

    @cute.jit
    def _launch(
        self,
        x: cute.Pointer,
        w_gate: cute.Pointer,
        expert_bias: cute.Pointer,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            logits = cute.recast_ptr(scratch, dtype=Float32)
            self.gemv._launch(x, w_gate, logits, rows, stream, live_rows_ptr=live_rows_ptr)
            self.select._launch(logits, expert_bias, topk_ids, topk_weights, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        w_gate: cute.Pointer,
        expert_bias: cute.Pointer,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(x, w_gate, expert_bias, topk_ids, topk_weights, scratch, rows, stream)


class _Ling33DraftRouterLive:
    def __init__(self, inner: _Ling33DraftRouter):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        w_gate: cute.Pointer,
        expert_bias: cute.Pointer,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        scratch: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            x, w_gate, expert_bias, topk_ids, topk_weights, scratch, rows, stream, live_rows_ptr=live_rows_ptr
        )


# ---------------------------------------------------------------------------
# Stage C2: Draft BF16 Routed MoE (E=128, top_k=4, H=4096, I=1280, NO clamp)
# ---------------------------------------------------------------------------


class _Ling33DraftMoeGateUpSilu:
    """Fused routed ``gate_proj + up_proj + unclamped SiLU*up`` per ``(row, k_slot)``.

    Uses strict ``Int64`` expert-scaled byte offsets because ``128 * 2560 * 4096 * 2``
    equals ``2,684,354,560`` bytes (> ``2^31``). Bitwise batch-invariant across all rows.
    """

    threads = 128
    warps = 4
    cols = 4

    def __init__(self, g: Ling33DsparkGeometry):
        self.hidden = int(g.hidden)
        self.moe_inter = int(g.moe_inter)
        self.num_experts = int(g.num_experts)
        self.top_k = int(g.top_k)
        self.steps = self.hidden // (self.threads * 8)  # 4

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "partial": cute.struct.Align[cute.struct.MemRange[Float32, self.warps * self.cols * 2], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def _launch(
        self,
        x: cute.Pointer,
        topk_ids: cute.Pointer,
        w_gate_up: cute.Pointer,
        act: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            grid = (self.moe_inter // self.cols, rows, self.top_k)
            if cutlass.const_expr(live_rows_ptr is None):
                self.kernel(x, topk_ids, w_gate_up, act).launch(
                    grid=grid, block=(self.threads, 1, 1), stream=stream
                )
            else:
                self.kernel(x, topk_ids, w_gate_up, act, rows, live_rows_ptr).launch(
                    grid=grid, block=(self.threads, 1, 1), stream=stream
                )

    @cute.kernel
    def kernel(
        self,
        x: cute.Pointer,
        topk_ids: cute.Pointer,
        w_gate_up: cute.Pointer,
        act: cute.Pointer,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        col_tile, row_idx, k_slot = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row_idx) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        row = Int64(row_idx)
        slot_k = Int64(k_slot)
        expert = Int64(topk_ids[row * Int64(self.top_k) + slot_k])
        if expert < Int64(0) or expert >= Int64(self.num_experts):
            exit_thread()

        tid = Int32(cute.arch.thread_idx()[0])
        warp_id = tid // Int32(32)
        lane = tid % Int32(32)
        col0 = Int64(col_tile) * Int64(self.cols)

        storage = utils.SmemAllocator().allocate(self._storage())
        partial = storage.partial.get_tensor(
            cute.make_layout((self.warps, self.cols * 2), stride=(self.cols * 2, 1))
        )

        xv = cute.make_rmem_tensor((32,), Float32)
        x_row_addr = Int64(x.toint()) + row * Int64(self.hidden * 2)
        for step in cutlass.range_constexpr(self.steps):
            v_off = (Int64(step * self.threads) + Int64(tid)) * Int64(16)
            words = _ld_cached(x_row_addr + v_off)
            for i in cutlass.range_constexpr(4):
                xv[8 * step + 2 * i] = _bf16_lo(words[i])
                xv[8 * step + 2 * i + 1] = _bf16_hi(words[i])

        # Strict Int64 expert stride (2 * 1280 * 4096 * 2 == 20,971,520 B/expert; 128 experts == 2.5 GiB > 2^31)
        expert_bytes = Int64(2 * self.moe_inter * self.hidden * 2)
        half_bytes = Int64(self.moe_inter * self.hidden * 2)
        w_gate_base = Int64(w_gate_up.toint()) + expert * expert_bytes + col0 * Int64(self.hidden * 2)
        w_up_base = w_gate_base + half_bytes

        for c in cutlass.range_constexpr(self.cols):
            g_acc = Float32(0.0)
            u_acc = Float32(0.0)
            row_off = Int64(c) * Int64(self.hidden * 2)
            for step in cutlass.range_constexpr(self.steps):
                v_off = (Int64(step * self.threads) + Int64(tid)) * Int64(16)
                wg = _ld_stream(w_gate_base + row_off + v_off)
                wu = _ld_stream(w_up_base + row_off + v_off)
                for i in cutlass.range_constexpr(4):
                    x_lo = xv[8 * step + 2 * i]
                    x_hi = xv[8 * step + 2 * i + 1]
                    g_acc = g_acc + x_lo * _bf16_lo(wg[i]) + x_hi * _bf16_hi(wg[i])
                    u_acc = u_acc + x_lo * _bf16_lo(wu[i]) + x_hi * _bf16_hi(wu[i])
            g_acc = _warp_sum(g_acc)
            u_acc = _warp_sum(u_acc)
            if lane == Int32(0):
                partial[warp_id, Int32(c)] = g_acc
                partial[warp_id, Int32(self.cols + c)] = u_acc
        cute.arch.sync_threads()

        if tid < Int32(self.cols):
            g_sum = Float32(0.0)
            u_sum = Float32(0.0)
            for w in cutlass.range_constexpr(self.warps):
                g_sum = g_sum + partial[Int32(w), tid]
                u_sum = u_sum + partial[Int32(w), Int32(self.cols) + tid]
            g_bf = _bf16(g_sum)
            u_bf = _bf16(u_sum)
            # NO SwiGLU clamp on draft L0..2 (both swiglu_limit lists are 0 at indices 0..2)
            silu_g = _bf16(g_bf * _sigmoid(g_bf))
            out_val = _bf16(silu_g * u_bf)
            act[(row * Int64(self.top_k) + slot_k) * Int64(self.moe_inter) + col0 + Int64(tid)] = (
                out_val.to(BFloat16)
            )


class _Ling33DraftMoeDownAccum:
    """Zero-atomic, fixed-slot-order ``down_proj`` + weighted FP32 reduction over ``top_k=4``.

    160 threads (5 warps) load ``act[row, k, 0..1279]`` in one coalesced 16-byte vector per
    thread (`160 * 8 == 1280`), accumulate 8 hidden columns across `k_slot = 0..3` in deterministic
    order, and write BF16 `out[row, col]`. Strict `Int64` expert byte offsets throughout.
    """

    threads = 160
    warps = 5
    cols = 8

    def __init__(self, g: Ling33DsparkGeometry):
        self.hidden = int(g.hidden)
        self.moe_inter = int(g.moe_inter)
        self.num_experts = int(g.num_experts)
        self.top_k = int(g.top_k)
        if self.moe_inter != 1280:
            raise ValueError("Ling-3.3 dSpark MoE down requires moe_inter == 1280")

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "partial": cute.struct.Align[cute.struct.MemRange[Float32, self.warps * self.cols], 16],
        }
        return cute.struct(Storage)

    @cute.jit
    def _launch(
        self,
        act: cute.Pointer,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        w_down: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            grid = (self.hidden // self.cols, rows, 1)
            if cutlass.const_expr(live_rows_ptr is None):
                self.kernel(act, topk_ids, topk_weights, w_down, out).launch(
                    grid=grid, block=(self.threads, 1, 1), stream=stream
                )
            else:
                self.kernel(act, topk_ids, topk_weights, w_down, out, rows, live_rows_ptr).launch(
                    grid=grid, block=(self.threads, 1, 1), stream=stream
                )

    @cute.kernel
    def kernel(
        self,
        act: cute.Pointer,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        w_down: cute.Pointer,
        out: cute.Pointer,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        col_tile, row_idx, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row_idx) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        row = Int64(row_idx)
        tid = Int32(cute.arch.thread_idx()[0])
        warp_id = tid // Int32(32)
        lane = tid % Int32(32)
        col0 = Int64(col_tile) * Int64(self.cols)

        storage = utils.SmemAllocator().allocate(self._storage())
        partial = storage.partial.get_tensor(
            cute.make_layout((self.warps, self.cols), stride=(self.cols, 1))
        )

        av = cute.make_rmem_tensor((8,), Float32)
        expert_bytes = Int64(self.hidden * self.moe_inter * 2)
        final_acc = Float32(0.0)

        for k_slot in cutlass.range_constexpr(self.top_k):
            expert = Int64(topk_ids[row * Int64(self.top_k) + Int64(k_slot)])
            weight = Float32(topk_weights[row * Int64(self.top_k) + Int64(k_slot)])
            if expert >= Int64(0) and expert < Int64(self.num_experts):
                act_addr = (
                    Int64(act.toint())
                    + (row * Int64(self.top_k) + Int64(k_slot)) * Int64(self.moe_inter * 2)
                    + Int64(tid) * Int64(16)
                )
                a_words = _ld_cached(act_addr)
                for i in cutlass.range_constexpr(4):
                    av[2 * i] = _bf16_lo(a_words[i])
                    av[2 * i + 1] = _bf16_hi(a_words[i])

                w_base = (
                    Int64(w_down.toint())
                    + expert * expert_bytes
                    + col0 * Int64(self.moe_inter * 2)
                    + Int64(tid) * Int64(16)
                )
                for c in cutlass.range_constexpr(self.cols):
                    w_words = _ld_stream(w_base + Int64(c) * Int64(self.moe_inter * 2))
                    dot = Float32(0.0)
                    for i in cutlass.range_constexpr(4):
                        dot = dot + av[2 * i] * _bf16_lo(w_words[i]) + av[2 * i + 1] * _bf16_hi(w_words[i])
                    dot = _warp_sum(dot)
                    if lane == Int32(0):
                        partial[warp_id, Int32(c)] = dot
            else:
                if lane == Int32(0):
                    for c in cutlass.range_constexpr(self.cols):
                        partial[warp_id, Int32(c)] = Float32(0.0)
            cute.arch.sync_threads()
            if tid < Int32(self.cols):
                s = Float32(0.0)
                for w in cutlass.range_constexpr(self.warps):
                    s = s + partial[Int32(w), tid]
                final_acc = final_acc + weight * _bf16(s)
            cute.arch.sync_threads()

        if tid < Int32(self.cols):
            out[row * Int64(self.hidden) + col0 + Int64(tid)] = final_acc.to(BFloat16)


class _Ling33DraftMoe:
    def __init__(self, g: Ling33DsparkGeometry):
        self.g = g
        self.gate_up = _Ling33DraftMoeGateUpSilu(g)
        self.down = _Ling33DraftMoeDownAccum(g)

    @cute.jit
    def _launch(
        self,
        x: cute.Pointer,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        w_gate_up: cute.Pointer,
        w_down: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            act = cute.recast_ptr(scratch, dtype=BFloat16)
            self.gate_up._launch(x, topk_ids, w_gate_up, act, rows, stream, live_rows_ptr=live_rows_ptr)
            self.down._launch(act, topk_ids, topk_weights, w_down, out, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        w_gate_up: cute.Pointer,
        w_down: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(x, topk_ids, topk_weights, w_gate_up, w_down, out, scratch, rows, stream)


class _Ling33DraftMoeLive:
    def __init__(self, inner: _Ling33DraftMoe):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        w_gate_up: cute.Pointer,
        w_down: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            x, topk_ids, topk_weights, w_gate_up, w_down, out, scratch, rows, stream, live_rows_ptr=live_rows_ptr
        )


# ---------------------------------------------------------------------------
# Stage C3: Unscaled Shared Expert FFN (I=1280, H=4096, NO SwiGLU clamp)
# ---------------------------------------------------------------------------


class _Ling33DraftSiluMul:
    """Unclamped ``act[r, i] = bf16(bf16(silu(gate[r, i])) * up[r, i])`` over ``gate_up [rows, 2*1280]``."""

    def __init__(self, inter: int = 1280):
        self.inter = int(inter)
        if self.inter % 256:
            raise ValueError("inter must be divisible by 256")
        self.iters = self.inter // 256  # 5

    @cute.jit
    def _launch(
        self,
        gate_up: cute.Pointer,
        act: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            if cutlass.const_expr(live_rows_ptr is None):
                self.kernel(gate_up, act).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)
            else:
                self.kernel(gate_up, act, rows, live_rows_ptr).launch(
                    grid=(rows, 1, 1), block=(256, 1, 1), stream=stream
                )

    @cute.kernel
    def kernel(
        self,
        gate_up: cute.Pointer,
        act: cute.Pointer,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        row_idx = Int32(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if row_idx >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        row = Int64(row_idx)
        tid = Int64(cute.arch.thread_idx()[0])
        g_base = row * Int64(2 * self.inter)
        u_base = g_base + Int64(self.inter)
        a_base = row * Int64(self.inter)
        for j in cutlass.range_constexpr(self.iters):
            d = Int64(j * 256) + tid
            gv = Float32(gate_up[g_base + d])
            uv = Float32(gate_up[u_base + d])
            sg = _bf16(gv * _sigmoid(gv))
            act[a_base + d] = _bf16(sg * uv).to(BFloat16)


class _Ling33DraftSharedFfn:
    """Unscaled shared expert ``down_proj(silu(gate_proj(x)) * up_proj(x))`` (NO clamp)."""

    def __init__(self, g: Ling33DsparkGeometry):
        self.g = g
        self.gate_up = glm_projection(2 * g.shared_inter, g.hidden)
        self.act = _Ling33DraftSiluMul(g.shared_inter)
        self.down = glm_projection(g.hidden, g.shared_inter)

    @cute.jit
    def _launch(
        self,
        x: cute.Pointer,
        w_gate_up: cute.Pointer,
        w_down: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            gu = cute.recast_ptr(scratch, dtype=BFloat16)
            act = cute.make_ptr(
                BFloat16,
                Int64(scratch.toint()) + _offset(Int64(rows) * Int64(2 * self.g.shared_inter * 2)),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            self.gate_up(x, w_gate_up, gu, rows, stream, live_rows_ptr=live_rows_ptr)
            self.act._launch(gu, act, rows, stream, live_rows_ptr=live_rows_ptr)
            self.down(act, w_down, out, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        w_gate_up: cute.Pointer,
        w_down: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(x, w_gate_up, w_down, out, scratch, rows, stream)


class _Ling33DraftSharedFfnLive:
    def __init__(self, inner: _Ling33DraftSharedFfn):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        w_gate_up: cute.Pointer,
        w_down: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(x, w_gate_up, w_down, out, scratch, rows, stream, live_rows_ptr=live_rows_ptr)


# ---------------------------------------------------------------------------
# Stage D: Vanilla Markov-256 Greedy Chain & Markov Confidence Head
# ---------------------------------------------------------------------------


def _markov_partial_storage():
    class Storage:
        pass

    Storage.__annotations__ = {
        "emb": cute.struct.Align[cute.struct.MemRange[Float32, 256], 16],
        "warp_val": cute.struct.Align[cute.struct.MemRange[Float32, 8], 16],
        "warp_idx": cute.struct.Align[cute.struct.MemRange[Int32, 8], 16],
    }
    return cute.struct(Storage)


class _Ling33DraftMarkovPartial:
    """One chunk (512 vocab rows) of one vanilla Markov-256 greedy step for one sequence.

    Each of 8 warps scans 64 vocab rows with coalesced 16-byte loads (`32 lanes * 8 BF16 = 256`).
    Lowest token index wins exact ties. Strict `Int64` vocab offsets throughout.
    """

    def __init__(self, g: Ling33DsparkGeometry):
        self.vocab = int(g.vocab_size)
        self.rank = int(g.markov_rank)
        self.block_size = int(g.block_size)
        self.chunks = self.vocab // _MARKOV_VOCAB_CHUNK  # 307 exact

    @cute.jit
    def _launch(
        self,
        base_logits: cute.Pointer,
        w1: cute.Pointer,
        w2: cute.Pointer,
        anchors: cute.Pointer,
        drafts: cute.Pointer,
        partial_val: cute.Pointer,
        partial_idx: cute.Pointer,
        sequences: Int32,
        step: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if sequences > Int32(0):
            grid = (self.chunks, sequences, 1)
            if cutlass.const_expr(live_rows_ptr is None):
                self.kernel(
                    base_logits, w1, w2, anchors, drafts, partial_val, partial_idx, step
                ).launch(grid=grid, block=(256, 1, 1), stream=stream)
            else:
                self.kernel(
                    base_logits, w1, w2, anchors, drafts, partial_val, partial_idx, step,
                    sequences, live_rows_ptr,
                ).launch(grid=grid, block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        base_logits: cute.Pointer,
        w1: cute.Pointer,
        w2: cute.Pointer,
        anchors: cute.Pointer,
        drafts: cute.Pointer,
        partial_val: cute.Pointer,
        partial_idx: cute.Pointer,
        step: Int32,
        sequences: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        chunk, seq_i, _ = cute.arch.block_idx()
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(seq_i) * Int32(self.block_size) + step >= load_live_rows(
                sequences * Int32(self.block_size), live_rows_ptr
            ):
                exit_thread()
        seq = Int64(seq_i)
        tid = Int32(cute.arch.thread_idx()[0])
        warp_id = tid // Int32(32)
        lane = tid % Int32(32)

        storage = utils.SmemAllocator().allocate(_markov_partial_storage())
        emb = storage.emb.get_tensor(cute.make_layout((256,)))
        warp_val = storage.warp_val.get_tensor(cute.make_layout((8,)))
        warp_idx = storage.warp_idx.get_tensor(cute.make_layout((8,)))

        prev_tok = Int64(anchors[seq])
        if step > Int32(0):
            prev_tok = Int64(drafts[seq * Int64(self.block_size) + Int64(step - Int32(1))])
        if prev_tok < Int64(0) or prev_tok >= Int64(self.vocab):
            prev_tok = Int64(0)
        emb[tid] = Float32(w1[prev_tok * Int64(self.rank) + Int64(tid)])
        cute.arch.sync_threads()

        # Cache this lane's 8 embedding values in registers
        ev = cute.make_rmem_tensor((8,), Float32)
        for i in cutlass.range_constexpr(8):
            ev[i] = emb[lane * Int32(8) + Int32(i)]

        logit_row_base = (seq * Int64(self.block_size) + Int64(step)) * Int64(self.vocab)
        w2_base = Int64(w2.toint()) + Int64(lane) * Int64(16)

        best_val = Float32(-Float32.inf)
        best_v = Int32(self.vocab)
        v_start = Int32(chunk) * Int32(_MARKOV_VOCAB_CHUNK) + warp_id * Int32(64)
        for local_r in cutlass.range_constexpr(64):
            v = v_start + Int32(local_r)
            v64 = Int64(v)
            w_words = _ld_stream(w2_base + v64 * Int64(self.rank * 2))
            dot = Float32(0.0)
            for i in cutlass.range_constexpr(4):
                dot = dot + ev[2 * i] * _bf16_lo(w_words[i]) + ev[2 * i + 1] * _bf16_hi(w_words[i])
            bias_val = _warp_sum(dot)
            if lane == Int32(0):
                score = Float32(base_logits[logit_row_base + v64]) + bias_val
                if score > best_val or (score == best_val and v < best_v):
                    best_val = score
                    best_v = v
        if lane == Int32(0):
            warp_val[warp_id] = best_val
            warp_idx[warp_id] = best_v
        cute.arch.sync_threads()

        if tid == Int32(0):
            b_val = warp_val[Int32(0)]
            b_idx = warp_idx[Int32(0)]
            for w in cutlass.range_constexpr(1, 8):
                cand_v = warp_val[Int32(w)]
                cand_i = warp_idx[Int32(w)]
                if cand_v > b_val or (cand_v == b_val and cand_i < b_idx):
                    b_val = cand_v
                    b_idx = cand_i
            out_off = seq * Int64(self.chunks) + Int64(chunk)
            partial_val[out_off] = b_val
            partial_idx[out_off] = b_idx


class _Ling33DraftMarkovFinal:
    """Reduce 307 chunk argmaxes per sequence for one Markov step (lowest index wins ties)."""

    def __init__(self, g: Ling33DsparkGeometry):
        self.block_size = int(g.block_size)
        self.chunks = g.vocab_size // _MARKOV_VOCAB_CHUNK  # 307

    @cute.jit
    def _launch(
        self,
        partial_val: cute.Pointer,
        partial_idx: cute.Pointer,
        drafts: cute.Pointer,
        sequences: Int32,
        step: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if sequences > Int32(0):
            if cutlass.const_expr(live_rows_ptr is None):
                self.kernel(partial_val, partial_idx, drafts, step).launch(
                    grid=(sequences, 1, 1), block=(32, 1, 1), stream=stream
                )
            else:
                self.kernel(partial_val, partial_idx, drafts, step, sequences, live_rows_ptr).launch(
                    grid=(sequences, 1, 1), block=(32, 1, 1), stream=stream
                )

    @cute.kernel
    def kernel(
        self,
        partial_val: cute.Pointer,
        partial_idx: cute.Pointer,
        drafts: cute.Pointer,
        step: Int32,
        sequences: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        seq_i = Int32(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if seq_i * Int32(self.block_size) + step >= load_live_rows(
                sequences * Int32(self.block_size), live_rows_ptr
            ):
                exit_thread()
        seq = Int64(seq_i)
        lane = Int32(cute.arch.thread_idx()[0])
        base = seq * Int64(self.chunks)

        best_val = Float32(-Float32.inf)
        best_idx = Int32(0x7FFFFFFF)
        c = lane
        while c < Int32(self.chunks):
            v = Float32(partial_val[base + Int64(c)])
            idx = Int32(partial_idx[base + Int64(c)])
            if v > best_val or (v == best_val and idx < best_idx):
                best_val = v
                best_idx = idx
            c = c + Int32(32)
        for shift in cutlass.range_constexpr(5):
            off = 1 << shift
            ov = Float32(cute.arch.shuffle_sync_bfly(best_val, offset=off))
            oi = Int32(cute.arch.shuffle_sync_bfly(best_idx, offset=off))
            if ov > best_val or (ov == best_val and oi < best_idx):
                best_val = ov
                best_idx = oi
        if lane == Int32(0):
            drafts[seq * Int64(self.block_size) + Int64(step)] = best_idx


class _Ling33DraftMarkovGreedy:
    """Full 5-step sequential vanilla Markov-256 greedy chain over ``[sequences, 5, 157184]``."""

    def __init__(self, g: Ling33DsparkGeometry):
        self.g = g
        self.chunks = g.vocab_size // _MARKOV_VOCAB_CHUNK
        self.partial = _Ling33DraftMarkovPartial(g)
        self.final = _Ling33DraftMarkovFinal(g)

    @cute.jit
    def _launch(
        self,
        base_logits: cute.Pointer,
        w1: cute.Pointer,
        w2: cute.Pointer,
        anchors: cute.Pointer,
        drafts: cute.Pointer,
        scratch: cute.Pointer,
        sequences: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if sequences > Int32(0):
            partial_val = cute.recast_ptr(scratch, dtype=Float32)
            partial_idx = cute.make_ptr(
                Int32,
                Int64(scratch.toint()) + _offset(Int64(sequences) * Int64(self.chunks * 4)),
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            for step in cutlass.range_constexpr(self.g.block_size):
                self.partial._launch(
                    base_logits, w1, w2, anchors, drafts, partial_val, partial_idx,
                    sequences, Int32(step), stream, live_rows_ptr=live_rows_ptr,
                )
                self.final._launch(
                    partial_val, partial_idx, drafts, sequences, Int32(step), stream, live_rows_ptr=live_rows_ptr
                )

    @cute.jit
    def __call__(
        self,
        base_logits: cute.Pointer,
        w1: cute.Pointer,
        w2: cute.Pointer,
        anchors: cute.Pointer,
        drafts: cute.Pointer,
        scratch: cute.Pointer,
        sequences: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(base_logits, w1, w2, anchors, drafts, scratch, sequences, stream)


class _Ling33DraftMarkovGreedyLive:
    def __init__(self, inner: _Ling33DraftMarkovGreedy):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        base_logits: cute.Pointer,
        w1: cute.Pointer,
        w2: cute.Pointer,
        anchors: cute.Pointer,
        drafts: cute.Pointer,
        scratch: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        sequences: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            base_logits, w1, w2, anchors, drafts, scratch, sequences, stream, live_rows_ptr=live_rows_ptr
        )


class _Ling33DraftConfidence:
    """Markov confidence head: ``raw = dot(w[:4096], hidden[s, k]) + dot(w[4096:], w1[prev]) + bias``,
    ``confidence = sigmoid(raw)``. Evaluates on post-``final_layernorm`` ``hidden`` matching SGLang
    ``ling_v3_dspark.py:211-244`` and ``models/dspark.py:553-597``.
    """

    threads = 256
    warps = 8

    def __init__(self, g: Ling33DsparkGeometry):
        self.hidden = int(g.hidden)
        self.rank = int(g.markov_rank)
        self.block_size = int(g.block_size)
        self.vocab = int(g.vocab_size)
        self.h_vecs = self.hidden // (self.threads * 8)  # 4096 / 2048 == 2

    @cute.jit
    def _launch(
        self,
        hidden: cute.Pointer,
        w1: cute.Pointer,
        weight: cute.Pointer,
        bias: cute.Pointer,
        anchors: cute.Pointer,
        drafts: cute.Pointer,
        confidence: cute.Pointer,
        confidence_raw: cute.Pointer,
        sequences: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if sequences > Int32(0):
            grid = (sequences, self.block_size, 1)
            if cutlass.const_expr(live_rows_ptr is None):
                self.kernel(hidden, w1, weight, bias, anchors, drafts, confidence, confidence_raw).launch(
                    grid=grid, block=(self.threads, 1, 1), stream=stream
                )
            else:
                self.kernel(
                    hidden, w1, weight, bias, anchors, drafts, confidence, confidence_raw,
                    sequences, live_rows_ptr,
                ).launch(grid=grid, block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def __call__(
        self,
        hidden: cute.Pointer,
        w1: cute.Pointer,
        weight: cute.Pointer,
        bias: cute.Pointer,
        anchors: cute.Pointer,
        drafts: cute.Pointer,
        confidence: cute.Pointer,
        confidence_raw: cute.Pointer,
        sequences: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(
            hidden, w1, weight, bias, anchors, drafts, confidence, confidence_raw, sequences, stream
        )

    @cute.kernel
    def kernel(
        self,
        hidden: cute.Pointer,
        w1: cute.Pointer,
        weight: cute.Pointer,
        bias: cute.Pointer,
        anchors: cute.Pointer,
        drafts: cute.Pointer,
        confidence: cute.Pointer,
        confidence_raw: cute.Pointer,
        sequences: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        seq_i, step_i, _ = cute.arch.block_idx()
        row_i = Int32(seq_i) * Int32(self.block_size) + Int32(step_i)
        if cutlass.const_expr(live_rows_ptr is not None):
            if row_i >= load_live_rows(sequences * Int32(self.block_size), live_rows_ptr):
                exit_thread()
        seq = Int64(seq_i)
        row = Int64(row_i)
        tid = Int32(cute.arch.thread_idx()[0])

        storage = utils.SmemAllocator().allocate(_reduction_storage(1, self.warps))
        sums = storage.sums.get_tensor(cute.make_layout((1, self.warps), stride=(self.warps, 1)))

        dot = Float32(0.0)
        h_addr = Int64(hidden.toint()) + row * Int64(self.hidden * 2)
        w_addr = Int64(weight.toint())
        for j in cutlass.range_constexpr(self.h_vecs):
            v_off = (Int64(j * self.threads) + Int64(tid)) * Int64(16)
            hv = _ld_cached(h_addr + v_off)
            wv = _ld_cached(w_addr + v_off)
            for i in cutlass.range_constexpr(4):
                dot = dot + _bf16_lo(hv[i]) * _bf16_lo(wv[i]) + _bf16_hi(hv[i]) * _bf16_hi(wv[i])

        prev_tok = Int64(anchors[seq])
        if Int32(step_i) > Int32(0):
            prev_tok = Int64(drafts[row - Int64(1)])
        if prev_tok < Int64(0) or prev_tok >= Int64(self.vocab):
            prev_tok = Int64(0)
        dot = dot + Float32(w1[prev_tok * Int64(self.rank) + Int64(tid)]) * Float32(
            weight[Int64(self.hidden) + Int64(tid)]
        )

        total = _block_sum(dot, sums, Int32(0), self.warps)
        if tid == Int32(0):
            raw = total + Float32(bias[Int64(0)])
            confidence_raw[row] = raw
            confidence[row] = _sigmoid(raw)


class _Ling33DraftConfidenceLive:
    def __init__(self, inner: _Ling33DraftConfidence):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        hidden: cute.Pointer,
        w1: cute.Pointer,
        weight: cute.Pointer,
        bias: cute.Pointer,
        anchors: cute.Pointer,
        drafts: cute.Pointer,
        confidence: cute.Pointer,
        confidence_raw: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        sequences: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            hidden, w1, weight, bias, anchors, drafts, confidence, confidence_raw,
            sequences, stream, live_rows_ptr=live_rows_ptr,
        )


# ---------------------------------------------------------------------------
# Public AOT Compile Entry Points
# ---------------------------------------------------------------------------


def compile_ling33_dspark_target_fuse_aot(
    g: Ling33DsparkGeometry = LING33_DSPARK,
    *,
    max_rows: int = 64,
    live_rows: bool = False,
    name: str | None = None,
) -> AotProgram:
    """Compile ``target_proj(concat([L55, L63, L71])) -> target_norm`` (BF16)."""
    _check_geom(g)
    _check_live_rows(live_rows)
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows <= 0:
        raise ValueError(f"max_rows must be positive int, got {max_rows!r}")
    inner = _Ling33DraftTargetFuse(g)
    launch = _Ling33DraftTargetFuseLive(inner) if live_rows else inner
    operands = with_live_rows(
        (
            Operand("taps", torch.bfloat16, f"[rows,{g.target_concat_dim}]"),
            Operand("w_target_proj", torch.bfloat16, f"[{g.hidden},{g.target_concat_dim}]"),
            Operand("target_norm_w", torch.bfloat16, f"[{g.hidden}]"),
            Operand("context", torch.bfloat16, f"[rows,{g.hidden}]", "out"),
            Operand("scratch", torch.uint8, "[target_fuse_scratch_bytes]", "scratch"),
        ),
        live_rows,
    )
    prog_name = f"{g.name}_target_fuse" if name is None else name
    return compile_program(
        launch,
        name=prog_name,
        operands=operands,
        scalars=(Scalar("rows"),),
        key=("ling33_dspark_target_fuse", g.hidden, g.num_taps, g.norm_eps)
        + (("live_rows",) if live_rows else ()),
        scratch={"scratch": lambda rows: ling33_dspark_target_fuse_scratch_bytes(g, rows)},
        geometry={
            "family": "ling33",
            "component": "dspark",
            "hidden": g.hidden,
            "target_layers": list(g.target_layers),
            "target_concat_dim": g.target_concat_dim,
            "norm_eps": g.norm_eps,
            "max_rows": int(max_rows),
            **({"live_rows": True} if live_rows else {}),
        },
        validate_scalars=_make_rows_validator(prog_name, max_rows=max_rows),
        doc=compile_ling33_dspark_target_fuse_aot.__doc__,
    )


def compile_ling33_dspark_context_kv_aot(
    g: Ling33DsparkGeometry = LING33_DSPARK,
    *,
    max_rows: int = 64,
    live_rows: bool = False,
    name: str | None = None,
) -> AotProgram:
    """Compile per-layer context KV injection: ``kv_a_proj_with_mqa -> kv_a_layernorm + M-RoPE -> KV ring``."""
    _check_geom(g)
    _check_live_rows(live_rows)
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows <= 0:
        raise ValueError(f"max_rows must be positive int, got {max_rows!r}")
    inner = _Ling33DraftContextKv(g)
    launch = _Ling33DraftContextKvLive(inner) if live_rows else inner
    operands = with_live_rows(
        (
            Operand("context", torch.bfloat16, f"[rows,{g.hidden}]"),
            Operand("w_kv_a", torch.bfloat16, f"[{g.latent_dim},{g.hidden}]"),
            Operand("kv_a_norm", torch.bfloat16, f"[{g.kv_lora_rank}]"),
            Operand("kv_slots", torch.int64, "[rows]", align=8),
            Operand("positions", torch.int64, "[rows,3]", align=8, note="Ling video_rope M-RoPE (T,H,W)"),
            Operand("inv_freq", torch.float32, "[32]", align=4),
            _kv_cache_operand(g, "inout"),
            Operand("scratch", torch.uint8, "[context_kv_scratch_bytes]", "scratch"),
        ),
        live_rows,
    )
    prog_name = f"{g.name}_context_kv_{g.kv_cache_tag}" if name is None else name
    return compile_program(
        launch,
        name=prog_name,
        operands=operands,
        scalars=(Scalar("rows"), _ROPE_MSCALE_SCALAR),
        key=("ling33_dspark_context_kv", g.hidden, g.kv_cache, g.norm_eps, g.mrope_section)
        + (("live_rows",) if live_rows else ()),
        scratch={"scratch": lambda rows: ling33_dspark_context_kv_scratch_bytes(g, rows)},
        geometry={
            "family": "ling33",
            "component": "dspark",
            "hidden": g.hidden,
            "kv_lora_rank": g.kv_lora_rank,
            "qk_rope_dim": g.qk_rope_dim,
            "kv_cache": g.kv_cache,
            "kv_cache_tag": g.kv_cache_tag,
            "record_bytes": g.record_bytes,
            "mrope_layout": "video_rope",
            "mrope_section": list(g.mrope_section),
            "rope_pairing": "interleaved",
            "rope_phase_round": "bf16",
            "max_rows": int(max_rows),
            **({"live_rows": True} if live_rows else {}),
        },
        validate_scalars=_make_rows_mscale_validator(prog_name, max_rows=max_rows),
        doc=compile_ling33_dspark_context_kv_aot.__doc__,
    )


def compile_ling33_dspark_attn_producer_aot(
    g: Ling33DsparkGeometry = LING33_DSPARK,
    *,
    max_rows: int = 64,
    live_rows: bool = False,
    name: str | None = None,
) -> AotProgram:
    """Compile draft layer MLA query absorb, block KV write, and head-wise gate projection."""
    _check_geom(g)
    _check_live_rows(live_rows)
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows <= 0:
        raise ValueError(f"max_rows must be positive int, got {max_rows!r}")
    inner = _Ling33DraftAttnProducer(g)
    launch = _Ling33DraftAttnProducerLive(inner) if live_rows else inner
    operands = with_live_rows(
        (
            Operand("x", torch.bfloat16, f"[rows,{g.hidden}]"),
            Operand("kv_slots", torch.int64, "[rows]", align=8),
            Operand("positions", torch.int64, "[rows,3]", align=8, note="Ling video_rope M-RoPE (T,H,W)"),
            Operand("inv_freq", torch.float32, "[32]", align=4),
            Operand("w_qkv_a", torch.bfloat16, f"[{g.qkv_a_width},{g.hidden}]"),
            Operand("q_a_norm", torch.bfloat16, f"[{g.q_lora_rank}]"),
            Operand("kv_a_norm", torch.bfloat16, f"[{g.kv_lora_rank}]"),
            Operand("w_q_b", torch.bfloat16, f"[{g.heads * g.qk_head_dim},{g.q_lora_rank}]"),
            Operand("w_uk", torch.bfloat16, f"[{g.heads},512,128]"),
            Operand("w_g", torch.bfloat16, f"[{g.heads},{g.hidden}]"),
            _kv_cache_operand(g, "inout"),
            Operand("query", torch.bfloat16, f"[rows,{g.heads},576]", "out"),
            Operand("q_resid", torch.bfloat16, f"[rows,{g.q_lora_rank}]", "out"),
            Operand("g_logits", torch.bfloat16, f"[rows,{g.heads}]", "out"),
            Operand("scratch", torch.uint8, "[producer_scratch_bytes]", "scratch"),
        ),
        live_rows,
    )
    prog_name = f"{g.name}_attn_producer_h{g.heads}_{g.kv_cache_tag}" if name is None else name
    return compile_program(
        launch,
        name=prog_name,
        operands=operands,
        scalars=(Scalar("rows"), _ROPE_MSCALE_SCALAR),
        key=("ling33_dspark_attn_producer", g.heads, g.kv_cache, g.norm_eps, g.mrope_section)
        + (("live_rows",) if live_rows else ()),
        scratch={"scratch": lambda rows: ling33_dspark_producer_scratch_bytes(g, rows)},
        geometry={
            "family": "ling33",
            "component": "dspark",
            "heads": g.heads,
            "q_lora_rank": g.q_lora_rank,
            "kv_lora_rank": g.kv_lora_rank,
            "qk_nope_dim": g.qk_nope_dim,
            "qk_rope_dim": g.qk_rope_dim,
            "kv_cache": g.kv_cache,
            "kv_cache_tag": g.kv_cache_tag,
            "record_bytes": g.record_bytes,
            "mrope_layout": "video_rope",
            "mrope_section": list(g.mrope_section),
            "rope_pairing": "interleaved",
            "rope_phase_round": "bf16",
            "output_gate": "head_wise",
            "max_rows": int(max_rows),
            **({"live_rows": True} if live_rows else {}),
        },
        validate_scalars=_make_rows_mscale_validator(prog_name, max_rows=max_rows),
        doc=compile_ling33_dspark_attn_producer_aot.__doc__,
    )


def compile_ling33_dspark_attn_aot(
    g: Ling33DsparkGeometry = LING33_DSPARK,
    *,
    max_rows: int = 64,
    max_context: int = 4096,
    live_rows: bool = False,
    name: str | None = None,
) -> AotProgram:
    """Compile encoder-only SWA-2048 MLA draft attention (non-causal block, ``block_window=True``)."""
    _check_geom(g)
    _check_live_rows(live_rows)
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or not 1 <= max_rows <= 128:
        raise ValueError(f"Ling-3.3 dSpark attn max_rows must be in 1..128, got {max_rows!r}")
    layout = ling33_dspark_attention_layout(g, max_rows, max_context=max_context)
    num_splits = layout["num_splits"]
    prog_name = f"{g.name}_attn_h{g.heads}_{g.kv_cache_tag}_m{max_rows}" if name is None else name

    def _validate(scalars: Sequence[object]) -> None:
        if len(scalars) != 5:
            raise ValueError(
                f"{prog_name} expects 5 scalars (rows, batch, page_table_width, active_splits, attention_scale), "
                f"got {len(scalars)}"
            )
        _validate_non_negative_int(scalars[0], name="rows", prog=prog_name, upper=max_rows)
        _validate_non_negative_int(scalars[1], name="batch", prog=prog_name)
        _validate_non_negative_int(scalars[2], name="page_table_width", prog=prog_name)
        active = _validate_non_negative_int(scalars[3], name="active_splits", prog=prog_name, upper=num_splits)
        if active < 1:
            raise ValueError(f"{prog_name} active_splits must be in 1..{num_splits}, got {active}")
        _validate_positive_f32(scalars[4], name="attention_scale", prog=prog_name)

    operands = with_live_rows(
        (
            Operand("query", torch.bfloat16, f"[rows,{g.heads},576]"),
            _kv_cache_operand(g, "in"),
            Operand("page_table", torch.int32, "[batch,page_table_width]", align=4),
            Operand("cache_seqlens", torch.int32, "[batch]", align=4),
            Operand("cu_seqlens_q", torch.int32, "[batch+1]", align=4),
            Operand("attn", torch.bfloat16, f"[rows,{g.heads},512]", "out"),
            Operand("lse", torch.float32, f"[rows,{g.heads}]", "out"),
            Operand("scratch", torch.uint8, "[attention_scratch_bytes]", "scratch"),
        ),
        live_rows,
    )
    inner = _Ling33DraftSwaMlaAttention(g, max_rows, max_context, live_rows=live_rows)
    launch = _Ling33DraftSwaMlaAttentionLive(inner) if live_rows else inner
    return compile_program(
        launch,
        name=prog_name,
        operands=operands,
        scalars=(
            Scalar("rows"),
            Scalar("batch"),
            Scalar("page_table_width", "int64"),
            Scalar("active_splits"),
            Scalar("attention_scale", "float32"),
        ),
        key=("ling33_dspark_attn", g.heads, g.kv_cache, g.window_size, int(max_rows), int(max_context))
        + (("live_rows",) if live_rows else ()),
        scratch={"scratch": lambda rows: ling33_dspark_attention_layout(g, rows, max_context=max_context)["scratch_bytes"]},
        geometry={
            "family": "ling33",
            "component": "dspark",
            "heads": g.heads,
            "kv_cache": g.kv_cache,
            "kv_cache_tag": g.kv_cache_tag,
            "record_bytes": g.record_bytes,
            "page_rows": g.page_rows,
            "page_stride_bytes": g.page_stride_bytes,
            "window_size": g.window_size,
            "noncausal_block": True,
            "block_window": True,
            "softmax_scale": g.softmax_scale,
            "max_rows": int(max_rows),
            "max_context": int(max_context),
            **layout,
            **({"live_rows": True} if live_rows else {}),
        },
        validate_scalars=_validate,
        doc=compile_ling33_dspark_attn_aot.__doc__,
    )


def compile_ling33_dspark_attn_output_aot(
    g: Ling33DsparkGeometry = LING33_DSPARK,
    *,
    max_rows: int = 64,
    live_rows: bool = False,
    name: str | None = None,
) -> AotProgram:
    """Compile draft layer MLA output: ``uv = attn @ w_uv^T`` -> ``HeadGate`` -> ``dense``."""
    _check_geom(g)
    _check_live_rows(live_rows)
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows <= 0:
        raise ValueError(f"max_rows must be positive int, got {max_rows!r}")
    inner = _Ling33DraftAttnOutput(g)
    launch = _Ling33DraftAttnOutputLive(inner) if live_rows else inner
    operands = with_live_rows(
        (
            Operand("attn", torch.bfloat16, f"[rows,{g.heads},512]"),
            Operand("g_logits", torch.bfloat16, f"[rows,{g.heads}]"),
            Operand("w_uv", torch.bfloat16, f"[{g.heads},128,512]"),
            Operand("w_o", torch.bfloat16, f"[{g.hidden},{g.heads * 128}]"),
            Operand("out", torch.bfloat16, f"[rows,{g.hidden}]", "out"),
            Operand("scratch", torch.uint8, "[output_scratch_bytes]", "scratch"),
        ),
        live_rows,
    )
    prog_name = f"{g.name}_attn_output_h{g.heads}" if name is None else name
    return compile_program(
        launch,
        name=prog_name,
        operands=operands,
        scalars=(Scalar("rows"),),
        key=("ling33_dspark_attn_output", g.heads, g.hidden) + (("live_rows",) if live_rows else ()),
        scratch={"scratch": lambda rows: ling33_dspark_output_scratch_bytes(g, rows)},
        geometry={
            "family": "ling33",
            "component": "dspark",
            "heads": g.heads,
            "hidden": g.hidden,
            "output_gate": "head_wise",
            "max_rows": int(max_rows),
            **({"live_rows": True} if live_rows else {}),
        },
        validate_scalars=_make_rows_validator(prog_name, max_rows=max_rows),
        doc=compile_ling33_dspark_attn_output_aot.__doc__,
    )


def compile_ling33_dspark_add_rmsnorm_aot(
    g: Ling33DsparkGeometry = LING33_DSPARK,
    *,
    live_rows: bool = False,
    name: str | None = None,
) -> AotProgram:
    """Compile fused residual add (``deltas in {0, 1, 2}``) + RMSNorm (``H=4096, eps=1e-6``)."""
    _check_geom(g)
    _check_live_rows(live_rows)
    inner = _Ling33DraftAddRmsNorm(g.hidden, g.norm_eps)
    launch = _Ling33DraftAddRmsNormLive(inner) if live_rows else inner
    operands = with_live_rows(
        (
            Operand("residual", torch.bfloat16, f"[rows,{g.hidden}]", "inout"),
            Operand("delta0", torch.bfloat16, f"[rows,{g.hidden}]"),
            Operand("delta1", torch.bfloat16, f"[rows,{g.hidden}]"),
            Operand("weight", torch.bfloat16, f"[{g.hidden}]"),
            Operand("out", torch.bfloat16, f"[rows,{g.hidden}]", "out"),
        ),
        live_rows,
    )
    prog_name = f"{g.name}_add_rmsnorm" if name is None else name
    return compile_program(
        launch,
        name=prog_name,
        operands=operands,
        scalars=(Scalar("rows"), Scalar("deltas")),
        key=("ling33_dspark_add_rmsnorm", g.hidden, g.norm_eps) + (("live_rows",) if live_rows else ()),
        geometry={
            "family": "ling33",
            "component": "dspark",
            "hidden": g.hidden,
            "norm_eps": g.norm_eps,
            "norm_round": "f32",
            **({"live_rows": True} if live_rows else {}),
        },
        validate_scalars=_validate_add_rmsnorm_scalars,
        doc=compile_ling33_dspark_add_rmsnorm_aot.__doc__,
    )


def compile_ling33_dspark_router_aot(
    g: Ling33DsparkGeometry = LING33_DSPARK,
    *,
    max_rows: int = 64,
    live_rows: bool = False,
    name: str | None = None,
) -> AotProgram:
    """Compile fused 128-expert 8x16 group-4 top-4 sigmoid router with ``+1e-20 * 2.5`` renorm."""
    _check_geom(g)
    _check_live_rows(live_rows)
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows <= 0:
        raise ValueError(f"max_rows must be positive int, got {max_rows!r}")
    inner = _Ling33DraftRouter(g)
    launch = _Ling33DraftRouterLive(inner) if live_rows else inner
    operands = with_live_rows(
        (
            Operand("x", torch.bfloat16, f"[rows,{g.hidden}]"),
            Operand("w_gate", torch.bfloat16, f"[{g.num_experts},{g.hidden}]"),
            Operand("expert_bias", torch.float32, f"[{g.num_experts}]", align=4),
            Operand("topk_ids", torch.int32, f"[rows,{g.top_k}]", "out", align=4),
            Operand("topk_weights", torch.float32, f"[rows,{g.top_k}]", "out", align=4),
            Operand("scratch", torch.uint8, "[router_scratch_bytes]", "scratch"),
        ),
        live_rows,
    )
    prog_name = f"{g.name}_router" if name is None else name
    return compile_program(
        launch,
        name=prog_name,
        operands=operands,
        scalars=(Scalar("rows"),),
        key=("ling33_dspark_router", g.hidden, g.num_experts, g.top_k, g.n_group, g.topk_group, g.routed_scaling)
        + (("live_rows",) if live_rows else ()),
        scratch={"scratch": lambda rows: ling33_dspark_router_scratch_bytes(g, rows)},
        geometry={
            "family": "ling33",
            "component": "dspark",
            "hidden": g.hidden,
            "num_experts": g.num_experts,
            "top_k": g.top_k,
            "n_group": g.n_group,
            "topk_group": g.topk_group,
            "routed_scaling": g.routed_scaling,
            "max_rows": int(max_rows),
            **({"live_rows": True} if live_rows else {}),
        },
        validate_scalars=_make_rows_validator(prog_name, max_rows=max_rows),
        doc=compile_ling33_dspark_router_aot.__doc__,
    )


def compile_ling33_dspark_moe_aot(
    g: Ling33DsparkGeometry = LING33_DSPARK,
    *,
    max_rows: int = 64,
    live_rows: bool = False,
    name: str | None = None,
) -> AotProgram:
    """Compile bitwise batch-invariant BF16 routed MoE (``E=128, top_k=4, H=4096, I=1280``, NO clamp)."""
    _check_geom(g)
    _check_live_rows(live_rows)
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows <= 0:
        raise ValueError(f"max_rows must be positive int, got {max_rows!r}")
    inner = _Ling33DraftMoe(g)
    launch = _Ling33DraftMoeLive(inner) if live_rows else inner
    operands = with_live_rows(
        (
            Operand("x", torch.bfloat16, f"[rows,{g.hidden}]"),
            Operand("topk_ids", torch.int32, f"[rows,{g.top_k}]", align=4),
            Operand("topk_weights", torch.float32, f"[rows,{g.top_k}]", align=4),
            Operand("w_gate_up", torch.bfloat16, f"[{g.num_experts},{2 * g.moe_inter},{g.hidden}]"),
            Operand("w_down", torch.bfloat16, f"[{g.num_experts},{g.hidden},{g.moe_inter}]"),
            Operand("out", torch.bfloat16, f"[rows,{g.hidden}]", "out"),
            Operand("scratch", torch.uint8, "[moe_scratch_bytes]", "scratch"),
        ),
        live_rows,
    )
    prog_name = f"{g.name}_moe" if name is None else name
    return compile_program(
        launch,
        name=prog_name,
        operands=operands,
        scalars=(Scalar("rows"),),
        key=("ling33_dspark_moe", g.hidden, g.moe_inter, g.num_experts, g.top_k)
        + (("live_rows",) if live_rows else ()),
        scratch={"scratch": lambda rows: ling33_dspark_moe_scratch_bytes(g, rows)},
        geometry={
            "family": "ling33",
            "component": "dspark",
            "hidden": g.hidden,
            "moe_inter": g.moe_inter,
            "num_experts": g.num_experts,
            "top_k": g.top_k,
            "swiglu_limit": 0.0,
            "max_rows": int(max_rows),
            **({"live_rows": True} if live_rows else {}),
        },
        validate_scalars=_make_rows_validator(prog_name, max_rows=max_rows),
        doc=compile_ling33_dspark_moe_aot.__doc__,
    )


def compile_ling33_dspark_moe_grouped_aot(g: Ling33DsparkGeometry = LING33_DSPARK, *, max_rows: int = 64) -> AotProgram:
    """The routed experts as ``fp8_moe``'s grouped BF16 decode program (``LING33_DSPARK_EXPERTS``).

    It reads each expert a launch uses once per chunk of 64 of that expert's rows (the weights stream again for the
    next chunk), where :func:`compile_ling33_dspark_moe_aot` reads four experts a row. Gate and up are two
    ``[E, I, H]`` stacks (no packed pair), and the scratch is ``fp8_moe_scratch_bytes``. It rounds where that program
    does (gate, up, silu, product and each route's down to BF16, one FP32 sum in slot order), but its sums run on the
    tensor cores and its silu is one division, so a value may differ in its last BF16 bit, and where the four routes
    cancel, an output can be off by more than one BF16 step of its own size.
    """
    from .fp8_moe import LING33_DSPARK_EXPERTS as grouped
    from .fp8_moe import compile_fp8_moe_aot

    _check_geom(g)
    if (grouped.hidden, grouped.experts, grouped.top_k, grouped.intermediate) != (g.hidden, g.num_experts, g.top_k, g.moe_inter):
        raise ValueError("the ling33_dspark expert geometry is not this drafter's")
    return compile_fp8_moe_aot(grouped, route="decode", max_rows=max_rows, wire=False)


def compile_ling33_dspark_shared_ffn_aot(
    g: Ling33DsparkGeometry = LING33_DSPARK,
    *,
    max_rows: int = 64,
    live_rows: bool = False,
    name: str | None = None,
) -> AotProgram:
    """Compile unscaled shared expert FFN (``H=4096, I=1280``, NO clamp)."""
    _check_geom(g)
    _check_live_rows(live_rows)
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows <= 0:
        raise ValueError(f"max_rows must be positive int, got {max_rows!r}")
    inner = _Ling33DraftSharedFfn(g)
    launch = _Ling33DraftSharedFfnLive(inner) if live_rows else inner
    operands = with_live_rows(
        (
            Operand("x", torch.bfloat16, f"[rows,{g.hidden}]"),
            Operand("w_gate_up", torch.bfloat16, f"[{2 * g.shared_inter},{g.hidden}]"),
            Operand("w_down", torch.bfloat16, f"[{g.hidden},{g.shared_inter}]"),
            Operand("out", torch.bfloat16, f"[rows,{g.hidden}]", "out"),
            Operand("scratch", torch.uint8, "[shared_ffn_scratch_bytes]", "scratch"),
        ),
        live_rows,
    )
    prog_name = f"{g.name}_shared_ffn" if name is None else name
    return compile_program(
        launch,
        name=prog_name,
        operands=operands,
        scalars=(Scalar("rows"),),
        key=("ling33_dspark_shared_ffn", g.hidden, g.shared_inter) + (("live_rows",) if live_rows else ()),
        scratch={"scratch": lambda rows: ling33_dspark_shared_ffn_scratch_bytes(g, rows)},
        geometry={
            "family": "ling33",
            "component": "dspark",
            "hidden": g.hidden,
            "shared_inter": g.shared_inter,
            "swiglu_limit": 0.0,
            "max_rows": int(max_rows),
            **({"live_rows": True} if live_rows else {}),
        },
        validate_scalars=_make_rows_validator(prog_name, max_rows=max_rows),
        doc=compile_ling33_dspark_shared_ffn_aot.__doc__,
    )


def compile_ling33_dspark_markov_greedy_aot(
    g: Ling33DsparkGeometry = LING33_DSPARK,
    *,
    max_sequences: int = 64,
    live_rows: bool = False,
    name: str | None = None,
) -> AotProgram:
    """Compile 5-step vanilla Markov-256 greedy chain over ``[sequences, 5, 157184]`` FP32 base logits."""
    _check_geom(g)
    _check_live_rows(live_rows)
    if isinstance(max_sequences, bool) or not isinstance(max_sequences, int) or max_sequences <= 0:
        raise ValueError(f"max_sequences must be positive int, got {max_sequences!r}")
    inner = _Ling33DraftMarkovGreedy(g)
    launch = _Ling33DraftMarkovGreedyLive(inner) if live_rows else inner
    operands = with_live_rows(
        (
            Operand("base_logits", torch.float32, f"[sequences,{g.block_size},{g.vocab_size}]", align=4),
            Operand("w1", torch.bfloat16, f"[{g.vocab_size},{g.markov_rank}]"),
            Operand("w2", torch.bfloat16, f"[{g.vocab_size},{g.markov_rank}]"),
            Operand("anchors", torch.int32, "[sequences]", align=4),
            Operand("drafts", torch.int32, f"[sequences,{g.block_size}]", "out", align=4),
            Operand("scratch", torch.uint8, "[markov_scratch_bytes]", "scratch"),
        ),
        live_rows,
    )
    prog_name = f"{g.name}_markov_greedy" if name is None else name
    return compile_program(
        launch,
        name=prog_name,
        operands=operands,
        scalars=(Scalar("sequences"),),
        key=("ling33_dspark_markov_greedy", g.vocab_size, g.markov_rank, g.block_size)
        + (("live_rows",) if live_rows else ()),
        scratch={"scratch": lambda seqs: ling33_dspark_markov_scratch_bytes(g, seqs)},
        geometry={
            "family": "ling33",
            "component": "dspark",
            "vocab_size": g.vocab_size,
            "markov_rank": g.markov_rank,
            "block_size": g.block_size,
            "markov_head_type": "vanilla",
            "max_sequences": int(max_sequences),
            **({"live_rows": True} if live_rows else {}),
        },
        validate_scalars=_make_sequences_validator(prog_name, max_sequences=max_sequences),
        doc=compile_ling33_dspark_markov_greedy_aot.__doc__,
    )


def compile_ling33_dspark_confidence_aot(
    g: Ling33DsparkGeometry = LING33_DSPARK,
    *,
    max_sequences: int = 64,
    live_rows: bool = False,
    name: str | None = None,
) -> AotProgram:
    """Compile Markov confidence head ``sigmoid(dot(w, [hidden, w1[prev]]) + bias)``."""
    _check_geom(g)
    _check_live_rows(live_rows)
    if isinstance(max_sequences, bool) or not isinstance(max_sequences, int) or max_sequences <= 0:
        raise ValueError(f"max_sequences must be positive int, got {max_sequences!r}")
    inner = _Ling33DraftConfidence(g)
    launch = _Ling33DraftConfidenceLive(inner) if live_rows else inner
    operands = with_live_rows(
        (
            Operand("hidden", torch.bfloat16, f"[sequences,{g.block_size},{g.hidden}]"),
            Operand("w1", torch.bfloat16, f"[{g.vocab_size},{g.markov_rank}]"),
            Operand("weight", torch.bfloat16, f"[{g.confidence_dim}]"),
            Operand("bias", torch.bfloat16, "[1]"),
            Operand("anchors", torch.int32, "[sequences]", align=4),
            Operand("drafts", torch.int32, f"[sequences,{g.block_size}]", align=4),
            Operand("confidence", torch.float32, f"[sequences,{g.block_size}]", "out", align=4),
            Operand("confidence_raw", torch.float32, f"[sequences,{g.block_size}]", "out", align=4),
        ),
        live_rows,
    )
    prog_name = f"{g.name}_confidence" if name is None else name
    return compile_program(
        launch,
        name=prog_name,
        operands=operands,
        scalars=(Scalar("sequences"),),
        key=("ling33_dspark_confidence", g.hidden, g.markov_rank, g.block_size, g.vocab_size)
        + (("live_rows",) if live_rows else ()),
        geometry={
            "family": "ling33",
            "component": "dspark",
            "hidden": g.hidden,
            "markov_rank": g.markov_rank,
            "confidence_dim": g.confidence_dim,
            "block_size": g.block_size,
            "vocab_size": g.vocab_size,
            "confidence_head_with_markov": True,
            "confidence_head_pre_norm": True,
            "max_sequences": int(max_sequences),
            **({"live_rows": True} if live_rows else {}),
        },
        validate_scalars=_make_sequences_validator(prog_name, max_sequences=max_sequences),
        doc=compile_ling33_dspark_confidence_aot.__doc__,
    )


def ling33_dspark_program_inventory(
    g: Ling33DsparkGeometry = LING33_DSPARK,
    *,
    kv_caches: Sequence[str] = LING33_DSPARK_KV_FORMATS,
    decode_rows: Sequence[int] = (64, 128),
    prefill_rows: int = 4096,
    max_context: int = 4096,
    max_sequences: int = 64,
) -> dict[str, tuple[int, partial]]:
    """Complete AOT export inventory for ``Ling-3.3-flash-dspark`` (exact + ``_live`` twins).

    Returns ``{symbol_name: (capacity, compiler_partial)}`` with zero baked SM/L2 parameters.
    """
    _check_geom(g)
    items: dict[str, tuple[int, partial]] = {}

    # Shared KV-format-independent programs
    items[f"{g.name}_target_fuse_m{prefill_rows}"] = (
        prefill_rows,
        partial(compile_ling33_dspark_target_fuse_aot, g, max_rows=prefill_rows),
    )
    for cap in decode_rows:
        items[f"{g.name}_target_fuse_m{cap}"] = (
            cap,
            partial(compile_ling33_dspark_target_fuse_aot, g, max_rows=cap),
        )
        items[f"{g.name}_target_fuse_m{cap}_live"] = (
            cap,
            partial(compile_ling33_dspark_target_fuse_aot, g, max_rows=cap, live_rows=True),
        )
        items[f"{g.name}_attn_output_h{g.heads}_m{cap}"] = (
            cap,
            partial(compile_ling33_dspark_attn_output_aot, g, max_rows=cap),
        )
        items[f"{g.name}_attn_output_h{g.heads}_m{cap}_live"] = (
            cap,
            partial(compile_ling33_dspark_attn_output_aot, g, max_rows=cap, live_rows=True),
        )
        items[f"{g.name}_router_m{cap}"] = (
            cap,
            partial(compile_ling33_dspark_router_aot, g, max_rows=cap),
        )
        items[f"{g.name}_router_m{cap}_live"] = (
            cap,
            partial(compile_ling33_dspark_router_aot, g, max_rows=cap, live_rows=True),
        )
        items[f"{g.name}_moe_m{cap}"] = (
            cap,
            partial(compile_ling33_dspark_moe_aot, g, max_rows=cap),
        )
        items[f"{g.name}_moe_m{cap}_live"] = (
            cap,
            partial(compile_ling33_dspark_moe_aot, g, max_rows=cap, live_rows=True),
        )
        # No ``_live`` twin: the grouped program takes its live row count as a scalar only.
        items[f"{g.name}_moe_grouped_m{cap}"] = (
            cap,
            partial(compile_ling33_dspark_moe_grouped_aot, g, max_rows=cap),
        )
        items[f"{g.name}_shared_ffn_m{cap}"] = (
            cap,
            partial(compile_ling33_dspark_shared_ffn_aot, g, max_rows=cap),
        )
        items[f"{g.name}_shared_ffn_m{cap}_live"] = (
            cap,
            partial(compile_ling33_dspark_shared_ffn_aot, g, max_rows=cap, live_rows=True),
        )

    items[f"{g.name}_add_rmsnorm"] = (
        max(decode_rows),
        partial(compile_ling33_dspark_add_rmsnorm_aot, g),
    )
    items[f"{g.name}_add_rmsnorm_live"] = (
        max(decode_rows),
        partial(compile_ling33_dspark_add_rmsnorm_aot, g, live_rows=True),
    )
    items[f"{g.name}_markov_greedy_s{max_sequences}"] = (
        max_sequences,
        partial(compile_ling33_dspark_markov_greedy_aot, g, max_sequences=max_sequences),
    )
    items[f"{g.name}_markov_greedy_s{max_sequences}_live"] = (
        max_sequences,
        partial(compile_ling33_dspark_markov_greedy_aot, g, max_sequences=max_sequences, live_rows=True),
    )
    items[f"{g.name}_confidence_s{max_sequences}"] = (
        max_sequences,
        partial(compile_ling33_dspark_confidence_aot, g, max_sequences=max_sequences),
    )
    items[f"{g.name}_confidence_s{max_sequences}_live"] = (
        max_sequences,
        partial(compile_ling33_dspark_confidence_aot, g, max_sequences=max_sequences, live_rows=True),
    )

    # KV-format-specific programs
    for kv in kv_caches:
        gk = replace(g, kv_cache=kv)
        tag = gk.kv_cache_tag
        items[f"{g.name}_context_kv_{tag}_m{prefill_rows}"] = (
            prefill_rows,
            partial(compile_ling33_dspark_context_kv_aot, gk, max_rows=prefill_rows),
        )
        for cap in decode_rows:
            items[f"{g.name}_context_kv_{tag}_m{cap}"] = (
                cap,
                partial(compile_ling33_dspark_context_kv_aot, gk, max_rows=cap),
            )
            items[f"{g.name}_context_kv_{tag}_m{cap}_live"] = (
                cap,
                partial(compile_ling33_dspark_context_kv_aot, gk, max_rows=cap, live_rows=True),
            )
            items[f"{g.name}_attn_producer_h{g.heads}_{tag}_m{cap}"] = (
                cap,
                partial(compile_ling33_dspark_attn_producer_aot, gk, max_rows=cap),
            )
            items[f"{g.name}_attn_producer_h{g.heads}_{tag}_m{cap}_live"] = (
                cap,
                partial(compile_ling33_dspark_attn_producer_aot, gk, max_rows=cap, live_rows=True),
            )
            items[f"{g.name}_attn_h{g.heads}_{tag}_m{cap}"] = (
                cap,
                partial(compile_ling33_dspark_attn_aot, gk, max_rows=cap, max_context=max_context),
            )
            items[f"{g.name}_attn_h{g.heads}_{tag}_m{cap}_live"] = (
                cap,
                partial(compile_ling33_dspark_attn_aot, gk, max_rows=cap, max_context=max_context, live_rows=True),
            )

    return items
