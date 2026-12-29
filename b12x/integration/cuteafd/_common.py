"""Shared contract for the cuteafd DeepSeek V4 native AOT programs.

Every compile function in this package returns an :class:`AotProgram`: one
CuTe DSL program whose host ABI is ``(void *ptr..., <scalars>..., stream)``.
The ABI is recorded on the program (:attr:`AotProgram.abi`) so exporters can
validate the generated header against it, and so tests can launch the program
from torch tensors through the same pointer order the native engine uses.

Conventions shared by all programs:

* Pointers are raw device addresses; the caller owns every buffer, including
  scratch. Shapes in :class:`Operand` use the symbolic live row count ``rows``
  (the ``rows`` scalar) and the static geometry the program was compiled for.
  All buffers are dense row-major with the stated shape unless the operand
  says otherwise.
* Row and page counts are runtime scalars; no live request quantity enters a
  compile key. Pool-scaled offsets are computed in 64-bit arithmetic.
* Programs perform no allocation, host synchronization, or compilation at
  launch. Compile (and export) every program before CUDA graph capture.
* Exporting requires the retained IR, so compile under
  :func:`exportable_compilation` (it disables the b12x object caches for the
  duration of the call) before calling ``export_to_c``.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

import cutlass
import cutlass.cute as cute
import torch

from ._kda_contract import KDAGeometry

from b12x._lib.aot_host import pin_aot_host_target
from b12x._lib.compiler import KernelCompileSpec, compile as compile_cute
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils import current_cuda_stream, make_ptr

__all__ = [
    "AotProgram",
    "DSV4Geometry",
    "FLASH",
    "GLM53",
    "GLM54",
    "GLM54_LOOP",
    "GLM54Geometry",
    "GLM53_FLASH",
    "GLMFGeometry",
    "KDAGeometry",
    "GLMGeometry",
    "INKLING2_MINI",
    "INKLING2_SMALL",
    "Inkling2Geometry",
    "MIMO_V2_FLASH",
    "MIMO_V26_FLASH",
    "MIMO_V26_PRO",
    "MUSE_GLIMMER",
    "MUSE_GLIMMER_TP2",
    "MiMoGeometry",
    "MuseGlimmerGeometry",
    "NEMOCHONK_FLASH",
    "NEMOCHONK_NANO",
    "NemoChonkGeometry",
    "Operand",
    "PRO",
    "Scalar",
    "exportable_compilation",
    "validate_exported_header",
]


@dataclass(frozen=True)
class DSV4Geometry:
    """Static DeepSeek V4 model geometry baked into the exported programs.

    Only model constants live here; capacities are separate compile
    parameters and live counts are launch scalars.
    """

    name: str = "flash"
    hidden: int = 4096
    heads: int = 64
    q_lora_rank: int = 1024
    head_dim: int = 512
    nope_dim: int = 448
    rope_dim: int = 64
    o_groups: int = 8
    o_lora_rank: int = 1024
    index_heads: int = 64
    index_head_dim: int = 128
    index_topk: int = 512
    window: int = 128
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1.0e-6
    norm_eps: float = 1.0e-6
    moe_inter: int = 2048
    routed_experts: int = 256
    swiglu_limit: float = 10.0

    def __post_init__(self) -> None:
        if (self.head_dim, self.nope_dim, self.rope_dim) != (512, 448, 64):
            raise ValueError("DSV4 requires head/nope/rope dims 512/448/64")
        if self.hc_mult != 4:
            raise ValueError("DSV4 mHC requires hc_mult=4")
        if self.hidden not in (4096, 7168):
            raise ValueError("DSV4 hidden must be 4096 (Flash) or 7168 (Pro)")
        if (self.index_heads, self.index_head_dim) != (64, 128):
            raise ValueError("DSV4 indexer requires 64 heads of 128 dims")
        if self.heads % self.o_groups:
            raise ValueError("DSV4 heads must divide into o_groups")

    @property
    def mhc_split_k(self) -> int:
        """Partial rows per token of the mHC fn projection (2 * hidden / 128)."""
        return 2 * self.hidden // 128

    @property
    def o_group_width(self) -> int:
        return self.heads * self.head_dim // self.o_groups


FLASH = DSV4Geometry()
PRO = DSV4Geometry(
    name="pro", hidden=7168, heads=128, q_lora_rank=1536, o_groups=16,
    o_lora_rank=1024, index_topk=1024, moe_inter=3072, routed_experts=384,
)


@dataclass(frozen=True)
class GLMGeometry:
    """Static GLM 5.x (``glm_moe_dsa``) geometry baked into the ``glm_*`` programs.

    MLA with a 512-wide latent (q_lora 2048, nope 192, rope 64, v 256), the
    DSA indexer (32 heads x 128, top-2048, LayerNorm k), SwiGLU dense layers
    and a top-8 sigmoid router over 256 experts plus one shared expert.
    """

    name: str = "glm53"
    hidden: int = 6144
    heads: int = 64
    q_lora_rank: int = 2048
    kv_lora_rank: int = 512
    qk_nope_dim: int = 192
    qk_rope_dim: int = 64
    v_head_dim: int = 256
    index_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 2048
    dense_inter: int = 12288
    moe_inter: int = 2048
    routed_experts: int = 256
    norm_eps: float = 1.0e-5
    index_norm_eps: float = 1.0e-6
    page_rows: int = 64

    def __post_init__(self) -> None:
        if (self.kv_lora_rank, self.qk_rope_dim) != (512, 64):
            raise ValueError("GLM programs require the 512 latent + 64 RoPE record")
        if (self.index_head_dim, self.page_rows) != (128, 64):
            raise ValueError("GLM index cache requires 128-dim keys on 64-row pages")
        if self.qk_nope_dim % 64 or self.v_head_dim % 64 or self.hidden % 1024:
            raise ValueError("GLM projection widths must be multiples of 64 (hidden of 1024)")

    @property
    def qkv_a_width(self) -> int:
        """Joint ``[q_a_proj; kv_a_proj_with_mqa]`` output width."""
        return self.q_lora_rank + self.kv_lora_rank + self.qk_rope_dim

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_dim + self.qk_rope_dim

    @property
    def latent_dim(self) -> int:
        """Absorbed query / cache record width (latent + RoPE)."""
        return self.kv_lora_rank + self.qk_rope_dim

    @property
    def softmax_scale(self) -> float:
        return self.qk_head_dim ** -0.5

    @property
    def record_bytes(self) -> int:
        """FP8 latent record: 512 E4M3, 4 FP32 group scales, 64 BF16 RoPE."""
        return self.kv_lora_rank + 4 * (self.kv_lora_rank // 128) + 2 * self.qk_rope_dim

    @property
    def kv_page_bytes(self) -> int:
        return self.page_rows * self.record_bytes

    @property
    def index_page_bytes(self) -> int:
        return self.page_rows * (self.index_head_dim + 4)


GLM53 = GLMGeometry()


@dataclass(frozen=True)
class GLM54Geometry(GLMGeometry):
    """GLM 5.4 (``glm_loop``): GLM 5.3's widths with a Hadamard step in the DSA indexer.

    ``loop_window > 0`` is the attention of the second loop cycle: one index row holds the
    first cycle's top-k and then the ``loop_window`` newest rows of the cycle's own KV, both
    in one record pool, so one softmax covers both.
    """

    name: str = "glm54"
    index_hadamard: bool = True
    loop_window: int = 0

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.loop_window < 0 or self.loop_window % 64:
            raise ValueError("loop_window must be a non-negative multiple of the 64-candidate tile")

    @property
    def sparse_topk(self) -> int:
        return self.index_topk + self.loop_window


GLM54 = GLM54Geometry()
GLM54_LOOP = GLM54Geometry(name="glm54_loop", loop_window=128)


@dataclass(frozen=True)
class MiMoGeometry:
    """Static MiMo V2 (``mimo_v2_flash``) geometry baked into the ``mimo_*`` programs.

    Hybrid GQA: ``full`` layers (64 query / 4 KV heads, no sink, RoPE theta
    5e6) and 128-token sliding-window ``swa`` layers (64 / 8 heads, learned
    per-head sink, theta 1e4); QK head 192 with RoPE on its first 64 dims
    (NeoX halves), V head 128 scaled by ``v_scale``; SwiGLU dense layer 0 and
    a top-8 sigmoid router over 256 experts, no shared expert.

    KV records are BF16, one per token: every KV head's 192-wide key, then
    every head's 128-wide value (``record_elems``). Full layers keep records
    in a paged cache (``page_rows`` per page); SWA layers keep a per-sequence
    ring of ``ring_rows`` records (``ring_rows >= window + max verify rows -
    1`` so a rejected speculative suffix never overwrites a key the next step
    still needs).
    """

    name: str = "mimo_v2_flash"
    hidden: int = 4096
    heads: int = 64
    full_kv_heads: int = 4
    swa_kv_heads: int = 8
    qk_head_dim: int = 192
    v_head_dim: int = 128
    rope_dim: int = 64
    window: int = 128
    ring_rows: int = 256
    page_rows: int = 64
    v_scale: float = 0.707
    full_rope_theta: float = 5.0e6
    swa_rope_theta: float = 1.0e4
    dense_inter: int = 16384
    moe_inter: int = 2048
    routed_experts: int = 256
    top_k: int = 8
    norm_eps: float = 1.0e-5
    vocab_size: int = 152576
    # The router weight is stored FP32 (Flash: split into BF16 hi + lo) or
    # BF16 (V2.6 Pro: one BF16 product, FP32 accumulation).
    router_fp32: bool = True
    # Rows of each KV head's key in the qkv projection output: 192, or 256
    # when every key is zero-padded to whole 128-row blocks (V2.6 Pro: its
    # fused qkv_proj grid restarts per checkpoint TP shard; the padded layout
    # keeps every checkpoint 128x128 block on whole 128-row blocks).
    qkv_k_stride: int = 192

    def __post_init__(self) -> None:
        if (self.qk_head_dim, self.v_head_dim, self.rope_dim) != (192, 128, 64):
            raise ValueError("MiMo programs require QK/V/RoPE head dims 192/128/64")
        if self.heads % self.full_kv_heads or self.heads % self.swa_kv_heads:
            raise ValueError("query heads must divide into KV groups")
        if self.qkv_k_stride < self.qk_head_dim:
            raise ValueError("qkv_k_stride must hold a key head")
        if self.ring_rows < self.window or self.ring_rows & (self.ring_rows - 1):
            raise ValueError("ring_rows must be a power of two covering the window")

    def kv_heads(self, kind: str) -> int:
        return {"full": self.full_kv_heads, "swa": self.swa_kv_heads}[kind]

    def record_elems(self, kind: str) -> int:
        """BF16 elements of one token's KV record: K heads then V heads."""
        return self.kv_heads(kind) * (self.qk_head_dim + self.v_head_dim)

    def qkv_width(self, kind: str) -> int:
        """Joint ``[q_proj; k_proj; v_proj]`` output width (keys ``qkv_k_stride`` apart)."""
        return self.heads * self.qk_head_dim + self.kv_heads(kind) * (self.qkv_k_stride + self.v_head_dim)

    @property
    def softmax_scale(self) -> float:
        return self.qk_head_dim ** -0.5

    def rope_theta(self, kind: str) -> float:
        return {"full": self.full_rope_theta, "swa": self.swa_rope_theta}[kind]


MIMO_V2_FLASH = MiMoGeometry()
# V2.6 Flash MOPD: TP4 fused QKV, two unpadded SWA KV heads per shard.
MIMO_V26_FLASH = MiMoGeometry(
    name="mimo_v26_flash", full_rope_theta=1.0e7, norm_eps=1.0e-6, router_fp32=False,
)
# MiMo V2.6 Pro (``mimo_v2``, MiMoV2ForCausalLM): 128 query / 8 KV heads on
# both layer kinds, hidden 6144, 384 experts, BF16 router weight.
MIMO_V26_PRO = MiMoGeometry(
    name="mimo_v2_pro", hidden=6144, heads=128, full_kv_heads=8, swa_kv_heads=8, v_scale=0.612,
    full_rope_theta=1.0e7, swa_rope_theta=1.0e4, dense_inter=16384, routed_experts=384, router_fp32=False,
    qkv_k_stride=256,
)


@dataclass(frozen=True)
class MuseGlimmerGeometry:
    """Static Muse-Glimmer-1.5-30B (``muse_glimmer``) text geometry baked into ``muse_glimmer_*`` programs.

    52-layer dense 3:1 hybrid GQA (39 sliding-window layers with ``window=2048``
    and split-half full-128 RoPE ``theta=500000``, 13 full-attention NoPE layers
    at ``layer % 4 == 3``). Uniform D128 heads with 16:1 GQA ratio: 32 query /
    2 KV heads (TP1) or 16 query / 1 KV head (TP2), weightless per-head QK-norm
    (``rms_norm_eps=1e-5``) with query scale ``3.87``, no attention bias, no
    attention logit softcapping, no attention sinks, and elementwise BF16
    sigmoid attention output gating. Full layers use 64-token paged KV caches;
    sliding layers use per-slot circular append rings of ``ring_rows`` records
    (``align64(window + decode_rows)`` = 2112 for ``decode_rows <= 64``).
    """

    name: str = "muse_glimmer"
    hidden: int = 6656
    heads: int = 32
    kv_heads: int = 2
    head_dim: int = 128
    window: int = 2048
    ring_rows: int = 2112
    page_rows: int = 64
    rope_theta: float = 500_000.0
    qk_scale: float = 3.87
    rms_norm_eps: float = 1.0e-5
    post_norm_eps: float = 1.0e-8
    intermediate: int = 19968
    vocab_size: int = 202048
    num_layers: int = 52
    output_multiplier: float = 0.19611613513818404
    final_logit_softcapping: float = 20.0

    def __post_init__(self) -> None:
        if self.head_dim != 128:
            raise ValueError("Muse-Glimmer programs require head_dim == 128")
        if self.heads <= 0 or self.kv_heads <= 0 or self.heads % self.kv_heads:
            raise ValueError("Muse-Glimmer query heads must be a positive multiple of kv_heads")
        if self.heads // self.kv_heads != 16:
            raise ValueError(
                f"Muse-Glimmer requires 16:1 GQA ratio, got {self.heads}/{self.kv_heads}"
            )
        if self.page_rows != 64:
            raise ValueError("Muse-Glimmer programs require page_rows == 64")
        if self.window <= 0 or self.ring_rows < self.window or self.ring_rows % self.page_rows:
            raise ValueError("Muse-Glimmer ring_rows must be page-aligned and >= window")
        if not math.isfinite(self.qk_scale) or self.qk_scale <= 0.0:
            raise ValueError("Muse-Glimmer qk_scale must be finite and positive")
        if not math.isfinite(self.rms_norm_eps) or self.rms_norm_eps <= 0.0:
            raise ValueError("Muse-Glimmer rms_norm_eps must be finite and positive")
        if not math.isfinite(self.rope_theta) or self.rope_theta <= 0.0:
            raise ValueError("Muse-Glimmer rope_theta must be finite and positive")

    @property
    def gqa_ratio(self) -> int:
        return self.heads // self.kv_heads

    @property
    def softmax_scale(self) -> float:
        return self.head_dim ** -0.5

    @property
    def q_width(self) -> int:
        return self.heads * self.head_dim

    @property
    def kv_width(self) -> int:
        return self.kv_heads * self.head_dim

    @property
    def record_elems(self) -> int:
        """BF16 elements of one token's KV record: K heads then V heads."""
        return 2 * self.kv_heads * self.head_dim


MUSE_GLIMMER = MuseGlimmerGeometry()
MUSE_GLIMMER_TP2 = MuseGlimmerGeometry(
    name="muse_glimmer_tp2", heads=16, kv_heads=1, intermediate=9984,
)


@dataclass(frozen=True)
class Inkling2Geometry:
    """Static Inkling 2 Small (``inkling2``) attention geometry baked into the ``inkling2_*`` programs.

    48 query / 8 KV heads of 128 on every layer; no RoPE (positions enter only
    through the relative bias). ``local`` layers attend a ``window`` of 1024
    keys with a per-(token, head) bias table of ``window`` distances; ``global``
    layers attend every key with a table of ``rel_extent`` distances (zero
    bias beyond). Every layer has one unscaled attention sink per (token,
    head). KV records are BF16, one per token: every KV head's key, then every
    head's value (``record_elems``). Global layers keep records in a paged
    cache (``page_rows`` per page); local layers keep a per-sequence ring of
    ``ring_rows`` records: the window plus one 64-row decode step, page
    aligned, the engine's ``swa_ring(window, 64, 64)`` (slot ``pos %
    ring_rows``; the kernel's modulus must equal the engine's).
    """

    name: str = "inkling2"
    hidden: int = 4608
    heads: int = 48
    kv_heads: int = 8
    head_dim: int = 128
    window: int = 1024
    rel_extent: int = 1024
    ring_rows: int = 1088
    page_rows: int = 64

    def __post_init__(self) -> None:
        if self.head_dim != 128:
            raise ValueError("Inkling 2 programs require head dim 128")
        if self.heads % self.kv_heads:
            raise ValueError("query heads must divide into KV groups")
        if self.ring_rows <= self.window or self.ring_rows % self.page_rows:
            raise ValueError("ring_rows must cover the window plus a step, in whole pages")

    def extent(self, kind: str) -> int:
        """Distances of one bias row: the window (local) or ``rel_extent`` (global)."""
        return {"local": self.window, "global": self.rel_extent}[kind]

    @property
    def record_elems(self) -> int:
        return self.kv_heads * 2 * self.head_dim

    @property
    def softmax_scale(self) -> float:
        return self.head_dim ** -0.5


INKLING2_SMALL = Inkling2Geometry()
INKLING2_MINI = Inkling2Geometry(
    name="inkling2_mini", hidden=2304, heads=24, kv_heads=8, head_dim=128,
    window=1024, rel_extent=1024, ring_rows=1088, page_rows=64,
)


@dataclass(frozen=True)
class GLMFGeometry:
    """Static GLM 5.3 Flash (``glm5_next``) geometry baked into the ``glmf_*`` programs.

    Hybrid attention: Kimi Delta Attention layers (``kda_heads`` x 128,
    short convolution ``conv_kernel`` over q/k/v, per-key decay gate bounded
    below by ``gate_lower_bound``, FP32 recurrent state) and MLA layers
    without RoPE (``mla_use_nope``: q_lora 1536, a 512 latent, qk/v heads of
    256; the absorbed query is 512 wide and the FP8 latent record is 528
    bytes: 512 E4M3 then 4 FP32 group scales) with a DSA indexer over 4-token
    key pools. Four mHC streams (``hc_mult``) around every sublayer, an
    unweighted stream mean before the final norm; SwiGLU clamped at
    ``swiglu_limit`` in dense, shared and routed experts; a top-8 sigmoid
    router over 288 experts plus one shared expert.
    """

    name: str = "glm53_flash"
    hidden: int = 4096
    heads: int = 64
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512
    qk_nope_dim: int = 256
    v_head_dim: int = 256
    index_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 2048
    index_kpool: int = 4
    kda_heads: int = 64
    kda_head_dim: int = 128
    conv_kernel: int = 4
    gate_lower_bound: float = -5.0
    dense_inter: int = 12288
    moe_inter: int = 2048
    routed_experts: int = 288
    top_k: int = 8
    swiglu_limit: float = 10.0
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1.0e-6
    norm_eps: float = 1.0e-5
    index_norm_eps: float = 1.0e-6
    page_rows: int = 64

    def __post_init__(self) -> None:
        if (self.kv_lora_rank, self.kda_head_dim, self.conv_kernel) != (512, 128, 4):
            raise ValueError("GLM Flash programs require the 512 latent, 128-wide KDA heads and a 4-tap conv")
        if self.hc_mult != 4 or self.hidden % 2048:
            raise ValueError("GLM Flash programs require 4 mHC streams and hidden % 2048 == 0")

    # MLA (the GLMGeometry names the shared GLM programs read).
    qk_rope_dim: int = 0

    @property
    def qkv_a_width(self) -> int:
        """Joint ``[q_a_proj; kv_a_proj_with_mqa]`` output width (no RoPE key)."""
        return self.q_lora_rank + self.kv_lora_rank

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_dim

    @property
    def latent_dim(self) -> int:
        return self.kv_lora_rank

    @property
    def softmax_scale(self) -> float:
        return self.qk_head_dim ** -0.5

    @property
    def record_bytes(self) -> int:
        """FP8 latent record: 512 E4M3 then 4 FP32 group scales."""
        return self.kv_lora_rank + 4 * (self.kv_lora_rank // 128)

    @property
    def kv_page_bytes(self) -> int:
        return self.page_rows * self.record_bytes

    @property
    def sparse_topk(self) -> int:
        """Selected slots per row: ``index_topk`` plus the open tail pool, padded to 64."""
        return -(-(self.index_topk + self.index_kpool - 1) // 64) * 64

    # KDA
    @property
    def kda_width(self) -> int:
        """Per-projection KDA width (q, k, v, decay gate, output gate)."""
        return self.kda_heads * self.kda_head_dim

    @property
    def kda_in_width(self) -> int:
        """``[q; k; v; f_a; g_a; b]`` in-projection rows."""
        return 3 * self.kda_width + 2 * self.kda_head_dim + self.kda_heads

    @property
    def kda_state_bytes(self) -> int:
        """FP32 recurrent state of one sequence in one layer, ``[heads, v, k]``."""
        return self.kda_heads * self.kda_head_dim * self.kda_head_dim * 4

    @property
    def conv_state_bytes(self) -> int:
        """BF16 short-conv state of one sequence in one layer: the last 3 q/k/v inputs."""
        return (self.conv_kernel - 1) * 3 * self.kda_width * 2


GLM53_FLASH = GLMFGeometry()


class QwenHybridGeometry:
    """Operator dimensions shared by dense Qwen and Flash Next; no mHC/MoE fields."""

    # GDN
    @property
    def gdn_key_width(self) -> int:
        return self.gdn_key_heads * self.gdn_head_dim

    @property
    def gdn_value_width(self) -> int:
        return self.gdn_value_heads * self.gdn_head_dim

    @property
    def gdn_conv_width(self) -> int:
        """Short-conv channels ``[q; k; v]``."""
        return 2 * self.gdn_key_width + self.gdn_value_width

    @property
    def gdn_in_width(self) -> int:
        """``[in_proj_qkv; in_proj_z; in_proj_b; in_proj_a]`` in-projection rows."""
        return self.gdn_conv_width + self.gdn_value_width + 2 * self.gdn_value_heads

    @property
    def gdn_state_bytes(self) -> int:
        """FP32 recurrent state of one sequence in one layer."""
        return self.gdn_value_heads * self.gdn_head_dim * self.gdn_head_dim * 4

    @property
    def gdn_conv_state_bytes(self) -> int:
        """BF16 short-conv state of one sequence in one layer: the last 3 q/k/v inputs."""
        return (self.conv_kernel - 1) * self.gdn_conv_width * 2

    @property
    def record_bytes(self) -> int:
        """BF16 KV record of one token: K ``[kv_heads, head_dim]`` then V."""
        return 2 * self.kv_heads * self.head_dim * 2

    @property
    def kv_page_bytes(self) -> int:
        return self.page_rows * self.record_bytes

    def kv_record_bytes(self, kv_format: str = "bf16") -> int:
        """Bytes of one physical token KV record (BF16, FP8, K3 integer, or BMS sealkv_i4)."""
        from b12x.attention._shared.gqa_int_cache import GQA_ALL_INT_FORMATS, integer_record_layout

        if kv_format in ("i4mr", "i8:i4mr"):
            raise ValueError(
                f"rotated BMS KV format {kv_format!r} (+RHT_128) is not yet supported for Qwen"
            )
        if kv_format in GQA_ALL_INT_FORMATS:
            return integer_record_layout(self.kv_heads, self.head_dim, self.head_dim, kv_format).record_bytes
        if kv_format == "bf16":
            return self.record_bytes
        if kv_format == "fp8":
            # The kernels load and store records 16 bytes at a time: one KV head (520 bytes) is padded to 528.
            return -(-2 * self.kv_heads * (self.head_dim + 4) // 16) * 16
        raise ValueError(f"unsupported Qwen KV format: {kv_format}")

    def kv_page_stride_bytes(self, kv_format: str = "bf16") -> int:
        """Bytes of one physical KV page (includes 4 sealkv_i4 block headers for BMS formats)."""
        from b12x.attention._shared.gqa_int_cache import GQA_BMS_FORMATS, integer_page_layout

        if kv_format in GQA_BMS_FORMATS:
            return integer_page_layout(
                self.kv_heads, self.head_dim, self.head_dim, kv_format, page_rows=self.page_rows
            ).page_stride_bytes
        return self.page_rows * self.kv_record_bytes(kv_format)

    @property
    def softmax_scale(self) -> float:
        return self.head_dim ** -0.5


@dataclass(frozen=True)
class Qwen4Geometry(QwenHybridGeometry):
    """Static Qwen 3.8 Flash Next (``qwen4_exp``) geometry baked into the ``qwen4_*`` programs.

    48 layers: Gated DeltaNet (GDN) linear attention with every fourth layer
    full attention. GDN: ``gdn_key_heads`` x 128 query/key heads shared by
    ``gdn_value_heads`` x 128 value heads (value head ``h`` reads key head
    ``h // 3``), a 4-tap causal conv + SiLU over ``[q; k; v]``, L2-normalized
    q/k, per-head decay ``-exp(A_log) * softplus(a + dt_bias)`` and write
    strength ``sigmoid(b)``, FP32 recurrent state, a gated RMSNorm with a
    *sigmoid* gate ``z`` (weight used as ``w``, not ``1 + w``). Full
    attention: GQA 24 query heads / 2 KV heads of 256, per-head
    ``[q | gate]`` rows in q_proj, q/k RMSNorm (``1 + w``), NeoX RoPE on the
    first ``rope_dim`` (64) dims (theta 1e7; the interleaved mRoPE sections
    reduce to plain RoPE for text), a sigmoid output gate, and the QSA
    indexer: ``index_heads`` query heads and one key of 128, 4-token key
    blocks (mean of raw keys, then ``1 + w`` RMSNorm, then RoPE at the
    block's first position), score ``sum_h relu(q_h . k) / sqrt(128)``, the
    top ``index_budget / index_block`` blocks plus the open tail (every token
    up to ``index_budget + index_block - 1``). Low-rank gated
    hyper-connections (``hc_count`` BF16 streams of ``hidden``, rank
    ``hc_lowrank``) around every sublayer, no final norm (the stream mixer
    feeds lm_head). MoE: softmax top-10 of 512 experts (renormalized), one
    shared expert with a sigmoid gate, SiLU without a clamp. PLE (layer 1):
    16 hashed n-gram rows of 160 per token, key/value projections gating each
    stream, and a dilated (``ngram_size``) depthwise conv of ``ple_conv``
    taps.
    """

    name: str = "qwen38_flash_next"
    hidden: int = 2560
    hc_count: int = 4
    hc_lowrank: int = 320
    heads: int = 24
    kv_heads: int = 2
    head_dim: int = 256
    rope_dim: int = 64
    rope_theta: float = 10_000_000.0
    index_heads: int = 4
    index_head_dim: int = 128
    index_budget: int = 2048
    index_block: int = 4
    gdn_key_heads: int = 16
    gdn_value_heads: int = 48
    gdn_head_dim: int = 128
    conv_kernel: int = 4
    moe_inter: int = 640
    shared_inter: int = 640
    routed_experts: int = 512
    top_k: int = 10
    vocab: int = 248320
    norm_eps: float = 1.0e-6
    ple_dim: int = 2560
    ple_rows: int = 16
    ple_row_dim: int = 160
    ple_conv: int = 4
    ngram_size: int = 3
    page_rows: int = 64

    def __post_init__(self) -> None:
        if (self.gdn_head_dim, self.conv_kernel, self.hc_count) != (128, 4, 4):
            raise ValueError("Qwen4 programs require 128-wide GDN heads, a 4-tap conv and 4 streams")
        if self.gdn_value_heads % self.gdn_key_heads or self.heads % self.kv_heads:
            raise ValueError("GDN value heads and attention heads must group evenly")

    @property
    def hc_width(self) -> int:
        """Features of all streams of one row: ``hc_count * hidden``."""
        return self.hc_count * self.hidden

    # Full attention
    @property
    def attn_in_width(self) -> int:
        """``[q_proj (q|gate per head); k_proj; v_proj; indexer.index_qk_proj]`` rows."""
        return (2 * self.heads * self.head_dim + 2 * self.kv_heads * self.head_dim
                + (self.index_heads + 1) * self.index_head_dim)

    @property
    def index_blocks(self) -> int:
        """Selected key blocks per row past the dense limit."""
        return self.index_budget // self.index_block

    @property
    def dense_limit(self) -> int:
        """Visible tokens up to which every token is selected."""
        return self.index_budget + self.index_block - 1

    @property
    def sparse_topk(self) -> int:
        """Selected slots per row: the budget plus the open tail, padded to 64."""
        return -(-self.dense_limit // 64) * 64

    # PLE
    @property
    def ple_state_rows(self) -> int:
        """Rows of the dilated PLE conv state: ``(ple_conv - 1) * ngram_size``."""
        return (self.ple_conv - 1) * self.ngram_size


@dataclass(frozen=True)
class Qwen4MoeGeometry(Qwen4Geometry):
    """Official Qwen4-35B-A3B geometry. All nonexpert projections consume BF16 weights."""

    name: str = "qwen4_moe"
    hidden: int = 2048
    hc_lowrank: int = 256
    heads: int = 16
    gdn_value_heads: int = 32
    moe_inter: int = 512
    shared_inter: int = 512
    routed_experts: int = 256
    top_k: int = 8
    ple_dim: int = 2048
    ple_row_dim: int = 128


def qwen_core_name(geometry: QwenHybridGeometry, op: str) -> str:
    if isinstance(geometry, Qwen4MoeGeometry):
        return ("qwen4moe2_" if geometry.kv_heads == 1 else "qwen4moe_") + op
    return "qwen4_" + op


@dataclass(frozen=True)
class QwenDenseGeometry(QwenHybridGeometry):
    """Dense Qwen3.5/3.8 operators with unrestricted full GQA and no indexer."""

    name: str = "qwen35_9b"
    hidden: int = 4096
    intermediate: int = 12288
    heads: int = 16
    kv_heads: int = 4
    head_dim: int = 256
    rope_dim: int = 64
    rope_theta: float = 10_000_000.0
    gdn_key_heads: int = 16
    gdn_value_heads: int = 32
    gdn_head_dim: int = 128
    conv_kernel: int = 4
    norm_eps: float = 1.0e-6
    vocab: int = 248320
    page_rows: int = 64

    def __post_init__(self) -> None:
        if (self.gdn_head_dim, self.conv_kernel, self.head_dim, self.rope_dim) != (128, 4, 256, 64):
            raise ValueError("dense Qwen requires GDN128/conv4/GQA256/RoPE64")
        if min(self.hidden, self.intermediate, self.heads, self.kv_heads,
               self.gdn_key_heads, self.gdn_value_heads) <= 0:
            raise ValueError("dense Qwen operator dimensions must be positive")
        if self.gdn_value_heads % self.gdn_key_heads or self.heads % self.kv_heads:
            raise ValueError("GDN value heads and attention heads must group evenly")

    @property
    def attn_in_width(self) -> int:
        """Per-head [query | gate], followed by K and V; no index projections."""
        return 2 * (self.heads + self.kv_heads) * self.head_dim


QWEN35_9B = QwenDenseGeometry()
QWEN38_27B = QwenDenseGeometry(name="qwen38_27b", hidden=5120, intermediate=17408,
                              heads=24, gdn_value_heads=48)


QWEN38_FLASH_NEXT = Qwen4Geometry()
QWEN4_MOE = Qwen4MoeGeometry()


@dataclass(frozen=True)
class NemoChonkGeometry:
    """Static Mistral 5 NemoChonk geometry baked into the ``nemochonk_*`` programs.

    Rank-3 Householder Gated Delta Product (GDP) linear attention:
    ``gdp_heads`` equal Q/K/V heads with unpadded ``gdp_k_dim=128``,
    ``gdp_v_dim=64``, ``gdp_householder=3`` Householder updates per token,
    width-4 causal depthwise conv1d + FP32 SiLU over ``[q | k | v]``
    (``gdp_conv_width = gdp_heads * 704``), FP32 log-decay with optional
    ``decay_lower_bound`` (``None`` Nano, ``-20.0`` Flash), FP32 beta sigmoid,
    and per-head ``RMSNormGated(group_size=64, norm_before_gate=False, silu)``.
    """

    name: str = "nemochonk_nano"
    hidden: int = 3072
    gdp_heads: int = 24
    gdp_k_dim: int = 128
    gdp_v_dim: int = 64
    gdp_householder: int = 3
    conv_kernel: int = 4
    decay_lower_bound: float | None = None
    norm_eps: float = 1.0e-5
    l2_eps: float = 1.0e-6

    def __post_init__(self) -> None:
        if (self.gdp_k_dim, self.gdp_v_dim, self.gdp_householder, self.conv_kernel) != (128, 64, 3, 4):
            raise ValueError("NemoChonk GDP requires dk=128, dv=64, householder=3, conv_kernel=4")
        if self.hidden <= 0 or self.gdp_heads <= 0:
            raise ValueError("NemoChonk hidden and gdp_heads must be positive")
        if self.hidden % 64:
            raise ValueError("NemoChonk hidden must be divisible by 64")
        if self.decay_lower_bound is not None and not math.isfinite(self.decay_lower_bound):
            raise ValueError("decay_lower_bound must be finite when set")

    @property
    def gdp_q_width(self) -> int:
        return self.gdp_heads * self.gdp_k_dim

    @property
    def gdp_k_width(self) -> int:
        return self.gdp_heads * self.gdp_householder * self.gdp_k_dim

    @property
    def gdp_v_width(self) -> int:
        return self.gdp_heads * self.gdp_householder * self.gdp_v_dim

    @property
    def gdp_conv_width(self) -> int:
        """Short-conv channels ``[q; k; v]`` = ``gdp_heads * 704``."""
        return self.gdp_q_width + self.gdp_k_width + self.gdp_v_width

    @property
    def gdp_value_width(self) -> int:
        """Output/gate width ``gdp_heads * 64``."""
        return self.gdp_heads * self.gdp_v_dim

    @property
    def gdp_decay_width(self) -> int:
        return self.gdp_heads

    @property
    def gdp_beta_width(self) -> int:
        return self.gdp_heads * self.gdp_householder

    @property
    def gdp_in_width(self) -> int:
        """Fused ``[wq; wk; wv; wo_gate; w_decay; w_beta]`` output width = ``gdp_heads * 772``."""
        return self.gdp_conv_width + self.gdp_value_width + self.gdp_decay_width + self.gdp_beta_width

    @property
    def gdp_state_bytes(self) -> int:
        """FP32 recurrent state of one sequence in one layer: ``H * 64 * 128 * 4``."""
        return self.gdp_heads * self.gdp_v_dim * self.gdp_k_dim * 4

    @property
    def gdp_conv_state_bytes(self) -> int:
        """BF16 short-conv state of one sequence in one layer: ``3 * (H * 704) * 2``."""
        return (self.conv_kernel - 1) * self.gdp_conv_width * 2


NEMOCHONK_NANO = NemoChonkGeometry()
NEMOCHONK_FLASH = NemoChonkGeometry(
    name="nemochonk_flash",
    hidden=5632,
    gdp_heads=40,
    decay_lower_bound=-20.0,
)


def qwen4_tp2_half(g: Qwen4Geometry = QWEN38_FLASH_NEXT) -> Qwen4Geometry:
    """One GPU of a two-GPU split of Qwen4 / Qwen4 MoE's attention heads, GDN heads and shared-expert inner axis.

    Each GPU holds one KV head with its query heads, half of the GDN key heads with their value
    heads, and half of the shared inner axis. The residual, the hyper-connections and the indexer
    (one key head) stay whole on both; the output projections and the shared down give partial
    sums. Two KV heads allow two GPUs, no more."""
    if g.kv_heads != 2 or g.gdn_key_heads % 2 or g.shared_inter % 2:
        raise ValueError("the two-GPU split needs two KV heads, even GDN key heads and an even shared inner axis")
    return replace(g, name=f"{g.name}_tp2", heads=g.heads // 2, kv_heads=1, gdn_key_heads=g.gdn_key_heads // 2,
                   gdn_value_heads=g.gdn_value_heads // 2, shared_inter=g.shared_inter // 2)


QWEN4_MOE_TP2 = qwen4_tp2_half(QWEN4_MOE)


# Qwen4 MoE's fixed BF16 projections: decode/verify row tiles per weight shape [N, K]
# (``RowTiledBf16Projection`` entries). Every entry retiles ``prefill_config``'s K16 MMA
# accumulation, so a single token, verify rows and prefill keep one per-element K order
# (bitwise identical); rows past the last entry run ``prefill_config``. Shapes left out keep
# ``prefill_config`` at every row count. Measured by
# benchmarks/bench_cuteafd_qwen4moe_decode_tiles.py (RTX PRO 6000, L2-cold).
QWEN4_MOE_DECODE_TILES: dict[tuple[int, int], tuple] = {
    (260, 8192): ((64, 2, 2, 32, 16, 8),),
    (256, 8192): ((64, 2, 2, 32, 16, 8),),
    (8192, 256): ((16, 1, 4, 16, 64, 9), (32, 2, 2, 32, 64, 8), (64, 2, 2, 64, 64, 6)),
    (2048, 4096): ((16, 1, 4, 16, 32, 10), (32, 2, 2, 32, 32, 10), (64, 2, 2, 64, 64, 6)),
    (1025, 2048): ((16, 1, 4, 16, 32, 10), (32, 2, 2, 32, 32, 10), (64, 2, 2, 64, 64, 6)),
    (2048, 512): ((16, 1, 4, 16, 32, 10), (32, 2, 2, 32, 32, 10), (64, 2, 2, 64, 64, 6)),
    # Wide in_proj shapes (#552 stage 4): prefill_config's 128 columns launch only N / 128 CTAs
    # (97 for GDN in_proj on 188 SMs); 16-row tiles of 32 or 64 columns fill the GPU. Rows past 16
    # keep prefill_config.
    (12352, 2048): ((16, 1, 2, 16, 32, 6, 128),),  # GDN in_proj: 38.9 -> 36.9 us at 1-8 rows
    (9856, 2048): ((16, 1, 4, 16, 64, 6, 64),),    # attention in_proj: 32.8 -> 28.7 us
    (10240, 2048): ((16, 1, 1, 16, 32, 6, 64),),   # PLE key|value: 32.8 -> 30.7 us
    # Compact-core GDN a|b projection [64, 2048]: uniform tile_m=16, tile_n=8, tile_k=128
    # across all decode/verify widths (Q=1..64 and live_cap64), keeping exact K16 MMA order.
    (64, 2048): ((64, 1, 1, 16, 8, 8, 128),),
}


def qwen4moe_decode_tiles(n: int, k: int, *, head_split: bool = False) -> tuple:
    """``QWEN4_MOE_DECODE_TILES`` (or ``QWEN4_MOE_TP2_DECODE_TILES`` when ``head_split=True``)
    entry for a fixed Qwen4 MoE BF16 projection, else ``()``."""
    key = (int(n), int(k))
    if head_split:
        return QWEN4_MOE_TP2_DECODE_TILES.get(key, QWEN4_MOE_DECODE_TILES.get(key, ()))
    return QWEN4_MOE_DECODE_TILES.get(key, ())


# Two-GPU head-split ("qwen4moe2", kv_heads == 1) fixed BF16 / FP32-partial projections:
# scoped separately from whole-width QWEN4_MOE_DECODE_TILES so shapes shared with whole-width
# programs (notably (2048, 2048), used by whole qwen4moe_mtp_feedback) stay 100% unchanged.
# Measured by benchmarks/bench_cuteafd_qwen4moe_decode_tiles.py --head-split --wide-rows
# (RTX PRO 6000 SM120, L2-cold, 32 launches/sample x 15 interleaved iters, 0 bit mismatches).
QWEN4_MOE_TP2_DECODE_TILES: dict[tuple[int, int], tuple] = {
    (6176, 2048): ((16, 1, 4, 16, 64, 6), (32, 2, 2, 32, 64, 8), (64, 2, 2, 64, 64, 6)),  # GDN in_proj (BF16)
    (5248, 2048): ((32, 1, 4, 16, 32, 6), (64, 2, 2, 32, 64, 8)),                          # attention in_proj (BF16)
    (2048, 2048): ((32, 1, 4, 16, 32, 6, 128), (64, 2, 2, 32, 32, 4, 128)),                # GDN & attn o_proj (FP32)
    (513, 2048): ((64, 1, 2, 16, 16, 6, 128),),                                             # shared gate|up|gate (BF16)
    (2048, 256): ((32, 1, 4, 16, 32, 2, 128), (64, 2, 2, 32, 16, 2, 128)),                 # shared down (FP32)
}


# Fixed K partitions (``_qwen4moe_splitk``) for the Qwen4 MoE projections whose decode launches leave
# most SMs idle: the same contiguous K groups at every row count, folded in increasing part order.
# Changes the FP32 summation order from the unsplit kernel (fidelity-qualified, #552 stage 2).
# Parts from back-to-back L2-cold site timing (benchmarks/bench_cuteafd_qwen4moe_splitk.py); the
# o_proj [2048, 4096] and shared down [2048, 512] sites run slower split and stay unsplit.
QWEN4_MOE_SPLIT_K: dict[tuple[int, int], int] = {
    (260, 8192): 16,  # HC down + inject (13.1 -> 5.2 us a call at C1)
    (256, 8192): 16,  # HC final mixer down
    (1025, 2048): 4,  # shared expert gate|up|gate (5.9 -> 5.2 us)
    (256, 2048): 4,   # router (6.5 -> 3.2 us)
}


def qwen4moe_split_k(n: int, k: int) -> int:
    """``QWEN4_MOE_SPLIT_K`` parts for a Qwen4 MoE BF16 projection, else 1 (unsplit)."""
    return QWEN4_MOE_SPLIT_K.get((int(n), int(k)), 1)


_TORCH_TO_CUTE = {
    torch.bfloat16: cutlass.BFloat16,
    torch.float16: cutlass.Float16,
    torch.float32: cutlass.Float32,
    torch.int8: cutlass.Int8,
    torch.int16: cutlass.Int16,
    torch.int32: cutlass.Int32,
    torch.int64: cutlass.Int64,
    torch.uint8: cutlass.Uint8,
    torch.uint32: cutlass.Uint32,
    torch.float8_e4m3fn: cutlass.Float8E4M3FN,
}


@dataclass(frozen=True)
class Operand:
    """One pointer argument of an exported program.

    ``dtype`` is the element type the kernel reads or writes through the
    pointer, ``shape`` a human/machine readable shape using ``rows`` for the
    live row count, ``role`` one of ``in``, ``out``, ``inout`` or ``scratch``,
    and ``align`` the byte alignment the compiled code assumes.
    """

    name: str
    dtype: torch.dtype
    shape: str
    role: str = "in"
    align: int = 16
    note: str = ""

    @property
    def cute_dtype(self):
        return _TORCH_TO_CUTE[self.dtype]


@dataclass(frozen=True)
class Scalar:
    """One scalar launch argument (``int32``/``int64``/``float32``)."""

    name: str
    ctype: str = "int32"
    note: str = ""

    def placeholder(self):
        return {"int32": cutlass.Int32(1), "int64": cutlass.Int64(1),
                "float32": cutlass.Float32(1.0)}[self.ctype]

    def value(self, value):
        return {"int32": cutlass.Int32, "int64": cutlass.Int64,
                "float32": cutlass.Float32}[self.ctype](value)


@dataclass(frozen=True)
class AotProgram:
    """A compiled raw-pointer program plus its documented ABI.

    ``compiled`` is the CuTe DSL JIT executor (it provides ``export_to_c``).
    ``scratch`` maps each scratch operand name to a byte-size function of the
    live/capacity row count; ``geometry`` records the static compile inputs.
    """

    name: str
    compiled: object
    operands: tuple[Operand, ...]
    scalars: tuple[Scalar, ...]
    geometry: Mapping[str, object] = field(default_factory=dict)
    scratch: Mapping[str, Callable[[int], int]] = field(default_factory=dict)
    doc: str = ""
    validate_scalars: Callable[[Sequence[object]], None] | None = field(
        default=None, repr=False, compare=False
    )

    @property
    def abi(self) -> dict[str, object]:
        return {
            "pointers": [(o.name, str(o.dtype).removeprefix("torch."), o.shape, o.role)
                         for o in self.operands],
            "scalars": [(s.name, s.ctype) for s in self.scalars],
            "stream": "stream",
        }

    def scratch_bytes(self, rows: int) -> dict[str, int]:
        """Byte size of every scratch pointer for ``rows`` (capacity) rows."""
        return {name: int(fn(int(rows))) for name, fn in self.scratch.items()}

    def export_to_c(self, file_path: str, file_name: str, function_prefix: str, *, host_machine: str | None = None):
        # An object-cache hit is a loaded binary with no IR; CuTe would export
        # it by parsing the string "None" ("custom op 'None' is unknown").
        if getattr(self.compiled, "ir_module", True) is None:
            raise RuntimeError(
                f"{self.name}: program came from the b12x object cache and has no IR to export; "
                "compile it under exportable_compilation()"
            )
        pin_aot_host_target(host_machine)
        return self.compiled.export_to_c(str(file_path), file_name, function_prefix)

    def launch(self, *tensors: torch.Tensor, scalars: Sequence[object], stream=None):
        """Launch from torch tensors in ABI order (test/diagnostic helper).

        ``tensors`` may contain ``None`` only for operands documented as
        ignorable; a 16-byte-aligned dummy address is passed in that case.
        """
        if len(tensors) != len(self.operands):
            raise ValueError(f"{self.name}: expected {len(self.operands)} pointers, got {len(tensors)}")
        if (self.geometry.get("runtime_sm_count") and len(scalars) + 1 == len(self.scalars)):
            sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
            scalars = (*scalars, sms)
        if len(scalars) != len(self.scalars):
            raise ValueError(f"{self.name}: expected {len(self.scalars)} scalars")
        if self.validate_scalars is not None:
            self.validate_scalars(scalars)
        pointers = []
        for operand, tensor in zip(self.operands, tensors):
            address = 16 if tensor is None else int(tensor.data_ptr())
            if tensor is not None and address % operand.align:
                raise ValueError(f"{self.name}.{operand.name} is not {operand.align}-byte aligned")
            pointers.append(make_ptr(operand.cute_dtype, address, cute.AddressSpace.gmem,
                                     assumed_align=operand.align))
        values = [s.value(v) for s, v in zip(self.scalars, scalars)]
        self.compiled(*pointers, *values, current_cuda_stream() if stream is None else stream)


def compile_program(
    launch: object,
    *,
    name: str,
    operands: Sequence[Operand],
    scalars: Sequence[Scalar],
    key: tuple,
    geometry: Mapping[str, object] | None = None,
    scratch: Mapping[str, Callable[[int], int]] | None = None,
    doc: str = "",
    version: int = 1,
    validate_scalars: Callable[[Sequence[object]], None] | None = None,
) -> AotProgram:
    """Compile ``launch(*pointers, *scalars, stream)`` into an AotProgram."""
    device = torch.cuda.current_device()
    capability = torch.cuda.get_device_capability(device)
    full_key = (name, tuple(key), capability, device)
    raise_if_kernel_resolution_frozen("cute.compile", target=launch, cache_key=full_key)
    pointers = [make_ptr(o.cute_dtype, 16, cute.AddressSpace.gmem, assumed_align=o.align)
                for o in operands]
    compiled = compile_cute(
        launch, *pointers, *(s.placeholder() for s in scalars), current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(f"cuteafd.{name}", version, full_key),
    )
    return AotProgram(
        name=name, compiled=compiled, operands=tuple(operands), scalars=tuple(scalars),
        geometry=dict(geometry or {}), scratch=dict(scratch or {}), doc=doc,
        validate_scalars=validate_scalars,
    )


@contextmanager
def exportable_compilation():
    """Compile with the b12x object caches disabled so export_to_c has IR."""
    names = ("B12X_COMPILE_DISK_CACHE", "B12X_COMPILE_MEMORY_CACHE")
    saved = {name: os.environ.get(name) for name in names}
    try:
        for name in names:
            os.environ[name] = "0"
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


_C_TYPES = {"int32": "int32_t", "int64": "int64_t", "float32": "float"}


def validate_exported_header(program: AotProgram, header: str | Path, symbol: str) -> dict:
    """Check the generated wrapper signature and argument order against the ABI.

    Returns ``{"symbol": <_mlir entry>, "argument_count": n}`` for manifests.
    """
    text = Path(header).read_text() if not isinstance(header, str) or "\n" not in header else header
    expected = [f"{symbol}_Kernel_Module_t *module"]
    expected += [f"void *{o.name}" for o in program.operands]
    expected += [f"{_C_TYPES[s.ctype]} {s.name}" for s in program.scalars]
    expected += ["cudaStream_t stream"]
    signature = re.search(
        r"static inline int32_t cute_dsl_" + re.escape(symbol) + r"_wrapper\(([^)]*)\)", text)
    if signature is None:
        raise ValueError(f"{program.name}: wrapper for {symbol} not found in header")
    if re.sub(r"\s+", "", signature[1]) != re.sub(r"\s+", "", ",".join(expected)):
        raise ValueError(f"{program.name}: unexpected wrapper signature {signature[1]!r}")
    names = [o.name for o in program.operands] + [s.name for s in program.scalars] + ["stream"]
    count = len(names)
    arguments = re.search(r"void \*args\[" + str(count + 1) + r"\] = \{([^}]*)\}", text)
    if arguments is None or re.sub(r"\s+", "", arguments[1]) != ",".join("&" + n for n in names + ["ret"]):
        raise ValueError(f"{program.name}: unexpected generated argument order")
    entries = re.findall(r"void (_mlir_\w+)\(void \*\*args, int32_t num_args\);", text)
    if len(entries) != 1:
        raise ValueError(f"{program.name}: expected one generated entry point, got {entries}")
    return {"symbol": entries[0], "argument_count": count}
