"""Native AOT Ling-3.3-flash (``bailing_moe_v3_vl`` + CSA-MLA) CuTe DSL programs.

Implements the complete Ling-3.3-flash coordinator kernel suite per RFC R2
(``rfc-ling33-flash-full-support.md`` §2, §5, §6) and verified directly against
``modeling_bailing_moe_v3_3.py`` (``inclusionAI/Ling-3.3-flash``):

1. **K1 — ``BailingCSAIndexer`` Compact Producer**
   (``compile_ling33_index_producer_c_aot``, ``compile_ling33_projected_index_c_aot``):
   - Post-pooling ``LayerNorm(k_norm, eps=1e-6)`` (NOT pre-pooling as in GLM-5.3-Flash):
     weighted FP32 pooling ``sum_t(raw_wk[t] * softmax_t(wk_gate[t] + ape[t]))`` ->
     single BF16 round -> ``LayerNorm(128, eps=1e-6)`` -> BF16.
   - Leading-64 interleaved ``video_rope`` M-RoPE (``mrope_section = (8, 12, 12)``) on
     indexer ``q`` (per-token) and pooled ``k`` (using block token-0 ``(cos, sin)``),
     where ``cos``/``sin`` are computed in FP32 and **rounded ONCE to BF16**
     (``modeling_bailing_moe_v3_3.py:301``, matching ``ling3_mla.py``).
   - ``weight_scale = 1.0`` (NO ``32^-0.5 * 128^-0.5`` factor).
   - Locked **`1,680 B/slot` CSA open tail**:
     - ``+0``:   16 B header (``i32 count`` in ``0..3``, then 12 zero bytes)
     - ``+16``:  128 B BF16 block-0 ``(cos[32], sin[32])`` (zero when ``count == 0``)
     - ``+144``: 3 x 512 B BF16 raw ``wk[128] | wk_gate[128]`` (zero past ``count``)
   - Locked **`640 B/row` speculative replay** (``[verify_rows, 320]`` BF16):
     ``wk[128] | wk_gate[128] | cos[32] | sin[32]``.
   - Per-request logical ``seq_positions`` (0-based from each request's anchor) are
     decoupled from 3D M-RoPE ``positions_3d [rows, 3]`` (which supports multimodal
     repeated/negative H/W coordinates).

2. **K2 — Verify-by-Replay KDA + CSA Open Tail Commit**
   (``compile_ling33_kda_commit_c_aot``, ``compile_ling33_index_tail_commit_aot``):
   - Single-launch atomic commit of KDA recurrent state (FP32 or BF16), KDA conv
     state, and all 9 CSA layers' ``1,680 B`` open tails (including block-0 BF16
     ``(cos, sin)``) across partial verify rollbacks straddling 4-token pool and
     64-pool page boundaries.

3. **K3 — CSA Index Top-K & Index Expand**
   (``compile_ling33_index_topk_aot``, ``compile_ling33_index_expand_aot``,
   ``compile_ling33_index_expand_owned_aot``):
   - Top-512 pools over 32 heads and ``8448 B/page`` E4M3 index cache.
   - Expands 512 pools x 4 + up to 3 open tail tokens -> ``2112`` padded indices
     (``dense_limit = 2051``), with masked-row (``pos < 0``) and masked-pool
     (``s < 0``) fail-safe guards.

4. **K4 — Pre-Absorbed BF16 MLA Projections, Split Rank-Norm-Pack & Sparse MLA**
   (``compile_ling33_mla_rank_norm_pack_aot``, ``compile_ling33_mla_bms_*``,
   ``compile_ling33_mla_q_absorb_bf16_aot``, ``compile_ling33_mla_uv_bf16_aot``,
   ``compile_ling33_mla_gate_uv_bf16_aot``, ``compile_ling33_sparse_mla_aot``):
   - Checkpoint stored shapes: ``w_kc [H, 128, 512]`` and ``w_vc [H, 512, 128]``
     BF16, transposed once at load time via :func:`pack_ling33_w_kc_bf16`
     (``[H, 512, 128]``, strides ``(65536, 128, 1)``) and
     :func:`pack_ling33_w_vc_bf16` (``[H, 128, 512]``, strides ``(65536, 512, 1)``).
   - Fused :class:`BatchedBf16GateUvGemm` (0 extra SMEM) matches unfused
     ``BatchedBf16Gemm`` + ``pointwise.HeadGate`` bit-for-bit.
   - Split ``q_a [rows, 1536]`` + ``kv_a [rows, 576]`` rank-norm-pack avoids copy
     scratch in FITQ 2.0 across all 8 MLA KV modes (``bf16``, ``fp8``, ``i8:bf16``,
     ``i8:i8``, ``i4:bf16``, ``i4:i8``, opt-in BMS ``i4m:bf16``, ``i4m:i8``;
     rotated ``i4mr*`` refused fail-closed).
   - Sparse MLA parameterized at ``softmax_scale = 192^-0.5``, ``qk = 576``,
     ``sparse_topk = 2112`` across all 8 KV modes (BMS decode strictly ``<= 64``).

5. **K5 — Fused ``Add+RMSNorm`` & KDA Hot-Path Fusion (absorbed from ``#770``)**
   (``compile_ling33_add_rmsnorm_aot``, ``compile_ling33_kda_core_aot``):
   - Fused ``Residual + RMSNorm`` (``eps = 1e-6``, ``deltas in {0, 1, 2}``,
     ``head_split = False | True``) matching ``BailingMoeV3RMSNorm`` bit-for-bit.
   - Bit-exact fused decode/verify KDA core (``Ling33KdaCoreFast``) for TP1 (64H)
     and TP2 (32H), FP32 and BF16 states, ``m64`` and ``m128``, eliminating
     ``_ProjectedKdaPack`` (63 launches/step) and 32x redundant transcendentals
     while staying 100% bit-identical to ``compile_ling3_kda_core_aot``.

All pool/page/slot/row byte offsets use 64-bit ``Int64`` arithmetic, no live
request counts enter any compile key, and decode/verify arithmetic is strictly
bitwise-invariant across ``1..=128`` rows (zero batch-width branching).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass.cute.nvgpu import cpasync, warp
import torch

from b12x._lib.intrinsics import (
    cvt_f32x4_to_e4m3x4,
    div_rn_f32,
    fabs_f32,
    fmax_f32,
    ld_global_nc_f32,
    ld_global_v2_u32,
    ld_global_v4_f32,
    pack_f32x2_to_bfloat2,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_v2_u32,
    st_global_v4_f32,
)
from b12x.attention._shared.kv_int_quant import (
    KV_BMS_PAGE_VERSION,
    KV_BMS_SEAL_ROWS,
    MlaRecordLayout,
    canonical_mla_kv_cache,
    finish_mla_int_i4_zps,
    mla_bms_page_layout,
    mla_kv_cache_tag,
    parse_mla_kv_cache,
    store_mla_int_latent_group64,
    store_mla_rope_and_pad,
)
from b12x.attention._shared.mla.bms import (
    MLA_BMS_CHANNELS,
    mla_bms_page_stride,
    zero_mla_bms_headers,
)
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo

from ._common import AotProgram, Operand, Scalar, compile_program
from ._glm_kernels import (
    BatchedBf16Gemm,
    GlmAddRmsNorm,
    _bf16,
    _block_sum,
    _fp8_scale,
    _reduction_storage,
    _rsqrt,
    _warp_max,
    _warp_sum,
    glm_projection,
)
from ._glmf_kda_fast import GlmfKdaConvStatePlain, GlmfKdaGatedNormFast
from ._glmf_kernels import (
    CONV_TAPS,
    KDA_HEAD,
    REPLAY_ROWS,
    GlmfIndexExpandOwned,
    GlmfKdaCommit,
    GlmfKdaConvCommit,
    _conv_state,
    _replay_beta,
    _sigmoid,
    kda_replay_layout,
    last_row_steps,
)
from ._kda_contract import LingKdaGeometry
from ._live_rows import exit_thread, load_live_rows, with_live_rows
from .glm_indexer import compile_glm_index_topk_aot, glm_index_topk_scratch_bytes
from .glm_sparse_mla import compile_glm_sparse_mla_aot
from .glmf import _kda_state, _state_geometry
from .ling3_kda import LING3_KDA, LING3_KDA_TP2, compile_ling3_kda_core_aot
from .ling3_mla import (
    LING3_MLA_ALL_KV_FORMATS,
    LING3_MLA_BASE_KV_FORMATS,
    LING3_MLA_BMS_KV_FORMATS,
    _ROPE_MSCALE_SCALAR,
    _LingQueryTailRope,
    _bf16_cos_sin,
    _video_mrope_position,
    validate_ling3_mla_bms_rank_norm_pack_scalars,
    validate_ling3_mla_rope_scalars,
)
from .mla_bms import (
    compile_mla_bms_open_write_aot,
    compile_mla_bms_seal_aot,
    compile_mla_bms_seal_from_launch_rows_aot,
    mla_bms_writer_geometry,
    mla_bms_writer_operands,
    mla_bms_writer_scalars,
)
from .pointwise import _mul

# ---------------------------------------------------------------------------
# Locked Ling-3.3 CSA Open Tail & Replay Constants
# ---------------------------------------------------------------------------

#: Header bytes of a CSA open tail: i32 row count (0..3), then 12 reserved zero bytes.
LING33_CSA_TAIL_HEADER = 16
#: Bytes of block token-0 BF16 (cos[32], sin[32]) stored in the tail and each replay row.
LING33_CSA_COS_SIN_BYTES = 128
#: Bytes of one raw BF16 wk[128] | wk_gate[128] row (256 BF16 elements).
LING33_CSA_KEY_ROW_BYTES = 512
#: Byte offset of the 3 open raw key | gate rows inside a 1,680 B CSA tail.
LING33_CSA_TAIL_ROWS_OFFSET = LING33_CSA_TAIL_HEADER + LING33_CSA_COS_SIN_BYTES  # 144
#: Total bytes of one sequence's CSA open tail in one MLA layer: 16 + 128 + 3*512 = 1,680 B.
LING33_CSA_TAIL_BYTES = LING33_CSA_TAIL_ROWS_OFFSET + 3 * LING33_CSA_KEY_ROW_BYTES  # 1680
#: Total bytes of one speculative replay row: 512 B (wk | wk_gate) + 128 B (cos | sin) = 640 B.
LING33_CSA_REPLAY_ROW_BYTES = LING33_CSA_KEY_ROW_BYTES + LING33_CSA_COS_SIN_BYTES  # 640
#: BF16 elements per speculative replay row (320 = 128 + 128 + 32 + 32).
LING33_CSA_REPLAY_ROW_ELEMS = LING33_CSA_REPLAY_ROW_BYTES // 2  # 320

LING33_MLA_BASE_KV_FORMATS = LING3_MLA_BASE_KV_FORMATS
LING33_MLA_BMS_KV_FORMATS = LING3_MLA_BMS_KV_FORMATS
LING33_MLA_ALL_KV_FORMATS = LING3_MLA_ALL_KV_FORMATS

_ALIGN = 1024


def _align(value: int) -> int:
    return (int(value) + _ALIGN - 1) // _ALIGN * _ALIGN


@cute.jit
def _align_i64(value: Int64) -> Int64:
    return (value + Int64(_ALIGN - 1)) // Int64(_ALIGN) * Int64(_ALIGN)


@cute.jit
def _ptr(dtype, address: Int64, align: cutlass.Constexpr = 16) -> cute.Pointer:
    return cute.make_ptr(dtype, address, cute.AddressSpace.gmem, assumed_align=align)


def _check_live_rows(live_rows: object) -> None:
    if not isinstance(live_rows, bool):
        raise ValueError(f"live_rows must be a boolean, got {live_rows!r}")


def _check_max_rows(max_rows: object, *, prog: str = "ling33") -> int:
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows <= 0:
        raise ValueError(f"{prog} max_rows must be a positive int, got {max_rows!r}")
    return int(max_rows)


# ---------------------------------------------------------------------------
# Static Ling-3.3-flash Geometry & Load-Time Weight Packers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Ling33CsaGeometry:
    """Static Ling-3.3-flash (``bailing_moe_v3_vl``) Sparse CSA-MLA geometry.

    Shared by the 9 CSA-MLA layers (7, 15, 23, 31, 39, 47, 55, 63, 71) with
    ``heads = 64`` (TP1 / whole-owner TP2) or ``heads = 32`` (optional TP2 head split).
    Satisfies the ``GLMGeometry`` duck-typed interface expected by ``glm_sparse_mla``
    and ``glm_indexer``.
    """

    name: str = "ling33_csa"
    hidden: int = 4096
    heads: int = 64
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512
    qk_nope_dim: int = 128
    qk_rope_dim: int = 64
    v_head_dim: int = 128
    index_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 2048
    index_kpool: int = 4
    index_weight_scale: float = 1.0
    index_norm_eps: float = 1.0e-6
    norm_eps: float = 1.0e-6
    rope_theta: float = 20_000_000.0
    mrope_section: tuple[int, int, int] = (8, 12, 12)
    page_rows: int = 64
    kv_cache: str = "fp8"

    def __post_init__(self) -> None:
        if not isinstance(self.kv_cache, str):
            raise ValueError(f"Ling-3.3 kv_cache must be a string, got {self.kv_cache!r}")
        if "i4mr" in self.kv_cache:
            raise ValueError(
                f"rotated BMS KV format {self.kv_cache!r} (+RHT_128) is not supported for Ling-3.3 MLA"
            )
        if self.kv_cache not in ("bf16", "fp8"):
            try:
                canon = canonical_mla_kv_cache(self.kv_cache, latent_dim=512, rope_dim=64)
            except ValueError as exc:
                raise ValueError(
                    f"Ling-3.3 kv_cache must be one of {LING33_MLA_ALL_KV_FORMATS}; {exc}"
                ) from exc
            object.__setattr__(self, "kv_cache", canon)
        if self.heads not in (32, 64):
            raise ValueError(f"Ling-3.3 heads must be 64 or 32, got {self.heads!r}")
        if (
            self.hidden,
            self.q_lora_rank,
            self.kv_lora_rank,
            self.qk_nope_dim,
            self.qk_rope_dim,
            self.v_head_dim,
            self.index_heads,
            self.index_head_dim,
            self.index_topk,
            self.index_kpool,
            self.page_rows,
        ) != (4096, 1536, 512, 128, 64, 128, 32, 128, 2048, 4, 64):
            raise ValueError("unsupported Ling-3.3 CSA-MLA geometry")
        if not math.isfinite(self.norm_eps) or self.norm_eps <= 0.0:
            raise ValueError("Ling-3.3 norm_eps must be finite and positive")
        if not math.isfinite(self.index_norm_eps) or self.index_norm_eps <= 0.0:
            raise ValueError("Ling-3.3 index_norm_eps must be finite and positive")
        if not math.isfinite(self.index_weight_scale) or self.index_weight_scale <= 0.0:
            raise ValueError("Ling-3.3 index_weight_scale must be finite and positive")
        if not math.isfinite(self.rope_theta) or self.rope_theta <= 0.0:
            raise ValueError("Ling-3.3 rope_theta must be finite and positive")
        sec = self.mrope_section
        if (
            not isinstance(sec, tuple)
            or len(sec) != 3
            or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in sec)
            or sum(sec) != self.qk_rope_dim // 2
            or sec[1] != sec[2]
        ):
            raise ValueError(
                f"Ling-3.3 mrope_section must be (t, h, w) with h == w and sum == 32, got {sec!r}"
            )

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_dim + self.qk_rope_dim  # 192

    @property
    def latent_dim(self) -> int:
        return self.kv_lora_rank + self.qk_rope_dim  # 576

    @property
    def softmax_scale(self) -> float:
        return self.qk_head_dim ** -0.5  # 192^-0.5

    @property
    def index_pools(self) -> int:
        return self.index_topk // self.index_kpool  # 512

    @property
    def dense_limit(self) -> int:
        return self.index_topk + self.index_kpool - 1  # 2051

    @property
    def sparse_topk(self) -> int:
        return -(-self.dense_limit // 64) * 64  # 2112

    @property
    def index_page_bytes(self) -> int:
        return self.page_rows * (self.index_head_dim + 4)  # 8448

    @property
    def kv_layout(self) -> MlaRecordLayout:
        return parse_mla_kv_cache(self.kv_cache, latent_dim=self.kv_lora_rank, rope_dim=self.qk_rope_dim)

    @property
    def kv_cache_tag(self) -> str:
        return mla_kv_cache_tag(self.kv_cache, rope_dim=self.qk_rope_dim)

    @property
    def is_bms(self) -> bool:
        return self.kv_layout.content_fmt == "i4m"

    @property
    def record_bytes(self) -> int:
        return self.kv_layout.record_bytes

    @property
    def page_stride_bytes(self) -> int:
        if self.is_bms:
            return mla_bms_page_stride(self.page_rows, self.record_bytes)
        return self.page_rows * self.record_bytes

    @property
    def kv_page_bytes(self) -> int:
        return self.page_stride_bytes

    def bms_manifest_geometry(self, *, mode: str) -> dict[str, object]:
        if not self.is_bms:
            return {}
        page = mla_bms_page_layout(self.kv_layout, page_rows=KV_BMS_SEAL_ROWS)
        return {
            "kv_cache": self.kv_cache,
            "kv_format": self.kv_cache,
            "kv_cache_tag": self.kv_cache_tag,
            "bms_version": KV_BMS_PAGE_VERSION,
            "kv_bms_page_version": KV_BMS_PAGE_VERSION,
            "page_rows": KV_BMS_SEAL_ROWS,
            "record_bytes": self.record_bytes,
            "header_bytes": page.header_bytes,
            "page_stride_bytes": page.page_stride_bytes,
            "rope_fmt": self.kv_layout.rope_fmt,
            "mode": mode,
        }


LING33_CSA = Ling33CsaGeometry()
LING33_CSA_TP2 = Ling33CsaGeometry(name="ling33_csa_tp2", heads=32)


def _check_ling33_csa(g: Ling33CsaGeometry) -> None:
    if not isinstance(g, Ling33CsaGeometry):
        raise ValueError(f"Ling-3.3 CSA programs require Ling33CsaGeometry, got {type(g).__name__}")


def pack_ling33_w_kc_bf16(w_kc: torch.Tensor, *, heads: int | None = None) -> torch.Tensor:
    """Transpose stored checkpoint BF16 ``w_kc [H, 128, 512]`` once at load time to contiguous
    ``w_kc_t [H, N=512, K=128]`` (strides ``(512*128, 128, 1)``) for :class:`BatchedBf16Gemm`.

    Computes ``query_nope[r, h, n] = sum_{d=0..127} q_nope[r, h, d] * w_kc[h, d, n]``.
    """
    if w_kc.ndim != 3:
        raise ValueError(f"w_kc must be 3D [H, 128, 512], got shape {tuple(w_kc.shape)}")
    h, d, r = w_kc.shape
    expected_h = (heads,) if heads is not None else (32, 64)
    if h not in expected_h or (d, r) != (128, 512):
        raise ValueError(
            f"expected w_kc shape [H in {expected_h}, 128, 512], got {tuple(w_kc.shape)}"
        )
    if w_kc.dtype != torch.bfloat16:
        raise ValueError(f"expected BF16 w_kc, got {w_kc.dtype}")
    return w_kc.transpose(-1, -2).contiguous()


def pack_ling33_w_vc_bf16(w_vc: torch.Tensor, *, heads: int | None = None) -> torch.Tensor:
    """Transpose stored checkpoint BF16 ``w_vc [H, 512, 128]`` once at load time to contiguous
    ``w_vc_t [H, N=128, K=512]`` (strides ``(128*512, 512, 1)``) for :class:`BatchedBf16Gemm`.

    Computes ``uv[r, h, n] = sum_{k=0..511} attn[r, h, k] * w_vc[h, k, n]``.
    """
    if w_vc.ndim != 3:
        raise ValueError(f"w_vc must be 3D [H, 512, 128], got shape {tuple(w_vc.shape)}")
    h, r, d = w_vc.shape
    expected_h = (heads,) if heads is not None else (32, 64)
    if h not in expected_h or (r, d) != (512, 128):
        raise ValueError(
            f"expected w_vc shape [H in {expected_h}, 512, 128], got {tuple(w_vc.shape)}"
        )
    if w_vc.dtype != torch.bfloat16:
        raise ValueError(f"expected BF16 w_vc, got {w_vc.dtype}")
    return w_vc.transpose(-1, -2).contiguous()


def pack_ling33_w_ikw_bf16(
    wk: torch.Tensor,
    weights_proj: torch.Tensor,
    wk_gate: torch.Tensor,
) -> torch.Tensor:
    """Pack BF16 ``[wk [128, 4096]; weights_proj [32, 4096]; wk_gate [128, 4096]]`` into
    contiguous ``w_ikw [288, 4096]`` for ``compile_ling33_index_producer_c_aot``.
    """
    if tuple(wk.shape) != (128, 4096):
        raise ValueError(f"expected wk [128, 4096], got {tuple(wk.shape)}")
    if tuple(weights_proj.shape) != (32, 4096):
        raise ValueError(f"expected weights_proj [32, 4096], got {tuple(weights_proj.shape)}")
    if tuple(wk_gate.shape) != (128, 4096):
        raise ValueError(f"expected wk_gate [128, 4096], got {tuple(wk_gate.shape)}")
    for name, t in (("wk", wk), ("weights_proj", weights_proj), ("wk_gate", wk_gate)):
        if t.dtype != torch.bfloat16:
            raise ValueError(f"expected BF16 {name}, got {t.dtype}")
    return torch.cat((wk, weights_proj, wk_gate), dim=0).contiguous()


# ---------------------------------------------------------------------------
# K1: BailingCSAIndexer Compact Producer (1,680 B Tail & 640 B Replay)
# ---------------------------------------------------------------------------


def _pool_storage():
    class Storage:
        pass

    Storage.__annotations__ = {
        "sums": cute.struct.Align[cute.struct.MemRange[Float32, 4], 16],
        "vals": cute.struct.Align[cute.struct.MemRange[Float32, 128], 16],
    }
    return cute.struct(Storage)


class Ling33IndexPostRows:
    """CSA indexer per-row query M-RoPE + E4M3 quant and raw ``wk | wk_gate | cos | sin`` writer.

    Matches ``modeling_bailing_moe_v3_3.py:301, 983-1095``:
    - Query warps (``head < 32``): apply leading-64 interleaved ``video_rope`` M-RoPE
      (with FP32 ``cos``/``sin`` rounded ONCE to BF16) to ``iq[token, head, 0..63]`` while
      passing ``64..127`` through unchanged, quantize per-head to E4M3 ``q_fp8``, and store
      ``head_weights[token, head] = weights_proj[token, head] * weight_scale * q_scale``
      (``weight_scale = 1.0``).
    - Key/replay warp (``head == 32``): writes raw BF16 ``wk[128] | wk_gate[128] | cos[32] | sin[32]``
      (``640 B/row``, NO pre-pool ``k_norm``!) to ``keys + token * 640`` (``spec == 0``) or
      ``replay + token * 640`` (``spec != 0``).
    """

    def __init__(
        self,
        *,
        heads: int = 32,
        weight_scale: float = 1.0,
        mrope_section: tuple[int, int, int] = (8, 12, 12),
    ):
        self.heads = int(heads)
        self.weight_scale = float(weight_scale)
        self.mrope_section = mrope_section
        self.width = 128 + self.heads + 128  # 288

    @cute.jit
    def __call__(
        self,
        iq: cute.Pointer,
        kw: cute.Pointer,
        positions_3d: cute.Pointer,
        inv_freq: cute.Pointer,
        q_fp8: cute.Pointer,
        head_weights: cute.Pointer,
        keys: cute.Pointer,
        replay: cute.Pointer,
        spec: Int32,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            m = Int64(rows)
            h = self.heads
            self.kernel(
                cute.make_tensor(iq, cute.make_layout((m, h, 128), stride=(h * 128, 128, 1))),
                cute.make_tensor(kw, cute.make_layout((m, self.width), stride=(self.width, 1))),
                positions_3d,
                inv_freq,
                q_fp8,
                cute.make_tensor(head_weights, cute.make_layout((m, h), stride=(h, 1))),
                keys,
                replay,
                spec,
                rows,
                live_rows_ptr,
            ).launch(grid=(rows, h + 1, 1), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        iq: cute.Tensor,
        kw: cute.Tensor,
        positions_3d: cute.Pointer,
        inv_freq: cute.Pointer,
        q_fp8: cute.Pointer,
        head_weights: cute.Tensor,
        keys: cute.Pointer,
        replay: cute.Pointer,
        spec: Int32,
        rows: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        token = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if token >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        head = Int32(cute.arch.block_idx()[1])
        lane = Int32(cute.arch.thread_idx()[0])
        s_h = self.mrope_section[1]
        s_w = self.mrope_section[2]
        if head < Int32(self.heads):
            h64 = Int64(head)
            out = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Float32)
            base_c = Int64(4) * Int64(lane)
            if lane < Int32(16):
                # Lanes 0..15 own leading 64 channels = 32 interleaved adjacent pairs.
                p0 = Int64(2) * Int64(lane)
                a0 = _video_mrope_position(positions_3d, token, p0, s_h, s_w) * Float32(inv_freq[p0])
                c0 = _bf16(cute.math.cos(a0, fastmath=False))
                s0 = _bf16(cute.math.sin(a0, fastmath=False))
                e0 = Float32(iq[token, h64, base_c + Int64(0)])
                o0 = Float32(iq[token, h64, base_c + Int64(1)])
                out[0] = _bf16(e0 * c0 - o0 * s0)
                out[1] = _bf16(o0 * c0 + e0 * s0)

                p1 = p0 + Int64(1)
                a1 = _video_mrope_position(positions_3d, token, p1, s_h, s_w) * Float32(inv_freq[p1])
                c1 = _bf16(cute.math.cos(a1, fastmath=False))
                s1 = _bf16(cute.math.sin(a1, fastmath=False))
                e1 = Float32(iq[token, h64, base_c + Int64(2)])
                o1 = Float32(iq[token, h64, base_c + Int64(3)])
                out[2] = _bf16(e1 * c1 - o1 * s1)
                out[3] = _bf16(o1 * c1 + e1 * s1)
            else:
                for e in cutlass.range_constexpr(4):
                    out[e] = Float32(iq[token, h64, base_c + Int64(e)])
            local = fmax_f32(
                fmax_f32(fabs_f32(out[0]), fabs_f32(out[1])),
                fmax_f32(fabs_f32(out[2]), fabs_f32(out[3])),
            )
            scale = _fp8_scale(_warp_max(local))
            packed = cvt_f32x4_to_e4m3x4(
                div_rn_f32(out[0], scale),
                div_rn_f32(out[1], scale),
                div_rn_f32(out[2], scale),
                div_rn_f32(out[3], scale),
            )
            words = cute.make_ptr(
                Uint32,
                Int64(q_fp8.toint())
                + (token * Int64(self.heads) + h64) * Int64(128)
                + Int64(4) * Int64(lane),
                cute.AddressSpace.gmem,
                assumed_align=4,
            )
            words[0] = packed
            if lane == Int32(0):
                raw = Float32(kw[token, Int64(128) + h64])
                head_weights[token, h64] = raw * Float32(self.weight_scale) * scale
        else:
            # Write raw wk[128] | wk_gate[128] | bf16(cos[32]) | bf16(sin[32]) = 640 B/row.
            base = Int64(keys.toint())
            if spec != Int32(0):
                base = Int64(replay.toint())
            row = cute.make_tensor(
                cute.make_ptr(
                    BFloat16,
                    base + token * Int64(LING33_CSA_REPLAY_ROW_BYTES),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                cute.make_layout((LING33_CSA_REPLAY_ROW_ELEMS,)),
            )
            for e in cutlass.range_constexpr(4):
                d = Int32(4) * lane + Int32(e)
                row[d] = kw[token, Int64(d)]
                row[Int32(128) + d] = kw[token, Int64(128 + self.heads) + Int64(d)]
            pair = Int64(lane)
            angle = _video_mrope_position(positions_3d, token, pair, s_h, s_w) * Float32(inv_freq[pair])
            c = _bf16(cute.math.cos(angle, fastmath=False))
            s = _bf16(cute.math.sin(angle, fastmath=False))
            row[Int32(256) + lane] = c.to(BFloat16)
            row[Int32(288) + lane] = s.to(BFloat16)


class Ling33PoolKeysTail:
    """Weighted 4-token pooling -> post-pool ``LayerNorm`` -> block-0 BF16 M-RoPE -> E4M3 cache,
    plus race-free advancement of each sequence's ``1,680 B`` CSA open tail.

    Matches ``modeling_bailing_moe_v3_3.py:1059-1068`` verbatim:
    1. Weighted pooling in FP32:
       ``pooled = bf16(sum_{t=0..3} (raw_wk[t] * softmax_t(wk_gate[t] + ape[t])))``
    2. Post-pooling ``LayerNorm(128, eps=1e-6)`` -> BF16.
    3. Leading-64 interleaved M-RoPE using block token-0's BF16 ``(cos[32], sin[32])``
       (read from ``tail + 16`` when block token 0 preceded this step, or from
       ``step + (token - 3) * 640 + 512`` when block token 0 is in this step).
    4. Per-pool E4M3 quantization into ``index_cache [pool_pages, 8448]`` using ``Int64``
       page-scaled offsets.
    5. When ``spec == 0`` and ``kda_slots[token] >= 0``, one designated CTA per sequence
       updates ``tails[slot]`` (16 B header + 128 B block-0 cos/sin + 3 x 512 B raw rows).
    """

    threads = 128

    def __init__(self, *, kpool: int = 4, eps: float = 1.0e-6, page_rows: int = 64, max_rows: int = 64):
        if kpool != 4:
            raise ValueError("Ling-3.3 CSA pool keys require 4-token pools")
        self.kpool = int(kpool)
        self.eps = float(eps)
        self.page_rows = int(page_rows)
        self.page_bytes = self.page_rows * (128 + 4)  # 8448
        self.search_steps = last_row_steps(max_rows)

    @cute.jit
    def _last_row(self, seq_first: cute.Tensor, first: Int64, row: Int64, rows: Int32) -> Int64:
        lo = row
        hi = Int64(rows) - Int64(1)
        if Int64(seq_first[hi]) == first:
            lo = hi
        else:
            for _ in cutlass.range_constexpr(self.search_steps):
                if hi - lo > Int64(1):
                    mid = (lo + hi) // Int64(2)
                    if Int64(seq_first[mid]) == first:
                        lo = mid
                    else:
                        hi = mid
        return lo

    @cute.jit
    def _advance(
        self,
        tail: Int64,
        step: Int64,
        seq_first: cute.Tensor,
        seq_positions: cute.Tensor,
        token: Int64,
        first: Int64,
        start: Int64,
        held: Int64,
        live: Int32,
        c: Int32,
    ):
        last = token + Int64(1) == Int64(live)
        if not last:
            last = Int64(seq_first[token + Int64(1)]) != first
        opener = first + Int64(self.kpool - 1) - held
        writes = Int32(0)
        if held > Int64(0):
            if token == opener:
                writes = Int32(1)
            else:
                if last:
                    if opener > token:
                        writes = Int32(1)
        else:
            if last:
                writes = Int32(1)
        if writes != Int32(0):
            end = token
            if not last:
                end = self._last_row(seq_first, first, token, live)
            stop = Int64(seq_positions[end]) + Int64(1)
            count = stop % Int64(self.kpool)
            opened = stop - count
            # Update 128 B block-0 (cos[32], sin[32]) at tail + 16.
            if c < Int32(64):
                dst_cs = cute.make_tensor(
                    cute.make_ptr(
                        BFloat16,
                        tail + Int64(LING33_CSA_TAIL_HEADER),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    cute.make_layout((64,)),
                )
                if count == Int64(0):
                    dst_cs[c] = Float32(0.0).to(BFloat16)
                elif opened >= start:
                    src_cs = cute.make_tensor(
                        cute.make_ptr(
                            BFloat16,
                            step
                            + (first + opened - start) * Int64(LING33_CSA_REPLAY_ROW_BYTES)
                            + Int64(LING33_CSA_KEY_ROW_BYTES),
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        cute.make_layout((64,)),
                    )
                    dst_cs[c] = src_cs[c]
            # Update 3 x 512 B raw wk | wk_gate rows at tail + 144 + e * 512.
            for e in cutlass.range_constexpr(3):
                dst = cute.make_tensor(
                    cute.make_ptr(
                        BFloat16,
                        tail + Int64(LING33_CSA_TAIL_ROWS_OFFSET + e * LING33_CSA_KEY_ROW_BYTES),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    cute.make_layout((256,)),
                )
                if Int64(e) < count:
                    position = opened + Int64(e)
                    if position >= start:
                        kept = cute.make_tensor(
                            cute.make_ptr(
                                BFloat16,
                                step + (first + position - start) * Int64(LING33_CSA_REPLAY_ROW_BYTES),
                                cute.AddressSpace.gmem,
                                assumed_align=16,
                            ),
                            cute.make_layout((256,)),
                        )
                        dst[c] = kept[c]
                        dst[Int32(128) + c] = kept[Int32(128) + c]
                else:
                    dst[c] = Float32(0.0).to(BFloat16)
                    dst[Int32(128) + c] = Float32(0.0).to(BFloat16)
            if c == Int32(0):
                header = cute.make_ptr(Int32, tail, cute.AddressSpace.gmem, assumed_align=16)
                header[0] = Int32(count)
                header[1] = Int32(0)
                header[2] = Int32(0)
                header[3] = Int32(0)

    @cute.jit
    def __call__(
        self,
        pool_slots: cute.Pointer,
        seq_positions: cute.Pointer,
        kda_slots: cute.Pointer,
        seq_first: cute.Pointer,
        k_norm_w: cute.Pointer,
        k_norm_b: cute.Pointer,
        ape: cute.Pointer,
        keys: cute.Pointer,
        replay: cute.Pointer,
        tails: cute.Pointer,
        cache: cute.Pointer,
        spec: Int32,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            m = Int64(rows)
            self.kernel(
                cute.make_tensor(pool_slots, cute.make_layout((m,))),
                cute.make_tensor(seq_positions, cute.make_layout((m,))),
                cute.make_tensor(kda_slots, cute.make_layout((m,))),
                cute.make_tensor(seq_first, cute.make_layout((m,))),
                cute.make_tensor(k_norm_w, cute.make_layout((128,))),
                cute.make_tensor(k_norm_b, cute.make_layout((128,))),
                cute.make_tensor(ape, cute.make_layout((self.kpool, 128), stride=(128, 1))),
                keys,
                replay,
                tails,
                cache,
                spec,
                rows,
                live_rows_ptr,
            ).launch(grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        pool_slots: cute.Tensor,
        seq_positions: cute.Tensor,
        kda_slots: cute.Tensor,
        seq_first: cute.Tensor,
        k_norm_w: cute.Tensor,
        k_norm_b: cute.Tensor,
        ape: cute.Tensor,
        keys: cute.Pointer,
        replay: cute.Pointer,
        tails: cute.Pointer,
        cache: cute.Pointer,
        spec: Int32,
        rows: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        token = Int64(cute.arch.block_idx()[0])
        live = rows
        if cutlass.const_expr(live_rows_ptr is not None):
            live = load_live_rows(rows, live_rows_ptr)
            if token >= Int64(live):
                exit_thread()
        c = Int32(cute.arch.thread_idx()[0])
        lane = c % Int32(32)
        warp_id = c // Int32(32)
        pool = Int64(pool_slots[token])
        smem = utils.SmemAllocator()
        storage = smem.allocate(_pool_storage())
        sums = storage.sums.get_tensor(cute.make_layout((4,)))
        vals = storage.vals.get_tensor(cute.make_layout((128,)))

        step = Int64(keys.toint())
        if spec != Int32(0):
            step = Int64(replay.toint())
        first = Int64(seq_first[token])
        start = Int64(seq_positions[first])
        held = start % Int64(self.kpool)
        slot = Int64(kda_slots[token])
        safe = slot
        if safe < Int64(0):
            safe = Int64(0)
        tail = Int64(tails.toint()) + safe * Int64(LING33_CSA_TAIL_BYTES)

        if pool >= Int64(0):
            # 1. Gather 4 raw (wk, wk_gate) rows for this completing block.
            k = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Float32)
            gate = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Float32)
            for t in cutlass.range_constexpr(4):
                at = token - Int64(self.kpool - 1 - t)
                address = step + at * Int64(LING33_CSA_REPLAY_ROW_BYTES)
                before = at < first
                if before:
                    address = tail + Int64(LING33_CSA_TAIL_ROWS_OFFSET + t * LING33_CSA_KEY_ROW_BYTES)
                values = cute.make_tensor(
                    cute.make_ptr(BFloat16, address, cute.AddressSpace.gmem, assumed_align=16),
                    cute.make_layout((256,)),
                )
                k[t] = Float32(values[c])
                gate[t] = Float32(values[Int32(128) + c])
                if before:
                    if slot < Int64(0):
                        k[t] = Float32(0.0)
                        gate[t] = Float32(0.0)

            # 2. Weighted FP32 pooling -> single BF16 round (modeling_bailing_moe_v3_3.py:1065-1067).
            logit = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Float32)
            top = Float32(-3.0e38)
            for t in cutlass.range_constexpr(4):
                logit[t] = gate[t] + Float32(ape[t, c])
                top = fmax_f32(top, logit[t])
            total = Float32(0.0)
            for t in cutlass.range_constexpr(4):
                logit[t] = cute.math.exp(logit[t] - top, fastmath=False)
                total = total + logit[t]
            pooled_f32 = Float32(0.0)
            for t in cutlass.range_constexpr(4):
                pooled_f32 = pooled_f32 + k[t] * div_rn_f32(logit[t], total)
            pooled = _bf16(pooled_f32)

            # 3. Post-pooling LayerNorm(k_norm, eps=1e-6) -> BF16.
            w_sum = _warp_sum(pooled)
            if lane == Int32(0):
                sums[warp_id] = w_sum
            cute.arch.sync_threads()
            mean = ((sums[0] + sums[1]) + (sums[2] + sums[3])) / Float32(128.0)
            cute.arch.sync_threads()

            diff = pooled - mean
            w_var = _warp_sum(diff * diff)
            if lane == Int32(0):
                sums[warp_id] = w_var
            cute.arch.sync_threads()
            var = ((sums[0] + sums[1]) + (sums[2] + sums[3])) / Float32(128.0)
            rstd = _rsqrt(var + Float32(self.eps))
            normed = _bf16(diff * rstd * Float32(k_norm_w[c]) + Float32(k_norm_b[c]))
            vals[c] = normed
            cute.arch.sync_threads()

            # 4. Leading-64 interleaved M-RoPE using block token-0 BF16 (cos[32], sin[32]).
            key = normed
            if c < Int32(64):
                pair = c // Int32(2)
                even = vals[Int32(2) * pair]
                odd = vals[Int32(2) * pair + Int32(1)]
                at0 = token - Int64(self.kpool - 1)
                cos0 = Float32(1.0)
                sin0 = Float32(0.0)
                if at0 < first:
                    if slot >= Int64(0):
                        cs_ptr = cute.make_tensor(
                            cute.make_ptr(
                                BFloat16,
                                tail + Int64(LING33_CSA_TAIL_HEADER),
                                cute.AddressSpace.gmem,
                                assumed_align=16,
                            ),
                            cute.make_layout((64,)),
                        )
                        cos0 = Float32(cs_ptr[pair])
                        sin0 = Float32(cs_ptr[Int32(32) + pair])
                else:
                    cs_ptr = cute.make_tensor(
                        cute.make_ptr(
                            BFloat16,
                            step
                            + at0 * Int64(LING33_CSA_REPLAY_ROW_BYTES)
                            + Int64(LING33_CSA_KEY_ROW_BYTES),
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        cute.make_layout((64,)),
                    )
                    cos0 = Float32(cs_ptr[pair])
                    sin0 = Float32(cs_ptr[Int32(32) + pair])
                if (c & Int32(1)) == Int32(0):
                    key = _bf16(even * cos0 - odd * sin0)
                else:
                    key = _bf16(odd * cos0 + even * sin0)

            # 5. Per-pool E4M3 quantization + Int64 paged index_cache write.
            w_max = _warp_max(fabs_f32(key))
            if lane == Int32(0):
                sums[warp_id] = w_max
            cute.arch.sync_threads()
            amax = fmax_f32(fmax_f32(sums[0], sums[1]), fmax_f32(sums[2], sums[3]))
            scale = _fp8_scale(amax)
            page = pool // Int64(self.page_rows)
            prow = pool - page * Int64(self.page_rows)
            page_base = Int64(cache.toint()) + page * Int64(self.page_bytes)
            value = cute.make_tensor(
                cute.make_ptr(
                    cutlass.Float8E4M3FN,
                    page_base + prow * Int64(128),
                    cute.AddressSpace.gmem,
                    assumed_align=1,
                ),
                cute.make_layout((128,)),
            )
            value[c] = div_rn_f32(key, scale).to(cutlass.Float8E4M3FN)
            if c == Int32(0):
                scale_ptr = cute.make_ptr(
                    Float32,
                    page_base + Int64(self.page_rows * 128) + prow * Int64(4),
                    cute.AddressSpace.gmem,
                    assumed_align=4,
                )
                scale_ptr[0] = scale

        # 6. Plain-step open-tail advancement (sync_threads above guarantees all reads
        #    of the old tail have completed before any thread overwrites it).
        if spec == Int32(0):
            if slot >= Int64(0):
                self._advance(tail, step, seq_first, seq_positions, token, first, start, held, live, c)


def ling33_projected_index_c_scratch_bytes(rows: int) -> int:
    """Scratch bytes for ``ling33_projected_index_c``: step raw rows ``[rows, 320]`` BF16 (640 B/row)."""
    rows = max(int(rows), 1)
    return _align(rows * LING33_CSA_REPLAY_ROW_BYTES)


def ling33_index_producer_c_scratch_bytes(g: Ling33CsaGeometry = LING33_CSA, rows: int = 64) -> int:
    """Scratch bytes for ``ling33_index_producer_c``: ``iq [rows,32,128]`` + ``kw [rows,288]`` +
    step raw rows ``[rows, 320]`` BF16."""
    rows = max(int(rows), 1)
    iq = _align(rows * g.index_heads * g.index_head_dim * 2)
    kw = _align(rows * (256 + g.index_heads) * 2)
    keys = _align(rows * LING33_CSA_REPLAY_ROW_BYTES)
    return iq + kw + keys


class _Ling33IndexProducerCompact:
    def __init__(self, g: Ling33CsaGeometry, max_rows: int = 64):
        self.g = g
        i = g.index_heads
        # wide=max_rows > 128 keeps m64 and m128 on the exact same decode tile while
        # all widths share glm_projection's canonical K16 MMA accumulation order.
        self.wq = glm_projection(i * 128, g.q_lora_rank, wide=int(max_rows) > 128)
        self.wk = glm_projection(256 + i, g.hidden)
        self.post = Ling33IndexPostRows(
            heads=i,
            weight_scale=g.index_weight_scale,
            mrope_section=g.mrope_section,
        )
        self.pool = Ling33PoolKeysTail(
            kpool=g.index_kpool,
            eps=g.index_norm_eps,
            page_rows=g.page_rows,
            max_rows=max_rows,
        )

    def key(self) -> tuple:
        return (self.wq.key(), self.wk.key(), self.g.index_heads, self.g.index_norm_eps,
                self.g.index_weight_scale, self.g.mrope_section, self.pool.search_steps)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        q_resid: cute.Pointer,
        positions_3d: cute.Pointer,
        inv_freq: cute.Pointer,
        pool_slots: cute.Pointer,
        seq_positions: cute.Pointer,
        kda_slots: cute.Pointer,
        seq_first: cute.Pointer,
        w_iq: cute.Pointer,
        w_ikw: cute.Pointer,
        k_norm_w: cute.Pointer,
        k_norm_b: cute.Pointer,
        ape: cute.Pointer,
        tails: cute.Pointer,
        replay: cute.Pointer,
        index_cache: cute.Pointer,
        q_fp8: cute.Pointer,
        head_weights: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        spec: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            g = self.g
            base = Int64(scratch.toint())
            iq = _ptr(BFloat16, base)
            kw_at = base + _align_i64(Int64(rows) * Int64(g.index_heads * 128 * 2))
            kw = _ptr(BFloat16, kw_at)
            keys = _ptr(BFloat16, kw_at + _align_i64(Int64(rows) * Int64((256 + g.index_heads) * 2)))
            self.wq(q_resid, w_iq, iq, rows, stream, live_rows_ptr=live_rows_ptr)
            self.wk(x, w_ikw, kw, rows, stream, live_rows_ptr=live_rows_ptr)
            self.post(
                iq, kw, positions_3d, inv_freq, q_fp8, head_weights, keys, replay,
                spec, rows, stream, live_rows_ptr=live_rows_ptr,
            )
            self.pool(
                pool_slots, seq_positions, kda_slots, seq_first, k_norm_w, k_norm_b, ape,
                keys, replay, tails, index_cache, spec, rows, stream, live_rows_ptr=live_rows_ptr,
            )


class _Ling33IndexProducerCompactLive:
    def __init__(self, inner: _Ling33IndexProducerCompact):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        q_resid: cute.Pointer,
        positions_3d: cute.Pointer,
        inv_freq: cute.Pointer,
        pool_slots: cute.Pointer,
        seq_positions: cute.Pointer,
        kda_slots: cute.Pointer,
        seq_first: cute.Pointer,
        w_iq: cute.Pointer,
        w_ikw: cute.Pointer,
        k_norm_w: cute.Pointer,
        k_norm_b: cute.Pointer,
        ape: cute.Pointer,
        tails: cute.Pointer,
        replay: cute.Pointer,
        index_cache: cute.Pointer,
        q_fp8: cute.Pointer,
        head_weights: cute.Pointer,
        scratch: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        spec: Int32,
        stream: cuda.CUstream,
    ):
        self.inner(
            x, q_resid, positions_3d, inv_freq, pool_slots, seq_positions, kda_slots, seq_first,
            w_iq, w_ikw, k_norm_w, k_norm_b, ape, tails, replay, index_cache, q_fp8, head_weights,
            scratch, rows, spec, stream, live_rows_ptr=live_rows_ptr,
        )


def compile_ling33_index_producer_c_aot(
    g: Ling33CsaGeometry = LING33_CSA,
    *,
    max_rows: int = 64,
    verify_rows: int | None = None,
    live_rows: bool = False,
    name: str | None = None,
) -> AotProgram:
    """Compile Ling-3.3 ``BailingCSAIndexer`` compact producer (``1,680 B`` tail, ``640 B`` replay)."""
    _check_ling33_csa(g)
    _check_live_rows(live_rows)
    max_rows = _check_max_rows(max_rows, prog="ling33_index_producer_c")
    replay_rows = REPLAY_ROWS if verify_rows is None else _check_max_rows(verify_rows, prog="verify_rows")
    launch = _Ling33IndexProducerCompact(g, max_rows)
    h, q, i = g.hidden, g.q_lora_rank, g.index_heads
    operands = with_live_rows(
        (
            Operand("x", torch.bfloat16, f"[rows,{h}]"),
            Operand("q_resid", torch.bfloat16, f"[rows,{q}]"),
            Operand("positions_3d", torch.int64, "[rows,3]", align=8, note="Ling video_rope M-RoPE (T,H,W)"),
            Operand("inv_freq", torch.float32, "[32]", align=4),
            Operand("pool_slots", torch.int64, "[rows]", align=8),
            Operand("seq_positions", torch.int64, "[rows]", align=8, note="0-based per-request logical position"),
            Operand("kda_slots", torch.int32, "[rows]", align=4),
            Operand("seq_first", torch.int32, "[rows]", align=4),
            Operand("w_iq", torch.bfloat16, f"[{i * 128},{q}]"),
            Operand("w_ikw", torch.bfloat16, f"[{256 + i},{h}]", note="cat(wk, weights_proj, wk_gate)"),
            Operand("k_norm_w", torch.bfloat16, "[128]"),
            Operand("k_norm_b", torch.bfloat16, "[128]"),
            Operand("ape", torch.bfloat16, f"[{g.index_kpool},128]"),
            Operand("tails", torch.uint8, f"[slots,{LING33_CSA_TAIL_BYTES}]", "inout"),
            Operand("replay", torch.bfloat16, f"[{replay_rows},{LING33_CSA_REPLAY_ROW_ELEMS}]", "out"),
            Operand("index_cache", torch.uint8, f"[pool_pages,{g.index_page_bytes}]", "inout"),
            Operand("q_fp8", torch.float8_e4m3fn, f"[rows,{i},128]", "out"),
            Operand("head_weights", torch.float32, f"[rows,{i}]", "out"),
            Operand("scratch", torch.uint8, "[ling33_index_producer_c_scratch_bytes]", "scratch"),
        ),
        live_rows,
    )
    program_launch = _Ling33IndexProducerCompactLive(launch) if live_rows else launch
    sym = f"ling33_index_producer_c_m{max_rows}" + ("_live" if live_rows else "") if name is None else name
    return compile_program(
        program_launch,
        name=sym,
        operands=operands,
        scalars=(Scalar("rows"), Scalar("spec")),
        key=("ling33_index_producer_c", max_rows, replay_rows, launch.key())
        + (("live_rows",) if live_rows else ()),
        geometry={
            "family": "ling33",
            "hidden": h,
            "q_lora_rank": q,
            "index_heads": i,
            "index_head_dim": g.index_head_dim,
            "max_rows": max_rows,
            "kpool": g.index_kpool,
            "eps": g.index_norm_eps,
            "k_norm_order": "post_pool",
            "weight_scale": g.index_weight_scale,
            "mrope_layout": "video_rope",
            "mrope_section": list(g.mrope_section),
            "rope_pairing": "interleaved_leading_64",
            "rope_phase_round": "bf16",
            "tail_bytes": LING33_CSA_TAIL_BYTES,
            "tail_header_bytes": LING33_CSA_TAIL_HEADER,
            "tail_cos_sin_bytes": LING33_CSA_COS_SIN_BYTES,
            "tail_key_row_bytes": LING33_CSA_KEY_ROW_BYTES,
            "replay_row_bytes": LING33_CSA_REPLAY_ROW_BYTES,
            "replay_rows": replay_rows,
            "index_page_bytes": g.index_page_bytes,
            **({"live_rows": True} if live_rows else {}),
        },
        scratch={"scratch": lambda rows: ling33_index_producer_c_scratch_bytes(g, rows)},
        doc=compile_ling33_index_producer_c_aot.__doc__,
    )


class _Ling33ProjectedIndexCompact:
    def __init__(self, g: Ling33CsaGeometry, max_rows: int = 64):
        self.post = Ling33IndexPostRows(
            heads=g.index_heads,
            weight_scale=g.index_weight_scale,
            mrope_section=g.mrope_section,
        )
        self.pool = Ling33PoolKeysTail(
            kpool=g.index_kpool,
            eps=g.index_norm_eps,
            page_rows=g.page_rows,
            max_rows=max_rows,
        )

    @cute.jit
    def __call__(
        self,
        iq: cute.Pointer,
        kw: cute.Pointer,
        positions_3d: cute.Pointer,
        inv_freq: cute.Pointer,
        pool_slots: cute.Pointer,
        seq_positions: cute.Pointer,
        kda_slots: cute.Pointer,
        seq_first: cute.Pointer,
        k_norm_w: cute.Pointer,
        k_norm_b: cute.Pointer,
        ape: cute.Pointer,
        tails: cute.Pointer,
        replay: cute.Pointer,
        index_cache: cute.Pointer,
        q_fp8: cute.Pointer,
        head_weights: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        spec: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            keys = cute.recast_ptr(scratch, dtype=BFloat16)
            self.post(
                iq, kw, positions_3d, inv_freq, q_fp8, head_weights, keys, replay,
                spec, rows, stream, live_rows_ptr=live_rows_ptr,
            )
            self.pool(
                pool_slots, seq_positions, kda_slots, seq_first, k_norm_w, k_norm_b, ape,
                keys, replay, tails, index_cache, spec, rows, stream, live_rows_ptr=live_rows_ptr,
            )


class _Ling33ProjectedIndexCompactLive:
    def __init__(self, inner: _Ling33ProjectedIndexCompact):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        iq: cute.Pointer,
        kw: cute.Pointer,
        positions_3d: cute.Pointer,
        inv_freq: cute.Pointer,
        pool_slots: cute.Pointer,
        seq_positions: cute.Pointer,
        kda_slots: cute.Pointer,
        seq_first: cute.Pointer,
        k_norm_w: cute.Pointer,
        k_norm_b: cute.Pointer,
        ape: cute.Pointer,
        tails: cute.Pointer,
        replay: cute.Pointer,
        index_cache: cute.Pointer,
        q_fp8: cute.Pointer,
        head_weights: cute.Pointer,
        scratch: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        spec: Int32,
        stream: cuda.CUstream,
    ):
        self.inner(
            iq, kw, positions_3d, inv_freq, pool_slots, seq_positions, kda_slots, seq_first,
            k_norm_w, k_norm_b, ape, tails, replay, index_cache, q_fp8, head_weights, scratch,
            rows, spec, stream, live_rows_ptr=live_rows_ptr,
        )


def compile_ling33_projected_index_c_aot(
    g: Ling33CsaGeometry = LING33_CSA,
    *,
    max_rows: int = 64,
    verify_rows: int | None = None,
    live_rows: bool = False,
    name: str | None = None,
) -> AotProgram:
    """Compile projection-free Ling-3.3 CSA compact indexer post + pool stage over pre-projected
    ``iq [rows, 32, 128]`` and ``kw [rows, 288]`` BF16 rows."""
    _check_ling33_csa(g)
    _check_live_rows(live_rows)
    max_rows = _check_max_rows(max_rows, prog="ling33_projected_index_c")
    replay_rows = REPLAY_ROWS if verify_rows is None else _check_max_rows(verify_rows, prog="verify_rows")
    inner = _Ling33ProjectedIndexCompact(g, max_rows)
    i = g.index_heads
    operands = with_live_rows(
        (
            Operand("iq", torch.bfloat16, f"[rows,{i},128]"),
            Operand("kw", torch.bfloat16, f"[rows,{256 + i}]"),
            Operand("positions_3d", torch.int64, "[rows,3]", align=8),
            Operand("inv_freq", torch.float32, "[32]", align=4),
            Operand("pool_slots", torch.int64, "[rows]", align=8),
            Operand("seq_positions", torch.int64, "[rows]", align=8),
            Operand("kda_slots", torch.int32, "[rows]", align=4),
            Operand("seq_first", torch.int32, "[rows]", align=4),
            Operand("k_norm_w", torch.bfloat16, "[128]"),
            Operand("k_norm_b", torch.bfloat16, "[128]"),
            Operand("ape", torch.bfloat16, f"[{g.index_kpool},128]"),
            Operand("tails", torch.uint8, f"[slots,{LING33_CSA_TAIL_BYTES}]", "inout"),
            Operand("replay", torch.bfloat16, f"[{replay_rows},{LING33_CSA_REPLAY_ROW_ELEMS}]", "out"),
            Operand("index_cache", torch.uint8, f"[pool_pages,{g.index_page_bytes}]", "inout"),
            Operand("q_fp8", torch.float8_e4m3fn, f"[rows,{i},128]", "out"),
            Operand("head_weights", torch.float32, f"[rows,{i}]", "out"),
            Operand("scratch", torch.uint8, "[ling33_projected_index_c_scratch_bytes]", "scratch"),
        ),
        live_rows,
    )
    launch = _Ling33ProjectedIndexCompactLive(inner) if live_rows else inner
    sym = f"ling33_projected_index_c_m{max_rows}" + ("_live" if live_rows else "") if name is None else name
    return compile_program(
        launch,
        name=sym,
        operands=operands,
        scalars=(Scalar("rows"), Scalar("spec")),
        key=("ling33_projected_index_c", max_rows, replay_rows, g.index_heads, g.index_norm_eps,
             g.index_weight_scale, g.mrope_section, inner.pool.search_steps)
        + (("live_rows",) if live_rows else ()),
        geometry={
            "family": "ling33",
            "projected_inputs": True,
            "index_heads": i,
            "max_rows": max_rows,
            "kpool": g.index_kpool,
            "eps": g.index_norm_eps,
            "k_norm_order": "post_pool",
            "weight_scale": g.index_weight_scale,
            "mrope_layout": "video_rope",
            "mrope_section": list(g.mrope_section),
            "rope_pairing": "interleaved_leading_64",
            "rope_phase_round": "bf16",
            "tail_bytes": LING33_CSA_TAIL_BYTES,
            "replay_row_bytes": LING33_CSA_REPLAY_ROW_BYTES,
            "replay_rows": replay_rows,
            **({"live_rows": True} if live_rows else {}),
        },
        scratch={"scratch": lambda rows: ling33_projected_index_c_scratch_bytes(rows)},
        doc=compile_ling33_projected_index_c_aot.__doc__,
    )


# ---------------------------------------------------------------------------
# K2: Verify-by-Replay KDA + 1,680 B CSA Open Tail Commit
# ---------------------------------------------------------------------------


class Ling33IndexTailCommit:
    """Commit each sequence's accepted speculative rows into every CSA layer's ``1,680 B`` tail.

    ``tails`` u8 ``[index_layers, slots, 1680]``, ``index_replay`` bf16
    ``[index_layers, replay_rows, 320]`` (640 B/row: ``wk[128] | wk_gate[128] | cos[32] | sin[32]``),
    ``tables`` i32 ``[3, sequences]``: ``(slot, first_row, keep)`` (negative slot skips).
    Handles partial verify rollbacks across 4-token pool and 64-pool page boundaries,
    preserving block-0 ``(cos, sin)`` when the existing open pool stays open and refreshing
    it from the newly opened block's token 0 whenever a new pool opens.
    """

    threads = 128

    def __init__(self, *, kpool: int = 4, replay_rows: int = REPLAY_ROWS):
        if kpool != 4:
            raise ValueError("Ling-3.3 CSA tails require 4-token pools")
        self.kpool = int(kpool)
        self.replay_rows = int(replay_rows)

    @cute.jit
    def __call__(
        self,
        tails: cute.Pointer,
        index_replay: cute.Pointer,
        tables: cute.Pointer,
        sequences: Int32,
        index_layers: Int32,
        slots: Int32,
        stream: cuda.CUstream,
    ):
        if sequences > Int32(0) and index_layers > Int32(0):
            self.kernel(
                tails,
                index_replay,
                cute.make_tensor(tables, cute.make_layout((3, sequences), stride=(sequences, 1))),
                sequences,
                slots,
            ).launch(grid=(sequences * index_layers, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        tails: cute.Pointer,
        index_replay: cute.Pointer,
        tables: cute.Tensor,
        sequences: Int32,
        slots: Int32,
    ):
        z = Int32(cute.arch.block_idx()[0])
        seq = z % sequences
        layer = Int64(z // sequences)
        c = Int32(cute.arch.thread_idx()[0])
        slot = Int64(tables[0, seq])
        first = Int64(tables[1, seq])
        keep = Int64(tables[2, seq])
        if slot >= Int64(0) and keep >= Int64(0):
            tail = Int64(tails.toint()) + (layer * Int64(slots) + slot) * Int64(LING33_CSA_TAIL_BYTES)
            header = cute.make_ptr(Int32, tail, cute.AddressSpace.gmem, assumed_align=16)
            held = Int64(header[0])
            # All 128 threads observe old `held` before thread 0 updates header[0].
            cute.arch.sync_threads()
            total = held + keep
            count = total % Int64(self.kpool)
            opened = total - count
            record = Int64(index_replay.toint()) + layer * Int64(self.replay_rows * LING33_CSA_REPLAY_ROW_BYTES)

            if c < Int32(64):
                dst_cs = cute.make_tensor(
                    cute.make_ptr(
                        BFloat16,
                        tail + Int64(LING33_CSA_TAIL_HEADER),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    cute.make_layout((64,)),
                )
                if count == Int64(0):
                    dst_cs[c] = Float32(0.0).to(BFloat16)
                elif opened >= held:
                    src_cs = cute.make_tensor(
                        cute.make_ptr(
                            BFloat16,
                            record
                            + (first + opened - held) * Int64(LING33_CSA_REPLAY_ROW_BYTES)
                            + Int64(LING33_CSA_KEY_ROW_BYTES),
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        ),
                        cute.make_layout((64,)),
                    )
                    dst_cs[c] = src_cs[c]

            for e in cutlass.range_constexpr(3):
                dst = cute.make_tensor(
                    cute.make_ptr(
                        BFloat16,
                        tail + Int64(LING33_CSA_TAIL_ROWS_OFFSET + e * LING33_CSA_KEY_ROW_BYTES),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    cute.make_layout((256,)),
                )
                if Int64(e) < count:
                    offset = opened + Int64(e)
                    if offset >= held:
                        src = cute.make_tensor(
                            cute.make_ptr(
                                BFloat16,
                                record + (first + offset - held) * Int64(LING33_CSA_REPLAY_ROW_BYTES),
                                cute.AddressSpace.gmem,
                                assumed_align=16,
                            ),
                            cute.make_layout((256,)),
                        )
                        dst[c] = src[c]
                        dst[Int32(128) + c] = src[Int32(128) + c]
                else:
                    dst[c] = Float32(0.0).to(BFloat16)
                    dst[Int32(128) + c] = Float32(0.0).to(BFloat16)

            if c == Int32(0):
                header[0] = Int32(count)
                header[1] = Int32(0)
                header[2] = Int32(0)
                header[3] = Int32(0)


class _Ling33KdaCommitCompact:
    def __init__(self, g: LingKdaGeometry, state_dtype: str = "float32", replay_rows: int = REPLAY_ROWS):
        self.g = g
        self.recurrent = GlmfKdaCommit(
            heads=g.kda_heads,
            channels=3 * g.kda_width,
            state_dtype=_kda_state(state_dtype, "window")[0],
            replay_rows=replay_rows,
        )
        self.conv = GlmfKdaConvCommit(
            heads=g.kda_heads,
            channels=3 * g.kda_width,
            replay_rows=replay_rows,
        )
        self.tail = Ling33IndexTailCommit(kpool=4, replay_rows=replay_rows)

    @cute.jit
    def __call__(
        self,
        state: cute.Pointer,
        conv_state: cute.Pointer,
        replay: cute.Pointer,
        tables: cute.Pointer,
        tails: cute.Pointer,
        index_replay: cute.Pointer,
        sequences: Int32,
        layers: Int32,
        slots: Int32,
        index_layers: Int32,
        stream: cuda.CUstream,
    ):
        if sequences > Int32(0):
            if layers > Int32(0):
                self.recurrent(state, replay, tables, sequences, layers, slots, stream)
                self.conv(conv_state, replay, tables, sequences, layers, slots, stream)
            if index_layers > Int32(0):
                self.tail(tails, index_replay, tables, sequences, index_layers, slots, stream)


def compile_ling33_kda_commit_c_aot(
    g: LingKdaGeometry = LING3_KDA,
    *,
    state_dtype: str = "float32",
    replay_rows: int = REPLAY_ROWS,
    name: str | None = None,
) -> AotProgram:
    """Compile Ling-3.3 single-launch verify-by-replay KDA + ``1,680 B`` CSA open-tail commit."""
    if not isinstance(g, LingKdaGeometry) or g.hidden != 4096 or g.kda_heads not in (32, 64):
        raise ValueError(f"Ling-3.3 KDA commit requires LingKdaGeometry (64H or 32H), got {g!r}")
    if isinstance(replay_rows, bool) or not isinstance(replay_rows, int) or replay_rows not in (64, 128):
        raise ValueError(f"Ling-3.3 KDA commit replay_rows must be 64 or 128, got {replay_rows!r}")
    state_torch = _kda_state(state_dtype, "window")[1]
    launch = _Ling33KdaCommitCompact(g, state_dtype, replay_rows)
    heads, d = g.kda_heads, g.kda_width
    record = kda_replay_layout(heads, 3 * d, replay_rows)[2]
    s_tag = "" if state_dtype == "float32" else "_bf16"
    prefix = "ling33" if heads == 64 else "ling332"
    sym = f"{prefix}_kda_commit_c_m{replay_rows}{s_tag}" if name is None else name
    return compile_program(
        launch,
        name=sym,
        operands=(
            Operand("state", state_torch, f"[layers,slots,{heads},128,128]", "inout"),
            Operand("conv_state", torch.bfloat16, f"[layers,slots,3,{3 * d}]", "inout", align=2),
            Operand("replay", torch.float32, f"[layers,{record // 4}]"),
            Operand("tables", torch.int32, "[3,sequences]", align=4),
            Operand("tails", torch.uint8, f"[index_layers,slots,{LING33_CSA_TAIL_BYTES}]", "inout"),
            Operand("index_replay", torch.bfloat16, f"[index_layers,{replay_rows},{LING33_CSA_REPLAY_ROW_ELEMS}]"),
        ),
        scalars=(Scalar("sequences"), Scalar("layers"), Scalar("slots"), Scalar("index_layers")),
        key=("ling33_kda_commit_c", heads, d, replay_rows, LING33_CSA_TAIL_BYTES, state_dtype),
        geometry={
            "family": "ling33",
            "heads": heads,
            "channels": 3 * d,
            "replay_rows": replay_rows,
            "replay_bytes": record,
            "tail_bytes": LING33_CSA_TAIL_BYTES,
            "index_replay_row_bytes": LING33_CSA_REPLAY_ROW_BYTES,
            **_state_geometry(state_dtype, "window"),
        },
        doc=compile_ling33_kda_commit_c_aot.__doc__,
    )


def compile_ling33_index_tail_commit_aot(
    *,
    replay_rows: int = REPLAY_ROWS,
    name: str | None = None,
) -> AotProgram:
    """Compile standalone Ling-3.3 ``1,680 B`` CSA open-tail commit."""
    if isinstance(replay_rows, bool) or not isinstance(replay_rows, int) or replay_rows not in (64, 128):
        raise ValueError(f"Ling-3.3 index tail commit replay_rows must be 64 or 128, got {replay_rows!r}")
    launch = Ling33IndexTailCommit(kpool=4, replay_rows=replay_rows)
    sym = f"ling33_index_tail_commit_m{replay_rows}" if name is None else name
    return compile_program(
        launch,
        name=sym,
        operands=(
            Operand("tails", torch.uint8, f"[index_layers,slots,{LING33_CSA_TAIL_BYTES}]", "inout"),
            Operand("index_replay", torch.bfloat16, f"[index_layers,{replay_rows},{LING33_CSA_REPLAY_ROW_ELEMS}]"),
            Operand("tables", torch.int32, "[3,sequences]", align=4),
        ),
        scalars=(Scalar("sequences"), Scalar("index_layers"), Scalar("slots")),
        key=("ling33_index_tail_commit", replay_rows, LING33_CSA_TAIL_BYTES),
        geometry={
            "family": "ling33",
            "replay_rows": replay_rows,
            "tail_bytes": LING33_CSA_TAIL_BYTES,
            "index_replay_row_bytes": LING33_CSA_REPLAY_ROW_BYTES,
        },
        doc=compile_ling33_index_tail_commit_aot.__doc__,
    )


# ---------------------------------------------------------------------------
# K3: CSA Index Top-K (32 Heads, Top-512 Pools) & Index Expand (Width 2112)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Ling33PoolTopK:
    index_topk: int
    index_heads: int
    index_page_bytes: int = 8448


def ling33_index_topk_scratch_bytes(
    g: Ling33CsaGeometry = LING33_CSA,
    *,
    max_rows: int,
    max_pages: int = 16384,
    mode: str = "prefill",
) -> int:
    _check_ling33_csa(g)
    pools = _Ling33PoolTopK(index_topk=g.index_pools, index_heads=g.index_heads, index_page_bytes=g.index_page_bytes)
    return glm_index_topk_scratch_bytes(pools, max_rows=max_rows, max_pages=max_pages, mode=mode)


def compile_ling33_index_topk_aot(
    g: Ling33CsaGeometry = LING33_CSA,
    *,
    max_rows: int = 64,
    max_pages: int = 16384,
    mode: str = "prefill",
    live_rows: bool = False,
    name: str | None = None,
) -> AotProgram:
    """Compile Ling-3.3 CSA index top-512 pools (32 heads, ``8448 B/page`` E4M3 cache)."""
    _check_ling33_csa(g)
    _check_live_rows(live_rows)
    pools = _Ling33PoolTopK(index_topk=g.index_pools, index_heads=g.index_heads, index_page_bytes=g.index_page_bytes)
    prog = compile_glm_index_topk_aot(
        pools,
        max_rows=max_rows,
        max_pages=max_pages,
        mode=mode,
        live_rows=live_rows,
    )
    geom = {**prog.geometry, "family": "ling33", "kpool": g.index_kpool, "index_page_bytes": g.index_page_bytes}
    sym = f"ling33_index_topk_{mode}_m{max_rows}" + ("_live" if live_rows else "") if name is None else name
    return replace(prog, name=sym, geometry=geom)


class Ling33IndexExpand:
    """Expand top-512 selected pools + 0..3 open tail tokens into ``indices [rows, 2112]``
    and ``lengths [rows]`` using strict ``Int64`` table addressing.

    - Masked rows (``positions[row] < 0``) emit ``lengths[row] = 0`` and all ``-1`` indices.
    - Rows with ``positions[row] + 1 <= 2051`` (dense threshold) emit every visible causal
      token slot directly.
    - Longer rows expand each valid pool ``s >= 0`` via ``pool_logical[s // 64] * 64 + s % 64``
      to 4 physical MLA slots via ``page_table`` (emitting ``-1`` if ``s < 0``), then append
      the open tail tokens ``tail_start .. count - 1``.
    """

    threads = 256

    def __init__(self, *, pools: int = 512, width: int = 2112, dense_limit: int = 2051, kpool: int = 4):
        self.pools = int(pools)
        self.width = int(width)
        self.dense_limit = int(dense_limit)
        self.kpool = int(kpool)

    @cute.jit
    def __call__(
        self,
        positions: cute.Pointer,
        pools: cute.Pointer,
        pool_logical: cute.Pointer,
        page_table: cute.Pointer,
        indices: cute.Pointer,
        lengths: cute.Pointer,
        rows: Int32,
        stride: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            m = Int64(rows)
            self.kernel(
                cute.make_tensor(positions, cute.make_layout((m,))),
                cute.make_tensor(pools, cute.make_layout((m, self.pools), stride=(self.pools, 1))),
                pool_logical,
                page_table,
                cute.make_tensor(indices, cute.make_layout((m, self.width), stride=(self.width, 1))),
                cute.make_tensor(lengths, cute.make_layout((m,))),
                stride,
                rows,
                live_rows_ptr,
            ).launch(grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def _slot(self, table: cute.Pointer, base: Int64, position: Int64) -> Int32:
        entry = cute.make_ptr(
            Int32,
            Int64(table.toint()) + (base + position // Int64(64)) * Int64(4),
            cute.AddressSpace.gmem,
            assumed_align=4,
        )
        return Int32(Int64(entry[0]) * Int64(64) + position % Int64(64))

    @cute.kernel
    def kernel(
        self,
        positions: cute.Tensor,
        pools: cute.Tensor,
        pool_logical: cute.Pointer,
        page_table: cute.Pointer,
        indices: cute.Tensor,
        lengths: cute.Tensor,
        stride: Int32,
        rows: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if row >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        tidx = Int64(cute.arch.thread_idx()[0])
        p = Int64(positions[row])
        base = row * Int64(stride)
        count = p + Int64(1)
        if count < Int64(0):
            count = Int64(0)
        if count <= Int64(self.dense_limit):
            for it in cutlass.range_constexpr((self.width + self.threads - 1) // self.threads):
                i = Int64(it * self.threads) + tidx
                if i < Int64(self.width):
                    value = Int32(-1)
                    if i < count:
                        value = self._slot(page_table, base, i)
                    indices[row, i] = value
            if tidx == Int64(0):
                lengths[row] = Int32(count)
        else:
            for it in cutlass.range_constexpr((self.pools + self.threads - 1) // self.threads):
                j = Int64(it * self.threads) + tidx
                if j < Int64(self.pools):
                    s = Int64(pools[row, j])
                    if s >= Int64(0):
                        entry = cute.make_ptr(
                            Int32,
                            Int64(pool_logical.toint()) + (s // Int64(64)) * Int64(4),
                            cute.AddressSpace.gmem,
                            assumed_align=4,
                        )
                        pool = Int64(entry[0]) * Int64(64) + s % Int64(64)
                        for e in cutlass.range_constexpr(4):
                            indices[row, j * Int64(4) + Int64(e)] = self._slot(
                                page_table, base, pool * Int64(4) + Int64(e)
                            )
                    else:
                        for e in cutlass.range_constexpr(4):
                            indices[row, j * Int64(4) + Int64(e)] = Int32(-1)
            tail_start = count // Int64(self.kpool) * Int64(self.kpool)
            tail = count - tail_start
            filled = Int64(self.pools * self.kpool)
            if tidx < Int64(self.width) - filled:
                value = Int32(-1)
                if tidx < tail:
                    value = self._slot(page_table, base, tail_start + tidx)
                indices[row, filled + tidx] = value
            if tidx == Int64(0):
                lengths[row] = Int32(filled + tail)


class _Ling33IndexExpandLive:
    def __init__(self, inner: Ling33IndexExpand):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        positions: cute.Pointer,
        pools: cute.Pointer,
        pool_logical: cute.Pointer,
        page_table: cute.Pointer,
        indices: cute.Pointer,
        lengths: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stride: Int32,
        stream: cuda.CUstream,
    ):
        self.inner(
            positions, pools, pool_logical, page_table, indices, lengths, rows, stride, stream,
            live_rows_ptr=live_rows_ptr,
        )


def compile_ling33_index_expand_aot(
    g: Ling33CsaGeometry = LING33_CSA,
    *,
    live_rows: bool = False,
    name: str | None = None,
) -> AotProgram:
    """Compile Ling-3.3 CSA pool-to-token index expansion (``pools=512, kpool=4, width=2112, dense_limit=2051``)."""
    _check_ling33_csa(g)
    _check_live_rows(live_rows)
    inner = Ling33IndexExpand(
        pools=g.index_pools,
        width=g.sparse_topk,
        dense_limit=g.dense_limit,
        kpool=g.index_kpool,
    )
    launch = _Ling33IndexExpandLive(inner) if live_rows else inner
    sym = ("ling33_index_expand_live" if live_rows else "ling33_index_expand") if name is None else name
    return compile_program(
        launch,
        name=sym,
        operands=with_live_rows(
            (
                Operand("positions", torch.int64, "[rows]", align=8),
                Operand("pools", torch.int32, f"[rows,{g.index_pools}]", align=4),
                Operand("pool_logical", torch.int32, "[pool_pages]", align=4),
                Operand("page_table", torch.int32, "[rows,stride]", align=4),
                Operand("indices", torch.int32, f"[rows,{g.sparse_topk}]", "out", align=4),
                Operand("lengths", torch.int32, "[rows]", "out", align=4),
            ),
            live_rows,
        ),
        scalars=(Scalar("rows"), Scalar("stride")),
        key=("ling33_index_expand", g.index_pools, g.sparse_topk, g.dense_limit, g.index_kpool)
        + (("live_rows",) if live_rows else ()),
        geometry={
            "family": "ling33",
            "pools": g.index_pools,
            "kpool": g.index_kpool,
            "width": g.sparse_topk,
            "dense_limit": g.dense_limit,
            **({"live_rows": True} if live_rows else {}),
        },
        doc=compile_ling33_index_expand_aot.__doc__,
    )


class _Ling33IndexExpandOwned:
    def __init__(self, inner: GlmfIndexExpandOwned):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        positions: cute.Pointer,
        local_pools: cute.Pointer,
        local_lengths: cute.Pointer,
        units: cute.Pointer,
        indices: cute.Pointer,
        lengths: cute.Pointer,
        rows: Int32,
        stride: Int32,
        rank: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            self.inner(
                positions, local_pools, local_lengths, units, indices, lengths,
                rows, stride, rank, stream, live_rows_ptr=live_rows_ptr,
            )


class _Ling33IndexExpandOwnedLive:
    def __init__(self, inner: _Ling33IndexExpandOwned):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        positions: cute.Pointer,
        local_pools: cute.Pointer,
        local_lengths: cute.Pointer,
        units: cute.Pointer,
        indices: cute.Pointer,
        lengths: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stride: Int32,
        rank: Int32,
        stream: cuda.CUstream,
    ):
        self.inner(
            positions, local_pools, local_lengths, units, indices, lengths,
            rows, stride, rank, stream, live_rows_ptr=live_rows_ptr,
        )


def compile_ling33_index_expand_owned_aot(
    g: Ling33CsaGeometry = LING33_CSA,
    *,
    live_rows: bool = False,
    name: str | None = None,
) -> AotProgram:
    """Compile token-split (context-parallel) Ling-3.3 CSA index expansion."""
    _check_ling33_csa(g)
    _check_live_rows(live_rows)
    unit_rows = g.index_kpool * g.page_rows
    inner = _Ling33IndexExpandOwned(
        GlmfIndexExpandOwned(
            pools=g.index_pools,
            width=g.sparse_topk,
            dense_limit=g.dense_limit,
            kpool=g.index_kpool,
            unit_rows=unit_rows,
        )
    )
    launch = _Ling33IndexExpandOwnedLive(inner) if live_rows else inner
    sym = ("ling33_index_expand_owned_live" if live_rows else "ling33_index_expand_owned") if name is None else name
    return compile_program(
        launch,
        name=sym,
        operands=with_live_rows(
            (
                Operand("positions", torch.int64, "[rows]", align=8),
                Operand("local_pools", torch.int32, f"[rows,{g.index_pools}]", align=4),
                Operand("local_lengths", torch.int32, "[rows]", align=4),
                Operand("units", torch.int32, "[rows,stride]", align=4),
                Operand("indices", torch.int32, f"[rows,{g.sparse_topk}]", "out", align=4),
                Operand("lengths", torch.int32, "[rows]", "out", align=4),
            ),
            live_rows,
        ),
        scalars=(Scalar("rows"), Scalar("stride"), Scalar("rank")),
        key=("ling33_index_expand_owned", g.index_pools, g.sparse_topk, g.dense_limit, g.index_kpool, unit_rows)
        + (("live_rows",) if live_rows else ()),
        geometry={
            "family": "ling33",
            "pools": g.index_pools,
            "kpool": g.index_kpool,
            "width": g.sparse_topk,
            "dense_limit": g.dense_limit,
            "unit_rows": unit_rows,
            **({"live_rows": True} if live_rows else {}),
        },
        doc=compile_ling33_index_expand_owned_aot.__doc__,
    )


# ---------------------------------------------------------------------------
# K4: Split Rank-Norm-Pack (q_a + kv_a), BF16 Absorbed w_kc / w_vc & Sparse MLA
# ---------------------------------------------------------------------------


def _ling33_kv_cache_operand(g: Ling33CsaGeometry, direction: str = "in") -> Operand:
    if g.is_bms:
        return Operand("kv_cache", torch.uint8, f"[pages,{g.page_stride_bytes}]", direction)
    if g.kv_cache == "bf16":
        return Operand("kv_cache", torch.bfloat16, "[pages,64,576]", direction)
    return Operand("kv_cache", torch.uint8, f"[pages,64,{g.record_bytes}]", direction)


class _Ling33RankNormPack:
    """Zero-copy split ``q_a [rows, 1536]`` + ``kv_a [rows, 576]`` RMSNorm + ``video_rope`` M-RoPE
    + KV pack for all 8 MLA KV formats (incl. Option (a) BMS ``i4m:bf16`` / ``i4m:i8``).

    Eliminates intermediate concatenation when ``q_a_proj`` (``plain8`` trellis) and
    ``kv_a_proj_with_mqa`` (exact BF16) write separate output buffers in FITQ 2.0.
    Uses strict ``Int64`` pool/page addressing.
    """

    def __init__(self, g: Ling33CsaGeometry):
        self.g = g
        self.kv_layout = g.kv_layout
        self.is_bms = g.is_bms
        self.q_rank = int(g.q_lora_rank)
        self.q_iters = self.q_rank // 256  # 6
        self.kv_width = int(g.latent_dim)  # 576
        self.page_rows = int(g.page_rows)
        self.record_bytes = int(g.record_bytes)
        self.page_stride_bytes = int(g.page_stride_bytes)
        self.page_layout = mla_bms_page_layout(self.kv_layout, page_rows=KV_BMS_SEAL_ROWS) if self.is_bms else None

    @cute.jit
    def _launch(
        self,
        q_a: cute.Pointer,
        kv_a: cute.Pointer,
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
        staging: cute.Pointer | None = None,
        staging_slots: cute.Pointer | None = None,
        launch_rows: cute.Pointer | None = None,
        staging_slot_stride: Int64 | None = None,
        launch_rows_stride: Int64 | None = None,
    ):
        if rows > Int32(0):
            if cutlass.const_expr(self.is_bms):
                if cutlass.const_expr(live_rows_ptr is None):
                    self.kernel(
                        q_a, kv_a, q_norm, kv_norm, slots, positions, inv_freq, q_resid, cache,
                        rope_mscale,
                        staging=staging, staging_slots=staging_slots, launch_rows=launch_rows,
                        staging_slot_stride=staging_slot_stride, launch_rows_stride=launch_rows_stride,
                    ).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)
                else:
                    self.kernel(
                        q_a, kv_a, q_norm, kv_norm, slots, positions, inv_freq, q_resid, cache,
                        rope_mscale,
                        rows=rows, live_rows_ptr=live_rows_ptr,
                        staging=staging, staging_slots=staging_slots, launch_rows=launch_rows,
                        staging_slot_stride=staging_slot_stride, launch_rows_stride=launch_rows_stride,
                    ).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)
            elif cutlass.const_expr(live_rows_ptr is None):
                self.kernel(
                    q_a, kv_a, q_norm, kv_norm, slots, positions, inv_freq, q_resid, cache, rope_mscale
                ).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)
            else:
                self.kernel(
                    q_a, kv_a, q_norm, kv_norm, slots, positions, inv_freq, q_resid, cache, rope_mscale,
                    rows=rows, live_rows_ptr=live_rows_ptr,
                ).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def __call__(
        self,
        q_a: cute.Pointer,
        kv_a: cute.Pointer,
        q_norm: cute.Pointer,
        kv_norm: cute.Pointer,
        slots: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        q_resid: cute.Pointer,
        kv_cache: cute.Pointer,
        rows: Int32,
        rope_mscale: Float32,
        stream: cuda.CUstream,
    ):
        self._launch(
            q_a, kv_a, q_norm, kv_norm, slots, positions, inv_freq, q_resid, kv_cache,
            rows, rope_mscale, stream,
        )

    @cute.kernel
    def kernel(
        self,
        q_a: cute.Pointer,
        kv_a: cute.Pointer,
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
        staging: cute.Pointer | None = None,
        staging_slots: cute.Pointer | None = None,
        launch_rows: cute.Pointer | None = None,
        staging_slot_stride: Int64 | None = None,
        launch_rows_stride: Int64 | None = None,
    ):
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(cute.arch.block_idx()[0]) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        row = Int64(cute.arch.block_idx()[0])
        tid = Int32(cute.arch.thread_idx()[0])
        qa_base = row * Int64(self.q_rank)
        kva_base = row * Int64(self.kv_width)
        storage = utils.SmemAllocator().allocate(_reduction_storage(2, 8))
        sums = storage.sums.get_tensor(cute.make_layout((2, 8), stride=(8, 1)))

        q = cute.make_rmem_tensor((self.q_iters,), Float32)
        kv = cute.make_rmem_tensor((2,), Float32)
        qs, ks = Float32(0.0), Float32(0.0)
        for j in cutlass.range_constexpr(self.q_iters):
            d = Int64(j * 256) + Int64(tid)
            q[j] = Float32(q_a[qa_base + d])
            qs += q[j] * q[j]
        for j in cutlass.range_constexpr(2):
            d = Int64(j * 256) + Int64(tid)
            kv[j] = Float32(kv_a[kva_base + d])
            ks += kv[j] * kv[j]

        qi = _rsqrt(_block_sum(qs, sums, Int32(0), 8) / Float32(float(self.q_rank)) + Float32(self.g.norm_eps))
        ki = _rsqrt(_block_sum(ks, sums, Int32(1), 8) / Float32(512.0) + Float32(self.g.norm_eps))

        for j in cutlass.range_constexpr(self.q_iters):
            d = Int64(j * 256) + Int64(tid)
            q_resid[qa_base + d] = (q[j] * qi * Float32(q_norm[d])).to(BFloat16)

        slot = Int64(slots[row])
        if slot >= Int64(0):
            if cutlass.const_expr(self.kv_layout.content_fmt == "bf16"):
                rec_addr = Int64(cache.toint()) + slot * Int64(self.record_bytes)
                rec = cute.make_ptr(BFloat16, rec_addr, cute.AddressSpace.gmem, assumed_align=16)
                for j in cutlass.range_constexpr(2):
                    d = Int64(j * 256) + Int64(tid)
                    rec[d] = (kv[j] * ki * Float32(kv_norm[d])).to(BFloat16)
                if tid < Int32(32):
                    pair = Int64(tid)
                    angle = _video_mrope_position(
                        positions, row, pair, self.g.mrope_section[1], self.g.mrope_section[2]
                    ) * Float32(inv_freq[pair])
                    c, s = _bf16_cos_sin(angle, rope_mscale)
                    x0 = Float32(kv_a[kva_base + Int64(512) + pair * Int64(2)])
                    x1 = Float32(kv_a[kva_base + Int64(512) + pair * Int64(2) + Int64(1)])
                    rec[Int64(512) + pair * Int64(2)] = (x0 * c - x1 * s).to(BFloat16)
                    rec[Int64(512) + pair * Int64(2) + Int64(1)] = (x1 * c + x0 * s).to(BFloat16)
            elif cutlass.const_expr(self.kv_layout.content_fmt == "fp8"):
                record = Int64(cache.toint()) + slot * Int64(self.record_bytes)
                if tid < Int32(128):
                    normalized = cute.make_rmem_tensor((4,), Float32)
                    local = Float32(0.0)
                    for j in cutlass.range_constexpr(4):
                        d = Int64(4) * Int64(tid) + Int64(j)
                        value = Float32(kv_a[kva_base + d])
                        normalized[j] = _bf16(value * ki * Float32(kv_norm[d]))
                        local = fmax_f32(local, fabs_f32(normalized[j]))
                    scale = _fp8_scale(_warp_max(local))
                    words = cute.make_ptr(Uint32, record, cute.AddressSpace.gmem, assumed_align=4)
                    words[tid] = cvt_f32x4_to_e4m3x4(
                        div_rn_f32(normalized[0], scale),
                        div_rn_f32(normalized[1], scale),
                        div_rn_f32(normalized[2], scale),
                        div_rn_f32(normalized[3], scale),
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
                    x0 = Float32(kv_a[kva_base + Int64(512) + pair * Int64(2)])
                    x1 = Float32(kv_a[kva_base + Int64(512) + pair * Int64(2) + Int64(1)])
                    tail = cute.make_ptr(BFloat16, record + Int64(528), cute.AddressSpace.gmem, assumed_align=2)
                    tail[pair * Int64(2)] = (x0 * c - x1 * s).to(BFloat16)
                    tail[pair * Int64(2) + Int64(1)] = (x1 * c + x0 * s).to(BFloat16)
            else:
                if cutlass.const_expr(self.is_bms):
                    page = slot // Int64(self.page_rows)
                    in_page = slot - page * Int64(self.page_rows)
                    page_base = Int64(cache.toint()) + page * Int64(self.page_stride_bytes)
                    record = page_base + in_page * Int64(self.record_bytes)
                else:
                    record = Int64(cache.toint()) + slot * Int64(self.record_bytes)
                warp_id = tid >> Int32(5)
                lane = tid & Int32(31)
                d0 = warp_id.to(Int64) * Int64(64) + lane.to(Int64) * Int64(2)
                d1 = d0 + Int64(1)
                v0 = _bf16(Float32(kv_a[kva_base + d0]) * ki * Float32(kv_norm[d0]))
                v1 = _bf16(Float32(kv_a[kva_base + d1]) * ki * Float32(kv_norm[d1]))
                if cutlass.const_expr(self.is_bms):
                    stage_slot = Int64(staging_slots[row])
                    packed_latent = pack_f32x2_to_bfloat2(v0, v1)
                    if stage_slot >= Int64(0):
                        stage_addr = (
                            Int64(staging.toint())
                            + stage_slot * (staging_slot_stride * Int64(2))
                            + in_page * Int64(MLA_BMS_CHANNELS * 2)
                            + Int64(tid) * Int64(4)
                        )
                        st_global_u32(stage_addr, packed_latent)
                    if launch_rows_stride > Int64(0):
                        launch_addr = (
                            Int64(launch_rows.toint())
                            + row * (launch_rows_stride * Int64(2))
                            + Int64(tid) * Int64(4)
                        )
                        st_global_u32(launch_addr, packed_latent)
                zp_smem = shared_ptr_to_u32(storage.sums.data_ptr())
                if cutlass.const_expr(self.kv_layout.content_fmt in ("i4", "i4m")):
                    cute.arch.sync_threads()
                store_mla_int_latent_group64(record, v0, v1, warp_id, lane, zp_smem, layout=self.kv_layout)
                if cutlass.const_expr(self.kv_layout.content_fmt in ("i4", "i4m")):
                    cute.arch.sync_threads()
                    finish_mla_int_i4_zps(record, tid, zp_smem, layout=self.kv_layout)
                if warp_id == Int32(0):
                    pair = Int64(lane)
                    angle = _video_mrope_position(
                        positions, row, pair, self.g.mrope_section[1], self.g.mrope_section[2]
                    ) * Float32(inv_freq[pair])
                    c, s = _bf16_cos_sin(angle, rope_mscale)
                    x0 = Float32(kv_a[kva_base + Int64(512) + pair * Int64(2)])
                    x1 = Float32(kv_a[kva_base + Int64(512) + pair * Int64(2) + Int64(1)])
                    r0 = _bf16(x0 * c - x1 * s)
                    r1 = _bf16(x1 * c + x0 * s)
                    store_mla_rope_and_pad(record, r0, r1, lane, layout=self.kv_layout, strided32=False)
                    if cutlass.const_expr(self.is_bms):
                        if in_page == Int64(0):
                            zero_mla_bms_headers(page_base, self.record_bytes, lane)


class _Ling33RankNormPackLive:
    def __init__(self, inner: _Ling33RankNormPack):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        q_a: cute.Pointer,
        kv_a: cute.Pointer,
        q_norm: cute.Pointer,
        kv_norm: cute.Pointer,
        slots: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        q_resid: cute.Pointer,
        kv_cache: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        rope_mscale: Float32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            q_a, kv_a, q_norm, kv_norm, slots, positions, inv_freq, q_resid, kv_cache,
            rows, rope_mscale, stream, live_rows_ptr=live_rows_ptr,
        )


class _Ling33RankNormPackBms:
    def __init__(self, inner: _Ling33RankNormPack):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        q_a: cute.Pointer,
        kv_a: cute.Pointer,
        q_norm: cute.Pointer,
        kv_norm: cute.Pointer,
        slots: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        q_resid: cute.Pointer,
        kv_cache: cute.Pointer,
        staging: cute.Pointer,
        staging_slots: cute.Pointer,
        launch_rows: cute.Pointer,
        rows: Int32,
        staging_slot_stride: Int64,
        launch_rows_stride: Int64,
        rope_mscale: Float32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            q_a, kv_a, q_norm, kv_norm, slots, positions, inv_freq, q_resid, kv_cache,
            rows, rope_mscale, stream,
            staging=staging, staging_slots=staging_slots, launch_rows=launch_rows,
            staging_slot_stride=staging_slot_stride, launch_rows_stride=launch_rows_stride,
        )


class _Ling33RankNormPackBmsLive:
    def __init__(self, inner: _Ling33RankNormPack):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        q_a: cute.Pointer,
        kv_a: cute.Pointer,
        q_norm: cute.Pointer,
        kv_norm: cute.Pointer,
        slots: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        q_resid: cute.Pointer,
        kv_cache: cute.Pointer,
        staging: cute.Pointer,
        staging_slots: cute.Pointer,
        launch_rows: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        staging_slot_stride: Int64,
        launch_rows_stride: Int64,
        rope_mscale: Float32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            q_a, kv_a, q_norm, kv_norm, slots, positions, inv_freq, q_resid, kv_cache,
            rows, rope_mscale, stream, live_rows_ptr=live_rows_ptr,
            staging=staging, staging_slots=staging_slots, launch_rows=launch_rows,
            staging_slot_stride=staging_slot_stride, launch_rows_stride=launch_rows_stride,
        )


def compile_ling33_mla_rank_norm_pack_aot(
    g: Ling33CsaGeometry = LING33_CSA,
    *,
    live_rows: bool = False,
    name: str | None = None,
) -> AotProgram:
    """Compile Ling-3.3 split ``q_a [rows,1536]`` + ``kv_a [rows,576]`` rank RMSNorm +
    ``video_rope`` M-RoPE + KV cache pack across all 8 MLA KV formats."""
    _check_ling33_csa(g)
    _check_live_rows(live_rows)
    inner = _Ling33RankNormPack(g)
    base_operands = (
        Operand("q_a", torch.bfloat16, f"[rows,{g.q_lora_rank}]"),
        Operand("kv_a", torch.bfloat16, f"[rows,{g.latent_dim}]"),
        Operand("q_norm", torch.bfloat16, f"[{g.q_lora_rank}]"),
        Operand("kv_norm", torch.bfloat16, f"[{g.kv_lora_rank}]"),
        Operand("slots", torch.int64, "[rows]", align=8),
        Operand("positions", torch.int64, "[rows,3]", align=8, note="Ling video_rope M-RoPE (T,H,W)"),
        Operand("inv_freq", torch.float32, "[32]", align=4),
        Operand("q_resid", torch.bfloat16, f"[rows,{g.q_lora_rank}]", "out"),
        _ling33_kv_cache_operand(g, "inout"),
    )
    if inner.is_bms:
        operands = with_live_rows(base_operands + mla_bms_writer_operands(), live_rows)
        launch = _Ling33RankNormPackBmsLive(inner) if live_rows else _Ling33RankNormPackBms(inner)
        scalars = (Scalar("rows"),) + mla_bms_writer_scalars() + (_ROPE_MSCALE_SCALAR,)
        validate_scalars = validate_ling3_mla_bms_rank_norm_pack_scalars
        bms_geometry = {
            **mla_bms_writer_geometry(inner.kv_layout, inner.page_layout),
            **g.bms_manifest_geometry(mode="rank_norm_pack"),
        }
    else:
        operands = with_live_rows(base_operands, live_rows)
        launch = _Ling33RankNormPackLive(inner) if live_rows else inner
        scalars = (Scalar("rows"), _ROPE_MSCALE_SCALAR)
        validate_scalars = validate_ling3_mla_rope_scalars
        bms_geometry = {}
    sym = (
        f"ling33_mla_rank_norm_pack_{g.kv_cache_tag}" + ("_live" if live_rows else "")
        if name is None
        else name
    )
    return compile_program(
        launch,
        name=sym,
        operands=operands,
        scalars=scalars,
        key=("ling33_mla_rank_norm_pack", g.kv_cache, g.norm_eps, g.mrope_section)
        + (("live_rows",) if live_rows else ()),
        geometry={
            "family": "ling33",
            "split_qkv_a": True,
            "q_lora_rank": g.q_lora_rank,
            "kv_lora_rank": g.kv_lora_rank,
            "qk_rope_dim": g.qk_rope_dim,
            "norm_eps": g.norm_eps,
            "mla_norm_round": "f32",
            "mrope_layout": "video_rope",
            "mrope_section": list(g.mrope_section),
            "rope_pairing": "interleaved",
            "rope_phase_round": "bf16",
            "rope_mscale": "runtime_float32",
            "kv_cache": g.kv_cache,
            "kv_cache_tag": g.kv_cache_tag,
            "record_bytes": g.record_bytes,
            "page_rows": g.page_rows,
            "page_stride_bytes": g.page_stride_bytes,
            **bms_geometry,
            **({"live_rows": True} if live_rows else {}),
        },
        version=2,
        validate_scalars=validate_scalars,
        doc=compile_ling33_mla_rank_norm_pack_aot.__doc__,
    )


def _with_ling33_bms_geom(program: AotProgram) -> AotProgram:
    geom = {**program.geometry, "family": "ling33"}
    if "kv_cache" in geom and "kv_format" not in geom:
        geom["kv_format"] = geom["kv_cache"]
    return replace(program, geometry=geom)


def compile_ling33_mla_bms_open_write_aot(g: Ling33CsaGeometry, *, name: str | None = None) -> AotProgram:
    _check_ling33_csa(g)
    if not g.is_bms:
        raise ValueError(f"Ling-3.3 BMS open_write requires i4m / i4m:i8, got {g.kv_cache!r}")
    sym = f"ling33_mla_bms_open_write_{g.kv_cache_tag}" if name is None else name
    return _with_ling33_bms_geom(compile_mla_bms_open_write_aot(rope_fmt=g.kv_layout.rope_fmt, name=sym))


def compile_ling33_mla_bms_seal_aot(g: Ling33CsaGeometry, *, name: str | None = None) -> AotProgram:
    _check_ling33_csa(g)
    if not g.is_bms:
        raise ValueError(f"Ling-3.3 BMS seal requires i4m / i4m:i8, got {g.kv_cache!r}")
    sym = f"ling33_mla_bms_seal_{g.kv_cache_tag}" if name is None else name
    return _with_ling33_bms_geom(compile_mla_bms_seal_aot(rope_fmt=g.kv_layout.rope_fmt, name=sym))


def compile_ling33_mla_bms_seal_from_launch_rows_aot(g: Ling33CsaGeometry, *, name: str | None = None) -> AotProgram:
    _check_ling33_csa(g)
    if not g.is_bms:
        raise ValueError(f"Ling-3.3 BMS seal_from requires i4m / i4m:i8, got {g.kv_cache!r}")
    sym = f"ling33_mla_bms_seal_from_{g.kv_cache_tag}" if name is None else name
    return _with_ling33_bms_geom(compile_mla_bms_seal_from_launch_rows_aot(rope_fmt=g.kv_layout.rope_fmt, name=sym))


class _Ling33QAbsorbBf16:
    """Pre-absorbed BF16 ``q_nope [rows, H, 128] @ w_kc_t [H, 512, 128]^T`` + ``video_rope`` tail."""

    def __init__(self, g: Ling33CsaGeometry, *, compute_warps: int = 4):
        self.g = g
        self.uk = BatchedBf16Gemm(
            n=g.kv_lora_rank,
            k=g.qk_nope_dim,
            batch=g.heads,
            a_row=g.heads * g.qk_head_dim,
            a_batch=g.qk_head_dim,
            o_row=g.heads * g.latent_dim,
            o_batch=g.latent_dim,
            compute_warps=compute_warps,
        )
        self.tail = _LingQueryTailRope(g.heads, g.mrope_section)

    @cute.jit
    def _launch(
        self,
        q_raw: cute.Pointer,
        w_kc_t: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        query: cute.Pointer,
        rows: Int32,
        rope_mscale: Float32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            self.uk(q_raw, w_kc_t, query, rows, stream, live_rows_ptr=live_rows_ptr)
            self.tail._launch(
                q_raw, positions, inv_freq, query, rows, rope_mscale, stream,
                live_rows_ptr=live_rows_ptr,
            )

    @cute.jit
    def __call__(
        self,
        q_raw: cute.Pointer,
        w_kc_t: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        query: cute.Pointer,
        rows: Int32,
        rope_mscale: Float32,
        stream: cuda.CUstream,
    ):
        self._launch(q_raw, w_kc_t, positions, inv_freq, query, rows, rope_mscale, stream)


class _Ling33QAbsorbBf16Live:
    def __init__(self, inner: _Ling33QAbsorbBf16):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        q_raw: cute.Pointer,
        w_kc_t: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        query: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        rope_mscale: Float32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            q_raw, w_kc_t, positions, inv_freq, query, rows, rope_mscale, stream,
            live_rows_ptr=live_rows_ptr,
        )


def compile_ling33_mla_q_absorb_bf16_aot(
    g: Ling33CsaGeometry = LING33_CSA,
    *,
    mode: str = "decode",
    live_rows: bool = False,
    name: str | None = None,
) -> AotProgram:
    """Compile pre-absorbed BF16 Q-absorb over load-transposed ``w_kc_t [H, 512, 128]``
    (from checkpoint ``w_kc [H, 128, 512]``) + interleaved ``video_rope`` query tail."""
    _check_ling33_csa(g)
    _check_live_rows(live_rows)
    if mode not in ("decode", "prefill"):
        raise ValueError(f"Ling-3.3 Q-absorb mode must be 'decode' or 'prefill', got {mode!r}")
    if live_rows and mode != "decode":
        raise ValueError("live_rows is supported only for decode Q-absorb")
    warps = 4 if mode == "decode" else 8
    operands = with_live_rows(
        (
            Operand("q_raw", torch.bfloat16, f"[rows,{g.heads},192]"),
            Operand(
                "w_kc_t",
                torch.bfloat16,
                f"[{g.heads},512,128]",
                note="load-transposed from checkpoint w_kc [H,128,512], strides (65536,128,1)",
            ),
            Operand("positions", torch.int64, "[rows,3]", align=8, note="Ling video_rope M-RoPE (T,H,W)"),
            Operand("inv_freq", torch.float32, "[32]", align=4),
            Operand("query", torch.bfloat16, f"[rows,{g.heads},576]", "out"),
        ),
        live_rows,
    )
    inner = _Ling33QAbsorbBf16(g, compute_warps=warps)
    launch = _Ling33QAbsorbBf16Live(inner) if live_rows else inner
    sym = (
        f"ling33_mla_q_absorb_bf16_h{g.heads}_{mode}" + ("_live" if live_rows else "")
        if name is None
        else name
    )
    return compile_program(
        launch,
        name=sym,
        operands=operands,
        scalars=(Scalar("rows"), _ROPE_MSCALE_SCALAR),
        key=("ling33_mla_q_absorb_bf16", g.heads, mode, g.mrope_section, inner.uk.key())
        + (("live_rows",) if live_rows else ()),
        geometry={
            "family": "ling33",
            "heads": g.heads,
            "qk_nope_dim": g.qk_nope_dim,
            "qk_rope_dim": g.qk_rope_dim,
            "kv_lora_rank": g.kv_lora_rank,
            "mode": mode,
            "compute_warps": warps,
            "weight_dtype": "bfloat16",
            "checkpoint_w_kc_shape": [g.heads, 128, 512],
            "transposed_w_kc_shape": [g.heads, 512, 128],
            "transposed_w_kc_strides": [512 * 128, 128, 1],
            "mrope_layout": "video_rope",
            "mrope_section": list(g.mrope_section),
            "rope_pairing": "interleaved",
            "rope_phase_round": "bf16",
            "rope_mscale": "runtime_float32",
            **({"live_rows": True} if live_rows else {}),
        },
        version=2,
        validate_scalars=validate_ling3_mla_rope_scalars,
        doc=compile_ling33_mla_q_absorb_bf16_aot.__doc__,
    )


class _Ling33MlaUvBf16:
    """Unfused BF16 ``attn [rows, H, 512] @ w_vc_t [H, 128, 512]^T -> out [rows, H, 128]``."""

    def __init__(self, g: Ling33CsaGeometry, *, compute_warps: int = 4):
        self.uv = BatchedBf16Gemm(
            n=g.v_head_dim,
            k=g.kv_lora_rank,
            batch=g.heads,
            a_row=g.heads * g.kv_lora_rank,
            a_batch=g.kv_lora_rank,
            o_row=g.heads * g.v_head_dim,
            o_batch=g.v_head_dim,
            compute_warps=compute_warps,
        )

    @cute.jit
    def _launch(
        self,
        attn: cute.Pointer,
        w_vc_t: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            self.uv(attn, w_vc_t, out, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(
        self,
        attn: cute.Pointer,
        w_vc_t: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(attn, w_vc_t, out, rows, stream)


class _Ling33MlaUvBf16Live:
    def __init__(self, inner: _Ling33MlaUvBf16):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        attn: cute.Pointer,
        w_vc_t: cute.Pointer,
        out: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(attn, w_vc_t, out, rows, stream, live_rows_ptr=live_rows_ptr)


class BatchedBf16GateUvGemm(BatchedBf16Gemm):
    """Fused BF16 ``w_vc_t`` UV GEMM + head-wise scalar BF16-rounded sigmoid gate (0 extra SMEM).

    Computes ``out[r, h, d] = bf16(bf16(uv[r, h, d]) * bf16(sigmoid(f32(g_logits[r, h]))))``,
    matching unfused :class:`BatchedBf16Gemm` + ``pointwise.HeadGate`` bit-for-bit while
    eliminating the ``[rows, H, 128]`` HBM round-trip and extra launch.
    """

    def key(self) -> tuple:
        return ("bf16_head_gate_uv",) + super().key()

    @cute.jit
    def __call__(
        self,
        a: cute.Pointer,
        w: cute.Pointer,
        g_logits: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        a_t = cute.make_tensor(
            a, cute.make_layout((rows, self.k, self.batch), stride=(self.a_row, 1, self.a_batch))
        )
        w_t = cute.make_tensor(
            w, cute.make_layout((self.n, self.k, self.batch), stride=(self.k, 1, self.n * self.k))
        )
        o_t = cute.make_tensor(
            out, cute.make_layout((rows, self.n, self.batch), stride=(self.o_row, 1, self.o_batch))
        )
        s_a, s_b = self._smem_layouts()
        tiled_mma = self._tiled_mma()
        storage = self._storage(s_a, s_b)
        tma_a, tma_tensor_a = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            a_t,
            cute.slice_(s_a, (None, None, 0)),
            (self.tile_m, self.tile_k),
            num_multicast=1,
        )
        tma_b, tma_tensor_b = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            w_t,
            cute.slice_(s_b, (None, None, 0)),
            (self.tile_n, self.tile_k),
            num_multicast=1,
        )
        grid_m = (rows + Int32(self.tile_m - 1)) // Int32(self.tile_m)
        self.gate_kernel(
            tma_tensor_a,
            tma_tensor_b,
            o_t,
            g_logits,
            tma_a,
            tma_b,
            s_a,
            s_b,
            tiled_mma,
            storage,
            rows,
            live_rows_ptr,
        ).launch(
            grid=(grid_m, self.n_tiles, self.batch),
            block=[self.num_threads, 1, 1],
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def gate_kernel(
        self,
        source: cute.Tensor,
        weight: cute.Tensor,
        output: cute.Tensor,
        g_logits: cute.Pointer,
        tma_atom_a: cute.CopyAtom,
        tma_atom_b: cute.CopyAtom,
        s_a_layout: cute.ComposedLayout,
        s_b_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
        SharedStorage: cutlass.Constexpr,
        num_tokens: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        m_tile, n_tile, batch = cute.arch.block_idx()
        live_tokens = num_tokens
        if cutlass.const_expr(live_rows_ptr is not None):
            live_tokens = load_live_rows(num_tokens, live_rows_ptr)
            if Int32(m_tile) * Int32(self.tile_m) >= live_tokens:
                exit_thread()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        s_a = storage.sA.get_tensor(s_a_layout.outer, swizzle=s_a_layout.inner)
        s_b = storage.sB.get_tensor(s_b_layout.outer, swizzle=s_b_layout.inner)
        tma_bytes = (self.tile_m + self.tile_n) * self.tile_k * cutlass.BFloat16.width // 8
        load_pipeline = pipeline.PipelineTmaAsync.create(
            num_stages=self.num_stages,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self.num_compute_warps),
            tx_count=tma_bytes,
            barrier_storage=storage.mbar_ptr.data_ptr(),
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),
        )
        cute.arch.sync_threads()
        g_a = cute.local_tile(source, (self.tile_m, self.tile_k), (None, None, None))
        g_b = cute.local_tile(weight, (self.tile_n, self.tile_k), (None, None, None))
        cta_layout = cute.make_layout(1)
        t_as, t_ag = cpasync.tma_partition(
            tma_atom_a, 0, cta_layout, cute.group_modes(s_a, 0, 2), cute.group_modes(g_a, 0, 2)
        )
        t_bs, t_bg = cpasync.tma_partition(
            tma_atom_b, 0, cta_layout, cute.group_modes(s_b, 0, 2), cute.group_modes(g_b, 0, 2)
        )
        if warp_idx < Int32(self.num_compute_warps):
            consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_stages)
            thr_mma = tiled_mma.get_slice(tidx)
            t_csa = thr_mma.partition_A(s_a)
            t_csb = thr_mma.partition_B(s_b)
            t_cra = thr_mma.make_fragment_A(t_csa[None, None, None, 0])
            t_crb = thr_mma.make_fragment_B(t_csb[None, None, None, 0])
            acc = cute.make_rmem_tensor(thr_mma.partition_shape_C((self.tile_m, self.tile_n)), Float32)
            acc.fill(0.0)
            copy_a = cute.make_tiled_copy_A(
                cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), cutlass.BFloat16),
                tiled_mma,
            ).get_slice(tidx)
            copy_b = cute.make_tiled_copy_B(
                cute.make_copy_atom(warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4), cutlass.BFloat16),
                tiled_mma,
            ).get_slice(tidx)
            t_ssa = copy_a.partition_S(s_a)
            t_ssb = copy_b.partition_S(s_b)
            for _k in cutlass.range(self.k_tiles, unroll_full=False):
                load_pipeline.consumer_wait(consumer_state)
                shared_a = t_ssa[None, None, None, consumer_state.index]
                shared_b = t_ssb[None, None, None, consumer_state.index]
                target_a = copy_a.retile(t_cra)
                target_b = copy_b.retile(t_crb)
                cute.copy(copy_a, shared_a[None, None, 0], target_a[None, None, 0])
                cute.copy(copy_b, shared_b[None, None, 0], target_b[None, None, 0])
                for kk in cutlass.range_constexpr(cute.size(shared_a.shape[2])):
                    if kk < cute.size(shared_a.shape[2]) - 1:
                        cute.copy(copy_a, shared_a[None, None, kk + 1], target_a[None, None, kk + 1])
                        cute.copy(copy_b, shared_b[None, None, kk + 1], target_b[None, None, kk + 1])
                    cute.gemm(thr_mma, acc, t_cra[None, None, kk], t_crb[None, None, kk], acc)
                cute.arch.fence_view_async_shared()
                load_pipeline.consumer_release(consumer_state)
                consumer_state.advance()
            coordinates = thr_mma.partition_C(cute.make_identity_tensor((self.tile_m, self.tile_n)))
            base = Int64(output.iterator.toint())
            m_reps = cute.size(acc, mode=[1])
            n_reps = cute.size(acc, mode=[2])
            for m_idx in cutlass.range_constexpr(m_reps):
                for half in cutlass.range_constexpr(2):
                    v_base = 2 * half
                    token = m_tile * Int32(self.tile_m) + coordinates[(v_base, m_idx, 0)][0]
                    if token < live_tokens:
                        g_val = Float32(g_logits[Int64(token) * Int64(self.batch) + Int64(batch)])
                        sig = _bf16(_sigmoid(g_val))
                        for n_idx in cutlass.range_constexpr(n_reps):
                            column = n_tile * Int32(self.tile_n) + coordinates[(v_base, m_idx, n_idx)][1]
                            v0 = _mul(_bf16(acc[(v_base, m_idx, n_idx)]), sig)
                            v1 = _mul(_bf16(acc[(v_base + 1, m_idx, n_idx)]), sig)
                            at = (
                                Int64(token) * Int64(self.o_row)
                                + Int64(batch) * Int64(self.o_batch)
                                + Int64(column)
                            ) * Int64(2)
                            st_global_u32(base + at, pack_f32x2_to_bfloat2(v0, v1))
        elif warp_idx == Int32(self.producer_warp):
            producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_stages)
            for k_tile in cutlass.range(self.k_tiles, unroll_full=False):
                load_pipeline.producer_acquire(producer_state)
                cute.copy(
                    tma_atom_a,
                    t_ag[(None, m_tile, k_tile, batch)],
                    t_as[(None, producer_state.index)],
                    tma_bar_ptr=load_pipeline.producer_get_barrier(producer_state),
                )
                cute.copy(
                    tma_atom_b,
                    t_bg[(None, n_tile, k_tile, batch)],
                    t_bs[(None, producer_state.index)],
                    tma_bar_ptr=load_pipeline.producer_get_barrier(producer_state),
                )
                load_pipeline.producer_commit(producer_state)
                producer_state.advance()
            load_pipeline.producer_tail(producer_state)


class _Ling33MlaGateUvBf16:
    """Fused BF16 ``w_vc_t`` UV + head-wise scalar BF16-rounded sigmoid gate."""

    def __init__(self, g: Ling33CsaGeometry, *, compute_warps: int = 4):
        self.uv = BatchedBf16GateUvGemm(
            n=g.v_head_dim,
            k=g.kv_lora_rank,
            batch=g.heads,
            a_row=g.heads * g.kv_lora_rank,
            a_batch=g.kv_lora_rank,
            o_row=g.heads * g.v_head_dim,
            o_batch=g.v_head_dim,
            compute_warps=compute_warps,
        )

    @cute.jit
    def _launch(
        self,
        attn: cute.Pointer,
        w_vc_t: cute.Pointer,
        g_logits: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            self.uv(attn, w_vc_t, g_logits, out, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(
        self,
        attn: cute.Pointer,
        w_vc_t: cute.Pointer,
        g_logits: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(attn, w_vc_t, g_logits, out, rows, stream)


class _Ling33MlaGateUvBf16Live:
    def __init__(self, inner: _Ling33MlaGateUvBf16):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        attn: cute.Pointer,
        w_vc_t: cute.Pointer,
        g_logits: cute.Pointer,
        out: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(attn, w_vc_t, g_logits, out, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_ling33_mla_uv_bf16_aot(
    g: Ling33CsaGeometry = LING33_CSA,
    *,
    mode: str = "decode",
    live_rows: bool = False,
    name: str | None = None,
) -> AotProgram:
    """Compile unfused pre-absorbed BF16 UV over load-transposed ``w_vc_t [H, 128, 512]``
    (from checkpoint ``w_vc [H, 512, 128]``)."""
    _check_ling33_csa(g)
    _check_live_rows(live_rows)
    if mode not in ("decode", "prefill"):
        raise ValueError(f"Ling-3.3 UV mode must be 'decode' or 'prefill', got {mode!r}")
    if live_rows and mode != "decode":
        raise ValueError("live_rows is supported only for decode UV")
    warps = 4 if mode == "decode" else 8
    operands = with_live_rows(
        (
            Operand("attn", torch.bfloat16, f"[rows,{g.heads},512]"),
            Operand(
                "w_vc_t",
                torch.bfloat16,
                f"[{g.heads},128,512]",
                note="load-transposed from checkpoint w_vc [H,512,128], strides (65536,512,1)",
            ),
            Operand("out", torch.bfloat16, f"[rows,{g.heads},128]", "out"),
        ),
        live_rows,
    )
    inner = _Ling33MlaUvBf16(g, compute_warps=warps)
    launch = _Ling33MlaUvBf16Live(inner) if live_rows else inner
    sym = f"ling33_mla_uv_bf16_h{g.heads}_{mode}" + ("_live" if live_rows else "") if name is None else name
    return compile_program(
        launch,
        name=sym,
        operands=operands,
        scalars=(Scalar("rows"),),
        key=("ling33_mla_uv_bf16", g.heads, mode, inner.uv.key()) + (("live_rows",) if live_rows else ()),
        geometry={
            "family": "ling33",
            "heads": g.heads,
            "kv_lora_rank": g.kv_lora_rank,
            "v_head_dim": g.v_head_dim,
            "mode": mode,
            "compute_warps": warps,
            "weight_dtype": "bfloat16",
            "checkpoint_w_vc_shape": [g.heads, 512, 128],
            "transposed_w_vc_shape": [g.heads, 128, 512],
            "transposed_w_vc_strides": [128 * 512, 512, 1],
            **({"live_rows": True} if live_rows else {}),
        },
        doc=compile_ling33_mla_uv_bf16_aot.__doc__,
    )


def compile_ling33_mla_gate_uv_bf16_aot(
    g: Ling33CsaGeometry = LING33_CSA,
    *,
    mode: str = "decode",
    live_rows: bool = False,
    name: str | None = None,
) -> AotProgram:
    """Compile fused pre-absorbed BF16 UV + head-wise scalar BF16-rounded sigmoid gate."""
    _check_ling33_csa(g)
    _check_live_rows(live_rows)
    if mode not in ("decode", "prefill"):
        raise ValueError(f"Ling-3.3 gated UV mode must be 'decode' or 'prefill', got {mode!r}")
    if live_rows and mode != "decode":
        raise ValueError("live_rows is supported only for decode gated UV")
    warps = 4 if mode == "decode" else 8
    operands = with_live_rows(
        (
            Operand("attn", torch.bfloat16, f"[rows,{g.heads},512]"),
            Operand(
                "w_vc_t",
                torch.bfloat16,
                f"[{g.heads},128,512]",
                note="load-transposed from checkpoint w_vc [H,512,128], strides (65536,512,1)",
            ),
            Operand("g_logits", torch.bfloat16, f"[rows,{g.heads}]"),
            Operand("out", torch.bfloat16, f"[rows,{g.heads},128]", "out"),
        ),
        live_rows,
    )
    inner = _Ling33MlaGateUvBf16(g, compute_warps=warps)
    launch = _Ling33MlaGateUvBf16Live(inner) if live_rows else inner
    sym = (
        f"ling33_mla_gate_uv_bf16_h{g.heads}_{mode}" + ("_live" if live_rows else "")
        if name is None
        else name
    )
    return compile_program(
        launch,
        name=sym,
        operands=operands,
        scalars=(Scalar("rows"),),
        key=("ling33_mla_gate_uv_bf16", g.heads, mode, inner.uv.key())
        + (("live_rows",) if live_rows else ()),
        geometry={
            "family": "ling33",
            "heads": g.heads,
            "kv_lora_rank": g.kv_lora_rank,
            "v_head_dim": g.v_head_dim,
            "mode": mode,
            "compute_warps": warps,
            "weight_dtype": "bfloat16",
            "checkpoint_w_vc_shape": [g.heads, 512, 128],
            "transposed_w_vc_shape": [g.heads, 128, 512],
            "transposed_w_vc_strides": [128 * 512, 512, 1],
            "mla_gate_input": "normed",
            "mla_gate_round": "bf16",
            "gate_granularity": "head_wise",
            **({"live_rows": True} if live_rows else {}),
        },
        doc=compile_ling33_mla_gate_uv_bf16_aot.__doc__,
    )


def compile_ling33_sparse_mla_aot(
    g: Ling33CsaGeometry = LING33_CSA,
    *,
    route: str = "prefill",
    max_rows: int = 64,
    precision: str = "fp8",
    kv_cache: str | None = None,
    plan_capacity_rows: int | None = None,
    sm_count: int | None = None,
    full_launch_splits: int | None = None,
    zero_masked_v: bool = True,
    elide_single_split: bool = True,
    live_rows: bool = False,
    name: str | None = None,
) -> AotProgram:
    """Compile Ling-3.3 sparse MLA (``softmax_scale = 192^-0.5``, ``qk = 576``, ``topk = 2112``)
    across all 8 MLA KV formats (``bf16, fp8, i8:bf16, i8:i8, i4:bf16, i4:i8, i4m:bf16, i4m:i8``)."""
    _check_ling33_csa(g)
    _check_live_rows(live_rows)
    max_rows = _check_max_rows(max_rows, prog="ling33_sparse_mla")
    fmt = g.kv_cache if kv_cache is None else kv_cache
    g_eff = g if fmt == g.kv_cache else replace(g, kv_cache=fmt)
    if g_eff.is_bms and route == "decode" and max_rows > KV_BMS_SEAL_ROWS:
        raise ValueError(
            f"Ling-3.3 BMS sparse MLA decode ({g_eff.kv_cache}) requires max_rows <= {KV_BMS_SEAL_ROWS}, "
            f"got {max_rows}"
        )
    prog = compile_glm_sparse_mla_aot(
        g_eff,
        route=route,
        max_rows=max_rows,
        name="ling33_sparse_mla",
        fp32_partials=False,
        full_launch_splits=full_launch_splits,
        sm_count=sm_count,
        plan_capacity_rows=plan_capacity_rows,
        zero_masked_v=zero_masked_v,
        elide_single_split=elide_single_split,
        precision=precision,
        kv_cache=g_eff.kv_cache,
        live_rows=live_rows,
    )
    tag = g_eff.kv_cache_tag
    prec_tag = "_bf16" if (g_eff.kv_cache == "fp8" and precision == "bf16") else ""
    sym = (
        f"ling33_sparse_mla_{route}_h{g_eff.heads}_{tag}{prec_tag}_m{max_rows}"
        + ("_live" if live_rows else "")
        if name is None
        else name
    )
    geom = {
        **prog.geometry,
        "family": "ling33",
        "kv_cache": g_eff.kv_cache,
        "kv_cache_tag": tag,
        "record_bytes": g_eff.record_bytes,
        "page_stride_bytes": g_eff.page_stride_bytes,
        "mla_softmax_scale": "qk_head_dim",
    }
    return replace(prog, name=sym, geometry=geom)


# ---------------------------------------------------------------------------
# K5: Fused Add+RMSNorm & KDA Hot-Path Fusion (Absorbed from #770)
# ---------------------------------------------------------------------------


class _Ling33AddRmsNorm:
    """``GlmAddRmsNorm(4096, 1e-6)`` with ``rows == 0`` launch guard.

    Matches ``BailingMoeV3RMSNorm`` bit-for-bit:
    ``residual = bf16(residual + delta)`` (when ``deltas > 0``) then
    ``out = bf16(weight * bf16(residual * rsqrt(mean(residual^2) + 1e-6)))``.
    """

    def __init__(self, width: int, eps: float, *, head_split: bool = False):
        self.inner = GlmAddRmsNorm(width, eps, head_split=head_split)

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
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            self.inner._launch(
                residual, delta0, delta1, weight, out, rows, deltas, stream,
                live_rows_ptr=live_rows_ptr,
            )


class _Ling33AddRmsNormLive:
    def __init__(self, inner: _Ling33AddRmsNorm):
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
        self.inner(
            residual, delta0, delta1, weight, out, rows, deltas, stream,
            live_rows_ptr=live_rows_ptr,
        )


def compile_ling33_add_rmsnorm_aot(
    g: Ling33CsaGeometry = LING33_CSA,
    *,
    head_split: bool = False,
    live_rows: bool = False,
    name: str | None = None,
) -> AotProgram:
    """Compile fused ``Residual + RMSNorm`` (``H=4096, eps=1e-6``), eliminating 144 round-trips/step."""
    _check_ling33_csa(g)
    _check_live_rows(live_rows)
    if not isinstance(head_split, bool):
        raise ValueError(f"head_split must be a bool, got {head_split!r}")
    inner = _Ling33AddRmsNorm(g.hidden, g.norm_eps, head_split=head_split)
    launch = _Ling33AddRmsNormLive(inner) if live_rows else inner
    h = g.hidden
    operands = with_live_rows(
        (
            Operand("residual", torch.bfloat16, f"[rows,{h}]", "inout"),
            Operand("delta0", torch.bfloat16, f"[rows,{h}]"),
            Operand("delta1", torch.bfloat16, f"[rows,{h}]"),
            Operand("weight", torch.bfloat16, f"[{h}]"),
            Operand("out", torch.bfloat16, f"[rows,{h}]", "out"),
        ),
        live_rows,
    )
    sym = (
        f"ling33_add_rmsnorm_h{h}"
        + ("_head_split" if head_split else "")
        + ("_live" if live_rows else "")
        if name is None
        else name
    )
    return compile_program(
        launch,
        name=sym,
        operands=operands,
        scalars=(Scalar("rows"), Scalar("deltas")),
        key=("ling33_add_rmsnorm", h, g.norm_eps, head_split) + (("live_rows",) if live_rows else ()),
        geometry={
            "family": "ling33",
            "hidden": h,
            "eps": g.norm_eps,
            "head_split": head_split,
            "exact_row_cap": 2**31 - 1,
            **({"live_rows": True} if live_rows else {}),
        },
        doc=compile_ling33_add_rmsnorm_aot.__doc__,
    )


class Ling33KdaConvPrep:
    """Fused Ling KDA conv + SiLU(BF16) + L2-norm(q/k -> BF16) + lower-bound decay + FP32 beta
    + speculative replay writer reading ``(q, k, v, decay, beta)`` directly (zero ``_ProjectedKdaPack``).

    Preserves Ling frozen L1b (#514) rounding points bit-for-bit:
    - ``kda_conv_round = "bf16"``
    - ``kda_l2_eps = 1e-6``, ``kda_qk_round = "bf16"`` (before ``128^-0.5`` q scaling)
    - ``kda_gate = "lower_bound"`` (``-5.0 * sigmoid(exp(A_log) * (decay + dt_bias))``)
    - ``kda_beta = "f32"`` (FP32 ``sigmoid(beta)``, NO BF16 rounding)
    """

    def __init__(
        self,
        *,
        heads: int,
        lower_bound: float = -5.0,
        eps: float = 1.0e-6,
        round_qk: bool = True,
        replay_rows: int = REPLAY_ROWS,
    ):
        self.heads = int(heads)
        self.width = self.heads * KDA_HEAD
        self.channels = 3 * self.width
        self.lower_bound = float(lower_bound)
        self.eps = float(eps)
        self.scale = KDA_HEAD ** -0.5
        self.round_qk = bool(round_qk)
        self.replay_rows = int(replay_rows)
        self.beta_off, self.proj_off, _ = kda_replay_layout(self.heads, self.channels, self.replay_rows)

    @cute.jit
    def __call__(
        self,
        q_in: cute.Pointer,
        k_in: cute.Pointer,
        v_in: cute.Pointer,
        decay_in: cute.Pointer,
        beta_in: cute.Pointer,
        conv_w: cute.Pointer,
        a_log: cute.Pointer,
        dt_bias: cute.Pointer,
        conv_state: cute.Pointer,
        slots: cute.Pointer,
        seq_first: cute.Pointer,
        q_prep: cute.Pointer,
        k_prep: cute.Pointer,
        decay_prep: cute.Pointer,
        v_prep: cute.Pointer,
        beta_prep: cute.Pointer,
        replay: cute.Pointer,
        spec: Int32,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            m = Int64(rows)
            d = self.width
            c = self.channels
            self.kernel(
                q_in,
                k_in,
                v_in,
                decay_in,
                cute.make_tensor(beta_in, cute.make_layout((m, self.heads), stride=(self.heads, 1))),
                cute.make_tensor(conv_w, cute.make_layout((c, CONV_TAPS), stride=(CONV_TAPS, 1))),
                cute.make_tensor(a_log, cute.make_layout((self.heads,))),
                cute.make_tensor(dt_bias, cute.make_layout((d,))),
                conv_state,
                cute.make_tensor(slots, cute.make_layout((m,))),
                cute.make_tensor(seq_first, cute.make_layout((m,))),
                q_prep,
                k_prep,
                decay_prep,
                v_prep,
                cute.make_tensor(beta_prep, cute.make_layout((m, self.heads), stride=(self.heads, 1))),
                replay,
                spec,
                rows,
                live_rows_ptr,
            ).launch(grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def _conv_silu_4(
        self,
        src_base: Int64,
        conv_w: cute.Tensor,
        state: cute.Tensor,
        first: Int64,
        rel: Int64,
        slot: Int64,
        part_off: cutlass.Constexpr,
        col_k0: Int64,
        replay_proj_row: Int64,
        spec: Int32,
    ) -> tuple[Float32, Float32, Float32, Float32]:
        d = Int64(self.width)
        ch0 = Int64(part_off) + col_k0
        acc = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Float32)
        for i in cutlass.range_constexpr(4):
            acc[i] = Float32(0.0)
        for j in cutlass.range_constexpr(CONV_TAPS):
            s = rel - Int64(CONV_TAPS - 1 - j)
            x0, x1, x2, x3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
            if s >= Int64(0):
                addr = src_base + ((first + s) * d + col_k0) * Int64(2)
                w0, w1 = ld_global_v2_u32(addr)
                if cutlass.const_expr(j == CONV_TAPS - 1):
                    if spec != Int32(0):
                        st_global_v2_u32(replay_proj_row + ch0 * Int64(2), w0, w1)
                x0, x1 = _bf16_lo(w0), _bf16_hi(w0)
                x2, x3 = _bf16_lo(w1), _bf16_hi(w1)
            elif slot >= Int64(0):
                st_r = Int64(CONV_TAPS - 1) + s
                x0 = Float32(state[st_r, ch0 + Int64(0)])
                x1 = Float32(state[st_r, ch0 + Int64(1)])
                x2 = Float32(state[st_r, ch0 + Int64(2)])
                x3 = Float32(state[st_r, ch0 + Int64(3)])
            acc[0] = acc[0] + Float32(conv_w[ch0 + Int64(0), j]) * x0
            acc[1] = acc[1] + Float32(conv_w[ch0 + Int64(1), j]) * x1
            acc[2] = acc[2] + Float32(conv_w[ch0 + Int64(2), j]) * x2
            acc[3] = acc[3] + Float32(conv_w[ch0 + Int64(3), j]) * x3
        s0 = div_rn_f32(acc[0], Float32(1.0) + cute.math.exp(-acc[0], fastmath=False))
        s1 = div_rn_f32(acc[1], Float32(1.0) + cute.math.exp(-acc[1], fastmath=False))
        s2 = div_rn_f32(acc[2], Float32(1.0) + cute.math.exp(-acc[2], fastmath=False))
        s3 = div_rn_f32(acc[3], Float32(1.0) + cute.math.exp(-acc[3], fastmath=False))
        p0 = pack_f32x2_to_bfloat2(s0, s1)
        p1 = pack_f32x2_to_bfloat2(s2, s3)
        return _bf16_lo(p0), _bf16_hi(p0), _bf16_lo(p1), _bf16_hi(p1)

    @cute.kernel
    def kernel(
        self,
        q_in: cute.Pointer,
        k_in: cute.Pointer,
        v_in: cute.Pointer,
        decay_in: cute.Pointer,
        beta_in: cute.Tensor,
        conv_w: cute.Tensor,
        a_log: cute.Tensor,
        dt_bias: cute.Tensor,
        conv_state: cute.Pointer,
        slots: cute.Tensor,
        seq_first: cute.Tensor,
        q_prep: cute.Pointer,
        k_prep: cute.Pointer,
        decay_prep: cute.Pointer,
        v_prep: cute.Pointer,
        beta_prep: cute.Tensor,
        replay_ptr: cute.Pointer,
        spec: Int32,
        rows: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if row >= Int64(load_live_rows(rows, live_rows_ptr)):
                exit_thread()
        head = Int64(cute.arch.block_idx()[1])
        lane = Int32(cute.arch.thread_idx()[0])
        k0 = Int64(lane) * Int64(4)
        col = head * Int64(KDA_HEAD)
        col_k0 = col + k0

        first = Int64(seq_first[row])
        slot = Int64(slots[row])
        rel = row - first
        state = _conv_state(conv_state, slot, self.channels)

        r_base = Int64(replay_ptr.toint())
        replay_proj_row = r_base + Int64(self.proj_off) + row * Int64(self.channels * 2)

        q0, q1, q2, q3 = self._conv_silu_4(
            Int64(q_in.toint()), conv_w, state, first, rel, slot, 0, col_k0, replay_proj_row, spec
        )
        k0v, k1v, k2v, k3v = self._conv_silu_4(
            Int64(k_in.toint()), conv_w, state, first, rel, slot, self.width, col_k0, replay_proj_row, spec
        )
        v0, v1, v2, v3 = self._conv_silu_4(
            Int64(v_in.toint()), conv_w, state, first, rel, slot, 2 * self.width, col_k0, replay_proj_row, spec
        )

        q_sq = Float32(0.0)
        q_sq = q_sq + q0 * q0
        q_sq = q_sq + q1 * q1
        q_sq = q_sq + q2 * q2
        q_sq = q_sq + q3 * q3

        k_sq = Float32(0.0)
        k_sq = k_sq + k0v * k0v
        k_sq = k_sq + k1v * k1v
        k_sq = k_sq + k2v * k2v
        k_sq = k_sq + k3v * k3v

        rate = cute.math.exp(Float32(a_log[head]), fastmath=False)
        gw0, gw1 = ld_global_v2_u32(
            Int64(decay_in.toint()) + (row * Int64(self.width) + col_k0) * Int64(2)
        )
        g0, g1 = _bf16_lo(gw0), _bf16_hi(gw0)
        g2, g3 = _bf16_lo(gw1), _bf16_hi(gw1)

        d0 = cute.math.exp(
            Float32(self.lower_bound) * _sigmoid(rate * (g0 + Float32(dt_bias[col_k0 + Int64(0)]))),
            fastmath=False,
        )
        d1 = cute.math.exp(
            Float32(self.lower_bound) * _sigmoid(rate * (g1 + Float32(dt_bias[col_k0 + Int64(1)]))),
            fastmath=False,
        )
        d2 = cute.math.exp(
            Float32(self.lower_bound) * _sigmoid(rate * (g2 + Float32(dt_bias[col_k0 + Int64(2)]))),
            fastmath=False,
        )
        d3 = cute.math.exp(
            Float32(self.lower_bound) * _sigmoid(rate * (g3 + Float32(dt_bias[col_k0 + Int64(3)]))),
            fastmath=False,
        )

        q_norm = cute.math.sqrt(_warp_sum(q_sq) + Float32(self.eps), fastmath=False)
        k_norm = cute.math.sqrt(_warp_sum(k_sq) + Float32(self.eps), fastmath=False)

        scale = Float32(self.scale)
        if cutlass.const_expr(self.round_qk):
            q0 = _bf16(div_rn_f32(q0, q_norm)) * scale
            q1 = _bf16(div_rn_f32(q1, q_norm)) * scale
            q2 = _bf16(div_rn_f32(q2, q_norm)) * scale
            q3 = _bf16(div_rn_f32(q3, q_norm)) * scale

            k0v = _bf16(div_rn_f32(k0v, k_norm))
            k1v = _bf16(div_rn_f32(k1v, k_norm))
            k2v = _bf16(div_rn_f32(k2v, k_norm))
            k3v = _bf16(div_rn_f32(k3v, k_norm))
        else:
            q0 = div_rn_f32(q0, q_norm) * scale
            q1 = div_rn_f32(q1, q_norm) * scale
            q2 = div_rn_f32(q2, q_norm) * scale
            q3 = div_rn_f32(q3, q_norm) * scale

            k0v = div_rn_f32(k0v, k_norm)
            k1v = div_rn_f32(k1v, k_norm)
            k2v = div_rn_f32(k2v, k_norm)
            k3v = div_rn_f32(k3v, k_norm)

        # Ling frozen L1b: FP32 sigmoid(beta), NO BF16 rounding.
        beta = _sigmoid(Float32(beta_in[row, head]))

        elem_off_f32 = (row * Int64(self.width) + col_k0) * Int64(4)
        st_global_v4_f32(Int64(q_prep.toint()) + elem_off_f32, q0, q1, q2, q3)

        if spec != Int32(0):
            rh_base = r_base + ((row * Int64(self.heads) + head) * Int64(3 * KDA_HEAD) + k0) * Int64(4)
            st_global_v4_f32(rh_base, k0v, k1v, k2v, k3v)
            st_global_v4_f32(rh_base + Int64(KDA_HEAD * 4), d0, d1, d2, d3)
            st_global_v4_f32(rh_base + Int64(2 * KDA_HEAD * 4), v0, v1, v2, v3)
            if lane == Int32(0):
                replay_beta = _replay_beta(r_base + Int64(self.beta_off), self.heads, self.replay_rows)
                replay_beta[row, head] = beta
        else:
            st_global_v4_f32(Int64(k_prep.toint()) + elem_off_f32, k0v, k1v, k2v, k3v)
            st_global_v4_f32(Int64(decay_prep.toint()) + elem_off_f32, d0, d1, d2, d3)
            v_addr = Int64(v_prep.toint()) + (row * Int64(self.width) + col_k0) * Int64(2)
            st_global_v2_u32(v_addr, pack_f32x2_to_bfloat2(v0, v1), pack_f32x2_to_bfloat2(v2, v3))
            if lane == Int32(0):
                beta_prep[row, head] = beta


class Ling33KdaRecurrentFast:
    """High-occupancy vectorized KDA recurrence (1 v-row per warp, FP32 & BF16 state, ``Int64`` addressing).

    Grid ``(heads, 16, 1)`` = 1024 CTAs (TP1 64H) / 512 CTAs (TP2 32H), 256 threads (8 warps).
    Bit-exact with ``GlmfKdaRecurrent`` for both FP32 and BF16 state dtypes.
    """

    threads = 256
    v_block = 8

    def __init__(self, *, heads: int, state_bytes: int = 4, replay_rows: int = REPLAY_ROWS):
        if state_bytes not in (2, 4):
            raise ValueError(f"state_bytes must be 2 or 4, got {state_bytes!r}")
        self.heads = int(heads)
        self.width = self.heads * KDA_HEAD
        self.state_bytes = int(state_bytes)
        self.replay_rows = int(replay_rows)
        self.beta_off, _, _ = kda_replay_layout(self.heads, 3 * self.width, self.replay_rows)

    @cute.jit
    def __call__(
        self,
        q_prep: cute.Pointer,
        k_prep: cute.Pointer,
        decay_prep: cute.Pointer,
        v_prep: cute.Pointer,
        beta_prep: cute.Pointer,
        state: cute.Pointer,
        slots: cute.Pointer,
        out: cute.Pointer,
        replay: cute.Pointer,
        spec: Int32,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            m = Int64(rows)
            d = self.width
            self.kernel(
                q_prep,
                k_prep,
                decay_prep,
                cute.make_tensor(v_prep, cute.make_layout((m, d), stride=(d, 1))),
                cute.make_tensor(beta_prep, cute.make_layout((m, self.heads), stride=(self.heads, 1))),
                state,
                cute.make_tensor(slots, cute.make_layout((m,))),
                cute.make_tensor(out, cute.make_layout((m, d), stride=(d, 1))),
                replay,
                spec,
                rows,
                live_rows_ptr,
            ).launch(
                grid=(self.heads, KDA_HEAD // self.v_block, 1),
                block=(self.threads, 1, 1),
                stream=stream,
            )

    @cute.jit
    def _state_row_addr(self, state: cute.Pointer, slot: Int64, head: Int64, v_row: Int64, k0: Int64) -> Int64:
        elem = ((slot * Int64(self.heads) + head) * Int64(KDA_HEAD) + v_row) * Int64(KDA_HEAD) + k0
        return Int64(state.toint()) + elem * Int64(self.state_bytes)

    @cute.jit
    def _load_state(self, state: cute.Pointer, slot: Int64, head: Int64, v_row: Int64, k0: Int64):
        addr = self._state_row_addr(state, slot, head, v_row, k0)
        if cutlass.const_expr(self.state_bytes == 4):
            return ld_global_v4_f32(addr)
        w0, w1 = ld_global_v2_u32(addr)
        return _bf16_lo(w0), _bf16_hi(w0), _bf16_lo(w1), _bf16_hi(w1)

    @cute.jit
    def _store_state(
        self,
        state: cute.Pointer,
        slot: Int64,
        head: Int64,
        v_row: Int64,
        k0: Int64,
        s0: Float32,
        s1: Float32,
        s2: Float32,
        s3: Float32,
    ):
        addr = self._state_row_addr(state, slot, head, v_row, k0)
        if cutlass.const_expr(self.state_bytes == 4):
            st_global_v4_f32(addr, s0, s1, s2, s3)
        else:
            st_global_v2_u32(addr, pack_f32x2_to_bfloat2(s0, s1), pack_f32x2_to_bfloat2(s2, s3))

    @cute.kernel
    def kernel(
        self,
        q_prep: cute.Pointer,
        k_prep: cute.Pointer,
        decay_prep: cute.Pointer,
        v_prep: cute.Tensor,
        beta_prep: cute.Tensor,
        state: cute.Pointer,
        slots: cute.Tensor,
        out: cute.Tensor,
        replay_ptr: cute.Pointer,
        spec: Int32,
        rows: Int32,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        live = rows
        if cutlass.const_expr(live_rows_ptr is not None):
            live = load_live_rows(rows, live_rows_ptr)
        head = Int64(cute.arch.block_idx()[0])
        tidx = Int32(cute.arch.thread_idx()[0])
        warp_id = tidx >> Int32(5)
        lane = tidx & Int32(31)
        v_row = Int64(cute.arch.block_idx()[1]) * Int64(self.v_block) + Int64(warp_id)
        k0 = Int64(lane) * Int64(4)
        col = head * Int64(KDA_HEAD)
        col_k0 = col + k0

        s0, s1, s2, s3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
        q_base = Int64(q_prep.toint()) + col_k0 * Int64(4)
        q_row_stride = Int64(self.width * 4)

        if spec != Int32(0):
            r_base = Int64(replay_ptr.toint())
            r_row_stride = Int64(self.heads * 3 * KDA_HEAD * 4)
            r_head_k = r_base + (head * Int64(3 * KDA_HEAD) + k0) * Int64(4)
            r_head_d = r_head_k + Int64(KDA_HEAD * 4)
            r_head_v = r_base + (head * Int64(3 * KDA_HEAD) + Int64(2 * KDA_HEAD) + v_row) * Int64(4)
            r_beta_base = r_base + Int64(self.beta_off) + head * Int64(4)
            r_beta_stride = Int64(self.heads * 4)

            current = Int64(-1)
            if live > Int32(0):
                slot0 = Int64(slots[Int64(0)])
                if slot0 >= Int64(0):
                    s0, s1, s2, s3 = self._load_state(state, slot0, head, v_row, k0)
                current = slot0

                q0, q1, q2, q3 = ld_global_v4_f32(q_base)
                k0v, k1v, k2v, k3v = ld_global_v4_f32(r_head_k)
                d0, d1, d2, d3 = ld_global_v4_f32(r_head_d)
                v_cur = ld_global_nc_f32(r_head_v)
                b_cur = ld_global_nc_f32(r_beta_base)

                for t in cutlass.range(live, unroll=1):
                    row = Int64(t)
                    if t > Int32(0):
                        slot = Int64(slots[row])
                        if slot != current:
                            if slot >= Int64(0):
                                s0, s1, s2, s3 = self._load_state(state, slot, head, v_row, k0)
                            else:
                                s0, s1, s2, s3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                            current = slot

                    nq0, nq1, nq2, nq3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                    nk0, nk1, nk2, nk3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                    nd0, nd1, nd2, nd3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                    nv, nb = Float32(0.0), Float32(0.0)
                    if t + Int32(1) < live:
                        nr = row + Int64(1)
                        nq0, nq1, nq2, nq3 = ld_global_v4_f32(q_base + nr * q_row_stride)
                        nk0, nk1, nk2, nk3 = ld_global_v4_f32(r_head_k + nr * r_row_stride)
                        nd0, nd1, nd2, nd3 = ld_global_v4_f32(r_head_d + nr * r_row_stride)
                        nv = ld_global_nc_f32(r_head_v + nr * r_row_stride)
                        nb = ld_global_nc_f32(r_beta_base + nr * r_beta_stride)

                    s0 = s0 * d0
                    memory = Float32(0.0) + s0 * k0v
                    s1 = s1 * d1
                    memory = memory + s1 * k1v
                    s2 = s2 * d2
                    memory = memory + s2 * k2v
                    s3 = s3 * d3
                    memory = memory + s3 * k3v

                    delta = (v_cur - _warp_sum(memory)) * b_cur

                    s0 = s0 + k0v * delta
                    o = Float32(0.0) + s0 * q0
                    s1 = s1 + k1v * delta
                    o = o + s1 * q1
                    s2 = s2 + k2v * delta
                    o = o + s2 * q2
                    s3 = s3 + k3v * delta
                    o = o + s3 * q3

                    o = _warp_sum(o)
                    if lane == Int32(0):
                        out[row, col + v_row] = o.to(BFloat16)

                    if cutlass.const_expr(self.state_bytes == 2):
                        p0 = pack_f32x2_to_bfloat2(s0, s1)
                        p1 = pack_f32x2_to_bfloat2(s2, s3)
                        s0, s1 = _bf16_lo(p0), _bf16_hi(p0)
                        s2, s3 = _bf16_lo(p1), _bf16_hi(p1)

                    if t + Int32(1) < live:
                        q0, q1, q2, q3 = nq0, nq1, nq2, nq3
                        k0v, k1v, k2v, k3v = nk0, nk1, nk2, nk3
                        d0, d1, d2, d3 = nd0, nd1, nd2, nd3
                        v_cur, b_cur = nv, nb
        else:
            k_base = Int64(k_prep.toint()) + col_k0 * Int64(4)
            d_base = Int64(decay_prep.toint()) + col_k0 * Int64(4)
            current = Int64(-1)
            for t in cutlass.range(live, unroll=1):
                row = Int64(t)
                slot = Int64(slots[row])
                if slot != current:
                    if current >= Int64(0):
                        self._store_state(state, current, head, v_row, k0, s0, s1, s2, s3)
                    if slot >= Int64(0):
                        s0, s1, s2, s3 = self._load_state(state, slot, head, v_row, k0)
                    else:
                        s0, s1, s2, s3 = Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)
                    current = slot

                q0, q1, q2, q3 = ld_global_v4_f32(q_base + row * q_row_stride)
                k0v, k1v, k2v, k3v = ld_global_v4_f32(k_base + row * q_row_stride)
                d0, d1, d2, d3 = ld_global_v4_f32(d_base + row * q_row_stride)
                v_cur = Float32(v_prep[row, col + v_row])
                b_cur = Float32(beta_prep[row, head])

                s0 = s0 * d0
                memory = Float32(0.0) + s0 * k0v
                s1 = s1 * d1
                memory = memory + s1 * k1v
                s2 = s2 * d2
                memory = memory + s2 * k2v
                s3 = s3 * d3
                memory = memory + s3 * k3v

                delta = (v_cur - _warp_sum(memory)) * b_cur

                s0 = s0 + k0v * delta
                o = Float32(0.0) + s0 * q0
                s1 = s1 + k1v * delta
                o = o + s1 * q1
                s2 = s2 + k2v * delta
                o = o + s2 * q2
                s3 = s3 + k3v * delta
                o = o + s3 * q3

                o = _warp_sum(o)
                if lane == Int32(0):
                    out[row, col + v_row] = o.to(BFloat16)

                if cutlass.const_expr(self.state_bytes == 2):
                    p0 = pack_f32x2_to_bfloat2(s0, s1)
                    p1 = pack_f32x2_to_bfloat2(s2, s3)
                    s0, s1 = _bf16_lo(p0), _bf16_hi(p0)
                    s2, s3 = _bf16_lo(p1), _bf16_hi(p1)

            if current >= Int64(0):
                self._store_state(state, current, head, v_row, k0, s0, s1, s2, s3)


def ling33_kda_fast_scratch_bytes(g: LingKdaGeometry, rows: int) -> int:
    """Exact scratch bytes for ``Ling33KdaCoreFast`` (27% smaller than stock ``_ProjectedKdaCore``)."""
    rows = max(int(rows), 1)
    d = g.kda_width
    return (
        _align(rows * d * 4)  # q_prep
        + _align(rows * d * 4)  # k_prep
        + _align(rows * d * 4)  # decay_prep
        + _align(rows * d * 2)  # v_prep
        + _align(rows * d * 2)  # o_buf
        + _align(rows * g.kda_heads * 4)  # beta_prep
    )


class Ling33KdaCoreFast:
    """Bit-exact fused Ling KDA decode/verify core (exact same 17-pointer ABI as ``ling3_kda_core``)."""

    def __init__(self, g: LingKdaGeometry, max_rows: int, state_dtype: str = "float32"):
        self.g = g
        self.d = g.kda_width
        self.heads = g.kda_heads
        self.replay_rows = max(int(max_rows), REPLAY_ROWS)
        state_bytes = 4 if state_dtype == "float32" else 2
        self.conv_prep = Ling33KdaConvPrep(
            heads=self.heads,
            lower_bound=g.gate_lower_bound,
            eps=1.0e-6,
            round_qk=g.round_qk,
            replay_rows=self.replay_rows,
        )
        self.conv_state_plain = GlmfKdaConvStatePlain(width=self.d)
        self.recurrent = Ling33KdaRecurrentFast(
            heads=self.heads,
            state_bytes=state_bytes,
            replay_rows=self.replay_rows,
        )
        self.norm = GlmfKdaGatedNormFast(heads=self.heads, eps=g.norm_eps, gate_stride=self.d)

    @cute.jit
    def __call__(
        self,
        q: cute.Pointer,
        k: cute.Pointer,
        v: cute.Pointer,
        decay: cute.Pointer,
        gate: cute.Pointer,
        beta: cute.Pointer,
        conv_w: cute.Pointer,
        a_log: cute.Pointer,
        dt_bias: cute.Pointer,
        o_norm: cute.Pointer,
        conv_state: cute.Pointer,
        state: cute.Pointer,
        slots: cute.Pointer,
        seq_first: cute.Pointer,
        out: cute.Pointer,
        replay: cute.Pointer,
        scratch: cute.Pointer,
        rows: Int32,
        spec: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            base = Int64(scratch.toint())
            m = Int64(rows)
            d = Int64(self.d)
            f32_bytes = _align_i64(m * d * Int64(4))
            bf16_bytes = _align_i64(m * d * Int64(2))
            q_prep = _ptr(Float32, base)
            k_prep = _ptr(Float32, base + f32_bytes)
            decay_prep = _ptr(Float32, base + Int64(2) * f32_bytes)
            v_prep = _ptr(BFloat16, base + Int64(3) * f32_bytes)
            o_buf = _ptr(BFloat16, base + Int64(3) * f32_bytes + bf16_bytes)
            beta_prep = _ptr(Float32, base + Int64(3) * f32_bytes + Int64(2) * bf16_bytes)

            self.conv_prep(
                q, k, v, decay, beta, conv_w, a_log, dt_bias, conv_state, slots, seq_first,
                q_prep, k_prep, decay_prep, v_prep, beta_prep, replay, spec, rows, stream,
                live_rows_ptr=live_rows_ptr,
            )
            if spec == Int32(0):
                self.conv_state_plain(
                    q, k, v, conv_state, slots, seq_first, rows, stream,
                    live_rows_ptr=live_rows_ptr,
                )
            self.recurrent(
                q_prep, k_prep, decay_prep, v_prep, beta_prep, state, slots, o_buf, replay,
                spec, rows, stream, live_rows_ptr=live_rows_ptr,
            )
            self.norm(o_buf, gate, o_norm, out, rows, stream, live_rows_ptr=live_rows_ptr)


class _Ling33KdaCoreFastLive:
    def __init__(self, inner: Ling33KdaCoreFast):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        q: cute.Pointer,
        k: cute.Pointer,
        v: cute.Pointer,
        decay: cute.Pointer,
        gate: cute.Pointer,
        beta: cute.Pointer,
        conv_w: cute.Pointer,
        a_log: cute.Pointer,
        dt_bias: cute.Pointer,
        o_norm: cute.Pointer,
        conv_state: cute.Pointer,
        state: cute.Pointer,
        slots: cute.Pointer,
        seq_first: cute.Pointer,
        out: cute.Pointer,
        replay: cute.Pointer,
        scratch: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        spec: Int32,
        stream: cuda.CUstream,
    ):
        self.inner(
            q, k, v, decay, gate, beta, conv_w, a_log, dt_bias, o_norm, conv_state, state,
            slots, seq_first, out, replay, scratch, rows, spec, stream, live_rows_ptr=live_rows_ptr,
        )


def compile_ling33_kda_core_aot(
    g: LingKdaGeometry = LING3_KDA,
    *,
    max_rows: int = 64,
    decode: bool = True,
    state_dtype: str = "float32",
    state_rounding: str = "window",
    seq_ctas: int = 1,
    live_rows: bool = False,
    chunked_all_rows: bool = False,
    name: str | None = None,
) -> AotProgram:
    """Compile Ling-3.3 KDA core (fused fast decode/verify for ``decode=True, seq_ctas=1``;
    delegates chunked prefill ``decode=False`` to ``compile_ling3_kda_core_aot`` verbatim)."""
    if not isinstance(g, LingKdaGeometry) or g.hidden != 4096 or g.kda_heads not in (32, 64):
        raise ValueError(f"Ling-3.3 KDA requires LingKdaGeometry (64H or 32H), got {g!r}")
    _check_live_rows(live_rows)
    max_rows = _check_max_rows(max_rows, prog="ling33_kda_core")
    if not decode or seq_ctas != 1:
        prog = compile_ling3_kda_core_aot(
            g,
            max_rows=max_rows,
            decode=decode,
            state_dtype=state_dtype,
            state_rounding=state_rounding,
            seq_ctas=seq_ctas,
            live_rows=live_rows,
            chunked_all_rows=chunked_all_rows,
        )
        prefix = "ling33" if g.kda_heads == 64 else "ling332"
        s_tag = "" if state_dtype == "float32" else "_bf16"
        sym = f"{prefix}_kda_core_m{max_rows}{s_tag}" + ("_live" if live_rows else "") if name is None else name
        return replace(prog, name=sym, geometry={**prog.geometry, "family": "ling33"})

    state_torch = _kda_state(state_dtype, state_rounding)[1]
    inner = Ling33KdaCoreFast(g, max_rows=max_rows, state_dtype=state_dtype)
    d, heads = g.kda_width, g.kda_heads
    replay_bytes = kda_replay_layout(heads, 3 * d, inner.replay_rows)[2]
    operands = with_live_rows(
        (
            *(Operand(n, torch.bfloat16, f"[rows,{d}]") for n in ("q", "k", "v", "decay", "gate")),
            Operand("beta", torch.bfloat16, f"[rows,{heads}]"),
            Operand("conv_w", torch.float32, f"[{3 * d},4]", align=4),
            Operand("a_log", torch.float32, f"[{heads}]", align=4),
            Operand("dt_bias", torch.float32, f"[{d}]", align=4),
            Operand("o_norm", torch.bfloat16, "[128]"),
            Operand("conv_state", torch.bfloat16, f"[slots,3,{3 * d}]", "inout", align=2),
            Operand("state", state_torch, f"[slots,{heads},128,128]", "inout"),
            Operand("slots", torch.int32, "[rows]", align=4),
            Operand("seq_first", torch.int32, "[rows]", align=4),
            Operand("out", torch.bfloat16, f"[rows,{d}]", "out"),
            Operand("replay", torch.float32, f"[{replay_bytes // 4}]", "inout"),
            Operand("scratch", torch.uint8, "[ling33_kda_fast_scratch_bytes]", "scratch"),
        ),
        live_rows,
    )
    launch = _Ling33KdaCoreFastLive(inner) if live_rows else inner
    prefix = "ling33" if heads == 64 else "ling332"
    s_tag = "" if state_dtype == "float32" else "_bf16"
    sym = f"{prefix}_kda_core_m{max_rows}{s_tag}" + ("_live" if live_rows else "") if name is None else name
    return compile_program(
        launch,
        name=sym,
        operands=operands,
        scalars=(Scalar("rows"), Scalar("spec")),
        key=("ling33_kda_core_fast", g, max_rows, state_dtype, state_rounding)
        + (("live_rows",) if live_rows else ()),
        scratch={"scratch": lambda rows: ling33_kda_fast_scratch_bytes(g, rows)},
        geometry={
            **vars(g),
            "family": "ling33",
            "fused_fast_decode": True,
            "projected_inputs": True,
            "max_rows": max_rows,
            "decode": True,
            "output_kind": "norm",
            "replay_rows": inner.replay_rows,
            "replay_bytes": replay_bytes,
            "kda_beta": "f32",
            "kda_conv_round": "bf16",
            "kda_gate": "lower_bound",
            "kda_l2_eps": 1.0e-6,
            "kda_qk_round": "bf16" if g.round_qk else "f32",
            "kda_onorm_eps": g.norm_eps,
            "kda_onorm_gate": "sigmoid",
            **_state_geometry(state_dtype, state_rounding),
            **({"live_rows": True} if live_rows else {}),
        },
        doc=compile_ling33_kda_core_aot.__doc__,
    )


# ---------------------------------------------------------------------------
# Complete Ling-3.3 Core Program Inventory
# ---------------------------------------------------------------------------


def ling33_core_program_inventory(
    *,
    tp: int = 1,
    heads: int = 64,
    include_bms: bool = True,
    include_live: bool = True,
    include_bf16_kda_state: bool = True,
    max_pool_pages: int = 16384,
    prefill_rows: int = 4096,
    sm_count: int | None = None,
) -> dict[str, tuple[int, partial]]:
    """Build deterministic Ling-3.3 core program inventory: ``name -> (capacity_rows, thunk)``."""
    if tp not in (1, 2):
        raise ValueError(f"Ling-3.3 tp must be 1 or 2, got {tp!r}")
    if heads not in (32, 64):
        raise ValueError(f"Ling-3.3 heads must be 32 or 64, got {heads!r}")
    g_kda = LING3_KDA if tp == 1 else LING3_KDA_TP2
    g_base = LING33_CSA if heads == 64 else LING33_CSA_TP2
    kda_prefix = "ling33" if tp == 1 else "ling332"
    kv_formats = LING33_MLA_ALL_KV_FORMATS if include_bms else LING33_MLA_BASE_KV_FORMATS
    items: dict[str, tuple[int, partial]] = {}

    # K1: CSA index producer (m64, m128, m4096 + _live on decode).
    for cap in (64, 128):
        stem = f"ling33_index_producer_c_m{cap}"
        items[stem] = (
            cap,
            partial(compile_ling33_index_producer_c_aot, g_base, max_rows=cap, verify_rows=cap, live_rows=False, name=stem),
        )
        if include_live:
            live_stem = f"{stem}_live"
            items[live_stem] = (
                cap,
                partial(compile_ling33_index_producer_c_aot, g_base, max_rows=cap, verify_rows=cap, live_rows=True, name=live_stem),
            )
    pre_idx = f"ling33_index_producer_c_m{prefill_rows}"
    items[pre_idx] = (
        prefill_rows,
        partial(compile_ling33_index_producer_c_aot, g_base, max_rows=prefill_rows, verify_rows=64, live_rows=False, name=pre_idx),
    )

    # K2 + K5(KDA): KDA fast decode/verify + chunked prefill + compact commit (m64/m128, FP32 & BF16 state).
    state_dtypes = ("float32", "bfloat16") if include_bf16_kda_state else ("float32",)
    for sd in state_dtypes:
        s_tag = "" if sd == "float32" else "_bf16"
        for cap in (64, 128):
            kda_stem = f"{kda_prefix}_kda_core_m{cap}{s_tag}"
            items[kda_stem] = (
                cap,
                partial(compile_ling33_kda_core_aot, g_kda, max_rows=cap, decode=True, state_dtype=sd, live_rows=False, name=kda_stem),
            )
            if include_live:
                live_kda = f"{kda_stem}_live"
                items[live_kda] = (
                    cap,
                    partial(compile_ling33_kda_core_aot, g_kda, max_rows=cap, decode=True, state_dtype=sd, live_rows=True, name=live_kda),
                )
            commit_stem = f"{kda_prefix}_kda_commit_c_m{cap}{s_tag}"
            items[commit_stem] = (
                cap,
                partial(compile_ling33_kda_commit_c_aot, g_kda, state_dtype=sd, replay_rows=cap, name=commit_stem),
            )
        pre_kda = f"{kda_prefix}_kda_core_m{prefill_rows}{s_tag}"
        items[pre_kda] = (
            prefill_rows,
            partial(
                compile_ling33_kda_core_aot,
                g_kda,
                max_rows=prefill_rows,
                decode=False,
                state_dtype=sd,
                live_rows=False,
                chunked_all_rows=True,
                name=pre_kda,
            ),
        )

    # K3: CSA index top-k & index expand.
    for cap in (64, 128):
        tk_stem = f"ling33_index_topk_decode_m{cap}"
        items[tk_stem] = (
            cap,
            partial(compile_ling33_index_topk_aot, g_base, max_rows=cap, max_pages=max_pool_pages, mode="decode", live_rows=False, name=tk_stem),
        )
        if include_live:
            tk_live = f"{tk_stem}_live"
            items[tk_live] = (
                cap,
                partial(compile_ling33_index_topk_aot, g_base, max_rows=cap, max_pages=max_pool_pages, mode="decode", live_rows=True, name=tk_live),
            )
    tk_pre = f"ling33_index_topk_prefill_m{prefill_rows}"
    items[tk_pre] = (
        prefill_rows,
        partial(compile_ling33_index_topk_aot, g_base, max_rows=prefill_rows, max_pages=max_pool_pages, mode="prefill", live_rows=False, name=tk_pre),
    )
    items["ling33_index_expand"] = (prefill_rows, partial(compile_ling33_index_expand_aot, g_base, live_rows=False))
    if include_live:
        items["ling33_index_expand_live"] = (128, partial(compile_ling33_index_expand_aot, g_base, live_rows=True))

    # K4: Pre-absorbed BF16 Q-absorb, UV, fused Gate-UV + Rank-Norm-Pack + Sparse MLA (8 KV modes).
    for mode in ("decode", "prefill"):
        cap = 128 if mode == "decode" else prefill_rows
        for stem, fn in (
            (f"ling33_mla_q_absorb_bf16_h{heads}_{mode}", compile_ling33_mla_q_absorb_bf16_aot),
            (f"ling33_mla_uv_bf16_h{heads}_{mode}", compile_ling33_mla_uv_bf16_aot),
            (f"ling33_mla_gate_uv_bf16_h{heads}_{mode}", compile_ling33_mla_gate_uv_bf16_aot),
        ):
            items[stem] = (cap, partial(fn, g_base, mode=mode, live_rows=False, name=stem))
            if include_live and mode == "decode":
                live_stem = f"{stem}_live"
                items[live_stem] = (cap, partial(fn, g_base, mode=mode, live_rows=True, name=live_stem))

    for fmt in kv_formats:
        g = replace(g_base, kv_cache=fmt)
        tag = g.kv_cache_tag
        pack_stem = f"ling33_mla_rank_norm_pack_{tag}"
        items[pack_stem] = (prefill_rows, partial(compile_ling33_mla_rank_norm_pack_aot, g, live_rows=False, name=pack_stem))
        if include_live:
            live_pack = f"{pack_stem}_live"
            items[live_pack] = (64 if g.is_bms else 128, partial(compile_ling33_mla_rank_norm_pack_aot, g, live_rows=True, name=live_pack))

        decode_caps = (64,) if g.is_bms else (64, 128)
        precisions = ("fp8", "bf16") if fmt == "fp8" else ("fp8",)
        for prec in precisions:
            prec_tag = "_bf16" if (fmt == "fp8" and prec == "bf16") else ""
            for cap in decode_caps:
                plan_cap = 64 if (cap == 128 and not g.is_bms) else None
                dec_stem = f"ling33_sparse_mla_decode_h{heads}_{tag}{prec_tag}_m{cap}"
                items[dec_stem] = (
                    cap,
                    partial(
                        compile_ling33_sparse_mla_aot,
                        g,
                        route="decode",
                        max_rows=cap,
                        precision=prec,
                        plan_capacity_rows=plan_cap,
                        sm_count=sm_count,
                        live_rows=False,
                        name=dec_stem,
                    ),
                )
                if include_live:
                    live_dec = f"{dec_stem}_live"
                    items[live_dec] = (
                        cap,
                        partial(
                            compile_ling33_sparse_mla_aot,
                            g,
                            route="decode",
                            max_rows=cap,
                            precision=prec,
                            plan_capacity_rows=plan_cap,
                            sm_count=sm_count,
                            live_rows=True,
                            name=live_dec,
                        ),
                    )
            pre_stem = f"ling33_sparse_mla_prefill_h{heads}_{tag}{prec_tag}_m{prefill_rows}"
            items[pre_stem] = (
                prefill_rows,
                partial(
                    compile_ling33_sparse_mla_aot,
                    g,
                    route="prefill",
                    max_rows=prefill_rows,
                    precision=prec,
                    live_rows=False,
                    name=pre_stem,
                ),
            )
        if g.is_bms:
            for bms_stem, bms_fn, bms_cap in (
                (f"ling33_mla_bms_open_write_{tag}", compile_ling33_mla_bms_open_write_aot, prefill_rows),
                (f"ling33_mla_bms_seal_{tag}", compile_ling33_mla_bms_seal_aot, KV_BMS_SEAL_ROWS),
                (f"ling33_mla_bms_seal_from_{tag}", compile_ling33_mla_bms_seal_from_launch_rows_aot, prefill_rows),
            ):
                items[bms_stem] = (bms_cap, partial(bms_fn, g, name=bms_stem))

    # K5(Norm): Fused Add+RMSNorm (H=4096, eps=1e-6).
    for head_split, suffix in ((False, ""), (True, "_head_split")):
        norm_stem = f"ling33_add_rmsnorm_h4096{suffix}"
        items[norm_stem] = (
            prefill_rows,
            partial(compile_ling33_add_rmsnorm_aot, g_base, head_split=head_split, live_rows=False, name=norm_stem),
        )
        if include_live:
            live_norm = f"{norm_stem}_live"
            items[live_norm] = (
                128,
                partial(compile_ling33_add_rmsnorm_aot, g_base, head_split=head_split, live_rows=True, name=live_norm),
            )

    return items


__all__ = [
    "LING33_CSA",
    "LING33_CSA_COS_SIN_BYTES",
    "LING33_CSA_KEY_ROW_BYTES",
    "LING33_CSA_REPLAY_ROW_BYTES",
    "LING33_CSA_REPLAY_ROW_ELEMS",
    "LING33_CSA_TAIL_BYTES",
    "LING33_CSA_TAIL_HEADER",
    "LING33_CSA_TAIL_ROWS_OFFSET",
    "LING33_CSA_TP2",
    "LING33_MLA_ALL_KV_FORMATS",
    "LING33_MLA_BASE_KV_FORMATS",
    "LING33_MLA_BMS_KV_FORMATS",
    "BatchedBf16GateUvGemm",
    "Ling33CsaGeometry",
    "Ling33IndexExpand",
    "Ling33IndexPostRows",
    "Ling33IndexTailCommit",
    "Ling33KdaConvPrep",
    "Ling33KdaCoreFast",
    "Ling33KdaRecurrentFast",
    "Ling33PoolKeysTail",
    "compile_ling33_add_rmsnorm_aot",
    "compile_ling33_index_expand_aot",
    "compile_ling33_index_expand_owned_aot",
    "compile_ling33_index_producer_c_aot",
    "compile_ling33_index_tail_commit_aot",
    "compile_ling33_index_topk_aot",
    "compile_ling33_kda_commit_c_aot",
    "compile_ling33_kda_core_aot",
    "compile_ling33_mla_bms_open_write_aot",
    "compile_ling33_mla_bms_seal_aot",
    "compile_ling33_mla_bms_seal_from_launch_rows_aot",
    "compile_ling33_mla_gate_uv_bf16_aot",
    "compile_ling33_mla_q_absorb_bf16_aot",
    "compile_ling33_mla_rank_norm_pack_aot",
    "compile_ling33_mla_uv_bf16_aot",
    "compile_ling33_projected_index_c_aot",
    "compile_ling33_sparse_mla_aot",
    "ling33_core_program_inventory",
    "ling33_index_producer_c_scratch_bytes",
    "ling33_index_topk_scratch_bytes",
    "ling33_kda_fast_scratch_bytes",
    "ling33_projected_index_c_scratch_bytes",
    "pack_ling33_w_ikw_bf16",
    "pack_ling33_w_kc_bf16",
    "pack_ling33_w_vc_bf16",
]
