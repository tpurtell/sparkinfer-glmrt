"""Native AOT Ling-3.2-flash (``bailing_moe_v3_vl``) Gated MLA coordinator programs.

Shared verbatim by the 9 target MLA layers (7, 15, ..., 71) and NextN MTP layer 72,
with zero edits to Kimi K3, GLM 5.3/Flash, Hy4, or DeepSeek V4.1 geometries or cubins.

Frozen L1b (#514) numerics honored across decode/verify (``m64`` and ``m128``) and
prefill/extend (``m4096``):

* ``hidden = 4096``, ``heads = 64`` (TP1 / whole-owner TP2 / MTP L72) or ``32``
  (optional TP2 HeadSplit), ``q_lora_rank = 1536``, ``kv_lora_rank = 512``,
  ``qk_nope_dim = 128``, ``qk_rope_dim = 64``, ``v_head_dim = 128``
* Native block-128 E4M3 ``w_qkv_a [2176, 4096]`` (``cat(q_a [1536], pad64(kv_a [576]))``,
  scales ``[17, 32]``; ``qkv_a_stride = 2176`` default, ``2112`` also accepted)
* Native E4M3 ``w_uk [H, 512, 128]`` (scales ``[H, 512, 2]``) and ``w_uv [H, 128, 512]``
  (scales ``[H, 128, 8]``) via :class:`BatchedFp8Gemm` / :class:`BatchedFp8GateUvGemm`
  (100% persistent quantized weight storage — zero BF16 dequantized weight cache)
* ``mla_norm_round = "f32"``, ``norm_eps = 1e-6``: ``(x * inv_rms * w).to(BF16)``
* ``mrope_layout = "video_rope"`` (``mrope_section = (8, 12, 12)``: pairs ``0..23``
  alternate H/W, pairs ``24..31`` take T; signed Int64 ``positions[row, 3]`` supports
  negative centred vLLM H/W coordinates), ``rope_pairing = "interleaved"``,
  ``rope_phase_round = "bf16"`` (exact FP32 ``cos/sin * rope_mscale`` rounded once
  to BF16 before rotation; runtime ``rope_mscale: float32`` scalar validated finite
  ``> 0.0``, 100% bit-identical at ``1.0``)
* ``mla_softmax_scale = "qk_head_dim"`` (``192^-0.5``, never modified by ``rope_mscale``)
* ``mla_gate_input = "normed"``, ``mla_gate_round = "bf16"``: head-wise scalar gate
  ``bf16(sigmoid(f32(g_logits[row, head])))`` applied via unfused ``uv_fp8`` +
  ``pointwise.HeadGate`` OR bit-identical fused ``BatchedFp8GateUvGemm``
* All 8 KV cache formats: ``bf16``, ``fp8``, ``i8:bf16``, ``i8:i8``, ``i4:bf16``,
  ``i4:i8``, plus opt-in BMS ``i4m:bf16`` and ``i4m:i8`` (BMS decode strictly
  capped at ``max_rows <= 64``; rotated ``i4mr*`` refused fail-closed)
* Strict ``Int64`` pool-scaled page/slot addressing and strict ``spec == decode``
  bitwise invariance across ``1..=64`` and ``1..=128``.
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
    ld_shared_v2_u32,
    pack_f32x2_to_bfloat2,
    shared_ptr_to_u32,
    st_global_u32,
    st_shared_v4_u32,
)
from b12x.attention._shared.kv_int_quant import (
    KV_BMS_PAGE_VERSION,
    KV_BMS_SEAL_ROWS,
    MlaRecordLayout,
    canonical_mla_kv_cache,
    finish_mla_int_i4_zps,
    mla_bms_page_layout,
    mla_kv_cache_tag,
    mla_record_layout,
    parse_mla_kv_cache,
    store_mla_int_latent_group64,
    store_mla_rope_and_pad,
)
from b12x.attention._shared.mla.bms import (
    MLA_BMS_CHANNELS,
    mla_bms_page_stride,
    zero_mla_bms_headers,
)
from b12x.attention.dense_mla._forward import DenseMlaForwardKernel
from b12x.attention.dense_mla._layout import choose_layout
from b12x.attention.dense_mla._merge import DenseMlaMergeKernel

from ._common import AotProgram, Operand, Scalar, compile_program
from ._fp8_weights import _e4m3x8_scaled_bf16, _ld_f32
from ._glm_kernels import (
    BatchedFp8Gemm,
    _bf16,
    _block_sum,
    _fp8_scale,
    _reduction_storage,
    _rsqrt,
    _warp_max,
)
from ._glmf_kernels import _sigmoid
from ._live_rows import exit_thread, load_live_rows, with_live_rows
from .kimi_mla import _LiveDenseMlaForwardKernel, _LiveDenseMlaMergeKernel
from .kimi_mla_prefill_fp8 import DEFAULT_FP8_PREFILL_TILE, _Fp8PrefillAsDenseMla
from .kimi_mla_prefill_int import DEFAULT_INT_PREFILL_TILE, _IntPrefillAsDenseMla
from .mla_bms import (
    compile_mla_bms_open_write_aot,
    compile_mla_bms_seal_aot,
    compile_mla_bms_seal_from_launch_rows_aot,
    mla_bms_writer_geometry,
    mla_bms_writer_operands,
    mla_bms_writer_scalars,
    validate_mla_bms_writer_scalars,
)
from .pointwise import _mul


LING3_MLA_BASE_KV_FORMATS = ("bf16", "fp8", "i8:bf16", "i8:i8", "i4:bf16", "i4:i8")
LING3_MLA_BMS_KV_FORMATS = ("i4m:bf16", "i4m:i8")
LING3_MLA_ALL_KV_FORMATS = LING3_MLA_BASE_KV_FORMATS + LING3_MLA_BMS_KV_FORMATS


def _check_live_rows(live_rows: object) -> None:
    if not isinstance(live_rows, bool):
        raise ValueError(f"live_rows must be a boolean, got {live_rows!r}")


def _align(n: int) -> int:
    return (int(n) + 1023) // 1024 * 1024


@cute.jit
def _offset(n: Int64) -> Int64:
    return (n + Int64(1023)) // Int64(1024) * Int64(1024)


@dataclass(frozen=True)
class LingMlaGeometry:
    """Static Ling-3.2-flash Gated MLA geometry (9 target layers + MTP layer 72)."""

    name: str = "ling3_mla"
    hidden: int = 4096
    heads: int = 64
    q_lora_rank: int = 1536
    kv_lora_rank: int = 512
    qk_nope_dim: int = 128
    qk_rope_dim: int = 64
    v_head_dim: int = 128
    qkv_a_stride: int = 2176
    norm_eps: float = 1.0e-6
    page_rows: int = 64
    kv_cache: str = "fp8"
    mrope_section: tuple[int, int, int] = (8, 12, 12)

    def __post_init__(self) -> None:
        if not isinstance(self.kv_cache, str):
            raise ValueError(f"Ling MLA kv_cache must be a string, got {self.kv_cache!r}")
        if "i4mr" in self.kv_cache:
            raise ValueError(
                f"rotated BMS KV format {self.kv_cache!r} (+RHT_128) is not supported for MLA"
            )
        if self.kv_cache not in ("bf16", "fp8"):
            try:
                canon = canonical_mla_kv_cache(self.kv_cache, latent_dim=512, rope_dim=64)
            except ValueError as exc:
                raise ValueError(
                    f"Ling MLA kv_cache must be 'bf16', 'fp8', 'i8[:bf16|i8]', 'i4[:bf16|i8]', "
                    f"or 'i4m[:bf16|i8]'; {exc}"
                ) from exc
            object.__setattr__(self, "kv_cache", canon)
        if self.heads not in (32, 64):
            raise ValueError(f"Ling MLA heads must be 64 or 32, got {self.heads!r}")
        if (
            self.hidden,
            self.q_lora_rank,
            self.kv_lora_rank,
            self.qk_nope_dim,
            self.qk_rope_dim,
            self.v_head_dim,
            self.page_rows,
        ) != (4096, 1536, 512, 128, 64, 128, 64):
            raise ValueError("unsupported Ling MLA geometry")
        if self.qkv_a_stride not in (2112, 2176):
            raise ValueError(
                f"Ling MLA qkv_a_stride must be 2176 (padded 17x128 native FP8) or 2112 (logical), "
                f"got {self.qkv_a_stride!r}"
            )
        if not math.isfinite(self.norm_eps) or self.norm_eps <= 0.0:
            raise ValueError("Ling MLA norm_eps must be finite and positive")
        sec = self.mrope_section
        if (
            not isinstance(sec, tuple)
            or len(sec) != 3
            or any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in sec)
            or sum(sec) != self.qk_rope_dim // 2
            or sec[1] != sec[2]
        ):
            raise ValueError(
                f"Ling MLA mrope_section must be three non-negative ints (t, h, w) with h == w "
                f"and t + h + w == {self.qk_rope_dim // 2}, got {sec!r}"
            )

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_dim + self.qk_rope_dim

    @property
    def latent_dim(self) -> int:
        return self.kv_lora_rank + self.qk_rope_dim

    @property
    def softmax_scale(self) -> float:
        return self.qk_head_dim ** -0.5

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
    def is_int_kv(self) -> bool:
        return self.kv_layout.content_fmt in ("i8", "i4", "i4m")

    @property
    def record_bytes(self) -> int:
        return self.kv_layout.record_bytes

    @property
    def page_stride_bytes(self) -> int:
        if self.is_bms:
            return mla_bms_page_stride(self.page_rows, self.record_bytes)
        return self.page_rows * self.record_bytes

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


LING3_MLA = LingMlaGeometry()


def _check_ling_mla(g: LingMlaGeometry) -> None:
    if not isinstance(g, LingMlaGeometry):
        raise ValueError(f"Ling MLA programs require LingMlaGeometry, got {type(g).__name__}")


def pack_ling3_qkv_a_fp8(
    q_a_weight: torch.Tensor,
    q_a_scale: torch.Tensor,
    kv_a_weight: torch.Tensor,
    kv_a_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack native E4M3 ``q_a_proj [1536, 4096]`` + zero-padded ``kv_a_proj_with_mqa [576, 4096]``
    into one 128-block-aligned native FP8 matrix ``w_qkv_a [2176, 4096]`` with scales ``[17, 32]``.

    Zero rescaling, zero dequantization: ``1536 = 12 * 128`` and ``576`` zero-pads by 64 rows
    to ``640 = 5 * 128`` reusing the exact ``[5, 32]`` checkpoint ``weight_scale_inv``.
    """
    if tuple(q_a_weight.shape) != (1536, 4096) or tuple(kv_a_weight.shape) != (576, 4096):
        raise ValueError(
            f"expected q_a [1536,4096] and kv_a [576,4096], got {tuple(q_a_weight.shape)} and {tuple(kv_a_weight.shape)}"
        )
    if tuple(q_a_scale.shape) != (12, 32) or tuple(kv_a_scale.shape) != (5, 32):
        raise ValueError(
            f"expected q_a_scale [12,32] and kv_a_scale [5,32], got {tuple(q_a_scale.shape)} and {tuple(kv_a_scale.shape)}"
        )
    q_u8 = q_a_weight.view(torch.uint8)
    kv_u8 = kv_a_weight.view(torch.uint8)
    pad = torch.zeros((64, 4096), dtype=torch.uint8, device=kv_u8.device)
    w_qkv_a = torch.cat((q_u8, kv_u8, pad), dim=0).contiguous()
    s_qkv_a = torch.cat((q_a_scale.float(), kv_a_scale.float()), dim=0).contiguous()
    return w_qkv_a, s_qkv_a


def pack_ling3_kv_b_fp8(
    kv_b_weight: torch.Tensor,
    kv_b_scale: torch.Tensor,
    *,
    heads: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split native E4M3 ``kv_b_proj [heads*256, 512]`` + ``[heads*2, 4]`` scales into native FP8
    ``(w_uk, s_uk, w_uv, s_uv)`` for :class:`BatchedFp8Gemm` with zero BF16 weight expansion.

    Every head's ``k_nope [128, 512]`` and ``v [128, 512]`` occupy exact 128-row checkpoint scale
    blocks (``scale[2*h]`` and ``scale[2*h + 1]``).
    """
    if heads not in (32, 64):
        raise ValueError(f"heads must be 32 or 64, got {heads!r}")
    if tuple(kv_b_weight.shape) != (heads * 256, 512):
        raise ValueError(f"expected kv_b_weight [{heads * 256}, 512], got {tuple(kv_b_weight.shape)}")
    if tuple(kv_b_scale.shape) != (heads * 2, 4):
        raise ValueError(f"expected kv_b_scale [{heads * 2}, 4], got {tuple(kv_b_scale.shape)}")
    w_u8 = kv_b_weight.view(torch.uint8).reshape(heads, 256, 512)
    s_f32 = kv_b_scale.float().reshape(heads, 2, 4)
    # w_uk [H, 512, 128] E4M3: transpose k_nope [H, 128, 512] -> [H, 512, 128].
    w_uk = w_u8[:, :128, :].transpose(-1, -2).contiguous()
    # s_uk [H, 512, 2] FP32: scale per latent row n (block n//128), broadcast across both K64 tiles.
    s_uk = s_f32[:, 0, :].repeat_interleave(128, dim=-1).unsqueeze(-1).expand(heads, 512, 2).contiguous()
    # w_uv [H, 128, 512] E4M3: v [H, 128, 512].
    w_uv = w_u8[:, 128:, :].contiguous()
    # s_uv [H, 128, 8] FP32: scale per K64 tile (block k_tile//2), broadcast across all 128 v rows.
    s_uv = s_f32[:, 1, :].repeat_interleave(2, dim=-1).unsqueeze(1).expand(heads, 128, 8).contiguous()
    return w_uk, s_uk, w_uv, s_uv


def _ling_kv_cache_operand(g: LingMlaGeometry, direction: str = "in") -> Operand:
    if g.is_bms:
        return Operand("kv_cache", torch.uint8, f"[pages,{g.page_stride_bytes}]", direction)
    if g.kv_cache == "bf16":
        return Operand("kv_cache", torch.bfloat16, "[pages,64,576]", direction)
    return Operand("kv_cache", torch.uint8, f"[pages,64,{g.record_bytes}]", direction)


def ling3_dense_mla_layout(g, rows: int, *, mode: str, windowed: bool = False):
    return choose_layout(
        mode=mode,
        fp8=False,
        qk_dim=576,
        value_dim=512,
        single_request=True,
        windowed=windowed,
        query_rows=rows,
    )


def ling3_attention_layout(g, rows: int, *, max_context: int, mode: str, windowed: bool = False) -> dict:
    allowed = ("decode", "extend", "verify") if windowed else ("decode", "extend")
    if mode not in allowed:
        raise ValueError(f"Ling MLA mode must be 'decode' or 'extend', got {mode!r}")
    if isinstance(max_context, bool) or not isinstance(max_context, int) or not 1 <= max_context <= 2097152:
        raise ValueError(f"Ling MLA max_context must be in 1..2097152, got {max_context!r}")
    if isinstance(rows, bool) or not isinstance(rows, int) or rows <= 0:
        raise ValueError(f"Ling MLA rows must be a positive int, got {rows!r}")
    chunk = ling3_dense_mla_layout(g, rows, mode=mode, windowed=windowed).candidates_per_chunk
    chunks_total = (max_context + chunk - 1) // chunk
    splits = min(16, chunks_total) if mode in ("decode", "verify") else 1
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


def make_ling3_dense_mla_scalar_validator(
    *,
    mode: str,
    num_splits: int,
    max_rows: int,
) -> Callable[[Sequence[object]], None]:
    """Build host ``validate_scalars`` contract for ``compile_ling3_dense_mla_aot``.

    Enforces fail-closed bounds before kernel launch:
    - ``rows`` in ``0..max_rows``, ``batch >= 0``, ``page_table_width >= 0``
    - decode mode: ``1 <= active_splits <= num_splits`` (prevents scratch OOB)
    - extend mode: ``active_splits == 1`` (prevents concurrent race on ``attn``/``lse``)
    """
    if mode not in ("decode", "extend"):
        raise ValueError(f"Ling dense MLA mode must be 'decode' or 'extend', got {mode!r}")
    if isinstance(num_splits, bool) or not isinstance(num_splits, int) or num_splits < 1:
        raise ValueError(f"Ling dense MLA num_splits must be >= 1, got {num_splits!r}")
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows < 1:
        raise ValueError(f"Ling dense MLA max_rows must be >= 1, got {max_rows!r}")
    expected_splits = 1 if mode == "extend" else int(num_splits)

    def _validate(scalars: Sequence[object]) -> None:
        if len(scalars) != 4:
            raise ValueError(
                f"ling3_dense_mla expects 4 scalars (rows, batch, page_table_width, active_splits), "
                f"got {len(scalars)}"
            )
        rows, batch, page_table_width, active_splits = scalars
        for name, val in (
            ("rows", rows),
            ("batch", batch),
            ("page_table_width", page_table_width),
            ("active_splits", active_splits),
        ):
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"ling3_dense_mla {name} must be an int, got {val!r}")
        if not 0 <= rows <= max_rows:
            raise ValueError(f"ling3_dense_mla rows must be in 0..{max_rows}, got {rows}")
        if batch < 0:
            raise ValueError(f"ling3_dense_mla batch must be non-negative, got {batch}")
        if page_table_width < 0:
            raise ValueError(f"ling3_dense_mla page_table_width must be non-negative, got {page_table_width}")
        if mode == "extend":
            if active_splits != 1:
                raise ValueError(
                    f"ling3_dense_mla extend mode requires active_splits == 1, got {active_splits}"
                )
        else:
            if not 1 <= active_splits <= expected_splits:
                raise ValueError(
                    f"ling3_dense_mla decode mode requires 1 <= active_splits <= {expected_splits}, "
                    f"got {active_splits}"
                )

    return _validate


def _validate_non_negative_rows(rows: object, *, prog: str) -> None:
    if isinstance(rows, bool) or not isinstance(rows, int):
        raise ValueError(f"{prog} rows must be an int, got {rows!r}")
    if rows < 0:
        raise ValueError(f"{prog} rows must be non-negative, got {rows}")


def _validate_rope_mscale(value: object, *, prog: str) -> None:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{prog} rope_mscale must be a finite positive float, got {value!r}")
    m = float(value)
    if not math.isfinite(m) or m <= 0.0:
        raise ValueError(f"{prog} rope_mscale must be finite and > 0.0, got {value!r}")
    try:
        m32 = struct.unpack("<f", struct.pack("<f", m))[0]
    except OverflowError as exc:
        raise ValueError(f"{prog} rope_mscale overflows float32, got {value!r}") from exc
    if not math.isfinite(m32) or m32 <= 0.0:
        raise ValueError(f"{prog} rope_mscale must be finite and > 0.0 in float32, got {value!r}")


def validate_ling3_mla_rope_scalars(scalars: Sequence[object]) -> None:
    """Host validator for Ling MLA RoPE programs with ``(rows, rope_mscale)`` scalars."""
    if len(scalars) != 2:
        raise ValueError(f"ling3_mla expects 2 scalars (rows, rope_mscale), got {len(scalars)}")
    rows, rope_mscale = scalars
    _validate_non_negative_rows(rows, prog="ling3_mla")
    _validate_rope_mscale(rope_mscale, prog="ling3_mla")


def validate_ling3_mla_bms_rank_norm_pack_scalars(scalars: Sequence[object]) -> None:
    """Host validator for Ling BMS ``rank_norm_pack`` ``(rows, staging_slot_stride, launch_rows_stride, rope_mscale)``."""
    if len(scalars) != 4:
        raise ValueError(
            "ling3_mla_rank_norm_pack (BMS) expects 4 scalars "
            f"(rows, staging_slot_stride, launch_rows_stride, rope_mscale), got {len(scalars)}"
        )
    _validate_non_negative_rows(scalars[0], prog="ling3_mla_rank_norm_pack")
    validate_mla_bms_writer_scalars(scalars[:-1])
    _validate_rope_mscale(scalars[-1], prog="ling3_mla_rank_norm_pack")


_ROPE_MSCALE_SCALAR = Scalar(
    "rope_mscale",
    "float32",
    "YaRN RoPE cos/sin attention_scaling (finite > 0.0; 1.0 disables scaling)",
)


# ---------------------------------------------------------------------------
# Ling video_rope M-RoPE + L1b BF16 phase rounding
# ---------------------------------------------------------------------------


@cute.jit
def _video_mrope_position(
    positions: cute.Pointer,
    row: Int64,
    pair: Int64,
    s_h: cutlass.Constexpr,
    s_w: cutlass.Constexpr,
) -> Float32:
    """Ling ``video_rope`` M-RoPE axis map over signed Int64 ``positions[row, 3]`` ``(T, H, W)``.

    For ``mrope_section = (8, 12, 12)``: frequency slots ``0..23`` alternate H (even)
    and W (odd), and slots ``24..31`` use T. Negative centred H/W positions (vLLM D3)
    are converted accurately in signed Int64 -> Float32. When T == H == W (text rows),
    every slot reads the same scalar position.
    """
    hw_limit = Int64(s_h + s_w)
    axis = Int64(0)
    if pair < hw_limit:
        axis = Int64(1) if (pair & Int64(1)) == Int64(0) else Int64(2)
    return Float32(positions[row * Int64(3) + axis])


@cute.jit
def _bf16_cos_sin(angle: Float32, rope_mscale: Float32) -> tuple[Float32, Float32]:
    """Frozen L1b/L8 ``rope_phase_round='bf16'``: exact FP32 ``trig * rope_mscale`` rounded once to BF16 (RNE)."""
    c = _bf16(cute.math.cos(angle, fastmath=False) * rope_mscale)
    s = _bf16(cute.math.sin(angle, fastmath=False) * rope_mscale)
    return c, s


# ---------------------------------------------------------------------------
# Stage 3: Rank RMSNorm (F32) + video_rope M-RoPE (BF16 phase) + KV Pack (all 8 formats)
# ---------------------------------------------------------------------------


class _LingRankNormPack:
    """RMSNorm ``q_a [1536]`` & ``c_kv [512]`` (``mla_norm_round='f32'``), apply interleaved
    ``video_rope`` M-RoPE (``rope_phase_round='bf16'``) to ``k_rope [64]``, and pack into
    any of the 8 MLA KV cache layouts (including fused Option (a) BMS ``i4m`` / ``i4m:i8``).

    Reads fused ``qkv_a [rows, qkv_a_stride]`` directly with strict ``Int64`` pool offsets.
    """

    def __init__(
        self,
        g,
        *,
        split_qkv: bool = False,
        has_q_norm: bool = True,
        eager_q_write: bool = False,
    ):
        self.g = g
        self.kv_layout = g.kv_layout
        self.is_bms = bool(getattr(g, "is_bms", False))
        self.split_qkv = bool(split_qkv)
        self.has_q_norm = bool(has_q_norm)
        self.eager_q_write = bool(eager_q_write)
        self.q_rank = int(g.q_lora_rank) if self.has_q_norm else 0
        self.q_iters = self.q_rank // 256  # 1536 // 256 == 6 exact (or 0 when has_q_norm=False)
        self.kv_width = int(g.latent_dim)
        if self.split_qkv:
            self.qkv_stride = self.q_rank
        elif self.has_q_norm:
            self.qkv_stride = int(g.qkv_a_stride if hasattr(g, "qkv_a_stride") else g.qkv_a_width)
        else:
            self.qkv_stride = self.kv_width
        self.page_rows = int(g.page_rows)
        self.record_bytes = int(g.record_bytes)
        self.page_stride_bytes = int(g.page_stride_bytes)
        self.page_layout = mla_bms_page_layout(self.kv_layout, page_rows=KV_BMS_SEAL_ROWS) if self.is_bms else None

    @cute.jit
    def _launch(
        self,
        qkv_a: cute.Pointer,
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
                        qkv_a, q_norm, kv_norm, slots, positions, inv_freq, q_resid, cache,
                        rope_mscale,
                        staging=staging, staging_slots=staging_slots, launch_rows=launch_rows,
                        staging_slot_stride=staging_slot_stride, launch_rows_stride=launch_rows_stride,
                    ).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)
                else:
                    self.kernel(
                        qkv_a, q_norm, kv_norm, slots, positions, inv_freq, q_resid, cache,
                        rope_mscale,
                        rows=rows, live_rows_ptr=live_rows_ptr,
                        staging=staging, staging_slots=staging_slots, launch_rows=launch_rows,
                        staging_slot_stride=staging_slot_stride, launch_rows_stride=launch_rows_stride,
                    ).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)
            elif cutlass.const_expr(live_rows_ptr is None):
                self.kernel(
                    qkv_a, q_norm, kv_norm, slots, positions, inv_freq, q_resid, cache, rope_mscale
                ).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)
            else:
                self.kernel(
                    qkv_a, q_norm, kv_norm, slots, positions, inv_freq, q_resid, cache, rope_mscale,
                    rows=rows, live_rows_ptr=live_rows_ptr,
                ).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def __call__(
        self,
        qkv_a: cute.Pointer,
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
            qkv_a, q_norm, kv_norm, slots, positions, inv_freq, q_resid, kv_cache,
            rows, rope_mscale, stream,
        )

    @cute.jit
    def _kernel_body(
        self,
        qkv_a: cute.Pointer,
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
        kv_a: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(cute.arch.block_idx()[0]) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        row = Int64(cute.arch.block_idx()[0])
        tid = Int32(cute.arch.thread_idx()[0])
        qkv_base = row * Int64(self.qkv_stride)
        kv_src = kv_a if cutlass.const_expr(self.split_qkv) else qkv_a
        kv_base = row * Int64(self.kv_width) if cutlass.const_expr(self.split_qkv) else qkv_base + Int64(self.q_rank)
        rope_base = kv_base + Int64(512) if cutlass.const_expr(self.split_qkv) else qkv_base + Int64(self.q_rank + 512)
        storage = utils.SmemAllocator().allocate(_reduction_storage(2, 8))
        sums = storage.sums.get_tensor(cute.make_layout((2, 8), stride=(8, 1)))

        if cutlass.const_expr(self.eager_q_write):
            if cutlass.const_expr(self.has_q_norm):
                q = cute.make_rmem_tensor((self.q_iters,), Float32)
                qs = Float32(0.0)
                for j in cutlass.range_constexpr(self.q_iters):
                    d = Int64(j * 256) + Int64(tid)
                    q[j] = Float32(qkv_a[qkv_base + d])
                    qs = qs + q[j] * q[j]
                qi = _rsqrt(_block_sum(qs, sums, Int32(0), 8) / Float32(float(self.q_rank)) + Float32(self.g.norm_eps))
                for j in cutlass.range_constexpr(self.q_iters):
                    d = Int64(j * 256) + Int64(tid)
                    q_resid[row * Int64(self.q_rank) + d] = (q[j] * qi * Float32(q_norm[d])).to(BFloat16)
            kv = cute.make_rmem_tensor((2,), Float32)
            ks = Float32(0.0)
            for j in cutlass.range_constexpr(2):
                d = Int64(j * 256) + Int64(tid)
                kv[j] = Float32(kv_src[kv_base + d])
                ks = ks + kv[j] * kv[j]
            ki = _rsqrt(_block_sum(ks, sums, Int32(1), 8) / Float32(512.0) + Float32(self.g.norm_eps))
        else:
            q = cute.make_rmem_tensor((self.q_iters,), Float32)
            kv = cute.make_rmem_tensor((2,), Float32)
            qs, ks = Float32(0.0), Float32(0.0)
            for j in cutlass.range_constexpr(self.q_iters):
                d = Int64(j * 256) + Int64(tid)
                q[j] = Float32(qkv_a[qkv_base + d])
                qs += q[j] * q[j]
            for j in cutlass.range_constexpr(2):
                d = Int64(j * 256) + Int64(tid)
                kv[j] = Float32(kv_src[kv_base + d])
                ks += kv[j] * kv[j]

            qi = _rsqrt(_block_sum(qs, sums, Int32(0), 8) / Float32(float(self.q_rank)) + Float32(self.g.norm_eps))
            ki = _rsqrt(_block_sum(ks, sums, Int32(1), 8) / Float32(512.0) + Float32(self.g.norm_eps))

            for j in cutlass.range_constexpr(self.q_iters):
                d = Int64(j * 256) + Int64(tid)
                q_resid[row * Int64(self.q_rank) + d] = (q[j] * qi * Float32(q_norm[d])).to(BFloat16)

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
                    x0 = Float32(kv_src[rope_base + pair * Int64(2)])
                    x1 = Float32(kv_src[rope_base + pair * Int64(2) + Int64(1)])
                    rec[Int64(512) + pair * Int64(2)] = (x0 * c - x1 * s).to(BFloat16)
                    rec[Int64(512) + pair * Int64(2) + Int64(1)] = (x1 * c + x0 * s).to(BFloat16)
            elif cutlass.const_expr(self.kv_layout.content_fmt == "fp8"):
                record = Int64(cache.toint()) + slot * Int64(self.record_bytes)
                if tid < Int32(128):
                    normalized = cute.make_rmem_tensor((4,), Float32)
                    local = Float32(0.0)
                    for j in cutlass.range_constexpr(4):
                        d = Int64(4) * Int64(tid) + Int64(j)
                        value = Float32(kv_src[kv_base + d])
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
                    x0 = Float32(kv_src[rope_base + pair * Int64(2)])
                    x1 = Float32(kv_src[rope_base + pair * Int64(2) + Int64(1)])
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
                v0 = _bf16(Float32(kv_src[kv_base + d0]) * ki * Float32(kv_norm[d0]))
                v1 = _bf16(Float32(kv_src[kv_base + d1]) * ki * Float32(kv_norm[d1]))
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
                store_mla_int_latent_group64(
                    record, v0, v1, warp_id, lane, zp_smem, layout=self.kv_layout
                )
                if cutlass.const_expr(self.kv_layout.content_fmt in ("i4", "i4m")):
                    cute.arch.sync_threads()
                    finish_mla_int_i4_zps(record, tid, zp_smem, layout=self.kv_layout)
                if warp_id == Int32(0):
                    pair = Int64(lane)
                    angle = _video_mrope_position(
                        positions, row, pair, self.g.mrope_section[1], self.g.mrope_section[2]
                    ) * Float32(inv_freq[pair])
                    c, s = _bf16_cos_sin(angle, rope_mscale)
                    x0 = Float32(kv_src[rope_base + pair * Int64(2)])
                    x1 = Float32(kv_src[rope_base + pair * Int64(2) + Int64(1)])
                    r0 = _bf16(x0 * c - x1 * s)
                    r1 = _bf16(x1 * c + x0 * s)
                    store_mla_rope_and_pad(
                        record, r0, r1, lane, layout=self.kv_layout, strided32=False
                    )
                    if cutlass.const_expr(self.is_bms):
                        if in_page == Int64(0):
                            zero_mla_bms_headers(page_base, self.record_bytes, lane)

    @cute.kernel
    def kernel(
        self,
        qkv_a: cute.Pointer,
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
        self._kernel_body(
            qkv_a, q_norm, kv_norm, slots, positions, inv_freq, q_resid, cache, rope_mscale,
            rows=rows, live_rows_ptr=live_rows_ptr,
            staging=staging, staging_slots=staging_slots, launch_rows=launch_rows,
            staging_slot_stride=staging_slot_stride, launch_rows_stride=launch_rows_stride,
        )


class _LingRankNormPackLive:
    def __init__(self, inner: _LingRankNormPack):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        qkv_a: cute.Pointer,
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
            qkv_a, q_norm, kv_norm, slots, positions, inv_freq, q_resid, kv_cache,
            rows, rope_mscale, stream, live_rows_ptr=live_rows_ptr,
        )


class _LingRankNormPackBms:
    def __init__(self, inner: _LingRankNormPack):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        qkv_a: cute.Pointer,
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
            qkv_a, q_norm, kv_norm, slots, positions, inv_freq, q_resid, kv_cache,
            rows, rope_mscale, stream,
            staging=staging, staging_slots=staging_slots, launch_rows=launch_rows,
            staging_slot_stride=staging_slot_stride, launch_rows_stride=launch_rows_stride,
        )


class _LingRankNormPackBmsLive:
    def __init__(self, inner: _LingRankNormPack):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        qkv_a: cute.Pointer,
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
            qkv_a, q_norm, kv_norm, slots, positions, inv_freq, q_resid, kv_cache,
            rows, rope_mscale, stream, live_rows_ptr=live_rows_ptr,
            staging=staging, staging_slots=staging_slots, launch_rows=launch_rows,
            staging_slot_stride=staging_slot_stride, launch_rows_stride=launch_rows_stride,
        )


class _LingBmsLatent:
    """Split BF16 latent+RoPE BMS pre-pass feeding ``ling3_mla_bms_open_write_{i4m,i4m_i8}``."""

    def __init__(self, g: LingMlaGeometry):
        self.g = g
        self.q_rank = int(g.q_lora_rank)
        self.q_iters = self.q_rank // 256
        self.qkv_stride = int(g.qkv_a_stride)

    @cute.jit
    def _launch(
        self,
        qkv_a: cute.Pointer,
        q_norm: cute.Pointer,
        kv_norm: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        q_resid: cute.Pointer,
        latent: cute.Pointer,
        rope: cute.Pointer,
        rows: Int32,
        rope_mscale: Float32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            if cutlass.const_expr(live_rows_ptr is None):
                self.kernel(
                    qkv_a, q_norm, kv_norm, positions, inv_freq, q_resid, latent, rope, rope_mscale
                ).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)
            else:
                self.kernel(
                    qkv_a, q_norm, kv_norm, positions, inv_freq, q_resid, latent, rope,
                    rope_mscale, rows, live_rows_ptr,
                ).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def __call__(
        self,
        qkv_a: cute.Pointer,
        q_norm: cute.Pointer,
        kv_norm: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        q_resid: cute.Pointer,
        latent: cute.Pointer,
        rope: cute.Pointer,
        rows: Int32,
        rope_mscale: Float32,
        stream: cuda.CUstream,
    ):
        self._launch(
            qkv_a, q_norm, kv_norm, positions, inv_freq, q_resid, latent, rope,
            rows, rope_mscale, stream,
        )

    @cute.kernel
    def kernel(
        self,
        qkv_a: cute.Pointer,
        q_norm: cute.Pointer,
        kv_norm: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        q_resid: cute.Pointer,
        latent: cute.Pointer,
        rope: cute.Pointer,
        rope_mscale: Float32,
        rows: Int32 | None = None,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(cute.arch.block_idx()[0]) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        row = Int64(cute.arch.block_idx()[0])
        tid = Int32(cute.arch.thread_idx()[0])
        qkv_base = row * Int64(self.qkv_stride)
        storage = utils.SmemAllocator().allocate(_reduction_storage(2, 8))
        sums = storage.sums.get_tensor(cute.make_layout((2, 8), stride=(8, 1)))

        q = cute.make_rmem_tensor((self.q_iters,), Float32)
        kv = cute.make_rmem_tensor((2,), Float32)
        qs, ks = Float32(0.0), Float32(0.0)
        for j in cutlass.range_constexpr(self.q_iters):
            d = Int64(j * 256) + Int64(tid)
            q[j] = Float32(qkv_a[qkv_base + d])
            qs += q[j] * q[j]
        for j in cutlass.range_constexpr(2):
            d = Int64(j * 256) + Int64(tid)
            kv[j] = Float32(qkv_a[qkv_base + Int64(self.q_rank) + d])
            ks += kv[j] * kv[j]

        qi = _rsqrt(_block_sum(qs, sums, Int32(0), 8) / Float32(float(self.q_rank)) + Float32(self.g.norm_eps))
        ki = _rsqrt(_block_sum(ks, sums, Int32(1), 8) / Float32(512.0) + Float32(self.g.norm_eps))

        for j in cutlass.range_constexpr(self.q_iters):
            d = Int64(j * 256) + Int64(tid)
            q_resid[row * Int64(self.q_rank) + d] = (q[j] * qi * Float32(q_norm[d])).to(BFloat16)
        for j in cutlass.range_constexpr(2):
            d = Int64(j * 256) + Int64(tid)
            latent[row * Int64(512) + d] = (kv[j] * ki * Float32(kv_norm[d])).to(BFloat16)
        if tid < Int32(32):
            pair = Int64(tid)
            angle = _video_mrope_position(
                positions, row, pair, self.g.mrope_section[1], self.g.mrope_section[2]
            ) * Float32(inv_freq[pair])
            c, s = _bf16_cos_sin(angle, rope_mscale)
            x0 = Float32(qkv_a[qkv_base + Int64(self.q_rank + 512) + pair * Int64(2)])
            x1 = Float32(qkv_a[qkv_base + Int64(self.q_rank + 512) + pair * Int64(2) + Int64(1)])
            rope[row * Int64(64) + pair * Int64(2)] = (x0 * c - x1 * s).to(BFloat16)
            rope[row * Int64(64) + pair * Int64(2) + Int64(1)] = (x1 * c + x0 * s).to(BFloat16)


class _LingBmsLatentLive:
    def __init__(self, inner: _LingBmsLatent):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        qkv_a: cute.Pointer,
        q_norm: cute.Pointer,
        kv_norm: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        q_resid: cute.Pointer,
        latent: cute.Pointer,
        rope: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        rope_mscale: Float32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            qkv_a, q_norm, kv_norm, positions, inv_freq, q_resid, latent, rope,
            rows, rope_mscale, stream, live_rows_ptr=live_rows_ptr,
        )


# ---------------------------------------------------------------------------
# Stage 5: Native FP8 Q-Absorb (BatchedFp8Gemm w_uk) + video_rope Query Tail
# ---------------------------------------------------------------------------


class _LingQueryTailRope:
    """Interleaved ``video_rope`` M-RoPE-64 (``rope_phase_round='bf16'``) on
    ``q_raw [rows, H, 128..192]`` -> ``query [rows, H, 512..576]``.
    """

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
                self.kernel(
                    q_raw, positions, inv_freq, query, rope_mscale, rows, live_rows_ptr
                ).launch(grid=(rows, self.heads, 1), block=(32, 1, 1), stream=stream)

    @cute.jit
    def __call__(
        self,
        q_raw: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        query: cute.Pointer,
        rows: Int32,
        rope_mscale: Float32,
        stream: cuda.CUstream,
    ):
        self._launch(q_raw, positions, inv_freq, query, rows, rope_mscale, stream)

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


class _LingQAbsorbFp8:
    """Native FP8 ``q_nope [rows, H, 128] @ w_uk [H, 512, 128]^T`` + ``video_rope`` tail."""

    def __init__(self, g: LingMlaGeometry, *, compute_warps: int = 4):
        self.g = g
        self.uk = BatchedFp8Gemm(
            n=512,
            k=128,
            batch=g.heads,
            a_row=g.heads * 192,
            a_batch=192,
            o_row=g.heads * 576,
            o_batch=576,
            compute_warps=compute_warps,
        )
        self.tail = _LingQueryTailRope(g.heads, g.mrope_section)

    @cute.jit
    def _launch(
        self,
        q_raw: cute.Pointer,
        w_uk: cute.Pointer,
        s_uk: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        query: cute.Pointer,
        rows: Int32,
        rope_mscale: Float32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            self.uk(q_raw, w_uk, s_uk, query, rows, stream, live_rows_ptr=live_rows_ptr)
            self.tail._launch(
                q_raw, positions, inv_freq, query, rows, rope_mscale, stream,
                live_rows_ptr=live_rows_ptr,
            )

    @cute.jit
    def __call__(
        self,
        q_raw: cute.Pointer,
        w_uk: cute.Pointer,
        s_uk: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        query: cute.Pointer,
        rows: Int32,
        rope_mscale: Float32,
        stream: cuda.CUstream,
    ):
        self._launch(q_raw, w_uk, s_uk, positions, inv_freq, query, rows, rope_mscale, stream)


class _LingQAbsorbFp8Live:
    def __init__(self, inner: _LingQAbsorbFp8):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        q_raw: cute.Pointer,
        w_uk: cute.Pointer,
        s_uk: cute.Pointer,
        positions: cute.Pointer,
        inv_freq: cute.Pointer,
        query: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        rope_mscale: Float32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            q_raw, w_uk, s_uk, positions, inv_freq, query, rows, rope_mscale, stream,
            live_rows_ptr=live_rows_ptr,
        )


# ---------------------------------------------------------------------------
# Stage 6: Full Causal Dense MLA Attention (all 8 KV modes, m64/m128/m4096)
# ---------------------------------------------------------------------------


class _LingDenseMlaAttention:
    """Dense causal MLA attention over Ling's 64-head or 32-head layout with Int64 page offsets."""

    def __init__(
        self,
        g,
        max_rows: int,
        max_context: int,
        mode: str,
        *,
        live_rows: bool = False,
        windowed: bool = False,
        window_size: int | None = None,
        noncausal_block: bool = False,
        block_window: bool = False,
    ):
        self.g = g
        self.page_size = int(g.page_rows)
        self.page_stride = int(g.page_stride_bytes)
        self.layout = ling3_attention_layout(g, max_rows, max_context=max_context, mode=mode, windowed=windowed)
        self.splits = self.layout["num_splits"]
        self.smem = ling3_dense_mla_layout(g, max_rows, mode=mode, windowed=windowed)
        raw_lay = g.kv_layout
        kv_lay = mla_record_layout("i4", raw_lay.rope_fmt) if raw_lay.content_fmt == "i4m" else raw_lay
        is_bms = bool(getattr(g, "is_bms", False))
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
            window_size=window_size,
            noncausal_block=noncausal_block,
            ds_mla_record=(kv_lay.content_fmt == "fp8"),
            kv_record_layout=(kv_lay if kv_lay.content_fmt in ("i8", "i4") else None),
            singleton_requests=False,
            bms=is_bms,
            block_window=block_window,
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
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
        attention_scale: Float32 | None = None,
    ):
        if rows > Int32(0) and active_splits >= Int32(1) and active_splits <= Int32(self.splits):
            g = self.g
            if cutlass.const_expr(attention_scale is None):
                score_scale_log2 = Float32(g.softmax_scale * math.log2(math.e))
            else:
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
        stream: cuda.CUstream,
    ):
        self._launch(
            query, kv_cache, page_table, cache_seqlens, cu_seqlens_q,
            attn, lse, scratch, rows, batch, page_table_width, active_splits, stream,
        )


class _LingDenseMlaAttentionLive:
    def __init__(self, inner: _LingDenseMlaAttention):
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
        stream: cuda.CUstream,
    ):
        self.inner._launch(
            query, kv_cache, page_table, cache_seqlens, cu_seqlens_q,
            attn, lse, scratch, rows, batch, page_table_width, active_splits,
            stream, live_rows_ptr=live_rows_ptr,
        )


class _LingExtendAsDenseMla:
    """Host-guarded extend adapter enforcing ``rows > 0`` and ``active_splits == 1`` even via raw C FFI."""

    def __init__(self, inner: object):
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
        rows: Int32,
        batch: Int32,
        page_table_width: Int64,
        active_splits: Int32,
        stream: cuda.CUstream,
    ):
        if rows > Int32(0) and active_splits == Int32(1):
            self.inner(
                query, kv_cache, page_table, cache_seqlens, cu_seqlens_q,
                attn, lse, scratch, rows, batch, page_table_width, active_splits, stream,
            )


# ---------------------------------------------------------------------------
# Stage 7: Native FP8 UV (unfused + fused scalar HeadGate epilogue)
# ---------------------------------------------------------------------------


class _LingMlaUvFp8:
    """Unfused native FP8 ``attn [rows, H, 512] @ w_uv [H, 128, 512]^T -> out [rows, H, 128]``."""

    def __init__(self, g: LingMlaGeometry, *, compute_warps: int = 4):
        self.uv = BatchedFp8Gemm(
            n=128,
            k=512,
            batch=g.heads,
            a_row=g.heads * 512,
            a_batch=512,
            o_row=g.heads * 128,
            o_batch=128,
            compute_warps=compute_warps,
        )

    @cute.jit
    def _launch(
        self,
        attn: cute.Pointer,
        w_uv: cute.Pointer,
        s_uv: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            self.uv(attn, w_uv, s_uv, out, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(
        self,
        attn: cute.Pointer,
        w_uv: cute.Pointer,
        s_uv: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(attn, w_uv, s_uv, out, rows, stream)


class _LingMlaUvFp8Live:
    def __init__(self, inner: _LingMlaUvFp8):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        attn: cute.Pointer,
        w_uv: cute.Pointer,
        s_uv: cute.Pointer,
        out: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(attn, w_uv, s_uv, out, rows, stream, live_rows_ptr=live_rows_ptr)


class BatchedFp8GateUvGemm(BatchedFp8Gemm):
    """Fused native FP8 UV + head-wise scalar sigmoid gate epilogue (0 extra SMEM).

    Computes ``out[r, h, d] = bf16(bf16(uv[r, h, d]) * bf16(sigmoid(f32(g_logits[r, h]))))``,
    matching unfused :class:`BatchedFp8Gemm` + ``pointwise.HeadGate`` bit-for-bit while
    eliminating the ``[rows, H, 128]`` HBM round-trip and extra kernel launch.
    """

    def key(self) -> tuple:
        return ("fp8_head_gate_uv",) + super().key()

    @cute.jit
    def __call__(
        self,
        a: cute.Pointer,
        w: cute.Pointer,
        scale: cute.Pointer,
        g_logits: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        a_t = cute.make_tensor(a, cute.make_layout((rows, self.k, self.batch), stride=(self.a_row, 1, self.a_batch)))
        w8 = cute.make_ptr(cutlass.Uint8, Int64(w.toint()), cute.AddressSpace.gmem, assumed_align=16)
        w_t = cute.make_tensor(w8, cute.make_layout((self.n, self.k, self.batch), stride=(self.k, 1, self.n * self.k)))
        o_t = cute.make_tensor(out, cute.make_layout((rows, self.n, self.batch), stride=(self.o_row, 1, self.o_batch)))
        s_a, s_b, s_w = self._fp8_layouts()
        storage = self._fp8_storage(s_a, s_b, s_w)
        tma_a, tma_tensor_a = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), a_t, cute.slice_(s_a, (None, None, 0)),
            (self.tile_m, self.tile_k), num_multicast=1,
        )
        tma_w, tma_tensor_w = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), w_t, cute.slice_(s_w, (None, None, 0)),
            (self.tile_n, self.tile_k), num_multicast=1,
        )
        grid_m = (rows + Int32(self.tile_m - 1)) // Int32(self.tile_m)
        self.fp8_gate_kernel(
            tma_tensor_a, tma_tensor_w, o_t, scale, g_logits, tma_a, tma_w,
            s_a, s_b, s_w, self._tiled_mma(), storage, rows, live_rows_ptr,
        ).launch(grid=(grid_m, self.n_tiles, self.batch), block=[self.num_threads, 1, 1],
                 stream=stream, min_blocks_per_mp=1)

    @cute.kernel
    def fp8_gate_kernel(
        self,
        source: cute.Tensor,
        weight: cute.Tensor,
        output: cute.Tensor,
        scale: cute.Pointer,
        g_logits: cute.Pointer,
        tma_atom_a: cute.CopyAtom,
        tma_atom_w: cute.CopyAtom,
        s_a_layout: cute.ComposedLayout,
        s_b_layout: cute.ComposedLayout,
        s_w_layout: cute.Layout,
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
            cpasync.prefetch_descriptor(tma_atom_w)
        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        s_a = storage.sA.get_tensor(s_a_layout.outer, swizzle=s_a_layout.inner)
        s_b = storage.sB.get_tensor(s_b_layout.outer, swizzle=s_b_layout.inner)
        s_w = storage.sW.get_tensor(s_w_layout)
        compute_threads = 32 * self.num_compute_warps
        chunks = self.tile_n * self.tile_k // 8 // compute_threads
        tma_bytes = (self.tile_m * 2 + self.tile_n) * self.tile_k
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
        g_w = cute.local_tile(weight, (self.tile_n, self.tile_k), (None, None, None))
        cta_layout = cute.make_layout(1)
        t_as, t_ag = cpasync.tma_partition(
            tma_atom_a, 0, cta_layout, cute.group_modes(s_a, 0, 2), cute.group_modes(g_a, 0, 2)
        )
        t_ws, t_wg = cpasync.tma_partition(
            tma_atom_w, 0, cta_layout, cute.group_modes(s_w, 0, 2), cute.group_modes(g_w, 0, 2)
        )
        if warp_idx < Int32(self.num_compute_warps):
            consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_stages)
            thr_mma = tiled_mma.get_slice(tidx)
            t_csa = thr_mma.partition_A(s_a)
            t_csb = thr_mma.partition_B(s_b)
            t_cra = thr_mma.make_fragment_A(t_csa[None, None, None, 0])
            t_crb = thr_mma.make_fragment_B(t_csb)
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
            w_base = shared_ptr_to_u32(storage.sW.data_ptr())
            b_base = shared_ptr_to_u32(storage.sB.data_ptr())
            s_rows = Int64(scale.toint()) + (
                Int64(batch) * Int64(self.n) + Int64(n_tile) * Int64(self.tile_n)
            ) * Int64(self.k_tiles * 4)
            for k_tile in cutlass.range(self.k_tiles, unroll_full=False):
                load_pipeline.consumer_wait(consumer_state)
                stage = w_base + Int32(consumer_state.index) * Int32(self.tile_n * self.tile_k)
                for i in cutlass.range_constexpr(chunks):
                    chunk = Int32(i * compute_threads) + Int32(tidx)
                    n = chunk // Int32(self.tile_k // 8)
                    c = chunk % Int32(self.tile_k // 8)
                    s = _ld_f32(s_rows + (Int64(n) * Int64(self.k_tiles) + Int64(k_tile)) * Int64(4))
                    lo, hi = ld_shared_v2_u32(stage + n * Int32(self.tile_k) + c * Int32(8))
                    v0, v1, v2, v3 = _e4m3x8_scaled_bf16(lo, hi, s)
                    st_shared_v4_u32(b_base + n * Int32(128) + ((c ^ (n % Int32(8))) * Int32(16)), v0, v1, v2, v3)
                cute.arch.barrier(barrier_id=1, number_of_threads=compute_threads)
                shared_a = t_ssa[None, None, None, consumer_state.index]
                target_a = copy_a.retile(t_cra)
                target_b = copy_b.retile(t_crb)
                cute.copy(copy_a, shared_a[None, None, 0], target_a[None, None, 0])
                cute.copy(copy_b, t_ssb[None, None, 0], target_b[None, None, 0])
                for kk in cutlass.range_constexpr(cute.size(shared_a.shape[2])):
                    if kk < cute.size(shared_a.shape[2]) - 1:
                        cute.copy(copy_a, shared_a[None, None, kk + 1], target_a[None, None, kk + 1])
                        cute.copy(copy_b, t_ssb[None, None, kk + 1], target_b[None, None, kk + 1])
                    cute.gemm(thr_mma, acc, t_cra[None, None, kk], t_crb[None, None, kk], acc)
                cute.arch.fence_view_async_shared()
                load_pipeline.consumer_release(consumer_state)
                consumer_state.advance()
                cute.arch.barrier(barrier_id=1, number_of_threads=compute_threads)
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
                            at = (Int64(token) * Int64(self.o_row) + Int64(batch) * Int64(self.o_batch) + Int64(column)) * Int64(2)
                            st_global_u32(base + at, pack_f32x2_to_bfloat2(v0, v1))
        elif warp_idx == Int32(self.producer_warp):
            producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_stages)
            for k_tile in cutlass.range(self.k_tiles, unroll_full=False):
                load_pipeline.producer_acquire(producer_state)
                cute.copy(
                    tma_atom_a, t_ag[(None, m_tile, k_tile, batch)], t_as[(None, producer_state.index)],
                    tma_bar_ptr=load_pipeline.producer_get_barrier(producer_state),
                )
                cute.copy(
                    tma_atom_w, t_wg[(None, n_tile, k_tile, batch)], t_ws[(None, producer_state.index)],
                    tma_bar_ptr=load_pipeline.producer_get_barrier(producer_state),
                )
                load_pipeline.producer_commit(producer_state)
                producer_state.advance()
            load_pipeline.producer_tail(producer_state)


class _LingMlaGateUvFp8:
    """Fused native FP8 UV + BF16-rounded scalar head sigmoid gate."""

    def __init__(self, g: LingMlaGeometry, *, compute_warps: int = 4):
        self.uv = BatchedFp8GateUvGemm(
            n=128,
            k=512,
            batch=g.heads,
            a_row=g.heads * 512,
            a_batch=512,
            o_row=g.heads * 128,
            o_batch=128,
            compute_warps=compute_warps,
        )

    @cute.jit
    def _launch(
        self,
        attn: cute.Pointer,
        w_uv: cute.Pointer,
        s_uv: cute.Pointer,
        g_logits: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
        live_rows_ptr: cute.Pointer | None = None,
    ):
        if rows > Int32(0):
            self.uv(attn, w_uv, s_uv, g_logits, out, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(
        self,
        attn: cute.Pointer,
        w_uv: cute.Pointer,
        s_uv: cute.Pointer,
        g_logits: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self._launch(attn, w_uv, s_uv, g_logits, out, rows, stream)


class _LingMlaGateUvFp8Live:
    def __init__(self, inner: _LingMlaGateUvFp8):
        self.inner = inner

    @cute.jit
    def __call__(
        self,
        attn: cute.Pointer,
        w_uv: cute.Pointer,
        s_uv: cute.Pointer,
        g_logits: cute.Pointer,
        out: cute.Pointer,
        live_rows_ptr: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.inner._launch(attn, w_uv, s_uv, g_logits, out, rows, stream, live_rows_ptr=live_rows_ptr)


# ---------------------------------------------------------------------------
# Public AOT Compile Entry Points
# ---------------------------------------------------------------------------


def compile_ling3_mla_rank_norm_pack_aot(
    g: LingMlaGeometry = LING3_MLA,
    *,
    live_rows: bool = False,
    name: str | None = None,
) -> AotProgram:
    """Compile Ling rank RMSNorm + ``video_rope`` M-RoPE + KV cache pack for any of the 8 KV modes.

    For BMS modes (``i4m:bf16``, ``i4m:i8``), appends Option (a) ``staging`` / ``staging_slots`` /
    ``launch_rows`` operands and ``staging_slot_stride`` / ``launch_rows_stride`` scalars.
    """
    _check_ling_mla(g)
    _check_live_rows(live_rows)
    inner = _LingRankNormPack(g)
    base_operands = (
        Operand("qkv_a", torch.bfloat16, f"[rows,{g.qkv_a_stride}]"),
        Operand("q_norm", torch.bfloat16, "[1536]"),
        Operand("kv_norm", torch.bfloat16, "[512]"),
        Operand("slots", torch.int64, "[rows]", align=8),
        Operand("positions", torch.int64, "[rows,3]", align=8, note="Ling video_rope M-RoPE (T,H,W)"),
        Operand("inv_freq", torch.float32, "[32]", align=4),
        Operand("q_resid", torch.bfloat16, "[rows,1536]", "out"),
        _ling_kv_cache_operand(g, "inout"),
    )
    if inner.is_bms:
        operands = with_live_rows(base_operands + mla_bms_writer_operands(), live_rows)
        launch = _LingRankNormPackBmsLive(inner) if live_rows else _LingRankNormPackBms(inner)
        scalars = (Scalar("rows"),) + mla_bms_writer_scalars() + (_ROPE_MSCALE_SCALAR,)
        validate_scalars = validate_ling3_mla_bms_rank_norm_pack_scalars
        bms_geometry = {
            **mla_bms_writer_geometry(inner.kv_layout, inner.page_layout),
            **g.bms_manifest_geometry(mode="rank_norm_pack"),
        }
    else:
        operands = with_live_rows(base_operands, live_rows)
        launch = _LingRankNormPackLive(inner) if live_rows else inner
        scalars = (Scalar("rows"), _ROPE_MSCALE_SCALAR)
        validate_scalars = validate_ling3_mla_rope_scalars
        bms_geometry = {}
    return compile_program(
        launch,
        name=f"ling3_mla_rank_norm_pack_{g.kv_cache_tag}" if name is None else name,
        operands=operands,
        scalars=scalars,
        key=("ling3_mla_rank_norm_pack", g.qkv_a_stride, g.kv_cache, g.norm_eps, g.mrope_section)
        + (("live_rows",) if live_rows else ()),
        geometry={
            "family": "ling3",
            "q_lora_rank": g.q_lora_rank,
            "kv_lora_rank": g.kv_lora_rank,
            "qk_rope_dim": g.qk_rope_dim,
            "qkv_a_stride": g.qkv_a_stride,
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
        doc=compile_ling3_mla_rank_norm_pack_aot.__doc__,
    )


def compile_ling3_mla_bms_latent_aot(
    g: LingMlaGeometry = LING3_MLA,
    *,
    live_rows: bool = False,
    name: str = "ling3_mla_bms_latent",
) -> AotProgram:
    """Compile Ling split BF16 latent+RoPE BMS pre-pass feeding ``ling3_mla_bms_open_write_*``."""
    _check_ling_mla(g)
    _check_live_rows(live_rows)
    operands = with_live_rows(
        (
            Operand("qkv_a", torch.bfloat16, f"[rows,{g.qkv_a_stride}]"),
            Operand("q_norm", torch.bfloat16, "[1536]"),
            Operand("kv_norm", torch.bfloat16, "[512]"),
            Operand("positions", torch.int64, "[rows,3]", align=8, note="Ling video_rope M-RoPE (T,H,W)"),
            Operand("inv_freq", torch.float32, "[32]", align=4),
            Operand("q_resid", torch.bfloat16, "[rows,1536]", "out"),
            Operand("latent", torch.bfloat16, "[rows,512]", "out"),
            Operand("rope", torch.bfloat16, "[rows,64]", "out"),
        ),
        live_rows,
    )
    inner = _LingBmsLatent(g)
    launch = _LingBmsLatentLive(inner) if live_rows else inner
    return compile_program(
        launch,
        name=name,
        operands=operands,
        scalars=(Scalar("rows"), _ROPE_MSCALE_SCALAR),
        key=("ling3_mla_bms_latent", g.qkv_a_stride, g.norm_eps, g.mrope_section)
        + (("live_rows",) if live_rows else ()),
        geometry={
            "family": "ling3",
            "q_lora_rank": g.q_lora_rank,
            "kv_lora_rank": g.kv_lora_rank,
            "qk_rope_dim": g.qk_rope_dim,
            "qkv_a_stride": g.qkv_a_stride,
            "norm_eps": g.norm_eps,
            "mla_norm_round": "f32",
            "mrope_layout": "video_rope",
            "mrope_section": list(g.mrope_section),
            "rope_pairing": "interleaved",
            "rope_phase_round": "bf16",
            "rope_mscale": "runtime_float32",
            "bms_version": KV_BMS_PAGE_VERSION,
            "kv_bms_page_version": KV_BMS_PAGE_VERSION,
            "page_rows": KV_BMS_SEAL_ROWS,
            "mode": "latent_prepass",
            **({"live_rows": True} if live_rows else {}),
        },
        version=2,
        validate_scalars=validate_ling3_mla_rope_scalars,
        doc=compile_ling3_mla_bms_latent_aot.__doc__,
    )


def _with_ling_bms_geom(program: AotProgram) -> AotProgram:
    geom = {**program.geometry, "family": "ling3"}
    if "kv_cache" in geom and "kv_format" not in geom:
        geom["kv_format"] = geom["kv_cache"]
    return replace(program, geometry=geom)


def compile_ling3_mla_bms_open_write_aot(g: LingMlaGeometry, *, name: str | None = None) -> AotProgram:
    _check_ling_mla(g)
    if not g.is_bms:
        raise ValueError(f"Ling BMS open_write requires i4m / i4m:i8, got {g.kv_cache!r}")
    sym = f"ling3_mla_bms_open_write_{g.kv_cache_tag}" if name is None else name
    return _with_ling_bms_geom(compile_mla_bms_open_write_aot(rope_fmt=g.kv_layout.rope_fmt, name=sym))


def compile_ling3_mla_bms_seal_aot(g: LingMlaGeometry, *, name: str | None = None) -> AotProgram:
    _check_ling_mla(g)
    if not g.is_bms:
        raise ValueError(f"Ling BMS seal requires i4m / i4m:i8, got {g.kv_cache!r}")
    sym = f"ling3_mla_bms_seal_{g.kv_cache_tag}" if name is None else name
    return _with_ling_bms_geom(compile_mla_bms_seal_aot(rope_fmt=g.kv_layout.rope_fmt, name=sym))


def compile_ling3_mla_bms_seal_from_launch_rows_aot(g: LingMlaGeometry, *, name: str | None = None) -> AotProgram:
    _check_ling_mla(g)
    if not g.is_bms:
        raise ValueError(f"Ling BMS seal_from requires i4m / i4m:i8, got {g.kv_cache!r}")
    sym = f"ling3_mla_bms_seal_from_{g.kv_cache_tag}" if name is None else name
    return _with_ling_bms_geom(compile_mla_bms_seal_from_launch_rows_aot(rope_fmt=g.kv_layout.rope_fmt, name=sym))


def compile_ling3_mla_q_absorb_fp8_aot(
    g: LingMlaGeometry = LING3_MLA,
    *,
    mode: str = "decode",
    live_rows: bool = False,
    name: str | None = None,
) -> AotProgram:
    """Compile native FP8 Q-absorb (``w_uk`` E4M3) + ``video_rope`` query tail."""
    _check_ling_mla(g)
    _check_live_rows(live_rows)
    if mode not in ("decode", "prefill"):
        raise ValueError(f"Ling Q-absorb mode must be 'decode' or 'prefill', got {mode!r}")
    if live_rows and mode != "decode":
        raise ValueError("live_rows is supported only for decode Q-absorb")
    warps = 4 if mode == "decode" else 8
    operands = with_live_rows(
        (
            Operand("q_raw", torch.bfloat16, f"[rows,{g.heads},192]"),
            Operand("w_uk", torch.uint8, f"[{g.heads},512,128]"),
            Operand("s_uk", torch.float32, f"[{g.heads},512,2]", align=4),
            Operand("positions", torch.int64, "[rows,3]", align=8, note="Ling video_rope M-RoPE (T,H,W)"),
            Operand("inv_freq", torch.float32, "[32]", align=4),
            Operand("query", torch.bfloat16, f"[rows,{g.heads},576]", "out"),
        ),
        live_rows,
    )
    inner = _LingQAbsorbFp8(g, compute_warps=warps)
    launch = _LingQAbsorbFp8Live(inner) if live_rows else inner
    return compile_program(
        launch,
        name=f"ling3_mla_q_absorb_fp8_h{g.heads}_{mode}" if name is None else name,
        operands=operands,
        scalars=(Scalar("rows"), _ROPE_MSCALE_SCALAR),
        key=("ling3_mla_q_absorb_fp8", g.heads, mode, g.mrope_section, inner.uk.key())
        + (("live_rows",) if live_rows else ()),
        geometry={
            "family": "ling3",
            "heads": g.heads,
            "qk_nope_dim": g.qk_nope_dim,
            "qk_rope_dim": g.qk_rope_dim,
            "kv_lora_rank": g.kv_lora_rank,
            "mode": mode,
            "compute_warps": warps,
            "weight_dtype": "fp8",
            "batched_scale_k": 64,
            "mrope_layout": "video_rope",
            "mrope_section": list(g.mrope_section),
            "rope_pairing": "interleaved",
            "rope_phase_round": "bf16",
            "rope_mscale": "runtime_float32",
            **({"live_rows": True} if live_rows else {}),
        },
        version=2,
        validate_scalars=validate_ling3_mla_rope_scalars,
        doc=compile_ling3_mla_q_absorb_fp8_aot.__doc__,
    )


def compile_ling3_dense_mla_aot(
    g: LingMlaGeometry = LING3_MLA,
    *,
    max_rows: int = 64,
    max_context: int = 1048576,
    mode: str = "decode",
    live_rows: bool = False,
    name: str | None = None,
) -> AotProgram:
    """Compile Ling full causal dense MLA attention (``m64``, ``m128``, ``m4096``; all 8 KV modes).

    Enforces the repo-wide BMS open-page cap: ``i4m`` / ``i4m:i8`` decode rejects ``max_rows > 64``.
    """
    _check_ling_mla(g)
    _check_live_rows(live_rows)
    if mode not in ("decode", "extend"):
        raise ValueError(f"Ling dense MLA mode must be 'decode' or 'extend', got {mode!r}")
    if live_rows and mode == "extend":
        raise ValueError("live_rows is supported only for decode/verify dense MLA")
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or not 1 <= max_rows <= 4096:
        raise ValueError(f"Ling dense MLA max_rows must be in 1..4096, got {max_rows!r}")
    if g.is_bms and mode == "decode" and max_rows > KV_BMS_SEAL_ROWS:
        raise ValueError(
            f"Ling BMS MLA decode ({g.kv_cache}) requires max_rows <= {KV_BMS_SEAL_ROWS} "
            f"(one 64-row open page per request per step), got {max_rows}"
        )
    layout = ling3_attention_layout(g, max_rows, max_context=max_context, mode=mode)
    smem = ling3_dense_mla_layout(g, max_rows, mode=mode)
    operands = with_live_rows(
        (
            Operand("query", torch.bfloat16, f"[rows,{g.heads},576]"),
            _ling_kv_cache_operand(g, "in"),
            Operand("page_table", torch.int32, "[batch,page_table_width]", align=4),
            Operand("cache_seqlens", torch.int32, "[batch]", align=4),
            Operand("cu_seqlens_q", torch.int32, "[batch+1]", align=4),
            Operand("attn", torch.bfloat16, f"[rows,{g.heads},512]", "out"),
            Operand("lse", torch.float32, f"[rows,{g.heads}]", "out", align=4),
            Operand("scratch", torch.uint8, "[attention_scratch_bytes]", "scratch"),
        ),
        live_rows,
    )
    bms_geometry = g.bms_manifest_geometry(mode=mode) if g.is_bms else {}
    sym = f"ling3_dense_mla_{mode}_h{g.heads}_{g.kv_cache_tag}" if name is None else name
    base_geom = {
        "family": "ling3",
        **vars(g),
        "mrope_section": list(g.mrope_section),
        "kv_cache_tag": g.kv_cache_tag,
        "record_bytes": g.record_bytes,
        "page_stride_bytes": g.page_stride_bytes,
        "softmax_scale": g.softmax_scale,
        "mla_softmax_scale": "qk_head_dim",
        "mode": mode,
        "max_rows": max_rows,
        "max_context": max_context,
        **bms_geometry,
    }
    scalars = (
        Scalar("rows"),
        Scalar("batch"),
        Scalar("page_table_width", "int64"),
        Scalar("active_splits", note="1..num_splits in decode; must be 1 in extend"),
    )
    validate_scalars = make_ling3_dense_mla_scalar_validator(
        mode=mode,
        num_splits=(1 if mode == "extend" else layout["num_splits"]),
        max_rows=max_rows,
    )
    if g.kv_cache == "fp8" and mode == "extend":
        ext_layout = {
            **layout,
            "num_splits": 1,
            "chunks_per_split": layout["num_splits"] * layout["chunks_per_split"],
            "partial_output_bytes": 0,
            "partial_lse_bytes": 0,
            "scratch_bytes": 0,
        }
        return compile_program(
            _LingExtendAsDenseMla(_Fp8PrefillAsDenseMla(g, DEFAULT_FP8_PREFILL_TILE)),
            name=sym,
            operands=operands,
            scalars=scalars,
            key=("ling3_dense_mla", g, max_rows, max_context, mode, "native_fp8_prefill", DEFAULT_FP8_PREFILL_TILE),
            scratch={"scratch": lambda rows: 0},
            geometry={**base_geom, **ext_layout, "native_fp8_prefill": list(DEFAULT_FP8_PREFILL_TILE)},
            version=2,
            validate_scalars=validate_scalars,
            doc=compile_ling3_dense_mla_aot.__doc__,
        )
    if g.is_int_kv and mode == "extend":
        ext_layout = {
            **layout,
            "num_splits": 1,
            "chunks_per_split": layout["num_splits"] * layout["chunks_per_split"],
            "partial_output_bytes": 0,
            "partial_lse_bytes": 0,
            "scratch_bytes": 0,
        }
        return compile_program(
            _LingExtendAsDenseMla(_IntPrefillAsDenseMla(g, bms=g.is_bms)),
            name=sym,
            operands=operands,
            scalars=scalars,
            key=("ling3_dense_mla", g, max_rows, max_context, mode, "native_int_prefill",
                 DEFAULT_INT_PREFILL_TILE, g.kv_cache_tag) + (("sealkv_i4_v1",) if g.is_bms else ()),
            scratch={"scratch": lambda rows: 0},
            geometry={**base_geom, **ext_layout, "native_int_prefill": list(DEFAULT_INT_PREFILL_TILE)},
            version=2,
            validate_scalars=validate_scalars,
            doc=compile_ling3_dense_mla_aot.__doc__,
        )
    inner = _LingDenseMlaAttention(g, max_rows, max_context, mode, live_rows=live_rows)
    launch = _LingDenseMlaAttentionLive(inner) if live_rows else inner
    return compile_program(
        launch,
        name=sym,
        operands=operands,
        scalars=scalars,
        key=(
            "ling3_dense_mla", g, max_rows, max_context, mode,
            smem.query_tile, smem.fp8, smem.kv_stages, smem.heads_per_tile,
            smem.candidates_per_chunk, smem.math_warps_per_query,
        ) + (("live_rows",) if live_rows else ()) + (("sealkv_i4_v1",) if g.is_bms else ()),
        scratch={"scratch": lambda rows: ling3_attention_layout(g, rows, max_context=max_context, mode=mode)["scratch_bytes"]},
        geometry={**base_geom, **layout, **({"live_rows": True} if live_rows else {})},
        version=2,
        validate_scalars=validate_scalars,
        doc=compile_ling3_dense_mla_aot.__doc__,
    )


def compile_ling3_mla_uv_fp8_aot(
    g: LingMlaGeometry = LING3_MLA,
    *,
    mode: str = "decode",
    live_rows: bool = False,
    name: str | None = None,
) -> AotProgram:
    """Compile unfused native FP8 ``w_uv`` (pair with ``pointwise.compile_head_gate_aot``)."""
    _check_ling_mla(g)
    _check_live_rows(live_rows)
    if mode not in ("decode", "prefill"):
        raise ValueError(f"Ling UV mode must be 'decode' or 'prefill', got {mode!r}")
    if live_rows and mode != "decode":
        raise ValueError("live_rows is supported only for decode UV")
    warps = 4 if mode == "decode" else 8
    operands = with_live_rows(
        (
            Operand("attn", torch.bfloat16, f"[rows,{g.heads},512]"),
            Operand("w_uv", torch.uint8, f"[{g.heads},128,512]"),
            Operand("s_uv", torch.float32, f"[{g.heads},128,8]", align=4),
            Operand("out", torch.bfloat16, f"[rows,{g.heads},128]", "out"),
        ),
        live_rows,
    )
    inner = _LingMlaUvFp8(g, compute_warps=warps)
    launch = _LingMlaUvFp8Live(inner) if live_rows else inner
    return compile_program(
        launch,
        name=f"ling3_mla_uv_fp8_h{g.heads}_{mode}" if name is None else name,
        operands=operands,
        scalars=(Scalar("rows"),),
        key=("ling3_mla_uv_fp8", g.heads, mode, inner.uv.key()) + (("live_rows",) if live_rows else ()),
        geometry={
            "family": "ling3",
            "heads": g.heads,
            "kv_lora_rank": g.kv_lora_rank,
            "v_head_dim": g.v_head_dim,
            "mode": mode,
            "compute_warps": warps,
            "weight_dtype": "fp8",
            "batched_scale_k": 64,
            **({"live_rows": True} if live_rows else {}),
        },
        doc=compile_ling3_mla_uv_fp8_aot.__doc__,
    )


def compile_ling3_mla_gate_uv_fp8_aot(
    g: LingMlaGeometry = LING3_MLA,
    *,
    mode: str = "decode",
    live_rows: bool = False,
    name: str | None = None,
) -> AotProgram:
    """Compile fused native FP8 ``w_uv`` + head-wise scalar BF16-rounded sigmoid gate."""
    _check_ling_mla(g)
    _check_live_rows(live_rows)
    if mode not in ("decode", "prefill"):
        raise ValueError(f"Ling gated UV mode must be 'decode' or 'prefill', got {mode!r}")
    if live_rows and mode != "decode":
        raise ValueError("live_rows is supported only for decode gated UV")
    warps = 4 if mode == "decode" else 8
    operands = with_live_rows(
        (
            Operand("attn", torch.bfloat16, f"[rows,{g.heads},512]"),
            Operand("w_uv", torch.uint8, f"[{g.heads},128,512]"),
            Operand("s_uv", torch.float32, f"[{g.heads},128,8]", align=4),
            Operand("g_logits", torch.bfloat16, f"[rows,{g.heads}]"),
            Operand("out", torch.bfloat16, f"[rows,{g.heads},128]", "out"),
        ),
        live_rows,
    )
    inner = _LingMlaGateUvFp8(g, compute_warps=warps)
    launch = _LingMlaGateUvFp8Live(inner) if live_rows else inner
    return compile_program(
        launch,
        name=f"ling3_mla_gate_uv_fp8_h{g.heads}_{mode}" if name is None else name,
        operands=operands,
        scalars=(Scalar("rows"),),
        key=("ling3_mla_gate_uv_fp8", g.heads, mode, inner.uv.key()) + (("live_rows",) if live_rows else ()),
        geometry={
            "family": "ling3",
            "heads": g.heads,
            "kv_lora_rank": g.kv_lora_rank,
            "v_head_dim": g.v_head_dim,
            "mode": mode,
            "compute_warps": warps,
            "weight_dtype": "fp8",
            "batched_scale_k": 64,
            "mla_gate_input": "normed",
            "mla_gate_round": "bf16",
            "gate_granularity": "head_wise",
            **({"live_rows": True} if live_rows else {}),
        },
        doc=compile_ling3_mla_gate_uv_fp8_aot.__doc__,
    )


def ling3_mla_program_inventory(
    *,
    heads: int = 64,
    include_bms: bool = False,
    include_live: bool = True,
    max_context: int = 1048576,
    prefill_rows: int = 4096,
) -> dict[str, tuple[int, partial]]:
    """Additive Ling-3.2-flash Gated MLA AOT export inventory (shared by 9 target layers + MTP L72).

    Default ``include_bms=False`` covers all 6 base KV formats (``bf16``, ``fp8``, ``i8:bf16``,
    ``i8:i8``, ``i4:bf16``, ``i4:i8``) at ``m64``, ``m128``, and ``m4096``. Setting
    ``include_bms=True`` additionally exports opt-in BMS (``i4m:bf16``, ``i4m:i8``) writers,
    sealers, decode (``m64`` only), and extend (``m4096``).
    """
    if heads not in (32, 64):
        raise ValueError(f"Ling MLA heads must be 32 or 64, got {heads!r}")
    kv_formats = LING3_MLA_ALL_KV_FORMATS if include_bms else LING3_MLA_BASE_KV_FORMATS
    g_base = LingMlaGeometry(heads=heads, kv_cache="fp8")
    items: dict[str, tuple[int, partial]] = {}

    for mode in ("decode", "prefill"):
        cap = 128 if mode == "decode" else prefill_rows
        for stem, fn in (
            (f"ling3_mla_q_absorb_fp8_h{heads}_{mode}", compile_ling3_mla_q_absorb_fp8_aot),
            (f"ling3_mla_uv_fp8_h{heads}_{mode}", compile_ling3_mla_uv_fp8_aot),
            (f"ling3_mla_gate_uv_fp8_h{heads}_{mode}", compile_ling3_mla_gate_uv_fp8_aot),
        ):
            items[stem] = (cap, partial(fn, g_base, mode=mode, live_rows=False, name=stem))
            if include_live and mode == "decode":
                live_stem = f"{stem}_live"
                items[live_stem] = (cap, partial(fn, g_base, mode=mode, live_rows=True, name=live_stem))

    for fmt in kv_formats:
        g = LingMlaGeometry(heads=heads, kv_cache=fmt)
        tag = g.kv_cache_tag
        pack_stem = f"ling3_mla_rank_norm_pack_{tag}"
        items[pack_stem] = (prefill_rows, partial(compile_ling3_mla_rank_norm_pack_aot, g, live_rows=False, name=pack_stem))
        if include_live:
            live_pack = f"{pack_stem}_live"
            items[live_pack] = (
                64 if g.is_bms else 128,
                partial(compile_ling3_mla_rank_norm_pack_aot, g, live_rows=True, name=live_pack),
            )
        decode_caps = (64,) if g.is_bms else (64, 128)
        for cap in decode_caps:
            dec_stem = f"ling3_dense_mla_decode_h{heads}_{tag}_m{cap}"
            items[dec_stem] = (
                cap,
                partial(
                    compile_ling3_dense_mla_aot,
                    g,
                    max_rows=cap,
                    max_context=max_context,
                    mode="decode",
                    live_rows=False,
                    name=dec_stem,
                ),
            )
            if include_live:
                live_dec = f"{dec_stem}_live"
                items[live_dec] = (
                    cap,
                    partial(
                        compile_ling3_dense_mla_aot,
                        g,
                        max_rows=cap,
                        max_context=max_context,
                        mode="decode",
                        live_rows=True,
                        name=live_dec,
                    ),
                )
        ext_stem = f"ling3_dense_mla_extend_h{heads}_{tag}_m{prefill_rows}"
        items[ext_stem] = (
            prefill_rows,
            partial(
                compile_ling3_dense_mla_aot,
                g,
                max_rows=prefill_rows,
                max_context=max_context,
                mode="extend",
                live_rows=False,
                name=ext_stem,
            ),
        )
        if g.is_bms:
            for bms_stem, bms_fn, bms_cap in (
                (f"ling3_mla_bms_open_write_{tag}", compile_ling3_mla_bms_open_write_aot, prefill_rows),
                (f"ling3_mla_bms_seal_{tag}", compile_ling3_mla_bms_seal_aot, KV_BMS_SEAL_ROWS),
                (f"ling3_mla_bms_seal_from_{tag}", compile_ling3_mla_bms_seal_from_launch_rows_aot, prefill_rows),
            ):
                items[bms_stem] = (bms_cap, partial(bms_fn, g, name=bms_stem))

    if include_bms:
        items["ling3_mla_bms_latent"] = (
            prefill_rows,
            partial(compile_ling3_mla_bms_latent_aot, g_base, live_rows=False, name="ling3_mla_bms_latent"),
        )
        if include_live:
            items["ling3_mla_bms_latent_live"] = (
                64,
                partial(compile_ling3_mla_bms_latent_aot, g_base, live_rows=True, name="ling3_mla_bms_latent_live"),
            )

    return items


__all__ = [
    "LING3_MLA",
    "LING3_MLA_ALL_KV_FORMATS",
    "LING3_MLA_BASE_KV_FORMATS",
    "LING3_MLA_BMS_KV_FORMATS",
    "BatchedFp8GateUvGemm",
    "LingMlaGeometry",
    "compile_ling3_dense_mla_aot",
    "compile_ling3_mla_bms_latent_aot",
    "compile_ling3_mla_bms_open_write_aot",
    "compile_ling3_mla_bms_seal_aot",
    "compile_ling3_mla_bms_seal_from_launch_rows_aot",
    "compile_ling3_mla_gate_uv_fp8_aot",
    "compile_ling3_mla_q_absorb_fp8_aot",
    "compile_ling3_mla_rank_norm_pack_aot",
    "compile_ling3_mla_uv_fp8_aot",
    "ling3_attention_layout",
    "ling3_dense_mla_layout",
    "ling3_mla_program_inventory",
    "make_ling3_dense_mla_scalar_validator",
    "pack_ling3_kv_b_fp8",
    "pack_ling3_qkv_a_fp8",
    "validate_ling3_mla_bms_rank_norm_pack_scalars",
    "validate_ling3_mla_rope_scalars",
]
