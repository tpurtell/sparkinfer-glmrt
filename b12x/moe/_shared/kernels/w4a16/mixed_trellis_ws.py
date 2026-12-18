"""Warp-specialized mixed-Trellis prefill (SM12x, packed routes).

The cooperative mixed-Trellis kernel runs every stage of a tile in the same
eight warps: cp.async staging, the FC1 input rotation, Trellis decode and the
MMAs, separated by CTA-wide barriers. On GB10 (one 256-thread CTA per SM at
~250 registers) that leaves the SM waiting on memory with the tensor pipe
mostly idle.

This variant splits each CTA into roles (one CTA per SM, persistent):

``consumer`` warps (``tile_n / 32``: two warpgroups for 256-wide tiles)
    own a 32-column slice of the ``route_block x tile_n`` output tile. Per
    128-wide K block they wait once for the block's input rows and the two
    compressed 64-wide weight units, then run eight straight-line K16 steps:
    window loads, t256 decode of their two N16 fragments, ``ldmatrix`` of the
    rows, ``mma.m16n8k16``. They hold the tile's FP32 accumulators and store
    the FP16 result directly.
``producer`` warpgroup (4 warps, 88 registers)
    streams the compressed weights with bulk copies (thread 0) into an up to
    8-deep ring, gathers each block's input rows with ``cp.async``, applies
    the FC1 input rotation (``x * suh``, H128) one block ahead of the
    consumers, and publishes each tile's metadata (valid rows, route ids,
    tier, global scale) through a small shared ring so consumers never wait
    on dependent global loads between tiles.

Rings are mbarrier-synchronized and cross tile boundaries. FC1, the
SwiGLU/intermediate-rotation pass and FC2 are three launches of one compiled
entry point with the cooperative kernel's ABI; the prefill capacities spend
milliseconds per layer, so its grid barriers buy nothing here.

Decoding in dedicated producer warps (weights decoded to FP16 MMA fragments in
a shared ring) was measured first and lost on GB10: one decode warp per SMSP
is latency bound, and even two leave the consumers idle while the decode
instructions still issue on the same schedulers.

Options for LPDDR-bound parts (GB10), all bit-identical:

``input_format="e4m3_k32"``
    FC1 reads the coordinator's E4M3 + UE8M0 K32 wire rows directly (staged
    in each row's own FP16 slot, widened to the value the BF16 decode gives)
    instead of a separately decoded BF16 copy.
``input_stages``
    Input-row ring depth (4 hides GB10's gather latency).
``ws_tile_n``
    Per-launch N tiles, including 192-wide (six consumer warps plus two idle
    padding warps) for widths that are odd multiples of 128.
``dynamic_tiles``
    CTAs claim tiles from a workspace counter, so an expert's route blocks
    start together and share its weight stream through L2 (the static
    round-robin read most weights twice from DRAM).

Arithmetic is bit-identical to the cooperative kernel with (64, 256, 64, 256)
tiles: the same decoded fragments, rotated rows and MMA instructions, and each
output element accumulates its K16 steps in the same two chains (K16 index
mod 4 in {0, 1} and {2, 3}: the cooperative kernel's K-split warp rows),
summed once before the global scale and FP16 rounding.
"""

from __future__ import annotations

import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32, Int64, Uint32, dsl_user_op
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T

from b12x._lib.intrinsics import (
    cp_async4_shared_global,
    cp_async4_shared_global_pred,
    cp_async_bulk_g2s_mbar,
    cp_async_bulk_g2s_mbar_l2hint,
    create_l2_evict_first_policy,
    cvt_bf16x2_to_f16x2,
    cvt_bf16x2_to_f16x2_via_f32,
    f16_mma_m16n8k16_f32,
    f16x2_to_f32x2,
    fabs_f32,
    fmax_f32,
    get_ptr_as_int64,
    half2_mul,
    ld_global_nc_f32,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_shared_f32,
    ld_shared_i32_relaxed,
    ld_shared_u32,
    ld_shared_u8,
    ld_shared_v2_u32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x4_b16,
    pack_f32x2_to_bfloat2_rn,
    pack_f32x2_to_f16x2,
    packed_dequant_trellis_mul1_k4_bw_aw_to_half2x4,
    shared_ptr_to_u32,
    st_global_f32,
    st_global_u32,
    st_global_v2_u32,
    st_global_v2_u32_l2hint,
    st_global_v4_u32,
    st_global_v4_u32_l2hint,
    st_shared_f32,
    st_shared_i32,
    st_shared_v4_u32,
    trellis_align_stream_u32x2,
    trellis_k2p5_windows_u32x2,
)
from b12x._lib.smem import check_mbarriers_clear_of_data
from b12x.gemm.trellis_linear._fitq import (
    FITQ_SYAV_MASK,
    FITQ_SYAV_ZERO_POINT,
    FITQ_T2,
    FITQ_T3,
    FITQ_T6,
    _half_const,
    fitq_lane_decode_consts,
    fitq_lane_words,
    fitq_q_lane_consts,
    fitq_q_lane_words,
    FITQ_A16_CODES,
    fitq_a16_codes,
    fitq_q_codes_to_half2x4,
    fitq_q_to_codes,
    fitq_split_to_half2x4_hoisted,
    fitq_split_to_s8x4x2_hoisted,
    fitq_syav_lane_keys,
    fitq_syav_lane_layout,
    fitq_syav_windows,
    fitq_syav_windows_to_half2x4,
    fitq_syav_windows_to_half2x4_interleaved,
)
from b12x.moe._shared.trellis_codebooks import FITQ_T2P5_BITS, MUL1_K2P5_BITS, trellis_tile_bytes, trellis_tile_u32
from b12x.moe._shared.kernels.activations import (
    SITU_DEFAULT_BETA,
    SITU_DEFAULT_LINEAR_BETA,
)
from b12x.moe._shared.kernels.trellis_ring import trellis256_lane_geom_bits

from .k4_mul1_policy import resolve_k4_mul1_ws_policy
from .kernel import _SQG_XOR_CHEB_T12_LUT_ENTRIES, _lane_bit_sign_f32, _ld_global_nc_v2_u32_pred
from .ws_a8 import (
    A8_MAGIC_BITS,
    A8_W_SCALE,
    a8_inv127,
    a8_rescale,
    dp4a_s8_ones,
    f16x2_pair_to_s8x4,
    f32x4_to_s8x4,
    imma_m16n8k32_s8,
    prmt_b32,
    st_shared_v2_u32_a8,
)
from .mixed_trellis import (
    W4A16MixedTrellisKernel,
)

_PRODUCER_WARPS = 4
_PRODUCER_THREADS = 32 * _PRODUCER_WARPS
# setmaxnreg split for the 384-thread layout (two consumer warpgroups):
# 128 * 88 + 256 * 208 = 64512 <= 65536 registers.
_PRODUCER_REGS = 88
_CONSUMER_REGS = 208
_MAX_BC_STAGES = 8
_TILE_STAGES = 4
_TILE_HEADER_WORDS = 8
_BARRIER_BYTES = 8
# Dynamically claimed tiles in flight per CTA (weight, input-row and block
# cursors lag the claiming cursor by at most a few tiles).
_CLAIM_SLOTS = 16


# --------------------------------------------------------------------------
# mbarrier primitives on 32-bit shared addresses
# --------------------------------------------------------------------------


@dsl_user_op
def _warp_absmax_nonnegative(value, *, loc=None, ip=None):
    """One full warp owns a K128 block. Finite magnitudes sort by unsigned IEEE bits."""
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Float32(value).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 v; mov.b32 v, $1; redux.sync.max.u32 v, v, 0xffffffff; mov.b32 $0, v; }",
            "=f,f",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fitq_syav_win_to_half2x2(x: Uint32, k: Uint32, *, loc=None, ip=None):
    """One SyAv step as two exact FP16 pairs of ``q - 128`` (7 PTX insts)."""
    lines = [
        "{ .reg .b32 r1, m, r, p, kexp, kneg;",
        "mov.b32 kexp, 0x64646464;",
        f"mov.b32 kneg, {_half_const(128):#x};",
        "mul.lo.u32 r1, $2, $3;",
        f"and.b32 m, r1, {FITQ_SYAV_MASK:#x};",
        "mad.lo.u32 r, m, 17, r1;",
        "prmt.b32 p, r, kexp, 0x4140;",
        "add.rn.f16x2 $0, p, kneg;",
        "prmt.b32 p, r, kexp, 0x4342;",
        "add.rn.f16x2 $1, p, kneg;",
        "}",
    ]
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(x).ir_value(loc=loc, ip=ip), Uint32(k).ir_value(loc=loc, ip=ip)],
        "\n".join(lines),
        "=&r,=&r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _mbar_init(addr: Int32, count: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Int32(count).ir_value(loc=loc, ip=ip)],
        "mbarrier.init.shared::cta.b64 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fence_mbar_init(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "fence.mbarrier_init.release.cluster;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbar_arrive(addr: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "mbarrier.arrive.shared::cta.b64 _, [$0];",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fence_proxy_async_shared_cta(*, loc=None, ip=None):
    """Order prior generic-proxy SMEM reads before producer TMA refills on ``bar_bc_empty``."""
    llvm.inline_asm(
        None,
        [],
        "fence.proxy.async.shared::cta;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbar_arrive_expect_tx(addr: Int32, nbytes: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Int32(nbytes).ir_value(loc=loc, ip=ip)],
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbar_wait(addr: Int32, parity: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Int32(parity).ir_value(loc=loc, ip=ip)],
        "{ .reg .pred p; WS_WAIT: "
        "mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1; "
        "@!p bra WS_WAIT; }",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_mbar_arrive_noinc(addr: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [$0];",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _atom_add_relaxed_gpu(addr: Int64, value: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
            "atom.relaxed.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _atom_add_acq_rel_gpu(addr: Int64, value: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_relaxed_gpu_u32(addr: Int64, value: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
        "st.relaxed.gpu.global.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _producer_bar_sync(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        f"bar.sync 1, {_PRODUCER_THREADS};",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _consumer_bar_sync(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "bar.sync 2, 256;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _consumer_bar_sync_128(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "bar.sync 2, 128;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _consumer_bar_sync_192(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "bar.sync 2, 192;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_u32_pred(smem_addr: Int32, gmem_addr: Int64, pred: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            Int32(pred).ir_value(loc=loc, ip=ip),
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred p; setp.ne.b32 p, $0, 0; @p cp.async.ca.shared.global [$1], [$2], 4; }",
        "r,r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _e4m3x4_scaled_to_f16x4(packed: Uint32, scale_bits: Uint32, *, loc=None, ip=None):
    """Four E4M3 bytes times an FP32 scale, each product rounded once to FP16:
    fp16(float(e4m3) * scale) as two f16x2 (bytes 0-1, 2-3). E4M3 -> f16 -> f32
    is exact and mul.rn is the wire decoder's __fmul_rn, so this equals
    fp16(bf16(product)) for every product a BF16 can hold exactly."""
    res = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [Uint32(packed).ir_value(loc=loc, ip=ip), Uint32(scale_bits).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b16 b01, b23, l0, l1, l2, l3;
            .reg .b32 hi32, h01, h23;
            .reg .f32 sc, f0, f1, f2, f3;
            mov.b32 sc, $3;
            cvt.u16.u32 b01, $2;
            shr.b32 hi32, $2, 16;
            cvt.u16.u32 b23, hi32;
            cvt.rn.f16x2.e4m3x2 h01, b01;
            cvt.rn.f16x2.e4m3x2 h23, b23;
            mov.b32 {l0, l1}, h01;
            mov.b32 {l2, l3}, h23;
            cvt.f32.f16 f0, l0;
            cvt.f32.f16 f1, l1;
            cvt.f32.f16 f2, l2;
            cvt.f32.f16 f3, l3;
            mul.rn.f32 f0, f0, sc;
            mul.rn.f32 f1, f1, sc;
            mul.rn.f32 f2, f2, sc;
            mul.rn.f32 f3, f3, sc;
            cvt.rn.f16x2.f32 $0, f1, f0;
            cvt.rn.f16x2.f32 $1, f3, f2;
        }
        """,
        "=r,=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


def ws_prerotate_default(wire: bool, activations: str, capability=None) -> bool:
    """Whether BF16 A16 warp-specialized FC1 hoists its input rotation.

    The hoist writes route-major rotated gate and up rows once, ahead of FC1;
    in-tile rotation has the FC1 producers rotate each staged block. Both are
    bit-identical. The choice follows the compile target's hardware class,
    because the hoist's extra route x hidden round trip is cheap against SM120
    GDDR7 and expensive against GB10 LPDDR5X. Same-session interleaved
    medians, every arm byte-exact against a WS oracle, synthetic weights,
    random top-k routes, two cold layers (hoist / in-tile ratio, rows of a
    compiled m2752 unit unless stated):

    SM121 (GB10, kakapo/cassowary), in-tile faster at every cell:
      GLM compact TP6 w384 1.38-1.42 (m4096 1.43, m256 1.06-1.13);
      GLM Flash compact w384 1.37-1.48 (m256 1.06-1.13);
      Kimi K3 TP6 w512 1.31-1.53 (m256 1.05-1.10);
      GLM Flash TP2 w1024 1.12-1.22; V4 Pro TP6 w512 1.30-1.52,
      TP4 w768 1.20-1.35; Qwen TP1 w640 1.16-1.28.
    SM120 (RTX PRO 6000, 450-600 W), the hoist faster or tied:
      Kimi K3 rtx-tp2 w1536 in-tile 0.95-0.97 (m256 0.95-0.96);
      GLM rtx-tp1 w2048 0.95; GLM rtx-tp2 w1024 0.98-0.99;
      GLM Flash rtx-tp1 w2048 0.94-0.96, rtx-tp2 w1024 0.97-0.99.
    """
    if wire or activations != "a16":
        return False
    if capability is None:
        import torch
        capability = tuple(torch.cuda.get_device_capability())
    return tuple(capability) != (12, 1)


class W4A16MixedTrellisWSKernel(W4A16MixedTrellisKernel):
    """Warp-specialized two-tier mixed Trellis for packed-route prefill."""

    WS_ABI_VERSION = 15
    WS_ROT_CTAS_PER_SM = 12
    WS_ACT_CTAS_PER_SM = 8
    WS_SYAV_ZSMEM = False

    def __init__(
        self,
        *,
        driver,
        tier0,
        tier1,
        max_shared_mem: int,
        descriptor_bits: int = 9,
        input_format: str = "bf16",
        ws_tile_n: int | None = None,
        input_stages: int | None = None,
        dynamic_tiles: bool = False,
        activations: str = "a16",
        compact_weights: bool = False,
        prerotate: bool | None = None,
        row_addresses: bool = False,
        fc2_dtype: str = "fp16",
    ):
        super().__init__(driver=driver, tier0=tier0, tier1=tier1,
                         descriptor_bits=descriptor_bits, compact_weights=compact_weights)
        d = driver
        if activations not in ("a16", "a8"):
            raise ValueError(f"unsupported EXL3 activations {activations!r}")
        if input_format not in ("bf16", "e4m3_k32"):
            raise ValueError(f"unsupported warp-specialized input format {input_format!r}")
        # E4M3 K32 wire rows ([M, H] E4M3 then [M, H/32] UE8M0 per row): the
        # producers stage the raw bytes in the A slot and widen them to the
        # FP16 the BF16 path gets from decode-then-convert (same values).
        self.ws_wire = input_format == "e4m3_k32"
        if row_addresses and (activations != "a16" or prerotate):
            raise ValueError("row-address WS requires A16 and in-tile input rotation")
        self.row_addresses = bool(row_addresses)
        # Hoisted token-major FC1 input rotation (one launch ahead of FC1)
        # versus in-tile rotation by the FC1 producers. Bit-identical; None
        # resolves the measured hardware-class default (`ws_prerotate_default`).
        # A8 hoists too for gated MUL1 experts (INT8 rows and K128 scales, the
        # FC2 input format); FITQ A8 has its own kernels.
        if prerotate and (
            self.ws_wire
            or activations != "a16"
            and (bool(d.fc1.fitq) or not d.activation_is_gated)
        ):
            raise ValueError(
                "hoisted WS prerotation needs BF16 input rows and A16 activations "
                "(or A8 with gated non-FITQ experts)"
            )
        self.ws_prerotate = (ws_prerotate_default(self.ws_wire, activations)
                             if prerotate is None else bool(prerotate))
        if self.row_addresses:
            self.ws_prerotate = False
        if ws_tile_n is None:
            ws_tile_n = (int(d.fc1.tile_n), int(d.fc1.tile_n))
        tile_fc1, tile_fc2 = (int(v) for v in ws_tile_n)
        block = int(d.moe_block_size)
        # Uniform A16 t4 shares Q rotation and activation policy, but still
        # uses t4's native fragment decoder and its static output unit.
        self.ws_flat_t4 = bool(d.fc1.fitq and tier0.trellis_bits == tier1.trellis_bits == 4)
        ws_policy = resolve_k4_mul1_ws_policy(
            hidden_size=int(self.hidden_size),
            intermediate_size=int(self.intermediate_size),
            top_k=int(d.top_k),
            tier0_bits=int(tier0.trellis_bits),
            tier1_bits=int(tier1.trellis_bits),
            codebook=str(d.trellis_codebook),
            activation=str(d.activation),
            has_swiglu_limit=bool(getattr(d, "has_swiglu_limit", False)),
            compact_weights=bool(compact_weights),
            row_addresses=bool(self.row_addresses),
            ws_wire=bool(self.ws_wire),
            activations=str(activations),
            capacity=int(d.size_m),
            block=block,
            fitq_q=bool(tier0.fc1.fitq_q or tier1.fc1.fitq_q or self.ws_flat_t4),
        )
        if prerotate is None and not self.row_addresses and ws_policy.override_prerotate is not None:
            self.ws_prerotate = bool(ws_policy.override_prerotate)
        is_ernie55f_sm120 = ws_policy.is_ernie_sm120
        is_ernie55f_sm121 = ws_policy.is_ernie_sm121
        self.ws_policy_profile = ws_policy.profile_id
        self.ws_gather_scales = (
            self.ws_policy_profile in ("fitq_syav_sm120", "fitq_k46_large_sm120")
            and int(d.size_m) >= 1024 and block == 64
            and (int(self.hidden_size), int(self.intermediate_size), int(d.top_k))
            in ((2048, 512, 8), (2048, 1536, 4))
        )
        # Dynamic tile claims (a global counter in the zero-initialized
        # workspace, reset by the last CTA): the route blocks of one expert
        # start together, so the follower's weight reads hit L2 instead of
        # streaming the expert's slice from DRAM again. Bit-identical (every
        # tile still runs its whole K in one CTA).
        self.ws_dynamic = (
            bool(dynamic_tiles)
            or ws_policy.force_dynamic_tiles
            or "dyn" in os.environ.get("B12X_WS_EXP", "").split(",")
        )
        self.ws_wire_row = int(self.hidden_size) + int(self.hidden_size) // 32
        if d.direct_topk_routes:
            raise ValueError("warp-specialized mixed Trellis requires packed routes")
        if d.broadcast_suh or d.coupled_hadamard or d.rotation_input_dtype != "bf16":
            raise ValueError(
                "warp-specialized mixed Trellis requires per-expert SUH, "
                "H128 rotation and BF16 input rows"
            )
        if d.sqg_xor_cheb_t12_smem:
            raise ValueError("warp-specialized mixed Trellis reads the T12 table from global memory")
        if block not in (16, 32, 64):
            raise ValueError("warp-specialized mixed Trellis needs 16, 32 or 64-row route blocks")
        if int(d.fc2.moe_block_size) != block or int(d.fc2.schedule_route_block_factor) != 1:
            raise ValueError("warp-specialized FC2 shares the FC1 route block")
        if int(d.fc2.tile_n) != int(d.fc1.tile_n):
            raise ValueError("warp-specialized mixed Trellis needs equal FC1/FC2 N tiles")
        # ws_tile_n = (FC1, FC2) overrides the cooperative tile width (whose
        # GEMM config only knows equal 128/256-thread tiles). FC1 and FC2 are
        # separate launches, so their N tiles may differ: widths that are odd
        # multiples of 128 (GLM TP6 width 384) take 192-wide FC1 tiles (six
        # consumer warps instead of 128-wide tiles' four) and 256-wide FC2.
        if ws_policy.widen_fc1_from_128_to_256 and (tile_fc1, tile_fc2) == (128, 256):
            tile_fc1 = 256
        if (
            ws_policy.widen_fc2_from_128_to_256
            and tile_fc2 == 128
            and int(self.hidden_size) % 256 == 0
        ):
            tile_fc2 = 256
        if (
            ws_policy.widen_fc1_from_128_to_192
            and tile_fc1 == 128
            and not compact_weights
            and int(self.intermediate_size) % 192 == 0
        ):
            tile_fc1 = 192
        if compact_weights and (tile_fc1 not in (128, 192) or activations != "a16"):
            raise ValueError("compact WS requires 128/192-wide FC1 N tiles and A16 activations")
        if tile_fc1 not in (128, 192, 256) or tile_fc2 not in (128, 192, 256):
            raise ValueError("warp-specialized mixed Trellis needs 128/192/256-wide N tiles")
        if int(d.fc1.tile_k) != 64 or int(d.fc2.tile_k) != 64:
            # The accumulation chains reproduce the cooperative K64 tile's
            # two K-split warp rows.
            raise ValueError("warp-specialized mixed Trellis reproduces K64 tiles only")
        for moe in (tier0, tier1):
            if moe.fc1.weight_layout_trellis256_pair or moe.fc2.weight_layout_trellis256_pair:
                raise ValueError("warp-specialized mixed Trellis does not decode QSRT pairs")
            if not moe.fc1.weight_layout_trellis256_proj:
                raise ValueError("warp-specialized FC1 requires projection-major W13")
        hidden = int(self.hidden_size)
        inter = int(self.intermediate_size)
        if hidden % 128 or inter % 128:
            raise ValueError("warp-specialized mixed Trellis needs H128-aligned K")
        if (inter < tile_fc1 if compact_weights else inter % tile_fc1) or hidden % tile_fc2:
            raise ValueError("gate/up halves and FC2 must hold whole N tiles")
        self.ws_block_m = block
        self.ws_m = block
        self.ws_mb = block // 16
        self.ws_sub_shift = 0
        self.ws_jj = 2
        self.ernie_sm120 = is_ernie55f_sm120
        self.ernie_sm121 = is_ernie55f_sm121
        self.ernie_pipe = bool(ws_policy.use_k4_pipe)
        # MC-FITQ: tile headers carry the address of the tile's FP32 row
        # scales (header words 5..6, unused without compact weights) and the
        # stores scale each column before the FP16 rounding.
        self.ws_fitq = bool(d.fc1.fitq)
        if self.ws_fitq and (compact_weights or self.ernie_pipe):
            raise ValueError("fitq warp-specialized prefill runs over resident weights")
        if self.ws_fitq and FITQ_T2P5_BITS in (int(tier0.trellis_bits), int(tier1.trellis_bits)):
            raise ValueError("fitq t2p5 (key 25) runs on the cooperative mixed Trellis kernel only")
        # MUL1 half-rate K=2.5 (key 25): 80-byte tiles, decoded in the consumers
        # like the integer rates (two ring words per lane).
        self.ws_k2p5 = not self.ws_fitq and MUL1_K2P5_BITS in (
            int(tier0.trellis_bits), int(tier1.trellis_bits))
        if self.ws_k2p5 and (str(d.trellis_codebook) != "mul1" or compact_weights or self.row_addresses):
            raise ValueError(
                "half-rate K2.5 (key 25) warp-specialized prefill is MUL1 over resident weights")
        # FITQ SyAv (t2/t3) tiers at block >= 64: producer warps compute exact per-chain
        # zero-point MMAs into a 2-stage SMEM ring (eliminating consumer ZP MMAs and
        # S128 register spills on both SM120 and SM121). At block <= 32, active <= 2 fits
        # consumer zacc with zero spills and avoids producer-side bar_a_full stalls on BW-bound shapes.
        # Q code tiers (fitq_q2k2 ...) have SyAv's tile sizes and take its ring
        # layout and policies (ws_syav), with the split-trellis Q decode in the
        # pipelined consumer and no zero point anywhere (ws_syav_t0/t1 stay off).
        self.ws_q = any(bool(moe.fc1.fitq_q) for moe in (tier0, tier1))
        if self.ws_q and not all(
            moe.fc1.fitq_q or moe.fc1.fitq_code == "fitq_t4" for moe in (tier0, tier1)
        ):
            raise ValueError("a FITQ Q tier requires another Q tier or t4")
        if self.ws_q and (activations != "a16" or self.row_addresses or self.ws_wire):
            raise ValueError("fitq Q codes run the A16 warp-specialized kernel over BF16 rows only")
        self.ws_q = self.ws_q or self.ws_flat_t4
        # Flat launches can overlap. K4.5/K5 cannot always fit the fused
        # gate tile, so all widths join before a separate activation.
        separate_act = self.ws_q and (
            tier0.fc1.fitq_code == tier1.fc1.fitq_code
            or any(moe.trellis_bits not in (2, 3) for moe in (tier0, tier1))
        )
        # Keep one packed scale per lane live across the mixed K loop.
        if separate_act and tier0.fc1.fitq_code != tier1.fc1.fitq_code:
            self.ws_gather_scales = True
        self.ws_syav = self.ws_q or any(bool(moe.fc1.fitq_syav) for moe in (tier0, tier1))
        self.ws_syav_t0 = bool(tier0.fc1.fitq_syav)
        self.ws_syav_t1 = bool(tier1.fc1.fitq_syav)
        if self.ws_syav and activations != "a16":
            raise ValueError("fitq SyAv INT8 prefill runs on the fused FITQ WS A8 kernel")
        self.ws_syav_zsmem = bool(self.ws_syav and activations == "a16" and self.WS_SYAV_ZSMEM)
        from .fitq_ws_a8 import _resolve_target_cc as _ws_syav_target_cc

        self.ws_syav_prod_zp = bool(
            self.ws_syav
            and not self.ws_q
            and activations == "a16"
            and not self.ws_syav_zsmem
            and (
                (block >= 64 and _ws_syav_target_cc() == (12, 0))
                if ws_policy.syav_prod_zp is None
                else ws_policy.syav_prod_zp
            )
        )
        self.ws_zp_slot = (2 * block * 4) if self.ws_syav_prod_zp else 0
        self.ws_zp_slot_default = self.ws_zp_slot
        self.ws_bidir_claim = bool(
            ws_policy.bidir_claim and self.ws_dynamic and not compact_weights
        )
        self.ws_stream_store = bool(ws_policy.stream_store and int(d.size_m) >= 1024)
        self.ws_stream_store_fc1 = (
            bool(ws_policy.stream_store_fc1)
            if (self.ws_syav and ws_policy.stream_store_fc1 is not None)
            else self.ws_stream_store
        )
        self.ws_stream_store_fc2 = (
            bool(ws_policy.stream_store_fc2)
            if (self.ws_syav and ws_policy.stream_store_fc2 is not None)
            else self.ws_stream_store
        )
        self.ws_syav_gate_pad = bool(self.ws_syav and ws_policy.syav_gate_pad)
        self.ws_gate_row_bytes = tile_fc1 * 2 + (64 if self.ws_syav_gate_pad else 0)
        self.ws_up_tmp_rows = 4
        self.ws_up_tmp_bufs = 1
        if ws_policy.fused_fc1_act and not self.ws_bidir_claim:
            raise ValueError("warp-specialized fused_fc1_act requires ws_bidir_claim")
        want_fused_fc1_act = bool(
            ws_policy.fused_fc1_act
            and not separate_act
            and self.ws_bidir_claim
            and not compact_weights
            and activations != "a8"
            and (tile_fc1 == 256 if is_ernie55f_sm121 else tile_fc1 in (128, 256))
            and (block in (32, 64) if self.ws_syav else block == 64)
            and int(self.intermediate_size) % tile_fc1 == 0
            and str(d.activation).strip().lower() in ("situ", "silu", "silu_post_clamp")
        )
        # Astra's 32x384 A8 FC1 tile (duel #935, d2fff77e): a 32-row half of a
        # route block spans 384 columns on twelve 32-column consumer warps, so
        # width 384 rotates once a projection. FC2 keeps whole 64-row blocks.
        self.ws_wide_a8 = bool(ws_policy.a8_fc1_32x384 and not self.ws_prerotate)
        self.ws_claim_state_words = 2 if self.ws_bidir_claim or self.ws_wide_a8 else 0
        self.ws_tiles = (tile_fc1, tile_fc2)
        self.ws_bits = (int(tier0.trellis_bits), int(tier1.trellis_bits))
        self.ws_codes = (tier0.fc1.fitq_code, tier1.fc1.fitq_code)  # None for other codebooks
        self.ws_native_stride = self.ws_k2p5 or any(code in FITQ_A16_CODES for code in self.ws_codes)
        # Integer-rate SyAv subclasses still consume this field in phase selection.
        self.ws_max_bits = max(self.ws_bits)
        # Bytes of the widest tier's 16x16 tile (32 * K; 80 for K2.5).
        self.ws_max_tile_bytes = max(trellis_tile_bytes(b) for b in self.ws_bits)
        # Shared layout (bytes): A ring (block rows x 128 K, rows at 256-byte
        # stride), compressed-weight ring (four K16 rows x N at the widest
        # tier), tile-metadata ring, mbarriers.
        self.ws_a_slot = block * 256
        self.ws_bc_slot = 4 * (max(self.ws_tiles) // 16) * self.ws_max_tile_bytes
        self.ws_tile_slot = 4 * (_TILE_HEADER_WORDS + block)
        self.ws_a_slot_default = self.ws_a_slot
        self.ws_bc_slot_default = self.ws_bc_slot
        self.ws_tile_slot_default = self.ws_tile_slot
        self.ws_a8 = activations == "a8"
        # Tile headers carry the tile's K for the A8 consumers: a constant
        # three-block K loop (width 384) unrolls into register spills.
        self.ws_a8_header_k = bool(
            ws_policy.a8_header_k and self.ws_a8 and not self.ws_fitq and not compact_weights
        )
        self.ws_a8_fast_inv = bool(ws_policy.a8_fast_inv and self.ws_a8 and not self.ws_fitq)
        fc2_dtype = str(fc2_dtype).lower()
        if fc2_dtype not in ("fp16", "bf16"):
            raise ValueError(f"unsupported warp-specialized fc2_dtype {fc2_dtype!r}")
        self.fc2_dtype = fc2_dtype
        self.fc2_is_bf16 = fc2_dtype == "bf16"
        if self.fc2_is_bf16 and (
            self.ws_a8
            or self.ws_fitq
            or self.driver.activation_is_gated
            or self.driver.activation != "relu2"
            or self.row_addresses
        ):
            raise ValueError(
                "warp-specialized fc2_dtype='bf16' requires A16 non-FITQ non-row-address ungated relu2"
            )
        self.ws_fitq_a8_t6 = bool(self.ws_a8 and self.ws_fitq and (FITQ_T6 in self.ws_codes))
        # FITQ A8 stores each row's per-K128 scale (+ t6 bias) in the unused bytes
        # 128..135 of the row's 256-byte A slot, preserving a_stages=3, bc_stages=4.
        self.ws_s_slot = (0 if self.ws_fitq else 4 * block) if self.ws_a8 else 0
        # Cooperative A8 FC1 rotation: the producers rotate and quantize the
        # even 8-row groups of a K128 block, the consumer warps the odd ones
        # (the producers alone took three times a consumer's K128 turn). Each
        # input stage carries the block's 128 SUH factors for the consumers.
        self.ws_a8_coop = bool(
            ws_policy.a8_coop_rotate
            and self.ws_a8
            and not self.ws_fitq
            and not self.ws_wire
            and not self.ws_prerotate
            and not self.row_addresses
            and block == 64
        )
        if self.ws_a8_coop:
            self.ws_s_slot += 256
        # Narrow A8 FC1 consumer warps: a warp owns one N16 record (16 columns)
        # instead of two, so a 192-wide tile runs twelve consumer warps, three
        # on each SM scheduler, where six left two schedulers with twice the
        # decode of the others. Half the sums a thread, so they fit the
        # register file.
        self.ws_a8_narrow = bool(
            ws_policy.a8_narrow_warps and self.ws_a8 and not self.ws_fitq
            and not self.ws_wire and not compact_weights and block == 64
        )
        # SM121 FITQ SyAv A16 (W4A16MixedTrellisSyAvWSKernel): 2-bank SMEM scratch
        # (1024 B at block=64) for 1-barrier warp-sharded ZP broadcast.
        self.ws_zsmem_bank = (2 * self.ws_mb * 16 * 4) if self.ws_syav_zsmem else 0
        zsmem_bytes = 2 * self.ws_zsmem_bank

        fixed = (
            zsmem_bytes
            + _TILE_STAGES * (self.ws_tile_slot + 2 * _BARRIER_BYTES)
            + (_TILE_STAGES * (self.ws_zp_slot + _BARRIER_BYTES) if self.ws_syav_prod_zp else 0)
            + 4 * (_CLAIM_SLOTS + self.ws_claim_state_words)
        )
        budget = int(max_shared_mem) - 1024 - fixed
        a_stages = 2
        bc_stages = 0
        # input_stages forces the input-row ring depth (weight ring >= 2).
        # GB10 gathers input rows from LPDDR at high latency: four stages cut
        # GLM 5.3 TP4 width-512 FC1 at 2752 rows 7.75 -> 6.93 ms (bit-identical).
        # B12X_WS_A_STAGES overrides it for probes.
        policy_a = int(ws_policy.input_stages or 0) if input_stages is None else 0
        forced_a = int(os.environ.get("B12X_WS_A_STAGES", "0")) or int(input_stages or 0) or policy_a
        if forced_a not in (0, 2, 3, 4, 5, 6):
            raise ValueError(f"warp-specialized input stages must be 2..6, got {forced_a}")
        a_candidates = (forced_a,) if forced_a else ((4, 3, 2) if self.ws_syav_zsmem else (3, 2))
        for candidate_a in a_candidates:
            rest = budget - candidate_a * (self.ws_a_slot + self.ws_s_slot + 3 * _BARRIER_BYTES)
            candidate_bc = (
                min(_MAX_BC_STAGES, rest // (self.ws_bc_slot + 2 * _BARRIER_BYTES))
                if rest > 0
                else 0
            )
            if candidate_bc >= 4 or ((candidate_a == 2 or forced_a) and candidate_bc >= 2):
                a_stages, bc_stages = candidate_a, candidate_bc
                break
        if bc_stages < 2:
            raise ValueError(
                "warp-specialized mixed Trellis rings exceed shared memory: "
                f"block={block} tiles={self.ws_tiles} bits={self.ws_bits}"
            )

        def _make_smem_layout(la: int, lbc: int, gate_bytes: int = 0, up_tmp_bytes: int = 0):
            a_off = 0
            bc_off = a_off + la * self.ws_a_slot
            s_off = bc_off + lbc * self.ws_bc_slot
            gate_off = s_off + la * self.ws_s_slot
            up_tmp_off = gate_off + gate_bytes
            zp_off = up_tmp_off + up_tmp_bytes
            zsmem_off = zp_off + (_TILE_STAGES * self.ws_zp_slot if self.ws_syav_prod_zp else 0)
            tile_off = zsmem_off + zsmem_bytes
            bar = tile_off + _TILE_STAGES * self.ws_tile_slot
            bar_a_raw = bar
            bar_a_full = bar_a_raw + la * _BARRIER_BYTES
            bar_a_empty = bar_a_full + la * _BARRIER_BYTES
            bar_bc_full = bar_a_empty + la * _BARRIER_BYTES
            bar_bc_empty = bar_bc_full + lbc * _BARRIER_BYTES
            bar_t_full = bar_bc_empty + lbc * _BARRIER_BYTES
            bar_t_empty = bar_t_full + _TILE_STAGES * _BARRIER_BYTES
            bar_zp_full = bar_t_empty + _TILE_STAGES * _BARRIER_BYTES
            claim_off = bar_zp_full + (_TILE_STAGES * _BARRIER_BYTES if self.ws_syav_prod_zp else 0)
            smem_bytes = claim_off + 4 * (_CLAIM_SLOTS + self.ws_claim_state_words)
            # Every data region (rings, gate/up staging, ZP ring, tile headers) precedes the
            # mbarriers and the claim slots follow them (CuteAFD #589).
            check_mbarriers_clear_of_data(
                "mixed Trellis WS", [("all", bar, claim_off)],
                [("rings + staging + tiles", 0, bar), ("claim slots", claim_off, smem_bytes)],
                total=smem_bytes,
            )
            return {
                "a_stages": la,
                "bc_stages": lbc,
                "a_off": a_off,
                "bc_off": bc_off,
                "s_off": s_off,
                "gate_off": gate_off,
                "up_tmp_off": up_tmp_off,
                "zp_off": zp_off,
                "zsmem_off": zsmem_off,
                "tile_off": tile_off,
                "bar_a_raw": bar_a_raw,
                "bar_a_full": bar_a_full,
                "bar_a_empty": bar_a_empty,
                "bar_bc_full": bar_bc_full,
                "bar_bc_empty": bar_bc_empty,
                "bar_t_full": bar_t_full,
                "bar_t_empty": bar_t_empty,
                "bar_zp_full": bar_zp_full,
                "claim_off": claim_off,
                "smem_bytes": smem_bytes,
                "shared_words": (smem_bytes + 3) // 4,
            }

        self._ws_layout_default = _make_smem_layout(a_stages, bc_stages)
        if self._ws_layout_default["smem_bytes"] > int(max_shared_mem):
            raise ValueError("warp-specialized mixed Trellis shared layout exceeds the device limit")

        self.ws_fused_fc1_act = False
        self._ws_layout_fc1_fused = None
        if want_fused_fc1_act:
            # Fuse gate + up + activation (SiTU or clamped/unclamped SiLU) + H128
            # into ws_fc1_act_kernel via an SMEM gate staging tile (64 x tile_fc1 x 2B)
            # and a 4-row up slab buffer (4 x tile_fc1 x 2B), avoiding the full fc1
            # global round-trip and separate activation kernel launch.
            fused_gate_bytes = block * self.ws_gate_row_bytes
            fused_a_stages = 2
            fused_bc_stages = 3
            if self.ws_syav_zsmem:
                fused_up_tmp_bytes = 8 * tile_fc1 * 2
                fused_a_stages = 2
                fused_bc_stages = 0
                fused_budget = int(max_shared_mem) - 1024 - fixed - fused_gate_bytes - fused_up_tmp_bytes
                for cand_a in (4, 3, 2):
                    rest = fused_budget - cand_a * (self.ws_a_slot + self.ws_s_slot + 3 * _BARRIER_BYTES)
                    cand_bc = (
                        min(_MAX_BC_STAGES, rest // (self.ws_bc_slot + 2 * _BARRIER_BYTES))
                        if rest > 0
                        else 0
                    )
                    if cand_bc >= 4 or (cand_a == 2 and cand_bc >= 2):
                        fused_a_stages, fused_bc_stages = cand_a, cand_bc
                        break
                if fused_bc_stages >= 2:
                    fused_layout = _make_smem_layout(
                        fused_a_stages,
                        fused_bc_stages,
                        gate_bytes=fused_gate_bytes,
                        up_tmp_bytes=fused_up_tmp_bytes,
                    )
                    if fused_layout["smem_bytes"] + 1024 <= int(max_shared_mem):
                        self.ws_fused_fc1_act = True
                        self._ws_layout_fc1_fused = fused_layout
            elif self.ws_syav:
                # SyAv bc_slot is <= 6 KB (half of K6): fit deeper rings in fused FC1.
                # Preserve bc_stages >= 4 on K3 and >= 5 on K2 before enabling wide/ping-pong up_tmp.
                if block == 32:
                    fused_a_stages = 3
                    cand_bcs = (8, 7, 6, 5, 4)
                    up_cands = (
                        ((8, 2), (8, 1), (4, 1))
                        if (self.ws_syav_gate_pad and tile_fc1 == 256)
                        else ((4, 1),)
                    )
                    # Keep full bc_stages=8 at block==32 (don't trade K3 ring depth 8->6 for 2-buf up_tmp).
                    min_bc_wide = 8
                else:
                    cand_bcs = (6, 5, 4, 3)
                    up_cands = (
                        ((8, 1), (4, 1))
                        if (self.ws_syav_gate_pad and tile_fc1 == 256)
                        else ((4, 1),)
                    )
                    min_bc_wide = 5
                found_bc = 0
                for u_rows, u_bufs in up_cands:
                    cand_up_bytes = u_bufs * u_rows * self.ws_gate_row_bytes
                    min_req = min_bc_wide if (u_rows > 4 or u_bufs > 1) else 3
                    for cand_bc in cand_bcs:
                        if cand_bc < min_req:
                            break
                        cand_layout = _make_smem_layout(
                            fused_a_stages,
                            cand_bc,
                            gate_bytes=fused_gate_bytes,
                            up_tmp_bytes=cand_up_bytes,
                        )
                        if cand_layout["smem_bytes"] + 1024 <= int(max_shared_mem):
                            self.ws_up_tmp_rows = u_rows
                            self.ws_up_tmp_bufs = u_bufs
                            found_bc = cand_bc
                            break
                    if found_bc > 0:
                        break
                fused_up_tmp_bytes = self.ws_up_tmp_bufs * self.ws_up_tmp_rows * self.ws_gate_row_bytes
                if found_bc > 0:
                    fused_bc_stages = found_bc
                fused_layout = _make_smem_layout(
                    fused_a_stages,
                    fused_bc_stages,
                    gate_bytes=fused_gate_bytes,
                    up_tmp_bytes=fused_up_tmp_bytes,
                )
                if fused_layout["smem_bytes"] + 1024 <= int(max_shared_mem):
                    self.ws_fused_fc1_act = True
                    self._ws_layout_fc1_fused = fused_layout
            else:
                fused_up_tmp_bytes = self.ws_up_tmp_bufs * self.ws_up_tmp_rows * self.ws_gate_row_bytes
                if tile_fc1 == 128:
                    cand_layout = _make_smem_layout(
                        2, 4, gate_bytes=fused_gate_bytes, up_tmp_bytes=fused_up_tmp_bytes
                    )
                    if cand_layout["smem_bytes"] + 1024 <= int(max_shared_mem):
                        fused_bc_stages = 4
                fused_layout = _make_smem_layout(
                    fused_a_stages,
                    fused_bc_stages,
                    gate_bytes=fused_gate_bytes,
                    up_tmp_bytes=fused_up_tmp_bytes,
                )
                if fused_layout["smem_bytes"] + 1024 <= int(max_shared_mem):
                    self.ws_fused_fc1_act = True
                    self._ws_layout_fc1_fused = fused_layout
        assert not self.ws_fused_fc1_act or self.ws_bidir_claim

        self.ws_syav_fc1_32x512 = bool(
            self.ws_syav
            and not separate_act  # t4 consumes two N16 fragments per warp
            and ws_policy.syav_fc1_32x512
            and self.ws_bidir_claim
            and not self.ws_fused_fc1_act
            and not self.ws_a8
            and not self.ws_prerotate
            and not self.ws_wire
            and not compact_weights
            and block == 64
            and tile_fc1 == 256
            and int(self.intermediate_size) % 512 == 0
        )
        self._ws_layout_fc1_32x512 = None
        if self.ws_syav_fc1_32x512:
            a_slot_32 = 32 * 256
            bc_slot_512 = 4 * (512 // 16) * self.ws_max_tile_bytes
            tile_slot_32 = 4 * (_TILE_HEADER_WORDS + 32)
            zp_slot_32 = (2 * 32 * 4) if self.ws_syav_prod_zp else 0
            fixed_32 = (
                _TILE_STAGES * (tile_slot_32 + 2 * _BARRIER_BYTES)
                + (_TILE_STAGES * (zp_slot_32 + _BARRIER_BYTES) if self.ws_syav_prod_zp else 0)
                + 4 * (_CLAIM_SLOTS + self.ws_claim_state_words)
            )
            budget_32 = int(max_shared_mem) - 1024 - fixed_32
            la_32, lbc_32 = 2, 0
            for cand_a in (3, 2):
                rest_32 = budget_32 - cand_a * (a_slot_32 + 3 * _BARRIER_BYTES)
                cand_bc = (
                    min(_MAX_BC_STAGES, rest_32 // (bc_slot_512 + 2 * _BARRIER_BYTES))
                    if rest_32 > 0
                    else 0
                )
                if cand_bc >= 4 or (cand_a == 2 and cand_bc >= 2):
                    la_32, lbc_32 = cand_a, cand_bc
                    break
            if lbc_32 >= 2:
                a_off_32 = 0
                bc_off_32 = a_off_32 + la_32 * a_slot_32
                zp_off_32 = bc_off_32 + lbc_32 * bc_slot_512
                tile_off_32 = zp_off_32 + (_TILE_STAGES * zp_slot_32 if self.ws_syav_prod_zp else 0)
                bar_32 = tile_off_32 + _TILE_STAGES * tile_slot_32
                bar_a_raw_32 = bar_32
                bar_a_full_32 = bar_a_raw_32 + la_32 * _BARRIER_BYTES
                bar_a_empty_32 = bar_a_full_32 + la_32 * _BARRIER_BYTES
                bar_bc_full_32 = bar_a_empty_32 + la_32 * _BARRIER_BYTES
                bar_bc_empty_32 = bar_bc_full_32 + lbc_32 * _BARRIER_BYTES
                bar_t_full_32 = bar_bc_empty_32 + lbc_32 * _BARRIER_BYTES
                bar_t_empty_32 = bar_t_full_32 + _TILE_STAGES * _BARRIER_BYTES
                bar_zp_full_32 = bar_t_empty_32 + _TILE_STAGES * _BARRIER_BYTES
                claim_off_32 = bar_zp_full_32 + (
                    _TILE_STAGES * _BARRIER_BYTES if self.ws_syav_prod_zp else 0
                )
                smem_bytes_32 = claim_off_32 + 4 * (_CLAIM_SLOTS + self.ws_claim_state_words)
                check_mbarriers_clear_of_data(
                    "mixed Trellis WS 32x512",
                    [("all", bar_32, claim_off_32)],
                    [("rings + tiles", 0, bar_32), ("claim slots", claim_off_32, smem_bytes_32)],
                    total=smem_bytes_32,
                )
                self._ws_layout_fc1_32x512 = {
                    "a_stages": la_32,
                    "bc_stages": lbc_32,
                    "a_off": a_off_32,
                    "bc_off": bc_off_32,
                    "s_off": zp_off_32,
                    "gate_off": zp_off_32,
                    "up_tmp_off": zp_off_32,
                    "zp_off": zp_off_32,
                    "zsmem_off": zp_off_32,
                    "tile_off": tile_off_32,
                    "bar_a_raw": bar_a_raw_32,
                    "bar_a_full": bar_a_full_32,
                    "bar_a_empty": bar_a_empty_32,
                    "bar_bc_full": bar_bc_full_32,
                    "bar_bc_empty": bar_bc_empty_32,
                    "bar_t_full": bar_t_full_32,
                    "bar_t_empty": bar_t_empty_32,
                    "bar_zp_full": bar_zp_full_32,
                    "claim_off": claim_off_32,
                    "smem_bytes": smem_bytes_32,
                    "shared_words": (smem_bytes_32 + 3) // 4,
                }
            else:
                self.ws_syav_fc1_32x512 = False

        self._wide_layout = None
        if self.ws_wide_a8:
            if not self.ws_a8_coop or self.ws_a8_narrow:
                raise ValueError("the 32x384 A8 FC1 tile needs cooperative rotation and 32-column warps")
            self.ws_tiles = (384, tile_fc2)
            self.ws_a_slot = 32 * 256
            self.ws_bc_slot = 4 * 24 * self.ws_max_tile_bytes
            self._wide_layout = _make_smem_layout(4, 6)
            if self._wide_layout["smem_bytes"] > int(max_shared_mem):
                raise ValueError("V4.1 A8 32x384 exceeds shared memory")
        self._ws_set_phase(True)
        self.blocks_per_sm = 1
        max_smem = self._ws_layout_default["smem_bytes"]
        if self._ws_layout_fc1_fused is not None:
            max_smem = max(max_smem, self._ws_layout_fc1_fused["smem_bytes"])
        if self._ws_layout_fc1_32x512 is not None:
            max_smem = max(max_smem, self._ws_layout_fc1_32x512["smem_bytes"])
        if self._wide_layout is not None:
            max_smem = max(max_smem, self._wide_layout["smem_bytes"])
        self._ws_max_smem_bytes = max_smem
        self._ws_max_shared_words = (max_smem + 3) // 4
        self.ws_smem_bytes = self._ws_max_smem_bytes
        self.shared_words = self._ws_max_shared_words
        self.ws_rot_ctas_per_sm = int(self.WS_ROT_CTAS_PER_SM)
        self.ws_act_ctas_per_sm = (
            int(ws_policy.act_ctas_per_sm_small_block)
            if (ws_policy.act_ctas_per_sm_small_block is not None and block <= 32)
            else int(self.WS_ACT_CTAS_PER_SM)
        )

        # Timing probes only (wrong numerics): nodecode, nomma, norot; a_l2
        # (every input row is row 0), w_l2 (every tile streams the first
        # tile's weights), nostore (no output stores).

        self.ws_exp = frozenset(filter(None, os.environ.get("B12X_WS_EXP", "").split(",")))

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        key = (
            "w4a16_mixed_trellis_ws",
            self.WS_ABI_VERSION,
            super().__cache_key__,
            self._ws_layout_default["a_stages"],
            self._ws_layout_default["bc_stages"],
            tuple(sorted(self.ws_exp)),
            self.ws_wire,
            self.ws_tiles,
            self.ws_dynamic,
            self.ws_a8,
            self.ws_prerotate,
            self.ws_rot_ctas_per_sm,
            self.ws_act_ctas_per_sm,
        )
        if self.ws_gather_scales:
            key += (("gather_scales_v1",),)
        if self.ws_a8 and self.ws_prerotate:
            key += (("a8_warp_amax_v1",),)
        if self.ws_a8_header_k:
            key += (("a8_header_k",),)
        if self.ws_a8_fast_inv:
            key += (("a8_fast_inv",),)
        if self.ws_a8_coop:
            key += (("a8_coop_rotate",),)
        if self.ws_a8_narrow:
            key += (("a8_narrow_warps",),)
        if self.ws_wide_a8:
            key += (("a8_fc1_32x384",),)
        if self.ernie_sm120:
            key += (("ernie_sm120",),)
        if self.ernie_sm121:
            key += ((
                "ernie_sm121",
                self.ws_bidir_claim,
                self.ws_fused_fc1_act,
                self.ws_stream_store,
            ),)
        elif not self.ernie_sm120 and self.ws_policy_profile != "default":
            key += ((
                "k4_mul1_ws",
                self.ws_policy_profile,
                self.ernie_pipe,
                self.ws_bidir_claim,
                self.ws_fused_fc1_act,
                self.ws_stream_store,
            ),)
        if self.ws_syav_zsmem:
            key += ((
                "fitq_syav_ws_v3",
                self._ws_layout_fc1_fused["a_stages"] if self._ws_layout_fc1_fused is not None else 0,
                self._ws_layout_fc1_fused["bc_stages"] if self._ws_layout_fc1_fused is not None else 0,
            ),)
        else:
            if self.ws_syav_prod_zp:
                key += ((
                    "syav_prod_zp_v1",
                    self._ws_layout_fc1_fused["bc_stages"] if self._ws_layout_fc1_fused is not None else 0,
                ),)
            if self.ws_syav_gate_pad or self.ws_syav_fc1_32x512 or (
                self.ws_syav
                and (
                    self.ws_stream_store_fc1 != self.ws_stream_store
                    or self.ws_stream_store_fc2 != self.ws_stream_store
                )
            ):
                key += ((
                    "syav_sm120_w2_v10",
                    self.ws_syav_gate_pad,
                    self.ws_gate_row_bytes,
                    self.ws_up_tmp_rows,
                    self.ws_up_tmp_bufs,
                    self.ws_stream_store_fc1,
                    self.ws_stream_store_fc2,
                    self.ws_syav_fc1_32x512,
                ),)
        if self.row_addresses:
            key += (("row_addresses",),)
        if self.fc2_dtype != "fp16":
            key += (("fc2_dtype", self.fc2_dtype),)
        if getattr(self, "ws_q", False):
            key += (("fitq_q_ws_v1", self.tier0.fc1.fitq_code, self.tier1.fc1.fitq_code),)
        return key

    def _ws_set_phase(self, is_fc1: bool):
        """Trace-time geometry of the FC1 or FC2 launch (set before each is
        traced): N tile, consumer warps and the CTA thread layout. Producers
        start at a warpgroup boundary, so 192-wide tiles pad the consumers with
        two idle warps (setmaxnreg is per warpgroup)."""

        self.ws_cur_stream_store = self.ws_stream_store_fc1 if is_fc1 else self.ws_stream_store_fc2
        use_32x512 = is_fc1 and self.ws_syav_fc1_32x512 and self._ws_layout_fc1_32x512 is not None
        if is_fc1 and self.ws_wide_a8:
            self.ws_m = 32
            self.ws_mb = 2
            self.ws_sub_shift = 1
            self.ws_jj = 2
            self.ws_n = 384
            self.ws_n16 = 24
            self.ws_consumer_warps = 12
            self.ws_cur_coop = True
            self.ws_cur_narrow = False
            self.ws_consumer_regs = 136
            self.ws_consumer_threads = 384
            self.ws_consumer_slots = 384
            self.ws_threads = 384 + _PRODUCER_THREADS
            self.ws_setmaxnreg = True
            self.ws_a_slot = 32 * 256
            self.ws_bc_slot = 4 * 24 * self.ws_max_tile_bytes
            self.ws_tile_slot = self.ws_tile_slot_default
            self.ws_zp_slot = 0
            layout = self._wide_layout
        elif use_32x512:
            self.ws_m = 32
            self.ws_mb = 2
            self.ws_sub_shift = 1
            self.ws_jj = 4
            self.ws_n = 512
            self.ws_n16 = 32
            self.ws_consumer_warps = 8
            self.ws_cur_coop = False
            self.ws_cur_narrow = False
            self.ws_consumer_regs = _CONSUMER_REGS
            self.ws_consumer_threads = 256
            self.ws_consumer_slots = 256
            self.ws_threads = 256 + _PRODUCER_THREADS
            self.ws_setmaxnreg = True
            self.ws_a_slot = 32 * 256
            self.ws_bc_slot = 4 * 32 * self.ws_max_tile_bytes
            self.ws_tile_slot = 4 * (_TILE_HEADER_WORDS + 32)
            self.ws_zp_slot = (2 * 32 * 4) if self.ws_syav_prod_zp else 0
            layout = self._ws_layout_fc1_32x512
        else:
            tile_n = self.ws_tiles[0 if is_fc1 else 1]
            self.ws_m = self.ws_block_m
            self.ws_mb = self.ws_block_m // 16
            self.ws_sub_shift = 0
            self.ws_jj = 2
            self.ws_n = tile_n
            self.ws_n16 = tile_n // 16
            self.ws_consumer_warps = tile_n // 32
            self.ws_consumer_threads = tile_n
            self.ws_consumer_slots = 256 if tile_n == 192 else tile_n
            self.ws_threads = self.ws_consumer_slots + _PRODUCER_THREADS
            self.ws_setmaxnreg = self.ws_threads > 256
            self.ws_cur_coop = bool(self.ws_a8_coop and is_fc1)
            self.ws_cur_narrow = bool(self.ws_a8_narrow and is_fc1)
            self.ws_consumer_regs = _CONSUMER_REGS
            if self.ws_cur_narrow:
                self.ws_jj = 1
                self.ws_consumer_warps = tile_n // 16
                self.ws_consumer_threads = 2 * tile_n
                self.ws_consumer_slots = -(-self.ws_consumer_threads // 128) * 128
                self.ws_threads = self.ws_consumer_slots + _PRODUCER_THREADS
                self.ws_setmaxnreg = True
                self.ws_consumer_regs = min(
                    _CONSUMER_REGS,
                    (65536 - _PRODUCER_THREADS * _PRODUCER_REGS) // self.ws_consumer_slots // 8 * 8,
                )
            self.ws_a_slot = self.ws_a_slot_default
            self.ws_bc_slot = self.ws_bc_slot_default
            self.ws_tile_slot = self.ws_tile_slot_default
            self.ws_zp_slot = self.ws_zp_slot_default
            layout = (
                self._ws_layout_fc1_fused
                if (is_fc1 and self.ws_fused_fc1_act and self._ws_layout_fc1_fused is not None)
                else self._ws_layout_default
            )
        self.ws_a_stages = layout["a_stages"]
        self.ws_bc_stages = layout["bc_stages"]
        self.ws_a_off = layout["a_off"]
        self.ws_bc_off = layout["bc_off"]
        self.ws_s_off = layout["s_off"]
        self.ws_gate_off = layout["gate_off"]
        self.ws_up_tmp_off = layout["up_tmp_off"]
        self.ws_zp_off = layout["zp_off"]
        self.ws_zsmem_off = layout["zsmem_off"]
        self.ws_tile_off = layout["tile_off"]
        self.ws_bar_a_raw = layout["bar_a_raw"]
        self.ws_bar_a_full = layout["bar_a_full"]
        self.ws_bar_a_empty = layout["bar_a_empty"]
        self.ws_bar_bc_full = layout["bar_bc_full"]
        self.ws_bar_bc_empty = layout["bar_bc_empty"]
        self.ws_bar_t_full = layout["bar_t_full"]
        self.ws_bar_t_empty = layout["bar_t_empty"]
        self.ws_bar_zp_full = layout["bar_zp_full"]
        self.ws_claim_off = layout["claim_off"]
        self.ws_smem_bytes = layout["smem_bytes"]
        self.shared_words = layout["shared_words"]

    # ------------------------------------------------------------------
    # Host entry: same ABI as the cooperative mixed kernel.
    # ------------------------------------------------------------------

    @cute.jit
    def __call__(
        self,
        rotation_input_ptr: cute.Pointer,
        rotation_gate: cute.Tensor,
        rotation_up: cute.Tensor,
        t0_w13_ptr: cute.Pointer,
        t0_w2_ptr: cute.Pointer,
        t0_w13_scales_ptr: cute.Pointer,
        t0_w2_scales_ptr: cute.Pointer,
        t0_w13_global_ptr: cute.Pointer,
        t0_w2_global_ptr: cute.Pointer,
        t1_w13_ptr: cute.Pointer,
        t1_w2_ptr: cute.Pointer,
        t1_w13_scales_ptr: cute.Pointer,
        t1_w2_scales_ptr: cute.Pointer,
        t1_w13_global_ptr: cute.Pointer,
        t1_w2_global_ptr: cute.Pointer,
        fc1: cute.Tensor,
        activated: cute.Tensor,
        fc2: cute.Tensor,
        packed_route_indices: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map_ptr: cute.Pointer,
        global_to_combined_ptr: cute.Pointer,
        topk_weights_ptr: cute.Pointer,
        fc1_scratch: cute.Tensor,
        fc2_scratch: cute.Tensor,
        workspace: cute.Tensor,
        intermediate_rotations_ptr: cute.Pointer,
        gate_suh_ptr: cute.Pointer,
        up_suh_ptr: cute.Pointer,
        trellis_lut_ptr: cute.Pointer,
        tier0_num_experts: cutlass.Int32,
        tier1_num_experts: cutlass.Int32,
        tier0_fc2_experts: cutlass.Int32,
        tier1_fc2_experts: cutlass.Int32,
        active_m: cutlass.Int32,
        grid_x: cutlass.Int32,
        stream: cuda.CUstream,
        tier0_gate_experts: cutlass.Int32,
        tier1_gate_experts: cutlass.Int32,
        tier0_up_experts: cutlass.Int32,
        tier1_up_experts: cutlass.Int32,
        route_num_experts: cutlass.Int32,
    ):
        tier0_experts = cutlass.Int64(tier0_num_experts)
        tier1_experts = cutlass.Int64(tier1_num_experts)
        tier0_fc2 = cutlass.Int64(tier0_fc2_experts)
        tier1_fc2 = cutlass.Int64(tier1_fc2_experts)
        tier0_gate = cutlass.Int64(tier0_gate_experts)
        tier1_gate = cutlass.Int64(tier1_gate_experts)
        total_experts = tier0_experts + tier1_experts
        h16 = cutlass.Int64(self.hidden_size // 16)
        fc1_n16 = cutlass.Int64(self.driver.fc1_cols // 16)
        i16 = cutlass.Int64(self.intermediate_size // 16)
        b0 = cutlass.Int64(trellis_tile_u32(self.tier0.trellis_bits))
        b1 = cutlass.Int64(trellis_tile_u32(self.tier1.trellis_bits))

        def flat(ptr, n):
            return cute.make_tensor(ptr, layout=cute.make_layout((n,), stride=(1,)))

        # Weight extents match the cooperative kernel's views: the W13 plane
        # is sized by the gate count so the up plane starts at its end.
        if cutlass.const_expr(self.driver.activation_is_gated):
            t0_w13 = flat(t0_w13_ptr, tier0_gate * h16 * fc1_n16 * b0)
            t1_w13 = flat(t1_w13_ptr, tier1_gate * h16 * fc1_n16 * b1)
        else:
            t0_w13 = flat(t0_w13_ptr, cutlass.Int64(tier0_up_experts) * h16 * fc1_n16 * b0)
            t1_w13 = flat(t1_w13_ptr, cutlass.Int64(tier1_up_experts) * h16 * fc1_n16 * b1)
        t0_w2 = flat(t0_w2_ptr, tier0_fc2 * i16 * h16 * b0)
        t1_w2 = flat(t1_w2_ptr, tier1_fc2 * i16 * h16 * b1)
        if cutlass.const_expr(self.compact_weights):
            # Only the base pointer is used; binding validates exact compact payload lengths.
            t0_w13 = flat(t0_w13_ptr, cutlass.Int64(1))
            t1_w13 = flat(t1_w13_ptr, cutlass.Int64(1))
            t0_w2 = flat(t0_w2_ptr, cutlass.Int64(1))
            t1_w2 = flat(t1_w2_ptr, cutlass.Int64(1))
        if cutlass.const_expr(self.ws_fitq):
            # FITQ row-scale tables (see W4A16MixedTrellisKernel.__call__).
            fc1_cols = cutlass.Int64(self.driver.fc1_cols)
            if cutlass.const_expr(self.driver.activation_is_gated):
                t0_w13_global = flat(t0_w13_global_ptr, tier0_gate * fc1_cols)
                t1_w13_global = flat(t1_w13_global_ptr, tier1_gate * fc1_cols)
            else:
                t0_w13_global = flat(t0_w13_global_ptr, cutlass.Int64(tier0_up_experts) * fc1_cols)
                t1_w13_global = flat(t1_w13_global_ptr, cutlass.Int64(tier1_up_experts) * fc1_cols)
            t0_w2_global = flat(t0_w2_global_ptr, tier0_fc2 * cutlass.Int64(self.hidden_size))
            t1_w2_global = flat(t1_w2_global_ptr, tier1_fc2 * cutlass.Int64(self.hidden_size))
        else:
            t0_w13_global = flat(t0_w13_global_ptr, tier0_experts)
            t1_w13_global = flat(t1_w13_global_ptr, tier1_experts)
            t0_w2_global = flat(t0_w2_global_ptr, tier0_fc2)
            t1_w2_global = flat(t1_w2_global_ptr, tier1_fc2)
        descriptor_map = flat(
            descriptor_map_ptr,
            cutlass.Int64(self.COMPACT_DESCRIPTOR_ROWS if self.compact_weights else 3) * total_experts,
        )
        if cutlass.const_expr(self.driver.activation_is_gated):
            intermediate_rotations = flat(
                intermediate_rotations_ptr,
                total_experts * cutlass.Int64(3 * self.intermediate_size),
            )
        else:
            intermediate_rotations = flat(
                intermediate_rotations_ptr,
                total_experts * cutlass.Int64(2 * self.intermediate_size),
            )
        gate_suh = flat(gate_suh_ptr, total_experts * cutlass.Int64(self.hidden_size))
        up_suh = flat(up_suh_ptr, total_experts * cutlass.Int64(self.hidden_size))
        trellis_lut = flat(trellis_lut_ptr, cutlass.Int64(_SQG_XOR_CHEB_T12_LUT_ENTRIES))
        rotation_input = flat(
            rotation_input_ptr,
            active_m.to(cutlass.Int64)
            * cutlass.Int64(self.ws_wire_row if self.ws_wire else self.hidden_size),
        )

        if cutlass.const_expr(self.row_addresses):
            rotation_input = flat(rotation_input_ptr, active_m.to(Int64))

        if cutlass.const_expr(self.ws_prerotate):
            global_to_combined = flat(global_to_combined_ptr, route_num_experts.to(Int64))
            self.ws_rotation_kernel(
                rotation_input, rotation_gate, rotation_up, gate_suh, up_suh,
                raw_topk_ids, global_to_combined, route_num_experts,
                tier0_num_experts + tier1_num_experts, active_m,
            ).launch(
                grid=(grid_x * Int32(self.ws_rot_ctas_per_sm), 1, 1),
                block=[self.cta_threads, 1, 1],
                stream=stream,
            )
            rotation_input = rotation_gate
            gate_suh = rotation_gate
            up_suh = rotation_up
        self._ws_set_phase(True)
        # The fused FC1+activation kernel is its own entry point, so the plain FC1 kernel keeps
        # the parameter list every other target and family compiles.
        if cutlass.const_expr(self.ws_fused_fc1_act):
            self.ws_fc1_act_kernel(
                rotation_input,
                t0_w13,
                t1_w13,
                t0_w13_global,
                t1_w13_global,
                activated,
                intermediate_rotations,
                packed_route_indices,
                block_expert_ids,
                packed_route_count,
                descriptor_map,
                gate_suh,
                up_suh,
                trellis_lut,
                tier0_num_experts,
                tier1_num_experts,
                tier0_gate_experts,
                tier1_gate_experts,
                tier0_up_experts,
                tier1_up_experts,
                active_m,
                workspace,
            ).launch(
                grid=(grid_x, 1, 1),
                block=[self.ws_threads, 1, 1],
                min_blocks_per_mp=1,
                stream=stream,
            )
        else:
            self.ws_fc1_kernel(
                rotation_input,
                t0_w13,
                t1_w13,
                t0_w13_global,
                t1_w13_global,
                fc1,
                packed_route_indices,
                block_expert_ids,
                packed_route_count,
                descriptor_map,
                gate_suh,
                up_suh,
                trellis_lut,
                tier0_num_experts,
                tier1_num_experts,
                tier0_gate_experts,
                tier1_gate_experts,
                tier0_up_experts,
                tier1_up_experts,
                active_m,
                workspace,
            ).launch(
                grid=(grid_x, 1, 1),
                block=[self.ws_threads, 1, 1],
                min_blocks_per_mp=1,
                stream=stream,
            )
        if cutlass.const_expr(not self.ws_fused_fc1_act):
            self.ws_act_kernel(
                fc1,
                activated,
                intermediate_rotations,
                packed_route_indices,
                block_expert_ids,
                packed_route_count,
                descriptor_map,
                tier0_num_experts,
                tier1_num_experts,
                active_m,
            ).launch(
                grid=(grid_x * Int32(self.ws_act_ctas_per_sm), 1, 1),
                block=[self.driver.cta_threads, 1, 1],
                stream=stream,
            )
        self._ws_set_phase(False)
        self.ws_fc2_kernel(
            activated,
            t0_w2,
            t1_w2,
            t0_w2_global,
            t1_w2_global,
            fc2,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            descriptor_map,
            trellis_lut,
            tier0_num_experts,
            tier1_num_experts,
            tier0_fc2_experts,
            tier1_fc2_experts,
            active_m,
            workspace,
        ).launch(
            grid=(grid_x, 1, 1),
            block=[self.ws_threads, 1, 1],
            min_blocks_per_mp=1,
            stream=stream,
        )
        self.ws_smem_bytes = self._ws_max_smem_bytes
        self.shared_words = self._ws_max_shared_words

    # ------------------------------------------------------------------
    # Kernels
    # ------------------------------------------------------------------

    @cute.kernel
    def ws_rotation_kernel(
        self, x: cute.Tensor, gate: cute.Tensor, up: cute.Tensor,
        gate_suh: cute.Tensor, up_suh: cute.Tensor, ids: cute.Tensor,
        global_to_combined: cute.Tensor, route_num_experts: Int32,
        total_experts: Int32, active_m: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        grid, _, _ = cute.arch.grid_dim()
        if cutlass.const_expr(self.ws_a8):
            self._ws_rotation_a8(
                x, gate, up, gate_suh, up_suh, ids, global_to_combined,
                route_num_experts, total_experts, Int32(tid), Int32(cta),
                Int32(grid), active_m,
            )
        else:
            self._run_input_rotation_token_major_ws(
                x, gate, up, gate_suh, up_suh, ids, global_to_combined,
                route_num_experts, total_experts, Int32(tid), Int32(cta),
                Int32(grid), active_m,
            )

    @cute.jit
    def _ws_rotation_a8_store(self, row_base: Int64, blk: Int32, lane: Int32, v0, v1, v2, v3):
        """Quantize one rotated K128 block (a warp, four elements a lane) to
        INT8 with its absmax scale and store it as an FC2-format A8 row: the
        payload in IMMA K order, the scale in the row's trailing K128 table."""
        amax = fmax_f32(fmax_f32(fabs_f32(v0), fabs_f32(v1)), fmax_f32(fabs_f32(v2), fabs_f32(v3)))
        amax = _warp_absmax_nonnegative(amax)
        inv = cutlass.Float32(0.0)
        if cutlass.const_expr(self.ws_a8_fast_inv):
            inv = a8_inv127(amax)
        elif amax > cutlass.Float32(0.0):
            inv = cutlass.Float32(127.0) / amax
        natural = f32x4_to_s8x4(v0, v1, v2, v3, inv)
        source = (lane & Int32(-4)) | ((lane & Int32(3)) >> Int32(1))
        lo = cute.arch.shuffle_sync(natural, source)
        hi = cute.arch.shuffle_sync(natural, source + Int32(2))
        packed = prmt_b32(lo, hi, 0x5410)
        if (lane & Int32(1)) != Int32(0):
            packed = prmt_b32(lo, hi, 0x7632)
        st_global_u32(row_base + Int64(blk) * Int64(128) + Int64(lane * Int32(4)), packed)
        if lane == Int32(0):
            st_global_f32(
                row_base + Int64(self.hidden_size) + Int64(blk) * Int64(4),
                amax * cutlass.Float32(1.0 / 127.0),
            )

    @cute.jit
    def _ws_rotation_a8(
        self,
        x_input: cute.Tensor,
        a_gate: cute.Tensor,
        a_up: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        raw_topk_ids: cute.Tensor,
        global_to_combined: cute.Tensor,
        route_num_experts: Int32,
        total_experts: Int32,
        tid: Int32,
        cta: Int32,
        grid_x: Int32,
        active_m: Int32,
    ):
        """Hoisted A8 FC1 input rotation for gated experts: a warp per (token,
        K128 block) reads the block once and writes each of the token's routes'
        gate and up rows as fp32 had128(fp16(x) * suh), quantized per block."""
        lane = tid & Int32(31)
        warps_per_cta = Int32(self.cta_threads // 32)
        hidden_i64 = Int64(self.hidden_size)
        nblk = Int32(self.hidden_size // 128)
        unit = cta * warps_per_cta + (tid >> Int32(5))
        unit_stride = grid_x * warps_per_cta
        sg0 = _lane_bit_sign_f32(lane, Int32(1))
        sg1 = _lane_bit_sign_f32(lane, Int32(2))
        sg2 = _lane_bit_sign_f32(lane, Int32(4))
        sg3 = _lane_bit_sign_f32(lane, Int32(8))
        sg4 = _lane_bit_sign_f32(lane, Int32(16))
        x_base = get_ptr_as_int64(x_input, Int64(0))
        gsuh_base = get_ptr_as_int64(gate_suh, Int64(0))
        usuh_base = get_ptr_as_int64(up_suh, Int64(0))
        ag_base = get_ptr_as_int64(a_gate, Int64(0))
        au_base = get_ptr_as_int64(a_up, Int64(0))
        topk = Int32(self.top_k)
        while unit < active_m * nblk:
            token = unit // nblk
            blk = unit - token * nblk
            my_expert = Int32(-1)
            if lane < topk:
                global_expert = raw_topk_ids[token * topk + lane].to(Int32)
                if global_expert >= Int32(0) and global_expert < route_num_experts:
                    route_expert = global_to_combined[global_expert].to(Int32)
                    if route_expert >= Int32(0) and route_expert < total_experts:
                        my_expert = route_expert
            col_i64 = Int64(blk * Int32(128) + lane * Int32(4))
            xw0, xw1 = ld_global_nc_v2_u32(x_base + (Int64(token) * hidden_i64 + col_i64) * Int64(2))
            xh0 = cvt_bf16x2_to_f16x2_via_f32(xw0)
            xh1 = cvt_bf16x2_to_f16x2_via_f32(xw1)
            for j in cutlass.range_constexpr(self.top_k):
                expert = cute.arch.shuffle_sync(my_expert, Int32(j))
                ok = (expert >= Int32(0)).to(Int32)
                safe = cutlass.select_(ok != Int32(0), expert, Int32(0))
                s_off = (Int64(safe) * hidden_i64 + col_i64) * Int64(2)
                gw0, gw1 = _ld_global_nc_v2_u32_pred(gsuh_base + s_off, ok)
                uw0, uw1 = _ld_global_nc_v2_u32_pred(usuh_base + s_off, ok)
                if ok != Int32(0):
                    gv0, gv1 = f16x2_to_f32x2(half2_mul(xh0, gw0))
                    gv2, gv3 = f16x2_to_f32x2(half2_mul(xh1, gw1))
                    uv0, uv1 = f16x2_to_f32x2(half2_mul(xh0, uw0))
                    uv2, uv3 = f16x2_to_f32x2(half2_mul(xh1, uw1))
                    gh0, gh1, gh2, gh3, uh0, uh1, uh2, uh3 = (
                        self.driver._had128_quad_pair_branchless(
                            gv0, gv1, gv2, gv3, uv0, uv1, uv2, uv3, sg0, sg1, sg2, sg3, sg4
                        )
                    )
                    row_off = (Int64(token) * Int64(self.top_k) + Int64(j)) * hidden_i64 * Int64(2)
                    self._ws_rotation_a8_store(ag_base + row_off, blk, lane, gh0, gh1, gh2, gh3)
                    self._ws_rotation_a8_store(au_base + row_off, blk, lane, uh0, uh1, uh2, uh3)
            unit += unit_stride

    @cute.kernel
    def ws_act_kernel(
        self,
        fc1: cute.Tensor,
        activated: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        active_m: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        total = tier0_num_experts + tier1_num_experts
        # The cooperative kernel's activation phase, unchanged (it strides by
        # the driver's 256-thread CTA).
        self.driver._run_activation_ws_chunked(
            fc1,
            activated,
            intermediate_rotations,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            descriptor_map,
            total,
            total,
            Int32(tidx),
            Int32(bidx),
            Int32(gdim),
            active_m,
        )

    @cute.kernel
    def ws_fc1_kernel(
        self,
        a_src: cute.Tensor,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        t0_global: cute.Tensor,
        t1_global: cute.Tensor,
        c_out: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        trellis_lut: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_gate_experts: Int32,
        tier1_gate_experts: Int32,
        tier0_up_experts: Int32,
        tier1_up_experts: Int32,
        active_m: Int32,
        workspace: cute.Tensor,
    ):
        self._ws_gemm(
            True,
            a_src,
            t0_w,
            t1_w,
            t0_global,
            t1_global,
            c_out,
            a_src,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            descriptor_map,
            gate_suh,
            up_suh,
            trellis_lut,
            tier0_num_experts,
            tier1_num_experts,
            tier0_gate_experts,
            tier1_gate_experts,
            tier0_up_experts,
            tier1_up_experts,
            active_m,
            workspace,
        )

    @cute.kernel
    def ws_fc1_act_kernel(
        self,
        a_src: cute.Tensor,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        t0_global: cute.Tensor,
        t1_global: cute.Tensor,
        c_out: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        trellis_lut: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_gate_experts: Int32,
        tier1_gate_experts: Int32,
        tier0_up_experts: Int32,
        tier1_up_experts: Int32,
        active_m: Int32,
        workspace: cute.Tensor,
    ):
        self._ws_gemm(
            True,
            a_src,
            t0_w,
            t1_w,
            t0_global,
            t1_global,
            c_out,
            intermediate_rotations,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            descriptor_map,
            gate_suh,
            up_suh,
            trellis_lut,
            tier0_num_experts,
            tier1_num_experts,
            tier0_gate_experts,
            tier1_gate_experts,
            tier0_up_experts,
            tier1_up_experts,
            active_m,
            workspace,
        )

    @cute.kernel
    def ws_fc2_kernel(
        self,
        a_src: cute.Tensor,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        t0_global: cute.Tensor,
        t1_global: cute.Tensor,
        c_out: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        trellis_lut: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_fc2_experts: Int32,
        tier1_fc2_experts: Int32,
        active_m: Int32,
        workspace: cute.Tensor,
    ):
        self._ws_gemm(
            False,
            a_src,
            t0_w,
            t1_w,
            t0_global,
            t1_global,
            c_out,
            a_src,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            descriptor_map,
            a_src,
            a_src,
            trellis_lut,
            tier0_num_experts,
            tier1_num_experts,
            tier0_fc2_experts,
            tier1_fc2_experts,
            tier0_fc2_experts,
            tier1_fc2_experts,
            active_m,
            workspace,
        )

    # ------------------------------------------------------------------
    # Shared GEMM body
    # ------------------------------------------------------------------

    @cute.jit
    def _ws_gemm(
        self,
        is_fc1: cutlass.Constexpr,
        a_src: cute.Tensor,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        t0_global: cute.Tensor,
        t1_global: cute.Tensor,
        c_out: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        trellis_lut: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        # FC1: gate/up slot counts; FC2: the down counts twice.
        tier0_lo_experts: Int32,
        tier1_lo_experts: Int32,
        tier0_hi_experts: Int32,
        tier1_hi_experts: Int32,
        active_m: Int32,
        workspace: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdim, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, self.shared_words], 1024
            ]

        storage = smem.allocate(Storage)
        base = shared_ptr_to_u32(storage.words.data_ptr())

        if tid == Int32(0):
            for s in cutlass.range_constexpr(self.ws_a_stages):
                _mbar_init(base + Int32(self.ws_bar_a_raw + 8 * s), Int32(_PRODUCER_THREADS))
                _mbar_init(
                    base + Int32(self.ws_bar_a_full + 8 * s),
                    Int32(_PRODUCER_THREADS + (self.ws_consumer_threads if self.ws_cur_coop else 0)),
                )
                _mbar_init(
                    base + Int32(self.ws_bar_a_empty + 8 * s), Int32(self.ws_consumer_threads)
                )
            for s in cutlass.range_constexpr(self.ws_bc_stages):
                _mbar_init(base + Int32(self.ws_bar_bc_full + 8 * s), Int32(1))
                _mbar_init(
                    base + Int32(self.ws_bar_bc_empty + 8 * s), Int32(self.ws_consumer_threads)
                )
            for s in cutlass.range_constexpr(_TILE_STAGES):
                _mbar_init(base + Int32(self.ws_bar_t_full + 8 * s), Int32(_PRODUCER_THREADS))
                _mbar_init(
                    base + Int32(self.ws_bar_t_empty + 8 * s), Int32(self.ws_consumer_threads)
                )
            if cutlass.const_expr(self.ws_syav_prod_zp):
                for s in cutlass.range_constexpr(_TILE_STAGES):
                    _mbar_init(base + Int32(self.ws_bar_zp_full + 8 * s), Int32(_PRODUCER_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()

        if cutlass.const_expr(is_fc1):
            k_size = self.hidden_size
            n_total = self.driver.fc1_cols
        else:
            k_size = self.intermediate_size
            n_total = self.hidden_size
        lut_addr = get_ptr_as_int64(trellis_lut, Int32(0))
        if tid >= Int32(self.ws_consumer_slots):
            if cutlass.const_expr(self.ws_setmaxnreg):
                cute.arch.warpgroup_reg_dealloc(_PRODUCER_REGS)
            self._ws_producer(
                is_fc1,
                k_size,
                n_total,
                base,
                tid - Int32(self.ws_consumer_slots),
                Int32(bidx),
                Int32(gdim),
                active_m,
                a_src,
                t0_w,
                t1_w,
                t0_global,
                t1_global,
                packed_route_indices,
                block_expert_ids,
                packed_route_count,
                descriptor_map,
                gate_suh,
                up_suh,
                tier0_num_experts,
                tier1_num_experts,
                tier0_lo_experts,
                tier1_lo_experts,
                tier0_hi_experts,
                tier1_hi_experts,
                workspace,
            )
        else:
            if cutlass.const_expr(self.ws_setmaxnreg):
                cute.arch.warpgroup_reg_alloc(self.ws_consumer_regs)
            if cutlass.const_expr(self.ws_consumer_slots == self.ws_consumer_threads):
                self._ws_consumer(
                    is_fc1, k_size, n_total, base, lut_addr, tid, c_out, intermediate_rotations
                )
            else:
                if tid < Int32(self.ws_consumer_threads):
                    self._ws_consumer(
                        is_fc1, k_size, n_total, base, lut_addr, tid, c_out, intermediate_rotations
                    )

    # ------------------------------------------------------------------
    # Tile schedule (producer side)
    # ------------------------------------------------------------------

    @cute.jit
    def _ws_tile_meta(
        self,
        is_fc1: cutlass.Constexpr,
        t: Int32,
        n_tiles: Int32,
        block_expert_ids: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_lo_experts: Int32,
        tier1_lo_experts: Int32,
        tier0_hi_experts: Int32,
        tier1_hi_experts: Int32,
    ):
        """(route block, N tile, combined expert, tier or -1, tier-local expert):
        the cooperative kernel's _emit_tier_tile resolution."""
        rb = t // n_tiles
        nt = t - rb * n_tiles
        rb_exp = rb >> Int32(self.ws_sub_shift) if cutlass.const_expr(self.ws_sub_shift > 0) else rb
        combined = block_expert_ids[rb_exp].to(Int32)
        total = tier0_num_experts + tier1_num_experts
        tier = Int32(-1)
        local = Int32(0)
        row = Int32(2)
        bound0 = tier0_lo_experts
        bound1 = tier1_lo_experts
        if cutlass.const_expr(is_fc1):
            if cutlass.const_expr(self.driver.activation_is_gated):
                row = Int32(0)
                if nt >= n_tiles // Int32(2):
                    row = Int32(1)
                    bound0 = tier0_hi_experts
                    bound1 = tier1_hi_experts
            else:
                row = Int32(1)
                bound0 = tier0_hi_experts
                bound1 = tier1_hi_experts
        if combined >= Int32(0) and combined < total:
            descriptor = descriptor_map[row * total + combined].to(Int32)
            if descriptor >= Int32(0):
                d_tier = descriptor >> Int32(self.descriptor_bits)
                d_local = descriptor & Int32((1 << self.descriptor_bits) - 1)
                if d_tier == Int32(0) and d_local < bound0:
                    tier = Int32(0)
                    local = d_local
                if d_tier == Int32(1) and d_local < bound1:
                    tier = Int32(1)
                    local = d_local
                if cutlass.const_expr(self.compact_weights and is_fc1):
                    width = descriptor_map[Int64(3) * Int64(total) + Int64(combined)].to(Int32)
                    if cutlass.const_expr(self.driver.activation_is_gated):
                        if cutlass.const_expr(self.ws_n == 192):
                            if (nt % (n_tiles // Int32(2))) * Int32(self.ws_n) >= width:
                                tier = Int32(-1)
                        else:
                            if nt % (n_tiles // Int32(2)) >= width // Int32(self.ws_n):
                                tier = Int32(-1)
                    else:
                        if cutlass.const_expr(self.ws_n == 192):
                            if nt * Int32(self.ws_n) >= width:
                                tier = Int32(-1)
                        else:
                            if nt >= width // Int32(self.ws_n):
                                tier = Int32(-1)
        return rb, nt, combined, tier, local

    @cute.jit
    def _ws_live_k(self, is_fc1: cutlass.Constexpr, combined: Int32,
                   descriptor_map: cute.Tensor, total: Int32):
        size = Int32(self.hidden_size if is_fc1 else self.intermediate_size)
        if cutlass.const_expr(self.compact_weights and not is_fc1):
            if combined >= Int32(0) and combined < total:
                size = descriptor_map[Int64(3) * Int64(total) + Int64(combined)].to(Int32)
        return size

    @cute.jit
    def _ws_next_claim(
        self,
        is_fc1: cutlass.Constexpr,
        j: Int32,
        nclaimed: Int32,
        cta: Int32,
        grid: Int32,
        total_tiles: Int32,
        claim_base: Int32,
        counter_addr: Int64,
        ptid: Int32,
        packed_route_indices: cute.Tensor,
        live: Int32,
        n_tiles: Int32,
        block_expert_ids: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_lo_experts: Int32,
        tier1_lo_experts: Int32,
        tier0_hi_experts: Int32,
        tier1_hi_experts: Int32,
    ):
        """The CTA's next tile with weights from claim j: static tiles
        cta + j * grid (skipping weightless ones), or the j-th dynamically
        claimed tile. Every producer thread walks the same claim sequence
        (uniform control flow); the first cursor to reach claim j makes it
        (thread 0 takes counter values until one has weights, stores it in a
        shared slot, then the producer warps synchronize); later cursors read
        the slot. Returns (next j, claims made, tile or total_tiles, route
        block, N tile, combined expert, tier, tier-local expert)."""
        found = Int32(0)
        t = total_tiles
        rb = Int32(0)
        nt = Int32(0)
        combined = Int32(0)
        tier = Int32(-1)
        local = Int32(0)
        meta = (
            n_tiles,
            block_expert_ids,
            descriptor_map,
            tier0_num_experts,
            tier1_num_experts,
            tier0_lo_experts,
            tier1_lo_experts,
            tier0_hi_experts,
            tier1_hi_experts,
        )
        if cutlass.const_expr(self.ws_dynamic):
            # A claim slot holds a tile with weights (thread 0 skips the rest),
            # so cursors lag the claimer by at most their ring depths in slots.
            slot = claim_base + (j % Int32(_CLAIM_SLOTS)) * Int32(4)
            if j >= nclaimed:
                if ptid == Int32(0):
                    if cutlass.const_expr(not self.ws_bidir_claim):
                        c = _atom_add_relaxed_gpu(counter_addr, Int32(1))
                        while found == Int32(0):
                            if c >= total_tiles:
                                c = total_tiles
                                found = Int32(1)
                            else:
                                _rb, _nt, _comb, c_tier, _local = self._ws_tile_meta(is_fc1, c, *meta)
                                if cutlass.const_expr(self.ws_wide_a8 and is_fc1):
                                    if packed_route_indices[_rb * Int32(32)] >= live:
                                        c_tier = Int32(-1)
                                if c_tier >= Int32(0):
                                    found = Int32(1)
                                else:
                                    c = _atom_add_relaxed_gpu(counter_addr, Int32(1))
                    else:
                        c = total_tiles
                        fused_fc1 = is_fc1 and self.ws_fused_fc1_act
                        pair_sub = self.ws_sub_shift == 1
                        half_tiles = n_tiles // Int32(2)
                        if cutlass.const_expr(fused_fc1 or pair_sub):
                            pending_up = ld_shared_i32_relaxed(
                                claim_base + Int32(4 * _CLAIM_SLOTS)
                            )
                            if pending_up >= Int32(0):
                                c = pending_up
                                st_shared_i32(
                                    claim_base + Int32(4 * _CLAIM_SLOTS), Int32(-1)
                                )
                                found = Int32(1)
                        if found == Int32(0):
                            if cutlass.const_expr(pair_sub):
                                rb64_lim = (total_tiles // n_tiles) >> Int32(1)
                                total_pairs = rb64_lim * n_tiles
                                raw_k = _atom_add_relaxed_gpu(counter_addr, Int32(1))
                                while found == Int32(0):
                                    if raw_k >= total_pairs:
                                        c = total_tiles
                                        found = Int32(1)
                                    else:
                                        raw_rb64 = raw_k // n_tiles
                                        c_nt_base = raw_k - raw_rb64 * n_tiles
                                        half_rb = raw_rb64 >> Int32(1)
                                        c_rb64 = cutlass.select_(
                                            (raw_rb64 & Int32(1)) == Int32(0),
                                            half_rb,
                                            rb64_lim - Int32(1) - half_rb,
                                        )
                                        c_tile0 = (c_rb64 * Int32(2)) * n_tiles + c_nt_base
                                        _crb, _cnt, _ccomb, c_tier, _local = self._ws_tile_meta(
                                            is_fc1, c_tile0, *meta
                                        )
                                        if c_tier >= Int32(0):
                                            rb_odd = c_rb64 * Int32(2) + Int32(1)
                                            r32 = packed_route_indices[rb_odd * Int32(32)].to(Int32)
                                            if r32 >= Int32(0) and r32 < live:
                                                st_shared_i32(
                                                    claim_base + Int32(4 * _CLAIM_SLOTS),
                                                    rb_odd * n_tiles + c_nt_base,
                                                )
                                            c = c_tile0
                                            found = Int32(1)
                                        else:
                                            raw_k = _atom_add_relaxed_gpu(counter_addr, Int32(1))
                            else:
                                route_blocks_lim = total_tiles // n_tiles
                                pairs_per_rb = half_tiles if cutlass.const_expr(fused_fc1) else n_tiles
                                total_pairs = route_blocks_lim * pairs_per_rb
                                raw_k = _atom_add_relaxed_gpu(counter_addr, Int32(1))
                                while found == Int32(0):
                                    if raw_k >= total_pairs:
                                        c = total_tiles
                                        found = Int32(1)
                                    else:
                                        raw_rb = raw_k // pairs_per_rb
                                        c_nt_base = raw_k - raw_rb * pairs_per_rb
                                        half_rb = raw_rb >> Int32(1)
                                        c_rb_map = cutlass.select_(
                                            (raw_rb & Int32(1)) == Int32(0),
                                            half_rb,
                                            route_blocks_lim - Int32(1) - half_rb,
                                        )
                                        c_tile = c_rb_map * n_tiles + c_nt_base
                                        _crb, _cnt, _ccomb, c_tier, _local = self._ws_tile_meta(
                                            is_fc1, c_tile, *meta
                                        )
                                        tile_ok = (c_tier >= Int32(0)).to(Int32)
                                        if cutlass.const_expr(fused_fc1):
                                            if tile_ok != Int32(0):
                                                _urb, _unt, _ucomb, u_tier, _ulocal = self._ws_tile_meta(
                                                    is_fc1, c_tile + half_tiles, *meta
                                                )
                                                tile_ok = (u_tier >= Int32(0)).to(Int32)
                                        if tile_ok != Int32(0):
                                            if cutlass.const_expr(fused_fc1):
                                                st_shared_i32(
                                                    claim_base + Int32(4 * _CLAIM_SLOTS),
                                                    c_tile + half_tiles,
                                                )
                                            c = c_tile
                                            found = Int32(1)
                                        else:
                                            raw_k = _atom_add_relaxed_gpu(counter_addr, Int32(1))
                    st_shared_i32(slot, c)
                _producer_bar_sync()
                nclaimed = j + Int32(1)
            t = ld_shared_i32_relaxed(slot)
            j += Int32(1)
            if t < total_tiles:
                rb, nt, combined, tier, local = self._ws_tile_meta(is_fc1, t, *meta)
        else:
            while found == Int32(0):
                t = cta + j * grid
                j += Int32(1)
                if t >= total_tiles:
                    t = total_tiles
                    found = Int32(1)
                else:
                    rb, nt, combined, tier, local = self._ws_tile_meta(is_fc1, t, *meta)
                    if tier >= Int32(0):
                        found = Int32(1)
        return j, nclaimed, t, rb, nt, combined, tier, local

    @cute.jit
    def _ws_valid_rows(self, packed_route_indices: cute.Tensor, rb: Int32, live: Int32, lane: Int32):
        count = Int32(0)
        for i in cutlass.range_constexpr((self.ws_m + 31) // 32):
            r = lane + Int32(32 * i)
            if r < Int32(self.ws_m):
                idx = packed_route_indices[rb * Int32(self.ws_m) + r].to(Int32)
                if idx < live:
                    count += Int32(1)
        return cute.arch.warp_redux_sync(count, "add")

    # ------------------------------------------------------------------
    # Producer
    # ------------------------------------------------------------------

    @cute.jit
    def _ws_weight_row(
        self,
        is_fc1: cutlass.Constexpr,
        n_total: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        nt: Int32,
        n_tiles: Int32,
        local: Int32,
        tier: Int32,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        tier0_lo_experts: Int32,
        tier1_lo_experts: Int32,
        combined: Int32,
        descriptor_map: cute.Tensor,
        total_experts: Int32,
    ):
        """(byte address of the tile's first K16 weight row, K16 row stride in
        bytes, bytes of one tile row). The tile's N16 records of one K16 row
        are contiguous in both Trellis layouts."""
        bits = Int32(self.ws_bits[0])
        wbase = get_ptr_as_int64(t0_w, Int32(0))
        gate_count = tier0_lo_experts
        if tier == Int32(1):
            bits = Int32(self.ws_bits[1])
            wbase = get_ptr_as_int64(t1_w, Int32(0))
            gate_count = tier1_lo_experts
        tile_u32 = Int64(8) * bits.to(Int64)
        row_bytes = Int32(self.ws_n16 * 32) * bits
        if cutlass.const_expr(self.ws_native_stride):
            # Marker keys are not bit counts. Use each native tile size.
            tile_u32 = Int64(trellis_tile_u32(self.ws_bits[0]))
            row_bytes = Int32(self.ws_n16 * trellis_tile_bytes(self.ws_bits[0]))
            if tier == Int32(1):
                tile_u32 = Int64(trellis_tile_u32(self.ws_bits[1]))
                row_bytes = Int32(self.ws_n16 * trellis_tile_bytes(self.ws_bits[1]))
        local_n16 = Int64(0)
        if cutlass.const_expr(is_fc1):
            if cutlass.const_expr(self.driver.activation_is_gated):
                # Projection-major W13: [gate plane | up plane], each [E, K16, N16/2].
                half_n16 = Int64(n_total // 32)
                proj = Int64(0)
                if nt >= n_tiles // Int32(2):
                    proj = Int64(1)
                local_n16 = Int64(nt) * Int64(self.ws_n16) - proj * half_n16
                proj_expert_u32 = Int64(k_size // 16) * half_n16 * tile_u32
                plane_u32 = gate_count.to(Int64) * proj_expert_u32
                first_u32 = (
                    proj * plane_u32
                    + Int64(local) * proj_expert_u32
                    + local_n16 * tile_u32
                )
                stride_u32 = half_n16 * tile_u32
            else:
                n16_total = Int64(n_total // 16)
                local_n16 = Int64(nt) * Int64(self.ws_n16)
                first_u32 = (
                    Int64(local) * Int64(k_size // 16) * n16_total * tile_u32
                    + local_n16 * tile_u32
                )
                stride_u32 = n16_total * tile_u32
        else:
            n16_total = Int64(n_total // 16)
            first_u32 = (
                Int64(local) * Int64(k_size // 16) * n16_total * tile_u32
                + Int64(nt) * Int64(self.ws_n16) * tile_u32
            )
            stride_u32 = n16_total * tile_u32
        if cutlass.const_expr(self.compact_weights):
            # Payload offsets are projection-local; activation rows retain max-I strides.
            if combined >= Int32(0) and combined < total_experts:
                projection = Int64(2)
                local_n16 = Int64(nt) * Int64(self.ws_n16)
                if cutlass.const_expr(is_fc1):
                    if cutlass.const_expr(self.driver.activation_is_gated):
                        projection = Int64(0)
                        if nt >= n_tiles // Int32(2):
                            projection = Int64(1)
                            local_n16 -= Int64((n_total // 2 + self.ws_n - 1) // self.ws_n * self.ws_n16)
                    else:
                        projection = Int64(1)
                    width = descriptor_map[Int64(3) * Int64(total_experts) + Int64(combined)].to(Int64)
                    stride_u32 = (width // Int64(16)) * tile_u32
                    if cutlass.const_expr(self.ws_n == 192):
                        rem_n16 = (width // Int64(16)) - local_n16
                        if rem_n16 < Int64(self.ws_n16):
                            row_bytes = rem_n16.to(Int32) * Int32(32) * bits
                offset = descriptor_map[(projection + Int64(4)) * Int64(total_experts) + Int64(combined)].to(Int64)
                first_u32 = offset + local_n16 * tile_u32
        if cutlass.const_expr("w_l2" in self.ws_exp):
            first_u32 = Int64(0)
        return wbase + first_u32 * Int64(4), stride_u32 * Int64(4), row_bytes

    @cute.jit
    def _ws_issue_bc(
        self,
        base: Int32,
        slot: Int32,
        unit: Int32,
        wrow0: Int64,
        wstride: Int64,
        row_bytes: Int32,
        last_reader: Int32,
        ctier: Int32 = Int32(0),
    ):
        """One thread: four K16 rows (one 64-wide K unit) of a tile's weights.
        The last route block of an expert streams them L2 evict-first: no
        later block rereads them, and the gathered input rows stay cached."""
        bar = base + Int32(self.ws_bar_bc_full) + slot * Int32(_BARRIER_BYTES)
        dst = base + Int32(self.ws_bc_off) + slot * Int32(self.ws_bc_slot)
        smem_row_bytes = row_bytes
        if cutlass.const_expr(self.compact_weights and self.ws_n == 192):
            bits = Int32(self.ws_bits[0])
            if ctier == Int32(1):
                bits = Int32(self.ws_bits[1])
            smem_row_bytes = Int32(self.ws_n16 * 32) * bits
        _mbar_arrive_expect_tx(bar, row_bytes * Int32(4))
        if last_reader != Int32(0):
            policy = create_l2_evict_first_policy()
            for q in cutlass.range_constexpr(4):
                k16 = unit * Int32(4) + Int32(q)
                cp_async_bulk_g2s_mbar_l2hint(
                    dst + Int32(q) * smem_row_bytes,
                    wrow0 + Int64(k16) * wstride,
                    row_bytes,
                    bar,
                    policy,
                )
        else:
            for q in cutlass.range_constexpr(4):
                k16 = unit * Int32(4) + Int32(q)
                cp_async_bulk_g2s_mbar(
                    dst + Int32(q) * smem_row_bytes,
                    wrow0 + Int64(k16) * wstride,
                    row_bytes,
                    bar,
                )

    @cute.jit
    def _ws_last_block(self, block_expert_ids: cute.Tensor, rb: Int32, route_blocks: Int32):
        """1 when route block rb is its expert's last (no later block rereads
        the expert's weights)."""
        if cutlass.const_expr(self.ws_sub_shift > 0):
            rb_exp = rb >> Int32(self.ws_sub_shift)
            rb_exp_lim = route_blocks >> Int32(self.ws_sub_shift)
            last = (rb & Int32(1))
            if last != Int32(0):
                cur_e = block_expert_ids[rb_exp].to(Int32)
                if rb_exp + Int32(1) < rb_exp_lim:
                    if block_expert_ids[rb_exp + Int32(1)].to(Int32) == cur_e:
                        last = Int32(0)
                if cutlass.const_expr(self.ws_bidir_claim):
                    if last != Int32(0) and rb_exp > Int32(0):
                        if block_expert_ids[rb_exp - Int32(1)].to(Int32) == cur_e:
                            last = Int32(0)
            return last
        last = Int32(1)
        if rb + Int32(1) < route_blocks:
            if block_expert_ids[rb + Int32(1)].to(Int32) == block_expert_ids[rb].to(Int32):
                last = Int32(0)
        if cutlass.const_expr(self.ws_bidir_claim):
            # Under bidirectional concurrent claiming, sibling CTAs process
            # adjacent route blocks of a multi-block expert simultaneously;
            # keep weights cacheable whenever the expert spans >1 route block.
            if last != Int32(0) and rb > Int32(0):
                if block_expert_ids[rb - Int32(1)].to(Int32) == block_expert_ids[rb].to(Int32):
                    last = Int32(0)
        return last

    @cute.jit
    def _ws_input_row_base(self, a_src: cute.Tensor, row: Int32):
        """Byte address of a token row; padded routes never dereference the table."""
        address = Int64(-1)
        if row >= Int32(0):
            if cutlass.const_expr(self.row_addresses):
                address = a_src[row].to(Int64)
            else:
                stride = self.ws_wire_row if self.ws_wire else 2 * self.hidden_size
                address = get_ptr_as_int64(a_src, Int64(0)) + Int64(row) * Int64(stride)
        return address

    @cute.jit
    def _ws_load_rows(
        self,
        is_fc1: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        rows: cute.Tensor,
        packed_route_indices: cute.Tensor,
        rb: Int32,
        ptid: Int32,
        live: Int32,
        a_src: cute.Tensor,
    ):
        """Source row element offsets of the rows this producer thread copies
        (rows ptid/16 + 8i): tokens for FC1, routes for FC2, -1 for padding."""
        if cutlass.const_expr(
            (is_fc1 and self.ws_wire) or (self.ws_a8 and (not is_fc1 or self.ws_prerotate))
        ):
            self._ws_load_rows_wire(rows, packed_route_indices, rb, ptid, live, a_src, is_fc1)
        elif cutlass.const_expr(self.ws_fitq and self.row_addresses and is_fc1):
            # One indirect gather per half warp. Lane i resolves row r+8i once,
            # then broadcasts the 64-bit address to its 16 chunk owners.
            lane = ptid & Int32(15)
            r = (ptid >> Int32(4)) + (lane % Int32(self.ws_m // 8)) * Int32(8)
            idx = packed_route_indices[Int64(rb) * Int64(self.ws_m) + Int64(r)].to(Int32)
            addr = Int64(-256)  # stays negative after adding the chunk offset
            if idx < live:
                addr = a_src[Int64(idx // Int32(self.top_k))]
            src_lane = ptid & Int32(16)
            for i in cutlass.range_constexpr(self.ws_m // 8):
                lo = cute.arch.shuffle_sync(addr.to(Uint32), src_lane + Int32(i))
                hi = cute.arch.shuffle_sync((addr >> Int64(32)).to(Int32), src_lane + Int32(i))
                rows[i] = ((Int64(hi) << Int64(32)) | Int64(lo)) + Int64(lane * Int32(16))
        else:
            c_off = (ptid & Int32(15)) * Int32(8)
            for i in cutlass.range_constexpr(self.ws_m // 8):
                r = (ptid >> Int32(4)) + Int32(8 * i)
                idx = packed_route_indices[rb * Int32(self.ws_m) + r].to(Int32)
                # Row addresses (merged waves): FC1 rows are absolute byte
                # addresses; otherwise the ordinary element offsets, unchanged.
                row_off = Int64(-1) if self.row_addresses and is_fc1 and not self.ws_prerotate else Int32(-1)
                if idx < live:
                    row_id = idx
                    if cutlass.const_expr(is_fc1 and not self.ws_prerotate):
                        row_id = idx // Int32(self.top_k)
                    if cutlass.const_expr(self.row_addresses and is_fc1 and not self.ws_prerotate):
                        row_off = self._ws_input_row_base(a_src, row_id) + Int64(c_off) * Int64(2)
                    else:
                        row_off = row_id * Int32(k_size) + c_off
                rows[i] = row_off

    @cute.jit
    def _ws_load_rows_wire(
        self,
        rows: cute.Tensor,
        packed_route_indices: cute.Tensor,
        rb: Int32,
        ptid: Int32,
        live: Int32,
        a_src: cute.Tensor,
        is_fc1: cutlass.Constexpr = True,
    ):
        """FC1 wire rows: token ids of the value rows this thread copies
        (ptid/8 + 16i), then of row ptid for its scale word; -1 for padding."""
        for i in cutlass.range_constexpr(self.ws_m // 16 + 1):
            r = (ptid >> Int32(3)) + Int32(16 * i)
            if cutlass.const_expr(i == self.ws_m // 16):
                r = ptid
            row_id = Int32(-1)
            if r < Int32(self.ws_m):
                idx = packed_route_indices[rb * Int32(self.ws_m) + r].to(Int32)
                if idx < live:
                    row_id = idx
                    if cutlass.const_expr(is_fc1 and not self.ws_prerotate):
                        row_id = idx // Int32(self.top_k)
            if cutlass.const_expr(self.row_addresses and is_fc1):
                rows[i] = self._ws_input_row_base(a_src, row_id)
            else:
                rows[i] = row_id

    @cute.jit
    def _ws_issue_a_wire(
        self,
        a_src: cute.Tensor,
        rows: cute.Tensor,
        base: Int32,
        slot: Int32,
        kblock: Int32,
        ptid: Int32,
        bar: Int32,
    ):
        """cp.async one 128-wide K block of wire rows into the rows' own FP16
        slots: row r's 128 E4M3 bytes at r * 256 + 128 and its four UE8M0
        scales at r * 256 + 124 (the FP16 row the rotation writes back)."""
        c = ptid & Int32(7)
        a_slot = base + Int32(self.ws_a_off) + slot * Int32(self.ws_a_slot)
        for i in cutlass.range_constexpr(self.ws_m // 16):
            r = (ptid >> Int32(3)) + Int32(16 * i)
            row_id = rows[i]
            if cutlass.const_expr(self.row_addresses):
                src = (
                    row_id + Int64(kblock) * Int64(128)
                    + Int64(c) * Int64(16)
                )
                if row_id < Int32(0):
                    src = Int64(0)
                if cutlass.const_expr("a_l2" in self.ws_exp):
                    src = get_ptr_as_int64(a_src, Int64(0)) + Int64(kblock) * Int64(128) + Int64(c) * Int64(16)
                cp_async4_shared_global_pred(
                    a_slot + r * Int32(256) + Int32(128) + c * Int32(16),
                    src,
                    (row_id >= Int64(0)).to(Int32),
                )
            else:
                src = (
                    Int64(row_id) * Int64(self.ws_wire_row)
                    + Int64(kblock) * Int64(128)
                    + Int64(c) * Int64(16)
                )
                if row_id < Int32(0):
                    src = Int64(0)
                if cutlass.const_expr("a_l2" in self.ws_exp):
                    src = Int64(kblock) * Int64(128) + Int64(c) * Int64(16)
                cp_async4_shared_global_pred(
                    a_slot + r * Int32(256) + Int32(128) + c * Int32(16),
                    get_ptr_as_int64(a_src, src),
                    (row_id >= Int32(0)).to(Int32),
                )
        row_id = rows[self.ws_m // 16]
        if cutlass.const_expr(self.row_addresses):
            src = row_id + Int64(self.hidden_size) + Int64(kblock) * Int64(4)
            if row_id < Int32(0):
                src = Int64(0)
            if cutlass.const_expr(self.ws_a8):
                if ptid < Int32(self.ws_m):
                    _cp_async_u32_pred(
                        a_slot + ptid * Int32(256) + Int32(124),
                        src,
                        (row_id >= Int32(0)).to(Int32),
                    )
            else:
                _cp_async_u32_pred(
                    a_slot + ptid * Int32(256) + Int32(124),
                    src,
                    (row_id >= Int32(0)).to(Int32),
                )
        else:
            src = Int64(row_id) * Int64(self.ws_wire_row) + Int64(self.hidden_size) + Int64(kblock) * Int64(4)
            if row_id < Int32(0):
                src = Int64(0)
            if cutlass.const_expr(self.ws_a8):
                # A predicated zero-fill still writes the destination. A8's scale
                # side ring makes out-of-row scale stores unsafe.
                if ptid < Int32(self.ws_m):
                    _cp_async_u32_pred(
                        a_slot + ptid * Int32(256) + Int32(124),
                        get_ptr_as_int64(a_src, src),
                        (row_id >= Int32(0)).to(Int32),
                    )
            else:
                _cp_async_u32_pred(
                    a_slot + ptid * Int32(256) + Int32(124),
                    get_ptr_as_int64(a_src, src),
                    (row_id >= Int32(0)).to(Int32),
                )
        if cutlass.const_expr(self.ernie_pipe):
            cute.arch.cp_async_commit_group()
        else:
            _cp_async_mbar_arrive_noinc(bar)

    @cute.jit
    def _ws_rotate_block_wire(self, base: Int32, slot: Int32, valid: Int32, suh_w, ptid: Int32):
        """The BF16 path's rotation from wire bytes: each row's E4M3 words
        and scales, staged in the row's own FP16 slot, widen to
        fp16(e4m3 * 2^(s - 127)) -- the value the BF16 path gets from the
        decoded BF16 row -- and rotate exactly as there."""
        lane = ptid & Int32(31)
        l16 = lane & Int32(15)
        half = lane >> Int32(4)
        warp = ptid >> Int32(5)
        pos_hi = l16 & Int32(8)
        pos_lo = l16 & Int32(7)
        a_slot = base + Int32(self.ws_a_off) + slot * Int32(self.ws_a_slot)
        iters = self.ws_m // (2 * _PRODUCER_WARPS)
        for k in cutlass.range_constexpr(iters):
            first_row = Int32(2) * (warp + Int32(_PRODUCER_WARPS * k))
            if first_row < valid:
                row = first_row + half
                # The half-warp reads the whole staged row before any of its
                # lanes stores into it (warp program order), and no other
                # thread touches this row: no producer barrier.
                raw = ld_shared_v2_u32(a_slot + row * Int32(256) + Int32(128) + l16 * Int32(8))
                s = ld_shared_u8(a_slot + row * Int32(256) + Int32(124) + (l16 >> Int32(2))).to(Int32)
                # float(UE8M0): 2^(s - 127); 0 is the FP32 subnormal 2^-127, 255 NaN.
                sbits = Uint32(s) << Uint32(23)
                if s == Int32(0):
                    sbits = Uint32(0x00400000)
                if s == Int32(255):
                    sbits = Uint32(0x7FFFFFFF)
                x01, x23 = _e4m3x4_scaled_to_f16x4(raw[0], sbits)
                x45, x67 = _e4m3x4_scaled_to_f16x4(raw[1], sbits)
                xs = (x01, x23, x45, x67)
                v = []
                for w in cutlass.range_constexpr(4):
                    lo, hi = f16x2_to_f32x2(half2_mul(xs[w], suh_w[w]))
                    v.append(lo)
                    v.append(hi)
                for bi in cutlass.range_constexpr(3):
                    b = 1 << bi
                    for e in cutlass.range_constexpr(8):
                        if cutlass.const_expr(e & b == 0):
                            lo = v[e]
                            hi = v[e | b]
                            v[e] = lo + hi
                            v[e | b] = lo - hi
                for si in cutlass.range_constexpr(4):
                    st = 1 << si
                    sign = cutlass.Float32(1.0) - cutlass.Float32(2.0) * (
                        (l16 >> Int32(si)) & Int32(1)
                    ).to(cutlass.Float32)
                    for e in cutlass.range_constexpr(8):
                        p = cute.arch.shuffle_sync_bfly(v[e], offset=st)
                        v[e] = p + sign * v[e]
                rs = cutlass.Float32(0.088388347648)
                if cutlass.const_expr(self.ws_a8):
                    self._ws_a8_store(
                        a_slot, base + Int32(self.ws_s_off) + slot * Int32(self.ws_s_slot),
                        row, l16, [v[e] * rs for e in range(8)],
                    )
                else:
                    st_shared_v4_u32(
                        a_slot + row * Int32(256) + (pos_hi | (pos_lo ^ (row & Int32(7)))) * Int32(16),
                        pack_f32x2_to_f16x2(v[0] * rs, v[1] * rs),
                        pack_f32x2_to_f16x2(v[2] * rs, v[3] * rs),
                        pack_f32x2_to_f16x2(v[4] * rs, v[5] * rs),
                        pack_f32x2_to_f16x2(v[6] * rs, v[7] * rs),
                    )
            elif cutlass.const_expr(self.ws_a8):
                if l16 == Int32(0):
                    row = first_row + half
                    st_shared_f32(
                        base + Int32(self.ws_s_off) + slot * Int32(self.ws_s_slot) + row * Int32(4),
                        cutlass.Float32(0.0),
                    )

    @cute.jit
    def _ws_issue_a_any(
        self,
        is_fc1: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        a_src: cute.Tensor,
        rows: cute.Tensor,
        base: Int32,
        slot: Int32,
        kblock: Int32,
        ptid: Int32,
        bar: Int32,
        a_up: cute.Tensor,
        nt: Int32,
        n_tiles: Int32,
    ):
        if cutlass.const_expr(is_fc1 and self.ws_prerotate and self.ws_a8):
            # Hoisted A8 rows (gated only): INT8 payload and K128 scales, as FC2 reads them.
            if nt >= n_tiles // Int32(2):
                self._ws_issue_a8(k_size, a_up, rows, base, slot, kblock, ptid, bar)
            else:
                self._ws_issue_a8(k_size, a_src, rows, base, slot, kblock, ptid, bar)
        elif cutlass.const_expr(is_fc1 and self.ws_prerotate):
            if cutlass.const_expr(self.driver.activation_is_gated):
                if nt >= n_tiles // Int32(2):
                    self._ws_issue_a(k_size, a_up, rows, base, slot, kblock, ptid, bar)
                else:
                    self._ws_issue_a(k_size, a_src, rows, base, slot, kblock, ptid, bar)
            else:
                self._ws_issue_a(k_size, a_up, rows, base, slot, kblock, ptid, bar)
        elif cutlass.const_expr(is_fc1 and self.ws_wire):
            self._ws_issue_a_wire(a_src, rows, base, slot, kblock, ptid, bar)
        # In-tile FC1 BF16 rows still need the BF16 gather before rotation/quantization.
        # FC2 (and hoisted A8 FC1 above) carries the packed INT8 payload and trailing K128 scales.
        elif cutlass.const_expr(not is_fc1 and self.ws_a8):
            self._ws_issue_a8(k_size, a_src, rows, base, slot, kblock, ptid, bar)
        else:
            self._ws_issue_a(k_size, a_src, rows, base, slot, kblock, ptid, bar,
                             self.row_addresses and is_fc1 and not self.ws_prerotate)

    @cute.jit
    def _ws_issue_a8(
        self, k_size: cutlass.Constexpr, a_src: cute.Tensor, rows: cute.Tensor,
        base: Int32, slot: Int32, kblock: Int32, ptid: Int32, bar: Int32,
    ):
        """Gather fused FC2 INT8 rows and K128 scales, retaining the A16 row
        allocation (2*K bytes). Payload's K16 chunks are already in IMMA order."""
        c = ptid & Int32(7)
        a_slot = base + Int32(self.ws_a_off) + slot * Int32(self.ws_a_slot)
        s_slot = base + Int32(self.ws_s_off) + slot * Int32(self.ws_s_slot)
        src_base = get_ptr_as_int64(a_src, Int64(0))
        for i in cutlass.range_constexpr(self.ws_m // 16):
            r = (ptid >> Int32(3)) + Int32(16 * i)
            row_id = rows[i]
            src = Int64(row_id) * Int64(2 * k_size) + Int64(kblock) * Int64(128) + Int64(c) * Int64(16)
            if row_id < Int32(0):
                src = Int64(0)
            cp_async4_shared_global_pred(
                a_slot + r * Int32(256) + ((c ^ r) & Int32(7)) * Int32(16),
                src_base + src, (row_id >= Int32(0)).to(Int32),
            )
        if ptid < Int32(self.ws_m):
            row_id = rows[self.ws_m // 16]
            src = Int64(row_id) * Int64(2 * k_size) + Int64(k_size) + Int64(kblock) * Int64(4)
            if row_id < Int32(0):
                src = Int64(0)
            if cutlass.const_expr(self.ws_fitq):
                dst_row = a_slot + ptid * Int32(256)
                _cp_async_u32_pred(dst_row + Int32(128), src_base + src, (row_id >= Int32(0)).to(Int32))
                if cutlass.const_expr(self.ws_fitq_a8_t6):
                    src_b = (
                        Int64(row_id) * Int64(2 * k_size)
                        + Int64(k_size)
                        + Int64(k_size // 128 + kblock) * Int64(4)
                    )
                    if row_id < Int32(0):
                        src_b = Int64(0)
                    _cp_async_u32_pred(
                        dst_row + Int32(132),
                        src_base + src_b,
                        (row_id >= Int32(0)).to(Int32),
                    )
            else:
                _cp_async_u32_pred(s_slot + ptid * Int32(4), src_base + src, (row_id >= Int32(0)).to(Int32))
        if cutlass.const_expr(self.ernie_pipe):
            cute.arch.cp_async_commit_group()
        else:
            _cp_async_mbar_arrive_noinc(bar)

    @cute.jit
    def _ws_issue_a(
        self,
        k_size: cutlass.Constexpr,
        a_src: cute.Tensor,
        rows: cute.Tensor,
        base: Int32,
        slot: Int32,
        kblock: Int32,
        ptid: Int32,
        bar: Int32,
        row_addresses: cutlass.Constexpr = False,
    ):
        """cp.async one 128-wide K block of the tile's rows into an A slot
        (row r at r * 256 bytes; 16-byte chunk c at (c & 8) | ((c ^ r) & 7)),
        then arrive on ``bar`` when this thread's copies land."""
        c = ptid & Int32(15)
        r0 = ptid >> Int32(4)
        pos = (c & Int32(8)) | ((c & Int32(7)) ^ r0)
        a_slot = base + Int32(self.ws_a_off) + slot * Int32(self.ws_a_slot)
        dst_base = a_slot + r0 * Int32(256) + pos * Int32(16)
        a_src_base = get_ptr_as_int64(a_src, Int64(kblock) * Int64(128))
        for i in cutlass.range_constexpr(self.ws_m // 8):
            row_off = rows[i]
            if row_off >= Int32(0):
                dst = dst_base + Int32(2048 * i)
                src_addr = a_src_base + Int64(row_off) * Int64(2)
                if cutlass.const_expr(row_addresses):
                    src_addr = row_off + Int64(kblock) * Int64(256)
                if cutlass.const_expr("a_l2" in self.ws_exp):
                    src_addr = a_src_base + Int64(c * Int32(16))
                cp_async4_shared_global(
                    dst,
                    src_addr,
                )
        if cutlass.const_expr(self.ernie_pipe):
            cute.arch.cp_async_commit_group()
        else:
            _cp_async_mbar_arrive_noinc(bar)

    @cute.jit
    def _ws_rotate_block(self, base: Int32, slot: Int32, valid: Int32, suh_w, ptid: Int32):
        """fp16(had128(fp16(fp16(x) * suh))) in place with the cooperative
        kernel's _rotate_a_pair arithmetic: a half-warp per row, lane l holding
        the row's elements 8l..8l+7 (one 16-byte chunk); three butterfly
        stages in registers, four across the half-warp."""
        lane = ptid & Int32(31)
        l16 = lane & Int32(15)
        half = lane >> Int32(4)
        warp = ptid >> Int32(5)
        r0 = ptid >> Int32(4)
        pos_hi = l16 & Int32(8)
        pos_lo = l16 & Int32(7)
        a_slot = base + Int32(self.ws_a_off) + slot * Int32(self.ws_a_slot)
        syav_contig = (
            self.ws_syav_gate_pad
            and self.ws_syav_prod_zp
            and (not self.ws_a8)
            and self.ws_m == 64
        )
        addr_base = a_slot + r0 * Int32(256) + (pos_hi | (pos_lo ^ r0)) * Int32(16)
        sg0 = _lane_bit_sign_f32(l16, Int32(1))
        sg1 = _lane_bit_sign_f32(l16, Int32(2))
        sg2 = _lane_bit_sign_f32(l16, Int32(4))
        sg3 = _lane_bit_sign_f32(l16, Int32(8))
        sgs = (sg0, sg1, sg2, sg3)
        iters = self.ws_m // (2 * _PRODUCER_WARPS)
        group = min(iters, 2)
        # Cooperative rotation: the producers keep every second 8-row group, or
        # every fourth beside twelve consumer warps (narrow, or the 32x384 tile).
        g_step = 2 if (self.ws_cur_coop and (self.ws_cur_narrow or self.ws_m == 32)) else 1
        for g in cutlass.range_constexpr(0, iters // group, g_step):
            first_row = (
                warp * Int32(16) + Int32(2 * g * group)
                if cutlass.const_expr(syav_contig)
                else Int32(2) * (warp + Int32(_PRODUCER_WARPS * g * group))
            )
            if first_row < valid:
                addrs = []
                loads = []
                for j in cutlass.range_constexpr(1 if self.ws_cur_coop else group):
                    if cutlass.const_expr(syav_contig):
                        row_j = warp * Int32(16) + Int32(2 * (g * group + j)) + half
                        addr = a_slot + row_j * Int32(256) + (pos_hi | (pos_lo ^ (row_j & Int32(7)))) * Int32(16)
                    else:
                        addr = addr_base + Int32(2048 * (g * group + j))
                    addrs.append(addr)
                    loads.append(ld_shared_v4_u32(addr))
                for j in cutlass.range_constexpr(1 if self.ws_cur_coop else group):
                    v = []
                    for w in cutlass.range_constexpr(4):
                        scaled = half2_mul(cvt_bf16x2_to_f16x2(loads[j][w]), suh_w[w])
                        lo, hi = f16x2_to_f32x2(scaled)
                        v.append(lo)
                        v.append(hi)
                    for bi in cutlass.range_constexpr(3):
                        b = 1 << bi
                        for e in cutlass.range_constexpr(8):
                            if cutlass.const_expr(e & b == 0):
                                lo = v[e]
                                hi = v[e | b]
                                v[e] = lo + hi
                                v[e | b] = lo - hi
                    for si in cutlass.range_constexpr(4):
                        st = 1 << si
                        sign = sgs[si]
                        for e in cutlass.range_constexpr(8):
                            p = cute.arch.shuffle_sync_bfly(v[e], offset=st)
                            v[e] = p + sign * v[e]
                    rs = cutlass.Float32(0.088388347648)
                    if cutlass.const_expr(self.ws_a8):
                        row = r0 + Int32(8 * (g * group + j))
                        self._ws_a8_store(
                            a_slot, base + Int32(self.ws_s_off) + slot * Int32(self.ws_s_slot),
                            row, l16, [v[e] * rs for e in range(8)],
                        )
                    else:
                        st_shared_v4_u32(
                            addrs[j],
                            pack_f32x2_to_f16x2(v[0] * rs, v[1] * rs),
                            pack_f32x2_to_f16x2(v[2] * rs, v[3] * rs),
                            pack_f32x2_to_f16x2(v[4] * rs, v[5] * rs),
                            pack_f32x2_to_f16x2(v[6] * rs, v[7] * rs),
                        )
            else:
                if cutlass.const_expr(self.ws_a8):
                    # Unrotated (padding) rows: zero scales, so their zero int8
                    # rows rescale to zero instead of reading stale words.
                    for j in cutlass.range_constexpr(1 if self.ws_cur_coop else group):
                        row = r0 + Int32(8 * (g * group + j))
                        if l16 == Int32(0):
                            if cutlass.const_expr(self.ws_fitq):
                                st_shared_f32(a_slot + row * Int32(256) + Int32(128), cutlass.Float32(0.0))
                                if cutlass.const_expr(self.ws_fitq_a8_t6):
                                    st_shared_f32(a_slot + row * Int32(256) + Int32(132), cutlass.Float32(0.0))
                            else:
                                st_shared_f32(
                                    base + Int32(self.ws_s_off) + slot * Int32(self.ws_s_slot) + row * Int32(4),
                                    cutlass.Float32(0.0),
                                )

    @cute.jit
    def _ws_issue_suh(
        self,
        k_size: cutlass.Constexpr,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        base: Int32,
        slot: Int32,
        kblock: Int32,
        ptid: Int32,
        comb: Int32,
        nt: Int32,
        n_tiles: Int32,
    ):
        """cp.async the K128 block's SUH factors (256 bytes) behind the stage's
        row scales. Issued before the thread's row copies, so the stage's raw
        barrier covers them."""
        if ptid < Int32(16):
            off = Int64(comb) * Int64(k_size) + Int64(kblock) * Int64(128) + Int64(ptid * Int32(8))
            src = get_ptr_as_int64(up_suh, off)
            if cutlass.const_expr(self.driver.activation_is_gated):
                if nt < n_tiles // Int32(2):
                    src = get_ptr_as_int64(gate_suh, off)
            cp_async4_shared_global(
                base + Int32(self.ws_s_off) + slot * Int32(self.ws_s_slot)
                + Int32(4 * self.ws_m) + ptid * Int32(16),
                src,
            )

    @cute.jit
    def _ws_rotate_row_a8(self, a_slot: Int32, s_slot: Int32, row: Int32, l16: Int32, suh_w):
        """``_ws_rotate_block`` for one row held by a half-warp (lane l16 has
        elements 8 l16 .. 8 l16 + 7), in place, with the same arithmetic."""
        addr = a_slot + row * Int32(256) + (
            (l16 & Int32(8)) | ((l16 & Int32(7)) ^ (row & Int32(7)))
        ) * Int32(16)
        load = ld_shared_v4_u32(addr)
        v = []
        for w in cutlass.range_constexpr(4):
            scaled = half2_mul(cvt_bf16x2_to_f16x2(load[w]), suh_w[w])
            lo, hi = f16x2_to_f32x2(scaled)
            v.append(lo)
            v.append(hi)
        for bi in cutlass.range_constexpr(3):
            b = 1 << bi
            for e in cutlass.range_constexpr(8):
                if cutlass.const_expr(e & b == 0):
                    lo = v[e]
                    hi = v[e | b]
                    v[e] = lo + hi
                    v[e | b] = lo - hi
        for si in cutlass.range_constexpr(4):
            sign = _lane_bit_sign_f32(l16, Int32(1 << si))
            for e in cutlass.range_constexpr(8):
                p = cute.arch.shuffle_sync_bfly(v[e], offset=1 << si)
                v[e] = p + sign * v[e]
        rs = cutlass.Float32(0.088388347648)
        self._ws_a8_store(a_slot, s_slot, row, l16, [v[e] * rs for e in range(8)])

    def _ws_coop_groups(self, active: int) -> list[int]:
        step = 4 if (self.ws_cur_narrow or self.ws_m == 32) else 2
        return [g for g in range(2 * active) if g % step]

    @cute.jit
    def _ws_coop_rotate(
        self,
        active: cutlass.Constexpr,
        base: Int32,
        a_slot: Int32,
        blk: Int32,
        tid: Int32,
        valid: Int32,
    ):
        """Consumer share of the in-tile A8 rotation (``_ws_coop_groups``), a row
        a half-warp, then the arrive on the stage's full
        barrier (which the producers' share completes)."""
        _mbar_wait(
            base + Int32(self.ws_bar_a_raw) + a_slot * Int32(_BARRIER_BYTES),
            (blk // Int32(self.ws_a_stages)) & Int32(1),
        )
        lane = tid & Int32(31)
        l16 = lane & Int32(15)
        cw = tid >> Int32(5)
        a_base = base + Int32(self.ws_a_off) + a_slot * Int32(self.ws_a_slot)
        s_base = base + Int32(self.ws_s_off) + a_slot * Int32(self.ws_s_slot)
        suh_w = ld_shared_v4_u32(s_base + Int32(4 * self.ws_m) + l16 * Int32(16))
        halves = 2 * self.ws_consumer_warps
        # The consumers' 8-row groups below 16 * active: the odd ones, and beside
        # narrow warps every group the producers leave (all but 0 and 4).
        groups = self._ws_coop_groups(active)
        rows = 8 * len(groups)
        for q in cutlass.range_constexpr((rows + halves - 1) // halves):
            i0 = cw * Int32(2) + Int32(halves * q)
            if i0 < Int32(rows):
                group = Int32(groups[0])
                for gi in cutlass.range_constexpr(1, len(groups)):
                    group = cutlass.select_((i0 >> Int32(3)) == Int32(gi), Int32(groups[gi]), group)
                row_lo = Int32(8) * group + (i0 & Int32(7))
                row = row_lo + (lane >> Int32(4))
                if row_lo < valid:
                    self._ws_rotate_row_a8(a_base, s_base, row, l16, suh_w)
                else:
                    if l16 == Int32(0):
                        st_shared_f32(s_base + row * Int32(4), cutlass.Float32(0.0))
        _mbar_arrive(base + Int32(self.ws_bar_a_full) + a_slot * Int32(_BARRIER_BYTES))

    @cute.jit
    def _ws_a8_store(self, a_slot: Int32, s_slot: Int32, row: Int32, l16: Int32, v):
        """Quantize one lane's eight consecutive K elements (8 l16 .. 8 l16 + 7
        of a 128-wide row block held by a half-warp) to int8 with the row
        block's absmax scale, and store them in the IMMA K order: the 16-byte
        chunk of K16 c sits at (c ^ row) & 7 and holds physical k
        (0,1,8,9, 2,3,10,11, 4,5,12,13, 6,7,14,15)."""
        amax = cutlass.Float32(0.0)
        for e in cutlass.range_constexpr(8):
            amax = fmax_f32(amax, fabs_f32(v[e]))
        for si in cutlass.range_constexpr(4):
            amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << si))
        inv = cutlass.Float32(0.0)
        if cutlass.const_expr(self.ws_a8_fast_inv):
            inv = a8_inv127(amax)
        elif amax > cutlass.Float32(0.0):
            inv = cutlass.Float32(127.0) / amax
        lo = f32x4_to_s8x4(v[0], v[1], v[2], v[3], inv)
        hi = f32x4_to_s8x4(v[4], v[5], v[6], v[7], inv)
        odd = l16 & Int32(1)
        send = hi
        if odd == Int32(1):
            send = lo
        recv = cute.arch.shuffle_sync_bfly(send, offset=1)
        w0 = prmt_b32(lo, recv, 0x5410)
        w1 = prmt_b32(lo, recv, 0x7632)
        if odd == Int32(1):
            w0 = prmt_b32(recv, hi, 0x5410)
            w1 = prmt_b32(recv, hi, 0x7632)
        chunk = l16 >> Int32(1)
        pos = (chunk ^ row) & Int32(7)
        st_shared_v2_u32_a8(
            a_slot + row * Int32(256) + pos * Int32(16) + odd * Int32(8), w0, w1
        )
        if cutlass.const_expr(self.ws_fitq):
            if cutlass.const_expr(self.ws_fitq_a8_t6):
                s_sum = dp4a_s8_ones(lo, dp4a_s8_ones(hi, Int32(0)))
                for si in cutlass.range_constexpr(4):
                    s_sum = s_sum + cute.arch.shuffle_sync_bfly(s_sum, offset=1 << si)
                if l16 == Int32(0):
                    a_sc = amax * cutlass.Float32(1.0 / 127.0)
                    st_shared_f32(a_slot + row * Int32(256) + Int32(128), a_sc)
                    st_shared_f32(
                        a_slot + row * Int32(256) + Int32(132),
                        -cutlass.Float32(s_sum) * a_sc,
                    )
            else:
                if l16 == Int32(0):
                    st_shared_f32(
                        a_slot + row * Int32(256) + Int32(128),
                        amax * cutlass.Float32(1.0 / 127.0),
                    )
        else:
            if l16 == Int32(0):
                st_shared_f32(s_slot + row * Int32(4), amax * cutlass.Float32(1.0 / 127.0))

    @cute.jit
    def _ws_publish_tile(
        self,
        base: Int32,
        ti: Int32,
        valid: Int32,
        rb: Int32,
        nt: Int32,
        tier: Int32,
        scale: cutlass.Float32,
        packed_route_indices: cute.Tensor,
        live: Int32,
        ptid: Int32,
        live_k: Int32,
        live_n: Int32 = Int32(0),
        is_end: cutlass.Constexpr = False,
        combined: Int32 = Int32(0),
        store_combined: cutlass.Constexpr = False,
        row_scales: Int64 | None = None,
    ):
        """Write tile ``ti``'s header (valid rows or -1 for the end, route
        block, N tile, tier, global scale) and route ids into the tile ring."""
        slot = ti % Int32(_TILE_STAGES)
        _mbar_wait(
            base + Int32(self.ws_bar_t_empty) + slot * Int32(_BARRIER_BYTES),
            ((ti // Int32(_TILE_STAGES)) & Int32(1)) ^ Int32(1),
        )
        hdr = base + Int32(self.ws_tile_off) + slot * Int32(self.ws_tile_slot)
        if ptid == Int32(0):
            st_shared_i32(hdr, valid)
            st_shared_i32(hdr + Int32(4), rb)
            st_shared_i32(hdr + Int32(8), nt)
            st_shared_i32(hdr + Int32(12), tier)
            st_shared_f32(hdr + Int32(16), scale)
            if cutlass.const_expr(self.compact_weights or self.ws_a8_header_k):
                st_shared_i32(hdr + Int32(20), live_k)
            if cutlass.const_expr(self.compact_weights):
                if cutlass.const_expr(self.ws_n == 192):
                    st_shared_i32(hdr + Int32(24), live_n)
            if cutlass.const_expr(store_combined):
                st_shared_i32(hdr + Int32(28), combined)
            if cutlass.const_expr(row_scales is not None):
                st_shared_i32(hdr + Int32(20), (row_scales & Int64(0xFFFFFFFF)).to(Int32))
                st_shared_i32(hdr + Int32(24), (row_scales >> Int64(32)).to(Int32))
        if cutlass.const_expr(not is_end):
            if ptid < Int32(self.ws_m):
                idx = packed_route_indices[rb * Int32(self.ws_m) + ptid].to(Int32)
                if idx >= live:
                    idx = Int32(-1)
                st_shared_i32(hdr + Int32(4 * _TILE_HEADER_WORDS) + ptid * Int32(4), idx)
        _mbar_arrive(base + Int32(self.ws_bar_t_full) + slot * Int32(_BARRIER_BYTES))

    @cute.jit
    def _ws_producer(
        self,
        is_fc1: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        n_total: cutlass.Constexpr,
        base: Int32,
        ptid: Int32,
        cta: Int32,
        grid: Int32,
        active_m: Int32,
        a_src: cute.Tensor,
        t0_w: cute.Tensor,
        t1_w: cute.Tensor,
        t0_global: cute.Tensor,
        t1_global: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        tier0_num_experts: Int32,
        tier1_num_experts: Int32,
        tier0_lo_experts: Int32,
        tier1_lo_experts: Int32,
        tier0_hi_experts: Int32,
        tier1_hi_experts: Int32,
        workspace: cute.Tensor,
    ):
        """Loads and FC1 rotation. Three cursors walk the CTA's tiles (tile
        cta + i * grid, whole K per tile, the cooperative whole-tile order):
        compressed weights (units of 64 K), input rows (blocks of 128 K) and
        the block cursor. Block-cursor iteration j publishes the tile header
        at a tile's first block, rotates block j, then refills the A slot and
        the two weight units the consumers released when they finished block
        j - 1, so loads run up to (A stages - 1) blocks and (weight stages)
        units ahead of the consumers."""
        lane = ptid & Int32(31)
        l16 = lane & Int32(15)
        if cutlass.const_expr(self.driver.activation_is_gated):
            half_tiles = (n_total // 2 + self.ws_n - 1) // self.ws_n
            n_tiles = Int32(2 * half_tiles if (self.compact_weights and is_fc1) else n_total // self.ws_n)
        else:
            n_tiles = Int32(
                (n_total + self.ws_n - 1) // self.ws_n
                if (self.compact_weights and is_fc1)
                else n_total // self.ws_n
            )
        route_blocks = packed_route_count[Int32(0)].to(Int32) // Int32(self.ws_m)
        total_tiles = route_blocks * n_tiles
        live = active_m * Int32(self.top_k)
        total_experts = tier0_num_experts + tier1_num_experts
        na = self.ws_a_stages
        nc = self.ws_bc_stages
        meta = (
            n_tiles,
            block_expert_ids,
            descriptor_map,
            tier0_num_experts,
            tier1_num_experts,
            tier0_lo_experts,
            tier1_lo_experts,
            tier0_hi_experts,
            tier1_hi_experts,
        )
        a_bar_base = Int32(self.ws_bar_a_full)
        if cutlass.const_expr(is_fc1 and not self.ws_prerotate):
            a_bar_base = Int32(self.ws_bar_a_raw)
        claim_base = base + Int32(self.ws_claim_off)
        if cutlass.const_expr((is_fc1 and self.ws_fused_fc1_act) or self.ws_sub_shift == 1):
            if ptid == Int32(0):
                st_shared_i32(claim_base + Int32(4 * _CLAIM_SLOTS), Int32(-1))
        counter_addr = get_ptr_as_int64(workspace, Int32(0))
        claim = (cta, grid, total_tiles, claim_base, counter_addr, ptid, packed_route_indices, live)
        nclaimed = Int32(0)

        # Weight cursor and prologue.
        jc, nclaimed, ct, _crb, cnt, _ccomb, ctier, clocal = self._ws_next_claim(
            is_fc1, Int32(0), nclaimed, *claim, *meta
        )
        c_units = self._ws_live_k(is_fc1, _ccomb, descriptor_map, total_experts) // Int32(64)
        cu = Int32(0)
        crow0 = Int64(0)
        cstride = Int64(0)
        crow_bytes = Int32(0)
        clast = Int32(0)
        if ct < total_tiles and ptid == Int32(0):
            crow0, cstride, crow_bytes = self._ws_weight_row(
                is_fc1, n_total, k_size, cnt, n_tiles, clocal, ctier, t0_w, t1_w,
                tier0_lo_experts, tier1_lo_experts, _ccomb, descriptor_map, total_experts,
            )
            clast = self._ws_last_block(block_expert_ids, _crb, route_blocks)
        bc_issued = Int32(0)
        for i in cutlass.range_constexpr(nc):
            if ct < total_tiles:
                if ptid == Int32(0):
                    self._ws_issue_bc(base, Int32(i), cu, crow0, cstride, crow_bytes, clast, ctier)
                bc_issued += Int32(1)
                cu += Int32(1)
                if cu == c_units:
                    cu = Int32(0)
                    jc, nclaimed, ct, _crb, cnt, _ccomb, ctier, clocal = self._ws_next_claim(
                        is_fc1, jc, nclaimed, *claim, *meta
                    )
                    if ct < total_tiles:
                        c_units = self._ws_live_k(is_fc1, _ccomb, descriptor_map, total_experts) // Int32(64)
                        if ptid == Int32(0):
                            crow0, cstride, crow_bytes = self._ws_weight_row(
                                is_fc1, n_total, k_size, cnt, n_tiles, clocal, ctier, t0_w, t1_w,
                                tier0_lo_experts, tier1_lo_experts, _ccomb, descriptor_map, total_experts,
                            )
                            clast = self._ws_last_block(block_expert_ids, _crb, route_blocks)

        # Input-row cursor and prologue.
        rows = cute.make_rmem_tensor((self.ws_m // 8,),
            Int64 if self.row_addresses and is_fc1 and not self.ws_prerotate else Int32)
        ja, nclaimed, at, arb, _ant, _acomb, _atier, _alocal = self._ws_next_claim(
            is_fc1, Int32(0), nclaimed, *claim, *meta
        )
        a_blocks = self._ws_live_k(is_fc1, _acomb, descriptor_map, total_experts) // Int32(128)
        ab = Int32(0)
        prev_arb = Int32(-1)
        if at < total_tiles:
            self._ws_load_rows(is_fc1, k_size, rows, packed_route_indices, arb, ptid, live, a_src)
            prev_arb = arb
        a_issued = Int32(0)
        for i in cutlass.range_constexpr(na):
            if at < total_tiles:
                if cutlass.const_expr(self.ws_cur_coop):
                    self._ws_issue_suh(
                        k_size, gate_suh, up_suh, base, Int32(i), ab, ptid, _acomb, _ant, n_tiles
                    )
                self._ws_issue_a_any(
                    is_fc1, k_size, a_src, rows, base, Int32(i), ab, ptid,
                    base + a_bar_base + Int32(i * _BARRIER_BYTES),
                    up_suh, _ant, n_tiles,
                )
                a_issued += Int32(1)
                ab += Int32(1)
                if ab == a_blocks:
                    ab = Int32(0)
                    ja, nclaimed, at, arb, _ant, _acomb, _atier, _alocal = self._ws_next_claim(
                        is_fc1, ja, nclaimed, *claim, *meta
                    )
                    if at < total_tiles:
                        a_blocks = self._ws_live_k(is_fc1, _acomb, descriptor_map, total_experts) // Int32(128)
                        if arb != prev_arb:
                            self._ws_load_rows(is_fc1, k_size, rows, packed_route_indices, arb, ptid, live, a_src)
                            prev_arb = arb
        a_arrived = Int32(0)
        if cutlass.const_expr(self.ernie_pipe):
            if a_issued >= Int32(na):
                cute.arch.cp_async_wait_group(na - 1)
                _mbar_arrive(base + a_bar_base)
                a_arrived = Int32(1)
            elif a_issued > Int32(0):
                cute.arch.cp_async_wait_group(0)
                for k in cutlass.range_constexpr(na):
                    if Int32(k) < a_issued:
                        _mbar_arrive(base + a_bar_base + Int32(k * _BARRIER_BYTES))
                a_arrived = a_issued

        # Block cursor.
        jd, nclaimed, dt, drb, dnt, dcomb, dtier, dlocal = self._ws_next_claim(
            is_fc1, Int32(0), nclaimed, *claim, *meta
        )
        blk = Int32(0)
        ti = Int32(0)
        suh_next = cute.make_rmem_tensor((4,), Uint32)
        if cutlass.const_expr(self.ws_syav_prod_zp):
            pw = ptid >> Int32(5)
            plane = ptid & Int32(31)
            zp_lrow = plane & Int32(15)
            zp_lrow7 = plane & Int32(7)
            zp_lchunk = plane >> Int32(4)
            zp_w = Uint32(FITQ_SYAV_ZERO_POINT * 0x10001)
        while dt < total_tiles:
            live_k = self._ws_live_k(is_fc1, dcomb, descriptor_map, total_experts)
            blocks_per_tile = live_k // Int32(128)
            dvalid = Int32(0)
            if cutlass.const_expr(is_fc1 and not self.ws_prerotate):
                dvalid = self._ws_valid_rows(packed_route_indices, drb, live, lane)
            elif ptid < Int32(32):
                dvalid = self._ws_valid_rows(packed_route_indices, drb, live, lane)
            scale = cutlass.Float32(0.0)
            row_scales = None
            if cutlass.const_expr(self.ws_q and not self.ws_flat_t4):
                # Q codes: the header scale is the tier table's runtime unit / 2
                # (the four bytes before the table's first row).
                row_scales = Int64(0)
                if ptid == Int32(0):
                    if cutlass.const_expr(self.tier0.fc1.fitq_q and self.tier1.fc1.fitq_q):
                        scale = ld_global_nc_f32(
                            cutlass.select_(
                                dtier == Int32(1),
                                get_ptr_as_int64(t1_global, Int32(0)),
                                get_ptr_as_int64(t0_global, Int32(0)),
                            ) - Int64(4)
                        )
                    else:
                        # Only the Q table has a unit header. Never load before t4.
                        scale = cutlass.select_(
                            dtier == Int32(1),
                            self._ws_a16_unit(1, t1_global),
                            self._ws_a16_unit(0, t0_global),
                        )
                    row_scales = cutlass.select_(
                        dtier == Int32(1),
                        self._ws_fitq_row_scales(is_fc1, n_total, t1_global, dlocal, dnt),
                        self._ws_fitq_row_scales(is_fc1, n_total, t0_global, dlocal, dnt),
                    )
            elif cutlass.const_expr(self.ws_fitq):
                # The header scale carries the tier's FITQ output unit.
                scale = cutlass.select_(
                    dtier == Int32(1),
                    cutlass.Float32(self.tier1.fc1.fitq_output_unit),
                    cutlass.Float32(self.tier0.fc1.fitq_output_unit),
                )
                row_scales = Int64(0)
                if ptid == Int32(0):
                    row_scales = cutlass.select_(
                        dtier == Int32(1),
                        self._ws_fitq_row_scales(is_fc1, n_total, t1_global, dlocal, dnt),
                        self._ws_fitq_row_scales(is_fc1, n_total, t0_global, dlocal, dnt),
                    )
            elif ptid == Int32(0):
                scale = (t1_global[dlocal] if dtier == Int32(1) else t0_global[dlocal]).to(cutlass.Float32)
            live_n = Int32(n_total)
            if cutlass.const_expr(self.compact_weights and is_fc1 and self.ws_n == 192):
                if ptid == Int32(0) and dcomb >= Int32(0) and dcomb < total_experts:
                    live_n = descriptor_map[Int64(3) * Int64(total_experts) + Int64(dcomb)].to(Int32)
            zp_ti = ti
            self._ws_publish_tile(
                base, ti, dvalid, drb, dnt, dtier, scale,
                packed_route_indices, live, ptid, live_k, live_n, False,
                dcomb, bool(is_fc1 and self.ws_fused_fc1_act), row_scales,
            )
            ti += Int32(1)
            if cutlass.const_expr(self.ws_syav_prod_zp):
                zp0_0 = cutlass.Float32(0.0)
                zp0_1 = cutlass.Float32(0.0)
                zp1_0 = cutlass.Float32(0.0)
                zp1_1 = cutlass.Float32(0.0)
                if cutlass.const_expr(self.ws_syav_t0 and self.ws_syav_t1):
                    dtier_is_syav = Int32(1)
                elif cutlass.const_expr(self.ws_syav_t0):
                    dtier_is_syav = (dtier == Int32(0)).to(Int32)
                else:
                    dtier_is_syav = (dtier == Int32(1)).to(Int32)
            suh_addr = Int64(0)
            if cutlass.const_expr(is_fc1 and not self.ws_prerotate):
                if cutlass.const_expr(self.driver.activation_is_gated):
                    suh_off = dcomb * Int32(k_size) + l16 * Int32(8)
                    suh_addr = get_ptr_as_int64(gate_suh, suh_off)
                    if dnt >= n_tiles // Int32(2):
                        suh_addr = get_ptr_as_int64(up_suh, suh_off)
                else:
                    suh_off = Int64(dcomb) * Int64(k_size) + Int64(l16 * Int32(8))
                    suh_addr = get_ptr_as_int64(up_suh, suh_off)
                w0, w1, w2, w3 = ld_global_nc_v4_u32(suh_addr)
                suh_next[0], suh_next[1], suh_next[2], suh_next[3] = w0, w1, w2, w3
            b = Int32(0)
            while b < blocks_per_tile:
                if cutlass.const_expr(is_fc1 and not self.ws_prerotate):
                    suh_w = (suh_next[0], suh_next[1], suh_next[2], suh_next[3])
                    if b + Int32(1) < blocks_per_tile:
                        # The next block's SUH words load under this block's
                        # wait and rotation.
                        w0, w1, w2, w3 = ld_global_nc_v4_u32(
                            suh_addr + Int64(b + Int32(1)) * Int64(256)
                        )
                        suh_next[0], suh_next[1], suh_next[2], suh_next[3] = w0, w1, w2, w3
                    a_slot = blk % Int32(na)
                    _mbar_wait(
                        base + Int32(self.ws_bar_a_raw) + a_slot * Int32(_BARRIER_BYTES),
                        (blk // Int32(na)) & Int32(1),
                    )
                    if cutlass.const_expr(self.ws_wire):
                        self._ws_rotate_block_wire(base, a_slot, dvalid, suh_w, ptid)
                    elif cutlass.const_expr("norot" not in self.ws_exp):
                        self._ws_rotate_block(base, a_slot, dvalid, suh_w, ptid)
                    _mbar_arrive(base + Int32(self.ws_bar_a_full) + a_slot * Int32(_BARRIER_BYTES))
                if blk >= Int32(1):
                    # On ernie_pipe / pipelined SyAv, consumers release bc[slot0] at q==3
                    # before a_slot and bc[slot1] at block end, so issue _u=0 first.
                    bc_iters_before_a = (
                        1
                        if (
                            self.ernie_pipe
                            or self.ws_syav_prod_zp
                            or (self.ws_syav and self.ws_syav_gate_pad)
                            or self.ws_syav_zsmem
                            or self.ws_q
                        )
                        else 0
                    )
                    for _u in cutlass.range_constexpr(bc_iters_before_a):
                        if ct < total_tiles:
                            fill = bc_issued % Int32(nc)
                            if ptid == Int32(0):
                                _mbar_wait(
                                    base + Int32(self.ws_bar_bc_empty) + fill * Int32(_BARRIER_BYTES),
                                    ((bc_issued // Int32(nc)) & Int32(1)) ^ Int32(1),
                                )
                                self._ws_issue_bc(base, fill, cu, crow0, cstride, crow_bytes, clast, ctier)
                            bc_issued += Int32(1)
                            cu += Int32(1)
                            if cu == c_units:
                                cu = Int32(0)
                                jc, nclaimed, ct, _crb, cnt, _ccomb, ctier, clocal = (
                                    self._ws_next_claim(is_fc1, jc, nclaimed, *claim, *meta)
                                )
                                if ct < total_tiles:
                                    c_units = self._ws_live_k(is_fc1, _ccomb, descriptor_map, total_experts) // Int32(64)
                                    if ptid == Int32(0):
                                        crow0, cstride, crow_bytes = self._ws_weight_row(
                                            is_fc1, n_total, k_size, cnt, n_tiles, clocal, ctier,
                                            t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                            _ccomb, descriptor_map, total_experts,
                                        )
                                        clast = self._ws_last_block(
                                            block_expert_ids, _crb, route_blocks
                                        )
                    if at < total_tiles:
                        fill = a_issued % Int32(na)
                        _mbar_wait(
                            base + Int32(self.ws_bar_a_empty) + fill * Int32(_BARRIER_BYTES),
                            ((a_issued // Int32(na)) & Int32(1)) ^ Int32(1),
                        )
                        if cutlass.const_expr(self.ws_cur_coop):
                            self._ws_issue_suh(
                                k_size, gate_suh, up_suh, base, fill, ab, ptid, _acomb, _ant, n_tiles
                            )
                        self._ws_issue_a_any(
                            is_fc1, k_size, a_src, rows, base, fill, ab, ptid,
                            base + a_bar_base + fill * Int32(_BARRIER_BYTES),
                            up_suh, _ant, n_tiles,
                        )
                        a_issued += Int32(1)
                        ab += Int32(1)
                        if ab == a_blocks:
                            ab = Int32(0)
                            ja, nclaimed, at, arb, _ant, _acomb, _atier, _alocal = (
                                self._ws_next_claim(is_fc1, ja, nclaimed, *claim, *meta)
                            )
                            if at < total_tiles:
                                a_blocks = self._ws_live_k(is_fc1, _acomb, descriptor_map, total_experts) // Int32(128)
                                if arb != prev_arb:
                                    self._ws_load_rows(
                                        is_fc1, k_size, rows, packed_route_indices, arb, ptid, live, a_src
                                    )
                                    prev_arb = arb
                    for _u in cutlass.range_constexpr(2 - bc_iters_before_a):
                        if ct < total_tiles:
                            fill = bc_issued % Int32(nc)
                            if ptid == Int32(0):
                                _mbar_wait(
                                    base + Int32(self.ws_bar_bc_empty) + fill * Int32(_BARRIER_BYTES),
                                    ((bc_issued // Int32(nc)) & Int32(1)) ^ Int32(1),
                                )
                                self._ws_issue_bc(base, fill, cu, crow0, cstride, crow_bytes, clast, ctier)
                            bc_issued += Int32(1)
                            cu += Int32(1)
                            if cu == c_units:
                                cu = Int32(0)
                                jc, nclaimed, ct, _crb, cnt, _ccomb, ctier, clocal = (
                                    self._ws_next_claim(is_fc1, jc, nclaimed, *claim, *meta)
                                )
                                if ct < total_tiles:
                                    c_units = self._ws_live_k(is_fc1, _ccomb, descriptor_map, total_experts) // Int32(64)
                                    if ptid == Int32(0):
                                        crow0, cstride, crow_bytes = self._ws_weight_row(
                                            is_fc1, n_total, k_size, cnt, n_tiles, clocal, ctier,
                                            t0_w, t1_w, tier0_lo_experts, tier1_lo_experts,
                                            _ccomb, descriptor_map, total_experts,
                                        )
                                        clast = self._ws_last_block(
                                            block_expert_ids, _crb, route_blocks
                                        )
                if cutlass.const_expr(self.ws_syav_prod_zp):
                    # Issue next bc/a refills BEFORE waiting on bar_a_full / running ZP MMAs
                    # so TMA weights and cp.async A stay 100% overlapped with producer ZP.
                    # fill = (blk - 1) % na never collides with a_slot_zp = blk % na (na >= 2).
                    a_slot_zp = blk % Int32(na)
                    if cutlass.const_expr(is_fc1 and not self.ws_prerotate):
                        if cutlass.const_expr(
                            not (
                                self.ws_syav_gate_pad
                                and (not self.ws_a8)
                                and (not self.ws_wire)
                                and self.ws_m == 64
                            )
                        ):
                            _producer_bar_sync()
                    else:
                        _mbar_wait(
                            base + Int32(self.ws_bar_a_full) + a_slot_zp * Int32(_BARRIER_BYTES),
                            (blk // Int32(na)) & Int32(1),
                        )
                    if pw < Int32(self.ws_mb) and dtier_is_syav != Int32(0):
                        a_base_zp = base + Int32(self.ws_a_off) + a_slot_zp * Int32(self.ws_a_slot)
                        a_row_zp = a_base_zp + (pw * Int32(16) + zp_lrow) * Int32(256)
                        for q in cutlass.range_constexpr(8):
                            c_zp = Int32(2 * q) + zp_lchunk
                            pos_zp = (c_zp & Int32(8)) | ((c_zp & Int32(7)) ^ zp_lrow7)
                            ar0, ar1, ar2, ar3 = ldmatrix_m8n8x4_b16(a_row_zp + pos_zp * Int32(16))
                            if cutlass.const_expr(((q % 4) // 2) == 0):
                                d0, _d1, d2, _d3 = f16_mma_m16n8k16_f32(
                                    zp0_0, zp0_0, zp0_1, zp0_1, ar0, ar1, ar2, ar3, zp_w, zp_w,
                                )
                                zp0_0 = d0
                                zp0_1 = d2
                            else:
                                d0, _d1, d2, _d3 = f16_mma_m16n8k16_f32(
                                    zp1_0, zp1_0, zp1_1, zp1_1, ar0, ar1, ar2, ar3, zp_w, zp_w,
                                )
                                zp1_0 = d0
                                zp1_1 = d2
                    if b + Int32(1) == blocks_per_tile:
                        zp_slot = zp_ti % Int32(_TILE_STAGES)
                        zp_base = base + Int32(self.ws_zp_off) + zp_slot * Int32(self.ws_zp_slot)
                        if pw < Int32(self.ws_mb) and (plane & Int32(3)) == Int32(0):
                            r_zp = pw * Int32(16) + (plane >> Int32(2))
                            st_shared_f32(zp_base + r_zp * Int32(4), zp0_0)
                            st_shared_f32(zp_base + (r_zp + Int32(8)) * Int32(4), zp0_1)
                            st_shared_f32(zp_base + (Int32(self.ws_m) + r_zp) * Int32(4), zp1_0)
                            st_shared_f32(
                                zp_base + (Int32(self.ws_m) + r_zp + Int32(8)) * Int32(4), zp1_1
                            )
                        _mbar_arrive(
                            base + Int32(self.ws_bar_zp_full) + zp_slot * Int32(_BARRIER_BYTES)
                        )
                    _producer_bar_sync()
                blk += Int32(1)
                b += Int32(1)
                if cutlass.const_expr(self.ernie_pipe):
                    if a_arrived < a_issued:
                        if at < total_tiles:
                            cute.arch.cp_async_wait_group(max(0, na - 2))
                            arr_slot = a_arrived % Int32(na)
                            _mbar_arrive(base + a_bar_base + arr_slot * Int32(_BARRIER_BYTES))
                            a_arrived += Int32(1)
                        else:
                            cute.arch.cp_async_wait_group(0)
                            while a_arrived < a_issued:
                                arr_slot = a_arrived % Int32(na)
                                _mbar_arrive(base + a_bar_base + arr_slot * Int32(_BARRIER_BYTES))
                                a_arrived += Int32(1)
            jd, nclaimed, dt, drb, dnt, dcomb, dtier, dlocal = self._ws_next_claim(
                is_fc1, jd, nclaimed, *claim, *meta
            )
        # End of the CTA's tiles.
        self._ws_publish_tile(
            base, ti, Int32(-1), Int32(0), Int32(0), Int32(0), cutlass.Float32(0.0),
            packed_route_indices, live, ptid, Int32(0), Int32(0), True,
        )
        if cutlass.const_expr(self.ws_dynamic):
            # Every CTA's claims precede its arrival (acq_rel); the last CTA
            # to arrive rearms the counters for the next launch.
            if ptid == Int32(0):
                done_addr = get_ptr_as_int64(workspace, Int32(1))
                if _atom_add_acq_rel_gpu(done_addr, Int32(1)) == grid - Int32(1):
                    _st_relaxed_gpu_u32(counter_addr, Int32(0))
                    _st_relaxed_gpu_u32(done_addr, Int32(0))

    # ------------------------------------------------------------------
    # Consumer
    # ------------------------------------------------------------------

    @cute.jit
    def _ws_a16_unit(self, tier_idx: cutlass.Constexpr, table: cute.Tensor):
        kernel = (self.tier0, self.tier1)[tier_idx].fc1
        if cutlass.const_expr(kernel.fitq_q):
            return ld_global_nc_f32(get_ptr_as_int64(table, Int32(0)) - Int64(4))
        else:
            return cutlass.Float32(kernel.fitq_output_unit)

    @cute.jit
    def _ws_fitq_row_scales(self, is_fc1: cutlass.Constexpr, n_total: cutlass.Constexpr,
                            table: cute.Tensor, local: Int32, nt: Int32) -> Int64:
        """Address of the tile's first FP16 ``fitq_srow`` (the cooperative
        kernel's ``_fitq_row_scales`` over a WS N tile)."""
        n0 = Int64(nt) * Int64(self.ws_n)
        index = Int64(local) * Int64(n_total) + n0
        if cutlass.const_expr(is_fc1 and self.driver.activation_is_gated):
            half = Int64(n_total // 2)
            proj = (n0 >= half).to(Int64)
            plane = Int64(cute.size(table)) // Int64(2)
            index = proj * plane + Int64(local) * half + (n0 - proj * half)
        return get_ptr_as_int64(table, Int32(0)) + index * Int64(2)

    @cute.jit
    def _ws_header_row_scales(self, hdr: Int32) -> Int64:
        lo = Int64(ld_shared_i32_relaxed(hdr + Int32(20))) & Int64(0xFFFFFFFF)
        hi = Int64(ld_shared_i32_relaxed(hdr + Int32(24)))
        return lo | (hi << Int64(32))

    @cute.jit
    def _ws_fitq_pack(self, v0, v1, row_scales: Int64, unit: cutlass.Float32, cw: Int32,
                      q: Int32, word: cutlass.Constexpr):
        """FP16 pair of columns ``32*cw + 8*word + 2*q (+1)``, each times its
        factor ``fp32(fitq_srow) * unit``."""
        col = (cw * Int32(32) + Int32(8 * word) + Int32(2) * q).to(Int64)
        s0, s1 = f16x2_to_f32x2(ld_global_nc_u32(row_scales + col * Int64(2)))
        return pack_f32x2_to_f16x2(v0 * (s0 * unit), v1 * (s1 * unit))

    @cute.jit
    def _ws_windows(self, gemm, row_addr: Int32, n16: Int32, lane: Int32, bits: cutlass.Constexpr):
        """The cooperative kernel's per-lane t256 funnel windows of one N16
        record (_load_b_registers_trellis256 for a single tile)."""
        tile_u32 = trellis_tile_u32(bits)
        tbase = n16 * Int32(tile_u32)
        wa = Uint32(0)
        wb = Uint32(0)
        if cutlass.const_expr(gemm.fitq):
            wa, wb = gemm._fitq_lane_words(row_addr, tbase, lane)
        elif cutlass.const_expr(bits == MUL1_K2P5_BITS):
            ia, ib, s2 = gemm._trellis256_lane_geom_k2p5(lane)
            aw = ld_shared_u32(row_addr + (tbase + ia) * Int32(4))
            bw = ld_shared_u32(row_addr + (tbase + ib) * Int32(4))
            wa, wb = trellis_k2p5_windows_u32x2(aw, bw, s2)
        elif cutlass.const_expr(bits == 4):
            previous_lane = (lane + Int32(31)) & Int32(31)
            bw = ld_shared_u32(row_addr + (tbase + lane) * Int32(4))
            aw = cute.arch.shuffle_sync(bw, previous_lane)
            wa = bw
            wb = (aw << Uint32(16)) | (bw >> Uint32(16))
        elif cutlass.const_expr(bits < 4):
            ia, ib, s2, _ = trellis256_lane_geom_bits(lane, 0, 8, bits)
            aw = ld_shared_u32(row_addr + (tbase + ia) * Int32(4))
            bw = ld_shared_u32(row_addr + (tbase + ib) * Int32(4))
            wa = gemm._trellis_funnel256(aw, bw, s2)
            wb = gemm._trellis_funnel256(aw, bw, s2 + Int32(4 * bits))
        elif cutlass.const_expr(bits == 5):
            ib0, ib1, sb, _ = trellis256_lane_geom_bits(lane, 0, 4, bits)
            ia0, ia1, sa, _ = trellis256_lane_geom_bits(lane, 4, 4, bits)
            b0 = ld_shared_u32(row_addr + (tbase + ib0) * Int32(4))
            b1 = ld_shared_u32(row_addr + (tbase + ib1) * Int32(4))
            a0 = ld_shared_u32(row_addr + (tbase + ia0) * Int32(4))
            a1 = ld_shared_u32(row_addr + (tbase + ia1) * Int32(4))
            wb = gemm._trellis_funnel256(b0, b1, sb)
            wa = gemm._trellis_funnel256(a0, a1, sa)
        else:
            i0, i2, s2, delta = trellis256_lane_geom_bits(lane, 0, 8, bits)
            i1 = i0 + Int32(1)
            i1 = i1 - Int32(tile_u32) * (i1 >= Int32(tile_u32)).to(Int32)
            z0 = ld_shared_u32(row_addr + (tbase + i0) * Int32(4))
            z1 = ld_shared_u32(row_addr + (tbase + i1) * Int32(4))
            z2 = ld_shared_u32(row_addr + (tbase + i2) * Int32(4))
            wa, wb = trellis_align_stream_u32x2(z0, z1, z2, s2, delta)
        return wa, wb

    @cute.jit
    def _ws_mma_step(
        self,
        active: cutlass.Constexpr,
        mb_count: cutlass.Constexpr,
        chain: cutlass.Constexpr,
        jj: cutlass.Constexpr,
        acc,
        a_regs,
        b_frag,
    ):
        jj_stride = self.ws_jj
        for mb in cutlass.range_constexpr(active):
            for h in cutlass.range_constexpr(2):
                o = (((chain * mb_count + mb) * jj_stride + jj) * 2 + h) * 4
                d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                    acc[o][0],
                    acc[o + 1][0],
                    acc[o + 2][0],
                    acc[o + 3][0],
                    a_regs[mb][0],
                    a_regs[mb][1],
                    a_regs[mb][2],
                    a_regs[mb][3],
                    b_frag[2 * h],
                    b_frag[2 * h + 1],
                )
                acc[o][0] = d0
                acc[o + 1][0] = d1
                acc[o + 2][0] = d2
                acc[o + 3][0] = d3

    @cute.jit
    def _ws_mma_half(
        self,
        active: cutlass.Constexpr,
        mb_count: cutlass.Constexpr,
        chain: cutlass.Constexpr,
        jj: cutlass.Constexpr,
        h: cutlass.Constexpr,
        acc,
        a_regs,
        b0: Uint32,
        b1: Uint32,
    ):
        for mb in cutlass.range_constexpr(active):
            o = (((chain * mb_count + mb) * 2 + jj) * 2 + h) * 4
            d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
                acc[o][0],
                acc[o + 1][0],
                acc[o + 2][0],
                acc[o + 3][0],
                a_regs[mb][0],
                a_regs[mb][1],
                a_regs[mb][2],
                a_regs[mb][3],
                b0,
                b1,
            )
            acc[o][0] = d0
            acc[o + 1][0] = d1
            acc[o + 2][0] = d2
            acc[o + 3][0] = d3

    @cute.jit
    def _ws_kloop_step(
        self,
        gemm,
        bits: cutlass.Constexpr,
        active: cutlass.Constexpr,
        mb_count: cutlass.Constexpr,
        chain: cutlass.Constexpr,
        acc,
        a_addr_q: Int32,
        row_addr: Int32,
        lane: Int32,
        cw: Int32,
        lut_addr: Int64,
    ):
        a_regs = []
        for mb in cutlass.range_constexpr(active):
            a_regs.append(ldmatrix_m8n8x4_b16(a_addr_q + Int32(4096 * mb)))
        if cutlass.const_expr(
            bits == 4
            and gemm.trellis_codebook == "mul1"
            and gemm.is_fp16
            and "nodecode" not in self.ws_exp
            and "nomma" not in self.ws_exp
        ):
            tile_u32_k4 = 32
            prev_lane = (lane + Int32(31)) & Int32(31)
            b_off0 = (cw * Int32(2) * Int32(tile_u32_k4) + lane) * Int32(4)
            bw0 = ld_shared_u32(row_addr + b_off0)
            bw1 = ld_shared_u32(row_addr + b_off0 + Int32(tile_u32_k4 * 4))
            for jj in cutlass.range_constexpr(2):
                bw = bw0 if cutlass.const_expr(jj == 0) else bw1
                aw = cute.arch.shuffle_sync(bw, prev_lane)
                b_frag = packed_dequant_trellis_mul1_k4_bw_aw_to_half2x4(bw, aw)
                self._ws_mma_step(active, mb_count, chain, jj, acc, a_regs, b_frag)
        else:
            b_regs = []
            for jj in cutlass.range_constexpr(2):
                wa, wb = self._ws_windows(
                    gemm, row_addr, cw * Int32(2) + Int32(jj), lane, bits
                )
                frag = cute.make_rmem_tensor((2, 2), Uint32)
                if cutlass.const_expr("nodecode" in self.ws_exp):
                    frag[0, 0] = wa
                    frag[0, 1] = wb
                    frag[1, 0] = wa
                    frag[1, 1] = wb
                else:
                    gemm._scaled_dequant_b_fragment_trellis256_bits(
                        frag, wa, wb, lut_addr, bits
                    )
                b_regs.append((frag[0, 0], frag[0, 1], frag[1, 0], frag[1, 1]))
            for jj in cutlass.range_constexpr(0 if "nomma" in self.ws_exp else 2):
                self._ws_mma_step(active, mb_count, chain, jj, acc, a_regs, b_regs[jj])

    @cute.jit
    def _ws_kloop_step_fitq(
        self,
        bits: cutlass.Constexpr,
        active: cutlass.Constexpr,
        mb_count: cutlass.Constexpr,
        chain: cutlass.Constexpr,
        acc,
        a_addr_q: Int32,
        row_addr: Int32,
        cw: Int32,
        ci_b: Int32,
        pi_b: Int32,
        fi_b: Int32,
        fk0_0: Uint32,
        fk1_0: Uint32,
        fk0_1: Uint32,
        fk1_1: Uint32,
        fsh0: Int32,
        fsh1: Int32,
        ffsh: Int32,
    ):
        """Zero-SHFL, hoisted-constant FITQ K16 step reading native staged tiles from SMEM."""
        a_regs = []
        for mb in cutlass.range_constexpr(active):
            a_regs.append(ldmatrix_m8n8x4_b16(a_addr_q + Int32(4096 * mb)))
        kind = self.fitq_code_of(bits)
        tile_bytes = 32 * bits
        for jj in cutlass.range_constexpr(2):
            tile = row_addr + (cw * Int32(2) + Int32(jj)) * Int32(tile_bytes)
            previous = ld_shared_u32(tile + pi_b)
            if cutlass.const_expr(bits == 4):
                coarse, fine = ld_shared_v2_u32(tile + ci_b)
            else:
                coarse = ld_shared_u32(tile + ci_b)
                fine = ld_shared_u32(tile + fi_b)
            b_frag = fitq_split_to_half2x4_hoisted(
                coarse, previous, fine, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh, kind
            )
            self._ws_mma_step(active, mb_count, chain, jj, acc, a_regs, b_frag)

    @cute.jit
    def _ws_kloop_step_syav(
        self,
        bits: cutlass.Constexpr,
        active: cutlass.Constexpr,
        mb_count: cutlass.Constexpr,
        chain: cutlass.Constexpr,
        acc,
        zacc,
        a_addr_q: Int32,
        row_addr: Int32,
        cw: Int32,
        w0_b: Int32,
        w1_b: Int32,
        w2_b: Int32,
        o0: Int32,
        o1: Int32,
        cross,
        k0: Uint32,
        k1: Uint32,
    ):
        """FITQ SyAv K16 step: the lane's two stream windows (2 or 3 LDS, no
        shuffle) -> exact FP16 ``q - 128`` fragments -> MMAs into the chain,
        plus one zero-point MMA per M16 block (the activation fragment
        against the constant FP16 ``421/256``) into the chain's ``zacc``."""
        a_regs = []
        for mb in cutlass.range_constexpr(active):
            a_regs.append(ldmatrix_m8n8x4_b16(a_addr_q + Int32(4096 * mb)))
        kind = FITQ_T2 if cutlass.const_expr(bits == 2) else FITQ_T3
        tile_bytes = 32 * bits
        for jj in cutlass.range_constexpr(2):
            tile = row_addr + (cw * Int32(2) + Int32(jj)) * Int32(tile_bytes)
            t0 = ld_shared_u32(tile + w0_b)
            t1 = ld_shared_u32(tile + w1_b)
            t2 = t1
            if cutlass.const_expr(cross is not None):
                t2 = ld_shared_u32(tile + w2_b)
            x0, x1 = fitq_syav_windows(t0, t1, t2, o0, o1, cross, kind)
            b_frag = fitq_syav_windows_to_half2x4(x0, x1, k0, k1)
            self._ws_mma_step(active, mb_count, chain, jj, acc, a_regs, b_frag)
        zp = Uint32(FITQ_SYAV_ZERO_POINT * 0x10001)
        for mb in cutlass.range_constexpr(active):
            # Every column of the constant-B MMA is the same row sum, so the
            # two column slots of a row share one register.
            z = (chain * mb_count + mb) * 2
            d0, _d1, d2, _d3 = f16_mma_m16n8k16_f32(
                zacc[z][0], zacc[z][0], zacc[z + 1][0], zacc[z + 1][0],
                a_regs[mb][0], a_regs[mb][1], a_regs[mb][2], a_regs[mb][3], zp, zp,
            )
            zacc[z][0] = d0
            zacc[z + 1][0] = d2

    @cute.jit
    def _ws_kloop_syav_pipe(
        self,
        tier_idx: cutlass.Constexpr,
        active: cutlass.Constexpr,
        k_size: Int32,
        acc,
        base: Int32,
        tid: Int32,
        step: Int32,
        blk: Int32,
        zacc=None,
    ):
        """Pipelined FITQ SyAv (K2/K3) WS A16 consumer K-loop.

        - Supports both producer-ZP (``zacc is None``, zero consumer ZP MMAs) and
          consumer-ZP (``zacc is not None``, e.g. ``b=32`` where ``active <= 2`` fits
          zero spills and hides ZP MMAs behind jj=1 LDS prefetch).
        - Early ``slot0`` release and ``slot1`` wait at ``q == 3``.
        - Branchless double-buffered SyAv LDS prefetch across ``(q, jj)`` behind HMMA.
        """
        bits = self.ws_bits[tier_idx]
        kind = FITQ_T2 if cutlass.const_expr(bits == 2) else FITQ_T3
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        na = self.ws_a_stages
        nc = self.ws_bc_stages
        mb_count = self.ws_mb
        blocks = Int32(k_size // 128)
        tile_bytes = 32 * bits
        row_bytes = self.ws_n16 * tile_bytes
        lrow = lane & Int32(15)
        lrow7 = lane & Int32(7)
        lchunk = lane >> Int32(4)

        sw0, sw1, sw2, so0, so1, scross = fitq_syav_lane_layout(lane, kind)
        sw0_b = sw0 * Int32(4)
        sw1_b = sw1 * Int32(4)
        sw2_b = sw2 * Int32(4)
        sk0, sk1 = fitq_syav_lane_keys(lane)
        jj_count = self.ws_jj
        t_offs = [(cw * Int32(jj_count) + Int32(j)) * Int32(tile_bytes) for j in range(jj_count)]
        t_off0 = t_offs[0]
        t_off1 = t_offs[1]

        zp_w = Uint32(FITQ_SYAV_ZERO_POINT * 0x10001)
        if cutlass.const_expr(zacc is not None):
            for i in cutlass.range_constexpr(4 * mb_count):
                zacc[i][0] = cutlass.Float32(0.0)

        b = Int32(0)
        while b < blocks:
            a_slot = blk % Int32(na)
            unit0 = step >> Int32(2)
            slot0 = unit0 % Int32(nc)
            slot1 = (unit0 + Int32(1)) % Int32(nc)
            _mbar_wait(
                base + Int32(self.ws_bar_bc_full) + slot0 * Int32(_BARRIER_BYTES),
                (unit0 // Int32(nc)) & Int32(1),
            )
            _mbar_wait(
                base + Int32(self.ws_bar_a_full) + a_slot * Int32(_BARRIER_BYTES),
                (blk // Int32(na)) & Int32(1),
            )
            a_base = base + Int32(self.ws_a_off) + a_slot * Int32(self.ws_a_slot)
            a_row_base = a_base + lrow * Int32(256)
            bc0 = base + Int32(self.ws_bc_off) + slot0 * Int32(self.ws_bc_slot)
            bc1 = base + Int32(self.ws_bc_off) + slot1 * Int32(self.ws_bc_slot)

            # Prefetch q=0, jj=0 weight words.
            tile0_0 = bc0 + t_off0
            t0_0 = ld_shared_u32(tile0_0 + sw0_b)
            t1_0 = ld_shared_u32(tile0_0 + sw1_b)
            t2_0 = t1_0
            if cutlass.const_expr(scross is not None):
                if cutlass.const_expr(zacc is not None or jj_count == 4):
                    t2_0 = ld_shared_u32(tile0_0 + sw2_b)
                elif scross:
                    t2_0 = ld_shared_u32(tile0_0 + sw2_b)

            if cutlass.const_expr(jj_count == 4):
                # 32x512 wide-N FC1 (active <= 2 -> only 8 a_regs, 128 acc regs, 0 spills):
                # double-buffer LDS prefetch across all 4 jj slabs per K16 step behind HMMA.
                for q in cutlass.range_constexpr(8):
                    chain = (q % 4) // 2
                    row_addr = (bc0 if cutlass.const_expr(q < 4) else bc1) + Int32((q % 4) * row_bytes)
                    c = Int32(2 * q) + lchunk
                    pos = (c & Int32(8)) | ((c & Int32(7)) ^ lrow7)
                    a_addr_q = a_row_base + pos * Int32(16)
                    a_regs = []
                    for mb in cutlass.range_constexpr(active):
                        a_regs.append(ldmatrix_m8n8x4_b16(a_addr_q + Int32(4096 * mb)))
                    for jj in cutlass.range_constexpr(4):
                        x0_j, x1_j = fitq_syav_windows(t0_0, t1_0, t2_0, so0, so1, scross, kind)
                        if cutlass.const_expr(jj < 3):
                            tile_n = row_addr + t_offs[jj + 1]
                            t0_0 = ld_shared_u32(tile_n + sw0_b)
                            t1_0 = ld_shared_u32(tile_n + sw1_b)
                            t2_0 = t1_0
                            if cutlass.const_expr(scross is not None):
                                t2_0 = ld_shared_u32(tile_n + sw2_b)
                        else:
                            if cutlass.const_expr(q == 3):
                                _fence_proxy_async_shared_cta()
                                _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot0 * Int32(_BARRIER_BYTES))
                                _mbar_wait(
                                    base + Int32(self.ws_bar_bc_full) + slot1 * Int32(_BARRIER_BYTES),
                                    ((unit0 + Int32(1)) // Int32(nc)) & Int32(1),
                                )
                            if cutlass.const_expr(q < 7):
                                row_addr_nxt = (
                                    (bc0 if cutlass.const_expr(q + 1 < 4) else bc1)
                                    + Int32(((q + 1) % 4) * row_bytes)
                                )
                                tile_nxt = row_addr_nxt + t_off0
                                t0_0 = ld_shared_u32(tile_nxt + sw0_b)
                                t1_0 = ld_shared_u32(tile_nxt + sw1_b)
                                t2_0 = t1_0
                                if cutlass.const_expr(scross is not None):
                                    t2_0 = ld_shared_u32(tile_nxt + sw2_b)
                        b_frag = fitq_syav_windows_to_half2x4_interleaved(x0_j, x1_j, sk0, sk1)
                        self._ws_mma_step(active, mb_count, chain, jj, acc, a_regs, b_frag)
            else:
                for q in cutlass.range_constexpr(8):
                    chain = (q % 4) // 2
                    row_addr = (bc0 if cutlass.const_expr(q < 4) else bc1) + Int32((q % 4) * row_bytes)
                    c = Int32(2 * q) + lchunk
                    pos = (c & Int32(8)) | ((c & Int32(7)) ^ lrow7)
                    a_addr_q = a_row_base + pos * Int32(16)
                    a_regs = []
                    for mb in cutlass.range_constexpr(active):
                        a_regs.append(ldmatrix_m8n8x4_b16(a_addr_q + Int32(4096 * mb)))

                    # Decode jj=0 windows first so t0_0/t1_0/t2_0 die before prefetching jj=1.
                    x0_0, x1_0 = fitq_syav_windows(t0_0, t1_0, t2_0, so0, so1, scross, kind)

                    # Prefetch jj=1 weight words of current q behind jj=0 decode + HMMA.
                    tile_1 = row_addr + t_off1
                    t0_1 = ld_shared_u32(tile_1 + sw0_b)
                    t1_1 = ld_shared_u32(tile_1 + sw1_b)
                    t2_1 = t1_1
                    if cutlass.const_expr(scross is not None):
                        if cutlass.const_expr(zacc is not None):
                            t2_1 = ld_shared_u32(tile_1 + sw2_b)
                        elif scross:
                            t2_1 = ld_shared_u32(tile_1 + sw2_b)

                    if cutlass.const_expr(zacc is not None):
                        for mb in cutlass.range_constexpr(active):
                            z = (chain * mb_count + mb) * 2
                            d0, _d1, d2, _d3 = f16_mma_m16n8k16_f32(
                                zacc[z][0], zacc[z][0], zacc[z + 1][0], zacc[z + 1][0],
                                a_regs[mb][0], a_regs[mb][1], a_regs[mb][2], a_regs[mb][3],
                                zp_w, zp_w,
                            )
                            zacc[z][0] = d0
                            zacc[z + 1][0] = d2

                    b_frag0 = (
                        fitq_syav_windows_to_half2x4_interleaved(x0_0, x1_0, sk0, sk1)
                        if cutlass.const_expr(self.ws_syav_gate_pad)
                        else fitq_syav_windows_to_half2x4(x0_0, x1_0, sk0, sk1)
                    )
                    self._ws_mma_step(active, mb_count, chain, 0, acc, a_regs, b_frag0)

                    x0_1, x1_1 = fitq_syav_windows(t0_1, t1_1, t2_1, so0, so1, scross, kind)
                    if cutlass.const_expr(q == 3):
                        _fence_proxy_async_shared_cta()
                        _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot0 * Int32(_BARRIER_BYTES))
                        _mbar_wait(
                            base + Int32(self.ws_bar_bc_full) + slot1 * Int32(_BARRIER_BYTES),
                            ((unit0 + Int32(1)) // Int32(nc)) & Int32(1),
                        )
                    if cutlass.const_expr(q < 7):
                        row_addr_nxt = (
                            (bc0 if cutlass.const_expr(q + 1 < 4) else bc1)
                            + Int32(((q + 1) % 4) * row_bytes)
                        )
                        tile_nxt = row_addr_nxt + t_off0
                        t0_0 = ld_shared_u32(tile_nxt + sw0_b)
                        t1_0 = ld_shared_u32(tile_nxt + sw1_b)
                        t2_0 = t1_0
                        if cutlass.const_expr(scross is not None):
                            if cutlass.const_expr(zacc is not None):
                                t2_0 = ld_shared_u32(tile_nxt + sw2_b)
                            elif scross:
                                t2_0 = ld_shared_u32(tile_nxt + sw2_b)

                    b_frag1 = (
                        fitq_syav_windows_to_half2x4_interleaved(x0_1, x1_1, sk0, sk1)
                        if cutlass.const_expr(self.ws_syav_gate_pad)
                        else fitq_syav_windows_to_half2x4(x0_1, x1_1, sk0, sk1)
                    )
                    self._ws_mma_step(active, mb_count, chain, 1, acc, a_regs, b_frag1)

            _fence_proxy_async_shared_cta()
            _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot1 * Int32(_BARRIER_BYTES))
            _mbar_arrive(base + Int32(self.ws_bar_a_empty) + a_slot * Int32(_BARRIER_BYTES))
            step += Int32(8)
            blk += Int32(1)
            b += Int32(1)
        if cutlass.const_expr(zacc is not None):
            self._ws_fold_syav_zero_point(active, acc, zacc)
        return step, blk

    @cute.jit
    def _ws_kloop_a16_pair(
        self, is_fc1: cutlass.Constexpr, tier_idx: cutlass.Constexpr, active: cutlass.Constexpr,
        live_k: Int32, acc, base: Int32, lut_addr: Int64, tid: Int32, step: Int32, blk: Int32,
    ):
        if cutlass.const_expr(self.ws_codes[tier_idx] == "fitq_t4"):
            return self._ws_kloop(is_fc1, tier_idx, active, live_k, acc, base, lut_addr, tid, step, blk)
        else:
            return self._ws_kloop_q_pipe(tier_idx, active, live_k, acc, base, tid, step, blk)

    @cute.jit
    def _ws_kloop_q_pipe(
        self,
        tier_idx: cutlass.Constexpr,
        active: cutlass.Constexpr,
        k_size: Int32,
        acc,
        base: Int32,
        tid: Int32,
        step: Int32,
        blk: Int32,
    ):
        """Pipelined FITQ Q-code (fitq_q2k2 / q2k3 / q3k2 / q3k3) WS A16 consumer K loop.

        The ring protocol of :meth:`_ws_kloop_syav_pipe` (early ``slot0`` release and ``slot1``
        wait at ``q == 3``) over the same tile sizes; the lane loads its two (K = 2) or three
        (K = 3) tile words one fragment ahead of the decode + HMMA, and there is no zero point:
        the fragments are the exact ``2q - 2*centre``."""
        bits = self.ws_bits[tier_idx]
        kind = (self.tier0, self.tier1)[tier_idx].fc1.fitq_code
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        na = self.ws_a_stages
        nc = self.ws_bc_stages
        mb_count = self.ws_mb
        blocks = Int32(k_size // 128)
        tile_bytes = trellis_tile_bytes(bits)
        row_bytes = self.ws_n16 * tile_bytes
        lrow = lane & Int32(15)
        lrow7 = lane & Int32(7)
        lchunk = lane >> Int32(4)

        extended = kind in FITQ_A16_CODES
        jj_count = self.ws_jj
        t_off = cw * Int32(jj_count * tile_bytes)
        if cutlass.const_expr(not extended):
            wp, wc, wf = fitq_q_lane_words(lane, kind)
            has_fine = wf is not None
            # One hoisted SMEM offset per tile word (the warp's first tile of an N16 row plus the lane's
            # word); the row, the fragment and the ring slot are constant displacements on top.
            off_p = t_off + wp * Int32(4)
            off_c = t_off + wc * Int32(4)
            off_f = t_off + wf * Int32(4) if has_fine else None
            # A uniform plan has one decoder. Hoist its multipliers and shifts
            # out of the K loop. Wide mixed plans still rematerialize the keys.
            mixed = self.ws_bits[0] != self.ws_bits[1]
            qc = fitq_q_lane_consts(lane, kind, lean=mixed and mb_count >= 4)

        b = Int32(0)
        while b < blocks:
            a_slot = blk % Int32(na)
            unit0 = step >> Int32(2)
            slot0 = unit0 % Int32(nc)
            slot1 = (unit0 + Int32(1)) % Int32(nc)
            _mbar_wait(
                base + Int32(self.ws_bar_bc_full) + slot0 * Int32(_BARRIER_BYTES),
                (unit0 // Int32(nc)) & Int32(1),
            )
            _mbar_wait(
                base + Int32(self.ws_bar_a_full) + a_slot * Int32(_BARRIER_BYTES),
                (blk // Int32(na)) & Int32(1),
            )
            a_base = base + Int32(self.ws_a_off) + a_slot * Int32(self.ws_a_slot)
            a_row_base = a_base + lrow * Int32(256)
            bc0 = base + Int32(self.ws_bc_off) + slot0 * Int32(self.ws_bc_slot)
            bc1 = base + Int32(self.ws_bc_off) + slot1 * Int32(self.ws_bc_slot)

            # Prefetch q = 0, jj = 0 weight words.
            if cutlass.const_expr(not extended):
                p_c = ld_shared_u32(bc0 + off_p)
                c_c = ld_shared_u32(bc0 + off_c)
                f_c = c_c
                if cutlass.const_expr(has_fine):
                    f_c = ld_shared_u32(bc0 + off_f)

            for q in cutlass.range_constexpr(8):
                chain = (q % 4) // 2
                bc_q = bc0 if cutlass.const_expr(q < 4) else bc1
                c = Int32(2 * q) + lchunk
                pos = (c & Int32(8)) | ((c & Int32(7)) ^ lrow7)
                a_addr_q = a_row_base + pos * Int32(16)
                a_regs = []
                for mb in cutlass.range_constexpr(active):
                    a_regs.append(ldmatrix_m8n8x4_b16(a_addr_q + Int32(4096 * mb)))
                for jj in cutlass.range_constexpr(jj_count):
                    # Decode to the two code words first, so the tile words die before the next
                    # fragment's words load (behind this fragment's FP16 conversion and HMMA).
                    if cutlass.const_expr(extended):
                        addr = bc_q + t_off + Int32((q % 4) * row_bytes + jj * tile_bytes)
                        r0, r1 = fitq_a16_codes(addr, lane, kind)
                    else:
                        r0, r1 = fitq_q_to_codes(p_c, c_c, f_c, qc, kind, False)
                    if cutlass.const_expr(q == 3 and jj + 1 == jj_count):
                        _fence_proxy_async_shared_cta()
                        _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot0 * Int32(_BARRIER_BYTES))
                        _mbar_wait(
                            base + Int32(self.ws_bar_bc_full) + slot1 * Int32(_BARRIER_BYTES),
                            ((unit0 + Int32(1)) // Int32(nc)) & Int32(1),
                        )
                    if cutlass.const_expr(not extended and (jj + 1 < jj_count or q < 7)):
                        next_q = q + (jj + 1) // jj_count
                        bc_n = bc0 if cutlass.const_expr(next_q < 4) else bc1
                        disp = Int32((next_q % 4) * row_bytes + ((jj + 1) % jj_count) * tile_bytes)
                        p_c = ld_shared_u32(bc_n + off_p + disp)
                        c_c = ld_shared_u32(bc_n + off_c + disp)
                        f_c = c_c
                        if cutlass.const_expr(has_fine):
                            f_c = ld_shared_u32(bc_n + off_f + disp)
                    b_frag = fitq_q_codes_to_half2x4(r0, r1, kind)
                    self._ws_mma_step(active, mb_count, chain, jj, acc, a_regs, b_frag)

            _fence_proxy_async_shared_cta()
            _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot1 * Int32(_BARRIER_BYTES))
            _mbar_arrive(base + Int32(self.ws_bar_a_empty) + a_slot * Int32(_BARRIER_BYTES))
            step += Int32(8)
            blk += Int32(1)
            b += Int32(1)
        return step, blk

    @cute.jit
    def _ws_fold_syav_zero_point(self, active: cutlass.Constexpr, acc, zacc):
        """Each chain's zero-point row sums into its accumulators, before the
        store folds the chains (the cooperative kernel's per-warp fold)."""
        mb_count = self.ws_mb
        for chain in cutlass.range_constexpr(2):
            for mb in cutlass.range_constexpr(active):
                z = (chain * mb_count + mb) * 2
                for jj in cutlass.range_constexpr(2):
                    for h in cutlass.range_constexpr(2):
                        o = (((chain * mb_count + mb) * 2 + jj) * 2 + h) * 4
                        acc[o][0] = acc[o][0] + zacc[z][0]
                        acc[o + 1][0] = acc[o + 1][0] + zacc[z][0]
                        acc[o + 2][0] = acc[o + 2][0] + zacc[z + 1][0]
                        acc[o + 3][0] = acc[o + 3][0] + zacc[z + 1][0]

    @cute.jit
    def _ws_kloop_syav(
        self,
        tier_idx: cutlass.Constexpr,
        active: cutlass.Constexpr,
        k_size: Int32,
        acc,
        zacc,
        base: Int32,
        tid: Int32,
        step: Int32,
        blk: Int32,
        ti: Int32,
    ):
        """Pipelined half-step interleaved FITQ SyAv (t2/t3) A16 K loop (SM121)."""
        bits = self.ws_bits[tier_idx]
        kind = FITQ_T2 if cutlass.const_expr(bits == 2) else FITQ_T3
        tile_bytes = 32 * bits
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        na = self.ws_a_stages
        nc = self.ws_bc_stages
        mb_count = self.ws_mb
        blocks = Int32(k_size // 128)
        row_bytes = self.ws_n16 * tile_bytes
        lrow = lane & Int32(15)
        lrow7 = lane & Int32(7)
        lchunk = lane >> Int32(4)

        sw0, sw1, sw2, so0, so1, scross = fitq_syav_lane_layout(lane, kind)
        sw0_b = sw0 * Int32(4)
        sw1_b = sw1 * Int32(4)
        sw2_b = sw2 * Int32(4)
        sk0, sk1 = fitq_syav_lane_keys(lane)
        t_off0 = (cw * Int32(2)) * Int32(tile_bytes)
        t_off1 = (cw * Int32(2) + Int32(1)) * Int32(tile_bytes)

        one_pair = self.ws_consumer_warps >= 2 * mb_count
        z_regs = 2 if one_pair else 4
        for i in cutlass.range_constexpr(z_regs):
            zacc[i][0] = cutlass.Float32(0.0)
        my_chain = cw & Int32(1)
        my_mb = (cw >> Int32(1)) if cutlass.const_expr(one_pair) else cw
        zp = Uint32(FITQ_SYAV_ZERO_POINT * 0x10001)

        b = Int32(0)
        while b < blocks:
            a_slot = blk % Int32(na)
            unit0 = step >> Int32(2)
            slot0 = unit0 % Int32(nc)
            slot1 = (unit0 + Int32(1)) % Int32(nc)
            _mbar_wait(
                base + Int32(self.ws_bar_bc_full) + slot0 * Int32(_BARRIER_BYTES),
                (unit0 // Int32(nc)) & Int32(1),
            )
            _mbar_wait(
                base + Int32(self.ws_bar_a_full) + a_slot * Int32(_BARRIER_BYTES),
                (blk // Int32(na)) & Int32(1),
            )
            a_base = base + Int32(self.ws_a_off) + a_slot * Int32(self.ws_a_slot)
            a_row_base = a_base + lrow * Int32(256)
            bc0 = base + Int32(self.ws_bc_off) + slot0 * Int32(self.ws_bc_slot)
            bc1 = base + Int32(self.ws_bc_off) + slot1 * Int32(self.ws_bc_slot)

            tile_p = bc0 + t_off0
            t0_c = ld_shared_u32(tile_p + sw0_b)
            t1_c = ld_shared_u32(tile_p + sw1_b)
            t2_c = t1_c
            if cutlass.const_expr(scross is not None):
                if scross:
                    t2_c = ld_shared_u32(tile_p + sw2_b)

            for q in cutlass.range_constexpr(8):
                chain = (q % 4) // 2
                row_addr = (bc0 if cutlass.const_expr(q < 4) else bc1) + Int32((q % 4) * row_bytes)
                c = Int32(2 * q) + lchunk
                pos = (c & Int32(8)) | ((c & Int32(7)) ^ lrow7)
                a_addr_q = a_row_base + pos * Int32(16)
                a_regs = []
                for mb in cutlass.range_constexpr(active):
                    a_regs.append(ldmatrix_m8n8x4_b16(a_addr_q + Int32(4096 * mb)))
                if cutlass.const_expr(q == 7):
                    _mbar_arrive(base + Int32(self.ws_bar_a_empty) + a_slot * Int32(_BARRIER_BYTES))

                x0_0, x1_0 = fitq_syav_windows(t0_c, t1_c, t2_c, so0, so1, scross, kind)
                tile1 = row_addr + t_off1
                t0_c = ld_shared_u32(tile1 + sw0_b)
                t1_c = ld_shared_u32(tile1 + sw1_b)
                t2_c = t1_c
                if cutlass.const_expr(scross is not None):
                    if scross:
                        t2_c = ld_shared_u32(tile1 + sw2_b)
                b0, b1 = _fitq_syav_win_to_half2x2(x0_0, sk0)
                self._ws_mma_half(active, mb_count, chain, 0, 0, acc, a_regs, b0, b1)
                b2, b3 = _fitq_syav_win_to_half2x2(x1_0, sk1)
                self._ws_mma_half(active, mb_count, chain, 0, 1, acc, a_regs, b2, b3)

                x0_1, x1_1 = fitq_syav_windows(t0_c, t1_c, t2_c, so0, so1, scross, kind)
                if cutlass.const_expr(q == 3):
                    _fence_proxy_async_shared_cta()
                    _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot0 * Int32(_BARRIER_BYTES))
                    _mbar_wait(
                        base + Int32(self.ws_bar_bc_full) + slot1 * Int32(_BARRIER_BYTES),
                        ((unit0 + Int32(1)) // Int32(nc)) & Int32(1),
                    )
                elif cutlass.const_expr(q == 7):
                    _fence_proxy_async_shared_cta()
                    _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot1 * Int32(_BARRIER_BYTES))
                if cutlass.const_expr(q < 7):
                    nq = q + 1
                    n_row = (bc0 if cutlass.const_expr(nq < 4) else bc1) + Int32((nq % 4) * row_bytes)
                    ntile0 = n_row + t_off0
                    t0_c = ld_shared_u32(ntile0 + sw0_b)
                    t1_c = ld_shared_u32(ntile0 + sw1_b)
                    t2_c = t1_c
                    if cutlass.const_expr(scross is not None):
                        if scross:
                            t2_c = ld_shared_u32(ntile0 + sw2_b)
                b0, b1 = _fitq_syav_win_to_half2x2(x0_1, sk0)
                self._ws_mma_half(active, mb_count, chain, 1, 0, acc, a_regs, b0, b1)
                b2, b3 = _fitq_syav_win_to_half2x2(x1_1, sk1)
                self._ws_mma_half(active, mb_count, chain, 1, 1, acc, a_regs, b2, b3)

                if cutlass.const_expr(one_pair):
                    if my_chain == Int32(chain):
                        for mb in cutlass.range_constexpr(active):
                            if my_mb == Int32(mb):
                                zd0, _zd1, zd2, _zd3 = f16_mma_m16n8k16_f32(
                                    zacc[0][0], zacc[0][0], zacc[1][0], zacc[1][0],
                                    a_regs[mb][0], a_regs[mb][1], a_regs[mb][2], a_regs[mb][3],
                                    zp, zp,
                                )
                                zacc[0][0] = zd0
                                zacc[1][0] = zd2
                else:
                    for mb in cutlass.range_constexpr(active):
                        if my_mb == Int32(mb):
                            if cutlass.const_expr(chain == 0):
                                zd0, _zd1, zd2, _zd3 = f16_mma_m16n8k16_f32(
                                    zacc[0][0], zacc[0][0], zacc[1][0], zacc[1][0],
                                    a_regs[mb][0], a_regs[mb][1], a_regs[mb][2], a_regs[mb][3],
                                    zp, zp,
                                )
                                zacc[0][0] = zd0
                                zacc[1][0] = zd2
                            else:
                                zd0, _zd1, zd2, _zd3 = f16_mma_m16n8k16_f32(
                                    zacc[2][0], zacc[2][0], zacc[3][0], zacc[3][0],
                                    a_regs[mb][0], a_regs[mb][1], a_regs[mb][2], a_regs[mb][3],
                                    zp, zp,
                                )
                                zacc[2][0] = zd0
                                zacc[3][0] = zd2

            step += Int32(8)
            blk += Int32(1)
            b += Int32(1)

        zsmem_base = base + Int32(self.ws_zsmem_off) + (ti & Int32(1)) * Int32(self.ws_zsmem_bank)
        row_id = lane >> Int32(2)
        if (lane & Int32(3)) == Int32(0) and my_mb < Int32(active):
            if cutlass.const_expr(one_pair):
                z_idx = (my_chain * Int32(mb_count) + my_mb) * Int32(16) + row_id
                st_shared_f32(zsmem_base + z_idx * Int32(4), zacc[0][0])
                st_shared_f32(zsmem_base + (z_idx + Int32(8)) * Int32(4), zacc[1][0])
            else:
                z_idx0 = my_mb * Int32(16) + row_id
                z_idx1 = (Int32(mb_count) + my_mb) * Int32(16) + row_id
                st_shared_f32(zsmem_base + z_idx0 * Int32(4), zacc[0][0])
                st_shared_f32(zsmem_base + (z_idx0 + Int32(8)) * Int32(4), zacc[1][0])
                st_shared_f32(zsmem_base + z_idx1 * Int32(4), zacc[2][0])
                st_shared_f32(zsmem_base + (z_idx1 + Int32(8)) * Int32(4), zacc[3][0])
        if cutlass.const_expr(self.ws_n == 256):
            _consumer_bar_sync()
        elif cutlass.const_expr(self.ws_n == 192):
            _consumer_bar_sync_192()
        else:
            _consumer_bar_sync_128()
        for chain in cutlass.range_constexpr(2):
            for mb in cutlass.range_constexpr(active):
                z_off_b = (Int32((chain * mb_count + mb) * 16) + row_id) * Int32(4)
                z0 = ld_shared_f32(zsmem_base + z_off_b)
                z1 = ld_shared_f32(zsmem_base + z_off_b + Int32(32))
                for jj in cutlass.range_constexpr(2):
                    for h in cutlass.range_constexpr(2):
                        o = (((chain * mb_count + mb) * 2 + jj) * 2 + h) * 4
                        acc[o][0] = acc[o][0] + z0
                        acc[o + 1][0] = acc[o + 1][0] + z0
                        acc[o + 2][0] = acc[o + 2][0] + z1
                        acc[o + 3][0] = acc[o + 3][0] + z1
        return step, blk

    @cute.jit
    def _ws_kloop(
        self,
        is_fc1: cutlass.Constexpr,
        tier_idx: cutlass.Constexpr,
        active: cutlass.Constexpr,
        k_size: Int32,
        acc,
        base: Int32,
        lut_addr: Int64,
        tid: Int32,
        step: Int32,
        blk: Int32,
        zacc=None,
    ):
        """One tile's K loop. Each 128-wide block waits once for its A slot
        and both compressed units, then runs eight K16 steps
        (window loads, t256 decode of this warp's two N16 records, ldmatrix of
        the ``active`` occupied M16 fragments, MMAs into the step's chain) and
        releases the slots."""
        bits = self.ws_bits[tier_idx]
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        na = self.ws_a_stages
        nc = self.ws_bc_stages
        mb_count = self.ws_mb
        blocks = Int32(k_size // 128)
        row_bytes = self.ws_n16 * trellis_tile_bytes(bits)
        lrow = lane & Int32(15)
        lrow7 = lane & Int32(7)
        lchunk = lane >> Int32(4)
        gemm = (self.tier0, self.tier1)[tier_idx].fc2
        if cutlass.const_expr(is_fc1):
            gemm = (self.tier0, self.tier1)[tier_idx].fc1
        syav = bool(gemm.fitq_syav)
        fitq_fast = (
            gemm.fitq
            and not syav
            and "nodecode" not in self.ws_exp
            and "nomma" not in self.ws_exp
        )
        if cutlass.const_expr(syav):
            if cutlass.const_expr(zacc is None):
                raise ValueError("FITQ SyAv WS K loop needs zero-point accumulators")
            kind = FITQ_T2 if cutlass.const_expr(bits == 2) else FITQ_T3
            sw0, sw1, sw2, so0, so1, scross = fitq_syav_lane_layout(lane, kind)
            sw0_b = sw0 * Int32(4)
            sw1_b = sw1 * Int32(4)
            sw2_b = sw2 * Int32(4)
            sk0, sk1 = fitq_syav_lane_keys(lane)
            for i in cutlass.range_constexpr(4 * mb_count):
                zacc[i][0] = cutlass.Float32(0.0)
        if cutlass.const_expr(fitq_fast):
            kind = self.ws_codes[tier_idx]
            ci, pi, fi = fitq_lane_words(lane, kind)
            ci_b = ci * Int32(4)
            pi_b = pi * Int32(4)
            fi_b = fi * Int32(4)
            _, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh = fitq_lane_decode_consts(lane)
        b = Int32(0)
        while b < blocks:
            a_slot = blk % Int32(na)
            unit0 = step >> Int32(2)
            slot0 = unit0 % Int32(nc)
            slot1 = (unit0 + Int32(1)) % Int32(nc)
            _mbar_wait(
                base + Int32(self.ws_bar_bc_full) + slot0 * Int32(_BARRIER_BYTES),
                (unit0 // Int32(nc)) & Int32(1),
            )
            _mbar_wait(
                base + Int32(self.ws_bar_bc_full) + slot1 * Int32(_BARRIER_BYTES),
                ((unit0 + Int32(1)) // Int32(nc)) & Int32(1),
            )
            _mbar_wait(
                base + Int32(self.ws_bar_a_full) + a_slot * Int32(_BARRIER_BYTES),
                (blk // Int32(na)) & Int32(1),
            )
            a_base = base + Int32(self.ws_a_off) + a_slot * Int32(self.ws_a_slot)
            a_row_base = a_base + lrow * Int32(256)
            bc0 = base + Int32(self.ws_bc_off) + slot0 * Int32(self.ws_bc_slot)
            bc1 = base + Int32(self.ws_bc_off) + slot1 * Int32(self.ws_bc_slot)
            for q in cutlass.range_constexpr(8):
                chain = (q % 4) // 2
                row_addr = (bc0 if cutlass.const_expr(q < 4) else bc1) + Int32((q % 4) * row_bytes)
                c = Int32(2 * q) + lchunk
                pos = (c & Int32(8)) | ((c & Int32(7)) ^ lrow7)
                a_addr_q = a_row_base + pos * Int32(16)
                if cutlass.const_expr(syav):
                    self._ws_kloop_step_syav(
                        bits, active, mb_count, chain, acc, zacc, a_addr_q, row_addr, cw,
                        sw0_b, sw1_b, sw2_b, so0, so1, scross, sk0, sk1,
                    )
                elif cutlass.const_expr(fitq_fast):
                    self._ws_kloop_step_fitq(
                        bits, active, mb_count, chain, acc, a_addr_q, row_addr, cw,
                        ci_b, pi_b, fi_b, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh,
                    )
                else:
                    self._ws_kloop_step(
                        gemm, bits, active, mb_count, chain, acc, a_addr_q, row_addr, lane,
                        cw, lut_addr,
                    )
            _fence_proxy_async_shared_cta()
            _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot0 * Int32(_BARRIER_BYTES))
            _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot1 * Int32(_BARRIER_BYTES))
            _mbar_arrive(base + Int32(self.ws_bar_a_empty) + a_slot * Int32(_BARRIER_BYTES))
            step += Int32(8)
            blk += Int32(1)
            b += Int32(1)
        if cutlass.const_expr(syav):
            self._ws_fold_syav_zero_point(active, acc, zacc)
        return step, blk

    @cute.jit
    def _ws_kloop_a8(
        self,
        is_fc1: cutlass.Constexpr,
        tier_idx: cutlass.Constexpr,
        active: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        facc,
        iacc,
        base: Int32,
        lut_addr: Int64,
        tid: Int32,
        step: Int32,
        blk: Int32,
        header_blocks: Int32 | None = None,
        coop_valid: Int32 | None = None,
    ):
        """A8 K loop: per 128-wide block, four K32 steps of (decode two K16
        records per N16 pair -> int8, one ldmatrix.x4 per occupied M16, IMMA
        into magic-initialised int32 block sums), then one fp32 rescale by the
        rows' block scales. ``header_blocks`` is the block count read from the
        tile header (``ws_a8_header_k``) instead of the constant K."""
        bits = self.ws_bits[tier_idx]
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        na = self.ws_a_stages
        nc = self.ws_bc_stages
        blocks = Int32(k_size // 128)
        if cutlass.const_expr(header_blocks is not None):
            blocks = header_blocks
        row_bytes = self.ws_n16 * trellis_tile_bytes(bits)
        lrow = (lane & Int32(7)) | (((lane >> Int32(3)) & Int32(1)) << Int32(3))
        lchunk = lane >> Int32(4)
        magic = Uint32(A8_MAGIC_BITS)
        if cutlass.const_expr(
            self.ws_fitq and "nodecode" not in self.ws_exp and "nomma" not in self.ws_exp
        ):
            kind = self.ws_codes[tier_idx]
            tile_bytes = 32 * bits
            ci, pi, fi = fitq_lane_words(lane, kind)
            ci_b = ci * Int32(4)
            pi_b = pi * Int32(4)
            fi_b = fi * Int32(4)
            _, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh = fitq_lane_decode_consts(lane)
            if cutlass.const_expr(kind == FITQ_T6):
                rb = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(2 * active)]
                for i in cutlass.range_constexpr(2 * active):
                    rb[i][0] = cutlass.Float32(0.0)
            b = Int32(0)
            while b < blocks:
                a_slot = blk % Int32(na)
                unit0 = step >> Int32(2)
                slot0 = unit0 % Int32(nc)
                slot1 = (unit0 + Int32(1)) % Int32(nc)
                _mbar_wait(
                    base + Int32(self.ws_bar_bc_full) + slot0 * Int32(_BARRIER_BYTES),
                    (unit0 // Int32(nc)) & Int32(1),
                )
                _mbar_wait(
                    base + Int32(self.ws_bar_a_full) + a_slot * Int32(_BARRIER_BYTES),
                    (blk // Int32(na)) & Int32(1),
                )
                a_base = base + Int32(self.ws_a_off) + a_slot * Int32(self.ws_a_slot)
                bc0 = base + Int32(self.ws_bc_off) + slot0 * Int32(self.ws_bc_slot)
                bc1 = base + Int32(self.ws_bc_off) + slot1 * Int32(self.ws_bc_slot)
                for ks in cutlass.range_constexpr(4):
                    if cutlass.const_expr(ks == 2):
                        _fence_proxy_async_shared_cta()
                        _mbar_arrive(
                            base + Int32(self.ws_bar_bc_empty) + slot0 * Int32(_BARRIER_BYTES)
                        )
                        _mbar_wait(
                            base + Int32(self.ws_bar_bc_full) + slot1 * Int32(_BARRIER_BYTES),
                            ((unit0 + Int32(1)) // Int32(nc)) & Int32(1),
                        )
                    a_regs = []
                    for mb in cutlass.range_constexpr(active):
                        row = Int32(16 * mb) + lrow
                        c = Int32(2 * ks) + lchunk
                        pos = (c ^ row) & Int32(7)
                        a_regs.append(
                            ldmatrix_m8n8x4_b16(a_base + row * Int32(256) + pos * Int32(16))
                        )
                    q0 = 2 * ks
                    q1 = 2 * ks + 1
                    row_addr0 = (bc0 if cutlass.const_expr(q0 < 4) else bc1) + Int32(
                        (q0 % 4) * row_bytes
                    )
                    row_addr1 = (bc0 if cutlass.const_expr(q1 < 4) else bc1) + Int32(
                        (q1 % 4) * row_bytes
                    )
                    for jj in cutlass.range_constexpr(2):
                        t_off = (cw * Int32(2) + Int32(jj)) * Int32(tile_bytes)
                        t0 = row_addr0 + t_off
                        p0 = ld_shared_u32(t0 + pi_b)
                        if cutlass.const_expr(bits == 4):
                            c0w, f0w = ld_shared_v2_u32(t0 + ci_b)
                        else:
                            c0w = ld_shared_u32(t0 + ci_b)
                            f0w = ld_shared_u32(t0 + fi_b)
                        b0_q0, b1_q0 = fitq_split_to_s8x4x2_hoisted(
                            c0w, p0, f0w, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh, kind
                        )
                        t1 = row_addr1 + t_off
                        p1 = ld_shared_u32(t1 + pi_b)
                        if cutlass.const_expr(bits == 4):
                            c1w, f1w = ld_shared_v2_u32(t1 + ci_b)
                        else:
                            c1w = ld_shared_u32(t1 + ci_b)
                            f1w = ld_shared_u32(t1 + fi_b)
                        b0_q1, b1_q1 = fitq_split_to_s8x4x2_hoisted(
                            c1w, p1, f1w, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh, kind
                        )
                        for mb in cutlass.range_constexpr(active):
                            for h in cutlass.range_constexpr(2):
                                o = ((mb * 2 + jj) * 2 + h) * 4
                                if cutlass.const_expr(ks == 0):
                                    c0 = magic
                                    c1 = magic
                                    c2 = magic
                                    c3 = magic
                                else:
                                    c0 = iacc[o][0]
                                    c1 = iacc[o + 1][0]
                                    c2 = iacc[o + 2][0]
                                    c3 = iacc[o + 3][0]
                                bw0 = b0_q0 if cutlass.const_expr(h == 0) else b1_q0
                                bw1 = b0_q1 if cutlass.const_expr(h == 0) else b1_q1
                                d0, d1, d2, d3 = imma_m16n8k32_s8(
                                    c0, c1, c2, c3,
                                    a_regs[mb][0], a_regs[mb][1], a_regs[mb][2], a_regs[mb][3],
                                    bw0, bw1,
                                )
                                iacc[o][0] = d0
                                iacc[o + 1][0] = d1
                                iacc[o + 2][0] = d2
                                iacc[o + 3][0] = d3
                _fence_proxy_async_shared_cta()
                _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot1 * Int32(_BARRIER_BYTES))
                for mb in cutlass.range_constexpr(active):
                    r0 = Int32(16 * mb) + (lane >> Int32(2))
                    s0 = ld_shared_f32(a_base + r0 * Int32(256) + Int32(128))
                    s1 = ld_shared_f32(a_base + (r0 + Int32(8)) * Int32(256) + Int32(128))
                    if cutlass.const_expr(kind == FITQ_T6):
                        s0 = s0 * cutlass.Float32(2.0)
                        s1 = s1 * cutlass.Float32(2.0)
                        rb[2 * mb][0] = rb[2 * mb][0] + ld_shared_f32(
                            a_base + r0 * Int32(256) + Int32(132)
                        )
                        rb[2 * mb + 1][0] = rb[2 * mb + 1][0] + ld_shared_f32(
                            a_base + (r0 + Int32(8)) * Int32(256) + Int32(132)
                        )
                    for jj in cutlass.range_constexpr(2):
                        for h in cutlass.range_constexpr(2):
                            o = ((mb * 2 + jj) * 2 + h) * 4
                            facc[o][0] = a8_rescale(facc[o][0], iacc[o][0], s0)
                            facc[o + 1][0] = a8_rescale(facc[o + 1][0], iacc[o + 1][0], s0)
                            facc[o + 2][0] = a8_rescale(facc[o + 2][0], iacc[o + 2][0], s1)
                            facc[o + 3][0] = a8_rescale(facc[o + 3][0], iacc[o + 3][0], s1)
                _mbar_arrive(base + Int32(self.ws_bar_a_empty) + a_slot * Int32(_BARRIER_BYTES))
                step += Int32(8)
                blk += Int32(1)
                b += Int32(1)
            if cutlass.const_expr(kind == FITQ_T6):
                for mb in cutlass.range_constexpr(active):
                    rb0 = rb[2 * mb][0]
                    rb1 = rb[2 * mb + 1][0]
                    for jj in cutlass.range_constexpr(2):
                        for h in cutlass.range_constexpr(2):
                            o = ((mb * 2 + jj) * 2 + h) * 4
                            facc[o][0] = facc[o][0] + rb0
                            facc[o + 1][0] = facc[o + 1][0] + rb0
                            facc[o + 2][0] = facc[o + 2][0] + rb1
                            facc[o + 3][0] = facc[o + 3][0] + rb1
        else:
            njj = self.ws_jj
            b = Int32(0)
            while b < blocks:
                a_slot = blk % Int32(na)
                if cutlass.const_expr(coop_valid is not None):
                    self._ws_coop_rotate(active, base, a_slot, blk, tid, coop_valid)
                unit0 = step >> Int32(2)
                slot0 = unit0 % Int32(nc)
                slot1 = (unit0 + Int32(1)) % Int32(nc)
                _mbar_wait(
                    base + Int32(self.ws_bar_bc_full) + slot0 * Int32(_BARRIER_BYTES),
                    (unit0 // Int32(nc)) & Int32(1),
                )
                _mbar_wait(
                    base + Int32(self.ws_bar_bc_full) + slot1 * Int32(_BARRIER_BYTES),
                    ((unit0 + Int32(1)) // Int32(nc)) & Int32(1),
                )
                _mbar_wait(
                    base + Int32(self.ws_bar_a_full) + a_slot * Int32(_BARRIER_BYTES),
                    (blk // Int32(na)) & Int32(1),
                )
                a_base = base + Int32(self.ws_a_off) + a_slot * Int32(self.ws_a_slot)
                s_base = base + Int32(self.ws_s_off) + a_slot * Int32(self.ws_s_slot)
                bc0 = base + Int32(self.ws_bc_off) + slot0 * Int32(self.ws_bc_slot)
                bc1 = base + Int32(self.ws_bc_off) + slot1 * Int32(self.ws_bc_slot)
                for ks in cutlass.range_constexpr(4):
                    b8 = [[[None, None], [None, None]] for _ in range(njj)]
                    for qq in cutlass.range_constexpr(2):
                        q = 2 * ks + qq
                        row_addr = bc0 + Int32((q % 4) * row_bytes)
                        if cutlass.const_expr(q >= 4):
                            row_addr = bc1 + Int32((q % 4) * row_bytes)
                        gemm = (self.tier0, self.tier1)[tier_idx].fc2
                        if cutlass.const_expr(is_fc1):
                            gemm = (self.tier0, self.tier1)[tier_idx].fc1
                        for jj in cutlass.range_constexpr(njj):
                            wa, wb = self._ws_windows(
                                gemm, row_addr, cw * Int32(njj) + Int32(jj), lane, bits
                            )
                            frag = cute.make_rmem_tensor((2, 2), Uint32)
                            if cutlass.const_expr("nodecode" in self.ws_exp):
                                frag[0, 0] = wa
                                frag[0, 1] = wb
                                frag[1, 0] = wa
                                frag[1, 1] = wb
                            else:
                                gemm._scaled_dequant_b_fragment_trellis256_bits(
                                    frag, wa, wb, lut_addr, bits
                                )
                            b8[jj][0][qq] = f16x2_pair_to_s8x4(frag[0, 0], frag[0, 1])
                            b8[jj][1][qq] = f16x2_pair_to_s8x4(frag[1, 0], frag[1, 1])
                    a_regs = []
                    for mb in cutlass.range_constexpr(active):
                        row = Int32(16 * mb) + lrow
                        c = Int32(2 * ks) + lchunk
                        pos = (c ^ row) & Int32(7)
                        a_regs.append(ldmatrix_m8n8x4_b16(a_base + row * Int32(256) + pos * Int32(16)))
                    for jj in cutlass.range_constexpr(0 if "nomma" in self.ws_exp else njj):
                        for mb in cutlass.range_constexpr(active):
                            for h in cutlass.range_constexpr(2):
                                o = ((mb * njj + jj) * 2 + h) * 4
                                if cutlass.const_expr(ks == 0):
                                    c0 = magic
                                    c1 = magic
                                    c2 = magic
                                    c3 = magic
                                else:
                                    c0 = iacc[o][0]
                                    c1 = iacc[o + 1][0]
                                    c2 = iacc[o + 2][0]
                                    c3 = iacc[o + 3][0]
                                d0, d1, d2, d3 = imma_m16n8k32_s8(
                                    c0, c1, c2, c3,
                                    a_regs[mb][0], a_regs[mb][1], a_regs[mb][2], a_regs[mb][3],
                                    b8[jj][h][0], b8[jj][h][1],
                                )
                                iacc[o][0] = d0
                                iacc[o + 1][0] = d1
                                iacc[o + 2][0] = d2
                                iacc[o + 3][0] = d3
                _fence_proxy_async_shared_cta()
                _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot0 * Int32(_BARRIER_BYTES))
                _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot1 * Int32(_BARRIER_BYTES))
                if cutlass.const_expr("nomma" not in self.ws_exp):
                    for mb in cutlass.range_constexpr(active):
                        r0 = Int32(16 * mb) + (lane >> Int32(2))
                        s0 = ld_shared_f32(s_base + r0 * Int32(4))
                        s1 = ld_shared_f32(s_base + (r0 + Int32(8)) * Int32(4))
                        for jj in cutlass.range_constexpr(njj):
                            for h in cutlass.range_constexpr(2):
                                o = ((mb * njj + jj) * 2 + h) * 4
                                facc[o][0] = a8_rescale(facc[o][0], iacc[o][0], s0)
                                facc[o + 1][0] = a8_rescale(facc[o + 1][0], iacc[o + 1][0], s0)
                                facc[o + 2][0] = a8_rescale(facc[o + 2][0], iacc[o + 2][0], s1)
                                facc[o + 3][0] = a8_rescale(facc[o + 3][0], iacc[o + 3][0], s1)
                _mbar_arrive(base + Int32(self.ws_bar_a_empty) + a_slot * Int32(_BARRIER_BYTES))
                step += Int32(8)
                blk += Int32(1)
                b += Int32(1)
        return step, blk

    @cute.jit
    def _ws_kloop_ernie_k4_pipe(
        self,
        is_fc1: cutlass.Constexpr,
        tier_idx: cutlass.Constexpr,
        active: cutlass.Constexpr,
        k_size: Int32,
        acc,
        base: Int32,
        lut_addr: Int64,
        tid: Int32,
        step: Int32,
        blk: Int32,
    ):
        """Pipelined SM120 ERNIE K4/K5 consumer K-loop with early slot0 release at q==3."""
        bits = self.ws_bits[tier_idx]
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        na = self.ws_a_stages
        nc = self.ws_bc_stages
        mb_count = self.ws_mb
        blocks = Int32(k_size // 128)
        row_bytes = self.ws_n16 * trellis_tile_bytes(bits)
        lrow = lane & Int32(15)
        lrow7 = lane & Int32(7)
        lchunk = lane >> Int32(4)
        prev_lane = (lane + Int32(31)) & Int32(31)
        gemm = (self.tier0, self.tier1)[tier_idx].fc2
        if cutlass.const_expr(is_fc1):
            gemm = (self.tier0, self.tier1)[tier_idx].fc1
        is_k4_mul1 = (
            bits == 4
            and gemm.trellis_codebook == "mul1"
            and gemm.is_fp16
            and "nodecode" not in self.ws_exp
            and "nomma" not in self.ws_exp
        )
        b_col_off = (cw * Int32(2) * Int32(32) + lane) * Int32(4)

        b = Int32(0)
        while b < blocks:
            a_slot = blk % Int32(na)
            unit0 = step >> Int32(2)
            slot0 = unit0 % Int32(nc)
            slot1 = (unit0 + Int32(1)) % Int32(nc)
            _mbar_wait(
                base + Int32(self.ws_bar_bc_full) + slot0 * Int32(_BARRIER_BYTES),
                (unit0 // Int32(nc)) & Int32(1),
            )
            _mbar_wait(
                base + Int32(self.ws_bar_a_full) + a_slot * Int32(_BARRIER_BYTES),
                (blk // Int32(na)) & Int32(1),
            )
            a_base = base + Int32(self.ws_a_off) + a_slot * Int32(self.ws_a_slot)
            a_row_base = a_base + lrow * Int32(256)
            bc0 = base + Int32(self.ws_bc_off) + slot0 * Int32(self.ws_bc_slot)
            bc1 = base + Int32(self.ws_bc_off) + slot1 * Int32(self.ws_bc_slot)
            if cutlass.const_expr(is_k4_mul1):
                bw0 = ld_shared_u32(bc0 + b_col_off)
                bw1 = ld_shared_u32(bc0 + b_col_off + Int32(128))
                for q in cutlass.range_constexpr(8):
                    chain = (q % 4) // 2
                    c = Int32(2 * q) + lchunk
                    pos = (c & Int32(8)) | ((c & Int32(7)) ^ lrow7)
                    a_addr_q = a_row_base + pos * Int32(16)
                    a_regs = []
                    for mb in cutlass.range_constexpr(active):
                        a_regs.append(ldmatrix_m8n8x4_b16(a_addr_q + Int32(4096 * mb)))
                    aw0 = cute.arch.shuffle_sync(bw0, prev_lane)
                    b_frag0 = packed_dequant_trellis_mul1_k4_bw_aw_to_half2x4(bw0, aw0)
                    aw1 = cute.arch.shuffle_sync(bw1, prev_lane)
                    if cutlass.const_expr(q == 3):
                        _fence_proxy_async_shared_cta()
                        _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot0 * Int32(_BARRIER_BYTES))
                        _mbar_wait(
                            base + Int32(self.ws_bar_bc_full) + slot1 * Int32(_BARRIER_BYTES),
                            ((unit0 + Int32(1)) // Int32(nc)) & Int32(1),
                        )
                    if cutlass.const_expr(q < 7):
                        row_addr_nxt = (
                            (bc0 if cutlass.const_expr(q + 1 < 4) else bc1)
                            + Int32(((q + 1) % 4) * row_bytes)
                        )
                        bw0_nxt = ld_shared_u32(row_addr_nxt + b_col_off)
                        bw1_nxt = ld_shared_u32(row_addr_nxt + b_col_off + Int32(128))
                    self._ws_mma_step(active, mb_count, chain, 0, acc, a_regs, b_frag0)
                    b_frag1 = packed_dequant_trellis_mul1_k4_bw_aw_to_half2x4(bw1, aw1)
                    self._ws_mma_step(active, mb_count, chain, 1, acc, a_regs, b_frag1)
                    if cutlass.const_expr(q < 7):
                        bw0 = bw0_nxt
                        bw1 = bw1_nxt
            else:
                for q in cutlass.range_constexpr(8):
                    if cutlass.const_expr(q == 4):
                        _fence_proxy_async_shared_cta()
                        _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot0 * Int32(_BARRIER_BYTES))
                        _mbar_wait(
                            base + Int32(self.ws_bar_bc_full) + slot1 * Int32(_BARRIER_BYTES),
                            ((unit0 + Int32(1)) // Int32(nc)) & Int32(1),
                        )
                    chain = (q % 4) // 2
                    row_addr = (bc0 if cutlass.const_expr(q < 4) else bc1) + Int32((q % 4) * row_bytes)
                    c = Int32(2 * q) + lchunk
                    pos = (c & Int32(8)) | ((c & Int32(7)) ^ lrow7)
                    a_addr_q = a_row_base + pos * Int32(16)
                    self._ws_kloop_step(
                        gemm, bits, active, mb_count, chain, acc, a_addr_q, row_addr, lane,
                        cw, lut_addr,
                    )
            _fence_proxy_async_shared_cta()
            _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot1 * Int32(_BARRIER_BYTES))
            _mbar_arrive(base + Int32(self.ws_bar_a_empty) + a_slot * Int32(_BARRIER_BYTES))
            step += Int32(8)
            blk += Int32(1)
            b += Int32(1)
        return step, blk

    @cute.jit
    def _ws_store(
        self,
        active: cutlass.Constexpr,
        n_total: cutlass.Constexpr,
        acc,
        tid: Int32,
        hdr: Int32,
        nt: Int32,
        valid: Int32,
        scale: cutlass.Float32,
        c_out: cute.Tensor,
        row_scales: Int64 | None = None,
        zp_base: Int32 | None = None,
        is_fc2_bf16: cutlass.Constexpr = False,
        scale_lane=None,
    ):
        """fp16((chain0 + chain1) * scale) for the warp's 32 columns of every
        occupied row (the cooperative kernel's fold and _write_bf16x2_shared
        rounding), stored straight to the route's output row.

        A quad (4 lanes, one row) holds the row's 64 bytes as 16 f16x2 words,
        lane q owning columns 8k + 2q (k = 0..3). Two xor-shuffle stages
        transpose the quad's 4x4 words so lane q owns columns 8q..8q+7 and
        writes them as one 16-byte store: full 32-byte sectors instead of
        16-byte halves, which GB10 pays for as read-modify-write traffic."""
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        q = lane & Int32(3)
        b0 = q & Int32(1)
        b1 = q >> Int32(1)
        mb_count = self.ws_mb
        jj_count = self.ws_jj
        jj_pairs = jj_count // 2
        warp_cols = 16 * jj_count
        col = nt * Int32(self.ws_n) + cw * Int32(warp_cols) + Int32(8) * q
        col_valid = Int32(1)
        if cutlass.const_expr(self.compact_weights and self.ws_n == 192):
            if cutlass.const_expr(self.driver.activation_is_gated):
                half_tiles = (n_total // 2 + self.ws_n - 1) // self.ws_n
                live_n = ld_shared_i32_relaxed(hdr + Int32(24))
                local_col = (nt % Int32(half_tiles)) * Int32(self.ws_n) + cw * Int32(32) + Int32(8) * q
                if cutlass.const_expr(n_total % (2 * self.ws_n) != 0):
                    col = (nt // Int32(half_tiles)) * Int32(n_total // 2) + local_col
                col_valid = (local_col < live_n).to(Int32)
            else:
                live_n = ld_shared_i32_relaxed(hdr + Int32(24))
                col_valid = (col < live_n).to(Int32)
        fitq_sc = []
        fitq_sc_u32 = []
        if cutlass.const_expr(row_scales is not None):
            sc_base = cw * Int32(warp_cols) + Int32(2) * q
            if cutlass.const_expr(scale_lane is not None):
                for w_idx in cutlass.range_constexpr(2 * jj_count):
                    word = cute.arch.shuffle_sync(scale_lane, q + Int32(4 * w_idx))
                    if cutlass.const_expr(zp_base is not None):
                        fitq_sc_u32.append(word)
                    else:
                        rs0, rs1 = f16x2_to_f32x2(word)
                        fitq_sc.append((rs0 * scale, rs1 * scale))
            elif cutlass.const_expr(zp_base is not None):
                for w_idx in cutlass.range_constexpr(2 * jj_count):
                    fitq_sc_u32.append(
                        ld_global_nc_u32(row_scales + (sc_base + Int32(8 * w_idx)).to(Int64) * Int64(2))
                    )
            else:
                for w_idx in cutlass.range_constexpr(2 * jj_count):
                    rs0, rs1 = f16x2_to_f32x2(
                        ld_global_nc_u32(row_scales + (sc_base + Int32(8 * w_idx)).to(Int64) * Int64(2))
                    )
                    fitq_sc.append((rs0 * scale, rs1 * scale))
        for mb in cutlass.range_constexpr(active):
            for rh in cutlass.range_constexpr(2):
                if cutlass.const_expr(rh == 0) or Int32(16 * mb + 8 * rh) < valid:
                    row = Int32(16 * mb + 8 * rh) + (lane >> Int32(2))
                    if cutlass.const_expr(zp_base is not None):
                        z0_row = ld_shared_f32(zp_base + row * Int32(4))
                        z1_row = ld_shared_f32(zp_base + (Int32(self.ws_m) + row) * Int32(4))
                    for jp in cutlass.range_constexpr(jj_pairs):
                        w = []
                        for jloc in cutlass.range_constexpr(2):
                            jj = 2 * jp + jloc
                            for h in cutlass.range_constexpr(2):
                                o0 = (((0 * mb_count + mb) * jj_count + jj) * 2 + h) * 4 + 2 * rh
                                o1 = (((1 * mb_count + mb) * jj_count + jj) * 2 + h) * 4 + 2 * rh
                                if cutlass.const_expr(zp_base is not None):
                                    v0 = (acc[o0][0] + z0_row) + (acc[o1][0] + z1_row)
                                    v1 = (acc[o0 + 1][0] + z0_row) + (acc[o1 + 1][0] + z1_row)
                                else:
                                    v0 = acc[o0][0] + acc[o1][0]
                                    v1 = acc[o0 + 1][0] + acc[o1 + 1][0]
                                if cutlass.const_expr(row_scales is None):
                                    if cutlass.const_expr(is_fc2_bf16):
                                        w.append(Int32(pack_f32x2_to_bfloat2_rn(v0 * scale, v1 * scale)))
                                    else:
                                        w.append(Int32(pack_f32x2_to_f16x2(v0 * scale, v1 * scale)))
                                elif cutlass.const_expr(zp_base is not None):
                                    urs0, urs1 = f16x2_to_f32x2(fitq_sc_u32[2 * jj + h])
                                    usc0 = urs0 * scale
                                    usc1 = urs1 * scale
                                    w.append(Int32(pack_f32x2_to_f16x2(v0 * usc0, v1 * usc1)))
                                else:
                                    sc0, sc1 = fitq_sc[2 * jj + h]
                                    w.append(Int32(pack_f32x2_to_f16x2(v0 * sc0, v1 * sc1)))
                        # Stage 1 (xor 2): words 2,3 of lanes 0,1 <-> words 0,1 of lanes 2,3.
                        t0 = cute.arch.shuffle_sync_bfly(cutlass.select_(b1 != Int32(0), w[0], w[2]), offset=2)
                        t1 = cute.arch.shuffle_sync_bfly(cutlass.select_(b1 != Int32(0), w[1], w[3]), offset=2)
                        w[2] = cutlass.select_(b1 != Int32(0), w[2], t0)
                        w[3] = cutlass.select_(b1 != Int32(0), w[3], t1)
                        w[0] = cutlass.select_(b1 != Int32(0), t0, w[0])
                        w[1] = cutlass.select_(b1 != Int32(0), t1, w[1])
                        # Stage 2 (xor 1): words 1,3 of even lanes <-> words 0,2 of odd lanes.
                        t0 = cute.arch.shuffle_sync_bfly(cutlass.select_(b0 != Int32(0), w[0], w[1]), offset=1)
                        t1 = cute.arch.shuffle_sync_bfly(cutlass.select_(b0 != Int32(0), w[2], w[3]), offset=1)
                        w[1] = cutlass.select_(b0 != Int32(0), w[1], t0)
                        w[3] = cutlass.select_(b0 != Int32(0), w[3], t1)
                        w[0] = cutlass.select_(b0 != Int32(0), t0, w[0])
                        w[2] = cutlass.select_(b0 != Int32(0), t1, w[2])
                        if row < valid and col_valid != Int32(0):
                            route = ld_shared_i32_relaxed(
                                hdr + Int32(4 * _TILE_HEADER_WORDS) + row * Int32(4)
                            )
                            if cutlass.const_expr("nostore" not in self.ws_exp):
                                out_ptr = get_ptr_as_int64(
                                    c_out, Int64(route) * Int64(n_total) + Int64(col + Int32(32 * jp))
                                )
                                if cutlass.const_expr(self.ws_cur_stream_store):
                                    st_global_v4_u32_l2hint(
                                        out_ptr,
                                        Uint32(w[0]),
                                        Uint32(w[1]),
                                        Uint32(w[2]),
                                        Uint32(w[3]),
                                        create_l2_evict_first_policy(),
                                    )
                                else:
                                    st_global_v4_u32(
                                        out_ptr,
                                        Uint32(w[0]),
                                        Uint32(w[1]),
                                        Uint32(w[2]),
                                        Uint32(w[3]),
                                    )

    @cute.jit
    def _ws_store_a8_narrow(
        self,
        active: cutlass.Constexpr,
        n_total: cutlass.Constexpr,
        acc,
        zero,
        tid: Int32,
        hdr: Int32,
        nt: Int32,
        valid: Int32,
        scale: cutlass.Float32,
        c_out: cute.Tensor,
    ):
        """``_ws_store`` for a narrow A8 warp (16 columns): the same fold with
        the zero second chain and the same rounding. A quad (one row) holds 32
        bytes as eight f16x2 words, lane q owning columns 2q, 2q+1 of both N8
        halves. Two xor-shuffle stages leave columns 0..7 with lanes 0,1 and
        8..15 with lanes 2,3; lanes 0 and 2 write them as 16-byte stores."""
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        q = lane & Int32(3)
        b0 = q & Int32(1)
        b1 = q >> Int32(1)
        col = nt * Int32(self.ws_n) + cw * Int32(16) + Int32(8) * b1
        for mb in cutlass.range_constexpr(active):
            for rh in cutlass.range_constexpr(2):
                if cutlass.const_expr(rh == 0) or Int32(16 * mb + 8 * rh) < valid:
                    row = Int32(16 * mb + 8 * rh) + (lane >> Int32(2))
                    w = []
                    for h in cutlass.range_constexpr(2):
                        o = (mb * 2 + h) * 4 + 2 * rh
                        v0 = acc[o][0] + zero[o][0]
                        v1 = acc[o + 1][0] + zero[o + 1][0]
                        w.append(Int32(pack_f32x2_to_f16x2(v0 * scale, v1 * scale)))
                    # Stage 1 (xor 1): each lane takes its neighbour's two words.
                    p0 = cute.arch.shuffle_sync_bfly(w[0], offset=1)
                    p1 = cute.arch.shuffle_sync_bfly(w[1], offset=1)
                    lo0 = cutlass.select_(b0 != Int32(0), p0, w[0])
                    hi0 = cutlass.select_(b0 != Int32(0), w[0], p0)
                    lo1 = cutlass.select_(b0 != Int32(0), p1, w[1])
                    hi1 = cutlass.select_(b0 != Int32(0), w[1], p1)
                    # Stage 2 (xor 2): lanes 0,1 take columns 4..7, lanes 2,3 columns 8..11.
                    r_lo = cute.arch.shuffle_sync_bfly(cutlass.select_(b1 != Int32(0), lo0, lo1), offset=2)
                    r_hi = cute.arch.shuffle_sync_bfly(cutlass.select_(b1 != Int32(0), hi0, hi1), offset=2)
                    o0 = cutlass.select_(b1 != Int32(0), r_lo, lo0)
                    o1 = cutlass.select_(b1 != Int32(0), r_hi, hi0)
                    o2 = cutlass.select_(b1 != Int32(0), lo1, r_lo)
                    o3 = cutlass.select_(b1 != Int32(0), hi1, r_hi)
                    if row < valid and b0 == Int32(0):
                        route = ld_shared_i32_relaxed(
                            hdr + Int32(4 * _TILE_HEADER_WORDS) + row * Int32(4)
                        )
                        if cutlass.const_expr("nostore" not in self.ws_exp):
                            out_ptr = get_ptr_as_int64(
                                c_out, Int64(route) * Int64(n_total) + Int64(col)
                            )
                            if cutlass.const_expr(self.ws_cur_stream_store):
                                st_global_v4_u32_l2hint(
                                    out_ptr, Uint32(o0), Uint32(o1), Uint32(o2), Uint32(o3),
                                    create_l2_evict_first_policy(),
                                )
                            else:
                                st_global_v4_u32(
                                    out_ptr, Uint32(o0), Uint32(o1), Uint32(o2), Uint32(o3)
                                )

    @cute.jit
    def _ws_store_gate(
        self,
        active: cutlass.Constexpr,
        acc,
        tid: Int32,
        base: Int32,
        valid: Int32,
        scale: cutlass.Float32,
        row_scales: Int64 | None = None,
        zp_base: Int32 | None = None,
    ):
        """Stage FP16 gate tile into SMEM gate_buf (64 x 256 x 2B) for fused up+SiTU+H128."""
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        q = lane & Int32(3)
        b0 = q & Int32(1)
        b1 = q >> Int32(1)
        mb_count = self.ws_mb
        row_bytes = self.ws_gate_row_bytes if self.ws_syav_gate_pad else self.ws_n * 2
        local_col = cw * Int32(32) + Int32(8) * q
        gate_base = base + Int32(self.ws_gate_off) + local_col * Int32(2)
        fitq_sc = []
        fitq_sc_u32 = []
        if cutlass.const_expr(row_scales is not None):
            sc_base = cw * Int32(32) + Int32(2) * q
            if cutlass.const_expr(self.ws_q):
                # One 64-bit address and constant displacements (not four hoisted addresses).
                sc_addr = row_scales + sc_base.to(Int64) * Int64(2)
                for w_idx in cutlass.range_constexpr(4):
                    fitq_sc_u32.append(ld_global_nc_u32(sc_addr + Int64(16 * w_idx)))
            elif cutlass.const_expr(zp_base is not None):
                for w_idx in cutlass.range_constexpr(4):
                    fitq_sc_u32.append(
                        ld_global_nc_u32(row_scales + (sc_base + Int32(8 * w_idx)).to(Int64) * Int64(2))
                    )
            else:
                for w_idx in cutlass.range_constexpr(4):
                    rs0, rs1 = f16x2_to_f32x2(
                        ld_global_nc_u32(row_scales + (sc_base + Int32(8 * w_idx)).to(Int64) * Int64(2))
                    )
                    fitq_sc.append((rs0 * scale, rs1 * scale))
        for mb in cutlass.range_constexpr(active):
            for rh in cutlass.range_constexpr(2):
                if cutlass.const_expr(rh == 0) or Int32(16 * mb + 8 * rh) < valid:
                    row = Int32(16 * mb + 8 * rh) + (lane >> Int32(2))
                    if cutlass.const_expr(zp_base is not None):
                        z0_row = ld_shared_f32(zp_base + row * Int32(4))
                        z1_row = ld_shared_f32(zp_base + (Int32(self.ws_m) + row) * Int32(4))
                    w = []
                    for jj in cutlass.range_constexpr(2):
                        for h in cutlass.range_constexpr(2):
                            o0 = (((0 * mb_count + mb) * 2 + jj) * 2 + h) * 4 + 2 * rh
                            o1 = (((1 * mb_count + mb) * 2 + jj) * 2 + h) * 4 + 2 * rh
                            if cutlass.const_expr(zp_base is not None):
                                v0 = (acc[o0][0] + z0_row) + (acc[o1][0] + z1_row)
                                v1 = (acc[o0 + 1][0] + z0_row) + (acc[o1 + 1][0] + z1_row)
                            else:
                                v0 = acc[o0][0] + acc[o1][0]
                                v1 = acc[o0 + 1][0] + acc[o1 + 1][0]
                            if cutlass.const_expr(row_scales is None):
                                w.append(Int32(pack_f32x2_to_f16x2(v0 * scale, v1 * scale)))
                            elif cutlass.const_expr(zp_base is not None or self.ws_q):
                                urs0, urs1 = f16x2_to_f32x2(fitq_sc_u32[2 * jj + h])
                                usc0 = urs0 * scale
                                usc1 = urs1 * scale
                                w.append(Int32(pack_f32x2_to_f16x2(v0 * usc0, v1 * usc1)))
                            else:
                                sc0, sc1 = fitq_sc[2 * jj + h]
                                w.append(Int32(pack_f32x2_to_f16x2(v0 * sc0, v1 * sc1)))
                    t0 = cute.arch.shuffle_sync_bfly(cutlass.select_(b1 != Int32(0), w[0], w[2]), offset=2)
                    t1 = cute.arch.shuffle_sync_bfly(cutlass.select_(b1 != Int32(0), w[1], w[3]), offset=2)
                    w[2] = cutlass.select_(b1 != Int32(0), w[2], t0)
                    w[3] = cutlass.select_(b1 != Int32(0), w[3], t1)
                    w[0] = cutlass.select_(b1 != Int32(0), t0, w[0])
                    w[1] = cutlass.select_(b1 != Int32(0), t1, w[1])
                    t0 = cute.arch.shuffle_sync_bfly(cutlass.select_(b0 != Int32(0), w[0], w[1]), offset=1)
                    t1 = cute.arch.shuffle_sync_bfly(cutlass.select_(b0 != Int32(0), w[2], w[3]), offset=1)
                    w[1] = cutlass.select_(b0 != Int32(0), w[1], t0)
                    w[3] = cutlass.select_(b0 != Int32(0), w[3], t1)
                    w[0] = cutlass.select_(b0 != Int32(0), t0, w[0])
                    w[2] = cutlass.select_(b0 != Int32(0), t1, w[2])
                    if row < valid:
                        st_shared_v4_u32(
                            gate_base + row * Int32(row_bytes),
                            Uint32(w[0]),
                            Uint32(w[1]),
                            Uint32(w[2]),
                            Uint32(w[3]),
                        )

    @cute.jit
    def _ws_store_fused_up(
        self,
        active: cutlass.Constexpr,
        acc,
        tid: Int32,
        base: Int32,
        hdr: Int32,
        nt_half: Int32,
        valid: Int32,
        scale: cutlass.Float32,
        c_out: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        row_scales: Int64 | None = None,
        zp_base: Int32 | None = None,
    ):
        """Fused up + activation (SiTU or clamped/unclamped SiLU) + H128 epilogue:
        pairs SMEM gate_buf with 4-row SMEM up slabs across consumer warps
        (4 rows x (ws_n/128) H128 halves) and stores activated FP16 directly,
        bit-identical to _run_activation_ws_chunked."""
        lane = tid & Int32(31)
        cw = tid >> Int32(5)
        q = lane & Int32(3)
        b0 = q & Int32(1)
        b1 = q >> Int32(1)
        mb_count = self.ws_mb
        row_bytes = self.ws_gate_row_bytes if self.ws_syav_gate_pad else self.ws_n * 2
        local_col = cw * Int32(32) + Int32(8) * q
        row_in_8 = lane >> Int32(2)

        if cutlass.const_expr(self.ws_n == 256):
            half_id = cw & Int32(1)
            warp_row = cw >> Int32(1)
            col_in_tile = half_id * Int32(128) + lane * Int32(4)
        else:
            warp_row = cw
            col_in_tile = lane * Int32(4)
        act_col0 = nt_half * Int32(self.ws_n) + col_in_tile
        isz = Int32(self.intermediate_size)
        isz_i64 = Int64(self.intermediate_size)
        rot_row = Int32(3 * self.intermediate_size)
        expert = ld_shared_i32_relaxed(hdr + Int32(28))

        s_base = expert * rot_row + act_col0
        svg_01, svg_23 = ld_global_nc_v2_u32(
            get_ptr_as_int64(intermediate_rotations, Int64(s_base))
        )
        svu_01, svu_23 = ld_global_nc_v2_u32(
            get_ptr_as_int64(intermediate_rotations, Int64(s_base + isz))
        )
        sd_01, sd_23 = ld_global_nc_v2_u32(
            get_ptr_as_int64(intermediate_rotations, Int64(s_base + isz + isz))
        )
        sg0 = _lane_bit_sign_f32(lane, Int32(1))
        sg1 = _lane_bit_sign_f32(lane, Int32(2))
        sg2 = _lane_bit_sign_f32(lane, Int32(4))
        sg3 = _lane_bit_sign_f32(lane, Int32(8))
        sg4 = _lane_bit_sign_f32(lane, Int32(16))
        if cutlass.const_expr(self.driver.activation_is_situ):
            beta = cutlass.Float32(SITU_DEFAULT_BETA)
            linear_beta = cutlass.Float32(SITU_DEFAULT_LINEAR_BETA)
            inv_beta = cutlass.Float32(1.0 / SITU_DEFAULT_BETA)
        act_base_ptr = get_ptr_as_int64(c_out, Int64(0))
        act_col0_i64 = Int64(act_col0)
        up_st_base = base + Int32(self.ws_up_tmp_off) + local_col * Int32(2)
        g_ld_base = base + Int32(self.ws_gate_off) + col_in_tile * Int32(2)
        u_ld_addr = base + Int32(self.ws_up_tmp_off) + warp_row * Int32(row_bytes) + col_in_tile * Int32(2)
        store_policy = create_l2_evict_first_policy()
        fitq_sc = []
        if cutlass.const_expr(row_scales is not None):
            sc_base = cw * Int32(32) + Int32(2) * q
            if cutlass.const_expr(self.ws_q):
                sc_addr = row_scales + sc_base.to(Int64) * Int64(2)
                for w_idx in cutlass.range_constexpr(4):
                    rs0, rs1 = f16x2_to_f32x2(ld_global_nc_u32(sc_addr + Int64(16 * w_idx)))
                    fitq_sc.append((rs0 * scale, rs1 * scale))
            else:
                for w_idx in cutlass.range_constexpr(4):
                    rs0, rs1 = f16x2_to_f32x2(
                        ld_global_nc_u32(row_scales + (sc_base + Int32(8 * w_idx)).to(Int64) * Int64(2))
                    )
                    fitq_sc.append((rs0 * scale, rs1 * scale))

        for mb in cutlass.range_constexpr(active):
            for rh in cutlass.range_constexpr(2):
                if cutlass.const_expr(rh == 0) or Int32(16 * mb + 8 * rh) < valid:
                    if cutlass.const_expr(zp_base is not None):
                        zp_r = Int32(16 * mb + 8 * rh) + row_in_8
                        z0_row = ld_shared_f32(zp_base + zp_r * Int32(4))
                        z1_row = ld_shared_f32(zp_base + (Int32(self.ws_m) + zp_r) * Int32(4))
                    w = []
                    for jj in cutlass.range_constexpr(2):
                        for h in cutlass.range_constexpr(2):
                            o0 = (((0 * mb_count + mb) * 2 + jj) * 2 + h) * 4 + 2 * rh
                            o1 = (((1 * mb_count + mb) * 2 + jj) * 2 + h) * 4 + 2 * rh
                            if cutlass.const_expr(zp_base is not None):
                                v0 = (acc[o0][0] + z0_row) + (acc[o1][0] + z1_row)
                                v1 = (acc[o0 + 1][0] + z0_row) + (acc[o1 + 1][0] + z1_row)
                            else:
                                v0 = acc[o0][0] + acc[o1][0]
                                v1 = acc[o0 + 1][0] + acc[o1 + 1][0]
                            if cutlass.const_expr(row_scales is None):
                                w.append(Int32(pack_f32x2_to_f16x2(v0 * scale, v1 * scale)))
                            else:
                                sc0, sc1 = fitq_sc[2 * jj + h]
                                w.append(Int32(pack_f32x2_to_f16x2(v0 * sc0, v1 * sc1)))
                    t0 = cute.arch.shuffle_sync_bfly(cutlass.select_(b1 != Int32(0), w[0], w[2]), offset=2)
                    t1 = cute.arch.shuffle_sync_bfly(cutlass.select_(b1 != Int32(0), w[1], w[3]), offset=2)
                    w[2] = cutlass.select_(b1 != Int32(0), w[2], t0)
                    w[3] = cutlass.select_(b1 != Int32(0), w[3], t1)
                    w[0] = cutlass.select_(b1 != Int32(0), t0, w[0])
                    w[1] = cutlass.select_(b1 != Int32(0), t1, w[1])
                    t0 = cute.arch.shuffle_sync_bfly(cutlass.select_(b0 != Int32(0), w[0], w[1]), offset=1)
                    t1 = cute.arch.shuffle_sync_bfly(cutlass.select_(b0 != Int32(0), w[2], w[3]), offset=1)
                    w[1] = cutlass.select_(b0 != Int32(0), w[1], t0)
                    w[3] = cutlass.select_(b0 != Int32(0), w[3], t1)
                    w[0] = cutlass.select_(b0 != Int32(0), t0, w[0])
                    w[2] = cutlass.select_(b0 != Int32(0), t1, w[2])

                    if cutlass.const_expr(self.ws_syav_gate_pad and self.ws_up_tmp_rows == 8 and self.ws_n == 256):
                        buf_bytes = 8 * row_bytes
                        cur_up_base = (
                            base + Int32(self.ws_up_tmp_off) + Int32(rh * buf_bytes)
                            if cutlass.const_expr(self.ws_up_tmp_bufs == 2)
                            else base + Int32(self.ws_up_tmp_off)
                        )
                        slab_base = Int32(16 * mb + 8 * rh)
                        st_shared_v4_u32(
                            cur_up_base + local_col * Int32(2) + row_in_8 * Int32(row_bytes),
                            Uint32(w[0]),
                            Uint32(w[1]),
                            Uint32(w[2]),
                            Uint32(w[3]),
                        )
                        _consumer_bar_sync()
                        u_ld_base = cur_up_base + col_in_tile * Int32(2)
                        for rr in cutlass.range_constexpr(2):
                            r_in_8 = warp_row + Int32(4 * rr)
                            r_full = slab_base + r_in_8
                            if r_full < valid:
                                route = ld_shared_i32_relaxed(
                                    hdr + Int32(4 * _TILE_HEADER_WORDS) + r_full * Int32(4)
                                )
                                if route >= Int32(0):
                                    gp01, gp23 = ld_shared_v2_u32(g_ld_base + r_full * Int32(row_bytes))
                                    up01, up23 = ld_shared_v2_u32(u_ld_base + r_in_8 * Int32(row_bytes))
                                    g0, g1 = f16x2_to_f32x2(gp01)
                                    g2, g3 = f16x2_to_f32x2(gp23)
                                    u0, u1 = f16x2_to_f32x2(up01)
                                    u2, u3 = f16x2_to_f32x2(up23)
                                    gh0, gh1, gh2, gh3, uh0, uh1, uh2, uh3 = (
                                        self.driver._had128_quad_pair_branchless(
                                            g0, g1, g2, g3, u0, u1, u2, u3,
                                            sg0, sg1, sg2, sg3, sg4,
                                        )
                                    )
                                    svg0, svg1 = f16x2_to_f32x2(svg_01)
                                    svg2, svg3 = f16x2_to_f32x2(svg_23)
                                    svu0, svu1 = f16x2_to_f32x2(svu_01)
                                    svu2, svu3 = f16x2_to_f32x2(svu_23)
                                    sd0, sd1 = f16x2_to_f32x2(sd_01)
                                    sd2, sd3 = f16x2_to_f32x2(sd_23)
                                    ig0 = gh0 * svg0
                                    ig1 = gh1 * svg1
                                    ig2 = gh2 * svg2
                                    ig3 = gh3 * svg3
                                    iu0 = uh0 * svu0
                                    iu1 = uh1 * svu1
                                    iu2 = uh2 * svu2
                                    iu3 = uh3 * svu3
                                    if cutlass.const_expr(self.driver.activation_is_situ):
                                        a0 = (
                                            beta
                                            * cute.math.tanh(ig0 * inv_beta, fastmath=self.driver.fast_math)
                                            * self.driver._sigmoid_f32(ig0)
                                            * linear_beta
                                            * cute.math.tanh(iu0 / linear_beta, fastmath=self.driver.fast_math)
                                            * sd0
                                        )
                                        a1 = (
                                            beta
                                            * cute.math.tanh(ig1 * inv_beta, fastmath=self.driver.fast_math)
                                            * self.driver._sigmoid_f32(ig1)
                                            * linear_beta
                                            * cute.math.tanh(iu1 / linear_beta, fastmath=self.driver.fast_math)
                                            * sd1
                                        )
                                        a2 = (
                                            beta
                                            * cute.math.tanh(ig2 * inv_beta, fastmath=self.driver.fast_math)
                                            * self.driver._sigmoid_f32(ig2)
                                            * linear_beta
                                            * cute.math.tanh(iu2 / linear_beta, fastmath=self.driver.fast_math)
                                            * sd2
                                        )
                                        a3 = (
                                            beta
                                            * cute.math.tanh(ig3 * inv_beta, fastmath=self.driver.fast_math)
                                            * self.driver._sigmoid_f32(ig3)
                                            * linear_beta
                                            * cute.math.tanh(iu3 / linear_beta, fastmath=self.driver.fast_math)
                                            * sd3
                                        )
                                    else:
                                        ig0, iu0 = self.driver._clamp_swiglu_inputs(ig0, iu0)
                                        ig1, iu1 = self.driver._clamp_swiglu_inputs(ig1, iu1)
                                        ig2, iu2 = self.driver._clamp_swiglu_inputs(ig2, iu2)
                                        ig3, iu3 = self.driver._clamp_swiglu_inputs(ig3, iu3)
                                        a0 = self.driver._gated_silu(ig0) * iu0 * sd0
                                        a1 = self.driver._gated_silu(ig1) * iu1 * sd1
                                        a2 = self.driver._gated_silu(ig2) * iu2 * sd2
                                        a3 = self.driver._gated_silu(ig3) * iu3 * sd3
                                    ho0, ho1, ho2, ho3 = self.driver._had128_quad_branchless(
                                        a0, a1, a2, a3, sg0, sg1, sg2, sg3, sg4
                                    )
                                    if cutlass.const_expr("nostore" not in self.ws_exp):
                                        out_ptr = (
                                            act_base_ptr
                                            + (Int64(route) * isz_i64 + act_col0_i64) * Int64(2)
                                        )
                                        if cutlass.const_expr(self.ws_cur_stream_store):
                                            st_global_v2_u32_l2hint(
                                                out_ptr,
                                                pack_f32x2_to_f16x2(ho0, ho1),
                                                pack_f32x2_to_f16x2(ho2, ho3),
                                                store_policy,
                                            )
                                        else:
                                            st_global_v2_u32(
                                                out_ptr,
                                                pack_f32x2_to_f16x2(ho0, ho1),
                                                pack_f32x2_to_f16x2(ho2, ho3),
                                            )
                        if cutlass.const_expr(self.ws_up_tmp_bufs == 1):
                            _consumer_bar_sync()
                    elif cutlass.const_expr(self.ws_syav_zsmem):
                        # 8-row up_tmp slab (SM121): all 8 rows write in one shot, halving barriers.
                        st_shared_v4_u32(
                            up_st_base + row_in_8 * Int32(row_bytes),
                            Uint32(w[0]),
                            Uint32(w[1]),
                            Uint32(w[2]),
                            Uint32(w[3]),
                        )
                        if cutlass.const_expr(self.ws_n == 256):
                            _consumer_bar_sync()
                        else:
                            _consumer_bar_sync_128()
                        for sub in cutlass.range_constexpr(2):
                            slab_base = Int32(16 * mb + 8 * rh + 4 * sub)
                            r_full = slab_base + warp_row
                            if r_full < valid:
                                route = ld_shared_i32_relaxed(
                                    hdr + Int32(4 * _TILE_HEADER_WORDS) + r_full * Int32(4)
                                )
                                if route >= Int32(0):
                                    gp01, gp23 = ld_shared_v2_u32(
                                        g_ld_base + r_full * Int32(row_bytes)
                                    )
                                    up01, up23 = ld_shared_v2_u32(
                                        u_ld_addr + Int32(4 * sub * row_bytes)
                                    )
                                    g0, g1 = f16x2_to_f32x2(gp01)
                                    g2, g3 = f16x2_to_f32x2(gp23)
                                    u0, u1 = f16x2_to_f32x2(up01)
                                    u2, u3 = f16x2_to_f32x2(up23)
                                    gh0, gh1, gh2, gh3, uh0, uh1, uh2, uh3 = (
                                        self.driver._had128_quad_pair_branchless(
                                            g0, g1, g2, g3, u0, u1, u2, u3,
                                            sg0, sg1, sg2, sg3, sg4,
                                        )
                                    )
                                    svg0, svg1 = f16x2_to_f32x2(svg_01)
                                    svg2, svg3 = f16x2_to_f32x2(svg_23)
                                    svu0, svu1 = f16x2_to_f32x2(svu_01)
                                    svu2, svu3 = f16x2_to_f32x2(svu_23)
                                    sd0, sd1 = f16x2_to_f32x2(sd_01)
                                    sd2, sd3 = f16x2_to_f32x2(sd_23)
                                    ig0 = gh0 * svg0
                                    ig1 = gh1 * svg1
                                    ig2 = gh2 * svg2
                                    ig3 = gh3 * svg3
                                    iu0 = uh0 * svu0
                                    iu1 = uh1 * svu1
                                    iu2 = uh2 * svu2
                                    iu3 = uh3 * svu3
                                    if cutlass.const_expr(self.driver.activation_is_situ):
                                        a0 = (
                                            beta
                                            * cute.math.tanh(ig0 * inv_beta, fastmath=self.driver.fast_math)
                                            * self.driver._sigmoid_f32(ig0)
                                            * linear_beta
                                            * cute.math.tanh(iu0 / linear_beta, fastmath=self.driver.fast_math)
                                            * sd0
                                        )
                                        a1 = (
                                            beta
                                            * cute.math.tanh(ig1 * inv_beta, fastmath=self.driver.fast_math)
                                            * self.driver._sigmoid_f32(ig1)
                                            * linear_beta
                                            * cute.math.tanh(iu1 / linear_beta, fastmath=self.driver.fast_math)
                                            * sd1
                                        )
                                        a2 = (
                                            beta
                                            * cute.math.tanh(ig2 * inv_beta, fastmath=self.driver.fast_math)
                                            * self.driver._sigmoid_f32(ig2)
                                            * linear_beta
                                            * cute.math.tanh(iu2 / linear_beta, fastmath=self.driver.fast_math)
                                            * sd2
                                        )
                                        a3 = (
                                            beta
                                            * cute.math.tanh(ig3 * inv_beta, fastmath=self.driver.fast_math)
                                            * self.driver._sigmoid_f32(ig3)
                                            * linear_beta
                                            * cute.math.tanh(iu3 / linear_beta, fastmath=self.driver.fast_math)
                                            * sd3
                                        )
                                    else:
                                        ig0, iu0 = self.driver._clamp_swiglu_inputs(ig0, iu0)
                                        ig1, iu1 = self.driver._clamp_swiglu_inputs(ig1, iu1)
                                        ig2, iu2 = self.driver._clamp_swiglu_inputs(ig2, iu2)
                                        ig3, iu3 = self.driver._clamp_swiglu_inputs(ig3, iu3)
                                        a0 = self.driver._gated_silu(ig0) * iu0 * sd0
                                        a1 = self.driver._gated_silu(ig1) * iu1 * sd1
                                        a2 = self.driver._gated_silu(ig2) * iu2 * sd2
                                        a3 = self.driver._gated_silu(ig3) * iu3 * sd3
                                    ho0, ho1, ho2, ho3 = self.driver._had128_quad_branchless(
                                        a0, a1, a2, a3, sg0, sg1, sg2, sg3, sg4
                                    )
                                    if cutlass.const_expr("nostore" not in self.ws_exp):
                                        out_ptr = (
                                            act_base_ptr
                                            + (Int64(route) * isz_i64 + act_col0_i64) * Int64(2)
                                        )
                                        if cutlass.const_expr(self.ws_stream_store):
                                            st_global_v2_u32_l2hint(
                                                out_ptr,
                                                pack_f32x2_to_f16x2(ho0, ho1),
                                                pack_f32x2_to_f16x2(ho2, ho3),
                                                store_policy,
                                            )
                                        else:
                                            st_global_v2_u32(
                                                out_ptr,
                                                pack_f32x2_to_f16x2(ho0, ho1),
                                                pack_f32x2_to_f16x2(ho2, ho3),
                                            )
                        if cutlass.const_expr(not (mb == active - 1 and rh == 1)):
                            if cutlass.const_expr(self.ws_n == 256):
                                _consumer_bar_sync()
                            else:
                                _consumer_bar_sync_128()
                    else:
                        sub = Int32(0)
                        while sub < Int32(2):
                            slab_base = Int32(16 * mb + 8 * rh) + sub * Int32(4)
                            if slab_base < valid:
                                sub_lo = sub * Int32(4)
                                if row_in_8 >= sub_lo and row_in_8 < sub_lo + Int32(4):
                                    st_shared_v4_u32(
                                        up_st_base + (row_in_8 - sub_lo) * Int32(row_bytes),
                                        Uint32(w[0]),
                                        Uint32(w[1]),
                                        Uint32(w[2]),
                                        Uint32(w[3]),
                                    )
                                if cutlass.const_expr(self.ws_n == 256):
                                    _consumer_bar_sync()
                                else:
                                    _consumer_bar_sync_128()
                                r_full = slab_base + warp_row
                                if r_full < valid:
                                    route = ld_shared_i32_relaxed(
                                        hdr + Int32(4 * _TILE_HEADER_WORDS) + r_full * Int32(4)
                                    )
                                    if route >= Int32(0):
                                        gp01, gp23 = ld_shared_v2_u32(g_ld_base + r_full * Int32(row_bytes))
                                        up01, up23 = ld_shared_v2_u32(u_ld_addr)
                                        g0, g1 = f16x2_to_f32x2(gp01)
                                        g2, g3 = f16x2_to_f32x2(gp23)
                                        u0, u1 = f16x2_to_f32x2(up01)
                                        u2, u3 = f16x2_to_f32x2(up23)
                                        gh0, gh1, gh2, gh3, uh0, uh1, uh2, uh3 = (
                                            self.driver._had128_quad_pair_branchless(
                                                g0, g1, g2, g3, u0, u1, u2, u3,
                                                sg0, sg1, sg2, sg3, sg4,
                                            )
                                        )
                                        svg0, svg1 = f16x2_to_f32x2(svg_01)
                                        svg2, svg3 = f16x2_to_f32x2(svg_23)
                                        svu0, svu1 = f16x2_to_f32x2(svu_01)
                                        svu2, svu3 = f16x2_to_f32x2(svu_23)
                                        sd0, sd1 = f16x2_to_f32x2(sd_01)
                                        sd2, sd3 = f16x2_to_f32x2(sd_23)
                                        ig0 = gh0 * svg0
                                        ig1 = gh1 * svg1
                                        ig2 = gh2 * svg2
                                        ig3 = gh3 * svg3
                                        iu0 = uh0 * svu0
                                        iu1 = uh1 * svu1
                                        iu2 = uh2 * svu2
                                        iu3 = uh3 * svu3
                                        if cutlass.const_expr(self.driver.activation_is_situ):
                                            a0 = (
                                                beta
                                                * cute.math.tanh(ig0 * inv_beta, fastmath=self.driver.fast_math)
                                                * self.driver._sigmoid_f32(ig0)
                                                * linear_beta
                                                * cute.math.tanh(iu0 / linear_beta, fastmath=self.driver.fast_math)
                                                * sd0
                                            )
                                            a1 = (
                                                beta
                                                * cute.math.tanh(ig1 * inv_beta, fastmath=self.driver.fast_math)
                                                * self.driver._sigmoid_f32(ig1)
                                                * linear_beta
                                                * cute.math.tanh(iu1 / linear_beta, fastmath=self.driver.fast_math)
                                                * sd1
                                            )
                                            a2 = (
                                                beta
                                                * cute.math.tanh(ig2 * inv_beta, fastmath=self.driver.fast_math)
                                                * self.driver._sigmoid_f32(ig2)
                                                * linear_beta
                                                * cute.math.tanh(iu2 / linear_beta, fastmath=self.driver.fast_math)
                                                * sd2
                                            )
                                            a3 = (
                                                beta
                                                * cute.math.tanh(ig3 * inv_beta, fastmath=self.driver.fast_math)
                                                * self.driver._sigmoid_f32(ig3)
                                                * linear_beta
                                                * cute.math.tanh(iu3 / linear_beta, fastmath=self.driver.fast_math)
                                                * sd3
                                            )
                                        else:
                                            ig0, iu0 = self.driver._clamp_swiglu_inputs(ig0, iu0)
                                            ig1, iu1 = self.driver._clamp_swiglu_inputs(ig1, iu1)
                                            ig2, iu2 = self.driver._clamp_swiglu_inputs(ig2, iu2)
                                            ig3, iu3 = self.driver._clamp_swiglu_inputs(ig3, iu3)
                                            a0 = self.driver._gated_silu(ig0) * iu0 * sd0
                                            a1 = self.driver._gated_silu(ig1) * iu1 * sd1
                                            a2 = self.driver._gated_silu(ig2) * iu2 * sd2
                                            a3 = self.driver._gated_silu(ig3) * iu3 * sd3
                                        ho0, ho1, ho2, ho3 = self.driver._had128_quad_branchless(
                                            a0, a1, a2, a3, sg0, sg1, sg2, sg3, sg4
                                        )
                                        if cutlass.const_expr("nostore" not in self.ws_exp):
                                            out_ptr = (
                                                act_base_ptr
                                                + (Int64(route) * isz_i64 + act_col0_i64) * Int64(2)
                                            )
                                            if cutlass.const_expr(self.ws_cur_stream_store):
                                                st_global_v2_u32_l2hint(
                                                    out_ptr,
                                                    pack_f32x2_to_f16x2(ho0, ho1),
                                                    pack_f32x2_to_f16x2(ho2, ho3),
                                                    store_policy,
                                                )
                                            else:
                                                st_global_v2_u32(
                                                    out_ptr,
                                                    pack_f32x2_to_f16x2(ho0, ho1),
                                                    pack_f32x2_to_f16x2(ho2, ho3),
                                                )
                                if cutlass.const_expr(self.ws_n == 256):
                                    _consumer_bar_sync()
                                else:
                                    _consumer_bar_sync_128()
                            sub += Int32(1)
        if cutlass.const_expr(
            self.ws_syav_gate_pad and self.ws_up_tmp_rows == 8 and self.ws_up_tmp_bufs == 2 and self.ws_n == 256
        ):
            _consumer_bar_sync()

    @cute.jit
    def _ws_consumer(
        self,
        is_fc1: cutlass.Constexpr,
        k_size: cutlass.Constexpr,
        n_total: cutlass.Constexpr,
        base: Int32,
        lut_addr: Int64,
        tid: Int32,
        c_out: cute.Tensor,
        intermediate_rotations: cute.Tensor,
    ):
        use_pipe_k4 = self.ernie_pipe and not self.ws_a8 and not self.compact_weights
        n_acc = 2 * self.ws_mb * self.ws_jj * 2 * 4
        iacc = []
        if cutlass.const_expr(self.ws_a8):
            n_acc = self.ws_mb * (1 if self.ws_cur_narrow else 2) * 2 * 4
            iacc = [cute.make_rmem_tensor((1,), Uint32) for _ in range(n_acc)]
        acc = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(n_acc)]
        # FITQ SyAv A16 uses producer-warp ZP into SMEM when ws_syav_prod_zp is set;
        # otherwise (e.g. b32 where active <= 2 fits without spills) allocate consumer zacc.
        zacc = None
        if cutlass.const_expr(self.ws_syav_zsmem):
            z_regs = 2 if self.ws_consumer_warps >= 2 * self.ws_mb else 4
            zacc = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(z_regs)]
        elif cutlass.const_expr(self.ws_syav and not self.ws_syav_prod_zp and not self.ws_q):
            zacc = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(4 * self.ws_mb)]
        step = Int32(0)
        blk = Int32(0)
        ti = Int32(0)
        done = Int32(0)
        while done == Int32(0):
            slot = ti % Int32(_TILE_STAGES)
            _mbar_wait(
                base + Int32(self.ws_bar_t_full) + slot * Int32(_BARRIER_BYTES),
                (ti // Int32(_TILE_STAGES)) & Int32(1),
            )
            hdr = base + Int32(self.ws_tile_off) + slot * Int32(self.ws_tile_slot)
            valid = ld_shared_i32_relaxed(hdr)
            if valid < Int32(0):
                done = Int32(1)
            else:
                nt = ld_shared_i32_relaxed(hdr + Int32(8))
                tier = ld_shared_i32_relaxed(hdr + Int32(12))
                scale = ld_shared_f32(hdr + Int32(16))
                row_scales = None
                if cutlass.const_expr(self.ws_fitq):
                    row_scales = self._ws_header_row_scales(hdr)
                # A warp covers 32 or 64 columns. Load their packed FP16
                # scales before the K loop, holding just one register per
                # lane instead of four or eight across the accumulator chain.
                scale_lane = None
                # The wider split-trellis FC1 K loop needs the register for its
                # own operands. Its unfused epilogue loads scales as before.
                if cutlass.const_expr(
                    self.ws_gather_scales and (not is_fc1 or (self.ws_syav and not self.ws_fused_fc1_act))
                ):
                    pairs = 8 * self.ws_jj
                    pair = (tid >> Int32(5)) * Int32(pairs) + (tid & Int32(pairs - 1))
                    scale_lane = ld_global_nc_u32(row_scales + Int64(pair) * Int64(4))
                live_k = Int32(k_size)
                if cutlass.const_expr(self.compact_weights):
                    live_k = ld_shared_i32_relaxed(hdr + Int32(20))
                header_blocks = None
                if cutlass.const_expr(self.ws_a8_header_k):
                    header_blocks = ld_shared_i32_relaxed(hdr + Int32(20)) >> Int32(7)
                for i in cutlass.range_constexpr(n_acc):
                    acc[i][0] = cutlass.Float32(0.0)
                occupied = (valid + Int32(15)) // Int32(16)
                if occupied < Int32(1):
                    occupied = Int32(1)
                if occupied > Int32(self.ws_mb):
                    occupied = Int32(self.ws_mb)
                for active in cutlass.range_constexpr(1, self.ws_mb + 1):
                    if occupied == Int32(active):
                        if cutlass.const_expr(self.ws_a8):
                            if tier == Int32(0):
                                step, blk = self._ws_kloop_a8(
                                    is_fc1, 0, active, k_size, acc, iacc, base, lut_addr, tid,
                                    step, blk, header_blocks,
                                    valid if self.ws_cur_coop else None,
                                )
                            else:
                                step, blk = self._ws_kloop_a8(
                                    is_fc1, 1, active, k_size, acc, iacc, base, lut_addr, tid,
                                    step, blk, header_blocks,
                                    valid if self.ws_cur_coop else None,
                                )
                            zero = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(n_acc)]
                            for i in cutlass.range_constexpr(n_acc):
                                zero[i][0] = cutlass.Float32(0.0)
                            # The A16 store folds two chains. Supply a zero second
                            # chain to retain its coalesced 16-byte stores.
                            if cutlass.const_expr(self.ws_fitq):
                                self._ws_store(
                                    active, n_total, acc + zero, tid, hdr, nt, valid,
                                    scale, c_out, row_scales,
                                )
                            elif cutlass.const_expr(self.ws_cur_narrow):
                                self._ws_store_a8_narrow(
                                    active, n_total, acc, zero, tid, hdr, nt, valid,
                                    scale * cutlass.Float32(1.0 / A8_W_SCALE), c_out,
                                )
                            else:
                                self._ws_store(
                                    active, n_total, acc + zero, tid, hdr, nt, valid,
                                    scale * cutlass.Float32(1.0 / A8_W_SCALE), c_out,
                                )
                        else:
                            if cutlass.const_expr(self.ws_q):
                                if cutlass.const_expr(self.ws_flat_t4):
                                    step, blk = self._ws_kloop(
                                        is_fc1, 0, active, live_k, acc, base, lut_addr, tid, step, blk
                                    )
                                elif tier == Int32(0):
                                    step, blk = self._ws_kloop_a16_pair(
                                        is_fc1, 0, active, live_k, acc, base, lut_addr, tid, step, blk
                                    )
                                else:
                                    step, blk = self._ws_kloop_a16_pair(
                                        is_fc1, 1, active, live_k, acc, base, lut_addr, tid, step, blk
                                    )
                                if cutlass.const_expr(is_fc1 and self.ws_fused_fc1_act):
                                    half_tiles = Int32((n_total // 2) // self.ws_n)
                                    if nt < half_tiles:
                                        self._ws_store_gate(active, acc, tid, base, valid, scale, row_scales)
                                    else:
                                        self._ws_store_fused_up(
                                            active, acc, tid, base, hdr, nt - half_tiles, valid,
                                            scale, c_out, intermediate_rotations, row_scales,
                                        )
                                else:
                                    self._ws_store(
                                        active, n_total, acc, tid, hdr, nt, valid, scale, c_out,
                                        row_scales, scale_lane=scale_lane,
                                    )
                            elif cutlass.const_expr(self.ws_syav_prod_zp):
                                if tier == Int32(0):
                                    if cutlass.const_expr(self.ws_syav_t0):
                                        step, blk = self._ws_kloop_syav_pipe(
                                            0, active, live_k, acc, base, tid, step, blk
                                        )
                                    else:
                                        step, blk = self._ws_kloop(
                                            is_fc1, 0, active, live_k, acc, base, lut_addr, tid,
                                            step, blk, None,
                                        )
                                else:
                                    if cutlass.const_expr(self.ws_syav_t1):
                                        step, blk = self._ws_kloop_syav_pipe(
                                            1, active, live_k, acc, base, tid, step, blk
                                        )
                                    else:
                                        step, blk = self._ws_kloop(
                                            is_fc1, 1, active, live_k, acc, base, lut_addr, tid,
                                            step, blk, None,
                                        )
                                _mbar_wait(
                                    base + Int32(self.ws_bar_zp_full) + slot * Int32(_BARRIER_BYTES),
                                    (ti // Int32(_TILE_STAGES)) & Int32(1),
                                )
                                zp_base = (
                                    base + Int32(self.ws_zp_off) + slot * Int32(self.ws_zp_slot)
                                )
                                if cutlass.const_expr(is_fc1 and self.ws_fused_fc1_act):
                                    half_tiles = Int32((n_total // 2) // self.ws_n)
                                    if nt < half_tiles:
                                        self._ws_store_gate(
                                            active, acc, tid, base, valid, scale, row_scales, zp_base
                                        )
                                    else:
                                        self._ws_store_fused_up(
                                            active, acc, tid, base, hdr, nt - half_tiles, valid,
                                            scale, c_out, intermediate_rotations, row_scales, zp_base,
                                        )
                                else:
                                    self._ws_store(
                                        active, n_total, acc, tid, hdr, nt, valid, scale, c_out,
                                        row_scales, zp_base, scale_lane=scale_lane,
                                    )
                            elif cutlass.const_expr(self.ws_syav_zsmem):
                                if tier == Int32(0):
                                    step, blk = self._ws_kloop_syav(
                                        0, active, live_k, acc, zacc, base, tid, step, blk, ti
                                    )
                                else:
                                    step, blk = self._ws_kloop_syav(
                                        1, active, live_k, acc, zacc, base, tid, step, blk, ti
                                    )
                                if cutlass.const_expr(is_fc1 and self.ws_fused_fc1_act):
                                    half_tiles = Int32((n_total // 2) // self.ws_n)
                                    if nt < half_tiles:
                                        self._ws_store_gate(active, acc, tid, base, valid, scale, row_scales)
                                    else:
                                        self._ws_store_fused_up(
                                            active,
                                            acc,
                                            tid,
                                            base,
                                            hdr,
                                            nt - half_tiles,
                                            valid,
                                            scale,
                                            c_out,
                                            intermediate_rotations,
                                            row_scales,
                                        )
                                else:
                                    self._ws_store(
                                        active, n_total, acc, tid, hdr, nt, valid, scale, c_out,
                                        row_scales,
                                    )
                            elif cutlass.const_expr(use_pipe_k4):
                                if tier == Int32(0):
                                    step, blk = self._ws_kloop_ernie_k4_pipe(
                                        is_fc1, 0, active, live_k, acc, base, lut_addr, tid, step, blk
                                    )
                                else:
                                    step, blk = self._ws_kloop_ernie_k4_pipe(
                                        is_fc1, 1, active, live_k, acc, base, lut_addr, tid, step, blk
                                    )
                                if cutlass.const_expr(is_fc1 and self.ws_fused_fc1_act):
                                    half_tiles = Int32((n_total // 2) // self.ws_n)
                                    if nt < half_tiles:
                                        self._ws_store_gate(active, acc, tid, base, valid, scale, row_scales)
                                    else:
                                        self._ws_store_fused_up(
                                            active,
                                            acc,
                                            tid,
                                            base,
                                            hdr,
                                            nt - half_tiles,
                                            valid,
                                            scale,
                                            c_out,
                                            intermediate_rotations,
                                            row_scales,
                                        )
                                else:
                                    self._ws_store(
                                        active, n_total, acc, tid, hdr, nt, valid, scale, c_out,
                                        row_scales, scale_lane=scale_lane,
                                    )
                            elif cutlass.const_expr(self.ws_syav and self.ws_syav_gate_pad):
                                if tier == Int32(0):
                                    if cutlass.const_expr(self.ws_syav_t0):
                                        step, blk = self._ws_kloop_syav_pipe(
                                            0, active, live_k, acc, base, tid, step, blk, zacc=zacc
                                        )
                                    else:
                                        step, blk = self._ws_kloop(
                                            is_fc1, 0, active, live_k, acc, base, lut_addr, tid,
                                            step, blk, None,
                                        )
                                else:
                                    if cutlass.const_expr(self.ws_syav_t1):
                                        step, blk = self._ws_kloop_syav_pipe(
                                            1, active, live_k, acc, base, tid, step, blk, zacc=zacc
                                        )
                                    else:
                                        step, blk = self._ws_kloop(
                                            is_fc1, 1, active, live_k, acc, base, lut_addr, tid,
                                            step, blk, None,
                                        )
                                if cutlass.const_expr(is_fc1 and self.ws_fused_fc1_act):
                                    half_tiles = Int32((n_total // 2) // self.ws_n)
                                    if nt < half_tiles:
                                        self._ws_store_gate(active, acc, tid, base, valid, scale, row_scales)
                                    else:
                                        self._ws_store_fused_up(
                                            active, acc, tid, base, hdr, nt - half_tiles, valid,
                                            scale, c_out, intermediate_rotations, row_scales,
                                        )
                                else:
                                    self._ws_store(
                                        active, n_total, acc, tid, hdr, nt, valid, scale, c_out,
                                        row_scales, scale_lane=scale_lane,
                                    )
                            else:
                                if tier == Int32(0):
                                    step, blk = self._ws_kloop(
                                        is_fc1, 0, active, live_k, acc, base, lut_addr, tid, step, blk,
                                        zacc,
                                    )
                                else:
                                    step, blk = self._ws_kloop(
                                        is_fc1, 1, active, live_k, acc, base, lut_addr, tid, step, blk,
                                        zacc,
                                    )
                                if cutlass.const_expr(is_fc1 and self.ws_fused_fc1_act):
                                    half_tiles = Int32((n_total // 2) // self.ws_n)
                                    if nt < half_tiles:
                                        self._ws_store_gate(active, acc, tid, base, valid, scale, row_scales)
                                    else:
                                        self._ws_store_fused_up(
                                            active,
                                            acc,
                                            tid,
                                            base,
                                            hdr,
                                            nt - half_tiles,
                                            valid,
                                            scale,
                                            c_out,
                                            intermediate_rotations,
                                            row_scales,
                                        )
                                else:
                                    self._ws_store(
                                        active, n_total, acc, tid, hdr, nt, valid, scale, c_out,
                                        row_scales,
                                        is_fc2_bf16=(not is_fc1 and self.fc2_is_bf16),
                                        scale_lane=scale_lane,
                                    )
                _mbar_arrive(base + Int32(self.ws_bar_t_empty) + slot * Int32(_BARRIER_BYTES))
                ti += Int32(1)
