"""SM121 (GB10 Spark) persistent grouped ungated ReLU^2 EXL3 decode/verify kernel.

Targets Ergo EXL3 ungated ReLU^2 Spark decode and verify waves (``size_m <= 128``,
``moe_block_size == 8``, MCG/MUL1 K2--K6 and K8 uniform or mixed tiers, compact or
contiguous weights, ``fc2_dtype`` in ``{"fp16", "bf16"}``).

Structural design (bit-exact vs cooperative ``W4A16MixedTrellisKernel`` on K2--K6
and exact 2-chain K64 Stage-B semantics on K8; strict ``spec == decode`` M-invariance
across ``m=1..128`` with zero live-M dispatch branching; zero changes to any SM120,
gated, or non-Ergo kernel or cubin):

1. Single-kernel non-cooperative persistent work-stealing launch (``block = 128`` =
   4 warps/CTA) across EVERY decode and verify capacity ``size_m <= 128``:
   - Geometry-only static tile selection (NEVER depends on live batch M): unified
     ``tile_n = 128, tile_k = 64`` at 2 CTAs/SM (96 CTAs on GB10) for every width
     and bitrate (1024B/1536B/2048B warp-aligned contiguous LPDDR5X bursts per K16
     row for K4/K6/K8, 3-stage pipeline, 2x activation reuse, half the epilogue
     traffic). ``tile_n = 64, tile_k = 128`` and ``ctas_per_sm`` remain explicit
     constructor overrides for experiments; the default dispatch never selects them.
   - Phase 0 (``_ACT_ROT``): ungated single-plane ``up_suh`` rotation only, split
     across ``rot_splits`` chunks per route block while remaining persistent CTAs
     immediately enter FC1 and prefetch cold LPDDR5X weight slabs in parallel.
   - Phase 1 (``_ACT_FC1``): exact 2-chain K-reduction order matching
     ``W4A16GemmKernel`` K64, hoisted 64-bit B/A addressing with zero integer
     divisions in the K-loop across K4/K5/K6/K8, bit-exact MUL1 K4 ``bw_aw`` and
     K8 ``LDS.64`` + latency-hidden ``PRMT`` decoders, branchless L2 evict-first
     weight streaming, and zero-barrier dead compact tile retirement in ``tid == 0``.
   - Fused last-CTA ungated ReLU^2 activation: the final FC1 task of any route
     block ``rb`` runs exact ``trellis_transform.py`` BF16 ReLU^2 + ``down_suh`` +
     H128 out of L2 and sets the block's activation-ready bit in its ``WS_STATE``
     word, which FC2 tasks acquire (the ``WS_READY_LIST`` queue is an opt-in
     ``use_ready_list=True`` experiment, never selected by default).
   - Phase 2 (``_ACT_FC2``): continuously pipelined multi-tile chunks with disjoint
     epilogue SMEM, IEEE round-to-nearest-even BF16 (``cvt.rn.bf16.f32``) or FP16
     stores, and ``griddepcontrol_launch_dependents()`` PDL release into
     ``ExpertPartialCheckedSM121``.
2. Capacity-general lock-free per-block state:
   - One ``WS_STATE`` word per route block (FC1 count, activation-ready bit, rot
     split count), plus a ``WS_READY_LIST`` slot per block only when
     ``use_ready_list=True``. It lives inline in zero-initialized ``workspace[7..]``
     whenever it fits ``ws_cap`` (zero init overhead at ``cap=1``); otherwise
     lock-free CTA-0 zero init in ``fc1_scratch`` with clean last-CTA workspace
     reset for CUDA graph replay.
   - The per-CTA block cache word packs the block tag (``rb + 1``, 11 bits) and
     the live intermediate width (13 bits), so the kernel requires
     ``max_m_blocks <= 2047`` and ``intermediate_size <= 8064`` (largest H128
     width below 8192); wider shapes use the generic cooperative kernel.
   - ``preserve_parent_shared_words=False`` by default so ``launch.shared_memory_bytes``
     reports the exact ``Storage`` footprint of the compiled persistent kernel.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Int32, Int64, T, Uint32, Uint64, dsl_user_op

from b12x._lib.intrinsics import (
    create_l2_evict_first_policy,
    cvt_bf16x2_to_f16x2_via_f32,
    f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32,
    f16x2_to_f32x2,
    get_ptr_as_int64,
    half2_mul,
    ld_global_nc_v2_u32,
    ld_shared_i32_relaxed,
    ld_shared_u32,
    ld_shared_v2_u32,
    ld_shared_v4_f32,
    ld_shared_v4_u32,
    ldmatrix_m8n8x2_b16,
    pack_f32x2_to_f16x2,
    packed_dequant_trellis_mul1_k4_bw_aw_to_half2x4,
    packed_dequant_trellis_mul1_to_half2x4,
    packed_dequant_trellis_stream_to_half2x4,
    packed_dequant_trellis_to_half2x4,
    shared_ptr_to_u32,
    st_global_v2_u32,
    st_global_v4_u32,
    st_shared_bf16_from_f32,
    st_shared_f16_from_f32,
    st_shared_i32,
    st_shared_v4_f32,
    st_shared_v4_u32,
    trellis_align_stream_u32x2,
)
from b12x.moe._shared.kernels.trellis_ring import trellis256_lane_geom_bits
from b12x.moe._shared.trellis_codebooks import MCG, MUL1

from .kernel import W4A16FusedMoeKernel, _lane_bit_sign_f32
from .mixed_trellis import _ERGO_DECODE_MAX_INTERMEDIATE, W4A16MixedTrellisKernel
from .mixed_trellis_k4 import (
    _ACT_ACT_ONLY,
    _ACT_EXIT,
    _ACT_FC1,
    _ACT_FC2,
    _ACT_ROT,
    _CACHE_ACT_READY_BIT,
    _CACHE_LW_MASK,
    _CACHE_LW_SHIFT,
    _CACHE_ROT_READY_BIT,
    _CACHE_TAG_MASK,
    _CACHE_VALID_BIT,
    _CACHE_VALID_SHIFT,
    _atomic_add_acq_rel_gpu_i32,
    _atomic_add_relaxed_gpu_i32,
    _cp_async4_l2hint,
    _cp_async4_pred_l2hint,
    _ld_global_acquire_gpu_i32,
    _ld_global_cg_v2_u32,
    _ld_global_nc_v2_u32_l2hint,
    _nanosleep,
    _prmt_b32_5432,
    _shf_r_wrap_u32,
    _st_global_relaxed_gpu_i32,
    _st_global_release_gpu_i32,
)
from b12x._lib.intrinsics import cp_async4_shared_global_pred

# Per-block state word layout (32-bit int32 in WS_STATE[rb]):
#   bits  0..15: FC1 completed task count (0..65535)
#   bit      16: activation-ready bit (used when use_ready_list=False)
#   bits 20..30: completed rot split count (step 0x00100000, supports 1..1024 splits)
# Largest H128 intermediate width the 13-bit cache live-width field holds.
ERGO_DECODE_MAX_INTERMEDIATE = ((_CACHE_LW_MASK >> _CACHE_LW_SHIFT) // 128) * 128
assert ERGO_DECODE_MAX_INTERMEDIATE == _ERGO_DECODE_MAX_INTERMEDIATE == 8064
_UNG_FC1_CNT_MASK = 0x0000FFFF
_UNG_ACT_READY_BIT = 0x00010000
_UNG_ROT_DONE_STEP = 0x00100000
_UNG_ROT_MASK = 0x7FF00000

# Header layout in zero-initialized workspace[0..6]
_UNG_WS_ROT_CURSOR = 0
_UNG_WS_FC1_CURSOR = 1
_UNG_WS_FC2_CURSOR = 2
_UNG_WS_EXIT_COUNT = 3
_UNG_WS_INIT_DONE = 4
_UNG_WS_INIT_CLAIM = 5
_UNG_WS_READY_COUNT = 6
_UNG_WS_HEADER = 7

_K8_TRELLIS_MCG = 0xCBAC1FED
_K8_TRELLIS_MASK = 0x8FFF8FFF
_K8_TRELLIS_OR = 0x3B603B60
_K8_TRELLIS_MUL1 = 0x83DCD12D

_SM121_SMEM_PER_SM = 102400
_SM121_RESERVED_SMEM = 1024
_ADMITTED_BITS = (2, 3, 4, 5, 6, 8)


@dsl_user_op
def _packed_dequant_trellis_k8_u0u1_z0_to_half2x4(
    u0: Uint32,
    u1: Uint32,
    z0: Uint32,
    mul1: bool = True,
    *,
    loc=None,
    ip=None,
):
    """Bit-exact K8 MUL1/MCG decode from lane words ``(u0, u1)`` and shuffled ``z0``.

    Schedules ``w7..w1`` before ``w0`` so ``SHFL(z0)`` latency hides completely
    behind 7 multiply-accumulate decodes, and uses 1-cycle ``prmt.b32`` instead of
    ``bfe.u32`` for byte-aligned 16-bit window extraction.
    """
    lines = [
        "and.b32 w7, $5, 0xffff;",
        "prmt.b32 w6, $5, 0, 0x4421;",
        "prmt.b32 w5, $5, 0, 0x4432;",
        "shf.r.wrap.b32 w4, $5, $4, 24; and.b32 w4, w4, 0xffff;",
        "and.b32 w3, $4, 0xffff;",
        "prmt.b32 w2, $4, 0, 0x4421;",
        "prmt.b32 w1, $4, 0, 0x4432;",
    ]
    for index in (7, 6, 5, 4, 3, 2, 1):
        if mul1:
            lines.extend((
                f"mul.lo.u32 w{index}, w{index}, {_K8_TRELLIS_MUL1:#x};",
                f"dp4a.u32.u32 w{index}, w{index}, ones, acc;",
            ))
        else:
            lines.extend((
                f"mul.lo.u32 w{index}, w{index}, {_K8_TRELLIS_MCG:#x};",
                f"lop3.b32 w{index}, w{index}, {_K8_TRELLIS_MASK:#x}, {_K8_TRELLIS_OR:#x}, 0x6a;",
            ))
    lines.append("shf.r.wrap.b32 w0, $4, $6, 24; and.b32 w0, w0, 0xffff;")
    if mul1:
        lines.extend((
            f"mul.lo.u32 w0, w0, {_K8_TRELLIS_MUL1:#x};",
            "dp4a.u32.u32 w0, w0, ones, acc;",
        ))
    else:
        lines.extend((
            f"mul.lo.u32 w0, w0, {_K8_TRELLIS_MCG:#x};",
            f"lop3.b32 w0, w0, {_K8_TRELLIS_MASK:#x}, {_K8_TRELLIS_OR:#x}, 0x6a;",
        ))
    for pair in (3, 2, 1, 0):
        lines.append(f"prmt.b32 low, w{2 * pair}, w{2 * pair + 1}, 0x5410;")
        if mul1:
            lines.append(f"fma.rn.f16x2 ${pair}, low, kinv, kbias;")
        else:
            lines.extend((
                f"prmt.b32 high, w{2 * pair}, w{2 * pair + 1}, 0x7632;",
                f"add.rn.f16x2 ${pair}, low, high;",
            ))
    if mul1:
        header = """{
        .reg .b32 w0,w1,w2,w3,w4,w5,w6,w7,low,ones,acc,kinv,kbias;
        mov.b32 ones, 0x01010101;
        mov.b32 acc, 0x00006400;
        mov.b32 kinv, 0x1eee1eee;
        mov.b32 kbias, 0xc931c931;
        """
    else:
        header = """{
        .reg .b32 w0,w1,w2,w3,w4,w5,w6,w7,low,high;
        """
    asm = header + "\n".join(lines) + "\n}"
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(u0).ir_value(loc=loc, ip=ip),
            Uint32(u1).ir_value(loc=loc, ip=ip),
            Uint32(z0).ir_value(loc=loc, ip=ip),
        ],
        asm,
        "=r,=r,=r,=r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip))
        for i in range(4)
    )


def _ergo_persistent_smem_layout(
    tile_n: int,
    tile_k: int,
    max_bits: int,
    stages: int,
    a_slab_bytes: int,
    epilogue_passes: int = 1,
) -> tuple[int, int, int, int, int, int]:
    """Return ``(b_stage_bytes, a_off, fold_off, zero16_off, ctrl_off, total_words)``."""
    cta_n_blocks = tile_n // 16
    cta_k_blocks = tile_k // 16
    n_frags = cta_n_blocks // 2
    b_stage_bytes = cta_k_blocks * cta_n_blocks * 32 * max_bits
    a_off = stages * b_stage_bytes
    fold_off = a_off + stages * a_slab_bytes
    # 1-pass fold uses 2048 B (N64) / 4096 B (N128); 2-pass halves fold SMEM
    # only when needed to keep target CTAs/SM under 1 KiB SMEM allocation quanta.
    pass_frags = n_frags // int(epilogue_passes)
    fold_bytes = 2 * 32 * pass_frags * 16
    zero16_off = ((fold_off + fold_bytes + 15) // 16) * 16
    ctrl_off = zero16_off + 16
    total_bytes = ((ctrl_off + 20 + 15) // 16) * 16
    return b_stage_bytes, a_off, fold_off, zero16_off, ctrl_off, total_bytes // 4


class W4A16MixedTrellisUngatedK4Decode(W4A16MixedTrellisKernel):
    """SM121 (GB10) single-kernel persistent ungated ReLU^2 EXL3 decode/verify engine."""

    UNGATED_K4_DECODE_VERSION = 2

    def __init__(
        self,
        *,
        driver: W4A16FusedMoeKernel,
        tier0: W4A16FusedMoeKernel,
        tier1: W4A16FusedMoeKernel,
        descriptor_bits: int = 9,
        compact_weights: bool = False,
        preserve_parent_shared_words: bool = False,
        tier0_bits: int | None = None,
        tier1_bits: int | None = None,
        tile_n: int | None = None,
        stages: int | None = None,
        ctas_per_sm: int | None = None,
        rot_splits: int | None = None,
        wait_nanosleep: int = 16,
        wait_fc2_nanosleep: int = 256,
        fc2_max_chunk: int | None = None,
        use_ready_list: bool | None = None,
        epilogue_passes: int | None = None,
    ):
        super().__init__(
            driver=driver,
            tier0=tier0,
            tier1=tier1,
            descriptor_bits=descriptor_bits,
            paired_boundary=None,
            compact_weights=compact_weights,
            token_major_rotation=False,
        )
        t0_bits = int(tier0.trellis_bits if tier0_bits is None else tier0_bits)
        t1_bits = int(tier1.trellis_bits if tier1_bits is None else tier1_bits)
        if (
            self.driver.activation_is_gated
            or self.driver.activation != "relu2"
            or t0_bits not in _ADMITTED_BITS
            or t1_bits not in _ADMITTED_BITS
            or self.tier0.trellis_codebook not in (MCG, MUL1)
            or self.driver.moe_block_size != 8
            or self.driver.fc2.moe_block_size != 8
            or self.driver.fc2.schedule_route_block_factor != 1
            or self.driver.direct_topk_routes
            or self.driver.fused_input_rotation
            or self.driver.broadcast_suh
            or self.driver.coupled_hadamard
            or self.driver.rotation_input_dtype != "bf16"
            or self.driver.fc1.tile_k != 64
            or self.driver.fc2.tile_k != 64
            or self.hidden_size % 128 != 0
            or self.intermediate_size % 128 != 0
            or int(self.size_m) > 128
        ):
            raise ValueError(
                "W4A16MixedTrellisUngatedK4Decode requires SM121 ungated relu2 "
                "MCG/MUL1 K2..K6/K8 cooperative m8 geometry with size_m <= 128"
            )
        # The block cache word holds the tag (rb + 1) in _CACHE_TAG_MASK and the
        # live width in _CACHE_LW_MASK; a wider value would alias the valid or
        # ROT_READY bits (8192 decodes as width 0 with ROT_READY set).
        if self.intermediate_size > ERGO_DECODE_MAX_INTERMEDIATE:
            raise ValueError(
                "W4A16MixedTrellisUngatedK4Decode packs the live width into 13 bits: "
                f"intermediate_size must be <= {ERGO_DECODE_MAX_INTERMEDIATE}, "
                f"got {self.intermediate_size}"
            )
        if int(self.driver.max_m_blocks) > _CACHE_TAG_MASK:
            raise ValueError(
                "W4A16MixedTrellisUngatedK4Decode packs the route-block tag into 11 bits: "
                f"max_m_blocks must be <= {_CACHE_TAG_MASK}, got {self.driver.max_m_blocks}"
            )

        self.tier0_bits = t0_bits
        self.tier1_bits = t1_bits
        self.is_uniform_bits = t0_bits == t1_bits
        self.max_bits = max(t0_bits, t1_bits)
        self.is_m1_bucket = int(self.size_m) == 1
        self.fc2_is_bf16 = str(self.driver.fc2_dtype) == "bf16"
        self.use_bw_aw_decode = self.tier0.trellis_codebook == MUL1
        self.use_branchless_rot = True
        self.wait_nanosleep = int(wait_nanosleep)
        self.wait_fc2_nanosleep = int(wait_fc2_nanosleep)

        # Unified N128/K64 tile geometry across all widths and bitrates (NEVER
        # branches on live batch M): delivers full warp-aligned contiguous DRAM
        # bursts per K16 row (1024B K4 / 1536B K6 / 2048B K8), halves A reloads
        # and epilogue barriers, and keeps single-tile running-pointer K-loops
        # at REG=107..123 with zero local spills.
        if tile_n is not None:
            resolved_tile_n = int(tile_n)
        else:
            resolved_tile_n = 128
        if resolved_tile_n not in (64, 128):
            raise ValueError(f"unsupported persistent tile_n={resolved_tile_n}")
        self.persistent_tile_n = resolved_tile_n
        self.persistent_tile_k = 64 if resolved_tile_n == 128 else 128

        if fc2_max_chunk is not None:
            self.fc2_max_chunk = int(fc2_max_chunk)
        elif self.is_m1_bucket or self.persistent_tile_n == 128:
            # fc2_chunk=1 keeps all CTAs streaming 1-2 experts concurrently for
            # maximal LPDDR5X row-buffer hit rate and L2 activation reuse.
            self.fc2_max_chunk = 1
        else:
            self.fc2_max_chunk = 2

        # WS_STATE + FC2 cold-B prefetch overlap beats WS_READY_LIST across all
        # geometries and lets cap<=16 fit inline in workspace with zero init barrier.
        if use_ready_list is not None:
            self.use_ready_list = bool(use_ready_list)
        else:
            self.use_ready_list = False

        # A slab size per stage: 1 row (m1) or 8 rows (m>1) x tile_k FP16 elements.
        self.persistent_a_slab_bytes = (
            (self.persistent_tile_k * 2)
            if self.is_m1_bucket
            else (8 * self.persistent_tile_k * 2)
        )

        # Static pipeline stage depth: 3 stages wins across K4/K6/K8 and fits
        # 1-pass epilogue cleanly across every geometry.
        if stages is not None:
            self.persistent_stages = int(stages)
        else:
            self.persistent_stages = 3
        if self.persistent_stages not in (3, 4):
            raise ValueError(f"persistent_stages must be 3 or 4, got {self.persistent_stages}")

        rot_nblk = self.hidden_size // 128
        if rot_splits is not None:
            self.rot_splits = int(rot_splits)
        elif self.is_m1_bucket:
            self.rot_splits = 8 if rot_nblk >= 32 else (4 if rot_nblk >= 16 else 1)
        else:
            self.rot_splits = 4 if rot_nblk >= 32 else 1
        if not 1 <= self.rot_splits <= 64:
            raise ValueError(
                f"W4A16MixedTrellisUngatedK4Decode rot_splits must be in 1..64, got {self.rot_splits}"
            )

        if ctas_per_sm is not None:
            target_ctas = int(ctas_per_sm)
        elif self.persistent_tile_n == 128:
            # 2 CTAs/SM (96 CTAs on GB10) minimizes concurrent DRAM row-buffer
            # conflicts while saturating 232-239 GB/s with full 256-reg headroom.
            target_ctas = 2
        else:
            target_ctas = 4 if self.max_bits <= 5 else 3

        def _smem_ctas(ep_passes: int) -> tuple[int, int, int]:
            _, _, _, _, _, words = _ergo_persistent_smem_layout(
                self.persistent_tile_n,
                self.persistent_tile_k,
                self.max_bits,
                self.persistent_stages,
                self.persistent_a_slab_bytes,
                ep_passes,
            )
            aligned = ((words * 4 + 1023) // 1024) * 1024
            return words, aligned, _SM121_SMEM_PER_SM // (aligned + _SM121_RESERVED_SMEM)

        if epilogue_passes is not None:
            self.epilogue_passes = int(epilogue_passes)
            if self.epilogue_passes not in (1, 2):
                raise ValueError(f"epilogue_passes must be 1 or 2, got {self.epilogue_passes}")
            persistent_words, aligned_smem_bytes, max_smem_ctas = _smem_ctas(self.epilogue_passes)
        else:
            w1, a1, c1 = _smem_ctas(1)
            if c1 >= target_ctas:
                self.epilogue_passes = 1
                persistent_words, aligned_smem_bytes, max_smem_ctas = w1, a1, c1
            else:
                self.epilogue_passes = 2
                persistent_words, aligned_smem_bytes, max_smem_ctas = _smem_ctas(2)

        if ctas_per_sm is not None:
            self.persistent_ctas_per_sm = target_ctas
        else:
            self.persistent_ctas_per_sm = min(target_ctas, max_smem_ctas)
        if self.persistent_ctas_per_sm < 1 or self.persistent_ctas_per_sm > max_smem_ctas:
            raise ValueError(
                f"persistent_ctas_per_sm={self.persistent_ctas_per_sm} exceeds SM121 SMEM "
                f"capacity ({max_smem_ctas}) for {aligned_smem_bytes} B Storage"
            )

        self.preserve_parent_shared_words = bool(preserve_parent_shared_words)
        if self.preserve_parent_shared_words:
            if persistent_words > int(self.shared_words):
                raise ValueError(
                    "W4A16MixedTrellisUngatedK4Decode SMEM exceeds preserved parent budget: "
                    f"required={persistent_words * 4} parent={int(self.shared_words) * 4}"
                )
        else:
            self.shared_words = persistent_words

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return super().__cache_key__ + (
            (
                "sm121_ungated_k4_decode_persistent",
                self.UNGATED_K4_DECODE_VERSION,
                self.tier0_bits,
                self.tier1_bits,
                self.persistent_tile_n,
                self.persistent_tile_k,
                self.is_m1_bucket,
                self.fc2_is_bf16,
                self.persistent_stages,
                self.persistent_a_slab_bytes,
                self.persistent_ctas_per_sm,
                self.rot_splits,
                self.wait_nanosleep,
                self.wait_fc2_nanosleep,
                self.fc2_max_chunk,
                self.use_ready_list,
                self.epilogue_passes,
                self.use_bw_aw_decode,
                self.use_branchless_rot,
                self.preserve_parent_shared_words,
            ),
        )

    # ------------------------------------------------------------------
    # Host launch entry point (identical ABI to W4A16MixedTrellisKernel)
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
        tier0_up = cutlass.Int64(tier0_up_experts)
        tier1_up = cutlass.Int64(tier1_up_experts)
        total_experts = tier0_experts + tier1_experts

        h16 = cutlass.Int64(self.hidden_size // 16)
        i16 = cutlass.Int64(self.intermediate_size // 16)
        b0 = cutlass.Int64(8 * self.tier0_bits)
        b1 = cutlass.Int64(8 * self.tier1_bits)

        def flat(ptr, n):
            return cute.make_tensor(ptr, layout=cute.make_layout((n,), stride=(1,)))

        if cutlass.const_expr(self.compact_weights):
            t0_w13 = flat(t0_w13_ptr, cutlass.Int64(1))
            t1_w13 = flat(t1_w13_ptr, cutlass.Int64(1))
            t0_w2 = flat(t0_w2_ptr, cutlass.Int64(1))
            t1_w2 = flat(t1_w2_ptr, cutlass.Int64(1))
        else:
            t0_w13 = flat(t0_w13_ptr, tier0_up * h16 * i16 * b0)
            t1_w13 = flat(t1_w13_ptr, tier1_up * h16 * i16 * b1)
            t0_w2 = flat(t0_w2_ptr, tier0_fc2 * i16 * h16 * b0)
            t1_w2 = flat(t1_w2_ptr, tier1_fc2 * i16 * h16 * b1)

        t0_w13_global = flat(t0_w13_global_ptr, tier0_experts)
        t1_w13_global = flat(t1_w13_global_ptr, tier1_experts)
        t0_w2_global = flat(t0_w2_global_ptr, tier0_fc2)
        t1_w2_global = flat(t1_w2_global_ptr, tier1_fc2)
        descriptor_map = flat(
            descriptor_map_ptr,
            cutlass.Int64(self.COMPACT_DESCRIPTOR_ROWS if self.compact_weights else 3)
            * total_experts,
        )
        intermediate_rotations = flat(
            intermediate_rotations_ptr,
            total_experts * cutlass.Int64(2 * self.intermediate_size),
        )
        up_suh = flat(up_suh_ptr, total_experts * cutlass.Int64(self.hidden_size))
        rotation_input = flat(
            rotation_input_ptr,
            active_m.to(cutlass.Int64) * cutlass.Int64(self.hidden_size),
        )

        live_routes = active_m * Int32(self.top_k)
        active_experts_bound = live_routes
        if active_experts_bound > route_num_experts:
            active_experts_bound = route_num_experts
        max_live_blocks = (live_routes + Int32(7) * active_experts_bound) // Int32(8)
        if max_live_blocks > Int32(self.driver.max_m_blocks):
            max_live_blocks = Int32(self.driver.max_m_blocks)
        if max_live_blocks < Int32(1):
            max_live_blocks = Int32(1)

        runtime_sms = grid_x // Int32(self.blocks_per_sm)
        if runtime_sms < Int32(1):
            runtime_sms = Int32(1)
        ws_cap = runtime_sms * Int32(4)
        persistent_ctas = runtime_sms * Int32(self.persistent_ctas_per_sm)

        # Static capacity/device choice (never depends on live active_m):
        # if workspace fits header + state[max_m_blocks] + ready[max_m_blocks],
        # keep both inline in zero-initialized workspace (zero init overhead);
        # otherwise use fc1_scratch with lock-free CTA-0 zeroing.
        state_mult = 2 if self.use_ready_list else 1
        use_scratch_state = (
            Int32(_UNG_WS_HEADER) + Int32(state_mult * self.driver.max_m_blocks) > ws_cap
        ).to(Int32)

        self.persistent_ungated_kernel(
            rotation_input,
            rotation_up,
            up_suh,
            t0_w13,
            t0_w2,
            t0_w13_global,
            t0_w2_global,
            t1_w13,
            t1_w2,
            t1_w13_global,
            t1_w2_global,
            fc1,
            activated,
            fc2,
            intermediate_rotations,
            fc1_scratch,
            workspace,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            descriptor_map,
            tier0_num_experts,
            tier1_num_experts,
            tier0_up_experts,
            tier1_up_experts,
            tier0_fc2_experts,
            tier1_fc2_experts,
            active_m,
            max_live_blocks,
            persistent_ctas,
            use_scratch_state,
        ).launch(
            grid=(persistent_ctas, 1, 1),
            block=[128, 1, 1],
            min_blocks_per_mp=self.persistent_ctas_per_sm,
            stream=stream,
        )

    # ------------------------------------------------------------------
    # Low-level slab loaders, decoders, epilogue, and ungated ReLU^2 act
    # ------------------------------------------------------------------

    @cute.jit
    def _trellis_funnel256(self, a: Uint32, b: Uint32, s2: Int32) -> Uint32:
        merged = (Int64(a) << Int64(32)) | Int64(b)
        return Uint32(merged >> Int64(s2))

    @cute.jit
    def _fetch_b_slab(
        self,
        bits: cutlass.Constexpr[int],
        b_tensor_base: Int64,
        b_stage_base: Int32,
        b_tile_base_u32: Int64,
        b_k16_stride_u32: Int64,
        b_base_addr: Int64,
        b_iter_step_bytes: Int64,
        b_slab_step_bytes: Int64,
        b_off0: Int32,
        b_off1: Int32,
        b_off2: Int32,
        b_valid2: Int32,
        tile_idx: Int32,
        slab: Int32,
        b_tile_step_u32: Int64,
        b_tile_step_bytes: Int64,
        tid: Int32,
        lane: Int32,
        b_l2_policy: Uint64,
    ):
        """Branchless L2 evict-first B-slab cp.async loader (zero division in K-loop)."""
        b_dst_tid = cute.arch.shuffle_sync(b_stage_base + tid * Int32(16), lane)
        if cutlass.const_expr(bits == 4):
            # 256 chunks = 2 exact iters of 128 threads for both (N64,K128) and (N128,K64).
            slab_addr = (
                b_base_addr
                + Int64(tile_idx) * b_tile_step_bytes
                + Int64(slab) * b_slab_step_bytes
            )
            _cp_async4_l2hint(b_dst_tid, slab_addr, b_l2_policy)
            _cp_async4_l2hint(
                b_dst_tid + Int32(2048),
                slab_addr + b_iter_step_bytes,
                b_l2_policy,
            )
        elif cutlass.const_expr(bits == 5):
            # 320 chunks = 2 full + 1 half-predicated iter; offsets hoisted outside K-loop.
            slab_addr = (
                b_base_addr
                + Int64(tile_idx) * b_tile_step_bytes
                + Int64(slab) * b_slab_step_bytes
            )
            _cp_async4_l2hint(b_dst_tid, slab_addr + Int64(b_off0), b_l2_policy)
            _cp_async4_l2hint(
                b_dst_tid + Int32(2048), slab_addr + Int64(b_off1), b_l2_policy
            )
            _cp_async4_pred_l2hint(
                b_dst_tid + Int32(4096),
                slab_addr + Int64(b_off2),
                b_valid2,
                b_l2_policy,
            )
        elif cutlass.const_expr(bits == 6):
            # 384 chunks = 3 exact iters of 128 threads (zero pred, zero div in K-loop).
            slab_addr = (
                b_base_addr
                + Int64(tile_idx) * b_tile_step_bytes
                + Int64(slab) * b_slab_step_bytes
            )
            _cp_async4_l2hint(b_dst_tid, slab_addr + Int64(b_off0), b_l2_policy)
            _cp_async4_l2hint(
                b_dst_tid + Int32(2048), slab_addr + Int64(b_off1), b_l2_policy
            )
            _cp_async4_l2hint(
                b_dst_tid + Int32(4096), slab_addr + Int64(b_off2), b_l2_policy
            )
        elif cutlass.const_expr(bits == 8):
            # 512 chunks = 4 exact iters of 128 threads (zero pred, zero div, power-of-2 stride).
            slab_addr = (
                b_base_addr
                + Int64(tile_idx) * b_tile_step_bytes
                + Int64(slab) * b_slab_step_bytes
            )
            _cp_async4_l2hint(b_dst_tid, slab_addr, b_l2_policy)
            _cp_async4_l2hint(
                b_dst_tid + Int32(2048),
                slab_addr + b_iter_step_bytes,
                b_l2_policy,
            )
            _cp_async4_l2hint(
                b_dst_tid + Int32(4096),
                slab_addr + b_iter_step_bytes * Int64(2),
                b_l2_policy,
            )
            _cp_async4_l2hint(
                b_dst_tid + Int32(6144),
                slab_addr + b_iter_step_bytes * Int64(3),
                b_l2_policy,
            )
        else:
            # Generic fallback for K2/K3.
            cta_n_blocks = self.persistent_tile_n // 16
            cta_k_blocks = self.persistent_tile_k // 16
            cta_threads = 128
            chunks_per_k16 = cta_n_blocks * 2 * bits
            total_chunks = cta_k_blocks * chunks_per_k16
            iters = (total_chunks + cta_threads - 1) // cta_threads
            exact = (total_chunks % cta_threads) == 0
            slab_base_u32 = (
                b_tile_base_u32
                + Int64(tile_idx) * b_tile_step_u32
                + Int64(slab) * Int64(cta_k_blocks) * b_k16_stride_u32
            )
            for i in cutlass.range_constexpr(iters):
                chunk = Int32(i * cta_threads) + tid
                k16 = chunk // Int32(chunks_per_k16)
                in_k16 = chunk - k16 * Int32(chunks_per_k16)
                dst = b_dst_tid + Int32(i * cta_threads * 16)
                src_addr = b_tensor_base + (
                    slab_base_u32
                    + Int64(k16) * b_k16_stride_u32
                    + Int64(in_k16 * 4)
                ) * Int64(4)
                if cutlass.const_expr(exact):
                    _cp_async4_l2hint(dst, src_addr, b_l2_policy)
                else:
                    _cp_async4_pred_l2hint(
                        dst,
                        src_addr,
                        (chunk < Int32(total_chunks)).to(Int32),
                        b_l2_policy,
                    )

    @cute.jit
    def _fetch_b_slab_addr(
        self,
        bits: cutlass.Constexpr[int],
        b_stage_base: Int32,
        slab_addr: Int64,
        b_iter_step_bytes: Int64,
        b_off0: Int32,
        b_off1: Int32,
        b_off2: Int32,
        b_valid2: Int32,
        tid: Int32,
        lane: Int32,
        b_l2_policy: Uint64,
    ):
        """Running-pointer B-slab cp.async loader (zero 64-bit multiplies in K-loop)."""
        b_dst_tid = cute.arch.shuffle_sync(b_stage_base + tid * Int32(16), lane)
        if cutlass.const_expr(bits == 4):
            _cp_async4_l2hint(b_dst_tid, slab_addr, b_l2_policy)
            _cp_async4_l2hint(
                b_dst_tid + Int32(2048), slab_addr + b_iter_step_bytes, b_l2_policy
            )
        elif cutlass.const_expr(bits == 5):
            _cp_async4_l2hint(b_dst_tid, slab_addr + Int64(b_off0), b_l2_policy)
            _cp_async4_l2hint(
                b_dst_tid + Int32(2048), slab_addr + Int64(b_off1), b_l2_policy
            )
            _cp_async4_pred_l2hint(
                b_dst_tid + Int32(4096),
                slab_addr + Int64(b_off2),
                b_valid2,
                b_l2_policy,
            )
        elif cutlass.const_expr(bits == 6):
            _cp_async4_l2hint(b_dst_tid, slab_addr + Int64(b_off0), b_l2_policy)
            _cp_async4_l2hint(
                b_dst_tid + Int32(2048), slab_addr + Int64(b_off1), b_l2_policy
            )
            _cp_async4_l2hint(
                b_dst_tid + Int32(4096), slab_addr + Int64(b_off2), b_l2_policy
            )
        elif cutlass.const_expr(bits == 8):
            _cp_async4_l2hint(b_dst_tid, slab_addr, b_l2_policy)
            _cp_async4_l2hint(
                b_dst_tid + Int32(2048), slab_addr + b_iter_step_bytes, b_l2_policy
            )
            _cp_async4_l2hint(
                b_dst_tid + Int32(4096),
                slab_addr + b_iter_step_bytes * Int64(2),
                b_l2_policy,
            )
            _cp_async4_l2hint(
                b_dst_tid + Int32(6144),
                slab_addr + b_iter_step_bytes * Int64(3),
                b_l2_policy,
            )

    @cute.jit
    def _fetch_a_prerot_addr(
        self,
        a_stage_base: Int32,
        a_slab_addr: Int64,
        a_swz_off0: Int32,
        a_valid0: Int32,
    ):
        cp_async4_shared_global_pred(
            a_stage_base + a_swz_off0, a_slab_addr, a_valid0
        )

    @cute.jit
    def _fetch_a_prerot_slab(
        self,
        a_stage_base: Int32,
        a_row_base0: Int64,
        a_swz_off0: Int32,
        a_valid0: Int32,
        slab: Int32,
    ):
        slab_byte_off = Int64(slab) * Int64(self.persistent_tile_k * 2)
        cp_async4_shared_global_pred(
            a_stage_base + a_swz_off0, a_row_base0 + slab_byte_off, a_valid0
        )

    @cute.jit
    def _consume_slab(
        self,
        bits: cutlass.Constexpr[int],
        b_stage_base: Int32,
        a_rd_stage0: Int32,
        a_rd_stage1: Int32,
        a_sub_stride: Int32,
        warp_row: Int32,
        w_n: Int32,
        lane: Int32,
        prev_lane: Int32,
        g0: Int32,
        g1: Int32,
        g2: Int32,
        g3: Int32,
        g4: Int32,
        g5: Int32,
        acc,
    ):
        cta_n_blocks = self.persistent_tile_n // 16
        n_frags = cta_n_blocks // 2
        k_sub_iters = 2 if self.persistent_tile_k == 128 else 1
        tile_bytes = 32 * bits
        k16_bytes = cta_n_blocks * tile_bytes

        b_warp_base = (
            b_stage_base
            + warp_row * Int32(2 * k16_bytes)
            + w_n * Int32(n_frags * tile_bytes)
        )
        for sub in cutlass.range_constexpr(k_sub_iters):
            sub_off = Int32(0) if cutlass.const_expr(sub == 0) else a_sub_stride
            for kk in cutlass.range_constexpr(2):
                a_addr = (
                    a_rd_stage0 if cutlass.const_expr(kk == 0) else a_rd_stage1
                ) + sub_off
                a0, a1 = ldmatrix_m8n8x2_b16(a_addr)
                b_sub_base = b_warp_base + Int32((sub * 4 + kk) * k16_bytes)

                if cutlass.const_expr(bits == 4):
                    b_lane_off = b_sub_base + lane * Int32(4)
                    for jj in cutlass.range_constexpr(n_frags):
                        bw = ld_shared_u32(b_lane_off + Int32(jj * tile_bytes))
                        aw = cute.arch.shuffle_sync(bw, prev_lane)
                        if cutlass.const_expr(self.use_bw_aw_decode):
                            o0, o1, o2, o3 = (
                                packed_dequant_trellis_mul1_k4_bw_aw_to_half2x4(
                                    bw, aw
                                )
                            )
                        else:
                            win_a = bw
                            win_b = _prmt_b32_5432(bw, aw)
                            if cutlass.const_expr(self.tier0.trellis_codebook == MUL1):
                                o0, o1, o2, o3 = (
                                    packed_dequant_trellis_mul1_to_half2x4(
                                        win_a, win_b, 4
                                    )
                                )
                            else:
                                o0, o1, o2, o3 = packed_dequant_trellis_to_half2x4(
                                    win_a, win_b, 4
                                )
                        d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                            acc[jj * 4 + 0][0],
                            acc[jj * 4 + 1][0],
                            acc[jj * 4 + 2][0],
                            acc[jj * 4 + 3][0],
                            o0,
                            o2,
                            o1,
                            o3,
                            a0,
                            a1,
                        )
                        acc[jj * 4 + 0][0] = d0
                        acc[jj * 4 + 1][0] = d1
                        acc[jj * 4 + 2][0] = d2
                        acc[jj * 4 + 3][0] = d3
                elif cutlass.const_expr(bits == 8):
                    b_lane_off = b_sub_base + lane * Int32(8)
                    is_mul1 = self.tier0.trellis_codebook == MUL1
                    for jj in cutlass.range_constexpr(n_frags):
                        u0, u1 = ld_shared_v2_u32(b_lane_off + Int32(jj * tile_bytes))
                        z0 = cute.arch.shuffle_sync(u1, prev_lane)
                        o0, o1, o2, o3 = (
                            _packed_dequant_trellis_k8_u0u1_z0_to_half2x4(
                                u0, u1, z0, mul1=is_mul1
                            )
                        )
                        d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                            acc[jj * 4 + 0][0],
                            acc[jj * 4 + 1][0],
                            acc[jj * 4 + 2][0],
                            acc[jj * 4 + 3][0],
                            o0,
                            o2,
                            o1,
                            o3,
                            a0,
                            a1,
                        )
                        acc[jj * 4 + 0][0] = d0
                        acc[jj * 4 + 1][0] = d1
                        acc[jj * 4 + 2][0] = d2
                        acc[jj * 4 + 3][0] = d3
                elif cutlass.const_expr(bits == 6):
                    # g0..g4 = hoisted (i0*4, i1*4, i2*4, s2_6, delta_6).
                    for jj in cutlass.range_constexpr(n_frags):
                        tbase = b_sub_base + Int32(jj * tile_bytes)
                        z0 = ld_shared_u32(tbase + g0)
                        z1 = ld_shared_u32(tbase + g1)
                        z2 = ld_shared_u32(tbase + g2)
                        win_a, win_b = trellis_align_stream_u32x2(z0, z1, z2, g3, g4)
                        if cutlass.const_expr(self.tier0.trellis_codebook == MUL1):
                            o0, o1, o2, o3 = packed_dequant_trellis_mul1_to_half2x4(
                                win_a, win_b, 6
                            )
                        else:
                            o0, o1, o2, o3 = packed_dequant_trellis_stream_to_half2x4(
                                win_a, win_b, 6
                            )
                        d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                            acc[jj * 4 + 0][0],
                            acc[jj * 4 + 1][0],
                            acc[jj * 4 + 2][0],
                            acc[jj * 4 + 3][0],
                            o0,
                            o2,
                            o1,
                            o3,
                            a0,
                            a1,
                        )
                        acc[jj * 4 + 0][0] = d0
                        acc[jj * 4 + 1][0] = d1
                        acc[jj * 4 + 2][0] = d2
                        acc[jj * 4 + 3][0] = d3
                elif cutlass.const_expr(bits == 5):
                    # g0..g5 = hoisted (ib0*4, ib1*4, sb, ia0*4, ia1*4, sa).
                    for jj in cutlass.range_constexpr(n_frags):
                        tbase = b_sub_base + Int32(jj * tile_bytes)
                        b0 = ld_shared_u32(tbase + g0)
                        b1 = ld_shared_u32(tbase + g1)
                        x0 = ld_shared_u32(tbase + g3)
                        x1 = ld_shared_u32(tbase + g4)
                        win_b = _shf_r_wrap_u32(b0, b1, g2)
                        win_a = _shf_r_wrap_u32(x0, x1, g5)
                        if cutlass.const_expr(self.tier0.trellis_codebook == MUL1):
                            o0, o1, o2, o3 = packed_dequant_trellis_mul1_to_half2x4(
                                win_a, win_b, 5
                            )
                        else:
                            o0, o1, o2, o3 = packed_dequant_trellis_to_half2x4(
                                win_a, win_b, 5
                            )
                        d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                            acc[jj * 4 + 0][0],
                            acc[jj * 4 + 1][0],
                            acc[jj * 4 + 2][0],
                            acc[jj * 4 + 3][0],
                            o0,
                            o2,
                            o1,
                            o3,
                            a0,
                            a1,
                        )
                        acc[jj * 4 + 0][0] = d0
                        acc[jj * 4 + 1][0] = d1
                        acc[jj * 4 + 2][0] = d2
                        acc[jj * 4 + 3][0] = d3
                else:
                    # K2/K3: g0..g2 = hoisted (ia*4, ib*4, s2).
                    for jj in cutlass.range_constexpr(n_frags):
                        tbase = b_sub_base + Int32(jj * tile_bytes)
                        aw = ld_shared_u32(tbase + g0)
                        bw = ld_shared_u32(tbase + g1)
                        win_a = self._trellis_funnel256(aw, bw, g2)
                        win_b = self._trellis_funnel256(
                            aw, bw, g2 + Int32(4 * bits)
                        )
                        if cutlass.const_expr(self.tier0.trellis_codebook == MUL1):
                            o0, o1, o2, o3 = packed_dequant_trellis_mul1_to_half2x4(
                                win_a, win_b, bits
                            )
                        else:
                            o0, o1, o2, o3 = packed_dequant_trellis_to_half2x4(
                                win_a, win_b, bits
                            )
                        d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                            acc[jj * 4 + 0][0],
                            acc[jj * 4 + 1][0],
                            acc[jj * 4 + 2][0],
                            acc[jj * 4 + 3][0],
                            o0,
                            o2,
                            o1,
                            o3,
                            a0,
                            a1,
                        )
                        acc[jj * 4 + 0][0] = d0
                        acc[jj * 4 + 1][0] = d1
                        acc[jj * 4 + 2][0] = d2
                        acc[jj * 4 + 3][0] = d3

    @cute.jit
    def _epilogue_store_disjoint(
        self,
        fold_off: cutlass.Constexpr[int],
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        acc,
        global_scale_f32: cutlass.Float32,
        output_n_tile: Int32,
        route_lane: Int32,
        valid_rows: Int32,
        smem_base: Int32,
        tid: Int32,
        warp_row: Int32,
        w_n: Int32,
        lane: Int32,
        out_is_bf16: Int32,
    ):
        """1-pass or 2-pass disjoint-SMEM epilogue for N64 and N128."""
        n_frags = self.persistent_tile_n // 32
        fold_base = smem_base + Int32(fold_off)

        if cutlass.const_expr(self.epilogue_passes == 1):
            warp_fold_bytes = n_frags * 512  # 1024 B (N64) or 2048 B (N128)
            row_elems = 40 if self.persistent_tile_n == 64 else 72  # 80 B or 144 B
            if warp_row == Int32(1):
                for jj in cutlass.range_constexpr(n_frags):
                    f_addr = (
                        fold_base
                        + ((w_n * Int32(n_frags) + Int32(jj)) * Int32(32) + lane)
                        * Int32(16)
                    )
                    st_shared_v4_f32(
                        f_addr,
                        acc[jj * 4 + 0][0],
                        acc[jj * 4 + 1][0],
                        acc[jj * 4 + 2][0],
                        acc[jj * 4 + 3][0],
                    )
            cute.arch.sync_threads()

            if warp_row == Int32(0):
                f_vals = []
                for jj in cutlass.range_constexpr(n_frags):
                    f_addr = (
                        fold_base
                        + ((w_n * Int32(n_frags) + Int32(jj)) * Int32(32) + lane)
                        * Int32(16)
                    )
                    f0, f1, f2, f3 = ld_shared_v4_f32(f_addr)
                    f_vals.append((f0, f1, f2, f3))
                cute.arch.sync_warp()

                half_out_base = fold_base + w_n * Int32(warp_fold_bytes)
                row0 = (lane & Int32(3)) << Int32(1)
                row1 = row0 + Int32(1)
                col_base = lane >> Int32(2)

                for jj in cutlass.range_constexpr(n_frags):
                    f0, f1, f2, f3 = f_vals[jj]
                    v0 = (acc[jj * 4 + 0][0] + f0) * global_scale_f32
                    v1 = (acc[jj * 4 + 1][0] + f1) * global_scale_f32
                    v2 = (acc[jj * 4 + 2][0] + f2) * global_scale_f32
                    v3 = (acc[jj * 4 + 3][0] + f3) * global_scale_f32
                    col_lo = col_base + Int32(jj * 16)
                    col_hi = col_lo + Int32(8)
                    a0 = half_out_base + (row0 * Int32(row_elems) + col_lo) * Int32(2)
                    a1 = half_out_base + (row1 * Int32(row_elems) + col_lo) * Int32(2)
                    a2 = half_out_base + (row0 * Int32(row_elems) + col_hi) * Int32(2)
                    a3 = half_out_base + (row1 * Int32(row_elems) + col_hi) * Int32(2)
                    if cutlass.const_expr(self.fc2_is_bf16):
                        if out_is_bf16 != Int32(0):
                            st_shared_bf16_from_f32(a0, v0)
                            st_shared_bf16_from_f32(a1, v1)
                            st_shared_bf16_from_f32(a2, v2)
                            st_shared_bf16_from_f32(a3, v3)
                        else:
                            st_shared_f16_from_f32(a0, v0)
                            st_shared_f16_from_f32(a1, v1)
                            st_shared_f16_from_f32(a2, v2)
                            st_shared_f16_from_f32(a3, v3)
                    else:
                        st_shared_f16_from_f32(a0, v0)
                        st_shared_f16_from_f32(a1, v1)
                        st_shared_f16_from_f32(a2, v2)
                        st_shared_f16_from_f32(a3, v3)
            cute.arch.sync_warp()

            if tid < Int32(64):
                w_out = tid >> Int32(5)
                l_out = tid & Int32(31)
                row = l_out >> Int32(2)
                c8 = l_out & Int32(3)
                route_idx = cute.arch.shuffle_sync(route_lane, row)
                if row < valid_rows:
                    row_smem = (
                        fold_base
                        + w_out * Int32(warp_fold_bytes)
                        + row * Int32(row_elems * 2)
                    )
                    row_gmem_base = Int64(route_idx) * Int64(c_stride_elem) + Int64(
                        output_n_tile * Int32(self.persistent_tile_n)
                        + w_out * Int32(self.persistent_tile_n // 2)
                        + c8 * Int32(8)
                    )
                    q0, q1, q2, q3 = ld_shared_v4_u32(row_smem + c8 * Int32(16))
                    st_global_v4_u32(
                        c_tensor_base + row_gmem_base * Int64(2), q0, q1, q2, q3
                    )
                    if cutlass.const_expr(self.persistent_tile_n == 128):
                        q4, q5, q6, q7 = ld_shared_v4_u32(
                            row_smem + (c8 + Int32(4)) * Int32(16)
                        )
                        st_global_v4_u32(
                            c_tensor_base + (row_gmem_base + Int64(32)) * Int64(2),
                            q4,
                            q5,
                            q6,
                            q7,
                        )
        else:
            half_frags = n_frags // 2
            warp_fold_bytes = half_frags * 512  # 512 B (N64) or 1024 B (N128)
            row_elems = 24 if self.persistent_tile_n == 64 else 40  # 48 B or 80 B

            for p in cutlass.range_constexpr(2):
                if cutlass.const_expr(p == 1):
                    cute.arch.sync_threads()

                if warp_row == Int32(1):
                    for lj in cutlass.range_constexpr(half_frags):
                        jj = p * half_frags + lj
                        f_addr = (
                            fold_base
                            + ((w_n * Int32(half_frags) + Int32(lj)) * Int32(32) + lane)
                            * Int32(16)
                        )
                        st_shared_v4_f32(
                            f_addr,
                            acc[jj * 4 + 0][0],
                            acc[jj * 4 + 1][0],
                            acc[jj * 4 + 2][0],
                            acc[jj * 4 + 3][0],
                        )
                cute.arch.sync_threads()

                if warp_row == Int32(0):
                    f_vals = []
                    for lj in cutlass.range_constexpr(half_frags):
                        f_addr = (
                            fold_base
                            + ((w_n * Int32(half_frags) + Int32(lj)) * Int32(32) + lane)
                            * Int32(16)
                        )
                        f0, f1, f2, f3 = ld_shared_v4_f32(f_addr)
                        f_vals.append((f0, f1, f2, f3))
                    cute.arch.sync_warp()

                    half_out_base = fold_base + w_n * Int32(warp_fold_bytes)
                    row0 = (lane & Int32(3)) << Int32(1)
                    row1 = row0 + Int32(1)
                    col_base = lane >> Int32(2)

                    for lj in cutlass.range_constexpr(half_frags):
                        jj = p * half_frags + lj
                        f0, f1, f2, f3 = f_vals[lj]
                        v0 = (acc[jj * 4 + 0][0] + f0) * global_scale_f32
                        v1 = (acc[jj * 4 + 1][0] + f1) * global_scale_f32
                        v2 = (acc[jj * 4 + 2][0] + f2) * global_scale_f32
                        v3 = (acc[jj * 4 + 3][0] + f3) * global_scale_f32
                        col_lo = col_base + Int32(lj * 16)
                        col_hi = col_lo + Int32(8)
                        a0 = half_out_base + (row0 * Int32(row_elems) + col_lo) * Int32(2)
                        a1 = half_out_base + (row1 * Int32(row_elems) + col_lo) * Int32(2)
                        a2 = half_out_base + (row0 * Int32(row_elems) + col_hi) * Int32(2)
                        a3 = half_out_base + (row1 * Int32(row_elems) + col_hi) * Int32(2)
                        if cutlass.const_expr(self.fc2_is_bf16):
                            if out_is_bf16 != Int32(0):
                                st_shared_bf16_from_f32(a0, v0)
                                st_shared_bf16_from_f32(a1, v1)
                                st_shared_bf16_from_f32(a2, v2)
                                st_shared_bf16_from_f32(a3, v3)
                            else:
                                st_shared_f16_from_f32(a0, v0)
                                st_shared_f16_from_f32(a1, v1)
                                st_shared_f16_from_f32(a2, v2)
                                st_shared_f16_from_f32(a3, v3)
                        else:
                            st_shared_f16_from_f32(a0, v0)
                            st_shared_f16_from_f32(a1, v1)
                            st_shared_f16_from_f32(a2, v2)
                            st_shared_f16_from_f32(a3, v3)
                cute.arch.sync_warp()

                if tid < Int32(64):
                    w_out = tid >> Int32(5)
                    l_out = tid & Int32(31)
                    row = l_out >> Int32(2)
                    c8 = l_out & Int32(3)
                    route_idx = cute.arch.shuffle_sync(route_lane, row)
                    if cutlass.const_expr(self.persistent_tile_n == 64):
                        if row < valid_rows and c8 < Int32(2):
                            row_smem = (
                                fold_base
                                + w_out * Int32(warp_fold_bytes)
                                + row * Int32(row_elems * 2)
                            )
                            row_gmem_base = Int64(route_idx) * Int64(c_stride_elem) + Int64(
                                output_n_tile * Int32(64)
                                + w_out * Int32(32)
                                + Int32(p * 16)
                                + c8 * Int32(8)
                            )
                            q0, q1, q2, q3 = ld_shared_v4_u32(row_smem + c8 * Int32(16))
                            st_global_v4_u32(
                                c_tensor_base + row_gmem_base * Int64(2), q0, q1, q2, q3
                            )
                    else:
                        if row < valid_rows:
                            row_smem = (
                                fold_base
                                + w_out * Int32(warp_fold_bytes)
                                + row * Int32(row_elems * 2)
                            )
                            row_gmem_base = Int64(route_idx) * Int64(c_stride_elem) + Int64(
                                output_n_tile * Int32(128)
                                + w_out * Int32(64)
                                + Int32(p * 32)
                                + c8 * Int32(8)
                            )
                            q0, q1, q2, q3 = ld_shared_v4_u32(row_smem + c8 * Int32(16))
                            st_global_v4_u32(
                                c_tensor_base + row_gmem_base * Int64(2), q0, q1, q2, q3
                            )

    @cute.jit
    def _run_fused_act_ungated_relu2(
        self,
        fc1_base: Int64,
        activated_base: Int64,
        inter_rot_base: Int64,
        combined_expert: Int32,
        live_width: Int32,
        route_lane: Int32,
        valid_rows: Int32,
        warp_id: Int32,
        lane: Int32,
    ):
        """Fused 4-warp ungated rotated ReLU^2 matching trellis_transform.py BF16 boundary."""
        nblk = live_width >> Int32(7)
        total_units = valid_rows * nblk
        isz = Int64(self.intermediate_size)
        exp_rot_base = Int64(combined_expert) * Int64(2 * self.intermediate_size)
        sg0 = _lane_bit_sign_f32(lane, Int32(1))
        sg1 = _lane_bit_sign_f32(lane, Int32(2))
        sg2 = _lane_bit_sign_f32(lane, Int32(4))
        sg3 = _lane_bit_sign_f32(lane, Int32(8))
        sg4 = _lane_bit_sign_f32(lane, Int32(16))

        u = warp_id
        while u < total_units:
            r = u // nblk
            blk = u - r * nblk
            route = cute.arch.shuffle_sync(route_lane, r)
            col0 = blk * Int32(128) + lane * Int32(4)
            u_off = Int64(route) * isz + Int64(col0)
            s_off = exp_rot_base + Int64(col0)

            up01, up23 = _ld_global_cg_v2_u32(fc1_base + u_off * Int64(2))
            svu01, svu23 = ld_global_nc_v2_u32(inter_rot_base + s_off * Int64(2))
            sd01, sd23 = ld_global_nc_v2_u32(
                inter_rot_base + (s_off + isz) * Int64(2)
            )

            u0, u1 = f16x2_to_f32x2(up01)
            u2, u3 = f16x2_to_f32x2(up23)
            if cutlass.const_expr(self.use_branchless_rot):
                uh0, uh1, uh2, uh3 = self.driver._had128_quad_branchless(
                    u0, u1, u2, u3, sg0, sg1, sg2, sg3, sg4
                )
            else:
                uh0, uh1, uh2, uh3 = self.driver._had128_quad(u0, u1, u2, u3, lane)

            svu0, svu1 = f16x2_to_f32x2(svu01)
            svu2, svu3 = f16x2_to_f32x2(svu23)
            sd0, sd1 = f16x2_to_f32x2(sd01)
            sd2, sd3 = f16x2_to_f32x2(sd23)

            a0, a1, a2, a3 = self.driver._rotated_relu2_quad(
                uh0, uh1, uh2, uh3, svu0, svu1, svu2, svu3, sd0, sd1, sd2, sd3
            )
            if cutlass.const_expr(self.use_branchless_rot):
                o0, o1, o2, o3 = self.driver._had128_quad_branchless(
                    a0, a1, a2, a3, sg0, sg1, sg2, sg3, sg4
                )
            else:
                o0, o1, o2, o3 = self.driver._had128_quad(a0, a1, a2, a3, lane)

            out_off = Int64(route) * isz + Int64(col0)
            st_global_v2_u32(
                activated_base + out_off * Int64(2),
                pack_f32x2_to_f16x2(o0, o1),
                pack_f32x2_to_f16x2(o2, o3),
            )
            u += Int32(4)

    @cute.jit
    def _run_gemm_chunk_persistent(
        self,
        bits: cutlass.Constexpr[int],
        stages: cutlass.Constexpr[int],
        a_slab_bytes: cutlass.Constexpr[int],
        b_stage_bytes: cutlass.Constexpr[int],
        a_off: cutlass.Constexpr[int],
        fold_off: cutlass.Constexpr[int],
        zero16_off: cutlass.Constexpr[int],
        a_stride_bytes: Int32,
        c_tensor_base: Int64,
        c_stride_elem: Int32,
        global_scale_f32: cutlass.Float32,
        output_n_tile_start: Int32,
        n_chunk: Int32,
        a_tensor_base: Int64,
        b_tensor_base: Int64,
        b_tile_base_u32: Int64,
        b_k16_stride_u32: Int64,
        k_slabs: Int32,
        route_lane: Int32,
        valid_rows: Int32,
        smem_base: Int32,
        tid: Int32,
        warp_row: Int32,
        w_n: Int32,
        lane: Int32,
        b_l2_policy: Uint64,
        wait_dep: Int32,
        ws_state_addr: Int64,
        dep_mask: Int32,
        dep_val: Int32,
        wait_sleep: Int32,
        out_is_bf16: Int32,
    ):
        """Continuously pipelined multi-tile GEMM chunk across tile boundaries."""
        cta_n_blocks = self.persistent_tile_n // 16
        cta_k_blocks = self.persistent_tile_k // 16
        n_frags = cta_n_blocks // 2
        tile_u32 = 8 * bits
        pref = stages - 1
        b_tile_step_u32 = Int64(cta_n_blocks * tile_u32)
        b_tile_step_bytes = b_tile_step_u32 * Int64(4)

        a_base = smem_base + Int32(a_off)
        zero16_addr = smem_base + Int32(zero16_off)
        l16 = lane & Int32(15)
        r_ldm = l16 & Int32(7)
        c0_ldm = l16 >> Int32(3)
        k_base = (warp_row << Int32(2)) + c0_ldm

        a_rd_base0 = zero16_addr
        a_rd_base1 = zero16_addr
        a_stage_stride = Int32(0)
        a_sub_stride = Int32(0)
        if cutlass.const_expr(self.is_m1_bucket):
            if r_ldm == Int32(0) and valid_rows > Int32(0):
                a_rd_base0 = a_base + (k_base << Int32(4))
                a_rd_base1 = a_base + ((k_base + Int32(2)) << Int32(4))
                a_stage_stride = Int32(a_slab_bytes)
                a_sub_stride = Int32(128)
        elif cutlass.const_expr(self.persistent_tile_k == 128):
            if r_ldm < valid_rows:
                a_rd_base0 = a_base + (
                    ((r_ldm << Int32(4)) + (k_base ^ r_ldm)) << Int32(4)
                )
                a_rd_base1 = a_base + (
                    ((r_ldm << Int32(4)) + ((k_base + Int32(2)) ^ r_ldm)) << Int32(4)
                )
                a_stage_stride = Int32(a_slab_bytes)
                a_sub_stride = Int32(128)
        else:
            # tile_k == 64: 8 rows x 8 16B-chunks swizzled by (c ^ row).
            if r_ldm < valid_rows:
                a_rd_base0 = a_base + (
                    ((r_ldm << Int32(3)) + (k_base ^ r_ldm)) << Int32(4)
                )
                a_rd_base1 = a_base + (
                    ((r_ldm << Int32(3)) + ((k_base + Int32(2)) ^ r_ldm)) << Int32(4)
                )
                a_stage_stride = Int32(a_slab_bytes)
                a_sub_stride = Int32(0)

        # Hoist B-slab fetch offsets once per task (zero divisions in K-loop).
        b_base_addr = Int64(0)
        b_iter_step_bytes = Int64(0)
        b_slab_step_bytes = Int64(cta_k_blocks) * b_k16_stride_u32 * Int64(4)
        b_off0 = Int32(0)
        b_off1 = Int32(0)
        b_off2 = Int32(0)
        b_valid2 = Int32(0)
        if cutlass.const_expr(bits == 4):
            if cutlass.const_expr(self.persistent_tile_n == 64):
                k16_0 = tid >> Int32(5)
                in_k16_0 = tid & Int32(31)
                b_iter_step_bytes = Int64(4) * b_k16_stride_u32 * Int64(4)
            else:
                k16_0 = tid >> Int32(6)
                in_k16_0 = tid & Int32(63)
                b_iter_step_bytes = Int64(2) * b_k16_stride_u32 * Int64(4)
            b_base_addr = b_tensor_base + (
                b_tile_base_u32
                + Int64(k16_0) * b_k16_stride_u32
                + Int64(in_k16_0 * 4)
            ) * Int64(4)
        elif cutlass.const_expr(bits == 5):
            cpk = cta_n_blocks * 10
            b_base_addr = b_tensor_base + b_tile_base_u32 * Int64(4)
            k16_0 = tid // Int32(cpk)
            in_k16_0 = tid - k16_0 * Int32(cpk)
            b_off0 = (
                (Int64(k16_0) * b_k16_stride_u32 + Int64(in_k16_0 * 4)) * Int64(4)
            ).to(Int32)
            chunk_1 = tid + Int32(128)
            k16_1 = chunk_1 // Int32(cpk)
            in_k16_1 = chunk_1 - k16_1 * Int32(cpk)
            b_off1 = (
                (Int64(k16_1) * b_k16_stride_u32 + Int64(in_k16_1 * 4)) * Int64(4)
            ).to(Int32)
            chunk_2 = (tid & Int32(63)) + Int32(256)
            k16_2 = chunk_2 // Int32(cpk)
            in_k16_2 = chunk_2 - k16_2 * Int32(cpk)
            b_off2 = (
                (Int64(k16_2) * b_k16_stride_u32 + Int64(in_k16_2 * 4)) * Int64(4)
            ).to(Int32)
            b_valid2 = (tid < Int32(64)).to(Int32)
        elif cutlass.const_expr(bits == 6):
            cpk = cta_n_blocks * 12  # 48 (N64) or 96 (N128)
            b_base_addr = b_tensor_base + b_tile_base_u32 * Int64(4)
            k16_0 = tid // Int32(cpk)
            in_k16_0 = tid - k16_0 * Int32(cpk)
            b_off0 = (
                (Int64(k16_0) * b_k16_stride_u32 + Int64(in_k16_0 * 4)) * Int64(4)
            ).to(Int32)
            chunk_1 = tid + Int32(128)
            k16_1 = chunk_1 // Int32(cpk)
            in_k16_1 = chunk_1 - k16_1 * Int32(cpk)
            b_off1 = (
                (Int64(k16_1) * b_k16_stride_u32 + Int64(in_k16_1 * 4)) * Int64(4)
            ).to(Int32)
            chunk_2 = tid + Int32(256)
            k16_2 = chunk_2 // Int32(cpk)
            in_k16_2 = chunk_2 - k16_2 * Int32(cpk)
            b_off2 = (
                (Int64(k16_2) * b_k16_stride_u32 + Int64(in_k16_2 * 4)) * Int64(4)
            ).to(Int32)
        elif cutlass.const_expr(bits == 8):
            if cutlass.const_expr(self.persistent_tile_n == 64):
                k16_0 = tid >> Int32(6)
                in_k16_0 = tid & Int32(63)
                b_iter_step_bytes = Int64(2) * b_k16_stride_u32 * Int64(4)
            else:
                k16_0 = Int32(0)
                in_k16_0 = tid
                b_iter_step_bytes = b_k16_stride_u32 * Int64(4)
            b_base_addr = b_tensor_base + (
                b_tile_base_u32
                + Int64(k16_0) * b_k16_stride_u32
                + Int64(in_k16_0 * 4)
            ) * Int64(4)

        # Hoist per-lane trellis decode ring geometry once per task.
        prev_lane = (lane + Int32(31)) & Int32(31)
        g0 = Int32(0)
        g1 = Int32(0)
        g2 = Int32(0)
        g3 = Int32(0)
        g4 = Int32(0)
        g5 = Int32(0)
        if cutlass.const_expr(bits == 5):
            ib0, ib1, sb, _ = trellis256_lane_geom_bits(lane, 0, 4, 5)
            ia0, ia1, sa, _ = trellis256_lane_geom_bits(lane, 4, 4, 5)
            g0 = ib0 * Int32(4)
            g1 = ib1 * Int32(4)
            g2 = sb
            g3 = ia0 * Int32(4)
            g4 = ia1 * Int32(4)
            g5 = sa
        elif cutlass.const_expr(bits == 6):
            i0, i2, s2_6, delta_6 = trellis256_lane_geom_bits(lane, 0, 8, 6)
            i1 = i0 + Int32(1)
            i1 = i1 - Int32(tile_u32) * (i1 >= Int32(tile_u32)).to(Int32)
            g0 = i0 * Int32(4)
            g1 = i1 * Int32(4)
            g2 = i2 * Int32(4)
            g3 = s2_6
            g4 = delta_6
        elif cutlass.const_expr(bits not in (4, 8)):
            ia_g, ib_g, s2_g, _ = trellis256_lane_geom_bits(lane, 0, 8, bits)
            g0 = ia_g * Int32(4)
            g1 = ib_g * Int32(4)
            g2 = s2_g

        # Hoist A-slab cp.async addressing.
        if cutlass.const_expr(self.persistent_tile_k == 128):
            row0 = tid >> Int32(4)
            c0_a = tid & Int32(15)
            route0 = cute.arch.shuffle_sync(route_lane, row0)
            if cutlass.const_expr(self.is_m1_bucket):
                a_swz_off0 = c0_a << Int32(4)
                a_valid0 = (row0 == Int32(0) and valid_rows > Int32(0)).to(Int32)
            else:
                a_swz_off0 = ((row0 << Int32(4)) + (c0_a ^ row0)) << Int32(4)
                a_valid0 = (row0 < valid_rows).to(Int32)
        else:
            row0 = tid >> Int32(3)
            c0_a = tid & Int32(7)
            route0 = cute.arch.shuffle_sync(route_lane, row0 & Int32(7))
            if cutlass.const_expr(self.is_m1_bucket):
                a_swz_off0 = c0_a << Int32(4)
                a_valid0 = (tid < Int32(8) and valid_rows > Int32(0)).to(Int32)
            else:
                a_swz_off0 = (((row0 & Int32(7)) << Int32(3)) + (c0_a ^ (row0 & Int32(7)))) << Int32(4)
                a_valid0 = (tid < Int32(64) and row0 < valid_rows).to(Int32)
        a_row_base0 = (
            a_tensor_base
            + Int64(route0) * Int64(a_stride_bytes)
            + Int64(c0_a << Int32(4))
        )

        single_tile = (
            self.persistent_tile_n == 128
            and self.fc2_max_chunk == 1
            and bits in (4, 5, 6, 8)
        )
        if cutlass.const_expr(single_tile):
            # Lean single-tile N128/K64 running-pointer pipeline: zero 64-bit IMADs
            # in K-loop, zero outer chunk variables, zero pin_a branches.
            a_step_bytes = Int64(self.persistent_tile_k * 2)
            if wait_dep != Int32(0):
                self._fetch_b_slab_addr(
                    bits, smem_base, b_base_addr, b_iter_step_bytes,
                    b_off0, b_off1, b_off2, b_valid2, tid, lane, b_l2_policy,
                )
                if k_slabs > Int32(1):
                    self._fetch_b_slab_addr(
                        bits, smem_base + Int32(b_stage_bytes),
                        b_base_addr + b_slab_step_bytes, b_iter_step_bytes,
                        b_off0, b_off1, b_off2, b_valid2, tid, lane, b_l2_policy,
                    )
                if cutlass.const_expr(stages == 4):
                    if k_slabs > Int32(2):
                        self._fetch_b_slab_addr(
                            bits, smem_base + Int32(2 * b_stage_bytes),
                            b_base_addr + b_slab_step_bytes * Int64(2), b_iter_step_bytes,
                            b_off0, b_off1, b_off2, b_valid2, tid, lane, b_l2_policy,
                        )
                cute.arch.cp_async_commit_group()

                if tid == Int32(0):
                    st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
                    while (st_v & dep_mask) != dep_val:
                        _nanosleep(wait_sleep)
                        st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
                cute.arch.sync_threads()

                self._fetch_a_prerot_addr(a_base, a_row_base0, a_swz_off0, a_valid0)
                cute.arch.cp_async_commit_group()
                if k_slabs > Int32(1):
                    self._fetch_a_prerot_addr(
                        a_base + Int32(a_slab_bytes),
                        a_row_base0 + a_step_bytes, a_swz_off0, a_valid0,
                    )
                    cute.arch.cp_async_commit_group()
                    if cutlass.const_expr(stages == 4):
                        if k_slabs > Int32(2):
                            self._fetch_a_prerot_addr(
                                a_base + Int32(2 * a_slab_bytes),
                                a_row_base0 + a_step_bytes * Int64(2), a_swz_off0, a_valid0,
                            )
                            cute.arch.cp_async_commit_group()
                            cute.arch.cp_async_wait_group(2)
                        else:
                            cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(1)
                else:
                    cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()
            else:
                self._fetch_b_slab_addr(
                    bits, smem_base, b_base_addr, b_iter_step_bytes,
                    b_off0, b_off1, b_off2, b_valid2, tid, lane, b_l2_policy,
                )
                self._fetch_a_prerot_addr(a_base, a_row_base0, a_swz_off0, a_valid0)
                cute.arch.cp_async_commit_group()
                if k_slabs > Int32(1):
                    self._fetch_b_slab_addr(
                        bits, smem_base + Int32(b_stage_bytes),
                        b_base_addr + b_slab_step_bytes, b_iter_step_bytes,
                        b_off0, b_off1, b_off2, b_valid2, tid, lane, b_l2_policy,
                    )
                    self._fetch_a_prerot_addr(
                        a_base + Int32(a_slab_bytes),
                        a_row_base0 + a_step_bytes, a_swz_off0, a_valid0,
                    )
                    cute.arch.cp_async_commit_group()
                    if cutlass.const_expr(stages == 4):
                        if k_slabs > Int32(2):
                            self._fetch_b_slab_addr(
                                bits, smem_base + Int32(2 * b_stage_bytes),
                                b_base_addr + b_slab_step_bytes * Int64(2), b_iter_step_bytes,
                                b_off0, b_off1, b_off2, b_valid2, tid, lane, b_l2_policy,
                            )
                            self._fetch_a_prerot_addr(
                                a_base + Int32(2 * a_slab_bytes),
                                a_row_base0 + a_step_bytes * Int64(2), a_swz_off0, a_valid0,
                            )
                            cute.arch.cp_async_commit_group()
                            cute.arch.cp_async_wait_group(2)
                        else:
                            cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(1)
                else:
                    cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()

            acc = [
                cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(4 * n_frags)
            ]
            for idx in cutlass.range_constexpr(4 * n_frags):
                acc[idx].fill(0.0)

            b_next_addr = b_base_addr + Int64(pref) * b_slab_step_bytes
            a_next_addr = a_row_base0 + Int64(pref) * a_step_bytes
            b_stage = Int32(0)
            s = Int32(0)
            while s < k_slabs:
                if cutlass.const_expr(stages == 4):
                    wr_b_stage = (b_stage + Int32(3)) & Int32(3)
                else:
                    wr_b_stage = b_stage + Int32(2)
                    if wr_b_stage >= Int32(3):
                        wr_b_stage -= Int32(3)

                issued = (s + Int32(pref) < k_slabs).to(Int32)
                if issued != Int32(0):
                    self._fetch_b_slab_addr(
                        bits, smem_base + wr_b_stage * Int32(b_stage_bytes),
                        b_next_addr, b_iter_step_bytes,
                        b_off0, b_off1, b_off2, b_valid2, tid, lane, b_l2_policy,
                    )
                    self._fetch_a_prerot_addr(
                        a_base + wr_b_stage * Int32(a_slab_bytes),
                        a_next_addr, a_swz_off0, a_valid0,
                    )
                    cute.arch.cp_async_commit_group()
                    b_next_addr += b_slab_step_bytes
                    a_next_addr += a_step_bytes

                a_stage_off = b_stage * a_stage_stride
                self._consume_slab(
                    bits,
                    smem_base + b_stage * Int32(b_stage_bytes),
                    a_rd_base0 + a_stage_off,
                    a_rd_base1 + a_stage_off,
                    a_sub_stride,
                    warp_row,
                    w_n,
                    lane,
                    prev_lane,
                    g0,
                    g1,
                    g2,
                    g3,
                    g4,
                    g5,
                    acc,
                )

                if cutlass.const_expr(stages == 4):
                    b_stage = (b_stage + Int32(1)) & Int32(3)
                else:
                    b_stage += Int32(1)
                    if b_stage == Int32(3):
                        b_stage = Int32(0)

                if s + Int32(1) < k_slabs:
                    if issued != Int32(0):
                        cute.arch.cp_async_wait_group(pref - 1)
                        cute.arch.sync_threads()
                    elif cutlass.const_expr(stages == 4):
                        if s + Int32(2) < k_slabs:
                            cute.arch.cp_async_wait_group(1)
                            cute.arch.sync_threads()
                        else:
                            cute.arch.cp_async_wait_group(0)
                            cute.arch.sync_threads()
                    else:
                        cute.arch.cp_async_wait_group(0)
                        cute.arch.sync_threads()
                s += Int32(1)

            self._epilogue_store_disjoint(
                fold_off,
                c_tensor_base,
                c_stride_elem,
                acc,
                global_scale_f32,
                output_n_tile_start,
                route_lane,
                valid_rows,
                smem_base,
                tid,
                warp_row,
                w_n,
                lane,
                out_is_bf16,
            )
        else:
            total_steps = n_chunk * k_slabs
            pin_a = (k_slabs <= Int32(stages)).to(Int32)

            c1_p = Int32(0)
            s1_p = Int32(1)
            if k_slabs == Int32(1):
                c1_p = Int32(1)
                s1_p = Int32(0)

            c2_p = c1_p
            s2_p = s1_p + Int32(1)
            if s2_p == k_slabs:
                s2_p = Int32(0)
                c2_p += Int32(1)

            if wait_dep != Int32(0):
                # Prefetch initial cold B slabs while waiting on Phase 0 (rot).
                self._fetch_b_slab(
                    bits, b_tensor_base, smem_base, b_tile_base_u32, b_k16_stride_u32,
                    b_base_addr, b_iter_step_bytes, b_slab_step_bytes,
                    b_off0, b_off1, b_off2, b_valid2,
                    Int32(0), Int32(0), b_tile_step_u32, b_tile_step_bytes,
                    tid, lane, b_l2_policy,
                )
                if total_steps > Int32(1):
                    self._fetch_b_slab(
                        bits, b_tensor_base, smem_base + Int32(b_stage_bytes),
                        b_tile_base_u32, b_k16_stride_u32,
                        b_base_addr, b_iter_step_bytes, b_slab_step_bytes,
                        b_off0, b_off1, b_off2, b_valid2,
                        c1_p, s1_p, b_tile_step_u32, b_tile_step_bytes,
                        tid, lane, b_l2_policy,
                    )
                if cutlass.const_expr(stages == 4):
                    if total_steps > Int32(2):
                        self._fetch_b_slab(
                            bits, b_tensor_base, smem_base + Int32(2 * b_stage_bytes),
                            b_tile_base_u32, b_k16_stride_u32,
                            b_base_addr, b_iter_step_bytes, b_slab_step_bytes,
                            b_off0, b_off1, b_off2, b_valid2,
                            c2_p, s2_p, b_tile_step_u32, b_tile_step_bytes,
                            tid, lane, b_l2_policy,
                        )
                cute.arch.cp_async_commit_group()

                if tid == Int32(0):
                    st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
                    while (st_v & dep_mask) != dep_val:
                        _nanosleep(wait_sleep)
                        st_v = _ld_global_acquire_gpu_i32(ws_state_addr)
                cute.arch.sync_threads()

                self._fetch_a_prerot_slab(
                    a_base, a_row_base0, a_swz_off0, a_valid0, Int32(0)
                )
                cute.arch.cp_async_commit_group()
                if total_steps > Int32(1):
                    if pin_a == Int32(0) or c1_p == Int32(0):
                        self._fetch_a_prerot_slab(
                            a_base + Int32(a_slab_bytes),
                            a_row_base0, a_swz_off0, a_valid0, s1_p,
                        )
                    cute.arch.cp_async_commit_group()
                    if cutlass.const_expr(stages == 4):
                        if total_steps > Int32(2):
                            if pin_a == Int32(0) or c2_p == Int32(0):
                                self._fetch_a_prerot_slab(
                                    a_base + Int32(2 * a_slab_bytes),
                                    a_row_base0, a_swz_off0, a_valid0, s2_p,
                                )
                            cute.arch.cp_async_commit_group()
                            cute.arch.cp_async_wait_group(2)
                        else:
                            cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(1)
                else:
                    cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()
            else:
                self._fetch_b_slab(
                    bits, b_tensor_base, smem_base, b_tile_base_u32, b_k16_stride_u32,
                    b_base_addr, b_iter_step_bytes, b_slab_step_bytes,
                    b_off0, b_off1, b_off2, b_valid2,
                    Int32(0), Int32(0), b_tile_step_u32, b_tile_step_bytes,
                    tid, lane, b_l2_policy,
                )
                self._fetch_a_prerot_slab(
                    a_base, a_row_base0, a_swz_off0, a_valid0, Int32(0)
                )
                cute.arch.cp_async_commit_group()

                if total_steps > Int32(1):
                    self._fetch_b_slab(
                        bits, b_tensor_base, smem_base + Int32(b_stage_bytes),
                        b_tile_base_u32, b_k16_stride_u32,
                        b_base_addr, b_iter_step_bytes, b_slab_step_bytes,
                        b_off0, b_off1, b_off2, b_valid2,
                        c1_p, s1_p, b_tile_step_u32, b_tile_step_bytes,
                        tid, lane, b_l2_policy,
                    )
                    if pin_a == Int32(0) or c1_p == Int32(0):
                        self._fetch_a_prerot_slab(
                            a_base + Int32(a_slab_bytes),
                            a_row_base0, a_swz_off0, a_valid0, s1_p,
                        )
                    cute.arch.cp_async_commit_group()
                    if cutlass.const_expr(stages == 4):
                        if total_steps > Int32(2):
                            self._fetch_b_slab(
                                bits, b_tensor_base, smem_base + Int32(2 * b_stage_bytes),
                                b_tile_base_u32, b_k16_stride_u32,
                                b_base_addr, b_iter_step_bytes, b_slab_step_bytes,
                                b_off0, b_off1, b_off2, b_valid2,
                                c2_p, s2_p, b_tile_step_u32, b_tile_step_bytes,
                                tid, lane, b_l2_policy,
                            )
                            if pin_a == Int32(0) or c2_p == Int32(0):
                                self._fetch_a_prerot_slab(
                                    a_base + Int32(2 * a_slab_bytes),
                                    a_row_base0, a_swz_off0, a_valid0, s2_p,
                                )
                            cute.arch.cp_async_commit_group()
                            cute.arch.cp_async_wait_group(2)
                        else:
                            cute.arch.cp_async_wait_group(1)
                    else:
                        cute.arch.cp_async_wait_group(1)
                else:
                    cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()

            b_stage = Int32(0)
            g = Int32(0)
            next_g = Int32(pref)
            if cutlass.const_expr(stages == 4):
                next_c = c2_p
                next_s = s2_p + Int32(1)
                if next_s == k_slabs:
                    next_s = Int32(0)
                    next_c += Int32(1)
            else:
                next_c = c1_p
                next_s = s1_p + Int32(1)
                if next_s == k_slabs:
                    next_s = Int32(0)
                    next_c += Int32(1)

            acc = [
                cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(4 * n_frags)
            ]

            c_idx = Int32(0)
            while c_idx < n_chunk:
                for idx in cutlass.range_constexpr(4 * n_frags):
                    acc[idx].fill(0.0)

                s = Int32(0)
                while s < k_slabs:
                    if cutlass.const_expr(stages == 4):
                        wr_b_stage = (b_stage + Int32(3)) & Int32(3)
                    else:
                        wr_b_stage = b_stage + Int32(2)
                        if wr_b_stage >= Int32(3):
                            wr_b_stage -= Int32(3)

                    issued = (next_g < total_steps).to(Int32)
                    if issued != Int32(0):
                        self._fetch_b_slab(
                            bits, b_tensor_base, smem_base + wr_b_stage * Int32(b_stage_bytes),
                            b_tile_base_u32, b_k16_stride_u32,
                            b_base_addr, b_iter_step_bytes, b_slab_step_bytes,
                            b_off0, b_off1, b_off2, b_valid2,
                            next_c, next_s, b_tile_step_u32, b_tile_step_bytes,
                            tid, lane, b_l2_policy,
                        )
                        if pin_a == Int32(0) or next_c == Int32(0):
                            self._fetch_a_prerot_slab(
                                a_base + wr_b_stage * Int32(a_slab_bytes),
                                a_row_base0, a_swz_off0, a_valid0, next_s,
                            )
                        cute.arch.cp_async_commit_group()
                        next_g += Int32(1)
                        next_s += Int32(1)
                        if next_s == k_slabs:
                            next_s = Int32(0)
                            next_c += Int32(1)

                    a_st = b_stage
                    if pin_a != Int32(0):
                        a_st = s
                    a_stage_off = a_st * a_stage_stride
                    self._consume_slab(
                        bits,
                        smem_base + b_stage * Int32(b_stage_bytes),
                        a_rd_base0 + a_stage_off,
                        a_rd_base1 + a_stage_off,
                        a_sub_stride,
                        warp_row,
                        w_n,
                        lane,
                        prev_lane,
                        g0,
                        g1,
                        g2,
                        g3,
                        g4,
                        g5,
                        acc,
                    )

                    if cutlass.const_expr(stages == 4):
                        b_stage = (b_stage + Int32(1)) & Int32(3)
                    else:
                        b_stage += Int32(1)
                        if b_stage == Int32(3):
                            b_stage = Int32(0)

                    if s + Int32(1) < k_slabs:
                        if issued != Int32(0):
                            cute.arch.cp_async_wait_group(pref - 1)
                            cute.arch.sync_threads()
                        elif cutlass.const_expr(stages == 4):
                            if g + Int32(2) < total_steps:
                                cute.arch.cp_async_wait_group(1)
                                cute.arch.sync_threads()
                            else:
                                cute.arch.cp_async_wait_group(0)
                                cute.arch.sync_threads()
                        else:
                            cute.arch.cp_async_wait_group(0)
                            cute.arch.sync_threads()
                    else:
                        self._epilogue_store_disjoint(
                            fold_off,
                            c_tensor_base,
                            c_stride_elem,
                            acc,
                            global_scale_f32,
                            output_n_tile_start + c_idx,
                            route_lane,
                            valid_rows,
                            smem_base,
                            tid,
                            warp_row,
                            w_n,
                            lane,
                            out_is_bf16,
                        )
                        if c_idx + Int32(1) < n_chunk:
                            if issued != Int32(0):
                                cute.arch.cp_async_wait_group(pref - 1)
                                cute.arch.sync_threads()
                            elif cutlass.const_expr(stages == 4):
                                if g + Int32(2) < total_steps:
                                    cute.arch.cp_async_wait_group(1)
                                    cute.arch.sync_threads()
                                else:
                                    cute.arch.cp_async_wait_group(0)
                                    cute.arch.sync_threads()
                            else:
                                cute.arch.cp_async_wait_group(0)
                                cute.arch.sync_threads()

                    g += Int32(1)
                    s += Int32(1)
                c_idx += Int32(1)

    # ------------------------------------------------------------------
    # Unified persistent ungated kernel (rot + FC1 + ReLU^2 + FC2)
    # ------------------------------------------------------------------

    @cute.kernel
    def persistent_ungated_kernel(
        self,
        rotation_input: cute.Tensor,
        rotation_up: cute.Tensor,
        up_suh: cute.Tensor,
        t0_w13: cute.Tensor,
        t0_w2: cute.Tensor,
        t0_w13_global: cute.Tensor,
        t0_w2_global: cute.Tensor,
        t1_w13: cute.Tensor,
        t1_w2: cute.Tensor,
        t1_w13_global: cute.Tensor,
        t1_w2_global: cute.Tensor,
        fc1: cute.Tensor,
        activated: cute.Tensor,
        fc2: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        fc1_scratch: cute.Tensor,
        workspace: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        descriptor_map: cute.Tensor,
        tier0_num_experts: cutlass.Int32,
        tier1_num_experts: cutlass.Int32,
        tier0_up_experts: cutlass.Int32,
        tier1_up_experts: cutlass.Int32,
        tier0_fc2_experts: cutlass.Int32,
        tier1_fc2_experts: cutlass.Int32,
        active_m: cutlass.Int32,
        max_live_blocks: cutlass.Int32,
        persistent_ctas: cutlass.Int32,
        use_scratch_state: cutlass.Int32,
    ):
        tile_n = self.persistent_tile_n
        tile_k = self.persistent_tile_k
        cta_n_blocks = tile_n // 16
        cta_threads = 128
        stages = self.persistent_stages
        a_slab_bytes = self.persistent_a_slab_bytes
        rot_splits = self.rot_splits
        rot_ready_val = rot_splits * _UNG_ROT_DONE_STEP
        (
            b_stage_bytes,
            a_off,
            fold_off,
            zero16_off,
            ctrl_off,
            smem_words,
        ) = _ergo_persistent_smem_layout(
            tile_n, tile_k, self.max_bits, stages, a_slab_bytes, self.epilogue_passes
        )

        tidx, _, _ = cute.arch.thread_idx()
        tid = Int32(tidx)
        lane = tid & Int32(31)
        warp_id = tid >> Int32(5)
        w_n = warp_id & Int32(1)
        warp_row = warp_id >> Int32(1)

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[cutlass.Uint32, smem_words], 128
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())

        if tid == Int32(0):
            st_shared_v4_u32(
                smem_base + Int32(zero16_off),
                Uint32(0),
                Uint32(0),
                Uint32(0),
                Uint32(0),
            )
            st_shared_i32(smem_base + Int32(ctrl_off + 16), Int32(0))

        actual_blocks = packed_route_count[Int32(0)].to(Int32) >> Int32(3)
        if actual_blocks > max_live_blocks:
            actual_blocks = max_live_blocks
        if actual_blocks < Int32(0):
            actual_blocks = Int32(0)

        ws_base = get_ptr_as_int64(workspace, Int64(0))
        ws_state_base = ws_base + Int64(_UNG_WS_HEADER * 4)
        ws_ready_base = ws_state_base + Int64(max_live_blocks) * Int64(4)
        if use_scratch_state != Int32(0):
            ws_state_base = get_ptr_as_int64(fc1_scratch, Int64(0))
            ws_ready_base = ws_state_base + Int64(actual_blocks) * Int64(4)
            if actual_blocks > Int32(0):
                if tid == Int32(0):
                    claimed = _atomic_add_relaxed_gpu_i32(
                        ws_base + Int64(_UNG_WS_INIT_CLAIM * 4), Int32(1)
                    )
                    st_shared_i32(
                        smem_base + Int32(ctrl_off + 0),
                        (claimed == Int32(0)).to(Int32),
                    )
                cute.arch.sync_threads()
                if ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 0)) != Int32(0):
                    total_z = (
                        actual_blocks * Int32(2)
                        if cutlass.const_expr(self.use_ready_list)
                        else actual_blocks
                    )
                    z_idx = tid
                    while z_idx < total_z:
                        _st_global_relaxed_gpu_i32(
                            ws_state_base + Int64(z_idx) * Int64(4), Int32(0)
                        )
                        z_idx += Int32(cta_threads)
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        _st_global_release_gpu_i32(
                            ws_base + Int64(_UNG_WS_INIT_DONE * 4), Int32(1)
                        )
                else:
                    if tid == Int32(0):
                        while (
                            _ld_global_acquire_gpu_i32(
                                ws_base + Int64(_UNG_WS_INIT_DONE * 4)
                            )
                            == Int32(0)
                        ):
                            _nanosleep(Int32(16))
                    cute.arch.sync_threads()

        pdl_signaled = Int32(0)

        def _cache_build(
            rb_t: Int32,
            total_experts: Int32,
            live_routes: Int32,
            block_expert_ids: cute.Tensor,
            packed_route_indices: cute.Tensor,
            descriptor_map: cute.Tensor,
            intermediate_size: int,
            compact_weights: bool,
        ) -> Int32:
            ce = block_expert_ids[rb_t].to(Int32)
            valid = (ce >= Int32(0) and ce < total_experts).to(Int32)
            lw = Int32(intermediate_size)
            if valid != Int32(0):
                r0 = packed_route_indices[rb_t * Int32(8)].to(Int32)
                if r0 < Int32(0) or r0 >= live_routes:
                    valid = Int32(0)
                elif cutlass.const_expr(compact_weights):
                    lw = descriptor_map[
                        Int64(3) * Int64(total_experts) + Int64(ce)
                    ].to(Int32)
                    if lw <= Int32(0):
                        valid = Int32(0)
            return (
                (rb_t + Int32(1))
                | (valid << Int32(_CACHE_VALID_SHIFT))
                | (lw << Int32(_CACHE_LW_SHIFT))
            )

        if actual_blocks > Int32(0):
            total_experts = tier0_num_experts + tier1_num_experts
            live_routes = active_m * Int32(self.top_k)

            fc1_n_tiles = self.intermediate_size // tile_n
            fc2_n_tiles = self.hidden_size // tile_n
            rot_nblk = self.hidden_size // 128
            blks_per_chunk = (rot_nblk + rot_splits - 1) // rot_splits

            # Wave-aware multi-tile chunking (pure scheduling granularity: 0-bit
            # diff across chunk sizes). Compact N128 keeps fc1_chunk=1 since live
            # widths may be odd multiples of 128 (e.g. 640 = 5 * 128).
            fc1_chunk = Int32(1)
            if cutlass.const_expr(
                fc1_n_tiles % 2 == 0 and (tile_n == 64 or not self.compact_weights)
            ):
                if cutlass.const_expr(tile_n == 64):
                    fc1_t2 = actual_blocks * Int32(fc1_n_tiles // 2)
                    fc1_rem2 = fc1_t2 - (fc1_t2 // persistent_ctas) * persistent_ctas
                    if fc1_t2 >= persistent_ctas * Int32(2) and (
                        fc1_rem2 == Int32(0)
                        or fc1_rem2 * Int32(2) >= persistent_ctas
                        or fc1_t2 >= persistent_ctas * Int32(4)
                    ):
                        fc1_chunk = Int32(2)
            fc1_tasks_per_block = Int32(fc1_n_tiles) // fc1_chunk

            fc2_chunk = Int32(1)
            if cutlass.const_expr(fc2_n_tiles % 8 == 0 and self.fc2_max_chunk >= 8):
                fc2_t8 = actual_blocks * Int32(fc2_n_tiles // 8)
                fc2_rem8 = fc2_t8 - (fc2_t8 // persistent_ctas) * persistent_ctas
                if fc2_t8 >= persistent_ctas * Int32(2) and (
                    fc2_rem8 == Int32(0)
                    or fc2_rem8 * Int32(2) >= persistent_ctas
                    or fc2_t8 >= persistent_ctas * Int32(4)
                ):
                    fc2_chunk = Int32(8)
            if cutlass.const_expr(fc2_n_tiles % 4 == 0 and self.fc2_max_chunk >= 4):
                if fc2_chunk == Int32(1):
                    fc2_t4 = actual_blocks * Int32(fc2_n_tiles // 4)
                    fc2_rem4 = fc2_t4 - (fc2_t4 // persistent_ctas) * persistent_ctas
                    if fc2_t4 >= persistent_ctas * Int32(2) and (
                        fc2_rem4 == Int32(0)
                        or fc2_rem4 * Int32(2) >= persistent_ctas
                        or fc2_t4 >= persistent_ctas * Int32(3)
                    ):
                        fc2_chunk = Int32(4)
            if cutlass.const_expr(fc2_n_tiles % 2 == 0 and self.fc2_max_chunk >= 2):
                if fc2_chunk == Int32(1):
                    fc2_t2 = actual_blocks * Int32(fc2_n_tiles // 2)
                    fc2_rem2 = fc2_t2 - (fc2_t2 // persistent_ctas) * persistent_ctas
                    if fc2_t2 >= persistent_ctas * Int32(3) and (
                        fc2_rem2 == Int32(0)
                        or fc2_rem2 * Int32(2) >= persistent_ctas
                        or fc2_t2 >= persistent_ctas * Int32(4)
                    ):
                        fc2_chunk = Int32(2)
            fc2_tasks_per_block = Int32(fc2_n_tiles) // fc2_chunk

            total_rot_tasks = actual_blocks * Int32(rot_splits)
            total_fc1_tasks = actual_blocks * fc1_tasks_per_block
            total_fc2_tasks = actual_blocks * fc2_tasks_per_block

            rot_up_base = get_ptr_as_int64(rotation_up, Int64(0))
            fc1_base = get_ptr_as_int64(fc1, Int64(0))
            activated_base = get_ptr_as_int64(activated, Int64(0))
            fc2_base = get_ptr_as_int64(fc2, Int64(0))
            inter_rot_base = get_ptr_as_int64(intermediate_rotations, Int64(0))
            b_l2_policy = create_l2_evict_first_policy()

            sg0 = _lane_bit_sign_f32(lane, Int32(1))
            sg1 = _lane_bit_sign_f32(lane, Int32(2))
            sg2 = _lane_bit_sign_f32(lane, Int32(4))
            sg3 = _lane_bit_sign_f32(lane, Int32(8))
            sg4 = _lane_bit_sign_f32(lane, Int32(16))

            phase = Int32(0)
            running = Int32(1)
            while running != Int32(0):
                cute.arch.sync_threads()
                if tid == Int32(0):
                    action_d = Int32(_ACT_EXIT)
                    arg0_d = Int32(0)
                    arg1_d = Int32(0)
                    arg2_d = Int32(0)
                    got_work = Int32(0)
                    cache = ld_shared_i32_relaxed(
                        smem_base + Int32(ctrl_off + 16)
                    )
                    while got_work == Int32(0):
                        if phase == Int32(0):
                            t = _atomic_add_relaxed_gpu_i32(
                                ws_base + Int64(_UNG_WS_ROT_CURSOR * 4), Int32(1)
                            )
                            if t < total_rot_tasks:
                                if cutlass.const_expr(rot_splits == 1):
                                    rb_t = t
                                    chk_t = Int32(0)
                                elif cutlass.const_expr(rot_splits == 4):
                                    rb_t = t >> Int32(2)
                                    chk_t = t & Int32(3)
                                elif cutlass.const_expr(rot_splits == 8):
                                    rb_t = t >> Int32(3)
                                    chk_t = t & Int32(7)
                                else:
                                    rb_t = t // Int32(rot_splits)
                                    chk_t = t - rb_t * Int32(rot_splits)
                                cache_tag = cache & Int32(_CACHE_TAG_MASK)
                                if cache_tag != rb_t + Int32(1):
                                    cache = _cache_build(
                                        rb_t,
                                        total_experts,
                                        live_routes,
                                        block_expert_ids,
                                        packed_route_indices,
                                        descriptor_map,
                                        self.intermediate_size,
                                        self.compact_weights,
                                    )
                                valid_blk = (
                                    cache & Int32(_CACHE_VALID_BIT)
                                ) >> Int32(_CACHE_VALID_SHIFT)
                                if valid_blk != Int32(0):
                                    action_d = Int32(_ACT_ROT)
                                    arg0_d = rb_t
                                    arg1_d = chk_t
                                    got_work = Int32(1)
                                else:
                                    _atomic_add_acq_rel_gpu_i32(
                                        ws_state_base + Int64(rb_t) * Int64(4),
                                        Int32(_UNG_ROT_DONE_STEP),
                                    )
                            else:
                                phase = Int32(1)
                        elif phase == Int32(1):
                            t = _atomic_add_relaxed_gpu_i32(
                                ws_base + Int64(_UNG_WS_FC1_CURSOR * 4), Int32(1)
                            )
                            if t < total_fc1_tasks:
                                rb_t = t // fc1_tasks_per_block
                                c_t = t - rb_t * fc1_tasks_per_block
                                nt_t = c_t * fc1_chunk
                                cache_tag = cache & Int32(_CACHE_TAG_MASK)
                                if cache_tag != rb_t + Int32(1):
                                    cache = _cache_build(
                                        rb_t,
                                        total_experts,
                                        live_routes,
                                        block_expert_ids,
                                        packed_route_indices,
                                        descriptor_map,
                                        self.intermediate_size,
                                        self.compact_weights,
                                    )
                                valid_blk = (
                                    cache & Int32(_CACHE_VALID_BIT)
                                ) >> Int32(_CACHE_VALID_SHIFT)
                                lw_t = (
                                    cache & Int32(_CACHE_LW_MASK)
                                ) >> Int32(_CACHE_LW_SHIFT)
                                active_tile = valid_blk
                                if cutlass.const_expr(self.compact_weights):
                                    if active_tile != Int32(0):
                                        if nt_t * Int32(tile_n) >= lw_t:
                                            active_tile = Int32(0)
                                if active_tile != Int32(0):
                                    rot_ready = (
                                        (cache & Int32(_CACHE_ROT_READY_BIT))
                                        != Int32(0)
                                    ).to(Int32)
                                    if rot_ready == Int32(0):
                                        st_val = _ld_global_acquire_gpu_i32(
                                            ws_state_base
                                            + Int64(rb_t) * Int64(4)
                                        )
                                        if (
                                            st_val & Int32(_UNG_ROT_MASK)
                                        ) == Int32(rot_ready_val):
                                            rot_ready = Int32(1)
                                            cache = (
                                                cache
                                                | Int32(_CACHE_ROT_READY_BIT)
                                            )
                                    action_d = Int32(_ACT_FC1)
                                    arg0_d = rb_t
                                    arg1_d = nt_t
                                    arg2_d = rot_ready
                                    got_work = Int32(1)
                                else:
                                    old_st = _atomic_add_acq_rel_gpu_i32(
                                        ws_state_base + Int64(rb_t) * Int64(4),
                                        Int32(1),
                                    )
                                    if (old_st & Int32(_UNG_FC1_CNT_MASK)) + Int32(
                                        1
                                    ) == fc1_tasks_per_block:
                                        if valid_blk != Int32(0):
                                            action_d = Int32(_ACT_ACT_ONLY)
                                            arg0_d = rb_t
                                            got_work = Int32(1)
                                        else:
                                            if cutlass.const_expr(self.use_ready_list):
                                                rslot = _atomic_add_relaxed_gpu_i32(
                                                    ws_base
                                                    + Int64(_UNG_WS_READY_COUNT * 4),
                                                    Int32(1),
                                                )
                                                _st_global_release_gpu_i32(
                                                    ws_ready_base
                                                    + Int64(rslot) * Int64(4),
                                                    rb_t + Int32(1),
                                                )
                                            else:
                                                _atomic_add_acq_rel_gpu_i32(
                                                    ws_state_base
                                                    + Int64(rb_t) * Int64(4),
                                                    Int32(_UNG_ACT_READY_BIT),
                                                )
                            else:
                                phase = Int32(2)
                        else:
                            t = _atomic_add_relaxed_gpu_i32(
                                ws_base + Int64(_UNG_WS_FC2_CURSOR * 4), Int32(1)
                            )
                            if t < total_fc2_tasks:
                                blk_ord = t // fc2_tasks_per_block
                                c_t = t - blk_ord * fc2_tasks_per_block
                                nt_t = c_t * fc2_chunk
                                if cutlass.const_expr(self.use_ready_list):
                                    rb_p1 = _ld_global_acquire_gpu_i32(
                                        ws_ready_base + Int64(blk_ord) * Int64(4)
                                    )
                                    while rb_p1 == Int32(0):
                                        _nanosleep(Int32(self.wait_fc2_nanosleep))
                                        rb_p1 = _ld_global_acquire_gpu_i32(
                                            ws_ready_base + Int64(blk_ord) * Int64(4)
                                        )
                                    rb_t = rb_p1 - Int32(1)
                                else:
                                    rb_t = blk_ord
                                cache_tag = cache & Int32(_CACHE_TAG_MASK)
                                if cache_tag != rb_t + Int32(1):
                                    cache = _cache_build(
                                        rb_t,
                                        total_experts,
                                        live_routes,
                                        block_expert_ids,
                                        packed_route_indices,
                                        descriptor_map,
                                        self.intermediate_size,
                                        self.compact_weights,
                                    )
                                valid_blk = (
                                    cache & Int32(_CACHE_VALID_BIT)
                                ) >> Int32(_CACHE_VALID_SHIFT)
                                if valid_blk != Int32(0):
                                    pdl_now = (
                                        t + persistent_ctas >= total_fc2_tasks
                                    ).to(Int32)
                                    act_ready = Int32(1)
                                    if cutlass.const_expr(not self.use_ready_list):
                                        act_ready = (
                                            (cache & Int32(_CACHE_ACT_READY_BIT))
                                            != Int32(0)
                                        ).to(Int32)
                                        if act_ready == Int32(0):
                                            st_val = _ld_global_acquire_gpu_i32(
                                                ws_state_base
                                                + Int64(rb_t) * Int64(4)
                                            )
                                            if (
                                                st_val & Int32(_UNG_ACT_READY_BIT)
                                            ) != Int32(0):
                                                act_ready = Int32(1)
                                                cache = (
                                                    cache
                                                    | Int32(_CACHE_ACT_READY_BIT)
                                                )
                                    action_d = Int32(_ACT_FC2)
                                    arg0_d = rb_t
                                    arg1_d = nt_t
                                    arg2_d = act_ready | (pdl_now << Int32(1))
                                    got_work = Int32(1)
                            else:
                                action_d = Int32(_ACT_EXIT)
                                got_work = Int32(1)
                    st_shared_i32(smem_base + Int32(ctrl_off + 16), cache)
                    st_shared_i32(smem_base + Int32(ctrl_off + 0), action_d)
                    st_shared_i32(smem_base + Int32(ctrl_off + 4), arg0_d)
                    st_shared_i32(smem_base + Int32(ctrl_off + 8), arg1_d)
                    st_shared_i32(smem_base + Int32(ctrl_off + 12), arg2_d)
                cute.arch.sync_threads()

                action = ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 0))
                rb = ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 4))
                arg1 = ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 8))
                arg2 = ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 12))

                if action == Int32(_ACT_EXIT):
                    running = Int32(0)
                elif action == Int32(_ACT_ROT):
                    combined_expert = block_expert_ids[rb].to(Int32)
                    r_lane = live_routes
                    if lane < Int32(8):
                        r_lane = packed_route_indices[rb * Int32(8) + lane].to(Int32)
                    is_valid = (
                        lane < Int32(8)
                        and r_lane >= Int32(0)
                        and r_lane < live_routes
                    ).to(Int32)
                    valid_rows = cute.arch.warp_redux_sync(is_valid, "add")
                    route_lane = Int32(0)
                    if is_valid != Int32(0):
                        route_lane = r_lane
                    tok_lane = route_lane // Int32(self.top_k)

                    if cutlass.const_expr(rot_splits == 1):
                        blk_start = Int32(0)
                        blk_end = Int32(rot_nblk)
                    else:
                        blk_start = arg1 * Int32(blks_per_chunk)
                        blk_end = blk_start + Int32(blks_per_chunk)
                        if blk_end > Int32(rot_nblk):
                            blk_end = Int32(rot_nblk)

                    blk = blk_start + warp_id
                    while blk < blk_end:
                        col0 = blk * Int32(128) + lane * Int32(4)
                        s_off = Int64(combined_expert) * Int64(
                            self.hidden_size
                        ) + Int64(col0)
                        uw0, uw1 = _ld_global_nc_v2_u32_l2hint(
                            get_ptr_as_int64(up_suh, s_off), b_l2_policy
                        )
                        r_idx = Int32(0)
                        while r_idx < valid_rows:
                            route_r = cute.arch.shuffle_sync(route_lane, r_idx)
                            tok_r = cute.arch.shuffle_sync(tok_lane, r_idx)
                            x_off = Int64(tok_r) * Int64(self.hidden_size) + Int64(
                                col0
                            )
                            out_off = Int64(route_r) * Int64(self.hidden_size) + Int64(
                                col0
                            )
                            xw0, xw1 = ld_global_nc_v2_u32(
                                get_ptr_as_int64(rotation_input, x_off)
                            )
                            xh0 = cvt_bf16x2_to_f16x2_via_f32(xw0)
                            xh1 = cvt_bf16x2_to_f16x2_via_f32(xw1)
                            uv0, uv1 = f16x2_to_f32x2(half2_mul(xh0, uw0))
                            uv2, uv3 = f16x2_to_f32x2(half2_mul(xh1, uw1))
                            if cutlass.const_expr(self.use_branchless_rot):
                                uh0, uh1, uh2, uh3 = (
                                    self.driver._had128_quad_branchless(
                                        uv0, uv1, uv2, uv3, sg0, sg1, sg2, sg3, sg4
                                    )
                                )
                            else:
                                uh0, uh1, uh2, uh3 = self.driver._had128_quad(
                                    uv0, uv1, uv2, uv3, lane
                                )
                            st_global_v2_u32(
                                rot_up_base + out_off * Int64(2),
                                pack_f32x2_to_f16x2(uh0, uh1),
                                pack_f32x2_to_f16x2(uh2, uh3),
                            )
                            r_idx += Int32(1)
                        blk += Int32(4)

                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        _atomic_add_acq_rel_gpu_i32(
                            ws_state_base + Int64(rb) * Int64(4),
                            Int32(_UNG_ROT_DONE_STEP),
                        )
                elif action == Int32(_ACT_ACT_ONLY):
                    combined_expert = block_expert_ids[rb].to(Int32)
                    live_width = Int32(self.intermediate_size)
                    if cutlass.const_expr(self.compact_weights):
                        live_width = descriptor_map[
                            Int64(3) * Int64(total_experts) + Int64(combined_expert)
                        ].to(Int32)
                    r_lane = live_routes
                    if lane < Int32(8):
                        r_lane = packed_route_indices[rb * Int32(8) + lane].to(Int32)
                    is_valid = (
                        lane < Int32(8)
                        and r_lane >= Int32(0)
                        and r_lane < live_routes
                    ).to(Int32)
                    valid_rows = cute.arch.warp_redux_sync(is_valid, "add")
                    route_lane = Int32(0)
                    if is_valid != Int32(0):
                        route_lane = r_lane
                    if valid_rows > Int32(0) and live_width > Int32(0):
                        self._run_fused_act_ungated_relu2(
                            fc1_base,
                            activated_base,
                            inter_rot_base,
                            combined_expert,
                            live_width,
                            route_lane,
                            valid_rows,
                            warp_id,
                            lane,
                        )
                    cute.arch.sync_threads()
                    if tid == Int32(0):
                        if cutlass.const_expr(self.use_ready_list):
                            rslot = _atomic_add_relaxed_gpu_i32(
                                ws_base + Int64(_UNG_WS_READY_COUNT * 4), Int32(1)
                            )
                            _st_global_release_gpu_i32(
                                ws_ready_base + Int64(rslot) * Int64(4),
                                rb + Int32(1),
                            )
                        else:
                            _atomic_add_acq_rel_gpu_i32(
                                ws_state_base + Int64(rb) * Int64(4),
                                Int32(_UNG_ACT_READY_BIT),
                            )
                else:
                    # Unified ungated FC1 (up) / FC2 (down) pipelined chunk body.
                    is_fc1_rt = (action == Int32(_ACT_FC1)).to(Int32)
                    if is_fc1_rt == Int32(0):
                        if (arg2 & Int32(2)) != Int32(0) and pdl_signaled == Int32(0):
                            cute.arch.griddepcontrol_launch_dependents()
                            pdl_signaled = Int32(1)
                    output_n_tile = arg1
                    combined_expert = block_expert_ids[rb].to(Int32)
                    descriptor_row = Int32(2)
                    if is_fc1_rt != Int32(0):
                        descriptor_row = Int32(1)

                    live_width = Int32(self.intermediate_size)
                    weight_offset = Int64(0)
                    if cutlass.const_expr(self.compact_weights):
                        live_width = descriptor_map[
                            Int64(3) * Int64(total_experts) + Int64(combined_expert)
                        ].to(Int32)
                        weight_offset = descriptor_map[
                            (Int64(descriptor_row) + Int64(4)) * Int64(total_experts)
                            + Int64(combined_expert)
                        ].to(Int64)

                    r_lane = live_routes
                    if lane < Int32(8):
                        r_lane = packed_route_indices[rb * Int32(8) + lane].to(Int32)
                    is_valid = (
                        lane < Int32(8)
                        and r_lane >= Int32(0)
                        and r_lane < live_routes
                    ).to(Int32)
                    valid_rows = cute.arch.warp_redux_sync(is_valid, "add")
                    route_lane = Int32(0)
                    if is_valid != Int32(0):
                        route_lane = r_lane

                    descriptor = descriptor_map[
                        Int64(descriptor_row) * Int64(total_experts)
                        + Int64(combined_expert)
                    ].to(Int32)

                    if valid_rows > Int32(0) and descriptor >= Int32(0):
                        tier = descriptor >> Int32(self.descriptor_bits)
                        local_expert = descriptor & Int32(
                            (1 << self.descriptor_bits) - 1
                        )
                        t0_lim = tier0_fc2_experts
                        t1_lim = tier1_fc2_experts
                        if is_fc1_rt != Int32(0):
                            t0_lim = tier0_up_experts
                            t1_lim = tier1_up_experts
                        is_t0 = tier == Int32(0) and local_expert < t0_lim
                        is_t1 = tier == Int32(1) and local_expert < t1_lim

                        if is_t0 or is_t1:
                            a_tensor_base = activated_base
                            a_stride_bytes = Int32(self.intermediate_size * 2)
                            c_tensor_base = fc2_base
                            c_stride_elem = Int32(self.hidden_size)
                            k_slabs = (
                                live_width >> Int32(7)
                                if cutlass.const_expr(tile_k == 128)
                                else live_width >> Int32(6)
                            )
                            n_chunk = fc2_chunk
                            if cutlass.const_expr(self.use_ready_list):
                                wait_dep = Int32(0)
                                dep_mask = Int32(0)
                                dep_val = Int32(0)
                            else:
                                wait_dep = ((arg2 & Int32(1)) == Int32(0)).to(Int32)
                                dep_mask = Int32(_UNG_ACT_READY_BIT)
                                dep_val = Int32(_UNG_ACT_READY_BIT)
                            wait_sleep = Int32(self.wait_fc2_nanosleep)
                            out_is_bf16 = (
                                Int32(1) if cutlass.const_expr(self.fc2_is_bf16) else Int32(0)
                            )
                            if is_fc1_rt != Int32(0):
                                a_tensor_base = rot_up_base
                                a_stride_bytes = Int32(self.hidden_size * 2)
                                c_tensor_base = fc1_base
                                c_stride_elem = Int32(self.intermediate_size)
                                k_slabs = Int32(self.hidden_size // tile_k)
                                n_chunk = fc1_chunk
                                wait_dep = (arg2 == Int32(0)).to(Int32)
                                dep_mask = Int32(_UNG_ROT_MASK)
                                dep_val = Int32(rot_ready_val)
                                wait_sleep = Int32(self.wait_nanosleep)
                                out_is_bf16 = Int32(0)

                            ws_state_addr = ws_state_base + Int64(rb) * Int64(4)
                            global_scale_f32 = cutlass.Float32(1.0)

                            if cutlass.const_expr(self.is_uniform_bits):
                                # Uniform bitrate across both tiers: compile ONE GEMM body.
                                bits_u = self.tier0_bits
                                tile_u32_u = 8 * bits_u
                                b_base_u = get_ptr_as_int64(t1_w2, Int64(0))
                                if is_t0:
                                    b_base_u = get_ptr_as_int64(t0_w2, Int64(0))
                                b_k16_stride_u = Int64(
                                    (self.hidden_size // 16) * tile_u32_u
                                )
                                b_tile_base_u = Int64(0)
                                if is_fc1_rt != Int32(0):
                                    if is_t0:
                                        b_base_u = get_ptr_as_int64(t0_w13, Int64(0))
                                        global_scale_f32 = t0_w13_global[local_expert].to(
                                            cutlass.Float32
                                        )
                                    else:
                                        b_base_u = get_ptr_as_int64(t1_w13, Int64(0))
                                        global_scale_f32 = t1_w13_global[local_expert].to(
                                            cutlass.Float32
                                        )
                                    if cutlass.const_expr(self.compact_weights):
                                        b_k16_stride_u = (
                                            live_width.to(Int64) >> Int64(4)
                                        ) * Int64(tile_u32_u)
                                        b_tile_base_u = weight_offset + Int64(
                                            output_n_tile
                                        ) * Int64(cta_n_blocks * tile_u32_u)
                                    else:
                                        i16_n = self.intermediate_size // 16
                                        proj_expert_u32 = (
                                            (self.hidden_size // 16) * i16_n * tile_u32_u
                                        )
                                        b_k16_stride_u = Int64(i16_n * tile_u32_u)
                                        b_tile_base_u = Int64(local_expert) * Int64(
                                            proj_expert_u32
                                        ) + Int64(output_n_tile) * Int64(
                                            cta_n_blocks * tile_u32_u
                                        )
                                else:
                                    if is_t0:
                                        global_scale_f32 = t0_w2_global[local_expert].to(
                                            cutlass.Float32
                                        )
                                    else:
                                        global_scale_f32 = t1_w2_global[local_expert].to(
                                            cutlass.Float32
                                        )
                                    if cutlass.const_expr(self.compact_weights):
                                        b_tile_base_u = weight_offset + Int64(
                                            output_n_tile
                                        ) * Int64(cta_n_blocks * tile_u32_u)
                                    else:
                                        n16 = self.hidden_size // 16
                                        expert_u32 = (
                                            (self.intermediate_size // 16) * n16 * tile_u32_u
                                        )
                                        b_tile_base_u = Int64(local_expert) * Int64(
                                            expert_u32
                                        ) + Int64(output_n_tile) * Int64(
                                            cta_n_blocks * tile_u32_u
                                        )

                                self._run_gemm_chunk_persistent(
                                    bits_u,
                                    stages,
                                    a_slab_bytes,
                                    b_stage_bytes,
                                    a_off,
                                    fold_off,
                                    zero16_off,
                                    a_stride_bytes,
                                    c_tensor_base,
                                    c_stride_elem,
                                    global_scale_f32,
                                    output_n_tile,
                                    n_chunk,
                                    a_tensor_base,
                                    b_base_u,
                                    b_tile_base_u,
                                    b_k16_stride_u,
                                    k_slabs,
                                    route_lane,
                                    valid_rows,
                                    smem_base,
                                    tid,
                                    warp_row,
                                    w_n,
                                    lane,
                                    b_l2_policy,
                                    wait_dep,
                                    ws_state_addr,
                                    dep_mask,
                                    dep_val,
                                    wait_sleep,
                                    out_is_bf16,
                                )
                            elif is_t0:
                                bits0 = self.tier0_bits
                                tile_u32_0 = 8 * bits0
                                b_base_0 = get_ptr_as_int64(t0_w2, Int64(0))
                                b_k16_stride_0 = Int64(
                                    (self.hidden_size // 16) * tile_u32_0
                                )
                                b_tile_base_0 = Int64(0)
                                if is_fc1_rt != Int32(0):
                                    b_base_0 = get_ptr_as_int64(t0_w13, Int64(0))
                                    global_scale_f32 = t0_w13_global[local_expert].to(
                                        cutlass.Float32
                                    )
                                    if cutlass.const_expr(self.compact_weights):
                                        b_k16_stride_0 = (
                                            live_width.to(Int64) >> Int64(4)
                                        ) * Int64(tile_u32_0)
                                        b_tile_base_0 = weight_offset + Int64(
                                            output_n_tile
                                        ) * Int64(cta_n_blocks * tile_u32_0)
                                    else:
                                        i16_n = self.intermediate_size // 16
                                        proj_expert_u32 = (
                                            (self.hidden_size // 16) * i16_n * tile_u32_0
                                        )
                                        b_k16_stride_0 = Int64(i16_n * tile_u32_0)
                                        b_tile_base_0 = Int64(local_expert) * Int64(
                                            proj_expert_u32
                                        ) + Int64(output_n_tile) * Int64(
                                            cta_n_blocks * tile_u32_0
                                        )
                                else:
                                    global_scale_f32 = t0_w2_global[local_expert].to(
                                        cutlass.Float32
                                    )
                                    if cutlass.const_expr(self.compact_weights):
                                        b_tile_base_0 = weight_offset + Int64(
                                            output_n_tile
                                        ) * Int64(cta_n_blocks * tile_u32_0)
                                    else:
                                        n16 = self.hidden_size // 16
                                        expert_u32 = (
                                            (self.intermediate_size // 16) * n16 * tile_u32_0
                                        )
                                        b_tile_base_0 = Int64(local_expert) * Int64(
                                            expert_u32
                                        ) + Int64(output_n_tile) * Int64(
                                            cta_n_blocks * tile_u32_0
                                        )

                                self._run_gemm_chunk_persistent(
                                    bits0,
                                    stages,
                                    a_slab_bytes,
                                    b_stage_bytes,
                                    a_off,
                                    fold_off,
                                    zero16_off,
                                    a_stride_bytes,
                                    c_tensor_base,
                                    c_stride_elem,
                                    global_scale_f32,
                                    output_n_tile,
                                    n_chunk,
                                    a_tensor_base,
                                    b_base_0,
                                    b_tile_base_0,
                                    b_k16_stride_0,
                                    k_slabs,
                                    route_lane,
                                    valid_rows,
                                    smem_base,
                                    tid,
                                    warp_row,
                                    w_n,
                                    lane,
                                    b_l2_policy,
                                    wait_dep,
                                    ws_state_addr,
                                    dep_mask,
                                    dep_val,
                                    wait_sleep,
                                    out_is_bf16,
                                )
                            else:
                                bits1 = self.tier1_bits
                                tile_u32_1 = 8 * bits1
                                b_base_1 = get_ptr_as_int64(t1_w2, Int64(0))
                                b_k16_stride_1 = Int64(
                                    (self.hidden_size // 16) * tile_u32_1
                                )
                                b_tile_base_1 = Int64(0)
                                if is_fc1_rt != Int32(0):
                                    b_base_1 = get_ptr_as_int64(t1_w13, Int64(0))
                                    global_scale_f32 = t1_w13_global[local_expert].to(
                                        cutlass.Float32
                                    )
                                    if cutlass.const_expr(self.compact_weights):
                                        b_k16_stride_1 = (
                                            live_width.to(Int64) >> Int64(4)
                                        ) * Int64(tile_u32_1)
                                        b_tile_base_1 = weight_offset + Int64(
                                            output_n_tile
                                        ) * Int64(cta_n_blocks * tile_u32_1)
                                    else:
                                        i16_n = self.intermediate_size // 16
                                        proj_expert_u32 = (
                                            (self.hidden_size // 16) * i16_n * tile_u32_1
                                        )
                                        b_k16_stride_1 = Int64(i16_n * tile_u32_1)
                                        b_tile_base_1 = Int64(local_expert) * Int64(
                                            proj_expert_u32
                                        ) + Int64(output_n_tile) * Int64(
                                            cta_n_blocks * tile_u32_1
                                        )
                                else:
                                    global_scale_f32 = t1_w2_global[local_expert].to(
                                        cutlass.Float32
                                    )
                                    if cutlass.const_expr(self.compact_weights):
                                        b_tile_base_1 = weight_offset + Int64(
                                            output_n_tile
                                        ) * Int64(cta_n_blocks * tile_u32_1)
                                    else:
                                        n16 = self.hidden_size // 16
                                        expert_u32 = (
                                            (self.intermediate_size // 16) * n16 * tile_u32_1
                                        )
                                        b_tile_base_1 = Int64(local_expert) * Int64(
                                            expert_u32
                                        ) + Int64(output_n_tile) * Int64(
                                            cta_n_blocks * tile_u32_1
                                        )

                                self._run_gemm_chunk_persistent(
                                    bits1,
                                    stages,
                                    a_slab_bytes,
                                    b_stage_bytes,
                                    a_off,
                                    fold_off,
                                    zero16_off,
                                    a_stride_bytes,
                                    c_tensor_base,
                                    c_stride_elem,
                                    global_scale_f32,
                                    output_n_tile,
                                    n_chunk,
                                    a_tensor_base,
                                    b_base_1,
                                    b_tile_base_1,
                                    b_k16_stride_1,
                                    k_slabs,
                                    route_lane,
                                    valid_rows,
                                    smem_base,
                                    tid,
                                    warp_row,
                                    w_n,
                                    lane,
                                    b_l2_policy,
                                    wait_dep,
                                    ws_state_addr,
                                    dep_mask,
                                    dep_val,
                                    wait_sleep,
                                    out_is_bf16,
                                )

                    if is_fc1_rt != Int32(0):
                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            old = _atomic_add_acq_rel_gpu_i32(
                                ws_state_base + Int64(rb) * Int64(4), Int32(1)
                            )
                            is_last = (
                                (old & Int32(_UNG_FC1_CNT_MASK)) + Int32(1)
                                == fc1_tasks_per_block
                            ).to(Int32)
                            st_shared_i32(
                                smem_base + Int32(ctrl_off + 12),
                                is_last << Int32(2),
                            )
                        cute.arch.sync_threads()
                        if (
                            ld_shared_i32_relaxed(
                                smem_base + Int32(ctrl_off + 12)
                            )
                            & Int32(4)
                        ) != Int32(0):
                            if valid_rows > Int32(0) and live_width > Int32(0):
                                self._run_fused_act_ungated_relu2(
                                    fc1_base,
                                    activated_base,
                                    inter_rot_base,
                                    combined_expert,
                                    live_width,
                                    route_lane,
                                    valid_rows,
                                    warp_id,
                                    lane,
                                )
                            cute.arch.sync_threads()
                            if tid == Int32(0):
                                if cutlass.const_expr(self.use_ready_list):
                                    rslot = _atomic_add_relaxed_gpu_i32(
                                        ws_base + Int64(_UNG_WS_READY_COUNT * 4),
                                        Int32(1),
                                    )
                                    _st_global_release_gpu_i32(
                                        ws_ready_base + Int64(rslot) * Int64(4),
                                        rb + Int32(1),
                                    )
                                else:
                                    _atomic_add_acq_rel_gpu_i32(
                                        ws_state_base + Int64(rb) * Int64(4),
                                        Int32(_UNG_ACT_READY_BIT),
                                    )

        # Unique final exiting CTA resets workspace header (and inline state/ready
        # arrays if used) back to zeros for CUDA graph replay.
        cute.arch.sync_threads()
        if tid == Int32(0):
            exited = _atomic_add_acq_rel_gpu_i32(
                ws_base + Int64(_UNG_WS_EXIT_COUNT * 4), Int32(1)
            )
            is_last_cta = (exited + Int32(1) == persistent_ctas).to(Int32)
            st_shared_i32(smem_base + Int32(ctrl_off + 16), is_last_cta)
        cute.arch.sync_threads()
        if ld_shared_i32_relaxed(smem_base + Int32(ctrl_off + 16)) != Int32(0):
            ws_used = Int32(_UNG_WS_HEADER) + (
                Int32(2) * max_live_blocks
                if cutlass.const_expr(self.use_ready_list)
                else max_live_blocks
            )
            if use_scratch_state != Int32(0):
                ws_used = Int32(_UNG_WS_HEADER)
            idx = tid
            while idx < ws_used:
                _st_global_relaxed_gpu_i32(ws_base + Int64(idx) * Int64(4), Int32(0))
                idx += Int32(cta_threads)
        if pdl_signaled == Int32(0):
            cute.arch.griddepcontrol_launch_dependents()
