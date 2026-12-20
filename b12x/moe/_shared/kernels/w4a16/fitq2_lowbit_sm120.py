"""SM120 dedicated kernels for paired FITQ 2.0 layers with a code below 2 bits (#1052).

A low code (``fq0p5 .. fq1p75``, tiles of W = 4 .. 14 U32 words) pairs with one routed code ``fq2`` (W 16), ``fq2p5``
(W 20), ``fq3`` (W 24), ``fq4`` (W 32) or ``fq6`` (W 48, marker 1046, static unit like fq4). These are native-width subclasses of C6's two dedicated SM120 kernels:

- :class:`W4A16MixedTrellisSM120FitqLowDecode` (decode, ``size_m <= 80``, block 8, K64/K128) subclasses
  :class:`W4A16MixedTrellisSM120FitqDecode`. It overrides only the tier width hooks: tile words from
  :func:`trellis_tile_u32` of the marker, B ring depth and stride, the hoisted 16-byte slab copy plan and the tile
  decode of the native tiers. The k8 tiers (``fq2, fq3, fq4``) keep every C6 code path (their staged word order,
  #1056, stays C6's); ``fq6`` copies its loader-staged words with the native slab copy and decodes through C6's
  k8 helpers (``fitq2_k8_*``), never with hardcoded offsets. The tile address math stays in the base's one helper ``_b_tile_address``.
- :class:`FitqMixedTrellisSM120LowWSA8Kernel` (INT8 prefill) subclasses :class:`FitqMixedTrellisSM120WSA8Kernel`.
  That kernel already sizes its weight ring by the widest native tile and addresses by ``ws_tile_words``; the
  subclass hoists the low code's lane constants out of the K loop and decodes with :func:`fitq2_low_decode`.

Low slabs are small (K128 x N64: 128 W bytes, 512 .. 1792 B), so a low tier keeps about 8 KiB in flight:
``clamp(ceil(8 KiB / slab), 4, 8)`` stages, shrunk until the base's resident CTAs per SM still fit.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32, Int64, Uint64

from b12x._lib.intrinsics import (
    cp_async4_shared_global,
    cp_async4_shared_global_pred,
    f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32,
    ldmatrix_m8n8x2_b16,
)
from b12x.gemm.trellis_linear._fitq import FITQ_Q4K6, FITQ_T4
from b12x.moe._shared.trellis_codebooks import FITQ_LOW_LAYOUTS, FITQ_Q4K6_KEY, trellis_tile_u32

from .fitq2_lowbit import fitq2_is_low, fitq2_low_decode, fitq2_low_lane_consts
from .fitq2_routed import fitq2_codes_to_half2x4, fitq2_load_lane_codes_shared
from .fitq_ws_a8_sm120 import FitqMixedTrellisSM120WSA8Kernel
from .mixed_trellis_fitq_decode_sm120 import W4A16MixedTrellisSM120FitqDecode, _q_persistent_smem_layout
from .mixed_trellis_k4 import _cp_async4_l2hint, _cp_async4_pred_l2hint

# Planner markers of the routed codes a low code pairs with on these kernels: fq2, fq2p5, fq3, fq4, fq6.
FITQ_SM120_LOW_HIGH_MARKERS = (2020, 10325, 2030, 4, FITQ_Q4K6_KEY)
# The same tiers as kernel stream widths (W4A16FusedMoeKernel.trellis_bits): k8 codes 2, 3, 4, 6 and fq2p5's marker.
_HIGH_STREAM_BITS = (2, 10325, 3, 4, 6)
# Tiers whose slabs C6's loaders copy (fq2, fq3, fq4); fq6 (6) decodes with C6's k8 helpers but copies natively.
_K8_BITS = (2, 3, 4)
_FQ6_BITS = 6
_LOW_RING_TARGET_BYTES = 8192
_LOW_RING_DEPTH = (4, 8)


def _one_low(b0: int, b1: int, high) -> bool:
    """A low code with one ``high`` partner, or a flat low layer (the same low marker in both tiers: C6's uniform
    "same" form, every expert in tier 0 and one dummy slot in tier 1)."""
    if b0 == b1:
        return b0 in FITQ_LOW_LAYOUTS
    return (b0 in FITQ_LOW_LAYOUTS and b1 in high) or (b1 in FITQ_LOW_LAYOUTS and b0 in high)


def fitq_sm120_low_pair(bits) -> bool:
    """True for planner markers ``(tier0, tier1)`` of one low code and one of fq2, fq2p5, fq3, fq4, fq6, or of a
    flat low layer ``(X, X)``."""
    b0, b1 = (int(b) for b in bits)
    return _one_low(b0, b1, FITQ_SM120_LOW_HIGH_MARKERS)


class W4A16MixedTrellisSM120FitqLowDecode(W4A16MixedTrellisSM120FitqDecode):
    """C6's SM120 persistent FITQ decode at native tile widths for a low code paired with fq2/fq2p5/fq3/fq4/fq6."""

    SM120_FITQ_LOW_DECODE_VERSION = 1

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return super().__cache_key__ + (("sm120_fitq_low_decode", self.SM120_FITQ_LOW_DECODE_VERSION),)

    # -------------------------------------------------------------- host-side width hooks
    def _sm120_tier_widths_supported(self) -> bool:
        return _one_low(int(self.tier0.trellis_bits), int(self.tier1.trellis_bits), _HIGH_STREAM_BITS)

    def _sm120_static_codes(self) -> tuple[str, ...]:
        return (FITQ_T4, FITQ_Q4K6)

    def _sm120_sizing_bits(self) -> int:
        # The base's T4 rules (tile N, three-stage T4 ring, narrow N32) apply when fq4 is the high side; every
        # other pair sizes like a Q pair (M1 A slab, N64).
        return 4 if 4 in (int(self.tier0.trellis_bits), int(self.tier1.trellis_bits)) else 3

    def _tier_tile_u32(self, bits) -> int:
        return trellis_tile_u32(int(bits))

    def _b_ring(self, bits: int, tile_n: int, ovr: dict) -> tuple[int, int]:
        return self._native_rings(tile_n, ovr)[int(bits)]

    def _native_rings(self, tile_n: int, ovr: dict) -> dict[int, tuple[int, int]]:
        """Per-tier ``(depth, slab bytes)``. k8 and fq2p5 tiers keep the base depth rule, fq6 (6 KiB N64 slabs)
        starts at three like T4; a low tier targets ``clamp(ceil(8 KiB / slab), 4, 8)`` stages. Depths are reduced
        (low rings deepest first, down to 4, then fq6 down to 2) until the persistent SMEM layout fits the base's
        resident CTAs per SM (the base budget: 102400 B / CTAs, 1 KiB reserved per CTA)."""
        cta_n_blocks = tile_n // 16
        bits = (int(self.tier0.trellis_bits), int(self.tier1.trellis_bits))
        rings = []
        for b in bits:
            slab = 32 * cta_n_blocks * self._tier_tile_u32(b)
            if "stages" in ovr:
                depth = int(ovr["stages"])
            elif b in FITQ_LOW_LAYOUTS:
                lo, hi = _LOW_RING_DEPTH
                depth = min(hi, max(lo, -(-_LOW_RING_TARGET_BYTES // slab)))
            else:
                depth = 3 if b in (4, _FQ6_BITS) and tile_n == 64 else 4
            rings.append([depth, slab])
        budget = 102400 // int(ovr.get("ctas_per_sm", 4))
        while "stages" not in ovr:
            words = _q_persistent_smem_layout(
                tile_n, tuple(rings[0]), tuple(rings[1]), self.persistent_a_slab_bytes
            )[-1]
            deep = [r for b, r in zip(bits, rings) if b in FITQ_LOW_LAYOUTS and r[0] > _LOW_RING_DEPTH[0]]
            deep = deep or [r for b, r in zip(bits, rings) if b == _FQ6_BITS and r[0] > 2]
            if words * 4 + 1024 <= budget or not deep:
                break
            max(deep, key=lambda r: r[0])[0] -= 1
        return {b: (r[0], r[1]) for b, r in zip(bits, rings)}

    def _native_copy_plan(self, bits: int, tile_n: int) -> tuple[int, int, int]:
        """``(threads, chunks, passes)``: 16-byte copies of one K128 slab over the whole contiguous run of a K16
        row (``cta_n_blocks`` tiles of 4 W bytes, a multiple of 16 B for every W here), never per tile."""
        threads = 128 if tile_n == 128 else self.persistent_threads
        row_bytes = (tile_n // 16) * 4 * self._tier_tile_u32(bits)
        if row_bytes % 16:
            raise ValueError(f"K16 row of {row_bytes} B is not a whole number of 16 B chunks")
        chunks = 8 * (row_bytes // 16)
        return threads, chunks, -(-chunks // threads)

    # -------------------------------------------------------------- device-side width hooks
    def _slab_lane_consts(self, bits, lane):
        if int(bits) in _K8_BITS or int(bits) == _FQ6_BITS:
            return super()._slab_lane_consts(bits, lane)
        kind = self.kind_by_bits[int(bits)]
        return kind, lane, (fitq2_low_lane_consts(lane, kind) if fitq2_is_low(kind) else ())

    def _b_slab_setup(
        self, bits, tile_n, tid, b_tensor_base, b_tile_base_u32, b_k16_stride_u32, n64_k_tiles: int = 0
    ):
        if int(bits) in _K8_BITS:
            return super()._b_slab_setup(
                bits, tile_n, tid, b_tensor_base, b_tile_base_u32, b_k16_stride_u32, n64_k_tiles
            )
        threads, chunks, passes = self._native_copy_plan(int(bits), tile_n)
        per_k16 = chunks // 8
        b_base_addr = b_tensor_base + b_tile_base_u32 * Int64(4)
        offs = []
        if self.fitq_n64_major and tile_n == 128 and n64_k_tiles > 0:
            tile_u32 = self._tier_tile_u32(int(bits))
            per_n64 = tile_u32
            ng_stride_u32 = Int64(n64_k_tiles * 4 * tile_u32)
            for j in range(passes):
                chunk = tid + Int32(j * threads)
                k16 = chunk // Int32(per_k16)
                in_k16 = chunk - k16 * Int32(per_k16)
                grp = in_k16 // Int32(per_n64)
                in_grp = in_k16 - grp * Int32(per_n64)
                offs.append(
                    (
                        Int64(grp) * ng_stride_u32
                        + Int64(k16) * b_k16_stride_u32
                        + Int64(in_grp * Int32(4))
                    )
                    * Int64(4)
                )
        else:
            for j in range(passes):
                chunk = tid + Int32(j * threads)
                k16 = chunk // Int32(per_k16)
                in_k16 = chunk - k16 * Int32(per_k16)
                offs.append((Int64(k16) * b_k16_stride_u32 + Int64(in_k16 * Int32(4))) * Int64(4))
        # Predicate of the last pass (used only when the chunks do not fill it).
        offs.append((tid + Int32((passes - 1) * threads) < Int32(chunks)).to(Int32))
        return b_base_addr, tuple(offs)

    def _fetch_b_slab(self, bits, tile_n, b_stage_base, b_slab_addr, offs, tid, lane, use_evict_first, b_l2_policy):
        if int(bits) in _K8_BITS:
            return super()._fetch_b_slab(
                bits, tile_n, b_stage_base, b_slab_addr, offs, tid, lane, use_evict_first, b_l2_policy
            )
        self._fetch_b_slab_native(
            int(bits), tile_n, b_stage_base, b_slab_addr, offs, tid, lane, use_evict_first, b_l2_policy
        )

    @cute.jit
    def _fetch_b_slab_native(
        self,
        bits: cutlass.Constexpr[int],
        tile_n: cutlass.Constexpr[int],
        b_stage_base: Int32,
        b_slab_addr: Int64,
        offs,
        tid: Int32,
        lane: Int32,
        use_evict_first: Int32,
        b_l2_policy: Uint64,
    ):
        """One K128 native slab: ``passes`` 16-byte copies per thread, the last predicated when partial."""
        threads, chunks, passes = self._native_copy_plan(bits, tile_n)
        partial = chunks % threads != 0
        valid = offs[passes]
        b_dst_tid = cute.arch.shuffle_sync(b_stage_base + tid * Int32(16), lane)
        if use_evict_first != Int32(0):
            for j in cutlass.range_constexpr(passes):
                dst = b_dst_tid + Int32(16 * threads * j)
                if cutlass.const_expr(partial and j + 1 == passes):
                    _cp_async4_pred_l2hint(dst, b_slab_addr + offs[j], valid, b_l2_policy)
                else:
                    _cp_async4_l2hint(dst, b_slab_addr + offs[j], b_l2_policy)
        else:
            for j in cutlass.range_constexpr(passes):
                dst = b_dst_tid + Int32(16 * threads * j)
                if cutlass.const_expr(partial and j + 1 == passes):
                    cp_async4_shared_global_pred(dst, b_slab_addr + offs[j], valid)
                else:
                    cp_async4_shared_global(dst, b_slab_addr + offs[j])

    def _consume_slab(
        self, bits, tile_n, n_frags, b_stage_base, a_rd_stage0, a_rd_stage1, a_sub_stride, warp_row, w_n, consts, acc
    ):
        if int(bits) in _K8_BITS or int(bits) == _FQ6_BITS:
            return super()._consume_slab(
                bits, tile_n, n_frags, b_stage_base, a_rd_stage0, a_rd_stage1, a_sub_stride, warp_row, w_n,
                consts, acc,
            )
        self._consume_slab_native(
            int(bits), tile_n, n_frags, b_stage_base, a_rd_stage0, a_rd_stage1, a_sub_stride, warp_row, w_n,
            consts, acc,
        )

    def _native_f16(self, kind: str, tile_base: Int32, lane: Int32, lc):
        """Option C FP16 fragments ``(h0 b0, h0 b1, h1 b0, h1 b1)`` of one native tile (all 32 lanes call)."""
        if fitq2_is_low(kind):
            return fitq2_low_decode(tile_base, lane, lc, kind, "f16")
        r0, r1 = fitq2_load_lane_codes_shared(tile_base, lane, kind)
        return fitq2_codes_to_half2x4(r0, r1, kind)

    @cute.jit
    def _consume_slab_native(
        self,
        bits: cutlass.Constexpr[int],
        tile_n: cutlass.Constexpr[int],
        n_frags: cutlass.Constexpr[int],
        b_stage_base: Int32,
        a_rd_stage0: Int32,
        a_rd_stage1: Int32,
        a_sub_stride: Int32,
        warp_row: Int32,
        w_n: Int32,
        consts,
        acc,
    ):
        """``_consume_slab_centered`` for native tiles of 4 W bytes (same warp/K16 geometry and MMA order)."""
        kind, lane, lc = consts
        chains = self.chains
        cta_n_blocks = tile_n // 16
        tile_bytes = 4 * self._tier_tile_u32(bits)
        k16_bytes = cta_n_blocks * tile_bytes
        b_warp_base = (
            b_stage_base
            + warp_row * Int32(2 * k16_bytes)
            + w_n * Int32(n_frags * tile_bytes)
        )
        for sub in cutlass.range_constexpr(1 if chains == 4 else 2):
            sub_off = Int32(0) if cutlass.const_expr(sub == 0) else a_sub_stride
            for kk in cutlass.range_constexpr(2):
                a_addr = (a_rd_stage0 if cutlass.const_expr(kk == 0) else a_rd_stage1) + sub_off
                b_sub_base = b_warp_base + Int32(
                    (kk if chains == 4 else sub * 4 + kk) * k16_bytes
                )
                a0, a1 = ldmatrix_m8n8x2_b16(a_addr)
                for jj in cutlass.range_constexpr(n_frags):
                    p0, p1, p2, p3 = self._native_f16(kind, b_sub_base + Int32(jj * tile_bytes), lane, lc)
                    d0, d1, d2, d3 = f16_mma_rhs_fragments_as_mma_a_m16n8k16_f32(
                        acc[jj * 4 + 0][0], acc[jj * 4 + 1][0],
                        acc[jj * 4 + 2][0], acc[jj * 4 + 3][0],
                        p0, p2, p1, p3, a0, a1,
                    )
                    acc[jj * 4 + 0][0] = d0
                    acc[jj * 4 + 1][0] = d1
                    acc[jj * 4 + 2][0] = d2
                    acc[jj * 4 + 3][0] = d3


class FitqMixedTrellisSM120LowWSA8Kernel(FitqMixedTrellisSM120WSA8Kernel):
    """C6's SM120 FITQ WS INT8 prefill for a low code paired with fq2/fq2p5/fq3/fq4/fq6.

    The base already runs native tiers at their own width (weight ring slot of the widest tile, ``ws_tile_words``
    addressing, no cooperative or M128 FC2 for native pairs); this subclass decodes the low tier with lane
    constants hoisted out of the K loop."""

    SM120_FITQ_LOW_WS_A8_VERSION = 1

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if not _one_low(*self.ws_bits, _HIGH_STREAM_BITS):
            raise ValueError(
                f"FitqMixedTrellisSM120LowWSA8Kernel requires a low code with fq2/fq2p5/fq3/fq4/fq6, got {self.ws_bits}"
            )

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return super().__cache_key__ + (("fitq_sm120_low_ws_a8", self.SM120_FITQ_LOW_WS_A8_VERSION),)

    def _ws_native_lane_consts(self, lane: Int32, kind: str):
        if fitq2_is_low(kind):
            return fitq2_low_lane_consts(lane, kind)
        return super()._ws_native_lane_consts(lane, kind)

    def _ws_native_s8(self, tile_base: Int32, lane: Int32, kind: str, consts):
        if fitq2_is_low(kind):
            return fitq2_low_decode(tile_base, lane, consts, kind, "s8")
        return super()._ws_native_s8(tile_base, lane, kind, consts)
