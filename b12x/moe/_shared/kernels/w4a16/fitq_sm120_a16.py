"""SM120 warp-specialized TMA prefill kernel for FITQ 2.0 A16 routed MoE.

Subclasses :class:`W4A16MixedTrellisWSKernel` without modifying
``mixed_trellis_ws.py`` (preserving MCG anchor CUBINs byte-for-byte):

1. Hoisted, software-pipelined table-driven PTX native decoder across all
   ``FITQ_A16_CODES`` (2.5, 3.5, 4.5, 5.0, and any future ``FitqA16Layout``)
   with early ``slot0`` release and ``slot1`` wait at ``q == 3``.
2. Hoisted, software-pipelined ``fitq_t4`` (4.0-bit) consumer loop with early
   ``slot0`` release for both flat 4-bit and mixed pairs containing 4-bit
   (compact ``fitq_split_to_half2x4`` in mixed pairs for zero register spills).
3. Deduplicated consumer loop for uniform/flat widths (``ws_codes[0] == ws_codes[1]``),
   eliminating the duplicate ``tier == 1`` K-loop copy and halving flat I-cache size.
4. Measured geometry-driven ``ws_prerotate`` policy shared identically across
   all seven widths per ``(H, I, top_k, capacity)`` so overlapping flat launches
   (``SO``) share one rotation contract while keeping deep unfused ``a=3, bc=4..8``
   TMA rings across all widths through 5-bit:
   - Narrow projections (``I // 256 <= 2``): in-tile rotation (eliminates the
     redundant prerotate DRAM round-trip on 1-2 N-tiles).
   - 4-tile projections (``I // 256 == 4``): hoist rotation only while the
     prerotated gate+up buffers fit within L2 (``<= 128 MiB``).
   - Wide projections (``I // 256 >= 8``): hoist rotation across all 8+ N-tiles.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32, Int64

from b12x._lib.intrinsics import (
    ld_shared_f32,
    ld_shared_i32_relaxed,
    ld_shared_u32,
    ld_shared_v2_u32,
    ldmatrix_m8n8x4_b16,
)
from b12x.gemm.trellis_linear._fitq import (
    FITQ_A16_CODES,
    fitq_lane_decode_consts,
    fitq_lane_words,
    fitq_native_lane_geom,
    fitq_native_load_tile,
    fitq_native_to_codes_ptx,
    fitq_q_codes_to_half2x4,
    fitq_q_lane_consts,
    fitq_q_lane_words,
    fitq_q_to_codes,
    fitq_split_to_half2x4,
    fitq_split_to_half2x4_hoisted,
)
from b12x.moe._shared.trellis_codebooks import trellis_tile_bytes

from .mixed_trellis_ws import (
    W4A16MixedTrellisWSKernel,
    _BARRIER_BYTES,
    _TILE_STAGES,
    _fence_proxy_async_shared_cta,
    _mbar_arrive,
    _mbar_wait,
)


class FitqMixedTrellisSM120WSA16Kernel(W4A16MixedTrellisWSKernel):
    """SM120 FITQ 2.0 A16 warp-specialized TMA prefill kernel."""

    SM120_FITQ_A16_VERSION = 6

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
        super().__init__(
            driver=driver,
            tier0=tier0,
            tier1=tier1,
            max_shared_mem=max_shared_mem,
            descriptor_bits=descriptor_bits,
            input_format=input_format,
            ws_tile_n=ws_tile_n,
            input_stages=input_stages,
            dynamic_tiles=dynamic_tiles,
            activations=activations,
            compact_weights=compact_weights,
            prerotate=prerotate,
            row_addresses=row_addresses,
            fc2_dtype=fc2_dtype,
        )
        n_tiles_256 = int(self.intermediate_size) // 256
        cap = int(driver.size_m)
        top_k = int(driver.top_k)
        prerot_bytes = cap * top_k * int(self.hidden_size) * 4
        # Geometry-driven prerotate shared identically across all 7 widths:
        # - <=2 N-tiles: in-tile rotation avoids redundant DRAM round-trip.
        # - 4 N-tiles: hoist only while prerotated gate+up stay in 128 MiB L2.
        # - >=8 N-tiles: hoist across all 8+ N-tiles.
        use_prerot = (n_tiles_256 >= 8) or (
            n_tiles_256 >= 4 and prerot_bytes <= 128 * 1024 * 1024
        )
        if prerotate is None and not self.row_addresses:
            self.ws_prerotate = bool(use_prerot)

        # Keep deep unfused a=3, bc=4..8 TMA rings across all widths through 5-bit.
        self.ws_fused_fc1_act = False
        self._ws_layout_fc1_fused = None
        self.ws_q_fc1_32x512 = False
        self._ws_layout_fc1_32x512 = None
        self._ws_set_phase(True)
        self._ws_max_smem_bytes = self._ws_layout_default["smem_bytes"]
        self._ws_max_shared_words = (self._ws_max_smem_bytes + 3) // 4
        self.ws_smem_bytes = self._ws_max_smem_bytes
        self.shared_words = self._ws_max_shared_words

    @property
    def __cache_key__(self) -> tuple[object, ...]:
        return (
            "fitq_sm120_ws_a16_v6",
            self.SM120_FITQ_A16_VERSION,
            super().__cache_key__,
        )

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
        """Deduplicated consumer loop: uniform/flat widths emit one K loop (halving I-cache)."""
        n_acc = 2 * self.ws_mb * self.ws_jj * 2 * 4
        acc = [cute.make_rmem_tensor((1,), cutlass.Float32) for _ in range(n_acc)]
        step = Int32(0)
        blk = Int32(0)
        ti = Int32(0)
        done = Int32(0)
        same_code = self.ws_codes[0] == self.ws_codes[1]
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
                row_scales = self._ws_header_row_scales(hdr)
                scale_lane = None
                if cutlass.const_expr(
                    self.ws_gather_scales and (not is_fc1 or self.ws_q)
                ):
                    pairs = 8 * self.ws_jj
                    pair = (tid >> Int32(5)) * Int32(pairs) + (tid & Int32(pairs - 1))
                    scale_lane = self._fitq_load_pair(row_scales, Int64(pair) * Int64(2))
                live_k = Int32(k_size)
                if cutlass.const_expr(self.ws_pair_header_k):
                    live_k = ld_shared_i32_relaxed(hdr + Int32(28))
                for i in cutlass.range_constexpr(n_acc):
                    acc[i][0] = cutlass.Float32(0.0)
                occupied = (valid + Int32(15)) // Int32(16)
                if occupied < Int32(1):
                    occupied = Int32(1)
                if occupied > Int32(self.ws_mb):
                    occupied = Int32(self.ws_mb)
                for active in cutlass.range_constexpr(1, self.ws_mb + 1):
                    if occupied == Int32(active):
                        if cutlass.const_expr(same_code):
                            step, blk = self._ws_kloop_q_pipe(
                                0, active, live_k, acc, base, tid, step, blk
                            )
                        elif tier == Int32(0):
                            step, blk = self._ws_kloop_q_pipe(
                                0, active, live_k, acc, base, tid, step, blk
                            )
                        else:
                            step, blk = self._ws_kloop_q_pipe(
                                1, active, live_k, acc, base, tid, step, blk
                            )
                        self._ws_store(
                            active, n_total, acc, tid, hdr, nt, valid, scale, c_out,
                            row_scales, scale_lane=scale_lane,
                        )
                _mbar_arrive(base + Int32(self.ws_bar_t_empty) + slot * Int32(_BARRIER_BYTES))
                ti += Int32(1)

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
        """Hoisted, software-pipelined, early-slot0-release consumer K loop.

        Covers ``fitq_fq2``, ``fitq_fq3``, ``fitq_t4``, and all ``FITQ_A16_CODES``
        (2.5, 3.5, 4.5, 5.0, and any future ``FitqA16Layout`` table entry).
        """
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

        is_t4 = kind == "fitq_t4"
        extended = kind in FITQ_A16_CODES
        jj_count = self.ws_jj
        t_off = cw * Int32(jj_count * tile_bytes)
        mixed = self.ws_bits[0] != self.ws_bits[1]

        if cutlass.const_expr(extended):
            geom = fitq_native_lane_geom(lane, kind, lean=mixed, for_s8=False)
            geom = (
                geom[0] + t_off,
                geom[1] + t_off,
                None if cutlass.const_expr(geom[2] is None) else (geom[2] + t_off),
                None if cutlass.const_expr(geom[3] is None) else (geom[3] + t_off),
                *geom[4:],
            )
        elif cutlass.const_expr(is_t4):
            ci, pi, _fi = fitq_lane_words(lane, kind)
            off_p = t_off + pi * Int32(4)
            off_c = t_off + ci * Int32(4)
            if cutlass.const_expr(mixed):
                odd_t4 = lane & Int32(1)
            else:
                _, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh = fitq_lane_decode_consts(lane)
        else:
            wp, wc, wf = fitq_q_lane_words(lane, kind)
            has_fine = wf is not None
            off_p = t_off + wp * Int32(4)
            off_c = t_off + wc * Int32(4)
            off_f = t_off + wf * Int32(4) if has_fine else None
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

            if cutlass.const_expr(extended):
                cw0, cw1, cw2, fw = fitq_native_load_tile(bc0, geom, kind)
            elif cutlass.const_expr(is_t4):
                p_c = ld_shared_u32(bc0 + off_p)
                c_c, f_c = ld_shared_v2_u32(bc0 + off_c)
            else:
                p_c = ld_shared_u32(bc0 + off_p)
                c_c = ld_shared_u32(bc0 + off_c)
                f_c = c_c
                if cutlass.const_expr(has_fine):
                    f_c = ld_shared_u32(bc0 + off_f)

            for q in cutlass.range_constexpr(8):
                chain = (q % 4) // 2
                c = Int32(2 * q) + lchunk
                pos = (c & Int32(8)) | ((c & Int32(7)) ^ lrow7)
                a_addr_q = a_row_base + pos * Int32(16)
                a_regs = []
                for mb in cutlass.range_constexpr(active):
                    a_regs.append(ldmatrix_m8n8x4_b16(a_addr_q + Int32(4096 * mb)))
                for jj in cutlass.range_constexpr(jj_count):
                    if cutlass.const_expr(extended):
                        r0, r1 = fitq_native_to_codes_ptx(cw0, cw1, cw2, fw, geom, kind)
                    elif cutlass.const_expr(is_t4):
                        if cutlass.const_expr(mixed):
                            b_frag = fitq_split_to_half2x4(c_c, p_c, f_c, odd_t4, kind)
                        else:
                            b_frag = fitq_split_to_half2x4_hoisted(
                                c_c, p_c, f_c, fk0_0, fk1_0, fk0_1, fk1_1, fsh0, fsh1, ffsh, kind
                            )
                    else:
                        r0, r1 = fitq_q_to_codes(p_c, c_c, f_c, qc, kind, False)

                    if cutlass.const_expr(q == 3 and jj + 1 == jj_count):
                        _fence_proxy_async_shared_cta()
                        _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot0 * Int32(_BARRIER_BYTES))
                        _mbar_wait(
                            base + Int32(self.ws_bar_bc_full) + slot1 * Int32(_BARRIER_BYTES),
                            ((unit0 + Int32(1)) // Int32(nc)) & Int32(1),
                        )

                    if cutlass.const_expr(jj + 1 < jj_count or q < 7):
                        next_q = q + (jj + 1) // jj_count
                        bc_n = bc0 if cutlass.const_expr(next_q < 4) else bc1
                        disp = Int32((next_q % 4) * row_bytes + ((jj + 1) % jj_count) * tile_bytes)
                        if cutlass.const_expr(extended):
                            cw0, cw1, cw2, fw = fitq_native_load_tile(bc_n + disp, geom, kind)
                        elif cutlass.const_expr(is_t4):
                            p_c = ld_shared_u32(bc_n + off_p + disp)
                            c_c, f_c = ld_shared_v2_u32(bc_n + off_c + disp)
                        else:
                            p_c = ld_shared_u32(bc_n + off_p + disp)
                            c_c = ld_shared_u32(bc_n + off_c + disp)
                            f_c = c_c
                            if cutlass.const_expr(has_fine):
                                f_c = ld_shared_u32(bc_n + off_f + disp)

                    if cutlass.const_expr(not is_t4):
                        b_frag = fitq_q_codes_to_half2x4(r0, r1, kind)
                    self._ws_mma_step(active, mb_count, chain, jj, acc, a_regs, b_frag)

            _fence_proxy_async_shared_cta()
            _mbar_arrive(base + Int32(self.ws_bar_bc_empty) + slot1 * Int32(_BARRIER_BYTES))
            _mbar_arrive(base + Int32(self.ws_bar_a_empty) + a_slot * Int32(_BARRIER_BYTES))
            step += Int32(8)
            blk += Int32(1)
            b += Int32(1)
        return step, blk
