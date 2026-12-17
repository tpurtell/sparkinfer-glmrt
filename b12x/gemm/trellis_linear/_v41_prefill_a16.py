"""SM120 TMA-B warp-specialized A16 (BF16) prefill engine for DeepSeek V4.1 (R2).

100% CuTe DSL (zero Triton compute kernels). Self-contained module leaving all
frozen-base SM120 & SM121 programs 100% SHA-256 byte-identical.

Round 2 Architecture (v5):
- **Launch 1 (Column-First Row-Walking L2-Hot Ingress, ``st.global.wb``)**:
  - ``V41H128IngressBF16`` (single runtime-K program covering all 25 dense shapes):
    hoists ``suh`` outside the row loop, eliminates per-row divisions, and uses L2
    write-back stores so ``rot`` stays 100% L2-resident across all 25 dense shapes!
  - ``V41WoAIngressBF16`` (M-chunked C1 8-slice ``wo_a`` prefill):
    processes ``cur_rows <= M_CHUNK`` rows starting at ``m_off``, hoisting ``suh_g``,
    ``sh0..sh3``, and ``do_rope`` outside the row loop into a tiny L2-resident
    ``rot_chunk[8, cur_rows, 4096]`` (32-48 MiB, 5-8x smaller than R1's 256 MiB!).
- **Launch 2 (Single-Launch Hybrid Data-Parallel + Stream-K TMA-B GEMM)**:
  - **``prefill_256x128_sk``** (`tile_mode=0`): ``BM=256, BN=128, BK=64`` (2 stages +
    2-slot ping-pong epilogue <= 95.4 KiB for ALL K3/K4/K5/K6!), ``1 M-warp x 8 N-warps``,
    **2x fewer B-dequant ALU ops & 2x fewer TMA-B weight bytes**, **zero stage-boundary
    bubble** (cross-stage prefetch + pair-interleaved ``mul1_bf16_pair`` every 4 HMMAs!),
    and lock-free self-resetting Stream-K eliminating SM wave-tail idle time across
    every shape (including narrow-N ``kv``, ``q_a``, ``shared_gate_up[_tp2]``!).
  - **``prefill_128x128_sk``** (`tile_mode=1`): ``BM=128, BN=128, BK=64`` (4 stages),
    same zero-bubble cross-stage interleaved decode + single-launch hybrid DP + Stream-K.
  - **``prefill_64x128``** (`tile_mode=2`): ``BM=64, BN=128, BK=64`` (2 CTAs/SM, 3 stages)
    for small ``rows < 128``.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from b12x._lib.intrinsics import (
    bf16_mma_m16n8k16_f32,
    cp_async_bulk_g2s_mbar,
    f16x2_to_f32x2,
    ld_global_nc_v2_u32,
    ld_shared_u32,
    shared_ptr_to_u32,
)
from b12x._lib.smem import check_mbarriers_clear_of_data
from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
from b12x.integration.cuteafd.pointwise import _mul
from b12x.moe._shared.kernels.w4a16.mixed_trellis_ws import _mbar_arrive_expect_tx
from b12x.moe._shared.kernels.w4a8_trellis_decode import _w4a8_had128_quad

from ._native import (
    _cp_async_mbar_arrive_noinc,
    _fence_mbar_init,
    _mbar_init,
    _mbar_wait_ticks,
    _swizzle_tile,
    ldmatrix_m8n8x4_b16_offset,
    st_shared_v2_f32_offset,
)
from ._sm120_a8 import _cp_async4_x4_nocommit
from ._v41_mul1_decode import (
    atom_global_acq_rel_add_u32,
    bar_sync_named,
    bf16x2_to_f32x2,
    f32x2_to_bf16x2_rn,
    fence_acq_rel_gpu,
    inv_rope_suh_h128_quad_bf16_hoisted,
    ld_global_cg_v4_f32,
    ld_global_nc_i64,
    ld_shared_v4_f32,
    mul1_bf16_pair,
    mul1_bf16_unpack,
    mul1_smem_lane_geom,
    mul1_smem_load_words,
    mul1_words_to_bf16x2x4,
    st_global_cg_v2_f32,
    st_global_cs_v2_u32,
    st_global_cs_v4_f32,
    st_global_release_u32,
    st_global_wb_v2_u32,
    st_shared_u32,
)

@dsl_user_op
def _mbar_arrive_release_tma(addr: Int32, *, loc=None, ip=None):
    """Order prior generic-proxy SMEM reads before producer TMA refills on ``bar_empty``."""
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "fence.proxy.async.shared::cta;\n\tmbarrier.arrive.shared::cta.b64 _, [$0];",
        "r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# ---------------------------------------------------------------------------
# Shared Memory Layouts (verified disjoint from mbarriers)
# ---------------------------------------------------------------------------

_EPI_ROW_BYTES = 136 * 4                  # 544 B (conflict-free FP32 row stride)
_EPI_SLOT16_BYTES = 16 * _EPI_ROW_BYTES   # 8704 B

# 256x128 TMA-B A16 (1 CTA/SM, 128 prod @ 56 regs + 256 cons @ 224 regs = 64,512 == 384*168 regs!)
_A16_P256_STAGES = 2
_A16_P256_A_BYTES = 256 * 64 * 2          # 32768 B
_A16_P256_PROD_THREADS = 128
_A16_P256_CONS_THREADS = 256
_A16_P256_PROD_REGS = 56
_A16_P256_CONS_REGS = 224

# 128x128 TMA-B A16 (1 CTA/SM, 128 prod @ 56 regs + 256 cons @ 224 regs = 64,512 == 384*168 regs!)
_A16_P128_STAGES = 4
_A16_P128_A_BYTES = 128 * 64 * 2          # 16384 B
_A16_P128_PROD_THREADS = 128
_A16_P128_CONS_THREADS = 256
_A16_P128_PROD_REGS = 56
_A16_P128_CONS_REGS = 224

assert _A16_P256_PROD_THREADS * _A16_P256_PROD_REGS + _A16_P256_CONS_THREADS * _A16_P256_CONS_REGS <= 384 * 168
assert _A16_P128_PROD_THREADS * _A16_P128_PROD_REGS + _A16_P128_CONS_THREADS * _A16_P128_CONS_REGS <= 384 * 168

# 64x128 TMA-B A16 (2 CTAs/SM, 128 prod + 128 cons = 256 threads, 3 K64 stages)
_A16_P64_STAGES = 3
_A16_P64_A_BYTES = 64 * 64 * 2            # 8192 B
_A16_P64_EPI_BYTES = 8 * _EPI_ROW_BYTES   # 4352 B
_A16_P64_PROD_THREADS = 128
_A16_P64_CONS_THREADS = 128
_A16_P64_PROD_REGS = 40
_A16_P64_CONS_REGS = 216


def _a16_p256_layout(bits: int) -> tuple[int, int, int, int, int, int]:
    half_bytes = 32 * (32 * bits)  # 3072 / 4096 / 5120 / 6144 B
    stage_bytes = _A16_P256_A_BYTES + half_bytes
    bar_off = _A16_P256_STAGES * stage_bytes
    flag_off = bar_off + 96
    epi_off = bar_off + 128
    epi_bytes = 2 * _EPI_SLOT16_BYTES  # 17408 B (32-row epilogue for all K3..K6!)
    smem_bytes = epi_off + epi_bytes
    return half_bytes, stage_bytes, bar_off, flag_off, epi_off, smem_bytes


def _a16_p128_layout(bits: int) -> tuple[int, int, int, int, int, int, bool, int]:
    stages = 3 if bits == 8 else _A16_P128_STAGES
    half_bytes = 32 * (32 * bits)
    stage_bytes = _A16_P128_A_BYTES + half_bytes
    bar_off = stages * stage_bytes
    flag_off = bar_off + 112
    epi_off = bar_off + 128
    two_slot = (epi_off + 2 * _EPI_SLOT16_BYTES) <= 101376
    epi_bytes = (2 if two_slot else 1) * _EPI_SLOT16_BYTES
    smem_bytes = epi_off + epi_bytes
    return half_bytes, stage_bytes, bar_off, flag_off, epi_off, smem_bytes, two_slot, stages


def _a16_p64_layout(bits: int) -> tuple[int, int, int, int, int, int]:
    stages = 2 if bits == 8 else _A16_P64_STAGES
    half_bytes = 32 * (32 * bits)
    stage_bytes = _A16_P64_A_BYTES + half_bytes
    bar_off = stages * stage_bytes
    epi_off = bar_off + 128
    smem_bytes = epi_off + _A16_P64_EPI_BYTES
    return half_bytes, stage_bytes, bar_off, epi_off, smem_bytes, stages


for _b in (3, 4, 5, 6, 8):
    _, _sb256, _bo256, _fo256, _eo256, _sm256 = _a16_p256_layout(_b)
    assert _sm256 <= 101376, f"A16 256x128 K{_b} smem {_sm256} > 101376"
    check_mbarriers_clear_of_data(
        f"V41 A16 TMA 256x128 K{_b}",
        [("bars", _bo256, _bo256 + 24 * _A16_P256_STAGES)],
        [("ring", 0, _A16_P256_STAGES * _sb256), ("flag", _fo256, _fo256 + 16), ("epi", _eo256, _eo256 + 2 * _EPI_SLOT16_BYTES)],
        total=_sm256,
    )
    _, _sb128, _bo128, _fo128, _eo128, _sm128, _two128, _st128 = _a16_p128_layout(_b)
    _eb128 = (2 if _two128 else 1) * _EPI_SLOT16_BYTES
    assert _sm128 <= 101376, f"A16 128x128 K{_b} smem {_sm128} > 101376"
    check_mbarriers_clear_of_data(
        f"V41 A16 TMA 128x128 K{_b}",
        [("bars", _bo128, _bo128 + 24 * _st128)],
        [("ring", 0, _st128 * _sb128), ("flag", _fo128, _fo128 + 16), ("epi", _eo128, _eo128 + _eb128)],
        total=_sm128,
    )
    _, _sb64, _bo64, _eo64, _sm64, _st64 = _a16_p64_layout(_b)
    assert _sm64 <= 50688, f"A16 64x128 K{_b} smem {_sm64} > 50688 (2 CTAs/SM)"
    check_mbarriers_clear_of_data(
        f"V41 A16 TMA 64x128 K{_b}",
        [("bars", _bo64, _bo64 + 24 * _st64)],
        [("ring", 0, _st64 * _sb64), ("epi", _eo64, _eo64 + _A16_P64_EPI_BYTES)],
        total=_sm64,
    )


# ---------------------------------------------------------------------------
# 1. Launch 1 Column-First Row-Walking L2-Hot Ingress Kernels (st.global.wb!)
# ---------------------------------------------------------------------------

class V41H128IngressBF16:
    """100%-warp-utilized hoisted-``suh`` row-walking ``H128(BF16(x) * FP16(suh)) -> L2-hot BF16 rot``."""

    @cute.kernel
    def kernel(
        self, x_p: cute.Pointer, suh_p: cute.Pointer, rot_p: cute.Pointer,
        rows: Int32, k: Int32, row_workers: Int32,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        x_ptr = Int64(x_p.toint())
        suh_ptr = Int64(suh_p.toint())
        rot_ptr = Int64(rot_p.toint())
        k_i64 = k.to(Int64)
        row_bytes = k_i64 * Int64(2)
        num_kb = k >> Int32(7)
        total_warps = row_workers * num_kb
        total_tasks = (total_warps + Int32(7)) >> Int32(3)

        while task < total_tasks:
            wid = task * Int32(8) + warp
            if wid < total_warps:
                worker = wid // num_kb
                kb = wid - worker * num_kb
                col_b2 = (kb * Int32(128) + lane * Int32(4)).to(Int64) * Int64(2)
                s01, s23 = ld_global_nc_v2_u32(suh_ptr + col_b2)
                s0, s1 = f16x2_to_f32x2(s01)
                s2, s3 = f16x2_to_f32x2(s23)

                per = rows // row_workers
                rem = rows - per * row_workers
                r_start = worker * per + min(worker, rem)
                r_cnt = per + (worker < rem).to(Int32)

                off = r_start.to(Int64) * row_bytes + col_b2
                i = Int32(0)
                while i < r_cnt:
                    x01, x23 = ld_global_nc_v2_u32(x_ptr + off)
                    f0, f1 = bf16x2_to_f32x2(x01)
                    f2, f3 = bf16x2_to_f32x2(x23)
                    h0, h1, h2, h3 = _w4a8_had128_quad(
                        _mul(f0, s0), _mul(f1, s1), _mul(f2, s2), _mul(f3, s3), lane,
                    )
                    st_global_wb_v2_u32(
                        rot_ptr + off,
                        f32x2_to_bf16x2_rn(h0, h1),
                        f32x2_to_bf16x2_rn(h2, h3),
                    )
                    off = off + row_bytes
                    i += Int32(1)
            task += step

    @cute.jit
    def __call__(
        self, x: cute.Pointer, suh: cute.Pointer, rot: cute.Pointer,
        rows: Int32, k: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        if rows > Int32(0):
            num_kb = k >> Int32(7)
            row_workers = max(Int32(1), min(rows, (cta_limit * Int32(8)) // num_kb))
            total_tasks = (row_workers * num_kb + Int32(7)) >> Int32(3)
            grid_x = min(total_tasks, cta_limit)
            if grid_x < Int32(1):
                grid_x = Int32(1)
            self.kernel(x, suh, rot, rows, k, row_workers).launch(
                grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream,
            )


class V41WoAIngressBF16:
    """M-chunked column-first inverse RoPE + 8-slice ``suh[g]`` + ``H128 -> L2-hot rot_chunk``."""

    @cute.kernel
    def kernel(
        self, x_p: cute.Pointer, freq_p: cute.Pointer, suh_ptrs_p: cute.Pointer,
        rot_p: cute.Pointer, m_off: Int32, cur_rows: Int32, row_workers: Int32,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        x_ptr = Int64(x_p.toint())
        freq_ptr = Int64(freq_p.toint())
        suh_ptrs = Int64(suh_ptrs_p.toint())
        rot_ptr = Int64(rot_p.toint())
        cur_rows_i64 = cur_rows.to(Int64)
        total_tasks = row_workers * Int32(32)
        f_col_off = ((lane - Int32(16)) * Int32(16)).to(Int64)

        while task < total_tasks:
            chunk = task & Int32(31)
            worker = task >> Int32(5)
            slice_g = chunk >> Int32(2)
            kb = (chunk & Int32(3)) * Int32(8) + warp
            col_in_slice = kb * Int32(128) + lane * Int32(4)
            col_in_x = slice_g * Int32(4096) + col_in_slice

            suh_g = ld_global_nc_i64(suh_ptrs + slice_g.to(Int64) * Int64(8))
            s01, s23 = ld_global_nc_v2_u32(suh_g + col_in_slice.to(Int64) * Int64(2))
            sh0, sh1 = f16x2_to_f32x2(s01)
            sh2, sh3 = f16x2_to_f32x2(s23)
            do_rope = (((kb & Int32(3)) == Int32(3)) and (lane >= Int32(16))).to(Int32)

            per = cur_rows // row_workers
            rem = cur_rows - per * row_workers
            r_start = worker * per + min(worker, rem)
            r_cnt = per + (worker < rem).to(Int32)

            g_r0 = m_off + r_start
            x_addr = x_ptr + (g_r0.to(Int64) * Int64(32768) + col_in_x.to(Int64)) * Int64(2)
            f_addr = freq_ptr + g_r0.to(Int64) * Int64(64 * 4) + f_col_off
            dst_addr = rot_ptr + (
                (slice_g.to(Int64) * cur_rows_i64 + r_start.to(Int64)) * Int64(4096) + col_in_slice.to(Int64)
            ) * Int64(2)

            i = Int32(0)
            while i < r_cnt:
                bf01, bf23 = inv_rope_suh_h128_quad_bf16_hoisted(
                    x_addr, f_addr, sh0, sh1, sh2, sh3, do_rope, lane
                )
                st_global_wb_v2_u32(dst_addr, bf01, bf23)
                x_addr = x_addr + Int64(32768 * 2)
                f_addr = f_addr + Int64(64 * 4)
                dst_addr = dst_addr + Int64(4096 * 2)
                i += Int32(1)
            task += step

    @cute.jit
    def __call__(
        self, x: cute.Pointer, frequencies: cute.Pointer, suh_ptrs: cute.Pointer,
        rot: cute.Pointer, m_off: Int32, cur_rows: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        if cur_rows > Int32(0):
            row_workers = max(Int32(1), min(cur_rows, cta_limit // Int32(32)))
            grid_x = min(row_workers * Int32(32), cta_limit)
            if grid_x < Int32(1):
                grid_x = Int32(1)
            self.kernel(x, frequencies, suh_ptrs, rot, m_off, cur_rows, row_workers).launch(
                grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream,
            )


# ---------------------------------------------------------------------------
# 2. Launch 2 TMA-B A16 GEMM (256x128 Stream-K, 128x128 Stream-K, 64x128)
# ---------------------------------------------------------------------------

class V41PrefillA16:
    """SM120 TMA-B A16 prefill (``256x128_sk``, ``128x128_sk``, ``64x128``) with fused H128+svh or raw_f32."""

    def __init__(
        self,
        bits: int,
        side: int,
        out_f32: bool = False,
        wo_a_mode: bool = False,
        out_raw_f32: bool = False,
    ):
        if bits not in (3, 4, 5, 6, 8):
            raise ValueError(f"Unsupported MUL1 bits={bits}")
        if side not in (1, 2):
            raise ValueError(f"Unsupported side={side}")
        if wo_a_mode and out_raw_f32:
            raise ValueError("wo_a_mode does not support out_raw_f32")
        self.bits = int(bits)
        self.side = int(side)
        self.input_units = self.side == 2
        self.out_raw_f32 = bool(out_raw_f32)
        self.out_f32 = bool(out_f32) or self.out_raw_f32
        self.wo_a_mode = bool(wo_a_mode)
        self.tile_bytes = 32 * self.bits
        self.k16_stride = 8 * self.tile_bytes
        (
            self.half_bytes,
            self.p256_stage,
            self.bar256_off,
            self.flag256_off,
            self.epi256_off,
            self.smem256_bytes,
        ) = _a16_p256_layout(self.bits)
        (
            _,
            self.p128_stage,
            self.bar128_off,
            self.flag128_off,
            self.epi128_off,
            self.smem128_bytes,
            self.p128_two_slot_epi,
            self.p128_stages,
        ) = _a16_p128_layout(self.bits)
        (
            _,
            self.p64_stage,
            self.bar64_off,
            self.epi64_off,
            self.smem64_bytes,
            self.p64_stages,
        ) = _a16_p64_layout(self.bits)

    def _storage_bytes(self, nbytes: int):
        class Storage:
            pass

        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, nbytes], 1024],
        }
        return cute.struct(Storage)

    # ------------------------------------------------------------------ #
    # Shared helpers for BM=256, BN=128, BK=64 (2 stages, zero-bubble!)
    # ------------------------------------------------------------------ #

    @cute.jit
    def _p256_producer_seg(
        self,
        ring: Int32,
        bar_a_full: Int32,
        bar_b_full: Int32,
        bar_empty: Int32,
        smem_a_local: Int32,
        ptid: Int32,
        rot_p: cute.Pointer,
        w_root_p: cute.Pointer,
        rows: Int32,
        k: Int32,
        n: Int32,
        m_block: Int32,
        nb_glob: Int32,
        r_p: Int32,
        c_p: Int32,
        kb_lo: Int32,
        kb_hi: Int32,
        p_step: Int32,
    ) -> Int32:
        rot_ptr = Int64(rot_p.toint())
        w_root_ptr = Int64(w_root_p.toint())
        if cutlass.const_expr(self.wo_a_mode):
            row_bytes = Int64(4096 * 2)
            unit_byte_stride = Int64((4096 // 16 * 8) * self.tile_bytes)
            kb_byte_stride = Int64(64 * self.tile_bytes)
            slice_g = nb_glob >> Int32(3)
            nb_in = nb_glob & Int32(7)
            payload_ptr = ld_global_nc_i64(w_root_ptr + slice_g.to(Int64) * Int64(8))
            rot_slice = rot_ptr + slice_g.to(Int64) * rows.to(Int64) * row_bytes
        else:
            row_bytes = k.to(Int64) * Int64(2)
            if cutlass.const_expr(self.input_units):
                unit_byte_stride = Int64(64 * self.tile_bytes)
                kb_byte_stride = (n >> Int32(4)).to(Int64) * Int64(8 * self.tile_bytes)
            else:
                unit_byte_stride = (k >> Int32(4)).to(Int64) * Int64(8 * self.tile_bytes)
                kb_byte_stride = Int64(64 * self.tile_bytes)
            nb_in = nb_glob
            payload_ptr = w_root_ptr
            rot_slice = rot_ptr

        m_row0 = m_block * Int32(256) + r_p
        r16_b = row_bytes * Int64(16)
        x_base = (
            rot_slice
            + m_row0.to(Int64) * row_bytes
            + (kb_lo.to(Int64) * Int64(256))
            + (c_p * Int32(16)).to(Int64)
        )
        w_base = payload_ptr + nb_in.to(Int64) * unit_byte_stride + kb_lo.to(Int64) * kb_byte_stride

        kb = kb_lo
        while kb < kb_hi:
            for sub in cutlass.range_constexpr(2):
                slot = p_step & Int32(1)
                par = ((p_step >> Int32(1)) & Int32(1)) ^ Int32(1)
                _mbar_wait_ticks(bar_empty + slot * Int32(8), par)
                s_off = slot * Int32(self.p256_stage)

                if ptid == Int32(0):
                    bar_b = bar_b_full + slot * Int32(8)
                    _mbar_arrive_expect_tx(bar_b, Int32(self.half_bytes))
                    cp_async_bulk_g2s_mbar(
                        ring + s_off + Int32(_A16_P256_A_BYTES),
                        w_base + Int64(sub * self.half_bytes),
                        Int32(self.half_bytes),
                        bar_b,
                    )

                # 4 groups of 64 rows = 256x64 BF16 (32 KiB) using only ONE stride reg (r16_b)!
                xa0 = x_base
                for g64 in cutlass.range_constexpr(4):
                    base_r = m_row0 + Int32(g64 * 64)
                    xa1 = xa0 + r16_b
                    xa2 = xa1 + r16_b
                    xa3 = xa2 + r16_b
                    sz0 = (base_r < rows).to(Int32) * Int32(16)
                    sz1 = ((base_r + Int32(16)) < rows).to(Int32) * Int32(16)
                    sz2 = ((base_r + Int32(32)) < rows).to(Int32) * Int32(16)
                    sz3 = ((base_r + Int32(48)) < rows).to(Int32) * Int32(16)
                    _cp_async4_x4_nocommit(
                        smem_a_local + s_off, g64 * 8192,
                        xa0, xa1, xa2, xa3,
                        sub * 128, sz0, sz1, sz2, sz3,
                    )
                    if cutlass.const_expr(g64 < 3):
                        xa0 = xa3 + r16_b

                _cp_async_mbar_arrive_noinc(bar_a_full + slot * Int32(8))
                p_step += Int32(1)

            x_base = x_base + Int64(256)
            w_base = w_base + kb_byte_stride
            kb += Int32(1)
        return p_step

    @cute.jit
    def _p256_consumer_seg(
        self,
        total: cute.Tensor,
        ring: Int32,
        bar_a_full: Int32,
        bar_b_full: Int32,
        bar_empty: Int32,
        cons_a_k0: Int32,
        t_off: Int32,
        i_lo_b: Int32,
        i_mid_b: Int32,
        i_hi_b: Int32,
        s2: Int32,
        kb_lo: Int32,
        kb_hi: Int32,
        c_step: Int32,
    ) -> Int32:
        """Zero-bubble cross-stage pipelined + pair-interleaved BM=256 consumer loop."""
        total.fill(Float32(0.0))
        num_stages = (kb_hi - kb_lo) * Int32(2)

        # Prologue: decode k16=0 of the FIRST stage once per segment!
        sl0 = c_step & Int32(1)
        par0 = (c_step >> Int32(1)) & Int32(1)
        _mbar_wait_ticks(bar_b_full + sl0 * Int32(8), par0)
        bc0 = ring + sl0 * Int32(self.p256_stage) + Int32(_A16_P256_A_BYTES) + t_off
        w0_lo, w0_mid, w0_hi = mul1_smem_load_words(bc0, i_lo_b, i_mid_b, i_hi_b, self.bits)
        b0, b1, b2, b3 = mul1_words_to_bf16x2x4(w0_lo, w0_mid, w0_hi, s2, self.bits)

        st = Int32(0)
        while st < num_stages:
            slot = c_step & Int32(1)
            par = (c_step >> Int32(1)) & Int32(1)
            _mbar_wait_ticks(bar_a_full + slot * Int32(8), par)

            a_base = ring + slot * Int32(self.p256_stage)
            bc = a_base + Int32(_A16_P256_A_BYTES) + t_off
            ap0 = a_base + cons_a_k0
            has_next = (st + Int32(1)) < num_stages

            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(ap0, 0)

            for k16 in cutlass.range_constexpr(4):
                cur_ap = ap0 if cutlass.const_expr(k16 == 0) else (ap0 ^ Int32(k16 * 32))
                nxt_ap = ap0 ^ Int32((k16 + 1) * 32) if cutlass.const_expr(k16 < 3) else ap0
                nw_lo = nw_mid = nw_hi = Uint32(0)
                u0 = u1 = u2 = u3 = Uint32(0)
                nb0 = nb1 = nb2 = nb3 = Uint32(0)

                for mb in cutlass.range_constexpr(16):
                    if cutlass.const_expr(mb < 15):
                        na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(cur_ap, (mb + 1) * 2048)
                    elif cutlass.const_expr(k16 < 3):
                        na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(nxt_ap, 0)

                    # Smoothly interleave next k16 (or NEXT STAGE k16=0!) B-decode across mb=0..10
                    if cutlass.const_expr(k16 < 3):
                        if cutlass.const_expr(mb == 0):
                            nw_lo, nw_mid, nw_hi = mul1_smem_load_words(
                                bc + Int32((k16 + 1) * self.k16_stride),
                                i_lo_b, i_mid_b, i_hi_b, self.bits,
                            )
                        elif cutlass.const_expr(mb == 2):
                            u0, u1, u2, u3 = mul1_bf16_unpack(nw_lo, nw_mid, nw_hi, s2, self.bits)
                        elif cutlass.const_expr(mb == 4):
                            nb3 = mul1_bf16_pair(u0, u1, u2, u3, 3, self.bits)
                        elif cutlass.const_expr(mb == 6):
                            nb2 = mul1_bf16_pair(u0, u1, u2, u3, 2, self.bits)
                        elif cutlass.const_expr(mb == 8):
                            nb1 = mul1_bf16_pair(u0, u1, u2, u3, 1, self.bits)
                        elif cutlass.const_expr(mb == 10):
                            nb0 = mul1_bf16_pair(u0, u1, u2, u3, 0, self.bits)
                    else:
                        if has_next:
                            if cutlass.const_expr(mb == 0):
                                n_step = c_step + Int32(1)
                                n_sl = n_step & Int32(1)
                                n_par = (n_step >> Int32(1)) & Int32(1)
                                _mbar_wait_ticks(bar_b_full + n_sl * Int32(8), n_par)
                                bc_nxt = ring + n_sl * Int32(self.p256_stage) + Int32(_A16_P256_A_BYTES) + t_off
                                nw_lo, nw_mid, nw_hi = mul1_smem_load_words(
                                    bc_nxt, i_lo_b, i_mid_b, i_hi_b, self.bits,
                                )
                            elif cutlass.const_expr(mb == 2):
                                u0, u1, u2, u3 = mul1_bf16_unpack(nw_lo, nw_mid, nw_hi, s2, self.bits)
                            elif cutlass.const_expr(mb == 4):
                                nb3 = mul1_bf16_pair(u0, u1, u2, u3, 3, self.bits)
                            elif cutlass.const_expr(mb == 6):
                                nb2 = mul1_bf16_pair(u0, u1, u2, u3, 2, self.bits)
                            elif cutlass.const_expr(mb == 8):
                                nb1 = mul1_bf16_pair(u0, u1, u2, u3, 1, self.bits)
                            elif cutlass.const_expr(mb == 10):
                                nb0 = mul1_bf16_pair(u0, u1, u2, u3, 0, self.bits)

                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                        total[mb, 0, 0], total[mb, 0, 1], total[mb, 0, 2], total[mb, 0, 3],
                        a0, a1, a2, a3, b0, b1,
                    )
                    total[mb, 0, 0], total[mb, 0, 1], total[mb, 0, 2], total[mb, 0, 3] = d0, d1, d2, d3
                    e0, e1, e2, e3 = bf16_mma_m16n8k16_f32(
                        total[mb, 1, 0], total[mb, 1, 1], total[mb, 1, 2], total[mb, 1, 3],
                        a0, a1, a2, a3, b2, b3,
                    )
                    total[mb, 1, 0], total[mb, 1, 1], total[mb, 1, 2], total[mb, 1, 3] = e0, e1, e2, e3

                    if cutlass.const_expr(mb < 15 or k16 < 3):
                        a0, a1, a2, a3 = na0, na1, na2, na3
                    else:
                        # Final ldmatrix (mb==14) has already been consumed by mb==15 MMAs (0 DEPBAR stall!)
                        _mbar_arrive_release_tma(bar_empty + slot * Int32(8))

                b0, b1, b2, b3 = nb0, nb1, nb2, nb3

            c_step += Int32(1)
            st += Int32(1)
        return c_step

    @cute.jit
    def _p256_epilogue_direct(
        self,
        total: cute.Tensor,
        epi_base: Int32,
        epi_w_r0: Int32,
        svh_root_ptr: Int64,
        out_ptr: Int64,
        n_out_i64: Int64,
        rows: Int32,
        out_m_off: Int32,
        m_block: Int32,
        nb_glob: Int32,
        cw: Int32,
        lane: Int32,
    ):
        if cutlass.const_expr(self.wo_a_mode):
            slice_g = nb_glob >> Int32(3)
            nb_in = nb_glob & Int32(7)
            svh_ptr = ld_global_nc_i64(svh_root_ptr + slice_g.to(Int64) * Int64(8))
            sv_col = nb_in * Int32(128) + lane * Int32(4)
            out_col = slice_g * Int32(1024) + sv_col
        else:
            svh_ptr = svh_root_ptr
            sv_col = nb_glob * Int32(128) + lane * Int32(4)
            out_col = sv_col

        sv0 = sv1 = sv2 = sv3 = Float32(0.0)
        if cutlass.const_expr(not self.out_raw_f32):
            sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + sv_col.to(Int64) * Int64(2))
            sv0, sv1 = f16x2_to_f32x2(sv01)
            sv2, sv3 = f16x2_to_f32x2(sv23)

        row_m0 = m_block * Int32(256)
        # 2-slot 32-row epilogue: 8 pairs of mb -> ONLY 8 H128 copies and 15 barriers!
        for mp in cutlass.range_constexpr(8):
            mb0 = mp * 2
            mb1 = mp * 2 + 1
            st_shared_v2_f32_offset(epi_w_r0, 0, total[mb0, 0, 0], total[mb0, 0, 1])
            st_shared_v2_f32_offset(epi_w_r0, 32, total[mb0, 1, 0], total[mb0, 1, 1])
            st_shared_v2_f32_offset(epi_w_r0, 8 * _EPI_ROW_BYTES, total[mb0, 0, 2], total[mb0, 0, 3])
            st_shared_v2_f32_offset(epi_w_r0, 8 * _EPI_ROW_BYTES + 32, total[mb0, 1, 2], total[mb0, 1, 3])
            ew1 = epi_w_r0 + Int32(_EPI_SLOT16_BYTES)
            st_shared_v2_f32_offset(ew1, 0, total[mb1, 0, 0], total[mb1, 0, 1])
            st_shared_v2_f32_offset(ew1, 32, total[mb1, 1, 0], total[mb1, 1, 1])
            st_shared_v2_f32_offset(ew1, 8 * _EPI_ROW_BYTES, total[mb1, 0, 2], total[mb1, 0, 3])
            st_shared_v2_f32_offset(ew1, 8 * _EPI_ROW_BYTES + 32, total[mb1, 1, 2], total[mb1, 1, 3])
            bar_sync_named(1, _A16_P256_CONS_THREADS)

            for r_it in cutlass.range(4, unroll=1):
                r_loc = r_it * Int32(8) + cw
                r_in = row_m0 + Int32(mp * 32) + r_loc
                if r_in < rows:
                    v0, v1, v2, v3 = ld_shared_v4_f32(
                        epi_base + r_loc * Int32(_EPI_ROW_BYTES) + lane * Int32(16)
                    )
                    g_row = out_m_off + r_in
                    if cutlass.const_expr(self.out_raw_f32):
                        st_global_cs_v4_f32(
                            out_ptr + (g_row.to(Int64) * n_out_i64 + out_col.to(Int64)) * Int64(4),
                            v0, v1, v2, v3,
                        )
                    else:
                        h0, h1, h2, h3 = _w4a8_had128_quad(v0, v1, v2, v3, lane)
                        y0, y1 = _mul(h0, sv0), _mul(h1, sv1)
                        y2, y3 = _mul(h2, sv2), _mul(h3, sv3)
                        if cutlass.const_expr(self.out_f32):
                            st_global_cs_v4_f32(
                                out_ptr + (g_row.to(Int64) * n_out_i64 + out_col.to(Int64)) * Int64(4),
                                y0, y1, y2, y3,
                            )
                        else:
                            st_global_cs_v2_u32(
                                out_ptr + (g_row.to(Int64) * n_out_i64 + out_col.to(Int64)) * Int64(2),
                                f32x2_to_bf16x2_rn(y0, y1),
                                f32x2_to_bf16x2_rn(y2, y3),
                            )
            bar_sync_named(1, _A16_P256_CONS_THREADS)

    # ------------------------------------------------------------------ #
    # Kernel 1: BM=256, BN=128 Single-Launch Hybrid DP + Stream-K A16
    # ------------------------------------------------------------------ #

    @cute.kernel
    def prefill_256x128_sk(
        self,
        rot_p: cute.Pointer,
        payload_or_ptrs_p: cute.Pointer,
        svh_or_ptrs_p: cute.Pointer,
        out_p: cute.Pointer,
        partial_p: cute.Pointer,
        counter_p: cute.Pointer,
        rows: Int32,
        k: Int32,
        n: Int32,
        out_m_off: Int32,
        m_tiles: Int32,
        swizzle_cfg: Int32,
        dp_tiles: Int32,
        sk_tiles: Int32,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage_bytes(self.smem256_bytes))
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        tid = Int32(cute.arch.thread_idx()[0])
        if tid == Int32(0):
            bar_a0 = ring + Int32(self.bar256_off)
            bar_b0 = bar_a0 + Int32(8 * _A16_P256_STAGES)
            bar_e0 = bar_b0 + Int32(8 * _A16_P256_STAGES)
            for s in cutlass.range_constexpr(_A16_P256_STAGES):
                _mbar_init(bar_a0 + Int32(8 * s), Int32(_A16_P256_PROD_THREADS))
                _mbar_init(bar_b0 + Int32(8 * s), Int32(1))
                _mbar_init(bar_e0 + Int32(8 * s), Int32(_A16_P256_CONS_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()

        if tid >= Int32(_A16_P256_CONS_THREADS):
            cute.arch.warpgroup_reg_dealloc(_A16_P256_PROD_REGS)
            bar_a_full = ring + Int32(self.bar256_off)
            bar_b_full = bar_a_full + Int32(8 * _A16_P256_STAGES)
            bar_empty = bar_b_full + Int32(8 * _A16_P256_STAGES)
            bid = Int32(cute.arch.block_idx()[0])
            grid_n = Int32(cute.arch.grid_dim()[0])
            n128 = Int32(64) if cutlass.const_expr(self.wo_a_mode) else (n >> Int32(7))
            num_kb = Int32(32) if cutlass.const_expr(self.wo_a_mode) else (k >> Int32(7))
            sk_w = sk_tiles * num_kb
            n_ctas = min(grid_n, min(sk_w, sk_tiles * Int32(6)))
            s_it = Int32(0)
            e_it = Int32(0)
            if sk_tiles > Int32(0) and bid < n_ctas:
                s_it = (bid * sk_w) // n_ctas
                e_it = ((bid + Int32(1)) * sk_w) // n_ctas
            ptid = tid - Int32(_A16_P256_CONS_THREADS)
            r_p = ptid >> Int32(3)
            c_p = ptid & Int32(7)
            smem_a_local = ring + r_p * Int32(128) + (c_p ^ (r_p & Int32(7))) * Int32(16)

            p_step = Int32(0)
            p_task = bid
            cur = s_it
            while p_task < dp_tiles or cur < e_it:
                tile_id = Int32(0)
                kb_lo = Int32(0)
                kb_hi = Int32(0)
                if p_task < dp_tiles:
                    tile_id = p_task
                    kb_lo = Int32(0)
                    kb_hi = num_kb
                    p_task += grid_n
                else:
                    loc_t = cur // num_kb
                    t_lo = loc_t * num_kb
                    seg_e = min(e_it, t_lo + num_kb)
                    tile_id = dp_tiles + loc_t
                    kb_lo = cur - t_lo
                    kb_hi = seg_e - t_lo
                    cur = seg_e
                m_block, nb_glob = _swizzle_tile(tile_id, m_tiles, n128, swizzle_cfg)
                p_step = self._p256_producer_seg(
                    ring, bar_a_full, bar_b_full, bar_empty, smem_a_local, ptid,
                    rot_p, payload_or_ptrs_p, rows, k, n,
                    m_block, nb_glob, r_p, c_p, kb_lo, kb_hi, p_step,
                )
        else:
            cute.arch.warpgroup_reg_alloc(_A16_P256_CONS_REGS)
            bar_a_full = ring + Int32(self.bar256_off)
            bar_b_full = bar_a_full + Int32(8 * _A16_P256_STAGES)
            bar_empty = bar_b_full + Int32(8 * _A16_P256_STAGES)
            flag_smem = ring + Int32(self.flag256_off)
            epi_base = ring + Int32(self.epi256_off)
            bid = Int32(cute.arch.block_idx()[0])
            grid_n = Int32(cute.arch.grid_dim()[0])
            n128 = Int32(64) if cutlass.const_expr(self.wo_a_mode) else (n >> Int32(7))
            num_kb = Int32(32) if cutlass.const_expr(self.wo_a_mode) else (k >> Int32(7))
            sk_w = sk_tiles * num_kb
            n_ctas = min(grid_n, min(sk_w, sk_tiles * Int32(6)))
            s_it = Int32(0)
            e_it = Int32(0)
            if sk_tiles > Int32(0) and bid < n_ctas:
                s_it = (bid * sk_w) // n_ctas
                e_it = ((bid + Int32(1)) * sk_w) // n_ctas
            lane = tid & Int32(31)
            cw = tid >> Int32(5)
            lrow = lane & Int32(15)
            lhalf = lane >> Int32(4)
            cons_a_k0 = lrow * Int32(128) + (lhalf ^ (lrow & Int32(7))) * Int32(16)
            t_off = cw * Int32(self.tile_bytes)
            i_lo_b, i_mid_b, i_hi_b, s2 = mul1_smem_lane_geom(lane, self.bits)

            total = cute.make_rmem_tensor((16, 2, 4), Float32)
            c_step = Int32(0)
            c_task = bid
            cur = s_it

            while c_task < dp_tiles or cur < e_it:
                tile_id = Int32(0)
                kb_lo = Int32(0)
                kb_hi = Int32(0)
                if c_task < dp_tiles:
                    tile_id = c_task
                    kb_lo = Int32(0)
                    kb_hi = num_kb
                    c_task += grid_n
                else:
                    loc_t = cur // num_kb
                    t_lo = loc_t * num_kb
                    seg_e = min(e_it, t_lo + num_kb)
                    tile_id = dp_tiles + loc_t
                    kb_lo = cur - t_lo
                    kb_hi = seg_e - t_lo
                    cur = seg_e

                c_step = self._p256_consumer_seg(
                    total, ring, bar_a_full, bar_b_full, bar_empty,
                    cons_a_k0, t_off, i_lo_b, i_mid_b, i_hi_b, s2, kb_lo, kb_hi, c_step,
                )

                m_block, nb_glob = _swizzle_tile(tile_id, m_tiles, n128, swizzle_cfg)
                svh_root_ptr = Int64(svh_or_ptrs_p.toint())
                out_ptr = Int64(out_p.toint())
                n_out_i64 = Int64(8192) if cutlass.const_expr(self.wo_a_mode) else n.to(Int64)
                row_lane = lane >> Int32(2)
                col_pair = (lane & Int32(3)) * Int32(2)

                if kb_lo == Int32(0) and kb_hi == num_kb:
                    epi_w_r0 = epi_base + row_lane * Int32(_EPI_ROW_BYTES) + (cw * Int32(16) + col_pair) * Int32(4)
                    self._p256_epilogue_direct(
                        total, epi_base, epi_w_r0, svh_root_ptr, out_ptr, n_out_i64,
                        rows, out_m_off, m_block, nb_glob, cw, lane,
                    )
                else:
                    partial_ptr = Int64(partial_p.toint())
                    my_slot = (n_ctas + bid) if kb_lo == Int32(0) else bid
                    p_slot = partial_ptr + my_slot.to(Int64) * Int64(131072)  # 256*128*4
                    col_n0_b = (cw * Int32(16) + col_pair) * Int32(4)
                    col_n1_b = col_n0_b + Int32(32)
                    for mb in cutlass.range_constexpr(16):
                        r0_loc = Int32(mb * 16) + row_lane
                        r1_loc = r0_loc + Int32(8)
                        p_r0 = p_slot + r0_loc.to(Int64) * Int64(512)
                        st_global_cg_v2_f32(p_r0 + col_n0_b.to(Int64), total[mb, 0, 0], total[mb, 0, 1])
                        st_global_cg_v2_f32(p_r0 + col_n1_b.to(Int64), total[mb, 1, 0], total[mb, 1, 1])
                        p_r1 = p_slot + r1_loc.to(Int64) * Int64(512)
                        st_global_cg_v2_f32(p_r1 + col_n0_b.to(Int64), total[mb, 0, 2], total[mb, 0, 3])
                        st_global_cg_v2_f32(p_r1 + col_n1_b.to(Int64), total[mb, 1, 2], total[mb, 1, 3])

                    counter_ptr = Int64(counter_p.toint())
                    loc_t = tile_id - dp_tiles
                    t_lo_i32 = loc_t * num_kb
                    t_hi_i32 = t_lo_i32 + num_kb
                    b_first = ((t_lo_i32 + Int32(1)) * n_ctas + sk_w - Int32(1)) // sk_w - Int32(1)
                    b_last = (t_hi_i32 * n_ctas - Int32(1)) // sk_w
                    n_contrib = b_last - b_first + Int32(1)

                    bar_sync_named(1, _A16_P256_CONS_THREADS)
                    if tid == Int32(0):
                        fence_acq_rel_gpu()
                        c_addr = counter_ptr + loc_t.to(Int64) * Int64(4)
                        old = atom_global_acq_rel_add_u32(c_addr, Uint32(1))
                        is_last = (old == (n_contrib - Int32(1)).to(Uint32)).to(Int32)
                        if is_last != Int32(0):
                            st_global_release_u32(c_addr, Uint32(0))
                        st_shared_u32(flag_smem, Uint32(is_last))
                    bar_sync_named(1, _A16_P256_CONS_THREADS)

                    if ld_shared_u32(flag_smem) != Uint32(0):
                        if cutlass.const_expr(self.wo_a_mode):
                            slice_g = nb_glob >> Int32(3)
                            nb_in = nb_glob & Int32(7)
                            svh_ptr = ld_global_nc_i64(svh_root_ptr + slice_g.to(Int64) * Int64(8))
                            sv_col = nb_in * Int32(128) + lane * Int32(4)
                            out_col = slice_g * Int32(1024) + sv_col
                        else:
                            svh_ptr = svh_root_ptr
                            sv_col = nb_glob * Int32(128) + lane * Int32(4)
                            out_col = sv_col
                        sv0 = sv1 = sv2 = sv3 = Float32(0.0)
                        if cutlass.const_expr(not self.out_raw_f32):
                            sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + sv_col.to(Int64) * Int64(2))
                            sv0, sv1 = f16x2_to_f32x2(sv01)
                            sv2, sv3 = f16x2_to_f32x2(sv23)

                        row_m0 = m_block * Int32(256)
                        p_first_base = (
                            partial_ptr
                            + (n_ctas.to(Int64) + b_first.to(Int64)) * Int64(131072)
                            + (lane * Int32(16)).to(Int64)
                        )
                        p_rest_base = partial_ptr + (lane * Int32(16)).to(Int64)
                        for r_iter in cutlass.range(32, unroll=1):
                            r_loc = r_iter * Int32(8) + cw
                            r_in = row_m0 + r_loc
                            if r_in < rows:
                                r_off = r_loc.to(Int64) * Int64(512)
                                acc0, acc1, acc2, acc3 = ld_global_cg_v4_f32(p_first_base + r_off)
                                bc_idx = b_first + Int32(1)
                                while bc_idx <= b_last:
                                    v0, v1, v2, v3 = ld_global_cg_v4_f32(
                                        p_rest_base + bc_idx.to(Int64) * Int64(131072) + r_off
                                    )
                                    acc0 = acc0 + v0
                                    acc1 = acc1 + v1
                                    acc2 = acc2 + v2
                                    acc3 = acc3 + v3
                                    bc_idx += Int32(1)
                                g_row = out_m_off + r_in
                                if cutlass.const_expr(self.out_raw_f32):
                                    st_global_cs_v4_f32(
                                        out_ptr + (g_row.to(Int64) * n_out_i64 + out_col.to(Int64)) * Int64(4),
                                        acc0, acc1, acc2, acc3,
                                    )
                                else:
                                    h0, h1, h2, h3 = _w4a8_had128_quad(acc0, acc1, acc2, acc3, lane)
                                    y0, y1 = _mul(h0, sv0), _mul(h1, sv1)
                                    y2, y3 = _mul(h2, sv2), _mul(h3, sv3)
                                    if cutlass.const_expr(self.out_f32):
                                        st_global_cs_v4_f32(
                                            out_ptr + (g_row.to(Int64) * n_out_i64 + out_col.to(Int64)) * Int64(4),
                                            y0, y1, y2, y3,
                                        )
                                    else:
                                        st_global_cs_v2_u32(
                                            out_ptr + (g_row.to(Int64) * n_out_i64 + out_col.to(Int64)) * Int64(2),
                                            f32x2_to_bf16x2_rn(y0, y1),
                                            f32x2_to_bf16x2_rn(y2, y3),
                                        )
                    bar_sync_named(1, _A16_P256_CONS_THREADS)

    # ------------------------------------------------------------------ #
    # Shared helpers + Kernel 2: BM=128, BN=128 Single-Launch Hybrid DP+SK
    # ------------------------------------------------------------------ #

    @cute.jit
    def _p128_producer_seg(
        self,
        ring: Int32,
        bar_a_full: Int32,
        bar_b_full: Int32,
        bar_empty: Int32,
        smem_a_local: Int32,
        ptid: Int32,
        rot_p: cute.Pointer,
        w_root_p: cute.Pointer,
        rows: Int32,
        k: Int32,
        n: Int32,
        m_block: Int32,
        nb_glob: Int32,
        r_p: Int32,
        c_p: Int32,
        kb_lo: Int32,
        kb_hi: Int32,
        p_step: Int32,
    ) -> Int32:
        rot_ptr = Int64(rot_p.toint())
        w_root_ptr = Int64(w_root_p.toint())
        if cutlass.const_expr(self.wo_a_mode):
            row_bytes = Int64(4096 * 2)
            unit_byte_stride = Int64((4096 // 16 * 8) * self.tile_bytes)
            kb_byte_stride = Int64(64 * self.tile_bytes)
            slice_g = nb_glob >> Int32(3)
            nb_in = nb_glob & Int32(7)
            payload_ptr = ld_global_nc_i64(w_root_ptr + slice_g.to(Int64) * Int64(8))
            rot_slice = rot_ptr + slice_g.to(Int64) * rows.to(Int64) * row_bytes
        else:
            row_bytes = k.to(Int64) * Int64(2)
            if cutlass.const_expr(self.input_units):
                unit_byte_stride = Int64(64 * self.tile_bytes)
                kb_byte_stride = (n >> Int32(4)).to(Int64) * Int64(8 * self.tile_bytes)
            else:
                unit_byte_stride = (k >> Int32(4)).to(Int64) * Int64(8 * self.tile_bytes)
                kb_byte_stride = Int64(64 * self.tile_bytes)
            nb_in = nb_glob
            payload_ptr = w_root_ptr
            rot_slice = rot_ptr

        m_row0 = m_block * Int32(128) + r_p
        r16_b = row_bytes * Int64(16)
        x_base = (
            rot_slice
            + m_row0.to(Int64) * row_bytes
            + (kb_lo.to(Int64) * Int64(256))
            + (c_p * Int32(16)).to(Int64)
        )
        w_base = payload_ptr + nb_in.to(Int64) * unit_byte_stride + kb_lo.to(Int64) * kb_byte_stride

        kb = kb_lo
        while kb < kb_hi:
            for sub in cutlass.range_constexpr(2):
                if cutlass.const_expr(self.p128_stages == 4):
                    slot = p_step & Int32(3)
                    par = ((p_step >> Int32(2)) & Int32(1)) ^ Int32(1)
                else:
                    slot = p_step % Int32(self.p128_stages)
                    par = ((p_step // Int32(self.p128_stages)) & Int32(1)) ^ Int32(1)
                _mbar_wait_ticks(bar_empty + slot * Int32(8), par)
                s_off = slot * Int32(self.p128_stage)

                if ptid == Int32(0):
                    bar_b = bar_b_full + slot * Int32(8)
                    _mbar_arrive_expect_tx(bar_b, Int32(self.half_bytes))
                    cp_async_bulk_g2s_mbar(
                        ring + s_off + Int32(_A16_P128_A_BYTES),
                        w_base + Int64(sub * self.half_bytes),
                        Int32(self.half_bytes),
                        bar_b,
                    )

                xa0 = x_base
                for g64 in cutlass.range_constexpr(2):
                    base_r = m_row0 + Int32(g64 * 64)
                    xa1 = xa0 + r16_b
                    xa2 = xa1 + r16_b
                    xa3 = xa2 + r16_b
                    sz0 = (base_r < rows).to(Int32) * Int32(16)
                    sz1 = ((base_r + Int32(16)) < rows).to(Int32) * Int32(16)
                    sz2 = ((base_r + Int32(32)) < rows).to(Int32) * Int32(16)
                    sz3 = ((base_r + Int32(48)) < rows).to(Int32) * Int32(16)
                    _cp_async4_x4_nocommit(
                        smem_a_local + s_off, g64 * 8192,
                        xa0, xa1, xa2, xa3,
                        sub * 128, sz0, sz1, sz2, sz3,
                    )
                    if cutlass.const_expr(g64 == 0):
                        xa0 = xa3 + r16_b

                _cp_async_mbar_arrive_noinc(bar_a_full + slot * Int32(8))
                p_step += Int32(1)

            x_base = x_base + Int64(256)
            w_base = w_base + kb_byte_stride
            kb += Int32(1)
        return p_step

    @cute.jit
    def _p128_consumer_seg(
        self,
        total: cute.Tensor,
        ring: Int32,
        bar_a_full: Int32,
        bar_b_full: Int32,
        bar_empty: Int32,
        cons_a_k0: Int32,
        t_off: Int32,
        i_lo_b: Int32,
        i_mid_b: Int32,
        i_hi_b: Int32,
        s2: Int32,
        kb_lo: Int32,
        kb_hi: Int32,
        c_step: Int32,
    ) -> Int32:
        """Zero-bubble cross-stage pipelined + pair-interleaved BM=128 consumer loop."""
        total.fill(Float32(0.0))
        num_stages = (kb_hi - kb_lo) * Int32(2)

        if cutlass.const_expr(self.p128_stages == 4):
            sl0 = c_step & Int32(3)
            par0 = (c_step >> Int32(2)) & Int32(1)
        else:
            sl0 = c_step % Int32(self.p128_stages)
            par0 = (c_step // Int32(self.p128_stages)) & Int32(1)
        _mbar_wait_ticks(bar_b_full + sl0 * Int32(8), par0)
        bc0 = ring + sl0 * Int32(self.p128_stage) + Int32(_A16_P128_A_BYTES) + t_off
        w0_lo, w0_mid, w0_hi = mul1_smem_load_words(bc0, i_lo_b, i_mid_b, i_hi_b, self.bits)
        b0, b1, b2, b3 = mul1_words_to_bf16x2x4(w0_lo, w0_mid, w0_hi, s2, self.bits)

        st = Int32(0)
        while st < num_stages:
            if cutlass.const_expr(self.p128_stages == 4):
                slot = c_step & Int32(3)
                par = (c_step >> Int32(2)) & Int32(1)
            else:
                slot = c_step % Int32(self.p128_stages)
                par = (c_step // Int32(self.p128_stages)) & Int32(1)
            _mbar_wait_ticks(bar_a_full + slot * Int32(8), par)

            a_base = ring + slot * Int32(self.p128_stage)
            bc = a_base + Int32(_A16_P128_A_BYTES) + t_off
            ap0 = a_base + cons_a_k0
            has_next = (st + Int32(1)) < num_stages

            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(ap0, 0)

            for k16 in cutlass.range_constexpr(4):
                cur_ap = ap0 if cutlass.const_expr(k16 == 0) else (ap0 ^ Int32(k16 * 32))
                nxt_ap = ap0 ^ Int32((k16 + 1) * 32) if cutlass.const_expr(k16 < 3) else ap0
                nw_lo = nw_mid = nw_hi = Uint32(0)
                u0 = u1 = u2 = u3 = Uint32(0)
                nb0 = nb1 = nb2 = nb3 = Uint32(0)

                for mb in cutlass.range_constexpr(8):
                    if cutlass.const_expr(mb < 7):
                        na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(cur_ap, (mb + 1) * 2048)
                    elif cutlass.const_expr(k16 < 3):
                        na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(nxt_ap, 0)

                    if cutlass.const_expr(k16 < 3):
                        if cutlass.const_expr(mb == 0):
                            nw_lo, nw_mid, nw_hi = mul1_smem_load_words(
                                bc + Int32((k16 + 1) * self.k16_stride),
                                i_lo_b, i_mid_b, i_hi_b, self.bits,
                            )
                        elif cutlass.const_expr(mb == 1):
                            u0, u1, u2, u3 = mul1_bf16_unpack(nw_lo, nw_mid, nw_hi, s2, self.bits)
                        elif cutlass.const_expr(mb == 2):
                            nb3 = mul1_bf16_pair(u0, u1, u2, u3, 3, self.bits)
                        elif cutlass.const_expr(mb == 3):
                            nb2 = mul1_bf16_pair(u0, u1, u2, u3, 2, self.bits)
                        elif cutlass.const_expr(mb == 4):
                            nb1 = mul1_bf16_pair(u0, u1, u2, u3, 1, self.bits)
                        elif cutlass.const_expr(mb == 5):
                            nb0 = mul1_bf16_pair(u0, u1, u2, u3, 0, self.bits)
                    else:
                        if has_next:
                            if cutlass.const_expr(mb == 0):
                                n_step = c_step + Int32(1)
                                if cutlass.const_expr(self.p128_stages == 4):
                                    n_sl = n_step & Int32(3)
                                    n_par = (n_step >> Int32(2)) & Int32(1)
                                else:
                                    n_sl = n_step % Int32(self.p128_stages)
                                    n_par = (n_step // Int32(self.p128_stages)) & Int32(1)
                                _mbar_wait_ticks(bar_b_full + n_sl * Int32(8), n_par)
                                bc_nxt = ring + n_sl * Int32(self.p128_stage) + Int32(_A16_P128_A_BYTES) + t_off
                                nw_lo, nw_mid, nw_hi = mul1_smem_load_words(
                                    bc_nxt, i_lo_b, i_mid_b, i_hi_b, self.bits,
                                )
                            elif cutlass.const_expr(mb == 1):
                                u0, u1, u2, u3 = mul1_bf16_unpack(nw_lo, nw_mid, nw_hi, s2, self.bits)
                            elif cutlass.const_expr(mb == 2):
                                nb3 = mul1_bf16_pair(u0, u1, u2, u3, 3, self.bits)
                            elif cutlass.const_expr(mb == 3):
                                nb2 = mul1_bf16_pair(u0, u1, u2, u3, 2, self.bits)
                            elif cutlass.const_expr(mb == 4):
                                nb1 = mul1_bf16_pair(u0, u1, u2, u3, 1, self.bits)
                            elif cutlass.const_expr(mb == 5):
                                nb0 = mul1_bf16_pair(u0, u1, u2, u3, 0, self.bits)

                    d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                        total[mb, 0, 0], total[mb, 0, 1], total[mb, 0, 2], total[mb, 0, 3],
                        a0, a1, a2, a3, b0, b1,
                    )
                    total[mb, 0, 0], total[mb, 0, 1], total[mb, 0, 2], total[mb, 0, 3] = d0, d1, d2, d3
                    e0, e1, e2, e3 = bf16_mma_m16n8k16_f32(
                        total[mb, 1, 0], total[mb, 1, 1], total[mb, 1, 2], total[mb, 1, 3],
                        a0, a1, a2, a3, b2, b3,
                    )
                    total[mb, 1, 0], total[mb, 1, 1], total[mb, 1, 2], total[mb, 1, 3] = e0, e1, e2, e3

                    if cutlass.const_expr(mb < 7 or k16 < 3):
                        a0, a1, a2, a3 = na0, na1, na2, na3
                    else:
                        _mbar_arrive_release_tma(bar_empty + slot * Int32(8))

                b0, b1, b2, b3 = nb0, nb1, nb2, nb3

            c_step += Int32(1)
            st += Int32(1)
        return c_step

    @cute.jit
    def _p128_epilogue_direct(
        self,
        total: cute.Tensor,
        epi_base: Int32,
        epi_w_r0: Int32,
        svh_root_ptr: Int64,
        out_ptr: Int64,
        n_out_i64: Int64,
        rows: Int32,
        out_m_off: Int32,
        m_block: Int32,
        nb_glob: Int32,
        cw: Int32,
        lane: Int32,
    ):
        if cutlass.const_expr(self.wo_a_mode):
            slice_g = nb_glob >> Int32(3)
            nb_in = nb_glob & Int32(7)
            svh_ptr = ld_global_nc_i64(svh_root_ptr + slice_g.to(Int64) * Int64(8))
            sv_col = nb_in * Int32(128) + lane * Int32(4)
            out_col = slice_g * Int32(1024) + sv_col
        else:
            svh_ptr = svh_root_ptr
            sv_col = nb_glob * Int32(128) + lane * Int32(4)
            out_col = sv_col

        sv0 = sv1 = sv2 = sv3 = Float32(0.0)
        if cutlass.const_expr(not self.out_raw_f32):
            sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + sv_col.to(Int64) * Int64(2))
            sv0, sv1 = f16x2_to_f32x2(sv01)
            sv2, sv3 = f16x2_to_f32x2(sv23)

        row_m0 = m_block * Int32(128)
        for mb in cutlass.range_constexpr(8):
            e_off = ((mb & 1) * _EPI_SLOT16_BYTES) if cutlass.const_expr(self.p128_two_slot_epi) else 0
            ew = epi_w_r0 + Int32(e_off)
            eb = epi_base + Int32(e_off)
            st_shared_v2_f32_offset(ew, 0, total[mb, 0, 0], total[mb, 0, 1])
            st_shared_v2_f32_offset(ew, 32, total[mb, 1, 0], total[mb, 1, 1])
            st_shared_v2_f32_offset(ew, 8 * _EPI_ROW_BYTES, total[mb, 0, 2], total[mb, 0, 3])
            st_shared_v2_f32_offset(ew, 8 * _EPI_ROW_BYTES + 32, total[mb, 1, 2], total[mb, 1, 3])
            bar_sync_named(1, _A16_P128_CONS_THREADS)

            for rh in cutlass.range(2, unroll=1):
                r_loc = cw + rh * Int32(8)
                r_in = row_m0 + Int32(mb * 16) + r_loc
                if r_in < rows:
                    v0, v1, v2, v3 = ld_shared_v4_f32(
                        eb + r_loc * Int32(_EPI_ROW_BYTES) + lane * Int32(16)
                    )
                    g_row = out_m_off + r_in
                    if cutlass.const_expr(self.out_raw_f32):
                        st_global_cs_v4_f32(
                            out_ptr + (g_row.to(Int64) * n_out_i64 + out_col.to(Int64)) * Int64(4),
                            v0, v1, v2, v3,
                        )
                    else:
                        h0, h1, h2, h3 = _w4a8_had128_quad(v0, v1, v2, v3, lane)
                        y0, y1 = _mul(h0, sv0), _mul(h1, sv1)
                        y2, y3 = _mul(h2, sv2), _mul(h3, sv3)
                        if cutlass.const_expr(self.out_f32):
                            st_global_cs_v4_f32(
                                out_ptr + (g_row.to(Int64) * n_out_i64 + out_col.to(Int64)) * Int64(4),
                                y0, y1, y2, y3,
                            )
                        else:
                            st_global_cs_v2_u32(
                                out_ptr + (g_row.to(Int64) * n_out_i64 + out_col.to(Int64)) * Int64(2),
                                f32x2_to_bf16x2_rn(y0, y1),
                                f32x2_to_bf16x2_rn(y2, y3),
                            )
            if cutlass.const_expr(not self.p128_two_slot_epi or mb == 7):
                bar_sync_named(1, _A16_P128_CONS_THREADS)

    @cute.kernel
    def prefill_128x128_sk(
        self,
        rot_p: cute.Pointer,
        payload_or_ptrs_p: cute.Pointer,
        svh_or_ptrs_p: cute.Pointer,
        out_p: cute.Pointer,
        partial_p: cute.Pointer,
        counter_p: cute.Pointer,
        rows: Int32,
        k: Int32,
        n: Int32,
        out_m_off: Int32,
        m_tiles: Int32,
        swizzle_cfg: Int32,
        dp_tiles: Int32,
        sk_tiles: Int32,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage_bytes(self.smem128_bytes))
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        tid = Int32(cute.arch.thread_idx()[0])
        if tid == Int32(0):
            bar_a0 = ring + Int32(self.bar128_off)
            bar_b0 = bar_a0 + Int32(8 * self.p128_stages)
            bar_e0 = bar_b0 + Int32(8 * self.p128_stages)
            for s in cutlass.range_constexpr(self.p128_stages):
                _mbar_init(bar_a0 + Int32(8 * s), Int32(_A16_P128_PROD_THREADS))
                _mbar_init(bar_b0 + Int32(8 * s), Int32(1))
                _mbar_init(bar_e0 + Int32(8 * s), Int32(_A16_P128_CONS_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()

        if tid >= Int32(_A16_P128_CONS_THREADS):
            cute.arch.warpgroup_reg_dealloc(_A16_P128_PROD_REGS)
            bar_a_full = ring + Int32(self.bar128_off)
            bar_b_full = bar_a_full + Int32(8 * self.p128_stages)
            bar_empty = bar_b_full + Int32(8 * self.p128_stages)
            bid = Int32(cute.arch.block_idx()[0])
            grid_n = Int32(cute.arch.grid_dim()[0])
            n128 = Int32(64) if cutlass.const_expr(self.wo_a_mode) else (n >> Int32(7))
            num_kb = Int32(32) if cutlass.const_expr(self.wo_a_mode) else (k >> Int32(7))
            sk_w = sk_tiles * num_kb
            n_ctas = min(grid_n, min(sk_w, sk_tiles * Int32(6)))
            s_it = Int32(0)
            e_it = Int32(0)
            if sk_tiles > Int32(0) and bid < n_ctas:
                s_it = (bid * sk_w) // n_ctas
                e_it = ((bid + Int32(1)) * sk_w) // n_ctas
            ptid = tid - Int32(_A16_P128_CONS_THREADS)
            r_p = ptid >> Int32(3)
            c_p = ptid & Int32(7)
            smem_a_local = ring + r_p * Int32(128) + (c_p ^ (r_p & Int32(7))) * Int32(16)

            p_step = Int32(0)
            p_task = bid
            cur = s_it
            while p_task < dp_tiles or cur < e_it:
                tile_id = Int32(0)
                kb_lo = Int32(0)
                kb_hi = Int32(0)
                if p_task < dp_tiles:
                    tile_id = p_task
                    kb_lo = Int32(0)
                    kb_hi = num_kb
                    p_task += grid_n
                else:
                    loc_t = cur // num_kb
                    t_lo = loc_t * num_kb
                    seg_e = min(e_it, t_lo + num_kb)
                    tile_id = dp_tiles + loc_t
                    kb_lo = cur - t_lo
                    kb_hi = seg_e - t_lo
                    cur = seg_e
                m_block, nb_glob = _swizzle_tile(tile_id, m_tiles, n128, swizzle_cfg)
                p_step = self._p128_producer_seg(
                    ring, bar_a_full, bar_b_full, bar_empty, smem_a_local, ptid,
                    rot_p, payload_or_ptrs_p, rows, k, n,
                    m_block, nb_glob, r_p, c_p, kb_lo, kb_hi, p_step,
                )
        else:
            cute.arch.warpgroup_reg_alloc(_A16_P128_CONS_REGS)
            bar_a_full = ring + Int32(self.bar128_off)
            bar_b_full = bar_a_full + Int32(8 * self.p128_stages)
            bar_empty = bar_b_full + Int32(8 * self.p128_stages)
            flag_smem = ring + Int32(self.flag128_off)
            epi_base = ring + Int32(self.epi128_off)
            bid = Int32(cute.arch.block_idx()[0])
            grid_n = Int32(cute.arch.grid_dim()[0])
            n128 = Int32(64) if cutlass.const_expr(self.wo_a_mode) else (n >> Int32(7))
            num_kb = Int32(32) if cutlass.const_expr(self.wo_a_mode) else (k >> Int32(7))
            sk_w = sk_tiles * num_kb
            n_ctas = min(grid_n, min(sk_w, sk_tiles * Int32(6)))
            s_it = Int32(0)
            e_it = Int32(0)
            if sk_tiles > Int32(0) and bid < n_ctas:
                s_it = (bid * sk_w) // n_ctas
                e_it = ((bid + Int32(1)) * sk_w) // n_ctas
            lane = tid & Int32(31)
            cw = tid >> Int32(5)
            lrow = lane & Int32(15)
            lhalf = lane >> Int32(4)
            cons_a_k0 = lrow * Int32(128) + (lhalf ^ (lrow & Int32(7))) * Int32(16)
            t_off = cw * Int32(self.tile_bytes)
            i_lo_b, i_mid_b, i_hi_b, s2 = mul1_smem_lane_geom(lane, self.bits)

            total = cute.make_rmem_tensor((8, 2, 4), Float32)
            c_step = Int32(0)
            c_task = bid
            cur = s_it

            while c_task < dp_tiles or cur < e_it:
                tile_id = Int32(0)
                kb_lo = Int32(0)
                kb_hi = Int32(0)
                if c_task < dp_tiles:
                    tile_id = c_task
                    kb_lo = Int32(0)
                    kb_hi = num_kb
                    c_task += grid_n
                else:
                    loc_t = cur // num_kb
                    t_lo = loc_t * num_kb
                    seg_e = min(e_it, t_lo + num_kb)
                    tile_id = dp_tiles + loc_t
                    kb_lo = cur - t_lo
                    kb_hi = seg_e - t_lo
                    cur = seg_e

                c_step = self._p128_consumer_seg(
                    total, ring, bar_a_full, bar_b_full, bar_empty,
                    cons_a_k0, t_off, i_lo_b, i_mid_b, i_hi_b, s2, kb_lo, kb_hi, c_step,
                )

                m_block, nb_glob = _swizzle_tile(tile_id, m_tiles, n128, swizzle_cfg)
                svh_root_ptr = Int64(svh_or_ptrs_p.toint())
                out_ptr = Int64(out_p.toint())
                n_out_i64 = Int64(8192) if cutlass.const_expr(self.wo_a_mode) else n.to(Int64)
                row_lane = lane >> Int32(2)
                col_pair = (lane & Int32(3)) * Int32(2)

                if kb_lo == Int32(0) and kb_hi == num_kb:
                    epi_w_r0 = epi_base + row_lane * Int32(_EPI_ROW_BYTES) + (cw * Int32(16) + col_pair) * Int32(4)
                    self._p128_epilogue_direct(
                        total, epi_base, epi_w_r0, svh_root_ptr, out_ptr, n_out_i64,
                        rows, out_m_off, m_block, nb_glob, cw, lane,
                    )
                else:
                    partial_ptr = Int64(partial_p.toint())
                    counter_ptr = Int64(counter_p.toint())
                    loc_t = tile_id - dp_tiles
                    t_lo_64 = loc_t.to(Int64) * num_kb.to(Int64)
                    t_hi_64 = t_lo_64 + num_kb.to(Int64)
                    n_ctas_64 = n_ctas.to(Int64)
                    sk_w_64 = sk_w.to(Int64)
                    b_first = (((t_lo_64 + Int64(1)) * n_ctas_64 + sk_w_64 - Int64(1)) // sk_w_64 - Int64(1)).to(Int32)
                    b_last = ((t_hi_64 * n_ctas_64 - Int64(1)) // sk_w_64).to(Int32)
                    n_contrib = b_last - b_first + Int32(1)
                    my_slot = (n_ctas + bid) if kb_lo == Int32(0) else bid
                    p_slot = partial_ptr + my_slot.to(Int64) * Int64(65536)  # 128*128*4
                    col_n0_b = (cw * Int32(16) + col_pair) * Int32(4)
                    col_n1_b = col_n0_b + Int32(32)
                    for mb in cutlass.range_constexpr(8):
                        r0_loc = Int32(mb * 16) + row_lane
                        r1_loc = r0_loc + Int32(8)
                        p_r0 = p_slot + r0_loc.to(Int64) * Int64(512)
                        st_global_cg_v2_f32(p_r0 + col_n0_b.to(Int64), total[mb, 0, 0], total[mb, 0, 1])
                        st_global_cg_v2_f32(p_r0 + col_n1_b.to(Int64), total[mb, 1, 0], total[mb, 1, 1])
                        p_r1 = p_slot + r1_loc.to(Int64) * Int64(512)
                        st_global_cg_v2_f32(p_r1 + col_n0_b.to(Int64), total[mb, 0, 2], total[mb, 0, 3])
                        st_global_cg_v2_f32(p_r1 + col_n1_b.to(Int64), total[mb, 1, 2], total[mb, 1, 3])

                    bar_sync_named(1, _A16_P128_CONS_THREADS)
                    if tid == Int32(0):
                        fence_acq_rel_gpu()
                        c_addr = counter_ptr + loc_t.to(Int64) * Int64(4)
                        old = atom_global_acq_rel_add_u32(c_addr, Uint32(1))
                        is_last = (old == (n_contrib - Int32(1)).to(Uint32)).to(Int32)
                        if is_last != Int32(0):
                            st_global_release_u32(c_addr, Uint32(0))
                        st_shared_u32(flag_smem, Uint32(is_last))
                    bar_sync_named(1, _A16_P128_CONS_THREADS)

                    if ld_shared_u32(flag_smem) != Uint32(0):
                        if cutlass.const_expr(self.wo_a_mode):
                            slice_g = nb_glob >> Int32(3)
                            nb_in = nb_glob & Int32(7)
                            svh_ptr = ld_global_nc_i64(svh_root_ptr + slice_g.to(Int64) * Int64(8))
                            sv_col = nb_in * Int32(128) + lane * Int32(4)
                            out_col = slice_g * Int32(1024) + sv_col
                        else:
                            svh_ptr = svh_root_ptr
                            sv_col = nb_glob * Int32(128) + lane * Int32(4)
                            out_col = sv_col
                        sv0 = sv1 = sv2 = sv3 = Float32(0.0)
                        if cutlass.const_expr(not self.out_raw_f32):
                            sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + sv_col.to(Int64) * Int64(2))
                            sv0, sv1 = f16x2_to_f32x2(sv01)
                            sv2, sv3 = f16x2_to_f32x2(sv23)

                        row_m0 = m_block * Int32(128)
                        p_first_base = (
                            partial_ptr
                            + (n_ctas_64 + b_first.to(Int64)) * Int64(65536)
                            + (lane * Int32(16)).to(Int64)
                        )
                        p_rest_base = partial_ptr + (lane * Int32(16)).to(Int64)
                        for r_iter in cutlass.range(16, unroll=1):
                            r_loc = r_iter * Int32(8) + cw
                            r_in = row_m0 + r_loc
                            if r_in < rows:
                                r_off = r_loc.to(Int64) * Int64(512)
                                acc0, acc1, acc2, acc3 = ld_global_cg_v4_f32(p_first_base + r_off)
                                bc_idx = b_first + Int32(1)
                                while bc_idx <= b_last:
                                    v0, v1, v2, v3 = ld_global_cg_v4_f32(
                                        p_rest_base + bc_idx.to(Int64) * Int64(65536) + r_off
                                    )
                                    acc0 = acc0 + v0
                                    acc1 = acc1 + v1
                                    acc2 = acc2 + v2
                                    acc3 = acc3 + v3
                                    bc_idx += Int32(1)
                                g_row = out_m_off + r_in
                                if cutlass.const_expr(self.out_raw_f32):
                                    st_global_cs_v4_f32(
                                        out_ptr + (g_row.to(Int64) * n_out_i64 + out_col.to(Int64)) * Int64(4),
                                        acc0, acc1, acc2, acc3,
                                    )
                                else:
                                    h0, h1, h2, h3 = _w4a8_had128_quad(acc0, acc1, acc2, acc3, lane)
                                    y0, y1 = _mul(h0, sv0), _mul(h1, sv1)
                                    y2, y3 = _mul(h2, sv2), _mul(h3, sv3)
                                    if cutlass.const_expr(self.out_f32):
                                        st_global_cs_v4_f32(
                                            out_ptr + (g_row.to(Int64) * n_out_i64 + out_col.to(Int64)) * Int64(4),
                                            y0, y1, y2, y3,
                                        )
                                    else:
                                        st_global_cs_v2_u32(
                                            out_ptr + (g_row.to(Int64) * n_out_i64 + out_col.to(Int64)) * Int64(2),
                                            f32x2_to_bf16x2_rn(y0, y1),
                                            f32x2_to_bf16x2_rn(y2, y3),
                                        )
                    bar_sync_named(1, _A16_P128_CONS_THREADS)

    # ------------------------------------------------------------------ #
    # Kernel 3: BM=64, BN=128 TMA-B A16 (2 CTAs/SM, small rows < 128)
    # ------------------------------------------------------------------ #

    @cute.kernel
    def prefill_64x128(
        self,
        rot_p: cute.Pointer,
        payload_or_ptrs_p: cute.Pointer,
        svh_or_ptrs_p: cute.Pointer,
        out_p: cute.Pointer,
        rows: Int32,
        k: Int32,
        n: Int32,
        out_m_off: Int32,
        m_tiles: Int32,
        swizzle_cfg: Int32,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage_bytes(self.smem64_bytes))
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        bar_a_full = ring + Int32(self.bar64_off)
        bar_b_full = bar_a_full + Int32(8 * self.p64_stages)
        bar_empty = bar_b_full + Int32(8 * self.p64_stages)
        epi_base = ring + Int32(self.epi64_off)

        tid = Int32(cute.arch.thread_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        if tid == Int32(0):
            for s in cutlass.range_constexpr(self.p64_stages):
                _mbar_init(bar_a_full + Int32(8 * s), Int32(_A16_P64_PROD_THREADS))
                _mbar_init(bar_b_full + Int32(8 * s), Int32(1))
                _mbar_init(bar_empty + Int32(8 * s), Int32(_A16_P64_CONS_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()

        n128 = Int32(64) if cutlass.const_expr(self.wo_a_mode) else (n >> Int32(7))
        num_kb = Int32(32) if cutlass.const_expr(self.wo_a_mode) else (k >> Int32(7))
        task_limit = m_tiles * n128

        if tid >= Int32(_A16_P64_CONS_THREADS):
            cute.arch.warpgroup_reg_dealloc(_A16_P64_PROD_REGS)
            rot_ptr = Int64(rot_p.toint())
            w_root_ptr = Int64(payload_or_ptrs_p.toint())
            ptid = tid - Int32(_A16_P64_CONS_THREADS)
            r_p = ptid >> Int32(3)
            c_p = ptid & Int32(7)
            smem_a_local = ring + r_p * Int32(128) + (c_p ^ (r_p & Int32(7))) * Int32(16)

            if cutlass.const_expr(self.wo_a_mode):
                row_bytes = Int64(4096 * 2)
                unit_byte_stride = Int64((4096 // 16 * 8) * self.tile_bytes)
                kb_byte_stride = Int64(64 * self.tile_bytes)
            else:
                row_bytes = k.to(Int64) * Int64(2)
                if cutlass.const_expr(self.input_units):
                    unit_byte_stride = Int64(64 * self.tile_bytes)
                    kb_byte_stride = (n >> Int32(4)).to(Int64) * Int64(8 * self.tile_bytes)
                else:
                    unit_byte_stride = (k >> Int32(4)).to(Int64) * Int64(8 * self.tile_bytes)
                    kb_byte_stride = Int64(64 * self.tile_bytes)

            r16_b = row_bytes * Int64(16)
            r32_b = row_bytes * Int64(32)
            r48_b = row_bytes * Int64(48)
            rows_i64 = rows.to(Int64)

            p_task = Int32(cute.arch.block_idx()[0])
            p_step = Int32(0)
            while p_task < task_limit:
                m_block, nb_glob = _swizzle_tile(p_task, m_tiles, n128, swizzle_cfg)
                m_row0 = m_block * Int32(64) + r_p
                if cutlass.const_expr(self.wo_a_mode):
                    slice_g = nb_glob >> Int32(3)
                    nb_in = nb_glob & Int32(7)
                    payload_ptr = ld_global_nc_i64(w_root_ptr + slice_g.to(Int64) * Int64(8))
                    rot_slice = rot_ptr + slice_g.to(Int64) * rows_i64 * row_bytes
                else:
                    nb_in = nb_glob
                    payload_ptr = w_root_ptr
                    rot_slice = rot_ptr

                x_base = rot_slice + m_row0.to(Int64) * row_bytes + (c_p * Int32(16)).to(Int64)
                sz0 = (m_row0 < rows).to(Int32) * Int32(16)
                sz1 = ((m_row0 + Int32(16)) < rows).to(Int32) * Int32(16)
                sz2 = ((m_row0 + Int32(32)) < rows).to(Int32) * Int32(16)
                sz3 = ((m_row0 + Int32(48)) < rows).to(Int32) * Int32(16)
                w_base = payload_ptr + nb_in.to(Int64) * unit_byte_stride

                kb = Int32(0)
                while kb < num_kb:
                    for sub in cutlass.range_constexpr(2):
                        if cutlass.const_expr(self.p64_stages == 2):
                            slot = p_step & Int32(1)
                            par = ((p_step >> Int32(1)) & Int32(1)) ^ Int32(1)
                        else:
                            slot = p_step % Int32(self.p64_stages)
                            par = ((p_step // Int32(self.p64_stages)) & Int32(1)) ^ Int32(1)
                        _mbar_wait_ticks(bar_empty + slot * Int32(8), par)
                        s_off = slot * Int32(self.p64_stage)

                        if ptid == Int32(0):
                            bar_b = bar_b_full + slot * Int32(8)
                            _mbar_arrive_expect_tx(bar_b, Int32(self.half_bytes))
                            cp_async_bulk_g2s_mbar(
                                ring + s_off + Int32(_A16_P64_A_BYTES),
                                w_base + Int64(sub * self.half_bytes),
                                Int32(self.half_bytes),
                                bar_b,
                            )

                        _cp_async4_x4_nocommit(
                            smem_a_local + s_off, 0,
                            x_base, x_base + r16_b, x_base + r32_b, x_base + r48_b,
                            sub * 128, sz0, sz1, sz2, sz3,
                        )
                        _cp_async_mbar_arrive_noinc(bar_a_full + slot * Int32(8))
                        p_step += Int32(1)

                    x_base = x_base + Int64(256)
                    w_base = w_base + kb_byte_stride
                    kb += Int32(1)
                p_task += step
        else:
            cute.arch.warpgroup_reg_alloc(_A16_P64_CONS_REGS)
            svh_root_ptr = Int64(svh_or_ptrs_p.toint())
            out_ptr = Int64(out_p.toint())
            lane = tid & Int32(31)
            cw = tid >> Int32(5)
            lrow = lane & Int32(15)
            lhalf = lane >> Int32(4)
            row_lane = lane >> Int32(2)
            col_pair = (lane & Int32(3)) * Int32(2)
            cons_a_k0 = lrow * Int32(128) + (lhalf ^ (lrow & Int32(7))) * Int32(16)
            cons_a_k1 = cons_a_k0 ^ Int32(32)
            cons_a_k2 = cons_a_k0 ^ Int32(64)
            cons_a_k3 = cons_a_k0 ^ Int32(96)
            t_off0 = (cw * Int32(2)) * Int32(self.tile_bytes)
            i_lo_b, i_mid_b, i_hi_b, s2 = mul1_smem_lane_geom(lane, self.bits)
            epi_w_r0 = epi_base + row_lane * Int32(_EPI_ROW_BYTES) + (cw * Int32(32) + col_pair) * Int32(4)
            n_out_i64 = Int64(8192) if cutlass.const_expr(self.wo_a_mode) else n.to(Int64)

            total = cute.make_rmem_tensor((4, 4, 4), Float32)

            c_task = Int32(cute.arch.block_idx()[0])
            c_step = Int32(0)
            while c_task < task_limit:
                m_block, nb_glob = _swizzle_tile(c_task, m_tiles, n128, swizzle_cfg)
                total.fill(Float32(0.0))

                kb = Int32(0)
                while kb < num_kb:
                    for sub in cutlass.range_constexpr(2):
                        if cutlass.const_expr(self.p64_stages == 2):
                            slot = c_step & Int32(1)
                            par = (c_step >> Int32(1)) & Int32(1)
                        else:
                            slot = c_step % Int32(self.p64_stages)
                            par = (c_step // Int32(self.p64_stages)) & Int32(1)
                        _mbar_wait_ticks(bar_b_full + slot * Int32(8), par)
                        _mbar_wait_ticks(bar_a_full + slot * Int32(8), par)

                        a_base = ring + slot * Int32(self.p64_stage)
                        bc = a_base + Int32(_A16_P64_A_BYTES) + t_off0
                        ap0 = a_base + cons_a_k0
                        ap1 = a_base + cons_a_k1
                        ap2 = a_base + cons_a_k2
                        ap3 = a_base + cons_a_k3

                        w0_lo, w0_mid, w0_hi = mul1_smem_load_words(bc, i_lo_b, i_mid_b, i_hi_b, self.bits)
                        b0, b1, b2, b3 = mul1_words_to_bf16x2x4(w0_lo, w0_mid, w0_hi, s2, self.bits)
                        w1_lo, w1_mid, w1_hi = mul1_smem_load_words(
                            bc + Int32(self.tile_bytes), i_lo_b, i_mid_b, i_hi_b, self.bits
                        )
                        a0, a1, a2, a3 = ldmatrix_m8n8x4_b16_offset(ap0, 0)
                        c0, c1, c2, c3 = mul1_words_to_bf16x2x4(w1_lo, w1_mid, w1_hi, s2, self.bits)

                        for k16 in cutlass.range_constexpr(4):
                            cur_ap = ap0 if cutlass.const_expr(k16 == 0) else (
                                ap1 if cutlass.const_expr(k16 == 1) else (
                                    ap2 if cutlass.const_expr(k16 == 2) else ap3
                                )
                            )
                            nxt_ap = ap1 if cutlass.const_expr(k16 == 0) else (
                                ap2 if cutlass.const_expr(k16 == 1) else ap3
                            )
                            nb0 = nb1 = nb2 = nb3 = Uint32(0)
                            nc0 = nc1 = nc2 = nc3 = Uint32(0)
                            if cutlass.const_expr(k16 < 3):
                                bc_nk = bc + Int32((k16 + 1) * self.k16_stride)
                                nw0_lo, nw0_mid, nw0_hi = mul1_smem_load_words(
                                    bc_nk, i_lo_b, i_mid_b, i_hi_b, self.bits
                                )
                                nw1_lo, nw1_mid, nw1_hi = mul1_smem_load_words(
                                    bc_nk + Int32(self.tile_bytes), i_lo_b, i_mid_b, i_hi_b, self.bits
                                )

                            for mb in cutlass.range_constexpr(4):
                                if cutlass.const_expr(mb < 3):
                                    na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(cur_ap, (mb + 1) * 2048)
                                elif cutlass.const_expr(k16 < 3):
                                    na0, na1, na2, na3 = ldmatrix_m8n8x4_b16_offset(nxt_ap, 0)

                                d0, d1, d2, d3 = bf16_mma_m16n8k16_f32(
                                    total[mb, 0, 0], total[mb, 0, 1], total[mb, 0, 2], total[mb, 0, 3],
                                    a0, a1, a2, a3, b0, b1,
                                )
                                total[mb, 0, 0], total[mb, 0, 1], total[mb, 0, 2], total[mb, 0, 3] = d0, d1, d2, d3
                                e0, e1, e2, e3 = bf16_mma_m16n8k16_f32(
                                    total[mb, 1, 0], total[mb, 1, 1], total[mb, 1, 2], total[mb, 1, 3],
                                    a0, a1, a2, a3, b2, b3,
                                )
                                total[mb, 1, 0], total[mb, 1, 1], total[mb, 1, 2], total[mb, 1, 3] = e0, e1, e2, e3
                                f0, f1, f2, f3 = bf16_mma_m16n8k16_f32(
                                    total[mb, 2, 0], total[mb, 2, 1], total[mb, 2, 2], total[mb, 2, 3],
                                    a0, a1, a2, a3, c0, c1,
                                )
                                total[mb, 2, 0], total[mb, 2, 1], total[mb, 2, 2], total[mb, 2, 3] = f0, f1, f2, f3
                                g0, g1, g2, g3 = bf16_mma_m16n8k16_f32(
                                    total[mb, 3, 0], total[mb, 3, 1], total[mb, 3, 2], total[mb, 3, 3],
                                    a0, a1, a2, a3, c2, c3,
                                )
                                total[mb, 3, 0], total[mb, 3, 1], total[mb, 3, 2], total[mb, 3, 3] = g0, g1, g2, g3

                                if cutlass.const_expr(k16 < 3 and mb == 1):
                                    nb0, nb1, nb2, nb3 = mul1_words_to_bf16x2x4(
                                        nw0_lo, nw0_mid, nw0_hi, s2, self.bits
                                    )
                                elif cutlass.const_expr(k16 < 3 and mb == 2):
                                    nc0, nc1, nc2, nc3 = mul1_words_to_bf16x2x4(
                                        nw1_lo, nw1_mid, nw1_hi, s2, self.bits
                                    )
                                if cutlass.const_expr(mb < 3 or k16 < 3):
                                    a0, a1, a2, a3 = na0, na1, na2, na3
                                else:
                                    _mbar_arrive_release_tma(bar_empty + slot * Int32(8))
                            if cutlass.const_expr(k16 < 3):
                                b0, b1, b2, b3 = nb0, nb1, nb2, nb3
                                c0, c1, c2, c3 = nc0, nc1, nc2, nc3

                        c_step += Int32(1)
                    kb += Int32(1)

                if cutlass.const_expr(self.wo_a_mode):
                    slice_g = nb_glob >> Int32(3)
                    nb_in = nb_glob & Int32(7)
                    svh_ptr = ld_global_nc_i64(svh_root_ptr + slice_g.to(Int64) * Int64(8))
                    sv_col = nb_in * Int32(128) + lane * Int32(4)
                    out_col = slice_g * Int32(1024) + sv_col
                else:
                    svh_ptr = svh_root_ptr
                    sv_col = nb_glob * Int32(128) + lane * Int32(4)
                    out_col = sv_col

                sv0 = sv1 = sv2 = sv3 = Float32(0.0)
                if cutlass.const_expr(not self.out_raw_f32):
                    sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + sv_col.to(Int64) * Int64(2))
                    sv0, sv1 = f16x2_to_f32x2(sv01)
                    sv2, sv3 = f16x2_to_f32x2(sv23)

                row_m0 = m_block * Int32(64)
                for mb in cutlass.range_constexpr(4):
                    for half_row in cutlass.range_constexpr(2):
                        if cutlass.const_expr(half_row == 0):
                            st_shared_v2_f32_offset(epi_w_r0, 0, total[mb, 0, 0], total[mb, 0, 1])
                            st_shared_v2_f32_offset(epi_w_r0, 32, total[mb, 1, 0], total[mb, 1, 1])
                            st_shared_v2_f32_offset(epi_w_r0, 64, total[mb, 2, 0], total[mb, 2, 1])
                            st_shared_v2_f32_offset(epi_w_r0, 96, total[mb, 3, 0], total[mb, 3, 1])
                        else:
                            st_shared_v2_f32_offset(epi_w_r0, 0, total[mb, 0, 2], total[mb, 0, 3])
                            st_shared_v2_f32_offset(epi_w_r0, 32, total[mb, 1, 2], total[mb, 1, 3])
                            st_shared_v2_f32_offset(epi_w_r0, 64, total[mb, 2, 2], total[mb, 2, 3])
                            st_shared_v2_f32_offset(epi_w_r0, 96, total[mb, 3, 2], total[mb, 3, 3])
                        bar_sync_named(1, _A16_P64_CONS_THREADS)

                        for rh in cutlass.range(2, unroll=1):
                            r_loc = cw + rh * Int32(4)
                            r_in = row_m0 + Int32(mb * 16 + half_row * 8) + r_loc
                            if r_in < rows:
                                v0, v1, v2, v3 = ld_shared_v4_f32(
                                    epi_base + r_loc * Int32(_EPI_ROW_BYTES) + lane * Int32(16)
                                )
                                g_row = out_m_off + r_in
                                if cutlass.const_expr(self.out_raw_f32):
                                    st_global_cs_v4_f32(
                                        out_ptr + (g_row.to(Int64) * n_out_i64 + out_col.to(Int64)) * Int64(4),
                                        v0, v1, v2, v3,
                                    )
                                else:
                                    h0, h1, h2, h3 = _w4a8_had128_quad(v0, v1, v2, v3, lane)
                                    y0, y1 = _mul(h0, sv0), _mul(h1, sv1)
                                    y2, y3 = _mul(h2, sv2), _mul(h3, sv3)
                                    if cutlass.const_expr(self.out_f32):
                                        st_global_cs_v4_f32(
                                            out_ptr + (g_row.to(Int64) * n_out_i64 + out_col.to(Int64)) * Int64(4),
                                            y0, y1, y2, y3,
                                        )
                                    else:
                                        st_global_cs_v2_u32(
                                            out_ptr + (g_row.to(Int64) * n_out_i64 + out_col.to(Int64)) * Int64(2),
                                            f32x2_to_bf16x2_rn(y0, y1),
                                            f32x2_to_bf16x2_rn(y2, y3),
                                        )
                        bar_sync_named(1, _A16_P64_CONS_THREADS)

                c_task += step

    @cute.jit
    def run(
        self,
        rot: cute.Pointer,
        payload: cute.Pointer,
        svh: cute.Pointer,
        output: cute.Pointer,
        partial: cute.Pointer,
        counter: cute.Pointer,
        rows: Int32,
        k: Int32,
        n: Int32,
        out_m_off: Int32,
        sms: Int32,
        cta_limit: Int32,
        tile_mode: Int32,
        swizzle_cfg: Int32,
        stream: cuda.CUstream,
    ):
        if rows > Int32(0):
            n128 = Int32(64) if cutlass.const_expr(self.wo_a_mode) else (n >> Int32(7))
            num_kb = Int32(32) if cutlass.const_expr(self.wo_a_mode) else (k >> Int32(7))
            eff_sms = min(sms, cta_limit)
            if eff_sms < Int32(1):
                eff_sms = Int32(1)

            if tile_mode == Int32(2):
                m64 = (rows + Int32(63)) >> Int32(6)
                grid_x = min(m64 * n128, min(sms * Int32(2), cta_limit))
                if grid_x < Int32(1):
                    grid_x = Int32(1)
                self.prefill_64x128(
                    rot, payload, svh, output,
                    rows, k, n, out_m_off, m64, swizzle_cfg,
                ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), min_blocks_per_mp=2, stream=stream)
            else:
                m_tiles = (
                    (rows + Int32(255)) >> Int32(8)
                    if tile_mode == Int32(0)
                    else (rows + Int32(127)) >> Int32(7)
                )
                total_tiles = m_tiles * n128
                full_waves = total_tiles // eff_sms
                tail = total_tiles - full_waves * eff_sms
                dp_tiles = total_tiles
                sk_tiles = Int32(0)
                if tail > Int32(0) and num_kb >= Int32(2):
                    if full_waves == Int32(0):
                        if tail * Int32(4) < eff_sms * Int32(3):
                            dp_tiles = Int32(0)
                            sk_tiles = total_tiles
                    elif num_kb >= Int32(24):
                        if (
                            full_waves <= Int32(4)
                            and num_kb >= Int32(32)
                            and tail * Int32(4) < eff_sms * Int32(3)
                        ) or (tail * Int32(2) < eff_sms):
                            dp_tiles = full_waves * eff_sms
                            sk_tiles = tail

                grid_x = eff_sms
                if sk_tiles == Int32(0):
                    grid_x = min(total_tiles, eff_sms)
                else:
                    grid_x = min(eff_sms, min(sk_tiles * num_kb, sk_tiles * Int32(6)))
                    if dp_tiles > Int32(0):
                        grid_x = eff_sms
                if grid_x < Int32(1):
                    grid_x = Int32(1)

                if tile_mode == Int32(0):
                    self.prefill_256x128_sk(
                        rot, payload, svh, output, partial, counter,
                        rows, k, n, out_m_off, m_tiles, swizzle_cfg, dp_tiles, sk_tiles,
                    ).launch(grid=(grid_x, 1, 1), block=(384, 1, 1), min_blocks_per_mp=1, stream=stream)
                else:
                    self.prefill_128x128_sk(
                        rot, payload, svh, output, partial, counter,
                        rows, k, n, out_m_off, m_tiles, swizzle_cfg, dp_tiles, sk_tiles,
                    ).launch(grid=(grid_x, 1, 1), block=(384, 1, 1), min_blocks_per_mp=1, stream=stream)

    @cute.jit
    def __call__(
        self,
        rot: cute.Pointer,
        payload: cute.Pointer,
        svh: cute.Pointer,
        output: cute.Pointer,
        partial: cute.Pointer,
        counter: cute.Pointer,
        rows: Int32,
        k: Int32,
        n: Int32,
        out_m_off: Int32,
        sms: Int32,
        cta_limit: Int32,
        tile_mode: Int32,
        swizzle_cfg: Int32,
        stream: cuda.CUstream,
    ):
        self.run(
            rot, payload, svh, output, partial, counter, rows, k, n, out_m_off, sms, cta_limit, tile_mode, swizzle_cfg, stream,
        )


class V41PrefillA16Raw(V41PrefillA16):
    """Raw FP32 pre-egress A16 GEMM (skips output H128 and ``svh``; omits ``svh`` operand)."""

    @cute.jit
    def __call__(
        self,
        rot: cute.Pointer,
        payload: cute.Pointer,
        output: cute.Pointer,
        partial: cute.Pointer,
        counter: cute.Pointer,
        rows: Int32,
        k: Int32,
        n: Int32,
        out_m_off: Int32,
        sms: Int32,
        cta_limit: Int32,
        tile_mode: Int32,
        swizzle_cfg: Int32,
        stream: cuda.CUstream,
    ):
        self.run(
            rot, payload, output, output, partial, counter, rows, k, n, out_m_off, sms, cta_limit, tile_mode, swizzle_cfg, stream,
        )


class V41WoAPrefillA16(V41PrefillA16):
    """The same GEMM over the eight slices of ``wo_a``: payloads and output scales come as pointer tables."""

    @cute.jit
    def __call__(
        self,
        rot: cute.Pointer,
        payload_ptrs: cute.Pointer,
        svh_ptrs: cute.Pointer,
        output: cute.Pointer,
        partial: cute.Pointer,
        counter: cute.Pointer,
        rows: Int32,
        k: Int32,
        n: Int32,
        out_m_off: Int32,
        sms: Int32,
        cta_limit: Int32,
        tile_mode: Int32,
        swizzle_cfg: Int32,
        stream: cuda.CUstream,
    ):
        self.run(
            rot, payload_ptrs, svh_ptrs, output, partial, counter, rows, k, n, out_m_off, sms, cta_limit, tile_mode, swizzle_cfg, stream,
        )


def compile_v41_h128_ingress_bf16_aot():
    return compile_program(
        V41H128IngressBF16(),
        name="v41_h128_ingress_bf16",
        operands=(
            Operand("x", torch.bfloat16, "[rows,K]"),
            Operand("suh", torch.float16, "[K]"),
            Operand("rot", torch.bfloat16, "[rows,K]", "out"),
        ),
        scalars=(Scalar("rows"), Scalar("k"), Scalar("cta_limit")),
        key=("v41_h128_ingress_bf16_v3",),
        version=3,
    )


def compile_v41_wo_a_ingress_bf16_aot():
    return compile_program(
        V41WoAIngressBF16(),
        name="v41_wo_a_ingress_bf16",
        operands=(
            Operand("x", torch.bfloat16, "[rows,32768]"),
            Operand("frequencies", torch.float32, "[rows,64]"),
            Operand("suh_ptrs", torch.int64, "[8]", align=8),
            Operand("rot", torch.bfloat16, "[8,cur_rows,4096]", "out"),
        ),
        scalars=(Scalar("m_off"), Scalar("cur_rows"), Scalar("cta_limit")),
        key=("v41_wo_a_ingress_bf16_v3",),
        version=3,
    )


def compile_v41_prefill_a16_aot(
    bits: int,
    side: int,
    out_f32: bool = False,
    wo_a_mode: bool = False,
    out_raw_f32: bool = False,
):
    if out_raw_f32:
        if wo_a_mode:
            raise ValueError("wo_a_mode does not support out_raw_f32")
        return compile_program(
            V41PrefillA16Raw(bits=bits, side=side, out_f32=True, wo_a_mode=False, out_raw_f32=True),
            name=f"v41_prefill_a16_k{bits}_s{side}_raw_f32",
            operands=(
                Operand("rot", torch.bfloat16, "[rows,K]"),
                Operand("payload", torch.uint8, "[bytes]"),
                Operand("output", torch.float32, "[rows,N]", "out"),
                Operand("partial", torch.float32, "[2*sms,256,128]", "scratch"),
                Operand("counter", torch.int32, "[sms]", "scratch", align=4),
            ),
            scalars=(
                Scalar("rows"),
                Scalar("k"),
                Scalar("n"),
                Scalar("out_m_off"),
                Scalar("sms"),
                Scalar("cta_limit"),
                Scalar("tile_mode"),
                Scalar("swizzle_cfg"),
            ),
            key=("v41_prefill_a16_v5", int(bits), int(side), True, False, "raw_f32"),
            geometry={
                "bits": int(bits),
                "side": int(side),
                "out_f32": True,
                "out_raw_f32": True,
                "output_dtype": "raw_f32",
                "wo_a_mode": False,
            },
            version=5,
        )
    out_dt = torch.float32 if out_f32 else torch.bfloat16
    mode_tag = "wo_a" if wo_a_mode else f"s{side}_{'f32' if out_f32 else 'bf16'}"
    w_op = (
        Operand("payload_ptrs", torch.int64, "[8]", align=8)
        if wo_a_mode
        else Operand("payload", torch.uint8, "[bytes]")
    )
    svh_op = (
        Operand("svh_ptrs", torch.int64, "[8]", align=8)
        if wo_a_mode
        else Operand("svh", torch.float16, "[N]")
    )
    return compile_program(
        (V41WoAPrefillA16 if wo_a_mode else V41PrefillA16)(bits=bits, side=side, out_f32=out_f32, wo_a_mode=wo_a_mode),
        name=f"v41_prefill_a16_k{bits}_{mode_tag}",
        operands=(
            Operand("rot", torch.bfloat16, "[rows,K]"),
            w_op,
            svh_op,
            Operand("output", out_dt, "[rows,N]", "out"),
            Operand("partial", torch.float32, "[2*sms,256,128]", "scratch"),
            Operand("counter", torch.int32, "[sms]", "scratch", align=4),
        ),
        scalars=(
            Scalar("rows"),
            Scalar("k"),
            Scalar("n"),
            Scalar("out_m_off"),
            Scalar("sms"),
            Scalar("cta_limit"),
            Scalar("tile_mode"),
            Scalar("swizzle_cfg"),
        ),
        key=("v41_prefill_a16_v5", int(bits), int(side), bool(out_f32), bool(wo_a_mode)),
        geometry={"bits": int(bits), "side": int(side), "out_f32": bool(out_f32), "wo_a_mode": bool(wo_a_mode)},
        version=5,
    )
