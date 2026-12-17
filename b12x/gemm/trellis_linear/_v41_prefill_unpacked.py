"""SM120 16-bit prefill for MUL1 projections through unpacked weights (DeepSeek V4.1).

A prefill GEMM that decodes MUL1 weights inside its K loop decodes every weight once per
row tile, and it fetches its input in 16-byte pieces. Here both operands reach the GEMM as
whole stage tiles, one bulk copy each:

- The ingress kernels write the rotated input in *staged* layout: ``[slab][row tile][K32 stage]
  [256 rows][80 bytes]``, 64 bytes of BF16 and 16 of padding per row, which is the shared-memory
  image of one pipeline stage (the padding makes ``ldmatrix`` free of bank conflicts).
- ``V41Mul1Unpack`` decodes 128-column blocks of a MUL1 payload once per launch into the same
  kind of layout, ``[block][K32 stage][128 columns][80 bytes]``.
- ``V41PrefillUnpacked`` is a BF16 x BF16 GEMM on 256 x 128 tiles with the H128 + ``svh``
  output transform fused. Output blocks come in groups that read different input slabs
  (the eight ``wo_a`` slices); a plain projection is one group.

The MUL1 word decode, the BF16 helpers and the inverse-RoPE transform are Neon's
(``_v41_mul1_decode``).
"""
from __future__ import annotations

import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics import (
    bf16_mma_m16n8k16_f32,
    cp_async_bulk_g2s_mbar,
    f16x2_to_f32x2,
    ld_global_nc_u32,
    ld_global_nc_v2_u32,
    ld_shared_v4_f32,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_v2_u32,
)
from b12x._lib.smem import check_mbarriers_clear_of_data
from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
from b12x.integration.cuteafd.pointwise import _mul
from b12x.moe._shared.kernels.w4a16.mixed_trellis_ws import _mbar_arrive_expect_tx
from b12x.moe._shared.kernels.w4a8_trellis_decode import _w4a8_had128_quad

from ._native import (
    _fence_mbar_init,
    _mbar_init,
    ldmatrix_m8n8x4_b16_offset,
    st_shared_v2_f32_offset,
)
from ._v41_mul1_decode import (
    bar_sync_named,
    bf16x2_to_f32x2,
    f32x2_to_bf16x2_rn,
    inv_rope_suh_h128_quad_bf16,
    ld_global_nc_i64,
    mul1_smem_lane_geom,
    mul1_words_to_bf16x2x4,
    st_global_cs_v2_u32,
    st_global_cs_v4_f32,
)

TILE_M = 256
TILE_N = 128
STAGE_K = 32

# Staged layout: one K32 stage of one tile, rows of 64 data bytes padded to 80.
ROW_BYTES = 80
A_TILE_BYTES = TILE_M * ROW_BYTES
W_TILE_BYTES = TILE_N * ROW_BYTES
_STAGE_BYTES = A_TILE_BYTES + W_TILE_BYTES
_STAGES = 3
_BAR_OFF = _STAGES * _STAGE_BYTES
_SMEM_BYTES = _BAR_OFF + 64
# Output transform: four slots (one per 64-row warp pair) of 8 rows x 128 F32 with padded rows.
# They live in the last stage of the tile, which the MMA warps hand back only afterwards.
_EPI_ROW_BYTES = 136 * 4
_EPI_SLOT_BYTES = 8 * _EPI_ROW_BYTES
assert 4 * _EPI_SLOT_BYTES <= _STAGE_BYTES

_CONS_THREADS = 256
# Eight MMA warps and four feeder warps. One feeder thread does all the copying; the other
# feeder threads only lend their registers to the MMA warps (see the register budget).
_THREADS = _CONS_THREADS + 128
# Register budget. The kernel launches with _LAUNCH_REGS per thread (the count ptxas reports for
# it); the MMA warps then ask for _CONS_REGS and retry until the CTA pool has them. The pool only
# holds what the feeder warp gave back, so the request must fit or the retry never ends.
_LAUNCH_REGS = 168
_PROD_REGS = 40
_CONS_REGS = 232
assert _CONS_THREADS * (_CONS_REGS - _LAUNCH_REGS) <= (_THREADS - _CONS_THREADS) * (_LAUNCH_REGS - _PROD_REGS)

assert _SMEM_BYTES <= 101376
check_mbarriers_clear_of_data(
    "V41 unpacked prefill",
    [("bars", _BAR_OFF, _BAR_OFF + 16 * _STAGES)],
    [("ring", 0, _BAR_OFF)],
    total=_SMEM_BYTES,
)


def staged_input_bytes(slabs: int, rows: int, k: int) -> int:
    """Bytes of a staged input buffer for ``slabs`` slabs of ``rows`` x ``k``."""
    return slabs * -(-rows // TILE_M) * (k // STAGE_K) * A_TILE_BYTES


def staged_weight_bytes(blocks: int, k: int) -> int:
    """Bytes of ``blocks`` unpacked 128-column weight blocks of depth ``k``."""
    return blocks * (k // STAGE_K) * W_TILE_BYTES


# Debug aid: with B12X_V41_WAIT_TRAP_ROUNDS=n an mbarrier wait traps after n rounds of 10 ms
# instead of waiting forever, so a broken pipeline ends as a CUDA error. The exit edge costs
# register moves in the K loop, so it is off unless asked for.
_WAIT_TRAP_ROUNDS = int(os.environ.get("B12X_V41_WAIT_TRAP_ROUNDS", "0"))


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


@dsl_user_op
def _mbar_wait(addr: Int32, parity: Int32, *, loc=None, ip=None):
    """Wait until the mbarrier phase of the given parity has completed."""
    if _WAIT_TRAP_ROUNDS:
        asm = (
            "{ .reg .pred p, late, open; .reg .u32 n; "
            f"mov.u32 n, {_WAIT_TRAP_ROUNDS}; "
            "WAIT_AGAIN: mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1, 0x989680; "
            "sub.u32 n, n, 1; "
            "setp.eq.u32 late, n, 0; "
            "not.pred open, p; and.pred late, late, open; "
            "@late trap; "
            "@!p bra WAIT_AGAIN; }"
        )
    else:
        asm = (
            "{ .reg .pred p; "
            "WAIT_AGAIN: mbarrier.try_wait.parity.shared::cta.b64 p, [$0], $1, 0x989680; "
            "@!p bra WAIT_AGAIN; }"
        )
    llvm.inline_asm(
        None,
        [Int32(addr).ir_value(loc=loc, ip=ip), Int32(parity).ir_value(loc=loc, ip=ip)],
        asm,
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _had128_quad(
    v0: Float32, v1: Float32, v2: Float32, v3: Float32,
    s0: Float32, s1: Float32, s2: Float32, s3: Float32, s4: Float32, *, loc=None, ip=None,
):
    """Normalized Sylvester H128 of one warp-wide row; the lane holds columns ``lane*4 .. +3``.

    Same arithmetic as ``_w4a8_had128_quad`` (H4 in the lane, five butterfly rounds across the
    warp, scale 1/sqrt(128)), as one shuffle and one multiply-add per value and round. ``s_i`` is
    -1.0 where bit ``i`` of the lane is set and 1.0 elsewhere, so ``p - h`` becomes ``h * s_i + p``.
    """
    lines = [
        "add.rn.f32 a, $4, $5;", "sub.rn.f32 b, $4, $5;", "add.rn.f32 c, $6, $7;", "sub.rn.f32 d, $6, $7;",
        "add.rn.f32 h0, a, c;", "add.rn.f32 h1, b, d;", "sub.rn.f32 h2, a, c;", "sub.rn.f32 h3, b, d;",
    ]
    for i in range(5):
        for h in ("h0", "h1", "h2", "h3"):
            lines.append(f"shfl.sync.bfly.b32 p, {h}, {1 << i}, 0x1f, 0xffffffff;")
            lines.append(f"fma.rn.f32 {h}, {h}, ${8 + i}, p;")
    lines += [f"mul.rn.f32 ${i}, h{i}, 0f3db504f3;" for i in range(4)]  # 1/sqrt(128) = 0.088388347648
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Float32(v).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3, s0, s1, s2, s3, s4)],
        "{ .reg .f32 a,b,c,d,h0,h1,h2,h3,p;\n" + "\n".join(lines) + "\n}",
        "=&f,=&f,=&f,=&f,f,f,f,f,f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@cute.jit
def _staged_input_offset(tile: Int32, kb: Int32, row: Int32, lane: Int32, num_ks: Int32) -> Int64:
    """Byte offset of the lane's four BF16 of K128 block ``kb`` in row ``row`` (staged layout)."""
    stage = tile * num_ks + kb * Int32(4) + (lane >> Int32(3))
    line = stage.to(Int64) * Int64(TILE_M) + (row & Int32(TILE_M - 1)).to(Int64)
    return line * Int64(ROW_BYTES) + ((lane & Int32(7)) * Int32(8)).to(Int64)


class V41StagedIngress:
    """``H128(BF16(x) * FP16(suh)) -> BF16`` into a staged input buffer; one warp per K128 block."""

    @cute.kernel
    def kernel(self, x_p: cute.Pointer, suh_p: cute.Pointer, a_p: cute.Pointer, rows: Int32, k: Int32):
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        x_ptr = Int64(x_p.toint())
        suh_ptr = Int64(suh_p.toint())
        a_ptr = Int64(a_p.toint())
        num_kb = k >> Int32(7)
        num_ks = k >> Int32(5)
        total_warps = rows * num_kb
        total_tasks = (total_warps + Int32(7)) >> Int32(3)

        while task < total_tasks:
            gw = task * Int32(8) + warp
            if gw < total_warps:
                row = gw // num_kb
                kb = gw - row * num_kb
                col_b2 = ((kb * Int32(128) + lane * Int32(4)) * Int32(2)).to(Int64)
                x01, x23 = ld_global_nc_v2_u32(x_ptr + row.to(Int64) * k.to(Int64) * Int64(2) + col_b2)
                s01, s23 = ld_global_nc_v2_u32(suh_ptr + col_b2)
                f0, f1 = bf16x2_to_f32x2(x01)
                f2, f3 = bf16x2_to_f32x2(x23)
                s0, s1 = f16x2_to_f32x2(s01)
                s2, s3 = f16x2_to_f32x2(s23)
                h0, h1, h2, h3 = _w4a8_had128_quad(_mul(f0, s0), _mul(f1, s1), _mul(f2, s2), _mul(f3, s3), lane)
                st_global_v2_u32(
                    a_ptr + _staged_input_offset(row >> Int32(8), kb, row, lane, num_ks),
                    f32x2_to_bf16x2_rn(h0, h1), f32x2_to_bf16x2_rn(h2, h3),
                )
            task += step

    @cute.jit
    def __call__(
        self, x: cute.Pointer, suh: cute.Pointer, a: cute.Pointer,
        rows: Int32, k: Int32, cta_limit: Int32, stream: cuda.CUstream,
    ):
        if rows > Int32(0):
            total = (rows * (k >> Int32(7)) + Int32(7)) >> Int32(3)
            grid_x = min(total, cta_limit)
            if grid_x < Int32(1):
                grid_x = Int32(1)
            self.kernel(x, suh, a, rows, k).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)


class V41WoAStagedIngress:
    """Inverse RoPE + per-slice ``suh`` + H128 of ``wo_a`` slices into a staged input buffer.

    One launch transforms slices ``first_slice .. first_slice + slices - 1`` without touching
    ``x``; slice ``g`` lands in slab ``g % slabs``. It also copies the ``svh`` of these slices
    into ``svh_cat`` (FP16 ``[8, 1024]``), which the GEMM indexes by output column.
    """

    @cute.kernel
    def kernel(
        self, x_p: cute.Pointer, freq_p: cute.Pointer, suh_ptrs_p: cute.Pointer, svh_ptrs_p: cute.Pointer,
        a_p: cute.Pointer, svh_cat_p: cute.Pointer,
        rows: Int32, first_slice: Int32, slices: Int32, slabs: Int32,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        # One CTA copies one slice's svh: 256 threads x 8 bytes.
        svh_g = task
        while svh_g < slices:
            slice_id = (first_slice + svh_g).to(Int64)
            src = ld_global_nc_i64(Int64(svh_ptrs_p.toint()) + slice_id * Int64(8))
            s01, s23 = ld_global_nc_v2_u32(src + tid.to(Int64) * Int64(8))
            st_global_v2_u32(Int64(svh_cat_p.toint()) + slice_id * Int64(2048) + tid.to(Int64) * Int64(8), s01, s23)
            svh_g += step

        x_ptr = Int64(x_p.toint())
        freq_ptr = Int64(freq_p.toint())
        suh_ptrs = Int64(suh_ptrs_p.toint())
        a_ptr = Int64(a_p.toint())
        m_tiles = (rows + Int32(TILE_M - 1)) >> Int32(8)
        chunks = slices * Int32(4)  # 4 chunks of 8 K128 blocks per slice
        total_tasks = rows * chunks

        while task < total_tasks:
            row = task // chunks
            chunk = task - row * chunks
            slice_g = first_slice + (chunk >> Int32(2))
            kb = (chunk & Int32(3)) * Int32(8) + warp
            suh_g = ld_global_nc_i64(suh_ptrs + slice_g.to(Int64) * Int64(8))
            x_row = x_ptr + row.to(Int64) * Int64(32768 * 2)
            f_row = freq_ptr + row.to(Int64) * Int64(64 * 4)
            bf01, bf23 = inv_rope_suh_h128_quad_bf16(x_row, f_row, suh_g, slice_g, kb, lane)
            tile = (slice_g % slabs) * m_tiles + (row >> Int32(8))
            st_global_v2_u32(a_ptr + _staged_input_offset(tile, kb, row, lane, Int32(4096 // STAGE_K)), bf01, bf23)
            task += step

    @cute.jit
    def __call__(
        self, x: cute.Pointer, frequencies: cute.Pointer, suh_ptrs: cute.Pointer, svh_ptrs: cute.Pointer,
        a: cute.Pointer, svh_cat: cute.Pointer,
        rows: Int32, first_slice: Int32, slices: Int32, slabs: Int32, cta_limit: Int32,
        stream: cuda.CUstream,
    ):
        if rows > Int32(0):
            grid_x = min(rows * slices * Int32(4), cta_limit)
            if grid_x < Int32(1):
                grid_x = Int32(1)
            self.kernel(
                x, frequencies, suh_ptrs, svh_ptrs, a, svh_cat, rows, first_slice, slices, slabs,
            ).launch(grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream)


class V41Mul1Unpack:
    """Decode 128-column blocks ``nb_first .. nb_first + nb_count - 1`` of a MUL1 payload to BF16.

    Block ``nb_first + i`` becomes block ``w_nb_first + i`` of ``w`` (staged weight layout).
    """

    def __init__(self, bits: int, side: int):
        if bits not in (3, 4, 5, 6, 8):
            raise ValueError(f"Unsupported MUL1 bits={bits}")
        if side not in (1, 2):
            raise ValueError(f"Unsupported side={side}")
        self.bits = int(bits)
        self.side = int(side)
        self.tile_bytes = 32 * self.bits

    @cute.kernel
    def kernel(
        self, payload_p: cute.Pointer, w_p: cute.Pointer,
        k: Int32, n: Int32, nb_first: Int32, nb_count: Int32, w_nb_first: Int32,
    ):
        tid = Int32(cute.arch.thread_idx()[0])
        task = Int32(cute.arch.block_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        warp = tid >> Int32(5)  # one 16-column strip of the 128-column block
        lane = tid & Int32(31)

        payload = Int64(payload_p.toint())
        w_ptr = Int64(w_p.toint())
        i_lo, i_mid, i_hi, s2 = mul1_smem_lane_geom(lane, self.bits)
        num_kb = k >> Int32(7)
        total = nb_count * num_kb

        while task < total:
            nb_local = task // num_kb
            kb = task - nb_local * num_kb
            nb = nb_first + nb_local
            if cutlass.const_expr(self.side == 2):
                block = kb.to(Int64) * ((n >> Int32(4)) * Int32(8)).to(Int64) + (nb * Int32(64)).to(Int64)
            else:
                block = nb.to(Int64) * ((k >> Int32(4)) * Int32(8)).to(Int64) + (kb * Int32(64)).to(Int64)
            tile = payload + (block + warp.to(Int64)) * Int64(self.tile_bytes)
            # The lane holds columns lane/4 and lane/4 + 8 of the strip, K pairs (lane%4)*2 and + 8.
            stage0 = ((w_nb_first + nb_local) * (k >> Int32(5)) + kb * Int32(4)).to(Int64)
            dst = (
                w_ptr + stage0 * Int64(W_TILE_BYTES)
                + ((warp * Int32(16) + (lane >> Int32(2))) * Int32(ROW_BYTES) + (lane & Int32(3)) * Int32(4)).to(Int64)
            )
            for k16 in cutlass.range_constexpr(8):
                words = tile + Int64(k16 * 8 * self.tile_bytes)
                w_lo = ld_global_nc_u32(words + i_lo.to(Int64))
                w_mid = ld_global_nc_u32(words + i_mid.to(Int64))
                w_hi = w_mid
                if cutlass.const_expr(self.bits in (5, 6, 8)):
                    w_hi = ld_global_nc_u32(words + i_hi.to(Int64))
                b0, b1, b2, b3 = mul1_words_to_bf16x2x4(w_lo, w_mid, w_hi, s2, self.bits)
                at = (k16 // 2) * W_TILE_BYTES + (k16 % 2) * 32
                st_global_u32(dst + Int64(at), b0)
                st_global_u32(dst + Int64(at + 16), b1)
                st_global_u32(dst + Int64(at + 8 * ROW_BYTES), b2)
                st_global_u32(dst + Int64(at + 8 * ROW_BYTES + 16), b3)
            task += step

    @cute.jit
    def __call__(
        self, payload: cute.Pointer, w: cute.Pointer,
        k: Int32, n: Int32, nb_first: Int32, nb_count: Int32, w_nb_first: Int32, cta_limit: Int32,
        stream: cuda.CUstream,
    ):
        total = nb_count * (k >> Int32(7))
        if total > Int32(0):
            grid_x = min(total, cta_limit)
            if grid_x < Int32(1):
                grid_x = Int32(1)
            self.kernel(payload, w, k, n, nb_first, nb_count, w_nb_first).launch(
                grid=(grid_x, 1, 1), block=(256, 1, 1), stream=stream,
            )


class V41PrefillUnpacked:
    """``output[:, c] = (H128(a @ w.T) * svh)[:, c]`` for the 128-column blocks ``nt_first .. + n_tiles - 1``.

    Output blocks come in groups of ``group_tiles``; group ``g`` multiplies input slab
    ``g % slabs`` of the staged input ``a`` and reads its weights from block
    ``(g % slabs) * group_tiles + block_in_group - w_nt_first`` of the staged weights ``w``.
    A plain projection is one group with one slab; ``w_nt_first`` then is the first block of the
    unpacked band. ``svh`` and the output row are indexed by absolute column. Rows of the last
    row tile past ``rows`` are computed from whatever the buffer holds and never stored.
    """

    def __init__(self, out_f32: bool = False, out_raw_f32: bool = False):
        self.out_raw_f32 = bool(out_raw_f32)
        self.out_f32 = bool(out_f32) or self.out_raw_f32

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "buf": cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, _SMEM_BYTES], 1024],
        }
        return cute.struct(Storage)

    @cute.jit
    def _stage(
        self, total: cute.Tensor, stage: Int32, a_k0: Int32, b_k0: Int32, bar_empty: Int32,
        release: cutlass.Constexpr,
    ):
        """One K32 stage of a warp: 2 x (4 input + 4 weight ldmatrix, 32 MMA).

        With ``release`` the stage goes back to the feeder as soon as its last fragments are in
        registers.
        """
        a_frag = cute.make_rmem_tensor((4, 4), cutlass.Uint32)
        b_frag = cute.make_rmem_tensor((8, 2), cutlass.Uint32)
        for k16 in cutlass.range_constexpr(2):
            for i in cutlass.range_constexpr(4):
                a_frag[i, 0], a_frag[i, 1], a_frag[i, 2], a_frag[i, 3] = ldmatrix_m8n8x4_b16_offset(
                    stage + a_k0, k16 * 32 + i * 16 * ROW_BYTES,
                )
                b_frag[2 * i, 0], b_frag[2 * i, 1], b_frag[2 * i + 1, 0], b_frag[2 * i + 1, 1] = (
                    ldmatrix_m8n8x4_b16_offset(stage + b_k0, k16 * 32 + i * 16 * ROW_BYTES)
                )
            if cutlass.const_expr(release and k16 == 1):
                _mbar_arrive_release_tma(bar_empty)
            for i in cutlass.range_constexpr(4):
                for j in cutlass.range_constexpr(8):
                    total[0, j, i], total[1, j, i], total[2, j, i], total[3, j, i] = bf16_mma_m16n8k16_f32(
                        total[0, j, i], total[1, j, i], total[2, j, i], total[3, j, i],
                        a_frag[i, 0], a_frag[i, 1], a_frag[i, 2], a_frag[i, 3],
                        b_frag[j, 0], b_frag[j, 1],
                    )

    @cute.kernel
    def gemm(
        self,
        a_p: cute.Pointer,
        w_p: cute.Pointer,
        svh_p: cute.Pointer,
        out_p: cute.Pointer,
        rows: Int32,
        k: Int32,
        m_tiles: Int32,
        nt_first: Int32,
        n_tiles: Int32,
        w_nt_first: Int32,
        group_tiles: Int32,
        slabs: Int32,
        out_stride: Int32,
    ):
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage())
        ring = shared_ptr_to_u32(storage.buf.data_ptr())
        bar_full = ring + Int32(_BAR_OFF)
        bar_empty = bar_full + Int32(8 * _STAGES)

        tid = Int32(cute.arch.thread_idx()[0])
        step = Int32(cute.arch.grid_dim()[0])
        if tid == Int32(0):
            for s in cutlass.range_constexpr(_STAGES):
                _mbar_init(bar_full + Int32(8 * s), Int32(1))
                _mbar_init(bar_empty + Int32(8 * s), Int32(_CONS_THREADS))
            _fence_mbar_init()
        cute.arch.sync_threads()

        tasks = m_tiles * n_tiles
        num_ks = k >> Int32(5)

        if tid >= Int32(_CONS_THREADS):
            # Producer: one thread fetches each stage with two bulk copies.
            cute.arch.warpgroup_reg_dealloc(_PROD_REGS)
            if tid == Int32(_CONS_THREADS):
                a_ptr = Int64(a_p.toint())
                w_ptr = Int64(w_p.toint())
                task = Int32(cute.arch.block_idx()[0])
                slot = Int32(0)
                phase = Int32(0)
                while task < tasks:
                    nt_local = task // m_tiles
                    nt = nt_first + nt_local
                    group = nt // group_tiles
                    slab = group % slabs
                    a_tile = slab * m_tiles + (task - nt_local * m_tiles)
                    w_block = slab * group_tiles + (nt - group * group_tiles) - w_nt_first
                    a_src = a_ptr + a_tile.to(Int64) * num_ks.to(Int64) * Int64(A_TILE_BYTES)
                    w_src = w_ptr + w_block.to(Int64) * num_ks.to(Int64) * Int64(W_TILE_BYTES)
                    ks = Int32(0)
                    while ks < num_ks:
                        _mbar_wait(bar_empty + slot * Int32(8), phase ^ Int32(1))
                        bar = bar_full + slot * Int32(8)
                        dst = ring + slot * Int32(_STAGE_BYTES)
                        _mbar_arrive_expect_tx(bar, Int32(_STAGE_BYTES))
                        cp_async_bulk_g2s_mbar(dst, a_src, Int32(A_TILE_BYTES), bar)
                        cp_async_bulk_g2s_mbar(dst + Int32(A_TILE_BYTES), w_src, Int32(W_TILE_BYTES), bar)
                        a_src = a_src + Int64(A_TILE_BYTES)
                        w_src = w_src + Int64(W_TILE_BYTES)
                        slot += Int32(1)
                        if slot == Int32(_STAGES):
                            slot = Int32(0)
                            phase = phase ^ Int32(1)
                        ks += Int32(1)
                    task += step
        else:
            # Consumers: warp (wm, wn) owns rows wm*64.. and columns wn*64.. of the tile.
            cute.arch.warpgroup_reg_alloc(_CONS_REGS)
            svh_ptr = Int64(svh_p.toint())
            out_ptr = Int64(out_p.toint())
            lane = tid & Int32(31)
            warp = tid >> Int32(5)
            wm = warp >> Int32(1)
            wn = warp & Int32(1)
            # ldmatrix row addresses in a stage for its first K16; the second is 32 bytes on.
            a_k0 = (wm * Int32(64) + (lane & Int32(15))) * Int32(ROW_BYTES) + (lane >> Int32(4)) * Int32(16)
            b_row = (lane >> Int32(4)) * Int32(8) + (lane & Int32(7))
            b_k0 = (
                Int32(A_TILE_BYTES) + (wn * Int32(64) + b_row) * Int32(ROW_BYTES)
                + ((lane >> Int32(3)) & Int32(1)) * Int32(16)
            )
            epi_w = (
                wm * Int32(_EPI_SLOT_BYTES) + (lane >> Int32(2)) * Int32(_EPI_ROW_BYTES)
                + (wn * Int32(64) + (lane & Int32(3)) * Int32(2)) * Int32(4)
            )
            epi_r = wm * Int32(_EPI_SLOT_BYTES) + wn * Int32(4 * _EPI_ROW_BYTES) + lane * Int32(16)
            out_elem = 4 if cutlass.const_expr(self.out_f32) else 2
            sign = cute.make_rmem_tensor((5,), Float32)
            if cutlass.const_expr(not self.out_raw_f32):
                for i in cutlass.range_constexpr(5):
                    sign[i] = Float32(1.0) - ((lane >> Int32(i)) & Int32(1)).to(Float32) * Float32(2.0)

            # Indexed [register of the MMA tuple, column tile, row tile]: memory order = tuple order.
            total = cute.make_rmem_tensor((4, 8, 4), Float32)

            c_task = Int32(cute.arch.block_idx()[0])
            c_slot = Int32(0)
            c_phase = Int32(0)
            while c_task < tasks:
                nt_local = c_task // m_tiles
                tile_row0 = (c_task - nt_local * m_tiles) * Int32(TILE_M)
                total.fill(Float32(0.0))
                ks = Int32(1)
                while ks < num_ks:
                    _mbar_wait(bar_full + c_slot * Int32(8), c_phase)
                    self._stage(total, ring + c_slot * Int32(_STAGE_BYTES), a_k0, b_k0, bar_empty + c_slot * Int32(8), True)
                    c_slot += Int32(1)
                    if c_slot == Int32(_STAGES):
                        c_slot = Int32(0)
                        c_phase = c_phase ^ Int32(1)
                    ks += Int32(1)
                # The last stage is kept after its fragments are loaded: its memory serves the
                # output transform while the feeder already fills the other stages for the next tile.
                _mbar_wait(bar_full + c_slot * Int32(8), c_phase)
                last = ring + c_slot * Int32(_STAGE_BYTES)
                self._stage(total, last, a_k0, b_k0, bar_empty + c_slot * Int32(8), False)
                bar_sync_named(1, _CONS_THREADS)

                col = (nt_first + nt_local) * Int32(TILE_N) + lane * Int32(4)
                sv0 = sv1 = sv2 = sv3 = Float32(0.0)
                if cutlass.const_expr(not self.out_raw_f32):
                    sv01, sv23 = ld_global_nc_v2_u32(svh_ptr + col.to(Int64) * Int64(2))
                    sv0, sv1 = f16x2_to_f32x2(sv01)
                    sv2, sv3 = f16x2_to_f32x2(sv23)
                out_col = out_ptr + col.to(Int64) * Int64(out_elem)
                out_row_bytes = out_stride.to(Int64) * Int64(out_elem)
                row0 = tile_row0 + wm * Int32(64) + wn * Int32(4)
                for i in cutlass.range_constexpr(4):
                    for half in cutlass.range_constexpr(2):
                        for j in cutlass.range_constexpr(8):
                            st_shared_v2_f32_offset(last + epi_w, j * 32, total[2 * half, j, i], total[2 * half + 1, j, i])
                        bar_sync_named(1, _CONS_THREADS)
                        for r in cutlass.range_constexpr(4):
                            g_row = row0 + Int32(i * 16 + half * 8 + r)
                            if cutlass.const_expr(self.out_raw_f32):
                                if g_row < rows:
                                    v0, v1, v2, v3 = ld_shared_v4_f32(last + epi_r + Int32(r * _EPI_ROW_BYTES))
                                    dst = out_col + g_row.to(Int64) * out_row_bytes
                                    st_global_cs_v4_f32(dst, v0, v1, v2, v3)
                            else:
                                # The transform runs for dead rows too: shuffles stay outside branches.
                                v0, v1, v2, v3 = ld_shared_v4_f32(last + epi_r + Int32(r * _EPI_ROW_BYTES))
                                h0, h1, h2, h3 = _had128_quad(
                                    v0, v1, v2, v3, sign[0], sign[1], sign[2], sign[3], sign[4],
                                )
                                y0, y1 = _mul(h0, sv0), _mul(h1, sv1)
                                y2, y3 = _mul(h2, sv2), _mul(h3, sv3)
                                if g_row < rows:
                                    dst = out_col + g_row.to(Int64) * out_row_bytes
                                    if cutlass.const_expr(self.out_f32):
                                        st_global_cs_v4_f32(dst, y0, y1, y2, y3)
                                    else:
                                        st_global_cs_v2_u32(dst, f32x2_to_bf16x2_rn(y0, y1), f32x2_to_bf16x2_rn(y2, y3))
                        bar_sync_named(1, _CONS_THREADS)
                _mbar_arrive_release_tma(bar_empty + c_slot * Int32(8))
                c_slot += Int32(1)
                if c_slot == Int32(_STAGES):
                    c_slot = Int32(0)
                    c_phase = c_phase ^ Int32(1)
                c_task += step

    @cute.jit
    def __call__(
        self,
        a: cute.Pointer,
        w: cute.Pointer,
        svh: cute.Pointer,
        output: cute.Pointer,
        rows: Int32,
        k: Int32,
        nt_first: Int32,
        n_tiles: Int32,
        w_nt_first: Int32,
        group_tiles: Int32,
        slabs: Int32,
        out_stride: Int32,
        cta_limit: Int32,
        stream: cuda.CUstream,
    ):
        if rows > Int32(0) and n_tiles > Int32(0):
            m_tiles = (rows + Int32(TILE_M - 1)) >> Int32(8)
            grid_x = min(m_tiles * n_tiles, cta_limit)
            if grid_x < Int32(1):
                grid_x = Int32(1)
            self.gemm(
                a, w, svh, output, rows, k, m_tiles, nt_first, n_tiles, w_nt_first, group_tiles, slabs,
                out_stride,
            ).launch(grid=(grid_x, 1, 1), block=(_THREADS, 1, 1), min_blocks_per_mp=1, stream=stream)


class V41PrefillUnpackedRaw(V41PrefillUnpacked):
    """Raw FP32 pre-egress unpacked prefill GEMM (skips output H128 and ``svh``; omits ``svh`` operand)."""

    def __init__(self):
        super().__init__(out_f32=True, out_raw_f32=True)

    @cute.jit
    def __call__(
        self,
        a: cute.Pointer,
        w: cute.Pointer,
        output: cute.Pointer,
        rows: Int32,
        k: Int32,
        nt_first: Int32,
        n_tiles: Int32,
        w_nt_first: Int32,
        group_tiles: Int32,
        slabs: Int32,
        out_stride: Int32,
        cta_limit: Int32,
        stream: cuda.CUstream,
    ):
        if rows > Int32(0) and n_tiles > Int32(0):
            m_tiles = (rows + Int32(TILE_M - 1)) >> Int32(8)
            grid_x = min(m_tiles * n_tiles, cta_limit)
            if grid_x < Int32(1):
                grid_x = Int32(1)
            self.gemm(
                a, w, output, output, rows, k, m_tiles, nt_first, n_tiles, w_nt_first, group_tiles, slabs,
                out_stride,
            ).launch(grid=(grid_x, 1, 1), block=(_THREADS, 1, 1), min_blocks_per_mp=1, stream=stream)


def _validate_v41_staged_ingress_scalars(scalars) -> None:
    rows = int(scalars[0])
    k = int(scalars[1])
    if rows < 0:
        raise ValueError(f"v41_staged_ingress: rows must be >= 0, got {rows}")
    if k <= 0 or k % 128 != 0:
        raise ValueError(
            f"v41_staged_ingress: k must be a positive multiple of 128, got {k}"
        )


def _validate_v41_mul1_unpack_scalars(scalars) -> None:
    k = int(scalars[0])
    n = int(scalars[1])
    if k <= 0 or k % 128 != 0:
        raise ValueError(
            f"v41_mul1_unpack: k must be a positive multiple of 128, got {k}"
        )
    if n <= 0 or n % 128 != 0:
        raise ValueError(
            f"v41_mul1_unpack: n must be a positive multiple of 128, got {n}"
        )


def _validate_v41_prefill_unpacked_scalars(scalars) -> None:
    rows = int(scalars[0])
    k = int(scalars[1])
    n_tiles = int(scalars[3])
    group_tiles = int(scalars[5])
    slabs = int(scalars[6])
    out_stride = int(scalars[7])
    if rows < 0:
        raise ValueError(f"v41_prefill_unpacked: rows must be >= 0, got {rows}")
    if k <= 0 or k % 128 != 0:
        raise ValueError(
            f"v41_prefill_unpacked: k must be a positive multiple of 128, got {k}"
        )
    if n_tiles < 0:
        raise ValueError(f"v41_prefill_unpacked: n_tiles must be >= 0, got {n_tiles}")
    if group_tiles <= 0:
        raise ValueError(
            f"v41_prefill_unpacked: group_tiles must be > 0, got {group_tiles}"
        )
    if slabs <= 0:
        raise ValueError(f"v41_prefill_unpacked: slabs must be > 0, got {slabs}")
    if out_stride <= 0 or out_stride % 128 != 0:
        raise ValueError(
            f"v41_prefill_unpacked: out_stride must be a positive multiple of 128, got {out_stride}"
        )


def compile_v41_staged_ingress_aot():
    return compile_program(
        V41StagedIngress(),
        name="v41_staged_ingress",
        operands=(
            Operand("x", torch.bfloat16, "[rows,K]"),
            Operand("suh", torch.float16, "[K]"),
            Operand("a", torch.bfloat16, "staged[1,rows,K]", "out"),
        ),
        scalars=(Scalar("rows"), Scalar("k"), Scalar("cta_limit")),
        key=("v41_staged_ingress_v1",),
        version=1,
        validate_scalars=_validate_v41_staged_ingress_scalars,
    )


def compile_v41_wo_a_staged_ingress_aot():
    return compile_program(
        V41WoAStagedIngress(),
        name="v41_wo_a_staged_ingress",
        operands=(
            Operand("x", torch.bfloat16, "[rows,32768]"),
            Operand("frequencies", torch.float32, "[rows,64]"),
            Operand("suh_ptrs", torch.int64, "[8]", align=8),
            Operand("svh_ptrs", torch.int64, "[8]", align=8),
            Operand("a", torch.bfloat16, "staged[slabs,rows,4096]", "out"),
            Operand("svh_cat", torch.float16, "[8,1024]", "out"),
        ),
        scalars=(Scalar("rows"), Scalar("first_slice"), Scalar("slices"), Scalar("slabs"), Scalar("cta_limit")),
        key=("v41_wo_a_staged_ingress_v1",),
        version=1,
    )


def compile_v41_mul1_unpack_aot(bits: int, side: int = 1):
    return compile_program(
        V41Mul1Unpack(bits=bits, side=side),
        name=f"v41_mul1_unpack_k{bits}_s{side}",
        operands=(
            Operand("payload", torch.uint8, "[bytes]"),
            Operand("w", torch.bfloat16, "staged[blocks,K]", "out"),
        ),
        scalars=(
            Scalar("k"), Scalar("n"), Scalar("nb_first"), Scalar("nb_count"), Scalar("w_nb_first"),
            Scalar("cta_limit"),
        ),
        key=("v41_mul1_unpack_v2", int(bits), int(side)),
        geometry={"bits": int(bits), "side": int(side)},
        version=2,
        validate_scalars=_validate_v41_mul1_unpack_scalars,
    )


def compile_v41_prefill_unpacked_aot(out_f32: bool = False, out_raw_f32: bool = False):
    if out_raw_f32:
        return compile_program(
            V41PrefillUnpackedRaw(),
            name="v41_prefill_unpacked_raw_f32",
            operands=(
                Operand("a", torch.bfloat16, "staged[slabs,rows,K]"),
                Operand("w", torch.bfloat16, "staged[blocks,K]"),
                Operand("output", torch.float32, "[rows,N]", "out"),
            ),
            scalars=(
                Scalar("rows"), Scalar("k"), Scalar("nt_first"), Scalar("n_tiles"), Scalar("w_nt_first"),
                Scalar("group_tiles"), Scalar("slabs"), Scalar("out_stride"), Scalar("cta_limit"),
            ),
            key=("v41_prefill_unpacked_v3", True, _WAIT_TRAP_ROUNDS, "raw_f32"),
            geometry={"out_f32": True, "out_raw_f32": True, "output_dtype": "raw_f32"},
            version=2,
            validate_scalars=_validate_v41_prefill_unpacked_scalars,
        )
    return compile_program(
        V41PrefillUnpacked(out_f32=out_f32),
        name=f"v41_prefill_unpacked_{'f32' if out_f32 else 'bf16'}",
        operands=(
            Operand("a", torch.bfloat16, "staged[slabs,rows,K]"),
            Operand("w", torch.bfloat16, "staged[blocks,K]"),
            Operand("svh", torch.float16, "[N]"),
            Operand("output", torch.float32 if out_f32 else torch.bfloat16, "[rows,N]", "out"),
        ),
        scalars=(
            Scalar("rows"), Scalar("k"), Scalar("nt_first"), Scalar("n_tiles"), Scalar("w_nt_first"),
            Scalar("group_tiles"), Scalar("slabs"), Scalar("out_stride"), Scalar("cta_limit"),
        ),
        key=("v41_prefill_unpacked_v3", bool(out_f32), _WAIT_TRAP_ROUNDS),
        geometry={"out_f32": bool(out_f32)},
        version=2,
        validate_scalars=_validate_v41_prefill_unpacked_scalars,
    )
