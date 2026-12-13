"""SM120 Qwen4 MoE: one fixed K16 MMA schedule for the up projection and stream mix."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import BFloat16, Float32, Int32, Int64

from b12x._lib.intrinsics import (
    bf16_mma_m16n8k16_f32,
    cp_async4_shared_global,
    cp_async4_shared_global_pred,
    ldmatrix_m8n8x2_b16,
    ldmatrix_m8n8x4_b16,
    shared_ptr_to_u32,
)
from ._live_rows import exit_thread, load_live_rows
from ._qwen4_kernels import _bf16, _sigmoid


class HcUpMix:
    """A CTA stages 64 low-rank rows and four 16-column weight stripes.

    Eight warps each own 16 rows of 8 hidden channels across all four streams.
    Keep all four accumulator fragments in registers through the BF16 gates.
    Rows in shared memory are XOR-swizzled within each 128-byte sector.
    """

    @cute.jit
    def __call__(self, a: cute.Pointer, w: cute.Pointer, norm: cute.Pointer, out: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        self.kernel(a, w, norm, out, rows, live_rows_ptr).launch(
            grid=(128, (rows + 63) // 64, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, a: cute.Pointer, w: cute.Pointer, norm: cute.Pointer, out: cute.Pointer,
               rows: Int32, live_rows_ptr: cute.Pointer | None = None):
        bx, by, _ = cute.arch.block_idx()
        live = load_live_rows(rows, live_rows_ptr)
        m = by * 64
        if m >= live:
            exit_thread()
        tid = cute.arch.thread_idx()[0]
        lane = tid % 32
        warp = tid // 32
        tile = utils.SmemAllocator().allocate_tensor(BFloat16, cute.make_layout((128 * 256,)), byte_alignment=128)
        base = shared_ptr_to_u32(tile.iterator)
        # One warp copies an entire K row. Share the weights across the
        # whole verify bucket, copying only A rows consumed by a live warp.
        src = Int64(w.toint()) + Int64(bx * 16 + warp) * Int64(512) + Int64(lane * 16)
        for s in cutlass.range_constexpr(4):
            for i in cutlass.range_constexpr(2):
                r = warp + i * 8
                cp_async4_shared_global(base + (s * 16 + r) * 512 + (lane ^ (r % 8)) * 16,
                                        src + Int64((s * 2048 + i * 8) * 512))
        cute.arch.cp_async_commit_group()
        for group in cutlass.range_constexpr(4):
            for i in cutlass.range_constexpr(2):
                r = warp + i * 8
                row = cutlass.select_(m + group * 16 + r < live, m + group * 16 + r, m)
                pred = cutlass.select_(m + group * 16 < live, Int32(1), Int32(0))
                cp_async4_shared_global_pred(base + (64 + group * 16 + r) * 512 + (lane ^ (r % 8)) * 16,
                                             Int64(a.toint()) + Int64(row) * Int64(512) + Int64(lane * 16), pred)
            cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        if m + warp // 2 * 16 < live:
            acc = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
            acc.fill(0.)
            a_base = base + (64 + warp // 2 * 16 + lane % 16) * 512
            b_base = base + (warp % 2 * 8 + lane % 8) * 512
            for k in cutlass.range_constexpr(16):
                af = ldmatrix_m8n8x4_b16(a_base + ((k * 2 + lane // 16) ^ (lane % 8)) * 16)
                for s in cutlass.range_constexpr(4):
                    bf = ldmatrix_m8n8x2_b16(b_base + s * 8192 + ((k * 2 + lane // 8 % 2) ^ (lane % 8)) * 16)
                    j = 4 * s
                    d = bf16_mma_m16n8k16_f32(acc[j], acc[j + 1], acc[j + 2], acc[j + 3],
                                              af[0], af[1], af[2], af[3], bf[0], bf[1])
                    for i in cutlass.range_constexpr(4):
                        acc[j + i] = d[i]
            col = Int64(bx * 16 + warp % 2 * 8 + lane % 4 * 2)
            for half in cutlass.range_constexpr(2):
                row = m + warp // 2 * 16 + lane // 4 + half * 8
                if row < live:
                    for i in cutlass.range_constexpr(2):
                        val = Float32(0.)
                        for s in cutlass.range_constexpr(4):
                            gate = _bf16(_sigmoid(_bf16(acc[s * 4 + half * 2 + i])))
                            at = Int64(row) * Int64(8192) + Int64(s * 2048 + i) + col
                            val += _bf16(gate * Float32(norm[at]))
                        out[Int64(row) * Int64(2048) + col + Int64(i)] = (val * Float32(.25)).to(BFloat16)
