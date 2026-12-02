"""ERNIE target MLA-DSA standalone pointer ABI.

Physical pages contain 256 contiguous token records in both banks. Index
records are [128 E4M3 bytes, one F32 scale]; MLA records are the existing
shared 512-latent + 64-RoPE layouts. All metadata is device-resident.
Projection inputs are logical BF16 outputs, not widened checkpoint weights.
"""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import BFloat16, Float8E4M3FN, Float16, Float32, Int32, Int64, Uint8

from b12x._lib.intrinsics import div_rn_f32, fabs_f32, fmax_f32, ld_global_nc_u8, shared_ptr_to_u32
from b12x.attention._shared.kv_int_quant import (
    canonical_mla_kv_cache, finish_mla_int_i4_zps, mla_kv_cache_tag,
    parse_mla_kv_cache, store_mla_int_latent_group64, store_mla_rope_and_pad,
)
from ._common import Operand, Scalar, compile_program
from ._glm_kernels import (BatchedBf16Gemm, _block_sum, _fp8_scale,
                          _reduction_storage, _rsqrt, _warp_max, _warp_sum)

BF = torch.bfloat16
FP = torch.float32
I = torch.int32
U = torch.uint8
HEADS = 64
PAGE = 256
TOPK = 2048
WINDOW = 128
UNION = TOPK + WINDOW
SELECT_CHUNK = 2048
EPS = 1e-6
MLA_KV_CACHES = ("fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8")


@cute.jit
def _phase(phase: cute.Pointer, positions: cute.Pointer, row: Int64, pair: Int32):
    at = Int64(positions[row]) * 64 + Int64(pair)
    return Float32(phase[at]), Float32(phase[at + 32])


@cute.jit
def _physical(pages: cute.Pointer, seq: Int32, stride: Int32, token: Int32):
    page = pages[Int64(seq) * Int64(stride) + Int64(token // PAGE)]
    return Int64(page) * PAGE + Int64(token % PAGE)


class _RankPack:
    def __init__(self, layout, kv_a_stride):
        self.layout = layout
        self.kv_a_stride = kv_a_stride

    @cute.jit
    def __call__(self, q_a: cute.Pointer, kv_a: cute.Pointer, q_weight: cute.Pointer,
                 kv_weight: cute.Pointer, positions: cute.Pointer, slots: cute.Pointer,
                 phase: cute.Pointer, q_c: cute.Pointer, cache: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.kernel(q_a, kv_a, q_weight, kv_weight, positions, slots, phase,
                    q_c, cache).launch(grid=(rows, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, q_a: cute.Pointer, kv_a: cute.Pointer, q_weight: cute.Pointer,
               kv_weight: cute.Pointer, positions: cute.Pointer, slots: cute.Pointer,
               phase: cute.Pointer, q_c: cute.Pointer, cache: cute.Pointer):
        row = Int64(cute.arch.block_idx()[0])
        tid = Int32(cute.arch.thread_idx()[0])
        storage = utils.SmemAllocator().allocate(_reduction_storage(2, 8))
        sums = storage.sums.get_tensor(cute.make_layout((2, 8), stride=(8, 1)))
        q = cute.make_rmem_tensor((4,), Float32)
        k = cute.make_rmem_tensor((2,), Float32)
        qs = Float32(0)
        ks = Float32(0)
        for j in cutlass.range_constexpr(4):
            q[j] = Float32(q_a[row * 1024 + tid + 256 * j])
            qs += q[j] * q[j]
        for j in cutlass.range_constexpr(2):
            k[j] = Float32(kv_a[row * self.kv_a_stride + tid + 256 * j])
            ks += k[j] * k[j]
        qi = _rsqrt(_block_sum(qs, sums, Int32(0), 8) / Float32(1024) + Float32(EPS))
        ki = _rsqrt(_block_sum(ks, sums, Int32(1), 8) / Float32(512) + Float32(EPS))
        for j in cutlass.range_constexpr(4):
            d = tid + 256 * j
            q_c[row * 1024 + d] = BFloat16(q[j] * qi * Float32(q_weight[d]))
        slot = Int64(slots[row])
        if slot >= 0:
            if cutlass.const_expr(self.layout.content_fmt in ("i4", "i8")):
                record = Int64(cache.toint()) + slot * self.layout.record_bytes
                warp, lane = tid // 32, tid % 32
                d = warp * 64 + lane * 2
                kv = row * self.kv_a_stride
                v0 = Float32(BFloat16(Float32(kv_a[kv + d]) * ki * Float32(kv_weight[d])))
                v1 = Float32(BFloat16(Float32(kv_a[kv + d + 1]) * ki * Float32(kv_weight[d + 1])))
                zps = shared_ptr_to_u32(storage.sums.data_ptr())
                if cutlass.const_expr(self.layout.content_fmt == "i4"):
                    cute.arch.barrier()  # reuse the completed RMSNorm reduction storage
                store_mla_int_latent_group64(record, v0, v1, warp, lane, zps, layout=self.layout)
                if cutlass.const_expr(self.layout.content_fmt == "i4"):
                    cute.arch.barrier()
                    finish_mla_int_i4_zps(record, tid, zps, layout=self.layout)
                if tid < 32:
                    c, s = _phase(phase, positions, row, tid)
                    a = Float32(kv_a[kv + 512 + 2 * tid])
                    b = Float32(kv_a[kv + 513 + 2 * tid])
                    r0 = Float32(BFloat16(a * c - b * s))
                    r1 = Float32(BFloat16(b * c + a * s))
                    store_mla_rope_and_pad(record, r0, r1, tid, layout=self.layout)
            else:
                if cutlass.const_expr(self.layout.content_fmt == "fp8"):
                    record = Int64(cache.toint()) + slot * 656
                    fp = cute.make_ptr(Float8E4M3FN, record, cute.AddressSpace.gmem, assumed_align=4)
                    scales = cute.make_ptr(Float32, record + 512, cute.AddressSpace.gmem, assumed_align=4)
                    if tid < 128:
                        vals = cute.make_rmem_tensor((4,), Float32)
                        amax = Float32(0)
                        for j in cutlass.range_constexpr(4):
                            d = tid * 4 + j
                            vals[j] = Float32(BFloat16(Float32(kv_a[row * self.kv_a_stride + d]) * ki * Float32(kv_weight[d])))
                            amax = fmax_f32(amax, fabs_f32(vals[j]))
                        scale = _fp8_scale(_warp_max(amax))
                        for j in cutlass.range_constexpr(4):
                            fp[tid * 4 + j] = Float8E4M3FN(div_rn_f32(vals[j], scale))
                        if tid % 32 == 0:
                            scales[tid // 32] = scale
                    rope = cute.make_ptr(BFloat16, record + 528, cute.AddressSpace.gmem, assumed_align=4)
                else:
                    for j in cutlass.range_constexpr(2):
                        d = tid + 256 * j
                        cache[slot * 576 + d] = BFloat16(k[j] * ki * Float32(kv_weight[d]))
                    rope = cute.make_ptr(BFloat16, Int64(cache.toint()) + slot * 1152 + 1024,
                                         cute.AddressSpace.gmem, assumed_align=4)
                if tid < 32:
                    c, s = _phase(phase, positions, row, tid)
                    a = Float32(kv_a[row * self.kv_a_stride + 512 + tid * 2])
                    b = Float32(kv_a[row * self.kv_a_stride + 513 + tid * 2])
                    rope[tid * 2] = BFloat16(a * c - b * s)
                    rope[tid * 2 + 1] = BFloat16(b * c + a * s)


class _QAbsorb:
    def __init__(self):
        self.gemm = BatchedBf16Gemm(n=512, k=192, batch=64, a_row=64*256,
                                    a_batch=256, o_row=64*576, o_batch=576)

    @cute.jit
    def __call__(self, q: cute.Pointer, w_uk: cute.Pointer, positions: cute.Pointer,
                 phase: cute.Pointer, query: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.gemm(q, w_uk, query, rows, stream)
        self.tail(q, positions, phase, query).launch(grid=(rows, 64, 1), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def tail(self, q: cute.Pointer, positions: cute.Pointer, phase: cute.Pointer, query: cute.Pointer):
        row, head, _ = cute.arch.block_idx()
        pair = Int32(cute.arch.thread_idx()[0])
        rh = Int64(row) * 64 + Int64(head)
        c, s = _phase(phase, positions, Int64(row), pair)
        a = Float32(q[rh * 256 + 192 + 2 * pair])
        b = Float32(q[rh * 256 + 193 + 2 * pair])
        query[rh * 576 + 512 + 2 * pair] = BFloat16(a * c - b * s)
        query[rh * 576 + 513 + 2 * pair] = BFloat16(b * c + a * s)


class _IndexPost:
    @cute.jit
    def __call__(self, iq: cute.Pointer, ik: cute.Pointer, iw: cute.Pointer,
                 k_weight: cute.Pointer, k_bias: cute.Pointer, positions: cute.Pointer,
                 slots: cute.Pointer, phase: cute.Pointer, query: cute.Pointer,
                 weights: cute.Pointer, cache: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.kernel(iq, ik, iw, k_weight, k_bias, positions, slots, phase,
                    query, weights, cache).launch(grid=(rows, 65, 1), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, iq: cute.Pointer, ik: cute.Pointer, iw: cute.Pointer,
               k_weight: cute.Pointer, k_bias: cute.Pointer, positions: cute.Pointer,
               slots: cute.Pointer, phase: cute.Pointer, query: cute.Pointer,
               weights: cute.Pointer, cache: cute.Pointer):
        r, head, _ = cute.arch.block_idx()
        row = Int64(r)
        lane = Int32(cute.arch.thread_idx()[0])
        c, s = _phase(phase, positions, row, lane)
        vals = cute.make_rmem_tensor((4,), Float32)
        if head < 64:
            base = (row * 64 + Int64(head)) * 128
            for j in cutlass.range_constexpr(4):
                vals[j] = Float32(iq[base + lane + 32*j])
            a, b = vals[0], vals[1]
            query[base + lane] = BFloat16(a*c - b*s)
            query[base + lane + 32] = BFloat16(b*c + a*s)
            query[base + lane + 64] = BFloat16(vals[2])
            query[base + lane + 96] = BFloat16(vals[3])
            if lane == 0:
                weights[row * 64 + head] = Float32(iw[row * 64 + head]) * Float32(128**-0.5 * 64**-0.5)
        else:
            total = Float32(0)
            for j in cutlass.range_constexpr(4):
                vals[j] = Float32(ik[row * 128 + lane + 32*j])
                total += vals[j]
            mean = _warp_sum(total) / Float32(128)
            var = Float32(0)
            for j in cutlass.range_constexpr(4):
                diff = vals[j] - mean
                var += diff * diff
            inv = _rsqrt(_warp_sum(var) / Float32(128) + Float32(EPS))
            for j in cutlass.range_constexpr(4):
                d = lane + 32*j
                vals[j] = Float32(BFloat16((vals[j]-mean)*inv*Float32(k_weight[d])+Float32(k_bias[d])))
            a, b = vals[0], vals[1]
            vals[0] = Float32(BFloat16(a*c-b*s))
            vals[1] = Float32(BFloat16(b*c+a*s))
            amax = Float32(0)
            for j in cutlass.range_constexpr(4):
                amax = fmax_f32(amax, fabs_f32(vals[j]))
            scale = _fp8_scale(_warp_max(amax))
            slot = Int64(slots[row])
            if slot >= 0:
                addr = Int64(cache.toint()) + slot * 132
                data = cute.make_ptr(Float8E4M3FN, addr, cute.AddressSpace.gmem, assumed_align=4)
                for j in cutlass.range_constexpr(4):
                    data[lane+32*j] = Float8E4M3FN(div_rn_f32(vals[j], scale))
                if lane == 0:
                    sc = cute.make_ptr(Float32, addr+128, cute.AddressSpace.gmem, assumed_align=4)
                    sc[0] = scale


class _Select:
    def __init__(self):
        from b12x.attention.dsa_indexer.tiled_topk import (
            DSATiledTopkKernel, _build_row_topk_kernel, _resolve_smem_candidate_capacity,
        )
        self.candidates = _resolve_smem_candidate_capacity(topk=TOPK)
        self.first = _build_row_topk_kernel(TOPK, False, self.candidates, deterministic=True)
        self.fold = DSATiledTopkKernel(
            topk=TOPK, zero_row_start=True, is_first=False,
            smem_candidate_capacity=self.candidates, deterministic=True,
        )

    @cute.jit
    def __call__(self, query: cute.Pointer, weights: cute.Pointer, cache: cute.Pointer,
                 positions: cute.Pointer, sequence_ids: cute.Pointer, pages: cute.Pointer,
                 logits: cute.Pointer, prefix: cute.Pointer, values: cute.Pointer,
                 indices: cute.Pointer, values_alt: cute.Pointer, indices_alt: cute.Pointer,
                 selected: cute.Pointer, lengths: cute.Pointer,
                 rows: Int32, width: Int32, table_stride: Int32, stream: cuda.CUstream):
        p = cute.make_tensor(prefix, cute.make_layout((rows,)))
        l = cute.make_tensor(logits, cute.make_layout((Int64(rows)*SELECT_CHUNK,)))
        v = cute.make_tensor(values, cute.make_layout((Int64(rows)*TOPK,)))
        i = cute.make_tensor(indices, cute.make_layout((Int64(rows)*TOPK,)))
        va = cute.make_tensor(values_alt, cute.make_layout((Int64(rows)*TOPK,)))
        ia = cute.make_tensor(indices_alt, cute.make_layout((Int64(rows)*TOPK,)))
        extent = cutlass.min(width, Int32(SELECT_CHUNK))
        self.score(query, weights, cache, positions, sequence_ids, pages, logits, prefix,
                   Int32(0), table_stride).launch(grid=(extent, rows, 1), block=(256,1,1), stream=stream)
        self.first(l, p, p, v, i, va, ia, p, Int32(0), rows, Int32(SELECT_CHUNK),
                   Int32(0), Int32(0), Int32(1), Int32(1), Int32(TOPK),
                   Int32(0), extent, Int32(0), Int32(1), Int32(1), Int32(0), stream)
        # Fold consecutive logical chunks. Input/output carry banks must not alias.
        # The shared selector clips each row against its full prefix length, and
        # emits carried winners before local winners, both in logical-ID order.
        chunks = (width + SELECT_CHUNK - 1) // SELECT_CHUNK
        for chunk in range(1, chunks):
            offset = chunk * SELECT_CHUNK
            extent = cutlass.min(width-offset, Int32(SELECT_CHUNK))
            self.score(query, weights, cache, positions, sequence_ids, pages, logits, prefix,
                       offset, table_stride).launch(grid=(extent, rows, 1), block=(256,1,1), stream=stream)
            if chunk % 2 == 1:
                self.fold(l, p, p, va, ia, v, i, p, Int32(0), rows, Int32(SELECT_CHUNK),
                          Int32(0), Int32(0), Int32(1), Int32(1), Int32(TOPK),
                          offset, extent, offset, Int32(1), Int32(1), Int32(0), stream)
            else:
                self.fold(l, p, p, v, i, va, ia, p, Int32(0), rows, Int32(SELECT_CHUNK),
                          Int32(0), Int32(0), Int32(1), Int32(1), Int32(TOPK),
                          offset, extent, offset, Int32(1), Int32(1), Int32(0), stream)
        if chunks % 2 == 0:
            self.union(positions, sequence_ids, pages, indices_alt, selected, lengths, table_stride).launch(
                grid=(rows,1,1), block=(256,1,1), stream=stream)
        else:
            self.union(positions, sequence_ids, pages, indices, selected, lengths, table_stride).launch(
                grid=(rows,1,1), block=(256,1,1), stream=stream)

    @cute.kernel
    def score(self, query: cute.Pointer, weights: cute.Pointer, cache: cute.Pointer,
              positions: cute.Pointer, sequence_ids: cute.Pointer, pages: cute.Pointer,
              logits: cute.Pointer, prefix: cute.Pointer, offset: Int32, table_stride: Int32):
        local, r, _ = cute.arch.block_idx()
        token = offset + local
        row = Int64(r)
        tid = Int32(cute.arch.thread_idx()[0])
        lane, warp = tid % 32, tid // 32
        n = cutlass.max(Int32(0), positions[row]+1-WINDOW)
        # For dense rows selection is unnecessary; union emits all causal rows.
        live = Int32(0)
        if n > TOPK:
            live = n
        if local == 0 and tid == 0:
            prefix[row] = live
        if token < live:
            slot = _physical(pages, sequence_ids[row], table_stride, token)
            addr = Int64(cache.toint()) + slot * 132
            key = cute.make_ptr(Float8E4M3FN, addr, cute.AddressSpace.gmem, assumed_align=4)
            sc = cute.make_ptr(Float32, addr+128, cute.AddressSpace.gmem, assumed_align=4)
            kval = cute.make_rmem_tensor((4,), Float32)
            for j in cutlass.range_constexpr(4):
                kval[j] = Float32(key[lane+32*j]) * sc[0]
            agg = Float32(0)
            for h in cutlass.range_constexpr(8):
                head = warp + 8*h
                dot = Float32(0)
                for j in cutlass.range_constexpr(4):
                    dot += Float32(query[(row*64+head)*128+lane+32*j])*kval[j]
                agg += fmax_f32(_warp_sum(dot), Float32(0))*weights[row*64+head]
            sums = utils.SmemAllocator().allocate_tensor(Float32, cute.make_layout((8,)), 16)
            if lane == 0:
                sums[warp] = agg
            cute.arch.sync_threads()
            if tid == 0:
                total = Float32(0)
                for j in cutlass.range_constexpr(8):
                    total += sums[j]
                logits[row*SELECT_CHUNK+Int64(local)] = total

    @cute.kernel
    def union(self, positions: cute.Pointer, sequence_ids: cute.Pointer, pages: cute.Pointer,
              indices: cute.Pointer, selected: cute.Pointer, lengths: cute.Pointer, table_stride: Int32):
        row = Int64(cute.arch.block_idx()[0])
        tid = Int32(cute.arch.thread_idx()[0])
        length = positions[row]+1
        count = cutlass.min(length, Int32(UNION))
        if tid == 0:
            lengths[row] = count
        for j in cutlass.range_constexpr(9):
            d = tid + 256*j
            if d < UNION:
                slot = Int32(-1)
                if d < count:
                    token = d
                    if length > UNION:
                        if d < TOPK:
                            token = indices[row*TOPK+d]
                        else:
                            token = length-WINDOW+d-TOPK
                    slot = Int32(_physical(pages, sequence_ids[row], table_stride, token))
                selected[row*UNION+d] = slot


class _Attention:
    def __init__(self, layout):
        self.layout = layout

    @cute.jit
    def __call__(self, query: cute.Pointer, cache: cute.Pointer, selected: cute.Pointer,
                 lengths: cute.Pointer, sink: cute.Pointer, latent: cute.Pointer,
                 lse: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.kernel(query, cache, selected, lengths, sink, latent, lse).launch(
            grid=(rows,64,1), block=(256,1,1), stream=stream)

    @cute.kernel
    def kernel(self, query: cute.Pointer, cache: cute.Pointer, selected: cute.Pointer,
               lengths: cute.Pointer, sink: cute.Pointer, latent: cute.Pointer, lse: cute.Pointer):
        row, head, _ = cute.arch.block_idx()
        row64 = Int64(row)
        rh = row64*64+Int64(head)
        tid = Int32(cute.arch.thread_idx()[0])
        lane, split = tid % 32, tid // 32
        alloc = utils.SmemAllocator()
        sums = alloc.allocate_tensor(Float32, cute.make_layout((8,512), stride=(512,1)),16)
        maxima = alloc.allocate_tensor(Float32, cute.make_layout((8,)),16)
        masses = alloc.allocate_tensor(Float32, cute.make_layout((8,)),16)
        q = cute.make_rmem_tensor((18,), Float32)
        acc = cute.make_rmem_tensor((16,), Float32)
        v = cute.make_rmem_tensor((18,), Float32)
        for j in cutlass.range_constexpr(18):
            q[j] = Float32(query[rh*576+lane+32*j])
        for j in cutlass.range_constexpr(16):
            acc[j] = Float32(0)
        length = lengths[row64]
        chunk = cute.ceil_div(length,8)
        maximum = Float32(-float("inf"))
        mass = Float32(0)
        for key in range(split*chunk, cutlass.min(length,(split+1)*chunk)):
            slot = Int64(selected[row64*UNION+key])
            if cutlass.const_expr(self.layout.content_fmt in ("i4", "i8")):
                addr = Int64(cache.toint()) + slot * self.layout.record_bytes
                codes = cute.make_ptr(Uint8, addr + self.layout.latent_payload_offset, cute.AddressSpace.gmem)
                scales = cute.make_ptr(Float16, addr + self.layout.latent_scales_offset, cute.AddressSpace.gmem)
                zps = cute.make_ptr(Uint8, addr + self.layout.latent_zps_offset, cute.AddressSpace.gmem)
                for group in cutlass.range_constexpr(8):
                    scale = Float32(scales[group])
                    if cutlass.const_expr(self.layout.content_fmt == "i4"):
                        zp = (Int32(zps[group // 2]) >> (4 * (group % 2))) & 15
                    else:
                        # K1 stores unsigned affine codes and zero points. CuTe's
                        # generic uint8 pointer cast widens through signed i8.
                        zp = Int32(ld_global_nc_u8(addr + self.layout.latent_zps_offset + group))
                    for half in cutlass.range_constexpr(2):
                        d = group * 64 + half * 32 + lane
                        if cutlass.const_expr(self.layout.content_fmt == "i4"):
                            code = (Int32(codes[d // 2]) >> (4 * (lane % 2))) & 15
                        else:
                            code = Int32(ld_global_nc_u8(addr + self.layout.latent_payload_offset + Int64(d)))
                        v[2 * group + half] = Float32(BFloat16(Float32(code - zp) * scale))
                if cutlass.const_expr(self.layout.rope_fmt == "i8"):
                    rope = addr + self.layout.rope_payload_offset
                    meta = cute.make_ptr(Float32, addr + self.layout.rope_meta_offset, cute.AddressSpace.gmem)
                    for j in cutlass.range_constexpr(2):
                        code = ld_global_nc_u8(rope + Int64(lane + 32*j))
                        v[16+j] = Float32(BFloat16(cute.math.fma(Float32(code), meta[0], meta[1])))
                else:
                    rope = cute.make_ptr(BFloat16, addr + self.layout.rope_payload_offset, cute.AddressSpace.gmem)
                    for j in cutlass.range_constexpr(2):
                        v[16+j] = Float32(rope[lane+32*j])
            elif cutlass.const_expr(self.layout.content_fmt == "fp8"):
                addr = Int64(cache.toint()) + slot*656
                k = cute.make_ptr(Float8E4M3FN, addr, cute.AddressSpace.gmem, assumed_align=4)
                sc = cute.make_ptr(Float32, addr+512, cute.AddressSpace.gmem, assumed_align=4)
                rope = cute.make_ptr(BFloat16, addr+528, cute.AddressSpace.gmem, assumed_align=4)
                for j in cutlass.range_constexpr(16):
                    v[j] = Float32(k[lane+32*j])*sc[j//4]
                for j in cutlass.range_constexpr(2):
                    v[16+j] = Float32(rope[lane+32*j])
            else:
                for j in cutlass.range_constexpr(18):
                    v[j] = Float32(cache[slot*576+lane+32*j])
            dot = Float32(0)
            for j in cutlass.range_constexpr(18):
                dot += q[j]*v[j]
            score = _warp_sum(dot)*Float32(256**-0.5)
            new_max = fmax_f32(maximum,score)
            prev = cute.math.exp(maximum-new_max,fastmath=False)
            prob = cute.math.exp(score-new_max,fastmath=False)
            mass = mass*prev+prob
            for j in cutlass.range_constexpr(16):
                acc[j] = acc[j]*prev+v[j]*prob
            maximum = new_max
        if lane == 0:
            maxima[split] = maximum
            masses[split] = mass
        for j in cutlass.range_constexpr(16):
            sums[split,lane+32*j] = acc[j]
        cute.arch.sync_threads()
        maximum = Float32(sink[head])
        for j in cutlass.range_constexpr(8):
            maximum = fmax_f32(maximum,maxima[j])
        mass = cute.math.exp(Float32(sink[head])-maximum,fastmath=False)
        lo, hi = Float32(0), Float32(0)
        for j in cutlass.range_constexpr(8):
            w = cute.math.exp(maxima[j]-maximum,fastmath=False)
            mass += masses[j]*w
            lo += sums[j,tid]*w
            hi += sums[j,tid+256]*w
        latent[rh*512+tid] = BFloat16(div_rn_f32(lo,mass))
        latent[rh*512+tid+256] = BFloat16(div_rn_f32(hi,mass))
        if tid == 0:
            lse[rh] = maximum+cute.math.log(mass,fastmath=False)


class _UV:
    def __init__(self):
        self.gemm = BatchedBf16Gemm(n=256,k=512,batch=64,a_row=64*512,a_batch=512,
                                    o_row=64*256,o_batch=256)

    @cute.jit
    def __call__(self, latent: cute.Pointer, w_uv: cute.Pointer, out: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.gemm(latent,w_uv,out,rows,stream)


class _HcaQuery:
    def __init__(self, heads):
        self.heads = heads

    @cute.jit
    def __call__(self, raw: cute.Pointer, positions: cute.Pointer, phase: cute.Pointer,
                 query: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.kernel(raw,positions,phase,query).launch(grid=(rows,self.heads,1),block=(32,1,1),stream=stream)

    @cute.kernel
    def kernel(self, raw: cute.Pointer, positions: cute.Pointer, phase: cute.Pointer, query: cute.Pointer):
        row, head, _ = cute.arch.block_idx()
        lane = Int32(cute.arch.thread_idx()[0])
        base = (Int64(row)*self.heads+Int64(head))*512
        vals = cute.make_rmem_tensor((16,),Float32)
        square = Float32(0)
        for j in cutlass.range_constexpr(16):
            vals[j] = Float32(raw[base+lane+32*j])
            square += vals[j]*vals[j]
        inv = _rsqrt(_warp_sum(square)/Float32(512)+Float32(EPS))
        for j in cutlass.range_constexpr(14):
            query[base+lane+32*j] = BFloat16(vals[j]*inv)
        a = Float32(raw[base+448+2*lane])*inv
        b = Float32(raw[base+449+2*lane])*inv
        c,s = _phase(phase,positions,Int64(row),lane)
        query[base+448+2*lane] = BFloat16(a*c-b*s)
        query[base+449+2*lane] = BFloat16(b*c+a*s)


def _op(name, dtype, shape, role="in"):
    return Operand(name,dtype,shape,role,align=4 if dtype in (FP,I,U) else 16)


def _compile(launch, name, operands, *, geometry=None, key=(), scalars=("rows",), scratch=None):
    return compile_program(launch,name="ernie55_"+name,operands=operands,
        scalars=tuple(Scalar(s) for s in scalars),geometry=geometry or {},key=key,scratch=scratch)


def _cache_kind(kind):
    layout = parse_mla_kv_cache(kind)
    if layout.content_fmt == "bf16":
        return layout, BF, "[pool_tokens,576]"
    return layout, U, f"[pool_tokens,{layout.record_bytes}]"



def compile_ernie55_mla_rank_pack_aot(*, kind, kv_a_stride=576):
    if kv_a_stride not in (576, 640):
        raise ValueError("KV-A projection stride must be logical 576 or checkpoint-native 640")
    kind = canonical_mla_kv_cache(kind)
    layout, dtype, shape = _cache_kind(kind)
    suffix = "_s640" if kv_a_stride == 640 else ""
    return _compile(_RankPack(layout,kv_a_stride),"mla_rank_pack_"+mla_kv_cache_tag(layout)+suffix,(
        _op("q_a",BF,"[rows,1024]"),_op("kv_a",BF,f"[rows,{kv_a_stride}]"),
        _op("q_weight",BF,"[1024]"),_op("kv_weight",BF,"[512]"),
        _op("positions",I,"[rows]"),_op("slots",I,"[rows]"),_op("phase",FP,"[positions,64]"),
        _op("q_c",BF,"[rows,1024]","out"),_op("cache",dtype,shape,"inout")),
        geometry={"q_rank":1024,"kv_rank":512,"eps":EPS,"record_bytes":layout.record_bytes,"kv_cache":kind,"kv_a_stride":kv_a_stride},key=(kind,kv_a_stride))


def compile_ernie55_mla_q_absorb_aot():
    return _compile(_QAbsorb(),"mla_q_absorb",(
        _op("q",BF,"[rows,64,256]"),_op("w_uk",BF,"[64,512,192]"),
        _op("positions",I,"[rows]"),_op("phase",FP,"[positions,64]"),
        _op("query",BF,"[rows,64,576]","out")),geometry={"heads":64,"nope":192,"rope":64,"latent":512})


def compile_ernie55_index_post_aot():
    return _compile(_IndexPost(),"index_post",(
        _op("iq",BF,"[rows,64,128]"),_op("ik",BF,"[rows,128]"),_op("iw",BF,"[rows,64]"),
        _op("k_weight",BF,"[128]"),_op("k_bias",BF,"[128]"),_op("positions",I,"[rows]"),
        _op("slots",I,"[rows]"),_op("phase",FP,"[positions,64]"),_op("query",BF,"[rows,64,128]","out"),
        _op("weights",FP,"[rows,64]","out"),_op("cache",U,"[pool_tokens,132]","inout")),
        geometry={"heads":64,"head_dim":128,"rope":64,"eps":EPS,"record_bytes":132,"page_rows":PAGE})


def compile_ernie55_index_select_aot(*, max_rows, max_context):
    if not 1 <= max_rows <= 4096 or not 1 <= max_context <= 1048576:
        raise ValueError("unsupported selector capacity")
    launch = _Select()
    return _compile(launch,"index_select",(
        _op("query",BF,"[rows,64,128]"),_op("weights",FP,"[rows,64]"),_op("cache",U,"[pool_tokens,132]"),
        _op("positions",I,"[rows]"),_op("sequence_ids",I,"[rows]"),_op("pages",I,"[sequences,table_stride]"),
        _op("logits",FP,f"[rows,{SELECT_CHUNK}]","scratch"),_op("prefix",I,"[rows]","scratch"),
        _op("values",FP,"[rows,2048]","scratch"),_op("indices",I,"[rows,2048]","scratch"),
        _op("values_alt",FP,"[rows,2048]","scratch"),_op("indices_alt",I,"[rows,2048]","scratch"),
        _op("selected",I,"[rows,2176]","out"),_op("lengths",I,"[rows]","out")),
        geometry={"heads":64,"page_rows":PAGE,"topk":TOPK,"window":WINDOW,"union":UNION,
                  "max_rows":max_rows,"max_context":max_context,"smem_candidates":launch.candidates,
                  "score_chunk":SELECT_CHUNK,"deterministic":True,"carry_banks":2},
        key=("chunk_fold_v1",max_rows,max_context,SELECT_CHUNK,launch.candidates),
        scalars=("rows","width","table_stride"),
        scratch={"logits":lambda rows:max_rows*SELECT_CHUNK*4,"prefix":lambda rows:max_rows*4,
                 "values":lambda rows:max_rows*TOPK*4,"indices":lambda rows:max_rows*TOPK*4,
                 "values_alt":lambda rows:max_rows*TOPK*4,"indices_alt":lambda rows:max_rows*TOPK*4})


def compile_ernie55_mla_attention_aot(*, kind):
    kind = canonical_mla_kv_cache(kind)
    layout, dtype, shape = _cache_kind(kind)
    return _compile(_Attention(layout),"mla_attention_"+mla_kv_cache_tag(layout),(
        _op("query",BF,"[rows,64,576]"),_op("cache",dtype,shape),
        _op("selected",I,"[rows,2176]"),_op("lengths",I,"[rows]"),_op("sink",BF,"[64]"),
        _op("latent",BF,"[rows,64,512]","out"),_op("lse",FP,"[rows,64]","out")),
        geometry={"heads":64,"latent":512,"rope":64,"union":UNION,"scale":256**-0.5,
                  "record_bytes":layout.record_bytes,"kv_cache":kind},key=(kind,))


def compile_ernie55_mla_uv_aot():
    return _compile(_UV(),"mla_uv",(_op("latent",BF,"[rows,64,512]"),_op("w_uv",BF,"[64,256,512]"),
        _op("out",BF,"[rows,64,256]","out")),geometry={"heads":64,"latent":512,"value":256})


def compile_ernie55_hca_query_aot(*, heads):
    if heads not in (32,64):
        raise ValueError("HCA heads must be 32 or 64")
    return _compile(_HcaQuery(heads),f"hca_query_h{heads}",(
        _op("raw",BF,f"[rows,{heads},512]"),_op("positions",I,"[rows]"),
        _op("phase",FP,"[positions,64]"),_op("query",BF,f"[rows,{heads},512]","out")),
        geometry={"heads":heads,"dim":512,"eps":EPS,"rope":64},key=(heads,))


class _IndexProject:
    """Three independent checkpoint-native BF16 projections, no packed weights."""
    def __init__(self):
        self.iq = BatchedBf16Gemm(n=8192, k=1024, batch=1, a_row=1024, a_batch=1024,
                                  o_row=8192, o_batch=8192)
        self.ik = BatchedBf16Gemm(n=128, k=4096, batch=1, a_row=4096, a_batch=4096,
                                  o_row=128, o_batch=128)
        self.iw = BatchedBf16Gemm(n=64, k=4096, batch=1, a_row=4096, a_batch=4096,
                                  o_row=64, o_batch=64, tile_n=64)

    @cute.jit
    def __call__(self, x: cute.Pointer, q_c: cute.Pointer, w_iq: cute.Pointer,
                 w_ik: cute.Pointer, w_iw: cute.Pointer, iq: cute.Pointer,
                 ik: cute.Pointer, iw: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.iq(q_c, w_iq, iq, rows, stream)
        self.ik(x, w_ik, ik, rows, stream)
        self.iw(x, w_iw, iw, rows, stream)


def compile_ernie55_index_project_aot():
    return _compile(_IndexProject(),"index_project",(
        _op("x",BF,"[rows,4096]"),_op("q_c",BF,"[rows,1024]"),
        _op("w_iq",BF,"[8192,1024]"),_op("w_ik",BF,"[128,4096]"),_op("w_iw",BF,"[64,4096]"),
        _op("iq",BF,"[rows,64,128]","out"),_op("ik",BF,"[rows,128]","out"),
        _op("iw",BF,"[rows,64]","out")),geometry={"heads":64,"head_dim":128,"hidden":4096,"q_rank":1024})


def compile_ernie55_mla_phase_aot():
    """Plain target MLA/DSA 8e6 table (same frequencies, different pair layouts)."""
    from .ernie55_output import _Phase
    return _compile(_Phase(True),"mla_phase",(_op("phase",FP,"[positions,64]","out"),),
        scalars=("positions",),geometry={"theta":8000000,"rope":64,"mode":"plain"})
