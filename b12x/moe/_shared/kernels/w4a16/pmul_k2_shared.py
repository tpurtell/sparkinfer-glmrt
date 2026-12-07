"""Kimi K2 shared-expert projection using native packed cyclic PMUL1x-F16 tiles."""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from b12x._lib.intrinsics import f16_mma_m16n8k16_f32, ld_global_nc_u32
from b12x._lib.live_rows import load_live_rows
from b12x.integration.cuteafd.pmul_contract import PMUL_SCALE
from b12x.moe._shared.kernels.w4a16.exlr8_grouped import fma_rn_f32
from b12x.moe._shared.kernels.w4a8_trellis_decode import _w4a8_had128_quad


@dsl_user_op
def _decode_pair(state: Uint32, *, loc=None, ip=None) -> Uint32:
    """Two exactly representable F16 centered byte sums for one L20 state."""
    bits = llvm.inline_asm(
        T.i32(), [state.ir_value(loc=loc, ip=ip)],
        """{
        .reg .b32 a,b,even,odd,lo,hi,h,bias;
        mul.lo.u32 a, $1, 0x13755ec1;
        mul.lo.u32 b, $1, 0xf8d9b559;
        prmt.b32 even, a, b, 0x7610;
        prmt.b32 odd, a, b, 0x5432;
        dp4a.u32.u32 lo, even, 0x01010101, 0x6400;
        dp4a.u32.u32 hi, odd, 0x01010101, 0x6400;
        prmt.b32 h, lo, hi, 0x5410;
        mov.b32 bias, 0xe5fee5fe;
        add.rn.f16x2 $0, h, bias;
        }""", "=r,r", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    return Uint32(bits)


@cute.jit
def _fragment(packed: Int64, tile: Int32, lane: Int32):
    # Four successive K2 states per lane. The first half-word uses the
    # preceding cyclic word, including word 15 at the tile's wrap boundary.
    pos = lane >> Int32(1)
    address = packed + tile.to(Int64) * Int64(64)
    word = ld_global_nc_u32(address + pos.to(Int64) * Int64(4))
    prev = ld_global_nc_u32(address + ((pos - Int32(1)) & Int32(15)).to(Int64) * Int64(4))
    ring = word
    if (lane & Int32(1)) == Int32(0):
        ring = (prev << Uint32(16)) | (word >> Uint32(16))
    mask = Uint32(0xfffff)
    return (_decode_pair((ring >> Uint32(12)) & mask), _decode_pair((ring >> Uint32(8)) & mask),
            _decode_pair((ring >> Uint32(4)) & mask), _decode_pair(ring & mask))


@cute.jit
def _array(pointer: cute.Pointer):
    return cute.make_tensor(pointer, cute.make_layout(1, stride=1))


class K2SharedKernel:
    def __init__(self, spec):
        self.k, self.n = spec.shape
        self.down = spec.down
        self.ingress = spec.stage == "ingress"
        self.live = spec.live

    @cute.kernel
    def transform(self, x: cute.Pointer, factor: cute.Pointer, signs: cute.Pointer, y: cute.Pointer,
                  rows: Int32, live_rows_ptr):
        tx, _, _ = cute.arch.thread_idx()
        block, row, _ = cute.arch.block_idx()
        width = self.k if self.ingress else self.n
        col = block * Int32(128) + tx * Int32(4)
        active = load_live_rows(rows, live_rows_ptr)
        if row < active:
            src, fac, dst = _array(x), _array(factor), _array(y)
            inp = cute.make_rmem_tensor((4,), Float32)
            for i in cutlass.range_constexpr(4):
                inp[i] = src[row * width + col + i].to(Float32)
                if cutlass.const_expr(self.ingress):
                    inp[i] = inp[i] * fac[col + i].to(Float32)
            a, b, c, d = _w4a8_had128_quad(inp[0], inp[1], inp[2], inp[3], tx)
            out = (a, b, c, d)
            for i in cutlass.range_constexpr(4):
                val = out[i]
                if cutlass.const_expr(not self.ingress):
                    if cutlass.const_expr(self.down):
                        val = val * (Float32(PMUL_SCALE) * fac[block].to(Float32))
                        val = val * _array(signs)[col + i].to(Float32)
                    else:
                        val = val * fac[col + i].to(Float32)
                dst[row * width + col + i] = val.to(dst.element_type)

    @cute.kernel
    def matmul(self, rot: cute.Pointer, packed: cute.Pointer, su: cute.Pointer, partial: cute.Pointer,
               rows: Int32, live_rows_ptr):
        tx, _, _ = cute.arch.thread_idx()
        tile_group, mt, _ = cute.arch.block_idx()
        lane = tx & Int32(31)
        nt = tile_group * Int32(4) + (tx >> Int32(5))
        active = load_live_rows(rows, live_rows_ptr)
        if mt * Int32(16) < active:
            rp = mt * Int32(16) + (lane >> Int32(2))
            a_addr = Int64(rot.toint()) + (rp * self.k + (lane & Int32(3)) * Int32(2)).to(Int64) * Int64(2)
            weight_addr = Int64(packed.toint())
            total = cute.make_rmem_tensor((2, 4), Float32)
            total.fill(Float32(0))
            # For full down evaluate the two identical 3072-wide rank partials
            # and add them in FP32, matching TP2 reduction order exactly.
            parts = 2 if self.down and self.k == 6144 else 1
            blocks = self.k // (parts * 128)
            for part in cutlass.range_constexpr(parts):
                acc = cute.make_rmem_tensor((2, 4), Float32)
                acc.fill(Float32(0))
                for block in range(blocks):
                    kb = Int32(part * blocks) + block
                    sub = cute.make_rmem_tensor((2, 4), Float32)
                    for n in cutlass.range_constexpr(2):
                        for v in cutlass.range_constexpr(4):
                            if cutlass.const_expr(self.down):
                                sub[n,v] = acc[n,v]
                            else:
                                sub[n,v] = Float32(0)
                    for step in cutlass.range_constexpr(8):
                        kt = kb * Int32(8) + Int32(step)
                        if cutlass.const_expr(self.down):
                            tid = kb * Int32((self.n//16)*8) + (nt >> Int32(3))*Int32(64) + Int32(step*8) + (nt & Int32(7))
                        else:
                            tid = (nt >> Int32(3))*Int32((self.k//16)*8) + kt*Int32(8) + (nt & Int32(7))
                        b0,b1,b2,b3 = _fragment(weight_addr,tid,lane)
                        adr = a_addr + kt.to(Int64)*Int64(32)
                        a0,a1,a2,a3 = Uint32(0),Uint32(0),Uint32(0),Uint32(0)
                        if rp < active:
                            a0 = ld_global_nc_u32(adr)
                            a2 = ld_global_nc_u32(adr + Int64(16))
                        if rp + Int32(8) < active:
                            a1 = ld_global_nc_u32(adr + Int64(16*self.k))
                            a3 = ld_global_nc_u32(adr + Int64(16*self.k+16))
                        for half in cutlass.range_constexpr(2):
                            b_lo,b_hi = (b0,b1) if half==0 else (b2,b3)
                            d0,d1,d2,d3 = f16_mma_m16n8k16_f32(sub[half,0],sub[half,1],sub[half,2],sub[half,3],
                                                                a0,a1,a2,a3,b_lo,b_hi)
                            sub[half,0],sub[half,1],sub[half,2],sub[half,3]=d0,d1,d2,d3
                    scale = Float32(1)
                    if cutlass.const_expr(not self.down):
                        scale = Float32(PMUL_SCALE) * _array(su)[kb].to(Float32)
                    for n in cutlass.range_constexpr(2):
                        for v in cutlass.range_constexpr(4):
                            if cutlass.const_expr(self.down):
                                acc[n,v] = sub[n,v]
                            else:
                                acc[n,v] = fma_rn_f32(sub[n,v],scale,acc[n,v])
                for n in cutlass.range_constexpr(2):
                    for v in cutlass.range_constexpr(4):
                        if cutlass.const_expr(part==0):
                            total[n,v] = acc[n,v]
                        else:
                            total[n,v] = total[n,v] + acc[n,v]
            for n in cutlass.range_constexpr(2):
                for v in cutlass.range_constexpr(4):
                    rr = rp + Int32((v//2)*8)
                    cc = nt*Int32(16) + Int32(n*8+v%2) + (lane & Int32(3))*Int32(2)
                    if rr < active:
                        _array(partial)[rr*self.n+cc] = total[n,v]

    @cute.jit
    def launch_transform(self, x, factor, signs, y, rows, stream, live_rows_ptr=None):
        width = self.k if self.ingress else self.n
        self.transform(x,factor,signs,y,rows,live_rows_ptr).launch(grid=(width//128,rows,1),block=(32,1,1),stream=stream)

    @cute.jit
    def launch_core(self, rot, packed, su, partial, rows, stream, live_rows_ptr=None):
        self.matmul(rot,packed,su,partial,rows,live_rows_ptr).launch(grid=(self.n//64,(rows+15)//16,1),block=(128,1,1),stream=stream)
