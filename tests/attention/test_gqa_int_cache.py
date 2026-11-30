"""Exercise K3's reusable fused-ingress/egress helpers at every supported D."""
from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import pytest
import torch
from cutlass import Float32, Int32, Int64

from ..conftest import require_b12x
from .test_kv_int_quant import _make_adversarial_groups

from b12x._lib.intrinsics import st_global_v4_u32
from b12x.attention._shared.gqa_int_cache import (
    integer_record_layout, load_int_head8, store_int_head_strided32, zero_record_pad,
)
from b12x.attention._shared.kv_int_quant import pack_gqa_record_torch, unpack_gqa_record_torch
from b12x.integration.cuteafd._common import Operand, Scalar, compile_program


@pytest.mark.parametrize("dim", (64, 128, 192, 256))
@pytest.mark.parametrize("fmt", ("i8", "i8:i4", "i4"))
def test_fused_head_helpers_match_frozen_k1(dim, fmt):
    device = require_b12x()
    heads, rows = 3, 7
    layout = integer_record_layout(heads, dim, dim, fmt)

    class RoundTrip:
        @cute.jit
        def __call__(self, k: cute.Pointer, v: cute.Pointer, slots: cute.Pointer,
                     cache: cute.Pointer, ko: cute.Pointer, vo: cute.Pointer,
                     live: Int32, stream: cuda.CUstream):
            self.pack(k, v, slots, cache, live).launch(grid=(live, heads, 1), block=(32, 1, 1), stream=stream)
            self.unpack(cache, slots, ko, vo, live).launch(grid=(live, heads, 1), block=(dim // 8, 1, 1),
                                                          stream=stream)

        @cute.kernel
        def pack(self, k: cute.Pointer, v: cute.Pointer, slots: cute.Pointer,
                 cache: cute.Pointer, live: Int32):
            row, head, _ = cute.arch.block_idx()
            lane = Int32(cute.arch.thread_idx()[0])
            slot = Int64(slots[Int64(row)])
            if slot >= Int64(0):
                record = Int64(cache.toint()) + slot * Int64(layout.record_bytes)
                base = (Int64(row) * Int64(heads) + Int64(head)) * Int64(dim)
                vals = cute.make_rmem_tensor(cute.make_layout((dim // 32,)), Float32)
                for plane in cutlass.range_constexpr(2):
                    src = k if plane == 0 else v
                    for j in cutlass.range_constexpr(dim // 32):
                        vals[j] = Float32(src[base + Int64(lane) + Int64(32*j)])
                    store_int_head_strided32(vals, record, Int32(head), lane, layout, plane == 0)
                if head == 0:
                    zero_record_pad(record, lane, layout)

        @cute.kernel
        def unpack(self, cache: cute.Pointer, slots: cute.Pointer, ko: cute.Pointer,
                   vo: cute.Pointer, live: Int32):
            row, head, _ = cute.arch.block_idx()
            d = Int32(cute.arch.thread_idx()[0]) * Int32(8)
            slot = Int64(slots[Int64(row)])
            record = cutlass.select_(slot >= Int64(0),
                Int64(cache.toint()) + slot * Int64(layout.record_bytes), Int64(-1))
            for plane in cutlass.range_constexpr(2):
                a, b, c, e = load_int_head8(record, Int32(head), d, layout, plane == 0)
                out = ko if plane == 0 else vo
                at = ((Int64(row) * Int64(heads) + Int64(head)) * Int64(dim) + Int64(d)) * Int64(2)
                st_global_v4_u32(Int64(out.toint()) + at, a, b, c, e)

    bf = torch.bfloat16
    op = compile_program(RoundTrip(), name="k3_fused_head_roundtrip", key=(layout, rows),
                         operands=(Operand("k", bf, "k"), Operand("v", bf, "v"),
                                   Operand("slots", torch.int64, "slots", align=8),
                                   Operand("cache", torch.uint8, "cache", "inout"),
                                   Operand("ko", bf, "ko", "out"), Operand("vo", bf, "vo", "out")),
                         scalars=(Scalar("live"),))
    k = _make_adversarial_groups(device, rows*heads*(dim//64)).reshape(rows, heads, dim).contiguous()
    v = _make_adversarial_groups(device, rows*heads*(dim//64)).flip(0).reshape(rows, heads, dim).contiguous()
    expected = pack_gqa_record_torch(k, v, layout)
    ek, ev = unpack_gqa_record_torch(expected, layout)
    page_size = 64
    high = (1 << 31) // (page_size * layout.record_bytes) + 2
    slots = torch.arange(rows, device=device, dtype=torch.int64) + high * page_size
    slots[2] = -1
    pool = torch.empty(((high+1)*page_size, layout.record_bytes), device=device, dtype=torch.uint8)
    tail = pool[high*page_size:high*page_size+rows]
    pool[0].fill_(0x5A)
    tail.fill_(0xA5)
    ko, vo = torch.empty_like(k), torch.empty_like(v)
    op.launch(k, v, slots, pool, ko, vo, scalars=(rows,))
    torch.cuda.synchronize()
    live = slots >= 0
    assert torch.equal(tail[live], expected[live])
    assert (tail[~live] == 0xA5).all()
    assert (pool[0] == 0x5A).all()
    assert torch.equal(ko[live].view(torch.uint16), ek[live].view(torch.uint16))
    assert torch.equal(vo[live].view(torch.uint16), ev[live].view(torch.uint16))
    assert (ko[~live] == 0).all() and (vo[~live] == 0).all()
