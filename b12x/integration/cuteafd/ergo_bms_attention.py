"""Private TP1 Ergo full-history reader. No serving or live-row registration."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64

from b12x.attention._shared.gqa_int_cache import integer_bms_channels
from b12x.attention._shared.kv_int_quant import KV_INT_LAYOUT_VERSION
from ._common import Operand, Scalar, compile_program
from ._mimo_kernels import MimoGqaAttention
from .ergo_bms_seal import _FORMATS
from .gqa_bms_seal import _bms_geometry_dict
from .pointwise import _view


class _ErgoFullReader(MimoGqaAttention):
    staged_open_page = True

    def __init__(self, fmt):
        if fmt not in _FORMATS:
            raise ValueError("Ergo full BMS reader requires i4m or i8:i4m")
        super().__init__(heads=64, kv_heads=8, head=128, v_head=128, tokens=1,
                         window=0, paged=True, direct=True, sink=False,
                         softmax_scale=128**-0.5, kv_int=fmt)
        if not self.smem_int_pipe or self.tile_n != 64 or self.threads != 128:
            raise ValueError("Ergo P1 requires a single 64-key integer tile per page")
        # Use the all-warp V widen with its CTA barrier before replacing V.
        self.pipe_v_in_qk_warps = False
        self.channels = integer_bms_channels(self.int_layout)

    @cute.jit
    def _open_page(self, staging: cute.Pointer, slots: cute.Pointer, launch: cute.Pointer,
                   row: Int64, pos: Int64):
        slot = Int64(_view(slots)[row])
        # Both pointers are layer-local. The writer interleaves 16 full
        # layers per persistent slot. Packed rows contain one layer only.
        address = Int64(staging.toint()) + slot * Int64(16 * 64 * self.channels * 2)
        if slot < Int64(0):
            first = row - pos % Int64(64)
            address = Int64(launch.toint()) + first * Int64(self.channels * 2)
        return address

    @cute.jit
    def _replace_open(self, dst: cute.Tensor, address: Int64, head: Int32, thread: Int32,
                      pos: Int64, has_next, is_k: cutlass.Constexpr):
        # Direct, causal, one split. The final tile is the query's own page
        # even for offset 63 or a prefill page already sealed for later queries.
        if not has_next:
            src = cute.make_tensor(cute.make_ptr(BFloat16, address, cute.AddressSpace.gmem,
                                                 assumed_align=16),
                                   cute.make_layout((64 * self.channels,)))
            plane = 0 if is_k else self.channels - 1024
            for token in cutlass.range(64, unroll=1):
                if Int64(token) <= pos % Int64(64):
                    at = Int32(token) * Int32(self.channels) + Int32(plane) + head * Int32(128)
                    dst[token, thread] = src[at + thread]
            cute.arch.sync_threads()


class _Paged:
    def __init__(self, attention):
        self.attn = attention

    @cute.jit
    def __call__(self, q: cute.Pointer, kv: cute.Pointer, positions: cute.Pointer, page_table: cute.Pointer,
                 out: cute.Pointer, staging: cute.Pointer, staging_slots: cute.Pointer,
                 launch_rows: cute.Pointer, rows: Int32, table_stride: Int32, stream: cuda.CUstream):
        if rows > Int32(0):
            unused = cute.recast_ptr(out, dtype=Float32)
            self.attn(q, kv, staging, positions, page_table, launch_rows, staging_slots, q, out,
                      unused, unused, rows, table_stride, Int32(1), stream)


def _validate(scalars):
    if any(type(n) is not int or not 1 <= n < 2**31 for n in scalars):
        raise ValueError("Ergo reader requires positive rows and per-row table stride")


def compile_ergo_bms_attention_aot(*, kv_cache: str):
    reader = _ErgoFullReader(kv_cache)
    channels = reader.channels
    layout = reader.int_layout
    geo = _bms_geometry_dict(layout, reader.page_layout, channels, kv_cache, "attention")
    geo.update(kind="full", heads=64, head_dim=128, window=0, kv_group=64,
               kv_layout_version=KV_INT_LAYOUT_VERSION, k_format=layout.k_fmt, v_format=layout.v_fmt,
               rows_per_cta=1, staging_slot_stride=16 * 64 * channels, launch_rows_stride=channels)
    return compile_program(
        _Paged(reader), name="ergo_attention_gqa_h64_full_" + kv_cache.replace(":", "_"),
        operands=(Operand("q", torch.bfloat16, "[rows,64,128]"),
                  Operand("kv", torch.uint8, f"[pages,{reader.page_stride_bytes}]"),
                  Operand("positions", torch.int64, "[rows]", align=8),
                  Operand("page_table", torch.int32, "[rows,table_stride]", align=4),
                  Operand("out", torch.bfloat16, "[rows,64,128]", "out"),
                  Operand("staging", torch.bfloat16, f"[staging_slots,64,{channels}]"),
                  Operand("staging_slots", torch.int32, "[rows]", align=4),
                  Operand("launch_rows", torch.bfloat16, f"[rows,{channels}]")),
        scalars=(Scalar("rows"), Scalar("table_stride")),
        key=reader.key() + ("ergo_staged_open_v1",), geometry=geo, validate_scalars=_validate)
