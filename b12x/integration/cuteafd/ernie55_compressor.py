"""ERNIE-5.5 HCA writers for independent BF16 (including EXL3 output) projections.

SWA slots name 584-byte records, compressed slots name rows in two-record
1728-byte pages. The caller supplies distinct physical destinations for rows
that are simultaneously live (including uncommitted verify and prefill rows).

Each span is a contiguous run of absolute positions for one state slot. Its
row metadata is [position, state_slot, first_input_row, end_input_row,
compressed_slot]. A negative state slot masks padding. A state slot appears in
at most one span per call. Emit completed groups before committing any rows.
The pool reads the committed prefix from pending state and the new suffix from
the projections. Commit only the accepted span (end is exclusive). A verify
launch uses private record destinations until acceptance. Snapshots copy both
pending planes plus the caller's ring, positions and compressed page ownership.
"""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64

from b12x._lib.intrinsics import div_full_f32, fmax_f32, rsqrt_approx_ftz_f32
from b12x.attention.dsv4_compressor._cute import (
    DSV4CompressorPool, _exp, _storage, _warp_sum, main_page_bytes,
)
from b12x.attention.dsv4_producer._cute import _fma_rn, rope_pair

from ._common import Operand, Scalar, compile_program


_WIDTH = 512
_RATIO = 128
_STATE_ROWS = 256
_COMPRESSED_PAGE_BYTES = main_page_bytes(_RATIO)
_SWA_RECORD_BYTES = 584


class _RecordWriter(DSV4CompressorPool):
    """Use the checkpoint's DSV4 NoPE/PE packing primitive for both layouts."""

    def __init__(self, *, compressed):
        super().__init__(ratio=_RATIO, index=False, mode="continuation", eps=1e-6)
        if not compressed:
            self.page_rows = 1
            self.page_bytes = _SWA_RECORD_BYTES

    @cute.jit
    def _write(self, values: cute.Tensor, norm: cute.Pointer, phase: cute.Pointer,
               records: cute.Pointer, slot: Int64, position: Int32, tid: Int32):
        smem = utils.SmemAllocator()
        sums = smem.allocate(_storage(4)).sums.get_tensor(cute.make_layout((4,)))
        square = Float32(0)
        for d in cutlass.range_constexpr(4):
            square = _fma_rn(values[d], values[d], square)
        total = _warp_sum(square)
        if tid % 32 == 0:
            sums[tid // 32] = total
        cute.arch.sync_threads()
        total = sums[0] + sums[1] + sums[2] + sums[3]
        inv = rsqrt_approx_ftz_f32(total * Float32(1.0 / _WIDTH) + Float32(self.eps))
        for d in cutlass.range_constexpr(4):
            values[d] = values[d] * inv * Float32(norm[4 * tid + d])
        if tid >= 112:
            for p in cutlass.range_constexpr(2):
                pair = Int64(position) * 64 + Int64((tid - 112) * 2 + p)
                a, b = rope_pair(values[2 * p], values[2 * p + 1],
                                 Float32(phase[pair]), Float32(phase[pair + 32]))
                values[2 * p] = a
                values[2 * p + 1] = b
        page = slot // Int64(self.page_rows)
        self._store_main(values, tid, Int64(records.toint()) + page * Int64(self.page_bytes),
                         slot % Int64(self.page_rows))


class _SwaWriter(_RecordWriter):
    @cute.jit
    def __call__(self, kv: cute.Pointer, norm: cute.Pointer, phase: cute.Pointer,
                 positions: cute.Pointer, slots: cute.Pointer, records: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.write(kv, norm, phase, positions, slots, records).launch(
            grid=(rows, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def write(self, kv: cute.Pointer, norm: cute.Pointer, phase: cute.Pointer,
              positions: cute.Pointer, slots: cute.Pointer, records: cute.Pointer):
        row = Int64(cute.arch.block_idx()[0])
        tid = Int32(cute.arch.thread_idx()[0])
        slot = Int64(slots[row])
        if slot >= 0:
            values = cute.make_rmem_tensor((4,), Float32)
            for d in cutlass.range_constexpr(4):
                values[d] = Float32(kv[row * _WIDTH + 4 * tid + d])
            self._write(values, norm, phase, records, slot, Int32(positions[row]), tid)


class _CompressorPool(_RecordWriter):
    @cute.jit
    def __call__(self, kv: cute.Pointer, gate: cute.Pointer, ape: cute.Pointer,
                 norm: cute.Pointer, phase: cute.Pointer, meta: cute.Pointer,
                 kv_state: cute.Pointer, score_state: cute.Pointer, records: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.pool(kv, gate, ape, norm, phase, meta, kv_state, score_state, records).launch(
            grid=(rows, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def pool(self, kv: cute.Pointer, gate: cute.Pointer, ape: cute.Pointer,
             norm: cute.Pointer, phase: cute.Pointer, meta: cute.Pointer,
             kv_state: cute.Pointer, score_state: cute.Pointer, records: cute.Pointer):
        row = Int64(cute.arch.block_idx()[0])
        tid = Int32(cute.arch.thread_idx()[0])
        pos = Int32(meta[5 * row])
        state = Int64(meta[5 * row + 1])
        slot = Int64(meta[5 * row + 4])
        if (state >= 0) & (slot >= 0) & (pos % _RATIO == _RATIO - 1):
            first = Int64(meta[5 * row + 2])
            start = pos - (_RATIO - 1)
            # Online FP32 softmax across the 128 source tokens, independent
            # for each dimension. Every route visits keys in the same order.
            values = cute.make_rmem_tensor((4,), Float32)
            for d in cutlass.range_constexpr(4):
                col = 4 * tid + d
                maximum = Float32(float("-inf"))
                numerator = Float32(0)
                denominator = Float32(0)
                for lane in cutlass.range(_RATIO, unroll=1):
                    input_row = row - (_RATIO - 1) + lane
                    score = Float32(0)
                    value = Float32(0)
                    if input_row >= first:
                        index = input_row * _WIDTH + col
                        score = Float32(gate[index]) + Float32(ape[lane * _WIDTH + col])
                        value = Float32(kv[index])
                    else:
                        index = (state * _STATE_ROWS + (start + lane) % _STATE_ROWS) * _WIDTH + col
                        score = Float32(score_state[index])
                        value = Float32(kv_state[index])
                    peak = fmax_f32(maximum, score)
                    previous = _exp(maximum - peak)
                    weight = _exp(score - peak)
                    numerator = _fma_rn(value, weight, previous * numerator)
                    denominator = _fma_rn(denominator, previous, weight)
                    maximum = peak
                values[d] = div_full_f32(numerator, denominator)
            self._write(values, norm, phase, records, slot, start, tid)


class _CompressorCommit:
    @cute.jit
    def __call__(self, kv: cute.Pointer, gate: cute.Pointer, ape: cute.Pointer,
                 meta: cute.Pointer, kv_state: cute.Pointer, score_state: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.commit(kv, gate, ape, meta, kv_state, score_state).launch(
            grid=(rows, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def commit(self, kv: cute.Pointer, gate: cute.Pointer, ape: cute.Pointer,
               meta: cute.Pointer, kv_state: cute.Pointer, score_state: cute.Pointer):
        row = Int64(cute.arch.block_idx()[0])
        tid = Int32(cute.arch.thread_idx()[0])
        state = Int64(meta[5 * row + 1])
        end = Int64(meta[5 * row + 3])
        # Only the last writer to each circular row survives. This also
        # suppresses rejected rows when a verify span is partially accepted.
        if (state >= 0) & (row < end) & (row + _STATE_ROWS >= end):
            pos = Int32(meta[5 * row])
            for d in cutlass.range_constexpr(4):
                col = 4 * tid + d
                dst = (state * _STATE_ROWS + (pos % _STATE_ROWS)) * _WIDTH + col
                src = row * _WIDTH + col
                kv_state[dst] = Float32(kv[src])
                score_state[dst] = Float32(gate[src]) + Float32(ape[(pos % _RATIO) * _WIDTH + col])


def _projection(name):
    return Operand(name, torch.bfloat16, "[rows,512]")


def _state(name, role):
    return Operand(name, torch.float32, "[S,256,512]", role)


_APE = Operand("ape", torch.float32, "[128,512]")
_NORM = Operand("norm", torch.bfloat16, "[512]")
_PHASE = Operand("phase", torch.float32, "[P,64]")
_META = Operand("meta", torch.int32, "[rows,5]", align=4)


def _compile(launch, name, operands):
    return compile_program(launch, name="ernie55_" + name, operands=operands,
                           scalars=(Scalar("rows"),), key=(_WIDTH, _RATIO),
                           geometry={"width": _WIDTH, "ratio": _RATIO}, doc=__doc__)


def compile_ernie55_swa_write_aot():
    return _compile(_SwaWriter(compressed=False), "swa_write", (
        _projection("kv"), _NORM, _PHASE, Operand("positions", torch.int32, "[rows]", align=4),
        Operand("slots", torch.int32, "[rows]", align=4),
        Operand("records", torch.uint8, "[slots,584]", "inout", align=4)))


def compile_ernie55_compressor_pool_aot():
    return _compile(_CompressorPool(compressed=True), "compressor_pool", (
        _projection("kv"), _projection("gate"), _APE, _NORM, _PHASE, _META,
        _state("kv_state", "in"), _state("score_state", "in"),
        Operand("records", torch.uint8, f"[pages,{_COMPRESSED_PAGE_BYTES}]", "inout", align=4)))


def compile_ernie55_compressor_commit_aot():
    return _compile(_CompressorCommit(), "compressor_commit", (
        _projection("kv"), _projection("gate"), _APE, _META,
        _state("kv_state", "inout"), _state("score_state", "inout")))
