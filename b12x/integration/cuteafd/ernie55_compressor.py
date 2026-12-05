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

from b12x._lib.intrinsics import (
    div_full_f32,
    fmax_f32,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_shared_v4_f32,
    rsqrt_approx_ftz_f32,
    shared_ptr_to_u32,
    st_global_v4_f32,
    st_shared_v4_f32,
    u32_as_f32,
)
from b12x.attention.dsv4_compressor._cute import (
    DSV4CompressorPool, _exp, _storage, _warp_sum, main_page_bytes,
)
from b12x.attention.dsv4_producer._cute import _fma_rn, rope_pair
from b12x.gemm.bf16_gemv._skinny import _bf16_hi, _bf16_lo

from ._common import Operand, Scalar, compile_program
from ._live_rows import exit_thread, load_live_rows, with_live_rows


def _validate_live_rows(live_rows: object) -> bool:
    if not isinstance(live_rows, bool):
        raise ValueError(f"live_rows must be a bool, got {type(live_rows).__name__}")
    return live_rows


_WIDTH = 512
_RATIO = 128
_STATE_ROWS = 256
_COMPRESSED_PAGE_BYTES = main_page_bytes(_RATIO)
_SWA_RECORD_BYTES = 584


def _pool_storage(groups: int):
    class Storage:
        pass

    slots = max(groups - 1, 1) * _WIDTH
    Storage.__annotations__ = {
        "sm_peak": cute.struct.Align[cute.struct.MemRange[Float32, slots], 16],
        "sm_num": cute.struct.Align[cute.struct.MemRange[Float32, slots], 16],
        "sm_den": cute.struct.Align[cute.struct.MemRange[Float32, slots], 16],
        "sums": cute.struct.Align[cute.struct.MemRange[Float32, 4], 16],
    }
    return cute.struct(Storage)


class _RecordWriter(DSV4CompressorPool):
    """Use the checkpoint's DSV4 NoPE/PE packing primitive for both layouts."""

    def __init__(self, *, compressed):
        super().__init__(ratio=_RATIO, index=False, mode="continuation", eps=1e-6)
        if not compressed:
            self.page_rows = 1
            self.page_bytes = _SWA_RECORD_BYTES

    @cute.jit
    def _write_with_sums(self, values: cute.Tensor, norm: cute.Pointer, phase: cute.Pointer,
                         records: cute.Pointer, slot: Int64, position: Int32, tid: Int32,
                         sums: cute.Tensor):
        square = Float32(0)
        for d in cutlass.range_constexpr(4):
            square = _fma_rn(values[d], values[d], square)
        total = _warp_sum(square)
        if tid % Int32(32) == Int32(0):
            sums[tid // Int32(32)] = total
        cute.arch.barrier(barrier_id=2, number_of_threads=128)
        total = sums[0] + sums[1] + sums[2] + sums[3]
        inv = rsqrt_approx_ftz_f32(total * Float32(1.0 / _WIDTH) + Float32(self.eps))
        nw0, nw1 = ld_global_nc_v2_u32(Int64(norm.toint()) + Int64(tid) * Int64(8))
        values[0] = values[0] * inv * _bf16_lo(nw0)
        values[1] = values[1] * inv * _bf16_hi(nw0)
        values[2] = values[2] * inv * _bf16_lo(nw1)
        values[3] = values[3] * inv * _bf16_hi(nw1)
        if tid >= Int32(112):
            for p in cutlass.range_constexpr(2):
                pair = Int64(position) * 64 + Int64((tid - Int32(112)) * Int32(2) + p)
                a, b = rope_pair(values[2 * p], values[2 * p + 1],
                                 Float32(phase[pair]), Float32(phase[pair + 32]))
                values[2 * p] = a
                values[2 * p + 1] = b
        page = slot // Int64(self.page_rows)
        self._store_main(values, tid, Int64(records.toint()) + page * Int64(self.page_bytes),
                         slot % Int64(self.page_rows))

    @cute.jit
    def _write(self, values: cute.Tensor, norm: cute.Pointer, phase: cute.Pointer,
               records: cute.Pointer, slot: Int64, position: Int32, tid: Int32):
        smem = utils.SmemAllocator()
        sums = smem.allocate(_storage(4)).sums.get_tensor(cute.make_layout((4,)))
        self._write_with_sums(values, norm, phase, records, slot, position, tid, sums)


class _SwaWriter(_RecordWriter):
    @cute.jit
    def _launch(self, kv: cute.Pointer, norm: cute.Pointer, phase: cute.Pointer,
                positions: cute.Pointer, slots: cute.Pointer, records: cute.Pointer,
                rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.write(kv, norm, phase, positions, slots, records).launch(
                grid=(rows, 1, 1), block=(128, 1, 1), stream=stream)
        else:
            self.write(kv, norm, phase, positions, slots, records, rows, live_rows_ptr).launch(
                grid=(rows, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, kv: cute.Pointer, norm: cute.Pointer, phase: cute.Pointer,
                 positions: cute.Pointer, slots: cute.Pointer, records: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.write(kv, norm, phase, positions, slots, records).launch(
            grid=(rows, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def write(self, kv: cute.Pointer, norm: cute.Pointer, phase: cute.Pointer,
              positions: cute.Pointer, slots: cute.Pointer, records: cute.Pointer,
              rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        tid = Int32(cute.arch.thread_idx()[0])
        slot = Int64(slots[row])
        if slot >= Int64(0):
            values = cute.make_rmem_tensor((4,), Float32)
            w0, w1 = ld_global_nc_v2_u32(Int64(kv.toint()) + (row * Int64(_WIDTH) + Int64(4) * Int64(tid)) * Int64(2))
            values[0] = _bf16_lo(w0)
            values[1] = _bf16_hi(w0)
            values[2] = _bf16_lo(w1)
            values[3] = _bf16_hi(w1)
            self._write(values, norm, phase, records, slot, Int32(positions[row]), tid)


class _SwaWriterLive:
    def __init__(self, inner: _SwaWriter):
        self.inner = inner

    @cute.jit
    def __call__(self, kv: cute.Pointer, norm: cute.Pointer, phase: cute.Pointer,
                 positions: cute.Pointer, slots: cute.Pointer, records: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(kv, norm, phase, positions, slots, records, rows, stream,
                           live_rows_ptr=live_rows_ptr)


class _CompressorPool(_RecordWriter):
    def __init__(self, *, compressed, groups: int = 8):
        super().__init__(compressed=compressed)
        self.groups = int(groups)
        if _RATIO % self.groups != 0 or self.groups not in (1, 2, 4, 8):
            raise ValueError(f"unsupported pool groups={groups}")
        self.lanes_per_group = _RATIO // self.groups
        self.threads = self.groups * 128

    @cute.jit
    def _launch(self, kv: cute.Pointer, gate: cute.Pointer, ape: cute.Pointer,
                norm: cute.Pointer, phase: cute.Pointer, meta: cute.Pointer,
                kv_state: cute.Pointer, score_state: cute.Pointer, records: cute.Pointer,
                rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.pool(kv, gate, ape, norm, phase, meta, kv_state, score_state, records).launch(
                grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)
        else:
            self.pool(kv, gate, ape, norm, phase, meta, kv_state, score_state, records,
                      rows, live_rows_ptr).launch(
                grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, kv: cute.Pointer, gate: cute.Pointer, ape: cute.Pointer,
                 norm: cute.Pointer, phase: cute.Pointer, meta: cute.Pointer,
                 kv_state: cute.Pointer, score_state: cute.Pointer, records: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.pool(kv, gate, ape, norm, phase, meta, kv_state, score_state, records).launch(
            grid=(rows, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def pool(self, kv: cute.Pointer, gate: cute.Pointer, ape: cute.Pointer,
             norm: cute.Pointer, phase: cute.Pointer, meta: cute.Pointer,
             kv_state: cute.Pointer, score_state: cute.Pointer, records: cute.Pointer,
             rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        tid = Int32(cute.arch.thread_idx()[0])
        smem = utils.SmemAllocator()
        st = smem.allocate(_pool_storage(self.groups))
        sums = st.sums.get_tensor(cute.make_layout((4,)))
        pos = Int32(meta[5 * row])
        state = Int64(meta[5 * row + 1])
        has_slot = Int32(meta[5 * row + 4]) >= Int32(0)
        if (state >= Int64(0)) & has_slot & (pos >= Int32(0)) & ((pos & Int32(_RATIO - 1)) == Int32(_RATIO - 1)):
            first = Int64(meta[5 * row + 2])
            start = pos - Int32(_RATIO - 1)
            group = tid >> Int32(7)
            ltid = tid & Int32(127)
            col = ltid * Int32(4)

            peak = cute.make_rmem_tensor((4,), Float32)
            numerator = cute.make_rmem_tensor((4,), Float32)
            denominator = cute.make_rmem_tensor((4,), Float32)
            for d in cutlass.range_constexpr(4):
                peak[d] = Float32(float("-inf"))
                numerator[d] = Float32(0.0)
                denominator[d] = Float32(0.0)

            g_start = group * Int32(self.lanes_per_group)
            g_end = g_start + Int32(self.lanes_per_group)
            input_base = row - Int64(_RATIO - 1)
            # Split point in lane space where source transitions from rolling state to input projections.
            split_i64 = first - input_base
            split_lane = g_start
            if split_i64 > Int64(g_start):
                split_lane = g_end if split_i64 >= Int64(g_end) else Int32(split_i64)

            if split_lane > g_start:
                # Since start >= 0 and start % 128 == 0, start & 255 is 0 or 128 so (start + lane) % 256 == (start & 255) + lane.
                state_row0 = Int64(start & Int32(_STATE_ROWS - 1))
                state_off = (state * Int64(_STATE_ROWS) + state_row0) * Int64(_WIDTH * 4) + Int64(col) * Int64(4)
                kv_st_base = Int64(kv_state.toint()) + state_off
                sc_st_base = Int64(score_state.toint()) + state_off
                for lane in cutlass.range(g_start, split_lane, unroll=1):
                    st_disp = Int64(lane) * Int64(_WIDTH * 4)
                    ks0, ks1, ks2, ks3 = ld_global_nc_v4_u32(kv_st_base + st_disp)
                    ss0, ss1, ss2, ss3 = ld_global_nc_v4_u32(sc_st_base + st_disp)
                    vals = (u32_as_f32(ks0), u32_as_f32(ks1), u32_as_f32(ks2), u32_as_f32(ks3))
                    scs = (u32_as_f32(ss0), u32_as_f32(ss1), u32_as_f32(ss2), u32_as_f32(ss3))
                    for d in cutlass.range_constexpr(4):
                        sc = scs[d]
                        next_peak = fmax_f32(peak[d], sc)
                        prev_w = _exp(peak[d] - next_peak)
                        cur_w = _exp(sc - next_peak)
                        numerator[d] = _fma_rn(vals[d], cur_w, prev_w * numerator[d])
                        denominator[d] = _fma_rn(denominator[d], prev_w, cur_w)
                        peak[d] = next_peak

            if g_end > split_lane:
                kv_base = Int64(kv.toint()) + Int64(col) * Int64(2)
                gate_base = Int64(gate.toint()) + Int64(col) * Int64(2)
                ape_base = Int64(ape.toint()) + Int64(col) * Int64(4)
                for lane in cutlass.range(split_lane, g_end, unroll=1):
                    in_disp = (input_base + Int64(lane)) * Int64(_WIDTH * 2)
                    ape_disp = Int64(lane) * Int64(_WIDTH * 4)
                    kw0, kw1 = ld_global_nc_v2_u32(kv_base + in_disp)
                    gw0, gw1 = ld_global_nc_v2_u32(gate_base + in_disp)
                    au0, au1, au2, au3 = ld_global_nc_v4_u32(ape_base + ape_disp)
                    vals = (_bf16_lo(kw0), _bf16_hi(kw0), _bf16_lo(kw1), _bf16_hi(kw1))
                    gates = (_bf16_lo(gw0), _bf16_hi(gw0), _bf16_lo(gw1), _bf16_hi(gw1))
                    apes = (u32_as_f32(au0), u32_as_f32(au1), u32_as_f32(au2), u32_as_f32(au3))
                    for d in cutlass.range_constexpr(4):
                        sc = gates[d] + apes[d]
                        next_peak = fmax_f32(peak[d], sc)
                        prev_w = _exp(peak[d] - next_peak)
                        cur_w = _exp(sc - next_peak)
                        numerator[d] = _fma_rn(vals[d], cur_w, prev_w * numerator[d])
                        denominator[d] = _fma_rn(denominator[d], prev_w, cur_w)
                        peak[d] = next_peak

            if cutlass.const_expr(self.groups > 1):
                sm_peak_addr = shared_ptr_to_u32(st.sm_peak.data_ptr())
                sm_num_addr = shared_ptr_to_u32(st.sm_num.data_ptr())
                sm_den_addr = shared_ptr_to_u32(st.sm_den.data_ptr())
                if group > Int32(0):
                    slot_off = ((group - Int32(1)) * Int32(_WIDTH) + col) * Int32(4)
                    st_shared_v4_f32(sm_peak_addr + slot_off, peak[0], peak[1], peak[2], peak[3])
                    st_shared_v4_f32(sm_num_addr + slot_off, numerator[0], numerator[1], numerator[2], numerator[3])
                    st_shared_v4_f32(sm_den_addr + slot_off, denominator[0], denominator[1], denominator[2], denominator[3])
                cute.arch.barrier(barrier_id=1, number_of_threads=self.threads)

                if group == Int32(0):
                    for g_i in cutlass.range(1, self.groups, unroll=1):
                        slot_off = (Int32(g_i - 1) * Int32(_WIDTH) + col) * Int32(4)
                        pg0, pg1, pg2, pg3 = ld_shared_v4_f32(sm_peak_addr + slot_off)
                        ng0, ng1, ng2, ng3 = ld_shared_v4_f32(sm_num_addr + slot_off)
                        dg0, dg1, dg2, dg3 = ld_shared_v4_f32(sm_den_addr + slot_off)
                        pg = (pg0, pg1, pg2, pg3)
                        ng = (ng0, ng1, ng2, ng3)
                        dg = (dg0, dg1, dg2, dg3)
                        for d in cutlass.range_constexpr(4):
                            next_peak = fmax_f32(peak[d], pg[d])
                            prev_w = _exp(peak[d] - next_peak)
                            g_w = _exp(pg[d] - next_peak)
                            numerator[d] = _fma_rn(ng[d], g_w, prev_w * numerator[d])
                            denominator[d] = _fma_rn(denominator[d], prev_w, dg[d] * g_w)
                            peak[d] = next_peak

            if group == Int32(0):
                values = cute.make_rmem_tensor((4,), Float32)
                for d in cutlass.range_constexpr(4):
                    values[d] = div_full_f32(numerator[d], denominator[d])
                slot = Int64(meta[5 * row + 4])
                self._write_with_sums(values, norm, phase, records, slot, start, ltid, sums)


class _CompressorPoolLive:
    def __init__(self, inner: _CompressorPool):
        self.inner = inner

    @cute.jit
    def __call__(self, kv: cute.Pointer, gate: cute.Pointer, ape: cute.Pointer,
                 norm: cute.Pointer, phase: cute.Pointer, meta: cute.Pointer,
                 kv_state: cute.Pointer, score_state: cute.Pointer, records: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(kv, gate, ape, norm, phase, meta, kv_state, score_state, records,
                           rows, stream, live_rows_ptr=live_rows_ptr)


class _CompressorCommit:
    @cute.jit
    def _launch(self, kv: cute.Pointer, gate: cute.Pointer, ape: cute.Pointer,
                meta: cute.Pointer, kv_state: cute.Pointer, score_state: cute.Pointer,
                rows: Int32, stream: cuda.CUstream,
                live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is None):
            self.commit(kv, gate, ape, meta, kv_state, score_state).launch(
                grid=(rows, 1, 1), block=(128, 1, 1), stream=stream)
        else:
            self.commit(kv, gate, ape, meta, kv_state, score_state, rows, live_rows_ptr).launch(
                grid=(rows, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, kv: cute.Pointer, gate: cute.Pointer, ape: cute.Pointer,
                 meta: cute.Pointer, kv_state: cute.Pointer, score_state: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self.commit(kv, gate, ape, meta, kv_state, score_state).launch(
            grid=(rows, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def commit(self, kv: cute.Pointer, gate: cute.Pointer, ape: cute.Pointer,
               meta: cute.Pointer, kv_state: cute.Pointer, score_state: cute.Pointer,
               rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        row = Int64(cute.arch.block_idx()[0])
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(row) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        tid = Int32(cute.arch.thread_idx()[0])
        state = Int64(meta[5 * row + 1])
        end = Int64(meta[5 * row + 3])
        # Only the last writer to each circular row survives. This also
        # suppresses rejected rows when a verify span is partially accepted.
        if (state >= Int64(0)) & (row < end) & (row + Int64(_STATE_ROWS) >= end):
            pos = Int32(meta[5 * row])
            col = tid * Int32(4)
            src_off = (row * Int64(_WIDTH) + Int64(col)) * Int64(2)
            dst_off = ((state * Int64(_STATE_ROWS) + Int64(pos % _STATE_ROWS)) * Int64(_WIDTH) + Int64(col)) * Int64(4)
            ape_off = (Int64(pos % _RATIO) * Int64(_WIDTH) + Int64(col)) * Int64(4)
            kw0, kw1 = ld_global_nc_v2_u32(Int64(kv.toint()) + src_off)
            gw0, gw1 = ld_global_nc_v2_u32(Int64(gate.toint()) + src_off)
            au0, au1, au2, au3 = ld_global_nc_v4_u32(Int64(ape.toint()) + ape_off)
            k0, k1, k2, k3 = _bf16_lo(kw0), _bf16_hi(kw0), _bf16_lo(kw1), _bf16_hi(kw1)
            s0 = _bf16_lo(gw0) + u32_as_f32(au0)
            s1 = _bf16_hi(gw0) + u32_as_f32(au1)
            s2 = _bf16_lo(gw1) + u32_as_f32(au2)
            s3 = _bf16_hi(gw1) + u32_as_f32(au3)
            st_global_v4_f32(Int64(kv_state.toint()) + dst_off, k0, k1, k2, k3)
            st_global_v4_f32(Int64(score_state.toint()) + dst_off, s0, s1, s2, s3)


class _CompressorCommitLive:
    def __init__(self, inner: _CompressorCommit):
        self.inner = inner

    @cute.jit
    def __call__(self, kv: cute.Pointer, gate: cute.Pointer, ape: cute.Pointer,
                 meta: cute.Pointer, kv_state: cute.Pointer, score_state: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(kv, gate, ape, meta, kv_state, score_state, rows, stream,
                           live_rows_ptr=live_rows_ptr)


def _projection(name):
    return Operand(name, torch.bfloat16, "[rows,512]")


def _state(name, role):
    return Operand(name, torch.float32, "[S,256,512]", role)


_APE = Operand("ape", torch.float32, "[128,512]")
_NORM = Operand("norm", torch.bfloat16, "[512]")
_PHASE = Operand("phase", torch.float32, "[P,64]")
_META = Operand("meta", torch.int32, "[rows,5]", align=4)


def _compile(launch, name, operands, *, key_extra=(), live_rows: bool = False):
    return compile_program(
        launch, name="ernie55_" + name, operands=with_live_rows(operands, live_rows),
        scalars=(Scalar("rows"),),
        key=(_WIDTH, _RATIO, *key_extra) + (("live_rows",) if live_rows else ()),
        geometry={"width": _WIDTH, "ratio": _RATIO, **({"live_rows": True} if live_rows else {})},
        doc=__doc__,
    )


def compile_ernie55_swa_write_aot(*, live_rows: bool = False):
    _validate_live_rows(live_rows)
    inner = _SwaWriter(compressed=False)
    launch = _SwaWriterLive(inner) if live_rows else inner
    return _compile(launch, "swa_write", (
        _projection("kv"), _NORM, _PHASE, Operand("positions", torch.int32, "[rows]", align=4),
        Operand("slots", torch.int32, "[rows]", align=4),
        Operand("records", torch.uint8, "[slots,584]", "inout", align=4)),
        live_rows=live_rows)


def compile_ernie55_compressor_pool_aot(*, _groups: int | None = None, live_rows: bool = False):
    _validate_live_rows(live_rows)
    groups = 8 if _groups is None else int(_groups)
    extra = () if _groups is None else (groups,)
    inner = _CompressorPool(compressed=True, groups=groups)
    launch = _CompressorPoolLive(inner) if live_rows else inner
    return _compile(launch, "compressor_pool", (
        _projection("kv"), _projection("gate"), _APE, _NORM, _PHASE, _META,
        _state("kv_state", "in"), _state("score_state", "in"),
        Operand("records", torch.uint8, f"[pages,{_COMPRESSED_PAGE_BYTES}]", "inout", align=4)),
        key_extra=extra, live_rows=live_rows)


def compile_ernie55_compressor_commit_aot(*, live_rows: bool = False):
    _validate_live_rows(live_rows)
    inner = _CompressorCommit()
    launch = _CompressorCommitLive(inner) if live_rows else inner
    return _compile(launch, "compressor_commit", (
        _projection("kv"), _projection("gate"), _APE, _META,
        _state("kv_state", "inout"), _state("score_state", "inout")),
        live_rows=live_rows)
