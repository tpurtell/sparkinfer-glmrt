"""CUDA VMM allocations that end at an unmapped page (#1054 / #38284), and the self-test that they fault.

A buffer is allocated through CUDA Virtual Memory Management (``cuMemGetAllocationGranularity``, ``cuMemCreate``,
``cuMemAddressReserve``, ``cuMemMap``, ``cuMemSetAccess``) with a strictly unmapped trailing virtual page
(``>= gran`` bytes) placed directly behind the last valid byte of the buffer (0 bytes slack).

Why VMM guard pages in addition to ``compute-sanitizer``:
In #1131, ``compute-sanitizer --tool memcheck`` missed out-of-bounds reads past the end of an input
tensor, whereas a real unmapped page immediately behind the buffer causes the GPU MMU to raise an
immediate hardware ``CUDA_ERROR_ILLEGAL_ADDRESS`` fault.

The self-test runs in a clean subprocess and proves that a 1-byte OOB probe triggers that fault.
"""
from __future__ import annotations

import ctypes
import os
import re
import subprocess
import sys
from pathlib import Path

import cuda.bindings.driver as cuda_drv
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint8
from cutlass.cute.runtime import make_ptr
import pytest
import torch

from b12x._lib.intrinsics import get_ptr_as_int64, ld_global_nc_u8, st_global_u32
from tests.moe.test_mul1_routed_experts import _sm12x_available

pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120 or SM121 GPU")

_REPO_ROOT = Path(__file__).resolve().parents[1]

# ------------------------------------------------------------------------------------------------- DLPack + CUDA VMM
_kDLCUDA = 2
_kDLInt = 0
_kDLUInt = 1
_kDLFloat = 2
_kDLBfloat = 4

_TORCH_TO_DL = {
    torch.uint8: (_kDLUInt, 8),
    torch.int8: (_kDLInt, 8),
    torch.int16: (_kDLInt, 16),
    torch.int32: (_kDLInt, 32),
    torch.int64: (_kDLInt, 64),
    torch.float16: (_kDLFloat, 16),
    torch.bfloat16: (_kDLBfloat, 16),
    torch.float32: (_kDLFloat, 32),
}


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]


class _DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int32),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    pass


_DELETER_FN = ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManagedTensor))
_DLManagedTensor._fields_ = [
    ("dl_tensor", _DLTensor),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", _DELETER_FN),
]

_PyCapsule_New = ctypes.pythonapi.PyCapsule_New
_PyCapsule_New.restype = ctypes.py_object
_PyCapsule_New.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]

_LIVE_DL_CAPS: dict[int, object] = {}


@_DELETER_FN
def _dl_deleter(ptr: ctypes.POINTER(_DLManagedTensor)) -> None:
    addr = ctypes.cast(ptr, ctypes.c_void_p).value
    _LIVE_DL_CAPS.pop(addr, None)


def _tensor_from_dev_ptr(
    addr: int,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device_id: int,
    *,
    strides: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Create a zero-copy CUDA ``torch.Tensor`` viewing ``addr`` via DLPack (never touches device memory)."""
    code, bits = _TORCH_TO_DL[dtype]
    ndim = len(shape)
    if strides is None:
        st = []
        acc = 1
        for dim in reversed(shape):
            st.append(acc)
            acc *= int(dim)
        strides = tuple(reversed(st))
    c_shape = (ctypes.c_int64 * max(ndim, 1))(*shape) if ndim else (ctypes.c_int64 * 1)(0)
    c_strides = (ctypes.c_int64 * max(ndim, 1))(*strides) if ndim else (ctypes.c_int64 * 1)(0)
    managed = _DLManagedTensor()
    managed.dl_tensor.data = ctypes.c_void_p(int(addr))
    managed.dl_tensor.device = _DLDevice(_kDLCUDA, int(device_id))
    managed.dl_tensor.ndim = ndim
    managed.dl_tensor.dtype = _DLDataType(code, bits, 1)
    managed.dl_tensor.shape = c_shape if ndim else None
    managed.dl_tensor.strides = c_strides if ndim else None
    managed.dl_tensor.byte_offset = 0
    managed.manager_ctx = None
    managed.deleter = _dl_deleter

    ptr_val = ctypes.addressof(managed)
    _LIVE_DL_CAPS[ptr_val] = (managed, c_shape, c_strides)

    class _View:
        def __dlpack_device__(self):
            return (_kDLCUDA, int(device_id))

        def __dlpack__(self, stream=None):
            return _PyCapsule_New(ctypes.c_void_p(ptr_val), b"dltensor", None)

    out = torch.from_dlpack(_View())
    if out.numel() > 0:
        assert int(out.data_ptr()) == int(addr), (hex(int(out.data_ptr())), hex(int(addr)))
    return out


def _cu_ok(res):
    if res[0] != cuda_drv.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver call failed: {res[0]!r}")
    return res[1] if len(res) == 2 else None


def _align_up(n: int, a: int) -> int:
    return ((int(n) + int(a) - 1) // int(a)) * int(a)


class VmmGuardArena:
    """Owns right-aligned CUDA VMM allocations with strictly unmapped trailing guard pages."""

    def __init__(self, device_id: int | None = None):
        torch.cuda.init()
        self.device_id = torch.cuda.current_device() if device_id is None else int(device_id)
        self.prop = cuda_drv.CUmemAllocationProp()
        self.prop.type = cuda_drv.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        self.prop.location.type = cuda_drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        self.prop.location.id = self.device_id
        self.gran = int(
            _cu_ok(
                cuda_drv.cuMemGetAllocationGranularity(
                    self.prop,
                    cuda_drv.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM,
                )
            )
        )
        self._records: list[tuple[int, int, list[tuple[int, int, object]]]] = []
        self._keepalive: list[object] = []

    def alloc_right_aligned(
        self,
        mapped_bytes: int,
        *,
        align: int = 16,
        unmapped_tail_bytes: int = 0,
        leading_unmapped_bytes: int = 0,
        min_slack_zero: bool = True,
    ) -> tuple[int, int]:
        """Reserve ``[lead_unmap | mapped_pages | trail_unmap]`` and return ``(start_addr, mapped_end)``.

        When ``mapped_bytes`` is a multiple of ``align`` (the common case), ``start_addr + mapped_bytes == mapped_end``,
        leaving **0 bytes slack** before the strictly unmapped trailing guard page.
        """
        mapped_bytes = int(mapped_bytes)
        align = int(align)
        if min_slack_zero and mapped_bytes > 0 and mapped_bytes % align != 0:
            raise ValueError(f"mapped_bytes={mapped_bytes} is not a multiple of align={align}")
        held = _align_up(max(mapped_bytes, 1), self.gran)
        lead = _align_up(leading_unmapped_bytes, self.gran) if leading_unmapped_bytes > 0 else 0
        trail = _align_up(max(int(unmapped_tail_bytes), self.gran), self.gran)
        total_va = lead + held + trail
        base = int(_cu_ok(cuda_drv.cuMemAddressReserve(total_va, self.gran, 0, 0)))
        handle = _cu_ok(cuda_drv.cuMemCreate(held, self.prop, 0))
        map_base = base + lead
        _cu_ok(cuda_drv.cuMemMap(map_base, held, 0, handle, 0))
        access = cuda_drv.CUmemAccessDesc()
        access.location = self.prop.location
        access.flags = cuda_drv.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        _cu_ok(cuda_drv.cuMemSetAccess(map_base, held, [access], 1))
        self._records.append((base, total_va, [(map_base, held, handle)]))
        mapped_end = map_base + held
        aligned_span = _align_up(mapped_bytes, align)
        start_addr = mapped_end - aligned_span
        assert start_addr >= map_base and start_addr % align == 0
        return start_addr, mapped_end

    def wrap_tensor(
        self,
        src: torch.Tensor,
        *,
        align: int | None = None,
        logical_shape: tuple[int, ...] | None = None,
        ptr_shift_bytes: int = 0,
        leading_unmapped_bytes: int = 0,
        copy_data: bool = True,
    ) -> tuple[torch.Tensor, int]:
        """Copy ``src`` into a right-aligned VMM region ending at ``mapped_end - 1``.

        If ``logical_shape`` is larger than ``src.shape`` (for ``live_rows=True`` where rows ``M..cap-1``
        must be strictly unmapped), the returned tensor reports ``logical_shape`` while ONLY ``src.nbytes``
        are mapped and the remaining logical tail lies inside the unmapped trailing guard page.
        """
        src_c = src.contiguous()
        nbytes = int(src_c.nbytes)
        if align is None:
            align = 16 if (nbytes % 16 == 0 and nbytes > 0) else max(4, int(src_c.element_size()))
        shape = tuple(src_c.shape) if logical_shape is None else tuple(logical_shape)
        logical_nbytes = int(torch.Size(shape).numel()) * int(src_c.element_size())
        extra_tail = max(0, logical_nbytes - nbytes) + max(0, int(ptr_shift_bytes))
        start, mapped_end = self.alloc_right_aligned(
            nbytes,
            align=align,
            unmapped_tail_bytes=max(self.gran, extra_tail),
            leading_unmapped_bytes=leading_unmapped_bytes,
            min_slack_zero=(nbytes % align == 0),
        )
        if copy_data and nbytes > 0:
            _cu_ok(cuda_drv.cuMemcpyDtoD(start, int(src_c.data_ptr()), nbytes))
        view_addr = start + int(ptr_shift_bytes)
        t = _tensor_from_dev_ptr(view_addr, shape, src_c.dtype, self.device_id)
        self._keepalive.append(t)
        return t, mapped_end

    def close(self) -> None:
        self._keepalive.clear()
        for base, total_va, mappings in reversed(self._records):
            try:
                for map_base, held, handle in reversed(mappings):
                    try:
                        cuda_drv.cuMemUnmap(map_base, held)
                    finally:
                        cuda_drv.cuMemRelease(handle)
            finally:
                cuda_drv.cuMemAddressFree(base, total_va)
        self._records.clear()


# ------------------------------------------------------------------------------------------------- negative self-test
def _probe_read_one_byte_oob() -> None:
    """CuTe kernel that reads exactly 1 byte past ``mapped_end`` -> MUST trigger hardware illegal address."""
    @cute.kernel
    def _read_u8(buf: cute.Tensor, out: cute.Tensor, offset: Int64):
        if Int32(cute.arch.thread_idx()[0]) == Int32(0):
            val = ld_global_nc_u8(get_ptr_as_int64(buf, Int64(0)) + offset)
            st_global_u32(get_ptr_as_int64(out, Int64(0)), val)

    @cute.jit
    def _launch(buf_ptr: cute.Pointer, out_ptr: cute.Pointer, offset: Int64, stream: cuda_drv.CUstream):
        b = cute.make_tensor(buf_ptr, layout=cute.make_layout((16,), stride=(1,)))
        o = cute.make_tensor(out_ptr, layout=cute.make_layout((1,), stride=(1,)))
        _read_u8(b, o, offset).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)

    arena = VmmGuardArena()
    start, mapped_end = arena.alloc_right_aligned(16, align=16)
    assert mapped_end - start == 16
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    stream = cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream)
    b_ptr = make_ptr(Uint8, start, cute.AddressSpace.gmem, assumed_align=16)
    o_ptr = make_ptr(Int32, int(out.data_ptr()), cute.AddressSpace.gmem, assumed_align=4)
    # First prove byte 15 (the exact last mapped byte) succeeds.
    _launch(b_ptr, o_ptr, Int64(15), stream)
    torch.cuda.synchronize()
    print("last_byte_ok", flush=True)
    # Now read byte 16 == mapped_end + 0 (1 byte past end -> strictly unmapped page!).
    print("launching_oob_probe", flush=True)
    _launch(b_ptr, o_ptr, Int64(16), stream)
    torch.cuda.synchronize()
    print("UNEXPECTED_PASS", flush=True)


_ILLEGAL_ADDRESS_RE = re.compile(
    r"an illegal memory access was encountered|illegal memory access|"
    r"cuda_error_illegal_address|cudaerrorillegaladdress",
    re.IGNORECASE,
)


def _is_cuda_illegal_address_fault(stderr: str) -> bool:
    """True iff ``stderr`` contains an actual CUDA illegal-memory-access / address-fault diagnostic."""
    return bool(_ILLEGAL_ADDRESS_RE.search(stderr))


@pytest.mark.parametrize("mode", ["probe_1byte"])
def test_guard_pages_negative_hardware_trap_self_test(mode):
    """Negative self-test: intentional OOB reads into the trailing unmapped page MUST raise a CUDA hardware fault."""
    env = dict(os.environ, PYTHONPATH=str(_REPO_ROOT))
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), mode],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=str(_REPO_ROOT),
        env=env,
    )
    combined = f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert proc.returncode != 0, f"expected hardware fault for {mode}, got rc=0!\n{combined}"
    assert "launching_oob_probe" in proc.stdout, f"probe never launched for {mode}!\n{combined}"
    assert "UNEXPECTED_PASS" not in proc.stdout, f"OOB read did NOT fault for {mode}!\n{combined}"
    assert "last_byte_ok" in proc.stdout, f"last mapped byte failed before OOB probe!\n{combined}"
    assert _is_cuda_illegal_address_fault(proc.stderr), (
        f"expected CUDA illegal-memory-access fault for {mode}, got:\n{combined}"
    )


if __name__ == "__main__":
    _probe_read_one_byte_oob()
