"""Hardware CUDA VMM unmapped guard-page tests for routed INT8 FITQ 2.0 decode (#1054 / #38284).

Every input, weight, scale, metadata, scratch, and output buffer passed to
``W4A16MixedTrellisFitqA8Decode`` (route packer, ``rot_quant_kernel``, FC1 GEMM, ``act_quant_kernel``,
FC2 GEMM, and ``topk_sum``) is allocated through CUDA Virtual Memory Management
(``cuMemGetAllocationGranularity``, ``cuMemCreate``, ``cuMemAddressReserve``, ``cuMemMap``,
``cuMemSetAccess``) with a strictly unmapped trailing virtual page (``>= gran`` bytes) placed directly
behind the last valid byte of the buffer (0 bytes slack).

Why VMM guard pages in addition to ``compute-sanitizer``:
In #1131, ``compute-sanitizer --tool memcheck`` missed out-of-bounds reads past the end of an input
tensor, whereas a real unmapped page immediately behind the buffer causes the GPU MMU to raise an
immediate hardware ``CUDA_ERROR_ILLEGAL_ADDRESS`` fault.

Coverage:
- Exact row counts ``M in (1, 2, 3, 5, 7, 15, 16, 17, 31, 32, 33, 63, 64)`` under both
  ``live_rows=False`` and dynamic ``live_rows=True`` (where logical capacity is 64, only the first
  ``M`` rows of ``x``/``topk_ids``/``topk_weights``/``output`` are mapped right up to the page edge,
  and rows ``M..63`` lie strictly inside the unmapped guard page), plus CUDA graph replay.
- All 13 supported single codes (``fq0p5 .. fq4p5, fq6``) and all 15 duel pairs (10 scored + 5
  information pairs: ``0.5+2``, ``0.75+3``, ``1+2.5``, ``1.25+3``, ``1.5+4``) plus ``4+6``.
- Both ``option_c_input_major`` and ``option_c_n64_major`` tile orders, gated (``silu``) and ungated
  (``clamped_relu2``) activations, invalid ``-1`` routes, forced coop (``nt=2/4/8``) and split-K routes,
  and a >4 GiB high-VA sparse VMM placement check.
- Mandatory negative hardware-fault self-tests executed in clean subprocesses proving that a 1-byte OOB
  probe, a short/shifted activation ``x``, a shifted packed weight buffer, a shifted ``srow`` buffer, and
  a ``live_rows_ptr = [M + 1]`` overrun each immediately trigger a CUDA hardware illegal-address fault.
"""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cuda.bindings.driver as cuda_drv
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint8
from cutlass.cute.runtime import make_ptr
import pytest
import torch

from b12x._lib.intrinsics import get_ptr_as_int64, ld_global_nc_u8, st_global_u32
from b12x.moe._shared.kernels.w4a16.fitq2_routed import (
    FITQ2_ROUTED_LAYOUT_INPUT_MAJOR,
    FITQ2_ROUTED_LAYOUT_N64_MAJOR,
)
from b12x.moe._shared.kernels.w4a16.fitq2_routed_a8_decode import (
    A8R_COOP_BSUB,
    a8r_route_override,
)
from b12x.moe._shared.kernels.w4a16.mixed_trellis import (
    MixedTrellisBinding,
    MixedTrellisBuffers,
    MixedTrellisRotations,
    _mixed_trellis_tier_pointers,
    run_bound_mixed_trellis,
)
from tests.moe import test_fitq2_routed_a8_decode as a8t
from tests.moe.test_mul1_routed_experts import _sm12x_available, assert_bitwise_equal

pytestmark = pytest.mark.skipif(not _sm12x_available(), reason="requires an SM120 or SM121 GPU")

_REPO_ROOT = Path(__file__).resolve().parents[1]

# Boundary and odd row counts covering every tile/block edge (including 17..63 as in #1131).
GUARD_ROWS = (1, 2, 3, 5, 7, 15, 16, 17, 31, 32, 33, 63, 64)

# All 13 supported single codes.
SINGLE_CODES = [
    ("fq0p5", (20050, 20050), None),
    ("fq0p75", (20075, 20075), None),
    ("fq1", (20100, 20100), None),
    ("fq1p25", (20125, 20125), None),
    ("fq1p5", (20150, 20150), None),
    ("fq1p75", (20175, 20175), None),
    ("fq2", (2020, 2020), None),
    ("fq2p5", (10325, 10325), None),
    ("fq3", (2030, 2030), None),
    ("fq3p5", (10235, 10235), None),
    ("fq4", (4, 4), None),
    ("fq4p5", (10345, 10345), None),
    # mixed_trellis requires distinct tiers for fq6; route all experts to tier 0 (fq6) with empty tier 1 (fq4).
    ("fq6", (1046, 4), ((0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0))),
]

# All 10 scored a8d pairs + all 5 unscored information pairs + 4+6.
SCORED_PAIRS = [
    ("0.5+1", (20050, 20100)),
    ("0.75+1.25", (20075, 20125)),
    ("1+1.5", (20100, 20150)),
    ("1.25+1.75", (20125, 20175)),
    ("1.5+2", (20150, 2020)),
    ("1.75+2", (20175, 2020)),
    ("1.75+2.5", (20175, 10325)),
    ("2+3", (2020, 2030)),
    ("3+4", (2030, 4)),
    ("3.5+4.5", (10235, 10345)),
]
INFO_PAIRS = [
    ("0.5+2", (20050, 2020)),
    ("0.75+3", (20075, 2030)),
    ("1+2.5", (20100, 10325)),
    ("1.25+3", (20125, 2030)),
    ("1.5+4", (20150, 4)),
]
EXTRA_PAIRS = [
    ("4+6", (4, 1046)),
]
ALL_PAIRS = SCORED_PAIRS + INFO_PAIRS + EXTRA_PAIRS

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
        self._records: list[tuple[int, int, int, int, object]] = []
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
        self._records.append((base, total_va, map_base, held, handle))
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

    def wrap_q_row_scales(
        self,
        rows: torch.Tensor,
        *,
        has_q_header: bool,
        ptr_shift_bytes: int = 0,
    ) -> tuple[torch.Tensor, int]:
        """Right-align a row-scale table (preserving the 16-byte Q-code unit header right before ``g_base``)."""
        rows_c = rows.contiguous()
        nbytes = int(rows_c.nbytes)
        if not has_q_header:
            return self.wrap_tensor(rows_c, align=16 if nbytes % 16 == 0 else 4, ptr_shift_bytes=ptr_shift_bytes)
        # Q-code table layout: [16B header (half_unit at g_base - 4) | nbytes FP32 srows] -> ends at mapped_end.
        header_bytes = 16
        total_bytes = header_bytes + nbytes
        raw_src_addr = (
            int(rows_c.data_ptr()) - header_bytes
            if nbytes > 0
            else int(rows_c.untyped_storage().data_ptr())
            + int(rows_c.storage_offset()) * int(rows_c.element_size())
            - header_bytes
        )
        start, mapped_end = self.alloc_right_aligned(
            total_bytes,
            align=16,
            unmapped_tail_bytes=max(self.gran, abs(int(ptr_shift_bytes))),
            min_slack_zero=(total_bytes % 16 == 0),
        )
        _cu_ok(cuda_drv.cuMemcpyDtoD(start, raw_src_addr, total_bytes))
        g_base = start + header_bytes + int(ptr_shift_bytes)
        if nbytes == 0:
            # Keep a non-empty backing view so storage_offset preserves g_base with 0 slack after the header.
            raw_t = _tensor_from_dev_ptr(start + int(ptr_shift_bytes), (4,), torch.float32, self.device_id)
            view = raw_t[4:4]
            self._keepalive.extend([raw_t, view])
            return view, mapped_end
        view = _tensor_from_dev_ptr(g_base, tuple(rows_c.shape), rows_c.dtype, self.device_id)
        self._keepalive.append(view)
        return view, mapped_end

    def close(self) -> None:
        self._keepalive.clear()
        for base, total_va, map_base, held, handle in reversed(self._records):
            try:
                cuda_drv.cuMemUnmap(map_base, held)
            finally:
                try:
                    cuda_drv.cuMemRelease(handle)
                finally:
                    cuda_drv.cuMemAddressFree(base, total_va)
        self._records.clear()


# ------------------------------------------------------------------------------------------------- guarded binding & buffers
def _guard_binding(
    arena: VmmGuardArena,
    binding: MixedTrellisBinding,
    *,
    shift_t0_w13: int = 0,
    shift_t0_srow: int = 0,
    leading_unmapped_bytes: int = 0,
) -> MixedTrellisBinding:
    """Place EVERY weight, scale, header, rotation, descriptor, and map buffer in its own right-aligned VMM block."""
    q_codes = getattr(binding.launch, "fitq_q_codes", (None, None))
    new_tiers = []
    for t_idx, tier in enumerate(binding.tiers):
        w13, _ = arena.wrap_tensor(
            tier.w13,
            align=16,
            ptr_shift_bytes=shift_t0_w13 if t_idx == 0 else 0,
            leading_unmapped_bytes=leading_unmapped_bytes if t_idx == 0 else 0,
        )
        w2, _ = arena.wrap_tensor(tier.w2, align=16)
        w13_scale, _ = arena.wrap_tensor(tier.w13_scale, align=16)
        w2_scale, _ = arena.wrap_tensor(tier.w2_scale, align=16)
        has_q = q_codes[t_idx] is not None
        w13_g, _ = arena.wrap_q_row_scales(
            tier.w13_global_scale,
            has_q_header=has_q,
            ptr_shift_bytes=shift_t0_srow if t_idx == 0 else 0,
        )
        w2_g, _ = arena.wrap_q_row_scales(tier.w2_global_scale, has_q_header=has_q)
        if hasattr(tier, "__dataclass_fields__"):
            nt = replace(
                tier,
                w13=w13,
                w2=w2,
                w13_scale=w13_scale,
                w2_scale=w2_scale,
                w13_global_scale=w13_g,
                w2_global_scale=w2_g,
            )
        else:
            nt = SimpleNamespace(
                **{
                    **vars(tier),
                    "w13": w13,
                    "w2": w2,
                    "w13_scale": w13_scale,
                    "w2_scale": w2_scale,
                    "w13_global_scale": w13_g,
                    "w2_global_scale": w2_g,
                }
            )
        new_tiers.append(nt)

    rot = binding.rotations
    inter_rot, _ = arena.wrap_tensor(rot.intermediate, align=16)
    gate_suh = arena.wrap_tensor(rot.gate_suh, align=16)[0] if rot.gate_suh is not None else None
    up_suh, _ = arena.wrap_tensor(rot.up_suh, align=16)
    down_svh, _ = arena.wrap_tensor(rot.down_svh, align=16)
    new_rot = MixedTrellisRotations(
        intermediate=inter_rot,
        gate_suh=gate_suh,
        up_suh=up_suh,
        down_svh=down_svh,
    )
    g2c, _ = arena.wrap_tensor(binding.global_to_combined)
    desc, _ = arena.wrap_tensor(binding.descriptor_map)

    tier_ptrs = tuple(
        _mixed_trellis_tier_pointers(t, q_headers=(q_codes[i] is not None))
        for i, t in enumerate(new_tiers)
    )
    return replace(
        binding,
        tiers=tuple(new_tiers),
        global_to_combined=g2c,
        descriptor_map=desc,
        rotations=new_rot,
        tier_pointers=tier_ptrs,
        descriptor_map_ptr=make_ptr(cutlass.Int32, int(desc.data_ptr()), cute.AddressSpace.gmem, assumed_align=4),
        intermediate_rotations_ptr=make_ptr(
            cutlass.Float16, int(inter_rot.data_ptr()), cute.AddressSpace.gmem, assumed_align=16
        ),
        gate_suh_ptr=make_ptr(
            cutlass.Float16,
            int((gate_suh if gate_suh is not None else up_suh).data_ptr()),
            cute.AddressSpace.gmem,
            assumed_align=16,
        ),
        up_suh_ptr=make_ptr(cutlass.Float16, int(up_suh.data_ptr()), cute.AddressSpace.gmem, assumed_align=16),
        global_to_combined_ptr=make_ptr(cutlass.Int32, int(g2c.data_ptr()), cute.AddressSpace.gmem, assumed_align=4),
        down_svh_ptr=make_ptr(cutlass.Float16, int(down_svh.data_ptr()), cute.AddressSpace.gmem, assumed_align=16),
    )


def _guard_buffers(
    arena: VmmGuardArena,
    buffers: MixedTrellisBuffers,
    *,
    mapped_output_rows: int | None = None,
) -> MixedTrellisBuffers:
    """Place EVERY scratch, route-packing, and output buffer in its own right-aligned VMM block."""
    rot_g, _ = arena.wrap_tensor(buffers.rotation_gate, align=16, copy_data=False)
    # Preserve A16/A8 buffer aliasing semantics: ungated aliases rotation_up -> rotation_gate; fc2 -> rotation_gate.
    if int(buffers.rotation_up.data_ptr()) == int(buffers.rotation_gate.data_ptr()):
        rot_u = rot_g.view(buffers.rotation_up.dtype).reshape(buffers.rotation_up.shape)
    else:
        rot_u, _ = arena.wrap_tensor(buffers.rotation_up, align=16, copy_data=False)
    fc1, _ = arena.wrap_tensor(buffers.fc1, align=16, copy_data=False)
    act, _ = arena.wrap_tensor(buffers.activated, align=16, copy_data=False)
    if int(buffers.fc2.data_ptr()) == int(buffers.rotation_gate.data_ptr()):
        fc2 = rot_g.view(buffers.fc2.dtype).reshape(buffers.fc2.shape)
    else:
        fc2, _ = arena.wrap_tensor(buffers.fc2, align=16, copy_data=False)
    if mapped_output_rows is not None and mapped_output_rows < int(buffers.output.shape[0]):
        out, _ = arena.wrap_tensor(
            buffers.output[:mapped_output_rows],
            align=16,
            logical_shape=tuple(buffers.output.shape),
            copy_data=False,
        )
    else:
        out, _ = arena.wrap_tensor(buffers.output, align=16, copy_data=False)
    pri, _ = arena.wrap_tensor(buffers.packed_route_indices, copy_data=False)
    bei, _ = arena.wrap_tensor(buffers.block_expert_ids, copy_data=False)
    prc, _ = arena.wrap_tensor(buffers.packed_route_count, align=4, copy_data=False)
    eoff, _ = arena.wrap_tensor(buffers.expert_offsets, copy_data=False)
    ecnt, _ = arena.wrap_tensor(buffers.expert_counts, copy_data=False)
    f1s, _ = arena.wrap_tensor(buffers.fc1_scratch, copy_data=False)
    f2s, _ = arena.wrap_tensor(buffers.fc2_scratch, copy_data=False)
    ws, _ = arena.wrap_tensor(buffers.workspace, copy_data=False)
    return MixedTrellisBuffers(
        rotation_gate=rot_g,
        rotation_up=rot_u,
        fc1=fc1,
        activated=act,
        fc2=fc2,
        output=out,
        packed_route_indices=pri,
        block_expert_ids=bei,
        packed_route_count=prc,
        expert_offsets=eoff,
        expert_counts=ecnt,
        fc1_scratch=f1s,
        fc2_scratch=f2s,
        workspace=ws,
        ws_a8_contract=buffers.ws_a8_contract,
    )


def _setup_guarded_inputs(
    arena: VmmGuardArena,
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    *,
    mapped_rows: int,
    logical_rows: int,
    shift_x_bytes: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-align ``x[:mapped_rows]``, ``ids[:mapped_rows]``, ``weights[:mapped_rows]`` against unmapped pages."""
    gx, _ = arena.wrap_tensor(
        x[:mapped_rows],
        align=16,
        logical_shape=(logical_rows, int(x.shape[1])),
        ptr_shift_bytes=shift_x_bytes,
    )
    gids, _ = arena.wrap_tensor(
        ids[:mapped_rows],
        align=4,
        logical_shape=(logical_rows, int(ids.shape[1])),
    )
    gw, _ = arena.wrap_tensor(
        weights[:mapped_rows],
        align=4,
        logical_shape=(logical_rows, int(weights.shape[1])),
    )
    return gx, gids, gw


def _run_guarded_case(
    bits: tuple[int, int],
    *,
    capacity: int = 64,
    shape: tuple[int, int, tuple[int, int, int, int]] = (256, 256, (64, 128, 64, 128)),
    rows_list: tuple[int, ...] = GUARD_ROWS,
    live_rows: bool = True,
    activation: str = "silu",
    tile_order: str = FITQ2_ROUTED_LAYOUT_INPUT_MAJOR,
    route_override=None,
    invalid_routes: tuple[tuple[int, int], ...] = (),
    verify_oracle_rows: tuple[int, ...] = (1, 17, 64),
    test_graph: bool = False,
    leading_unmapped_bytes: int = 0,
    assign=None,
    seed_salt: int = 0,
):
    fixture = a8t._setup_fixture(shape, bits, 2_054_000 + seed_salt, activation=activation, assign=assign)
    device, experts, top_k = fixture[0], fixture[1], fixture[2]
    hidden = shape[0]
    with a8r_route_override(route_override):
        launch, binding, buffers = a8t._compile_for_capacity(
            fixture,
            capacity,
            shape,
            bits,
            live_rows=live_rows,
            activation=activation,
            tile_order=tile_order,
        )
    gate, up, down, rotations = fixture[-1]
    rng = torch.Generator(device="cpu").manual_seed(2054 + capacity + seed_salt)
    x_full = (torch.randn((capacity, hidden), generator=rng) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids_full = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(capacity)]).to(
        device=device, dtype=torch.int32
    )
    for tok, slot in invalid_routes:
        if tok < capacity and slot < top_k:
            ids_full[tok, slot] = -1
    w_full = torch.softmax(torch.randn((capacity, top_k), generator=rng), dim=-1).to(device)

    arena = VmmGuardArena(device.index)
    try:
        gbinding = _guard_binding(arena, binding, leading_unmapped_bytes=leading_unmapped_bytes)
        if not live_rows:
            gbuffers = _guard_buffers(arena, buffers)
            for m in rows_list:
                if m > capacity:
                    continue
                call_arena = VmmGuardArena(device.index)
                try:
                    gx, gids, gw = _setup_guarded_inputs(
                        call_arena, x_full, ids_full, w_full, mapped_rows=m, logical_rows=m
                    )
                    out_m, _ = call_arena.wrap_tensor(
                        torch.empty((m, hidden), dtype=buffers.output.dtype, device=device),
                        align=16,
                        copy_data=False,
                    )
                    call_bufs = replace(gbuffers, output=out_m)
                    call_bufs.output.fill_(float("nan"))
                    got = run_bound_mixed_trellis(gx, gw, gids, gbinding, call_bufs)
                    torch.cuda.synchronize()
                    assert torch.isfinite(got.float()).all(), (bits, tile_order, activation, m)
                    if m in verify_oracle_rows:
                        want = a8t.reference_a8_routed_moe(
                            x_full[:m], ids_full[:m], w_full[:m], gate, up, down, rotations, activation=activation
                        )
                        assert_bitwise_equal(got, want, f"guard exact {bits} {tile_order} {activation} m={m}")
                finally:
                    torch.cuda.synchronize()
                    call_arena.close()
        else:
            for m in rows_list:
                if m > capacity:
                    continue
                call_arena = VmmGuardArena(device.index)
                try:
                    # Rows [0..m-1] mapped ending at mapped_end; rows [m..capacity-1] STRICTLY UNMAPPED!
                    gx, gids, gw = _setup_guarded_inputs(
                        call_arena, x_full, ids_full, w_full, mapped_rows=m, logical_rows=capacity
                    )
                    glive, _ = call_arena.wrap_tensor(
                        torch.tensor([m], dtype=torch.int32, device=device), align=4
                    )
                    gbuffers = _guard_buffers(call_arena, buffers, mapped_output_rows=m)
                    gbuffers.output[:m].fill_(float("nan"))
                    out = run_bound_mixed_trellis(gx, gw, gids, gbinding, gbuffers, live_rows_ptr=glive)
                    torch.cuda.synchronize()
                    got = out[:m].clone()
                    assert torch.isfinite(got.float()).all(), (bits, tile_order, activation, m)
                    if m in verify_oracle_rows:
                        want = a8t.reference_a8_routed_moe(
                            x_full[:m], ids_full[:m], w_full[:m], gate, up, down, rotations, activation=activation
                        )
                        assert_bitwise_equal(got, want, f"guard live_rows {bits} {tile_order} {activation} m={m}")
                    if test_graph and m in (1, 17, 63, 64):
                        gbuffers.output[:m].fill_(float("nan"))
                        g = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(g):
                            run_bound_mixed_trellis(gx, gw, gids, gbinding, gbuffers, live_rows_ptr=glive)
                        g.replay()
                        torch.cuda.synchronize()
                        assert_bitwise_equal(
                            gbuffers.output[:m], got, f"guard graph {bits} {tile_order} {activation} m={m}"
                        )
                        del g
                finally:
                    torch.cuda.synchronize()
                    call_arena.close()
    finally:
        torch.cuda.synchronize()
        arena.close()


# ------------------------------------------------------------------------------------------------- positive GPU tests
@pytest.mark.parametrize("live_rows", [False, True], ids=["exact", "live_rows"])
@pytest.mark.parametrize(
    "tile_order",
    [FITQ2_ROUTED_LAYOUT_INPUT_MAJOR, FITQ2_ROUTED_LAYOUT_N64_MAJOR],
    ids=["input_major", "n64_major"],
)
def test_guard_pages_all_boundary_rows_and_graph(live_rows, tile_order):
    """All 13 odd/boundary row counts M=1..64 (including 17..63) with 0 bytes slack behind every buffer."""
    _run_guarded_case(
        (20050, 20100),  # fq0p5 + fq1 (Q headers, 4w x 2 N16 + K256, split-K)
        capacity=64,
        shape=a8t.QWEN,
        rows_list=GUARD_ROWS,
        live_rows=live_rows,
        tile_order=tile_order,
        invalid_routes=((0, 1), (16, 0), (16, 1), (32, 0), (62, 1)),
        verify_oracle_rows=(1, 3, 15, 16, 17, 31, 33, 63, 64),
        test_graph=live_rows,
        seed_salt=11 + int(live_rows),
    )


@pytest.mark.parametrize(("name", "bits", "assign"), SINGLE_CODES, ids=[c[0] for c in SINGLE_CODES])
def test_guard_pages_all_13_single_codes(name, bits, assign):
    """Every supported single code fq0p5..fq6 under right-aligned VMM guard pages across odd/boundary rows."""
    _run_guarded_case(
        bits,
        capacity=64,
        shape=(256, 256, (64, 128, 64, 128)),
        rows_list=(1, 7, 17, 33, 63, 64),
        live_rows=True,
        tile_order=FITQ2_ROUTED_LAYOUT_N64_MAJOR,
        verify_oracle_rows=(1, 17, 64),
        assign=assign,
        seed_salt=100 + sum(bits),
    )


@pytest.mark.parametrize(("name", "bits"), ALL_PAIRS, ids=[p[0] for p in ALL_PAIRS])
def test_guard_pages_all_15_duel_pairs_and_fq6(name, bits):
    """All 10 scored pairs + all 5 information pairs (0.5+2, 0.75+3, 1+2.5, 1.25+3, 1.5+4) + 4+6."""
    _run_guarded_case(
        bits,
        capacity=64,
        shape=(256, 256, (64, 128, 64, 128)),
        rows_list=(1, 3, 15, 17, 33, 63, 64),
        live_rows=True,
        tile_order=FITQ2_ROUTED_LAYOUT_INPUT_MAJOR,
        verify_oracle_rows=(1, 17, 64),
        seed_salt=200 + bits[0] + bits[1],
    )


def test_guard_pages_ungated_and_forced_routes():
    """Ungated clamped_relu2 + explicit coop nt=2/4/8 and split-K routes under unmapped guard pages."""
    _run_guarded_case(
        (2020, 2030),
        capacity=64,
        shape=(256, 256, (64, 128, 64, 128)),
        rows_list=(1, 5, 17, 33, 63, 64),
        live_rows=True,
        activation="clamped_relu2",
        tile_order=FITQ2_ROUTED_LAYOUT_N64_MAJOR,
        verify_oracle_rows=(1, 17, 64),
        seed_salt=301,
    )
    # Forced route table exercising split-K (2,2)/(2,1) and coop nt=2/4/8.
    forced = (
        (1, (2, 2), (2, 1)),
        (16, (2, A8R_COOP_BSUB), (4, A8R_COOP_BSUB)),
        (64, (4, A8R_COOP_BSUB), (8, A8R_COOP_BSUB)),
    )
    for order in (FITQ2_ROUTED_LAYOUT_INPUT_MAJOR, FITQ2_ROUTED_LAYOUT_N64_MAJOR):
        _run_guarded_case(
            (20175, 10325),
            capacity=64,
            shape=a8t.QWEN,
            rows_list=(1, 7, 16, 17, 63, 64),
            live_rows=False,
            tile_order=order,
            route_override=forced,
            verify_oracle_rows=(1, 16, 17, 64),
            seed_salt=302,
        )


def test_guard_pages_64bit_high_va_offset():
    """Map packed weights >4 GiB into a sparse VMM reservation with an unmapped guard page directly behind."""
    _run_guarded_case(
        (20050, 2020),
        capacity=16,
        shape=(256, 256, (64, 128, 64, 128)),
        rows_list=(1, 7, 15, 16),
        live_rows=True,
        tile_order=FITQ2_ROUTED_LAYOUT_N64_MAJOR,
        verify_oracle_rows=(1, 16),
        leading_unmapped_bytes=5 * 1024 * 1024 * 1024,  # 5 GiB leading unmapped gap (> 2^32)
        seed_salt=401,
    )


# ------------------------------------------------------------------------------------------------- negative self-tests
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


def _negative_kernel_fault(mode: str) -> None:
    """Trigger a genuine GPU MMU illegal-address fault through ``run_bound_mixed_trellis``."""
    shape = (256, 256, (64, 128, 64, 128))
    bits = (20050, 20100)
    capacity = 64
    live = mode == "live_rows_overrun"
    fixture = a8t._setup_fixture(shape, bits, 2_054_999)
    device, experts, top_k = fixture[0], fixture[1], fixture[2]
    hidden = shape[0]
    launch, binding, buffers = a8t._compile_for_capacity(
        fixture, capacity, shape, bits, live_rows=live, tile_order=FITQ2_ROUTED_LAYOUT_N64_MAJOR
    )
    rng = torch.Generator(device="cpu").manual_seed(205499)
    x_full = (torch.randn((capacity, hidden), generator=rng) * 0.05).to(device=device, dtype=torch.bfloat16)
    ids_full = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(capacity)]).to(
        device=device, dtype=torch.int32
    )
    w_full = torch.softmax(torch.randn((capacity, top_k), generator=rng), dim=-1).to(device)
    assert set(ids_full[:17].flatten().tolist()) >= set(range(experts)), "all experts must be active in probe"

    arena = VmmGuardArena(device.index)
    gbinding = _guard_binding(
        arena,
        binding,
        shift_t0_w13=16 if mode == "w13_shift" else 0,
        shift_t0_srow=16 if mode == "srow_shift" else 0,
    )
    if mode == "x_shift":
        # Exact M=17, x shifted +16B so last 16 bytes of row 16 cross into the unmapped page.
        gbuffers = _guard_buffers(arena, buffers)
        gx, gids, gw = _setup_guarded_inputs(
            arena, x_full, ids_full, w_full, mapped_rows=17, logical_rows=17, shift_x_bytes=16
        )
        out_m, _ = arena.wrap_tensor(
            torch.empty((17, hidden), dtype=buffers.output.dtype, device=device), align=16, copy_data=False
        )
        print("launching_oob_probe", flush=True)
        run_bound_mixed_trellis(gx, gw, gids, gbinding, replace(gbuffers, output=out_m))
    elif mode in ("w13_shift", "srow_shift"):
        gbuffers = _guard_buffers(arena, buffers)
        gx, gids, gw = _setup_guarded_inputs(
            arena, x_full, ids_full, w_full, mapped_rows=17, logical_rows=17
        )
        out_m, _ = arena.wrap_tensor(
            torch.empty((17, hidden), dtype=buffers.output.dtype, device=device), align=16, copy_data=False
        )
        print("launching_oob_probe", flush=True)
        run_bound_mixed_trellis(gx, gw, gids, gbinding, replace(gbuffers, output=out_m))
    elif mode == "live_rows_overrun":
        # Only 17 rows mapped in x/topk_ids/topk_weights, but live_rows_ptr claims 18 -> row 17 hits guard page!
        gx, gids, gw = _setup_guarded_inputs(
            arena, x_full, ids_full, w_full, mapped_rows=17, logical_rows=capacity
        )
        glive, _ = arena.wrap_tensor(torch.tensor([18], dtype=torch.int32, device=device), align=4)
        gbuffers = _guard_buffers(arena, buffers, mapped_output_rows=18)
        print("launching_oob_probe", flush=True)
        run_bound_mixed_trellis(gx, gw, gids, gbinding, gbuffers, live_rows_ptr=glive)
    else:
        raise ValueError(mode)
    torch.cuda.synchronize()
    print("UNEXPECTED_PASS", flush=True)


@pytest.mark.parametrize(
    "mode",
    ["probe_1byte", "x_shift", "w13_shift", "srow_shift", "live_rows_overrun"],
)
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
    if mode == "probe_1byte":
        assert "last_byte_ok" in proc.stdout, f"last mapped byte failed before OOB probe!\n{combined}"
    assert "illegal memory access" in proc.stderr.lower() or "cuda" in proc.stderr.lower(), combined


def _one_source_mutation_probe(kind: str) -> None:
    """Verify 'one source' (#38368): replacing constants in ``FITQ2_LOW_CODES[kind]`` alone produces
    a new cache key, a changed GPU output, and a bit-exact match to the mutated CPU reference."""
    from b12x.moe._shared.kernels.w4a16 import fitq2_lowbit as lb
    from b12x.moe._shared.kernels.w4a16 import mixed_trellis as mt
    from tests._reference import fitq2_lowbit as lowref

    markers = {"fq0p5": 20050, "fq0p75": 20075, "fq1p25": 20125}
    b = markers[kind]
    bits = (b, b)
    shape = (256, 256, (64, 128, 64, 128))
    capacity = 16
    fixture = a8t._setup_fixture(shape, bits, 2_054_777)
    device, experts, top_k = fixture[0], fixture[1], fixture[2]
    hidden = shape[0]
    rng = torch.Generator(device="cpu").manual_seed(205477)
    x = (torch.randn((capacity, hidden), generator=rng) * 0.005).to(device=device, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(experts, generator=rng)[:top_k] for _ in range(capacity)]).to(
        device=device, dtype=torch.int32
    )
    w = torch.softmax(torch.randn((capacity, top_k), generator=rng), dim=-1).to(device)

    launch0, binding0, bufs0 = a8t._compile_for_capacity(fixture, capacity, shape, bits, live_rows=False)
    key0 = launch0.compiled.__b12x_programs__[0].key
    y0 = run_bound_mixed_trellis(x[:7], w[:7], ids[:7], binding0, bufs0).clone()
    torch.cuda.synchronize()

    # Mutate ONLY the single-source table entry (centre2) in FITQ2_LOW_CODES and the matching CPU oracle.
    orig_k = lb.FITQ2_LOW_CODES[kind]
    orig_r = lowref.CODES[kind]
    new_centre2 = orig_k.centre2 + 1
    lb.FITQ2_LOW_CODES[kind] = orig_k._replace(centre2=new_centre2)
    lowref.CODES[kind] = orig_r._replace(centre2=new_centre2)
    mt._CACHE.clear()

    fixture1 = a8t._setup_fixture(shape, bits, 2_054_777)
    launch1, binding1, bufs1 = a8t._compile_for_capacity(fixture1, capacity, shape, bits, live_rows=False)
    key1 = launch1.compiled.__b12x_programs__[0].key
    assert key1 != key0, f"one-source mutation of {kind} did not change compile key!"
    y1 = run_bound_mixed_trellis(x[:7], w[:7], ids[:7], binding1, bufs1).clone()
    torch.cuda.synchronize()
    assert not torch.equal(y0.view(torch.int16), y1.view(torch.int16)), f"one-source mutation of {kind} had no effect!"
    gate1, up1, down1, rot1 = fixture1[-1]
    want1 = a8t.reference_a8_routed_moe(x[:7], ids[:7], w[:7], gate1, up1, down1, rot1)
    assert_bitwise_equal(y1, want1, f"one-source mutated {kind} centre2={new_centre2}")
    print(f"one_source_ok:{kind}", flush=True)


@pytest.mark.parametrize("kind", ["fq0p5", "fq0p75", "fq1p25"])
def test_one_source_low_code_constants_mutation(kind):
    """One-source contract (#38368): mutating ``FITQ2_LOW_CODES[kind]`` alone updates the compiled kernel bit-for-bit."""
    env = dict(os.environ, PYTHONPATH=str(_REPO_ROOT), B12X_COMPILE_DISK_CACHE="0")
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), f"one_source:{kind}"],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=str(_REPO_ROOT),
        env=env,
    )
    combined = f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert proc.returncode == 0 and f"one_source_ok:{kind}" in proc.stdout, combined


if __name__ == "__main__":
    mode_arg = sys.argv[1]
    if mode_arg == "probe_1byte":
        _probe_read_one_byte_oob()
    elif mode_arg.startswith("one_source:"):
        _one_source_mutation_probe(mode_arg.split(":", 1)[1])
    else:
        _negative_kernel_fault(mode_arg)
