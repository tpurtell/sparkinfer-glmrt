"""Native Kimi EXLR8-v4 PMUL1x-F16 K1.5 AOT program wrappers and exporter inventory."""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda

from ._common import Operand, Scalar, compile_program
from .pmul_contract import (
    Role,
    Schedule,
    UNITS,
    a16_scratch_bytes,
    geometry as contract_geometry,
    operand_specs,
    program_inventory,
    programs as contract_programs,
    scalars as contract_scalars,
)

_TORCH_DTYPE = {
    "uint8": torch.uint8,
    "int8": torch.int8,
    "int32": torch.int32,
    "int64": torch.int64,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


class _PmulA16Pointers:
    def __init__(self, role: Role, schedule: Schedule):
        from b12x.moe._shared.kernels.w4a16.pmul_k1p5 import PmulK1p5Kernel

        self.core = PmulK1p5Kernel(role, schedule)

    @cute.jit
    def __call__(
        self,
        activation: cute.Pointer,
        pointers: cute.Pointer,
        group_expert: cute.Pointer,
        route_slots: cute.Pointer,
        group_count: cute.Pointer,
        unit_count: cute.Pointer,
        unit_map: cute.Pointer,
        route_weights: cute.Pointer,
        intermediate: cute.Pointer,
        fc2: cute.Pointer,
        signs_out: cute.Pointer,
        output: cute.Pointer,
        rows: cutlass.Int32,
        cta_limit: cutlass.Int32,
        unit_limit: cutlass.Int32,
        l2_bytes: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.core(
            cute.make_tensor(activation, cute.make_layout(1, stride=1)),
            cute.make_tensor(pointers, cute.make_layout(1, stride=1)),
            cute.make_tensor(group_expert, cute.make_layout(1, stride=1)),
            cute.make_tensor(route_slots, cute.make_layout(1, stride=1)),
            cute.make_tensor(group_count, cute.make_layout(1, stride=1)),
            cute.make_tensor(unit_count, cute.make_layout(1, stride=1)),
            cute.make_tensor(unit_map, cute.make_layout(1, stride=1)),
            cute.make_tensor(route_weights, cute.make_layout(1, stride=1)),
            cute.make_tensor(intermediate, cute.make_layout(1, stride=1)),
            cute.make_tensor(fc2, cute.make_layout(1, stride=1)),
            cute.make_tensor(signs_out, cute.make_layout(1, stride=1)),
            cute.make_tensor(output, cute.make_layout(1, stride=1)),
            rows,
            cta_limit,
            unit_limit,
            l2_bytes,
            stream,
        )


class _PmulA16SegmentPointers:
    """Segment wrapper exposing the exact ``output_rows`` C header parameter name."""

    def __init__(self, role: Role, schedule: Schedule):
        self.ordinary = _PmulA16Pointers(role, schedule)

    @cute.jit
    def __call__(
        self,
        activation: cute.Pointer,
        pointers: cute.Pointer,
        group_expert: cute.Pointer,
        route_slots: cute.Pointer,
        group_count: cute.Pointer,
        unit_count: cute.Pointer,
        unit_map: cute.Pointer,
        route_weights: cute.Pointer,
        intermediate: cute.Pointer,
        fc2: cute.Pointer,
        signs_out: cute.Pointer,
        output_rows: cute.Pointer,
        rows: cutlass.Int32,
        cta_limit: cutlass.Int32,
        unit_limit: cutlass.Int32,
        l2_bytes: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.ordinary(
            activation,
            pointers,
            group_expert,
            route_slots,
            group_count,
            unit_count,
            unit_map,
            route_weights,
            intermediate,
            fc2,
            signs_out,
            output_rows,
            rows,
            cta_limit,
            unit_limit,
            l2_bytes,
            stream,
        )


def compile_pmul_a16_aot(role: Role | str, schedule: Schedule | str):
    """Compile the frozen single-pass Kimi PMUL1x K1.5 compute program."""
    from b12x.moe._shared.kernels.w4a16.pmul_k1p5 import PmulK1p5Kernel

    role, schedule = Role(role), Schedule(schedule)
    g = contract_geometry(role, schedule)
    _, a16_name = contract_programs(role, schedule)
    _, a16_ops = operand_specs(role, schedule)
    _, a16_sc = contract_scalars(schedule)
    operands = tuple(
        Operand(o.name, _TORCH_DTYPE[o.dtype], o.shape, o.role, o.align, o.note)
        for o in a16_ops
    )
    scalars = tuple(Scalar(s.name, s.ctype, s.note) for s in a16_sc)
    sizes = a16_scratch_bytes(schedule, UNITS)
    wrapper_cls = _PmulA16SegmentPointers if schedule is Schedule.SEGMENTS else _PmulA16Pointers
    return compile_program(
        wrapper_cls(role, schedule),
        name=a16_name,
        operands=operands,
        scalars=scalars,
        key=(
            "kimi_pmul1x_k1p5_a16",
            PmulK1p5Kernel.CODE_VERSION,
            g["abi_version"],
            role.value,
            schedule.value,
            g["sm"],
            g["partial_dtype"],
            g["max_rows"],
            g["max_groups"],
            g["group_rows"],
            g["row_addresses"],
        ),
        geometry=g,
        scratch={name: (lambda _rows, sz=size: sz) for name, size in sizes.items()},
        doc=__doc__,
    )


def pmul_export_programs(role: Role | str = "all"):
    """Canonical exporter inventory ``(name, op, params, factory)`` for Kimi PMUL1x K1.5."""
    from .pmul_glue import compile_pmul_group_aot

    out = []
    for r, sched in program_inventory(role):
        grp_name, a16_name = contract_programs(r, sched)
        g = contract_geometry(r, sched)
        params = {"max_rows": g["max_rows"], "role": r.value, "schedule": sched.value}
        out.append((grp_name, "pmul_group", params, lambda r=r, s=sched: compile_pmul_group_aot(r, s)))
        out.append((a16_name, "pmul_a16", params, lambda r=r, s=sched: compile_pmul_a16_aot(r, s)))
    return out
