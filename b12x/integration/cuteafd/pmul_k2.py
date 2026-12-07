"""AOT wrappers for the packed coordinator-side Kimi K2 shared projections."""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver as cuda

from ._common import Operand, Scalar, compile_program
from .pmul_k2_contract import SharedK2, inventory
from b12x.moe._shared.kernels.w4a16.pmul_k2_shared import K2SharedKernel


class GateUpIngress(K2SharedKernel):
    @cute.jit
    def __call__(self, x: cute.Pointer, signs_in: cute.Pointer, rot: cute.Pointer,
                 rows: cutlass.Int32, stream: cuda.CUstream):
        self.launch_transform(x, signs_in, signs_in, rot, rows, stream)


class GateUpIngressLive(K2SharedKernel):
    @cute.jit
    def __call__(self, x: cute.Pointer, signs_in: cute.Pointer, rot: cute.Pointer, d_live_rows: cute.Pointer,
                 rows: cutlass.Int32, stream: cuda.CUstream):
        self.launch_transform(x, signs_in, signs_in, rot, rows, stream, d_live_rows)


class GateUpCore(K2SharedKernel):
    @cute.jit
    def __call__(self, rot: cute.Pointer, packed: cute.Pointer, su_block: cute.Pointer, partial: cute.Pointer,
                 rows: cutlass.Int32, stream: cuda.CUstream):
        self.launch_core(rot, packed, su_block, partial, rows, stream)


class GateUpCoreLive(K2SharedKernel):
    @cute.jit
    def __call__(self, rot: cute.Pointer, packed: cute.Pointer, su_block: cute.Pointer, partial: cute.Pointer, d_live_rows: cute.Pointer,
                 rows: cutlass.Int32, stream: cuda.CUstream):
        self.launch_core(rot, packed, su_block, partial, rows, stream, d_live_rows)


class GateUpEgress(K2SharedKernel):
    @cute.jit
    def __call__(self, partial: cute.Pointer, svh: cute.Pointer, y: cute.Pointer,
                 rows: cutlass.Int32, stream: cuda.CUstream):
        self.launch_transform(partial, svh, svh, y, rows, stream)


class GateUpEgressLive(K2SharedKernel):
    @cute.jit
    def __call__(self, partial: cute.Pointer, svh: cute.Pointer, y: cute.Pointer, d_live_rows: cute.Pointer,
                 rows: cutlass.Int32, stream: cuda.CUstream):
        self.launch_transform(partial, svh, svh, y, rows, stream, d_live_rows)


class DownIngress(K2SharedKernel):
    @cute.jit
    def __call__(self, x: cute.Pointer, suh: cute.Pointer, rot: cute.Pointer,
                 rows: cutlass.Int32, stream: cuda.CUstream):
        self.launch_transform(x, suh, suh, rot, rows, stream)


class DownIngressLive(K2SharedKernel):
    @cute.jit
    def __call__(self, x: cute.Pointer, suh: cute.Pointer, rot: cute.Pointer, d_live_rows: cute.Pointer,
                 rows: cutlass.Int32, stream: cuda.CUstream):
        self.launch_transform(x, suh, suh, rot, rows, stream, d_live_rows)


class DownCore(K2SharedKernel):
    @cute.jit
    def __call__(self, rot: cute.Pointer, packed: cute.Pointer, partial: cute.Pointer,
                 rows: cutlass.Int32, stream: cuda.CUstream):
        self.launch_core(rot, packed, packed, partial, rows, stream)


class DownCoreLive(K2SharedKernel):
    @cute.jit
    def __call__(self, rot: cute.Pointer, packed: cute.Pointer, partial: cute.Pointer, d_live_rows: cute.Pointer,
                 rows: cutlass.Int32, stream: cuda.CUstream):
        self.launch_core(rot, packed, packed, partial, rows, stream, d_live_rows)


class DownEgress(K2SharedKernel):
    @cute.jit
    def __call__(self, summed: cute.Pointer, sv_block: cute.Pointer, signs_out: cute.Pointer, y: cute.Pointer,
                 rows: cutlass.Int32, stream: cuda.CUstream):
        self.launch_transform(summed, sv_block, signs_out, y, rows, stream)


class DownEgressLive(K2SharedKernel):
    @cute.jit
    def __call__(self, summed: cute.Pointer, sv_block: cute.Pointer, signs_out: cute.Pointer, y: cute.Pointer, d_live_rows: cute.Pointer,
                 rows: cutlass.Int32, stream: cuda.CUstream):
        self.launch_transform(summed, sv_block, signs_out, y, rows, stream, d_live_rows)


_WRAPPERS = {
    ('gate_up', 'ingress', False): GateUpIngress,
    ('gate_up', 'ingress', True): GateUpIngressLive,
    ('gate_up', 'core', False): GateUpCore,
    ('gate_up', 'core', True): GateUpCoreLive,
    ('gate_up', 'egress', False): GateUpEgress,
    ('gate_up', 'egress', True): GateUpEgressLive,
    ('down', 'ingress', False): DownIngress,
    ('down', 'ingress', True): DownIngressLive,
    ('down', 'core', False): DownCore,
    ('down', 'core', True): DownCoreLive,
    ('down', 'egress', False): DownEgress,
    ('down', 'egress', True): DownEgressLive,
}

def compile_shared_k2(spec: SharedK2):
    """All specializations use the same row-independent MMA and rotation tree."""
    operands = tuple(Operand(v.name, getattr(torch, v.dtype), v.shape, v.role, v.align)
                     for v in spec.operands)
    wrapper = _WRAPPERS[spec.projection, spec.stage, spec.live](spec)
    return compile_program(wrapper, name=spec.name, operands=operands,
                           scalars=(Scalar("rows", "int32"),),
                           key=(1, spec.projection, spec.tp, spec.stage, spec.live),
                           geometry=spec.geometry(), doc=__doc__)


def shared_k2_export_programs():
    return [(s.name, "pmul_k2_shared", s.geometry(), lambda s=s: compile_shared_k2(s))
            for s in inventory()]
