"""Shared plumbing: cute tensors, compile, check, CUDA-graph capture."""
from __future__ import annotations

import time

import torch


def cute_tensor(x: torch.Tensor, dtype, dynamic: bool = False):
    from cutlass.cute.runtime import from_dlpack

    t = from_dlpack(x, assumed_align=16)
    if dynamic:
        t = t.mark_layout_dynamic()
    t.element_type = dtype
    return t


def stream():
    import cuda.bindings.driver as cuda

    return cuda.CUstream(torch.cuda.current_stream().cuda_stream if torch.cuda.is_available() else 0)


class Case:
    """One compiled cell arm: ``launch()`` runs it, ``check()`` compares bitwise with the reference."""

    def __init__(self, name: str, compiled, args: tuple, out: torch.Tensor, want: torch.Tensor | None,
                 view=None, compile_s: float = 0.0):
        self.name, self.compiled, self.args, self.out, self.want = name, compiled, args, out, want
        self.view = view or (lambda o: o)
        self.compile_s = compile_s

    def launch(self):
        # The stream is the last argument: always the current one, so CUDA-graph capture records the launch.
        self.compiled(*self.args[:-1], stream())

    def check(self) -> dict:
        self.out.fill_(float("nan"))
        self.launch()
        torch.cuda.synchronize()
        got = self.view(self.out).cpu()
        want = self.want
        same = got.shape == want.shape and torch.equal(got.contiguous().view(torch.int32),
                                                        want.contiguous().view(torch.int32))
        bad = 0 if same else int((got.view(torch.int32) != want.view(torch.int32)).sum())
        return {"bitwise": bool(same), "mismatches": bad, "elements": int(want.numel())}

    # (argument index, torch tensor, cute dtype, dynamic layout) of the weight stream; set by the builders.
    weight = None

    def graph(self, copies: int = 1) -> torch.cuda.CUDAGraph:
        """One graph of ``copies`` launches, each on its own copy of the weight stream (all cold after one L2 flush),
        so short kernels are timed over a span far above the event timer's resolution."""
        arg_sets = [self.args]
        if copies > 1:
            idx, w, dtype, dynamic = self.weight
            self._copies = [w.clone() for _ in range(copies - 1)]
            for c in self._copies:
                a = list(self.args)
                a[idx] = cute_tensor(c, dtype, dynamic)
                arg_sets.append(tuple(a))

        def run():
            for a in arg_sets:
                self.compiled(*a[:-1], stream())

        run()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run()
        return g


def compile_timed(fn, *args):
    import cutlass.cute as cute

    t0 = time.perf_counter()
    compiled = cute.compile(fn, *args)
    return compiled, time.perf_counter() - t0
