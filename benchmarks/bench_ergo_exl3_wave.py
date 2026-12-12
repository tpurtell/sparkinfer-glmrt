"""Bitwise oracle and alternating CUDA graph timing for the Ergo decode wave.

Run from the fork root with PYTHONPATH=. python3 benchmarks/bench_ergo_exl3_wave.py
The comparison excludes host sorting and graph construction in both arms.
"""
from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import torch

from benchmarks.bench_fitq_decode import (
    L2Flusher, _make_dense_payload, query_gpu_telemetry, time_interleaved_graphs,
)
from b12x._lib.runtime_control import kernel_resolution_guard
from b12x.gemm.trellis_linear._native import NativeTrellisLinear
from b12x.integration.cuteafd import ergo_exl3_rank as rank
from b12x.integration.cuteafd._common import compile_program
from b12x.integration.cuteafd.ergo_exl3_wave import compile_ergo_exl3_wave_aot
from b12x.integration.cuteafd.trellis_linear import geometry
from tests.integration.test_ergo_exl3_rank_stride_372 import (
    _assert_bits_equal, _gpu_alloc_count, _make_distinct_matrix, _make_rank_scratch,
)

CAP = 64
H = rank.HIDDEN
TOP = rank.TOPK
ACTIVE = (8, 13, 17, 22, 26, 31, 35, 40, 44)


def _oracle(width, bits, template):
    if bits == 4 and width in rank.WIDTHS:
        return rank.compile_ergo_exl3_rank_aot(width=width, max_rows=CAP)
    # No shipping per-expert entry for these geometries. Instantiate the
    # unchanged rank pipeline with the matching native bit rate and shape.
    op = rank._Rank(SimpleNamespace(width=width, max_rows=CAP))
    for name, k, n, side in (("up", H, width, 1), ("down", width, H, 2)):
        setattr(op, name, NativeTrellisLinear(geometry(k, n, bits=bits, codebook="mul1",
            max_rows=CAP, sharded_side=side, rotation_count=1)))
    return compile_program(op, name="bench_wave_rank", operands=template.operands,
                           scalars=template.scalars, key=(width, bits, CAP))


def _capture(fn):
    fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    return graph


class Case:
    def __init__(self, width, bits, active, high):
        self.width, self.bits = width, bits
        self.experts = 128 if width == 3584 else 256
        self.limit = 4 * torch.cuda.get_device_properties(0).multi_processor_count
        # Rotated H128 TP6, rank 0. Other geometries are full-width.
        self.widths = [128 * sum((32 * e + u) % 6 == 0 for u in range(32))
                       if width == 768 else width for e in range(active)]
        self.weights = []
        x = _make_distinct_matrix(CAP, H, torch.bfloat16, seed=654, device="cuda")
        self.x = x * 0.01
        for e, w in enumerate(self.widths):
            def scale(size, index):
                return _make_distinct_matrix(1, size, torch.float16, seed=6540 + e * 6 + index,
                                             device="cuda").flatten() * 0.25
            up = _make_dense_payload(H, w, bits, False, 65000 + e)
            down = _make_dense_payload(w, H, bits, False, 66000 + e)
            if high and e == 0:
                offset = 2**31 + 4096
                pool = torch.empty(offset + up.numel() + down.numel(), dtype=torch.uint8, device="cuda")
                pool[:128].fill_(0x5a)
                up = pool[offset:offset + up.numel()].copy_(up)
                down = pool[offset + up.numel():].copy_(down)
                assert min(up.data_ptr(), down.data_ptr()) - pool.data_ptr() > 2**31
            self.weights.append((up, scale(H, 0), scale(w, 1), down, scale(w, 2), scale(H, 3)))
        self.addresses = torch.tensor([[p.data_ptr() for p in self.weights[e % active]]
                                      for e in range(self.experts)], dtype=torch.int64, device="cuda")
        self.extents = torch.tensor([self.widths[e % active] for e in range(self.experts)],
                                    dtype=torch.int32, device="cuda")
        self.ids = torch.empty((CAP, TOP), device="cuda", dtype=torch.int32)
        self.live = torch.empty(1, device="cuda", dtype=torch.int32)
        self.nf = torch.empty(1, device="cuda", dtype=torch.uint32)
        self.source = torch.empty_like(x)
        self.target = torch.empty_like(x, dtype=torch.float32)
        self.expect = torch.empty((CAP, TOP, H), device="cuda", dtype=torch.float32)
        self.row_map = torch.arange(CAP, device="cuda", dtype=torch.int32).view(torch.uint32)
        self.gather, self.scatter = (rank.compile_ergo_exl3_route_rows_aot(ingress=i, max_rows=CAP)
                                     for i in (True, False))
        template = rank.compile_ergo_exl3_rank_aot(width=768, max_rows=CAP)
        self.refs = {w: _oracle(w, bits, template) for w in set(self.widths)}
        self.scratch = _make_rank_scratch(template, CAP, width, "cuda") if width == 768 else {
            **_make_rank_scratch(template, CAP, 768, "cuda"),
            "down_rotated": torch.empty((CAP, width), device="cuda", dtype=torch.float16),
            "partial": torch.empty((CAP, max(8 * width, ((width+1023)//1024) * H)),
                                   device="cuda", dtype=torch.float32),
            "up_accum": torch.empty((CAP, width), device="cuda", dtype=torch.float32),
            "activation": torch.empty((CAP, width), device="cuda", dtype=torch.bfloat16),
            "down_scales": torch.empty(width // 128, device="cuda", dtype=torch.float16),
        }

    def bind(self, fmt):
        self.wave = compile_ergo_exl3_wave_aot(width=self.width, experts=self.experts,
                                              bits=self.bits, max_rows=CAP, format=fmt)
        self.writer = rank.compile_ergo_exl3_partial_aot(format=fmt)
        sizes = self.wave.scratch_bytes(CAP)
        self.buf = {p.name: torch.empty(sizes[p.name] // p.dtype.itemsize, device="cuda", dtype=p.dtype)
                    for p in self.wave.operands if p.name in sizes}
        self.restored = self.buf["restored"].view_as(self.expect)
        dtype = torch.bfloat16 if fmt == "bf16" else torch.uint8
        self.out = torch.empty((CAP, TOP, self.wave.geometry["row_bytes"] // dtype.itemsize),
                               dtype=dtype, device="cuda")
        self.gold = torch.empty_like(self.out)
        self.args = (self.x, self.ids, self.addresses, self.extents, *self.buf.values(),
                     self.out, self.nf, self.live)

    def routes(self, rows, active):
        ids = torch.arange(CAP * TOP, dtype=torch.int32).reshape(CAP, TOP) % active
        self.ids.copy_(ids)
        self.live.fill_(rows)
        self.groups = [(e, (ids[:rows].flatten() == e).nonzero().flatten().to("cuda", torch.int32))
                       for e in range(active)]

    def reference(self, rows):
        for e, slots in self.groups:
            n, w = slots.numel(), self.widths[e]
            self.gather.launch(self.x, slots, self.source, scalars=(n, rows, self.limit))
            self.refs[w].launch(self.source, *self.weights[e], *self.scratch.values(), self.target,
                                scalars=(n, self.limit))
            self.scatter.launch(self.target, slots, self.expect, scalars=(n, rows, self.limit))
        self.writer.launch(self.expect, None, None, None, self.row_map, self.gold,
                           scalars=(rows, rows, self.experts, self.experts))

    def launch(self, rows):
        self.wave.launch(*self.args, scalars=(rows, self.limit))

    def check(self, graph, rows):
        self.restored.fill_(float("nan"))
        self.out.view(torch.uint8).fill_(0xa5)
        self.nf.zero_()
        before = _gpu_alloc_count()
        graph.replay()
        torch.cuda.synchronize()
        assert before == _gpu_alloc_count() and self.nf.item() == 0
        assert torch.isnan(self.restored[rows:]).all()
        assert (self.out[rows:].view(torch.uint8) == 0xa5).all()
        _assert_bits_equal(self.restored[:rows], self.expect[:rows], f"rank M={rows}")
        _assert_bits_equal(self.out[:rows], self.gold[:rows], f"wire M={rows}")

    def qualify(self):
        self.routes(CAP, TOP)
        self.reference(CAP)
        assert torch.isfinite(self.expect).all() and self.expect.abs().sum() > 0
        assert self.gold.count_nonzero() > 0
        with kernel_resolution_guard("frozen wave"):
            graph = _capture(lambda: self.launch(CAP))
            for rows in range(CAP + 1):
                self.live.fill_(rows)
                self.check(graph, rows)
            self.routes(9, TOP)
            self.x[:9].neg_()
            self.reference(9)
            self.check(graph, 9)
            self.ids[0, 1] = -1
            self.ids[1, 2] = self.experts
            graph.replay()
            assert self.restored[0, 1].count_nonzero() == self.restored[1, 2].count_nonzero() == 0
            saved = self.weights[0][-1][0].item()
            self.weights[0][-1][0] = float("inf")
            graph.replay()
            assert self.nf.item() == 1
            self.weights[0][-1][0] = saved
            self.x[:9].neg_()

    def compare(self, m, flusher, repeats):
        active = ACTIVE[m - 1]
        self.routes(m, active)
        self.nf.zero_()
        with kernel_resolution_guard("frozen timing"):
            ref = _capture(lambda: self.reference(m))
            test = _capture(lambda: self.launch(m))
            self.check(test, m)
            stats = time_interleaved_graphs({"rank": ref, "wave": test}, flusher,
                                            warmup=2, repeats=repeats)
        size = sum(self.widths[:active]) * H * self.bits // 4
        print(json.dumps(dict(m=m, active=active, bits=self.bits, width=self.width,
                              format=self.wave.geometry["format"], weight_bytes=size,
                              rank_us=stats["rank"]["median_us"] / active,
                              wave_us=stats["wave"]["median_us"] / active,
                              gbs=size / stats["wave"]["median_us"] / 1000, samples=stats)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", type=int, nargs="+", default=[768, 3584])
    parser.add_argument("--bits", type=int, nargs="+", default=[4, 6, 8])
    parser.add_argument("--formats", nargs="+", default=["bf16", "i8", "fp8", "nvfp4r"])
    parser.add_argument("--rows", type=int, choices=range(1, 10), nargs="+", default=list(range(1, 10)))
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    print(query_gpu_telemetry(), flush=True)
    flusher = L2Flusher(64 << 20)
    for w in args.widths:
        for b in args.bits:
            case = Case(w, b, max(ACTIVE[m - 1] for m in args.rows), high=True)
            for fmt in args.formats:
                case.bind(fmt)
                case.qualify()
                print("PASS", w, b, fmt, "rank+wire, M0..64, mutated replay, >2GiB, nonfinite",
                      query_gpu_telemetry(), flush=True)
                for m in args.rows:
                    case.compare(m, flusher, args.repeats)
            del case
    print(query_gpu_telemetry(), flush=True)


if __name__ == "__main__":
    main()
