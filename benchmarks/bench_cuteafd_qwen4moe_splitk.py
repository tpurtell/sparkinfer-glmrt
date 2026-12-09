#!/usr/bin/env python3
"""Time Qwen4 MoE's decode projection sites: the #552 stage 1 route against fixed split-K with a fold
epilogue (``_qwen4moe_splitk``), and re-time HC up's tiles.

Sites (one program per arm, each the projection plus the kernel that consumes it):

  hc_down    [260, 8192] + Qwen4HcGate          vs split-K + FoldHcGate
  o_proj     [2048, 4096]                       vs split-K + FoldBf16       (GDN and attention)
  gate_up    [1025, 2048] + Qwen4SwiGLU         vs split-K + FoldSwiGLU     (shared expert)
  down       [2048, 512] + Qwen4SharedGate      vs split-K + FoldSharedGate (shared expert)
  router     V41RouterScores + BF16 rounding    vs split-K + FoldScores
  hc_up      [8192, 256] stage 1 tiles          vs other exact tiles (same bits)

Timing: back-to-back launches. Each launch reads a different copy of the weights (at least 256 MiB
of copies, so every launch is L2-cold, as in a decode step), ``--launches`` of them queued behind a
GPU sleep and timed together with CUDA events; the median of ``--iters`` such batches divided by the
launch count. This resolves differences below the ~2 us event-timer step of single-launch timing.

Checks per split arm: batch invariance (each row of a ``rows``-row launch equals the same row run
alone, at every row count, including past the decode tiles), and the largest deviation of the BF16
outputs from an FP32 reference, against the stage 1 route's own deviation. HC up candidates must give
stage 1's bits.

  python benchmarks/bench_cuteafd_qwen4moe_splitk.py [--json out.json] [--sites hc_down,...]
      [--rows 1,2,4,8,16] [--iters 15] [--launches 64] [--compile-only]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

SPLITS = {"hc_down": (4, 8, 16), "o_proj": (2, 4, 8), "gate_up": (2, 4, 8), "down": (2, 4), "router": (2, 4, 8)}
PER_STEP = {"hc_down": 80, "o_proj": 40, "gate_up": 40, "down": 40, "router": 40, "hc_up": 81}
# Stage 1's 16-row HC up tile is 64n/w4 with 9 stages; K = 256 is only four 64-wide K tiles.
_UP_REST = ((32, 2, 2, 32, 64, 8), (64, 2, 2, 64, 64, 6))
HC_UP_TILES = (
    None,  # stage 1 table
    ((16, 1, 4, 16, 64, 4, 64),) + _UP_REST,
    ((16, 1, 4, 16, 64, 6, 64),) + _UP_REST,
    ((16, 1, 2, 16, 32, 4, 64),) + _UP_REST,
    ((16, 1, 1, 16, 16, 4, 64),) + _UP_REST,
)
CHECK_ROWS = (1, 2, 5, 8, 16, 33, 64, 100)


def _ptr(dtype, address, align=16):
    import cutlass.cute as cute

    return cute.make_ptr(dtype, address, cute.AddressSpace.gmem, assumed_align=align)


def build_arms(site: str):
    """[(label, program, outputs)] for one site: stage 1 first."""
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Int64

    from b12x.gemm.bf16_gemv._skinny import TmaBf16Projection
    from b12x.integration.cuteafd import _qwen4moe_splitk as sk
    from b12x.integration.cuteafd._common import QWEN4_MOE as g, Operand, Scalar, compile_program, qwen4moe_decode_tiles
    from b12x.integration.cuteafd._qwen4_kernels import Qwen4HcGate, Qwen4SharedGate, Qwen4SwiGLU

    bf16, f32 = cutlass.BFloat16, cutlass.Float32
    h, c, r, i = g.hidden, g.hc_width, g.hc_lowrank, g.shared_inter
    shapes = {"hc_down": (r + g.hc_count, c), "o_proj": (h, 4096), "gate_up": (2 * i + 1, h),
              "down": (h, i), "router": (g.routed_experts, h), "hc_up": (c, r)}
    n, k = shapes[site]
    table = qwen4moe_decode_tiles(n, k)
    x_op = Operand("x", torch.bfloat16, f"[rows,{k}]")
    w_op = Operand("w", torch.bfloat16, f"[{n},{k}]")
    scratch_op = Operand("scratch", torch.uint8, "[bytes]", "scratch")
    arms = []

    def compile_arm(label, launch, outs):
        prog = compile_program(launch, name=f"bench_qwen4moe_splitk_{site}",
                               operands=(x_op, w_op, *outs, scratch_op), scalars=(Scalar("rows"),),
                               key=(site, label) + launch.key())
        arms.append((label, prog, outs))

    if site == "hc_up":
        out = (Operand("out", torch.bfloat16, f"[rows,{n}]", "out"),)
        for tiles in HC_UP_TILES:
            proj = TmaBf16Projection(n, k, tiles_by_rows=table if tiles is None else tiles)

            class Up:
                def key(self, p=proj):
                    return p.key()

                @cute.jit
                def __call__(self, x, w, out, scratch, rows: Int32, stream, p=proj):
                    p(x, w, out, rows, stream)

            compile_arm("stage1" if tiles is None else f"{tiles[0][4]}n/w{tiles[0][2]}/s{tiles[0][5]}", Up(), out)
        return n, k, arms

    if site == "hc_down":
        outs = (Operand("a", torch.bfloat16, f"[rows,{r}]", "out"),
                Operand("inject", torch.bfloat16, f"[rows,{g.hc_count}]", "out", align=2))
        proj = TmaBf16Projection(n, k, tiles_by_rows=table)
        gate = Qwen4HcGate(r, g.hc_count, True)

        class Stage1:
            def key(self):
                return proj.key()

            @cute.jit
            def __call__(self, x, w, a, inject, scratch, rows: Int32, stream):
                d = _ptr(bf16, Int64(scratch.toint()))
                proj(x, w, d, rows, stream)
                gate._launch(d, a, inject, rows, stream)

        compile_arm("stage1", Stage1(), outs)
        for s in SPLITS[site]:
            split = sk.SplitKBf16Projection(n, k, s, table)
            fold = sk.FoldHcGate(r, g.hc_count, s)

            class Split:
                def key(self, sp=split):
                    return sp.key()

                @cute.jit
                def __call__(self, x, w, a, inject, scratch, rows: Int32, stream, sp=split, fo=fold):
                    p = _ptr(f32, Int64(scratch.toint()))
                    sp(x, w, p, rows, stream)
                    fo._launch(p, a, inject, rows, stream)

            compile_arm(f"split{s}", Split(), outs)
        return n, k, arms

    if site == "o_proj":
        outs = (Operand("out", torch.bfloat16, f"[rows,{n}]", "out"),)
        proj = TmaBf16Projection(n, k, tiles_by_rows=table)

        class Stage1:
            def key(self):
                return proj.key()

            @cute.jit
            def __call__(self, x, w, out, scratch, rows: Int32, stream):
                proj(x, w, out, rows, stream)

        compile_arm("stage1", Stage1(), outs)
        for s in SPLITS[site]:
            split = sk.SplitKBf16Projection(n, k, s, table)
            fold = sk.FoldBf16(n, s)

            class Split:
                def key(self, sp=split):
                    return sp.key()

                @cute.jit
                def __call__(self, x, w, out, scratch, rows: Int32, stream, sp=split, fo=fold):
                    p = _ptr(f32, Int64(scratch.toint()))
                    sp(x, w, p, rows, stream)
                    fo._launch(p, out, rows, stream)

            compile_arm(f"split{s}", Split(), outs)
        return n, k, arms

    if site == "gate_up":
        outs = (Operand("hidden", torch.bfloat16, f"[rows,{i}]", "out"),
                Operand("gate_logit", torch.bfloat16, "[rows]", "out", align=2))
        proj = TmaBf16Projection(n, k, tiles_by_rows=table)
        swiglu = Qwen4SwiGLU(i, n)

        class Stage1:
            def key(self):
                return proj.key()

            @cute.jit
            def __call__(self, x, w, hidden, gate_logit, scratch, rows: Int32, stream):
                gu = _ptr(bf16, Int64(scratch.toint()))
                proj(x, w, gu, rows, stream)
                swiglu._launch(gu, hidden, rows, stream)

        compile_arm("stage1", Stage1(), outs)
        for s in SPLITS[site]:
            split = sk.SplitKBf16Projection(n, k, s, table)
            fold = sk.FoldSwiGLU(i, s)

            class Split:
                def key(self, sp=split):
                    return sp.key()

                @cute.jit
                def __call__(self, x, w, hidden, gate_logit, scratch, rows: Int32, stream, sp=split, fo=fold):
                    p = _ptr(f32, Int64(scratch.toint()))
                    sp(x, w, p, rows, stream)
                    fo._launch(p, hidden, gate_logit, rows, stream)

            compile_arm(f"split{s}", Split(), outs)
        return n, k, arms

    if site == "down":
        outs = (Operand("out", torch.bfloat16, f"[rows,{n}]", "out"),
                Operand("gate_logit", torch.bfloat16, "[rows]", align=2))
        proj = TmaBf16Projection(n, k, tiles_by_rows=table)
        # Stage 1 reads the logit from column 2I of the gate/up rows; here a one-column array.
        scale = Qwen4SharedGate(n, 1, 0)

        class Stage1:
            def key(self):
                return proj.key()

            @cute.jit
            def __call__(self, x, w, out, gate_logit, scratch, rows: Int32, stream):
                o = _ptr(bf16, Int64(scratch.toint()))
                proj(x, w, o, rows, stream)
                scale._launch(gate_logit, o, out, rows, stream)

        compile_arm("stage1", Stage1(), outs)
        for s in SPLITS[site]:
            split = sk.SplitKBf16Projection(n, k, s, table)
            fold = sk.FoldSharedGate(n, s)

            class Split:
                def key(self, sp=split):
                    return sp.key()

                @cute.jit
                def __call__(self, x, w, out, gate_logit, scratch, rows: Int32, stream, sp=split, fo=fold):
                    p = _ptr(f32, Int64(scratch.toint()))
                    sp(x, w, p, rows, stream)
                    fo._launch(p, gate_logit, out, rows, stream)

            compile_arm(f"split{s}", Split(), outs)
        return n, k, arms

    if site == "router":
        from b12x.integration.cuteafd.qwen4moe_core import _RouterScores

        outs = (Operand("logits", torch.float32, f"[rows,{n}]", "out"),)
        router = _RouterScores(g)

        class Stage1:
            def key(self):
                return ("v41_router_scores",)

            @cute.jit
            def __call__(self, x, w, logits, scratch, rows: Int32, stream):
                router._launch(x, w, logits, rows, stream)

        compile_arm("stage1", Stage1(), outs)
        tiles = qwen4moe_decode_tiles(256, 8192)  # the 256-row HC final-mixer tiles
        for s in SPLITS[site]:
            split = sk.SplitKBf16Projection(n, k, s, tiles)
            fold = sk.FoldScores(n, s)

            class Split:
                def key(self, sp=split):
                    return sp.key()

                @cute.jit
                def __call__(self, x, w, logits, scratch, rows: Int32, stream, sp=split, fo=fold):
                    p = _ptr(f32, Int64(scratch.toint()))
                    sp(x, w, p, rows, stream)
                    fo._launch(p, logits, rows, stream)

            compile_arm(f"split{s}", Split(), outs)
        return n, k, arms
    raise ValueError(site)


def reference(site: str, x: torch.Tensor, w: torch.Tensor, extra: dict) -> torch.Tensor:
    """FP32 reference of the site's first output (BF16 rounding at the model's points)."""
    from b12x.integration.cuteafd._common import QWEN4_MOE as g

    y = x.float() @ w.float().T
    if site == "hc_down":
        d = y.bfloat16().float()
        return torch.nn.functional.silu((d[:, :g.hc_lowrank] / g.hc_count).bfloat16().float()).bfloat16()
    if site == "gate_up":
        d = y.bfloat16().float()
        i = g.shared_inter
        return (torch.nn.functional.silu(d[:, :i]).bfloat16().float() * d[:, i:2 * i]).bfloat16()
    if site == "down":
        gl = torch.sigmoid(extra["gate_logit"].float()).bfloat16().float()
        return (gl[:, None] * y.bfloat16().float()).bfloat16()
    if site == "router":
        return y.bfloat16().float()
    return y.bfloat16()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--sites", default="hc_down,o_proj,gate_up,down,router,hc_up")
    parser.add_argument("--rows", default="1,2,4,8,16")
    parser.add_argument("--iters", type=int, default=15)
    parser.add_argument("--launches", type=int, default=64)
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    sites = args.sites.split(",")
    rows_list = [int(v) for v in args.rows.split(",")]

    if args.compile_only:
        from b12x._lib.aot_target import describe_target

        describe_target(120)
        total = 0
        for site in sites:
            _, _, arms = build_arms(site)
            total += len(arms)
            print(f"{site}: {[a[0] for a in arms]}", flush=True)
        print(f"compiled {total} programs")
        return 0

    dev = "cuda"
    gen = torch.Generator(device=dev).manual_seed(0)
    props = torch.cuda.get_device_properties(0)
    results, status = [], "passed"
    max_rows = max(max(rows_list), max(CHECK_ROWS))
    for site in sites:
        n, k, arms = build_arms(site)
        copies = max(4, min(96, (256 << 20) // (n * k * 2) + 1))
        ws = [(torch.randn((n, k), generator=gen, device=dev) / (k ** 0.5)).bfloat16() for _ in range(copies)]
        x = torch.randn((max_rows, k), generator=gen, device=dev).bfloat16()
        extra = {"gate_logit": torch.randn((max_rows,), generator=gen, device=dev).bfloat16()}
        scratch = torch.zeros(16 * max_rows * max(n, 2048) * 4 + (1 << 20), dtype=torch.uint8, device=dev)

        def outputs_for(arm, rows):
            outs = []
            for op in arm[2]:
                shape = [rows if d == "rows" else int(d) for d in op.shape.strip("[]").split(",")]
                if op.name == "gate_logit" and site == "down":
                    outs.append(extra["gate_logit"][:rows].clone())
                else:
                    outs.append(torch.full(shape, float("nan"), dtype=op.dtype, device=dev))
            return outs

        def launch(arm, rows, w, outs):
            arm[1].launch(x[:rows], w, *outs, scratch, scalars=(rows,))

        print(f"\n[{site}] [{n}, {k}] x{PER_STEP[site]} a C1 step; {copies} weight copies", flush=True)
        # Correctness: batch invariance and deviation from FP32.
        ref = reference(site, x[:max(CHECK_ROWS)], ws[0], {"gate_logit": extra["gate_logit"][:max(CHECK_ROWS)]})
        checks = {}
        base_rows = {}

        def bits(t):
            return t.contiguous().view(torch.int32 if t.dtype == torch.float32 else torch.int16)

        for arm in arms:
            outs_full = outputs_for(arm, max(CHECK_ROWS))
            launch(arm, max(CHECK_ROWS), ws[0], outs_full)
            torch.cuda.synchronize()
            first = outs_full[0].float()
            invariant = not bool(torch.isnan(first).any())
            for rows in CHECK_ROWS:
                outs = outputs_for(arm, rows)
                launch(arm, rows, ws[0], outs)
                torch.cuda.synchronize()
                if not torch.equal(bits(outs[0]), bits(outs_full[0][:rows])):
                    invariant = False
            dev_ulp = (first - ref.float()).abs().max().item()
            rel = ((first - ref.float()).abs() / ref.float().abs().clamp_min(1e-3)).max().item()
            if site == "hc_up":
                base = base_rows.setdefault("stage1", outs_full[0].clone())
                same = bool(torch.equal(bits(base), bits(outs_full[0])))
            else:
                same = None
            checks[arm[0]] = {"batch_invariant": invariant, "max_abs_vs_fp32": dev_ulp, "max_rel_vs_fp32": rel,
                              "same_bits_as_stage1": same}
            if not invariant or same is False:
                status = "failed"
        # Timing.
        for rows in rows_list:
            line = f"  rows {rows:3d}:"
            per_arm = {}
            outs_by_arm = [outputs_for(arm, rows) for arm in arms]
            for arm, outs in zip(arms, outs_by_arm):
                for w in ws[:2]:
                    launch(arm, rows, w, outs)
            torch.cuda.synchronize()
            samples = {arm[0]: [] for arm in arms}
            for _ in range(args.iters):
                for arm, outs in zip(arms, outs_by_arm):
                    torch.cuda._sleep(5_000_000)
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    for j in range(args.launches):
                        launch(arm, rows, ws[j % copies], outs)
                    end.record()
                    end.synchronize()
                    samples[arm[0]].append(start.elapsed_time(end) * 1000.0 / args.launches)
            for arm in arms:
                t = sorted(samples[arm[0]])
                per_arm[arm[0]] = (t[len(t) // 2], t[0])
                results.append({"site": site, "shape": [n, k], "rows": rows, "arm": arm[0],
                                "us": round(t[len(t) // 2], 3), "min_us": round(t[0], 3), **checks[arm[0]]})
            s1 = per_arm[arms[0][0]][0]
            best = min(per_arm.items(), key=lambda kv: kv[1][0])
            line += f" stage1 {s1:7.2f}" + "".join(f"  {a} {v[0]:7.2f}" for a, v in per_arm.items() if a != "stage1")
            line += f"  | best {best[0]} {best[1][0]:.2f} us ({(s1 - best[1][0]) * PER_STEP[site]:.0f} us/C1 step)"
            print(line, flush=True)
        for label, c in checks.items():
            print(f"  {label}: invariant={c['batch_invariant']} max|d| vs fp32={c['max_abs_vs_fp32']:.3e} "
                  f"rel={c['max_rel_vs_fp32']:.3e}" + ("" if c["same_bits_as_stage1"] is None
                                                       else f" same_bits={c['same_bits_as_stage1']}"), flush=True)
    report = {"benchmark": "bench_cuteafd_qwen4moe_splitk", "command": sys.argv, "device": props.name,
              "sms": props.multi_processor_count, "iters": args.iters, "launches": args.launches,
              "timing": "back-to-back L2-cold launches (rotating weight copies), median batch / launches",
              "status": status, "results": results}
    if args.json is not None:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    return 0 if status == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
