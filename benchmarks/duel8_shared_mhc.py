"""Duel #8 shared-family check: the mHC programs of the other families that share kernels with ERNIE.

One process measures one source tree (``--path``); a driver runs the trees in rotating order and
``merge`` pairs the runs. Per family, row count and op it records

  * the warm time of a CUDA graph of several launches (microseconds per launch),
  * a SHA-256 of the output bits on fixed inputs (equal digests across trees = bitwise equal),
  * for post and head, the error against a float64 reference (a tree whose bits moved is still
    held to one BF16 ULP).

``sanitize`` launches every family and op at a few small row counts without timing, for a
compute-sanitizer run of the process.

Families: DeepSeek V4 Pro (7168), GLM 5.3 Flash (4096) and DeepSeek V4 Flash (4096) AOT programs
(pre, post_pre, post, head), the prepared b12x API at 5120 (pre, post, head) and the Hy4 Flash
head (3072). The timing loop follows the Round 1 harness of the other entrant so the numbers
are comparable with its report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

try:
    import torch
except ModuleNotFoundError:  # merge runs without it
    torch = None

ROWS = (1, 16, 64, 128, 1024, 2752)
SANITIZE_ROWS = (1, 5, 33, 70)
TIMED = True


def bits(value: torch.Tensor) -> torch.Tensor:
    return value.contiguous().view(torch.int16 if value.dtype == torch.bfloat16 else torch.int32)


def digest(*values: torch.Tensor) -> str:
    h = hashlib.sha256()
    for value in values:
        h.update(bits(value).cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def graph_reps(rows: int) -> int:
    return 16 if rows <= 128 else 4 if rows <= 1024 else 2


def time_graph(fn, rows: int, *, replays: int = 40) -> float:
    """Median microseconds per launch over warm replays of a graph of several launches."""
    if not TIMED:
        return 0.0
    reps = graph_reps(rows)
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(replays):
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        samples.append(a.elapsed_time(b) * 1000.0 / reps)
    g.reset()
    return statistics.median(samples)


def bf16_error(actual: torch.Tensor, expected: torch.Tensor) -> dict:
    """Error of a BF16 output against float64, in units of the one-ULP bar (1/128 relative)."""
    a, e = actual.double(), expected
    bound = 2e-6 * e.abs().max() + e.abs() / 128
    return dict(worst_of_bound=float(((a - e).abs() / bound).max()),
                mismatch=float((actual != e.to(torch.bfloat16)).double().mean()),
                finite=bool(torch.isfinite(actual.float()).all()))


def oracle_post(x, residual, post, comb):
    return torch.einsum("tij,tih->tjh", comb.double(), residual.double()) \
        + post.double().unsqueeze(-1) * x.double().unsqueeze(1)


def oracle_head(residual, fn, scale, base, norm, collapsed, *, rms_eps, hc_eps, norm_eps):
    """``fn`` is [4, 4H]. The final norm is referenced on the stored BF16 collapse."""
    r = residual.double()
    flat = r.flatten(1)
    mix = flat @ fn.double().t() * torch.rsqrt(flat.square().mean(-1, keepdim=True) + rms_eps)
    pre = torch.sigmoid(mix * scale.double() + base.double()) + hc_eps
    ref = (pre.unsqueeze(-1) * r).sum(dim=1)
    kept = collapsed.double()
    out = kept * torch.rsqrt(kept.square().mean(-1, keepdim=True) + norm_eps) * norm.double()
    return ref, out


def inputs(h: int, rows: int):
    gen = torch.Generator(device="cpu").manual_seed(h)

    def rand(*shape, std, dtype=torch.float32):
        return (torch.randn(shape, generator=gen) * std).to(dtype).cuda().contiguous()

    d = dict(
        residual=rand(rows, 4, h, std=0.3, dtype=torch.bfloat16),
        x=rand(rows, h, std=0.3, dtype=torch.bfloat16),
        fn=rand(24, 4 * h, std=0.02),
        scale=torch.tensor([0.08, 0.05, 0.3], dtype=torch.float32, device="cuda"),
        base=rand(24, std=0.3),
        fn_head=rand(4, 4 * h, std=0.02),
        scale_head=torch.tensor([0.1], dtype=torch.float32, device="cuda"),
        base_head=rand(4, std=0.3),
    )
    d["norm"] = (1.0 + 0.1 * torch.randn((h,), generator=gen)).to(torch.bfloat16).cuda()
    d["prev_post"] = (2.0 * torch.sigmoid(torch.randn((rows, 4), generator=gen))).cuda()
    d["prev_comb"] = torch.softmax(torch.randn((rows, 4, 4), generator=gen) * 1.5, dim=-1).cuda()
    return d


class Outputs:
    def __init__(self, h: int, rows: int):
        nan = float("nan")
        self.residual_out = torch.full((rows, 4, h), nan, dtype=torch.bfloat16, device="cuda")
        self.post = torch.full((rows, 4), nan, dtype=torch.float32, device="cuda")
        self.comb = torch.full((rows, 4, 4), nan, dtype=torch.float32, device="cuda")
        self.y = torch.full((rows, h), nan, dtype=torch.bfloat16, device="cuda")
        self.collapsed = torch.full((rows, h), nan, dtype=torch.bfloat16, device="cuda")
        self.head_out = torch.full((rows, h), nan, dtype=torch.bfloat16, device="cuda")

    def poison(self):
        for value in vars(self).values():
            value.fill_(float("nan"))


def measure(launchers: dict, d: dict, o: Outputs, rows_list, head_eps: dict) -> dict:
    """``launchers[op](rows)`` launches the op; returns per rows, per op: us, digest, oracle error.
    ``head_eps``: the family's head epsilons (rms_eps, hc_eps, norm_eps)."""
    result = {}
    produced = dict(pre=("post", "comb", "y"), post_pre=("residual_out", "post", "comb", "y"),
                    post=("residual_out",), head=("collapsed", "head_out"))
    for rows in rows_list:
        cell = {}
        for op, launch in launchers.items():
            o.poison()
            launch(rows)
            torch.cuda.synchronize()
            got = [getattr(o, name)[:rows].clone() for name in produced[op]]
            entry = dict(sha=digest(*got))
            if op == "post":
                want = oracle_post(d["x"][:rows], d["residual"][:rows], d["prev_post"][:rows], d["prev_comb"][:rows])
                entry["oracle"] = dict(out=bf16_error(got[0], want))
            elif op == "head":
                pick = slice(0, min(rows, 256))
                collapsed, out = oracle_head(d["residual"][pick], d["fn_head"], d["scale_head"], d["base_head"],
                                             d["norm"], got[0][pick], **head_eps)
                entry["oracle"] = dict(collapsed=bf16_error(got[0][pick], collapsed),
                                       out=bf16_error(got[1][pick], out))
            entry["us"] = time_graph(lambda rows=rows, launch=launch: launch(rows), rows)
            cell[op] = entry
        result[str(rows)] = cell
        print("DUEL8_SHARED_ROW " + json.dumps(dict(rows=rows, **{op: round(v["us"], 2) for op, v in cell.items()})),
              flush=True)
    return result


def aot_family(geometry, rows_list) -> dict:
    from b12x.integration.cuteafd import dsv4_mhc

    h = geometry.hidden
    max_rows = max(rows_list)
    p_pre = dsv4_mhc.compile_dsv4_mhc_pre_aot(geometry)
    p_dec = dsv4_mhc.compile_dsv4_mhc_post_pre_aot(geometry, max_rows=64)
    p_blk = dsv4_mhc.compile_dsv4_mhc_post_pre_aot(geometry, max_rows=4096)
    p_post = dsv4_mhc.compile_dsv4_mhc_post_aot(geometry)
    p_head = dsv4_mhc.compile_dsv4_mhc_head_aot(geometry, store_collapsed=True)
    d, o = inputs(h, max_rows), Outputs(h, max_rows)
    scratch = torch.empty((p_pre.scratch_bytes(max_rows)["scratch"] // 4,), dtype=torch.float32, device="cuda")
    weights = (d["fn"], d["scale"], d["base"], d["norm"])
    launchers = dict(
        pre=lambda rows: p_pre.launch(d["residual"], *weights, o.post, o.comb, o.y, scratch, scalars=(rows,)),
        post_pre=lambda rows: (p_dec if rows <= 64 else p_blk).launch(
            d["x"], d["residual"], d["prev_post"], d["prev_comb"], *weights, o.residual_out, o.post, o.comb, o.y,
            scratch, scalars=(rows,)),
        post=lambda rows: p_post.launch(d["x"], d["residual"], d["prev_post"], d["prev_comb"], o.residual_out,
                                        scalars=(rows,)),
        head=lambda rows: p_head.launch(d["residual"], d["fn_head"], d["scale_head"], d["base_head"], d["norm"],
                                        o.collapsed, o.head_out, scalars=(rows,)),
    )
    eps = dict(rms_eps=geometry.norm_eps, hc_eps=geometry.hc_eps, norm_eps=geometry.norm_eps)
    return measure(launchers, d, o, rows_list, eps)


def prepared_5120(rows_list) -> dict:
    """The prepared b12x API at hidden 5120: pre, post, head."""
    from b12x.norm import mhc
    from b12x.preparation import FrozenMapping, PreparedCall, prepare_default

    h, dev = 5120, torch.device("cuda")
    max_rows = max(rows_list)
    d, o = inputs(h, max_rows), Outputs(h, max_rows)
    caps = mhc.Caps(device=dev, max_tokens=max_rows, hidden_size=h, split_k=h // 64)
    plan_post = mhc.plan(caps, invocation=FrozenMapping({"operation": "post", "output_mode": "provided"}))
    prepare_default(plan_post.request(name="post5120", prepare_call=lambda state: PreparedCall(run=lambda: None)))
    plan_pre = mhc.plan(caps, invocation=FrozenMapping({
        "operation": "pre", "output_mode": "provided", "expanded_residual": True,
        "has_norm_weight": True, "norm_weight_dtype": "bfloat16",
        "rms_eps": 1e-6, "hc_eps": 1e-6, "sinkhorn_iters": 20, "norm_eps": 1e-6,
    }))
    prepare_default(plan_pre.request(name="pre5120", prepare_call=lambda state: PreparedCall(run=lambda: None)))
    spec = plan_pre.scratch_specs()[0]
    scratch = torch.empty(spec.shape, dtype=spec.dtype, device=dev)

    def pre(rows):
        binding = mhc.bind(plan_pre, scratch=scratch, tokens=rows, out=o.residual_out[:rows], post=o.post[:rows],
                           comb=o.comb[:rows], y=o.y[:rows])
        mhc.run_pre(d["residual"][:rows], d["fn"], d["scale"], d["base"], rms_eps=1e-6, hc_eps=1e-6,
                    sinkhorn_iters=20, norm_weight=d["norm"], norm_eps=1e-6, binding=binding)

    def head(rows):
        mhc.run_head(d["residual"][:rows], d["fn_head"], d["scale_head"], d["base_head"], d["norm"], rms_eps=1e-6,
                     hc_eps=1e-6, norm_eps=1e-6, out=o.head_out[:rows])
        o.collapsed[:rows].zero_()  # run_head returns only the normalized output

    launchers = dict(
        pre=pre,
        post=lambda rows: mhc.run_post(d["x"][:rows], d["residual"][:rows], d["prev_post"][:rows],
                                       d["prev_comb"][:rows], plan=plan_post, out=o.residual_out[:rows]),
        head=head,
    )
    result = {}
    for rows in rows_list:
        cell = {}
        for op, launch in launchers.items():
            o.poison()
            launch(rows)
            torch.cuda.synchronize()
            names = dict(pre=("post", "comb", "y"), post=("residual_out",), head=("head_out",))[op]
            got = [getattr(o, name)[:rows].clone() for name in names]
            entry = dict(sha=digest(*got))
            if op == "post":
                want = oracle_post(d["x"][:rows], d["residual"][:rows], d["prev_post"][:rows], d["prev_comb"][:rows])
                entry["oracle"] = dict(out=bf16_error(got[0], want))
            if op == "head":
                timed = lambda rows=rows: mhc.run_head(
                    d["residual"][:rows], d["fn_head"], d["scale_head"], d["base_head"], d["norm"], rms_eps=1e-6,
                    hc_eps=1e-6, norm_eps=1e-6, out=o.head_out[:rows])
            else:
                timed = lambda rows=rows, launch=launch: launch(rows)
            entry["us"] = time_graph(timed, rows)
            cell[op] = entry
        result[str(rows)] = cell
        print("DUEL8_SHARED_ROW " + json.dumps(dict(rows=rows, **{op: round(v["us"], 2) for op, v in cell.items()})),
              flush=True)
    return result


def hy4_head(rows_list) -> dict:
    from b12x.integration.cuteafd import hy4_ihc

    h = 3072
    max_rows = max(rows_list)
    program = hy4_ihc.compile_hy4_hc_head_aot(hy4_ihc.HY4_FLASH_IHC, store_collapsed=True)
    d, o = inputs(h, max_rows), Outputs(h, max_rows)
    launchers = dict(head=lambda rows: program.launch(
        d["residual"], d["fn_head"], d["scale_head"], d["base_head"], d["norm"], o.collapsed, o.head_out,
        scalars=(rows,)))
    g = hy4_ihc.HY4_FLASH_IHC
    return measure(launchers, d, o, rows_list, dict(rms_eps=g.rms_eps, hc_eps=g.hc_eps, norm_eps=g.rms_eps))


def run(output: Path, rows_list=ROWS):
    from b12x.integration.cuteafd import FLASH, GLM53_FLASH, PRO, glmf

    report = {}
    for label, thunk in (
        ("dsv4_pro_h7168", lambda: aot_family(PRO, rows_list)),
        ("glmf_h4096", lambda: aot_family(glmf.mhc_geometry(GLM53_FLASH), rows_list)),
        ("dsv4_flash_h4096", lambda: aot_family(FLASH, rows_list)),
        ("b12x_h5120", lambda: prepared_5120(rows_list)),
        ("hy4_h3072", lambda: hy4_head(rows_list)),
    ):
        print("DUEL8_SHARED " + label, flush=True)
        report[label] = thunk()
        output.write_text(json.dumps(report, indent=1) + "\n")
    return report


def merge(directory: Path, arms: list, rounds: int) -> None:
    """Markdown tables from ``<arm>-<round>.json``: paired medians against the first two arms."""
    runs = {arm: [json.loads((directory / f"{arm}-{r}.json").read_text()) for r in range(rounds)] for arm in arms}
    cand = arms[-1]
    worst = {}
    for family in runs[cand][0]:
        print(f"\n**{family}** (warm us per launch, median of {rounds} rotations; speedup = paired median)\n")
        print("| M | op | " + " | ".join(arms) + " | " + " | ".join(f"{cand} vs {a}" for a in arms[:-1])
              + " | bits vs " + " / ".join(arms[:-1]) + " | float64 (worst / 1-ULP bar) |")
        print("|---|---|" + "---|" * (len(arms) + len(arms) - 1 + 2))
        for rows in runs[cand][0][family]:
            for op in runs[cand][0][family][rows]:
                us = {arm: [run[family][rows][op]["us"] for run in runs[arm]] for arm in arms}
                med = {arm: statistics.median(v) for arm, v in us.items()}
                ratio = {a: statistics.median(b / c for b, c in zip(us[a], us[cand])) for a in arms[:-1]}
                sha = {arm: {run[family][rows][op]["sha"] for run in runs[arm]} for arm in arms}
                same = ["yes" if sha[a] == sha[cand] and len(sha[cand]) == 1 else "no" for a in arms[:-1]]
                oracle = runs[cand][0][family][rows][op].get("oracle")
                err = "" if oracle is None else ", ".join(f"{k} {v['worst_of_bound']:.2f}" for k, v in oracle.items())
                if oracle is not None:
                    for v in oracle.values():
                        worst[family] = max(worst.get(family, 0.0), v["worst_of_bound"])
                        assert v["finite"]
                print(f"| {rows} | {op} | " + " | ".join(f"{med[a]:.2f}" for a in arms) + " | "
                      + " | ".join(f"**{ratio[a]:.2f}x**" for a in arms[:-1]) + f" | {' / '.join(same)} | {err} |")
    print("\nworst float64 error of post and head outputs, as a fraction of the one-BF16-ULP bar: "
          + ", ".join(f"{k} {v:.2f}" for k, v in worst.items()))


def sanitize():
    """Small launches of every family and op for a compute-sanitizer run of this process."""
    global TIMED
    TIMED = False
    report = run(Path("/dev/null"), SANITIZE_ROWS)
    for family, cells in report.items():
        for rows, cell in cells.items():
            for op, entry in cell.items():
                for name, error in entry.get("oracle", {}).items():
                    if not error["finite"] or error["worst_of_bound"] > 1.0:
                        raise SystemExit(f"{family} {op} rows={rows} {name}: {error}")
        print("DUEL8_SHARED_SANITIZE " + json.dumps(dict(family=family, rows=SANITIZE_ROWS, ops=list(cell))),
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="role", required=True)
    z = sub.add_parser("sanitize")
    z.add_argument("--path", required=True)
    r = sub.add_parser("run")
    r.add_argument("--path", required=True, help="source root of the tree to measure")
    r.add_argument("--output", type=Path, required=True)
    m = sub.add_parser("merge")
    m.add_argument("--dir", type=Path, required=True)
    m.add_argument("--arms", default="base,neon,cand")
    m.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if args.role == "sanitize":
        sys.path.insert(0, args.path)
        sanitize()
    elif args.role == "run":
        sys.path.insert(0, args.path)
        run(args.output)
    else:
        merge(args.dir, args.arms.split(","), args.rounds)


if __name__ == "__main__":
    main()
