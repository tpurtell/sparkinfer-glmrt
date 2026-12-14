"""GB10 / SM121 timing of the grouped Ergo EXL3 Spark reply writers (CuteAFD #804).

One grouped TP6 prefill wave writes ``region_rows * 8`` route records from BF16 rotated FC2
``[rows, 8, 8192]``. This times, per wave, the production i8 epilogue, the checked i6 writers
(plain and with the RFC #573 mean direction) and the fused production i6 writers, checks every
i6 production record byte for byte against its checked writer first, and reports the time and
the effective DRAM rate (FC2 + svh/q reads + record writes).

Default shape: 2752 region rows (PREFILL_ROWS=2752, the ergo781-pair-outer packet), all 256
experts resident (TP6), every route valid.
"""
from __future__ import annotations

import argparse
import json
import statistics

import torch

HIDDEN, TOPK, EXPERTS = 8192, 8, 256


def _inputs(rows: int, seed: int, device):
    g = torch.Generator().manual_seed(seed)
    scale = torch.exp2(-torch.randint(0, 12, (rows, TOPK, 1), generator=g).float())
    fc2 = (torch.randn(rows, TOPK, HIDDEN, generator=g) * scale).bfloat16().to(device)
    svh = (torch.rand(EXPERTS, HIDDEN, generator=g) * 1.5 + 0.25).half().to(device)
    ids = torch.randint(0, EXPERTS, (rows, TOPK), generator=g, dtype=torch.int32).to(device)
    expert_map = torch.arange(EXPERTS, dtype=torch.int32, device=device)
    raw = torch.rand(EXPERTS, HIDDEN, generator=g) - 0.5
    q = (raw / raw.norm(dim=-1, keepdim=True)).bfloat16().to(device)
    return fc2, svh, ids, expert_map, q


def _time(fn, warmup: int, iters: int) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for s, e in zip(starts, ends):
        s.record()
        fn()
        e.record()
    torch.cuda.synchronize()
    return [s.elapsed_time(e) for s, e in zip(starts, ends)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--region-rows", type=int, nargs="+", default=[2752])
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--out", choices=("device", "host"), nargs="+", default=["device", "host"],
                   help="records in device memory, or in mapped pinned host memory (the RDMA send frame)")
    args = p.parse_args()

    from b12x.integration.cuteafd import ergo_exl3_rank as R

    dev = torch.device("cuda")
    arms = {
        "i8": (lambda: R.compile_ergo_exl3_rot_partial_aot(format="i8", fc2_dtype="bf16"), False),
        "i6_checked": (lambda: R.compile_ergo_exl3_rot_partial_i6_check_aot(), False),
        "i6_mean_checked": (lambda: R.compile_ergo_exl3_rot_partial_i6_ref_check_aot(), True),
        "i6": (lambda: R.compile_ergo_exl3_rot_partial_aot(format="i6", fc2_dtype="bf16"), False),
        "i6_mean": (lambda: R.compile_ergo_exl3_rot_partial_i6_ref_aot(), True),
    }
    if args.only:
        arms = {k: v for k, v in arms.items() if k in args.only}
    programs = {}
    for name, (make, mean) in arms.items():
        try:
            programs[name] = (make(), mean)
        except AttributeError as exc:  # an arm this tree does not have
            print(f"skip {name}: {exc}")
    print("device", torch.cuda.get_device_name(), "sms",
          torch.cuda.get_device_properties(dev).multi_processor_count)
    results = []
    for where, region_rows in ((w, r) for w in args.out for r in args.region_rows):
        fc2, svh, ids, expert_map, q = _inputs(region_rows, region_rows, dev)
        row_map = torch.arange(region_rows, dtype=torch.int32, device=dev).view(torch.uint32)
        outs = {}
        for name, (prog, mean) in programs.items():
            stride = prog.geometry["row_bytes"]
            if where == "host":
                out = torch.empty((region_rows, TOPK, stride), dtype=torch.uint8, pin_memory=True)
            else:
                out = torch.empty((region_rows, TOPK, stride), dtype=torch.uint8, device=dev)
            flag = torch.zeros(1, dtype=torch.int32, device=dev).view(torch.uint32)
            ptrs = (fc2, svh, ids, expert_map, row_map, *((q,) if mean else ()), out, flag)
            scalars = [region_rows, region_rows, EXPERTS, EXPERTS]

            def call(prog=prog, ptrs=ptrs, scalars=scalars):
                prog.launch(*ptrs, scalars=scalars)

            call()
            torch.cuda.synchronize()
            if flag.view(torch.int32).item() != 0:
                raise SystemExit(f"{name}: non-finite flag set on finite inputs")
            outs[name] = out.clone()
            for fast, checked in (("i6", "i6_checked"), ("i6_mean", "i6_mean_checked")):
                if name == fast and checked in outs and not torch.equal(outs[fast], outs[checked]):
                    raise SystemExit(f"{fast} differs from {checked} at {region_rows} rows ({where})")
            times = _time(call, args.warmup, args.iters)
            med = statistics.median(times)
            moved = fc2.numel() * 2 + out.numel() + (EXPERTS * HIDDEN * 2 * (2 if mean else 1))
            row = dict(arm=name, out=where, region_rows=region_rows, records=region_rows * TOPK, row_bytes=stride,
                       median_ms=round(med, 4), min_ms=round(min(times), 4),
                       gbps=round(moved / med / 1e6, 1), flag=int(flag.view(torch.int32).item()))
            print(json.dumps(row), flush=True)
            results.append(row)
        for fast, checked in (("i6", "i6_checked"), ("i6_mean", "i6_mean_checked")):
            if fast in outs and checked in outs:
                same = torch.equal(outs[fast], outs[checked])
                print(json.dumps(dict(out=where, region_rows=region_rows, exact=f"{fast}=={checked}", equal=same)), flush=True)
                if not same:
                    raise SystemExit(f"{fast} differs from {checked} at {region_rows} rows")
    print(json.dumps(dict(summary=results)))


if __name__ == "__main__":
    main()
