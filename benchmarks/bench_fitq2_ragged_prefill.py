#!/usr/bin/env python3
"""#1537: what ragged expert widths bring in the WS INT8 prefill slots (ungated layers, random tiles, real widths).

The prefill twin of ``bench_fitq2_ragged.py`` (routed INT8 decode); widths come from the census file by the same
calculation, so the two compare. Arms, all on the same routed inputs:

    A        today's program (``ragged=False``), every expert at the rank's full width
    B        the ragged program, every expert at full width (A and B share one storage; output bytes must be equal).
             B against A is the whole extra cost of a ragged program at full width: the map lookups per tile, the
             runtime K and tile header word, the dead-tile checks and the +0.0 pass
    C:<l>    the ragged program with the widths of census layer ``l``, storage packed as the ragged map wants it

The SM120 cooperative FC2: today's program has it compiled in when its class menu holds fq2 or fq3, but takes it at
launch only if every code of the layer is fq2 or fq3; a ragged program never has it. So with the default ``fq2p5``
both A and B run the WS FC2, and B against A says nothing about the cooperative FC2. With ``--codes fq2`` or ``fq3``
A runs the cooperative FC2 and B the WS one; only then does B against A include leaving it. Every program and cell
row says which FC2 ran (``coop_fc2_used``; ``coop_fc2`` is only "compiled in").

Widths: ``blocks = max(1, ceil(live / 128))`` per expert, split over ``--tp`` ranks by the FORMAT-3b rule (rank ``r``
holds one block more if ``(r - e) mod TP < n_e mod TP``); the rank's layer is as wide as its share of the full width.
Weights are random U32 words: timing does not depend on tile values.

Routes: every token draws its top-k experts without repeats, with the probability of each expert taken from the
prefill route records of a traced run (``--routes``: ``expert_routes`` lines of kind ``prefill`` with
``expert_rows`` = routes per expert; all records of the layer added up). The trace has the routes per expert of a
prefill, not the tokens' own lists; the cost of a prefill follows the routes per expert. Without ``--routes`` the
routes are ``bench_fitq2_general.make_routes`` (uniform, zipf), as in the decode measurement. A cell is one layer's
routes at one row count; arms A, B and C:<l> of that layer run on it.

    compile   every program of the run into B12X_COMPILE_CACHE_DIR, offline
    dry       sizes and the widths the routes draw, calculated on the CPU (no program, no card, nothing bound); only
              one small sample layer is built
    check     B's bits equal A's, every output finite, graph equals eager
    time      one line per cell and arm; the arms of a cell are interleaved replay by replay, L2 flushed before each

    python3 benchmarks/bench_fitq2_ragged_prefill.py time --arch sm120 --census census.json --routes r.jsonl \
        --tp 2 --layers 5,12 --rows 2048,4096 --out o.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from benchmarks import bench_fitq2_general as g  # noqa: E402


def tp_local_blocks(n_e: int, e: int, r: int, tp: int) -> int:
    """FORMAT-3b section 4 (as ``bench_fitq2_ragged.py``)."""
    return n_e // tp + (1 if (r - e) % tp < n_e % tp else 0)


def census_blocks(live: list[int], rank: int, tp: int) -> list[int]:
    """Local 128-neuron blocks of every expert on one rank from its live-neuron counts (as ``bench_fitq2_ragged``)."""
    return [tp_local_blocks(max(1, math.ceil(v / 128)), e, rank, tp) for e, v in enumerate(live)]


def trimmed(xs: list[float]) -> float:
    """Mean of the middle 80 % (as ``bench_fitq2_ragged.py``)."""
    s, k = sorted(xs), len(xs) // 10
    return statistics.fmean(s[k:len(s) - k])


def traced_popularity(path: str, experts: int) -> dict[str, list[int]]:
    """Routes per expert of every layer, added over the trace's prefill records."""
    pop: dict[str, list[int]] = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("kind") != "prefill" or "expert_rows" not in r:
            continue
        row = pop.setdefault(str(r["layer"]), [0] * experts)
        for e, n in r["expert_rows"]:
            row[int(e)] += int(n)
    return pop


def traced_routes(model: g.Model, pop: list[int], rows: int, n: int, seed: int):
    """``n`` routed inputs: each token's top-k experts drawn without repeats by the traced routes per expert."""
    gen = torch.Generator().manual_seed(seed + 1009 * rows)
    p = torch.tensor(pop, dtype=torch.float64)
    if int((p > 0).sum()) < model.topk:
        raise SystemExit("the trace routes fewer experts than top-k on this layer")
    out = []
    for _ in range(n):
        ids = torch.multinomial(p.expand(rows, model.experts), model.topk, generator=gen)
        w = torch.softmax(torch.randn(rows, model.topk, generator=gen), 1)
        x = 0.0125 * torch.randn(rows, model.hidden, generator=gen)
        out.append((x, w, ids))
    return out


class Weights:
    """Random storage of ungated one-code layers with a width per expert, 64 KiB aligned, in the prefill's form (one
    up SUH row)."""

    def __init__(self, model: g.Model, device: torch.device, seed: int = 1537, path: str = "a8p"):
        from b12x.moe._shared.kernels.w4a16.mixed_trellis import MixedTrellisRotations

        if model.gated or model.hidden % 128 or model.inter % 128:
            raise ValueError("ragged bench: an ungated layer with widths in 128-blocks")
        self.m, self.device, self.seed, self.path = model, device, seed, path
        gen = torch.Generator(device=device).manual_seed(seed)

        def sign(*s):
            return g.aligned(s, torch.float16, device,
                             lambda t: t.copy_(2.0 * torch.randint(0, 2, s, generator=gen, device=device) - 1))

        E = model.experts
        self.rot = MixedTrellisRotations(intermediate=sign(E, 2 * model.inter), gate_suh=None,
                                         up_suh=sign(1 if path == "a8p" else E, model.hidden),
                                         down_svh=sign(E, model.hidden))     # INT8: the one broadcast SUH row
        spec = g.LayerSpec(("any",), (0,) * E, (0,) * E, gated=False)
        self.descriptor = torch.tensor(spec.slot_descriptor(), dtype=torch.int32, device=device)
        self.mapping = torch.arange(E, dtype=torch.int32, device=device)

    def layer(self, code: str, n_blocks: list[int]):
        from b12x.moe._shared.trellis_codebooks import FITQ

        E, H = self.m.experts, self.m.hidden
        if len(n_blocks) != E or not all(0 <= n <= self.m.inter // 128 for n in n_blocks):
            raise ValueError("ragged bench: one count within the layer's width per expert")
        total = sum(n_blocks)
        words = total * 8 * (H // 16) * g.tile_words(code)
        gen = torch.Generator(device=self.device).manual_seed(self.seed + g.MARKERS[code])

        def region():
            return g.aligned((words,), torch.int32, self.device,
                             lambda t: t.view(torch.int16).random_(-32768, 32768, generator=gen))

        def srow(n):
            return g.aligned((n,), torch.float32, self.device, lambda t: t.uniform_(0.25, 4.0, generator=gen))

        dummy = torch.zeros(4, dtype=torch.uint8, device=self.device)
        tier = SimpleNamespace(num_experts=E, trellis_codebook=FITQ, tile_order="input_major", w13=region(), w2=region(),
                               w13_scale=dummy, w2_scale=dummy, w13_global_scale=srow(128 * total),
                               w2_global_scale=srow(E * H))
        return SimpleNamespace(tier=tier, marker=g.MARKERS[code], n_blocks=list(n_blocks), bytes=2 * 4 * words)

    def bind(self, layer, launch, ragged: bool):
        from b12x.moe._shared.kernels.w4a16.fitq2_slots_ws_a8_host import bind_fitq2_slots_ws_a8
        from b12x.moe._shared.kernels.w4a16.fitq2_slots_ws_a16_host import bind_ws_a16_slots

        E = self.m.experts
        kw = {"n_blocks": layer.n_blocks} if ragged else {}
        bind = bind_fitq2_slots_ws_a8 if self.path == "a8p" else bind_ws_a16_slots
        return bind((layer.tier,), (layer.marker,), self.mapping, self.descriptor, self.rot, launch,
                    counts=((0, E, E),), **kw)


def coop_fc2_used(launch, code: str) -> bool:
    """Whether a one-code layer of ``code`` runs the SM120 cooperative FC2 on ``launch``: compiled in, and the code
    is one the launch takes it for (``fitq2_slots_ws_a8.py``, ``coop_ok`` in ``__call__``)."""
    from b12x.moe._shared.kernels.w4a16.fitq2_slots_ws_a8 import WS8S_COOP_CODES

    return bool(getattr(launch, "ws_coop_fc2", False)) and code in WS8S_COOP_CODES


def same_bytes(a, b) -> bool:
    """Bit for bit: a float comparison would take -0.0 for +0.0."""
    return a.shape == b.shape and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def compile_launch(name: str, code: str, capacity: int, arch: str, ragged: bool, path: str = "a8p"):
    from b12x.moe._shared.kernels.activations import CLAMPED_RELU2

    opts = {k: v for k, v in g.planner_options(name, path, capacity, arch).items() if not k.startswith("tier")}
    opts.update(activation=CLAMPED_RELU2, **({"ragged": True} if ragged else {}))
    if opts.get("ws_shared_fc1_rotation"):
        opts["ws_shared_fc1_rotation"] = False       # the shared FC1 rotation takes the gate's signs: gated layers only
    return g.load_general("auto").compile(opts, [g.MARKERS[code]])


class Bench:
    def __init__(self, a):
        self.a = a
        census = json.load(open(a.census))
        full = int(census["I_orig"])
        if full % (128 * a.tp):
            raise SystemExit(f"width {full} does not split over TP {a.tp}")
        self.name = f"ragged_prefill_tp{a.tp}"
        self.m = g.MODELS[self.name] = g.Model(a.hidden, full // a.tp, int(census["n_exp"]), a.topk, 16.0, gated=False)
        self.maxb = self.m.inter // 128
        self.census = census["per_layer_live"]
        self.layers = a.layers.split(",")
        self.arms = a.arms.split(",")
        self.codes = a.codes.split(",")
        self.rows = [int(r) for r in a.rows.split(",")]
        self.pop = traced_popularity(a.routes, self.m.experts) if a.routes else None
        if a.routes and not self.pop:
            raise SystemExit(f"{a.routes} holds no prefill routes (kind 'prefill' with expert_rows)")
        self.dists = ["traced"] if self.pop else a.dists.split(",")
        self.out = open(a.out, "a") if a.out else None
        self.launches: dict = {}

    def write(self, **row):
        line = json.dumps(row)
        print(line, flush=True)
        if self.out:
            self.out.write(line + "\n")
            self.out.flush()

    def blocks(self, arm: str, layer: str) -> list[int]:
        return census_blocks(self.census[layer], self.a.rank, self.a.tp) if arm == "C" else [self.maxb] * self.m.experts

    def launch(self, code, cap, ragged):
        key = (code, cap, ragged)
        if key not in self.launches:
            t0 = time.monotonic()
            launch = compile_launch(self.name, code, cap, self.a.arch, ragged, self.a.path)
            self.launches[key] = launch
            self.write(kind="program", code=code, capacity=cap, ragged=ragged, slot_class=launch.slot_class,
                       slot_kernel=launch.slot_kernel, coop_fc2=bool(getattr(launch, "ws_coop_fc2", False)),
                       coop_fc2_used=coop_fc2_used(launch, code), path=self.a.path,
                       tiles=[launch.fc1_tile_n, launch.fc2_tile_n], code_hash=g.code_hash(launch),
                       seconds=round(time.monotonic() - t0, 1))
        return self.launches[key]

    def compile_all(self):
        for code in self.codes:
            for cap in sorted({g.capacity_of(self.name, self.a.path, r) for r in self.rows}):
                for ragged in sorted({arm != "A" for arm in self.arms}):
                    self.launch(code, cap, ragged)

    def inputs(self, layer: str, rows: int, dist: str, n: int):
        if dist == "traced":
            if layer not in self.pop:
                raise SystemExit(f"the trace has no prefill routes of layer {layer}")
            return traced_routes(self.m, self.pop[layer], rows, n, seed=5 + int(layer))
        return g.make_routes(self.name, rows, dist, n)

    def widths(self, nb: list[int], inputs) -> dict:
        """Width shares of a cell: over all experts, over the experts routed, and over the routes."""
        used, by_route = [], []
        for _x, _w, ids in inputs:
            flat = ids.reshape(-1).tolist()
            used.append(statistics.fmean(nb[e] for e in set(flat)))
            by_route.append(statistics.fmean(nb[e] for e in flat))
        return dict(layer_blocks=round(statistics.fmean(nb), 3), used_blocks=round(statistics.fmean(used), 3),
                    route_blocks=round(statistics.fmean(by_route), 3), max_blocks=self.maxb,
                    experts_used=round(statistics.fmean(len(set(i[2].reshape(-1).tolist())) for i in inputs), 1))

    def dry(self):
        dev = torch.device("cpu")
        weights = Weights(self.m, dev, path=self.a.path)
        launch = SimpleNamespace  # no program on the CPU: sizes and routes only
        del launch
        for code in self.codes:
            for layer in self.layers:
                nb = self.blocks("C", layer)
                total = sum(nb)
                mib = 2 * 4 * total * 8 * (self.m.hidden // 16) * g.tile_words(code) / 2 ** 20
                for rows in self.rows:
                    for dist in self.dists:
                        inputs = self.inputs(layer, rows, dist, 2)
                        self.write(kind="dry", code=code, layer=layer, rows=rows, dist=dist, weights_mib=round(mib),
                                   full_mib=round(mib * self.maxb * self.m.experts / total),
                                   odd=sum(n % 2 for n in nb), zero=nb.count(0), **self.widths(nb, inputs))
        small = weights.layer(self.codes[0], [1] * self.m.experts)
        self.write(kind="dry", built="one block per expert", bytes=small.bytes,
                   note="sizes and routes only: one small sample layer is built, nothing is compiled or bound")

    def run(self, check: bool):
        if self.a.path == "a8p":
            from b12x.moe._shared.kernels.w4a16.fitq2_slots_ws_a8_host import (
                make_fitq2_slots_ws_a8_buffers,
                run_fitq2_slots_ws_a8,
            )
        else:
            from b12x.moe._shared.kernels.w4a16.fitq2_slots_ws_a16_host import (
                make_ws_a16_slot_buffers as make_fitq2_slots_ws_a8_buffers,
                run_bound_ws_a16_slots as run_fitq2_slots_ws_a8,
            )

        a, dev = self.a, torch.device("cuda", 0)
        sms = int(torch.cuda.get_device_properties(dev).multi_processor_count)
        flush = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
        weights = Weights(self.m, dev, path=a.path)
        put = lambda t, dt: g.aligned(tuple(t.shape), dt, dev, lambda o: o.copy_(t))  # noqa: E731
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        bufs: dict = {}
        for code in self.codes:
            full = weights.layer(code, [self.maxb] * self.m.experts) if {"A", "B"} & set(self.arms) else None
            for layer in self.layers:
                ragged_layer = weights.layer(code, self.blocks("C", layer)) if "C" in self.arms else None
                for rows in self.rows:
                    cap = g.capacity_of(self.name, a.path, rows)
                    if cap != rows:
                        raise SystemExit(f"rows {rows}: a prefill graph is captured at a capacity ({cap})")
                    bound = {}
                    for arm in self.arms:
                        launch = self.launch(code, cap, arm != "A")
                        bound[arm] = weights.bind(ragged_layer if arm == "C" else full, launch, arm != "A")
                        bufs.setdefault((code, cap, arm != "A"),
                                        make_fitq2_slots_ws_a8_buffers(launch, device=dev, sms=sms))
                    for dist in self.dists:
                        inputs = self.inputs(layer, rows, dist, g.n_inputs(a.path, rows))
                        dev_in = [(put(x, torch.bfloat16), put(w.float(), torch.float32), put(ids.int(), torch.int32))
                                  for x, w, ids in inputs]        # a captured graph does not keep its inputs alive
                        graphs, bits = {}, {}
                        for arm in self.arms:
                            buf, binding, gs, bs = bufs[code, cap, arm != "A"], bound[arm], [], []
                            for inp in dev_in:
                                fn = lambda i=inp: run_fitq2_slots_ws_a8(*i, binding, buf)  # noqa: E731,B023
                                fn()
                                torch.cuda.synchronize()
                                eager = buf.output[:rows].clone()
                                cg = torch.cuda.CUDAGraph()
                                with torch.cuda.graph(cg):
                                    fn()
                                gs.append(cg)
                                if check:
                                    buf.output.fill_(float("nan"))
                                    cg.replay()
                                    torch.cuda.synchronize()
                                    finite = bool(torch.isfinite(eager).all())
                                    if not finite or not same_bytes(buf.output[:rows], eager):
                                        raise SystemExit(f"{arm} {code} layer {layer} rows={rows} {dist}: not finite, "
                                                         "or graph != eager")
                                    bs.append(eager.cpu())
                            graphs[arm], bits[arm] = gs, bs
                        head = dict(path=a.path, code=code, layer=layer, rows=rows, dist=dist, capacity=cap, tp=a.tp, rank=a.rank)
                        if check:
                            same = None
                            if "A" in bits and "B" in bits:
                                same = all(same_bytes(x, y) for x, y in zip(bits["A"], bits["B"]))
                                if not same:
                                    raise SystemExit(f"{code} layer {layer} rows={rows} {dist}: B's bits differ from A's")
                            self.write(kind="check", **head, b_equals_a=same, arms=self.arms, inputs=len(dev_in),
                                       shifts={arm: int(getattr(bound[arm], "fitq_ws_a8_accum_shift", 0) or 0) for arm in self.arms})
                            continue
                        for _ in range(2):
                            for gs in graphs.values():
                                for cg in gs:
                                    cg.replay()
                        torch.cuda.synchronize()
                        samples = {arm: [] for arm in self.arms}
                        n = len(self.arms)
                        for r in range(a.replays):
                            for j in range(n):
                                arm = self.arms[(r + j) % n]
                                flush.zero_()
                                start.record()
                                graphs[arm][r % len(dev_in)].replay()
                                end.record()
                                end.synchronize()
                                samples[arm].append(start.elapsed_time(end) * 1000.0)
                        for arm in self.arms:
                            s = samples[arm]
                            self.write(kind="cell", arm=arm, **head, us=round(trimmed(s), 1),
                                       median_us=round(statistics.median(s), 1), p10=round(sorted(s)[len(s) // 10], 1),
                                       p90=round(sorted(s)[-1 - len(s) // 10], 1), n=len(s),
                                       coop_fc2_used=coop_fc2_used(self.launch(code, cap, arm != "A"), code),
                                       **self.widths(self.blocks(arm, layer), inputs))
                        del graphs, dev_in
                del ragged_layer
                torch.cuda.empty_cache()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("mode", choices=("compile", "dry", "check", "time"))
    p.add_argument("--arch", required=True, choices=("sm120", "sm121"))
    p.add_argument("--path", default="a8p", choices=("a8p", "a16p"), help="WS INT8 prefill or WS A16 prefill")
    p.add_argument("--census", required=True)
    p.add_argument("--routes", default="", help="expert_routes .jsonl of a traced run (prefill records)")
    p.add_argument("--layers", required=True, help="comma list of census layers")
    p.add_argument("--arms", default="A,B,C", help="comma list of A, B, C (C = the layer's own widths)")
    p.add_argument("--tp", type=int, required=True)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--codes", default="fq2p5")
    p.add_argument("--rows", default="2048,4096")
    p.add_argument("--dists", default="uniform,zipf", help="without --routes")
    p.add_argument("--hidden", type=int, default=1536)
    p.add_argument("--topk", type=int, default=10)
    p.add_argument("--replays", type=int, default=48)
    p.add_argument("--tag", default="")
    p.add_argument("--cache-only", action="store_true", help="compile: only confirm that every program is cached")
    p.add_argument("--out", default="")
    a = p.parse_args(argv)
    from b12x._lib import compiler

    def refuse(*_x, **k):
        raise SystemExit("a program is missing from the cache: " + str(k.get("compile_spec"))[:300])
    if a.mode in ("check", "time") or a.cache_only:
        compiler._call_cute_compile = refuse
    if a.mode == "dry":
        Bench(a).dry()
        return
    if a.mode == "compile":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        from b12x._lib.aot_target import describe_target

        describe_target(a.arch)
        Bench(a).compile_all()
        return
    torch.cuda.init()
    compiler._DEVICE_UUID_KEYS[0] = ("device_uuid", f"offline-{a.arch}")      # keys of the offline compile
    if torch.cuda.get_device_capability(0) != {"sm120": (12, 0), "sm121": (12, 1)}[a.arch]:
        raise SystemExit(f"--arch {a.arch} but the GPU is {torch.cuda.get_device_capability(0)}")
    if a.arch == "sm121":
        torch.cuda.set_per_process_memory_fraction(0.4, 0)
    b = Bench(a)
    b.write(kind="head", mode=a.mode, tag=a.tag, commit=g._commit(), device=torch.cuda.get_device_name(0),
            args=vars(a), started=time.strftime("%H:%M:%S"))
    with torch.inference_mode():
        b.run(check=a.mode == "check")
    b.write(kind="done", mode=a.mode, tag=a.tag, ended=time.strftime("%H:%M:%S"))


if __name__ == "__main__":
    main()
