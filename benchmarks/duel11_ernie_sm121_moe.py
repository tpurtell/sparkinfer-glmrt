"""Duel #11 harness: ERNIE 5.5 Flash EXL3 K4 MUL1 routed MoE on SM121 (GB10).

Geometry: H=2048 latent, I_full=2048, 512 routed experts, top-10, K4 MUL1 with a dormant K5 tier,
SiTU(4, 25), BF16 input rows and BF16 output. Every program is built the way the EXL3 packager
builds the Spark export of its capacity: cooperative 8-row route blocks through capacity 80,
warp-specialized 64-row route blocks above it, tiles from ``_projection_mixed_tile_config``.

Roles:
  info      device attributes and the measured ceilings (DRAM read/copy rate, FP16 tensor rate)
  drive     interleaved timing of several source trees (``--arm name=root[@KEY=VALUE;...]``,
            reference first): CUDA graph replay with a fresh route set per replay, bit comparison
  check     gates of one tree: row-0 and prefix bit invariance, F32 oracle error, graph replay
            under a frozen kernel resolution
  sanitize  eager launches of the listed cells (run this process under compute-sanitizer)
  export    CPU-only compile for one SM target, with resource usage and SASS hashes per kernel
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

HIDDEN, EXPERTS, TOPK, BITS = 2048, 512, 10, (4, 5)
CAPACITIES = (1, 16, 80, 256, 1024, 2048, 2752, 4096)
DECODE_ROWS = (1, 2, 4, 8, 16, 32, 64)
PREFILL_ROWS = (128, 256, 512, 581, 1024, 2048, 2752, 2753, 3072, 4095, 4096)
ROUTE_KINDS = ("uniform", "skew")


def serving_cells(which: str):
    """(capacity, live rows) pairs: every decode row count under each decode capacity that holds
    it, and every prefill row count under the smallest shipped capacity that holds it."""
    cells = []
    if which in ("decode", "all"):
        for cap in (1, 16, 80):
            cells += [(cap, rows) for rows in DECODE_ROWS if rows <= cap]
        cells.append((80, 80))
    if which in ("prefill", "all"):
        for rows in PREFILL_ROWS:
            cells.append((min(c for c in CAPACITIES if c >= rows and c > 80), rows))
    return cells


def parse_cells(text: str):
    if text in ("decode", "prefill", "all"):
        return serving_cells(text)
    return [tuple(int(v) for v in item.split(":")) for item in text.split(",")]


_ARM_ENV: set[str] = set()
_CURRENT = None


class Tree:
    """One source tree's b12x modules (imported with that tree's experiment variables set)."""

    def __init__(self, name: str, spec: str, cache: str):
        root, _, extra = spec.partition("@")
        self.name, self.root = name, root
        self.env = dict(item.partition("=")[::2] for item in filter(None, extra.split(";")))
        self.cache = cache
        self.modules = {}
        self.enter()
        import b12x
        from b12x.moe._shared.kernels.w4a16 import host, mixed_trellis, prepare
        from b12x.moe.fused_moe import _impl

        if Path(b12x.__file__).resolve().parents[1] != Path(root).resolve():
            raise RuntimeError(f"{name}: b12x resolved to {b12x.__file__}, expected {root}")
        self.mt, self.host, self.prepare, self.impl = mixed_trellis, host, prepare, _impl
        self.modules = {k: v for k, v in sys.modules.items() if k == "b12x" or k.startswith("b12x.")}

    def enter(self):
        """Make this tree the importable b12x and set its experiment variables."""
        global _CURRENT
        if _CURRENT is self:
            return
        if _CURRENT is not None:
            # Keep whatever the tree being left imported lazily since it was entered.
            _CURRENT.modules = {k: v for k, v in sys.modules.items() if k == "b12x" or k.startswith("b12x.")}
        _CURRENT = self
        for key in _ARM_ENV:
            os.environ.pop(key, None)
        _ARM_ENV.clear()
        for key, value in self.env.items():
            os.environ[key] = value
            _ARM_ENV.add(key)
        os.environ["B12X_COMPILE_CACHE_DIR"] = self.cache
        for name in [m for m in sys.modules if m == "b12x" or m.startswith("b12x.")]:
            del sys.modules[name]
        sys.modules.update(self.modules)
        if self.root in sys.path:
            sys.path.remove(self.root)
        sys.path.insert(0, self.root)

    def options(self, width: int, capacity: int, sms: int, max_shared_mem: int) -> dict:
        ws = capacity > 80
        block = 64 if ws else 8
        slots = self.host.route_pack_capacity(capacity * TOPK, block, EXPERTS, topk=TOPK)[1]
        tile = self.impl._projection_mixed_tile_config(
            None, hidden_size=HIDDEN, intermediate_size=width, token_count=capacity,
            direct_topk_routes=False)
        options = dict(
            size_m=capacity, hidden_size=HIDDEN, intermediate_size=width,
            tier0_num_experts=EXPERTS, tier1_num_experts=1, top_k=TOPK, route_num_experts=EXPERTS,
            max_m_blocks=(slots + block - 1) // block, sms=sms, workspace_sms=sms,
            max_shared_mem=max_shared_mem, force_tile_config=tile,
            tier0_bits=BITS[0], tier1_bits=BITS[1], trellis_codebook="mul1", swiglu_limit=None,
            activation="situ", moe_block_size=block, rotation_input_dtype="bf16",
            full_rotation_output_dtype="bf16", route_ids_dtype=torch.int32,
            direct_topk_routes=False, force_blocks_per_sm=None)
        if ws:
            options["warp_specialized"] = True
        return options


def make_layer(tree: Tree, width: int, seed: int, device):
    """Synthetic K4 MUL1 layer: 512 routed experts in tier 0 and one dormant K5 plane in tier 1."""
    from dataclasses import replace

    generator = torch.Generator(device=device).manual_seed(seed)

    def scales(shape):
        return (0.875 + 0.25 * torch.rand(shape, generator=generator, device=device)).half()

    def tier(count, bits, tier_seed):
        return tree.prepare.prepare_trellis256_moe_weights(
            hidden_size=HIDDEN, intermediate_size=width, num_experts=count, activation="situ",
            fc1_tile_n=128, fc2_tile_n=128, device=device, seed=tier_seed,
            params_dtype=torch.float16, w13_layout="trellis_t256_proj", trellis_bits=bits,
            codebook="mul1", gate_suh=scales((count, HIDDEN)), up_suh=scales((count, HIDDEN)),
            intermediate_rotations=scales((count, 3 * width)), down_svh=scales((count, HIDDEN)),
            tile_config=(64, 128, 64, 128))

    tier0 = tier(EXPERTS, BITS[0], seed)
    tier1_full = tier(1, BITS[1], seed + 1)
    tier1 = replace(tier1_full, w13=tier1_full.w13[: tier1_full.w13.numel() // 2].contiguous())
    mapping, descriptor = tree.mt.build_projection_tiered_maps(
        (0,) * EXPERTS, (0,) * EXPERTS, (0,) * EXPERTS, tier_slots=(EXPERTS, 1), device=device)
    return tier0, tier1, mapping, descriptor, tree.mt.combine_trellis_rotations(tier0, tier1)


def make_routes(kind: str, rows: int, seed: int) -> torch.Tensor:
    """Top-10 expert ids per row. uniform: every expert equally likely. skew: Zipf(1) popularity
    over a fixed expert order. hot: expert 7 in every row. ten: every row routes to the same ten
    experts (weights stay cache resident, so kernel time is compute only). Sampling is without
    replacement."""
    g = torch.Generator().manual_seed(seed)
    if kind == "uniform":
        return torch.rand((rows, EXPERTS), generator=g).topk(TOPK, dim=1).indices.int()
    order = torch.randperm(EXPERTS, generator=torch.Generator().manual_seed(11))
    logp = torch.empty(EXPERTS)
    logp[order] = -torch.log(torch.arange(1, EXPERTS + 1, dtype=torch.float32))
    gumbel = -torch.log(-torch.log(torch.rand((rows, EXPERTS), generator=g).clamp_min(1e-12)))
    if kind == "hot":
        logp = torch.zeros(EXPERTS)
        logp[7] = 1e6
    if kind == "ten":
        logp = torch.full((EXPERTS,), -1e6)
        logp[order[:TOPK]] = 0.0
    return (logp + gumbel).topk(TOPK, dim=1).indices.int()


class Inputs:
    """Activations, router weights and route pools shared by every arm."""

    def __init__(self, max_rows: int, device, seed=20261204, pool=8):
        g = torch.Generator().manual_seed(seed)
        self.x = (torch.randn((max_rows, HIDDEN), generator=g) * 0.02).to(device=device, dtype=torch.bfloat16)
        weights = torch.rand((max_rows, TOPK), generator=g)
        self.weights = (weights / weights.sum(-1, keepdim=True)).to(device)
        self.max_rows, self.device, self.pool = max_rows, device, pool
        self._routes = {}
        self.ids = torch.zeros((max_rows, TOPK), dtype=torch.int32, device=device)

    def routes(self, kind: str, index: int = 0) -> torch.Tensor:
        key = (kind, index)
        if key not in self._routes:
            self._routes[key] = make_routes(kind, self.max_rows, 1000 * index + len(kind)).to(self.device)
        return self._routes[key]

    def select(self, kind: str, index: int = 0):
        self.ids.copy_(self.routes(kind, index % self.pool))


class Program:
    """One tree's launch of one (width, capacity) with its own scratch, bound to a shared layer."""

    def __init__(self, tree: Tree, layer, width: int, capacity: int, inputs: Inputs):
        props = torch.cuda.get_device_properties(inputs.device)
        tree.enter()
        self.tree, self.capacity, self.inputs = tree, capacity, inputs
        sms = tree.mt.EXL3_AOT_MAX_SMS[(props.major, props.minor)]
        started = time.time()
        self.launch = tree.mt.compile_mixed_trellis(
            **tree.options(width, capacity, sms, props.shared_memory_per_block_optin))
        self.buffers = tree.mt.make_mixed_trellis_buffers(self.launch, device=inputs.device, sms=sms)
        self.binding = tree.mt.bind_mixed_trellis(
            *layer, self.launch, gate_experts=(EXPERTS, 0), up_experts=(EXPERTS, 0))
        tree.mt.warmup_mixed_trellis_route_pack(
            self.launch, self.buffers, expert_map=self.binding.global_to_combined)
        self.compile_s = time.time() - started
        self._graphs = {}

    def describe(self) -> dict:
        launch = self.launch
        return dict(
            tile=[launch.fc1_tile_k, launch.fc1_tile_n, launch.fc2_tile_k, launch.fc2_tile_n],
            block=launch.moe_block_size, blocks_per_sm=launch.blocks_per_sm,
            smem=launch.shared_memory_bytes, ws=bool(launch.warp_specialized),
            compile_s=round(self.compile_s, 1))

    def call(self, rows: int) -> torch.Tensor:
        i = self.inputs
        self.tree.enter()
        return self.tree.mt.run_bound_mixed_trellis(
            i.x[:rows], i.weights[:rows], i.ids[:rows], self.binding, self.buffers)

    def graph(self, rows: int):
        if rows not in self._graphs:
            for _ in range(2):
                self.call(rows)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self.call(rows)
            g.replay()
            torch.cuda.synchronize()
            self._graphs[rows] = g
        return self._graphs[rows]

    def run(self, rows: int, *, graph=True) -> torch.Tensor:
        """Poison the output, launch, and return a clone of the live rows."""
        self.buffers.output.fill_(float("nan"))
        if graph:
            self.graph(rows).replay()
        else:
            self.call(rows)
        torch.cuda.synchronize()
        return self.buffers.output[:rows].clone()

    def time(self, rows: int, kind: str, replays: int) -> list[float]:
        """Microseconds of each of ``replays`` graph replays, a fresh route set before each."""
        g = self.graph(rows)
        self.inputs.select(kind, 0)
        g.replay()
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(replays)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(replays)]
        for index, (start, end) in enumerate(zip(starts, ends)):
            self.inputs.select(kind, index + 1)
            start.record()
            g.replay()
            end.record()
        torch.cuda.synchronize()
        return [s.elapsed_time(e) * 1000.0 for s, e in zip(starts, ends)]


def bits_of(value: torch.Tensor) -> torch.Tensor:
    return value.contiguous().view(torch.int16)


def digest(value: torch.Tensor) -> str:
    return hashlib.sha256(bits_of(value).cpu().numpy().tobytes()).hexdigest()[:16]


def gpu_state() -> dict:
    """Clock, power, temperature and utilization as nvidia-smi reports them (GB10 has no cap)."""
    query = "clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,utilization.gpu,clocks_throttle_reasons.active"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=" + query, "--format=csv,noheader,nounits"], text=True, timeout=10)
        return dict(zip(("sm_mhz", "mem_mhz", "power_w", "cap_w", "temp_c", "util", "throttle"),
                        (v.strip() for v in out.strip().split(","))))
    except Exception as error:  # telemetry only
        return dict(error=type(error).__name__)


def replays_for(microseconds: float) -> int:
    return int(max(5, min(200, 400_000.0 / max(microseconds, 1.0))))


def load_trees(args) -> list[Tree]:
    return [Tree(name, spec, f"{args.cache}/{name}") for name, spec in (a.split("=", 1) for a in args.arm)]


def drive(args):
    device = torch.device("cuda", 0)
    trees = load_trees(args)
    cells = parse_cells(args.cells)
    kinds = args.routes.split(",")
    out_path = Path(args.output)
    done = set()
    if out_path.exists():
        done = {(r["width"], r["cap"], r["rows"], r["routes"])
                for r in map(json.loads, out_path.read_text().splitlines()) if "rows" in r}
    with out_path.open("a") as sink:
        for width in map(int, args.widths.split(",")):
            todo = [(c, r, k) for c, r in cells for k in kinds if (width, c, r, k) not in done]
            if not todo:
                continue
            torch.cuda.empty_cache()
            inputs = Inputs(max(r for _, r, _ in todo), device, pool=args.pool)
            layer = make_layer(trees[0], width, args.seed, device)
            programs = {}
            for cap in sorted({c for c, _, _ in todo}):
                for tree in trees:
                    programs[tree.name, cap] = Program(tree, layer, width, cap, inputs)
                    print("DUEL11_PROGRAM " + json.dumps(dict(
                        arm=tree.name, width=width, cap=cap, **programs[tree.name, cap].describe())), flush=True)
            for cap, rows, kind in todo:
                arms = [programs[tree.name, cap] for tree in trees]
                inputs.select(kind, 0)
                outs = [arm.run(rows) for arm in arms]
                record = dict(width=width, cap=cap, rows=rows, routes=kind, pool=inputs.pool, digest=digest(outs[0]),
                              finite=bool(torch.isfinite(outs[0].float()).all()),
                              nonzero=bool(outs[0].float().abs().sum() > 0))
                replays = replays_for(statistics.median(arms[0].time(rows, kind, 5)))
                # Mean distinct experts and non-empty route blocks of the timed route sets: the
                # weight bytes a launch has to stream are distinct experts x 3072 x width.
                block = arms[0].launch.moe_block_size
                distinct, blocks = [], []
                for index in range(1, min(replays, inputs.pool) + 1):
                    counts = torch.bincount(inputs.routes(kind, index % inputs.pool)[:rows].flatten().long(),
                                            minlength=EXPERTS)
                    distinct.append(int((counts > 0).sum()))
                    blocks.append(int(((counts + block - 1) // block).sum()))
                record.update(distinct_experts=statistics.mean(distinct), route_blocks=statistics.mean(blocks))
                samples = {tree.name: [] for tree in trees}
                for pair in range(args.pairs):
                    order = list(zip(trees, arms))
                    if pair % 2:
                        order.reverse()
                    for tree, arm in order:
                        samples[tree.name].append(statistics.median(arm.time(rows, kind, replays)))
                for tree, out in zip(trees, outs):
                    record[tree.name] = dict(
                        us=[round(v, 2) for v in samples[tree.name]],
                        same_bits=bool(torch.equal(bits_of(out), bits_of(outs[0]))))
                record["replays"] = replays
                record["gpu"] = gpu_state()
                sink.write(json.dumps(record) + "\n")
                sink.flush()
                summary = " ".join(
                    f"{t.name}={statistics.median(samples[t.name]):.1f}us"
                    + ("" if record[t.name]["same_bits"] else "(BITS DIFFER)") for t in trees)
                print(f"DUEL11 w{width} cap={cap} rows={rows} {kind} {summary}", flush=True)
            del programs, layer, inputs


# ----------------------------------------------------------------------------------------------
# F32 oracle: decode the native MUL1 tiles independently and run the expert math in FP32.
# ----------------------------------------------------------------------------------------------

def decode_mul1(payload: torch.Tensor, rows: int, columns: int, bits: int) -> torch.Tensor:
    """Native t256 tile decode of one [rows, columns] projection to FP16 values held in FP32."""
    words = payload.view(rows // 16, columns // 16, 8 * bits).to(torch.int64) & 0xFFFFFFFF
    index = torch.arange(256, device=payload.device)
    end = (index + 257) * bits
    first, last = (end - 16) // 32, (end - 1) // 32
    merged = (words[..., first % (8 * bits)] << 32) | words[..., last % (8 * bits)]
    window = (merged >> ((last + 1) * 32 - end)) & 0xFFFF
    prod = (window * 0x83DCD12D) & 0xFFFFFFFF
    bsum = (prod & 0xFF) + ((prod >> 8) & 0xFF) + ((prod >> 16) & 0xFF) + ((prod >> 24) & 0xFF)
    h = (0x6400 + bsum).to(torch.int16).view(torch.float16).double()
    kinv = torch.tensor(0x1EEE, dtype=torch.int16).view(torch.float16).double().item()
    kbias = torch.tensor(-14031, dtype=torch.int16).view(torch.float16).double().item()  # 0xC931
    decoded = (h * kinv + kbias).to(torch.float16)
    lane, weight = index // 8, index % 8
    row = (lane % 4) * 2 + (weight % 4 // 2) * 8 + weight % 2
    column = 2 * (lane // 8 + 4 * (weight >= 4)) + ((lane >> 2) & 1)
    tile = torch.empty((rows // 16, columns // 16, 256), dtype=torch.float16, device=payload.device)
    tile[..., row * 16 + column] = decoded
    return tile.view(rows // 16, columns // 16, 16, 16).permute(0, 2, 1, 3).reshape(rows, columns)


class Oracle:
    def __init__(self, layer, width: int):
        self.tier0, _, _, _, self.rotations = layer
        self.width = width
        h = torch.ones((1, 1), dtype=torch.float32, device=self.tier0.w13.device)
        for _ in range(7):
            h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
        self.h = h / 128 ** 0.5

    def had(self, value):
        return (value.reshape(-1, value.shape[-1] // 128, 128) @ self.h).reshape_as(value)

    def scale(self, table, projection, expert):
        if table.numel() == EXPERTS:
            return table[expert].float()
        return table.view(2, EXPERTS)[projection, expert].float()

    def __call__(self, x, ids, weights) -> torch.Tensor:
        t, width = self.tier0, self.width
        words13 = (HIDDEN // 16) * (width // 16) * 8 * BITS[0]
        rot = self.rotations
        routes = torch.zeros((*ids.shape, HIDDEN), dtype=torch.float32, device=x.device)
        source = x.float()
        for expert in sorted(set(ids.flatten().tolist())):
            token, slot = (ids == expert).nonzero(as_tuple=True)
            gate_w = decode_mul1(t.w13[expert * words13:(expert + 1) * words13], HIDDEN, width, BITS[0]).float()
            up_w = decode_mul1(t.w13[(EXPERTS + expert) * words13:(EXPERTS + expert + 1) * words13],
                               HIDDEN, width, BITS[0]).float()
            down_w = decode_mul1(t.w2[expert * words13:(expert + 1) * words13], width, HIDDEN, BITS[0]).float()
            gate_w = gate_w * self.scale(t.w13_global_scale, 0, expert)
            up_w = up_w * self.scale(t.w13_global_scale, 1, expert)
            down_w = down_w * t.w2_global_scale[expert].float()
            gate_svh, up_svh, down_suh = rot.intermediate[expert].float().split(width)
            rows = source[token]
            gate = self.had(self.had(rows * rot.gate_suh.view(-1, HIDDEN)[expert].float()) @ gate_w) * gate_svh
            up = self.had(self.had(rows * rot.up_suh.view(-1, HIDDEN)[expert].float()) @ up_w) * up_svh
            activated = 4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate) * (25.0 * torch.tanh(up / 25.0))
            down = self.had(self.had(activated * down_suh) @ down_w) * rot.down_svh.view(-1, HIDDEN)[expert].float()
            routes[token, slot] = down * weights[token, slot, None]
        output = torch.zeros_like(routes[:, 0])
        for slot in range(ids.shape[1]):
            output += routes[:, slot]
        return output


def oracle_error(value: torch.Tensor, reference: torch.Tensor) -> dict:
    difference = value.double() - reference.double()
    scale = reference.double().square().mean().sqrt().item()
    return dict(max_abs=float(difference.abs().max()), rms=float(difference.square().mean().sqrt()),
                ref_rms=scale, rel_rms=float(difference.square().mean().sqrt() / max(scale, 1e-30)),
                bf16_exact=float((value.float() == reference.bfloat16().float()).float().mean()))


def check(args):
    """Gates of one tree on one width; one JSON line per result, DUEL11_GATE lines for the verdicts."""
    from contextlib import ExitStack

    device = torch.device("cuda", 0)
    tree = Tree(args.label, args.path, f"{args.cache}/{args.label}")
    from b12x._lib.runtime_control import kernel_resolution_guard

    width = args.width
    caps = [int(v) for v in args.capacities.split(",")]
    inputs = Inputs(max(caps), device)
    layer = make_layer(tree, width, args.seed, device)
    sink = Path(args.output).open("a")

    def emit(**record):
        record = dict(arm=args.label, width=width, **record)
        sink.write(json.dumps(record) + "\n")
        sink.flush()
        return record

    programs = {cap: Program(tree, layer, width, cap, inputs) for cap in caps}
    for cap, program in programs.items():
        emit(kind="program", cap=cap, **program.describe())
    failures = []

    def gate(name, ok, **detail):
        emit(kind="gate", gate=name, ok=bool(ok), **detail)
        print("DUEL11_GATE " + json.dumps(dict(arm=args.label, width=width, gate=name, ok=bool(ok), **detail)), flush=True)
        if not ok:
            failures.append(name)

    # 1. spec == decode: row 0 of every batched M <= 64 against M=1, within and across capacities,
    #    and every prefix of a batch against the launch of that prefix alone.
    for kind in ("uniform", "skew", "hot"):
        inputs.select(kind, 0)
        reference = None
        for cap in caps:
            program = programs[cap]
            single = program.run(1)
            if reference is None:
                reference = single
            rows_list = [r for r in (1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 63, 64) if r <= cap]
            row0, prefix, eager = [], [], []
            previous = None
            for rows in rows_list:
                out = program.run(rows)
                row0.append(bool(torch.equal(bits_of(out[:1]), bits_of(single))))
                eager.append(bool(torch.equal(bits_of(program.run(rows, graph=False)), bits_of(out))))
                if previous is not None:
                    prefix.append(bool(torch.equal(bits_of(out[: previous.shape[0]]), bits_of(previous))))
                previous = out
            cross = bool(torch.equal(bits_of(single), bits_of(reference)))
            gate("row0_bitwise", all(row0) and cross and all(prefix) and all(eager), routes=kind, cap=cap,
                 rows=rows_list, row0=all(row0), cross_capacity=cross,
                 prefix=all(prefix), graph_equals_eager=all(eager), digest=digest(single))
    # 2. Prefix rows at the wide capacities (the unaligned and tail row counts of the brief).
    for cap in [c for c in caps if c > 80]:
        program = programs[cap]
        for kind in ("uniform", "skew"):
            inputs.select(kind, 0)
            full = program.run(cap)
            rows_list = sorted({r for r in (1, 17, 63, 64, 65, 127, 128, 129, 255, 256, 512, 581, 1023, 1024,
                                            2047, 2048, 2752, 2753, 3072, 4095, 4096) if r <= cap})
            ok = [bool(torch.equal(bits_of(program.run(r)), bits_of(full[:r]))) for r in rows_list]
            gate("prefix_bitwise", all(ok), routes=kind, cap=cap, rows=rows_list,
                 failed=[r for r, good in zip(rows_list, ok) if not good], digest=digest(full))
    # 3. F32 oracle over every capacity, with zero router weights and a single hot expert.
    oracle = Oracle(layer, width)
    emit(kind="oracle_layout", w13_global_scale=list(layer[0].w13_global_scale.shape),
         w2_global_scale=list(layer[0].w2_global_scale.shape))
    saved_weights = inputs.weights.clone()
    for kind in ("uniform", "skew", "hot", "zero"):
        inputs.select("uniform" if kind == "zero" else kind, 0)
        if kind == "zero":
            mask = torch.rand(inputs.weights.shape, generator=torch.Generator().manual_seed(5)) < 0.3
            inputs.weights[mask.to(device)] = 0.0
            inputs.weights[::7] = 0.0
        expected = {}
        for cap in caps:
            program = programs[cap]
            for rows in sorted({1, min(cap, 16), min(cap, 64), min(cap, 581), cap} | ({cap - 1} if cap > 80 else set())):
                if rows not in expected:
                    expected[rows] = oracle(inputs.x[:rows], inputs.ids[:rows], inputs.weights[:rows])
                out = program.run(rows)
                error = oracle_error(out.float(), expected[rows])
                finite = bool(torch.isfinite(out.float()).all())
                zero_rows_ok = True
                if kind == "zero":
                    dead = inputs.weights[:rows].abs().sum(1) == 0
                    zero_rows_ok = bool((out.float()[dead] == 0).all())
                gate("oracle", finite and error["rel_rms"] < args.oracle_rel_rms and zero_rows_ok,
                     routes=kind, cap=cap, rows=rows, zero_rows_ok=zero_rows_ok, digest=digest(out), **error)
        inputs.weights.copy_(saved_weights)
    # 4. Graph capture and replay with the kernel resolution frozen: several live M per capacity
    #    through the one compiled callable, no allocation, no new compile.
    cache_sizes = lambda: {name: len(getattr(module, "_CACHE")) for name, module in tree.modules.items()
                           if isinstance(getattr(module, "_CACHE", None), dict)}
    inputs.select("uniform", 0)
    for cap in caps:
        program = programs[cap]
        rows_list = sorted({r for r in (1, 2, 4, 8, 16, 32, 64, 80, 128, 256, 581, 1024, 2048, 2752, 2753, 4095, 4096)
                            if r <= cap})
        eager = {rows: program.run(rows, graph=False) for rows in rows_list}
        before_cache, callable_id = cache_sizes(), (id(program.launch.compiled), id(program.launch.topk_sum.compiled))
        with ExitStack() as stack:
            stack.enter_context(kernel_resolution_guard("duel11 frozen graph gate"))
            program._graphs.clear()
            graphs_ok = True
            for rows in rows_list:
                program.graph(rows)
            torch.cuda.synchronize()
            allocated = torch.cuda.memory_allocated(device)
            for _ in range(3):
                for rows in rows_list:
                    graphs_ok &= bool(torch.equal(bits_of(program.run(rows)), bits_of(eager[rows])))
            leaked = torch.cuda.memory_allocated(device) - allocated
        gate("graph_frozen", graphs_ok and leaked == 0 and cache_sizes() == before_cache
             and callable_id == (id(program.launch.compiled), id(program.launch.topk_sum.compiled)),
             cap=cap, rows=rows_list, replay_equals_eager=graphs_ok, allocated_delta=leaked,
             compile_cache_unchanged=cache_sizes() == before_cache)
    print(f"DUEL11_CHECK arm={args.label} width={width} failures={len(failures)} {sorted(set(failures))}", flush=True)
    return 1 if failures else 0


def sanitize(args):
    """Eager launches of the listed (capacity:rows) cells for a compute-sanitizer run of this process."""
    device = torch.device("cuda", 0)
    tree = Tree(args.label, args.path, f"{args.cache}/{args.label}")
    cells = parse_cells(args.cells)
    inputs = Inputs(max(r for _, r in cells), device)
    layer = make_layer(tree, args.width, args.seed, device)
    for kind in args.routes.split(","):
        inputs.select(kind, 0)
        for cap, rows in cells:
            program = Program(tree, layer, args.width, cap, inputs)
            started = time.time()
            out = program.run(rows, graph=False)
            print(f"DUEL11_SANITIZE arm={args.label} w{args.width} cap={cap} rows={rows} {kind} "
                  f"finite={bool(torch.isfinite(out.float()).all())} digest={digest(out)} "
                  f"seconds={time.time() - started:.1f}", flush=True)
            del program


def profile(args):
    """Repeated eager launches of the listed cells with a fresh route set each (run under nsys)."""
    device = torch.device("cuda", 0)
    tree = Tree(args.label, args.path, f"{args.cache}/{args.label}")
    cells = parse_cells(args.cells)
    inputs = Inputs(max(r for _, r in cells), device)
    layer = make_layer(tree, args.width, args.seed, device)
    for cap, rows in cells:
        program = Program(tree, layer, args.width, cap, inputs)
        for kind in args.routes.split(","):
            inputs.select(kind, 0)
            for _ in range(3):
                program.call(rows)
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_push(f"cell cap={cap} rows={rows} {kind}")
            for index in range(args.launches):
                inputs.select(kind, index + 1)
                torch.cuda.synchronize()
                program.call(rows)
                torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()
            print("DUEL11_PROFILE " + json.dumps(dict(arm=args.label, width=args.width, cap=cap, rows=rows,
                                                      routes=kind, launches=args.launches + 3)), flush=True)
        del program


# ----------------------------------------------------------------------------------------------
# info: measured ceilings
# ----------------------------------------------------------------------------------------------

def info(args):
    device = torch.device("cuda", 0)
    props = torch.cuda.get_device_properties(device)
    record = dict(name=props.name, capability=[props.major, props.minor], sms=props.multi_processor_count,
                  total_memory=props.total_memory, smem_optin=props.shared_memory_per_block_optin,
                  l2=getattr(props, "L2_cache_size", None), gpu=gpu_state())

    def timed(fn, repeats=5):
        fn()
        torch.cuda.synchronize()
        best = []
        for _ in range(repeats):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            fn()
            b.record()
            b.synchronize()
            best.append(a.elapsed_time(b) / 1000.0)
        return min(best), statistics.median(best)

    gib = 1 << 30
    for size_gib in (2, 4):
        src = torch.empty(size_gib * gib // 4, dtype=torch.int32, device=device).fill_(1)
        dst = torch.empty_like(src)
        for name, fn, moved in (
            ("copy", lambda: dst.copy_(src), 2 * size_gib),
            ("fill", lambda: dst.fill_(3), size_gib),
            ("read_sum", lambda: src.sum(dtype=torch.int64), size_gib),
            ("read_max", lambda: src.max(), size_gib),
        ):
            best, median = timed(fn)
            record[f"{name}_{size_gib}g_gib_s"] = dict(best=round(moved / best, 1), median=round(moved / median, 1),
                                                       bytes_moved_gib=moved)
        del src, dst
    for n in (4096, 8192):
        a = torch.randn((n, n), device=device, dtype=torch.float16)
        b = torch.randn((n, n), device=device, dtype=torch.float16)
        best, median = timed(lambda: a @ b)
        record[f"hgemm_{n}_tmac_s"] = dict(best=round(n ** 3 / best / 1e12, 2), median=round(n ** 3 / median / 1e12, 2))
        a = a.bfloat16()
        b = b.bfloat16()
        best, median = timed(lambda: a @ b)
        record[f"bf16gemm_{n}_tmac_s"] = dict(best=round(n ** 3 / best / 1e12, 2), median=round(n ** 3 / median / 1e12, 2))
        del a, b
    record["gpu_after"] = gpu_state()
    print("DUEL11_INFO " + json.dumps(record), flush=True)
    if args.output:
        Path(args.output).write_text(json.dumps(record, indent=1) + "\n")


# ----------------------------------------------------------------------------------------------
# export: CPU-only census
# ----------------------------------------------------------------------------------------------

# (name, hidden, widths, experts, top-k, bits, codebook, activation, SwiGLU limit, output dtypes)
CENSUS_FAMILIES = (
    ("ernie55f", 2048, (512, 1024, 2048), 512, 10, (4, 5), "mul1", "situ", None),
    ("hy4f", 1536, (384, 768, 1536), 512, 16, (4, 5), "mul1", "silu", 10.0),
    ("hy4", 6144, (512, 1024), 256, 8, (4, 5), "mul1", "silu", 10.0),
    ("kimik3", 3584, (512,), 896, 16, (2, 3), "mcg", "situ", None),
    ("kimik3m", 3584, (512,), 896, 16, (2, 3), "mul1", "situ", None),
    ("glm", 6144, (512,), 256, 8, (4, 5), "mcg", "silu", None),
    ("qwen4", 2560, (256,), 512, 10, (4, 5), "mcg", "silu", None),
)


def cuda_images(data: bytes):
    """Embedded CUDA ELF images of a CuTe AOT object (cuobjdump does not find them itself)."""
    import struct

    offset = 0
    while (offset := data.find(b"\x7fELF", offset)) >= 0:
        start = offset
        offset += 4
        blob = memoryview(data)[start:]
        if len(blob) < 64 or bytes(blob[:6]) != b"\x7fELF\x02\x01" or struct.unpack_from("<H", blob, 18)[0] != 190:
            continue
        phoff, shoff = struct.unpack_from("<QQ", blob, 32)
        phsize, phcount, shsize, shcount = struct.unpack_from("<HHHH", blob, 54)
        end = max(64, phoff + phsize * phcount, shoff + shsize * shcount)
        for i in range(shcount):
            entry = shoff + i * shsize
            if struct.unpack_from("<I", blob, entry + 4)[0] != 8:
                pos, size = struct.unpack_from("<QQ", blob, entry + 24)
                end = max(end, pos + size)
        for i in range(phcount):
            entry = phoff + i * phsize
            end = max(end, struct.unpack_from("<Q", blob, entry + 8)[0] + struct.unpack_from("<Q", blob, entry + 32)[0])
        yield bytes(blob[:end])
        offset = start + end


def inspect_object(path: Path, cuobjdump: str, keep_sass: bool = False) -> list:
    import collections
    import re

    kernels = []
    for index, blob in enumerate(cuda_images(path.read_bytes())):
        cubin = path.with_suffix(f".{index}.cubin")
        cubin.write_bytes(blob)
        resources = subprocess.check_output([cuobjdump, "--dump-resource-usage", str(cubin)], text=True)
        sass = subprocess.check_output([cuobjdump, "--dump-sass", str(cubin)], text=True)
        cubin.unlink()
        if keep_sass:
            path.with_suffix(f".{index}.sass").write_text(sass)
        usage, name = {}, None
        for line in resources.splitlines():
            found = re.search(r"Function (\S+?):", line)
            if found:
                name = found[1]
            fields = dict(re.findall(r"\b(REG|STACK|SHARED|LOCAL):(\d+)", line))
            if name and fields:
                usage[name] = {k: int(v) for k, v in fields.items()}
        name, counts, text = None, {}, {}
        for line in sass.splitlines():
            found = re.search(r"Function : (\S+)", line)
            if found:
                name = found[1]
                counts[name], text[name] = collections.Counter(), hashlib.sha256()
                continue
            found = re.match(r"\s*/\*[0-9a-f]{4,}\*/\s+(([A-Z][A-Z0-9_.]*).*?)\s*/\*", line)
            if name and found:
                counts[name][found[2].split(".")[0]] += 1
                text[name].update(found[1].encode())
        for fn, histogram in counts.items():
            short = re.sub(r"^kernel_cutlass_", "", fn)
            short = re.sub(r"_b12x\w*?(_\d+)?$", "", short)
            kernels.append(dict(function=short, symbol_sha=hashlib.sha256(fn.encode()).hexdigest()[:8],
                                resources=usage.get(fn), instructions=sum(histogram.values()),
                                ldl=histogram.get("LDL", 0), stl=histogram.get("STL", 0),
                                sass_sha256=text[fn].hexdigest()[:16]))
    return kernels


def export(args):
    """CPU-only: build every census program for one SM target as the packager would and record
    resource usage and a SASS hash per kernel."""
    tree = Tree(args.label, args.path, f"{args.cache}/{args.label}-sm{args.target}")
    os.environ["B12X_COMPILE_DISK_CACHE"] = "0"
    os.environ["B12X_COMPILE_MEMORY_CACHE"] = "0"
    from b12x._lib.aot_target import describe_target

    target = describe_target(args.target)
    output = Path(args.output) / f"{args.label}-sm{args.target}"
    output.mkdir(parents=True, exist_ok=True)
    report_path = Path(args.output) / f"{args.label}-sm{args.target}-programs.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    families = [f for f in CENSUS_FAMILIES if args.families in ("all", "") or f[0] in args.families.split(",")]
    sms = tree.mt.EXL3_AOT_MAX_SMS[(target.major, target.minor)]
    for name, hidden, widths, experts, topk, bits, codebook, activation, limit in families:
        for width in widths:
            for cap in CAPACITIES:
                stem = f"{name}_w{width}_m{cap}"
                if stem in report or (args.only and f"w{width}_m{cap}" not in args.only.split(",")):
                    continue
                ws = cap > 80
                block = 64 if ws else 8
                slots = tree.host.route_pack_capacity(cap * topk, block, experts, topk=topk)[1]
                for dtype in ("bf16", "fp32"):
                    options = dict(
                        size_m=cap, hidden_size=hidden, intermediate_size=width, tier0_num_experts=experts,
                        tier1_num_experts=experts, top_k=topk, route_num_experts=experts,
                        max_m_blocks=(slots + block - 1) // block, sms=sms, workspace_sms=sms,
                        max_shared_mem=target.shared_memory_per_block_optin,
                        force_tile_config=tree.impl._projection_mixed_tile_config(
                            None, hidden_size=hidden, intermediate_size=width, token_count=cap,
                            direct_topk_routes=False),
                        tier0_bits=bits[0], tier1_bits=bits[1], trellis_codebook=codebook, swiglu_limit=limit,
                        activation=activation, moe_block_size=block, rotation_input_dtype="bf16",
                        full_rotation_output_dtype=dtype, route_ids_dtype=torch.int32,
                        direct_topk_routes=False, force_blocks_per_sm=None)
                    if ws:
                        options["warp_specialized"] = True
                    key = stem + ("" if dtype == "bf16" else "_fp32")
                    try:
                        launch = tree.mt.compile_mixed_trellis(**options)
                        kernels = []
                        for label, compiled in (("core", launch.compiled), ("sum", launch.topk_sum.compiled)):
                            compiled.export_to_c(str(output), f"{key}_{label}", f"duel11_{label}")
                            kernels += [dict(part=label, **k) for k in
                                        inspect_object(output / f"{key}_{label}.o", args.cuobjdump, args.keep_sass)]
                        report[key] = dict(tile=list(options["force_tile_config"]), smem=launch.shared_memory_bytes,
                                           blocks_per_sm=launch.blocks_per_sm, kernels=kernels)
                    except Exception as error:
                        report[key] = dict(error=f"{type(error).__name__}: {str(error)[:300]}")
                    print("DUEL11_EXPORT " + json.dumps(dict(arm=args.label, target=args.target, program=key,
                                                             **{k: v for k, v in report[key].items() if k != "kernels"},
                                                             kernels=len(report[key].get("kernels", [])))), flush=True)
                    report_path.write_text(json.dumps(report, indent=1) + "\n")
    if torch.cuda.is_initialized():
        raise RuntimeError("offline export initialized CUDA")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="role", required=True)
    p = sub.add_parser("info")
    p.add_argument("--output", default="")
    p = sub.add_parser("drive")
    p.add_argument("--arm", action="append", required=True)
    p.add_argument("--widths", default="1024")
    p.add_argument("--cells", default="all", help="decode, prefill, all, or cap:rows,cap:rows")
    p.add_argument("--routes", default="uniform,skew")
    p.add_argument("--pairs", type=int, default=6)
    p.add_argument("--pool", type=int, default=8,
                   help="route sets cycled across replays; 1 replays one set (weights stay in L2 when they fit)")
    p.add_argument("--seed", type=int, default=20261204)
    p.add_argument("--output", required=True)
    p.add_argument("--cache", default="/tmp/b12x-cc")
    p = sub.add_parser("check")
    p.add_argument("--label", required=True)
    p.add_argument("--path", required=True)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--capacities", default=",".join(map(str, CAPACITIES)))
    p.add_argument("--oracle-rel-rms", type=float, default=5e-3)
    p.add_argument("--seed", type=int, default=20261204)
    p.add_argument("--output", required=True)
    p.add_argument("--cache", default="/tmp/b12x-cc")
    p = sub.add_parser("sanitize")
    p.add_argument("--label", required=True)
    p.add_argument("--path", required=True)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--cells", default="1:1,16:16,80:64,256:256,2752:2752,4096:4096")
    p.add_argument("--routes", default="uniform")
    p.add_argument("--seed", type=int, default=20261204)
    p.add_argument("--cache", default="/tmp/b12x-cc")
    p = sub.add_parser("profile")
    p.add_argument("--label", required=True)
    p.add_argument("--path", required=True)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--cells", default="1:1,16:16,80:64,256:256,2752:2752,4096:4096")
    p.add_argument("--routes", default="uniform")
    p.add_argument("--launches", type=int, default=20)
    p.add_argument("--seed", type=int, default=20261204)
    p.add_argument("--cache", default="/tmp/b12x-cc")
    p = sub.add_parser("export")
    p.add_argument("--label", required=True)
    p.add_argument("--path", required=True)
    p.add_argument("--target", type=int, required=True)
    p.add_argument("--families", default="all")
    p.add_argument("--output", required=True)
    p.add_argument("--cuobjdump", default="/usr/local/cuda/bin/cuobjdump")
    p.add_argument("--keep-sass", action="store_true")
    p.add_argument("--only", default="", help="comma-separated w<width>_m<capacity> programs")
    p.add_argument("--cache", default="/tmp/b12x-cc")
    args = parser.parse_args()
    code = {"info": info, "drive": drive, "check": check, "sanitize": sanitize, "profile": profile,
            "export": export}[args.role](args)
    sys.exit(code or 0)


if __name__ == "__main__":
    main()
