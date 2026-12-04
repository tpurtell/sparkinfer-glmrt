"""DeepSeek V4.1 native NVFP4 (W4A4) routed-expert kernels: matched A/B, oracle and gates.

Builds the dynamic NVFP4 kernel exactly as the CuteAFD exporter does (``export_b12x_v41_nvfp4_aot.py``:
one program per capacity, direct routing up to 4 rows, grouped above, the architecture SM count as
the cooperative grid) and launches it with the engine's 37-pointer + 7-scalar ABI on synthetic
checkpoint-layout NVFP4 tensors of the exact geometry (H 5120, E 384, top-6, I per role).

Several source trees ("arms") run inside one process on the same tensors, alternating cell by
cell, so an A/B shares the session, the card state and the data.

    drive     interleaved warm timing of every (role, capacity, live rows, routes) cell
    check     oracle, prefix-row and spec==decode bit checks, CUDA graph replay, compile keys
    sanitize  a few launches per cell (run under compute-sanitizer)
    profile   plain launches (run under nsys)
    ceiling   streaming memory bandwidth of the card at several working-set sizes
    census    offline (no device) compile for one SM target: dispatch, STACK/LOCAL/REG, SASS hash
    outdiff   compare output tensors saved by two sanitize runs (plain and under a sanitizer)
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

H = 5120
TOPK = 6
ROLES = {
    "spark_tp6": (384, 384, 6),
    "spark": (384, 576, 6),
    "spark_tp3": (384, 768, 6),
    # Timing reference only: the 576 shard stored zero-padded to 640 (exporter --pad-intermediate).
    "spark_pad640": (384, 640, 6),
    "rtx_backbone": (384, 2304, 6),
    "rtx_tp2": (384, 1152, 6),
    "dspark_tp2": (128, 1152, 3),
}
CAPACITIES = (1, 16, 80, 256, 1024, 4096)
DIRECT_ROUTE_MAX_ROWS = 4
DECODE_ROWS = (1, 2, 4, 8, 16, 32, 64)
WIDE_ROWS = (128, 255, 256, 512, 581, 1023, 1024, 2048, 2049, 2752, 3072, 4095, 4096)
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

_ARM_ENV: set = set()


def enter_tree(arm: str, root: str, cache_dir: str):
    """Make ``root`` the importable b12x of this process. ``root@KEY=VAL;KEY=VAL`` sets variables."""
    for key in _ARM_ENV:
        os.environ.pop(key, None)
    _ARM_ENV.clear()
    root, _, extra = root.partition("@")
    for item in filter(None, extra.split(";")):
        key, _, value = item.partition("=")
        os.environ[key] = value
        _ARM_ENV.add(key)
    for name in [m for m in sys.modules if m == "b12x" or m.startswith("b12x.")]:
        del sys.modules[name]
    os.environ["B12X_COMPILE_CACHE_DIR"] = cache_dir
    for known in [p for p in sys.path if p.endswith("/__duel12_tree__")]:
        sys.path.remove(known)
    while root in sys.path:
        sys.path.remove(root)
    sys.path.insert(0, root)
    import b12x

    found = Path(b12x.__file__).resolve().parents[1]
    if found != Path(root).resolve():
        raise RuntimeError(f"{arm}: b12x resolved to {found}, expected {root}")


def swizzle(scales: torch.Tensor) -> torch.Tensor:
    """Logical [E, rows, cols] block scales to the 128x4 scale-plane storage order."""
    e, rows, cols = scales.shape
    assert rows % 128 == 0 and cols % 4 == 0
    v = scales.reshape(e, rows // 128, 4, 32, cols // 4, 4)  # e, row tile, row quarter, row%32, col group, col%4
    return v.permute(0, 1, 4, 3, 2, 5).contiguous()  # e, row tile, col group, row%32, row quarter, col%4


class Data:
    """Checkpoint-layout NVFP4 tensors of one role, the hidden rows and the routes."""

    def __init__(self, role: str, max_rows: int, seed: int = 12, device: str = "cuda"):
        self.role = role
        self.experts, self.n, self.topk = ROLES[role]
        e, n, k = self.experts, self.n, H
        g = torch.Generator(device=device).manual_seed(seed + n)

        def codes(*shape):
            return torch.randint(0, 256, shape, device=device, generator=g, dtype=torch.int32).to(torch.uint8)

        def scales(rows, cols):
            # E4M3 block scales 0.5 .. 1.9375 with all eight mantissas.
            value = torch.randint(0, 16, (e, rows, cols), device=device, generator=g, dtype=torch.int32)
            return (0.5 * (1 + (value >> 3)) * (1 + (value & 7).float() / 8)).to(torch.float8_e4m3fn)

        self.w13 = codes(e, 2 * n, k // 2)          # rows [up; gate], two E2M1 codes per byte
        self.w2 = codes(e, k, n // 2)
        self.sf13_logical = scales(2 * n, k // 16)
        self.sf2_logical = scales(k, n // 16)
        self.sf13 = swizzle(self.sf13_logical)
        self.sf2 = swizzle(self.sf2_logical)
        idx = torch.arange(e, device=device)
        self.ws13 = (1.0 + 0.25 * (idx % 3).float()) / (2.6 * 1.2 * k ** 0.5)
        self.ws2 = (1.0 + 0.5 * (idx % 2).float()) / (2.6 * 1.2 * n ** 0.5) * 4.0
        self.a1 = (64.0 * torch.pow(2.0, (idx % 3).float() - 1)).contiguous()   # 1 / input_scale
        self.a2 = (32.0 * torch.pow(2.0, (idx % 2).float())).contiguous()
        self.alpha = (self.ws13 / self.a1).contiguous()
        self.down_alpha = (self.ws2 / self.a2).contiguous()
        self.x = torch.randn(max_rows, k, device=device, generator=g).bfloat16()
        self.routes = {}
        uniform = torch.rand(max_rows, e, device=device, generator=g).topk(self.topk, -1).indices
        # Skewed: Zipf-like expert popularity, as real routers concentrate rows on few experts.
        popularity = 1.0 / (torch.randperm(e, device=device, generator=g).float() + 4.0)
        gumbel = -torch.log(-torch.log(torch.rand(max_rows, e, device=device, generator=g)))
        skewed = (popularity.log()[None, :] * 1.5 + gumbel).topk(self.topk, -1).indices
        gates = torch.rand(max_rows, self.topk, device=device, generator=g) + 0.05
        gates = (gates / gates.sum(-1, keepdim=True)).contiguous()
        for name, ids in (("uniform", uniform), ("skewed", skewed)):
            self.routes[name] = (ids.int().contiguous(), gates)
        # Hot: every row on the same top-k experts. Their weights stay cache resident, so the
        # cell shows the kernel's compute rate with the weight stream taken out.
        hot = torch.arange(self.topk, device=device).expand(max_rows, self.topk)
        self.routes["hot"] = (hot.int().contiguous(), gates)
        # Masked: a third of the routes carry an out-of-range expert id and must stay untouched.
        masked = uniform.int().clone()
        hole = torch.rand(max_rows, self.topk, device=device, generator=g) < 0.34
        hole[0, 0] = True
        masked[hole] = -1
        self.routes["masked"] = (masked.contiguous(), gates)

    def mutate(self, seed: int):
        g = torch.Generator(device=self.x.device).manual_seed(seed)
        self.x.copy_(torch.randn(self.x.shape, device=self.x.device, generator=g).bfloat16())


class Arm:
    """One capacity of one role compiled from one tree, with its own scratch arena."""

    def __init__(self, data, capacity: int, tile_m, shards: int, clusters=None, allocate=True):
        from b12x._lib.aot_target import target_for
        from b12x.moe.fused_moe import _impl as moe
        from b12x.moe.fused_moe._tuning import MoeDecodeConfig

        self.data, self.capacity_request = data, capacity
        e, n, topk = data.experts, data.n, data.topk
        device = data.x.device
        props = torch.cuda.get_device_properties(device)
        self.moe = moe
        weight_plan = moe.plan_b12x_fp4_moe_weights(
            quant_modes="nvfp4", source_format="modelopt_nvfp4", activation="silu",
            params_dtype=torch.bfloat16, num_experts=e, hidden_size=H, intermediate_size=n,
            w13_layout="w13")
        route_mode = "direct" if capacity <= DIRECT_ROUTE_MAX_ROWS else "grouped"
        config = MoeDecodeConfig(
            backend="dynamic", route_planner="internal", max_active_clusters=None,
            dynamic_tile_m=tile_m, dynamic_route_mode=route_mode, w4a16_route_mode=None,
            nvfp4_share_input=False)
        scratch_plan = moe.plan_tp_moe_scratch(
            moe.TPMoEScratchCaps(
                max_tokens=capacity, core_token_counts=(capacity,), num_topk=topk, device=device,
                weight_plan=weight_plan, quant_mode="nvfp4", decode_config=config,
                deterministic_output=True, swiglu_limit=10),
            prewarm_launches=False)
        plan = scratch_plan.launch_plan
        self.capacity = plan.routed_rows // topk
        self.core = core = scratch_plan._core_workspace_plan
        self.route_mode = route_mode
        self.tile_m = plan.execution.tile_m
        self.shards = shards if route_mode == "direct" or shards == 0 else 1
        workspace_sms = target_for((props.major, props.minor)).multi_processor_count
        launch_clusters = workspace_sms if clusters is None else clusters
        before = set(moe._DYNAMIC_KERNEL_CACHE)
        t0 = time.time()
        self.compiled, self.clusters = moe._get_dynamic_kernel(
            e, self.capacity, H, n, topk, plan.max_rows,
            topk_ids_dtype=torch.int32, fast_math=True, activation="silu", quant_mode="nvfp4",
            w4a8_repacked=False, nvfp4_materialize_intermediate=False,
            share_input_across_experts=False, direct_routing=route_mode == "direct",
            planned_tile_m=self.tile_m, deterministic_output=True, swiglu_limit=10,
            mac_override=launch_clusters, nvfp4_output_shards=self.shards)
        self.compile_s = time.time() - t0
        self.new_keys = [k for k in moe._DYNAMIC_KERNEL_CACHE if k not in before]
        self.cache_size = len(moe._DYNAMIC_KERNEL_CACHE)
        self.clusters = min(self.clusters, props.multi_processor_count)
        self.max_rows = plan.max_rows
        if not allocate:
            return
        self.arena = torch.zeros(moe._core_workspace_nbytes(core) + 4096, dtype=torch.uint8, device=device)
        self.arena[-4096:] = 0xA5
        self.t = moe._map_core_workspace_views(core, self.arena, do_init=True)
        self.rows_padded = self.t["packed_input"].shape[1] if self.t["packed_input"].dim() > 1 else None
        packed = next(s for s in core.tensor_specs if s.name == "packed_input")
        self.rows_padded = packed.shape[1]
        self.routes = self.t["route_output"]
        assert tuple(self.routes.shape) == (self.capacity * topk, H) and self.routes.dtype == torch.bfloat16
        self._graphs = {}
        self._ptr = None

    def describe(self):
        core = self.core
        return dict(capacity=self.capacity, route_mode=self.route_mode, tile_m=self.tile_m, shards=self.shards,
                    clusters=self.clusters, max_rows=self.max_rows, rows_padded=self.rows_padded,
                    task_capacity=core.dynamic_task_capacity, physical_tiles=core.dynamic_physical_tiles,
                    scratch_bytes=self.moe._core_workspace_nbytes(core), compile_s=round(self.compile_s, 1))

    def _args(self, rows: int, route: str):
        import cutlass
        import cutlass.cute as cute
        from cutlass.cute.runtime import make_ptr

        d, t = self.data, self.t
        ids, gates = d.routes[route]

        def gptr(dtype, tensor, align=16):
            return make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)

        fp4, sf, i32 = cutlass.Float4E2M1FN, cutlass.Float8E4M3FN, cutlass.Int32
        return (
            gptr(cutlass.BFloat16, d.x), gptr(i32, ids, 4), gptr(cutlass.Float32, gates, 4),
            gptr(fp4, t["packed_input"]), gptr(sf, t["packed_input_scale"]),
            gptr(cutlass.Uint8, t["packed_input"]), gptr(cutlass.Uint8, t["packed_input_scale"]),
            gptr(cutlass.Uint32, t["materialized_intermediate"]),
            t["barrier_count"], t["barrier_epoch"], t["pair_head"], t["producers_done_count"],
            t["all_work_published"], t["task_head"], t["task_tail"],
            gptr(i32, t["task_ready"], 4), gptr(i32, t["task_expert"], 4), gptr(i32, t["task_m_tile"], 4),
            gptr(i32, t["task_slice_begin"], 4), gptr(i32, t["task_slice_count"], 4),
            gptr(i32, t["task_valid_rows"], 4), gptr(i32, t["tile_write_count"], 4),
            d.w13.permute(1, 2, 0), gptr(sf, d.sf13), gptr(sf, d.sf13),
            d.w2.permute(1, 2, 0), gptr(sf, d.sf2),
            t["row_counts"], t["expert_write_rows"], t["expert_tile_base"],
            d.a1, d.alpha, d.down_alpha, d.a2,
            gptr(cutlass.BFloat16, self.routes), gptr(i32, t["token_map"], 4),
            gptr(cutlass.Float32, t["token_weights"], 4),
            rows, self.max_rows, rows * d.topk, self.rows_padded,
            self.core.dynamic_task_capacity, self.core.dynamic_physical_tiles, self.clusters,
        )

    def launch(self, rows: int, route: str):
        from b12x._lib.utils import current_cuda_stream

        self.compiled(*self._args(rows, route), current_cuda_stream())

    def graph(self, rows: int, route: str):
        key = (rows, route)
        if key not in self._graphs:
            self.launch(rows, route)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            before = alloc_events()
            with torch.cuda.graph(g):
                self.launch(rows, route)
            self.graph_alloc = alloc_events() - before
            self._graphs[key] = g
        return self._graphs[key]

    def run(self, rows: int, route: str, *, graph=False) -> torch.Tensor:
        """Poison the route rows, launch, and return a clone of the live [rows, topk, H] routes."""
        self.routes.fill_(float("nan"))
        if graph:
            self.graph(rows, route).replay()
        else:
            self.launch(rows, route)
        torch.cuda.synchronize()
        live = rows * self.data.topk
        assert torch.isnan(self.routes[live:]).all(), f"route rows written past {live}"
        assert bool((self.arena[-4096:] == 0xA5).all()), "arena guard overwritten"
        return self.routes[:live].reshape(rows, self.data.topk, H).clone()

    def time(self, rows: int, route: str, iters: int) -> float:
        g = self.graph(rows, route)
        g.replay()
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(iters):
            g.replay()
        b.record()
        b.synchronize()
        return a.elapsed_time(b) * 1000.0 / iters


def alloc_events() -> int:
    return int(torch.cuda.memory_stats().get("allocation.all.allocated", 0))


def empty_capture_allocs() -> int:
    """Allocator events of capturing a graph around one in-place op (the capture's own cost)."""
    scratch = torch.zeros(16, device="cuda")
    g = torch.cuda.CUDAGraph()
    before = alloc_events()
    with torch.cuda.graph(g):
        scratch.add_(1.0)
    return alloc_events() - before


def digest(value: torch.Tensor) -> str:
    return hashlib.sha256(value.contiguous().view(torch.int16).cpu().numpy().tobytes()).hexdigest()[:16]


def same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return bool(torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)))


def nvml_state():
    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        out = {}
        for name, fn in (("sm_mhz", lambda: pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM)),
                         ("power_w", lambda: pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0),
                         ("temp_c", lambda: pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)),
                         ("util", lambda: pynvml.nvmlDeviceGetUtilizationRates(h).gpu)):
            try:
                out[name] = fn()
            except Exception as error:  # telemetry only
                out[name] = type(error).__name__
        return out
    except Exception as error:  # pragma: no cover - telemetry only
        return dict(error=type(error).__name__)


def host_state():
    """SoC-side telemetry of a GB10 (NVML reports little there)."""
    out = {}
    for name, path in (("cpu_khz", "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"),):
        try:
            out[name] = int(Path(path).read_text())
        except Exception:
            pass
    temps = []
    for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*/temp")):
        try:
            temps.append(int(zone.read_text()) / 1000.0)
        except Exception:
            pass
    if temps:
        out["soc_temp_max_c"] = max(temps)
    return out


# ---------------------------------------------------------------------------------------------
# Reference W4A4 oracle (independent of the kernels: plain float64 torch on dequantized tensors).


def dequant(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """[rows, k/2] bytes and logical [rows, k/16] E4M3 block scales to float64 [rows, k]."""
    lut = torch.tensor(E2M1 + tuple(-v for v in E2M1), dtype=torch.float64, device=codes.device)
    lo, hi = codes & 15, codes >> 4
    values = lut[torch.stack((lo, hi), -1).long().reshape(codes.shape[0], -1)]
    return values * scales.double().repeat_interleave(16, dim=1)


def e4m3_rn(value: torch.Tensor) -> torch.Tensor:
    """Round non-negative float64 to E4M3 (round to nearest even, saturating at 448)."""
    safe = value.clamp_min(2.0 ** -12)
    exponent = torch.floor(torch.log2(safe)).clamp(min=-6.0, max=8.0)
    step = torch.pow(2.0, exponent - 3)
    return (torch.round(value / step) * step).clamp(max=448.0)


def quantize_a4(values: torch.Tensor, reciprocal: float) -> torch.Tensor:
    """NVFP4 activation quantization of float32 rows, in the kernels' float32 evaluation order.

    Per 16 values: scale = E4M3(gs * (amax * (1/6))), codes = E2M1(value * ((1/scale) * gs)), both
    round-to-nearest-even; the dequantized value is code * scale / gs (returned as float64).
    BF16 inputs make exact rounding ties common, so the float32 order is part of the semantics.
    """
    f32 = torch.float32
    gs = torch.tensor(reciprocal, dtype=f32, device=values.device)
    blocks = values.to(f32).reshape(values.shape[0], -1, 16)
    amax = blocks.abs().amax(-1, keepdim=True)
    rcp6 = torch.tensor(1.0, dtype=f32, device=values.device) / 6.0
    scale = (gs * (amax * rcp6)).clamp(max=448.0)
    sf = e4m3_rn(scale.double())
    inv = torch.where(sf > 0, 1.0 / sf.to(f32), torch.zeros_like(scale))
    scaled = (blocks * (inv * gs)).double()
    mag = scaled.abs()
    code = torch.zeros_like(mag, dtype=torch.long)
    for j, midpoint in enumerate([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.]):
        code = torch.where((mag > midpoint) | ((mag == midpoint) & (j % 2 == 1)), j + 1, code)
    levels = torch.tensor(E2M1, dtype=torch.float64, device=values.device)
    return (scaled.sign() * levels[code] * sf / float(gs)).reshape(values.shape)


def oracle(data: Data, rows: int, route: str, pick=None) -> torch.Tensor:
    """Float64 routes [rows, topk, H] (NaN where the route is masked) for the listed rows."""
    ids, gates = data.routes[route]
    out = torch.full((rows, data.topk, H), float("nan"), dtype=torch.float64, device=data.x.device)
    n = data.n
    row_list = range(rows) if pick is None else pick
    by_expert = {}
    for r in row_list:
        for s in range(data.topk):
            e = int(ids[r, s])
            if 0 <= e < data.experts:
                by_expert.setdefault(e, []).append((r, s))
    for e, pairs in by_expert.items():
        rr = torch.tensor([p[0] for p in pairs], device=data.x.device)
        ss = torch.tensor([p[1] for p in pairs], device=data.x.device)
        w13 = dequant(data.w13[e], data.sf13_logical[e])
        w2 = dequant(data.w2[e], data.sf2_logical[e])
        qx = quantize_a4(data.x[rr].float(), float(data.a1[e]))
        # The kernels accumulate code*scale products (the 1/gs factor rides in alpha) in float32.
        fc1 = ((qx * float(data.a1[e])) @ w13.T).float() * data.alpha[e]
        up, gate = fc1[:, :n], fc1[:, n:]
        gate, up = gate.clamp(max=10), up.clamp(-10, 10)
        act = (gate * (1.0 / (1.0 + torch.exp(-gate))) * up).bfloat16()
        qa = quantize_a4(act.float(), float(data.a2[e]))
        # One BF16 partial per intermediate K128 slice, accumulated in BF16 route by route weight.
        total = torch.zeros(len(pairs), H, dtype=torch.float32, device=data.x.device)
        for begin in range(0, n, 128):
            part = ((qa[:, begin:begin + 128] * float(data.a2[e])) @ w2[:, begin:begin + 128].T).float()
            part = (part * data.down_alpha[e]).bfloat16().float()
            # One fused multiply-add in float32 (exact in float64 before the float32 rounding).
            total = (total.double() + gates[rr, ss][:, None].double() * part.double()).float().bfloat16().float()
        out[rr, ss] = total.double()
    return out


def oracle_error(got: torch.Tensor, ref: torch.Tensor) -> dict:
    live = ~torch.isnan(ref)
    g, r = got.double()[live], ref[live]
    rel_l2 = float(((g - r).norm() / r.norm().clamp_min(1e-30)))
    return dict(rel_l2=rel_l2, max_abs=float((g - r).abs().max()), ref_rms=float(r.pow(2).mean().sqrt()),
                exact_frac=float((g == r).double().mean()), finite=bool(torch.isfinite(g).all()))


# ---------------------------------------------------------------------------------------------


def parse_configs(args):
    roles = args.roles.split(",")
    caps = [int(c) for c in args.caps.split(",")]
    return roles, caps


def rows_for(cap: int, requested):
    if requested:
        return [r for r in requested if r <= cap]
    if cap <= 80:
        return [r for r in DECODE_ROWS if r <= cap]
    return [r for r in WIDE_ROWS if r <= cap and r > cap // 4 - 1] if cap > 256 else [r for r in WIDE_ROWS if r <= cap]


def tile_arg(value: str):
    return None if value == "auto" else int(value)


def iters_for(microseconds: float, budget_us: float) -> int:
    return int(max(3, min(2000, budget_us / max(microseconds, 1.0))))


def drive(args):
    arms = [a.split("=", 1) for a in args.arm]
    roles, caps = parse_configs(args)
    requested = [int(r) for r in args.rows.split(",")] if args.rows else None
    route_names = args.routes.split(",")
    out_path = Path(args.output)
    with out_path.open("a") as sink:
        for role in roles:
            torch.cuda.empty_cache()
            data = Data(role, max(caps))
            for cap in caps:
                built = {}
                for arm, root in arms:
                    enter_tree(arm, root, f"{args.cache}/{arm}")
                    built[arm] = Arm(data, cap, tile_arg(args.tile_m), args.shards)
                    print(f"DUEL12_BUILD {role} cap={cap} {arm} " + json.dumps(built[arm].describe()), flush=True)
                ref_name = arms[0][0]
                for rows in rows_for(cap, requested):
                    for route in route_names:
                        outs = {arm: built[arm].run(rows, route, graph=True) for arm, _ in arms}
                        record = dict(role=role, n=data.n, cap=cap, rows=rows, route=route,
                                      digest=digest(outs[ref_name]),
                                      experts=int(data.routes[route][0][:rows].unique().numel()))
                        probe = built[ref_name].time(rows, route, 3)
                        iters = iters_for(probe, args.budget_us)
                        warm = {arm: [] for arm, _ in arms}
                        state = []
                        for pair in range(args.pairs):
                            order = arms if pair % 2 == 0 else arms[::-1]
                            for arm, _ in order:
                                warm[arm].append(built[arm].time(rows, route, iters))
                            state.append({**nvml_state(), **host_state()})
                        for arm, _ in arms:
                            record[arm] = dict(warm_us=[round(v, 2) for v in warm[arm]],
                                               same_bits=same_bits(outs[arm], outs[ref_name]),
                                               tile_m=built[arm].tile_m)
                        record["iters"] = iters
                        record["state"] = state
                        sink.write(json.dumps(record) + "\n")
                        sink.flush()
                        base = statistics.median(warm[ref_name])
                        summary = " ".join(
                            f"{arm}={statistics.median(warm[arm]):.1f}us({statistics.median(warm[arm]) / base - 1:+.1%})"
                            + ("" if record[arm]["same_bits"] else "[bits differ]")
                            for arm, _ in arms)
                        print(f"DUEL12 {role} cap={cap} rows={rows} {route} {summary}", flush=True)
                del built
            del data


def check(args):
    """Oracle, prefix rows, spec==decode, graph replay and compile-key gates of one tree."""
    enter_tree("check", args.path, f"{args.cache}/check")
    roles, caps = parse_configs(args)
    failures = 0

    def gate(name, ok, **detail):
        nonlocal failures
        failures += not ok
        print("DUEL12_GATE " + json.dumps(dict(gate=name, ok=bool(ok), **detail)), flush=True)

    control_allocs = empty_capture_allocs()
    for role in roles:
        torch.cuda.empty_cache()
        data = Data(role, max(caps))
        decode_row0 = {}
        for cap in caps:
            arm = Arm(data, cap, tile_arg(args.tile_m), args.shards)
            keys_after_build = arm.cache_size
            rows_list = rows_for(cap, [int(r) for r in args.rows.split(",")] if args.rows else None)
            full = {}
            for route in ("uniform", "skewed", "masked"):
                for rows in rows_list:
                    got = arm.run(rows, route)
                    again = arm.run(rows, route)
                    replay = arm.run(rows, route, graph=True)
                    replay2 = arm.run(rows, route, graph=True)
                    before = alloc_events()
                    arm.graph(rows, route).replay()
                    torch.cuda.synchronize()
                    replay_allocs = alloc_events() - before
                    ids = data.routes[route][0][:rows]
                    valid = ((ids >= 0) & (ids < data.experts))[:, :, None].expand_as(got)
                    hole = got[~valid]
                    untouched = bool(torch.isnan(hole).all() or (hole == 0).all()) if hole.numel() else True
                    pick = None if rows <= 16 else sorted(set([0, 1, rows // 2, rows - 2, rows - 1]))
                    ref = oracle(data, rows, route, pick)
                    err = oracle_error(got, ref)
                    live_ok = bool(torch.isfinite(got[valid]).all())
                    gate("oracle", err["finite"] and err["rel_l2"] < args.oracle_rel_l2 and live_ok
                         and err["exact_frac"] >= args.oracle_exact,
                         role=role, cap=cap, rows=rows, route=route, digest=digest(got), **err)
                    gate("repeat_and_graph_bits",
                         same_bits(got, again) and same_bits(got, replay) and same_bits(got, replay2),
                         role=role, cap=cap, rows=rows, route=route)
                    gate("graph_zero_alloc", arm.graph_alloc <= control_allocs and replay_allocs <= 0,
                         role=role, cap=cap, rows=rows, route=route, capture_allocs=arm.graph_alloc,
                         empty_capture_allocs=control_allocs, replay_allocs=replay_allocs)
                    gate("masked_zero_or_untouched", untouched, role=role, cap=cap, rows=rows, route=route,
                         zero=bool(hole.numel() and (hole == 0).all()))
                    full[(route, rows)] = got
                # Prefix rows: a row's routes do not depend on how many rows follow it.
                top = max(rows_list)
                for rows in rows_list:
                    gate("prefix_rows", same_bits(full[(route, rows)], full[(route, top)][:rows]),
                         role=role, cap=cap, rows=rows, of=top, route=route)
                if cap <= 80:
                    for rows in rows_list:
                        decode_row0[(route, cap, rows)] = full[(route, rows)][0]
            gate("no_live_row_compile_keys", arm.moe._DYNAMIC_KERNEL_CACHE.__len__() == keys_after_build,
                 role=role, cap=cap, kernels=keys_after_build, live_rows=rows_list)
            del arm
        # spec == decode: row 0 is the same bits at every decode capacity and live row count.
        for route in ("uniform", "skewed", "masked"):
            items = [(key, value) for key, value in decode_row0.items() if key[0] == route]
            if not items:
                continue
            first = items[0][1]
            bad = [key[1:] for key, value in items if not same_bits(value, first)]
            gate("spec_eq_decode_row0", not bad, role=role, route=route, cells=len(items), differing=bad[:12])
        del data
    print(f"DUEL12_CHECK failures={failures}", flush=True)
    return 1 if failures else 0


def sanitize(args):
    enter_tree("sanitize", args.path, f"{args.cache}/sanitize")
    roles, caps = parse_configs(args)
    requested = [int(r) for r in args.rows.split(",")]
    for role in roles:
        data = Data(role, max(caps))
        for cap in caps:
            arm = Arm(data, cap, tile_arg(args.tile_m), args.shards)
            for rows in [r for r in requested if r <= cap and (cap <= 80 or r > 80 or cap == 256)]:
                for route in args.routes.split(","):
                    seen = collections.Counter()
                    for index in range(args.repeat):
                        got = arm.run(rows, route)
                        seen[digest(got)] += 1
                        if args.save:
                            torch.save(got.cpu(), f"{args.save}-{role}-{cap}-{rows}-{route}-{index}.pt")
                    print(f"DUEL12_SANITIZE {role} cap={cap} rows={rows} {route} "
                          f"digest={','.join(f'{d}x{c}' for d, c in seen.most_common())}", flush=True)
            del arm
        del data
    return 0


def profile(args):
    enter_tree("profile", args.path, f"{args.cache}/profile")
    roles, caps = parse_configs(args)
    requested = [int(r) for r in args.rows.split(",")] if args.rows else None
    for role in roles:
        data = Data(role, max(caps))
        for cap in caps:
            arm = Arm(data, cap, tile_arg(args.tile_m), args.shards)
            for rows in rows_for(cap, requested):
                for route in args.routes.split(","):
                    for _ in range(3):
                        arm.launch(rows, route)
                    torch.cuda.synchronize()
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record()
                    for _ in range(args.launches):
                        arm.launch(rows, route)
                    b.record()
                    b.synchronize()
                    print("DUEL12_PROFILE " + json.dumps(dict(
                        role=role, cap=cap, rows=rows, route=route, **arm.describe(),
                        mean_us=round(a.elapsed_time(b) * 1000.0 / args.launches, 2),
                        graph_us=round(min(arm.time(rows, route, 20) for _ in range(3)), 2))), flush=True)
            del arm
        del data
    return 0


def ceiling(args):
    """Card ceilings: streaming read bandwidth (device memcpy and reduction) at several sizes."""
    props = torch.cuda.get_device_properties(0)
    print("DUEL12_DEVICE " + json.dumps(dict(name=props.name, sm=f"{props.major}{props.minor}",
                                             sms=props.multi_processor_count,
                                             total_gib=round(props.total_memory / 2 ** 30, 1))), flush=True)
    for megabytes in (4, 16, 64, 256, 1024, 2048):
        n = megabytes * 2 ** 20
        src = torch.randint(0, 255, (n,), dtype=torch.uint8, device="cuda")
        dst = torch.empty_like(src)
        view = src.view(torch.int64)
        results = {}
        for name, fn, moved in (("copy", lambda: dst.copy_(src), 2 * n), ("read_sum", lambda: view.sum(), n)):
            fn()
            torch.cuda.synchronize()
            best = 1e30
            for _ in range(7):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                reps = max(1, (256 * 2 ** 20) // n)
                for _ in range(reps):
                    fn()
                b.record()
                b.synchronize()
                best = min(best, a.elapsed_time(b) / reps)
            results[name] = round(moved / (best * 1e-3) / 1e9, 1)
        print("DUEL12_CEILING " + json.dumps(dict(megabytes=megabytes, gb_per_s=results,
                                                  **nvml_state(), **host_state())), flush=True)
        del src, dst, view
    return 0


def cuda_images(data: bytes):
    """Embedded CUDA ELF images of a CuTe AOT object."""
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


def census(args):
    """Offline compile of every (role, capacity) for one SM target; nothing touches a device."""
    import collections
    import re
    import subprocess
    from types import SimpleNamespace

    os.environ["B12X_COMPILE_DISK_CACHE"] = "0"
    os.environ["B12X_COMPILE_MEMORY_CACHE"] = "0"
    enter_tree(args.label, args.path, f"{args.cache}/census-{args.label}-{args.target}")
    from b12x._lib.aot_target import describe_target

    describe_target(args.target)
    roles, caps = parse_configs(args)
    dump = "/usr/local/cuda/bin/cuobjdump"
    failures = 0
    for role in roles:
        experts, n, topk = ROLES[role]
        stub = SimpleNamespace(experts=experts, n=n, topk=topk,
                               x=SimpleNamespace(device=torch.device("cuda", 0)))
        for cap in caps:
            arm = Arm(stub, cap, tile_arg(args.tile_m), args.shards, allocate=False)
            directory = Path(args.output) / f"{args.label}-{args.target}" / f"{role}-m{cap}"
            directory.mkdir(parents=True, exist_ok=True)
            arm.compiled.export_to_c(str(directory), "k", "duel12_k")
            kernels = []
            for index, blob in enumerate(cuda_images((directory / "k.o").read_bytes())):
                cubin = directory / f"k-{index}.cubin"
                cubin.write_bytes(blob)
                resources = subprocess.check_output([dump, "--dump-resource-usage", str(cubin)], text=True)
                sass = subprocess.check_output([dump, "--dump-sass", str(cubin)], text=True)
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
                        counts[name] = collections.Counter()
                        text[name] = hashlib.sha256()
                        continue
                    found = re.match(r"\s*/\*[0-9a-f]{4,}\*/\s+(([A-Z][A-Z0-9_.]*).*?)\s*/\*", line)
                    if name and found:
                        counts[name][found[2].split(".")[0]] += 1
                        text[name].update(found[1].encode())
                for fn, histogram in counts.items():
                    use = usage.get(fn, {})
                    failures += bool(use.get("STACK", 1) or use.get("LOCAL", 1))
                    kernels.append(dict(resources=use, instructions=sum(histogram.values()),
                                        ldl=histogram.get("LDL", 0), stl=histogram.get("STL", 0),
                                        sass_sha256=text[fn].hexdigest()[:16]))
            keys = [repr(k) for k in arm.moe._DYNAMIC_KERNEL_CACHE if k[4] == n]
            print("DUEL12_CENSUS " + json.dumps(dict(
                arm=args.label, target=args.target, role=role, n=n, cap=cap, tile_m=arm.tile_m,
                route_mode=arm.route_mode, half_atom_gate=any("fc1_gate_half_atom" in k for k in keys),
                vector_output_update=any("vector_output_update" in k for k in keys),
                key_sha256=hashlib.sha256("|".join(keys).encode()).hexdigest()[:16],
                kernels=kernels)), flush=True)
    if torch.cuda.is_initialized():
        raise RuntimeError("offline census initialized CUDA")
    print(f"DUEL12_CENSUS_DONE arm={args.label} target={args.target} stack_or_local_failures={failures}", flush=True)
    return 1 if failures else 0


def outdiff(args):
    """Bitwise comparison of ``sanitize --save`` outputs: reference prefix against another prefix."""
    import glob

    reference = {f[len(args.reference) + 1:].rsplit("-", 1)[0]: f
                 for f in sorted(glob.glob(args.reference + "-*.pt"))}
    failures = 0
    for name in sorted(glob.glob(args.other + "-*.pt")):
        cell = name[len(args.other) + 1:].rsplit("-", 1)[0]
        got, ref = torch.load(name), torch.load(reference[cell])
        bad = got.view(torch.int16) != ref.view(torch.int16)
        failures += bool(bad.any())
        print("DUEL12_OUTDIFF " + json.dumps(dict(
            file=Path(name).name, same_bits=not bool(bad.any()), differing=int(bad.sum()),
            elements=bad.numel(), rows=int(bad.any(-1).any(-1).sum()),
            zero_where_reference_is_not=int(((got == 0) & (ref != 0)).sum()))), flush=True)
    print(f"DUEL12_OUTDIFF_DONE failures={failures}", flush=True)
    return 1 if failures else 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)

    def common(q):
        q.add_argument("--roles", default="spark_tp6,spark")
        q.add_argument("--caps", default=",".join(map(str, CAPACITIES)))
        q.add_argument("--rows", default=None)
        q.add_argument("--routes", default="skewed,uniform")
        q.add_argument("--tile-m", default="16", help="exporter --tile-m (CuteAFD ships 16)")
        q.add_argument("--shards", type=int, default=0, help="exporter --output-shards (CuteAFD ships 0)")
        q.add_argument("--cache", default="/cc")

    q = sub.add_parser("drive")
    common(q)
    q.add_argument("--arm", action="append", required=True, help="name=path[@KEY=VAL;...]")
    q.add_argument("--pairs", type=int, default=6)
    q.add_argument("--budget-us", type=float, default=200_000.0)
    q.add_argument("--output", required=True)
    for name in ("check", "sanitize", "profile"):
        q = sub.add_parser(name)
        common(q)
        q.add_argument("--path", required=True)
        q.add_argument("--launches", type=int, default=40)
        q.add_argument("--oracle-rel-l2", type=float, default=1e-4)
        q.add_argument("--save", default=None, help="sanitize: path prefix for the output tensors")
        q.add_argument("--repeat", type=int, default=1, help="sanitize: launches per cell")
        q.add_argument("--oracle-exact", type=float, default=1.0,
                       help="least fraction of output elements equal to the oracle bit for bit")
    sub.add_parser("ceiling")
    q = sub.add_parser("census")
    common(q)
    q.add_argument("--path", required=True)
    q.add_argument("--label", required=True)
    q.add_argument("--target", required=True, help="sm120 or sm121")
    q.add_argument("--output", required=True)
    q = sub.add_parser("outdiff")
    q.add_argument("--reference", required=True)
    q.add_argument("--other", required=True)
    args = p.parse_args()
    sys.exit({"drive": drive, "check": check, "sanitize": sanitize, "profile": profile,
              "ceiling": ceiling, "census": census,
              "outdiff": outdiff}[args.mode](args) or 0)


if __name__ == "__main__":
    main()
