"""Shared MoE benchmark helpers for route waves, FP8 wire packing, and frozen K4 arms."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import types

import torch

K4_ARM_MODULES = ("host", "ws_a8", "kernel", "mixed_trellis", "mixed_trellis_ws")
ROUTE_FIXTURES = Path(__file__).resolve().parent / "fixtures"
# Realistic content (code, agentic transcript, prose) is the default; filler
# (the bench's synthetic prefill prompt) is one case, not the reference.
ROUTE_SETS = {
    "realistic": ("glm53_prefill_routes_realistic.json",),
    "filler": ("glm53_prefill_routes_filler.json",),
}


def make_wire(x):
    rows, h = x.shape
    blocks = x.float().reshape(rows, h // 32, 32)
    amax = blocks.abs().amax(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
    exponent = torch.ceil(torch.log2(amax / 448.0)).clamp(-127, 127)
    e4m3 = (blocks / torch.exp2(exponent)).to(torch.float8_e4m3fn)
    wire = torch.empty((rows, h + h // 32), dtype=torch.uint8, device=x.device)
    wire[:, :h] = e4m3.reshape(rows, h).view(torch.uint8)
    wire[:, h:] = (exponent.reshape(rows, h // 32) + 127).to(torch.uint8)
    return wire


def materialize_k4_arm(revision, directory, repository=None):
    """Freeze WS and its sibling implementation dependencies at one commit."""
    repository = repository or Path(__file__).resolve().parents[1]

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repository), *args])

    sha = git("rev-parse", "--verify", revision + "^{commit}").decode().strip()
    directory = Path(directory) / sha / "k4"
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {"revision": sha, "sources": {}}
    for name in K4_ARM_MODULES:
        source = git("show", f"{sha}:b12x/moe/_shared/kernels/w4a16/{name}.py")
        (directory / f"{name}.py").write_bytes(source)
        manifest["sources"][name] = hashlib.sha256(source).hexdigest()
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return directory


def load_k4_arm(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    if set(manifest["sources"]) != set(K4_ARM_MODULES):
        raise ValueError("incomplete frozen K4 arm")
    for name, digest in manifest["sources"].items():
        if hashlib.sha256((directory / f"{name}.py").read_bytes()).hexdigest() != digest:
            raise ValueError(f"K4 arm digest mismatch: {name}")
    identity = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    package = f"b12x.moe._shared.kernels.k4_arm_{identity}"
    if package not in sys.modules:
        module = types.ModuleType(package)
        module.__path__ = [str(directory)]
        module.__package__ = package
        sys.modules[package] = module
    mixed = __import__(package + ".mixed_trellis", fromlist=["mixed_trellis"])
    return mixed, manifest


def k4_noise_summary(samples, baseline):
    medians = {name: statistics.median(values) for name, values in samples.items()}
    control = medians[baseline + "_control"]
    reference = medians[baseline]
    spread = abs(control - reference) / min(control, reference)
    return dict(
        medians_us=medians,
        identical_control_spread=spread,
        noise_pass=spread < 0.02,
        speedups={name: reference / value for name, value in medians.items()},
    )


def real_route_ids(rows, wave, generator, experts=256, top_k=8):
    """Top-k ids with a recorded serving wave's per-expert histogram, rescaled
    to `rows` (largest-remainder rounding, at most `rows` per expert), then
    assigned so no token repeats an expert. Deterministic per generator."""
    counts = torch.zeros(experts, dtype=torch.float64)
    for expert, n in wave["expert_rows"]:
        counts[expert] = n
    target = counts * (rows * top_k / counts.sum())
    alloc = target.floor().clamp(max=rows)
    order = torch.argsort(target - alloc, descending=True)
    for e in order.tolist():
        if int(alloc.sum()) >= rows * top_k:
            break
        if alloc[e] < rows:
            alloc[e] += 1
    alloc = alloc.long()
    if int(alloc.sum()) != rows * top_k:
        raise ValueError("route histogram cannot fill the wave")
    # Fill tokens largest expert first, each expert onto the tokens with the
    # fewest assigned routes, so every token ends with top_k distinct experts.
    ids = torch.full((rows, top_k), -1, dtype=torch.int64)
    fill = torch.zeros(rows, dtype=torch.int64)
    for e in torch.argsort(alloc, descending=True).tolist():
        n = int(alloc[e])
        if not n:
            break
        jitter = torch.rand(rows, generator=generator)
        pick = torch.argsort(fill.double() + jitter)[:n]
        ids[pick, fill[pick]] = e
        fill[pick] += 1
    if bool((fill != top_k).any()):
        raise ValueError("route assignment left a token short")
    perm = torch.argsort(torch.rand((rows, top_k), generator=generator), dim=1)
    return torch.gather(ids, 1, perm)


def load_route_waves(spec):
    """Route waves from a named set (realistic, filler) or a JSON path."""
    paths = (
        [ROUTE_FIXTURES / name for name in ROUTE_SETS[spec]]
        if spec in ROUTE_SETS
        else [Path(spec)]
    )
    waves = []
    for path in paths:
        data = json.loads(path.read_text())
        if data.get("schema") != 1 or not data.get("waves"):
            raise ValueError(f"{path}: expected schema 1 with waves")
        waves.extend(data["waves"])
    return waves
