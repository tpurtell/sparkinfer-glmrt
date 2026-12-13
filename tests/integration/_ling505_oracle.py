"""Shared helpers for the Ling (#505) native SwiGLU-limit kernel oracles.

Inputs are authentic: routed-MLP hidden states, top-8 routes and route weights
captured from the pinned upstream backend (L1b, #514) for layers 63, 64 and 71,
and the real routed expert weights of those layers. Nothing here invents a
golden: every reference is computed from the same operands the kernel reads.

Stop bars (RFC ling505-clamp-rfc-r2, bound by master review #1548):
1. activation output within 1 ULP of an analytic F64 reference on the kernel's
   own stored gate/up operands, rounded once at the kernel's storage format;
2. per tensor, relative L2 <= 0.005 and normalized L_inf <= 0.02 against a
   same-format F32/F64 oracle on identical operands;
3. strict byte equality of every row's output across live batches 1..=128
   (host-guarded 64-row stripes), positions, co-routed occupancy and graphs.
"""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import torch

LAYERS = {63: "once0", 64: "post10", 71: "post10"}
PROBES = ("text-a", "text-b", "image-one", "image-two")
STRIPE = 64
REL_L2_BAR = 0.005
LINF_BAR = 0.02


def _dtype(name: str) -> torch.dtype:
    return {"BF16": torch.bfloat16, "F32": torch.float32, "I32": torch.int32, "F16": torch.float16,
            "F8_E4M3": torch.float8_e4m3fn, "I16": torch.int16}[name]


def read_safetensors(path: Path, names=None, *, prefix_match: bool = False) -> dict[str, torch.Tensor]:
    """Bounded reads of named tensors (CPU), no full-file materialization."""
    out = {}
    with Path(path).open("rb") as stream:
        size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(size))
        base = 8 + size
        wanted = [k for k in header if k != "__metadata__"] if names is None else names
        for name in wanted:
            meta = header[name]
            start, stop = meta["data_offsets"]
            stream.seek(base + start)
            raw = bytearray(stream.read(stop - start))
            if len(raw) != stop - start:
                raise ValueError(f"short read for {name} in {path}")
            out[name] = torch.frombuffer(raw, dtype=_dtype(meta["dtype"])).reshape(meta["shape"]).clone()
    return out


def authentic_rows(inputs: Path, layer: int, rows: int = 128):
    """``rows`` authentic rows of one layer: an equal share of every probe, in probe order.

    Returns (x BF16 [rows, 4096], ids int32 [rows, 8], weights F32 [rows, 8], provenance).
    """
    tensors = read_safetensors(inputs)
    share = rows // len(PROBES)
    xs, ids, ws, provenance = [], [], [], []
    for probe in PROBES:
        x = tensors[f"{probe}/{layer}/x"]
        take = share + (rows - share * len(PROBES) if probe == PROBES[-1] else 0)
        if x.shape[0] < take:
            raise ValueError(f"probe {probe} has only {x.shape[0]} captured rows")
        xs.append(x[:take])
        ids.append(tensors[f"{probe}/{layer}/ids"][:take].to(torch.int32))
        ws.append(tensors[f"{probe}/{layer}/weights"][:take].to(torch.float32))
        provenance.append((probe, take))
    return (torch.cat(xs).contiguous(), torch.cat(ids).contiguous(), torch.cat(ws).contiguous(), provenance)


def ordered_bits(t: torch.Tensor) -> torch.Tensor:
    """Monotone integer image of a 16-bit float (BF16 or FP16); +-0 map to 0."""
    bits = t.contiguous().view(torch.int16).to(torch.int64)
    return torch.where(bits < 0, -(bits & 0x7FFF), bits)


def ulp_distance(actual: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    if actual.dtype != reference.dtype or actual.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError("ULP distance needs two tensors of the same 16-bit float format")
    return (ordered_bits(actual) - ordered_bits(reference)).abs()


def ulp_report(actual: torch.Tensor, reference: torch.Tensor) -> dict:
    a, r = actual.float(), reference.float()
    if not torch.isfinite(a).all() or not torch.isfinite(r).all():
        return dict(finite=False, max_ulp=None, exact=0, one=0, over=int(a.numel()))
    d = ulp_distance(actual, reference)
    rel = float((a - r).norm() / r.norm()) if float(r.norm()) else float(a.norm())
    return dict(finite=True, count=int(d.numel()), max_ulp=int(d.max()) if d.numel() else 0,
                exact=int((d == 0).sum()), one=int((d == 1).sum()), over=int((d > 1).sum()), rel_l2=rel)


def tensor_metrics(actual: torch.Tensor, reference: torch.Tensor) -> dict:
    """Relative L2 and normalized L_inf (``||err||inf / ||ref||inf``) in F64."""
    a, r = actual.double().cpu(), reference.double().cpu()
    if a.shape != r.shape:
        raise ValueError(f"shape mismatch {tuple(a.shape)} vs {tuple(r.shape)}")
    finite = bool(torch.isfinite(a).all() and torch.isfinite(r).all())
    err = a - r
    ref_l2, ref_inf = float(r.norm()), float(r.abs().max()) if r.numel() else 0.0
    if ref_l2 == 0.0:
        exact_zero = bool((a == 0).all())
        return dict(finite=finite, rel_l2=0.0 if exact_zero else float("inf"),
                    linf_norm=0.0 if exact_zero else float("inf"), rms=float(err.pow(2).mean().sqrt()),
                    max_abs=float(err.abs().max()), ref_rms=0.0)
    return dict(finite=finite, rel_l2=float(err.norm()) / ref_l2, linf_norm=float(err.abs().max()) / ref_inf,
                rms=float(err.pow(2).mean().sqrt()), max_abs=float(err.abs().max()),
                ref_rms=float(r.pow(2).mean().sqrt()))


def passes_bar2(metrics: dict) -> bool:
    return metrics["finite"] and metrics["rel_l2"] <= REL_L2_BAR and metrics["linf_norm"] <= LINF_BAR


def silu_reference(gate: torch.Tensor, up: torch.Tensor, limit: float | None) -> torch.Tensor:
    """Analytic F64 SiLU(gate) [clamped max limit] * up [clamped +-limit]; no intermediate rounding."""
    g, u = gate.double(), up.double()
    silu = g / (1.0 + torch.exp(-g))
    if limit is not None and limit > 0:
        silu = silu.clamp(max=limit)
        u = u.clamp(-limit, limit)
    return silu * u


def round_f64(value: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Round F64 once to a 16-bit format (RNE), avoiding F64->F32->16 double rounding."""
    if dtype not in (torch.bfloat16, torch.float16):
        raise TypeError("round_f64 targets BF16 or FP16")
    value = value.double()
    first = value.to(torch.float32).to(dtype)
    # The F32 hop can only miss by one step: compare with the neighbour toward
    # the exact value and keep the nearer, ties to the even encoding.
    ordered = ordered_bits(first)
    step = torch.sign(value - first.double()).to(torch.int64)
    moved = ordered + step
    bits = torch.where(moved >= 0, moved, (-moved) | 0x8000).to(torch.int32)
    bits = torch.where(bits >= 0x8000, bits - 0x10000, bits).to(torch.int16)
    other = bits.view(dtype)
    first_err = (first.double() - value).abs()
    other_err = (other.double() - value).abs()
    other_even = (other.view(torch.int16) & 1) == 0
    take = torch.isfinite(other.double()) & ((other_err < first_err) | ((other_err == first_err) & other_even))
    return torch.where(take, other, first)


def clamp_counts(gate: torch.Tensor, up: torch.Tensor, limit: float) -> dict:
    """Elements where the post-SiLU or symmetric up clamp is active (exact operands, F64)."""
    g, u = gate.double(), up.double()
    silu = g / (1.0 + torch.exp(-g))
    return dict(silu_over=int((silu > limit).sum()), up_over=int((u > limit).sum()),
                up_under=int((u < -limit).sum()), elements=int(g.numel()))


def stripes(rows: int, stripe: int = STRIPE):
    """Host-guarded ``(0..rows).step_by(stripe)`` row ranges, exactly as the runtime issues them."""
    return [(start, min(start + stripe, rows)) for start in range(0, rows, stripe)]


def byte_mismatch(a: torch.Tensor, b: torch.Tensor) -> int:
    return int((a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8)).sum())


def report(name: str, payload: dict) -> None:
    """Append one JSON record to $B12X_LING505_REPORT/<name>.jsonl when set (hardware evidence)."""
    root = os.environ.get("B12X_LING505_REPORT")
    if not root:
        return
    path = Path(root)
    path.mkdir(parents=True, exist_ok=True)
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    payload = dict(device=props.name, capability=[props.major, props.minor], sms=props.multi_processor_count,
                   **payload)
    with (path / f"{name}.jsonl").open("a") as stream:
        stream.write(json.dumps(payload, sort_keys=True) + "\n")
