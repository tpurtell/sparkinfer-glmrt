"""#322 kernel-level live-row qualification at every live-row family's real shapes.

The #322 prologue change (issue the DecodeStepHeader load at kernel entry, clamp it at first use;
M tile 0 of the live BF16 TMA GEMM resolves the live count at its epilogue stores) touches three
kernel groups:

- ``Bf16PrefillKernel`` (the shared BF16 TMA GEMM behind TmaBf16Projection, RowTiledBf16Projection
  and RoutedBf16Projection). Its live twin is built by every live-row family.
  ``fixtures/live_rows_322_bf16_gemm_configs.json`` lists every configuration a cuteafd ``*_live``
  program builds: shape, output dtype and tiles (311 configs, recorded by tracing each family's
  export). ``test_bf16_gemm_live_vs_exact_family_shapes`` runs each one on every bucket width
  against its non-live twin.
- ``MoePrep`` / ``MoeCombine`` (LFM3's W4A4 FFN live route, the only qualified live user) and the
  LFM3 norm, embedding, short-conv, QKV-post and split-merge kernels. Those are covered at LFM3's
  shapes by ``test_lfm3_live_rows_367_aot.py``: every bucket, live counts 0/1/mid/edge/bucket,
  poisoned tails, against the exact programs.

Oracle (per config, bucket width B, live count L): the live program at ``rows=B`` with ``*d_live_rows = L``
must give bits identical to the non-live twin at ``rows=L`` in rows ``< L``. Rows ``>= L`` must be
left untouched: input tail rows are NaN-poisoned and output rows NaN-filled. L covers 0, 1, B//2, B,
an over-count, and every M-tile edge (tile_m - 1, tile_m, tile_m + 1) below B. A ``live_rows_min``
above the count (the routed skinny/TMA split) must store nothing.

Buffers are allocated at exactly B rows, so ``compute-sanitizer --tool memcheck`` flags any read
past the bucket.
B12X_LIVE322_FAMILIES picks the families: ``qualified`` (default: glmf, dsv4, glm [GLM 5.3 + ML4],
step5, lfm3) or ``all`` (adds mimo, ergo, ernie, hy4). B12X_LIVE322_SHARD=i/n splits the configs.
B12X_LIVE322_BUILD_ONLY=1 only compiles every program (CPU build check; no GPU needed).
B12X_LIVE322_DISTINCT_TILES=1 keeps one config per tile shape (the compute-sanitizer memcheck run; with
PYTORCH_NO_CUDA_MEMORY_CACHING=1 every tensor is its own allocation).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("cutlass")

import cuda.bindings.driver as cuda  # noqa: E402
import cutlass  # noqa: E402
import cutlass.cute as cute  # noqa: E402
from cutlass import Int32  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "live_rows_322_bf16_gemm_configs.json"
BUCKETS = (1, 4, 8, 16, 32, 48, 64, 96, 128)
LIVE_MIN_SPLIT = 5  # a nonzero live_rows_min, as the routed skinny/TMA split passes


def _configs():
    doc = json.loads(FIXTURE.read_text())
    which = os.environ.get("B12X_LIVE322_FAMILIES", "qualified")
    fams = None if which == "all" else set(doc["qualified"] if which == "qualified" else which.split(","))
    cs = [c for c in doc["configs"] if fams is None or set(c["families"]) & fams]
    if os.environ.get("B12X_LIVE322_DISTINCT_TILES") == "1":  # memcheck: one config (smallest n*k) per tile shape
        best = {}
        for c in sorted(cs, key=lambda c: c["n"] * c["k"]):
            best.setdefault((c["out"], json.dumps(c["config"], sort_keys=True)), c)
        cs = list(best.values())
    shard = os.environ.get("B12X_LIVE322_SHARD")
    if shard:
        i, n = map(int, shard.split("/"))
        cs = cs[i::n]
    return cs


def _cid(c) -> str:
    cfg = c["config"]
    tiles = "x".join(str(cfg.get(k, "-")) for k in ("tile_m", "tile_n", "num_stages"))
    wl = "".join(map(str, cfg.get("warp_layout") or ())) or "cw" + str(cfg.get("compute_warps"))
    return f"n{c['n']}_k{c['k']}_{c['out'][0].lower()}_{tiles}_{wl}"


CONFIGS = _configs()


def _kernel(c):
    from b12x.gemm.bf16_gemv._prefill import Bf16PrefillKernel

    cfg = dict(c["config"])
    if "warp_layout" in cfg:
        cfg["warp_layout"] = tuple(cfg["warp_layout"])
    return Bf16PrefillKernel(c["n"], c["k"], **cfg), cfg


class _GemmExact:
    """One Bf16PrefillKernel behind TmaBf16Projection's pointer ABI (its non-row-tiled branch)."""

    def __init__(self, c):
        self.n, self.k = c["n"], c["k"]
        self.out_dtype = getattr(cutlass, c["out"])
        self.kernel, self.cfg = _kernel(c)

    def key(self) -> tuple:
        return (type(self).__name__, self.n, self.k, str(self.out_dtype),
                tuple(sorted((k, str(v)) for k, v in self.cfg.items())))

    @cute.jit
    def __call__(self, x: cute.Pointer, w: cute.Pointer, out: cute.Pointer, rows: Int32,
                 stream: cuda.CUstream):
        xt = cute.make_tensor(x, cute.make_layout((rows, self.k), stride=(self.k, 1)))
        wt = cute.make_tensor(w, cute.make_layout((self.n, self.k), stride=(self.k, 1)))
        ot = cute.make_tensor(out, cute.make_layout((rows, self.n), stride=(self.n, 1)))
        self.kernel(xt, wt, ot, rows, stream)


class _GemmLive(_GemmExact):
    """The live form: ``live_rows_ptr`` and a ``live_rows_min`` scalar, as the routed wrappers pass."""

    @cute.jit
    def __call__(self, x: cute.Pointer, w: cute.Pointer, out: cute.Pointer, live_rows_ptr: cute.Pointer,
                 rows: Int32, live_rows_min: Int32, stream: cuda.CUstream):
        xt = cute.make_tensor(x, cute.make_layout((rows, self.k), stride=(self.k, 1)))
        wt = cute.make_tensor(w, cute.make_layout((self.n, self.k), stride=(self.k, 1)))
        ot = cute.make_tensor(out, cute.make_layout((rows, self.n), stride=(self.n, 1)))
        self.kernel(xt, wt, ot, rows, stream, live_rows_ptr=live_rows_ptr, live_rows_min=live_rows_min)


def _compile(c, live: bool):
    import torch
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
    from b12x.integration.cuteafd._live_rows import with_live_rows

    launch = (_GemmLive if live else _GemmExact)(c)
    tdtype = torch.float32 if c["out"] == "Float32" else torch.bfloat16
    scalars = (Scalar("rows"), Scalar("live_rows_min")) if live else (Scalar("rows"),)
    operands = with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{c['k']}]"),
        Operand("w", torch.bfloat16, f"[{c['n']},{c['k']}]"),
        Operand("out", tdtype, f"[rows,{c['n']}]", "out")), live)
    prog = compile_program(launch, name=f"live322_gemm_{_cid(c)}{'_live' if live else ''}", operands=operands,
                           scalars=scalars, key=launch.key())
    return prog, tdtype, launch.kernel.tile_m


def _has_sm12x_gpu() -> bool:
    import torch

    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 12


def _bits(t):
    import torch

    return t.view(torch.uint16) if t.dtype == torch.bfloat16 else t.view(torch.int32)


def _live_counts(bucket: int, tile_m: int) -> list[int]:
    counts = {0, 1, bucket // 2, bucket, bucket + 7}
    for edge in range(tile_m, bucket + 1, tile_m):
        counts |= {edge - 1, edge, edge + 1}
    return sorted(x for x in counts if 0 <= x <= bucket + 7)


def test_fixture_covers_every_qualified_family():
    doc = json.loads(FIXTURE.read_text())
    fams = {f for c in doc["configs"] for f in c["families"]}
    assert set(doc["qualified"]) <= fams
    for c in doc["configs"]:
        assert c["programs"] and c["n"] > 0 and c["k"] > 0 and c["out"] in ("BFloat16", "Float32")


def _build_every_config():
    """Runs in the spawned sm120 offline compiler; returns failures as text."""
    failed = []
    for c in CONFIGS:
        for live in (False, True):
            try:
                _compile(c, live)
            except Exception as error:  # collect every failure, then fail once
                failed.append(f"{_cid(c)} live={live}: {type(error).__name__}: {str(error)[:200]}")
    return failed


@pytest.mark.skipif(os.environ.get("B12X_LIVE322_BUILD_ONLY") != "1", reason="CPU build check only")
def test_bf16_gemm_live_and_exact_programs_build():
    from tests._lib.offline_child import described_target_process

    # The offline sm120 target lives only in a dedicated spawned process.
    with described_target_process("sm120") as offline:
        failed = offline.submit(_build_every_config).result()
    assert not failed, "\n".join(failed)


@pytest.mark.skipif(not _has_sm12x_gpu(), reason="Requires SM12x CUDA GPU")
@pytest.mark.parametrize("c", CONFIGS, ids=[_cid(c) for c in CONFIGS])
def test_bf16_gemm_live_vs_exact_family_shapes(c):
    import torch

    exact, tdtype, tile_m = _compile(c, False)
    live, _, _ = _compile(c, True)
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(322 + c["n"] * 7 + c["k"])
    w = (torch.randn((c["n"], c["k"]), dtype=torch.bfloat16, device=dev, generator=gen) * 0.25).contiguous()
    x_all = torch.randn((max(BUCKETS), c["k"]), dtype=torch.bfloat16, device=dev, generator=gen) * 0.25
    d_live = torch.zeros((4,), dtype=torch.uint32, device=dev)  # one 16-byte DecodeStepHeader
    failures = []
    for bucket in BUCKETS:
        for count in _live_counts(bucket, tile_m):
            stored = min(count, bucket)
            ref = None
            if stored:
                ref = torch.full((stored, c["n"]), float("nan"), dtype=tdtype, device=dev)
                exact.launch(x_all[:stored].clone(), w, ref, scalars=(stored,))
            for live_min in (0, LIVE_MIN_SPLIT):
                x = x_all[:bucket].clone()  # exactly `bucket` rows: memcheck sees any read past it
                if stored < bucket:
                    x[stored:] = float("nan")
                out = torch.full((bucket, c["n"]), float("nan"), dtype=tdtype, device=dev)
                d_live.zero_()
                d_live[0] = count
                live.launch(x, w, out, d_live, scalars=(bucket, live_min))
                torch.cuda.synchronize()
                expect = stored if stored >= live_min else 0
                tag = f"bucket={bucket} live={count} live_min={live_min}"
                if expect and not torch.equal(_bits(out[:expect]), _bits(ref[:expect])):
                    failures.append(f"{tag}: live rows differ from the exact twin")
                if not torch.isnan(out[expect:]).all():
                    failures.append(f"{tag}: rows >= {expect} were written")
    assert not failures, f"{_cid(c)} ({', '.join(c['families'])}):\n" + "\n".join(failures[:20])
