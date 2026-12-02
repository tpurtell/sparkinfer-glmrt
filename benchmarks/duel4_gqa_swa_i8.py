#!/usr/bin/env python3
"""Duel #4: shared GQA/SWA i8-KV decode and speculative-verify attention.

One file, three roles:

* ``Case`` builds the native i8 programs of Muse Spark, Inkling 2 Small,
  Inkling 2 Mini and dense Qwen 3.8 with their real head geometries, K1 packed
  records (``pack_gqa_record_torch``), paged caches with shuffled physical
  pages, SWA rings and verify bursts (``Q`` consecutive rows per sequence).
* ``worker`` serves build/time/digest commands as JSON lines, so a driver can
  hold one process per source tree and alternate them case by case.
* ``drive`` runs the interleaved baseline-versus-candidate table.

The same file runs against the baseline tree (``PYTHONPATH`` selects which
``b12x`` is imported); only ``arm == "r1"`` passes the per-row split options.
Run inside the coordinator dev image under a GPU lease.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import torch

FAMILIES = ("muse", "inkling2_small", "inkling2_mini", "qwen38_dense")
CONTEXTS = (8192, 32768, 65536, 131072)
WINDOWS = (512, 4096)
CONCURRENCY = (1, 4, 8, 16)
VERIFY_ROWS = (1, 2, 4, 8)
SWA_HISTORY = 8192
# Candidate (r1) split policy: per-row split count is
# clamp(ceil(keys / SPLIT_CHUNK), 1, MAX_SPLITS), keys from the row's position only.
R1_MAX_SPLITS = 32
R1_SPLIT_CHUNK = 2048
QWEN_DECODE_ROWS = 64


def r1_policy(family: str) -> tuple[int, int]:
    """(max_splits, split_chunk) of the candidate; ``B12X_DUEL4_R1`` overrides per family for sweeps."""
    override = json.loads(os.environ.get("B12X_DUEL4_R1", "{}"))
    return tuple(override.get(family, (R1_MAX_SPLITS, R1_SPLIT_CHUNK)))


def ring_rows_for(window: int) -> int:
    """The engine's ``swa_ring(window, 64, 64)``."""
    return ((window + 64 + 63) // 64) * 64


def geometry(family: str):
    from b12x.integration.cuteafd._common import INKLING2_MINI, INKLING2_SMALL, QWEN38_27B

    if family == "muse":
        return dict(heads=128, kv_heads=16, head_dim=64, scale=1.0)
    if family == "inkling2_small":
        g = INKLING2_SMALL
    elif family == "inkling2_mini":
        g = INKLING2_MINI
    elif family == "qwen38_dense":
        g = QWEN38_27B
        return dict(heads=g.heads, kv_heads=g.kv_heads, head_dim=g.head_dim, scale=g.softmax_scale, g=g)
    else:
        raise ValueError(family)
    return dict(heads=g.heads, kv_heads=g.kv_heads, head_dim=g.head_dim, scale=g.softmax_scale, g=g)


def build_program(family: str, kind: str, window: int, *, arm: str, max_splits: int | None = None,
                  split_chunk: int | None = None, fmt: str = "i8"):
    """The family's native decode program; only ``arm == "r1"`` asks for per-row splits."""
    policy = r1_policy(family)
    max_splits = policy[0] if max_splits is None else max_splits
    split_chunk = policy[1] if split_chunk is None else split_chunk
    split = arm == "r1" and max_splits > 1
    geo = geometry(family)
    if family == "muse":
        from b12x.integration.cuteafd._muse_attention import compile_attention_aot

        window = window if kind == "swa" else 2048
        extra = dict(max_splits=max_splits, split_chunk=split_chunk) if split else {}
        return compile_attention_aot(heads=geo["heads"], kind=kind, route="decode", max_rows=4096,
                                     ring_rows=ring_rows_for(window), window=window, kv_cache=fmt, **extra)
    if family.startswith("inkling2"):
        from b12x.integration.cuteafd.inkling2_attention import compile_inkling2_attention_aot

        g = geo["g"]
        if kind == "swa":
            g = replace(g, window=window, ring_rows=ring_rows_for(window))
        return compile_inkling2_attention_aot(g, kind="global" if kind == "full" else "local",
                                              route="decode", max_rows=4096, kv_format="i8")
    from b12x.integration.cuteafd.qwen_dense import compile_qwen_dense_full_gqa_aot

    if split:
        return compile_qwen_dense_full_gqa_aot(geo["g"], max_rows=QWEN_DECODE_ROWS, max_splits=max_splits,
                                               kv_format="i8", split_chunk=split_chunk)
    # The engine exports and launches the single-split program (qwen3_5/block.rs: splits == 1).
    return compile_qwen_dense_full_gqa_aot(geo["g"], max_rows=QWEN_DECODE_ROWS, max_splits=1, kv_format="i8")


class Case:
    """One (family, kind, window) program with data for ``conc`` sequences of ``ctx`` keys."""

    def __init__(self, family: str, kind: str, *, ctx: int, conc: int, window: int = 0, arm: str = "base",
                 max_q: int = 8, seed: int = 20261202, page_bias: int = 0, shuffle_pages: bool = True,
                 max_splits: int | None = None, split_chunk: int | None = None, amplitude: float = 1.0,
                 fmt: str = "i8"):
        from b12x.attention._shared.gqa_int_cache import integer_record_layout
        from b12x.attention._shared.kv_int_quant import pack_gqa_record_torch, unpack_gqa_record_torch

        self.family, self.kind, self.ctx, self.conc, self.window, self.arm = family, kind, ctx, conc, window, arm
        self.fmt = fmt
        policy = r1_policy(family)
        max_splits = policy[0] if max_splits is None else max_splits
        split_chunk = policy[1] if split_chunk is None else split_chunk
        self.max_q, self.max_splits, self.split_chunk = max_q, max_splits, split_chunk
        geo = geometry(family)
        self.heads, self.kv_heads, self.dim, self.scale = geo["heads"], geo["kv_heads"], geo["head_dim"], geo["scale"]
        self.g = geo.get("g")
        self.group = self.heads // self.kv_heads
        dev = "cuda"
        gen = torch.Generator(device=dev).manual_seed(seed)
        self.layout = integer_record_layout(self.kv_heads, self.dim, self.dim, "i8", swa=kind == "swa")
        width = self.width = self.layout.record_bytes
        h, d = self.kv_heads, self.dim
        tokens = ctx if kind == "full" else SWA_HISTORY + max_q
        if kind == "full" and ctx < max_q:
            raise ValueError("context shorter than the verify burst")
        # One packed sequence, replicated into physically distinct regions per sequence.
        packed = torch.empty(tokens, width, dtype=torch.uint8, device=dev)
        for start in range(0, tokens, 16384):
            n = min(16384, tokens - start)
            k = (torch.randn(n, h, d, device=dev, generator=gen) * amplitude).bfloat16()
            v = (torch.randn(n, h, d, device=dev, generator=gen) * 0.5).bfloat16()
            k[::17] *= 4
            v[::13] *= 0.05
            packed[start:start + n] = pack_gqa_record_torch(k, v, self.layout)
        self.packed_i8 = packed
        if fmt == "bf16":
            # The K1-dequantized records as native BF16 rows: every head's key, then every head's value.
            kd, vd = unpack_gqa_record_torch(packed, self.layout)
            packed = torch.cat((kd.flatten(1), vd.flatten(1)), 1).contiguous()
            width = self.width = packed.shape[1]
        elif fmt != "i8":
            raise ValueError(fmt)
        self.packed = packed
        rows_max = conc * max_q
        self.q = (torch.randn(rows_max, self.heads, d, device=dev, generator=gen) * amplitude).bfloat16()
        self.out = torch.empty_like(self.q)
        self.rows_max = rows_max
        self.sms = torch.cuda.get_device_properties(0).multi_processor_count
        if kind == "full":
            pages = (ctx + 63) // 64
            self.pages = pages
            total = conc * pages
            perm = (torch.randperm(total, device=dev, generator=gen) if shuffle_pages
                    else torch.arange(total, device=dev))
            self.table = (perm.reshape(conc, pages) + page_bias).to(torch.int32).contiguous()
            self.cache = torch.empty((page_bias + total) * 64, width, dtype=packed.dtype, device=dev)
            if page_bias:
                self.cache[0].fill_(3)
            padded = torch.zeros(pages * 64, width, dtype=packed.dtype, device=dev)
            padded[:tokens] = packed
            padded = padded.reshape(pages, 64, width)
            body = self.cache[page_bias * 64:].reshape(total, 64, width)
            for c in range(conc):
                body[perm[c * pages:(c + 1) * pages]] = padded
            del padded
        else:
            ring_rows = self.ring_rows = ring_rows_for(window)
            self.ring_bias = page_bias  # in ring units
            self.ring = torch.zeros((page_bias + conc) * ring_rows, width, dtype=packed.dtype, device=dev)
            if page_bias:
                self.ring[0].fill_(3)
            prior = torch.arange(SWA_HISTORY - window, SWA_HISTORY, device=dev)
            for c in range(conc):
                self.ring[(page_bias + c) * ring_rows + prior % ring_rows] = packed[prior]
        if family.startswith("inkling2"):
            extent = self.extent = window if kind == "swa" else self.g.rel_extent
            self.rel = (torch.randn(rows_max, self.heads, extent, device=dev, generator=gen) * 0.5).bfloat16()
            self.sinks = torch.randn(rows_max, self.heads, device=dev, generator=gen)
        self.program = self._compile()
        # The program's own split cap (an SWA window bounds it below the requested cap).
        self.cap = int(self.program.geometry.get("max_splits", 1)) if self.program.geometry.get("per_row_splits") else 1
        self.scratch = torch.empty(self._scratch_bytes(), dtype=torch.uint8, device=dev)
        self._layouts = {}
        self._graphs = {}

    # ---- programs -----------------------------------------------------------------
    def _r1(self) -> bool:
        return self.arm == "r1"

    def _compile(self):
        return build_program(self.family, self.kind, self.window, arm=self.arm, max_splits=self.max_splits,
                             split_chunk=self.split_chunk, fmt=self.fmt)

    def _scratch_bytes(self) -> int:
        cap = QWEN_DECODE_ROWS if self.family == "qwen38_dense" else max(self.rows_max, 64)
        return max(int(self.program.scratch_bytes(cap)["scratch"]), 1024)

    # ---- launches -----------------------------------------------------------------
    def rows_layout(self, conc: int, q: int, ctx=None):
        """Row tensors for ``conc`` sequences x ``q`` verify rows.

        Full attention: sequence ``c`` ends at context ``ctx[c]`` (an int applies to all;
        default the built context). SWA: every burst starts at ``SWA_HISTORY``.
        """
        ends = tuple(ctx) if isinstance(ctx, (tuple, list)) else (self.ctx if ctx is None else ctx,) * conc
        key = (conc, q, ends)
        if key in self._layouts:
            return self._layouts[key]
        dev = "cuda"
        rows = conc * q
        seq = torch.arange(conc, device=dev).repeat_interleave(q)
        step = torch.arange(q, device=dev).repeat(conc)
        if self.kind == "full":
            end = torch.tensor(ends, device=dev).repeat_interleave(q)
            positions = (end - q + step).to(torch.int64)
            layout = dict(rows=rows, positions=positions, table=self.table[:conc].contiguous(),
                          seq32=seq.to(torch.int32), first=(seq * q).to(torch.int32))
            layout["row_table"] = layout["table"].repeat_interleave(q, dim=0).contiguous()
        else:
            positions = (SWA_HISTORY + step).to(torch.int64)
            layout = dict(rows=rows, positions=positions,
                          slots=((self.ring_bias + seq) * self.ring_rows + positions % self.ring_rows).to(torch.int64),
                          first=(seq * q).to(torch.int32),
                          step=self.packed[SWA_HISTORY + step].contiguous())
        layout["tiles"] = torch.arange(rows, device=dev, dtype=torch.int32)
        self._layouts[key] = layout
        return layout

    def launch(self, conc: int, q: int, ctx=None, *, start: int = 0, stop: int | None = None,
               out: torch.Tensor | None = None, alone: bool = False):
        """Launch rows ``[start, stop)`` of the (conc, q) layout into ``out`` (default ``self.out``).

        A full-attention slice may start anywhere (the keys are in the paged cache). An SWA
        slice must start at a sequence's first row, unless ``alone``: then the single row
        ``start`` is launched as a decode step whose earlier burst keys are read from the ring
        (the caller has committed them).
        """
        lay = self.rows_layout(conc, q, ctx)
        stop = lay["rows"] if stop is None else stop
        out = self.out if out is None else out
        n = stop - start
        s = slice(start, stop)
        f, p = self.family, self.program
        # Row-index tensors relative to the slice; kept alive in the layout (a captured graph
        # holds their addresses) and built without any device-to-host read.
        if self.kind == "swa" and not alone and start % q:
            raise ValueError("an SWA slice starts at a sequence's first row")
        if alone and n != 1:
            raise ValueError("alone launches one row")
        first = lay.setdefault(("first", start, alone), torch.zeros(1, dtype=torch.int32, device="cuda") if alone
                               else lay["first"] if start == 0 else (lay["first"] - start).clamp_min(0))
        first = first if alone else first[s]
        if f == "muse":
            if self.kind == "full":
                # Per-row tables [rows, pages]; the decode split hint is ignored by the program.
                p.launch(self.q[s], self.cache, lay["positions"][s], lay["row_table"][s], out[s], self.scratch,
                         scalars=[n, self.pages, 1])
            else:
                p.launch(self.q[s], lay["step"][s], self.ring, lay["positions"][s], lay["slots"][s], first,
                         out[s], self.scratch, scalars=[n])
        elif f.startswith("inkling2"):
            tiles = lay["tiles"][:n]
            if self.kind == "full":
                p.launch(self.q[s], self.cache, lay["positions"][s], lay["table"], lay["seq32"][s], first, tiles,
                         self.rel[s], self.sinks[s], out[s], self.scratch, scalars=[n, self.pages, n, self.sms])
            else:
                p.launch(self.q[s], lay["step"][s], self.ring, lay["positions"][s], lay["slots"][s], first, tiles,
                         self.rel[s], self.sinks[s], out[s], self.scratch, scalars=[n, n])
        else:
            for a in range(start, stop, QWEN_DECODE_ROWS):
                b = min(stop, a + QWEN_DECODE_ROWS)
                c = slice(a, b)
                p.launch(self.q[c], self.cache, lay["positions"][c], lay["row_table"][c], out[c], self.scratch,
                         scalars=[b - a, self.pages, self.max_splits if self._r1() else 1])

    def commit_ring(self, conc: int, q: int):
        """Write the burst's records into each sequence's ring (the engine's commit, by value)."""
        lay = self.rows_layout(conc, q)
        self.ring[lay["slots"]] = lay["step"]

    def graph(self, conc: int, q: int):
        key = (conc, q)
        if key not in self._graphs:
            self.launch(conc, q)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self.launch(conc, q)
            self._graphs[key] = g
        return self._graphs[key]

    def time(self, conc: int, q: int, iters: int) -> float:
        """Mean microseconds per warm graph replay over ``iters`` replays."""
        g = self.graph(conc, q)
        g.replay()
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(iters):
            g.replay()
        b.record()
        b.synchronize()
        return a.elapsed_time(b) * 1000.0 / iters

    def digest(self, conc: int, q: int) -> str:
        self.out.fill_(float("nan"))
        self.graph(conc, q).replay()
        torch.cuda.synchronize()
        rows = conc * q
        data = self.out[:rows].contiguous().view(torch.int16).cpu().numpy().tobytes()
        return hashlib.sha256(data).hexdigest()

    # ---- oracle -------------------------------------------------------------------
    def row_splits(self, keys: int) -> int:
        """Split count of a row with ``keys`` visible keys in this arm's program."""
        if self.family.startswith("inkling2"):
            if self.kind != "full":
                return 1
            from b12x.integration.cuteafd.inkling2_attention import DEFAULT_SPLIT_CHUNK, row_splits

            return row_splits(keys, 32, DEFAULT_SPLIT_CHUNK, self.sms)
        if self.cap <= 1:
            return 1
        return max(1, min(self.cap, (keys + self.split_chunk - 1) // self.split_chunk))

    def oracle(self, conc: int, q: int, ctx=None):
        """Independent FP64 attention over the K1-dequantized records: (out, lse) per row."""
        from b12x.attention._shared.kv_int_quant import unpack_gqa_record_torch

        lay = self.rows_layout(conc, q, ctx)
        rows = lay["rows"]
        kd, vd = unpack_gqa_record_torch(self.packed_i8, self.layout)
        outs = torch.empty(rows, self.heads, self.dim, dtype=torch.float64, device="cuda")
        lses = torch.empty(rows, self.heads, dtype=torch.float64, device="cuda")
        for r in range(rows):
            pos = int(lay["positions"][r])
            lo = max(0, pos - self.window + 1) if self.kind == "swa" else 0
            o = torch.zeros(self.heads, self.dim, dtype=torch.float64, device="cuda")
            # Online over key chunks: bounded memory at 128K keys.
            score_parts = []
            for a in range(lo, pos + 1, 8192):
                b = min(pos + 1, a + 8192)
                keys = kd[a:b].double().repeat_interleave(self.group, 1)
                s = torch.einsum("hd,khd->hk", self.q[r].double(), keys)
                if self.family == "muse":
                    # Checkpoint boundaries: BF16 QK, BF16 after the 0.125 scale.
                    s = (s.float().bfloat16().float() * 0.125).bfloat16().double()
                else:
                    s = s * self.scale
                if self.family.startswith("inkling2"):
                    dist = pos - torch.arange(a, b, device="cuda")
                    bias = self.rel[r].double()[:, dist.clamp_max(self.extent - 1)]
                    s = s + torch.where(dist[None] < self.extent, bias, torch.zeros_like(bias))
                score_parts.append(s)
            score = torch.cat(score_parts, 1)
            lse = torch.logsumexp(score, 1)
            if self.family.startswith("inkling2"):
                denom = torch.logsumexp(torch.cat((score, self.sinks[r, :, None].double()), 1), 1)
            else:
                denom = lse
            prob = (score - denom[:, None]).exp()
            col = 0
            for a in range(lo, pos + 1, 8192):
                b = min(pos + 1, a + 8192)
                values = vd[a:b].double().repeat_interleave(self.group, 1)
                o += torch.einsum("hk,khd->hd", prob[:, col:col + b - a], values)
                col += b - a
            outs[r], lses[r] = o, lse
        return outs, lses

    def partial_lse(self, conc: int, q: int, ctx=None, rows: int | None = None):
        """Natural-log LSE per (row, head) of the last launch of the layout's first ``rows`` rows,
        merged over each row's splits from the program's split scratch; None when the program
        keeps no LSE (single-scan direct programs, Inkling)."""
        if self.family.startswith("inkling2") or self.cap <= 1:
            return None
        lay = self.rows_layout(conc, q, ctx)
        rows = lay["rows"] if rows is None else rows
        if self.family == "qwen38_dense" and rows > QWEN_DECODE_ROWS:
            return None
        base = rows * self.cap * self.heads * self.dim * 4
        base = (base + 1023) // 1024 * 1024
        lse = self.scratch[base:base + rows * self.cap * self.heads * 4].view(torch.float32)
        lse = lse.reshape(rows, self.cap, self.heads).double()
        merged = torch.empty(rows, self.heads, dtype=torch.float64, device="cuda")
        for r in range(rows):
            keys = int(lay["positions"][r]) + 1
            if self.kind == "swa":
                keys = min(keys, self.window)
            merged[r] = torch.logsumexp(lse[r, :self.row_splits(keys)], 0)
        return merged


def inspect(compile_fn, directory: Path, keep_sass: bool = False) -> list[dict]:
    """Resource usage and SASS opcode counts of an exported program, per kernel.

    Offline diagnostic on the exact exported cubins (cuobjdump); nothing is launched.
    """
    import collections
    import importlib.util
    import re

    from b12x.integration.cuteafd._common import exportable_compilation

    directory.mkdir(parents=True, exist_ok=True)
    with exportable_compilation():
        program = compile_fn()
        program.export_to_c(str(directory), "duel4", "duel4_native")
    tool = Path(os.environ.get("CUTEAFD_SOURCE_ROOT", "/workspace/cuteafd")) \
        / "scripts/qualify/deepseek_v41/inspect-cute-object.py"
    spec = importlib.util.spec_from_file_location("duel4_cuda_images", tool)
    inspector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inspector)
    kernels = []
    for index, (_, blob) in enumerate(inspector.cuda_images((directory / "duel4.o").read_bytes())):
        cubin = directory / f"duel4-{index}.cubin"
        cubin.write_bytes(blob)
        dump = "/usr/local/cuda/bin/cuobjdump"
        resources = subprocess.check_output([dump, "--dump-resource-usage", str(cubin)], text=True)
        sass = subprocess.check_output([dump, "--dump-sass", str(cubin)], text=True)
        if keep_sass:
            (directory / f"duel4-{index}.sass").write_text(sass)
        usage = {}
        name = None
        for line in resources.splitlines():
            found = re.search(r"Function (\S+?):", line)
            if found:
                name = found[1]
            fields = dict(re.findall(r"\b(REG|STACK|SHARED|LOCAL|CONSTANT\[\d+\]|TEXTURE|SURFACE|SAMPLER):(\d+)", line))
            if name and fields:
                usage[name] = {k: int(v) for k, v in fields.items()}
        name, counts = None, {}
        for line in sass.splitlines():
            found = re.search(r"Function : (\S+)", line)
            if found:
                name = found[1]
                counts[name] = collections.Counter()
                continue
            found = re.match(r"\s*/\*[0-9a-f]{4,}\*/\s+([A-Z][A-Z0-9_.]*)", line)
            if name and found:
                counts[name][found[1].split(".")[0]] += 1
        for fn, histogram in counts.items():
            kernels.append(dict(function=fn[-48:], resources=usage.get(fn), instructions=sum(histogram.values()),
                                opcodes=dict(histogram.most_common(28)),
                                sha256=hashlib.sha256(blob).hexdigest()[:16]))
    return kernels


def compare(out: torch.Tensor, oracle: torch.Tensor):
    """(min cosine over heads, max relative L2 over rows)."""
    o = out.double()
    cos = torch.nn.functional.cosine_similarity(o, oracle, dim=-1).min().item()
    rel = ((o - oracle).flatten(1).norm(dim=1) / oracle.flatten(1).norm(dim=1).clamp_min(1e-8)).max().item()
    return cos, rel


# ---- worker ---------------------------------------------------------------------------
def worker(arm: str, expect_root: str | None):
    import b12x

    root = str(Path(b12x.__file__).resolve().parents[1])
    if expect_root and Path(expect_root).resolve() != Path(root):
        raise SystemExit(f"b12x resolved to {root}, expected {expect_root}")
    torch.backends.cuda.matmul.allow_tf32 = False
    case = None
    out = sys.stdout
    print(json.dumps(dict(ready=True, arm=arm, root=root, device=torch.cuda.get_device_name(0))), file=out, flush=True)
    for line in sys.stdin:
        cmd = json.loads(line)
        op = cmd["op"]
        try:
            if op == "build":
                case = None
                torch.cuda.empty_cache()
                case = Case(cmd["family"], cmd["kind"], ctx=cmd.get("ctx", 0), conc=cmd["conc"],
                            window=cmd.get("window", 0), arm=arm)
                reply = dict(ok=True)
            elif op == "time":
                reply = dict(ok=True, us=case.time(cmd["conc"], cmd["q"], cmd["iters"]))
            elif op == "digest":
                reply = dict(ok=True, sha=case.digest(cmd["conc"], cmd["q"]),
                             splits=case.row_splits(case.ctx if case.kind == "full" else min(case.window, SWA_HISTORY + 1)))
            elif op == "inspect":
                reply = dict(ok=True, kernels=inspect(case._compile, Path(cmd["directory"])))
            elif op == "quit":
                print(json.dumps(dict(ok=True)), file=out, flush=True)
                return
            else:
                reply = dict(ok=False, error=f"unknown op {op}")
        except Exception as error:  # report and keep serving; the driver decides
            import traceback

            reply = dict(ok=False, error=f"{type(error).__name__}: {error}", trace=traceback.format_exc()[-2000:])
        print(json.dumps(reply), file=out, flush=True)


class Arm:
    def __init__(self, arm: str, root: str, cache_dir: str):
        env = dict(os.environ)
        extra = [p for p in env.get("PYTHONPATH", "").split(":") if p and "transformers" in p]
        env["PYTHONPATH"] = ":".join([root, *extra])
        env["B12X_COMPILE_CACHE_DIR"] = cache_dir
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        self.arm = arm
        self.proc = subprocess.Popen([sys.executable, "-I", str(Path(__file__).resolve()), "worker", "--arm", arm,
                                      "--expect-root", root, "--path", root, *sum((["--path", p] for p in extra), [])],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
        self.hello = self._read()

    def _read(self):
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"{self.arm} worker exited (rc={self.proc.poll()})")
            line = line.strip()
            if line.startswith("{"):
                return json.loads(line)

    def call(self, **cmd):
        self.proc.stdin.write(json.dumps(cmd) + "\n")
        self.proc.stdin.flush()
        reply = self._read()
        if not reply.get("ok"):
            raise RuntimeError(f"{self.arm} {cmd}: {reply.get('error')}\n{reply.get('trace', '')}")
        return reply

    def close(self):
        try:
            self.call(op="quit")
        finally:
            self.proc.wait(timeout=60)


def nvml_snapshot():
    try:
        import pynvml as nv

        nv.nvmlInit()
        h = nv.nvmlDeviceGetHandleByUUID(str(torch.cuda.get_device_properties(0).uuid))

        def read(fn):
            try:
                return fn()
            except nv.NVMLError:
                return None

        return dict(temperature_c=read(lambda: nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)),
                    power_w=read(lambda: nv.nvmlDeviceGetPowerUsage(h) / 1000),
                    power_limit_w=read(lambda: nv.nvmlDeviceGetEnforcedPowerLimit(h) / 1000),
                    sm_clock_mhz=read(lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)),
                    throttle_reasons=read(lambda: nv.nvmlDeviceGetCurrentClocksThrottleReasons(h)))
    except Exception as error:
        return dict(error=str(error))


def plan(families, contexts, windows):
    for family in families:
        for ctx in contexts:
            yield dict(family=family, kind="full", ctx=ctx, window=0)
        if family != "qwen38_dense":  # dense Qwen has no sliding-window layers
            for window in windows:
                yield dict(family=family, kind="swa", ctx=0, window=window)


def drive(base_root: str, r1_root: str, output: Path, *, families=FAMILIES, contexts=CONTEXTS, windows=WINDOWS,
          concurrency=CONCURRENCY, verify_rows=VERIFY_ROWS, pairs: int = 7, target_ms: float = 20.0,
          cache_root: str = "/tmp/duel4-cc", inspect_programs: bool = True):
    """Interleaved A/B table: per case, ``pairs`` alternating (base, r1) samples on one GPU."""
    arms = dict(base=Arm("base", base_root, f"{cache_root}/base"), r1=Arm("r1", r1_root, f"{cache_root}/r1"))
    results, meta = [], dict(device=torch.cuda.get_device_name(0), base=arms["base"].hello, r1=arms["r1"].hello,
                             pairs=pairs, target_ms=target_ms,
                             r1_policy={family: r1_policy(family) for family in ("muse", "qwen38_dense")},
                             nvml=[], inspect={})
    try:
        for group in plan(families, contexts, windows):
            conc_max = max(concurrency)
            for arm in arms.values():
                arm.call(op="build", conc=conc_max, **group)
            meta["nvml"].append(dict(group=group, before=nvml_snapshot()))
            for conc in concurrency:
                for q in verify_rows:
                    sha = {name: arm.call(op="digest", conc=conc, q=q) for name, arm in arms.items()}
                    probe = {name: arm.call(op="time", conc=conc, q=q, iters=2)["us"] for name, arm in arms.items()}
                    iters = {name: max(3, min(2000, int(target_ms * 1000 / max(us, 1.0))))
                             for name, us in probe.items()}
                    samples = dict(base=[], r1=[])
                    for pair in range(pairs):
                        order = ("base", "r1") if pair % 2 == 0 else ("r1", "base")
                        for name in order:
                            samples[name].append(arms[name].call(op="time", conc=conc, q=q, iters=iters[name])["us"])
                    med = {name: statistics.median(v) for name, v in samples.items()}
                    ratios = [b / r for b, r in zip(samples["base"], samples["r1"])]
                    row = dict(**group, conc=conc, q=q, rows=conc * q, base_us=med["base"], r1_us=med["r1"],
                               base_min=min(samples["base"]), base_max=max(samples["base"]),
                               r1_min=min(samples["r1"]), r1_max=max(samples["r1"]),
                               speedup=statistics.median(ratios), speedup_min=min(ratios), speedup_max=max(ratios),
                               iters=iters, same_bits=sha["base"]["sha"] == sha["r1"]["sha"],
                               base_splits=sha["base"]["splits"], r1_splits=sha["r1"]["splits"],
                               samples=samples)
                    results.append(row)
                    print("DUEL4 " + json.dumps({k: v for k, v in row.items() if k != "samples"}), flush=True)
                    output.write_text(json.dumps(dict(meta=meta, results=results), indent=1) + "\n")
            meta["nvml"][-1]["after"] = nvml_snapshot()
        # Exported-program diagnostics last: export pins the AOT host target for the process.
        for group in plan(families, contexts[:1], windows) if inspect_programs else ():
            label = f"{group['family']}-{group['kind']}{group['window'] or ''}"
            for name, arm in arms.items():
                try:
                    arm.call(op="build", conc=1, **group)
                    meta["inspect"][f"{label}/{name}"] = arm.call(
                        op="inspect", directory=f"{cache_root}/inspect/{name}/{label}")["kernels"]
                except RuntimeError as error:  # diagnostics never fail the table
                    meta["inspect"][f"{label}/{name}"] = dict(error=str(error)[-600:])
    finally:
        for arm in arms.values():
            arm.close()
    output.write_text(json.dumps(dict(meta=meta, results=results), indent=1) + "\n")
    return results


def export(arm: str, output: Path, families=FAMILIES, windows=WINDOWS):
    """CPU-only: compile and export every program of one arm, with resources and SASS."""
    from b12x._lib.aot_target import describe_target

    describe_target(120)
    report = {}
    for group in plan(families, CONTEXTS[:1], windows):
        label = f"{group['family']}-{group['kind']}{group['window'] or ''}"
        report[label] = inspect(lambda: build_program(group["family"], group["kind"], group["window"], arm=arm),
                                output / arm / label, keep_sass=True)
        print("DUEL4_EXPORT " + json.dumps(dict(arm=arm, program=label, kernels=report[label])), flush=True)
    (output / f"{arm}-programs.json").write_text(json.dumps(report, indent=1) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="role", required=True)
    w = sub.add_parser("worker")
    w.add_argument("--arm", choices=("base", "r1"), required=True)
    w.add_argument("--expect-root")
    w.add_argument("--path", action="append", default=[])
    d = sub.add_parser("drive")
    d.add_argument("--base-root", required=True)
    d.add_argument("--r1-root", required=True)
    d.add_argument("--output", type=Path, required=True)
    d.add_argument("--pairs", type=int, default=7)
    e = sub.add_parser("export")
    e.add_argument("--arm", choices=("base", "r1"), required=True)
    e.add_argument("--path", action="append", default=[])
    e.add_argument("--output", type=Path, required=True)
    e.add_argument("--policy", help="JSON per-family (max_splits, split_chunk) override, as B12X_DUEL4_R1")
    args = parser.parse_args()
    if args.role == "export":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        if args.policy:
            os.environ["B12X_DUEL4_R1"] = args.policy
        sys.path[:0] = args.path
        export(args.arm, args.output)
    elif args.role == "worker":
        # Isolated interpreter (-I): the source tree is selected explicitly, never by the cwd.
        sys.path[:0] = args.path
        worker(args.arm, args.expect_root)
    else:
        drive(args.base_root, args.r1_root, args.output, pairs=args.pairs)


if __name__ == "__main__":
    main()
