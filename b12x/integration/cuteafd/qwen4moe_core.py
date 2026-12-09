"""Native nonexpert program inventory for Qwen4-35B-A3B-FP8.

The checkpoint keeps every nonexpert module BF16 (``modules_to_not_convert``); the
``*_w8*`` and ``head_fp8`` programs take E4M3 copies a serve configuration makes at
load instead (GDN in/out, attention in/o projections and the LM head, each
selectable): ``FP8_CORE_STEMS``."""

from dataclasses import replace
from functools import partial

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64
import torch

from . import gqa_bms_seal, qwen4, qwen4_attention as attention, qwen4_gdn as gdn, qwen4_rht128 as rht128
from ._common import QWEN4_MOE, Operand, Scalar, compile_program, qwen4moe_decode_tiles, qwen4moe_split_k
from . import _qwen4moe_splitk as splitk
from ._live_rows import exit_thread, load_live_rows, with_live_rows

CAPACITIES = (64, 128, 4096)
KV_SUFFIXES = {"bf16": "", "fp8": "_kv_fp8", "i8": "_kv_i8", "i8:i4": "_kv_i8_i4", "i4": "_kv_i4"}
BMS_KV_SUFFIXES = {"i8:i4m": "_kv_i8_i4m", "i4m": "_kv_i4m"}
RHT_BMS_KV_SUFFIXES = {"i8:i4mr": "_kv_i8_i4mr", "i4mr": "_kv_i4mr"}
ALL_KV_SUFFIXES = {**KV_SUFFIXES, **BMS_KV_SUFFIXES, **RHT_BMS_KV_SUFFIXES}
MAX_CONTEXT = 1_048_576
# FP8-only projection programs per capacity (stem -> compile options) and the FP8 head.
GDN_W8_PARTS = {"gdn_w8": "both", "gdn_w8in": "in", "gdn_w8out": "out"}
ATTN_W8_STEMS = ("attn_projection_w8", "attn_o_w8")
FP8_CORE_STEMS = (*GDN_W8_PARTS, *ATTN_W8_STEMS)


class _RouterScores:
    """Vendor BF16 linear result, then promotion to the FP32 softmax input ABI."""

    def __init__(self, g):
        from b12x.moe._shared.v41_router import _V41RouterScores

        self.projection = _V41RouterScores(g.routed_experts, hidden=g.hidden)
        self.experts = g.routed_experts

    @cute.jit
    def _launch(self, x: cute.Pointer, w: cute.Pointer, logits: cute.Pointer,
                rows: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        self.projection._launch(x, w, logits, rows, stream, live_rows_ptr=live_rows_ptr)
        if cutlass.const_expr(live_rows_ptr is None):
            self.round_logits(logits).launch(grid=(rows, 1, 1), block=(self.experts, 1, 1), stream=stream)
        else:
            self.round_logits(logits, rows, live_rows_ptr).launch(
                grid=(rows, 1, 1), block=(self.experts, 1, 1), stream=stream)

    @cute.jit
    def __call__(self, x: cute.Pointer, w: cute.Pointer, logits: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(x, w, logits, rows, stream)

    @cute.kernel
    def round_logits(self, logits: cute.Pointer,
                     rows: Int32 | None = None, live_rows_ptr: cute.Pointer | None = None):
        if cutlass.const_expr(live_rows_ptr is not None):
            if Int32(cute.arch.block_idx()[0]) >= load_live_rows(rows, live_rows_ptr):
                exit_thread()
        idx = Int64(cute.arch.block_idx()[0]) * Int64(self.experts) + Int64(cute.arch.thread_idx()[0])
        values = cute.make_tensor(logits, cute.make_layout(Int64(1 << 40)))
        values[idx] = Float32(cutlass.BFloat16(values[idx]))


class _RouterScoresLive:
    def __init__(self, inner: _RouterScores):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, w: cute.Pointer, logits: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(x, w, logits, rows, stream, live_rows_ptr=live_rows_ptr)


class _RouterScoresSplit:
    """Fixed split-K router (``_qwen4moe_splitk``): FP32 partials in ``scratch``, folded to
    ``f32(bf16(sum))`` -- the same BF16-before-softmax ABI as ``_RouterScores``."""

    def __init__(self, g):
        self.g = g
        self.splits = qwen4moe_split_k(g.routed_experts, g.hidden)
        # The router shares the 256-row HC final-mixer decode tiles.
        self.projection = splitk.SplitKBf16Projection(g.routed_experts, g.hidden, self.splits,
                                                      qwen4moe_decode_tiles(g.routed_experts, g.hc_width))
        self.fold = splitk.FoldScores(g.routed_experts, self.splits)

    def key(self) -> tuple:
        return (self.g,) + self.projection.key()

    def scratch_bytes(self, rows: int) -> int:
        return splitk.partial_bytes(self.g.routed_experts, self.splits, rows)

    @cute.jit
    def _launch(self, x: cute.Pointer, w: cute.Pointer, logits: cute.Pointer, scratch: cute.Pointer,
                rows: Int32, stream: cuda.CUstream, live_rows_ptr: cute.Pointer | None = None):
        part = cute.make_ptr(Float32, Int64(scratch.toint()), cute.AddressSpace.gmem, assumed_align=16)
        self.projection(x, w, part, rows, stream, live_rows_ptr=live_rows_ptr)
        self.fold._launch(part, logits, rows, stream, live_rows_ptr=live_rows_ptr)

    @cute.jit
    def __call__(self, x: cute.Pointer, w: cute.Pointer, logits: cute.Pointer, scratch: cute.Pointer,
                 rows: Int32, stream: cuda.CUstream):
        self._launch(x, w, logits, scratch, rows, stream)


class _RouterScoresSplitLive:
    def __init__(self, inner: _RouterScoresSplit):
        self.inner = inner

    @cute.jit
    def __call__(self, x: cute.Pointer, w: cute.Pointer, logits: cute.Pointer, scratch: cute.Pointer,
                 live_rows_ptr: cute.Pointer, rows: Int32, stream: cuda.CUstream):
        self.inner._launch(x, w, logits, scratch, rows, stream, live_rows_ptr=live_rows_ptr)


def compile_router_scores(g, *, live_rows: bool = False):
    io = (Operand("x", torch.bfloat16, f"[rows,{g.hidden}]"),
          Operand("w", torch.bfloat16, f"[{g.routed_experts},{g.hidden}]"),
          Operand("logits", torch.float32, f"[rows,{g.routed_experts}]", "out"))
    geometry = {"hidden": g.hidden, "experts": g.routed_experts, "top_k": g.top_k,
                "logits_rounding": "bf16_before_fp32_softmax", **({"live_rows": True} if live_rows else {})}
    if qwen4moe_split_k(g.routed_experts, g.hidden) > 1:
        launch = _RouterScoresSplit(g)
        program_launch = _RouterScoresSplitLive(launch) if live_rows else launch
        return compile_program(program_launch, name="qwen4moe_router_scores",
            operands=with_live_rows(io + (Operand("scratch", torch.uint8, "[router_scratch_bytes]", "scratch"),),
                                    live_rows),
            scalars=(Scalar("rows"),), key=launch.key() + (("live_rows",) if live_rows else ()),
            geometry={**geometry, "splits": launch.splits}, scratch={"scratch": launch.scratch_bytes})
    launch = _RouterScores(g)
    program_launch = _RouterScoresLive(launch) if live_rows else launch
    return compile_program(program_launch, name="qwen4moe_router_scores",
        operands=with_live_rows(io, live_rows),
        scalars=(Scalar("rows"),), key=(g,) + (("live_rows",) if live_rows else ()),
        geometry=geometry)


def program_inventory(*, include_bms: bool = False, include_rht128: bool = False):
    """Map the public link names to (capacity, compiler). All inputs here are static."""
    g = QWEN4_MOE
    items = {}
    def add(stem, rows, compiler, **options):
        items[f"qwen4moe_{stem}"] = (rows, partial(compiler, g, **options))

    for stem in ("hc_pre", "hc_post_pre", "hc_post", "head", "mtp_feedback", "shared", "add"):
        add(stem, 4096, getattr(qwen4, f"compile_qwen4_{stem}_aot"))
    add("router_scores", 4096, compile_router_scores)
    add("ple_fp8", 4096, qwen4.compile_qwen4_ple_aot, fp8=True)
    add("head_fp8", 64, qwen4.compile_qwen4_head_fp8_aot)
    add("index_expand", 4096, attention.compile_qwen4_index_expand_aot)
    for cap in CAPACITIES:
        decode = cap <= 128
        if decode:
            tag = "" if cap == 64 else f"_m{cap}"
            add(f"ple_commit{tag}", cap, qwen4.compile_qwen4_ple_commit_aot, replay_rows=cap)
            add(f"gdn_commit{tag}", cap, gdn.compile_qwen4_gdn_commit_aot, replay_rows=cap)
        add(f"gdn_m{cap}", cap, gdn.compile_qwen4_gdn_aot, max_rows=cap, decode=decode)
        add(f"attn_projection_m{cap}", cap, attention.compile_qwen4_attn_projection_aot, max_rows=cap)
        add(f"attn_o_m{cap}", cap, attention.compile_qwen4_attn_o_aot, max_rows=cap)
        add(f"index_topk_m{cap}", cap, attention.compile_qwen4_index_topk_aot, max_rows=cap, max_context=MAX_CONTEXT)
        mode = "decode" if decode else "prefill"
        for stem, parts in GDN_W8_PARTS.items():
            add(f"{stem}_m{cap}", cap, gdn.compile_qwen4_gdn_aot, max_rows=cap, fp8_only=mode, fp8_parts=parts)
        add(f"attn_projection_w8_m{cap}", cap, attention.compile_qwen4_attn_projection_aot, max_rows=cap,
            fp8_only=mode)
        add(f"attn_o_w8_m{cap}", cap, attention.compile_qwen4_attn_o_aot, max_rows=cap, fp8_only=mode)
        for fmt, tag in KV_SUFFIXES.items():
            if not decode:
                add(f"attn_post{tag}", cap, attention.compile_qwen4_attn_post_aot, max_rows=cap, kv_format=fmt)
            add(f"sparse_gqa{tag}_m{cap}", cap, attention.compile_qwen4_sparse_gqa_aot,
                max_rows=cap, kv_format=fmt, route="decode" if decode else "prefill")
    if include_bms:
        for fmt, tag in BMS_KV_SUFFIXES.items():
            add(f"attn_post{tag}", 4096, attention.compile_qwen4_attn_post_aot, max_rows=4096, kv_format=fmt)
            add(f"sparse_gqa{tag}_m64", 64, attention.compile_qwen4_sparse_gqa_aot,
                max_rows=64, kv_format=fmt, route="decode")
            add(f"sparse_gqa{tag}_m4096", 4096, attention.compile_qwen4_sparse_gqa_aot,
                max_rows=4096, kv_format=fmt, route="prefill")
            items[f"qwen4moe_bms_seal{tag}"] = (
                64,
                partial(
                    gqa_bms_seal.compile_gqa_bms_seal_aot,
                    kv_heads=g.kv_heads,
                    head_dim=g.head_dim,
                    kv_format=fmt,
                    name=f"qwen4moe_bms_seal{tag}",
                ),
            )
            items[f"qwen4moe_bms_seal_from{tag}"] = (
                4096,
                partial(
                    gqa_bms_seal.compile_gqa_bms_seal_from_launch_rows_aot,
                    kv_heads=g.kv_heads,
                    head_dim=g.head_dim,
                    kv_format=fmt,
                    name=f"qwen4moe_bms_seal_from{tag}",
                ),
            )
    if include_rht128:
        for fmt, tag in RHT_BMS_KV_SUFFIXES.items():
            add(f"attn_post{tag}", 4096, rht128.compile_qwen4_rht128_post_aot, max_rows=4096, kv_format=fmt)
            add(f"sparse_gqa{tag}_m64", 64, rht128.compile_qwen4_rht128_selected_attention_aot,
                max_rows=64, kv_format=fmt, route="decode")
            add(f"sparse_gqa{tag}_m4096", 4096, rht128.compile_qwen4_rht128_selected_attention_aot,
                max_rows=4096, kv_format=fmt, route="prefill")
    return items


def compile_qwen4moe_core(name, *, live_rows: bool = False):
    """Compile one exact checkpoint operand layout and expose its distinct link name."""
    try:
        _, build = program_inventory(include_bms=True, include_rht128=True)[name]
    except KeyError:
        raise ValueError(f"no Qwen4 MoE nonexpert export for {name!r}") from None
    if live_rows:
        suffix = name.removeprefix("qwen4moe_")
        if suffix.startswith(("ple_commit", "gdn_commit", "bms_seal")):
            raise ValueError(f"{name!r} is an eager program and does not support live_rows")
        return replace(build(live_rows=True), name=name)
    return replace(build(), name=name)
