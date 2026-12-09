"""Qwen 3.8 Flash Next GDN layer, attention producer and attn_o over FP8-only
projection weights (``fp8_only``: E4M3 + FP32 128x128 block scales, no BF16
copy) against the existing programs fed the same E4M3 copies and the BF16
weights dequantized from them (``bf16(w * s)``):

* decode programs (``fp8`` vs ``fp8_only="decode"``): bitwise at every row
  count (<= 16 the same tensor-core GEMV, above it W8A16 TMA vs BF16 TMA over
  the dequantized weights);
* prefill programs (BF16 vs ``fp8_only="prefill"``): ``fp8_rows`` 0 (W8A16)
  bitwise; nonzero (W8A8) close;
* the E4M3 LM head (``qwen4_head_fp8``) run in 16-row spans: every row
  bitwise equal to the same row computed alone (target logits in spans equal
  MTP draft logits) and close to an FP32 reference over the dequantized head.

Synthetic weights (no checkpoint needed). The GDN cases compare outputs and
the recurrent, conv and replay state.

Qwen4 MoE (``qwen4moe_*``: FP8 copies made at load of the BF16 checkpoint's GDN in/out,
attention in/o and head; no dual-copy program exists to compare against):

* decode programs (m64, m128; GDN both / in / out): every row bitwise the same at
  every batch width up to the capacity (independent sequences, 1 to 128 rows,
  across the 64-row FP8 GEMV tile band), ``spec`` 1 bitwise ``spec`` 0 without
  committing state, and each FP8 projection close to the exact product
  ``x @ (w * s)^T`` read back from the program's own scratch;
* prefill programs (m4096): close to the BF16 programs over ``bf16(w * s)`` at
  ``fp8_rows`` 0 (W8A16) and 1 (W8A8 where the GEMM takes whole 128-row blocks);
* the head in 64-row spans, 1 to 128 rows."""

from __future__ import annotations

import ctypes
import subprocess
import sys

import pytest
import torch

from ..conftest import require_b12x

_PROGRAMS: dict = {}


@pytest.fixture(scope="module", autouse=True)
def _b12x():
    require_b12x()


def _g():
    from b12x.integration.cuteafd import QWEN38_FLASH_NEXT

    return QWEN38_FLASH_NEXT


def P(kind, **kw):
    key = (kind, tuple(sorted(kw.items())))
    if key not in _PROGRAMS:
        from b12x.integration.cuteafd import qwen4, qwen4_attention, qwen4_gdn

        fn = {"gdn": qwen4_gdn.compile_qwen4_gdn_aot, "producer": qwen4_attention.compile_qwen4_attn_producer_aot,
              "o": qwen4_attention.compile_qwen4_attn_o_aot, "head_fp8": qwen4.compile_qwen4_head_fp8_aot}[kind]
        _PROGRAMS[key] = fn(_g(), **kw)
    return _PROGRAMS[key]


def _w(n, k, seed, scale=0.02):
    """E4M3 [n, k], FP32 128x128 block scales, and the dequantized BF16 weight."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    w8 = (torch.randn((n, k), generator=gen, device="cuda") * 0.6).to(torch.float8_e4m3fn)
    nb, kb = -(-n // 128), k // 128
    s = (torch.rand((nb, kb), generator=gen, device="cuda") + 0.5) * scale
    full = s.repeat_interleave(128, 0)[:n].repeat_interleave(128, 1)
    return w8, s.contiguous(), (w8.float() * full).bfloat16()


def _scratch(program, rows):
    return torch.zeros(program.scratch_bytes(rows)["scratch"], dtype=torch.uint8, device="cuda")


def _names(program):
    return [operand.name for operand in program.operands]


DECODE_ROWS = (1, 5, 16, 17, 33, 64)
PREFILL = [(r, f) for r in (64, 65, 600) for f in (0, 1)]


def _cmp(new, old, w8a8, what):
    if w8a8:
        c = torch.nn.functional.cosine_similarity(new.float().flatten(), old.float().flatten(), dim=0).item()
        print(f"{what}: W8A8 cosine {c:.7f}")
        assert c > 0.999, what
    else:
        assert torch.equal(new, old), f"{what}: max |diff| {(new.float() - old.float()).abs().max().item()}"


# ---------------------------------------------------------------------------
# GDN
# ---------------------------------------------------------------------------


class _GdnWeights:
    def __init__(self, g, seed):
        h, c, v, p, heads = g.hidden, g.gdn_conv_width, g.gdn_value_width, g.gdn_in_width, g.gdn_value_heads
        gen = torch.Generator(device="cuda").manual_seed(seed)
        self.w_in = _w(p, h, seed + 1)
        self.w_out = _w(h, v, seed + 2)
        self.conv_w = (torch.randn((c, 4), generator=gen, device="cuda") * 0.3).contiguous()
        self.a_log = (torch.randn((heads,), generator=gen, device="cuda") * 0.5).contiguous()
        self.dt_bias = (torch.randn((heads,), generator=gen, device="cuda") * 0.5).contiguous()
        self.norm_w = (1 + 0.1 * torch.randn((g.gdn_head_dim,), generator=gen, device="cuda")).bfloat16()


def _gdn_case(rows, slots_n, seq_of, cap, mode_new, fp8_rows, spec):
    g = _g()
    w = _GdnWeights(g, rows + 11 * cap)
    h, c, heads = g.hidden, g.gdn_conv_width, g.gdn_value_heads
    gen = torch.Generator(device="cuda").manual_seed(rows)
    x = torch.randn((rows, h), generator=gen, device="cuda").bfloat16()
    conv0 = (torch.randn((slots_n, 3, c), generator=gen, device="cuda") * 0.5).bfloat16()
    state0 = torch.randn((slots_n, heads, 128, 128), generator=gen, device="cuda") * 0.05
    slots = torch.tensor(seq_of, dtype=torch.int32, device="cuda")
    first = {}
    seq_first = torch.tensor([first.setdefault(s, i) for i, s in enumerate(seq_of)], dtype=torch.int32, device="cuda")
    decode = cap <= 64

    def run(program, weights, scalars):
        conv, state = conv0.clone(), state0.clone()
        out = torch.empty((rows, h), dtype=torch.bfloat16, device="cuda")
        record = program.geometry.get("replay_bytes") or 0
        replay = [torch.zeros(record // 4, dtype=torch.float32, device="cuda")] if decode else []
        before, after = weights
        program.launch(x, *before, w.conv_w, w.a_log, w.dt_bias, w.norm_w, *after, conv, state, slots, seq_first,
                       out, *replay, _scratch(program, cap), scalars=scalars)
        torch.cuda.synchronize()
        return out, conv, state, replay

    (i8, i_s, i_bf), (o8, o_s, o_bf) = w.w_in, w.w_out
    if decode:
        old = run(P("gdn", max_rows=cap, fp8=True), ((i_bf, i8, i_s), (o_bf, o8, o_s)), (rows, spec))
        new_p = P("gdn", max_rows=cap, fp8_only="decode")
        new = run(new_p, ((i8, i_s), (o8, o_s)), (rows, spec))
    else:
        old = run(P("gdn", max_rows=cap), ((i_bf,), (o_bf,)), (rows,))
        new_p = P("gdn", max_rows=cap, fp8_only="prefill")
        new = run(new_p, ((i8, i_s), (o8, o_s)), (rows, fp8_rows))
    assert "w_in" not in _names(new_p) and "w_out" not in _names(new_p)
    assert torch.isfinite(new[0]).all() and torch.count_nonzero(new[0]) > 0
    w8a8 = not decode and fp8_rows != 0
    _cmp(new[0], old[0], w8a8, f"gdn out rows={rows}")
    if not w8a8:
        assert torch.equal(new[1], old[1]), "conv state"
        assert torch.equal(new[2], old[2]), "recurrent state"
        if decode:
            assert torch.equal(new[3][0], old[3][0]), "replay record"
    else:
        _cmp(new[2], old[2], True, "gdn state")


@pytest.mark.parametrize("rows", DECODE_ROWS)
@pytest.mark.parametrize("spec", [0, 1])
def test_qwen4_gdn_w8_decode(rows, spec):
    # Decode/verify rows: four sequences sharing the step (contiguous rows each).
    seq_of = [min(i * 4 // rows, 3) for i in range(rows)] if rows >= 4 else list(range(rows))
    _gdn_case(rows, 4, seq_of, 64, "decode", 0, spec)


@pytest.mark.parametrize("rows,fp8_rows", PREFILL)
def test_qwen4_gdn_w8_prefill(rows, fp8_rows):
    _gdn_case(rows, 2, [1] * rows, 4096, "prefill", fp8_rows, 0)


# ---------------------------------------------------------------------------
# Attention producer and attn_o
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kv_format", ["bf16", "fp8"])
@pytest.mark.parametrize("recipe,cap,rows,fp8_rows", [
    ("bf16", 64, 5, 0), ("fp8", 128, 65, 0),
    ("decode", 64, 17, 0), ("decode", 128, 65, 0),
    ("prefill", 4096, 65, 0), ("prefill", 4096, 65, 1),
])
def test_qwen4_split_attention_producer_matches_fused_bytes(kv_format, recipe, cap, rows, fp8_rows):
    from b12x.integration.cuteafd import qwen4_attention as attn

    g = _g()
    h, n, d = g.hidden, g.heads, g.head_dim
    w8, scale, wd = _w(g.attn_in_width, h, rows + cap)
    gen = torch.Generator(device="cuda").manual_seed(rows)
    x = torch.randn((rows, h), generator=gen, device="cuda").bfloat16()
    norms = [(1 + .1 * torch.randn((dim,), generator=gen, device="cuda")).bfloat16()
             for dim in (d, d, 128, 128)]
    positions = torch.arange(rows, dtype=torch.int64, device="cuda")
    rope = positions.to(torch.int32)[:, None].expand(-1, 3).contiguous()
    block_rope = (positions - positions % 4).to(torch.int32)[:, None].expand(-1, 3).contiguous()
    kv_slots = positions.clone()
    pool_slots = torch.where(positions % 4 == 3, positions // 4, torch.full_like(positions, -1))
    kv_slots[-1] = -1
    pool_slots[-1] = -1
    pages = -(-rows // g.page_rows)
    kwargs = {"fp8": True} if recipe == "fp8" else {"fp8_only": recipe} if recipe != "bf16" else {}
    weights = (wd,) if recipe == "bf16" else (wd, w8, scale) if recipe == "fp8" else (w8, scale)
    scalars = [rows, fp8_rows] if recipe == "prefill" else [rows]
    fused = P("producer", max_rows=cap, kv_format=kv_format, **kwargs)
    projection = attn.compile_qwen4_attn_projection_aot(g, max_rows=cap, **kwargs)
    post = attn.compile_qwen4_attn_post_aot(g, max_rows=4096, kv_format=kv_format)
    assert projection.scratch_bytes(cap) == fused.scratch_bytes(cap)
    assert not post.scratch_bytes(cap)
    scratch = _scratch(projection, cap)

    def outputs():
        return (
            torch.full((pages, g.page_rows * g.kv_record_bytes(kv_format)), 17, device="cuda", dtype=torch.uint8),
            torch.full((pages * g.page_rows, 128), 17, device="cuda", dtype=torch.bfloat16),
            torch.full((pages * g.page_rows, 128), 17, device="cuda", dtype=torch.bfloat16),
            torch.empty((rows, n, d), device="cuda", dtype=torch.bfloat16),
            torch.empty((rows, n * d), device="cuda", dtype=torch.bfloat16),
            torch.empty((rows, g.index_heads, 128), device="cuda", dtype=torch.bfloat16),
        )

    old, new = outputs(), outputs()

    def split():
        projection.launch(x, *weights, scratch, scalars=scalars)
        post.launch(scratch, *norms, rope, block_rope, kv_slots, pool_slots, *new, scalars=[rows])

    split()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        split()
    for _ in range(2):
        x.normal_()
        for a, b in zip(old[:3], new[:3]):
            a.fill_(17)
            b.fill_(17)
        graph.replay()
        fused.launch(x, *weights, *norms, positions, rope, block_rope, kv_slots, pool_slots,
                     *old, scratch, scalars=scalars)
        torch.cuda.synchronize()
        for a, b in zip(old, new):
            assert torch.equal(a, b)

    if recipe == "bf16":
        stride = g.page_rows * g.kv_record_bytes(kv_format)
        # Both the record pool and the BF16 token-key pool need valid high offsets.
        high_page = max((1 << 31) // stride, (1 << 31) // (g.page_rows * 256)) + 1
        high_slot = high_page * g.page_rows
        high_kv = torch.empty((high_page + pages, stride), device="cuda", dtype=torch.uint8)
        high_keys = torch.empty((high_slot + pages * g.page_rows, 128), device="cuda", dtype=torch.bfloat16)
        high_index = torch.empty_like(high_keys)
        high_kv[high_page:].fill_(17)
        high_keys[high_slot:].fill_(17)
        high_index[high_slot:].fill_(17)
        kv_slots[kv_slots >= 0] += high_slot
        pool_slots[pool_slots >= 0] += high_slot
        projection.launch(x, *weights, scratch, scalars=scalars)
        post.launch(scratch, *norms, rope, block_rope, kv_slots, pool_slots,
                    high_kv, high_keys, high_index, *new[3:], scalars=[rows])
        for a, b in zip((high_kv[high_page:], high_keys[high_slot:], high_index[high_slot:], *new[3:]), old):
            assert torch.equal(a, b)


def _producer_case(rows, cap, fp8_rows):
    g = _g()
    h, n, d = g.hidden, g.heads, g.head_dim
    w8, s, wd = _w(g.attn_in_width, h, rows + cap)
    gen = torch.Generator(device="cuda").manual_seed(rows)
    x = torch.randn((rows, h), generator=gen, device="cuda").bfloat16()
    norms = [(1 + 0.1 * torch.randn((dim,), generator=gen, device="cuda")).bfloat16() for dim in (d, d, 128, 128)]
    positions = torch.arange(rows, dtype=torch.int64, device="cuda") + 5
    rope_positions = positions.to(torch.int32)[:, None].expand(-1, 3).contiguous()
    block_rope_positions = (positions - positions % 4).to(torch.int32)[:, None].expand(-1, 3).contiguous()
    kv_slots = torch.arange(rows, dtype=torch.int64, device="cuda") + 3
    pool_slots = torch.where(positions % 4 == 3, positions // 4, torch.full_like(positions, -1))
    pages = -(-(rows + 3) // g.page_rows)
    decode = cap <= 64

    def run(program, weights, scalars):
        kv = torch.zeros((pages, g.kv_page_bytes), dtype=torch.uint8, device="cuda")
        keys = torch.zeros((pages * g.page_rows, 128), dtype=torch.bfloat16, device="cuda")
        index = torch.zeros((pages * g.page_rows, 128), dtype=torch.bfloat16, device="cuda")
        query = torch.empty((rows, n, d), dtype=torch.bfloat16, device="cuda")
        gate = torch.empty((rows, n * d), dtype=torch.bfloat16, device="cuda")
        index_q = torch.empty((rows, g.index_heads, 128), dtype=torch.bfloat16, device="cuda")
        program.launch(x, *weights, *norms, positions, rope_positions, block_rope_positions,
                       kv_slots, pool_slots, kv, keys, index, query, gate, index_q,
                       _scratch(program, cap), scalars=scalars)
        torch.cuda.synchronize()
        return torch.cat([query.view(rows, -1), gate, index_q.view(rows, -1)], 1), kv, keys, index

    if decode:
        old = run(P("producer", max_rows=cap, fp8=True), (wd, w8, s), (rows,))
        new_p = P("producer", max_rows=cap, fp8_only="decode")
        new = run(new_p, (w8, s), (rows,))
    else:
        old = run(P("producer", max_rows=cap), (wd,), (rows,))
        new_p = P("producer", max_rows=cap, fp8_only="prefill")
        new = run(new_p, (w8, s), (rows, fp8_rows))
    assert "w_in" not in _names(new_p)
    w8a8 = not decode and fp8_rows != 0
    for a, b, what in zip(new, old, ("outputs", "kv_cache", "token_keys", "index_cache")):
        if what == "kv_cache" and w8a8:
            a, b = a.view(torch.bfloat16), b.view(torch.bfloat16)
        _cmp(a, b, w8a8, f"producer {what} rows={rows}")


@pytest.mark.parametrize("rows", DECODE_ROWS)
def test_qwen4_attn_producer_w8_decode(rows):
    _producer_case(rows, 64, 0)


@pytest.mark.parametrize("rows,fp8_rows", PREFILL)
def test_qwen4_attn_producer_w8_prefill(rows, fp8_rows):
    _producer_case(rows, 4096, fp8_rows)


def _o_case(rows, cap, fp8_rows):
    g = _g()
    h, wd_ = g.hidden, g.heads * g.head_dim
    w8, s, wd = _w(h, wd_, rows + cap, scale=0.01)
    gen = torch.Generator(device="cuda").manual_seed(rows)
    attn = torch.randn((rows, wd_), generator=gen, device="cuda").bfloat16()
    gate = torch.randn((rows, wd_), generator=gen, device="cuda").bfloat16()
    decode = cap <= 64
    old = torch.empty((rows, h), dtype=torch.bfloat16, device="cuda")
    new = torch.empty_like(old)
    if decode:
        P("o", max_rows=cap, fp8=True).launch(attn, gate, wd, w8, s, old, _scratch(P("o", max_rows=cap, fp8=True), cap),
                                              scalars=(rows,))
        new_p = P("o", max_rows=cap, fp8_only="decode")
        new_p.launch(attn, gate, w8, s, new, _scratch(new_p, cap), scalars=(rows,))
    else:
        P("o", max_rows=cap).launch(attn, gate, wd, old, _scratch(P("o", max_rows=cap), cap), scalars=(rows,))
        new_p = P("o", max_rows=cap, fp8_only="prefill")
        new_p.launch(attn, gate, w8, s, new, _scratch(new_p, cap), scalars=(rows, fp8_rows))
    torch.cuda.synchronize()
    assert "w_o" not in _names(new_p)
    assert torch.isfinite(new).all() and torch.count_nonzero(new) > 0
    _cmp(new, old, not decode and fp8_rows != 0, f"attn_o rows={rows}")


@pytest.mark.parametrize("rows", DECODE_ROWS)
def test_qwen4_attn_o_w8_decode(rows):
    _o_case(rows, 64, 0)


@pytest.mark.parametrize("rows,fp8_rows", PREFILL)
def test_qwen4_attn_o_w8_prefill(rows, fp8_rows):
    _o_case(rows, 4096, fp8_rows)


def test_qwen4_w8_export_queries_launch_device_sm_count(monkeypatch, tmp_path):
    """A compiler-side SM count must not leak into exported persistent grids."""
    from cuda.bindings import driver as cuda
    from b12x._lib import utils
    from b12x.integration.cuteafd._common import exportable_compilation
    from b12x.integration.cuteafd.qwen4_attention import compile_qwen4_attn_o_aot

    actual_sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    monkeypatch.setattr(utils, "get_num_sm", lambda *args, **kwargs: 170 if actual_sms != 170 else 188)
    with exportable_compilation():
        program = compile_qwen4_attn_o_aot(_g(), max_rows=4096, fp8_only="prefill")
        program.export_to_c(str(tmp_path), "w8_runtime_sm", "w8_runtime_sm")
    wrapper = tmp_path / "wrapper.cpp"
    wrapper.write_text('''#include "w8_runtime_sm.h"
extern "C" void load(void *module) {
    w8_runtime_sm_Kernel_Module_Load((w8_runtime_sm_Kernel_Module_t *)module);
}
extern "C" void unload(void *module) {
    w8_runtime_sm_Kernel_Module_Unload((w8_runtime_sm_Kernel_Module_t *)module);
}
extern "C" int launch(void *module, void *a, void *g, void *w, void *s,
                      void *o, void *scratch, int rows, void *stream) {
    return cute_dsl_w8_runtime_sm_wrapper((w8_runtime_sm_Kernel_Module_t *)module,
                                         a, g, w, s, o, scratch, rows, 1,
                                         (cudaStream_t)stream);
}
''')
    library = tmp_path / "w8_runtime_sm.so"
    runtime_dir = subprocess.check_output(
        [sys.executable, "-m", "cutlass.cute.export.aot_config", "--libdir"], text=True).strip()
    subprocess.run(["g++", "-shared", "-fPIC", str(wrapper), str(tmp_path / "w8_runtime_sm.o"),
                    "-I/usr/local/cuda/include", "-L/usr/local/cuda/lib64", "-lcudart",
                    f"-L{runtime_dir}", "-lcute_dsl_runtime", f"-Wl,-rpath,{runtime_dir}",
                    "-Wl,-z,defs", "-o", str(library)], check=True)
    exported = ctypes.CDLL(str(library))
    exported.load.argtypes = exported.unload.argtypes = [ctypes.c_void_p]
    exported.load.restype = exported.unload.restype = None
    exported.launch.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int32, ctypes.c_void_p]
    exported.launch.restype = ctypes.c_int32
    module = ctypes.c_void_p()
    exported.load(ctypes.byref(module))
    try:
        g = _g()
        weights, scales, bf16 = _w(g.hidden, g.heads * g.head_dim, 6199, scale=0.01)
        attn = torch.randn((4096, g.heads * g.head_dim), device="cuda").bfloat16()
        gate = torch.randn_like(attn)
        scratch = _scratch(program, 4096)
        output = torch.empty((4096, g.hidden), dtype=torch.bfloat16, device="cuda")
        reference = torch.empty_like(output)
        baseline = P("o", max_rows=4096)
        baseline_scratch = _scratch(baseline, 4096)

        def launch(rows):
            pointers = [t.data_ptr() for t in (attn, gate, weights, scales, output, scratch)]
            assert exported.launch(ctypes.byref(module), *pointers, rows,
                                   torch.cuda.current_stream().cuda_stream) == 0

        for rows in (65, 600, 4096):
            launch(rows)
            baseline.launch(attn, gate, bf16, reference, baseline_scratch, scalars=(rows,))
            torch.cuda.synchronize()
            assert torch.isfinite(output[:rows]).all() and torch.count_nonzero(output[:rows]) > 0
            _cmp(output[:rows], reference[:rows], True, f"exported W8 rows={rows}")
        expected = output.clone()
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph):
            launch(4096)
        # AOT modules use driver kernels; the runtime getter rejects their functions.
        error, _, count = cuda.cuGraphGetNodes(graph.raw_cuda_graph())
        assert error == cuda.CUresult.CUDA_SUCCESS
        error, nodes, count = cuda.cuGraphGetNodes(graph.raw_cuda_graph(), count)
        assert error == cuda.CUresult.CUDA_SUCCESS
        grids = []
        for node in nodes[:count]:
            error, kind = cuda.cuGraphNodeGetType(node)
            assert error == cuda.CUresult.CUDA_SUCCESS
            if kind == cuda.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
                error, params = cuda.cuGraphKernelNodeGetParams(node)
                assert error == cuda.CUresult.CUDA_SUCCESS
                grids.append((params.gridDimX, params.gridDimY, params.gridDimZ))
        assert (1, 1, actual_sms) in grids, (actual_sms, grids)
        output.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(output, expected)
        del graph
    finally:
        torch.cuda.synchronize()
        exported.unload(ctypes.byref(module))


# ---------------------------------------------------------------------------
# The shared E4M3 head in 16-row spans
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rows", [1, 16, 37, 64])
def test_qwen4_head_fp8_spans(rows):
    g = _g()
    h, vocab = g.hidden, g.vocab
    gen = torch.Generator(device="cuda").manual_seed(rows)
    w8 = (torch.randn((vocab, h), generator=gen, device="cuda") * 0.6).to(torch.float8_e4m3fn)
    scale = (torch.rand((vocab, h // 128), generator=gen, device="cuda") + 0.5) * 0.02
    x = torch.randn((rows, h), generator=gen, device="cuda").bfloat16()
    program = P("head_fp8")
    assert program.geometry["max_rows"] == 64
    full = torch.empty((rows, vocab), dtype=torch.float32, device="cuda")
    program.launch(x, w8, scale, full, scalars=(rows,))
    spans = torch.empty((rows, vocab), dtype=torch.float32, device="cuda")
    for first in range(0, rows, 16):
        n = min(16, rows - first)
        program.launch(x[first:first + n], w8, scale, spans[first:first + n], scalars=(n,))
    alone = torch.empty_like(spans)
    for r in range(rows):
        program.launch(x[r:r + 1], w8, scale, alone[r:r + 1], scalars=(1,))
    torch.cuda.synchronize()
    assert torch.equal(full, alone) and torch.equal(spans, alone), "a row's logits depend on its span"
    # The head runs MmaFp8Gemv with native block-scale accumulation (182aae05): the
    # E4M3 weight is widened unscaled and the FP32 scale applied to the accumulator,
    # so the oracle is the exact checkpoint product, not one through bf16(w * s).
    reference = x.double() @ (w8.double() * scale.repeat_interleave(128, 1).double()).t()
    err = (spans.double() - reference).abs().max().item() / reference.abs().max().item()
    print(f"head spans rows={rows}: max rel err {err:.3e}")
    assert err < 1e-4


# ---------------------------------------------------------------------------
# Qwen4 MoE: FP8 copies made at load (qwen4moe_* FP8-only programs)
# ---------------------------------------------------------------------------

_MOE_PROGRAMS: dict = {}
MOE_GDN_PARTS = {"both": "gdn_w8", "in": "gdn_w8in", "out": "gdn_w8out"}


def _moe():
    from b12x.integration.cuteafd._common import QWEN4_MOE

    return QWEN4_MOE


def MP(name):
    """A Qwen4 MoE inventory program by its exported link name."""
    if name not in _MOE_PROGRAMS:
        from b12x.integration.cuteafd.qwen4moe_core import compile_qwen4moe_core

        _MOE_PROGRAMS[name] = compile_qwen4moe_core(name)
    return _MOE_PROGRAMS[name]


def _launch(program, tensors, scalars):
    """Launch by operand and scalar names (the FP8-only and BF16 programs differ only in weights)."""
    program.launch(*(tensors[o.name] for o in program.operands),
                   scalars=tuple(scalars[s.name] for s in program.scalars))


def _exact(w8, s):
    n, k = w8.shape
    return w8.double() * s.double().repeat_interleave(128, 0)[:n].repeat_interleave(128, 1)[:, :k]


def _close(got, x, w, what, tol=1e-2):
    """``got`` (BF16 rows) against the FP64 product ``x @ w^T`` (relative to its largest entry)."""
    ref = x.double() @ w.t()
    err = (got.double() - ref).abs().max().item() / ref.abs().max().item()
    print(f"{what}: max rel err {err:.3e}")
    assert err < tol, what


def _gdn_tensors(g, w, part, rows, slots_n, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    h, c, heads = g.hidden, g.gdn_conv_width, g.gdn_value_heads
    (i8, i_s, i_bf), (o8, o_s, o_bf) = w.w_in, w.w_out
    t = dict(conv_w=w.conv_w, a_log=w.a_log, dt_bias=w.dt_bias, norm_w=w.norm_w,
             w_in=i_bf, w_in_fp8=i8, w_in_scale=i_s, w_out=o_bf, w_out_fp8=o8, w_out_scale=o_s)
    t["x"] = torch.randn((rows, h), generator=gen, device="cuda").bfloat16()
    t["conv_state"] = (torch.randn((slots_n, 3, c), generator=gen, device="cuda") * 0.5).bfloat16()
    t["state"] = torch.randn((slots_n, heads, 128, 128), generator=gen, device="cuda") * 0.05
    return t


def _gdn_run(program, base, rows, slots, seq_first, spec=0, fp8_rows=0):
    from b12x.integration.cuteafd.qwen4_gdn import _align

    g = _moe()
    t = dict(base)
    t["x"] = base["x"][:rows]
    t["conv_state"], t["state"] = base["conv_state"].clone(), base["state"].clone()
    t["slots"], t["seq_first"] = slots[:rows].contiguous(), seq_first[:rows].contiguous()
    t["out"] = torch.empty((rows, g.hidden), dtype=torch.bfloat16, device="cuda")
    t["replay"] = torch.zeros((program.geometry.get("replay_bytes") or 4) // 4, dtype=torch.float32, device="cuda")
    t["scratch"] = _scratch(program, rows)
    _launch(program, t, dict(rows=rows, spec=spec, fp8_rows=fp8_rows))
    torch.cuda.synchronize()
    p, c, v = g.gdn_in_width, g.gdn_conv_width, g.gdn_value_width
    raw = t["scratch"]
    proj = raw[: rows * p * 2].view(torch.bfloat16).view(rows, p)
    y_off = _align(rows * p * 2) + _align(rows * c * 2) + _align(rows * v * 2)
    y = raw[y_off : y_off + rows * v * 2].view(torch.bfloat16).view(rows, v)
    return t["out"], t["conv_state"], t["state"], t["replay"], proj, y


@pytest.mark.parametrize("cap", [64, 128])
@pytest.mark.parametrize("part", ["both", "in", "out"])
def test_qwen4moe_gdn_w8_decode_row_invariant(part, cap):
    g = _moe()
    program = MP(f"qwen4moe_{MOE_GDN_PARTS[part]}_m{cap}")
    assert program.geometry["fp8_gemv_rows"] == cap
    names = _names(program)
    assert ("w_in" in names) == (part == "out") and ("w_out" in names) == (part == "in")
    w = _GdnWeights(g, 700 + cap)
    base = _gdn_tensors(g, w, part, cap, cap, 701 + cap)
    # Independent sequences, one row each: a row's bits must not depend on the batch width.
    seq = torch.arange(cap, dtype=torch.int32, device="cuda")
    full = _gdn_run(program, base, cap, seq, seq)
    out, conv, state, _, proj, y = full
    assert torch.isfinite(out).all() and torch.count_nonzero(out) > 0
    widths = (1, 5, 16, 17, 33, 63) + ((64, 65, 100, 127) if cap == 128 else ())
    for rows in widths:
        o_w, c_w, s_w, _, p_w, _ = _gdn_run(program, base, rows, seq, seq)
        assert torch.equal(o_w, out[:rows]), f"{part} m{cap}: rows={rows} output moved with the batch width"
        assert torch.equal(p_w, proj[:rows]), f"{part} m{cap}: rows={rows} in_proj moved"
        assert torch.equal(c_w[:rows], conv[:rows]) and torch.equal(s_w[:rows], state[:rows]), rows
        assert torch.equal(c_w[rows:], base["conv_state"][rows:]) and torch.equal(s_w[rows:], base["state"][rows:])
    # Verify (spec=1): the decode rows' bits, and no state committed.
    o_s, c_s, s_s, replay, _, _ = _gdn_run(program, base, cap, seq, seq, spec=1)
    assert torch.equal(o_s, out), "spec=1 output differs from spec=0"
    assert torch.equal(c_s, base["conv_state"]) and torch.equal(s_s, base["state"]), "spec=1 committed state"
    assert torch.count_nonzero(replay) > 0
    # Each projection against the exact product over its own operands (E4M3 x FP32 block scale, or BF16).
    (i8, i_s, i_bf), (o8, o_s_, o_bf) = w.w_in, w.w_out
    _close(proj, base["x"], _exact(i8, i_s) if part != "out" else i_bf.double(), f"gdn {part} m{cap} in_proj")
    _close(out, y, _exact(o8, o_s_) if part != "in" else o_bf.double(), f"gdn {part} m{cap} out_proj")
    # The whole layer against the BF16 program over bf16(w * s).
    if part == "both":
        bf16 = MP(f"qwen4moe_gdn_m{cap}")
        ref = _gdn_run(bf16, dict(base, w_in=i_bf, w_out=o_bf), cap, seq, seq)
        _cmp(out, ref[0], True, f"gdn {part} m{cap} vs BF16 over bf16(w*s)")


@pytest.mark.parametrize("part", ["both", "in", "out"])
@pytest.mark.parametrize("rows,fp8_rows", [(65, 0), (65, 1), (600, 0), (600, 1)])
def test_qwen4moe_gdn_w8_prefill(part, rows, fp8_rows):
    g = _moe()
    program = MP(f"qwen4moe_{MOE_GDN_PARTS[part]}_m4096")
    assert [s.name for s in program.scalars] == ["rows", "fp8_rows"]
    w = _GdnWeights(g, 800 + rows)
    base = _gdn_tensors(g, w, part, rows, 2, 801 + rows)
    seq = torch.ones(rows, dtype=torch.int32, device="cuda")
    first = torch.zeros(rows, dtype=torch.int32, device="cuda")
    out, conv, state, _, proj, y = _gdn_run(program, base, rows, seq, first, fp8_rows=fp8_rows)
    assert torch.isfinite(out).all() and torch.count_nonzero(out) > 0
    (i8, i_s, i_bf), (o8, o_s, o_bf) = w.w_in, w.w_out
    # W8A8 quantizes activations per row and 128-K block (out_proj; the 12352-row in_proj is W8A16).
    w8a8_out = fp8_rows != 0 and part != "in"
    _close(proj, base["x"], _exact(i8, i_s) if part != "out" else i_bf.double(), f"gdn {part} prefill in_proj")
    _close(out, y, _exact(o8, o_s) if part != "in" else o_bf.double(), f"gdn {part} prefill out_proj",
           tol=4e-2 if w8a8_out else 1e-2)
    ref = _gdn_run(MP("qwen4moe_gdn_m4096"), dict(base, w_in=i_bf, w_out=o_bf), rows, seq, first)
    _cmp(out, ref[0], True, f"gdn {part} prefill rows={rows} fp8_rows={fp8_rows} vs BF16")
    _cmp(state, ref[2], True, "gdn prefill state")
    assert torch.equal(conv[0], base["conv_state"][0])


@pytest.mark.parametrize("cap", [64, 128, 4096])
def test_qwen4moe_attention_w8(cap):
    """attn_projection_w8 / attn_o_w8: decode rows bitwise at every width to the capacity and close
    to the exact product; prefill close to the BF16 programs over bf16(w * s) at fp8_rows 0 and 1."""
    g = _moe()
    h, width, wd = g.hidden, g.attn_in_width, g.heads * g.head_dim
    in8, in_s, in_bf = _w(width, h, 900 + cap)
    o8, o_s, o_bf = _w(h, wd, 901 + cap, scale=0.01)
    rows_max = min(cap, 600)
    gen = torch.Generator(device="cuda").manual_seed(902 + cap)
    x = torch.randn((rows_max, h), generator=gen, device="cuda").bfloat16()
    attn = torch.randn((rows_max, wd), generator=gen, device="cuda").bfloat16()
    gate = torch.randn((rows_max, wd), generator=gen, device="cuda").bfloat16()
    pp, po = MP(f"qwen4moe_attn_projection_w8_m{cap}"), MP(f"qwen4moe_attn_o_w8_m{cap}")

    def run(rows, fp8_rows=0, programs=(pp, po), bf16=False):
        a, b = programs
        sa, sb = _scratch(a, rows), _scratch(b, rows)
        out = torch.empty((rows, h), dtype=torch.bfloat16, device="cuda")
        weights = dict(w_in=in_bf, w_o=o_bf) if bf16 else dict(w_in_fp8=in8, w_in_scale=in_s, w_o_fp8=o8, w_o_scale=o_s)
        _launch(a, dict(weights, x=x[:rows], scratch=sa), dict(rows=rows, fp8_rows=fp8_rows))
        _launch(b, dict(weights, attn=attn[:rows], gate=gate[:rows], out=out, scratch=sb),
                dict(rows=rows, fp8_rows=fp8_rows))
        torch.cuda.synchronize()
        proj = sa[: rows * width * 2].view(torch.bfloat16).view(rows, width)
        gated = sb[: rows * wd * 2].view(torch.bfloat16).view(rows, wd)
        return proj, out, gated

    if cap <= 128:
        proj, out, gated = run(cap)
        for rows in (1, 5, 16, 17, 33, 64, 65, 100, 127):
            if rows < cap:
                p_r, o_r, _ = run(rows)
                assert torch.equal(p_r, proj[:rows]) and torch.equal(o_r, out[:rows]), f"m{cap} rows={rows}"
        _close(proj, x, _exact(in8, in_s), f"attn_projection_w8 m{cap}")
        _close(out, gated, _exact(o8, o_s), f"attn_o_w8 m{cap}")
        return
    ref_p, ref_o = MP("qwen4moe_attn_projection_m4096"), MP("qwen4moe_attn_o_m4096")
    for rows in (65, 600):
        for fp8_rows in (0, 1):
            proj, out, gated = run(rows, fp8_rows)
            p_bf, o_bf_out, _ = run(rows, programs=(ref_p, ref_o), bf16=True)
            tol = 4e-2 if fp8_rows else 1e-2
            _close(proj, x[:rows], _exact(in8, in_s),
                   f"attn_projection_w8 prefill rows={rows} fp8_rows={fp8_rows}", tol)
            _close(out, gated, _exact(o8, o_s), f"attn_o_w8 prefill rows={rows} fp8_rows={fp8_rows}", tol)
            _cmp(proj, p_bf, True, f"attn_projection_w8 vs BF16 rows={rows} fp8_rows={fp8_rows}")
            _cmp(out, o_bf_out, True, f"attn_o_w8 vs BF16 rows={rows} fp8_rows={fp8_rows}")


@pytest.mark.parametrize("rows", [1, 16, 37, 64, 65, 128])
def test_qwen4moe_head_fp8_spans(rows):
    """The Qwen4 MoE E4M3 head (64-row program) run in 64-row spans, as the engine does for up to
    128 decode rows: every row bitwise the row alone, close to the exact product."""
    g = _moe()
    h, vocab = g.hidden, g.vocab
    program = MP("qwen4moe_head_fp8")
    assert program.geometry["max_rows"] == 64 and (h, vocab) == (2048, 248320)
    gen = torch.Generator(device="cuda").manual_seed(1000 + rows)
    w8 = (torch.randn((vocab, h), generator=gen, device="cuda") * 0.6).to(torch.float8_e4m3fn)
    scale = (torch.rand((vocab, h // 128), generator=gen, device="cuda") + 0.5) * 0.02
    x = torch.randn((rows, h), generator=gen, device="cuda").bfloat16()
    spans = torch.empty((rows, vocab), dtype=torch.float32, device="cuda")
    for first in range(0, rows, 64):
        n = min(64, rows - first)
        program.launch(x[first:first + n], w8, scale, spans[first:first + n], scalars=(n,))
    alone = torch.empty_like(spans)
    for r in range(rows):
        program.launch(x[r:r + 1], w8, scale, alone[r:r + 1], scalars=(1,))
    torch.cuda.synchronize()
    assert torch.equal(spans, alone), "a row's logits depend on its span"
    err = peak = 0.0
    for first in range(0, vocab, 32768):
        w = w8[first:first + 32768].double() * scale[first:first + 32768].double().repeat_interleave(128, 1)
        ref = x.double() @ w.t()
        err = max(err, (spans[:, first:first + 32768].double() - ref).abs().max().item())
        peak = max(peak, ref.abs().max().item())
    print(f"qwen4moe head spans rows={rows}: max rel err {err / peak:.3e}")
    assert err / peak < 1e-4
