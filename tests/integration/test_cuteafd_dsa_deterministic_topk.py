"""DSA index top-k determinism (tiled radix select): at equal scores the lower logical index
wins, and the selection is emitted in ascending logical order with -1 padding last, whatever
the atomic arrival order. Index keys come from a few shared vectors, so whole groups of
tokens score exactly alike and the top-k boundary falls inside a tied group (with few groups
the tied candidates overflow the select's buffer and take the exact fallback)."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from ..conftest import require_b12x
from .test_cuteafd_dsv4_indexer_aot import HIGH_PAGE, PAGE_BYTES, _aot, _query

KEY_DIM = 128


def _mock_cuda_identity(monkeypatch, *, cc_minor: int, sm_count: int):
    """Mock SM12x CUDA identity so route/scratch contracts run offline without a GPU."""
    from b12x.preparation import DetectedDevice, DeviceIdentity
    import b12x.preparation as prep

    props = SimpleNamespace(
        major=12,
        minor=int(cc_minor),
        multi_processor_count=int(sm_count),
        name=f"Synthetic SM12{cc_minor}",
        uuid=f"GPU-synthetic-sm12{cc_minor}-{sm_count}",
        shared_memory_per_block_optin=228 * 1024,
        shared_memory_per_multiprocessor=228 * 1024,
    )
    detected = DetectedDevice(
        ordinal=0,
        identity=DeviceIdentity(
            vendor="nvidia",
            compute_capability=(12, int(cc_minor)),
            sm_count=int(sm_count),
            product_name=props.name,
        ),
        uuid=props.uuid,
        max_shared_memory_per_block=props.shared_memory_per_block_optin,
        max_shared_memory_per_multiprocessor=props.shared_memory_per_multiprocessor,
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *_: props)
    monkeypatch.setattr(prep, "detect_device", lambda *_: detected)


def test_resolve_topk_route_contract(monkeypatch):
    """CPU contract: deterministic decode forces paged_tiled; prefill stays auto."""
    from b12x.integration.cuteafd.dsv4_indexer import _resolve_topk_route

    monkeypatch.delenv("B12X_DSA_TOPK_DETERMINISTIC", raising=False)
    assert _resolve_topk_route("decode") == "paged_tiled"
    assert _resolve_topk_route("prefill") == "auto"
    assert _resolve_topk_route("decode", scored_logical=True) == "paged_tiled"

    monkeypatch.setenv("B12X_DSA_TOPK_DETERMINISTIC", "1")
    assert _resolve_topk_route("decode") == "paged_tiled"
    assert _resolve_topk_route("prefill") == "auto"

    monkeypatch.setenv("B12X_DSA_TOPK_DETERMINISTIC", "0")
    assert _resolve_topk_route("decode") == "auto"
    assert _resolve_topk_route("prefill") == "auto"
    # Context-split scored_logical always requires deterministic paged_tiled.
    assert _resolve_topk_route("decode", scored_logical=True) == "paged_tiled"


@pytest.mark.parametrize("cc_minor,sm_count", [(0, 188), (1, 48)])
@pytest.mark.parametrize("family", ["flash", "pro", "glm", "glmf"])
@pytest.mark.parametrize("rows", [1, 4, 8, 16, 64, 128])
def test_small_row_decode_routes_to_deterministic_paged_tiled_cpu(
    monkeypatch, cc_minor, sm_count, family, rows
):
    """Offline CPU contract: deterministic decode refuses paged_fused for every row bucket,
    keeps m64/m128 keys untouched, and matches scratch bytes across all families."""
    from b12x.integration.cuteafd import FLASH, PRO, GLM53, GLM53_FLASH
    from b12x.integration.cuteafd import dsv4_indexer, glm_indexer
    from b12x.integration.cuteafd.glmf import _PoolTopK

    _mock_cuda_identity(monkeypatch, cc_minor=cc_minor, sm_count=sm_count)
    g = {
        "flash": FLASH,
        "pro": PRO,
        "glm": GLM53,
        "glmf": _PoolTopK(
            GLM53_FLASH.index_topk // GLM53_FLASH.index_kpool, GLM53_FLASH.index_heads
        ),
    }[family]
    heads = 64 if family in ("flash", "pro") else g.index_heads
    max_pages = 300

    # Default deterministic mode (unset and explicit "1").
    for env_val in (None, "1"):
        if env_val is None:
            monkeypatch.delenv("B12X_DSA_TOPK_DETERMINISTIC", raising=False)
        else:
            monkeypatch.setenv("B12X_DSA_TOPK_DETERMINISTIC", env_val)

        launch = dsv4_indexer._TopK(g, rows, max_pages, "decode", heads=heads)
        assert launch.route == "paged_tiled"
        assert launch.deterministic is True
        assert launch.runtime_tiled is (rows < 64)
        assert launch.runtime_sm_count is (rows < 64)
        assert "arrival-order" not in launch.key()

        if family in ("flash", "pro"):
            assert dsv4_indexer.index_topk_route(g, max_rows=rows, max_pages=max_pages, mode="decode") == "paged_tiled"
            assert dsv4_indexer.index_topk_scratch_bytes(g, max_rows=rows, max_pages=max_pages, mode="decode") == int(launch.layout.nbytes)
        else:
            assert glm_indexer.glm_index_topk_scratch_bytes(g, max_rows=rows, max_pages=max_pages, mode="decode") == int(launch.layout.nbytes)

        # Shipped m64/m128 decode layout & key must match route="auto" verbatim (zero drift).
        if rows >= 64:
            auto_layout = dsv4_indexer._prepared_layout(g, rows, max_pages, "decode", heads, route="auto")
            assert launch.layout == auto_layout

    # Explicit A/B opt-out (B12X_DSA_TOPK_DETERMINISTIC=0): small-row decode reaches paged_fused.
    monkeypatch.setenv("B12X_DSA_TOPK_DETERMINISTIC", "0")
    fused_expected = (rows <= 6) if family == "pro" else (rows <= 16)
    ab_launch = dsv4_indexer._TopK(g, rows, max_pages, "decode", heads=heads)
    assert ab_launch.deterministic is False
    assert ab_launch.route == ("paged_fused" if fused_expected else "paged_tiled")
    assert "arrival-order" in ab_launch.key()
    if family in ("flash", "pro"):
        assert dsv4_indexer.index_topk_route(g, max_rows=rows, max_pages=max_pages, mode="decode") == ab_launch.route
        assert dsv4_indexer.index_topk_scratch_bytes(g, max_rows=rows, max_pages=max_pages, mode="decode") == int(ab_launch.layout.nbytes)
    else:
        assert glm_indexer.glm_index_topk_scratch_bytes(g, max_rows=rows, max_pages=max_pages, mode="decode") == int(ab_launch.layout.nbytes)


@pytest.mark.parametrize("family", ["dsv4", "glm", "glmf", "kimi"])
def test_deterministic_export_refuses_paged_fused_fail_closed(monkeypatch, family):
    """Offline CPU fail-closed contract: deterministic CuteAFD exports and helpers must
    raise RuntimeError if paged_fused ever leaks through route planning or _TopK."""
    from b12x.integration.cuteafd import FLASH, GLM53, GLM53_FLASH, dsv4_indexer, glm_indexer
    from b12x.integration.cuteafd.glmf import compile_glmf_index_topk_aot
    from b12x.integration.cuteafd.kimi_dsa import compile_kimi_index_topk_aot

    monkeypatch.delenv("B12X_DSA_TOPK_DETERMINISTIC", raising=False)

    # 1. Poisoned _prepared_layout returning paged_fused must fail closed inside _TopK & helpers.
    poisoned_layout = SimpleNamespace(
        route="paged_fused",
        nbytes=4096,
        supertile_tokens=4096,
        prefill_block_k=512,
        fused_ctas_per_group=16,
        fused_merge_threshold=0,
        stream_scorer_ctas=16,
        max_chunks=1,
    )
    with monkeypatch.context() as patch:
        patch.setattr(dsv4_indexer, "_prepared_layout", lambda *_, **__: poisoned_layout)
        with pytest.raises(RuntimeError, match="paged_fused"):
            dsv4_indexer._TopK(FLASH, 4, 300, "decode")
        with pytest.raises(RuntimeError, match="paged_fused"):
            dsv4_indexer.index_topk_route(FLASH, max_rows=4, max_pages=300, mode="decode")
        with pytest.raises(RuntimeError, match="paged_fused"):
            dsv4_indexer.index_topk_scratch_bytes(FLASH, max_rows=4, max_pages=300, mode="decode")
        with pytest.raises(RuntimeError, match="paged_fused"):
            glm_indexer.glm_index_topk_scratch_bytes(GLM53, max_rows=4, max_pages=300, mode="decode")

    # 2. Poisoned _TopK returning a paged_fused launch must fail closed at the AOT compile boundary.
    poisoned_launch = SimpleNamespace(
        topk=512,
        route="paged_fused",
        supertile=4096,
        runtime_sm_count=True,
        layout=SimpleNamespace(nbytes=64, fused_ctas_per_group=16),
        key=lambda: (),
    )
    monkeypatch.setattr(dsv4_indexer, "_TopK", lambda *_, **__: poisoned_launch)
    with pytest.raises(RuntimeError, match="paged_fused"):
        if family == "dsv4":
            dsv4_indexer.compile_dsv4_index_topk_aot(FLASH, max_rows=4, max_pages=300, mode="decode")
        elif family == "glm":
            glm_indexer.compile_glm_index_topk_aot(GLM53, max_rows=4, max_pages=300, mode="decode")
        elif family == "glmf":
            compile_glmf_index_topk_aot(GLM53_FLASH, max_rows=4, max_pages=300, mode="decode")
        else:
            compile_kimi_index_topk_aot(max_rows=4, max_pages=300, mode="decode")


@pytest.fixture(scope="module")
def programs():
    require_b12x()
    from b12x.integration.cuteafd import FLASH, PRO, exportable_compilation
    from b12x.integration.cuteafd._common import GLM53
    from b12x.integration.cuteafd.dsv4_indexer import compile_dsv4_index_topk_aot as dsv4
    from b12x.integration.cuteafd.glm_indexer import compile_glm_index_topk_aot as glm

    with exportable_compilation():
        return {
            "flash_prefill": (dsv4(FLASH, max_rows=64, max_pages=1100, mode="prefill"), 64),
            "flash_decode": (dsv4(FLASH, max_rows=64, max_pages=1100, mode="decode"), 64),
            "pro_prefill": (dsv4(PRO, max_rows=64, max_pages=1100, mode="prefill"), 64),
            "glm_prefill": (glm(GLM53, max_rows=64, max_pages=1100, mode="prefill"), 32),
            "glm_decode": (glm(GLM53, max_rows=64, max_pages=1100, mode="decode"), 32),
        }


def _grouped_cache(pages: torch.Tensor, groups: int, gen: torch.Generator, pool_pages: int, device):
    """Index keys drawn from `groups` vectors: every token of a group scores the same."""
    from b12x.attention.dsa_indexer.reference import pack_index_k_cache_reference

    basis = torch.randn((groups, KEY_DIM), generator=gen) * (torch.rand((groups, 1), generator=gen) * 2 + 0.25)
    group = torch.randint(0, groups, (pages.numel() * 64,), generator=gen)
    cache = torch.zeros((pool_pages, PAGE_BYTES), dtype=torch.uint8, device=device)
    cache[pages.long().to(device)] = pack_index_k_cache_reference(basis[group].to(device))
    return cache, group


def _check_row(actual, scores, group, pages, n, topk):
    """`actual` (physical slots) against the top-k by (group score desc, logical index asc) in
    logical order with -1 last. Returns False when another group scores within rounding of the
    boundary group (the kernel's order between those groups may differ from the reference's),
    after checking order and padding only."""
    col = {int(p): c for c, p in enumerate(pages.tolist())}
    logical = [col[s // 64] * 64 + s % 64 if s >= 0 else -1 for s in actual.tolist()]
    valid = [x for x in logical if x >= 0]
    assert logical[: len(valid)] == valid and all(x == -1 for x in logical[len(valid):]), "padding not last"
    assert valid == sorted(valid) and len(set(valid)) == len(valid), "not in ascending logical order"
    assert len(valid) == min(n, topk)
    if n <= topk:
        assert valid == list(range(n))
        return True
    key = scores[group[:n]]
    order = sorted(range(n), key=lambda i: (-float(key[i]), i))
    boundary = float(key[order[topk - 1]])
    present = set(group[:n].tolist())
    close = [g for g in present if abs(float(scores[g]) - boundary) <= 1e-4 * max(1.0, abs(boundary))]
    if len(close) > 1:
        return False
    assert valid == sorted(order[:topk]), "selection differs from the (score, index) top-k"
    return True


@pytest.mark.parametrize(("key", "groups", "rows", "width", "mode"), [
    ("flash_prefill", 7, 9, 1100, "prefill"), ("flash_prefill", 200, 9, 1100, "prefill"),
    ("flash_prefill", 40, 5, 9, "prefill"),
    ("flash_decode", 7, 6, 1100, "decode"), ("flash_decode", 300, 6, 600, "decode"),
    ("pro_prefill", 11, 5, 1100, "prefill"),
    ("glm_prefill", 9, 5, 1100, "prefill"), ("glm_prefill", 500, 5, 700, "prefill"),
    ("glm_decode", 9, 5, 1100, "decode"),
])
def test_ties_resolve_by_index_and_emit_in_order(programs, key, groups, rows, width, mode):
    from b12x.attention.dsa_indexer.reference import paged_decode_logits_reference

    program, heads = programs[key]
    topk = program.geometry["topk"]
    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(groups * 1000 + rows + width)
    pages = (torch.randperm(2 * width, generator=gen)[:width] + HIGH_PAGE).to(torch.int32)
    cache, group = _grouped_cache(pages, groups, gen, HIGH_PAGE + 2 * width + 1, device)
    lengths = torch.randint(width * 64 // 2, width * 64 + 1, (rows,), generator=gen, dtype=torch.int32)
    lengths[0] = min(topk // 2, width * 64)  # fewer visible rows than topk: -1 padding
    q, _ = _query(rows, gen, device)
    q = q[:, :heads].contiguous()
    w = (torch.randn((rows, heads), generator=gen) * 0.02).bfloat16().float().to(device)
    table = pages[None, :].expand(rows, width).contiguous().to(device)
    logits = paged_decode_logits_reference(
        q_fp8=q, weights=w, index_k_cache=cache, real_page_table=table,
        query_row_to_batch=torch.arange(rows, device=device, dtype=torch.int32),
        seqlens_per_query=torch.full((rows,), width * 64, dtype=torch.int32, device=device)).cpu()
    first_of = {}
    for i, g in enumerate(group.tolist()):
        first_of.setdefault(g, i)
    scores = [torch.tensor([float(logits[row, first_of[g]]) if g in first_of else -1e30 for g in range(groups)])
              for row in range(rows)]
    pointer, stride = (pages.to(device), 0) if mode == "prefill" else (table, width)
    lengths = lengths.to(device)
    first = _aot(program, q, w, cache, pointer, lengths, width, stride).cpu()
    second = _aot(program, q, w, cache, pointer, lengths, width, stride).cpu()
    assert torch.equal(first, second), "the top-k differs between two identical launches"
    checked = sum(_check_row(first[row], scores[row], group, pages, int(lengths[row]), topk) for row in range(rows))
    assert checked >= rows // 2, f"only {checked} of {rows} rows had an unambiguous boundary group"


def _massive_pivot_tie_fixture(
    *,
    rows: int,
    heads: int,
    topk: int,
    width_pages: int,
    seed: int,
    device: torch.device,
):
    """Adversarial big-PID fixture with >= 4096 exact pivot ties per row.

    - Physical page IDs start above ``HIGH_PAGE`` (``pid * 8448 > 2^31``) and are
      permuted so physical slot order disagrees with logical index order.
    - Three sharply separated basis vectors (high / pivot / low) ensure exact
      score equality across >= 4096 pivot-tied tokens while keeping non-tied
      high/low groups unambiguously separated from the pivot.
    - Row 0 has ``length < topk`` to exercise ``-1`` padding placement.
    """
    from b12x.attention.dsa_indexer.reference import pack_index_k_cache_reference

    gen = torch.Generator(device="cpu").manual_seed(seed)
    total_tokens = width_pages * 64
    assert total_tokens >= max(8192, topk + 4096)

    # Distinct unit-scaled positive vectors so positive q & weights give well-separated scores:
    # high (3.0) >> pivot (1.0) >> low (0.125), with exact byte-identical FP8/scale packing
    # for every token in the same group.
    basis = torch.zeros((3, KEY_DIM), dtype=torch.float32)
    basis[0, :32] = 3.0    # strictly above pivot
    basis[1, :32] = 1.0    # massive exact pivot tie group (>= 4096 tokens)
    basis[2, :32] = 0.125  # strictly below pivot

    high_count = topk // 3
    pivot_count = 5120  # >= 4096 exact ties at the pivot boundary
    assert high_count < topk < high_count + pivot_count <= total_tokens

    # Scatter high, pivot, and low tokens across early and late pages so CTA
    # arrival order and physical page order both disagree with logical order.
    perm = torch.randperm(total_tokens, generator=gen)
    group = torch.full((total_tokens,), 2, dtype=torch.long)
    group[perm[:high_count]] = 0
    group[perm[high_count : high_count + pivot_count]] = 1

    # Shuffled high physical pages past the 2^31 byte boundary (Int64 big-PID rule).
    pages = (torch.randperm(width_pages + 64, generator=gen)[:width_pages] + HIGH_PAGE).to(torch.int32)
    cache = torch.zeros((HIGH_PAGE + width_pages + 65, PAGE_BYTES), dtype=torch.uint8, device=device)
    cache[pages.long().to(device)] = pack_index_k_cache_reference(basis[group].to(device))

    # Positive FP8 queries & positive weights guarantee score(0) > score(1) > score(2)
    # with zero ambiguity and identical exact score within each group.
    q = torch.full((rows, heads, KEY_DIM), 1.0, dtype=torch.float32).to(torch.float8_e4m3fn).to(device).contiguous()
    w = (torch.rand((rows, heads), generator=gen) * 0.05 + 0.05).bfloat16().float().to(device).contiguous()

    # Different per-row page permutations & lengths (row 0 exercises < topk padding).
    table_rows = []
    for r in range(rows):
        if r == 0:
            table_rows.append(pages)
        else:
            table_rows.append(pages.roll(shifts=r * 7))
    table = torch.stack(table_rows, dim=0).contiguous().to(device)
    lengths = torch.full((rows,), total_tokens, dtype=torch.int32)
    lengths[0] = min(topk // 2 + 13, total_tokens)
    if rows > 1:
        lengths[-1] = total_tokens - 17  # non-page-multiple tail
    lengths_dev = lengths.to(device)

    # Exact PyTorch oracle: for each row, map rolled pages back to their group label
    # (token `t` in page `p` belongs to `group[orig_col(p)*64 + t%64]`), rank by
    # (-exact_group_rank, logical_index), keep topk, emit in ascending logical order,
    # map to physical slots, pad with -1 last.
    orig_col = {int(p): c for c, p in enumerate(pages.tolist())}
    expected = torch.full((rows, topk), -1, dtype=torch.int32)
    for r in range(rows):
        n = int(lengths[r])
        row_pages = table_rows[r].tolist()
        if n <= topk:
            chosen_logical = list(range(n))
        else:
            row_groups = [
                int(group[orig_col[row_pages[i // 64]] * 64 + (i % 64)])
                for i in range(n)
            ]
            # group 0 > group 1 > group 2; ties break strictly by lower logical index.
            order = sorted(range(n), key=lambda i: (row_groups[i], i))
            chosen_logical = sorted(order[:topk])
        for slot, logical_idx in enumerate(chosen_logical):
            expected[r, slot] = row_pages[logical_idx // 64] * 64 + (logical_idx % 64)

    return cache, table, lengths_dev, q, w, expected


@pytest.fixture(scope="module")
def small_row_decode_programs():
    require_b12x()
    from b12x.integration.cuteafd import FLASH, GLM53, GLM53_FLASH, exportable_compilation
    from b12x.integration.cuteafd.dsv4_indexer import compile_dsv4_index_topk_aot as dsv4
    from b12x.integration.cuteafd.glm_indexer import compile_glm_index_topk_aot as glm
    from b12x.integration.cuteafd.glmf import compile_glmf_index_topk_aot as glmf

    with exportable_compilation():
        return {
            "flash_m4": (dsv4(FLASH, max_rows=4, max_pages=160, mode="decode"), 64, 4, 512),
            "flash_m16": (dsv4(FLASH, max_rows=16, max_pages=160, mode="decode"), 64, 16, 512),
            "glmf_m4": (glmf(GLM53_FLASH, max_rows=4, max_pages=160, mode="decode"), 32, 4, 512),
            "glmf_m16": (glmf(GLM53_FLASH, max_rows=16, max_pages=160, mode="decode"), 32, 16, 512),
            "glm_m4": (glm(GLM53, max_rows=4, max_pages=160, mode="decode"), 32, 4, 2048),
            "glm_m16": (glm(GLM53, max_rows=16, max_pages=160, mode="decode"), 32, 16, 2048),
        }


@pytest.mark.parametrize("key", ["flash_m4", "flash_m16", "glmf_m4", "glmf_m16", "glm_m4", "glm_m16"])
def test_small_row_decode_massive_pivot_ties_deterministic_and_oracle(small_row_decode_programs, key):
    """Adversarial GPU proof for max_rows <= 16 (topk=512 and topk=2048):
    >= 4096 exact pivot ties + big-PID pages past 2^31 bytes.
    Requires 100% bitwise identity across 10x eager launches + 10x CUDA graph replays
    AND exact lower-logical-index PyTorch oracle match for every row."""
    program, heads, max_rows, topk = small_row_decode_programs[key]
    assert program.geometry["route"] == "paged_tiled"
    assert program.geometry["runtime_sm_count"] is True
    assert program.geometry["topk"] == topk

    device = torch.device("cuda")
    width_pages = 128  # 8192 tokens (>= 4096 exact pivot ties)
    cache, table, lengths, q, w, expected = _massive_pivot_tie_fixture(
        rows=max_rows, heads=heads, topk=topk, width_pages=width_pages,
        seed=5640 + max_rows * 17 + topk, device=device,
    )
    scratch = torch.zeros((program.scratch_bytes(max_rows)["scratch"],), dtype=torch.uint8, device=device)

    # 10x eager launches: must all be bitwise identical and match the exact oracle.
    first = _aot(program, q, w, cache, table, lengths, width_pages, width_pages, scratch=scratch).cpu()
    assert torch.equal(first, expected), f"{key}: eager output differs from exact lower-index PyTorch oracle"
    for rep in range(9):
        again = _aot(program, q, w, cache, table, lengths, width_pages, width_pages, scratch=scratch).cpu()
        assert torch.equal(again, first), f"{key}: eager repeat {rep + 2} drifted bitwise"

    # 10x CUDA graph replays (output poisoned to -7 before every replay).
    out = torch.full((max_rows, topk), -7, dtype=torch.int32, device=device)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        program.launch(q, w, cache, table, lengths, out, scratch,
                       scalars=(max_rows, width_pages, width_pages))
    torch.cuda.current_stream().wait_stream(stream)
    for rep in range(10):
        out.fill_(-7)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out.cpu(), expected), f"{key}: CUDA graph replay {rep + 1} drifted from oracle"

    # Sub-capacity live row counts reuse the same compiled program deterministically.
    sub_rows = 1 if max_rows == 4 else 7
    sub_out = _aot(
        program, q[:sub_rows].contiguous(), w[:sub_rows].contiguous(), cache,
        table[:sub_rows].contiguous(), lengths[:sub_rows].contiguous(),
        width_pages, width_pages, scratch=scratch,
    ).cpu()
    assert torch.equal(sub_out, expected[:sub_rows]), f"{key}: sub-capacity rows={sub_rows} drifted from oracle"


@pytest.mark.parametrize(("family", "rows", "topk"), [
    ("flash", 16, 512),
    ("glm", 4, 2048),
])
def test_arrival_order_paged_fused_breaks_deterministic_tie_contract(monkeypatch, family, rows, topk):
    """Pre-fix / A/B proof: explicit B12X_DSA_TOPK_DETERMINISTIC=0 selects paged_fused,
    whose arrival-order tie fill & placement fails the exact lower-logical-index oracle."""
    require_b12x()
    from b12x.integration.cuteafd import FLASH, GLM53, exportable_compilation
    from b12x.integration.cuteafd.dsv4_indexer import compile_dsv4_index_topk_aot as dsv4
    from b12x.integration.cuteafd.glm_indexer import compile_glm_index_topk_aot as glm

    monkeypatch.setenv("B12X_DSA_TOPK_DETERMINISTIC", "0")
    with exportable_compilation():
        if family == "flash":
            program = dsv4(FLASH, max_rows=rows, max_pages=160, mode="decode")
            heads = 64
        else:
            program = glm(GLM53, max_rows=rows, max_pages=160, mode="decode")
            heads = 32
    assert program.geometry["route"] == "paged_fused"

    device = torch.device("cuda")
    width_pages = 128
    cache, table, lengths, q, w, expected = _massive_pivot_tie_fixture(
        rows=rows, heads=heads, topk=topk, width_pages=width_pages,
        seed=5640 + rows * 17 + topk, device=device,
    )
    scratch = torch.zeros((program.scratch_bytes(rows)["scratch"],), dtype=torch.uint8, device=device)
    outputs = [
        _aot(program, q, w, cache, table, lengths, width_pages, width_pages, scratch=scratch).cpu()
        for _ in range(10)
    ]
    # Arrival-order paged_fused does not break ties by lower logical index or emit
    # in canonical ascending logical order (and may even vary across launches).
    raw_disagrees = any(not torch.equal(out, expected) for out in outputs)
    set_disagrees = any(
        not torch.equal(torch.sort(out, dim=1).values, torch.sort(expected, dim=1).values)
        for out in outputs
    )
    assert raw_disagrees and set_disagrees, (
        f"{family} m{rows}: expected arrival-order paged_fused to diverge from lower-index tie set"
    )
