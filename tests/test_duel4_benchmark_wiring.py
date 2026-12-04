"""CPU-only benchmark metadata/dispatch contracts (not numerical oracles)."""

from pathlib import Path
import sys

import pytest

pytest.importorskip("torch")
pytest.importorskip("cutlass")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))


def test_ernie_partial_context_pages():
    from bench_ernie55_mla_hca import PAGE, _covering_pages

    assert _covering_pages(2176, 256) == 9
    for page in (PAGE, 256):
        assert _covering_pages(3 * page, page) == 3
        assert _covering_pages(3 * page + 1, page) == 4


@pytest.mark.parametrize("family,kind,window", [
    ("muse", "full", 0),
    ("muse", "swa", 512),
    ("inkling2_small", "full", 0),
    ("inkling2_mini", "swa", 1024),
    ("qwen38_dense", "full", 0),
])
@pytest.mark.parametrize("arm", ["base", "split"])
@pytest.mark.parametrize("fmt", ["i8", "bf16"])
def test_duel4_consumer_uses_record_format(monkeypatch, family, kind, window, arm, fmt):
    # Only intercept the call boundary to check wiring. Native compilation
    # and numerical/sanitizer gates are separate.
    from duel4_gqa_swa_i8 import build_program
    from b12x.integration.cuteafd import _muse_attention, inkling2_attention, qwen_dense

    if family == "muse":
        module, method, keyword = _muse_attention, "compile_attention_aot", "kv_cache"
    elif family.startswith("inkling2"):
        module, method, keyword = inkling2_attention, "compile_inkling2_attention_aot", "kv_format"
    else:
        module, method, keyword = qwen_dense, "compile_qwen_dense_full_gqa_aot", "kv_format"
    monkeypatch.setattr(module, method, lambda *args, **kwargs: kwargs)
    assert build_program(family, kind, window, arm=arm, fmt=fmt)[keyword] == fmt


def test_duel4_unsupported_fixture_format_fails():
    from duel4_gqa_swa_i8 import build_program

    with pytest.raises(ValueError, match="unsupported benchmark KV format"):
        build_program("qwen38_dense", "full", 0, fmt="fp8")
