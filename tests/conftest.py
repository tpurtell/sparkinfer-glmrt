"""Shared fixtures/helpers for flashinfer.experimental tests.

Keep this module importable without torch: the isolation/arch lint tests run
in a stdlib-only CI job (with --confcutdir to skip the repo-root conftest).
"""

from __future__ import annotations

import os
import re

import pytest

# Inputs the suite may use but our containers do not always provide. A test
# that reaches for one of these and finds it missing is skipped with the name
# of what is missing, so an absent checkpoint or vendor tree reads as a skip
# and not as a regression. Anything not named here still fails.
_OPTIONAL_MODULES = ("transformers", "sglang", "vllm", "exllamav3_ext")
_OPTIONAL_ENV = re.compile(r"^(CUTEAFD|B12X)_[A-Z0-9_]+$")
_OPTIONAL_PATHS = ("/golden", "/workspace/cuteafd/")
_OPTIONAL_RUNTIME = ("io_uring PLE support is unavailable",)


def _missing_input(exc: BaseException) -> str | None:
    """Name the optional input ``exc`` reports as absent, or None."""
    if isinstance(exc, ModuleNotFoundError):
        root = (exc.name or "").split(".")[0]
        return f"optional module {root!r} is not installed" if root in _OPTIONAL_MODULES else None
    if isinstance(exc, KeyError):
        key = exc.args[0] if exc.args else None
        if isinstance(key, str) and _OPTIONAL_ENV.match(key) and key not in os.environ:
            return f"environment variable {key} is not set"
        return None
    if isinstance(exc, FileNotFoundError):
        name = str(exc.filename or "")
        if any(name == root or name.startswith(root.rstrip("/") + "/") for root in _OPTIONAL_PATHS):
            return f"{name} is not mounted"
        return None
    if isinstance(exc, RuntimeError) and any(text in str(exc) for text in _OPTIONAL_RUNTIME):
        return str(exc).split(":")[0]
    return None


def _skip_missing_input(outcome) -> None:
    excinfo = outcome.excinfo
    if excinfo is None:
        return
    # A preparation wrapper may re-raise the original error as its cause.
    reason, exc = None, excinfo[1]
    for _ in range(6):
        if exc is None or reason is not None:
            break
        reason = _missing_input(exc)
        exc = exc.__cause__ or exc.__context__
    if reason is not None:
        outcome.force_exception(pytest.skip.Exception(reason, _use_item_location=True))


def pytest_collection_modifyitems(config, items):
    marked = [item for item in items if item.get_closest_marker("requires_sm120") is not None]
    if not marked:
        return
    try:
        import torch
    except ImportError:
        return
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) == (12, 0):
        return
    for item in marked:
        marker = item.get_closest_marker("requires_sm120")
        reason = marker.kwargs.get("reason", "this program or launch grid does not ship on SM121")
        item.add_marker(pytest.mark.skip(reason=f"SM120 only: {reason}"))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_setup(item):
    _skip_missing_input((yield))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    _skip_missing_input((yield))


def require_b12x():
    """Skip unless running on a consumer-Blackwell (SM120/SM121) GPU."""
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for experimental b12x tests")
    major, minor = torch.cuda.get_device_capability(torch.device("cuda"))
    if major != 12 or minor not in (0, 1):
        pytest.skip(f"SM12x (SM120/SM121) GPU required, found sm_{major}{minor}")
    return torch.device("cuda")


@pytest.fixture(autouse=True)
def _deterministic_seed():
    try:
        import torch
    except ImportError:
        yield
        return
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    yield
