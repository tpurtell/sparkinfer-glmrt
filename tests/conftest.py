"""Shared fixtures/helpers for flashinfer.experimental tests.

Keep this module importable without torch: the isolation/arch lint tests run
in a stdlib-only CI job (with --confcutdir to skip the repo-root conftest).
"""

from __future__ import annotations

import importlib.util
import os
import sys

import pytest

def require_env(name: str) -> str:
    """Value of an optional input variable; skip (naming it) when it is unset.

    Only the variable is checked. A path it points at that turns out to be
    missing or incomplete is a real failure and is left to raise.
    """
    value = os.environ.get(name)
    if not value:
        pytest.skip(f"environment variable {name} is not set", allow_module_level=True)
    return value


def require_module(name: str) -> None:
    """Skip when the optional top-level package ``name`` is not installed.

    Uses ``find_spec`` on the package itself, so a missing submodule or an
    import error inside an installed package still fails the test.
    """
    if importlib.util.find_spec(name.split(".")[0]) is None:
        pytest.skip(f"optional module {name.split('.')[0]!r} is not installed", allow_module_level=True)


def require_mount(root) -> None:
    """Skip when the optional directory ``root`` itself is absent.

    Files expected inside a mounted root are required: reading one that is
    missing raises FileNotFoundError and fails the test.
    """
    if not os.path.isdir(root):
        pytest.skip(f"{root} is not mounted", allow_module_level=True)


def pytest_collection_modifyitems(config, items):
    marked = [item for item in items if item.get_closest_marker("requires_sm120") is not None]
    if not marked:
        return
    try:
        import torch
    except ImportError:
        return
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(torch.device("cuda")) == (12, 0):
        return
    for item in marked:
        marker = item.get_closest_marker("requires_sm120")
        reason = marker.kwargs.get("reason", "this program or launch grid does not ship on SM121")
        item.add_marker(pytest.mark.skip(reason=f"SM120 only: {reason}"))


def require_b12x():
    """Skip unless running on a consumer-Blackwell (SM120/SM121) GPU.

    Usable inside a test or at module level (skips the whole module).
    """
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for experimental b12x tests", allow_module_level=True)
    major, minor = torch.cuda.get_device_capability(torch.device("cuda"))
    if major != 12 or minor not in (0, 1):
        pytest.skip(f"SM12x (SM120/SM121) GPU required, found sm_{major}{minor}", allow_module_level=True)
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


@pytest.fixture(scope="module", autouse=True)
def _no_offline_target_leak(request):
    """Fail the module that leaves this process in offline AOT mode.

    ``describe_target`` is one-way: it also loads runtime libraries and builds
    compiler state that restoring Python globals cannot undo. Run offline AOT
    work in a spawned process (``tests._lib.offline_child`` or a subprocess),
    or every later GPU test hits its fail-closed CUDA stand-ins instead of
    skipping.
    """
    yield
    aot_target = sys.modules.get("b12x._lib.aot_target")
    if aot_target is not None and aot_target.is_offline():
        pytest.fail(
            f"{request.module.__name__} left an offline AOT target active; "
            "run offline AOT work in a spawned process (tests._lib.offline_child)",
            pytrace=False,
        )
