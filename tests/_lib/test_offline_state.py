"""restored_offline_state undoes an in-process offline AOT target (#593)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("cutlass")
pytest.importorskip("triton")

ROOT = Path(__file__).resolve().parents[2]


def test_restored_offline_state_undoes_initialize_worker():
    # A child process: if the restore regressed, the leak must not reach this session.
    code = """
import multiprocessing, os
import torch
from cutlass.base_dsl.runtime import cuda as cuda_helpers
from cutlass.cutlass_dsl import CuTeDSL
from triton import knobs
from triton.runtime import driver
from b12x._lib import aot_target, compiler
from b12x._lib.compile_pool import _initialize_worker
from tests._lib.offline_state import restored_offline_state

os.environ.pop("CUDA_VISIBLE_DEVICES", None)
def state():
    return (torch.cuda.is_available, torch.cuda._lazy_init, torch.cuda.get_device_properties,
            compiler._OFFLINE_COMPILE_DEVICE_ORDINAL, compiler._OFFLINE_CUTE_NO_JIT, compiler._call_cute_compile,
            dict(compiler._DEVICE_UUID_KEYS), CuTeDSL._get_dsl().envar.arch, cuda_helpers.get_device_attribute,
            knobs.compilation.listener, driver._active, torch.get_num_threads(),
            "CUDA_VISIBLE_DEVICES" in os.environ)
before = state()
with restored_offline_state():
    _initialize_worker(0, (12, 0), "offline-state", "offline-state", 188, 101376, 102400,
                       multiprocessing.Array("i", [0, 0]))
    assert aot_target.is_offline() and torch.cuda.is_available()
    assert compiler._OFFLINE_CUTE_NO_JIT and os.environ["CUDA_VISIBLE_DEVICES"] == ""
assert not aot_target.is_offline()
after = state()
assert after == before, [i for i, (a, b) in enumerate(zip(before, after)) if a != b]
assert not torch.cuda.is_initialized()
"""
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True,
                            timeout=600)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
