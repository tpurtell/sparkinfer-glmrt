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
from b12x._lib import aot_target, compile_pool, compiler
from b12x._lib.compile_pool import _initialize_worker
from tests._lib.offline_state import _TORCH_CUDA_NAMES, restored_offline_state

os.environ.pop("CUDA_VISIBLE_DEVICES", None)
def state():
    return dict(
        torch_cuda={name: getattr(torch.cuda, name) for name in _TORCH_CUDA_NAMES},
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES", "<absent>"),
        offline_ordinal=compiler._OFFLINE_COMPILE_DEVICE_ORDINAL,
        offline_no_jit=compiler._OFFLINE_CUTE_NO_JIT,
        call_cute_compile=compiler._call_cute_compile,
        device_uuid_keys=dict(compiler._DEVICE_UUID_KEYS),
        cache_contexts=dict(compiler._DEVICE_COMPILE_CACHE_CONTEXTS),
        active_target=aot_target._ACTIVE_TARGET,
        runtime_libraries=aot_target._RUNTIME_LIBRARIES,
        dsl_arch=CuTeDSL._get_dsl().envar.arch,
        device_attribute=cuda_helpers.get_device_attribute,
        triton_listener=knobs.compilation.listener,
        triton_driver=driver._active,
        worker_triton_compiles=compile_pool._WORKER_TRITON_COMPILES,
        threads=torch.get_num_threads(),
    )
before = state()
with restored_offline_state():
    _initialize_worker(0, (12, 0), "offline-state", "offline-state", 188, 101376, 102400,
                       multiprocessing.Array("i", [0, 0]))
    during = state()
    assert aot_target.is_offline() and torch.cuda.is_available()
    # The setup changes every scalar piece and all 14 Torch CUDA entrypoints.
    unchanged = [key for key in before if key not in ("torch_cuda", "cache_contexts",
                 "worker_triton_compiles") and during[key] == before[key]]
    assert not unchanged, unchanged
    kept = [n for n in _TORCH_CUDA_NAMES if during["torch_cuda"][n] is before["torch_cuda"][n]]
    assert not kept, kept
    assert during["runtime_libraries"] and during["active_target"] is not None
    # Setup alone leaves these two as they were; change them here so their
    # restore is exercised too instead of passing trivially.
    compiler._DEVICE_COMPILE_CACHE_CONTEXTS[("probe", 0)] = ("offline-state",)
    compile_pool._WORKER_TRITON_COMPILES += 1
after = state()
assert not aot_target.is_offline()
changed = sorted(key for key in before if after[key] != before[key])
assert not changed, changed
assert all(after["torch_cuda"][n] is before["torch_cuda"][n] for n in _TORCH_CUDA_NAMES)
assert not torch.cuda.is_initialized()
print("OK")
"""
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True,
                            timeout=600)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    assert "OK" in result.stdout
