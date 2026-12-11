"""Undo an in-process offline AOT target when a test module is done with it.

``aot_target.describe_target`` (and ``compile_pool._initialize_worker``, which
calls it) is meant for a dedicated compiler process: it hides CUDA, swaps
Torch's CUDA entrypoints for fail-closed stand-ins, points CuTe and Triton at a
synthetic device and binds the compiler's cache identity, with no way back. A
test that sets it up inside the shared pytest process would leave every later
test in offline mode, so GPU tests raise "offline AOT compilation cannot
initialize CUDA" instead of skipping. ``restored_offline_state`` records every
piece of Python-visible process state the setup touches and puts it back on
exit. It cannot unload the runtime libraries the setup loads with RTLD_GLOBAL
or reverse compiler work done meanwhile, so tests that need an offline target
run it in a spawned child (tests/_lib/offline_child.py); this remains the guard
for anything that must touch the target in-process.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Iterator

import pytest

# Torch CUDA entrypoints that describe_target replaces.
_TORCH_CUDA_NAMES = (
    "is_available", "device_count", "current_device", "set_device", "device",
    "get_device_capability", "get_device_properties", "get_device_name",
    "current_stream", "default_stream", "is_current_stream_capturing",
    "synchronize", "init", "_lazy_init",
)


@contextmanager
def restored_offline_state() -> Iterator[None]:
    import torch
    from cutlass.base_dsl.runtime import cuda as cuda_helpers
    from cutlass.cutlass_dsl import CuTeDSL
    from triton import knobs
    from triton.runtime import driver

    from b12x._lib import aot_target, compile_pool, compiler

    dsl_envar = CuTeDSL._get_dsl().envar
    threads = torch.get_num_threads()
    with pytest.MonkeyPatch.context() as mp:
        for name in _TORCH_CUDA_NAMES:
            mp.setattr(torch.cuda, name, getattr(torch.cuda, name))
        # setitem records an absent variable, so undo deletes it again.
        mp.setitem(os.environ, "CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", ""))
        for name in ("_OFFLINE_COMPILE_DEVICE_ORDINAL", "_OFFLINE_CUTE_NO_JIT", "_call_cute_compile"):
            mp.setattr(compiler, name, getattr(compiler, name))
        for name in ("_DEVICE_UUID_KEYS", "_DEVICE_COMPILE_CACHE_CONTEXTS"):
            mp.setattr(compiler, name, dict(getattr(compiler, name)))
        mp.setattr(aot_target, "_ACTIVE_TARGET", aot_target._ACTIVE_TARGET)
        mp.setattr(aot_target, "_RUNTIME_LIBRARIES", aot_target._RUNTIME_LIBRARIES)
        mp.setattr(dsl_envar, "arch", dsl_envar.arch)
        mp.setattr(cuda_helpers, "get_device_attribute", cuda_helpers.get_device_attribute)
        mp.setattr(knobs.compilation, "listener", knobs.compilation.listener)
        mp.setattr(driver, "_active", driver._active)
        mp.setattr(compile_pool, "_WORKER_TRITON_COMPILES", compile_pool._WORKER_TRITON_COMPILES)
        try:
            yield
        finally:
            torch.set_num_threads(threads)
