"""A dedicated spawned process for in-process offline AOT work.

``describe_target`` and ``compile_pool._initialize_worker`` turn the calling
interpreter into an offline compiler: CUDA entry points become fail-closed
stand-ins and compiler memos, program caches and loaded runtime libraries
follow the synthetic target. Restoring Python globals afterwards cannot undo
all of that, so tests that need such a target run their work in one spawned
child per module and only exchange plain values with it. The persistent
on-disk caches are shared as usual.
"""
from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager


def _initialize_trellis_worker(sms: int, activity) -> None:
    from b12x._lib.compile_pool import _initialize_worker

    _initialize_worker(0, (12, 0), "trellis-export", "trellis-export", sms, 101376, 102400, activity)


def _describe_target(arch: str) -> None:
    from b12x._lib.aot_target import describe_target

    describe_target(arch)


@contextmanager
def offline_process(initializer, *initargs):
    """One spawned worker initialized as an offline compiler; yields its executor."""
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=context,
                             initializer=initializer, initargs=initargs) as pool:
        yield pool


@contextmanager
def trellis_export_process(sms: int):
    """The compile-pool worker target the native trellis exports are built for."""
    context = multiprocessing.get_context("spawn")
    with offline_process(_initialize_trellis_worker, sms, context.Array("i", [0, 0])) as pool:
        yield pool


@contextmanager
def described_target_process(arch: str):
    with offline_process(_describe_target, arch) as pool:
        yield pool
