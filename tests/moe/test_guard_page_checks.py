"""The guard pages' counter-check (``_launched`` in test_fitq2_slots_fq5p5.py) without a GPU: which errors count as the
expected fault."""
import pytest
import torch
from cutlass.base_dsl.dsl import DSLCudaRuntimeError

from tests.moe import test_fitq2_slots_fq5p5 as slots

ILLEGAL = DSLCudaRuntimeError(700, "cudaErrorIllegalAddress")  # a launch that finds the fault of the one before it
SYNCHRONIZE = RuntimeError("CUDA error: an illegal memory access was encountered")
OTHERS = (DSLCudaRuntimeError(716, "cudaErrorMisalignedAddress"), RuntimeError("CUDA error: out of memory"))


class _Exit(BaseException):
    pass


def _check(monkeypatch, launch=None, synchronize=None, missing=16):
    """``_launched`` with a launch and the synchronize behind it that raise the given errors."""
    monkeypatch.delenv("B12X_GUARD_NOOP", raising=False)
    launched = []

    def run():
        launched.append(True)
        if launch is not None:
            raise launch
        return "output"

    def wait():
        if launched and synchronize is not None:
            raise synchronize

    def leave(code):
        raise _Exit(code)

    monkeypatch.setattr(torch.cuda, "synchronize", wait)
    monkeypatch.setattr(slots.os, "_exit", leave)
    return slots._launched(run, missing)


@pytest.mark.parametrize("fault", [dict(launch=ILLEGAL), dict(synchronize=SYNCHRONIZE)], ids=["launch", "synchronize"])
def test_an_illegal_address_counts_from_the_launch_and_from_the_synchronize(fault, monkeypatch):
    with pytest.raises(_Exit) as done:
        _check(monkeypatch, **fault)
    assert done.value.args == (slots.FAULTED,)
    with pytest.raises(type(next(iter(fault.values())))):  # with whole buffers it is a failure
        _check(monkeypatch, **fault, missing=0)


@pytest.mark.parametrize("where", ["launch", "synchronize"])
@pytest.mark.parametrize("error", OTHERS, ids=["misaligned", "out-of-memory"])
def test_no_other_cuda_error_counts(error, where, monkeypatch):
    with pytest.raises(type(error)):
        _check(monkeypatch, **{where: error})


def test_a_fault_from_before_the_launch_does_not_count(monkeypatch):
    """The synchronize in front of the launch finds it: the error passes through and the launch does not run."""
    def wait():
        raise SYNCHRONIZE

    monkeypatch.delenv("B12X_GUARD_NOOP", raising=False)
    monkeypatch.setattr(torch.cuda, "synchronize", wait)
    monkeypatch.setattr(slots.os, "_exit", lambda code: pytest.fail(f"left with {code}"))
    with pytest.raises(RuntimeError, match="illegal memory access"):
        slots._launched(lambda: pytest.fail("launched"), 16)


def test_a_launch_without_a_fault_returns(monkeypatch):
    assert _check(monkeypatch) == "output"
