"""What decides the bits of a decode program, stated by the kernels it launches.

A row must keep its bits whatever the number of rows beside it, so every decode
capacity of a package must follow one recipe: the same operands, the same order of
the FP32 sum over K, the same factors and the same roundings. Each expert kernel
class states its part in ``decode_recipe(stages)`` from the attributes its own
kernel code reads, and names the attributes that only place rows, split columns
or schedule loads. An attribute in neither group is an error, so a later option
cannot change a kernel without a decision about the statement.

A statement is the author's: only the card test
(``tests/integration/test_cuteafd_decode_capacities.py``) shows that two kernels
with equal statements return equal bits.
"""

from __future__ import annotations

from functools import cached_property

#: FP32 accumulation of one NVFP4 product: ``mma.sync.aligned.m16n8k64.row.col.f32.e2m1``.
NVFP4_MMA_K = 64


class Stated:
    """Read access to a kernel that records which attributes its statement covers."""

    def __init__(self, kernel):
        self._kernel, self._covered = kernel, set()

    def __getattr__(self, name):
        value = getattr(self._kernel, name)
        self._covered.add(name)
        return value

    def _attributes(self) -> set:
        names = set(vars(self._kernel))
        for cls in type(self._kernel).__mro__[:-1]:
            # Methods are the kernel code itself; a property is an attribute like any other.
            names |= {name for name, value in vars(cls).items() if not name.startswith("__")
                      and (isinstance(value, (property, cached_property))
                           or not callable(value) and not hasattr(value, "__get__"))}
        return names

    def recipe(self, stages, statement: dict, *, schedule: tuple) -> dict:
        """``statement`` for exactly ``stages``. ``schedule`` names the attributes that cannot
        change a result: shapes every capacity shares, offsets, tiles, rings and launch sizes."""
        owner = type(self._kernel).__name__
        if set(stages) != set(statement):
            raise ValueError(f"{owner} states {sorted(statement)}, the route runs it for {sorted(stages)}")
        names = self._attributes()
        unknown = set(schedule) - names
        both = set(schedule) & self._covered
        missing = names - self._covered - set(schedule)
        if unknown or both or missing:
            raise ValueError(f"{owner} decode recipe: attributes without a statement {sorted(missing)}, "
                             f"stated and scheduling {sorted(both)}, not in the kernel {sorted(unknown)}")
        return statement


def kernel_symbol(kernel) -> str:
    """The part of CuTe's kernel names that identifies ``kernel``'s class."""
    return type(kernel).__module__.replace(".", "") + type(kernel).__qualname__


def _parts(value):
    """The objects in ``value``, through any nesting of containers."""
    if isinstance(value, dict):
        value = tuple(value.values())
    if isinstance(value, (tuple, list, set, frozenset)):
        for item in value:
            yield from _parts(item)
    else:
        yield value


def distinct_recipes(entries) -> list[dict]:
    """``entries`` without repetitions, in order. A route may hold several instances of one
    class (tiles for few and for many rows), and a package names classes, not instances: two
    instances that state one stage differently are an error."""
    kept, stated = [], {}
    for entry in entries:
        if entry in kept:
            continue
        for stage, statement in (entry["recipe"] or {}).items():
            other = stated.setdefault((entry["kernel"], stage), statement)
            if other != statement:
                raise ValueError(f"two {entry['kernel']} of one program compute {stage} differently: {other}, {statement}")
        kept.append(entry)
    return kept


def route_recipes(route, runs: tuple) -> list[dict]:
    """``[{"kernel": symbol, "recipe": {stage: statement} | None}]`` of ``route``'s kernels.

    ``runs`` pairs each kernel object with its stages. Every kernel object the route holds
    must be in it. A kernel without a statement is listed with ``None``, also when its parent
    class has one: a subclass may compute otherwise, so it has to state its own."""
    listed = {id(kernel) for kernel, _ in runs}
    for name, value in vars(route).items():
        for part in _parts(value):
            if (callable(part) or hasattr(part, "key") or hasattr(part, "kernel")) and id(part) not in listed:
                raise ValueError(f"{type(route).__name__}.{name} ({type(part).__name__}) has no decode stage")
    return distinct_recipes(
        {"kernel": kernel_symbol(kernel),
         "recipe": kernel.decode_recipe(stages) if "decode_recipe" in vars(type(kernel)) else None}
        for kernel, stages in runs)


def nvfp4_sum(k: int) -> dict:
    """One FP32 accumulator over ascending K, one block-scaled product per ``NVFP4_MMA_K``."""
    return {"operands": "nvfp4 x nvfp4", "k": k, "k_step": NVFP4_MMA_K, "accumulators": 1, "order": "ascending"}


def nvfp4_dynamic_sum(k: int) -> dict:
    """The dynamic-amax projection: the sum, then the row's factor, then one BF16 rounding."""
    return {**nvfp4_sum(k), "factor": "(row_amax * weight_amax) * rcp(1536 * denominator)", "round": "bf16"}


def situ_gamma(gate_cap: float, up_cap: float) -> dict:
    return {"function": "situ_vendor", "gate_cap": gate_cap, "up_cap": up_cap, "factor": "route weight", "round": "bf16"}


FOUROVERSIX = {"format": "nvfp4", "block": 16, "global_scale": "row amax", "scale": "fouroversix"}
PLACEMENT = {"values": "unchanged"}
SLOT_SUM = {"accumulators": 1, "order": "route slots", "round": "bf16"}


def mxfp8_sum(k: int) -> dict:
    """One FP32 accumulator over ascending K, one block-scaled product per 32 (``m16n8k32.e4m3``)."""
    return {"operands": "mxfp8 x mxfp8", "k": k, "k_step": 32, "accumulators": 1, "order": "ascending", "round": "bf16"}


def mxfp4_a8_sum(k: int) -> dict:
    """One FP32 accumulator over ascending K, one block-scaled product per 32 (``m16n8k32.e4m3.e2m1``)."""
    return {"operands": "mxfp8 x mxfp4", "k": k, "k_step": 32, "accumulators": 1, "order": "ascending", "round": "bf16"}
