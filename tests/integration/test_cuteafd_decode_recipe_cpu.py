"""Expert kernels cannot change without a decision about their decode recipe. No GPU needed."""
from __future__ import annotations

from dataclasses import dataclass

import pytest

pytest.importorskip("cutlass")

from b12x.integration.cuteafd._decode_recipe import Stated, route_recipes


class Kernel:
    ring = 4

    def __init__(self, k=1024, tile=16):
        self.k, self.tile = k, tile

    def key(self):
        return ("kernel", self.k)

    def decode_recipe(self, stages):
        s = Stated(self)
        return s.recipe(stages, {"down": {"k": s.k}}, schedule=("tile", "ring"))


class Silent:
    def key(self):
        return ("silent",)


class Route:
    def __init__(self, **kernels):
        vars(self).update(kernels)


def test_every_attribute_is_stated_or_listed_as_scheduling():
    assert Kernel().decode_recipe(("down",)) == {"down": {"k": 1024}}
    assert Kernel(tile=32).decode_recipe(("down",)) == Kernel().decode_recipe(("down",))
    kernel = Kernel()
    kernel.flush_every = 2  # a new option somebody forgot to state
    with pytest.raises(ValueError, match="without a statement.*flush_every"):
        kernel.decode_recipe(("down",))

    class Subclass(Kernel):
        descending = True

    with pytest.raises(ValueError, match="without a statement.*descending"):
        Subclass().decode_recipe(("down",))


def test_a_statement_covers_exactly_the_stages_the_route_runs():
    with pytest.raises(ValueError, match="the route runs it for"):
        Kernel().decode_recipe(("down", "combine"))


def test_a_schedule_entry_must_exist_and_must_not_decide_bits():
    class Both(Kernel):
        def decode_recipe(self, stages):
            s = Stated(self)
            return s.recipe(stages, {"down": {"k": s.k}}, schedule=("k", "tile", "ring"))

    class Gone(Kernel):
        def decode_recipe(self, stages):
            s = Stated(self)
            return s.recipe(stages, {"down": {"k": s.k}}, schedule=("tile", "ring", "renamed"))

    with pytest.raises(ValueError, match="stated and scheduling.*'k'"):
        Both().decode_recipe(("down",))
    with pytest.raises(ValueError, match="not in the kernel.*renamed"):
        Gone().decode_recipe(("down",))


def test_a_route_lists_every_kernel_it_holds():
    down, small, silent = Kernel(), Kernel(tile=8), Silent()
    route = Route(down=down, small=(small,), silent=silent, rows=128)
    listed = route_recipes(route, ((down, ("down",)), (small, ("down",)), (silent, ("combine",))))
    assert [entry["recipe"] for entry in listed] == [{"down": {"k": 1024}}] * 2 + [None]
    with pytest.raises(ValueError, match="Route.small .Kernel. has no decode stage"):
        route_recipes(route, ((down, ("down",)), (silent, ("combine",))))


@pytest.mark.parametrize("spark", [False, True], ids=["sm120", "sm121"])
@pytest.mark.parametrize("geometry,tp,wire", [
    ("glm", 4, True), ("mimop", 6, True), ("inkling2_mxfp8", 4, True), ("step5_bf16", 4, False),
    ("glmf_nvfp4a4", 2, False), ("minimax_nvfp4a4", 3, False), ("inkling2_nvfp4", 4, False)])
def test_the_package_kernels_state_every_attribute(monkeypatch, geometry, tp, wire, spark):
    from b12x.integration.cuteafd import fp8_moe

    monkeypatch.setattr(fp8_moe, "compile_program", lambda launch, **_: launch)
    monkeypatch.setattr(fp8_moe, "_sm121", lambda: spark)
    g = fp8_moe.GEOMETRIES[geometry].with_tp(tp)
    stated = {}
    for rows in (1, 16, 80, 128):
        launch = fp8_moe.compile_fp8_moe_aot(g, route="auto", max_rows=rows, wire=wire)
        for entry in launch.decode_recipes():
            for stage, statement in (entry["recipe"] or {}).items():
                assert stated.setdefault((entry["kernel"], stage), statement) == statement, (rows, entry["kernel"], stage)
    assert {"gate_up", "down", "combine"} <= {stage for _, stage in stated}
    kernels = [value for part in (launch.decode, launch.prefill) if part is not None
               for value in vars(part).values() if hasattr(value, "decode_recipe")]
    assert kernels
    for kernel in kernels:
        kernel.undecided = 1
        with pytest.raises(ValueError, match="undecided"):
            launch.decode_recipes()
        del kernel.undecided
    launch.decode_recipes()


def test_the_small_row_kernels_state_what_the_ordinary_ones_state(monkeypatch):
    """Exactly 576 columns (package tp4-w576) run other kernel classes up to 16 rows."""
    from b12x.integration.cuteafd import fp8_moe

    base = fp8_moe.GEOMETRIES["inkling2_nvfp4"]

    @dataclass(frozen=True)
    class ExactSlice(type(base)):
        @property
        def slice(self):
            return 576

    monkeypatch.setattr(fp8_moe, "compile_program", lambda launch, **_: launch)
    g = ExactSlice(**vars(base.with_tp(4)))
    stages, classes = {}, {}
    for rows in (1, 16, 80, 128):
        launch = fp8_moe.compile_fp8_moe_aot(g, route="auto", max_rows=rows, wire=False)
        assert launch.prefill.fast_small_m == (rows <= 16)
        classes[rows] = {entry["kernel"] for entry in launch.decode_recipes()}
        for entry in launch.decode_recipes():
            for stage, statement in entry["recipe"].items():
                assert stages.setdefault(stage, statement) == statement, (rows, entry["kernel"], stage)
        small = [value for name, value in vars(launch.prefill).items()
                 if name.endswith(("_small", "_small_reg")) and hasattr(value, "decode_recipe")]
        assert len(small) == {1: 5, 16: 7}.get(rows, 0)
        for kernel in small:
            kernel.undecided = 1
            with pytest.raises(ValueError, match="undecided"):
                launch.decode_recipes()
            del kernel.undecided
    assert classes[80] == classes[128] and classes[80] < classes[1] < classes[16]
