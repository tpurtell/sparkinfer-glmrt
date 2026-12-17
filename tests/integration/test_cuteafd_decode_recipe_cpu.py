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


def test_a_property_is_an_attribute_and_a_method_is_not():
    class Derived(Kernel):
        @property
        def flush_every(self):
            return 2

        def helper(self):
            return 3

    with pytest.raises(ValueError, match=r"without a statement \['flush_every'\]"):
        Derived().decode_recipe(("down",))


class Bare:
    """A helper kernel that has neither ``key`` nor ``kernel``, only a launch."""

    def __call__(self):
        pass


def test_a_route_lists_every_kernel_it_holds():
    down, wide, silent = Kernel(), Kernel(k=2048), Silent()
    runs = ((down, ("down",)), (silent, ("combine",)))
    listed = route_recipes(Route(down=down, silent=silent, rows=128, note="text"), runs)
    assert [entry["recipe"] for entry in listed] == [{"down": {"k": 1024}}, None]
    for held in ((wide,), [wide], {"wide": wide}, ((), [wide]), Bare(), [Bare()]):
        with pytest.raises(ValueError, match="Route.held .(Kernel|Bare). has no decode stage"):
            route_recipes(Route(down=down, silent=silent, held=held), runs)


def test_instances_of_one_class_are_one_entry_and_must_agree():
    down, sparse, gate = Kernel(), Kernel(tile=8), Kernel()
    gate.decode_recipe = lambda stages: {"gate_up": {"k": 1024}}
    route = Route(down=(down, sparse), gate=gate)
    listed = route_recipes(route, ((down, ("down",)), (sparse, ("down",)), (gate, ("gate_up",))))
    assert [entry["recipe"] for entry in listed] == [{"down": {"k": 1024}}, {"gate_up": {"k": 1024}}]
    other = Kernel(k=512)
    with pytest.raises(ValueError, match="two .*Kernel of one program compute down differently: .*1024.*512"):
        route_recipes(Route(down=(down, other)), ((down, ("down",)), (other, ("down",))))


def test_a_subclass_has_to_state_its_own_recipe():
    class OtherKernelCode(Kernel):
        def kernel(self):
            pass

    part = OtherKernelCode()
    assert route_recipes(Route(down=part), ((part, ("down",)),))[0]["recipe"] is None


ROWS = (1, 16, 64, 80, 128)


@pytest.fixture(params=[(12, 0), (12, 1)], ids=["sm120", "sm121"])
def routes(monkeypatch, request):
    """The route objects ``compile_fp8_moe_aot`` would compile, for either compute target."""
    import torch
    from b12x.integration.cuteafd import fp8_moe

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: request.param)
    monkeypatch.setattr(fp8_moe, "compile_program", lambda launch, *, geometry, **_: (launch, geometry))

    def build(geometry, tp, rows, **options):
        g = fp8_moe.GEOMETRIES[geometry].with_tp(tp)
        options.setdefault("wire", g.weights not in ("nvfp4", "bf16"))
        return fp8_moe.compile_fp8_moe_aot(g, route="auto", max_rows=rows, **options)

    return build


def _geometries():
    from b12x.integration.cuteafd.fp8_moe import GEOMETRIES

    return sorted(GEOMETRIES)


def _held(value):
    for part in value if isinstance(value, (tuple, list)) else (value,):
        if hasattr(part, "decode_recipe"):
            yield part


@pytest.mark.parametrize("fused", ["1", "0"])
@pytest.mark.parametrize("geometry", _geometries())
def test_every_kernel_of_a_geometry_states_each_stage_one_way(monkeypatch, routes, geometry, fused):
    monkeypatch.setenv("B12X_NVFP4_A4_FUSED", fused)
    for tp in (1, 2, 4):
        stages = {}
        for rows in ROWS:
            launch, exported = routes(geometry, tp, rows)
            assert exported["decode_recipes"] == launch.decode_recipes()
            for entry in launch.decode_recipes():
                assert entry["recipe"], (tp, rows, entry["kernel"])
                for stage, statement in entry["recipe"].items():
                    assert stages.setdefault(stage, statement) == statement, (tp, rows, entry["kernel"], stage)
            kernels = [kernel for part in (launch.decode, launch.prefill) if part is not None
                       for value in vars(part).values() for kernel in _held(value)]
            assert len(kernels) >= 5
            for kernel in kernels:
                kernel.undecided = 1
                with pytest.raises(ValueError, match="undecided"):
                    launch.decode_recipes()
                del kernel.undecided
        assert {"gate_up", "activation", "down", "combine"} <= set(stages)


@pytest.mark.parametrize("fused", ["1", "0"])
@pytest.mark.parametrize("tp", [1, 2])
def test_the_live_rows_twin_states_the_same(monkeypatch, routes, tp, fused):
    """The twin holds fewer instances of the same classes; the exporters compare the two geometries."""
    monkeypatch.setenv("B12X_NVFP4_A4_FUSED", fused)
    base, live = (routes("lfm3_dense_nvfp4", tp, 64, live_rows=twin)[1] for twin in (False, True))
    assert live == {**base, "live_rows": True}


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
        if rows == 16:
            with pytest.raises(ValueError, match="1 to 16 live rows"):
                type(launch.prefill.down_small)(n=4608, k=576, experts=384, max_live=17)
        small = [value for name, value in vars(launch.prefill).items()
                 if name.endswith(("_small", "_small_reg")) and hasattr(value, "decode_recipe")]
        assert len(small) == {1: 5, 16: 7}.get(rows, 0)
        for kernel in small:
            kernel.undecided = 1
            with pytest.raises(ValueError, match="undecided"):
                launch.decode_recipes()
            del kernel.undecided
    assert classes[80] == classes[128] and classes[80] < classes[1] < classes[16]
