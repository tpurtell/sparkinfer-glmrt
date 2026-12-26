"""Ling-3.3 FITQ 2.0 and native FP8 offline export contracts."""
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import fitq2_slot_programs as fsp  # noqa: E402


@pytest.mark.parametrize("arch", sorted(fsp.SMS))
def test_ling33_audit(arch):
    records = [p for other in (False, True) for p in fsp.work(arch, ["X"], "ling33", other)
               if p["path"] != "c6_decode"]
    assert len({fsp.name(p) for p in records}) == len(records)
    assert all((p["hidden"], p["top_k"]) == (4096, 8) for p in records)
    shards = {(512, 1280), (512, 640), (512, 256)}
    if arch == "sm_121a":
        shards.add((256, 640))
    assert {(p["experts"], p["width"]) for p in records} == shards
    for experts, width in shards:
        for act, limit in (("silu", None), ("silu_post_clamp", 10.0)):
            cells = {(p["path"], p["cap"]) for p in records
                     if (p["experts"], p["width"], p["activation"], p["swiglu_limit"]) == (experts, width, act, limit)}
            assert {c for c in cells if c[0].startswith("a8_decode")} == {
                (path, cap) for path in ("a8_decode", "a8_decode_live") for cap in (1, 16, 64)}
            assert cells >= {(path, cap) for path in ("a8_prefill", "a16_prefill") for cap in (2048, 2752, 4096)}


@pytest.mark.parametrize("arch", sorted(fsp.SMS))
def test_ling33_slot_exports(arch):
    import export_ling33_experts as exporter

    programs = list(exporter.programs(arch))
    assert len(programs) == len({fsp.name(p) for p in programs})
    assert {p["width"] for p in programs} == {640, 1280}
    assert {p["experts"] for p in programs} == ({512, 256} if arch == "sm_121a" else {512})
    shards = [(512, 1280), (512, 640)]
    if arch == "sm_121a":
        shards.append((256, 640))
    for experts, width in shards:
        for act, limit in (("silu", None), ("silu_post_clamp", 10.0)):
            for cls in "LMHX":
                cells = {(p["path"], p["cap"]) for p in programs if
                         (p["experts"], p["width"], p["activation"], p["swiglu_limit"], p["cls"]) ==
                         (experts, width, act, limit, cls)}
                assert cells == {(path, cap) for path, caps in (
                    ("a8_decode", (1, 16, 64)), ("a8_decode_live", (1, 16, 64)), ("a16_decode", (1, 16, 80, 128)),
                    ("a8_prefill", (256, 1024, 2048, 2752, 4096)), ("a16_prefill", (256, 1024, 2048, 2752, 4096)))
                    for cap in caps}


@pytest.mark.parametrize("sms", [-1, 0, 189])
def test_invalid_physical_sms(sms, tmp_path):
    import export_ling33_experts as exporter

    with pytest.raises(ValueError, match="physical_sms"):
        exporter.export(next(exporter.programs("sm_120a")), tmp_path, physical_sms=sms)


def test_export_binding(tmp_path, monkeypatch):
    import export_ling33_experts as exporter
    from b12x._lib import aot_target
    from b12x.moe._shared.kernels.w4a16 import fitq2_slots

    def emit(root, label, symbol):
        assert symbol == "cuteafd_" + label
        for suffix in (".h", ".o"):
            (Path(root) / (label + suffix)).write_text(symbol)

    target = Mock(return_value=SimpleNamespace(shared_memory_per_block_optin=101376))
    monkeypatch.setattr(aot_target, "describe_target", target)
    compiler = Mock()
    monkeypatch.setattr(fitq2_slots, "compile_fitq2_slots", compiler)
    for arch, sms in [("sm_120a", 170), ("sm_121a", 48)]:
        for p in exporter.programs(arch):
            op = SimpleNamespace(export_to_c=emit)
            driver = SimpleNamespace(swiglu_limit=p["swiglu_limit"] or 0.0)
            compiler.return_value = SimpleNamespace(
                compiled=op, topk_sum=SimpleNamespace(compiled=op), kernel=SimpleNamespace(driver=driver),
                slot_class=p["cls"], route_num_experts=p["experts"], intermediate_size=p["width"],
                activation=p["activation"], path=p["path"].removesuffix("_live"),
                live_rows=p["path"].endswith("_live"), size_m=p["cap"], code_menu=(), shared_memory_bytes=128)
            exporter.export(p, tmp_path, physical_sms=sms)
            target.assert_called_with(arch, sm_count=sms)
            kw = compiler.call_args.kwargs
            assert (kw["sms"], kw["workspace_sms"]) == (fsp.SMS[arch],) * 2
            assert (kw["hidden_size"], kw["route_num_experts"], kw["intermediate_size"], kw["top_k"]) == (
                4096, p["experts"], p["width"], 8)
            assert (kw["slot_class"], kw["size_m"], kw["activation"], kw["swiglu_limit"]) == (
                p["cls"], p["cap"], p["activation"], p["swiglu_limit"])
            assert kw["live_rows"] == p["path"].endswith("_live")
            assert kw["a8_decode"] == p["path"].startswith("a8_decode")
            assert kw["activations"] == p["path"].split("_")[0]
            data = json.loads((tmp_path / "program.json").read_text())
            assert (data["physical_sms"], data["workspace_sms"]) == (sms, fsp.SMS[arch])
            assert len(data["sha256"]) == 4
        driver.swiglu_limit = 9.0
        with pytest.raises(ValueError, match="compiler bound"):
            exporter.export(p, tmp_path)


@pytest.mark.parametrize("arch", sorted(fsp.SMS))
def test_fp8_routes(monkeypatch, arch):
    import export_ling33_experts as exporter
    from b12x.integration.cuteafd import fp8_moe as moe

    spark = arch == "sm_121a"
    monkeypatch.setattr(moe.torch.cuda, "get_device_capability", lambda device=None: (12, int(spark)))
    monkeypatch.setattr(moe, "compile_program", lambda launch, **kwargs: (launch, kwargs))
    cells = list(exporter.fp8_programs(arch))
    caps = {64, 128, 2752, 4096} | ({8192} if spark else set())
    assert {(p["geometry"], p["tp"], p["cap"]) for p in cells} == {
        (name, tp, cap) for name in ("ling33", "ling33_post10")
        for tp in range(1, 9 if spark else 3) for cap in caps}
    for p in cells:
        launch, kw = exporter.compile_fp8(p)
        g = kw["geometry"]
        json.dumps(g)  # exported as the offline manifest binding
        activation, limit = (("silu_fp32_once", 0.0) if p["geometry"] == "ling33"
                             else ("silu_post_clamp_fp32_product", 10.0))
        assert (g["activation"], g["swiglu_limit"]) == (activation, limit)
        assert (g["hidden"], g["experts"], g["top_k"], g["intermediate"]) == (4096, 512, 8, 1280)
        assert g["wire"] == spark and g["max_rows"] == p["cap"]
        assert kw["scratch"]["scratch"](p["cap"]) > 0
        assert g["row_addresses"] == (p["cap"] == 8192)
        if g["row_addresses"]:
            assert g["route"] == "stream"
            assert kw["operands"][0].dtype == kw["operands"][-2].dtype == moe.torch.int64
            assert launch.gate_up.post_silu_key == (activation,)
        else:
            assert g["requested_route"] == "auto"
            assert launch.decode.swiglu.post_silu_key == (activation,)
            if p["cap"] <= 128:
                assert g["route"] == "decode"
            elif spark:
                assert launch.prefill.gate_up.post_silu_key == (activation,)


def test_wide_fp8_activation_identity():
    from dataclasses import replace
    from b12x.integration.cuteafd.fp8_moe import GEOMETRIES

    once, post = GEOMETRIES["ling33"], GEOMETRIES["ling33_post10"]
    assert post == replace(once, name="ling33_post10", swiglu_limit=10.0,
                           activation="silu_post_clamp_fp32_product")
    for g in (once, post):
        assert not g.ling_fixed64
        with pytest.raises(ValueError):
            replace(g, activation="silu_bf16_product")
        with pytest.raises(ValueError):
            replace(g, swiglu_limit=7.0)
        with pytest.raises(ValueError):
            replace(g, experts=256)
    with pytest.raises(ValueError):
        replace(once, swiglu_limit=-0.0)
