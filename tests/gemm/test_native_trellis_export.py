"""CPU-only native ABI exports; run in separate pytest processes per SM count.

TRELLIS_EXPORT_SMS selects synthetic device geometry (188 or 170), never a grid
constant. TRELLIS_EXPORT_DIR retains objects for exact-byte and spill auditing.

Every export runs in one spawned offline-compiler process per module (see
tests/_lib/offline_child.py): the synthetic target, its CUDA stand-ins and its
compiler state never reach the pytest process. Workers return plain values and
the assertions run here.
"""
import os
import platform
from pathlib import Path

import pytest

from tests._lib.offline_child import trellis_export_process


@pytest.fixture(scope="module")
def offline():
    with trellis_export_process(int(os.environ.get("TRELLIS_EXPORT_SMS", "188"))) as pool:
        yield pool


def _destination(tmp_path):
    destination = Path(os.environ.get("TRELLIS_EXPORT_DIR", str(tmp_path)))
    destination.mkdir(parents=True, exist_ok=True)
    return destination


def _export(program, destination, stem):
    """Export, validate the header, and report what the parent asserts."""
    import torch
    from b12x.integration.cuteafd import validate_exported_header

    program.export_to_c(str(destination), stem, "cuteafd_" + stem)
    checked = validate_exported_header(program, destination / f"{stem}.h", "cuteafd_" + stem)
    return dict(argument_count=checked["argument_count"], geometry=dict(program.geometry),
                scalars=[name for name, _ in program.abi["scalars"]],
                cuda_initialized=torch.cuda.is_initialized())


def _portable_host_target(destination):
    from cutlass.base_dsl.compiler import HostTarget
    from b12x.integration.cuteafd import exportable_compilation
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot

    # The worker is shared by the module: restore the DSL class afterward.
    names = ("triple", "cpu", "features", "_b12x_aot_host_target")
    missing = object()
    saved = {name: HostTarget.__dict__.get(name, missing) for name in names}
    try:
        explicit = HostTarget("llvm -mtriple=aarch64-unknown-linux-gnu -mcpu=neoverse-n1")
        with exportable_compilation():
            program = compile_trellis_linear_aot(input_features=7168, output_features=6144,
                bits=6, codebook="mcg", max_rows=16)
        program.export_to_c(str(destination), "portable", "portable")
        target = program.compiled.host_target
        return dict(target=(target.triple, target.cpu, target.features),
                    explicit=(explicit.triple, explicit.cpu),
                    size=(destination / "portable.o").stat().st_size)
    finally:
        for name, value in saved.items():
            if value is missing:
                if name in HostTarget.__dict__:
                    delattr(HostTarget, name)
            else:
                setattr(HostTarget, name, value)


def test_standalone_aot_export_has_portable_host_target(offline, tmp_path):
    result = offline.submit(_portable_host_target, tmp_path).result()
    triple, cpu = {
        "x86_64": ("x86_64-unknown-linux-gnu", "x86-64-v3"),
        "aarch64": ("aarch64-unknown-linux-gnu", "cortex-x925"),
    }[platform.machine()]
    assert result["target"] == (triple, cpu, "")
    assert result["explicit"] == ("aarch64-unknown-linux-gnu", "neoverse-n1")
    assert result["size"] > 0


def _native_trellis(bits, codebook, side, destination):
    from b12x.integration.cuteafd import exportable_compilation
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot
    from b12x.gemm.trellis_linear._native import decode_route_thresholds

    with exportable_compilation():
        program = compile_trellis_linear_aot(input_features=7168, output_features=12288,
            bits=bits, codebook=codebook, sharded_side=side, rotation_count=4, max_rows=4096)
    result = _export(program, destination, f"trellis_k{bits}_{codebook}_s{side}")
    result["route_thresholds"] = list(decode_route_thresholds(program.geometry))
    return result


@pytest.mark.parametrize("bits", list(range(1, 9)))
@pytest.mark.parametrize("codebook", ["e4m3", "f16", "mcg", "mul1"])
@pytest.mark.parametrize("side", [1, 2])
def test_native_trellis_export(offline, bits, codebook, side, tmp_path):
    result = offline.submit(_native_trellis, bits, codebook, side, _destination(tmp_path)).result()
    assert result["argument_count"] == 9
    assert result["geometry"]["decode_route_thresholds"] == result["route_thresholds"]
    assert not result["cuda_initialized"]


def _kimi_partial(cache, begin, destination):
    from b12x.integration.cuteafd import exportable_compilation
    from b12x.integration.cuteafd.kimi_mla import KimiMlaGeometry, compile_kimi_mla_partial_aot

    with exportable_compilation():
        program = compile_kimi_mla_partial_aot(KimiMlaGeometry(kv_cache=cache),
            max_rows=64, max_context=1048576, head_begin=begin, device_splits=True)
    return _export(program, destination, f"kimi_device_partial_{cache}_h{begin}")


@pytest.mark.parametrize("cache", ["bf16", "fp8"])
@pytest.mark.parametrize("begin", [0, 48])
def test_kimi_device_split_partial_export(offline, cache, begin, tmp_path):
    result = offline.submit(_kimi_partial, cache, begin, _destination(tmp_path)).result()
    assert result["argument_count"] == 12
    assert result["geometry"]["device_splits"] is True
    assert result["geometry"]["fixed_split_grid"] == 16
    assert result["scalars"] == ["rows", "page_table_width"]
    assert not result["cuda_initialized"]


def _transform(kind, features, groups, destination, stem):
    from b12x.integration.cuteafd import exportable_compilation
    from b12x.integration.cuteafd.trellis_transform import compile_trellis_input_aot, compile_trellis_output_aot

    grouped = {} if groups is None else {"groups": groups}
    with exportable_compilation():
        program = (compile_trellis_output_aot(features=features[1],
                                              output_dtype="f32" if kind == "output_f32" else "bf16", **grouped)
                   if kind.startswith("output") else
                   compile_trellis_input_aot(features=features[0], input_dtype=kind, **grouped))
    return _export(program, destination, stem)


@pytest.mark.parametrize("kind", ["bf16", "f32", "output", "output_f32"])
@pytest.mark.parametrize("features", [7168, 163840])
def test_trellis_transform_export(offline, kind, features, tmp_path):
    result = offline.submit(_transform, kind, (features, features), None, _destination(tmp_path),
                            f"trellis_transform_{kind}_{features}").result()
    assert result["argument_count"] == (6 if kind.startswith("output") else 7)
    assert not result["cuda_initialized"]


def _grouped_native(bits, codebook, side, destination):
    from b12x.integration.cuteafd import exportable_compilation
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_aot

    with exportable_compilation():
        program = compile_trellis_linear_aot(input_features=7168, output_features=6144,
            bits=bits, codebook=codebook, sharded_side=side, rotation_count=4, max_rows=4096, groups=4)
    return _export(program, destination, f"trellis_k{bits}_{codebook}_s{side}_g4")


@pytest.mark.parametrize("bits", [6, 8])
@pytest.mark.parametrize("codebook", ["mcg", "mul1"])
@pytest.mark.parametrize("side", [1, 2])
def test_grouped_native_trellis_export(offline, bits, codebook, side, tmp_path):
    result = offline.submit(_grouped_native, bits, codebook, side, _destination(tmp_path)).result()
    assert result["argument_count"] == 18
    assert not result["cuda_initialized"]


@pytest.mark.parametrize("kind", ["bf16", "f32", "output", "output_f32"])
def test_grouped_trellis_transform_export(offline, kind, tmp_path):
    result = offline.submit(_transform, kind, (7168, 6144), 4, _destination(tmp_path),
                            f"trellis_transform_{kind}_g4").result()
    assert result["argument_count"] == (15 if kind.startswith("output") else 16)
    assert not result["cuda_initialized"]
