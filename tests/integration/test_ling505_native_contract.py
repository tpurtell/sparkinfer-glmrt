"""CPU-only Ling FP8 source contracts; no AOT export, CUDA or numeric claim."""
import pytest

# Import the pure source file, not the integration package's eager CUDA/CuTe
# exports. This runs the actual contract with stdlib-only CI.
import importlib.util
from pathlib import Path

path = Path(__file__).resolve().parents[2] / "b12x/integration/cuteafd/_fp8_activation_contract.py"
spec = importlib.util.spec_from_file_location("ling505_fp8_activation_contract", path)
contract = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contract)
SILU_FP32_ONCE, SILU_POST_CLAMP = contract.SILU_FP32_ONCE, contract.SILU_POST_CLAMP
LING_ONCE0, LING_POST10 = contract.LING_ONCE0, contract.LING_POST10
post_silu_contract_key = contract.post_silu_contract_key
ling_fixed_fp8_geometry = contract.ling_fixed_fp8_geometry
ling_fixed_fp8_decode_groups = contract.ling_fixed_fp8_decode_groups


@pytest.mark.parametrize("name,activation,limit", ((LING_ONCE0, SILU_FP32_ONCE, 0.0),
                                                  (LING_POST10, SILU_POST_CLAMP, 10.0)))
@pytest.mark.parametrize("tp", range(1, 9))
def test_ling_fp8_explicit_class_width_and_physical_brick(name, activation, limit, tp):
    for width in {128 * (10 // tp), 128 * ((10 + tp - 1) // tp)}:
        args = dict(name=name, hidden=4096, experts=512, top_k=8, intermediate=1280,
                    tp=tp, width=width, weights="fp8", activations="a16",
                    activation=activation, limit=limit)
        assert ling_fixed_fp8_geometry(**args)
        for key, invalid in [("width", 192), ("experts", 256), ("weights", "nvfp4"),
                             ("activation", "silu_bf16_product"), ("limit", 7.0)]:
            with pytest.raises(ValueError):
                ling_fixed_fp8_geometry(**{**args, key: invalid})
    assert ling_fixed_fp8_decode_groups(1) == ling_fixed_fp8_decode_groups(64) == 4
    for cap in (0, 16, 80, 128, 256):
        with pytest.raises(ValueError):
            ling_fixed_fp8_decode_groups(cap)


def test_once_zero_identity_does_not_alias_any_legacy_key():
    assert post_silu_contract_key(SILU_FP32_ONCE, 0.0) == (SILU_FP32_ONCE,)
    assert post_silu_contract_key(SILU_POST_CLAMP, 0.0) == (SILU_POST_CLAMP,)
    assert post_silu_contract_key(SILU_POST_CLAMP, 7.0) == (SILU_POST_CLAMP,)
    assert post_silu_contract_key("silu_bf16_product", 10.0) == ()
    for limit in (-0.0, 1e-100, 10.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            post_silu_contract_key(SILU_FP32_ONCE, limit)
    with pytest.raises(ValueError):
        ling_fixed_fp8_geometry("legacy", 4096, 512, 8, 1280, 1, 1280,
                                "fp8", "a16", SILU_FP32_ONCE, 0.0)
    assert not ling_fixed_fp8_geometry("legacy", 4096, 512, 8, 1280, 1, 1280,
                                       "fp8", "a16", SILU_POST_CLAMP, 10.0)


def test_actual_geometry_source_requires_explicit_class_without_registry_enablement():
    # The geometry class is pure; execute only that production definition and
    # its explicit factory (not the CUDA-bearing module's imports or kernels).
    import ast
    import dataclasses
    import sys
    import types

    source = path.with_name("fp8_moe.py")
    tree = ast.parse(source.read_text())
    nodes = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef))
             and node.name in ("Fp8MoeGeometry", "ling3_fp8_geometry")]
    module = types.ModuleType("ling505_fp8_geometry_source")
    sys.modules[module.__name__] = module
    module.__dict__.update(dataclass=dataclasses.dataclass, SILU_FP32_ONCE=SILU_FP32_ONCE,
                           LING_ONCE0=LING_ONCE0, LING_POST10=LING_POST10,
                           ling_fixed_fp8_geometry=ling_fixed_fp8_geometry)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), module.__dict__)
    for limit, name in ((0.0, LING_ONCE0), (10.0, LING_POST10)):
        g = module.ling3_fp8_geometry(limit=limit)
        assert g.ling_fixed64 and g.name == name
        assert all(g.with_tp(tp).ling_fixed64 for tp in range(1, 9))
    for bad in (-0.0, 7.0, 1e-100):
        with pytest.raises(ValueError):
            module.ling3_fp8_geometry(limit=bad)
    # Identical static dimensions alone never activate this class.
    legacy = module.Fp8MoeGeometry("legacy", 4096, 512, 8, 1280)
    assert not legacy.ling_fixed64
    assert LING_ONCE0 not in [k.value for node in tree.body if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "GEOMETRIES" for t in node.targets)
        and isinstance(node.value, ast.Dict) for k in node.value.keys if isinstance(k, ast.Constant)]
