"""Dense FITQ compile cache and epilogue contracts, independent of CUDA."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _functions(path):
    return {node.name: node for node in ast.parse((ROOT / path).read_text()).body
            if isinstance(node, ast.FunctionDef)}


def test_dense_fitq_compile_keys():
    functions = _functions("b12x/integration/cuteafd/trellis_linear.py")
    helper = functions["_linear_key"]
    # Evaluate the actual key expressions without importing the device DSL.
    scope = {"FITQ_BITS": {"fitq_plain8"}}
    exec(compile(ast.Module([helper], type_ignores=[]), "<key>", "exec"), scope)
    paths = {"": (), "_fused": (), "_a8": ("fitq_a8",), "_h128_a8": ("fitq_h128_a8",),
             "_a8_prequant": ("fitq_a8_prequant",), "_a8_decode": ("fitq_a8_decode",),
             "_a8_decode_prequant": ("fitq_a8_decode_prequant", False)}
    for path, suffix in paths.items():
        fn = functions[f"compile_trellis_linear{path}_aot"]
        key, = [kw.value for call in ast.walk(fn) if isinstance(call, ast.Call)
                and getattr(call.func, "id", None) == "compile_program" for kw in call.keywords if kw.arg == "key"]
        for codebook in (("fitq_plain8",) if suffix else ("fitq_plain8", "mul1")):
            g = {"bits": 8, "codebook": codebook}
            expected = tuple(g.values()) + (("fitq_abi", 1) if codebook == "fitq_plain8" else ()) + suffix
            actual = eval(compile(ast.Expression(key), "<compile key>", "eval"), scope,
                          {"g": g, "codebook": codebook, "live_rows": False, "counter_owner": False})
            assert actual == expected
            assert "fitq_abi" not in g


def test_fitq_epilogue_signatures():
    base = "b12x/gemm/trellis_linear/"
    quad = _functions(base + "_fitq_srow.py")["load_srow_quad"]
    factors = _functions(base + "_fitq2.py")["fitq2_epilogue_factors"]
    assert len(factors.args.args) == 3
    call, = [node for node in ast.walk(factors) if isinstance(node, ast.Call)
             and getattr(node.func, "id", None) == quad.name]
    assert len(call.args) == len(quad.args.args) == 2
