"""CPU contracts for WS token-major rotation storage and launch ordering."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "b12x/moe/_shared/kernels/w4a16/mixed_trellis.py"
WS = SOURCE.with_name("mixed_trellis_ws.py")


@pytest.mark.parametrize("rows", [1024, 2048, 2752, 4096])
@pytest.mark.parametrize("width", [1536, 3072])
@pytest.mark.parametrize("prerotate", [False, True])
def test_rotation_workspace_has_exact_capacity_and_retains_fc2_alias(rows, width, prerotate):
    import torch
    from b12x.moe._shared.kernels.w4a16.mixed_trellis import _make_mixed_trellis_buffers

    # Meta tensors exercise the actual allocation/alias logic without materializing
    # these multi-GiB capacity shapes or running a CUDA kernel.
    launch = SimpleNamespace(workspace_sms=None, size_m=rows, top_k=16,
                             direct_topk_routes=False, moe_block_size=64,
                             max_m_blocks=100000, intermediate_size=width,
                             hidden_size=3584, fused_input_rotation=False,
                             warp_specialized=True, ws_prerotate=prerotate,
                             row_addresses=False,
                             topk_sum=SimpleNamespace(full_rotation_output_dtype="fp32"),
                             blocks_per_sm=1)
    buffers = _make_mixed_trellis_buffers(
        launch, device=torch.device("meta"), sms=170, route_num_experts=896,
    )
    assert buffers.output.shape == (rows, 3584)
    assert buffers.output.dtype == torch.float32
    assert buffers.fc2 is buffers.rotation_gate
    assert (buffers.rotation_up is not buffers.rotation_gate) == prerotate
    assert buffers.rotation_up.shape == (rows * 16, 3584)


def test_rotation_is_stream_ordered_before_ws_fc1_without_cooperative_launch():
    tree = ast.parse(WS.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
    entry = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__call__")
    launches = sorted((n for n in ast.walk(entry) if isinstance(n, ast.Call)
                       and isinstance(n.func, ast.Attribute) and n.func.attr == "launch"),
                      key=lambda n: n.lineno)
    # FC1 is either the fused FC1+activation kernel or plain FC1 then activation,
    # chosen at compile time by ws_fused_fc1_act; either way it follows the rotation.
    assert [n.func.value.func.attr for n in launches] == [
        "ws_rotation_kernel", "ws_fc1_act_kernel", "ws_fc1_kernel", "ws_act_kernel",
        "ws_fc2_kernel"]
    def launched(nodes):
        return [n.func.value.func.attr for body in nodes for n in ast.walk(body)
                if n in launches]
    fused = next(n for n in ast.walk(entry) if isinstance(n, ast.If)
                 and ast.unparse(n.test) == "cutlass.const_expr(self.ws_fused_fc1_act)")
    assert launched(fused.body) == ["ws_fc1_act_kernel"]
    assert launched(fused.orelse) == ["ws_fc1_kernel"]
    unfused = next(n for n in ast.walk(entry) if isinstance(n, ast.If)
                   and ast.unparse(n.test) == "cutlass.const_expr(not self.ws_fused_fc1_act)")
    assert launched(unfused.body) == ["ws_act_kernel"] and not unfused.orelse
    for call in launches:
        assert any(k.arg == "stream" and isinstance(k.value, ast.Name)
                   and k.value.id == "stream" for k in call.keywords)
        assert not any(k.arg == "cooperative" for k in call.keywords)


def _prerotate_default():
    tree = ast.parse(WS.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "ws_prerotate_default")
    scope = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(WS), "exec"), scope)
    return scope["ws_prerotate_default"]


@pytest.mark.parametrize("capability,expected", [((12, 0), True), ((12, 1), False)])
def test_prerotate_default_follows_the_measured_hardware_class(capability, expected):
    default = _prerotate_default()
    assert default(False, "a16", capability) is expected
    # Wire rows and A8 activations always rotate in tile.
    for wire, activations in ((True, "a16"), (False, "a8")):
        assert default(wire, activations, capability) is False


def test_prerotate_selector_resolves_the_class_default_only_when_unset():
    tree = ast.parse(WS.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    assert any(a.arg == "prerotate" for a in init.args.kwonlyargs)
    source = ast.unparse(init)
    assert "ws_prerotate_default(self.ws_wire, activations) if prerotate is None else bool(prerotate)" in source
    compile_src = ast.unparse(next(n for n in ast.parse(SOURCE.read_text()).body
                                   if isinstance(n, ast.FunctionDef) and n.name == "compile_mixed_trellis"))
    assert "prerotate=ws_prerotate" in compile_src
