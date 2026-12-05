"""Ergo native kernels against the official packed checkpoint and Torch.

ERGO_CHECKPOINT can point to a local Amazon-FMR/Ergo snapshot. No weights are
downloaded. The operator probes use the checkpoint's BOS and EOS embeddings as
real BF16 inputs to the layer-1 router and projections.
"""
from pathlib import Path
import json
import os

import pytest
import torch

from ..conftest import require_b12x
from ..attention.test_dsa_indexer_mxfp4 import _oracle_quant
from .test_cuteafd_mxfp4_moe_aot import dequant
from .test_cuteafd_tp_replies import _encode, _decode, _rank_regions


@pytest.fixture(scope="module")
def checkpoint():
    from safetensors import safe_open
    path = Path(os.environ.get("ERGO_CHECKPOINT", ""))
    if not (path / "model.safetensors.index.json").is_file():
        pytest.skip("set ERGO_CHECKPOINT to the official Amazon-FMR/Ergo snapshot")
    index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    config = json.loads((path / "config.json").read_text())
    assert config["quantization_config"]["quant_method"] == "mxfp4"

    def read(name, select=slice(None)):
        with safe_open(path / index[name], "pt", device="cpu") as f:
            return f.get_slice(name)[select]

    x = torch.stack([read("tok_embeddings.weight", token) for token in
                     (config["bos_token_id"], config["eos_token_id"])]).bfloat16()
    prefix = "layers.1.feed_forward."
    scores = (x.float() @ read(prefix + "gate_kernel").float()).sigmoid()
    ids = (scores + read(prefix + "router_bias")).topk(config["num_experts_per_tok"], sorted=False).indices
    gamma = scores.gather(1, ids)
    gamma = (gamma / (gamma.sum(-1, keepdim=True) + 1e-20)
             * config["moe_routed_scaling_factor"]).bfloat16().float()
    # Compact the selected checkpoint experts, preserving their original route positions.
    experts, local = torch.unique(ids, sorted=True, return_inverse=True)
    return read, prefix, x, experts, ids, local.int(), gamma


def _weights(read, prefix, experts, begin, width):
    up, us, down, ds = [], [], [], []
    for expert in experts.tolist():
        up.append(read(prefix + "up_proj", (expert, slice(begin, begin + width), slice(None))))
        us.append(read(prefix + "up_proj_scale", (expert, slice(begin, begin + width), slice(None))))
        down.append(read(prefix + "down_proj", (expert, slice(None), slice(begin // 2, (begin + width) // 2))))
        ds.append(read(prefix + "down_proj_scale", (expert, slice(None), slice(begin // 32, (begin + width) // 32))))
    return tuple(torch.stack(parts).contiguous() for parts in (up, us, down, ds))


def _reference(x, local_ids, planes):
    up, us, down, ds = planes
    x = _oracle_quant(x)[2].float()
    result = torch.empty(*local_ids.shape, x.shape[-1])
    for expert in range(len(up)):
        source, slot = (local_ids == expert).nonzero(as_tuple=True)
        u = (x[source] @ dequant(up[expert], us[expert]).float().T).bfloat16()
        act = _oracle_quant(u.relu().square())[2].float()
        result[source, slot] = act @ dequant(down[expert], ds[expert]).float().T
    return result


@pytest.mark.parametrize("width,begin,input_format", [(672, 3424, "fp8"), (704, 0, "fp8"), (2048, 0, "bf16")])
def test_checkpoint_projections(checkpoint, width, begin, input_format):
    device = require_b12x()
    from b12x.integration.cuteafd.ergo_mxfp4 import compile_ergo_mxfp4_partials_aot
    read, prefix, x, experts, _, local, _ = checkpoint
    planes = _weights(read, prefix, experts, begin, width)
    encoded = _encode(x, input_format)
    expected = _reference(_decode(encoded, input_format, 8192).bfloat16(), local, planes)
    on_device = tuple(t.to(device) for t in planes)
    # Reuse the two official rows across a full 16-row MMA tile and its tail.
    # Some experts occur in both tokens, so their groups occupy multiple tiles.
    repeats = torch.arange(35) % len(x)
    source = encoded[repeats].to(device)
    ids = local[repeats].to(device)
    permutation = torch.arange(len(repeats) - 1, -1, -1)
    mapped = permutation.to(device=device, dtype=torch.uint32)
    for format in ("bf16", "nvfp4", "fp8"):
        program = compile_ergo_mxfp4_partials_aot(slice_width=width, input_format=input_format, format=format)
        scratch = torch.empty(program.scratch_bytes(len(repeats))["scratch"], dtype=torch.uint8, device=device)
        wanted = _encode(expected[repeats[permutation]], format)
        output = torch.empty_like(wanted, device=device)

        def launch(row_map, out, count):
            program.launch(source, ids, *on_device, row_map, out, scratch, scalars=(count, len(repeats)))

        launch(mapped, output, len(repeats))
        # A tensor-core K64 reduction can cross an output-code rounding tie.
        observed = _decode(output.cpu(), format, 8192)
        oracle = _decode(wanted, format, 8192)
        assert torch.isfinite(observed).all() and (observed != 0).any()
        assert torch.nn.functional.cosine_similarity(observed, oracle, dim=-1).amin() > 0.999
        one = torch.empty_like(output[:1])
        for i in (0, 1, 15, 16, len(repeats) - 1):
            launch(mapped[i:i+1], one, 1)
            assert torch.equal(one, output[i:i+1])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch(mapped, output, len(repeats))
        before = output.clone()
        output.zero_()
        graph.replay()
        assert torch.equal(output, before)
        launch(mapped[:0], output, 0)
        assert torch.equal(output, before)
        # Masked slots must overwrite stale wire bytes when a buffer is reused.
        ids[permutation[0].item(), 0] = -1
        launch(mapped[:1], one, 1)
        assert one[0, 0].count_nonzero() == 0
        assert torch.equal(one[0, 1:], before[0, 1:])
        ids[permutation[0].item(), 0] = local[repeats[permutation[0]], 0].item()


def _routed_reference(parts, scale, ids, gamma):
    value = parts[0]
    for rank in parts[1:]:
        value = value + rank
    value = value.bfloat16().float()
    # The shipping kernel assigns cols tid + 256*i to each thread.
    lanes = value.square().unflatten(-1, (-1, 8, 32))
    total = lanes[..., 0, :, :].clone()
    for slab in range(1, lanes.shape[-3]):
        total = total + lanes[..., slab, :, :]
    for bit in range(5):
        total = total + total[..., torch.arange(32) ^ (1 << bit)]
    squares = total[..., 0, 0]
    for warp in range(1, 8):
        squares = squares + total[..., warp, 0]
    inv = 1.0 / (squares / 8192 + 1e-12).sqrt()
    normed = ((value * inv[..., None]) * scale[ids]).bfloat16().float()
    weighted = normed * gamma[..., None]
    routed = weighted[:, 0]
    for route in range(1, ids.shape[1]):
        routed = routed + weighted[:, route]
    return routed.bfloat16()


def test_checkpoint_combine(checkpoint):
    device = require_b12x()
    from b12x.integration.cuteafd.ergo_tp import compile_ergo_tp_combine_aot
    read, prefix, x, experts, ids, local, gamma = checkpoint
    scale = read(prefix + "expert_output_norm.scale")
    # Two actual adjacent TP6 ranks, including the K32 tail.
    parts = [_reference(x, local, _weights(read, prefix, experts, start, 672))
             for start in (2752, 3424)]
    mapped = torch.tensor([1, 0], dtype=torch.uint32, device=device)
    for format in ("bf16", "nvfp4", "fp8"):
        encoded = [_encode(p, format) for p in parts]
        expected = _routed_reference([_decode(p, format, 8192) for p in encoded], scale, ids, gamma)
        data = [p.flip(0).to(device) for p in encoded]
        table = _rank_regions(data)
        out = torch.empty_like(expected, device=device)
        program = compile_ergo_tp_combine_aot(format=format)
        operands = (ids.to(device=device, dtype=torch.uint32), gamma.to(device), scale.to(device), out)
        program.launch(table, mapped, *operands, scalars=(2, 2, 2))
        assert torch.equal(out.cpu(), expected)
        out.zero_()
        program.launch(table, mapped, *operands, scalars=(2, 0, 2))
        assert out.count_nonzero() == 0
        # Masked expert slots (-1 / 0xFFFFFFFF and >= 256) must be skipped cleanly
        # without sign-extended out-of-bounds reads into scale.
        masked_ids = ids.clone()
        masked_ids[0, 0] = -1
        masked_ids[1, 7] = 256
        masked_expected = _routed_reference(
            [_decode(p, format, 8192) for p in encoded], scale, masked_ids.clamp(0, 255),
            torch.where((masked_ids >= 0) & (masked_ids < 256), gamma, 0.0),
        )
        out.zero_()
        program.launch(
            table, mapped, masked_ids.to(device=device, dtype=torch.int32).view(torch.uint32),
            gamma.to(device), scale.to(device), out, scalars=(2, 2, 2),
        )
        assert torch.equal(out.cpu(), masked_expected)


def test_checkpoint_rms_oracle(checkpoint):
    read, prefix, x, experts, ids, local, gamma = checkpoint
    # The last two TP6 ranks use the exact 21 K32 scale bytes of each down row.
    parts = [_reference(x, local, _weights(read, prefix, experts, start, 672))
             for start in (2752, 3424)]
    scale = read(prefix + "expert_output_norm.scale")
    for format in ("bf16", "nvfp4", "fp8"):
        wire = [_decode(_encode(p, format), format, 8192) for p in parts]
        summed = (wire[0] + wire[1]).bfloat16().float()
        normalized = torch.nn.functional.rms_norm(summed, (8192,), eps=1e-12)
        routed = (((normalized * scale[ids]).bfloat16().float() * gamma[..., None]).sum(1)).bfloat16()
        canonical = _routed_reference(wire, scale, ids, gamma)
        # PyTorch may use a different F32 RMS tree. Compare the BF16 outputs.
        assert canonical.count_nonzero() and torch.isfinite(canonical).all()
        torch.testing.assert_close(canonical, routed, rtol=2**-7, atol=2**-14)
