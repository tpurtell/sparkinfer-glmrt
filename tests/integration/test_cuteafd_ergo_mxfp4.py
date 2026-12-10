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
from .test_cuteafd_tp_replies import _encode, _decode, _rank_regions, _rotation, _routed_reference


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
    for format in ("bf16", "nvfp4", "fp8", "i8"):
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


def _concentrated_route_ids(expert0_routes: int, total_rows: int) -> torch.Tensor:
    flat = torch.ones(total_rows * 8, dtype=torch.int32)
    flat[:expert0_routes] = 0
    return flat.view(total_rows, 8)


@pytest.mark.parametrize("width,begin", [(96, 3424), (32, 3424)])
def test_checkpoint_concentrated_narrow_widths(checkpoint, width, begin):
    """Exercise partial half-tile widths (w=96, w=32) across sparse, mid (>=17), and wide (>=129) buckets."""
    device = require_b12x()
    from b12x.integration.cuteafd.ergo_mxfp4 import compile_ergo_mxfp4_partials_aot

    read, prefix, x, experts, _, _, _ = checkpoint
    assert len(experts) >= 2
    planes = _weights(read, prefix, experts, begin, width)
    encoded = _encode(x, "fp8")
    x_dec = _decode(encoded, "fp8", 8192).bfloat16()
    on_device = tuple(t.to(device) for t in planes)

    # Cover bucket 1 (mid: 17..96) with a trailing expert, bucket 2 (97..128),
    # bucket 3 (wide: 129..192) with a trailing expert, and wide ending at the final scratch row.
    cases = [
        _concentrated_route_ids(24, 4),    # 24 routes to e0 (mid) + 8 routes to e1 (next grouped rows)
        _concentrated_route_ids(100, 14),  # 100 routes to e0 (bucket 2) + 12 routes to e1
        _concentrated_route_ids(136, 19),  # 136 routes to e0 (wide) + 16 routes to e1
        _concentrated_route_ids(136, 17),  # 136 routes to e0 ending at the exact scratch boundary
    ]

    for format in ("bf16", "fp8", "nvfp4", "i8"):
        program = compile_ergo_mxfp4_partials_aot(slice_width=width, input_format="fp8", format=format)
        for route_ids in cases:
            m = route_ids.shape[0]
            repeats = torch.arange(m) % len(x)
            source = encoded[repeats].to(device)
            ids_dev = route_ids.to(device=device, dtype=torch.int32)
            mapped = torch.arange(m, dtype=torch.int32, device=device).view(torch.uint32)
            scratch = torch.full((program.scratch_bytes(m)["scratch"],), 0xA5, dtype=torch.uint8, device=device)
            expected = _reference(x_dec[repeats], route_ids, planes)
            wanted = _encode(expected, format)
            output = torch.empty_like(wanted, device=device)

            program.launch(source, ids_dev, *on_device, mapped, output, scratch, scalars=(m, m))
            observed = _decode(output.cpu(), format, 8192)
            oracle = _decode(wanted, format, 8192)
            assert torch.isfinite(observed).all() and (observed != 0).any()
            live_rows = oracle.abs().amax(dim=-1) > 0
            assert live_rows.any()
            if (~live_rows).any():
                assert (observed[~live_rows] == 0).all()
            min_cos = 0.999 if format != "nvfp4" else 0.995
            assert torch.nn.functional.cosine_similarity(
                observed[live_rows], oracle[live_rows], dim=-1).amin() > min_cos

            # Verify bitwise spec == decode invariance on representative rows (including trailing expert rows).
            one = torch.empty_like(output[:1])
            for r in sorted({0, m // 2, m - 1}):
                program.launch(source, ids_dev, *on_device, mapped[r:r + 1], one, scratch, scalars=(1, m))
                assert torch.equal(one, output[r:r + 1])


# (tile_m, tile_n, warp_m_cnt, warp_n_cnt) of every down regime that writes partials: sparse
# 16x128 / 4 warps, mid 96x64 and 128x64, wide 192x64 and the A4 K<=1024 wide 192x128 (64-column warps).
I8_TILES = ((16, 128, 1, 4), (96, 64, 3, 2), (128, 64, 4, 2), (192, 64, 6, 2), (192, 128, 6, 2))


def _i8_epilogue_probe(tile_m, tile_n, warp_m_cnt, warp_n_cnt):
    """The down projections' _EpilogueMixin "i8" epilogue over F32 accumulators loaded in the
    m16n8 fragment layout from a [rows, 8192] F32 tensor; tile row i stores pair perm[i]."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as cutlass_utils
    from cutlass import Float32, Int32, Int64, Uint8
    from b12x._lib.intrinsics import create_l2_evict_first_policy, shared_ptr_to_u32, st_shared_i32
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
    from b12x.integration.cuteafd.ergo_mxfp4 import (HIDDEN, _check_i8_tile, _compute_epi_bytes,
                                                      _EpilogueMixin, _view)
    from b12x.moe._shared.kernels.w4a16.expert_partial import PartialWriter

    class Probe(_EpilogueMixin):
        def __init__(self):
            self.writer, self.n, self.up = PartialWriter(HIDDEN, "i8"), HIDDEN, False
            self.tile_m, self.tile_n = tile_m, tile_n
            self.warp_m_cnt, self.warp_n_cnt = warp_m_cnt, warp_n_cnt
            self.threads = 32 * warp_m_cnt * warp_n_cnt
            self.warp_rows, self.warp_cols = tile_m // warp_m_cnt, tile_n // warp_n_cnt
            self.m_tiles, self.n_tiles = self.warp_rows // 16, self.warp_cols // 8
            self.frags = 4 * self.m_tiles * self.n_tiles
            self.smem_fp32_epi, self.evict_out = False, True
            _check_i8_tile(self)
            self.epi_bytes = _compute_epi_bytes(False, tile_m, tile_n, self.warp_cols, "i8")

        def _storage(self):
            class Storage:
                pass
            Storage.__annotations__ = {
                "ring": cute.struct.Align[cute.struct.MemRange[Uint8, self.epi_bytes], 128],
                "pairs": cute.struct.Align[cute.struct.MemRange[Int32, self.tile_m], 16],
            }
            return cute.struct(Storage)

        @cute.jit
        def __call__(self, x: cute.Pointer, perm: cute.Pointer, out: cute.Pointer, rows: Int32,
                     stream: cuda.CUstream):
            self.kernel(_view(x), _view(perm), out, rows, self._storage()).launch(
                grid=(HIDDEN // tile_n, (rows + Int32(tile_m - 1)) // Int32(tile_m), 1),
                block=(self.threads, 1, 1), stream=stream)

        @cute.kernel
        def kernel(self, x, perm, out: cute.Pointer, rows: Int32, Storage: cutlass.Constexpr):
            storage = cutlass_utils.SmemAllocator().allocate(Storage)
            n_blk, m_blk, _ = cute.arch.block_idx()
            tidx = Int32(cute.arch.thread_idx()[0])
            warp, lane = tidx // Int32(32), tidx % Int32(32)
            warp_m, warp_n = warp // Int32(self.warp_n_cnt), warp % Int32(self.warp_n_cnt)
            q, c = lane // Int32(4), lane % Int32(4)
            ring = shared_ptr_to_u32(storage.ring.data_ptr())
            pair_smem = shared_ptr_to_u32(storage.pairs.data_ptr())
            n0 = Int32(n_blk) * Int32(self.tile_n)
            first = Int32(m_blk) * Int32(self.tile_m)
            live = cutlass.min(rows - first, Int32(self.tile_m))
            if tidx < live:
                st_shared_i32(pair_smem + tidx * Int32(4), Int32(perm[Int64(first + tidx)]))
            acc = cute.make_rmem_tensor((self.frags,), Float32)
            for mt in cutlass.range_constexpr(self.m_tiles):
                for half in cutlass.range_constexpr(2):
                    r = warp_m * Int32(self.warp_rows) + Int32(16 * mt + 8 * half) + q
                    for nt in cutlass.range_constexpr(self.n_tiles):
                        for j in cutlass.range_constexpr(2):
                            f = 4 * (self.n_tiles * mt + nt) + 2 * half + j
                            col = n0 + warp_n * Int32(self.warp_cols) + Int32(8 * nt + j) + Int32(2) * c
                            acc[f] = Float32(0.0)
                            if first + r < rows:
                                acc[f] = Float32(x[Int64(first + r) * Int64(HIDDEN) + Int64(col)])
            cute.arch.sync_threads()
            self._epilogue(ring, pair_smem, acc, out, out, Int64(first), n0, live,
                           warp_m * Int32(self.warp_rows) < live, warp_m, warp_n, q, c, lane, tidx,
                           create_l2_evict_first_policy())

    probe = Probe()
    return compile_program(
        probe, name=f"ergo_mxfp4_i8_epilogue_probe_{tile_m}x{tile_n}_{warp_m_cnt}x{warp_n_cnt}",
        operands=(Operand("x", torch.float32, "[rows,8192]"),
                  Operand("perm", torch.int32, "[rows]", align=4),
                  Operand("out", torch.uint8, f"[rows,{probe.writer.stride}]", "out")),
        scalars=(Scalar("rows"),), key=(tile_m, tile_n, warp_m_cnt, warp_n_cnt))


@pytest.mark.parametrize("tile", I8_TILES, ids=lambda t: "x".join(map(str, t)))
def test_i8_epilogue_matches_group_codec(tile):
    """The MXFP4 down epilogue's "i8" record is the shared group codec's, byte for byte: against the
    Torch oracle (quantize_group64_asym_torch) and the PartialWriter.store_integer GPU oracle, on
    random rows at 2^-20..2^20, zero / constant / one-sided groups, NaN, +-Inf, +-FLT_MAX, +-0.0 and
    subnormals, with a partial last tile and a permuted pair map."""
    from .._reference.host_stable import randn
    from ._partial_writer_oracle import compile_partial_writer_oracle_aot
    from .test_cuteafd_tp_replies import _fill_nonfinite_and_edge_routes, _no_flush_denormal
    device = require_b12x()
    tile_m = tile[0]
    with _no_flush_denormal():
        gen = torch.Generator().manual_seed(590 + sum(tile))
        rows = 2 * tile_m + 5
        x = randn(rows, 8192, generator=gen)
        x *= torch.exp2(torch.randint(-20, 21, (rows, 1), generator=gen).float())
        x[:, 64:128] = 0.0                       # a zero group on every row
        x[:, 128:192] = 0.75                     # a constant (one-sided) group
        x[:, 192:256] = -x[:, 192:256].abs()     # a negative-only group
        x[3, :] = -0.0
        x[4, :4096] = 2.0 ** -140                 # subnormals
        _fill_nonfinite_and_edge_routes(x[8:16].view(1, 8, 8192), gen)
        perm = torch.randperm(rows, generator=gen).int()
        program = _i8_epilogue_probe(*tile)
        out = torch.full((rows, 8576), 0xA5, dtype=torch.uint8, device=device)
        program.launch(x.to(device), perm.to(device), out, scalars=(rows,))
        oracle = compile_partial_writer_oracle_aot(width=8192, topk=1, format="i8")
        want_gpu = torch.full((rows, 1, 8576), 0x5A, dtype=torch.uint8, device=device)
        oracle.launch(x.view(rows, 1, 8192).to(device), want_gpu, scalars=(rows,))
        torch.cuda.synchronize()
        got = out.cpu()[perm.long()]  # tile row i was stored at pair perm[i]
        assert torch.equal(got, _encode(x, "i8")), tile
        assert torch.equal(got, want_gpu.cpu().view(rows, 8576)), tile


def test_smem_fp32_up_epilogue_partial_64_col_tile(checkpoint):
    """Directly verify _EpilogueMixin's FP32 SMEM up epilogue guards col < n on a 64-col tile with w=96."""
    import cuda.bindings.driver as cuda
    import cutlass.cute as cute
    from cutlass import Int32, Int64, Uint8

    device = require_b12x()
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
    from b12x.integration.cuteafd.ergo_mxfp4 import (
        EXPERTS,
        HIDDEN,
        TOPK,
        ErgoMxfp4Partials,
        _TiledMxfp4Projection,
        _aligned,
        _tiles,
        _view,
    )
    from b12x.integration.cuteafd._fp8_moe_kernels import META_HEAD
    from b12x.moe._shared.kernels.w4a16.expert_partial import PartialWriter

    width, begin = 96, 3424
    read, prefix, x, experts, _, _, _ = checkpoint
    up, us, _, _ = _weights(read, prefix, experts, begin, width)
    encoded = _encode(x, "fp8")
    x_dec = _decode(encoded, "fp8", 8192).bfloat16()

    class _SmemFp32UpProbe:
        def __init__(self):
            self.partials = ErgoMxfp4Partials(width, "fp8", "bf16", max_rows=32)
            # warp_cols = 64 // 4 = 16 < 32 forces smem_fp32_epi=True on a 64-col tile where 96 % 64 == 32.
            self.proj = _TiledMxfp4Projection(
                k=HIDDEN, n=width, up=True, writer=PartialWriter(HIDDEN, "bf16"),
                tile_m=32, tile_n=64, k_block=256, stages=2,
                bucket_lo=1, bucket_hi=2, warp_m_cnt=1, warp_n_cnt=4,
                use_l2_evict=True, evict_out=True, preload_up_sfb=True,
            )
            assert self.proj.smem_fp32_epi is True

        @cute.jit
        def __call__(self, x_ptr: cute.Pointer, ids_ptr: cute.Pointer, up_ptr: cute.Pointer,
                     us_ptr: cute.Pointer, row_map: cute.Pointer, act_out: cute.Pointer,
                     act_sf_out: cute.Pointer, indices_out: cute.Pointer, scratch: cute.Pointer,
                     region_rows: Int32, rows: Int32, stream: cuda.CUstream):
            pairs = region_rows * Int32(TOPK)
            at = Int64(scratch.toint())
            meta = cute.make_ptr(Int32, at, cute.AddressSpace.gmem, assumed_align=16)
            at += _aligned(Int64(META_HEAD + 3 * EXPERTS + _tiles(32 * TOPK)) * Int64(4))
            compact = cute.make_ptr(Int32, at, cute.AddressSpace.gmem, assumed_align=16)
            at += _aligned(Int64(pairs) * Int64(4))
            packed = cute.make_ptr(Uint8, at, cute.AddressSpace.gmem, assumed_align=16)
            at += _aligned(Int64(region_rows) * Int64(HIDDEN // 2))
            scales = cute.make_ptr(Uint8, at, cute.AddressSpace.gmem, assumed_align=16)
            self.partials.prep(ids_ptr, row_map, meta, indices_out, compact, region_rows, rows, stream)
            self.partials.quantize_input(x_ptr, _view(row_map), packed, scales, rows).launch(
                grid=(HIDDEN // 512, region_rows, 1), block=(128, 1, 1), stream=stream)
            self.proj(packed, scales, up_ptr, us_ptr, meta, indices_out, act_out, act_sf_out, Int32(4), stream)

    probe = _SmemFp32UpProbe()
    program = compile_program(
        probe,
        name="ergo_mxfp4_smem_fp32_up_w96_probe",
        operands=(
            Operand("x", torch.uint8, "[rows,8448]"),
            Operand("ids", torch.int32, "[rows,8]", align=4),
            Operand("up", torch.uint8, f"[256,{width},4096]"),
            Operand("up_scale", torch.uint8, f"[256,{width},256]"),
            Operand("row_map", torch.uint32, "[region_rows]", align=4),
            Operand("act_out", torch.uint8, f"[pairs,{width // 2}]", "out"),
            Operand("act_sf_out", torch.uint8, f"[pairs,{width // 32}]", "out", align=1),
            Operand("indices_out", torch.int32, "[pairs]", "out", align=16),
            Operand("scratch", torch.uint8, "[scratch_bytes]", "scratch"),
        ),
        scalars=(Scalar("region_rows"), Scalar("rows")),
        key=("smem_fp32_up_probe", width),
        geometry=dict(width=width),
    )

    m = 3  # 24 routes all to expert 0 (>= 17 -> bucket 1)
    pairs = m * 8
    repeats = torch.arange(m) % len(x)
    source = encoded[repeats].to(device)
    route_ids = torch.zeros((m, 8), dtype=torch.int32, device=device)
    mapped = torch.arange(m, dtype=torch.int32, device=device).view(torch.uint32)
    scratch = torch.zeros(1 << 20, dtype=torch.uint8, device=device)
    indices_out = torch.empty((pairs,), dtype=torch.int32, device=device)

    # 1. Sentinel tail rows prove columns 96..127 do not overwrite subsequent rows.
    act_padded = torch.full((pairs + 4, width // 2), 0xA5, dtype=torch.uint8, device=device)
    act_sf_padded = torch.full((pairs + 4, width // 32), 0xA5, dtype=torch.uint8, device=device)
    program.launch(source, route_ids, up.to(device), us.to(device), mapped,
                   act_padded, act_sf_padded, indices_out, scratch, scalars=(m, m))
    torch.cuda.synchronize()
    assert (act_padded[pairs:] == 0xA5).all()
    assert (act_sf_padded[pairs:] == 0xA5).all()

    x_q = _oracle_quant(x_dec[repeats])[2].float()
    u_ref = (x_q @ dequant(up[0], us[0]).float().T).bfloat16()
    act_ref_by_row = _oracle_quant(u_ref.relu().square())[2].float()
    row_src = indices_out.cpu().long() // 8
    act_ref = act_ref_by_row[row_src]
    act_obs = dequant(act_padded[:pairs].cpu(), act_sf_padded[:pairs].cpu()).float()
    assert torch.isfinite(act_obs).all() and (act_obs != 0).any()
    assert torch.nn.functional.cosine_similarity(act_obs, act_ref, dim=-1).amin() > 0.999

    # 2. Exact-sized buffers catch any OOB write past row pairs-1 under compute-sanitizer.
    act_exact = torch.empty((pairs, width // 2), dtype=torch.uint8, device=device)
    act_sf_exact = torch.empty((pairs, width // 32), dtype=torch.uint8, device=device)
    indices_exact = torch.empty((pairs,), dtype=torch.int32, device=device)
    program.launch(source, route_ids, up.to(device), us.to(device), mapped,
                   act_exact, act_sf_exact, indices_exact, scratch, scalars=(m, m))
    torch.cuda.synchronize()
    act_exact_obs = dequant(act_exact.cpu(), act_sf_exact.cpu()).float()
    act_exact_ref = act_ref_by_row[indices_exact.cpu().long() // 8]
    assert torch.nn.functional.cosine_similarity(act_exact_obs, act_exact_ref, dim=-1).amin() > 0.999


@pytest.mark.parametrize("format", ("bf16", "nvfp4", "fp8", "nvfp4r", "i8", "i8r"))
def test_checkpoint_combine(checkpoint, format):
    device = require_b12x()
    from b12x.integration.cuteafd.ergo_tp import compile_ergo_tp_combine_aot
    read, prefix, x, experts, ids, local, gamma = checkpoint
    scale = read(prefix + "expert_output_norm.scale")
    # Two actual adjacent TP6 ranks, including the K32 tail.
    parts = [_reference(x, local, _weights(read, prefix, experts, start, 672))
             for start in (2752, 3424)]
    mapped = torch.tensor([1, 0], dtype=torch.uint32, device=device)
    encoded = [_encode(p, format) for p in parts]
    expected = _routed_reference([_decode(p, format, 8192) for p in encoded], scale, ids, gamma,
                                 rotated=format == "i8r")
    data = [p.flip(0).to(device) for p in encoded]
    table = _rank_regions(data)
    out = torch.empty_like(expected, device=device)
    program = compile_ergo_tp_combine_aot(format=format)
    operands = (ids.to(device=device, dtype=torch.uint32), gamma.to(device), scale.to(device), out)
    program.launch(table, mapped, *operands, scalars=(2, 2, 2))
    difference = (out.cpu().float() - expected.float()).abs()
    where = difference.flatten().argmax().item()
    row, column = divmod(where, 8192)
    sums = [(sum(_decode(p, format, 8192)[row, route, column].item() for p in encoded),
             [_decode(p, format, 8192)[row, route, column].item() for p in encoded]) for route in range(ids.shape[1])]
    assert torch.equal(out.cpu(), expected), (int((difference > 0).sum()), float(difference.max()), row, column,
        out[row, column].item(), expected[row, column].item(), sums)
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
        torch.where((masked_ids >= 0) & (masked_ids < 256), gamma, 0.0), rotated=format == "i8r",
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
    for format in ("bf16", "nvfp4", "fp8", "nvfp4r", "i8", "i8r"):
        wire = [_decode(_encode(p, format), format, 8192) for p in parts]
        summed = wire[0] + wire[1]
        summed = (_rotation(summed, inverse=True) if format == "i8r" else summed).bfloat16().float()
        normalized = torch.nn.functional.rms_norm(summed, (8192,), eps=1e-12)
        routed = (((normalized * scale[ids]).bfloat16().float() * gamma[..., None]).sum(1)).bfloat16()
        canonical = _routed_reference(wire, scale, ids, gamma, rotated=format == "i8r")
        # PyTorch may use a different F32 RMS tree. Compare the BF16 outputs.
        assert canonical.count_nonzero() and torch.isfinite(canonical).all()
        torch.testing.assert_close(canonical, routed, rtol=2**-7, atol=2**-14)
