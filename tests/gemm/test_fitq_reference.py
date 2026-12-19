"""CPU gates of the MC-FITQ oracle against the FITQ format's published vectors."""
import numpy as np
import pytest
import torch

from tests._reference import fitq_trellis as ref

# FORMAT.md section 6.8 (CC BY 4.0): xorshift32 stream words, first values, sums.
VECTORS = {
    "fitq_t4": dict(
        q=[32, 31, 20, 36, 16, 31, 45, 43, 21, 28, 22, 14, 34, 26, 31, 39,
           36, 29, 31, 33, 37, 17, 30, 40, 17, 39, 31, 23, 26, 39, 26, 25,
           25, 39, 42, 34, 14, 12, 24, 22, 22, 26, 25, 23, 48, 36, 36, 47,
           17, 25, 20, 27, 18, 30, 11, 20, 31, 52, 29, 33, 36, 39, 31, 13],
        total=7444, check=0x000E8E63,
        w=[0x3E0F8FFF, 0x3DCD16DA, 0xBEAE536D, 0x3E99D124, 0xBF002E49, 0x3DCD16DA, 0x3F2932DA, 0x3F14B092]),
    "fitq_t6": dict(
        q=[102, 110, 116, 167, 91, 120, 156, 160, 107, 121, 118, 98, 131, 118, 119, 150,
           155, 77, 98, 121, 136, 92, 124, 154, 64, 154, 120, 60, 99, 169, 108, 64,
           129, 150, 148, 127, 57, 81, 111, 78, 130, 140, 109, 90, 153, 133, 138, 182,
           104, 113, 113, 135, 56, 94, 73, 86, 111, 187, 149, 177, 118, 138, 88, 72],
        total=29236, check=0x0038D490,
        w=[0xBE03C81C, 0xBCFB0341, 0x3D2FB57B, 0x3F2B009E, 0xBE86EB59, 0x3DBC4270, 0x3F087CF8, 0x3F1509EF]),
}


def _xorshift_words(count):
    x, out = 0x12345678, []
    for _ in range(count):
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        out.append(x)
    return out


def _interleave(words, codebook):
    """FITQ ``C`` then ``F`` word order to the MC tile order."""
    coarse, fine = words[:16], words[16:]
    per = len(fine) // 16
    tile = []
    for j in range(16):
        tile.append(coarse[j])
        tile.extend(fine[per * j:per * j + per])
    return np.array(tile, dtype="<u4").tobytes()


@pytest.mark.parametrize("codebook", ["fitq_t4", "fitq_t6"])
def test_split_trellis_matches_format_vectors(codebook):
    vector = VECTORS[codebook]
    data = _interleave(_xorshift_words(8 * ref.BITS[codebook]), codebook)
    q = ref.decode_codes(data, codebook)[0]
    assert q[:64].tolist() == vector["q"]
    assert int(q.sum()) == vector["total"]
    assert int((q * torch.arange(1, 257)).sum()) & 0xFFFFFFFF == vector["check"]
    srow = torch.tensor([0x3555], dtype=torch.int16).view(torch.float16)
    weight = ref.format_weight(q[:8], srow.expand(8), codebook)
    assert (weight.view(torch.int32).to(torch.int64) & 0xFFFFFFFF).tolist() == vector["w"]
    # Both orders round twice, so the engine's folded scale is within two FP32 ulps.
    fragments = ref.engine_fragments(data, codebook)[0].to(torch.float32)
    engine = fragments * ref.engine_scale(srow, codebook)
    exact = ref.format_weight(q, srow.expand(256), codebook)
    assert (engine.view(torch.int32) - exact.view(torch.int32)).abs().max() <= 2


@pytest.mark.parametrize("codebook", ["fitq_t4", "fitq_t6", "fitq_q4k6"])
def test_all_zero_stream_decodes_to_zero_codes(codebook):
    assert not ref.decode_codes(bytes(32 * ref.BITS[codebook]), codebook).any()


def test_plain8_is_the_tile_bytes():
    data = bytes(range(256))
    assert ref.decode_codes(data, "fitq_plain8")[0].tolist() == list(range(256))
    assert ref.engine_fragments(data, "fitq_plain8")[0].tolist() == [u - 128 for u in range(256)]


def test_value_order_is_the_tensor_core_order():
    matrix = ref.tile_matrix(torch.arange(256).reshape(1, 256))[0]
    for lane in range(32):
        r, c = 2 * (lane % 4), lane // 4
        positions = ((r, c), (r+1, c), (r+8, c), (r+9, c), (r, c+8), (r+1, c+8), (r+8, c+8), (r+9, c+8))
        assert [int(matrix[row, col]) for row, col in positions] == list(range(8 * lane, 8 * lane + 8))


@pytest.mark.parametrize("bits,codebook", [(4, "fitq_t6"), (6, "fitq_t6"), (6, "fitq_plain8"), (8, "fitq_t4"), (5, "fitq_t4"), (4, "fitq_q4k6"),
                                           (8, "fitq_q4k6")])
def test_geometry_rejects_mismatched_fitq_bitrate(bits, codebook):
    pytest.importorskip("cutlass")
    from b12x.integration.cuteafd.trellis_linear import geometry
    with pytest.raises(ValueError):
        geometry(1152, 256, bits=bits, codebook=codebook)


@pytest.mark.parametrize("codebook", ["fitq", "fitq_t5", "FITQ_T4", "t4"])
def test_geometry_rejects_unknown_fitq_codebook(codebook):
    pytest.importorskip("cutlass")
    from b12x.integration.cuteafd.trellis_linear import geometry
    with pytest.raises(ValueError):
        geometry(1152, 256, bits=4, codebook=codebook)


@pytest.mark.parametrize("codebook", ["fitq_t4", "fitq_t6", "fitq_plain8"])
def test_oracle_matches_quantizer_golden_tiles(codebook):
    """The quantizer's golden tiles (its own reference decoder) decode to the same codes."""
    import base64
    import json
    from pathlib import Path
    path = Path(ref.__file__).parent / "data" / "mc_fitq_golden_decode.json"
    golden = json.loads(path.read_text())["decode"][codebook]
    tile = base64.b64decode(golden["tile_int16_b64"])
    assert len(tile) == 32 * ref.BITS[codebook]
    if codebook == "fitq_plain8":
        expected = np.frombuffer(base64.b64decode(golden["q_i16_b64"]), dtype="<i2")
        assert ref.engine_fragments(tile, codebook)[0].tolist() == expected.tolist()
    else:
        expected = np.frombuffer(base64.b64decode(golden["q_u8_b64"]), dtype=np.uint8)
        assert ref.decode_codes(tile, codebook)[0].tolist() == expected.tolist()


def test_q4k6_oracle_matches_quantizer_golden_tiles():
    """64 golden tiles (a stream, zeros, ones, the largest codes, random): codes and the rotated matrix."""
    golden = ref.q4k6_golden()
    assert (golden["code"], golden["marker"], golden["centre"]) == ("fitq_q4k6", 1046, ref.CENTRE["fitq_q4k6"])
    assert int(golden["unit_f32_hex"], 16) == ref.UNIT_BITS["fitq_q4k6"]
    q = ref.decode_codes(golden["trellis_i16"], "fitq_q4k6")
    assert q.flatten().tolist() == list(golden["q_u8"])
    assert (int(q[1].max()), int(q[3].max())) == (0, 240)
    srow = torch.frombuffer(bytearray(golden["srow_f16"]), dtype=torch.float16)
    rotated = torch.frombuffer(bytearray(golden["rotated_f32"]), dtype=torch.float32).reshape(128, 128)
    matrix = ref.tile_matrix(q).reshape(8, 8, 16, 16).permute(0, 2, 1, 3).reshape(128, 128)
    assert torch.equal(ref.format_weight(matrix, srow[None, :], "fitq_q4k6"), rotated)
    # The engine folds unit and srow first: within two FP32 ulps of the format's order.
    fragments = ref.tile_matrix(ref.engine_fragments(golden["trellis_i16"], "fitq_q4k6"))
    assert int(fragments.min()) >= -120 and int(fragments.max()) <= 120
    engine = (fragments.reshape(8, 8, 16, 16).permute(0, 2, 1, 3).reshape(128, 128).to(torch.float32)
              * ref.engine_scale(srow, "fitq_q4k6")[None, :])
    assert (engine.view(torch.int32) - rotated.view(torch.int32)).abs().max() <= 2


def test_q4k6_code_bounds():
    """``q`` stays a byte: lane 0 depends on one stream byte per step and tops out at 228, the others at 240."""
    nib = lambda v: (v & 15) + (v >> 4)
    lane0 = max(3 * (nib(x * ref.K0[i] & 255) + nib(x * ref.K1[i] & 255)) + 4 * 15 for i in range(4) for x in range(256))
    assert lane0 == 228
    q = ref.decode_codes(ref.q4k6_golden()["trellis_i16"], "fitq_q4k6").reshape(-1, 4)
    assert int(q[:, 0].max()) <= lane0 and int(q.max()) == 3 * 60 + 4 * 15 == 240


def test_fitq_reachable_kernels_take_the_codec_and_other_routes_refuse():
    """No kernel FITQ can reach decodes with the bare MUL1 flag; the other routes fail closed."""
    pytest.importorskip("cutlass")
    import inspect
    from b12x.gemm.trellis_linear._fitq_linear import FitqTrellisLinear
    from b12x.gemm.trellis_linear._native import NativeTrellisLinear

    decode_calls = ("decode_tile(", "decode_tile_k8(", "_decode_k8_words_shfl(", "_decode_k6_pair_shfl(",
                    "_dequant_k8_words_to_half2x4(")
    for name in ("multiply", "multiply_wide", "multiply_grouped", "multiply_wide_grouped",
                 "multiply_k8_wide", "multiply_k8_opt_narrow", "multiply_k8_opt_16",
                 "_prefill_produce_tile_k8"):
        source = inspect.getsource(inspect.unwrap(getattr(NativeTrellisLinear, name)))
        assert any(call in source for call in decode_calls), name
        assert "self.mul1" not in source, name
    for name in ("_prefill_produce_tile_generic", "_prefill_produce_tile_k6"):
        source = inspect.getsource(inspect.unwrap(getattr(NativeTrellisLinear, name)))
        assert source.count("self.fitq is not None") == 2, name
    for name in ("_generic_call", "_decode", "_decode_existing", "_gemini_decode", "_decode_k6",
                 "_decode_k6_astra", "_launch_parallel_k128", "_launch_head_tile", "_launch_p128_swizzled",
                 "_launch_p128x96_swizzled", "_launch_p64_swizzled", "call_static_prefill"):
        assert hasattr(NativeTrellisLinear, name), name
        with pytest.raises(ValueError, match="no FITQ decode"):
            getattr(FitqTrellisLinear, name)(None)


def test_dense_srow_geometry_and_payload_size():
    pytest.importorskip("cutlass")
    from b12x.gemm.trellis_linear._fitq import FITQ_BITS, dense_unit_bits, fitq_payload_bytes
    from b12x.integration.cuteafd.trellis_linear import fused_geometry, geometry

    k, n = 1152, 256
    for codebook, bits in FITQ_BITS.items():
        tiles = k * n // 256 * ref.TILE_WORDS[codebook] * 4
        assert fitq_payload_bytes(k, n, codebook) == tiles + 2 * n
        assert fitq_payload_bytes(k, n, codebook, fitq_srow_bytes=4) == tiles + 4 * n
        g = geometry(k, n, codebook=codebook, bits=bits, fitq_srow_bytes=4)
        assert g["fitq_srow_bytes"] == 4
        if codebook in ref.DENSE_PLANAR:
            assert g["bits"] == ref.DENSE_PLANAR[codebook]
            assert dense_unit_bits(codebook) == ref.UNIT_BITS[codebook] - (1 << 23)
            with pytest.raises(ValueError):
                geometry(k, n, codebook=codebook, bits=5)
        grouped = geometry(k, n, codebook=codebook, bits=bits, groups=4)
        assert tuple(g.values()) != tuple(grouped.values())
    for build in (geometry, fused_geometry):
        for invalid in (1, 3, 4.0, None):
            with pytest.raises(ValueError, match="fitq_srow_bytes"):
                build(k, n, bits=8, codebook="fitq_plain8", fitq_srow_bytes=invalid)
        with pytest.raises(ValueError, match="FITQ"):
            build(k, n, bits=8, codebook="mul1", fitq_srow_bytes=4)
