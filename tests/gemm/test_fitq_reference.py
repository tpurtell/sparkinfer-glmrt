"""FITQ 2.0 dense geometry and kernel route contracts."""
import pytest

from tests._reference import fitq2_trellis as ref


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

def test_fitq_reachable_kernels_take_the_codec_and_other_routes_refuse():
    """No kernel FITQ can reach decodes with the bare MUL1 flag; the other routes fail closed."""
    pytest.importorskip("cutlass")
    import ast
    import inspect
    import textwrap
    from b12x.gemm.trellis_linear._fitq_linear import FitqTrellisLinear
    from b12x.gemm.trellis_linear._native import NativeTrellisLinear

    decode_calls = ("decode_tile", "decode_tile_k8", "_decode_k8_words_shfl", "_decode_k6_pair_shfl",
                    "_dequant_k8_words_to_half2x4")
    for name in ("multiply", "multiply_wide", "multiply_grouped", "multiply_wide_grouped",
                 "multiply_k8_wide", "multiply_k8_opt_narrow", "multiply_k8_opt_16",
                 "_prefill_produce_tile_k8"):
        source = inspect.getsource(inspect.unwrap(getattr(NativeTrellisLinear, name)))
        # A MUL1 scheduling guard is legitimate. The decode calls themselves must use the codec.
        calls = [node for node in ast.walk(ast.parse(textwrap.dedent(source)))
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                 and node.func.id in decode_calls]
        assert calls, name
        for call in calls:
            assert "self.codec" in ast.unparse(call) and "self.mul1" not in ast.unparse(call), name
    for name in ("_prefill_produce_tile_generic", "_prefill_produce_tile_k6"):
        source = inspect.getsource(inspect.unwrap(getattr(NativeTrellisLinear, name)))
        # FITQ 2.0: the FITQ branches load four words per split tile and decode with the 2.0 lane decoder.
        assert "self.fitq is not None" in source and "fitq2_split_decode" in source, name
    for name in ("_generic_call", "_decode", "_decode_existing", "_gemini_decode", "_decode_k6",
                 "_decode_k6_astra", "_launch_parallel_k128", "_launch_head_tile", "_launch_p128_swizzled",
                 "_launch_p128x96_swizzled", "_launch_p64_swizzled", "call_static_prefill"):
        assert hasattr(NativeTrellisLinear, name), name
        with pytest.raises(ValueError, match="no FITQ decode"):
            getattr(FitqTrellisLinear, name)(None)


def test_dense_srow_geometry_and_payload_size():
    pytest.importorskip("cutlass")
    from b12x.gemm.trellis_linear._fitq import FITQ_BITS, dense_unit_bits, fitq_payload_bytes
    from b12x.integration.cuteafd.trellis_linear import geometry

    k, n = 1152, 256
    for codebook, bits in FITQ_BITS.items():
        tiles = k * n // 256 * ref.dense_tile_words(codebook) * 4
        assert fitq_payload_bytes(k, n, codebook) == tiles + 4 * n
        g = geometry(k, n, codebook=codebook, bits=bits)
        if bits > 8:
            assert g["bits"] == ref.DENSE_BITS[codebook]
            assert dense_unit_bits(codebook) == ref.code_spec(ref.DENSE_CODE[codebook]).unit_bits - (1 << 23)
            with pytest.raises(ValueError):
                geometry(k, n, codebook=codebook, bits=5)
        grouped = geometry(k, n, codebook=codebook, bits=bits, groups=4)
        assert tuple(g.values()) != tuple(grouped.values())
