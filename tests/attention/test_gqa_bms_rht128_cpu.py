"""CPU preparation of the rotated BMS path (no device or quality claim).

Uses the existing #403 generator, exact K1/BMS Torch record/seal oracles
and #424 FP32-emulation stage order. Device bitwise gates remain separate.

Rotation semantics (matching CuteAFD #486):
- ``i4mr`` rotates Q, K (``k_signs``), and V (``v_signs``).
- ``i8:i4mr`` rotates V ONLY (``v_signs``; Q and INT8 K remain unrotated,
  and ``k_signs`` is omitted).
"""
from __future__ import annotations

import pytest
import torch

from b12x.attention._shared.gqa_bms_rht128 import (
    rotated_bms_base_format,
    rotated_bms_rotates_k,
)
from b12x.attention._shared.gqa_int_cache import integer_page_layout, integer_record_layout
from b12x.attention._shared.kv_int_quant import (
    pack_gqa_record_torch,
    seal_gqa_bms_page_torch,
    unpack_gqa_bms_page_torch,
)
from b12x.attention._shared.rht128 import (
    rht128_fp32_emulate,
    rht128_reference,
    rht128_seed,
    rht128_signs,
)
from b12x.integration.cuteafd._common import MIMO_V2_FLASH
from .test_gqa_bms_sealkv_i4 import _make_bms_test_kv, _ref_causal_gqa_attention


def test_contig8_two_warp_blocks_are_exact_permutations():
    # Mirror the source and destination lane calculations in the Qwen
    # producer. Every old register must be visited once, including block 1.
    old = torch.arange(256).reshape(32, 8)
    blocks = torch.empty((2, 32, 4), dtype=old.dtype)
    for b in range(2):
        for lane in range(32):
            for j in range(4):
                blocks[b, lane, j] = old[lane // 2 + 16 * b, j + 4 * (lane % 2)]
    assert torch.equal(blocks.reshape(-1), torch.arange(256))
    restored = torch.empty_like(old)
    for lane in range(32):
        for j in range(8):
            restored[lane, j] = blocks[lane // 16, 2 * (lane % 16) + j // 4, j % 4]
    assert torch.equal(old, restored)


@pytest.mark.parametrize("fmt", ["i4mr", "i8:i4mr"])
@pytest.mark.parametrize("dim", [128, 256])
@pytest.mark.parametrize("layout", ["strided32", "contig4"])
def test_composed_bms_reference(fmt, dim, layout):
    """Open and sealed paths consume identical rotated rounded inputs.

    ``i4mr`` rotates Q, K, and V; ``i8:i4mr`` rotates V only (Q and INT8 K stay
    unrotated). Verify finite selected O and orthogonal reference relation in
    FP64, not the quant error improvement itself.
    """
    device = torch.device("cpu")
    k, v = _make_bms_test_kv(64, 2, dim, dim, device=device, seed=403)
    q, _ = _make_bms_test_kv(64, 4, dim, 0, device=device, seed=404)
    ks = rht128_signs(dim, rht128_seed(3, "k"))
    vs = rht128_signs(dim, rht128_seed(3, "v"))
    rot = lambda x, signs: rht128_fp32_emulate(x, signs, layout=layout).to(torch.bfloat16)
    rotates_k = rotated_bms_rotates_k(fmt)
    kr = rot(k, ks) if rotates_k else k
    qr = rot(q, ks) if rotates_k else q
    vr = rot(v, vs)
    # CPU-only invariance through a smaller shared prefix; no choice depends
    # on live row count, staging mode, or active mask.
    for rows in (1, 3, 15, 16, 17, 63):
        assert torch.equal((rot(k[:rows], ks) if rotates_k else k[:rows]), kr[:rows])
        assert torch.equal(rot(v[:rows], vs), vr[:rows])
        assert torch.equal((rot(q[:rows], ks) if rotates_k else q[:rows]), qr[:rows])
    base = rotated_bms_base_format(fmt, dim, dim)
    rec = integer_record_layout(2, dim, dim, base)
    page = integer_page_layout(2, dim, dim, base)
    open_records = pack_gqa_record_torch(kr, vr, rec)
    # Construct explicitly open page with the oracle's zeroed header bytes;
    # the runtime must initialize these before publishing an open record.
    open_page = torch.cat(
        (
            open_records.flatten(),
            torch.full((page.page_stride_bytes - open_records.numel(),), 0, dtype=torch.uint8),
        )
    )
    sealed = seal_gqa_bms_page_torch(kr, vr, rec)
    assert sealed.numel() == page.page_stride_bytes
    # Seal from copies of the same BF16 staging/launch rows, not from the
    # quantized open record or from pre-RHT values.
    assert torch.equal(sealed, seal_gqa_bms_page_torch(kr.clone(), vr.clone(), rec))
    for record_bytes in (open_page, sealed):
        kd, vd = unpack_gqa_bms_page_torch(record_bytes, rec)
        out = _ref_causal_gqa_attention(qr, kd, vd, cache_len=64)
        restored = rht128_fp32_emulate(out, vs, inverse=True, layout="strided32")
        fp64 = rht128_reference(out, vs, inverse=True)
        assert torch.isfinite(restored).all()
        # #424 8u ||x||_1 bound for one normalized inverse.
        norm = out.double().abs().reshape(64, 4, dim // 128, 128).sum(-1, keepdim=True)
        err = (restored.double() - fp64).abs().reshape(64, 4, dim // 128, 128)
        assert torch.all(err <= 8 * 2.0**-24 * norm)
        assert torch.equal(
            rht128_fp32_emulate(out[:17], vs, inverse=True, layout="strided32"),
            restored[:17],
        )


def test_refuse_incomplete_mimo_rotation_and_unregistered_formats():
    assert rotated_bms_rotates_k("i4mr") is True
    assert rotated_bms_rotates_k("i8:i4mr") is False
    with pytest.raises(ValueError, match="not an RHT"):
        rotated_bms_rotates_k("i4m")

    # Asymmetric MiMo (k_dim=192, v_dim=128): i4mr must refuse 192-dim K, while
    # V-only i8:i4mr leaves INT8 K unrotated and admits 128-dim BMS V (matching CuteAFD format.rs).
    with pytest.raises(ValueError, match="128/256"):
        rotated_bms_base_format("i4mr", MIMO_V2_FLASH.qk_head_dim, MIMO_V2_FLASH.v_head_dim)
    assert rotated_bms_base_format("i8:i4mr", MIMO_V2_FLASH.qk_head_dim, MIMO_V2_FLASH.v_head_dim) == "i8:i4m"

    for fmt in ("i4mr", "i8:i4mr"):
        # Incomplete V head dim is always refused for both formats.
        with pytest.raises(ValueError, match="128/256"):
            rotated_bms_base_format(fmt, 128, 192)
        # Existing layout readers do not silently interpret rotated bytes.
        with pytest.raises(ValueError, match="unsupported"):
            integer_record_layout(2, 256, 256, fmt)
    with pytest.raises(ValueError, match="not an RHT"):
        rotated_bms_base_format("i4m", 256, 256)


@pytest.mark.parametrize("fmt", ["i4mr", "i8:i4mr"])
@pytest.mark.parametrize("dim", [128, 256])
def test_device_shared_post_prefix_and_stage_owners(dim, fmt):
    """Deferred hardware gate: exact open bytes/staging and fixed graph replay."""
    from ..conftest import require_b12x

    require_b12x()
    from b12x._lib.runtime_control import kernel_resolution_guard
    from b12x.attention._shared.rht128 import rht128_sign_words
    from b12x.integration.cuteafd.gqa_bms_rht128_post import compile_gqa_rht128_post_aot

    device = torch.device("cuda")
    k, v = _make_bms_test_kv(64, 2, dim, dim, device=device, seed=403)
    q, _ = _make_bms_test_kv(64, 4, dim, 0, device=device, seed=404)
    ks, vs = [rht128_signs(dim, rht128_seed(3, role)) for role in ("k", "v")]
    kwords, vwords = [rht128_sign_words(signs).to(device) for signs in (ks, vs)]
    rot = lambda x, signs: rht128_fp32_emulate(x.cpu(), signs, layout="strided32").to(torch.bfloat16)
    rotates_k = rotated_bms_rotates_k(fmt)
    kr = rot(k, ks) if rotates_k else k.cpu()
    qr = rot(q, ks) if rotates_k else q.cpu()
    vr = rot(v, vs)
    sign_args = (kwords, vwords) if rotates_k else (vwords,)
    layout = integer_record_layout(2, dim, dim, rotated_bms_base_format(fmt, dim, dim))
    page = integer_page_layout(2, dim, dim, rotated_bms_base_format(fmt, dim, dim))
    records = pack_gqa_record_torch(kr, vr, layout)

    # 1. Exact-row native ABI (live_rows=False, no trailing live pointer).
    exact_prog = compile_gqa_rht128_post_aot(heads=4, kv_heads=2, dim=dim, kv_format=fmt, max_rows=64)
    c = exact_prog.geometry["staging_channels"]
    stage_expected = vr.flatten(1) if not rotates_k else torch.cat((kr.flatten(1), vr.flatten(1)), dim=1)
    slots = torch.arange(64, device=device, dtype=torch.int64)
    stage_slots = torch.full((64,), 0, device=device, dtype=torch.int32)
    cache = torch.full((1, page.page_stride_bytes), 0xA5, device=device, dtype=torch.uint8)
    out = torch.full_like(q, -91)
    stage = torch.full((1, 64, c), -91, device=device, dtype=torch.bfloat16)
    launch_rows = torch.full_like(stage[0], -91)
    for n in (0, 1, 3, 17, 64):
        out.fill_(-91)
        stage.fill_(-91)
        launch_rows.fill_(-91)
        cache.fill_(0xA5)
        exact_prog.launch(
            q, k, v, out, cache, slots, stage, stage_slots, launch_rows, *sign_args,
            scalars=[n, 64 * c, c],
        )
        torch.cuda.synchronize()
        assert torch.equal(out[:n].cpu(), qr[:n])
        assert (out[n:] == -91).all()
        assert torch.equal(stage[0, :n].cpu(), stage_expected[:n])
        assert torch.equal(launch_rows[:n].cpu(), stage_expected[:n])
        assert (stage[0, n:] == -91).all() and (launch_rows[n:] == -91).all()
        record = cache.flatten()[: page.headers_offset].reshape(64, layout.record_bytes)
        assert torch.equal(record[:n].cpu(), records[:n])
        assert (record[n:] == 0xA5).all()
        assert (cache.flatten()[page.headers_offset :] == (0 if n else 0xA5)).all()

    # 2. Live-rows graph replay ABI (live_rows=True, trailing live_rows_ptr).
    live_prog = compile_gqa_rht128_post_aot(
        heads=4, kv_heads=2, dim=dim, kv_format=fmt, max_rows=64, live_rows=True
    )
    live = torch.full((1,), 64, device=device, dtype=torch.int32)

    def issue():
        live_prog.launch(
            q, k, v, out, cache, slots, stage, stage_slots, launch_rows, *sign_args, live,
            scalars=[64, 64 * c, c],
        )

    issue()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        issue()
    with kernel_resolution_guard("RHT BMS shared fixed-capacity graph"):
        for n in (0, 1, 3, 15, 16, 17, 63, 64):
            out.fill_(-91)
            stage.fill_(-91)
            launch_rows.fill_(-91)
            cache.fill_(0xA5)
            live.fill_(n)
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(out[:n].cpu(), qr[:n])
            assert (out[n:] == -91).all()
            assert torch.equal(stage[0, :n].cpu(), stage_expected[:n])
            assert torch.equal(launch_rows[:n].cpu(), stage_expected[:n])
            assert (stage[0, n:] == -91).all() and (launch_rows[n:] == -91).all()
            record = cache.flatten()[: page.headers_offset].reshape(64, layout.record_bytes)
            assert torch.equal(record[:n].cpu(), records[:n])
            assert (record[n:] == 0xA5).all()
            assert (cache.flatten()[page.headers_offset :] == (0 if n else 0xA5)).all()
