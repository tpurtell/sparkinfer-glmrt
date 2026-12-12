"""CPU gates of the MC-FITQ SyAv oracle (t2, t2p5, t3) against the FITQ format's published vectors and the
quantizer's golden tiles."""
import base64
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tests._reference import fitq_trellis as ref

M32 = 0xFFFFFFFF
# FORMAT.md section 6.8 (CC BY 4.0), SyAv items: tiles of xorshift32 stream words (first values, sum, check,
# fp32 bits of the first eight rotated weights with s_row fp16 0x3555) and short rings of the listed words.
TILES = {
    "fitq_t2": dict(
        q=[18, 167, 117, 147, 24, 207, 108, 84, 92, 96, 125, 129, 82, 183, 223, 66,
           54, 76, 73, 41, 142, 204, 104, 135, 168, 135, 16, 89, 222, 27, 166, 134,
           120, 120, 85, 160, 32, 40, 111, 57, 120, 105, 44, 59, 184, 162, 184, 105,
           174, 0, 65, 115, 102, 133, 77, 121, 176, 99, 91, 170, 56, 9, 66, 40],
        total=32953, check=0x0043D88E,
        w=[0xBF2DADD8, 0x3E824B99, 0xBD6FEDC0, 0x3E045C8C, 0xBF240FD8, 0x3F014321, 0xBDEB5EDD, 0xBE87C7B6]),
    "fitq_t2p5": dict(
        q=[148, 86, 115, 106, 90, 81, 219, 165, 106, 71, 83, 228, 130, 106, 159, 126,
           120, 112, 72, 65, 108, 16, 148, 83, 84, 174, 128, 106, 32, 195, 98, 79,
           170, 143, 121, 73, 72, 104, 148, 220, 112, 229, 148, 222, 128, 116, 104, 124,
           206, 62, 121, 104, 54, 80, 63, 122, 66, 0, 246, 183, 104, 105, 100, 44],
        total=31815, check=0x003F11F1,
        w=[0x3E17B545, 0xBE8D6D5D, 0xBD9F2EBE, 0xBE0EAC46, 0xBE7ED16F, 0xBE9EF32B, 0x3F22568A, 0x3E876E60]),
    "fitq_t3": dict(
        q=[246, 172, 230, 149, 124, 140, 148, 104, 18, 62, 26, 238, 182, 120, 57, 90,
           204, 109, 185, 117, 72, 174, 144, 199, 214, 54, 122, 117, 184, 162, 184, 105,
           162, 150, 128, 88, 112, 183, 35, 139, 206, 122, 24, 166, 84, 183, 206, 126,
           72, 211, 110, 115, 58, 118, 135, 102, 148, 156, 155, 117, 90, 60, 165, 180],
        total=33981, check=0x0040FF36,
        w=[0x3F5553CD, 0x3EA2C4EE, 0x3F38CC96, 0x3E21806D, 0xBC8664F3, 0x3DC2A06B, 0x3E1A5E9F, 0xBE1F70A7]),
}
RINGS = [
    ("fitq_t2p5", 160, [0xF41BFF65, 0xF514495E, 0xFBC95F61, 0xD487F913, 0x5F1414E1, 0x6C831E85, 0xE5249CAC,
                        0xA095D974, 0x6CD1C189, 0xC8F9B4D9, 0x323F96E8, 0xDCBC25B9, 0x596E0000],
     [48, 91, 215, 128, 182, 173, 77, 129, 26, 220, 116, 159, 98, 81, 159, 51], 20388, 0x00199276),
    ("fitq_t2p5", 32, [0x87985AA5, 0x155B24A3, 0x48200000],
     [148, 166, 115, 121, 90, 81, 155, 79, 106, 71, 83, 228, 130, 106, 159, 126], 3584, 0x0000DE96),
    ("fitq_t3", 160, [0xECDB3505, 0xC501D738, 0x0333B1AB, 0xD5DB8E28, 0x27C558C7, 0x17622B89, 0x10777280,
                      0x3AC6BFF3, 0x4A2D848F, 0xAD3F23F1, 0x6165CD71, 0xC1BBA394, 0x0CE65770, 0x070EBAF4,
                      0xDA5A095C],
     [62, 137, 138, 56, 138, 92, 110, 153, 96, 71, 164, 148, 194, 205, 96, 97], 20040, 0x0018BCCD),
    ("fitq_t3", 32, [0x87985AA5, 0x155B24A3, 0x4820F4C4],
     [246, 124, 135, 107, 124, 140, 148, 190, 18, 62, 26, 238, 182, 120, 57, 90], 4353, 0x00011CC9),
]


def _xorshift_words(count):
    x, out = 0x12345678, []
    for _ in range(count):
        x ^= (x << 13) & M32
        x ^= x >> 17
        x ^= (x << 5) & M32
        out.append(x)
    return out


def _sum_check(q):
    return int(q.sum()), int((q * torch.arange(1, q.numel() + 1)).sum()) & M32


@pytest.mark.parametrize("codebook", sorted(TILES))
def test_syav_matches_format_tile_vectors(codebook):
    vector = TILES[codebook]
    assert ref.TILE_WORDS[codebook] == 2 * ref.SYAV_KS[codebook]
    data = np.array(_xorshift_words(ref.TILE_WORDS[codebook]), dtype="<u4").tobytes()  # the tile is the stream
    q = ref.decode_codes(data, codebook)[0]
    assert q[:64].tolist() == vector["q"]
    assert _sum_check(q) == (vector["total"], vector["check"])
    srow = torch.tensor([0x3555], dtype=torch.int16).view(torch.float16)
    weight = ref.format_weight(q[:8], srow.expand(8), codebook)
    assert (weight.view(torch.int32).to(torch.int64) & M32).tolist() == vector["w"]


@pytest.mark.parametrize("codebook,values,words,head,total,check", RINGS)
def test_syav_matches_format_ring_vectors(codebook, values, words, head, total, check):
    q = ref.syav_ring_codes(words, codebook, values)[0]
    assert q[:16].tolist() == head
    assert _sum_check(q) == (total, check)


@pytest.mark.parametrize("codebook", sorted(TILES))
def test_syav_all_zero_stream_decodes_to_zero_codes(codebook):
    assert not ref.decode_codes(bytes(4 * ref.TILE_WORDS[codebook]), codebook).any()


@pytest.mark.parametrize("codebook", sorted(TILES) + ["fitq_t4", "fitq_t6", "fitq_plain8"])
def test_zero_tiles_decode_to_an_empty_result(codebook):
    assert ref.decode_codes(b"", codebook).shape == (0, 256)


@pytest.mark.parametrize("codebook", sorted(TILES))
def test_syav_partial_tile_is_refused(codebook):
    with pytest.raises(ValueError, match="complete tiles"):
        ref.decode_codes(bytes(4 * ref.TILE_WORDS[codebook] + 4), codebook)


@pytest.mark.parametrize("codebook", sorted(TILES))
def test_syav_engine_contract_is_q_minus_128_plus_zero_point(codebook):
    """Kernel contract: fragments ``q - 128`` (exact FP16 integers), the per-row zero point ``128 - centre``
    (exact FP16 421/256) and the row factor ``fp32(srow) * unit`` give the format's values."""
    words = np.array(_xorshift_words(4 * ref.TILE_WORDS[codebook]), dtype="<u4").tobytes()
    q = ref.decode_codes(words, codebook)
    fragments = ref.engine_fragments(words, codebook)
    zero_point = ref.engine_zero_point(codebook)
    assert zero_point == 421 / 256 and float(np.float16(zero_point)) == zero_point
    assert torch.equal(fragments, q - 128)
    assert fragments.min() >= -128 and fragments.max() <= 127
    assert torch.equal(fragments.to(torch.float64) + zero_point, q.to(torch.float64) - ref.SYAV_CENTRE)
    srow = torch.tensor([0.25, 1.0, 3.5, 2.0**-14], dtype=torch.float16)
    scale = ref.engine_scale(srow, codebook)
    assert torch.equal(scale, srow.float() * ref._f32(ref.UNIT_BITS[codebook]))
    values = (fragments[:, :4].to(torch.float64) + zero_point) * scale.to(torch.float64)
    expected = ref.format_weight(q[:, :4], srow.expand(q.shape[0], 4), codebook).to(torch.float64)
    torch.testing.assert_close(values, expected, rtol=2e-7, atol=0)
    assert ref.engine_zero_point("fitq_t4") is None


@pytest.mark.parametrize("codebook", ["fitq_t2", "fitq_t2p5", "fitq_t3"])
def test_syav_oracle_matches_quantizer_golden_tiles(codebook):
    """The quantizer's golden tiles (its own reference decoder) decode to the same codes: the FORMAT.md 6.8 stream
    tile and a tile its SyAv encoder wrote (FITQ's reference encoder states on a Gaussian fixture)."""
    path = Path(ref.__file__).parent / "data" / "mc_fitq_syav_golden_decode.json"
    golden = json.loads(path.read_text())
    for section in ("decode", "encoded"):
        entry = golden[section][codebook]
        tile = base64.b64decode(entry["tile_int16_b64"])
        assert len(tile) == 4 * ref.TILE_WORDS[codebook] == 32 * ref.BITS[codebook]
        expected = np.frombuffer(base64.b64decode(entry["q_u8_b64"]), dtype=np.uint8)
        assert ref.decode_codes(tile, codebook)[0].tolist() == expected.tolist()
    words = [int(w, 16) for w in golden["decode"][codebook]["fitq_words_hex"]]
    assert words == _xorshift_words(ref.TILE_WORDS[codebook])
    q = ref.decode_codes(np.array(words, dtype="<u4").tobytes(), codebook)[0]
    assert _sum_check(q) == (TILES[codebook]["total"], TILES[codebook]["check"])


def _lane_window_codes(words, codebook):
    """The kernels' per-lane SyAv word windows (``fitq_syav_lane_layout`` / ``fitq_syav_windows``): lane ``l``
    reads ``x0`` at stream bit ``a = kS*(2l+1) - 32 mod B`` from words ``w0, w0+1`` and ``x1`` ``kS`` bits later,
    from ``w0+1, w0+2`` when ``o0 + kS > 32`` (a clamped funnel shift takes ``o1 = 32``). Returns the codes and
    the number of crossing lanes."""
    kS, width = ref.SYAV_KS[codebook], ref.TILE_WORDS[codebook]

    def funnel(hi, lo, shift):  # upper 32 bits of (hi:lo) << min(shift, 32)
        return (((hi << 32) | lo) << min(shift, 32) >> 32) & M32

    q, crossing = [0] * 256, 0
    for lane in range(32):
        a = (kS * (2 * lane + 1) - 32) % (64 * kS)
        w0, o0 = a >> 5, a & 31
        t0, t1, t2 = (words[(w0 + i) % width] for i in range(3))
        o1 = o0 + kS
        cross = o1 > 32
        crossing += cross
        x1 = funnel(t1, t2, o1 - 32) if cross else funnel(t0, t1, o1)
        for step, x in ((2 * lane, funnel(t0, t1, o0)), (2 * lane + 1, x1)):
            r1 = (x * ref.SYAV_K[step & 3]) & M32
            r = ((r1 & ref.SYAV_M) * 0x11 + r1) & M32
            for v in range(4):
                q[4 * step + v] = (r >> (8 * v)) & 255
    return q, crossing


@pytest.mark.parametrize("codebook", sorted(TILES))
def test_syav_lane_word_windows_match_the_stream_read(codebook):
    """Every lane's word-window geometry against the oracle's bit-by-bit read: the FORMAT.md 6.8 tile and 64
    random tiles. t2 never crosses into a third word; t2p5 (kS 10) and t3 (kS 12) do."""
    width = ref.TILE_WORDS[codebook]
    rng = np.random.default_rng(631)
    tiles = [_xorshift_words(width)] + [rng.integers(0, 2**32, size=width, dtype=np.uint64).tolist()
                                        for _ in range(64)]
    for words in tiles:
        q, crossing = _lane_window_codes(words, codebook)
        assert q == ref.decode_codes(np.array(words, dtype="<u4").tobytes(), codebook)[0].tolist()
        assert (crossing > 0) == (codebook != "fitq_t2"), crossing


def test_t2p5_code_id_and_tile_width():
    """t2p5 is marker / tier key 25 with a 20-word (40 int16, 80 byte) tile: 2.5 bits per weight."""
    assert ref.SYAV_CODE_IDS == {"fitq_t2": 2, "fitq_t2p5": 25, "fitq_t3": 3}
    assert ref.TILE_WORDS["fitq_t2p5"] == 20 and 4 * ref.TILE_WORDS["fitq_t2p5"] * 8 == 256 * 2.5
    with pytest.raises(ValueError, match="complete tiles"):
        ref.decode_codes(bytes(4 * 16), "fitq_t2p5")
