"""Independent CPU/F64 EXL3 MUL1 decoder and routed-expert reference.

No B12x decoder, lookup table, preparation routine or kernel participates.
Sources (cited, ported, not imported):

* Bit unpacking, tail-biting 16-bit state window and the tensor-core tile
  permutation: GPTQModel ``gptqmodel/nn_modules/exllamav3_torch.py``
  (``_unpack_indices``, ``_tensor_core_perm_values``; Apache-2.0, cuteafd pin
  fd7a373bf), as already ported for MCG in cuteafd
  ``python/tools/lib/exl3_reference.py``.
* MUL1 codebook: the same file's ``_codebook_lut`` ``"mul1"`` branch, ExLlamaV3's
  ``mul1`` decode: ``raw = code * 0x83DCD12D (mod 2**32)``; the four bytes of
  ``raw`` are summed and added to the FP16 bit pattern ``0x6400`` (1024.0);
  the decoded weight is ``hfma(h, half(0x1EEE), half(0xC931))``, rounded once.
  Here the fused multiply-add is evaluated exactly in F64 (the product of two
  binary16 values and the sum fit in 53 bits) and rounded once to binary16;
  GPTQModel evaluates it in F32 first.
* EXL3 linear semantics (``exllamav3_torch._forward_chunked``):
  ``y = H(H(x * suh) @ inner) * svh`` with the normalized blockwise Sylvester
  Hadamard ``H`` over 128-wide blocks of the last axis.
"""
from __future__ import annotations

from functools import lru_cache

import torch

from ._ling505_oracle import round_f64

MUL1_MULTIPLIER = 0x83DCD12D
_MUL1_ACC = 0x6400
_MUL1_INV_BITS = 0x1EEE
_MUL1_BIAS_BITS = 0xC931


def _half_bits(value: int) -> float:
    return float(torch.tensor([value], dtype=torch.int32).to(torch.int16).view(torch.float16).double())


@lru_cache(maxsize=1)
def mul1_lut() -> torch.Tensor:
    """FP16 value of every 16-bit MUL1 state (F64 exact hfma, one rounding)."""
    code = torch.arange(1 << 16, dtype=torch.int64)
    raw = (code * MUL1_MULTIPLIER) & 0xFFFFFFFF
    byte_sum = (raw & 0xFF) + ((raw >> 8) & 0xFF) + ((raw >> 16) & 0xFF) + ((raw >> 24) & 0xFF)
    bits = (byte_sum + _MUL1_ACC).to(torch.int32).to(torch.int16)
    h = bits.view(torch.float16).double()
    exact = h * _half_bits(_MUL1_INV_BITS) + _half_bits(_MUL1_BIAS_BITS)
    return round_f64(exact, torch.float16)


def _tile_permutation() -> torch.Tensor:
    perm = []
    for lane in range(32):
        row, column = (lane % 4) * 2, lane // 4
        perm.extend((row * 16 + column, (row + 1) * 16 + column, (row + 8) * 16 + column, (row + 9) * 16 + column,
                     row * 16 + column + 8, (row + 1) * 16 + column + 8, (row + 8) * 16 + column + 8,
                     (row + 9) * 16 + column + 8))
    return torch.argsort(torch.tensor(perm))


def decode_inner(trellis: torch.Tensor) -> torch.Tensor:
    """Checkpoint ``[K/16, N/16, 16*bits]`` int16 MUL1 words -> FP16 ``[K, N]`` inner weight."""
    if trellis.dtype != torch.int16 or trellis.ndim != 3 or trellis.shape[-1] % 16:
        raise ValueError("expected int16 [K/16, N/16, 16*bits] trellis words")
    bits = trellis.shape[-1] // 16
    if bits not in (2, 3, 4, 5, 6):
        raise ValueError("MUL1 is defined for K2..K6")
    words = trellis.to(torch.int64) & 0xFFFF
    words = words.reshape(*words.shape[:-1], -1, 2).flip(-1).reshape(words.shape)
    words = words.reshape(*words.shape[:-1], 16, bits)
    symbols = torch.empty((*words.shape[:-2], 256), dtype=torch.int64)
    mask = (1 << bits) - 1
    for position in range(16):
        word, shift = divmod(position * bits, 16)
        if shift + bits <= 16:
            value = words[..., word] >> (16 - shift - bits)
        else:
            second = shift + bits - 16
            value = (words[..., word] << second) | (words[..., word + 1] >> (16 - second))
        symbols[..., position::16] = value & mask
    warmup = (16 + bits - 1) // bits - 1
    padded = torch.cat((symbols[..., -warmup:], symbols), dim=-1) if warmup else symbols
    codes = torch.zeros_like(symbols)
    for index in range(warmup + 1):
        codes |= padded[..., index:index + 256] << (bits * (warmup - index))
    codes &= 0xFFFF
    decoded = mul1_lut()[codes][..., _tile_permutation()]
    k, n = decoded.shape[:2]
    return decoded.reshape(k, n, 16, 16).permute(0, 2, 1, 3).reshape(k * 16, n * 16)


def hadamard128(values: torch.Tensor) -> torch.Tensor:
    """Normalized blockwise Sylvester H128 along the last axis, in F64."""
    values = values.double().contiguous().clone()
    if values.shape[-1] % 128:
        raise ValueError("H128 needs 128-aligned rows")
    blocks = values.reshape(-1, 128)
    step = 1
    while step < 128:
        pairs = blocks.reshape(-1, 128 // (2 * step), 2, step)
        left, right = pairs[:, :, 0].clone(), pairs[:, :, 1].clone()
        pairs[:, :, 0], pairs[:, :, 1] = left + right, left - right
        step *= 2
    return values / (128.0 ** 0.5)


def silu_f64(gate: torch.Tensor, up: torch.Tensor, limit: float | None) -> torch.Tensor:
    """Analytic F64 SiLU(gate) [post-clamped at limit] * up [clamped +-limit]."""
    g, u = gate.double(), up.double()
    act = g / (1.0 + torch.exp(-g))
    if limit is not None:
        act = act.clamp(max=limit)
        u = u.clamp(-limit, limit)
    return act * u


class Expert:
    """One routed expert's decoded weights (or a whole-128-block intermediate slice of them)."""

    def __init__(self, gate, up, down, gate_suh, up_suh, gate_svh, up_svh, down_suh, down_svh):
        self.gate, self.up, self.down = gate, up, down
        self.gate_suh, self.up_suh, self.down_svh = gate_suh, up_suh, down_svh
        self.gate_svh, self.up_svh, self.down_suh = gate_svh, up_svh, down_suh

    @classmethod
    def from_checkpoint(cls, tensors: dict[str, torch.Tensor]) -> "Expert":
        """Decode ``{gate,up,down}_proj.{trellis,suh,svh,mul1}`` once, in F64."""
        for projection in ("gate_proj", "up_proj", "down_proj"):
            if int(tensors[f"{projection}.mul1"]) & 0xFFFFFFFF != MUL1_MULTIPLIER:
                raise ValueError(f"{projection} is not a MUL1 tensor")
        return cls(decode_inner(tensors["gate_proj.trellis"]).double(),
                   decode_inner(tensors["up_proj.trellis"]).double(),
                   decode_inner(tensors["down_proj.trellis"]).double(),
                   *(tensors[name].double() for name in (
                       "gate_proj.suh", "up_proj.suh", "gate_proj.svh", "up_proj.svh",
                       "down_proj.suh", "down_proj.svh")))

    def slice(self, start: int, stop: int) -> "Expert":
        """Intermediate columns ``[start, stop)``; a rank's partial of the full expert."""
        if start % 128 or stop % 128 or not 0 <= start < stop <= self.gate.shape[1]:
            raise ValueError("expert slices are whole 128-wide intermediate blocks")
        cols = slice(start, stop)
        return Expert(self.gate[:, cols], self.up[:, cols], self.down[cols], self.gate_suh, self.up_suh,
                      self.gate_svh[cols], self.up_svh[cols], self.down_suh[cols], self.down_svh)

    # Stage oracles on given operands (every input is the kernel's own storage
    # or an F64 tensor; every output is F64, unrounded).
    def rotated_input(self, x: torch.Tensor, suh: torch.Tensor) -> torch.Tensor:
        """FC1 operand at its FP16 storage boundary: H(x * suh) rounded once."""
        return round_f64(hadamard128(x.double() * suh), torch.float16)

    def fc1(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pre-Hadamard FC1 accumulators on the FP16 rotated inputs."""
        return (self.rotated_input(x, self.gate_suh).double() @ self.gate,
                self.rotated_input(x, self.up_suh).double() @ self.up)

    def activation(self, fc1_gate: torch.Tensor, fc1_up: torch.Tensor, limit: float | None):
        """FC2 input before its FP16 store, from stored FP16 FC1 accumulators.

        Returns (activation F64, rotated gate F64, rotated up F64)."""
        gate = hadamard128(fc1_gate.double()) * self.gate_svh
        up = hadamard128(fc1_up.double()) * self.up_svh
        return hadamard128(silu_f64(gate, up, limit) * self.down_suh), gate, up

    def fc2(self, activated: torch.Tensor) -> torch.Tensor:
        """Pre-Hadamard FC2 accumulators on the stored FP16 activation."""
        return activated.double() @ self.down

    def output(self, fc2: torch.Tensor) -> torch.Tensor:
        """Per-route expert output from FC2 accumulators (exact F64 transform)."""
        return hadamard128(fc2.double()) * self.down_svh

    def forward(self, x: torch.Tensor, limit: float | None) -> torch.Tensor:
        """Unrounded analytic F64 expert output (no storage rounding anywhere)."""
        x = x.double()
        gate = hadamard128(hadamard128(x * self.gate_suh) @ self.gate) * self.gate_svh
        up = hadamard128(hadamard128(x * self.up_suh) @ self.up) * self.up_svh
        hidden = hadamard128(silu_f64(gate, up, limit) * self.down_suh)
        return hadamard128(hidden @ self.down) * self.down_svh
