"""Dense F64 oracle of input rotations wider than 128 (docs/exl3-fitq-layout.md of the quantizer): ``x' = (x * suh) H_R``
per ``R``-wide block, ``H_R[i, j] = (-1)^popcount(i & j) / sqrt(R)``. Built from bit parity, without any butterfly."""
import numpy as np
import torch


def hadamard(order: int) -> torch.Tensor:
    index = np.arange(order, dtype=np.uint32)
    parity = index[:, None] & index[None, :]
    for shift in (8, 4, 2, 1):
        parity ^= parity >> shift
    return torch.from_numpy(1.0 - 2.0 * (parity & 1).astype(np.float64)) / np.sqrt(order)


def rotate(x: torch.Tensor, suh: torch.Tensor | None, rotation: int) -> torch.Tensor:
    """F64 rotated rows on the device of ``x``."""
    value = x.double()
    if suh is not None:
        value = value * suh.to(x.device).double()
    return (value.reshape(-1, rotation) @ hadamard(rotation).to(x.device)).reshape(x.shape)


def mix(x: torch.Tensor, suh: torch.Tensor, rotation: int) -> torch.Tensor:
    """F64 of the cross-block factor alone: ``rotate(mix(x), None, 128) == rotate(x, suh, rotation)``."""
    blocks = rotation // 128
    value = (x.double() * suh.to(x.device).double()).reshape(-1, blocks, 128)
    return torch.einsum("rbp,bc->rcp", value, hadamard(blocks).to(x.device)).reshape(x.shape)


def int8_blocks(rotated: torch.Tensor):
    """The INT8 prefill format of F64 rotated rows: codes ``[rows, K]`` (round to nearest even) and scales
    ``[rows, K / 128]`` = absmax / 127."""
    blocks = rotated.reshape(rotated.shape[0], -1, 128)
    scale = blocks.abs().amax(-1) / 127.0
    codes = torch.where(scale[..., None] > 0, blocks / scale[..., None], torch.zeros_like(blocks)).round()
    return codes.reshape(rotated.shape), scale
