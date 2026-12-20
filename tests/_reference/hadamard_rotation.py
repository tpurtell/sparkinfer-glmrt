"""Dense F64 oracle of the 128-wide Hadamard rotations: ``x' = (x * suh) H_R`` per ``R``-wide block,
``H_R[i, j] = (-1)^popcount(i & j) / sqrt(R)``. Built from bit parity, without any butterfly."""
import numpy as np
import torch


def hadamard(order: int) -> torch.Tensor:
    index = np.arange(order, dtype=np.uint32)
    parity = index[:, None] & index[None, :]
    for shift in (8, 4, 2, 1):
        parity ^= parity >> shift
    return torch.from_numpy(1.0 - 2.0 * (parity & 1).astype(np.float64)) / np.sqrt(order)


def rotate(x: torch.Tensor, suh: torch.Tensor | None, rotation: int = 128) -> torch.Tensor:
    """F64 rotated rows on the device of ``x``."""
    value = x.double()
    if suh is not None:
        value = value * suh.to(x.device).double()
    return (value.reshape(-1, rotation) @ hadamard(rotation).to(x.device)).reshape(x.shape)
