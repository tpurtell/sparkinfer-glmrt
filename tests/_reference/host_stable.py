"""CPU reference helpers whose bits do not depend on the host CPU.

Two things in a CPU-side oracle differ between our x86 and ARM images:

* ``torch.sqrt`` on float32 is correctly rounded on ARM and is not on the x86
  build (about one input in five lands on the neighbouring float). Taking the
  root in float64 and rounding once gives the correctly rounded float32 result
  on both, which is what the kernels' ``sqrt.rn`` produces.
* ``torch.randn`` uses a vectorised transform for 16 or more elements and
  returns different samples for the same seed. ``torch.rand`` and
  ``torch.randint`` return the same stream on both.
"""
from __future__ import annotations

import torch


def sqrt_rn(value: torch.Tensor) -> torch.Tensor:
    """Correctly rounded square root in ``value``'s own dtype."""
    return value.double().sqrt().to(value.dtype)


def randn(*shape: int, generator: torch.Generator) -> torch.Tensor:
    """Unit-variance, zero-mean float32 samples (sum of twelve uniforms minus six).

    Only elementwise float32 additions of ``torch.rand`` draws in a fixed order,
    so the same seed yields the same bytes on every host.
    """
    total = torch.rand(*shape, generator=generator)
    for _ in range(11):
        total = total + torch.rand(*shape, generator=generator)
    return total - 6.0
