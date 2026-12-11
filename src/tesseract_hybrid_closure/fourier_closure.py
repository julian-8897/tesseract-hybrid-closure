"""Full-band Fourier neural operator for a periodic vorticity tendency."""

from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from .constants import COARSE_NUM_POINTS


class FourierBlock(nn.Module):
    """Global Fourier convolution with a low-rank channel factorisation."""

    def __init__(self, size: int, width: int, rank: int) -> None:
        super().__init__()
        self.lift = nn.Conv2d(width, rank, kernel_size=1, bias=False)
        self.project = nn.Conv2d(rank, width, kernel_size=1, bias=False)
        self.local = nn.Conv2d(width, width, kernel_size=1)
        self.weights = nn.Parameter(
            torch.randn(size, size // 2 + 1, rank, rank, 2) / sqrt(2 * rank)
        )

    def forward(self, field: torch.Tensor) -> torch.Tensor:
        coeffs = torch.fft.rfft2(self.lift(field), norm="ortho")
        # A separate complex channel map at every resolved real-FFT mode.
        mixed = torch.einsum(
            "bixy,xyio->boxy", coeffs, torch.view_as_complex(self.weights)
        )
        filtered = torch.fft.irfft2(mixed, s=field.shape[-2:], norm="ortho")
        return F.gelu(self.project(filtered) + self.local(field))


class FourierTendencyOperator(nn.Module):
    """Predict a scalar closure tendency on the full 64² Fourier grid."""

    def __init__(self) -> None:
        super().__init__()
        width = 48
        rank = 7
        self.lift = nn.Conv2d(1, width, kernel_size=1)
        self.blocks = nn.Sequential(
            *(FourierBlock(COARSE_NUM_POINTS, width, rank) for _ in range(4))
        )
        self.readout = nn.Conv2d(width, 1, kernel_size=1)

    def forward(self, omega: torch.Tensor) -> torch.Tensor:
        return self.readout(self.blocks(self.lift(omega)))
