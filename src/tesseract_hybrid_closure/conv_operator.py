"""Periodic convolutional neural operator for a scalar vorticity tendency."""

import torch
from torch import nn
from torch.nn import functional as F

from .constants import COARSE_NUM_POINTS


def resample(field: torch.Tensor, size: int) -> torch.Tensor:
    """Band-limited periodic resampling by Fourier truncation or zero-padding.

    The Nyquist row and column of the smaller grid are zeroed, so both
    directions keep a Hermitian spectrum and the result stays real.
    """
    current = field.shape[-1]
    if size == current:
        return field
    small = min(size, current)
    coeffs = torch.fft.fftshift(torch.fft.fft2(field, norm="forward"), dim=(-2, -1))
    if size < current:
        start = (current - size) // 2
        coeffs = coeffs[..., start : start + size, start : start + size]
    coeffs = coeffs.clone()
    nyquist = (coeffs.shape[-1] - small) // 2
    coeffs[..., nyquist, :] = 0
    coeffs[..., :, nyquist] = 0
    if size > current:
        pad = (size - current) // 2
        coeffs = F.pad(coeffs, (pad, pad, pad, pad))
    coeffs = torch.fft.ifftshift(coeffs, dim=(-2, -1))
    return torch.fft.ifft2(coeffs, norm="forward").real


def activate(field: torch.Tensor) -> torch.Tensor:
    """GELU on a twice-finer grid, then back, to limit aliasing."""
    size = field.shape[-1]
    return resample(F.gelu(resample(field, 2 * size)), size)


def conv(in_channels: int, out_channels: int) -> nn.Conv2d:
    return nn.Conv2d(
        in_channels, out_channels, kernel_size=3, padding=1, padding_mode="circular"
    )


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.first = conv(channels, channels)
        self.second = conv(channels, channels)

    def forward(self, field: torch.Tensor) -> torch.Tensor:
        return field + self.second(activate(self.first(field)))


class ConvolutionalTendencyOperator(nn.Module):
    """Three-level periodic CNO U-Net on the 64², 32² and 16² grids."""

    def __init__(self, channels: tuple[int, int, int] = (48, 64, 128)) -> None:
        super().__init__()
        fine, middle, coarse = channels
        self.sizes = (COARSE_NUM_POINTS, COARSE_NUM_POINTS // 2, COARSE_NUM_POINTS // 4)
        self.lift = conv(1, fine)
        self.encode_fine = ResidualBlock(fine)
        self.down_middle = conv(fine, middle)
        self.encode_middle = ResidualBlock(middle)
        self.down_coarse = conv(middle, coarse)
        self.bottleneck = ResidualBlock(coarse)
        self.up_middle = conv(coarse, middle)
        self.fuse_middle = conv(2 * middle, middle)
        self.decode_middle = ResidualBlock(middle)
        self.up_fine = conv(middle, fine)
        self.fuse_fine = conv(2 * fine, fine)
        self.decode_fine = ResidualBlock(fine)
        self.readout = nn.Conv2d(fine, 1, kernel_size=1)

    def forward(self, omega: torch.Tensor) -> torch.Tensor:
        fine, middle, coarse = self.sizes
        skip_fine = self.encode_fine(activate(self.lift(omega)))
        skip_middle = activate(self.down_middle(resample(skip_fine, middle)))
        skip_middle = self.encode_middle(skip_middle)
        hidden = activate(self.down_coarse(resample(skip_middle, coarse)))
        hidden = self.bottleneck(hidden)
        hidden = activate(self.up_middle(resample(hidden, middle)))
        hidden = activate(self.fuse_middle(torch.cat((hidden, skip_middle), dim=-3)))
        hidden = self.decode_middle(hidden)
        hidden = activate(self.up_fine(resample(hidden, fine)))
        hidden = activate(self.fuse_fine(torch.cat((hidden, skip_fine), dim=-3)))
        return self.readout(self.decode_fine(hidden))
