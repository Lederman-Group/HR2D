"""In-plane translations as Fourier phase ramps.

The translation operator ``T_s`` moves real-space content by ``s = (shift_x, shift_y)``
pixels:

    (T_s image_fft)_k = image_fft_k * exp(-2 pi i (freq_x * shift_x + freq_y * shift_y) / box)

The image model is ``image = CTF * T_s * R_psi * class_mean``, so ``s`` is where the
particle centre sits in the image.
"""

from __future__ import annotations

import math

import torch


def phase_ramp(
    freq_x: torch.Tensor, freq_y: torch.Tensor, shifts: torch.Tensor, box_size: int
) -> torch.Tensor:
    """Phase factors of ``T_s``.

    Args:
        freq_x, freq_y: ``(n_pixels,)`` Fourier indices of the pixels.
        shifts: ``(..., 2)`` shifts in pixels.
        box_size: image size in pixels.

    Returns:
        ``(..., n_pixels)`` complex phases (complex128 if ``freq_x`` is float64).
    """
    dtype = torch.float64 if freq_x.dtype == torch.float64 else torch.float32
    shift_x = shifts[..., 0:1].to(dtype)
    shift_y = shifts[..., 1:2].to(dtype)
    angle = (-2.0 * math.pi / box_size) * (shift_x * freq_x.to(dtype) + shift_y * freq_y.to(dtype))
    return torch.polar(torch.ones_like(angle), angle)


def unshift(
    images_fft: torch.Tensor,
    freq_x: torch.Tensor,
    freq_y: torch.Tensor,
    shifts: torch.Tensor,
    box_size: int,
) -> torch.Tensor:
    """Apply ``T_s^H``: move the content sitting at ``s`` back to the origin."""
    return images_fft * torch.conj(phase_ramp(freq_x, freq_y, shifts, box_size))
