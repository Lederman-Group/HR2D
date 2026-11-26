# This file reimplements selected RELION strategies in Python/PyTorch.
# RELION's source code (https://github.com/3dem/relion) was consulted
# during development.
# Adapted from: src/projector.cpp, src/mask.cpp
#
# Original copyright notices from the RELION source files:
#
#   Author: "Sjors H.W. Scheres"
#   MRC Laboratory of Molecular Biology
#
#   This program is free software; you can redistribute it and/or modify
#   it under the terms of the GNU General Public License as published by
#   the Free Software Foundation; either version 2 of the License, or
#   (at your option) any later version.
#
#   This program is distributed in the hope that it will be useful,
#   but WITHOUT ANY WARRANTY; without even the implied warranty of
#   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#   GNU General Public License for more details.
#
#   This complete copyright notice must be included in any revised version of the
#   source code. Additional authorship citations may be added, but existing
#   author citations must be preserved.
#
# HR2D implementation by David Silva-Sánchez, Roy R. Lederman and Roey Yadgar (2026).
# hr2d is distributed under the GNU General Public License, version 3 or any later version.
# SPDX-License-Identifier: GPL-3.0-or-later

"""Class templates built from the class sums, used by the pose search and the Hartigan score.

``build_class_templates`` turns the raw class sums (b_k, H_k = beta_k, on the oversampled grid)
into two maps per class (technical report, Eq. 5):

* ``class_means`` (mu_k, complex64): the class average the projector reads at each angle.
* ``class_information`` (h_k, float32): the information the class holds per *image*
  pixel. Read at an image pixel it gives the Hartigan weight ``W = h / (h + CTF^2)``.

The templates are ``mu = b / H`` and ``h = H``. With nearest-neighbour interpolation (each image
pixel reads exactly one grid point) this is the exact Hartigan weight; with bilinear interpolation
it is the lumped approximation. (Earlier versions could tent-smooth b and H first; removed, see
the git tag ``before-tent-ridge-removal``.)

Real-space filter (built once by ``template_filter``), applied to ``class_means`` only:

* an optional mask (the box circle, or RELION's particle-diameter circle);
* an optional RELION-style gridding correction: divide by the real-space transform of the
  interpolation kernel (``sinc^2`` for bilinear, ``sinc`` for nearest neighbour, as RELION's
  ``griddingCorrect``).
"""

from __future__ import annotations

import math

import torch

from .taps import InterpolationTaps, interpolate

MIN_CORRECTED_FACTOR = 0.05  # never divide by less than this (protects the box corners)


def safe_divide(numerator, denominator):
    """``numerator / denominator`` where ``denominator > 0``, else 0."""
    positive = denominator > 0
    safe_denominator = torch.where(positive, denominator, torch.ones_like(denominator))
    return torch.where(positive, numerator / safe_denominator, torch.zeros_like(numerator))


def build_class_templates(
    backprojected_images: torch.Tensor,
    hessian_diagonal: torch.Tensor,
    grid_size: int,
    real_space_filter: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Class means and per-pixel class information from the class sums.

    Args:
        backprojected_images: ``(n_classes, grid_size**2)`` complex (b).
        hessian_diagonal: ``(n_classes, grid_size**2)`` real (H = beta).
        real_space_filter: optional ``grid_size x grid_size`` real-space multiplier for the
            means (mask and/or gridding correction, from ``template_filter``).

    Returns:
        ``class_means`` (complex64) and ``class_information`` (float32), both
        ``(n_classes, grid_size**2)``.
    """
    class_means = safe_divide(backprojected_images, hessian_diagonal)
    class_information = hessian_diagonal
    if real_space_filter is not None:
        class_means = apply_real_space_filter(class_means, grid_size, real_space_filter)
    return class_means.to(torch.complex64), class_information.to(torch.float32)


def _grid_coordinates(grid_size: int, device) -> torch.Tensor:
    """Signed real-space coordinates (pixels) of the ``grid_size`` grid in FFT order."""
    return torch.fft.fftfreq(grid_size, d=1.0 / grid_size, device=device).to(torch.float64)


def real_space_mask(grid_size: int, radius: float, edge_width: float, device) -> torch.Tensor:
    """Soft circular mask on the ``grid_size x grid_size`` real-space grid (FFT order)."""
    coords = _grid_coordinates(grid_size, device).abs()
    distance = torch.sqrt(coords[:, None] ** 2 + coords[None, :] ** 2)
    cosine_edge = 0.5 + 0.5 * torch.cos(math.pi * (distance - radius) / max(edge_width, 1e-6))
    return torch.where(
        distance <= radius,
        torch.ones_like(distance),
        torch.where(distance >= radius + edge_width, torch.zeros_like(distance), cosine_edge),
    )


def interpolation_kernel_transform(grid_size: int, interpolation: str, device) -> torch.Tensor:
    """Real-space attenuation caused by interpolating the Fourier grid (RELION ``griddingCorrect``).

    Bilinear interpolation convolves the grid with a separable triangle one grid point wide,
    i.e. multiplies the real-space reference by ``sinc^2(x / G) sinc^2(y / G)``; nearest
    neighbour convolves with a box, i.e. ``sinc(x / G) sinc(y / G)``. (RELION uses the radial
    versions ``sinc^2(r / G)`` and ``sinc(r / G)``; the separable forms are exact.)
    """
    coords = _grid_coordinates(grid_size, device) / grid_size
    sinc_1d = torch.sinc(coords)  # torch.sinc(x) = sin(pi x) / (pi x)
    separable_sinc = sinc_1d[:, None] * sinc_1d[None, :]
    if interpolation == "bilinear":
        return separable_sinc**2
    if interpolation == "nearest":
        return separable_sinc
    raise ValueError(f"unknown interpolation {interpolation!r}")


def template_filter(
    grid_size: int,
    device,
    mask: torch.Tensor | None = None,
    gridding_correction: bool = False,
    interpolation: str = "bilinear",
    correction_radius: float | None = None,
) -> torch.Tensor | None:
    """Real-space multiplier for the class means: ``mask / attenuation`` (``None`` if neither).

    The attenuation is the interpolation kernel's transform. The correction is applied only
    inside ``correction_radius`` (pixels, typically the box radius) and never divides by less
    than ``MIN_CORRECTED_FACTOR``.
    """
    if mask is None and not gridding_correction:
        return None
    multiplier = torch.ones(grid_size, grid_size, dtype=torch.float64, device=device)
    if gridding_correction:
        attenuation = interpolation_kernel_transform(grid_size, interpolation, device)
        correction = 1.0 / attenuation.clamp_min(MIN_CORRECTED_FACTOR)
        if correction_radius is not None:
            coords = _grid_coordinates(grid_size, device)
            distance = torch.sqrt(coords[:, None] ** 2 + coords[None, :] ** 2)
            correction = torch.where(
                distance <= correction_radius, correction, torch.ones_like(correction)
            )
        multiplier = multiplier * correction
    if mask is not None:
        multiplier = multiplier * mask.to(torch.float64)
    return multiplier


def apply_real_space_filter(
    class_means: torch.Tensor, grid_size: int, multiplier: torch.Tensor
) -> torch.Tensor:
    n_classes = class_means.shape[0]
    real_space = torch.fft.ifft2(class_means.reshape(n_classes, grid_size, grid_size))
    filtered = torch.fft.fft2(real_space * multiplier.to(real_space.real.dtype))
    return filtered.reshape(n_classes, grid_size**2).to(class_means.dtype)


def class_values_on_pixels(
    class_means: torch.Tensor,
    pixels,
    padding_factor: int,
    grid_size: int,
    n_pixels: int | None = None,
    interpolation: str = "bilinear",
) -> torch.Tensor:
    """Class means at ``psi = 0`` on the first ``n_pixels`` pixels: ``(n_classes, n_pixels)``."""
    n_pixels = n_pixels or pixels.n_pixels
    zero_angle = torch.zeros(1, dtype=torch.float64, device=class_means.device)
    taps = InterpolationTaps(
        zero_angle,
        pixels.freq_x[:n_pixels],
        pixels.freq_y[:n_pixels],
        padding_factor,
        grid_size,
        interpolation,
    )
    return interpolate(class_means, taps.indices, taps.weights)[:, 0]


def class_images(
    class_means: torch.Tensor,
    pixels,
    padding_factor: int,
    grid_size: int,
    n_pixels: int | None = None,
    interpolation: str = "bilinear",
    crop_to: int | None = None,
) -> torch.Tensor:
    """Class means as real-space images, as seen at ``psi = 0``.

    Returns ``(n_classes, box, box)``; with ``crop_to`` the central ``crop_to x crop_to``
    region (used when the images were zero-padded before the Fourier transform).
    """
    values = class_values_on_pixels(
        class_means, pixels, padding_factor, grid_size, n_pixels, interpolation
    )
    images = pixels.list_to_image(values.to(torch.complex64))
    if crop_to is not None and crop_to < images.shape[-1]:
        start = images.shape[-1] // 2 - crop_to // 2
        images = images[..., start : start + crop_to, start : start + crop_to]
    return images
