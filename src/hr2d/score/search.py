# This file reimplements selected RELION strategies in Python/PyTorch.
# RELION's source code (https://github.com/3dem/relion) was consulted
# during development.
# Adapted from: src/healpix_sampling.cpp, src/ml_optimiser.cpp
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

"""The per-pixel Hartigan score and the RELION-style exhaustive pose search.

For one image (Fourier pixels j), its whitened CTF, a class template ``mu~`` and the
class information ``h~`` (both read at the rotated pixel positions for angle psi),
and a shift s, the score is (technical report, Eq. 6)::

    score = sum_j W_j |(T_s^H x)_j - CTF_j mu~_j|^2 - sum_j |x_j|^2,
    W_j   = h~_j / (h~_j + CTF_j^2)                      (the Hartigan weight)

``W`` does not depend on the shift, so -- as in RELION's ``diff2`` -- every shift of
one (class, angle) template is scored with one matrix product against the
pre-shifted images, using

    score = sum (W - 1)|x|^2 + sum W CTF^2 |mu~|^2 - 2 Re sum (W CTF conj(mu~)) (T_s^H x).

``W = 1`` everywhere gives the plain least-squares (Lloyd) score.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..fourier.shift import unshift
from ..projector.taps import InterpolationTaps, interpolate


@dataclass
class ProjectionGeometry:
    """Everything needed to read the class grids for an image's Fourier pixels."""

    freq_x: torch.Tensor  # (n_pixels,) Fourier indices of the listed pixels
    freq_y: torch.Tensor
    box_size: int  # size of the Fourier transform the pixels come from (padded box if padded)
    padding_factor: int
    grid_size: int
    interpolation: str = "bilinear"  # "bilinear" | "nearest"


def translation_grid(offset_range: float, offset_step: float, device) -> torch.Tensor:
    """RELION's translation grid: ``(n_shifts, 2)`` square-grid points inside a disk (pixels)."""
    n_steps = int(offset_range // offset_step) if offset_step > 0 else 0
    axis = torch.arange(-n_steps, n_steps + 1, device=device, dtype=torch.float32) * offset_step
    grid_x, grid_y = torch.meshgrid(axis, axis, indexing="xy")
    points = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=1)
    inside = (points**2).sum(1) <= offset_range**2 + 1e-6
    return points[inside]


def hartigan_weights(class_information: torch.Tensor, ctf_squared: torch.Tensor) -> torch.Tensor:
    """``W = h / (h + CTF^2)`` (0 where both are 0)."""
    denominator = class_information + ctf_squared
    positive = denominator > 0
    return torch.where(
        positive,
        class_information / torch.where(positive, denominator, torch.ones_like(denominator)),
        torch.zeros_like(denominator),
    )


def score_all_shifts(images_fft, ctfs, unshifted_images, template_means, template_information):
    """Coarse-pass score of every (class, angle, shift) for a block of images.

    Args:
        images_fft: ``(n_images, n_pixels)`` complex.
        ctfs: ``(n_images, n_pixels)``.
        unshifted_images: ``(n_images, n_shifts, n_pixels)``, ``T_s^H x`` for each candidate shift.
        template_means, template_information: ``(n_classes, n_angles, n_pixels)`` shared by
            all images, or ``(n_images, n_classes, n_angles, n_pixels)`` per image.

    Returns:
        ``(n_images, n_classes, n_angles, n_shifts)`` float32 scores.
    """
    n_images, n_pixels = images_fft.shape

    if template_means.dim() == 3:
        template_means = template_means[None]
        template_information = template_information[None]

    ctf_squared = (ctfs**2)[:, None, None, :]
    weights = hartigan_weights(template_information, ctf_squared)  # (n_images, classes, angles, px)
    image_power = (images_fft.real**2 + images_fft.imag**2)[:, None, None, :]
    template_power = template_means.real**2 + template_means.imag**2
    shift_independent = ((weights - 1) * image_power).sum(-1) + (
        weights * ctf_squared * template_power
    ).sum(-1)

    cross_weights = (weights * ctfs[:, None, None, :]) * torch.conj(template_means)
    n_classes, n_angles = cross_weights.shape[1], cross_weights.shape[2]
    cross_term = torch.bmm(
        cross_weights.reshape(n_images, n_classes * n_angles, n_pixels),
        unshifted_images.transpose(1, 2),
    )  # (n_images, n_classes * n_angles, n_shifts)
    return shift_independent[..., None] - 2 * cross_term.real.reshape(
        n_images, n_classes, n_angles, -1
    )


def score_poses(
    images_fft,
    ctfs,
    class_means,
    class_information,
    map_indices,
    inplane_angles,
    shifts,
    geometry: ProjectionGeometry,
):
    """Score arbitrary poses, each against its own map.

    Args:
        images_fft, ctfs: ``(n_images, n_pixels)``.
        class_means, class_information: ``(n_maps, grid_size**2)`` maps.
        map_indices: ``(n_images, n_poses)`` which map each pose reads.
        inplane_angles: ``(n_images, n_poses)`` degrees; shifts: ``(n_images, n_poses, 2)`` pixels.

    Returns:
        ``(n_images, n_poses)`` scores.
    """
    n_images, n_pixels = images_fft.shape
    n_poses = map_indices.shape[1]
    freq_x, freq_y = geometry.freq_x[:n_pixels], geometry.freq_y[:n_pixels]
    taps = InterpolationTaps(
        inplane_angles.reshape(-1).to(torch.float64),
        freq_x,
        freq_y,
        geometry.padding_factor,
        geometry.grid_size,
        geometry.interpolation,
    )
    n_grid = geometry.grid_size**2
    flat_indices = (
        taps.indices.reshape(n_images, n_poses, n_pixels, -1)
        + (map_indices * n_grid)[:, :, None, None]
    )
    tap_weights = taps.weights.reshape(n_images, n_poses, n_pixels, -1)
    means = (class_means.reshape(-1)[flat_indices] * tap_weights).sum(-1)  # (images, poses, px)
    information = (class_information.reshape(-1)[flat_indices] * tap_weights).sum(-1)
    unshifted = unshift(images_fft[:, None, :], freq_x, freq_y, shifts, geometry.box_size)
    weights = hartigan_weights(information, (ctfs**2)[:, None, :])
    residuals = unshifted - ctfs[:, None, :] * means
    image_power = (images_fft.real**2 + images_fft.imag**2).sum(-1, keepdim=True)
    return (weights * (residuals.real**2 + residuals.imag**2)).sum(-1) - image_power


def project_templates(
    class_means, class_information, inplane_angles, n_pixels, geometry: ProjectionGeometry
):
    """Templates of all classes at the given angles: two ``(n_classes, n_angles, n_pixels)``."""
    taps = InterpolationTaps(
        inplane_angles.to(torch.float64),
        geometry.freq_x[:n_pixels],
        geometry.freq_y[:n_pixels],
        geometry.padding_factor,
        geometry.grid_size,
        geometry.interpolation,
    )
    return (
        interpolate(class_means, taps.indices, taps.weights),
        interpolate(class_information, taps.indices, taps.weights),
    )


def unshift_images(images_fft, shifts, freq_x, freq_y, box_size):
    """``images_fft (n_images, n_pixels)``, ``shifts (n_images, n_shifts, 2)`` -> ``T_s^H x``."""
    return unshift(images_fft[:, None, :], freq_x, freq_y, shifts, box_size)
