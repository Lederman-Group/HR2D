# This file reimplements selected RELION strategies in Python/PyTorch.
# RELION's source code (https://github.com/3dem/relion) was consulted
# during development.
# Adapted from: src/projector.cpp, src/backprojector.cpp, src/healpix_sampling.cpp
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

"""Bilinear interpolation on the oversampled Fourier grid of the class references.

Each class reference lives on a *full-plane* complex grid of ``grid_size x grid_size``
points (``grid_size = padding_factor * box_size``), stored in standard FFT order (origin
at ``[0, 0]``, indices taken modulo ``grid_size``). ``ifft2`` of such a grid is the
real-space reference, zero-padded ``padding_factor`` times.

An image pixel with Fourier index ``k`` observed at in-plane angle ``psi`` reads the
reference grid at

    q = padding_factor * Q(psi)^T k,     Q(psi) = [[cos, -sin], [sin, cos]],

so the image is the reference rotated by ``+psi`` (counter-clockwise in the array's
(x, y) axes). The conversion to RELION's ``rlnAnglePsi`` (= ``-psi``) is done on I/O.

Reading the grid at ``q`` uses the 4 bilinear neighbours ("taps") of ``q``. Writing
(back-projection) scatters to the same taps with the same weights, which makes it the
exact adjoint of reading. Back-projection also writes each value's Friedel mirror
(conjugated, at ``-q``); since the taps of ``-q`` are the mirrored taps of ``q``, the
accumulated sums are exactly Hermitian and no special case is needed for ``freq_x = 0``.
"""

from __future__ import annotations

import torch


def reference_grid_size(box_size: int, padding_factor: int) -> int:
    return padding_factor * box_size


def rotated_grid_coordinates(
    inplane_angles: torch.Tensor,
    freq_x: torch.Tensor,
    freq_y: torch.Tensor,
    padding_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Grid coordinates ``q`` read by each pixel at each angle.

    Args:
        inplane_angles: ``(n_angles,)`` angles in degrees.
        freq_x, freq_y: ``(n_pixels,)`` Fourier indices.

    Returns:
        ``grid_x, grid_y``, each ``(n_angles, n_pixels)`` float64.
    """
    angles = torch.deg2rad(inplane_angles.to(torch.float64))[:, None]
    cos, sin = torch.cos(angles), torch.sin(angles)
    freq_x = freq_x.to(torch.float64)[None]
    freq_y = freq_y.to(torch.float64)[None]
    # Q^T k with Q = [[cos, -sin], [sin, cos]]
    grid_x = padding_factor * (cos * freq_x + sin * freq_y)
    grid_y = padding_factor * (-sin * freq_x + cos * freq_y)
    return grid_x, grid_y


def bilinear_taps(grid_x, grid_y, grid_size: int, dtype=torch.float32):
    """The 4 bilinear neighbours of each coordinate.

    Returns:
        ``indices`` (..., 4) int64 into a flattened ``grid_size x grid_size`` grid and
        ``weights`` (..., 4) of ``dtype`` (they sum to 1).
    """
    x0 = torch.floor(grid_x)
    y0 = torch.floor(grid_y)
    frac_x = (grid_x - x0).to(dtype)
    frac_y = (grid_y - y0).to(dtype)
    x0 = x0.to(torch.int64)
    y0 = y0.to(torch.int64)
    col_0, col_1 = x0 % grid_size, (x0 + 1) % grid_size
    row_0, row_1 = (y0 % grid_size) * grid_size, ((y0 + 1) % grid_size) * grid_size
    indices = torch.stack([row_0 + col_0, row_0 + col_1, row_1 + col_0, row_1 + col_1], dim=-1)
    weights = torch.stack(
        [
            (1 - frac_x) * (1 - frac_y),
            frac_x * (1 - frac_y),
            (1 - frac_x) * frac_y,
            frac_x * frac_y,
        ],
        dim=-1,
    )
    return indices, weights


def nearest_taps(grid_x, grid_y, grid_size: int, dtype=torch.float32):
    """Nearest-neighbour "interpolation": one tap with weight 1."""
    col = torch.round(grid_x).to(torch.int64) % grid_size
    row = torch.round(grid_y).to(torch.int64) % grid_size
    indices = (row * grid_size + col)[..., None]
    return indices, torch.ones_like(indices, dtype=dtype)


class InterpolationTaps:
    """Taps of every pixel at every angle.

    Attributes:
        indices, weights: ``(n_angles, n_pixels, n_taps)`` taps of ``+q``.
        mirror_indices, mirror_weights: taps of ``-q`` (only if ``with_mirror``).
    """

    def __init__(
        self,
        inplane_angles,
        freq_x,
        freq_y,
        padding_factor: int,
        grid_size: int,
        interpolation: str = "bilinear",
        with_mirror: bool = False,
        dtype=torch.float32,
    ):
        taps_fn = bilinear_taps if interpolation == "bilinear" else nearest_taps
        grid_x, grid_y = rotated_grid_coordinates(inplane_angles, freq_x, freq_y, padding_factor)
        self.indices, self.weights = taps_fn(grid_x, grid_y, grid_size, dtype)
        if with_mirror:
            self.mirror_indices, self.mirror_weights = taps_fn(-grid_x, -grid_y, grid_size, dtype)


def interpolate(maps: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Read flattened maps ``(n_maps, grid_size**2)`` at taps ``(n_angles, n_pixels, n_taps)``.

    Returns:
        ``(n_maps, n_angles, n_pixels)``.
    """
    n_maps = maps.shape[0]
    n_angles, n_pixels, n_taps = indices.shape
    values = maps[:, indices.reshape(-1)].reshape(n_maps, n_angles, n_pixels, n_taps)
    real_dtype = values.real.dtype if values.is_complex() else values.dtype
    return (values * weights.to(real_dtype)).sum(-1)


def scatter_add(
    accumulator: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor, values: torch.Tensor
) -> None:
    """In place ``accumulator[indices] += weights * values`` (back-projection).

    ``accumulator`` is a flat ``(grid_size**2,)`` map; ``values`` has the shape of
    ``indices`` without the last (taps) axis.
    """
    real_dtype = values.real.dtype if values.is_complex() else values.dtype
    contributions = values[..., None] * weights.to(real_dtype)
    accumulator.index_add_(0, indices.reshape(-1), contributions.reshape(-1).to(accumulator.dtype))


def inplane_angle_grid(step_degrees: float, offset_fraction: float = 0.0) -> torch.Tensor:
    """RELION's in-plane grid: ``n = round(360 / step)`` angles ``(m + offset) * 360 / n``."""
    n_angles = max(1, int(round(360.0 / step_degrees)))
    step = 360.0 / n_angles
    return (torch.arange(n_angles, dtype=torch.float64) + offset_fraction) * step
