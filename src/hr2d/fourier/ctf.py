# This file reimplements selected RELION strategies in Python/PyTorch.
# RELION's source code (https://github.com/3dem/relion) was consulted
# during development.
# Adapted from: src/ctf.h, src/ctf.cpp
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
#   Authors:     Carlos Oscar S. Sorzano (coss@cnb.csic.es)
#
#   Unidad de  Bioinformatica of Centro Nacional de Biotecnologia , CSIC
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
#   You should have received a copy of the GNU General Public License
#   along with this program; if not, write to the Free Software
#   Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA
#   02111-1307  USA
#
#    All comments concerning this program package may be sent to the
#    e-mail address 'xmipp@cnb.csic.es'
#
# HR2D implementation by David Silva-Sánchez, Roy R. Lederman and Roey Yadgar (2026).
# hr2d is distributed under the GNU General Public License, version 3 or any later version.
# SPDX-License-Identifier: GPL-3.0-or-later

"""RELION-convention 2D CTF, evaluated on the Fourier pixel list.

Follows RELION's ``CTF::getCTF`` (``src/ctf.h``)::

    wavelength = 12.2643247 / sqrt(V * (1 + 0.978466e-6 * V))           [Å, V in volts]
    defocus(phi) = -(dU + dV) / 2 - (dU - dV) / 2 * cos(2 * (phi - astigmatism_angle))
    phase = pi * wavelength * defocus * s^2 + pi / 2 * Cs * wavelength^3 * s^4
            - phase_shift - atan(Q0 / sqrt(1 - Q0^2))
    ctf = -scale * sin(phase) * exp(-bfactor * s^2 / 4)

with ``s`` the spatial frequency in 1/Å and ``phi = atan2(freq_y, freq_x)`` measured
in the image array axes. The CTF is positive (+Q0) at zero frequency for underfocus.
"""

from __future__ import annotations

import math

import torch


def electron_wavelength(voltage_kv: torch.Tensor) -> torch.Tensor:
    """Relativistic electron wavelength in Å for an accelerating voltage in kV."""
    voltage = voltage_kv * 1e3
    return 12.2643247 / torch.sqrt(voltage * (1.0 + voltage * 0.978466e-6))


def ctf_on_list(
    freq_x: torch.Tensor,
    freq_y: torch.Tensor,
    box_size: int,
    pixel_size,
    voltage_kv,
    spherical_aberration_mm,
    amplitude_contrast,
    defocus_u,
    defocus_v,
    defocus_angle,
    phase_shift=None,
    bfactor=None,
    scale=None,
) -> torch.Tensor:
    """CTF of each particle on the listed Fourier pixels.

    Args:
        freq_x, freq_y: ``(n_pixels,)`` integer Fourier indices.
        box_size: image size in pixels.
        pixel_size, voltage_kv, spherical_aberration_mm, amplitude_contrast,
        defocus_u, defocus_v (Å), defocus_angle (degrees), phase_shift (degrees),
        bfactor (Å^2), scale: per-particle values, each a scalar or ``(n_images,)``.

    Returns:
        ``(n_images, n_pixels)`` float32 CTF values.
    """

    def as_column(values):
        return torch.as_tensor(values, dtype=torch.float64, device=freq_x.device).reshape(-1, 1)

    pixel_size = as_column(pixel_size)
    voltage_kv = as_column(voltage_kv)
    spherical_aberration_angstrom = as_column(spherical_aberration_mm) * 1e7
    amplitude_contrast = as_column(amplitude_contrast)
    defocus_u = as_column(defocus_u)
    defocus_v = as_column(defocus_v)
    defocus_angle = as_column(defocus_angle)
    zeros = torch.zeros_like(defocus_u)
    phase_shift = as_column(phase_shift) if phase_shift is not None else zeros
    bfactor = as_column(bfactor) if bfactor is not None else zeros
    scale = as_column(scale) if scale is not None else torch.ones_like(defocus_u)

    spatial_freq_x = freq_x.to(torch.float64)[None] / (box_size * pixel_size)
    spatial_freq_y = freq_y.to(torch.float64)[None] / (box_size * pixel_size)
    spatial_freq_sq = spatial_freq_x**2 + spatial_freq_y**2
    wavelength = electron_wavelength(voltage_kv)
    azimuth = torch.atan2(spatial_freq_y, spatial_freq_x)
    defocus = -(defocus_u + defocus_v) / 2 - (defocus_u - defocus_v) / 2 * torch.cos(
        2 * (azimuth - torch.deg2rad(defocus_angle))
    )
    amplitude_phase = torch.atan(amplitude_contrast / torch.sqrt(1 - amplitude_contrast**2))
    phase = (
        math.pi * wavelength * defocus * spatial_freq_sq
        + math.pi / 2 * spherical_aberration_angstrom * wavelength**3 * spatial_freq_sq**2
        - torch.deg2rad(phase_shift)
        - amplitude_phase
    )
    ctf = -scale * torch.sin(phase) * torch.exp(-bfactor / 4 * spatial_freq_sq)
    return ctf.to(torch.float32)
