# This file reimplements selected RELION strategies in Python/PyTorch.
# RELION's source code (https://github.com/3dem/relion) was consulted
# during development.
#
# Original copyright notice from RELION:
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

"""RELION particle STAR files (3.0 single-table and 3.1+ optics-group formats).

Everything is normalised into a :class:`ParticleTable` of per-particle arrays in physical
units (Å, kV, mm, degrees). Angles and origins are kept in RELION's conventions
(``rlnAnglePsi``, ``rlnOriginX/YAngst``); RELION 3.0 pixel origins are converted to Å.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import starfile


@dataclass
class ParticleTable:
    image_names: np.ndarray  # "index@stack" strings, as in rlnImageName
    pixel_size: np.ndarray  # Å / pixel
    image_size: np.ndarray  # box size in pixels (0 if unknown)
    voltage: np.ndarray  # kV
    spherical_aberration: np.ndarray  # mm
    amplitude_contrast: np.ndarray
    defocus_u: np.ndarray  # Å
    defocus_v: np.ndarray  # Å
    defocus_angle: np.ndarray  # degrees
    phase_shift: np.ndarray  # degrees
    bfactor: np.ndarray  # Å^2
    ctf_scale: np.ndarray
    origin_x_angstrom: np.ndarray  # rlnOriginXAngst
    origin_y_angstrom: np.ndarray  # rlnOriginYAngst
    angle_psi: np.ndarray  # rlnAnglePsi, degrees (RELION convention)
    class_number: np.ndarray  # rlnClassNumber, 1-based (0 if absent)
    optics_group: np.ndarray  # 1-based
    particles_df: pd.DataFrame = field(repr=False)
    optics_df: pd.DataFrame | None = field(default=None, repr=False)
    star_dir: str = "."

    def __len__(self) -> int:
        return len(self.image_names)


def _column(table: pd.DataFrame, name: str, default, n_rows: int) -> np.ndarray:
    if name in table.columns:
        return table[name].to_numpy()
    return np.full(n_rows, default)


def read_particles(path: str) -> ParticleTable:
    data = starfile.read(path, always_dict=True)
    if "particles" in data:
        particles = data["particles"].reset_index(drop=True)
        optics = data.get("optics")
    else:  # RELION 3.0: a single (possibly unnamed) table
        particles = next(iter(data.values())).reset_index(drop=True)
        optics = None
    n_particles = len(particles)

    optics_group = _column(particles, "rlnOpticsGroup", 1, n_particles).astype(int)
    if optics is not None:
        optics = optics.set_index("rlnOpticsGroup", drop=False)

        def per_particle(name, default):
            """A value from the particle table if present, else from the particle's optics group."""
            if name in particles.columns:
                return particles[name].to_numpy()
            if name in optics.columns:
                return optics.loc[optics_group, name].to_numpy()
            return np.full(n_particles, default)

        pixel_size = per_particle("rlnImagePixelSize", np.nan).astype(float)
        image_size = per_particle("rlnImageSize", 0).astype(int)
        voltage = per_particle("rlnVoltage", 300.0).astype(float)
        spherical_aberration = per_particle("rlnSphericalAberration", 2.7).astype(float)
        amplitude_contrast = per_particle("rlnAmplitudeContrast", 0.1).astype(float)
    else:
        if "rlnImagePixelSize" in particles.columns:
            pixel_size = particles["rlnImagePixelSize"].to_numpy(float)
        elif (
            "rlnDetectorPixelSize" in particles.columns and "rlnMagnification" in particles.columns
        ):
            detector_pixel_um = particles["rlnDetectorPixelSize"].to_numpy(float)
            pixel_size = 1e4 * detector_pixel_um / particles["rlnMagnification"].to_numpy(float)
        else:
            pixel_size = np.full(n_particles, np.nan)
        image_size = _column(particles, "rlnImageSize", 0, n_particles).astype(int)
        voltage = _column(particles, "rlnVoltage", 300.0, n_particles).astype(float)
        spherical_aberration = _column(
            particles, "rlnSphericalAberration", 2.7, n_particles
        ).astype(float)
        amplitude_contrast = _column(particles, "rlnAmplitudeContrast", 0.1, n_particles).astype(
            float
        )

    if "rlnOriginXAngst" in particles.columns:
        origin_x = particles["rlnOriginXAngst"].to_numpy(float)
        origin_y = particles["rlnOriginYAngst"].to_numpy(float)
    else:  # RELION 3.0: origins in pixels
        origin_x = _column(particles, "rlnOriginX", 0.0, n_particles).astype(float) * pixel_size
        origin_y = _column(particles, "rlnOriginY", 0.0, n_particles).astype(float) * pixel_size

    def column(name, default):
        return _column(particles, name, default, n_particles)

    return ParticleTable(
        image_names=particles["rlnImageName"].to_numpy(str),
        pixel_size=pixel_size,
        image_size=image_size,
        voltage=voltage,
        spherical_aberration=spherical_aberration,
        amplitude_contrast=amplitude_contrast,
        defocus_u=column("rlnDefocusU", 0.0).astype(float),
        defocus_v=column("rlnDefocusV", 0.0).astype(float),
        defocus_angle=column("rlnDefocusAngle", 0.0).astype(float),
        phase_shift=column("rlnPhaseShift", 0.0).astype(float),
        bfactor=column("rlnCtfBfactor", 0.0).astype(float),
        ctf_scale=column("rlnCtfScalefactor", 1.0).astype(float),
        origin_x_angstrom=origin_x,
        origin_y_angstrom=origin_y,
        angle_psi=column("rlnAnglePsi", 0.0).astype(float),
        class_number=column("rlnClassNumber", 0).astype(int),
        optics_group=optics_group,
        particles_df=particles,
        optics_df=optics.reset_index(drop=True) if optics is not None else None,
        star_dir=os.path.dirname(os.path.abspath(path)),
    )


def write_data_star(
    path: str,
    table: ParticleTable,
    class_number: np.ndarray,
    angle_psi: np.ndarray,
    origin_x_angstrom: np.ndarray,
    origin_y_angstrom: np.ndarray,
    extra_columns: dict[str, np.ndarray] | None = None,
) -> None:
    """Write a RELION 3.1+ ``run_itNNN_data.star`` (optics + particles tables)."""
    particles = table.particles_df.copy()
    for pixel_origin in ("rlnOriginX", "rlnOriginY"):
        if pixel_origin in particles.columns:
            particles = particles.drop(columns=pixel_origin)
    particles["rlnClassNumber"] = class_number.astype(int)
    particles["rlnAnglePsi"] = angle_psi
    particles["rlnAngleRot"] = 0.0
    particles["rlnAngleTilt"] = 0.0
    particles["rlnOriginXAngst"] = origin_x_angstrom
    particles["rlnOriginYAngst"] = origin_y_angstrom
    for name, values in (extra_columns or {}).items():
        particles[name] = values
    if table.optics_df is not None:
        optics = table.optics_df
    else:
        optics = optics_table_from_particles(table)
        particles["rlnOpticsGroup"] = table.optics_group
        moved_to_optics = [
            "rlnMagnification",
            "rlnDetectorPixelSize",
            "rlnVoltage",
            "rlnSphericalAberration",
            "rlnAmplitudeContrast",
        ]
        particles = particles.drop(columns=[c for c in moved_to_optics if c in particles.columns])
    starfile.write({"optics": optics, "particles": particles}, path, overwrite=True)


def optics_table_from_particles(table: ParticleTable) -> pd.DataFrame:
    """Build a RELION 3.1 optics table for a RELION 3.0 particle table."""
    rows = []
    for group in np.unique(table.optics_group):
        first = int(np.flatnonzero(table.optics_group == group)[0])
        rows.append(
            {
                "rlnOpticsGroupName": f"opticsGroup{group}",
                "rlnOpticsGroup": int(group),
                "rlnVoltage": table.voltage[first],
                "rlnSphericalAberration": table.spherical_aberration[first],
                "rlnAmplitudeContrast": table.amplitude_contrast[first],
                "rlnImagePixelSize": table.pixel_size[first],
                "rlnImageSize": int(table.image_size[first]),
                "rlnImageDimensionality": 2,
            }
        )
    return pd.DataFrame(rows)
