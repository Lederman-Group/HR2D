# This file reimplements selected RELION strategies in Python/PyTorch.
# RELION's source code (https://github.com/3dem/relion) was consulted
# during development.
# Adapted from: src/ml_optimiser.cpp, src/ml_model.cpp, src/backprojector.cpp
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

"""Iteration driver: the RELION-style schedule around the Hartigan sweep.

Each iteration (RELION's ``iterate`` order, adapted to hard assignment):
  1. image sizes: the current Fourier radius (resolution + ``incr_size``) and the coarse
     radius (from the angular step and the particle diameter);
  2. rebuild the class sums at the current radius;
  3. one Hartigan (or Lloyd) sweep over all particles;
  4. class centring (member offsets are updated, so the fit is unchanged);
  5. next resolution from the per-class SSNR (RELION's "data vs prior" rule);
  6. write ``run_itNNN_{classes.mrcs, data.star, model.star}`` and a checkpoint.

With ``minibatch.online_iterations > 0`` (CryoSPARC-style schedule, ``_scheduled_iteration``) the
first iterations visit one minibatch each and only the particles already processed are in the
class sums (``active``; the others have class -1); then ``minibatch.full_iterations`` full sweeps.
The class sums are rebuilt only when the radius grows or the poses changed outside a sweep.

Conventions (docs/relion_conventions.md): ``rlnAnglePsi = -inplane_angle`` and
``rlnOrigin (pixels) = -shift``.
"""

from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import pandas as pd
import starfile
import torch

from .analysis.gallery import plot_class_gallery
from .analysis.half_sets import STREAMED_STEP, half_set_resolution
from .config import RunConfig, to_dict
from .data.stream import ParticleData, choose_storage
from .hartigan.sweep import HartiganSweep
from .io.mrc import write_stack
from .io.star import read_particles, write_data_star
from .model.class_stats import ClassStats
from .preprocess.pipeline import Preprocessor
from .projector.reference import (
    build_class_templates,
    class_images,
    real_space_mask,
    template_filter,
)

MIN_RESOLUTION_SHELL = 5  # RELION's minres_map


def log(out_dir: str, message: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {message}"
    print(line, flush=True)
    with open(os.path.join(out_dir, "run.log"), "a") as log_file:
        log_file.write(line + "\n")


def relion_angle_from_inplane(inplane_angles: np.ndarray) -> np.ndarray:
    """hr2d in-plane angle -> rlnAnglePsi, wrapped to [-180, 180)."""
    return (-inplane_angles + 180.0) % 360.0 - 180.0


class Driver:
    def __init__(self, config: RunConfig):
        self.config = config
        os.makedirs(config.out_dir, exist_ok=True)
        self.device = torch.device(config.device)
        torch.backends.cuda.matmul.allow_tf32 = False  # scores need full fp32 precision

        self.table = read_particles(config.star)
        config.preprocess.image_sign = config.image_sign
        self.preprocessor = Preprocessor(
            self.table, config.preprocess, config.project_dir, self.device
        )
        self.table.image_size[self.table.image_size <= 0] = self.preprocessor.original_box_size
        self.box_size = self.preprocessor.box_size  # physical image box (pixels)
        # Fourier grid of the stored data: image_padding * box_size (= box_size unless padded)
        self.fft_box_size = self.preprocessor.fft_box_size
        self.image_padding = self.preprocessor.image_padding
        self.pixel_size = self.preprocessor.pixel_size
        self.pixels = self.preprocessor.pixels
        self.n_images = len(self.table)
        self.particle_diameter = config.particle_diameter or (self.box_size - 5) * self.pixel_size
        self.initial_resolution = config.ini_high or self.box_size * self.pixel_size / max(
            1, round(0.07 * self.box_size)
        )

        self.class_stats = ClassStats(
            config.n_classes,
            self.fft_box_size,
            config.padding_factor,
            self.pixels.freq_x,
            self.pixels.freq_y,
            config.interpolation,
            self.device,
        )

        start = time.time()
        particles_on_gpu = config.particles_on_gpu
        if isinstance(particles_on_gpu, str) and particles_on_gpu != "auto":
            particles_on_gpu = int(particles_on_gpu)
        storage, chunk_size, reason = choose_storage(
            self.n_images,
            self.pixels.n_pixels,
            self.device,
            particles_on_gpu,
            config.particle_storage,
            config.gpu_memory_fraction,
            config.cpu_memory_fraction,
        )
        self.data = ParticleData(self.preprocessor, storage, chunk_size, self.device)
        if self.data.is_resident:
            self.images_fft, self.ctfs = self.data.images_fft, self.data.ctfs
        log(
            config.out_dir,
            f"particle data: {storage}"
            + ("" if self.data.is_resident else f", {self.data.n_chunks} chunks of <= {chunk_size}")
            + f" ({reason})",
        )
        log(
            config.out_dir,
            f"preprocessed {self.n_images} particles, box {self.box_size}, "
            f"apix {self.pixel_size:.3f} "
            f"({time.time() - start:.1f}s); diameter {self.particle_diameter:.1f} A, "
            f"ini_high {self.initial_resolution:.1f} A",
        )
        self.grid_size = self.class_stats.grid_size
        self.template_filter = self._make_template_filter()
        if config.algorithm not in ("hartigan", "lloyd"):
            raise ValueError(f"algorithm must be 'hartigan' or 'lloyd', got {config.algorithm!r}")
        config.search.algorithm = config.algorithm
        config.search.max_shift = config.max_shift_fraction * self.box_size

    def _make_template_filter(self):
        """Real-space multiplier for the class means: reference mask x gridding correction."""
        config = self.config
        mode = {True: "diameter", False: "none"}.get(config.reference_mask, config.reference_mask)
        if mode == "box":  # hartigan_2dclass / CryoSPARC: only the box circle
            mask = real_space_mask(self.grid_size, self.box_size / 2 - 1, 1.0, self.device)
        elif mode == "diameter":  # RELION solvent flattening
            radius = self.particle_diameter / (2 * self.pixel_size)
            mask = real_space_mask(self.grid_size, radius, config.reference_mask_edge, self.device)
        elif mode == "none":
            mask = None
        else:
            raise ValueError(f"reference_mask must be 'box', 'diameter' or 'none', got {mode!r}")
        return template_filter(
            self.grid_size,
            self.device,
            mask=mask,
            gridding_correction=config.gridding_correction,
            interpolation=config.interpolation,
            correction_radius=self.box_size / 2,
        )

    # --- state -----------------------------------------------------------------------------

    @property
    def minibatch_size(self) -> int:
        return min(self.n_images, self.config.minibatch.particles_per_class * self.config.n_classes)

    def initialise_state(self):
        """RELION initialisation: shuffled round-robin classes, random in-plane angles.

        With the minibatch schedule, only the first minibatch of one random order of the particles
        is assigned; the others start in no class (-1, ``active`` False).
        """
        config = self.config
        generator = torch.Generator().manual_seed(config.seed)
        shuffled = torch.randperm(self.n_images, generator=generator)
        assignments = torch.empty(self.n_images, dtype=torch.long)
        active = torch.ones(self.n_images, dtype=torch.bool)
        if config.uses_minibatches:
            first = shuffled[: self.minibatch_size]
            assignments.fill_(-1)
            assignments[first] = torch.arange(len(first)) % config.n_classes
            active.fill_(False)
            active[first] = True
        else:
            assignments[shuffled] = torch.arange(self.n_images) % config.n_classes
        self.permutation = shuffled.to(self.device)
        self.active = active.to(self.device)
        inplane_angles = torch.rand(self.n_images, generator=generator, dtype=torch.float64) * 360.0
        if config.use_star_offsets:
            origins = np.stack([self.table.origin_x_angstrom, self.table.origin_y_angstrom], 1)
            shifts = -origins / self.pixel_size
        else:
            shifts = np.zeros((self.n_images, 2))
        self.assignments = assignments.to(self.device)
        self.inplane_angles = inplane_angles.to(self.device)
        self.shifts = torch.as_tensor(shifts, dtype=torch.float32, device=self.device)
        self.iteration = 0
        # resolution shells are counted on the (possibly padded) Fourier grid
        self.resolution_shell = round(self.fft_box_size * self.pixel_size / self.initial_resolution)
        self.history = []
        self._sums_radius = None  # radius at which the class sums were last rebuilt

    def state_dict(self) -> dict:
        return {
            "iteration": self.iteration,
            "assignments": self.assignments.cpu(),
            "inplane_angles": self.inplane_angles.cpu(),
            "shifts": self.shifts.cpu(),
            "active": self.active.cpu(),
            "permutation": self.permutation.cpu(),
            "resolution_shell": self.resolution_shell,
            "history": self.history,
            "config": to_dict(self.config),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(),
        }

    def save_checkpoint(self):
        path = os.path.join(self.config.out_dir, "checkpoint.pt")
        temporary = path + ".tmp"
        torch.save(self.state_dict(), temporary)
        os.replace(temporary, path)  # atomic: a crash never leaves a half-written checkpoint

    def load_checkpoint(self) -> bool:
        path = os.path.join(self.config.out_dir, "checkpoint.pt")
        if not os.path.exists(path):
            return False
        state = torch.load(path, weights_only=False)

        def get(new_key, old_key):  # checkpoints written before the renaming used the old keys
            return state[new_key] if new_key in state else state[old_key]

        self.iteration = get("iteration", "it")
        self.resolution_shell = get("resolution_shell", "maxres")
        self.history = state["history"]
        self.assignments = get("assignments", "cls").to(self.device)
        self.inplane_angles = get("inplane_angles", "psi").to(self.device)
        self.shifts = state["shifts"].to(self.device)
        # checkpoints written before the minibatch schedule: every particle in a class
        self.active = state.get("active", torch.ones(self.n_images, dtype=torch.bool)).to(
            self.device
        )
        self.permutation = state.get("permutation", torch.arange(self.n_images)).to(self.device)
        self._sums_radius = None
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        log(self.config.out_dir, f"resumed from checkpoint after iteration {self.iteration}")
        return True

    # --- image sizes -------------------------------------------------------------------------

    def fourier_radii(self) -> tuple[float, float]:
        """(current radius, coarse radius) in Fourier pixels, following RELION."""
        config = self.config
        if config.full_resolution:
            radius = self.fft_box_size / 2
        else:
            increment = config.incr_size * self.image_padding  # incr_size is in unpadded pixels
            radius = min(self.resolution_shell + increment, self.fft_box_size / 2)
        # coarse pass: the resolution at which one angular step moves the particle edge by 1/1.5 px
        rotated_distance = (config.search.psi_step / 360.0) * math.pi * self.particle_diameter
        coarse_resolution = rotated_distance / 1.5
        coarse_radius = min(
            radius, math.ceil(self.pixel_size * self.fft_box_size / coarse_resolution)
        )
        return radius, coarse_radius

    # --- helpers -----------------------------------------------------------------------------

    def _class_templates(self):
        stats = self.class_stats
        return build_class_templates(
            stats.backprojected_images,
            stats.hessian_diagonal(),
            self.grid_size,
            self.template_filter,
        )

    def _class_images(self, class_means):
        """Real-space class averages on the physical box: ``(n_classes, box, box)``."""
        return class_images(
            class_means,
            self.pixels,
            self.config.padding_factor,
            self.grid_size,
            interpolation=self.config.interpolation,
            crop_to=self.box_size,
        )

    def _grid_shells(self) -> torch.Tensor:
        """Fourier shell (in image pixels) of every point of the oversampled grid, flattened."""
        coords = torch.fft.fftfreq(self.grid_size, d=1.0 / self.grid_size, device=self.device)
        distance = (
            torch.sqrt(coords[:, None] ** 2 + coords[None, :] ** 2) / self.config.padding_factor
        )
        return torch.round(distance).long().reshape(-1)

    def _next_resolution_shell(self, radius):
        """RELION's rule on the class SSNR ``T * (|mu|^2 * h - 1)`` (whitened units).

        For each class, the last shell before the SSNR first drops below 1; the result is
        the maximum over classes (at least ``MIN_RESOLUTION_SHELL``).
        """
        class_means, class_information = self._class_templates()
        shell = self._grid_shells()
        n_shells = int(radius) + 1
        in_range = shell < n_shells
        ssnr = self.config.tau2_fudge * (class_means.abs() ** 2 * class_information - 1.0)
        per_class_shell = []
        for k in range(self.config.n_classes):
            if int(self.class_stats.populations[k]) == 0:
                per_class_shell.append(0)
                continue
            shell_sum = torch.zeros(n_shells, device=self.device).index_add_(
                0, shell[in_range], ssnr[k][in_range].float()
            )
            shell_count = torch.zeros(n_shells, device=self.device).index_add_(
                0, shell[in_range], (class_information[k][in_range] > 0).float()
            )
            mean_ssnr = (shell_sum / shell_count.clamp_min(1)).cpu().numpy()
            below_one = np.flatnonzero(mean_ssnr[1:] < 1.0)
            per_class_shell.append(int(below_one[0]) if len(below_one) else n_shells - 1)
        nonempty = [
            s
            for s, n in zip(per_class_shell, self.class_stats.populations.tolist(), strict=True)
            if n > 0
        ]
        return max([MIN_RESOLUTION_SHELL, *nonempty]), per_class_shell

    def _center_classes(self) -> float:
        """Move each class's centre of mass to the box centre.

        The centre of mass is taken over the part of the class average that stands out from
        the background with the particle's polarity: particles may come out bright or dark
        depending on the data's contrast convention (RELION assumes bright and uses the
        positive pixels only). The class mean is shifted by ``-com`` and every member's offset
        by ``Q(psi) com``, so the model predictions are unchanged. Returns the largest shift (px).
        """
        class_means, _ = self._class_templates()
        images = self._class_images(class_means)
        coords = (
            torch.arange(self.box_size, device=self.device, dtype=torch.float32)
            - self.box_size // 2
        )
        distance = torch.sqrt(coords[:, None] ** 2 + coords[None, :] ** 2)
        inside_box = distance < self.box_size / 2
        outer_ring = inside_box & (distance > 0.4 * self.box_size)
        centre_disk = distance < 0.25 * self.box_size
        background = images[:, outer_ring].mean(1)[:, None, None]
        contrast = images - background
        polarity = torch.sign(contrast[:, centre_disk].sum(1))[:, None, None]  # +1 bright, -1 dark
        polarity = torch.where(polarity == 0, torch.ones_like(polarity), polarity)
        signal = (polarity * contrast).clamp_min(0) * inside_box
        mass = signal.sum((1, 2)).clamp_min(1e-30)
        com_x = (signal * coords[None, None, :]).sum((1, 2)) / mass
        com_y = (signal * coords[None, :, None]).sum((1, 2)) / mass
        centres = torch.stack([com_x, com_y], 1)
        distance = centres.norm(dim=1, keepdim=True)
        limit = self.config.search.offset_range
        centres = torch.where(distance > limit, centres * limit / distance.clamp_min(1e-9), centres)
        centres[self.class_stats.populations == 0] = 0
        member_centres = centres[self.assignments.clamp_min(0)] * self.active[:, None]
        angles = torch.deg2rad(self.inplane_angles).float()
        cos, sin = torch.cos(angles), torch.sin(angles)
        rotated = torch.stack(
            [
                cos * member_centres[:, 0] - sin * member_centres[:, 1],
                sin * member_centres[:, 0] + cos * member_centres[:, 1],
            ],
            1,
        )  # Q(psi) com
        max_shift = self.config.search.max_shift
        self.shifts = (self.shifts + rotated).clamp(-max_shift, max_shift)
        return float(centres.norm(dim=1).max())

    def _reseed_empty_classes(self) -> int:
        """Give every empty class a random half of the currently largest class.

        Used by the minibatch schedule only, where a class can empty while few particles are
        in the sums; ordinary runs leave an empty class empty, as RELION's EM classification.
        """
        populations = torch.bincount(self.assignments[self.active], minlength=self.config.n_classes)
        generator = torch.Generator(device=self.device).manual_seed(
            self.config.seed + 1000 + self.iteration
        )
        n_reseeded = 0
        for empty_class in torch.nonzero(populations == 0).flatten().tolist():
            largest = int(populations.argmax())
            members = torch.nonzero(self.assignments == largest).flatten()
            moved = members[
                torch.randperm(len(members), generator=generator, device=self.device)[
                    : len(members) // 2
                ]
            ]
            self.assignments[moved] = empty_class
            populations[largest] -= len(moved)
            populations[empty_class] += len(moved)
            n_reseeded += 1
        return n_reseeded

    # --- output ------------------------------------------------------------------------------

    def write_outputs(self, radius, per_class_shell, half_sets: bool = True):
        """Write ``run_itNNN_{classes.mrcs, data.star, model.star}`` in RELION's formats."""
        config = self.config
        root = os.path.join(config.out_dir, f"run_it{self.iteration:03d}")
        class_means, _ = self._class_templates()
        images = self._class_images(class_means).cpu().numpy()
        write_stack(root + "_classes.mrcs", images, self.pixel_size)
        # half-set FRC: a full pass over the data, so not in the online iterations of the
        # minibatch schedule (and only once every particle is in a class)
        if config.half_set_resolution and half_sets and bool(self.active.all()):
            self._write_class_resolution(root, images, per_class_shell)
        origins = -self.shifts.cpu().numpy() * self.pixel_size
        write_data_star(
            root + "_data.star",
            self.table,
            self.assignments.cpu().numpy() + 1,
            relion_angle_from_inplane(self.inplane_angles.cpu().numpy()),
            origins[:, 0],
            origins[:, 1],
        )
        populations = (
            torch.bincount(self.assignments[self.active], minlength=config.n_classes).cpu().numpy()
        )
        fft_box_angstrom = self.fft_box_size * self.pixel_size  # converts Fourier shells to Å
        classes = pd.DataFrame(
            {
                "rlnReferenceImage": [
                    f"{k + 1:06d}@{os.path.basename(root)}_classes.mrcs"
                    for k in range(config.n_classes)
                ],
                "rlnClassDistribution": populations / max(1, populations.sum()),
                "rlnAccuracyRotations": 999.0,
                "rlnAccuracyTranslationsAngst": 999.0,
                "rlnEstimatedResolution": [
                    fft_box_angstrom / s if s > 0 else 999.0 for s in per_class_shell
                ],
                "rlnOverallFourierCompleteness": 0.0,
                "rlnClassPriorOffsetX": 0.0,
                "rlnClassPriorOffsetY": 0.0,
            }
        )
        general = {
            "rlnReferenceDimensionality": 2,
            "rlnDataDimensionality": 2,
            "rlnOriginalImageSize": self.box_size,
            "rlnCurrentResolution": fft_box_angstrom / max(radius, 1e-9),
            "rlnCurrentImageSize": int(2 * radius / self.image_padding),
            "rlnPaddingFactor": float(config.padding_factor),
            "rlnIsHelix": 0,
            "rlnFourierSpaceInterpolator": 1,
            "rlnMinRadiusNnInterpolation": 10,
            "rlnPixelSize": self.pixel_size,
            "rlnNrClasses": config.n_classes,
            "rlnNrBodies": 1,
            "rlnNrGroups": 1,
            "rlnNrOpticsGroups": 1,
            "rlnTau2FudgeFactor": config.tau2_fudge,
            "rlnNormCorrectionAverage": 1.0,
            "rlnSigmaOffsetsAngst": 0.0,
            "rlnOrientationalPriorMode": 0,
            "rlnSigmaPriorRotAngle": 0.0,
            "rlnSigmaPriorTiltAngle": 0.0,
            "rlnSigmaPriorPsiAngle": 0.0,
            "rlnLogLikelihood": -self.history[-1]["approx_loss"] if self.history else 0.0,
            "rlnAveragePmax": 1.0,
        }
        starfile.write(
            {"model_general": general, "model_classes": classes},
            root + "_model.star",
            overwrite=True,
        )

    # --- main loop ---------------------------------------------------------------------------

    def _write_class_resolution(self, root, images, per_class_shell):
        """Half-set FRC resolution of every class (CSV) and the class gallery (PNG)."""
        config = self.config
        streamed = not self.data.is_resident
        result = half_set_resolution(
            None if streamed else self.images_fft,
            None if streamed else self.ctfs,
            self.assignments,
            self.inplane_angles,
            self.shifts,
            config.n_classes,
            self.fft_box_size,
            self.pixel_size,
            self.pixels,
            config.padding_factor,
            config.interpolation,
            self.template_filter,
            chunks=self.data.chunks() if streamed else None,
        )
        fft_box_angstrom = self.fft_box_size * self.pixel_size
        pd.DataFrame(
            {
                "class": np.arange(1, config.n_classes + 1),
                "particles": result.populations,
                "particles_half1": result.half_populations[:, 0],
                "particles_half2": result.half_populations[:, 1],
                "resolution_frc05": result.resolution_frc05,
                "resolution_frc0143": result.resolution_frc0143,
                "resolution_ssnr": [
                    fft_box_angstrom / s if s > 0 else np.nan for s in per_class_shell
                ],
            }
        ).to_csv(root + "_class_resolution.csv", index=False)
        np.save(root + "_class_frc.npy", result.frc.astype(np.float32))
        plot_class_gallery(
            images,
            result.populations,
            result.resolution_frc05,
            self.pixel_size,
            root + "_classes.png",
            title=f"{config.algorithm}  iteration {self.iteration} (half-set FRC 0.5)",
        )

    def _rebuild_class_stats(self, n_pixels) -> None:
        """Recompute the class sums at the current radius (only particles in a class count)."""
        all_active = bool(self.active.all())
        if self.data.is_resident and not all_active:
            stats, step = self.class_stats, 2048
            stats.reset()
            active_ids = torch.nonzero(self.active).flatten()
            for start in range(0, len(active_ids), step):
                ids = active_ids[start : start + step]
                images_fft = self.images_fft[ids, :n_pixels]
                stats.accumulate(
                    self.assignments[ids],
                    images_fft,
                    self.ctfs[ids, :n_pixels],
                    self.inplane_angles[ids],
                    self.shifts[ids],
                )
            return
        if self.data.is_resident:
            self.class_stats.rebuild(
                self.assignments,
                self.images_fft[:, :n_pixels],
                self.ctfs[:, :n_pixels],
                self.inplane_angles,
                self.shifts,
            )
            return
        stats, step = self.class_stats, STREAMED_STEP
        stats.reset()
        for chunk in self.data.chunks(n_pixels):
            for start in range(0, len(chunk.ids), step):
                rows = torch.arange(start, min(start + step, len(chunk.ids)), device=self.device)
                if not all_active:
                    rows = rows[self.active[chunk.ids[rows]]]
                ids = chunk.ids[rows]
                stats.accumulate(
                    self.assignments[ids],
                    chunk.images_fft[rows],
                    chunk.ctfs[rows],
                    self.inplane_angles[ids],
                    self.shifts[ids],
                )
            del (
                chunk
            )  # free it before the next chunk is built (only one chunk on the GPU at a time)

    def _sweep(self, n_pixels, n_pixels_coarse, particle_ids=None):
        """One sweep over every particle (or over ``particle_ids``, a minibatch, in that order).

        All at once (resident) or chunk by chunk (streamed).
        """
        config = self.config
        if particle_ids is not None and not self.data.is_resident:
            return self._sweep_streamed_minibatch(n_pixels, n_pixels_coarse, particle_ids)
        if self.data.is_resident:
            sweep = HartiganSweep(
                self.images_fft,
                self.ctfs,
                self.pixels,
                self.class_stats,
                self.assignments,
                self.inplane_angles,
                self.shifts,
                config.search,
                n_pixels,
                n_pixels_coarse,
                self.template_filter,
                active=self.active,
            )
            order = (
                torch.randperm(self.n_images, device=self.device)
                if particle_ids is None
                else particle_ids
            )
            return sweep, sweep.sweep(order)
        # streamed: a fixed buffer the chunks are copied into (keeps a captured CUDA graph valid)
        rows = self.data.max_chunk_rows
        sweep = HartiganSweep(
            torch.zeros(rows, n_pixels, dtype=torch.complex64, device=self.device),
            torch.zeros(rows, n_pixels, dtype=torch.float32, device=self.device),
            self.pixels,
            self.class_stats,
            self.assignments,
            self.inplane_angles,
            self.shifts,
            config.search,
            n_pixels,
            n_pixels_coarse,
            self.template_filter,
            image_ids=torch.zeros(rows, dtype=torch.long, device=self.device),
            active=self.active,
        )
        generator = torch.Generator().manual_seed(config.seed * 100003 + self.iteration)
        sweep.begin_sweep()
        for chunk in self.data.chunks(n_pixels, generator=generator):
            sweep.load_chunk(chunk.images_fft, chunk.ctfs, chunk.ids)
            n_rows = len(chunk.ids)
            del chunk  # copied into the sweep's buffer; free it before the next one is built
            sweep.sweep_rows(torch.randperm(n_rows, device=self.device))
        result = sweep.finish_sweep()
        sweep.images_fft = sweep.ctfs = None  # release the chunk buffer (the state is kept)
        return sweep, result

    def _sweep_streamed_minibatch(self, n_pixels, n_pixels_coarse, particle_ids):
        """A minibatch of a streamed run: loaded with ``ParticleData.load``, at most one chunk's
        worth of particles on the GPU at a time."""
        rows = min(self.data.max_chunk_rows, len(particle_ids))
        sweep = HartiganSweep(
            torch.zeros(rows, n_pixels, dtype=torch.complex64, device=self.device),
            torch.zeros(rows, n_pixels, dtype=torch.float32, device=self.device),
            self.pixels,
            self.class_stats,
            self.assignments,
            self.inplane_angles,
            self.shifts,
            self.config.search,
            n_pixels,
            n_pixels_coarse,
            self.template_filter,
            image_ids=torch.zeros(rows, dtype=torch.long, device=self.device),
            active=self.active,
        )
        sweep.begin_sweep()
        for start in range(0, len(particle_ids), rows):
            piece = particle_ids[start : start + rows]
            chunk = self.data.load(piece.cpu().numpy(), n_pixels)
            sweep.load_chunk(chunk.images_fft, chunk.ctfs, chunk.ids)
            n_rows = len(chunk.ids)
            del chunk
            sweep.sweep_rows(torch.randperm(n_rows, device=self.device))
        result = sweep.finish_sweep()
        sweep.images_fft = sweep.ctfs = None
        return sweep, result

    def _minibatch_ids(self) -> torch.Tensor:
        """Particles of this online iteration: block ``iteration - 1`` of the random order.

        Iteration 1 sweeps the seed block itself (its particles start in random classes at random
        angles and would otherwise stay there until the first full pass); from iteration 2 on,
        every block brings new particles (wrapping around at the end of the order).
        """
        size = self.minibatch_size
        positions = torch.arange(size, device=self.device) + (self.iteration - 1) * size
        return self.permutation[positions % self.n_images]

    def _scheduled_iteration(self):
        """One iteration of the minibatch schedule: an online minibatch, or a full sweep.

        The class sums are kept up to date by the moves (exact, fp64), so they are rebuilt only
        when the radius grows, after Lloyd's assignments, or when centring / reseeding moved
        members outside the sweep. Empty classes are refilled here (only in this schedule).
        """
        config = self.config
        start = time.time()
        online = self.iteration <= config.minibatch.online_iterations
        radius, coarse_radius = self.fourier_radii()
        n_pixels, n_pixels_coarse = (
            self.pixels.n_within(radius),
            self.pixels.n_within(coarse_radius),
        )
        stats = self.class_stats
        if self._sums_radius != radius:
            stats.set_pixels(self.pixels.freq_x[:n_pixels], self.pixels.freq_y[:n_pixels])
            self._rebuild_class_stats(n_pixels)
            self._sums_radius = radius

        particle_ids = self._minibatch_ids() if online else None
        sweep, (approx_loss, n_moved) = self._sweep(n_pixels, n_pixels_coarse, particle_ids)
        self.assignments, self.inplane_angles, self.shifts, self.active = (
            sweep.assignments,
            sweep.inplane_angles,
            sweep.shifts,
            sweep.active,
        )
        if config.algorithm == "lloyd":  # Lloyd: the means move once per minibatch / sweep
            self._rebuild_class_stats(n_pixels)
        sweep_seconds = time.time() - start

        centring_shift = self._center_classes() if config.center_classes else 0.0
        n_reseeded = self._reseed_empty_classes()
        if centring_shift > 0 or n_reseeded > 0:
            self._rebuild_class_stats(n_pixels)
        next_shell, per_class_shell = self._next_resolution_shell(radius)
        self.resolution_shell = max(self.resolution_shell, next_shell)

        n_batch = self.n_images if particle_ids is None else len(particle_ids)
        record = {
            "iteration": self.iteration,
            "phase": "online" if online else "full",
            "batch_size": n_batch,
            "n_inserted": sweep.n_inserted,
            "n_active": int(self.active.sum()),
            "radius": radius,
            "coarse_radius": coarse_radius,
            "n_pixels": n_pixels,
            "n_pixels_coarse": n_pixels_coarse,
            "approx_loss": approx_loss,
            "n_moved": n_moved,
            "centring_shift": centring_shift,
            "n_reseeded": n_reseeded,
            "resolution_shell": self.resolution_shell,
            "seconds": time.time() - start,
            "sweep_seconds": sweep_seconds,
            "nonempty_classes": int((stats.populations > 0).sum()),
        }
        self.history.append(record)
        next_resolution = self.fft_box_size * self.pixel_size / self.resolution_shell
        # same fields as the ordinary log line, then the schedule's own
        log(
            config.out_dir,
            f"it {self.iteration:3d} R={radius:.0f} Rc={coarse_radius:.0f} moved={n_moved} "
            f"L_approx {approx_loss:.1f} "
            f"com={centring_shift:.2f}px nextres={next_resolution:.1f}A "
            f"classes={record['nonempty_classes']} {record['seconds']:.1f}s "
            f"[{record['phase']} batch={n_batch} inserted={sweep.n_inserted} "
            f"active={record['n_active']} reseed={n_reseeded}]",
        )
        self.write_outputs(radius, per_class_shell, half_sets=not online)
        self.save_checkpoint()

    def run(self, resume: bool = False):
        config = self.config
        if not (resume and self.load_checkpoint()):
            self.initialise_state()
            with open(os.path.join(config.out_dir, "config.json"), "w") as config_file:
                json.dump(to_dict(config), config_file, indent=1, default=str)
        torch.manual_seed(config.seed + self.iteration)

        while self.iteration < config.total_iterations:
            self.iteration += 1
            if config.uses_minibatches:
                self._scheduled_iteration()
                continue
            start = time.time()
            radius, coarse_radius = self.fourier_radii()
            n_pixels, n_pixels_coarse = (
                self.pixels.n_within(radius),
                self.pixels.n_within(coarse_radius),
            )
            stats = self.class_stats
            stats.set_pixels(self.pixels.freq_x[:n_pixels], self.pixels.freq_y[:n_pixels])
            self._rebuild_class_stats(n_pixels)

            sweep, (approx_loss, n_moved) = self._sweep(n_pixels, n_pixels_coarse)
            self.assignments, self.inplane_angles, self.shifts = (
                sweep.assignments,
                sweep.inplane_angles,
                sweep.shifts,
            )
            if config.algorithm == "lloyd":  # Lloyd updates the means once, after the sweep
                self._rebuild_class_stats(n_pixels)
            sweep_seconds = time.time() - start

            centring_shift = self._center_classes() if config.center_classes else 0.0
            if centring_shift > 0:
                self._rebuild_class_stats(n_pixels)
            next_shell, per_class_shell = self._next_resolution_shell(radius)
            # non-decreasing frequency marching: the objective does not oscillate between iterations
            self.resolution_shell = max(self.resolution_shell, next_shell)

            record = {
                "iteration": self.iteration,
                "radius": radius,
                "coarse_radius": coarse_radius,
                "n_pixels": n_pixels,
                "n_pixels_coarse": n_pixels_coarse,
                "approx_loss": approx_loss,
                "n_moved": n_moved,
                "centring_shift": centring_shift,
                "resolution_shell": self.resolution_shell,
                "seconds": time.time() - start,
                "sweep_seconds": sweep_seconds,
                "nonempty_classes": int((stats.populations > 0).sum()),
            }
            self.history.append(record)
            next_resolution = self.fft_box_size * self.pixel_size / self.resolution_shell
            # (format kept stable: notebooks parse these lines)
            log(
                config.out_dir,
                f"it {self.iteration:3d} R={radius:.0f} Rc={coarse_radius:.0f} moved={n_moved} "
                f"L_approx {approx_loss:.1f} "
                f"com={centring_shift:.2f}px nextres={next_resolution:.1f}A "
                f"classes={record['nonempty_classes']} {record['seconds']:.1f}s",
            )
            self.write_outputs(radius, per_class_shell)
            self.save_checkpoint()
        return self.history
