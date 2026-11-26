# This file reimplements selected RELION strategies in Python/PyTorch.
# RELION's source code (https://github.com/3dem/relion) was consulted
# during development.
# Adapted from: src/ml_optimiser.cpp, src/healpix_sampling.cpp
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

"""One sweep over the particles: RELION-style pose search + batched Hartigan moves.

The particles are processed in batches (``SearchConfig.batch_size``). For each batch:

1. Pose search (all images of the batch in parallel, against the current classes):
   * coarse pass: every class x the in-plane angle grid x a disk of translations
     around each image's previous offset, using only the Fourier pixels up to the
     coarse radius. The image's own class is scored with the image removed
     ("leave-one-out"). Keeps the best ``n_candidate_poses`` poses of each class and
     the best ``n_candidate_classes`` classes (plus the image's own class).
   * fine pass: RELION adaptive oversampling (order 1) around those poses, i.e.
     angle +- step/4 and shift +- step/4, using all pixels up to the current radius.
2. Hartigan moves, the whole batch at once: every image takes its best (class, pose) among
   the proposals and "stay" (its own class at its current pose), all scored with Hartigan's
   score against the class sums as they were at the start of the batch (the image's own class
   without the image), so an image never trades its pose for a worse one; then all images
   are removed from their old classes and added to their new ones together, and the templates
   of the classes that changed are refreshed. The sums stay exact, so no rebuild is needed.

Particles that are not in any class yet (``active`` False, class -1; the minibatch schedule of the
driver) are scored against the current templates of every class (there is nothing to leave out) and
then simply inserted: nothing is removed for them and they have no "stay" option.

``algorithm = "lloyd"`` runs the Lloyd baseline on the same search: plain least-squares
score (Hartigan weight W = 1), no leave-one-out, class means frozen for the whole sweep
and every image assigned to its best (class, pose); the driver recomputes the means
after the sweep.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..model.class_stats import ClassStats
from ..projector.reference import build_class_templates
from ..projector.taps import InterpolationTaps, inplane_angle_grid
from ..score.search import (
    ProjectionGeometry,
    project_templates,
    score_all_shifts,
    score_poses,
    translation_grid,
    unshift_images,
)
from .hierarchical import HierarchicalPoseSearch


@dataclass
class SearchConfig:
    psi_step: float = 12.0  # coarse in-plane angle step (degrees), RELION --psi_step
    offset_range: float = 5.0  # translation search radius (pixels), RELION --offset_range
    offset_step: float = 2.0  # translation step (pixels), RELION --offset_step
    oversampling: int = 1  # RELION adaptive oversampling order (0 or 1)
    n_candidate_poses: int = 2  # coarse poses kept per class for the fine pass
    n_candidate_classes: int = 5  # classes refined in the fine pass (plus the image's own class)
    batch_size: int = 128  # images whose poses are searched in parallel
    images_per_block: int = 8  # images per matrix-product block in the coarse pass
    decision: str = "support_approx"  # unused (sequential moves only); kept so configs load
    max_shift: float = 1e9  # clamp on |shift| (pixels)
    cuda_graph: bool = True  # unused (sequential moves only); kept so configs load
    algorithm: str = "hartigan"  # "hartigan" | "lloyd" (set from RunConfig.algorithm)
    # Pose search: "relion" (default; coarse grid around the previous pose + oversampled fine pass)
    # or "hierarchical" (hartigan_2dclass strategy: coarse-to-fine angle tree and an exhaustive
    # whole-pixel FFT shift search around the origin; see hartigan/hierarchical.py)
    pose_search: str = "relion"
    hierarchical_base_level: int = 2  # base grid of 6 * 2**level angles (2: 24 angles, 15 deg)
    hierarchical_n_rounds: int = (
        5  # refinements after the first (final step 360 / 6 / 2**(base+n+1))
    )
    hierarchical_n_angles_kept: int = 6  # angles kept per class and level, each split in two
    hierarchical_shift_range: float | None = None  # px, square window around 0; None: max_shift


@dataclass
class PoseProposals:
    """Result of the pose search for a batch of ``n_batch`` images."""

    candidate_classes: torch.Tensor  # (n_batch, n_cand) class indices
    candidate_angles: torch.Tensor  # (n_batch, n_cand) best fine angle per candidate (degrees)
    candidate_shifts: torch.Tensor  # (n_batch, n_cand, 2) best fine shift per candidate (pixels)
    candidate_scores: torch.Tensor  # (n_batch, n_cand) score of that pose
    stay_scores: torch.Tensor | None = None  # (n_batch,) own class at the current pose (Hartigan)


class HartiganSweep:
    """Sweeps over the data, updating ``assignments``, ``inplane_angles``, ``shifts`` in place."""

    def __init__(
        self,
        images_fft: torch.Tensor,
        ctfs: torch.Tensor,
        pixels,
        class_stats: ClassStats,
        assignments: torch.Tensor,
        inplane_angles: torch.Tensor,
        shifts: torch.Tensor,
        config: SearchConfig,
        n_pixels: int,
        n_pixels_coarse: int,
        template_filter=None,
        image_ids: torch.Tensor | None = None,
        active: torch.Tensor | None = None,
    ):
        # Image data lives in a buffer of rows (all particles, or the current chunk of a streamed
        # run); the state (assignments, angles, shifts) is indexed by global particle id.
        # ``batch_indices`` below are always buffer rows; ``image_ids[rows]`` gives the global ids.
        self.images_fft = images_fft  # (n_rows, n_all_pixels) whitened Fourier coefficients
        self.ctfs = ctfs  # (n_rows, n_all_pixels) whitened CTFs
        self.pixels = pixels
        self.class_stats = class_stats
        self.assignments = assignments  # (n_images,) class of each image (-1: in no class yet)
        # (n_images,) bool: the image is in a class (all True outside the minibatch schedule)
        self.active = (
            torch.ones(len(assignments), dtype=torch.bool, device=assignments.device)
            if active is None
            else active
        )
        self.inplane_angles = inplane_angles  # (n_images,) degrees
        self.shifts = shifts  # (n_images, 2) pixels
        self.config = config
        self.n_pixels = n_pixels  # pixels up to the current radius
        self.n_pixels_coarse = n_pixels_coarse  # pixels up to the coarse radius
        self.template_filter = template_filter  # real-space mask / gridding correction (or None)
        self.loss_means = None  # class averages of L(S, A), set by begin_sweep
        self.device = class_stats.device
        self.n_classes = class_stats.n_classes
        self.image_ids = (
            torch.arange(len(images_fft), device=self.device) if image_ids is None else image_ids
        )
        self.geometry = ProjectionGeometry(
            freq_x=pixels.freq_x,
            freq_y=pixels.freq_y,
            box_size=class_stats.box_size,
            padding_factor=class_stats.padding_factor,
            grid_size=class_stats.grid_size,
            interpolation=class_stats.interpolation,
        )
        self.coarse_angles = inplane_angle_grid(config.psi_step).to(self.device)
        self.translation_offsets = translation_grid(
            config.offset_range, config.offset_step, self.device
        )
        if config.pose_search not in ("relion", "hierarchical"):
            raise ValueError(
                f"pose_search must be 'relion' or 'hierarchical', got {config.pose_search!r}"
            )
        self.hierarchical_search = (
            HierarchicalPoseSearch(self) if config.pose_search == "hierarchical" else None
        )

    @property
    def is_lloyd(self) -> bool:
        return self.config.algorithm == "lloyd"

    def own_classes(self, batch_indices) -> torch.Tensor:
        """Class of each image of the batch, usable as an index (0 for images in no class)."""
        return self.assignments[self.image_ids[batch_indices]].clamp_min(0)

    def is_active(self, batch_indices) -> torch.Tensor:
        return self.active[self.image_ids[batch_indices]]

    # --- class templates -----------------------------------------------------------------

    def _class_templates(self, backprojected_images, hessian_diagonal):
        class_means, class_information = build_class_templates(
            backprojected_images,
            hessian_diagonal,
            self.geometry.grid_size,
            self.template_filter,
        )
        if self.is_lloyd:  # W = h / (h + CTF^2) = 1: plain least-squares residual
            class_information = torch.full_like(class_information, 1e30)
        return class_means, class_information

    def _leave_one_out_templates(self, batch_indices):
        """Templates of each image's own class without that image, two arrays."""
        stats = self.class_stats
        n_batch = len(batch_indices)
        ids = self.image_ids[batch_indices]
        obs = stats.observations(
            self.images_fft[batch_indices],
            self.ctfs[batch_indices],
            self.inplane_angles[ids],
            self.shifts[ids],
        )
        n_grid = self.geometry.grid_size**2
        per_image_offsets = (torch.arange(n_batch, device=self.device) * n_grid)[:, None, None]
        flat_indices = (obs.tap_indices + per_image_offsets).reshape(-1)
        own_backprojection = torch.zeros(
            n_batch * n_grid, dtype=torch.complex128, device=self.device
        )
        own_ctf2 = torch.zeros(n_batch * n_grid, dtype=torch.float64, device=self.device)
        own_backprojection.index_add_(
            0,
            flat_indices,
            (obs.tap_weights * (obs.ctf_values * obs.unshifted_values)[..., None]).reshape(-1),
        )
        own_ctf2.index_add_(
            0, flat_indices, (obs.tap_weights * (obs.ctf_values**2)[..., None]).reshape(-1)
        )
        own_classes = self.assignments[ids].clamp_min(0)
        images_without_self = stats.backprojected_images[own_classes] - own_backprojection.view(
            n_batch, n_grid
        )
        hessian_without_self = (
            stats.hessian_diagonal(own_classes) - own_ctf2.view(n_batch, n_grid)
        ).clamp_min(0)
        return self._class_templates(images_without_self, hessian_without_self)

    def _refresh_templates(self, classes):
        """Recompute the current templates of ``classes`` (1-element tensor) from the sums."""
        stats = self.class_stats
        class_means, class_information = self._class_templates(
            stats.backprojected_images.index_select(0, classes), stats.hessian_diagonal(classes)
        )
        self.current_means.index_copy_(0, classes, class_means)
        self.current_information.index_copy_(0, classes, class_information)
        if self.loss_means is not None and self.loss_means is not self.current_means:
            self.loss_means.index_copy_(
                0,
                classes,
                self._loss_templates(
                    stats.backprojected_images.index_select(0, classes),
                    stats.hessian_diagonal(classes),
                ),
            )

    def _loss_templates(self, backprojected_images, hessian_diagonal):
        """The class averages of the loss L(S, A): b / beta, without the search's mask or
        gridding correction (as scripts/kmeans_loss.py)."""
        return build_class_templates(
            backprojected_images, hessian_diagonal, self.geometry.grid_size
        )[0]

    # --- pose search ---------------------------------------------------------------------

    @torch.no_grad()
    def search_poses(self, batch_indices) -> PoseProposals:
        own_classes = self.own_classes(batch_indices)
        if self.is_lloyd:  # no leave-one-out: the own class is scored with the frozen mean
            own_means = self.current_means[own_classes]
            own_information = self.current_information[own_classes]
        else:
            own_means, own_information = self._leave_one_out_templates(batch_indices)
            # images in no class: nothing to leave out, the "own" slot is the class's current map
            inactive = ~self.is_active(batch_indices)
            if bool(inactive.any()):
                own_means[inactive] = self.current_means[own_classes[inactive]]
                own_information[inactive] = self.current_information[own_classes[inactive]]
        if self.hierarchical_search is not None:
            proposals = self.hierarchical_search.search(batch_indices, own_means, own_information)
        else:
            coarse_shifts = (
                self.shifts[self.image_ids[batch_indices]][:, None, :]
                + self.translation_offsets[None]
            )
            best_scores, best_pose_ids = self._coarse_pass(
                batch_indices, own_means, own_information, coarse_shifts
            )
            candidate_classes = self._select_candidate_classes(
                own_classes, best_scores, self.is_active(batch_indices)
            )
            proposals = self._fine_pass(
                batch_indices,
                own_means,
                own_information,
                coarse_shifts,
                best_pose_ids,
                candidate_classes,
            )
        if not self.is_lloyd:
            proposals.stay_scores = self._stay_scores(batch_indices, own_means, own_information)
        return proposals

    def _stay_scores(self, batch_indices, own_means, own_information):
        """Score of each image in its own class at its current pose (leave-one-out template),
        at the same radius as the fine pass."""
        ids = self.image_ids[batch_indices]
        n_batch = len(batch_indices)
        return score_poses(
            self.images_fft[batch_indices, : self.n_pixels],
            self.ctfs[batch_indices, : self.n_pixels],
            own_means,
            own_information,
            torch.arange(n_batch, device=self.device)[:, None],
            self.inplane_angles[ids][:, None],
            self.shifts[ids][:, None, :],
            self.geometry,
        )[:, 0]

    def _coarse_pass(self, batch_indices, own_means, own_information, coarse_shifts):
        """Score all (class, angle, shift) at the coarse radius; keep the best poses per class.

        Returns:
            best_scores, best_pose_ids: ``(n_batch, n_classes, n_keep)``; a pose id is
            ``angle_index * n_shifts + shift_index``.
        """
        config = self.config
        n_batch = len(batch_indices)
        n_coarse = self.n_pixels_coarse
        freq_x, freq_y = self.geometry.freq_x[:n_coarse], self.geometry.freq_y[:n_coarse]
        template_means, template_information = project_templates(
            self.current_means,
            self.current_information,
            self.coarse_angles,
            n_coarse,
            self.geometry,
        )
        taps = InterpolationTaps(
            self.coarse_angles.to(torch.float64),
            freq_x,
            freq_y,
            self.geometry.padding_factor,
            self.geometry.grid_size,
            self.geometry.interpolation,
        )
        n_angles, n_shifts = len(self.coarse_angles), len(self.translation_offsets)
        n_keep = min(config.n_candidate_poses, n_angles * n_shifts)
        best_scores = torch.empty(n_batch, self.n_classes, n_keep, device=self.device)
        best_pose_ids = torch.empty(
            n_batch, self.n_classes, n_keep, dtype=torch.long, device=self.device
        )
        own_classes = self.own_classes(batch_indices)
        images_fft, ctfs = self.images_fft[batch_indices], self.ctfs[batch_indices]

        for start in range(0, n_batch, config.images_per_block):
            block = slice(start, start + config.images_per_block)
            block_images, block_ctfs = images_fft[block, :n_coarse], ctfs[block, :n_coarse]
            unshifted = unshift_images(
                block_images, coarse_shifts[block], freq_x, freq_y, self.geometry.box_size
            )
            scores = score_all_shifts(
                block_images, block_ctfs, unshifted, template_means, template_information
            )
            # replace the own-class scores by leave-one-out scores
            flat_taps = taps.indices.reshape(-1)
            tap_shape = (-1, n_angles, n_coarse, taps.indices.shape[-1])
            own_template_means = (
                own_means[block][:, flat_taps].reshape(tap_shape) * taps.weights
            ).sum(-1)
            own_template_info = (
                own_information[block][:, flat_taps].reshape(tap_shape) * taps.weights
            ).sum(-1)
            own_scores = score_all_shifts(
                block_images,
                block_ctfs,
                unshifted,
                own_template_means[:, None],
                own_template_info[:, None],
            )[:, 0]
            block_own = own_classes[block]
            scores[torch.arange(len(block_own), device=self.device), block_own] = own_scores
            values, pose_ids = torch.topk(
                scores.reshape(scores.shape[0], self.n_classes, n_angles * n_shifts),
                n_keep,
                dim=-1,
                largest=False,
            )
            best_scores[block], best_pose_ids[block] = values, pose_ids
        return best_scores, best_pose_ids

    def _select_candidate_classes(self, own_classes, best_scores, active=None):
        """The ``n_candidate_classes`` best non-empty classes, plus the image's own class."""
        n_batch = len(own_classes)
        populations = self.class_stats.populations.clone()
        if not self.is_lloyd:  # leave-one-out view (images in no class are not counted anywhere)
            removed = torch.ones_like(own_classes) if active is None else active.long()
            populations.index_add_(0, own_classes, -removed)
        forbidden = (populations <= 0)[None, :].expand(n_batch, self.n_classes).clone()
        # the own class stays allowed (it is not empty with the image in it); an image in no class
        # has no own class (its placeholder index must not unlock an empty class)
        own_allowed = torch.ones_like(own_classes, dtype=torch.bool) if active is None else active
        rows = torch.arange(n_batch, device=self.device)
        forbidden[rows, own_classes] &= ~own_allowed
        class_scores = best_scores[..., 0].masked_fill(forbidden, float("inf"))
        n_best = min(self.config.n_candidate_classes, self.n_classes)
        candidates = torch.topk(class_scores, n_best, dim=1, largest=False).indices
        has_own = (candidates == own_classes[:, None]).any(1)
        # last column: the own class (or a duplicate of the best class if it is already included)
        last = torch.where(has_own, candidates[:, 0], own_classes)
        return torch.cat([candidates, last[:, None]], dim=1)

    def _fine_pass(
        self,
        batch_indices,
        own_means,
        own_information,
        coarse_shifts,
        best_pose_ids,
        candidate_classes,
    ):
        """Oversampled search around the kept coarse poses, at the current radius."""
        config = self.config
        n_batch, n_candidates = candidate_classes.shape
        n_keep = best_pose_ids.shape[-1]
        n_shifts = len(self.translation_offsets)
        n_angles = len(self.coarse_angles)
        batch_axis = torch.arange(n_batch, device=self.device)[:, None, None]
        keep_axis = torch.arange(n_keep, device=self.device)[None, None]
        pose_ids = best_pose_ids[
            batch_axis, candidate_classes[:, :, None], keep_axis
        ]  # (batch, cand, keep)
        coarse_angle = self.coarse_angles[pose_ids // n_shifts]
        coarse_shift = coarse_shifts[batch_axis, pose_ids % n_shifts]  # (batch, cand, keep, 2)

        if config.oversampling > 0:  # RELION order 1: 2 angles x 4 shifts per coarse pose
            angle_offsets = torch.tensor([-0.25, 0.25], device=self.device) * (360.0 / n_angles)
            quarter = 0.25 * config.offset_step
            shift_offsets = torch.tensor(
                [
                    [-quarter, -quarter],
                    [quarter, -quarter],
                    [-quarter, quarter],
                    [quarter, quarter],
                ],
                device=self.device,
            )
        else:
            angle_offsets = torch.zeros(1, device=self.device)
            shift_offsets = torch.zeros(1, 2, device=self.device)
        n_sub_angles, n_sub_shifts = len(angle_offsets), len(shift_offsets)
        fine_shape = (n_batch, n_candidates, n_keep, n_sub_angles, n_sub_shifts)
        fine_angles = (coarse_angle[..., None, None] + angle_offsets[:, None]).expand(
            fine_shape
        ) % 360.0
        fine_shifts = (coarse_shift[..., None, None, :] + shift_offsets[None, :, :]).expand(
            *fine_shape, 2
        )
        if config.max_shift < 1e8:
            fine_shifts = fine_shifts.clamp(-config.max_shift, config.max_shift)

        # maps 0..n_classes-1: the shared class maps; map n_classes + i: image i's leave-one-out map
        own_classes = self.own_classes(batch_indices)
        own_map_index = self.n_classes + torch.arange(n_batch, device=self.device)[:, None]
        map_indices = torch.where(
            candidate_classes == own_classes[:, None], own_map_index, candidate_classes
        )
        map_indices = map_indices[:, :, None, None, None].expand(fine_shape)
        all_means = torch.cat([self.current_means, own_means], 0)
        all_information = torch.cat([self.current_information, own_information], 0)

        n_poses = n_candidates * n_keep * n_sub_angles * n_sub_shifts
        fine_scores = torch.empty(n_batch, n_poses, device=self.device)
        images_fft = self.images_fft[batch_indices, : self.n_pixels]
        ctfs = self.ctfs[batch_indices, : self.n_pixels]
        block_size = max(1, config.images_per_block)
        for start in range(0, n_batch, block_size):
            block = slice(start, start + block_size)
            fine_scores[block] = score_poses(
                images_fft[block],
                ctfs[block],
                all_means,
                all_information,
                map_indices[block].reshape(-1, n_poses),
                fine_angles[block].reshape(-1, n_poses),
                fine_shifts[block].reshape(-1, n_poses, 2),
                self.geometry,
            )
        fine_scores = fine_scores.reshape(n_batch, n_candidates, -1)
        best = fine_scores.argmin(-1)  # (batch, cand)
        rows = torch.arange(n_batch, device=self.device)[:, None]
        cols = torch.arange(n_candidates, device=self.device)[None]
        return PoseProposals(
            candidate_classes=candidate_classes,
            candidate_angles=fine_angles.reshape(n_batch, n_candidates, -1)[rows, cols, best],
            candidate_shifts=fine_shifts.reshape(n_batch, n_candidates, -1, 2)[rows, cols, best],
            candidate_scores=fine_scores.min(-1).values,
        )

    # --- Hartigan moves -----------------------------------------------------------------------

    @torch.no_grad()
    def move_images(self, batch_indices, proposals: PoseProposals):
        """Hartigan moves for the batch: per image, the best of the proposals and "stay" (own
        class, current pose), scored against the sums at the start of the batch; then the whole
        batch is removed from its old classes and added to the new ones."""
        stats, n_pixels = self.class_stats, self.n_pixels
        ids = self.image_ids[batch_indices]
        was_active = self.active[ids]
        old_classes = self.assignments[ids].clamp_min(0)  # images in no class: index 0, unused
        old_angles, old_shifts = self.inplane_angles[ids], self.shifts[ids]
        # candidates: the proposals, plus "stay" (last column, so a tie keeps the proposal)
        candidates = torch.cat([proposals.candidate_classes, old_classes[:, None]], 1)
        angles = torch.cat(
            [proposals.candidate_angles.to(old_angles.dtype), old_angles[:, None]], 1
        )
        shifts = torch.cat(
            [proposals.candidate_shifts.to(old_shifts.dtype), old_shifts[:, None, :]], 1
        )
        stay_scores = proposals.stay_scores.to(proposals.candidate_scores.dtype)
        # an image in no class has no "stay"
        stay_option = stay_scores.masked_fill(~was_active, float("inf"))
        scores = torch.cat([proposals.candidate_scores, stay_option[:, None]], 1)
        own_class = (candidates == old_classes[:, None]) & was_active[:, None]
        empty_target = (stats.populations[candidates] <= 0) & ~own_class
        scores = scores.masked_fill(empty_target, float("inf"))
        best = scores.argmin(1)
        rows = torch.arange(len(batch_indices), device=self.device)
        new_classes = candidates[rows, best]
        new_angles = angles[rows, best]
        new_shifts = shifts[rows, best]
        # L_approx (logged only): the residual at the chosen class and pose, against the class
        # averages at the start of the batch
        self._add_residuals(batch_indices, new_classes, new_angles, new_shifts)
        self._n_moved += ((new_classes != old_classes) & was_active).sum()
        self._n_inserted += (~was_active).sum()

        images_fft = self.images_fft[batch_indices, :n_pixels]
        ctfs = self.ctfs[batch_indices, :n_pixels]
        # remove (weight 0 for an image in no class yet: it is only inserted), then insert
        stats.accumulate(
            old_classes, images_fft, ctfs, old_angles, old_shifts, sign=-was_active.long()
        )
        stats.accumulate(new_classes, images_fft, ctfs, new_angles, new_shifts)
        changed = torch.cat([old_classes[was_active], new_classes])
        self._refresh_templates(torch.unique(changed))
        self.active[ids] = True
        self.assignments[ids] = new_classes
        self.inplane_angles[ids] = new_angles
        self.shifts[ids] = new_shifts

    # --- Lloyd -------------------------------------------------------------------------------

    def _assign_lloyd(self, batch_indices, proposals: PoseProposals):
        """Lloyd: each image goes to its best (class, pose) against the frozen means."""
        ids = self.image_ids[batch_indices]
        own_classes = self.assignments[ids]  # -1 for images in no class yet
        was_active = self.active[ids]
        candidates = proposals.candidate_classes
        empty_target = (self.class_stats.populations[candidates] <= 0) & (
            candidates != own_classes[:, None]
        )
        best = proposals.candidate_scores.masked_fill(empty_target, float("inf")).argmin(1)
        rows = torch.arange(len(batch_indices), device=self.device)
        new_classes = candidates[rows, best]
        new_angles = proposals.candidate_angles[rows, best].to(self.inplane_angles.dtype)
        new_shifts = proposals.candidate_shifts[rows, best].to(self.shifts.dtype)
        self._add_residuals(batch_indices, new_classes, new_angles, new_shifts)
        self._n_moved += ((new_classes != own_classes) & was_active).sum()
        self._n_inserted += (~was_active).sum()
        self.active[ids] = True
        self.assignments[ids] = new_classes
        self.inplane_angles[ids] = new_angles
        self.shifts[ids] = new_shifts

    def _add_residuals(self, batch_indices, classes, inplane_angles, shifts):
        """Add ``||x - A mu||^2`` of each image of the batch, at its chosen class and pose, to the
        sweep's L_approx. ``mu`` is the class average b / beta of L(S, A) (no mask), as it was when
        the batch was searched (the image included if it was a member: no leave-one-out here), at
        the current radius."""
        images_fft = self.images_fft[batch_indices, : self.n_pixels]
        scores = score_poses(
            images_fft,
            self.ctfs[batch_indices, : self.n_pixels],
            self.loss_means,
            self._unit_information,
            classes[:, None],
            inplane_angles[:, None],
            shifts[:, None, :],
            self.geometry,
        )[:, 0].double()
        # score_poses subtracts ||x||^2; add it back to get the residual
        residuals = scores + (images_fft.abs() ** 2).double().sum(1)
        self._approx_loss += residuals.sum()

    # --- one sweep ---------------------------------------------------------------------------

    def sweep(self, order) -> tuple[float, int]:
        """Visit every image once, in ``order``. Returns (L_approx, n moved)."""
        self.begin_sweep()
        self.sweep_rows(order)
        return self.finish_sweep()

    def begin_sweep(self):
        stats = self.class_stats
        self.current_means, self.current_information = self._class_templates(
            stats.backprojected_images, stats.hessian_diagonal()
        )
        # L_approx: the plain residual (Hartigan weight W = 1) against the unmasked averages
        self._unit_information = torch.full_like(self.current_information, 1e30)
        self.loss_means = (
            self.current_means
            if self.template_filter is None
            else self._loss_templates(stats.backprojected_images, stats.hessian_diagonal())
        )
        self._approx_loss = torch.zeros((), dtype=torch.float64, device=self.device)
        self._n_moved = torch.zeros((), dtype=torch.long, device=self.device)
        self._n_inserted = torch.zeros((), dtype=torch.long, device=self.device)

    def load_chunk(self, images_fft, ctfs, ids):
        """Copy a chunk into the image buffer (rows 0..n-1), keeping the buffer's memory, so a
        captured buffers stay valid. Streaming runs only."""
        n_rows = len(ids)
        self.images_fft[:n_rows].copy_(images_fft[:, : self.images_fft.shape[1]])
        self.ctfs[:n_rows].copy_(ctfs[:, : self.ctfs.shape[1]])
        self.image_ids[:n_rows].copy_(ids)

    def sweep_rows(self, order):
        """Visit the buffer rows in ``order`` (each image's pose search, then its move)."""
        for start in range(0, len(order), self.config.batch_size):
            batch_indices = order[start : start + self.config.batch_size]
            proposals = self.search_poses(batch_indices)
            if self.is_lloyd:
                self._assign_lloyd(batch_indices, proposals)
            else:
                self.move_images(batch_indices, proposals)

    def finish_sweep(self) -> tuple[float, int]:
        """(L_approx, number of moved images); the number of inserted images is in
        ``n_inserted``. L_approx is the sum of every visited image's residual at its chosen class
        and pose, against the class averages the search used (see ``_add_residuals``)."""
        self.n_inserted = int(self._n_inserted)
        return float(self._approx_loss), int(self._n_moved)
