"""Hierarchical pose search (``search.pose_search = "hierarchical"``).

The search strategy of the hartigan_2dclass (JAX) code, scored with the hr2d model:

* **Angles.** A coarse-to-fine in-plane grid. Level ``l`` has ``6 * 2**l`` angles at the bin centres
  ``(m + 1/2) * 360 / (6 * 2**l)``. The base level is scored for every class; for each class the
  ``n_angles_kept`` best angles are split into their two children at the next level, and this is
  repeated, so level ``base + n_rounds + 1`` is the last one evaluated (base 2, 5 rounds: 24 angles
  at 15 deg down to a 0.23 deg step).
* **Shifts.** For every angle, every whole-pixel shift in a square window around the origin
  (``|s_x|, |s_y| <= shift_range``) is scored at once with one FFT: the Hartigan weight ``W``
  does not depend on the shift, so the shift-dependent part of the score is a correlation of the
  image with ``W * CTF * conj(mu)``. Unlike the JAX code (cross-correlation peak, then the
  score), this is the exact minimum of the Hartigan score over the window.
* **Classes.** The base level is scored for all classes; only the ``n_candidate_classes`` best
  (plus the image's own class, with its leave-one-out template) are refined, as in the RELION-style
  search. Each candidate keeps the best pose found at any level.

The result is the same ``PoseProposals`` the RELION-style search produces, so the sequential
Hartigan (or Lloyd) moves are unchanged.
"""

from __future__ import annotations

import torch

from ..projector.taps import InterpolationTaps
from ..score.search import hartigan_weights, project_templates

MAX_GRID_ELEMENTS = 2**27  # complex values per FFT chunk (about 1 GB in complex64)


def level_angles(level: int, indices: torch.Tensor) -> torch.Tensor:
    """Angles (degrees) of the bin ``indices`` at ``level`` (``6 * 2**level`` bins)."""
    return (indices.to(torch.float64) + 0.5) * (360.0 / (6 * 2**level))


class HierarchicalPoseSearch:
    """Coarse-to-fine angle search with an exhaustive FFT shift search; see the module docstring."""

    def __init__(self, sweep):
        self.sweep = sweep
        config = sweep.config
        geometry = sweep.geometry
        self.box_size = geometry.box_size
        self.device = sweep.device
        self.base_level = config.hierarchical_base_level
        self.n_rounds = config.hierarchical_n_rounds
        self.n_angles_kept = config.hierarchical_n_angles_kept
        shift_range = config.hierarchical_shift_range
        if shift_range is None:
            shift_range = config.max_shift
        shift_range = int(min(shift_range, config.max_shift, self.box_size // 2 - 1))
        # whole-pixel shifts in the window and their positions in the N x N correlation map
        axis = torch.arange(-shift_range, shift_range + 1, device=self.device)
        grid_y, grid_x = torch.meshgrid(axis, axis, indexing="ij")
        self.window_shifts = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], 1).float()
        self.window_index = (grid_y.reshape(-1) % self.box_size) * self.box_size + (
            grid_x.reshape(-1) % self.box_size
        )

    # --- scoring --------------------------------------------------------------------------

    def best_shifts(self, images_fft, ctfs, template_means, template_information):
        """Minimum of the Hartigan score over the shift window, for every (image, pose).

        Args:
            images_fft, ctfs: ``(n_images, n_pixels)``.
            template_means, template_information: ``(n_images, n_poses, n_pixels)`` templates
                read at each pose's angle.

        Returns:
            scores ``(n_images, n_poses)`` and shifts ``(n_images, n_poses, 2)`` (pixels).
        """
        n_images, n_poses, n_pixels = template_means.shape
        box = self.box_size
        freq_x = self.sweep.geometry.freq_x[:n_pixels].long()
        freq_y = self.sweep.geometry.freq_y[:n_pixels].long()
        grid_index = (freq_y % box) * box + freq_x  # full-plane FFT position of each listed pixel
        ctf_squared = (ctfs**2)[:, None, :]
        weights = hartigan_weights(template_information, ctf_squared)
        image_power = (images_fft.real**2 + images_fft.imag**2)[:, None, :]
        template_power = template_means.real**2 + template_means.imag**2
        shift_independent = ((weights - 1) * image_power).sum(-1) + (
            weights * ctf_squared * template_power
        ).sum(-1)
        # score(s) = shift_independent - 2 Re sum_j v_j exp(+2 pi i k_j . s / N)
        products = (
            (weights * ctfs[:, None, :]) * torch.conj(template_means) * images_fft[:, None, :]
        )
        products = products.reshape(n_images * n_poses, n_pixels)
        best_scores = torch.empty(n_images * n_poses, device=self.device)
        best_ids = torch.empty(n_images * n_poses, dtype=torch.long, device=self.device)
        rows_per_chunk = max(1, MAX_GRID_ELEMENTS // (box * box))
        independent = shift_independent.reshape(-1)
        for start in range(0, n_images * n_poses, rows_per_chunk):
            rows = slice(start, start + rows_per_chunk)
            n_rows = products[rows].shape[0]
            grid = torch.zeros(n_rows, box * box, dtype=products.dtype, device=self.device)
            grid[:, grid_index] = products[rows]
            correlation = torch.fft.ifft2(grid.view(n_rows, box, box)).reshape(n_rows, -1)
            cross = correlation[:, self.window_index].real * (box * box)
            scores = independent[rows, None] - 2 * cross
            best_scores[rows], best_ids[rows] = scores.min(-1)
        return (
            best_scores.view(n_images, n_poses),
            self.window_shifts[best_ids].view(n_images, n_poses, 2),
        )

    def templates_at(self, all_means, all_information, map_indices, angles, n_pixels):
        """Templates of map ``map_indices[i, p]`` at ``angles[i, p]``.

        Returns two ``(n_images, n_poses, n_pixels)`` arrays (means, information).
        """
        geometry = self.sweep.geometry
        n_images, n_poses = map_indices.shape
        taps = InterpolationTaps(
            angles.reshape(-1).to(torch.float64),
            geometry.freq_x[:n_pixels],
            geometry.freq_y[:n_pixels],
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
        means = (all_means.reshape(-1)[flat_indices] * tap_weights).sum(-1)
        information = (all_information.reshape(-1)[flat_indices] * tap_weights).sum(-1)
        return means, information

    # --- search ---------------------------------------------------------------------------

    @torch.no_grad()
    def search(self, batch_indices, own_means, own_information):
        """Pose proposals for a batch (same contract as the RELION-style search)."""
        from .sweep import PoseProposals

        sweep = self.sweep
        n_pixels = sweep.n_pixels
        n_classes = sweep.n_classes
        n_batch = len(batch_indices)
        own_classes = sweep.own_classes(batch_indices)
        images_fft = sweep.images_fft[batch_indices, :n_pixels]
        ctfs = sweep.ctfs[batch_indices, :n_pixels]
        block = max(1, sweep.config.images_per_block)

        # base level: every class at every base angle
        base_indices = torch.arange(6 * 2**self.base_level, device=self.device)
        base_angles = level_angles(self.base_level, base_indices)
        n_base = len(base_angles)
        shared_means, shared_information = project_templates(
            sweep.current_means, sweep.current_information, base_angles, n_pixels, sweep.geometry
        )  # (n_classes, n_base, n_pixels)
        own_template_means, own_template_information = self.templates_at(
            own_means,
            own_information,
            torch.arange(n_batch, device=self.device)[:, None].expand(n_batch, n_base),
            base_angles[None].expand(n_batch, n_base),
            n_pixels,
        )  # (n_batch, n_base, n_pixels): each image's own class without the image
        base_scores = torch.empty(n_batch, n_classes, n_base, device=self.device)
        base_shifts = torch.empty(n_batch, n_classes, n_base, 2, device=self.device)
        for start in range(0, n_batch, block):
            rows = slice(start, start + block)
            n_rows = images_fft[rows].shape[0]
            means = shared_means[None].expand(n_rows, -1, -1, -1).clone()
            information = shared_information[None].expand(n_rows, -1, -1, -1).clone()
            row_axis = torch.arange(n_rows, device=self.device)
            means[row_axis, own_classes[rows]] = own_template_means[rows]
            information[row_axis, own_classes[rows]] = own_template_information[rows]
            scores, shifts = self.best_shifts(
                images_fft[rows],
                ctfs[rows],
                means.view(n_rows, n_classes * n_base, n_pixels),
                information.view(n_rows, n_classes * n_base, n_pixels),
            )
            base_scores[rows] = scores.view(n_rows, n_classes, n_base)
            base_shifts[rows] = shifts.view(n_rows, n_classes, n_base, 2)

        # classes to refine: the best non-empty classes plus the image's own class
        class_best, _ = base_scores.min(-1)
        candidate_classes = sweep._select_candidate_classes(
            own_classes, class_best[..., None], sweep.is_active(batch_indices)
        )
        n_candidates = candidate_classes.shape[1]
        batch_axis = torch.arange(n_batch, device=self.device)[:, None]
        candidate_scores = base_scores[batch_axis, candidate_classes]  # (batch, cand, n_base)
        candidate_shifts = base_shifts[batch_axis, candidate_classes]
        best_score, best_position = candidate_scores.min(-1)  # best pose so far, per candidate
        cand_axis = torch.arange(n_candidates, device=self.device)[None]
        best_angle = base_angles[best_position].float()
        best_shift = candidate_shifts[batch_axis, cand_axis, best_position]

        # maps: 0..n_classes-1 shared, n_classes + i image i's leave-one-out map
        own_map = n_classes + torch.arange(n_batch, device=self.device)[:, None]
        candidate_maps = torch.where(
            candidate_classes == own_classes[:, None], own_map, candidate_classes
        )
        all_means = torch.cat([sweep.current_means, own_means], 0)
        all_information = torch.cat([sweep.current_information, own_information], 0)

        level = self.base_level
        n_kept = min(self.n_angles_kept, n_base)
        kept = torch.topk(candidate_scores, n_kept, dim=-1, largest=False).indices
        kept_indices = base_indices[kept]  # (batch, cand, n_kept) bin indices at `level`
        for _ in range(self.n_rounds + 1):
            level += 1
            child_indices = torch.stack([kept_indices * 2, kept_indices * 2 + 1], -1).flatten(-2)
            child_angles = level_angles(level, child_indices)  # (batch, cand, n_children)
            n_children = child_indices.shape[-1]
            scores = torch.empty(n_batch, n_candidates, n_children, device=self.device)
            shifts = torch.empty(n_batch, n_candidates, n_children, 2, device=self.device)
            for start in range(0, n_batch, block):
                rows = slice(start, start + block)
                n_rows = images_fft[rows].shape[0]
                maps = candidate_maps[rows][:, :, None].expand(-1, -1, n_children)
                means, information = self.templates_at(
                    all_means,
                    all_information,
                    maps.reshape(n_rows, -1),
                    child_angles[rows].reshape(n_rows, -1),
                    n_pixels,
                )
                block_scores, block_shifts = self.best_shifts(
                    images_fft[rows], ctfs[rows], means, information
                )
                scores[rows] = block_scores.view(n_rows, n_candidates, n_children)
                shifts[rows] = block_shifts.view(n_rows, n_candidates, n_children, 2)
            level_best, level_position = scores.min(-1)
            improved = level_best < best_score
            best_score = torch.where(improved, level_best, best_score)
            best_angle = torch.where(
                improved,
                child_angles[batch_axis, cand_axis, level_position].float(),
                best_angle,
            )
            best_shift = torch.where(
                improved[..., None],
                shifts[batch_axis, cand_axis, level_position],
                best_shift,
            )
            kept_local = torch.topk(scores, min(n_kept, n_children), dim=-1, largest=False).indices
            kept_indices = torch.gather(child_indices, -1, kept_local)

        return PoseProposals(
            candidate_classes=candidate_classes,
            candidate_angles=best_angle % 360.0,
            candidate_shifts=best_shift,
            candidate_scores=best_score,
        )
