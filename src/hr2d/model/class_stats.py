"""Per-class sufficient statistics, and the exact Hartigan insertion cost of the lumped model.

Notation (technical report, Sec. 4; symbol -> attribute):
    b_k      backprojected_images[k]   sum over members of R^H T^H C x (back-projected images)
    beta_k   backprojected_ctf2[k]     sum over members of R^H C^2     (back-projected CTF^2)
    H_k      hessian_diagonal(k)       beta_k (pure least squares, no regulariser)
    mu_k     least_squares_means(k)    b_k / H_k
    n_k      populations[k]

All maps are flattened ``grid_size x grid_size`` oversampled Fourier grids (see
``projector.taps``), kept in float64 so that adding and removing images is exact.

The "lumped" model treats every bilinear tap of every pixel (and of its Friedel
mirror) as a separate weighted observation of one grid value. Its Hessian is exactly
diagonal, so ``mu = b / H`` is its exact least-squares solution and

    lumped objective = sum_i ||x_i||^2 - 1/2 sum_k sum_g |b_kg|^2 / H_kg

(an upper bound on the k-means loss L(S, A) with means b / H; used by the tests, not logged)

(the 1/2 converts full-plane sums to sums over the half-plane pixel list). The exact
Hartigan cost of inserting one image (observations O) into class k is

    Delta = 1/2 [ sum_O w |r|^2 - sum_g |e_g|^2 / (H_g + gamma_g) ],
    r = x~ - C mu_g,   e_g = sum_{O -> g} w C r,   gamma_g = sum_{O -> g} w C^2,

which is exact even when two taps hit the same grid point. With A = I it reduces to
n / (n + 1) ||x - mu||^2.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..fourier.shift import unshift
from ..projector.taps import InterpolationTaps, reference_grid_size


@dataclass
class Observations:
    """What a batch of images contributes to the class sums.

    ``n_obs = 2 * n_pixels``: every pixel and its Friedel mirror.

    Attributes:
        tap_indices: ``(n_images, n_obs, n_taps)`` int64 flat grid indices.
        tap_weights: ``(n_images, n_obs, n_taps)`` float64 interpolation weights.
        unshifted_values: ``(n_images, n_obs)`` complex128 ``T_s^H x`` (and its conjugate).
        ctf_values: ``(n_images, n_obs)`` float64 whitened CTF at each observation.
    """

    tap_indices: torch.Tensor
    tap_weights: torch.Tensor
    unshifted_values: torch.Tensor
    ctf_values: torch.Tensor


class ClassStats:
    """Back-projected sums of every class, with exact add/remove of images."""

    def __init__(
        self,
        n_classes: int,
        box_size: int,
        padding_factor: int,
        freq_x: torch.Tensor,
        freq_y: torch.Tensor,
        interpolation: str = "bilinear",
        device="cuda",
    ):
        self.n_classes = n_classes
        self.box_size = box_size
        self.padding_factor = padding_factor
        self.interpolation = interpolation
        self.grid_size = reference_grid_size(box_size, padding_factor)
        self.device = torch.device(device)
        self.set_pixels(freq_x, freq_y)
        n_grid = self.grid_size**2
        self.backprojected_images = torch.zeros(
            n_classes, n_grid, dtype=torch.complex128, device=self.device
        )
        self.backprojected_ctf2 = torch.zeros(
            n_classes, n_grid, dtype=torch.float64, device=self.device
        )
        self.populations = torch.zeros(n_classes, dtype=torch.int64, device=self.device)

    def set_pixels(self, freq_x: torch.Tensor, freq_y: torch.Tensor) -> None:
        """Use only these (a prefix of the) listed pixels, e.g. up to the current resolution."""
        self.freq_x = freq_x.to(self.device)
        self.freq_y = freq_y.to(self.device)
        self.n_pixels = len(freq_x)

    # --- adding and removing images ----------------------------------------------------

    def observations(self, images_fft, ctfs, inplane_angles, shifts) -> Observations:
        """Observations of ``n_images`` images at their poses.

        Args:
            images_fft: ``(n_images, >= n_pixels)`` complex.
            ctfs: ``(n_images, >= n_pixels)`` whitened CTFs.
            inplane_angles: ``(n_images,)`` degrees.
            shifts: ``(n_images, 2)`` pixels.
        """
        n_pixels = self.n_pixels
        images_fft, ctfs = images_fft[:, :n_pixels], ctfs[:, :n_pixels]
        taps = InterpolationTaps(
            inplane_angles.reshape(-1),
            self.freq_x,
            self.freq_y,
            self.padding_factor,
            self.grid_size,
            self.interpolation,
            with_mirror=True,
            dtype=torch.float64,
        )
        unshifted = unshift(
            images_fft.to(torch.complex128),
            self.freq_x.double(),
            self.freq_y.double(),
            shifts,
            self.box_size,
        )
        return Observations(
            tap_indices=torch.cat([taps.indices, taps.mirror_indices], dim=1),
            tap_weights=torch.cat([taps.weights, taps.mirror_weights], dim=1),
            unshifted_values=torch.cat([unshifted, torch.conj(unshifted)], dim=1),
            ctf_values=torch.cat([ctfs, ctfs], dim=1).to(torch.float64),
        )

    def accumulate(self, classes, images_fft, ctfs, inplane_angles, shifts, sign=1.0):
        """Add (``sign=+1``) or remove (``sign=-1``) images to/from the given classes.

        ``sign`` is a number, or a per-image tensor of +1 / -1 / 0 (0: the image is skipped, used
        for particles that are not in any class yet).
        """
        obs = self.observations(images_fft, ctfs, inplane_angles, shifts)
        n_grid = self.grid_size**2
        classes = classes.to(self.device)
        class_offsets = (classes * n_grid)[:, None, None]
        flat_indices = (obs.tap_indices + class_offsets).reshape(-1)
        if isinstance(sign, torch.Tensor):
            weights = sign.to(obs.tap_weights.dtype)[:, None, None] * obs.tap_weights
            population_change = sign.to(torch.int64)
        else:
            weights = sign * obs.tap_weights
            population_change = torch.full_like(classes, int(sign))
        image_terms = weights * (obs.ctf_values * obs.unshifted_values)[..., None]
        ctf2_terms = weights * (obs.ctf_values**2)[..., None]
        self.backprojected_images.view(-1).index_add_(0, flat_indices, image_terms.reshape(-1))
        self.backprojected_ctf2.view(-1).index_add_(0, flat_indices, ctf2_terms.reshape(-1))
        self.populations.index_add_(0, classes, population_change)

    def reset(self) -> None:
        self.backprojected_images.zero_()
        self.backprojected_ctf2.zero_()
        self.populations.zero_()

    def rebuild(self, classes, images_fft, ctfs, inplane_angles, shifts, chunk_size: int = 2048):
        """Recompute all sums from scratch from the given assignments and poses."""
        self.reset()
        for start in range(0, len(classes), chunk_size):
            chunk = slice(start, start + chunk_size)
            self.accumulate(
                classes[chunk], images_fft[chunk], ctfs[chunk], inplane_angles[chunk], shifts[chunk]
            )

    # --- the class model ---------------------------------------------------------------

    def hessian_diagonal(self, classes=None) -> torch.Tensor:
        """``H = beta`` for all classes, or for the given class indices."""
        hessian = self.backprojected_ctf2
        return hessian if classes is None else hessian[classes]

    def least_squares_means(self, classes=None) -> torch.Tensor:
        """``mu = b / H`` (0 where the class has no data)."""
        backprojected = (
            self.backprojected_images if classes is None else self.backprojected_images[classes]
        )
        hessian = self.hessian_diagonal(classes)
        has_data = hessian > 0
        return torch.where(has_data, backprojected / torch.where(has_data, hessian, 1.0), 0.0)

    def lumped_objective(self, sum_image_power: float) -> float:
        """Lumped objective (an upper bound on L(S, A)); ``sum_i ||x_i||^2`` on current pixels."""
        hessian = self.hessian_diagonal()
        has_data = hessian > 0
        explained = torch.where(
            has_data,
            self.backprojected_images.abs() ** 2 / torch.where(has_data, hessian, 1.0),
            0.0,
        )
        return float(sum_image_power - 0.5 * explained.sum())

    # --- exact Hartigan cost -----------------------------------------------------------

    def insertion_cost(self, images_fft, ctfs, inplane_angles, shifts, classes) -> torch.Tensor:
        """Exact Hartigan cost Delta of inserting images into classes (lumped model).

        Evaluates ``n_candidates`` (image, class, pose) candidates: either one image
        (``images_fft`` of shape ``(1, n_pixels)``) against several classes/poses, or
        several images. The image must not currently be counted in those classes.

        Args:
            images_fft, ctfs: ``(n_candidates or 1, n_pixels)``.
            inplane_angles: ``(n_candidates,)``; shifts: ``(n_candidates, 2)``.
            classes: ``(n_candidates,)`` class indices.

        Returns:
            ``(n_candidates,)`` float64 costs.
        """
        n_candidates = len(classes)
        if images_fft.shape[0] == 1 and n_candidates > 1:
            images_fft = images_fft.expand(n_candidates, -1)
            ctfs = ctfs.expand(n_candidates, -1)
        obs = self.observations(images_fft, ctfs, inplane_angles, shifts)
        n_grid = self.grid_size**2
        flat_indices = obs.tap_indices + (classes * n_grid)[:, None, None]

        # class mean at every tap of every observation
        hessian_at_taps = self.backprojected_ctf2.view(-1)[flat_indices]
        has_data = hessian_at_taps > 0
        means_at_taps = torch.where(
            has_data,
            self.backprojected_images.view(-1)[flat_indices]
            / torch.where(has_data, hessian_at_taps, 1.0),
            0.0,
        )
        residuals = obs.unshifted_values[..., None] - obs.ctf_values[..., None] * means_at_taps
        weights = obs.tap_weights
        residual_term = (weights * residuals.abs() ** 2).sum(dim=(1, 2))

        # e_g and gamma_g, accumulated on one scratch grid per candidate
        scratch_indices = (
            obs.tap_indices
            + (torch.arange(n_candidates, device=self.device) * n_grid)[:, None, None]
        )
        scratch_indices = scratch_indices.reshape(-1)
        weighted_residual_sum = torch.zeros(
            n_candidates * n_grid, dtype=torch.complex128, device=self.device
        )
        added_ctf2 = torch.zeros(n_candidates * n_grid, dtype=torch.float64, device=self.device)
        weighted_residual_sum.index_add_(
            0, scratch_indices, (weights * obs.ctf_values[..., None] * residuals).reshape(-1)
        )
        added_ctf2.index_add_(
            0, scratch_indices, (weights * (obs.ctf_values**2)[..., None]).reshape(-1)
        )
        weighted_residual_sum = weighted_residual_sum.view(n_candidates, n_grid)
        added_ctf2 = added_ctf2.view(n_candidates, n_grid)
        denominator = self.hessian_diagonal(classes) + added_ctf2
        update_term = torch.where(
            added_ctf2 > 0,
            weighted_residual_sum.abs() ** 2 / torch.where(denominator > 0, denominator, 1.0),
            0.0,
        ).sum(1)
        return 0.5 * (residual_term - update_term)
