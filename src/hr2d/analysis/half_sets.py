"""Half-set class resolution: Fourier ring correlation between two half-set class averages.

As in CryoSPARC's 2D classification: the particles are split once into two random halves; for
every class, the least-squares class mean is computed separately from the members in each half
(at their current poses) and the class resolution is the frequency at which the FRC between the
two half means first drops below 0.5. The FRC at 0.143 is reported as well.

The two halves share the poses, which were found against the full-data mean, so the halves are
not independently refined: as in CryoSPARC 2D, this measures the self-consistency of a class,
and alignment of noise to the reference can still raise it.

The half means use the same templates as the search and the written class averages
(``build_class_templates`` with the run's real-space filter), on all pixels up to
Nyquist regardless of the current frequency-marching radius.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..model.class_stats import ClassStats
from ..projector.reference import build_class_templates, class_values_on_pixels

# particles per accumulate step when streaming: the temporaries (~0.8 MB per particle at 128 px,
# Nyquist) then stay small next to the chunk buffer on an 8 GB GPU
STREAMED_STEP = 512
HALF_SET_SEED = 20261009  # fixed, so every iteration and every method uses the same split
FRC_THRESHOLDS = (0.5, 0.143)


@dataclass
class HalfSetResolution:
    frc: np.ndarray  # (n_classes, n_shells); shell 0 is the DC term
    populations: np.ndarray  # (n_classes,) members of each class (both halves)
    half_populations: np.ndarray  # (n_classes, 2)
    resolution_frc05: np.ndarray  # (n_classes,) Å; NaN if a half is empty
    resolution_frc0143: np.ndarray  # (n_classes,) Å


def split_halves(n_images: int, device, seed: int = HALF_SET_SEED) -> torch.Tensor:
    """``(n_images,)`` bool, True for the first half: a fixed random half of the particles."""
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(n_images, generator=generator)
    first_half = torch.zeros(n_images, dtype=torch.bool)
    first_half[order[: n_images // 2]] = True
    return first_half.to(device)


@torch.no_grad()
def half_set_class_means(
    images_fft,
    ctfs,
    assignments,
    inplane_angles,
    shifts,
    first_half,
    n_classes: int,
    fft_box_size: int,
    pixels,
    padding_factor: int = 2,
    interpolation: str = "bilinear",
    real_space_filter=None,
    chunk_size: int = 2048,
    chunks=None,
):
    """Class means of each half on the oversampled grid: two ``(n_classes, grid_size**2)`` maps,
    and the ``(n_classes, 2)`` member counts of the halves.

    With ``images_fft=None``, the images come from ``chunks`` (an iterable of objects with ``ids``,
    ``images_fft`` and ``ctfs``, e.g. ``ParticleData.chunks()``), both halves in one pass.
    """
    n_pixels = pixels.n_within(fft_box_size / 2)
    device = assignments.device

    def new_stats():
        return ClassStats(
            n_classes,
            fft_box_size,
            padding_factor,
            pixels.freq_x[:n_pixels],
            pixels.freq_y[:n_pixels],
            interpolation,
            device,
        )

    def templates(stats):
        class_means, _ = build_class_templates(
            stats.backprojected_images,
            stats.hessian_diagonal(),
            stats.grid_size,
            real_space_filter,
        )
        return class_means

    if images_fft is None:  # streamed: one pass, both halves
        halves = (new_stats(), new_stats())
        for chunk in chunks:
            in_first = first_half[chunk.ids]
            for stats, rows in zip(halves, (in_first, ~in_first), strict=True):
                rows = torch.nonzero(rows).squeeze(1)
                for start in range(0, len(rows), STREAMED_STEP):
                    part = rows[start : start + STREAMED_STEP]
                    ids = chunk.ids[part]
                    stats.accumulate(
                        assignments[ids],
                        chunk.images_fft[part, :n_pixels],
                        chunk.ctfs[part, :n_pixels],
                        inplane_angles[ids],
                        shifts[ids],
                    )
            del chunk  # free it before the next chunk is built
        populations = np.stack([stats.populations.cpu().numpy() for stats in halves], axis=1)
        return templates(halves[0]), templates(halves[1]), populations

    stats = new_stats()
    half_means, half_populations = [], []
    for in_half in (first_half, ~first_half):
        members = torch.nonzero(in_half).squeeze(1)
        stats.reset()
        for start in range(0, len(members), chunk_size):
            chunk = members[start : start + chunk_size]
            stats.accumulate(
                assignments[chunk],
                images_fft[chunk, :n_pixels],
                ctfs[chunk, :n_pixels],
                inplane_angles[chunk],
                shifts[chunk],
            )
        class_means, _ = build_class_templates(
            stats.backprojected_images,
            stats.hessian_diagonal(),
            stats.grid_size,
            real_space_filter,
        )
        half_means.append(class_means)
        # copy: on the CPU, .cpu().numpy() shares memory with the counts that reset() zeroes
        half_populations.append(stats.populations.cpu().numpy().copy())
    return half_means[0], half_means[1], np.stack(half_populations, axis=1)


def fourier_ring_correlation(values_a, values_b, shells, n_shells: int) -> np.ndarray:
    """FRC per class of two sets of Fourier values on the same pixels: ``(n_classes, n_shells)``.

    The half-plane pixel list holds one of each Friedel pair, so sums over it are half the
    full-plane sums; the ratio is unchanged.
    """
    values_a, values_b = values_a.to(torch.complex128), values_b.to(torch.complex128)
    n_classes = values_a.shape[0]

    def shell_sum(per_pixel):
        sums = torch.zeros(n_classes, n_shells, dtype=torch.float64, device=per_pixel.device)
        return sums.index_add_(1, shells, per_pixel)

    cross = shell_sum((values_a * values_b.conj()).real)
    power_a = shell_sum(values_a.abs() ** 2)
    power_b = shell_sum(values_b.abs() ** 2)
    frc = cross / torch.sqrt(power_a * power_b)
    return frc.cpu().numpy()


def resolution_at_threshold(frc: np.ndarray, threshold: float, fft_box_angstrom: float):
    """Å at which each class's FRC first drops below ``threshold`` (linear between shells).

    Shell 0 (DC) is skipped. Classes whose FRC stays above the threshold get Nyquist; classes
    with an empty half (NaN FRC) get NaN.
    """
    n_classes, n_shells = frc.shape
    resolutions = np.full(n_classes, np.nan)
    for k in range(n_classes):
        curve = frc[k]
        if not np.isfinite(curve[1]):
            continue
        below = np.flatnonzero(~(curve[1:] >= threshold))  # NaN counts as below
        if len(below) == 0:
            crossing = n_shells - 1
        elif below[0] == 0:
            crossing = 1.0  # already below at the first shell
        else:
            shell = below[0] + 1
            before, after = curve[shell - 1], curve[shell]
            fraction = (before - threshold) / (before - after) if np.isfinite(after) else 0.0
            crossing = shell - 1 + fraction
        resolutions[k] = fft_box_angstrom / crossing
    return resolutions


@torch.no_grad()
def half_set_resolution(
    images_fft,
    ctfs,
    assignments,
    inplane_angles,
    shifts,
    n_classes: int,
    fft_box_size: int,
    pixel_size: float,
    pixels,
    padding_factor: int = 2,
    interpolation: str = "bilinear",
    real_space_filter=None,
    seed: int = HALF_SET_SEED,
    chunks=None,
) -> HalfSetResolution:
    """FRC between the half-set means of every class, and the resolutions at 0.5 and 0.143.

    With ``images_fft=ctfs=None`` the images are streamed from ``chunks``.
    """
    first_half = split_halves(len(assignments), assignments.device, seed)
    means_a, means_b, half_populations = half_set_class_means(
        images_fft,
        ctfs,
        assignments,
        inplane_angles,
        shifts,
        first_half,
        n_classes,
        fft_box_size,
        pixels,
        padding_factor,
        interpolation,
        real_space_filter,
        chunks=chunks,
    )
    grid_size = int(round(np.sqrt(means_a.shape[1])))
    n_pixels = pixels.n_within(fft_box_size / 2)
    values = [
        class_values_on_pixels(means, pixels, padding_factor, grid_size, n_pixels, interpolation)
        for means in (means_a, means_b)
    ]
    n_shells = fft_box_size // 2 + 1
    shells = pixels.shell[:n_pixels].clamp_max(n_shells - 1)
    frc = fourier_ring_correlation(values[0], values[1], shells, n_shells)
    fft_box_angstrom = fft_box_size * pixel_size
    return HalfSetResolution(
        frc=frc,
        populations=half_populations.sum(axis=1),
        half_populations=half_populations,
        resolution_frc05=resolution_at_threshold(frc, 0.5, fft_box_angstrom),
        resolution_frc0143=resolution_at_threshold(frc, 0.143, fft_box_angstrom),
    )
