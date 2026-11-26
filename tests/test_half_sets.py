"""Half-set FRC resolution."""

import numpy as np
import torch

from hr2d.analysis.half_sets import (
    fourier_ring_correlation,
    half_set_resolution,
    resolution_at_threshold,
    split_halves,
)
from hr2d.fourier.grids import PixelList

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def test_resolution_at_threshold_interpolates_crossing():
    frc = np.array(
        [
            [1.0, 0.9, 0.7, 0.3, 0.1],  # crosses 0.5 halfway between shells 2 and 3
            [1.0, 0.9, 0.9, 0.9, 0.9],  # never crosses: Nyquist
            [1.0, np.nan, np.nan, np.nan, np.nan],  # empty half
        ]
    )
    resolutions = resolution_at_threshold(frc, 0.5, fft_box_angstrom=80.0)
    assert np.isclose(resolutions[0], 80.0 / 2.5)
    assert np.isclose(resolutions[1], 80.0 / 4)
    assert np.isnan(resolutions[2])


def test_frc_of_identical_and_independent_values():
    generator = torch.Generator(device=DEVICE).manual_seed(0)
    pixels = PixelList(32, DEVICE)
    n_shells = 17
    shells = pixels.shell.clamp_max(n_shells - 1)
    values = torch.randn(
        2, pixels.n_pixels, dtype=torch.complex128, device=DEVICE, generator=generator
    )
    other = torch.randn(
        2, pixels.n_pixels, dtype=torch.complex128, device=DEVICE, generator=generator
    )
    assert np.allclose(fourier_ring_correlation(values, values, shells, n_shells)[:, 1:], 1.0)
    independent = fourier_ring_correlation(values, other, shells, n_shells)[:, 4:]
    assert np.abs(independent).mean() < 0.15


def test_split_halves_is_fixed_and_balanced():
    first = split_halves(101, DEVICE)
    assert int(first.sum()) == 50
    assert torch.equal(first, split_halves(101, DEVICE))


def test_signal_class_resolves_better_than_noise_class():
    """Class 0: a fixed signal plus weak noise; class 1: noise only."""
    generator = torch.Generator(device=DEVICE).manual_seed(1)
    box_size, n_images = 32, 400
    pixels = PixelList(box_size, DEVICE)
    signal = torch.randn(pixels.n_pixels, dtype=torch.complex64, device=DEVICE, generator=generator)
    noise = torch.randn(
        n_images, pixels.n_pixels, dtype=torch.complex64, device=DEVICE, generator=generator
    )
    assignments = torch.arange(n_images, device=DEVICE) % 2
    images_fft = noise + (assignments == 0)[:, None] * 3.0 * signal
    ctfs = torch.ones(n_images, pixels.n_pixels, device=DEVICE)
    angles = torch.zeros(n_images, dtype=torch.float64, device=DEVICE)
    shifts = torch.zeros(n_images, 2, device=DEVICE)
    result = half_set_resolution(
        images_fft, ctfs, assignments, angles, shifts, 2, box_size, 2.0, pixels
    )
    assert result.populations.tolist() == [200, 200]
    assert np.isclose(result.resolution_frc05[0], 4.0)  # Nyquist: 2 x pixel size
    assert result.resolution_frc05[1] > 3 * result.resolution_frc05[0]
