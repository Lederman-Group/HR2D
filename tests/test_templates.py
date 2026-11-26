"""Checks of the template options: nearest-neighbour exactness and the gridding correction."""

import math

import pytest
import torch

from hr2d.fourier.grids import PixelList
from hr2d.model.class_stats import ClassStats
from hr2d.projector.reference import apply_real_space_filter, build_class_templates, template_filter
from hr2d.projector.taps import InterpolationTaps, interpolate
from hr2d.score.search import ProjectionGeometry, score_poses

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def test_nearest_neighbour_score_equals_exact_insertion_cost():
    """Nearest neighbour: the per-pixel score is the exact Hartigan cost."""
    generator = torch.Generator(device=DEVICE).manual_seed(0)
    box_size, padding_factor, n_classes, n_members = 16, 2, 2, 12
    pixels = PixelList(box_size, DEVICE)
    stats = ClassStats(
        n_classes, box_size, padding_factor, pixels.freq_x, pixels.freq_y, "nearest", DEVICE
    )

    def random_images(n):
        values = torch.randn(
            n, pixels.n_pixels, dtype=torch.complex128, device=DEVICE, generator=generator
        )
        return values.to(torch.complex64)

    images = random_images(n_members)
    ctfs = torch.rand(n_members, pixels.n_pixels, device=DEVICE, generator=generator) + 0.2
    angles = torch.rand(n_members, device=DEVICE, generator=generator) * 360
    shifts = torch.randn(n_members, 2, device=DEVICE, generator=generator)
    classes = torch.randint(0, n_classes, (n_members,), device=DEVICE, generator=generator)
    stats.rebuild(classes, images, ctfs, angles, shifts)

    new_image, new_ctf = random_images(1), ctfs[:1]
    new_angle, new_shift = (
        torch.tensor([21.0], device=DEVICE),
        torch.tensor([[0.4, -0.7]], device=DEVICE),
    )
    all_classes = torch.arange(n_classes, device=DEVICE)
    exact = stats.insertion_cost(
        new_image, new_ctf, new_angle.expand(n_classes), new_shift.expand(n_classes, 2), all_classes
    )
    class_means, class_information = build_class_templates(
        stats.backprojected_images,
        stats.hessian_diagonal(),
        stats.grid_size,
    )
    geometry = ProjectionGeometry(
        pixels.freq_x, pixels.freq_y, box_size, padding_factor, stats.grid_size, "nearest"
    )
    score = score_poses(
        new_image,
        new_ctf,
        class_means,
        class_information,
        all_classes[None],
        new_angle.expand(1, n_classes),
        new_shift.expand(1, n_classes, 2),
        geometry,
    )[0].double()
    per_pixel = score + (new_image.abs() ** 2).double().sum()
    torch.testing.assert_close(per_pixel, exact, rtol=1e-4, atol=1e-3)


@pytest.mark.parametrize("interpolation", ["bilinear", "nearest"])
def test_gridding_correction_reduces_interpolation_error(interpolation):
    """Rotating a known image through the oversampled grid: the correction helps bilinear."""
    box_size, padding_factor = 64, 2
    grid_size = padding_factor * box_size
    pixels = PixelList(box_size, DEVICE)
    angle = 33.0

    def gaussian_blob(rotation_degrees):
        coords = torch.arange(box_size, device=DEVICE, dtype=torch.float64) - box_size // 2
        y, x = torch.meshgrid(coords, coords, indexing="ij")
        theta = math.radians(
            rotation_degrees
        )  # image = reference rotated counter-clockwise by theta
        x_ref = math.cos(theta) * x + math.sin(theta) * y
        y_ref = -math.sin(theta) * x + math.cos(theta) * y
        return torch.exp(-((x_ref - 12) ** 2 + (y_ref - 5) ** 2) / (2 * 3.0**2))

    # exact oversampled Fourier grid of the reference: zero-pad to grid_size, FFT (FFT order)
    padded = torch.zeros(grid_size, grid_size, dtype=torch.float64, device=DEVICE)
    start = grid_size // 2 - box_size // 2
    padded[start : start + box_size, start : start + box_size] = gaussian_blob(0.0)
    grid = torch.fft.fft2(torch.fft.ifftshift(padded)).reshape(1, -1).to(torch.complex128)

    taps = InterpolationTaps(
        torch.tensor([angle], dtype=torch.float64, device=DEVICE),
        pixels.freq_x,
        pixels.freq_y,
        padding_factor,
        grid_size,
        interpolation,
    )
    expected = gaussian_blob(angle)

    def rotated_image(reference_grid):
        values = interpolate(reference_grid, taps.indices, taps.weights)[0, 0]
        return pixels.list_to_image(values.to(torch.complex64)).double()

    correction = template_filter(
        grid_size,
        DEVICE,
        gridding_correction=True,
        interpolation=interpolation,
        correction_radius=box_size / 2,
    )
    corrected_grid = apply_real_space_filter(grid, grid_size, correction)
    error_plain = (rotated_image(grid) - expected).norm() / expected.norm()
    error_corrected = (rotated_image(corrected_grid) - expected).norm() / expected.norm()
    if interpolation == "bilinear":  # the correction removes the sinc^2 attenuation
        assert error_corrected < error_plain, (float(error_plain), float(error_corrected))
    else:  # nearest neighbour: dominated by rounding errors; the correction must not hurt much
        assert error_corrected < 1.02 * error_plain, (float(error_plain), float(error_corrected))
