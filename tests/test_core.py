"""Mathematical checks of the Fourier conventions, the projector and the Hartigan cost."""

import pytest
import torch

from hr2d.fourier.grids import PixelList
from hr2d.fourier.shift import phase_ramp, unshift
from hr2d.model.class_stats import ClassStats
from hr2d.projector.taps import InterpolationTaps, interpolate, reference_grid_size, scatter_add

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def random_complex(*shape, generator=None):
    return torch.randn(*shape, dtype=torch.complex128, device=DEVICE, generator=generator).to(
        torch.complex64
    )


@pytest.fixture
def generator():
    gen = torch.Generator(device=DEVICE)
    gen.manual_seed(0)
    return gen


def make_stats(box_size, padding_factor, n_classes=2, interpolation="bilinear"):
    pixels = PixelList(box_size, DEVICE)
    stats = ClassStats(
        n_classes,
        box_size,
        padding_factor,
        pixels.freq_x,
        pixels.freq_y,
        interpolation=interpolation,
        device=DEVICE,
    )
    return pixels, stats


def test_pixel_list_roundtrip(generator):
    pixels = PixelList(32, DEVICE)
    values = random_complex(3, pixels.n_pixels, generator=generator)
    image = pixels.list_to_image(values)
    assert image.dtype == torch.float32
    torch.testing.assert_close(pixels.image_to_list(image), values, rtol=1e-4, atol=1e-4)
    # restricting to a radius is a prefix of the list
    radius = 7.5
    n_inside = pixels.n_within(radius)
    assert (pixels.radius[:n_inside] < radius).all() and (pixels.radius[n_inside:] >= radius).all()


def test_integer_shift_is_roll(generator):
    box_size = 32
    pixels = PixelList(box_size, DEVICE)
    values = random_complex(1, pixels.n_pixels, generator=generator)
    image = pixels.list_to_image(values)[0]
    shift = torch.tensor([[3.0, -2.0]], device=DEVICE)
    shifted_values = values * phase_ramp(pixels.freq_x, pixels.freq_y, shift, box_size)
    shifted_image = pixels.list_to_image(shifted_values)[0]
    # content moves +3 in x (last axis) and -2 in y (first axis)
    expected = torch.roll(image, shifts=(-2, 3), dims=(0, 1))
    torch.testing.assert_close(shifted_image, expected, rtol=1e-4, atol=1e-4)
    restored = unshift(shifted_values, pixels.freq_x, pixels.freq_y, shift, box_size)
    torch.testing.assert_close(restored, values, rtol=1e-5, atol=1e-5)


def test_projection_and_backprojection_are_adjoint(generator):
    box_size, padding_factor = 16, 2
    pixels = PixelList(box_size, DEVICE)
    grid_size = reference_grid_size(box_size, padding_factor)
    angles = torch.tensor([0.0, 17.3, 133.0], dtype=torch.float64, device=DEVICE)
    taps = InterpolationTaps(angles, pixels.freq_x, pixels.freq_y, padding_factor, grid_size)
    reference = torch.randn(
        1, grid_size**2, dtype=torch.complex128, device=DEVICE, generator=generator
    )
    image_values = torch.randn(
        3, pixels.n_pixels, dtype=torch.complex128, device=DEVICE, generator=generator
    )
    projected = interpolate(reference, taps.indices, taps.weights)[0]  # (angles, pixels)
    backprojected = torch.zeros(grid_size**2, dtype=torch.complex128, device=DEVICE)
    scatter_add(backprojected, taps.indices, taps.weights, image_values)
    lhs = (torch.conj(image_values) * projected).sum()
    rhs = (torch.conj(backprojected) * reference[0]).sum()
    torch.testing.assert_close(lhs, rhs, rtol=1e-10, atol=1e-10)


def test_class_sums_are_hermitian(generator):
    pixels, stats = make_stats(16, 2)
    n_images = 5
    images = random_complex(n_images, pixels.n_pixels, generator=generator)
    ctfs = torch.rand(n_images, pixels.n_pixels, device=DEVICE, generator=generator) + 0.2
    angles = torch.rand(n_images, device=DEVICE, generator=generator) * 360
    shifts = torch.randn(n_images, 2, device=DEVICE, generator=generator)
    stats.accumulate(
        torch.zeros(n_images, dtype=torch.long, device=DEVICE), images, ctfs, angles, shifts
    )
    grid = stats.backprojected_images[0].view(stats.grid_size, stats.grid_size)
    # FFT-order grid: the mirror of (y, x) is (-y mod G, -x mod G)
    mirrored = torch.roll(torch.flip(grid, dims=(0, 1)), shifts=(1, 1), dims=(0, 1))
    torch.testing.assert_close(grid, torch.conj(mirrored), rtol=1e-12, atol=1e-12)
    assert stats.backprojected_ctf2[0].sum() > 0


@pytest.mark.parametrize("padding_factor", [1, 2])
def test_identity_operator_gives_n_over_n_plus_1(generator, padding_factor):
    pixels, stats = make_stats(16, padding_factor)
    n_members = 7
    members = random_complex(n_members, pixels.n_pixels, generator=generator)
    ones = torch.ones(n_members, pixels.n_pixels, device=DEVICE)
    zero_angles = torch.zeros(n_members, device=DEVICE)
    zero_shifts = torch.zeros(n_members, 2, device=DEVICE)
    class_zero = torch.zeros(n_members, dtype=torch.long, device=DEVICE)
    stats.accumulate(class_zero, members, ones, zero_angles, zero_shifts)
    new_image = random_complex(1, pixels.n_pixels, generator=generator)
    cost = stats.insertion_cost(
        new_image, ones[:1], zero_angles[:1], zero_shifts[:1], class_zero[:1]
    )
    mean = members.to(torch.complex128).mean(0)
    expected = (
        n_members / (n_members + 1) * (new_image[0].to(torch.complex128) - mean).abs().pow(2).sum()
    )
    torch.testing.assert_close(cost[0], expected, rtol=1e-9, atol=1e-9)


def brute_force_objective(stats, images):
    """Full-plane lumped objective at mu = b / H, by summing over every observation (list units)."""
    total = 0.0
    means = stats.least_squares_means()
    for class_index, image_fft, ctf, angle, shift in images:
        obs = stats.observations(image_fft[None], ctf[None], angle[None], shift[None])
        residuals = (
            obs.unshifted_values[..., None]
            - obs.ctf_values[..., None] * means[class_index][obs.tap_indices]
        )
        total += float((obs.tap_weights * residuals.abs() ** 2).sum())
    return 0.5 * total


@pytest.mark.parametrize("interpolation", ["bilinear", "nearest"])
def test_objective_and_insertion_cost_are_exact(generator, interpolation):
    n_classes = 3
    pixels, stats = make_stats(12, 2, n_classes=n_classes, interpolation=interpolation)
    n_images = 10
    images = random_complex(n_images, pixels.n_pixels, generator=generator)
    ctfs = torch.rand(n_images, pixels.n_pixels, device=DEVICE, generator=generator) + 0.1
    angles = torch.rand(n_images, device=DEVICE, generator=generator) * 360
    shifts = torch.randn(n_images, 2, device=DEVICE, generator=generator)
    classes = torch.randint(0, n_classes, (n_images,), device=DEVICE, generator=generator)
    stats.rebuild(classes, images, ctfs, angles, shifts)
    image_power = float((images.to(torch.complex128).abs() ** 2).sum())
    objective = stats.lumped_objective(image_power)
    per_image = [
        (int(classes[i]), images[i], ctfs[i], angles[i], shifts[i]) for i in range(n_images)
    ]
    assert abs(objective - brute_force_objective(stats, per_image)) < 1e-8 * max(1, abs(objective))

    # the insertion cost equals the change of the objective, for every class
    new_image = random_complex(1, pixels.n_pixels, generator=generator)
    new_ctf = torch.rand(1, pixels.n_pixels, device=DEVICE, generator=generator) + 0.1
    new_angle = torch.tensor([33.3], device=DEVICE)
    new_shift = torch.tensor([[0.7, -1.2]], device=DEVICE)
    costs = stats.insertion_cost(
        new_image,
        new_ctf,
        new_angle.expand(n_classes),
        new_shift.expand(n_classes, 2),
        torch.arange(n_classes, device=DEVICE),
    )
    new_power = image_power + float((new_image.to(torch.complex128).abs() ** 2).sum())
    for k in range(n_classes):
        target = torch.tensor([k], device=DEVICE)
        stats.accumulate(target, new_image, new_ctf, new_angle, new_shift)
        objective_with_image = stats.lumped_objective(new_power)
        stats.accumulate(target, new_image, new_ctf, new_angle, new_shift, sign=-1)
        assert abs((objective_with_image - objective) - float(costs[k])) < 1e-8 * max(
            1, abs(objective)
        )


def test_remove_then_add_restores_sums(generator):
    pixels, stats = make_stats(16, 2)
    n_images = 6
    images = random_complex(n_images, pixels.n_pixels, generator=generator)
    ctfs = torch.rand(n_images, pixels.n_pixels, device=DEVICE, generator=generator)
    angles = torch.rand(n_images, device=DEVICE, generator=generator) * 360
    shifts = torch.randn(n_images, 2, device=DEVICE, generator=generator)
    classes = torch.zeros(n_images, dtype=torch.long, device=DEVICE)
    stats.rebuild(classes, images, ctfs, angles, shifts)
    images_before = stats.backprojected_images.clone()
    ctf2_before = stats.backprojected_ctf2.clone()
    stats.accumulate(classes[:2], images[:2], ctfs[:2], angles[:2], shifts[:2], sign=-1)
    stats.accumulate(classes[:2], images[:2], ctfs[:2], angles[:2], shifts[:2])
    torch.testing.assert_close(stats.backprojected_images, images_before, rtol=0, atol=1e-12)
    torch.testing.assert_close(stats.backprojected_ctf2, ctf2_before, rtol=0, atol=1e-12)
    assert int(stats.populations[0]) == n_images


def test_inserting_into_empty_class_costs_nothing(generator):
    """Non-overlapping (nearest) taps: an empty class fits any image exactly."""
    pixels, stats = make_stats(12, 2, interpolation="nearest")
    image = random_complex(1, pixels.n_pixels, generator=generator)
    ctf = torch.rand(1, pixels.n_pixels, device=DEVICE, generator=generator) + 0.1
    cost = stats.insertion_cost(
        image,
        ctf,
        torch.tensor([10.0], device=DEVICE),
        torch.zeros(1, 2, device=DEVICE),
        torch.tensor([1], device=DEVICE),
    )
    assert abs(float(cost[0])) < 1e-9
