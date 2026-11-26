"""End-to-end regression test of the sweep on small synthetic data."""

import numpy as np
import pytest
import torch

from hr2d.hartigan.sweep import HartiganSweep, PoseProposals, SearchConfig
from hr2d.model.class_stats import ClassStats
from hr2d.simulate import simulate

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def adjusted_rand_index(labels_a, labels_b):
    from sklearn.metrics import adjusted_rand_score

    return adjusted_rand_score(labels_a, labels_b)


@pytest.mark.parametrize("algorithm", ["hartigan", "lloyd"])
def test_recovers_classes_from_random_start(algorithm):
    n_classes, box_size, n_images = 4, 32, 800
    data = simulate(
        n_classes=n_classes, box_size=box_size, n_images=n_images, snr=1.0, max_shift=2.0, seed=1
    )
    pixels = data["pixels"]
    generator = torch.Generator().manual_seed(0)
    shuffled = torch.randperm(n_images, generator=generator)
    assignments = torch.empty(n_images, dtype=torch.long)
    assignments[shuffled] = torch.arange(n_images) % n_classes
    assignments = assignments.cuda()
    inplane_angles = (torch.rand(n_images, generator=generator, dtype=torch.float64) * 360).cuda()
    shifts = torch.zeros(n_images, 2, device="cuda")
    stats = ClassStats(n_classes, box_size, 2, pixels.freq_x, pixels.freq_y, device="cuda")
    # Hartigan moves a whole batch at once, which needs batches much smaller than the data set:
    # 16 of 800 images (2%) gives ARI 1.0 here, 64 (8%) only 0.72. The real runs use 128 images
    # of 1e5 or more (about 0.1%).
    config = SearchConfig(
        psi_step=12,
        offset_range=3,
        offset_step=1,
        batch_size=16 if algorithm == "hartigan" else 64,
        algorithm=algorithm,
    )

    for radius in (4, 6, 8, 10, 12, 14, 16, 16):  # frequency marching
        n_pixels = pixels.n_within(radius)
        stats.set_pixels(pixels.freq_x[:n_pixels], pixels.freq_y[:n_pixels])
        stats.rebuild(
            assignments,
            data["images_fft"][:, :n_pixels],
            data["ctfs"][:, :n_pixels],
            inplane_angles,
            shifts,
        )
        sweep = HartiganSweep(
            data["images_fft"],
            data["ctfs"],
            pixels,
            stats,
            assignments,
            inplane_angles,
            shifts,
            config,
            n_pixels,
            n_pixels,
        )
        sweep.sweep(torch.randperm(n_images, generator=generator).cuda())  # seeded order
        assignments, inplane_angles, shifts = sweep.assignments, sweep.inplane_angles, sweep.shifts

    ari = adjusted_rand_index(data["labels"], assignments.cpu().numpy())
    # Hartigan reached ARI 1.0 here before the refactoring; Lloyd is allowed to do worse
    assert ari > (0.95 if algorithm == "hartigan" else 0.3), ari
    if algorithm == "hartigan":  # Lloyd may empty a class
        assert np.bincount(assignments.cpu().numpy(), minlength=n_classes).min() > 0


def test_batch_moves_keep_class_sums_exact():
    """After a sweep the incrementally updated sums equal a rebuild from the new assignments."""
    n_classes, box_size, n_images = 4, 32, 300
    data = simulate(
        n_classes=n_classes, box_size=box_size, n_images=n_images, snr=1.0, max_shift=2.0, seed=2
    )
    pixels = data["pixels"]
    generator = torch.Generator().manual_seed(0)
    assignments = (torch.arange(n_images) % n_classes).cuda()
    inplane_angles = (torch.rand(n_images, generator=generator, dtype=torch.float64) * 360).cuda()
    shifts = torch.zeros(n_images, 2, device="cuda")
    n_pixels = pixels.n_within(10)
    images_fft, ctfs = data["images_fft"][:, :n_pixels], data["ctfs"][:, :n_pixels]
    stats = ClassStats(n_classes, box_size, 2, pixels.freq_x, pixels.freq_y, device="cuda")
    stats.set_pixels(pixels.freq_x[:n_pixels], pixels.freq_y[:n_pixels])
    stats.rebuild(assignments, images_fft, ctfs, inplane_angles, shifts)
    config = SearchConfig(psi_step=12, offset_range=3, offset_step=1, batch_size=64)
    sweep = HartiganSweep(
        data["images_fft"], data["ctfs"], pixels, stats, assignments, inplane_angles, shifts,
        config, n_pixels, n_pixels,
    )  # fmt: skip
    _, n_moved = sweep.sweep(torch.randperm(n_images, generator=generator).cuda())
    assert n_moved > 0
    rebuilt = ClassStats(n_classes, box_size, 2, pixels.freq_x, pixels.freq_y, device="cuda")
    rebuilt.set_pixels(pixels.freq_x[:n_pixels], pixels.freq_y[:n_pixels])
    rebuilt.rebuild(sweep.assignments, images_fft, ctfs, sweep.inplane_angles, sweep.shifts)
    assert torch.equal(stats.populations, rebuilt.populations)
    scale = rebuilt.backprojected_images.abs().max()
    assert (stats.backprojected_images - rebuilt.backprojected_images).abs().max() < 1e-9 * scale
    assert torch.allclose(stats.backprojected_ctf2, rebuilt.backprojected_ctf2, rtol=0, atol=1e-9)


def test_batch_moves_keep_current_pose_when_proposals_are_worse():
    """ "Stay" (own class, current pose) is a candidate: proposals scoring worse than it are
    rejected, so an image is never moved to a worse pose; a better proposal is taken."""
    n_classes, box_size, n_images = 3, 32, 8
    data = simulate(
        n_classes=n_classes, box_size=box_size, n_images=n_images, snr=1.0, max_shift=2.0, seed=3
    )
    pixels = data["pixels"]
    n_pixels = pixels.n_within(10)
    assignments = (torch.arange(n_images) % n_classes).cuda()
    inplane_angles = torch.linspace(1.3, 300.7, n_images, dtype=torch.float64).cuda()
    shifts = torch.full((n_images, 2), 0.37, device="cuda")
    stats = ClassStats(n_classes, box_size, 2, pixels.freq_x, pixels.freq_y, device="cuda")
    stats.set_pixels(pixels.freq_x[:n_pixels], pixels.freq_y[:n_pixels])
    stats.rebuild(
        assignments, data["images_fft"][:, :n_pixels], data["ctfs"][:, :n_pixels], inplane_angles,
        shifts,
    )  # fmt: skip
    config = SearchConfig(psi_step=12, offset_range=3, offset_step=1, batch_size=n_images)
    sweep = HartiganSweep(
        data["images_fft"], data["ctfs"], pixels, stats, assignments, inplane_angles, shifts,
        config, n_pixels, n_pixels,
    )  # fmt: skip
    sweep.begin_sweep()
    rows = torch.arange(n_images, device="cuda")
    other_class = (assignments + 1) % n_classes
    proposals = PoseProposals(
        candidate_classes=torch.stack([assignments, other_class], 1),
        candidate_angles=torch.zeros(n_images, 2, device="cuda"),
        candidate_shifts=torch.zeros(n_images, 2, 2, device="cuda"),
        candidate_scores=torch.full((n_images, 2), 10.0, device="cuda"),
        stay_scores=torch.full((n_images,), 1.0, device="cuda"),
    )
    before = (assignments.clone(), inplane_angles.clone(), shifts.clone())
    before_sums = stats.backprojected_images.clone()
    sweep.move_images(rows, proposals)
    assert torch.equal(sweep.assignments, before[0])
    assert torch.equal(sweep.inplane_angles, before[1])
    assert torch.equal(sweep.shifts, before[2])
    assert (stats.backprojected_images - before_sums).abs().max() < 1e-9 * before_sums.abs().max()
    # a proposal better than staying is taken
    proposals.candidate_scores[:, 1] = 0.5
    sweep.move_images(rows, proposals)
    assert torch.equal(sweep.assignments, other_class)
    assert torch.all(sweep.inplane_angles == 0) and torch.all(sweep.shifts == 0)
