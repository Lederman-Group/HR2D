"""Minibatch (CryoSPARC-style) schedule: particles enter the classes one minibatch at a time."""

import pandas as pd
import pytest
import torch

from hr2d.config import RunConfig
from hr2d.data.stream import BLOCK_SIZE
from hr2d.driver import Driver
from hr2d.hartigan.sweep import HartiganSweep, SearchConfig
from hr2d.model.class_stats import ClassStats
from hr2d.simulate import simulate, write_relion_dataset

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("decision", ["support_approx", "lumped_exact"])
def test_sweep_over_a_minibatch_keeps_the_sums_exact(decision):
    """Insert new particles and move old ones: the sums equal a rebuild over the active ones."""
    n_classes, box_size, n_images = 3, 32, 400
    data = simulate(n_classes=n_classes, box_size=box_size, n_images=n_images, snr=1.0, seed=7)
    pixels = data["pixels"]
    n_pixels = pixels.n_within(12)
    generator = torch.Generator().manual_seed(1)
    order = torch.randperm(n_images, generator=generator).cuda()
    first, minibatch = order[:150], order[100:250]  # 50 already active, 100 new
    assignments = torch.full((n_images,), -1, dtype=torch.long, device="cuda")
    assignments[first] = torch.arange(len(first), device="cuda") % n_classes
    active = torch.zeros(n_images, dtype=torch.bool, device="cuda")
    active[first] = True
    angles = (torch.rand(n_images, generator=generator, dtype=torch.float64) * 360).cuda()
    shifts = torch.zeros(n_images, 2, device="cuda")
    images_fft, ctfs = data["images_fft"][:, :n_pixels], data["ctfs"][:, :n_pixels]

    def active_sums():
        stats = ClassStats(n_classes, box_size, 2, pixels.freq_x, pixels.freq_y, device="cuda")
        stats.set_pixels(pixels.freq_x[:n_pixels], pixels.freq_y[:n_pixels])
        ids = torch.nonzero(active).flatten()
        stats.rebuild(assignments[ids], images_fft[ids], ctfs[ids], angles[ids], shifts[ids])
        return stats

    stats = active_sums()
    config = SearchConfig(
        psi_step=12, offset_range=2, offset_step=1, batch_size=32, decision=decision
    )
    sweep = HartiganSweep(
        data["images_fft"],
        data["ctfs"],
        pixels,
        stats,
        assignments,
        angles,
        shifts,
        config,
        n_pixels,
        n_pixels,
        active=active,
    )
    sweep.sweep(minibatch)
    assert sweep.n_inserted == 100
    assert bool(active[minibatch].all()) and int(active.sum()) == 250
    assert bool((assignments[active] >= 0).all()) and bool((assignments[~active] == -1).all())
    expected = active_sums()
    assert torch.equal(stats.populations, expected.populations)
    torch.testing.assert_close(
        stats.backprojected_images, expected.backprojected_images, rtol=0, atol=1e-8
    )
    torch.testing.assert_close(
        stats.backprojected_ctf2, expected.backprojected_ctf2, rtol=0, atol=1e-8
    )


@pytest.fixture(scope="module")
def simulated_dataset(tmp_path_factory):
    out = tmp_path_factory.mktemp("sim")
    write_relion_dataset(out, n_classes=3, n_images=2500, box_size=32, snr=0.5, seed=3)
    return out


def minibatch_driver(dataset, name, algorithm="hartigan", full_iterations=2, **overrides):
    config = RunConfig(
        star=str(dataset / "particles.star"),
        project_dir=str(dataset),
        out_dir=str(dataset / name),
        n_classes=3,
        algorithm=algorithm,
        **overrides,
    )
    config.search.batch_size = 64
    config.minibatch.online_iterations = 6
    config.minibatch.particles_per_class = 100  # minibatches of 300 particles
    config.minibatch.full_iterations = full_iterations
    return Driver(config)


# Lloyd gets 6 full iterations: with 2 it failed in 4 of 10 seeds on this data (ARI down to 0.5;
# Hartigan 10/10 with 2), its means move only once per minibatch / sweep
@pytest.mark.parametrize(
    "name, algorithm, storage, full_iterations",
    [
        ("hartigan", "hartigan", "gpu", 2),
        ("lloyd", "lloyd", "gpu", 6),
        ("streamed", "hartigan", "cpu", 2),
    ],
)
def test_minibatch_schedule_classifies(
    simulated_dataset, name, algorithm, storage, full_iterations
):
    from sklearn.metrics import adjusted_rand_score

    driver = minibatch_driver(
        simulated_dataset,
        name,
        algorithm,
        full_iterations,
        particle_storage=storage,
        particles_on_gpu="auto" if storage == "gpu" else BLOCK_SIZE,
    )
    history = driver.run()
    assert [record["phase"] for record in history] == ["online"] * 6 + ["full"] * full_iterations
    # online: iteration 1 sweeps the 300 seed particles, then 300 new ones per iteration
    assert [record["n_active"] for record in history[:6]] == [300 * (t + 1) for t in range(6)]
    assert history[0]["n_inserted"] == 0
    assert history[6]["n_inserted"] == 2500 - 6 * 300 and history[-1]["n_inserted"] == 0
    assert bool(driver.active.all())
    truth = pd.read_csv(simulated_dataset / "truth.csv").label.values
    ari = adjusted_rand_score(truth, driver.assignments.cpu().numpy())
    assert ari > 0.9, (name, ari)
    # the half-set FRC (a full pass) is only written once every particle is in a class
    out = simulated_dataset / name
    assert not (out / "run_it006_class_resolution.csv").exists()
    assert (out / f"run_it{6 + full_iterations:03d}_class_resolution.csv").exists()


def test_minibatch_resume(simulated_dataset):
    """A run stopped in the online phase continues from its checkpoint through the schedule."""
    from sklearn.metrics import adjusted_rand_score

    stopped = minibatch_driver(simulated_dataset, "resume_test")
    stopped.config.minibatch.full_iterations = -3  # total 3: stops after online iteration 3
    stopped.run()
    assert int(stopped.active.sum()) == 3 * 300
    resumed = minibatch_driver(simulated_dataset, "resume_test")
    history = resumed.run(resume=True)
    assert len(history) == 8 and [record["phase"] for record in history[3:]] == (
        ["online"] * 3 + ["full"] * 2
    )
    assert history[3]["n_active"] == 4 * 300  # continued with the next minibatch
    assert bool(resumed.active.all())
    truth = pd.read_csv(simulated_dataset / "truth.csv").label.values
    assert adjusted_rand_score(truth, resumed.assignments.cpu().numpy()) > 0.9
