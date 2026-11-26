"""Streaming particle data: chunked runs must reproduce resident runs."""

import pandas as pd
import pytest
import torch

from hr2d.config import RunConfig
from hr2d.data.stream import BLOCK_SIZE, choose_storage
from hr2d.driver import Driver
from hr2d.hartigan.sweep import HartiganSweep, SearchConfig
from hr2d.model.class_stats import ClassStats
from hr2d.simulate import simulate, write_relion_dataset

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def test_chunked_sweep_matches_resident_sweep_with_the_same_order():
    """Same visiting order, chunk by chunk through a buffer vs all resident: identical results."""
    n_classes, box_size, n_images = 3, 32, 600
    data = simulate(n_classes=n_classes, box_size=box_size, n_images=n_images, snr=1.0, seed=5)
    pixels = data["pixels"]
    n_pixels = pixels.n_within(12)
    generator = torch.Generator().manual_seed(0)
    start_classes = (torch.arange(n_images) % n_classes)[
        torch.randperm(n_images, generator=generator)
    ]
    start_angles = torch.rand(n_images, generator=generator, dtype=torch.float64) * 360
    # chunk sizes are multiples of the batch size, so both runs form exactly the same batches
    chunks = [torch.arange(0, 256), torch.arange(256, 512), torch.arange(512, 600)]
    chunk_orders = [torch.randperm(len(c), generator=generator) for c in chunks]
    config = SearchConfig(psi_step=12, offset_range=2, offset_step=1, batch_size=32)

    def fresh_state():
        stats = ClassStats(n_classes, box_size, 2, pixels.freq_x, pixels.freq_y, device="cuda")
        stats.set_pixels(pixels.freq_x[:n_pixels], pixels.freq_y[:n_pixels])
        assignments, angles = start_classes.clone().cuda(), start_angles.clone().cuda()
        shifts = torch.zeros(n_images, 2, device="cuda")
        stats.rebuild(
            assignments,
            data["images_fft"][:, :n_pixels],
            data["ctfs"][:, :n_pixels],
            angles,
            shifts,
        )
        return stats, assignments, angles, shifts

    stats, assignments, angles, shifts = fresh_state()
    resident = HartiganSweep(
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
    )
    order = torch.cat([c[o] for c, o in zip(chunks, chunk_orders, strict=True)]).cuda()
    resident.sweep(order)

    stats_c, assignments_c, angles_c, shifts_c = fresh_state()
    rows = max(len(c) for c in chunks)
    chunked = HartiganSweep(
        torch.zeros(rows, n_pixels, dtype=torch.complex64, device="cuda"),
        torch.zeros(rows, n_pixels, device="cuda"),
        pixels,
        stats_c,
        assignments_c,
        angles_c,
        shifts_c,
        config,
        n_pixels,
        n_pixels,
        image_ids=torch.zeros(rows, dtype=torch.long, device="cuda"),
    )
    chunked.begin_sweep()
    for ids, local_order in zip(chunks, chunk_orders, strict=True):
        ids = ids.cuda()
        chunked.load_chunk(data["images_fft"][ids, :n_pixels], data["ctfs"][ids, :n_pixels], ids)
        chunked.sweep_rows(local_order.cuda())
    chunked.finish_sweep()

    assert torch.equal(resident.assignments, chunked.assignments)
    assert torch.allclose(resident.inplane_angles, chunked.inplane_angles)
    assert torch.allclose(resident.shifts, chunked.shifts)
    assert torch.allclose(stats.backprojected_images, stats_c.backprojected_images, atol=1e-8)


@pytest.fixture(scope="module")
def simulated_dataset(tmp_path_factory):
    out = tmp_path_factory.mktemp("sim")
    write_relion_dataset(out, n_classes=3, n_images=2500, box_size=32, snr=0.5, seed=3)
    return out


def driver_for(dataset, storage, particles_on_gpu="auto", **overrides):
    config = RunConfig(
        star=str(dataset / "particles.star"),
        project_dir=str(dataset),
        out_dir=str(dataset / storage),
        n_classes=3,
        iterations=6,
        half_set_resolution=False,
        particle_storage=storage,
        particles_on_gpu=particles_on_gpu,
        **overrides,
    )
    config.search.batch_size = 64
    return Driver(config)


@pytest.mark.parametrize("storage", ["cpu", "lazy"])
def test_streamed_rebuild_matches_resident(simulated_dataset, storage):
    resident = driver_for(simulated_dataset, "gpu")
    streamed = driver_for(simulated_dataset, storage, particles_on_gpu=BLOCK_SIZE)
    assert streamed.data.n_chunks == 3
    for driver in (resident, streamed):
        driver.initialise_state()
    streamed.assignments.copy_(resident.assignments)
    streamed.inplane_angles.copy_(resident.inplane_angles)
    n_pixels = resident.pixels.n_within(10)
    for driver in (resident, streamed):
        driver.class_stats.set_pixels(
            driver.pixels.freq_x[:n_pixels], driver.pixels.freq_y[:n_pixels]
        )
        driver._rebuild_class_stats(n_pixels)
    assert torch.allclose(
        resident.class_stats.backprojected_images,
        streamed.class_stats.backprojected_images,
        rtol=1e-5,
        atol=1e-6,
    )
    assert torch.equal(resident.class_stats.populations, streamed.class_stats.populations)


@pytest.mark.parametrize("storage", ["gpu", "cpu", "lazy"])
def test_streamed_runs_classify(simulated_dataset, storage):
    from sklearn.metrics import adjusted_rand_score

    driver = driver_for(
        simulated_dataset, storage, particles_on_gpu="auto" if storage == "gpu" else 800
    )
    driver.run()
    truth = pd.read_csv(simulated_dataset / "truth.csv").label.values
    ari = adjusted_rand_score(truth, driver.assignments.cpu().numpy())
    assert ari > 0.9, (storage, ari)


def test_choose_storage():
    device = torch.device("cuda")
    assert choose_storage(1000, 100, device)[0] == "gpu"  # tiny: resident
    storage, chunk, _ = choose_storage(100_000, 6000, device, particles_on_gpu=5000)
    assert storage in ("cpu", "lazy") and chunk == 5000
    assert choose_storage(100, 100, device, particles_on_gpu=5000)[:2] == ("gpu", 100)
