"""k-means loss of 2D classifications, every method scored by the same evaluator.

For each method (and iteration), take its class assignments and poses, rebuild the least-squares
class means from them (hr2d: bilinear interpolation on a 2x oversampled reference, means b / beta)
and evaluate

    loss = sum_i || x_i - CTF_i T_{s_i} R_{psi_i} mean_{class_i} ||^2

on the whitened images, over the Fourier pixels up to Nyquist (or ``--radius``). Only the
assignments and poses differ between methods: the data, preprocessing, CTFs and projector are the
same. Particles that do not fit on the GPU are streamed in chunks, as in ``hr2d run``.

Writes OUT_DIR/kmeans_loss.csv with columns method, iteration, loss_per_particle (the loss divided
by the number of particles; iteration 0 for a single final result). Lower is better.

usage: python scripts/kmeans_loss.py --data STAR --project DIR [--box 128] --iters 1,2,...,25
           --method NAME:RUN_DIR [--method NAME:FILE.star ...] --out OUT_DIR
       NAME:RUN_DIR scores RUN_DIR/run_itNNN_data.star for every iteration in --iters;
       NAME:FILE.star scores one final data.star (RELION conventions, see convert_results.py).
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import torch

from hr2d.data.stream import ParticleData, choose_storage
from hr2d.io.star import read_particles
from hr2d.model.class_stats import ClassStats
from hr2d.preprocess.pipeline import PreprocessConfig, Preprocessor
from hr2d.projector.reference import build_class_templates
from hr2d.score.search import ProjectionGeometry, score_poses

DEVICE = "cuda"
PADDING_FACTOR = 2
BLOCK_SIZE = 1024


def read_solution(path, image_names, pixel_size):
    """Assignments, in-plane angles, shifts (hr2d conventions) in ``image_names`` order."""
    table = read_particles(path)
    row_of = {name: row for row, name in enumerate(table.image_names)}
    rows = np.array([row_of[name] for name in image_names])
    assignments = table.class_number[rows] - 1
    inplane_angles = -table.angle_psi[rows]  # hr2d angle = -rlnAnglePsi
    origins = np.stack([table.origin_x_angstrom[rows], table.origin_y_angstrom[rows]], 1)
    shifts = -origins / pixel_size  # hr2d shift (pixels) = -rlnOrigin
    return assignments, inplane_angles, shifts


@torch.no_grad()
def kmeans_loss(data, pixels, box_size, assignments, inplane_angles, shifts, n_pixels) -> float:
    """Loss of one solution (summed over particles).

    ``data`` is a ``ParticleData``; with every particle on the GPU it yields a single chunk.
    One pass rebuilds the class means, a second scores every particle.
    """
    n_classes = int(assignments.max()) + 1
    stats = ClassStats(
        n_classes,
        box_size,
        PADDING_FACTOR,
        pixels.freq_x[:n_pixels],
        pixels.freq_y[:n_pixels],
        device=DEVICE,
    )
    assignments_t = torch.as_tensor(assignments, device=DEVICE)
    angles_t = torch.as_tensor(inplane_angles, device=DEVICE)
    shifts_t = torch.as_tensor(shifts, device=DEVICE, dtype=torch.float32)
    stats.reset()
    for chunk in data.chunks(n_pixels):
        for start in range(0, len(chunk.ids), BLOCK_SIZE):
            rows = slice(start, start + BLOCK_SIZE)
            ids = chunk.ids[rows]
            stats.accumulate(
                assignments_t[ids],
                chunk.images_fft[rows],
                chunk.ctfs[rows],
                angles_t[ids],
                shifts_t[ids],
            )
        del chunk  # only one chunk on the GPU at a time
    class_means, class_information = build_class_templates(
        stats.backprojected_images,
        stats.hessian_diagonal(),
        stats.grid_size,
    )
    unit_weights = torch.full_like(class_information, 1e30)  # Hartigan weight W = 1: plain residual
    geometry = ProjectionGeometry(
        pixels.freq_x, pixels.freq_y, box_size, PADDING_FACTOR, stats.grid_size
    )
    per_particle = np.empty(len(assignments))
    for chunk in data.chunks(n_pixels):
        for start in range(0, len(chunk.ids), BLOCK_SIZE):
            rows = slice(start, start + BLOCK_SIZE)
            ids = chunk.ids[rows]
            scores = score_poses(
                chunk.images_fft[rows],
                chunk.ctfs[rows],
                class_means,
                unit_weights,
                assignments_t[ids, None],
                angles_t[ids, None],
                shifts_t[ids, None, :],
                geometry,
            )[:, 0].double()
            # score_poses subtracts ||x||^2; add it back to get the residual
            residuals = scores + (chunk.images_fft[rows].abs() ** 2).double().sum(1)
            per_particle[ids.cpu().numpy()] = residuals.cpu().numpy()
        del chunk
    return float(per_particle.sum())


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", required=True, help="particle STAR file (the dataset)")
    parser.add_argument(
        "--project", required=True, help="directory the image paths are relative to"
    )
    parser.add_argument(
        "--method", action="append", required=True, help="NAME:RUN_DIR or NAME:FILE.star"
    )
    parser.add_argument(
        "--box", type=int, default=None, help="Fourier-crop the images to this box first"
    )
    parser.add_argument("--iters", default="25", help="iterations of NAME:RUN_DIR methods")
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--radius", type=float, default=None, help="Fourier radius (px); default Nyquist"
    )
    parser.add_argument(
        "--whiten", type=int, default=1, help="0: no whitening (noise-free simulated data)"
    )
    parser.add_argument(
        "--particles-on-gpu",
        default="auto",
        help="particles per GPU chunk; auto (default) streams only if they do not all fit",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    table = read_particles(args.data)
    config = PreprocessConfig(whiten=bool(args.whiten), downsample_box=args.box)
    preprocessor = Preprocessor(table, config, args.project, DEVICE)
    storage, chunk_size, reason = choose_storage(
        len(table),
        preprocessor.pixels.n_pixels,
        torch.device(DEVICE),
        particles_on_gpu=args.particles_on_gpu
        if args.particles_on_gpu == "auto"
        else int(args.particles_on_gpu),
    )
    print(f"particle data: {storage} ({reason})", flush=True)
    data = ParticleData(preprocessor, storage, chunk_size, DEVICE)
    pixels, box_size, pixel_size = (
        preprocessor.pixels,
        preprocessor.box_size,
        preprocessor.pixel_size,
    )
    n_pixels = pixels.n_within(args.radius or box_size / 2)
    image_names = table.image_names
    n_particles = len(image_names)
    iterations = [int(value) for value in args.iters.split(",")]

    rows = []
    for spec in args.method:
        name, location = spec.split(":", 1)
        if location.endswith(".star"):  # a single (final) result
            solutions = [(0, location)]
        else:
            solutions = [
                (it, os.path.join(location, f"run_it{it:03d}_data.star"))
                for it in iterations
                if os.path.exists(os.path.join(location, f"run_it{it:03d}_data.star"))
            ]
        for iteration, path in solutions:
            assignments, inplane_angles, shifts = read_solution(path, image_names, pixel_size)
            if (assignments < 0).any():  # minibatch schedule: not every particle is in a class yet
                print(f"{name:12s} it {iteration:3d}  skipped: particles in no class", flush=True)
                continue
            loss = kmeans_loss(
                data, pixels, box_size, assignments, inplane_angles, shifts, n_pixels
            )
            rows.append(
                {"method": name, "iteration": iteration, "loss_per_particle": loss / n_particles}
            )
            print(f"{name:12s} it {iteration:3d}  loss per particle {loss / n_particles:.4f}")

    pd.DataFrame(rows).to_csv(os.path.join(args.out, "kmeans_loss.csv"), index=False)


if __name__ == "__main__":
    main()
