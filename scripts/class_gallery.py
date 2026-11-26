"""cryoSPARC-style class galleries with half-set resolutions, for any 2D classification.

For each solution (a data.star with rlnClassNumber, rlnAnglePsi and rlnOrigin*), recompute the
hr2d least-squares class means at that solution's hard assignments and poses, split every class
into two fixed random halves, and report the resolution where the FRC of the two half means
drops below 0.5 (and 0.143). All methods go through the same data, preprocessing and means, so
RELION or Xmipp solutions are evaluated with hr2d's class model, not their own averages.

Writes, per method: OUT/NAME_classes.png, OUT/NAME_class_resolution.csv, OUT/NAME_frc.npy;
and OUT/summary.csv (particle-weighted median and best class resolution per method).

usage: python scripts/class_gallery.py --data STAR --project DIR --method NAME:DATA.star [...]
                                       --out OUT_DIR [--whiten 0] [--box 64]
                                       [--image_sign dark-on-light]
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import torch

from hr2d.analysis.gallery import plot_class_gallery
from hr2d.analysis.half_sets import half_set_resolution
from hr2d.io.star import read_particles
from hr2d.model.class_stats import ClassStats
from hr2d.preprocess.pipeline import PreprocessConfig, Preprocessor
from hr2d.projector.reference import (
    build_class_templates,
    class_images,
    real_space_mask,
    template_filter,
)

PADDING_FACTOR = 2
DEVICE = "cuda"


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
def full_class_images(
    images_fft,
    ctfs,
    pixels,
    box_size,
    assignments,
    angles,
    shifts,
    n_classes,
    mask_filter,
):
    """Class averages of all members, as real-space images ``(n_classes, box, box)``."""
    n_pixels = pixels.n_within(box_size / 2)
    stats = ClassStats(
        n_classes,
        box_size,
        PADDING_FACTOR,
        pixels.freq_x[:n_pixels],
        pixels.freq_y[:n_pixels],
        device=DEVICE,
    )
    for start in range(0, len(assignments), 2048):
        chunk = slice(start, start + 2048)
        stats.accumulate(
            assignments[chunk],
            images_fft[chunk, :n_pixels],
            ctfs[chunk, :n_pixels],
            angles[chunk],
            shifts[chunk],
        )
    class_means, _ = build_class_templates(
        stats.backprojected_images,
        stats.hessian_diagonal(),
        stats.grid_size,
        mask_filter,
    )
    images = class_images(class_means, pixels, PADDING_FACTOR, stats.grid_size, n_pixels)
    return images.cpu().numpy()


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", required=True, help="particle STAR file (the dataset)")
    parser.add_argument("--project", required=True, help="directory image paths are relative to")
    parser.add_argument("--method", action="append", required=True, help="name:data.star")
    parser.add_argument("--whiten", type=int, default=1, help="0: flat filter (clean hsp90)")
    parser.add_argument("--box", type=int, default=None, help="Fourier-crop images to this box")
    parser.add_argument(
        "--image_sign", default="light-on-dark", choices=["light-on-dark", "dark-on-light"]
    )
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    table = read_particles(args.data)
    preprocess_config = PreprocessConfig(
        whiten=bool(args.whiten), downsample_box=args.box, image_sign=args.image_sign
    )
    preprocessor = Preprocessor(table, preprocess_config, args.project, DEVICE)
    images_fft, ctfs = preprocessor.run()
    pixels, box_size, pixel_size = (
        preprocessor.pixels,
        preprocessor.box_size,
        preprocessor.pixel_size,
    )
    grid_size = PADDING_FACTOR * box_size
    box_mask = real_space_mask(grid_size, box_size / 2 - 1, 1.0, DEVICE)  # hr2d default ("box")
    mask_filter = template_filter(grid_size, DEVICE, mask=box_mask)

    summary_rows = []
    for spec in args.method:
        name, path = spec.split(":", 1)
        assignments, angles, shifts = read_solution(path, table.image_names, pixel_size)
        n_classes = int(assignments.max()) + 1
        assignments = torch.as_tensor(assignments, device=DEVICE)
        angles = torch.as_tensor(angles, device=DEVICE, dtype=torch.float64)
        shifts = torch.as_tensor(shifts, device=DEVICE, dtype=torch.float32)
        result = half_set_resolution(
            images_fft,
            ctfs,
            assignments,
            angles,
            shifts,
            n_classes,
            box_size,
            pixel_size,
            pixels,
            PADDING_FACTOR,
            real_space_filter=mask_filter,
        )
        images = full_class_images(
            images_fft,
            ctfs,
            pixels,
            box_size,
            assignments,
            angles,
            shifts,
            n_classes,
            mask_filter,
        )
        per_class = pd.DataFrame(
            {
                "class": np.arange(1, n_classes + 1),
                "particles": result.populations,
                "resolution_frc05": result.resolution_frc05,
                "resolution_frc0143": result.resolution_frc0143,
            }
        )
        per_class.to_csv(os.path.join(args.out, f"{name}_class_resolution.csv"), index=False)
        np.save(os.path.join(args.out, f"{name}_frc.npy"), result.frc.astype(np.float32))
        plot_class_gallery(
            images,
            result.populations,
            result.resolution_frc05,
            pixel_size,
            os.path.join(args.out, f"{name}_classes.png"),
            title=f"{name}  (resolution: half-set FRC 0.5, hr2d class means)",
        )
        valid = per_class[(per_class.particles > 0) & np.isfinite(per_class.resolution_frc05)]
        weights = valid.particles / valid.particles.sum()
        order = np.argsort(valid.resolution_frc05.values)
        cumulative = np.cumsum(weights.values[order])
        summary_rows.append(
            {
                "method": name,
                "nonempty_classes": int((per_class.particles > 0).sum()),
                "best_A": float(valid.resolution_frc05.min()),
                "median_class_A": float(valid.resolution_frc05.median()),
                "particle_weighted_median_A": float(
                    valid.resolution_frc05.values[order][np.searchsorted(cumulative, 0.5)]
                ),
            }
        )
        print(summary_rows[-1], flush=True)
    pd.DataFrame(summary_rows).to_csv(os.path.join(args.out, "summary.csv"), index=False)


if __name__ == "__main__":
    main()
