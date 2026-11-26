"""Fourier-crop a RELION particle set to a smaller box and write one normalised stack + STAR file.

Background normalisation follows ``relion_preprocess --norm``: the pixels outside a circle of
radius ``background_fraction * box / 2`` get mean 0 and standard deviation 1.
``--invert_contrast`` multiplies the images by -1 (dark particles -> light, as
``relion_preprocess --invert_contrast``).

Writes OUT_DIR/particles_NEW_BOX.mrcs and OUT_DIR/particles_NEW_BOX.star.

usage: python scripts/downsample_stack.py --particles IN.star --project_dir DIR --out_dir DIR
           --box NEW_BOX [--strip_poses] [--invert_contrast] [--background_fraction 0.75]
"""

import argparse
import os

import mrcfile
import numpy as np
import starfile
import torch

from hr2d.io.mrc import read_images
from hr2d.io.star import optics_table_from_particles, read_particles
from hr2d.preprocess.pipeline import fourier_crop

POSE_COLUMNS = [
    "rlnAnglePsi",
    "rlnAngleRot",
    "rlnAngleTilt",
    "rlnOriginXAngst",
    "rlnOriginYAngst",
    "rlnClassNumber",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--particles", required=True, help="the particle STAR file to crop")
    parser.add_argument(
        "--project_dir", required=True, help="directory the image paths are relative to"
    )
    parser.add_argument("--out_dir", required=True, help="where the new stack and STAR file go")
    parser.add_argument("--box", type=int, required=True, help="the new box size (pixels)")
    parser.add_argument("--background_fraction", type=float, default=0.75)
    parser.add_argument("--chunk_size", type=int, default=2000, help="images cropped at once")
    parser.add_argument(
        "--strip_poses",
        action="store_true",
        help="drop angle/origin/class columns (e.g. simulated ground truth)",
    )
    parser.add_argument(
        "--invert_contrast",
        action="store_true",
        help="multiply the images by -1 (dark particles on a light background -> light on dark)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    table = read_particles(args.particles)
    n_particles = len(table)
    original_box = read_images(
        table.image_names, table.star_dir, args.project_dir, indices=[0]
    ).shape[-1]
    new_box = args.box
    pixel_size = float(table.pixel_size[0]) * original_box / new_box
    stack_name = f"particles_{new_box}.mrcs"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    coords = torch.arange(new_box, device=device, dtype=torch.float32) - new_box // 2
    background = (coords[:, None] ** 2 + coords[None, :] ** 2) > (
        args.background_fraction * new_box / 2
    ) ** 2

    stack_path = os.path.join(args.out_dir, stack_name)
    with mrcfile.new_mmap(
        stack_path, shape=(n_particles, new_box, new_box), mrc_mode=2, overwrite=True
    ) as mrc:
        for start in range(0, n_particles, args.chunk_size):
            indices = np.arange(start, min(n_particles, start + args.chunk_size))
            images = read_images(
                table.image_names, table.star_dir, args.project_dir, indices=indices
            )
            images = fourier_crop(torch.as_tensor(images, device=device), new_box)
            background_pixels = images[:, background]
            mean = background_pixels.mean(1)[:, None, None]
            std = background_pixels.std(1)[:, None, None]
            images = (images - mean) / std
            if args.invert_contrast:
                images = -images
            mrc.data[start : start + len(indices)] = images.cpu().numpy()
            print(f"{start + len(indices)}/{n_particles}", flush=True)
        mrc.voxel_size = pixel_size

    particles = table.particles_df.copy()
    particles["rlnImageName"] = [f"{i + 1:06d}@{stack_name}" for i in range(n_particles)]
    particles["rlnOriginalImageName"] = table.image_names
    dropped = ["rlnMagnification", "rlnDetectorPixelSize", "rlnOriginX", "rlnOriginY"]
    if args.strip_poses:
        dropped += POSE_COLUMNS
    particles = particles.drop(
        columns=[column for column in dropped if column in particles.columns]
    )
    if "rlnOpticsGroup" not in particles.columns:
        particles["rlnOpticsGroup"] = 1
    optics = (
        table.optics_df.copy()
        if table.optics_df is not None
        else optics_table_from_particles(table)
    )
    optics["rlnImagePixelSize"] = pixel_size
    optics["rlnImageSize"] = new_box
    if "rlnImageDimensionality" not in optics.columns:
        optics["rlnImageDimensionality"] = 2
    if "rlnOpticsGroupName" not in optics.columns:
        optics.insert(
            0, "rlnOpticsGroupName", [f"opticsGroup{group}" for group in optics["rlnOpticsGroup"]]
        )
    star_path = os.path.join(args.out_dir, f"particles_{new_box}.star")
    starfile.write({"optics": optics, "particles": particles}, star_path, overwrite=True)
    print(f"wrote {n_particles} particles, box {new_box}, pixel size {pixel_size:.4f}")


if __name__ == "__main__":
    main()
