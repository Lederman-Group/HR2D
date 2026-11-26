r"""Convert another program's 2D classification result to a RELION-convention data.star file.

The output has rlnImageName, rlnClassNumber (1-based), rlnAnglePsi and rlnOriginX/YAngst, one
row per particle in the order of the particle STAR file, so it can be scored by
``scripts/kmeans_loss.py`` and compared by ``scripts/nmi_matrix.py``.

Conventions (``--program``):

* ``cryosparc`` (2D classification ``particles.cs``): psi_relion = degrees(alignments2D/pose),
  origin_A = alignments2D/shift * cryoSPARC's pixel size
* ``xmipp`` (AlignPCA2D ``classes_images.star``): psi_relion = -anglePsi,
  origin_A = R(anglePsi) @ (shiftX, shiftY) * pixel size
* ``relion`` (``run_itNNN_data.star``): copied

usage: python scripts/convert_results.py --particles PARTICLES.star --program cryosparc \
           --result J12_020_particles.cs --out cryosparc_data.star
"""

import argparse
import os
import re

import numpy as np
import pandas as pd
import starfile


def particle_key(image_name):
    """(image number, stack file name) for matching particles across programs.

    cryoSPARC prefixes imported stack names with a numeric id ("123_img_00000.mrcs",
    "005105688565776947660_batch_000000.mrc"); that prefix is dropped, and so is the extension
    (a ``.mrc`` stack may be linked as ``.mrcs``).
    """
    number, path = str(image_name).split("@")
    stack = os.path.splitext(os.path.basename(path))[0]
    if "_img_" in stack or re.match(r"\d{6,}_", stack):
        stack = stack.split("_", 1)[-1]
    return int(number), stack


def original_particle_key(image_name):
    """(image number, "folder/stack") for matching against rlnOriginalImageName.

    Used when a program ran on the original (not downsampled) per-micrograph stacks, whose file
    names repeat across folders ("MRC_1901/001_particles.mrcs", "MRC_1902/001_particles.mrcs").
    cryoSPARC's numeric import prefix on the folder ("0102..._MRC_1901") is dropped.
    """
    number, path = str(image_name).split("@")
    parts = path.split("/")
    folder = re.sub(r"^\d{6,}_", "", parts[-2]) if len(parts) > 1 else ""
    return int(number), f"{folder}/{os.path.splitext(parts[-1])[0]}"


def convert_cryosparc(path, n_particles, row_of_key, row_of_original_key=None):
    """Shifts are converted with cryoSPARC's own pixel size (alignments2D/psize_A), which differs
    from the dataset's when cryoSPARC ran on the original, not downsampled, particles."""
    result = np.load(path)
    names = [
        f"{int(index) + 1}@{stack.decode()}"
        for index, stack in zip(result["blob/idx"], result["blob/path"], strict=True)
    ]
    if all(particle_key(name) in row_of_key for name in names):
        rows = np.array([row_of_key[particle_key(name)] for name in names])
    elif row_of_original_key is not None:
        rows = np.array([row_of_original_key[original_particle_key(name)] for name in names])
    else:
        raise KeyError(
            f"{path}: particles not found in the dataset (no rlnOriginalImageName to try)"
        )
    pixel_size = result["alignments2D/psize_A"].astype(float)[:, None]
    classes, angle_psi, origins = (
        np.empty(n_particles, int),
        np.empty(n_particles),
        np.empty((n_particles, 2)),
    )
    classes[rows] = result["alignments2D/class"].astype(int)
    angle_psi[rows] = np.degrees(result["alignments2D/pose"].astype(float))
    origins[rows] = result["alignments2D/shift"].astype(float) * pixel_size
    return classes, angle_psi, origins


def convert_relion(path, n_particles, row_of_key):
    particles = starfile.read(path)["particles"]
    rows = np.array([row_of_key[particle_key(name)] for name in particles["rlnImageName"]])
    classes, angle_psi, origins = (
        np.zeros(n_particles, int),
        np.zeros(n_particles),
        np.zeros((n_particles, 2)),
    )
    classes[rows] = particles["rlnClassNumber"].values - 1
    angle_psi[rows] = particles["rlnAnglePsi"].values
    origins[rows] = particles[["rlnOriginXAngst", "rlnOriginYAngst"]].values
    if len(rows) != n_particles:
        print(f"  {n_particles - len(rows)} particles missing in {path}; left in class 1")
    return classes, angle_psi, origins


def convert_xmipp(path, n_particles, row_of_key, pixel_size):
    particles = starfile.read(path)
    rows = np.array([row_of_key[particle_key(name)] for name in particles["image"]])
    angle = np.radians(particles["anglePsi"].values.astype(float))
    shift_x = particles["shiftX"].values.astype(float) * pixel_size
    shift_y = particles["shiftY"].values.astype(float) * pixel_size
    classes, angle_psi, origins = (
        np.empty(n_particles, int),
        np.empty(n_particles),
        np.empty((n_particles, 2)),
    )
    classes[rows] = particles["ref"].values.astype(int) - 1
    angle_psi[rows] = -np.degrees(angle)
    origins[rows] = np.stack(
        [
            np.cos(angle) * shift_x - np.sin(angle) * shift_y,
            np.sin(angle) * shift_x + np.cos(angle) * shift_y,
        ],
        1,
    )
    return classes, angle_psi, origins


PROGRAMS = ("cryosparc", "relion", "xmipp")


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--particles", required=True, help="the particle STAR file the result refers to"
    )
    parser.add_argument("--program", required=True, choices=PROGRAMS)
    parser.add_argument("--result", required=True, help="the program's result file")
    parser.add_argument("--out", required=True, help="the data.star file to write")
    return parser.parse_args()


def main():
    args = parse_args()
    dataset = starfile.read(args.particles, always_dict=True)
    if "particles" in dataset:
        particles, optics = dataset["particles"], dataset["optics"]
    else:  # RELION 3.0: one table, optics values per particle
        from hr2d.io.star import optics_table_from_particles, read_particles

        particles = next(iter(dataset.values()))
        optics = optics_table_from_particles(read_particles(args.particles))
    pixel_size = float(optics["rlnImagePixelSize"].iloc[0])
    row_of_key = {particle_key(name): row for row, name in enumerate(particles["rlnImageName"])}
    row_of_original_key = (
        {
            original_particle_key(name): row
            for row, name in enumerate(particles["rlnOriginalImageName"])
        }
        if "rlnOriginalImageName" in particles
        else None
    )
    n_particles = len(particles)
    if args.program == "cryosparc":
        classes, angle_psi, origins = convert_cryosparc(
            args.result, n_particles, row_of_key, row_of_original_key
        )
    elif args.program == "relion":
        classes, angle_psi, origins = convert_relion(args.result, n_particles, row_of_key)
    else:
        classes, angle_psi, origins = convert_xmipp(
            args.result, n_particles, row_of_key, pixel_size
        )
    output = pd.DataFrame(
        {
            "rlnImageName": particles["rlnImageName"],
            "rlnClassNumber": classes + 1,
            "rlnAnglePsi": ((angle_psi + 180) % 360) - 180,
            "rlnOriginXAngst": origins[:, 0],
            "rlnOriginYAngst": origins[:, 1],
            "rlnOpticsGroup": 1,
        }
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    starfile.write({"optics": optics, "particles": output}, args.out, overwrite=True)
    print(f"{args.program}: {args.result} -> {args.out}  (classes {len(np.unique(classes))})")


if __name__ == "__main__":
    main()
