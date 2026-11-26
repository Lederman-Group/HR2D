"""Pairwise NMI between the class assignments of several 2D classifications of one dataset.

Each method is given as NAME:PATH, where PATH is a data.star with rlnImageName and rlnClassNumber
(an hr2d run_itNNN_data.star, or one written by scripts/convert_results.py), or an hr2d run
directory (its last run_itNNN_data.star is used). Particles are matched by rlnImageName; only
particles present in every solution are compared.

Writes OUT/nmi_matrix.csv and OUT/nmi_matrix.{png,pdf} (two decimals in every cell).

usage: python scripts/nmi_matrix.py --method NAME:PATH [...] --out OUT_DIR
       [--title TEXT | --no-title]
"""

from __future__ import annotations

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import starfile  # noqa: E402
from sklearn.metrics import normalized_mutual_info_score  # noqa: E402


def read_assignments(path: str) -> pd.Series:
    """Class number per particle, indexed by rlnImageName."""
    if os.path.isdir(path):
        path = sorted(glob.glob(os.path.join(path, "run_it*_data.star")))[-1]
    particles = starfile.read(path)
    if isinstance(particles, dict):
        particles = particles["particles"]
    return particles.set_index("rlnImageName")["rlnClassNumber"]


def nmi_matrix(assignments: dict[str, pd.Series]) -> pd.DataFrame:
    names = list(assignments)
    common = set.intersection(*(set(series.index) for series in assignments.values()))
    common = sorted(common)
    labels = {name: assignments[name].loc[common].values for name in names}
    matrix = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            value = normalized_mutual_info_score(labels[first], labels[second])
            matrix.loc[first, second] = matrix.loc[second, first] = value
    return matrix, len(common)


def plot_matrix(
    matrix: pd.DataFrame,
    n_particles: int,
    out_path: str,
    title: str | None,
    show_title: bool = True,
):
    n = len(matrix)
    figure, axis = plt.subplots(figsize=(1.0 * n + 2.2, 0.85 * n + 1.4))
    image = axis.imshow(matrix.values, cmap="Blues", vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            value = matrix.values[i, j]
            axis.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=10,
                color="white" if value > 0.6 else "#0b0b0b",
            )
    axis.set_xticks(range(n), matrix.columns, rotation=40, ha="right")
    axis.set_yticks(range(n), matrix.index)
    axis.tick_params(length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="NMI")
    if show_title:
        axis.set_title(
            f"{title + ': ' if title else ''}NMI between class assignments "
            f"({n_particles} particles)",
            fontsize=10,
        )
    figure.tight_layout()
    figure.savefig(out_path, dpi=130)
    figure.savefig(os.path.splitext(out_path)[0] + ".pdf")  # vector copy for the paper
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--method", action="append", required=True, help="NAME:PATH")
    parser.add_argument("--out", required=True)
    parser.add_argument("--title", default=None)
    parser.add_argument("--no-title", action="store_true", help="no title (paper figure)")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    assignments = {}
    for spec in args.method:
        name, path = spec.split(":", 1)
        assignments[name] = read_assignments(path)
    matrix, n_particles = nmi_matrix(assignments)
    matrix.round(4).to_csv(os.path.join(args.out, "nmi_matrix.csv"))
    plot_matrix(
        matrix,
        n_particles,
        os.path.join(args.out, "nmi_matrix.png"),
        args.title,
        show_title=not args.no_title,
    )
    print(matrix.round(2).to_string())


if __name__ == "__main__":
    main()
