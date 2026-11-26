"""CryoSPARC-style class gallery: classes sorted by size, with particle count, resolution and a
scale bar."""

from __future__ import annotations

import math

import numpy as np

TEXT_COLOR = "#4cff4c"


def nice_length(maximum: float) -> float:
    """Largest of 1, 2, 2.5, 5 x 10^n that is at most ``maximum``."""
    exponent = 10 ** math.floor(math.log10(maximum))
    for step in (5, 2.5, 2, 1):
        if step * exponent <= maximum:
            return step * exponent
    return exponent


def plot_class_gallery(
    images: np.ndarray,
    populations: np.ndarray,
    resolutions: np.ndarray,
    pixel_size: float,
    out_path: str,
    n_columns: int = 10,
    title: str | None = None,
    include_empty: bool = False,
    tile_inches: float = 1.3,
):
    """Save a grid of class averages, largest class first.

    Each tile shows the member count (top), the half-set FRC=0.5 resolution (bottom) and the
    class number (bottom right); the first tile of every row has a scale bar.

    Args:
        images: ``(n_classes, box, box)`` real-space class averages.
        populations: ``(n_classes,)`` member counts.
        resolutions: ``(n_classes,)`` Å (NaN shown as "-").
        pixel_size: Å per pixel of ``images``.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = np.argsort(-populations, kind="stable")
    if not include_empty:
        order = order[populations[order] > 0]
    n_rows = max(1, math.ceil(len(order) / n_columns))
    box_size = images.shape[-1]
    bar_angstrom = nice_length(0.35 * box_size * pixel_size)
    bar_pixels = bar_angstrom / pixel_size

    figure, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(n_columns * tile_inches, n_rows * tile_inches + (0.3 if title else 0)),
        facecolor="black",
        squeeze=False,
    )
    for axis in axes.ravel():
        axis.set_facecolor("black")
        axis.axis("off")
    for position, k in enumerate(order):
        axis = axes.ravel()[position]
        image = images[k]
        low, high = np.percentile(image, [0.5, 99.5])
        axis.imshow(image, cmap="gray", vmin=low, vmax=high if high > low else low + 1)
        resolution = resolutions[k]
        resolution_text = f"{resolution:.1f} Å" if np.isfinite(resolution) else "- Å"
        text = {"color": TEXT_COLOR, "fontsize": 6.5, "ha": "center", "transform": axis.transAxes}
        axis.text(0.5, 0.92, f"{int(populations[k])} ptcls", va="top", **text)
        axis.text(0.5, 0.05, resolution_text, va="bottom", **text)
        axis.text(
            0.97,
            0.05,
            f"#{k + 1}",
            color="#aaaaaa",
            fontsize=5,
            ha="right",
            va="bottom",
            transform=axis.transAxes,
        )
        if position % n_columns == 0:
            x = 0.1 * box_size
            y_bottom = 0.5 * box_size + bar_pixels / 2
            axis.plot([x, x], [y_bottom, y_bottom - bar_pixels], color="white", lw=1.5)
            axis.text(
                x - 0.04 * box_size,
                0.5 * box_size,
                f"{bar_angstrom:g} Å",
                color="white",
                fontsize=6,
                rotation=90,
                ha="right",
                va="center",
            )
    if title:
        figure.suptitle(title, color="white", fontsize=9)
    figure.subplots_adjust(
        left=0.005,
        right=0.995,
        bottom=0.005,
        top=0.995 if not title else 1 - 0.3 / (n_rows * tile_inches + 0.3),
        wspace=0.03,
        hspace=0.03,
    )
    figure.savefig(out_path, dpi=150, facecolor="black")
    plt.close(figure)
