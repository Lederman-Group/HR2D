"""Reading particle images from MRC stacks, and writing stacks."""

from __future__ import annotations

import os
from collections import defaultdict

import mrcfile
import numpy as np


def _find_stack(stack_path: str, star_dir: str, project_dir: str | None) -> str:
    """Locate a stack named in a STAR file (RELION paths are relative to the project directory)."""
    if os.path.isabs(stack_path) and os.path.exists(stack_path):
        return stack_path
    for base_dir in (project_dir, star_dir, os.getcwd()):
        if base_dir is not None and os.path.exists(os.path.join(base_dir, stack_path)):
            return os.path.join(base_dir, stack_path)
    directory = star_dir  # walk up from the STAR file's directory
    for _ in range(6):
        if os.path.exists(os.path.join(directory, stack_path)):
            return os.path.join(directory, stack_path)
        directory = os.path.dirname(directory)
    raise FileNotFoundError(f"cannot locate stack {stack_path!r} (star dir {star_dir})")


def read_images(
    image_names, star_dir: str, project_dir: str | None = None, indices=None
) -> np.ndarray:
    """Read ``"NNNNNN@stack.mrcs"`` images into a float32 array ``(n, box, box)``."""
    image_names = np.asarray(image_names)
    if indices is None:
        indices = np.arange(len(image_names))
    # group the requested images by stack file: stack -> [(output row, index in stack)]
    requests_by_stack: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for output_row, particle in enumerate(indices):
        number, stack = image_names[particle].split("@", 1)
        requests_by_stack[stack].append((output_row, int(number) - 1))
    images = None
    for stack, requests in requests_by_stack.items():
        with mrcfile.mmap(
            _find_stack(stack, star_dir, project_dir), mode="r", permissive=True
        ) as mrc:
            data = mrc.data if mrc.data.ndim == 3 else mrc.data[None]
            if images is None:
                images = np.empty((len(indices),) + data.shape[1:], dtype=np.float32)
            output_rows = np.array([row for row, _ in requests])
            stack_indices = np.array([index for _, index in requests])
            images[output_rows] = data[stack_indices]
    return images


def write_stack(path: str, images: np.ndarray, pixel_size: float) -> None:
    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(np.ascontiguousarray(images, dtype=np.float32))
        mrc.voxel_size = pixel_size
        mrc.header.ispg = 0  # image stack
