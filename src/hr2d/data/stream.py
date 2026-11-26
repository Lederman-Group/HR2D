"""Particle data on the GPU: all at once, or streamed in chunks (no copies written to disk).

Three tiers (``RunConfig.particle_storage``; ``auto`` picks the first that fits, see
``choose_storage``):

* ``gpu``: every particle's whitened Fourier coefficients and CTF stay on the GPU (the original
  behaviour; ~12 bytes per Fourier pixel per particle).
* ``cpu``: the whitened coefficients are computed once and kept in host memory (8 bytes per
  pixel); chunks are copied to the GPU when needed and their CTFs recomputed from the STAR
  parameters.
* ``lazy``: nothing is kept; every pass reads each chunk from the original stacks and preprocesses
  it on the GPU again (as cryoDRGN / SOLVAR lazy datasets).

Chunks for a sweep follow cryoDRGN's ``DataShuffler``: the particle list is cut into contiguous
blocks (sequential reads), the blocks are visited in a random order, a chunk is a run of blocks, and
the particles inside a chunk are visited in a random order. Every particle is visited once per pass.
The next chunk is read from disk on a background thread while the current chunk is processed.
"""

from __future__ import annotations

import queue
import threading
from dataclasses import dataclass

import numpy as np
import psutil
import torch

BLOCK_SIZE = 1024  # particles per contiguous block (one sequential read)


@dataclass
class Chunk:
    ids: torch.Tensor  # (n,) global particle indices (long, on the device)
    images_fft: torch.Tensor  # (n, n_pixels) complex64 on the device
    ctfs: torch.Tensor  # (n, n_pixels) float32 on the device


def bytes_per_particle_on_gpu(n_pixels: int) -> int:
    return n_pixels * (8 + 4)  # complex64 image + float32 CTF


def host_memory_available() -> int:
    """Bytes of host memory this job may use: the SLURM allocation if set, else what is free."""
    import os

    available = psutil.virtual_memory().available
    for variable in ("SLURM_MEM_PER_NODE",):  # megabytes
        if os.environ.get(variable):
            available = min(available, int(os.environ[variable]) * 2**20)
    if os.environ.get("SLURM_MEM_PER_CPU") and os.environ.get("SLURM_CPUS_ON_NODE"):
        allocated = int(os.environ["SLURM_MEM_PER_CPU"]) * int(os.environ["SLURM_CPUS_ON_NODE"])
        available = min(available, allocated * 2**20)
    return available


def choose_storage(
    n_images: int,
    n_pixels: int,
    device,
    particles_on_gpu="auto",
    storage="auto",
    gpu_memory_fraction: float = 0.4,
    cpu_memory_fraction: float = 0.5,
) -> tuple[str, int, str]:
    """(storage tier, particles per GPU chunk, explanation for the log)."""
    per_particle = bytes_per_particle_on_gpu(n_pixels)
    if particles_on_gpu == "auto":
        if device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(device)
        else:  # CPU runs (tests): no limit
            free = per_particle * n_images / gpu_memory_fraction
        budget = gpu_memory_fraction * free
        fits = per_particle * n_images <= budget
        chunk = n_images if fits else max(1, int(budget // (2 * per_particle)))
        reason = (
            f"{gpu_memory_fraction:.0%} of {free / 2**30:.1f} GB free GPU memory = "
            f"{budget / 2**30:.1f} GB; {n_images} particles need "
            f"{per_particle * n_images / 2**30:.1f} GB"
        )
    else:
        chunk = min(int(particles_on_gpu), n_images)
        fits = chunk >= n_images
        reason = f"particles_on_gpu = {particles_on_gpu}"
    if storage == "auto":
        if fits:
            storage = "gpu"
        else:
            host_bytes = n_images * n_pixels * 8
            host_budget = cpu_memory_fraction * host_memory_available()
            storage = "cpu" if host_bytes <= host_budget else "lazy"
            reason += (
                f"; host copy would need {host_bytes / 2**30:.1f} GB of "
                f"{host_budget / 2**30:.1f} GB allowed"
            )
    if storage == "gpu":
        chunk = n_images
    return storage, chunk, reason


class ParticleData:
    """Whitened particle images and CTFs, resident on the GPU or streamed in chunks."""

    def __init__(self, preprocessor, storage: str, chunk_size: int, device):
        self.preprocessor = preprocessor
        self.storage = storage
        self.device = torch.device(device)
        self.n_images = len(preprocessor.table)
        self.n_pixels = preprocessor.pixels.n_pixels
        self.chunk_size = self.n_images if storage == "gpu" else max(1, int(chunk_size))
        preprocessor.estimate_whitening()  # fixed once, from the first pass over the data
        if storage == "gpu":
            self.images_fft, self.ctfs = preprocessor.run()
        elif storage == "cpu":
            # plain (pageable) host memory: PyTorch rounds pinned allocations up to a power of two,
            # which for a 77 GB array costs 128 GB
            self.host_images = torch.empty(self.n_images, self.n_pixels, dtype=torch.complex64)
            step = preprocessor.config.chunk_size
            for start in range(0, self.n_images, step):
                indices = np.arange(start, min(self.n_images, start + step))
                self.host_images[start : start + len(indices)] = preprocessor.process(indices).cpu()
        elif storage != "lazy":
            raise ValueError(f"particle_storage must be auto, gpu, cpu or lazy, got {storage!r}")

    @property
    def is_resident(self) -> bool:
        return self.storage == "gpu"

    @property
    def blocks_per_chunk(self) -> int:
        return max(1, self.chunk_size // BLOCK_SIZE)

    @property
    def max_chunk_rows(self) -> int:
        """Largest number of particles in one chunk (a chunk is a run of whole blocks)."""
        return min(self.n_images, self.blocks_per_chunk * BLOCK_SIZE)

    @property
    def n_chunks(self) -> int:
        n_blocks = -(-self.n_images // BLOCK_SIZE)
        return -(-n_blocks // self.blocks_per_chunk)

    # --- chunk order ----------------------------------------------------------------------

    def _chunk_index_sets(self, generator: torch.Generator | None) -> list[np.ndarray]:
        """Global indices of every chunk (sorted, for sequential reads) in visiting order."""
        n_blocks = -(-self.n_images // BLOCK_SIZE)
        block_order = (
            torch.randperm(n_blocks, generator=generator).numpy()
            if generator is not None
            else np.arange(n_blocks)
        )
        blocks_per_chunk = self.blocks_per_chunk
        chunks = []
        for start in range(0, n_blocks, blocks_per_chunk):
            blocks = block_order[start : start + blocks_per_chunk]
            indices = np.concatenate(
                [
                    np.arange(b * BLOCK_SIZE, min(self.n_images, (b + 1) * BLOCK_SIZE))
                    for b in blocks
                ]
            )
            chunks.append(np.sort(indices))
        return chunks

    # --- loading --------------------------------------------------------------------------

    def _host_part(self, indices: np.ndarray):
        """The CPU-side work for a chunk (thread-safe, no CUDA)."""
        if self.storage == "cpu":
            return self.host_images[torch.as_tensor(indices)]
        return self.preprocessor.read_raw(indices)

    def _device_part(self, indices: np.ndarray, host_part, n_pixels: int) -> Chunk:
        # images and CTFs are built in small steps so the temporaries stay small next to the chunk
        step = self.preprocessor.config.chunk_size
        if self.storage == "cpu":
            images_fft = host_part[:, :n_pixels].to(self.device)
        else:
            images_fft = torch.empty(
                len(indices), n_pixels, dtype=torch.complex64, device=self.device
            )
            for start in range(0, len(indices), step):
                rows = slice(start, start + step)
                images_fft[rows] = self.preprocessor.process(
                    indices[rows], raw_images=host_part[rows]
                )[:, :n_pixels]
        ctfs = torch.empty(len(indices), n_pixels, dtype=torch.float32, device=self.device)
        for start in range(0, len(indices), step):
            rows = slice(start, start + step)
            ctfs[rows] = self.preprocessor.whitened_ctfs(indices[rows])[:, :n_pixels]
        ids = torch.as_tensor(indices, dtype=torch.long, device=self.device)
        return Chunk(ids, images_fft, ctfs)

    def load(self, indices, n_pixels: int | None = None) -> Chunk:
        """One ``Chunk`` with the given particles (sorted), e.g. a minibatch."""
        indices = np.sort(np.asarray(indices))
        n_pixels = n_pixels or self.n_pixels
        if self.is_resident:
            ids = torch.as_tensor(indices, dtype=torch.long, device=self.device)
            return Chunk(ids, self.images_fft[ids, :n_pixels], self.ctfs[ids, :n_pixels])
        return self._device_part(indices, self._host_part(indices), n_pixels)

    def chunks(self, n_pixels: int | None = None, generator: torch.Generator | None = None):
        """Yield ``Chunk``s covering every particle once.

        Without a generator the chunks follow the storage order (rebuild passes); with one they
        follow the shuffled block order (sweeps). The next chunk is read on a background thread.
        """
        n_pixels = n_pixels or self.n_pixels
        if self.is_resident:
            ids = torch.arange(self.n_images, device=self.device)
            yield Chunk(ids, self.images_fft[:, :n_pixels], self.ctfs[:, :n_pixels])
            return
        index_sets = self._chunk_index_sets(generator)
        pending: queue.Queue = queue.Queue(maxsize=1)

        def reader():
            for indices in index_sets:
                pending.put((indices, self._host_part(indices)))
            pending.put(None)

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        while (item := pending.get()) is not None:
            indices, host_part = item
            yield self._device_part(indices, host_part, n_pixels)
        thread.join()
