"""Particle preprocessing: whitening, normalisation, soft window, Fourier pixel list.

Follows the paper (Sec. 6.3), except that images keep their size (the 2x padding is on
the reference grid instead):

1. optional Fourier-crop downsampling to ``downsample_box``;
2. noise power spectrum from the image corners (outside the inscribed disk), radially
   averaged -> whitening filter ``1 / sqrt(noise power)``;
3. per image: subtract the corner mean and (optionally) rescale so that the whitened
   corner noise has unit power;
4. soft circular window from ``window_inner`` to ``window_outer`` (fractions of the box
   radius) in real space;
5. ``images_fft = filter * pixel_list(rfft2(ifftshift(image)))`` and ``ctfs = filter * CTF``.

After this the noise has ``E |noise_j|^2 = 1`` on every listed Fourier pixel.

With ``image_padding = 2`` (the paper's approach), step 5 instead whitens the image on its own
grid, zero-pads it in real space to ``2 x box`` and Fourier-transforms the padded image; the
pixel list (``pixels``) and the CTFs then live on the padded Fourier grid
(``fft_box_size = image_padding * box_size``). Padding makes neighbouring Fourier
coefficients correlated, which the model ignores, as in the paper.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..fourier.ctf import ctf_on_list
from ..fourier.grids import PixelList
from ..io.mrc import read_images
from ..io.star import ParticleTable


@dataclass
class PreprocessConfig:
    downsample_box: int | None = None  # Fourier-crop the images to this box; None = keep
    window_inner: float = 0.85  # soft window starts at this fraction of the box radius
    window_outer: float = 0.99  # ... and reaches zero here
    whiten: bool = True  # False: flat filter (e.g. near-noiseless data); keeps unit noise scaling
    normalize: bool = True  # rescale each image so its corner noise has unit power
    max_images_for_noise: int = 5000  # images used to estimate the noise spectrum
    chunk_size: int = 2048  # images loaded at once
    image_padding: int = 1  # zero-pad the images by this factor before the FFT (paper: 2)
    # contrast of the particles in the raw images: "light-on-dark" (light particles on a dark
    # background, RELION's convention) or "dark-on-light" (inverted on loading, like RELION's
    # --invert_contrast), so that particles are always light inside hr2d
    image_sign: str = "light-on-dark"


def soft_disk(box_size: int, inner_radius: float, outer_radius: float, device) -> torch.Tensor:
    """Real-space disk with a raised-cosine edge from ``inner_radius`` to ``outer_radius`` (px)."""
    coords = torch.arange(box_size, device=device, dtype=torch.float32) - box_size // 2
    distance = torch.sqrt(coords[:, None] ** 2 + coords[None, :] ** 2)
    edge = 0.5 + 0.5 * torch.cos(
        np.pi * (distance - inner_radius) / max(outer_radius - inner_radius, 1e-6)
    )
    return torch.where(
        distance <= inner_radius,
        torch.ones_like(distance),
        torch.where(distance >= outer_radius, torch.zeros_like(distance), edge),
    )


def fourier_crop(images: torch.Tensor, new_box: int) -> torch.Tensor:
    """Downsample real ``(..., box, box)`` images to ``(..., new_box, new_box)`` (Fourier crop)."""
    box = images.shape[-1]
    if new_box == box:
        return images
    spectrum = torch.fft.fftshift(
        torch.fft.fft2(torch.fft.ifftshift(images, dim=(-2, -1))), dim=(-2, -1)
    )
    start = box // 2 - new_box // 2
    spectrum = spectrum[..., start : start + new_box, start : start + new_box]
    cropped = torch.fft.fftshift(
        torch.fft.ifft2(torch.fft.ifftshift(spectrum, dim=(-2, -1))), dim=(-2, -1)
    )
    return cropped.real * (new_box * new_box) / (box * box)


class Preprocessor:
    """Turns a particle table into whitened ``images_fft`` and ``ctfs`` on the GPU."""

    def __init__(
        self, table: ParticleTable, config: PreprocessConfig, project_dir=None, device="cuda"
    ):
        if config.image_sign not in ("light-on-dark", "dark-on-light"):
            raise ValueError(
                f"image_sign must be 'light-on-dark' or 'dark-on-light', got {config.image_sign!r}"
            )
        self.table = table
        self.config = config
        self.project_dir = project_dir
        self.device = torch.device(device)
        first_image = read_images(table.image_names, table.star_dir, project_dir, indices=[0])
        self.original_box_size = first_image.shape[-1]
        self.box_size = config.downsample_box or self.original_box_size
        self.pixel_size = float(table.pixel_size[0]) * self.original_box_size / self.box_size
        self.image_padding = config.image_padding
        self.fft_box_size = self.image_padding * self.box_size
        self.image_pixels = PixelList(self.box_size, self.device)  # unpadded image grid
        # the Fourier pixels the data is stored on (the padded grid if image_padding > 1)
        self.pixels = (
            self.image_pixels
            if self.image_padding == 1
            else PixelList(self.fft_box_size, self.device)
        )
        coords = (
            torch.arange(self.box_size, device=self.device, dtype=torch.float32)
            - self.box_size // 2
        )
        distance_sq = coords[:, None] ** 2 + coords[None, :] ** 2
        self.corner_mask = distance_sq > (self.box_size / 2) ** 2  # outside the inscribed disk
        self.window = soft_disk(
            self.box_size,
            config.window_inner * self.box_size / 2,
            config.window_outer * self.box_size / 2,
            self.device,
        )

    def read_raw(self, indices) -> np.ndarray:
        """The images as stored on disk, ``(len(indices), box, box)`` float32 (CPU only, no CUDA;
        safe to call from a prefetch thread)."""
        return read_images(
            self.table.image_names, self.table.star_dir, self.project_dir, indices=indices
        )

    def _load(self, indices, raw_images=None) -> torch.Tensor:
        images = self.read_raw(indices) if raw_images is None else raw_images
        images = torch.as_tensor(images, device=self.device)
        if self.config.image_sign == "dark-on-light":
            images = -images
        if self.box_size != self.original_box_size:
            images = fourier_crop(images, self.box_size)
        return images

    def _zero_pad(self, images: torch.Tensor) -> torch.Tensor:
        """Centre ``(..., box, box)`` images in ``(..., fft_box, fft_box)`` zeros."""
        padded = images.new_zeros(*images.shape[:-2], self.fft_box_size, self.fft_box_size)
        start = self.fft_box_size // 2 - self.box_size // 2
        padded[..., start : start + self.box_size, start : start + self.box_size] = images
        return padded

    def _corner_mean(self, images):
        n_corner = self.corner_mask.sum()
        return (images * self.corner_mask).sum((-2, -1), keepdim=True) / n_corner

    def estimate_whitening(self, rng=None) -> torch.Tensor:
        """Whitening filter on the unpadded pixel list (float32), from the corner noise."""
        n_images = len(self.table)
        rng = rng or np.random.default_rng(0)
        n_used = min(n_images, self.config.max_images_for_noise)
        selected = np.sort(rng.choice(n_images, size=n_used, replace=False))
        pixels = self.image_pixels
        noise_power = torch.zeros(pixels.n_pixels, dtype=torch.float64, device=self.device)
        corner_fraction = float(self.corner_mask.float().mean())
        for start in range(0, len(selected), self.config.chunk_size):
            images = self._load(selected[start : start + self.config.chunk_size])
            corners_fft = pixels.image_to_list(
                (images - self._corner_mean(images)) * self.corner_mask
            )
            noise_power += (corners_fft.abs() ** 2).sum(0).double()
        noise_power /= len(selected) * corner_fraction

        # radial average over integer Fourier shells
        shell = pixels.shell
        n_shells = int(shell.max()) + 1
        shell_sum = torch.zeros(n_shells, dtype=torch.float64, device=self.device).index_add_(
            0, shell, noise_power
        )
        shell_count = torch.zeros(n_shells, dtype=torch.float64, device=self.device).index_add_(
            0, shell, torch.ones_like(noise_power)
        )
        self.noise_power_radial = shell_sum / shell_count.clamp_min(1)

        self.unwindowed_filter = torch.rsqrt(self.noise_power_radial[shell].clamp_min(1e-30)).to(
            torch.float32
        )
        if not self.config.whiten:  # flat filter at the mean noise level
            self.unwindowed_filter = torch.full_like(
                self.unwindowed_filter, float(torch.rsqrt(noise_power.mean()))
            )
        # the window scales white-noise power by mean(window^2); undo it so the noise has unit power
        window_power = float((self.window**2).mean())
        self.whitening_filter = self.unwindowed_filter / window_power**0.5
        if self.image_padding == 1:
            self.ctf_filter = self.whitening_filter
        else:  # the same radial filter, read at the padded grid's frequencies
            # shell 0 holds no pixels (DC is excluded), so frequencies below 1 use shell 1
            padded_shell = torch.round(self.pixels.radius / self.image_padding).long()
            padded_shell = padded_shell.clamp(1, n_shells - 1)
            radial_filter = torch.rsqrt(self.noise_power_radial.clamp_min(1e-30))
            if not self.config.whiten:
                radial_filter = torch.full_like(
                    radial_filter, float(torch.rsqrt(noise_power.mean()))
                )
            self.ctf_filter = (radial_filter[padded_shell] / window_power**0.5).to(torch.float32)
        return self.whitening_filter

    def ctfs_for(self, indices) -> torch.Tensor:
        """Unwhitened CTFs ``(len(indices), n_pixels)`` of the given particles."""
        table = self.table
        return ctf_on_list(
            self.pixels.freq_x,
            self.pixels.freq_y,
            self.fft_box_size,
            self.pixel_size,
            table.voltage[indices],
            table.spherical_aberration[indices],
            table.amplitude_contrast[indices],
            table.defocus_u[indices],
            table.defocus_v[indices],
            table.defocus_angle[indices],
            table.phase_shift[indices],
            table.bfactor[indices],
            table.ctf_scale[indices],
        )

    def process(self, indices, raw_images=None) -> torch.Tensor:
        """Whitened Fourier coefficients ``(len(indices), n_pixels)`` complex64 on the device.

        ``raw_images`` are the images already read with ``read_raw`` (e.g. by a prefetch thread).
        """
        if not hasattr(self, "whitening_filter"):
            self.estimate_whitening()
        corner_fraction = float(self.corner_mask.float().mean())
        images = self._load(indices, raw_images)
        images = images - self._corner_mean(images)
        if self.config.normalize:
            # whitened corner-noise power of each image, relative to its expected value 1
            corners_fft = (
                self.image_pixels.image_to_list(images * self.corner_mask) * self.unwindowed_filter
            )
            noise_level = torch.sqrt(
                (corners_fft.abs() ** 2).mean(1, keepdim=True) / corner_fraction
            )
            images = images / noise_level[..., None]
        whitened = self.image_pixels.image_to_list(images * self.window) * self.whitening_filter
        if self.image_padding > 1:
            whitened = self.pixels.image_to_list(
                self._zero_pad(self.image_pixels.list_to_image(whitened))
            )
        return whitened

    def whitened_ctfs(self, indices) -> torch.Tensor:
        """Whitened CTFs ``(len(indices), n_pixels)`` float32, computed from the STAR parameters."""
        if not hasattr(self, "whitening_filter"):
            self.estimate_whitening()
        return self.ctfs_for(indices) * self.ctf_filter

    def run(self, keep_on_gpu: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """Whitened ``images_fft`` ``(n_images, n_pixels)`` complex64 and ``ctfs`` float32."""
        if not hasattr(self, "whitening_filter"):
            self.estimate_whitening()
        n_images, n_pixels = len(self.table), self.pixels.n_pixels
        output_device = self.device if keep_on_gpu else torch.device("cpu")
        images_fft = torch.empty(n_images, n_pixels, dtype=torch.complex64, device=output_device)
        ctfs = torch.empty(n_images, n_pixels, dtype=torch.float32, device=output_device)
        for start in range(0, n_images, self.config.chunk_size):
            indices = np.arange(start, min(n_images, start + self.config.chunk_size))
            images_fft[indices] = self.process(indices).to(output_device)
            ctfs[indices] = self.whitened_ctfs(indices).to(output_device)
        return images_fft, ctfs
