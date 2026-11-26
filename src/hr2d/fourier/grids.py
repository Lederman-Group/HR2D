"""The radius-sorted list of Fourier pixels that every image is stored on.

Images are kept in Fourier space as ``rfft2(ifftshift(image))``: the real-space
origin is moved to the box centre first, so the Fourier coefficients are smooth
and can be interpolated.

Only half of the Fourier plane is stored. The kept pixels are those with
``freq_x > 0``, or ``freq_x == 0`` and ``freq_y > 0``; the DC term is dropped and
only frequencies inside the circle ``|k| < box_size / 2`` are kept. Each stored
pixel stands for itself and its Friedel mirror ``-k``, so every objective in this
package is a sum over this list (Parseval's factor 2 is dropped).

The list is sorted by radius ``|k|``. Restricting the data to a resolution radius
is therefore just a prefix: ``images_fft[:, :pixels.n_within(radius)]``.
"""

from __future__ import annotations

import numpy as np
import torch


class PixelList:
    """Half-plane Fourier pixels of a ``box_size x box_size`` image, sorted by radius.

    Attributes (torch tensors on ``device``, length ``n_pixels``):
        freq_x, freq_y: integer Fourier indices of each pixel (cycles per box).
        radius: ``sqrt(freq_x**2 + freq_y**2)``.
        shell: ``radius`` rounded to the nearest integer (Fourier shell index).
        flat_index: position of each pixel in a flattened ``(box, box // 2 + 1)`` rfft array.
    """

    def __init__(self, box_size: int, device="cpu"):
        if box_size % 2:
            raise ValueError("box size must be even")
        self.box_size = box_size
        freq_y_axis = np.fft.fftfreq(box_size, d=1.0 / box_size).astype(np.int64)
        freq_x_axis = np.arange(box_size // 2 + 1, dtype=np.int64)
        freq_y, freq_x = np.meshgrid(freq_y_axis, freq_x_axis, indexing="ij")  # rfft2 layout
        radius = np.sqrt(freq_x**2 + freq_y**2)
        in_half_plane = (freq_x > 0) | ((freq_x == 0) & (freq_y > 0))
        keep = in_half_plane & (radius < box_size / 2)
        flat_index = np.flatnonzero(keep.ravel())
        # sort by radius, ties broken by angle so the order is deterministic
        angle = np.arctan2(freq_y.ravel()[flat_index], freq_x.ravel()[flat_index])
        order = np.lexsort((angle, radius.ravel()[flat_index]))
        flat_index = flat_index[order]

        self.flat_index_np = flat_index
        self.freq_x_np = freq_x.ravel()[flat_index]
        self.freq_y_np = freq_y.ravel()[flat_index]
        self.radius_np = radius.ravel()[flat_index]
        self.n_pixels = len(flat_index)
        self.to(device)

    def to(self, device) -> PixelList:
        self.device = torch.device(device)
        self.flat_index = torch.as_tensor(self.flat_index_np, device=self.device)
        self.freq_x = torch.as_tensor(self.freq_x_np, dtype=torch.float32, device=self.device)
        self.freq_y = torch.as_tensor(self.freq_y_np, dtype=torch.float32, device=self.device)
        self.radius = torch.as_tensor(self.radius_np, dtype=torch.float32, device=self.device)
        self.shell = torch.as_tensor(np.round(self.radius_np).astype(np.int64), device=self.device)
        return self

    def n_within(self, radius: float) -> int:
        """Number of listed pixels with ``|k| < radius`` (always a prefix of the list)."""
        return int(np.searchsorted(self.radius_np, radius, side="left"))

    # --- conversions between the pixel list and images ------------------------------------

    def from_rfft(self, rfft_array: torch.Tensor) -> torch.Tensor:
        """``(..., box, box // 2 + 1)`` rfft array -> ``(..., n_pixels)`` pixel list."""
        flat = rfft_array.reshape(*rfft_array.shape[:-2], -1)
        return flat[..., self.flat_index]

    def to_rfft(self, values: torch.Tensor) -> torch.Tensor:
        """``(..., n)`` values on the first ``n`` listed pixels -> rfft array.

        Unlisted pixels are zero; the ``freq_x == 0`` column is completed with the
        Friedel mirror so that ``irfft2`` gives a real image.
        """
        box = self.box_size
        n_values = values.shape[-1]
        out = torch.zeros(
            *values.shape[:-1], box * (box // 2 + 1), dtype=values.dtype, device=values.device
        )
        out[..., self.flat_index[:n_values]] = values
        out = out.reshape(*values.shape[:-1], box, box // 2 + 1)
        zero_column = out[..., :, 0]
        positive_rows = torch.arange(1, box // 2, device=values.device)
        mirror = zero_column[..., positive_rows]
        zero_column[..., box - positive_rows] = (
            torch.conj(mirror) if values.is_complex() else mirror
        )
        return out

    def image_to_list(self, image: torch.Tensor) -> torch.Tensor:
        """Real-space ``(..., box, box)`` image (centre at ``box // 2``) -> pixel list."""
        rfft_array = torch.fft.rfft2(torch.fft.ifftshift(image, dim=(-2, -1)))
        return self.from_rfft(rfft_array)

    def list_to_image(self, values: torch.Tensor) -> torch.Tensor:
        """Pixel list (any prefix) -> real-space ``(..., box, box)`` image."""
        rfft_array = self.to_rfft(values)
        image = torch.fft.irfft2(rfft_array, s=(self.box_size, self.box_size))
        return torch.fft.fftshift(image, dim=(-2, -1))
