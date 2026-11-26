"""Synthetic 2D-classification data for tests.

Real-space rotation and shift, RELION CTF, white noise.
"""

from __future__ import annotations

import os

import numpy as np
import torch
from scipy import ndimage

from .fourier.ctf import ctf_on_list
from .fourier.grids import PixelList
from .fourier.shift import phase_ramp


def random_class_images(
    n_classes: int,
    box_size: int,
    rng: np.random.Generator,
    radius_fraction: float = 0.3,
    n_blobs: int = 6,
) -> np.ndarray:
    """``n_classes`` random images made of Gaussian blobs inside a disk, each with unit std."""
    row, col = np.mgrid[:box_size, :box_size] - box_size // 2
    images = np.zeros((n_classes, box_size, box_size), np.float32)
    max_radius = radius_fraction * box_size
    for k in range(n_classes):
        for _ in range(n_blobs):
            radius = max_radius * np.sqrt(rng.uniform(0, 0.8))
            angle = rng.uniform(0, 2 * np.pi)
            centre_x, centre_y = radius * np.cos(angle), radius * np.sin(angle)
            width = rng.uniform(0.06, 0.18) * box_size
            amplitude = rng.uniform(0.5, 1.5)
            images[k] += amplitude * np.exp(
                -((col - centre_x) ** 2 + (row - centre_y) ** 2) / (2 * width**2)
            )
        images[k] *= np.sqrt(col**2 + row**2) < 0.45 * box_size
        images[k] /= images[k].std()
    return images


def simulate(
    n_classes=4,
    box_size=32,
    n_images=400,
    snr=0.1,
    pixel_size=3.0,
    max_shift=2.0,
    seed=0,
    device="cuda",
    class_weights=None,
    apply_ctf=True,
) -> dict:
    """Whitened synthetic data on the pixel list, with the truth.

    Image model in real space: ``image = CTF * shift_s(rotate_psi(class)) + white noise``, where
    ``rotate_psi`` turns the content counter-clockwise by ``psi`` in the (x = column, y = row) axes.

    Returns:
        dict with ``images_fft``, ``ctfs`` (whitened, ``(n_images, n_pixels)``), ``pixels``,
        ``labels``, ``inplane_angles``, ``shifts`` (truth), ``class_images`` and ``noise_sigma``.
    """
    rng = np.random.default_rng(seed)
    class_imgs = random_class_images(n_classes, box_size, rng)
    weights = np.ones(n_classes) if class_weights is None else np.asarray(class_weights, float)
    labels = rng.choice(n_classes, size=n_images, p=weights / weights.sum())
    inplane_angles = rng.uniform(0, 360, size=n_images)
    shifts = rng.uniform(-max_shift, max_shift, size=(n_images, 2)).astype(np.float32)
    rotated = np.empty((n_images, box_size, box_size), np.float32)
    for i in range(n_images):
        # ndimage.rotate turns counter-clockwise for y pointing up; our y is the row index
        rotated[i] = ndimage.rotate(
            class_imgs[labels[i]],
            -inplane_angles[i],
            axes=(0, 1),
            reshape=False,
            order=3,
            mode="constant",
        )
    pixels = PixelList(box_size, device)
    clean = pixels.image_to_list(torch.as_tensor(rotated, device=device))
    clean = clean * phase_ramp(
        pixels.freq_x, pixels.freq_y, torch.as_tensor(shifts, device=device), box_size
    )
    if apply_ctf:
        defocus_u = rng.uniform(8000, 25000, size=n_images)
        defocus_v = defocus_u - rng.uniform(0, 1000, size=n_images)
        defocus_angle = rng.uniform(-90, 90, size=n_images)
        ctfs = ctf_on_list(
            pixels.freq_x,
            pixels.freq_y,
            box_size,
            pixel_size,
            300.0,
            2.7,
            0.1,
            defocus_u,
            defocus_v,
            defocus_angle,
        )
    else:
        ctfs = torch.ones(n_images, pixels.n_pixels, device=device)
    clean = clean * ctfs
    signal_variance = float((clean.abs() ** 2).mean()) / box_size**2  # per real-space pixel
    noise_sigma = np.sqrt(signal_variance / snr)
    generator = torch.Generator(device=device).manual_seed(seed)
    noise_real = torch.randn(n_images, pixels.n_pixels, generator=generator, device=device)
    noise_imag = torch.randn(n_images, pixels.n_pixels, generator=generator, device=device)
    noise = (noise_real + 1j * noise_imag) / np.sqrt(2)
    # the unnormalised DFT of white noise (variance sigma^2) has variance box^2 sigma^2
    whitening = box_size * noise_sigma
    return {
        "images_fft": (clean / whitening + noise).to(torch.complex64),
        "ctfs": (ctfs / whitening).to(torch.float32),
        "pixels": pixels,
        "labels": labels,
        "inplane_angles": inplane_angles,
        "shifts": shifts,
        "class_images": class_imgs,
        "noise_sigma": noise_sigma,
    }


def write_relion_dataset(
    out,
    n_classes=10,
    n_images=2000,
    box_size=64,
    pixel_size=3.0,
    snr=0.05,
    max_shift=3.0,
    defocus_min=8000.0,
    defocus_max=25000.0,
    seed=0,
):
    """Write a RELION dataset (particles.star + particles.mrcs) with its ground truth, for tests.

    Also writes truth.csv (label, psi_hr2d, shift_x, shift_y in hr2d conventions) and
    true_classes.mrcs.
    """
    import pandas as pd
    import starfile

    from .io.mrc import write_stack

    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    class_imgs = random_class_images(n_classes, box_size, rng)
    weights = np.ones(n_classes)
    labels = rng.choice(n_classes, size=n_images, p=weights / weights.sum())
    inplane_angles = rng.uniform(0, 360, n_images)
    shifts = rng.uniform(-max_shift, max_shift, size=(n_images, 2))
    defocus_u = rng.uniform(defocus_min, defocus_max, n_images)
    defocus_v = defocus_u - rng.uniform(0, 500, n_images)
    defocus_angle = rng.uniform(-90, 90, n_images)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pixels = PixelList(box_size, device)
    particles = np.empty((n_images, box_size, box_size), np.float32)
    clean_variances = []
    for start in range(0, n_images, 1024):
        stop = min(n_images, start + 1024)
        # counter-clockwise by +psi in (x = column, y = row) axes, as in simulate()
        rotated = np.stack(
            [
                ndimage.rotate(
                    class_imgs[labels[i]],
                    -inplane_angles[i],
                    axes=(0, 1),
                    reshape=False,
                    order=3,
                    mode="constant",
                )
                for i in range(start, stop)
            ]
        )
        values = pixels.image_to_list(torch.as_tensor(rotated, device=device))
        batch_shifts = torch.as_tensor(shifts[start:stop], device=device, dtype=torch.float32)
        values = values * phase_ramp(pixels.freq_x, pixels.freq_y, batch_shifts, box_size)
        values = values * ctf_on_list(
            pixels.freq_x,
            pixels.freq_y,
            box_size,
            pixel_size,
            300.0,
            2.7,
            0.1,
            defocus_u[start:stop],
            defocus_v[start:stop],
            defocus_angle[start:stop],
        )
        particles[start:stop] = pixels.list_to_image(values).cpu().numpy()
        clean_variances.append(particles[start:stop].var(axis=(1, 2)).mean())
    noise_sigma = np.sqrt(np.mean(clean_variances) / snr)
    particles += rng.normal(0, noise_sigma, size=particles.shape).astype(np.float32)
    write_stack(os.path.join(out, "particles.mrcs"), particles, pixel_size)

    particle_table = pd.DataFrame(
        {
            "rlnImageName": [f"{i + 1:06d}@particles.mrcs" for i in range(n_images)],
            "rlnDefocusU": defocus_u,
            "rlnDefocusV": defocus_v,
            "rlnDefocusAngle": defocus_angle,
            "rlnPhaseShift": 0.0,
            "rlnCtfBfactor": 0.0,
            "rlnCtfScalefactor": 1.0,
            "rlnOpticsGroup": 1,
        }
    )
    optics_table = pd.DataFrame(
        {
            "rlnOpticsGroupName": ["opticsGroup1"],
            "rlnOpticsGroup": [1],
            "rlnVoltage": [300.0],
            "rlnSphericalAberration": [2.7],
            "rlnAmplitudeContrast": [0.1],
            "rlnImagePixelSize": [pixel_size],
            "rlnImageSize": [box_size],
            "rlnImageDimensionality": [2],
        }
    )
    starfile.write(
        {"optics": optics_table, "particles": particle_table},
        os.path.join(out, "particles.star"),
        overwrite=True,
    )
    # truth in hr2d conventions: rlnAnglePsi = -inplane_angle, rlnOrigin = -shift
    truth = pd.DataFrame(
        {
            "label": labels,
            "psi_hr2d": inplane_angles,
            "shift_x": shifts[:, 0],
            "shift_y": shifts[:, 1],
        }
    )
    truth.to_csv(os.path.join(out, "truth.csv"), index=False)
    write_stack(os.path.join(out, "true_classes.mrcs"), class_imgs, pixel_size)
    print(
        f"wrote {n_images} particles (K={n_classes}, box {box_size}, snr {snr}, "
        f"noise sigma {noise_sigma:.3g}) to {out}"
    )
