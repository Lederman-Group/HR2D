"""Run configuration: a YAML file plus ``--set section.key=value`` overrides.

Options that mirror a RELION flag keep RELION's name (``psi_step``, ``offset_range``,
``offset_step``, ``ini_high``, ``incr_size``, ``tau2_fudge``, ``particle_diameter``).
Config keys used before the renaming (``K``, ``pad``, ``ref_mask``, ``box``, ...) are still
accepted; see ``RENAMED_KEYS``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import yaml

from .hartigan.sweep import SearchConfig
from .preprocess.pipeline import PreprocessConfig


@dataclass
class MinibatchConfig:
    """CryoSPARC-style schedule: online iterations on minibatches, then full passes.

    The particles are put in one random order and cut into blocks of
    ``particles_per_class * n_classes``. The first block starts the classes (random class and
    angle) and online iteration 1 sweeps it; iteration t takes block t - 1 (wrapping around),
    inserts the particles not yet in a class and moves the others.
    Only particles already processed are in the class sums. Then ``full_iterations`` ordinary
    sweeps over all particles. ``online_iterations = 0`` (default) keeps the ordinary schedule.
    """

    online_iterations: int = 0  # cryoSPARC "number of online-EM iterations" is 20
    particles_per_class: int = 100  # cryoSPARC "batchsize per class"
    full_iterations: int = 1  # cryoSPARC "number of final full iterations"


@dataclass
class RunConfig:
    star: str = ""  # input particle STAR file
    out_dir: str = "runs/run"
    project_dir: str | None = (
        None  # RELION project dir (image paths in the STAR file are relative to it)
    )
    n_classes: int = 50
    algorithm: str = "hartigan"  # "hartigan" | "lloyd" (batch baseline on the same search)
    iterations: int = 25
    seed: int = 0
    padding_factor: int = 2  # oversampling of the reference grid (RELION --pad)
    interpolation: str = (
        "bilinear"  # how the class grids are read at rotated positions: "bilinear" | "nearest"
    )
    # RELION griddingCorrect: divide the class means in real space by the interpolation kernel's
    # transform (sinc^2 bilinear, sinc nearest)
    gridding_correction: bool = False
    particle_diameter: float | None = None  # Å; default (box - 5) * pixel size, as RELION
    ini_high: float | None = (
        None  # Å; initial resolution, default box * apix / round(0.07 box) (RELION)
    )
    incr_size: int = 10  # Fourier pixels added beyond the estimated resolution (RELION --incr_size)
    tau2_fudge: float = 2.0  # T, used by the SSNR resolution rule
    center_classes: bool = True
    # Real-space mask on the search templates:
    #   "box"      (default) circle at the box radius, as hartigan_2dclass / CryoSPARC
    #              (the data window 0.85 -> 0.99 of the box radius does the particle masking)
    #   "diameter" RELION --flatten_solvent: soft circle of particle_diameter
    #   "none"
    reference_mask: str = "box"
    reference_mask_edge: float = 5.0  # soft edge width (pixels) of the "diameter" mask
    # particle contrast in the raw images: "light-on-dark" (light particles on a dark background;
    # most datasets) or "dark-on-light" (inverted on loading, as RELION's --invert_contrast)
    image_sign: str = "light-on-dark"
    # Only the CTF is taken from the STAR file: classes, angles and offsets all start from scratch.
    # True starts the offsets from the STAR file's rlnOrigin instead of 0 (for continuing a run).
    use_star_offsets: bool = False
    max_shift_fraction: float = 0.2  # clamp |shift| <= fraction * box size
    full_resolution: bool = False  # no frequency marching: always use all pixels up to Nyquist
    # every iteration, write run_itNNN_class_resolution.csv (half-set FRC = 0.5 / 0.143 per class,
    # as CryoSPARC) and the class gallery run_itNNN_classes.png
    half_set_resolution: bool = True
    # Particle data on the GPU (hr2d.data.stream). "auto": keep every particle on the GPU when they
    # fit in gpu_memory_fraction of the free GPU memory (the original behaviour); otherwise stream
    # chunks of that size. An integer forces the number of particles per chunk. Streamed data is
    # kept in host memory ("cpu", when it fits in cpu_memory_fraction of it) or re-read from the
    # original stacks every pass ("lazy"); nothing is written to disk.
    particles_on_gpu: str | int = "auto"
    particle_storage: str = "auto"  # "auto" | "gpu" | "cpu" | "lazy"
    gpu_memory_fraction: float = 0.4
    cpu_memory_fraction: float = 0.5
    device: str = "cuda"
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    minibatch: MinibatchConfig = field(default_factory=MinibatchConfig)

    @property
    def uses_minibatches(self) -> bool:
        return self.minibatch.online_iterations > 0

    @property
    def total_iterations(self) -> int:
        """Iterations of the run: ``iterations``, or online + full with the minibatch schedule."""
        if self.uses_minibatches:
            return self.minibatch.online_iterations + self.minibatch.full_iterations
        return self.iterations


# old key -> new key (configs written before the renaming keep working)
RENAMED_KEYS = {
    "K": "n_classes",
    "pad": "padding_factor",
    "interp": "interpolation",
    "tau2_reg": "tau2_regularization",  # removed option, see REMOVED_OPTIONS
    "ref_mask": "reference_mask",
    "ref_mask_edge": "reference_mask_edge",
    "max_shift_frac": "max_shift_fraction",
    "preprocess.box": "preprocess.downsample_box",
    "preprocess.win_in": "preprocess.window_inner",
    "preprocess.win_out": "preprocess.window_outer",
    "preprocess.psd_max_images": "preprocess.max_images_for_noise",
    "preprocess.chunk": "preprocess.chunk_size",
    "search.n_cand": "search.n_candidate_poses",
    "search.k_cand": "search.n_candidate_classes",
    "search.chunk": "search.images_per_block",
    "search.template_mode": "search.template_smoothing",  # removed option, see REMOVED_OPTIONS
}
# old values of renamed keys
RENAMED_VALUES = {"search.template_smoothing": {"smooth": "tent", "lumped": "none"}}
# options that were removed: old configs may still set them to the value the code now always uses;
# anything else needs older code (where to find it is part of each entry)
REMOVED_OPTIONS = {
    "tau2_regularization": (False, "the tau^2 ridge", "git tag before-tent-ridge-removal"),
    "search.template_smoothing": (
        "none",
        "the tent smoothing of the templates",
        "git tag before-tent-ridge-removal",
    ),
    # an empty class stays empty, as in RELION's EM 2D classification (the minibatch schedule
    # still refills empty classes, always)
    "reseed_empty": (
        False,
        "refilling empty classes outside the minibatch schedule",
        "commit e7c7e72",
    ),
}


def _set(config, key: str, value) -> None:
    """Set a (dotted) key; strings are parsed as YAML scalars for non-string fields."""
    key = RENAMED_KEYS.get(key, key)
    if key in RENAMED_VALUES and isinstance(value, str):
        value = RENAMED_VALUES[key].get(value, value)
    if key in REMOVED_OPTIONS:
        supported, feature, old_code = REMOVED_OPTIONS[key]
        if isinstance(value, str) and not isinstance(supported, str):
            value = yaml.safe_load(value)
        if value != supported:
            raise ValueError(
                f"{key}={value!r}: {feature} was removed from hr2d; only {supported!r} is "
                f"accepted (the old code: {old_code})"
            )
        return
    head, _, rest = key.partition(".")
    if rest:
        _set(getattr(config, head), rest, value)
        return
    if not hasattr(config, head):
        raise KeyError(f"unknown config option {key!r}")
    current = getattr(config, head)
    if isinstance(value, str) and not isinstance(current, str):
        value = yaml.safe_load(value)  # numbers / bools / null; plain text stays a string
    setattr(config, head, value)


def load_config(path: str | None, overrides: list[str] | None = None) -> RunConfig:
    config = RunConfig()
    if path:
        with open(path) as config_file:
            raw = yaml.safe_load(config_file) or {}
        for key, value in raw.items():
            if isinstance(value, dict):
                for sub_key, sub_value in value.items():
                    _set(config, f"{key}.{sub_key}", sub_value)
            else:
                _set(config, key, value)
    for override in overrides or []:
        key, _, value = override.partition("=")
        _set(config, key.strip(), value.strip())
    return config


def to_dict(config: RunConfig) -> dict:
    return dataclasses.asdict(config)
