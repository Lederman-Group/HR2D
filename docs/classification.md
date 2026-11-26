# 2D classification

A 2D classification is run from the command line with a YAML config file:

```bash
hr2d run config.yaml
```

Any option of the config file can be overridden on the command line. We also include an option to resume an interrupted run:

```bash
hr2d run config.yaml --set n_classes=20 --set search.psi_step=6
hr2d run config.yaml --image_sign dark-on-light      # same as --set image_sign=dark-on-light
hr2d run config.yaml --resume                        # continue from out_dir/checkpoint.pt
```

## Input data

`hr2d` reads a RELION particle STAR file (RELION 3.0, or 3.1 and later with an optics table) and the .mrcs with the particle images. Image paths in the STAR file are relative to `project_dir`.

!!! note "Only the CTF is read"
    `hr2d` reads only the CTF parameters from the STAR file (defocus, astigmatism, phase shift,
    voltage, spherical aberration, amplitude contrast, pixel size). Classes, in-plane angles and
    offsets all start from scratch: every particle starts in a class assigned round robin after a
    random shuffle, at a random in-plane angle and at zero offset. Set `use_star_offsets: true` to
    start the offsets from the STAR file's `rlnOriginX/YAngst` instead.

The particles are expected light on a dark background (RELION's convention). If they are dark on a
light background, set `image_sign: dark-on-light` and they will be inverted on loading. Check the
contrast on the raw pixels: a wrong sign gives classes that look like noise.

To classify at a smaller box than the stacks, set `preprocess.downsample_box`: the images are
Fourier-cropped when they are loaded, and the original stacks are not changed.

## Input format

A sample [config file](example_configs/config_classification.yaml) with every option at its
default value is shown below. Only `star` is required.

```yaml
--8<-- "docs/example_configs/config_classification.yaml"
```

The options that mirror a RELION flag keep RELION's name and meaning: `psi_step`, `offset_range`,
`offset_step`, `oversampling`, `ini_high`, `incr_size`, `tau2_fudge`, `particle_diameter` and
`padding_factor` (`--pad`). The defaults are those of RELION's 2D classification GUI.

## Choosing the algorithm and the schedule

- **`algorithm: hartigan`** (default): Hartigan k-means formulation. Assignments, in-plane angles and in-plane shifts are obtained such that they minimize the k-means loss. This algorithm is online, meaning it assigns images sequentially; in practice, for speed, images are moved in small batches (`search.batch_size`, 128 by default), and a separate minibatch schedule (`minibatch.*`) is also available.
- **`algorithm: lloyd`**: Lloyd (batch) k-means with the same pose search and model. In this case assignments and alignments are decided by comparing to the current class averages through Euclidean distance. The class
  means are rebuilt once per iteration.
- **`search.pose_search: relion`** (default): RELION's local search. A coarse pass over the in-plane
  angle grid and the translations within `offset_range` of each particle's previous offset, then an
  oversampled fine pass around the best candidates.
- **`search.pose_search: hierarchical`**: a coarse-to-fine in-plane angle tree (24 angles at 15°
  down to 0.23°) and an exhaustive whole-pixel shift search around the box centre. Finer poses, at
  about twice the cost.
- **`minibatch.online_iterations: 20`**: a cryoSPARC-style schedule. Online iterations each visit
  one minibatch of `particles_per_class × n_classes` particles, taken in a random order; only the
  particles already visited are in the classes. Then `full_iterations` full passes. This is several
  times faster than 25 full passes, at a higher final loss. With so few particles in the classes a
  class can empty; this schedule then refills it with a random half of the largest class (ordinary
  runs leave an empty class empty, as RELION's EM classification does).

## Outputs

Every iteration NNN writes, in `out_dir`:

- `run_itNNN_classes.mrcs`: the class means, one image per class, at the box and pixel size of the
  classification.
- `run_itNNN_data.star`: the particles, with `rlnClassNumber` (1-based), `rlnAnglePsi` and
  `rlnOriginX/YAngst` in RELION's conventions, and the input CTF columns. It can be read by RELION,
  or imported into cryoSPARC.
- `run_itNNN_model.star`: RELION's model file (class distribution, current resolution).
- `run_itNNN_class_resolution.csv`, `run_itNNN_class_frc.npy` and `run_itNNN_classes.png` (with
  `half_set_resolution: true`): each class's population and half-set FRC resolutions (0.5 and
  0.143 thresholds), and a gallery of the classes sorted by size.

and, once per run:

- `config.json`: the full configuration of the run, defaults included.
- `checkpoint.pt`: the state after the last finished iteration, for `--resume`.
- `run.log`: the command line, the preprocessing, and one line per iteration:
  ```
  it   3 R=30 Rc=15 moved=7 L_approx 598519.5 com=0.42px nextres=8.3A classes=4 0.4s
  ```
  `R` and `Rc` are the Fourier radii of the fine and coarse passes, `moved` the particles that
  changed class, `L_approx` the loss of the iteration, `com` the largest class re-centring,
  `nextres` the resolution of the next iteration, and the last number the wall time of the
  iteration. For computational purposes, `L_approx` is an approximation of the loss $L(S, A)$
  collected during the pose search, at no extra cost (see [The loss](method.md#the-loss)); the
  exact $L(S, A)$ is computed by `scripts/kmeans_loss.py`.

## Conventions

`hr2d` writes RELION's conventions: `rlnAnglePsi = -ψ` and `rlnOriginX/YAngst = -s × pixel size`,
where ψ and s are `hr2d`'s in-plane angle and particle centre. See [Conventions](relion_conventions.md)
for these and the CTF.
