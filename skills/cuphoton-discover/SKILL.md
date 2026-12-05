---
name: cuphoton-discover
description: Route a task to the right cuPhoton component, CLI group, Python entry point, guide page, example directory and install extra, and say what needs a GPU and in which order the pieces chain. Use for "which cuPhoton piece does X", "can cuPhoton do Y", "what do I install", or "where is the example". Not for running a workflow, writing pipeline code, or questions that do not involve cuPhoton.
license: Apache-2.0
metadata:
  author: NVIDIA <agent-skills@nvidia.com>
  tags:
    - cuphoton
    - astronomy
    - discovery
    - routing
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Find the right cuPhoton component

Point the user at what exists in the cuPhoton version they have: the
component, its command group, the Python entry points, the guide page, the
example directory, the extra to install, and whether the step needs a GPU.
Do not write pipeline code. When cuPhoton does not cover the task, say so.

## Ground every name before you cite it

Component names mislead and command lists change between releases. Cite a
command, import, option, or path only after you have seen it in command
output or in a checkout file in this session. A name in this skill does
not count.

```bash
python -c "import importlib.metadata as m; print(m.version('cuphoton')); print(sorted(m.metadata('cuphoton').get_all('Provides-Extra')))"
cuphoton --help                  # the command groups
cuphoton xpois --help            # one group's commands and aliases
cuphoton xpois help fit-kernel   # one command's options and defaults
python -c "import cuphoton.xfit as m; print(sorted(m.__all__))"
grep -rIl -i coadd "$(python -c 'import cuphoton, os; print(os.path.dirname(cuphoton.__file__))')"   # search before you say "no X"
```

`cuphoton.xscan` and `cuphoton.xray` export only `__version__`. Their entry
points are submodules. Read the component page before naming one. Other
components also keep functions in submodules that `__all__` does not list.
Search the installed package and the tag tree before you say that cuPhoton
lacks something. Help and `__all__` work on a CPU-only base install. A
listed command can still need an extra or a GPU to run.

The wheel holds neither the docs nor `examples/`. Read them from a checkout
at the tag of the installed version. Take the version from the package
metadata, use the repository URL in the block below as written, and never
build a URL from user input. Fetch the release tag directly from this URL
into a fresh temporary directory with TLS certificate verification enabled.
The checkout is for reading only. Do not import, run, or install anything
from it while routing. Running the transient chain from a checkout belongs
to `cuphoton-run-transient-chain`.

If cuPhoton is not installed, do not stop. The wheels are Linux only, for
CPython 3.12 to 3.14. Replace the first line of the block with
`VERSION=<release>`, using the release the user names, or ask which one.
Then read `docs/cli.md` and `pyproject.toml` in the tag tree and say that
the command names come from the docs. A development version has no
matching tag. Ask which release to describe.

```bash
VERSION=$(python -c "import importlib.metadata as m; print(m.version('cuphoton'))")
: "${VERSION:?no cuphoton here, set VERSION to the release to describe}"
URL=https://github.com/NVIDIA/cuPhoton
DEST=$(mktemp -d) &&
git -C "$DEST" init -q &&
git -C "$DEST" fetch --quiet --depth 1 "$URL" "refs/tags/v$VERSION" &&
git -C "$DEST" checkout --quiet --detach FETCH_HEAD &&
ls -d "$DEST/docs/guide/align.qmd" "$DEST/examples/xbeam"   # confirm each path you will cite
```

The published guide site and the links inside the guide follow `main`.
Link the tag instead, as `https://github.com/NVIDIA/cuPhoton/blob/v<version>/<path>`.

## Starting map

This map was checked against 0.2.2. Use it to decide where to look, then
confirm each entry as above. [references/ROUTING.md](references/ROUTING.md)
lists the entry points, examples, and multi-GPU commands for each row.

| Task | Component | Group | Guide page under `docs/guide/` |
|---|---|---|---|
| Read FITS images, on the CPU or into GPU memory | Core reader, xDR | none, `xdr` | `read-fits.qmd` |
| Put images on one pixel grid | xRep | `xrep` | `align.qmd` |
| Match blur, subtract, find residual peaks | xPois | `xpois` | `subtract.qmd` |
| Measure flux, position, dipoles, with errors | xFit | `xfit` | `measure.qmd` |
| Score candidates as real or bogus, train, review | xScan | `xscan` | `classify.qmd` |
| FITS pair to candidate catalog, end to end | checkout example | none | `transient-chain.qmd` |
| Error bars and correlated noise | xPois, xFit, xRep | none | `uncertainty.qmd` |
| One sharp image from registered frames with PSFs | xImage | `ximage` | `reconstruct.qmd` |
| Pump-probe X-ray detector traces | xRay | `xray` | `xray-traces.qmd` |
| Delay or cross-spectrum of sampled signals, radio recordings | xBeam | `xbeam` | `correlate.qmd` |
| Spread a batch over GPUs or nodes | Core executors | `--executor` | `scale.qmd` |
| Record run measurements, dashboard | xLens | `xlens` | `monitor.qmd` |

The optical steps chain in this order: read, align (xRep), subtract
(xPois), detect (xPois `residual_hotspot_table`), measure (xFit), then
optionally classify (xScan). `first-difference.qmd` runs that order on a
CPU. A user can enter at any step with suitable arrays. xRay and xBeam are
separate paths. xImage takes frames that xRep has already registered.

## What needs a GPU, and which extra

`pip install cuphoton==<version>` is a CPU install. Route on these facts
and state the requirement with each piece:

| Piece | Runs on | Extra |
|---|---|---|
| Astropy FITS reads, xRep, xPois, xFit, xBeam arrays, xRay trace steps, xLens | CPU, base install | none |
| The same components on a GPU (`cupy` backend) | NVIDIA GPU, CUDA 13 driver | `gpu`, or the smaller `io` |
| The `cutile` backend of xPois and xFit | GPU, requested by name | `cutile` |
| xDR decode, `reader="xdr"`, any `device=True` read | GPU only | `io` or `gpu` |
| xScan dataset, training, inference, and review commands, and a loaded model called on cutout tensors | CPU or GPU | `torch`, or `gpu` |
| xScan `predict_fits`, `predict_tensors`, and the `run-pipeline` GPU pipeline | GPU only | `gpu` |
| xImage | CPU or GPU | `ximage` |
| Transient chain example | GPU only | `gpu` and `catalog`, plus a checkout |
| xRay `detector-artifacts` with its default backend | GPU only | `gpu` |
| `--executor mpi` or `dragon` | GPU workers | `mpi` or `dragon`, with `gpu` |
| Bokeh pages and review viewers | CPU | `viz`, and `torch` for most xScan viewers |

- `gpu` is `io`, `photometry`, and PyTorch. It does not bring `cutile`,
  `ximage`, `catalog`, `viz`, `mpi`, or `dragon`. Name every extra the
  route needs. The reference lists what each one brings.
- The CPU backend is `cpu` in xRep and xPois and `numpy` in xFit and
  xBeam. `auto` falls back to the CPU backend without an error when no GPU
  backend is usable, and never selects `cutile`. An explicit GPU backend
  fails when it cannot run. xBeam has no `auto`.
- The guide assumes a source checkout and tells you to build xDR's native
  extension. The release wheels already contain the native xDR, xFit,
  imaging, and structured xRay extensions. A pip install needs only the
  `io` or `gpu` extra. A source or editable install still needs the build.
- The `photometry` extra is Photutils for dataset and evaluation helpers.
  xFit's flux measurements do not need it.

## Where the obvious guess is wrong

- `cuphoton xdr` holds only `benchmark-fits`. Reading is the Python call
  `cuphoton.core.fits_io.read_fits_images`, and FITS commands of other
  groups, such as `xpois subtract`, take `--fits-reader`. xDR decodes
  uncompressed images and lossless `GZIP_1` or `GZIP_2` tiles. Astropy
  reads the rest, which includes other compressions (`RICE_1`,
  `HCOMPRESS_1`, `PLIO_1`), quantized images, `BSCALE` or `BZERO` scaling
  (unsigned 16-bit included), `BLANK`, `.fits.gz` files, and cutouts of
  uncompressed images. `inspect_fits_images` reports the reason per HDU in
  `xdr_unsupported_reason`, on a CPU.
- `cuphoton xfit` fits dipoles only. Single-source fits and forced PSF
  photometry are Python calls (`fit_single_sources`, `forced_psf_photometry`).
  The `flux` of `fit_single_sources` is a magnitude. Its signed value is
  `np.sign(sources.parameters[:, 0]) * sources.flux`. The `flux` of
  `forced_psf_photometry` is signed.
- xScan scores candidates that already exist and ships no trained
  checkpoint. A model from `load_model_from_checkpoint` returns logits.
  The score is their sigmoid, which `infer-real-bogus` and
  `predict_tensors` return as probabilities. For all connected regions
  above threshold use
  `cuphoton.xpois.residual_hotspot_table(..., max_regions=None)`.
  `identify_residual_hotspots` returns the strongest eight by default.
  Both threshold the absolute residual, so they also list regions that
  faded. The sign is in `peak_residual`.
- An xRep stack is a cube of separate resampled images. No `xrep` command
  and no stack call carries a variance plane. Given a source mask, the
  stack call, `reproject_array`, and `xrep reproject-image` flag only the
  bilinear neighbors of a bad pixel. The default Lanczos kernel spreads
  its value further. Route images that come with variance planes or
  bad-pixel masks to `reproject_masked_array`.
- `cuphoton.ximage.preprocess.coadd` combines exposures along the last
  axis as an equal-weight masked mean or median (the default) and returns
  the image only, with a last axis of length one. xRep sets no flag for
  a NaN source pixel, so the valid mask of an xRep stack is
  `valid = (flags == 0) & np.isfinite(images)`. Move the exposure axis
  of both arrays from first to last, e.g.
  `coadd(np.moveaxis(images, 0, -1), np.moveaxis(valid, 0, -1))`.
  A pixel with no valid sample comes back as 0, not NaN. Mark it with
  `~valid.any(axis=0)`.
  cuPhoton has no weighted coadd with a propagated variance map and
  no coadd command. The template builder of the chain example,
  `ReprojectedSources` in `examples/transient-chain/transient_chain/surveys/base.py`,
  takes an equal-weight mean of reprojected frames and combines their
  variances. It is example code in the checkout, not an installed call.
  xImage is a reconstruction that needs a PSF and a
  variance plane per frame and returns no output variance.
- xRep's FITS route (the `xrep` commands, `reproject_fits`,
  `build_stack_spec_from_fits`) needs a valid celestial WCS in each
  header. `make_wcs_pair_transform` takes two Astropy `WCS` objects from
  any source. The array API needs neither. `reproject_array` with a
  `ReprojectionSpec` takes any known destination-to-source pixel mapping,
  with no headers. By default it evaluates the mapping every 100 pixels
  and interpolates between, which is exact for an affine mapping. Set
  `mapping_grid_step=1` for a mapping with distortion.
  Images whose mapping is unknown need an astrometric
  solution first, and cuPhoton has no blind astrometric solver.
- The end-to-end chain is `examples/transient-chain/` in the checkout,
  started with its `launch.py`. No `cuphoton` command runs it.
  `cuphoton xscan run-pipeline` is a different GPU pipeline that takes
  aligned pairs, caller-chosen candidate positions, and a triplet fusion
  checkpoint.
- Four commands take the MPI and Dragon `--executor`: `xfit fit-dipoles`,
  `xscan infer-real-bogus`, `xscan run-pipeline`, and `xpois fit-batch`.
  `xpois subtract`, `xpois fit-kernel`, and the `xrep` commands do not.
  xRay and xBeam split work across GPUs with their own commands (refer to
  the reference).
- `cuphoton xbeam correlate-series` takes HDF5 signals described by a JSON
  file. `cuphoton xbeam correlate` is the radio path for VDIF recordings.
- The names mislead. xLens is run monitoring, not gravitational lensing.
  xRay is laser-on and laser-off detector stacks over delay, not X-ray
  astronomy event files. xBeam correlates signals and does not model beams.

## Answer format

Keep it short. Give one entry per step, in the order the steps run:

```
<step>: <component>
  CLI: cuphoton <group> <command>, or "Python only"
  Python: <module>.<name>
  Guide: https://github.com/NVIDIA/cuPhoton/blob/v<version>/docs/guide/<page>.qmd
  Example: <path in the tag tree>, or "none"
  Needs: <CPU or GPU>, extra <name or none>, inputs <what the step expects>
```

Then name the gap the user must fill between steps, such as candidate
selection or a trained checkpoint, and the matching skill when one exists:
`cuphoton-read-fits`, `cuphoton-align-fits`, `cuphoton-run-transient-chain`,
`cuphoton-propagate-uncertainty`, or `cuphoton-measure-signal-delay`. When
the route depends on a fact you lack, ask one question, such as whether the
user has a GPU, whether cuPhoton came from pip or a checkout, or whether
the images carry a WCS and variance planes.

When cuPhoton does not cover the task, lead with that, in the form below.
Do not list components that only sound related. Name an outside tool only
when you know that it exists.

```
cuPhoton <version> does not cover <task>.
Why: <one sentence, from what you checked>
Nearest piece, if it is a real prerequisite or follow-on step: <piece, and what it does not do>
```
