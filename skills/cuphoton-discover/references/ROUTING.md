<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# cuPhoton routing reference

Checked against cuPhoton 0.2.2 (the installed wheel and the `v0.2.2` tree).
Treat every row as a hint. Confirm commands with `cuphoton <group> --help`,
imports with `__all__` or the component page, and paths with `ls` in a
checkout at the installed version's tag before you cite them.

Paths are relative to the repository root. Guide pages are Quarto sources
under `docs/guide/`.

## Components

| Component | Package | Group | Component page | Guide page |
|---|---|---|---|---|
| Core | `cuphoton.core` | none | `docs/components/core.md` | `concepts.qmd`, `scale.qmd` |
| xDataReader (xDR) | `cuphoton.xdr` | `xdr` | `docs/components/xdr.md` | `read-fits.qmd` |
| xRep | `cuphoton.xrep` | `xrep` | `docs/components/xrep.md` | `align.qmd` |
| xPois | `cuphoton.xpois` | `xpois` | `docs/components/xpois.md` | `subtract.qmd` |
| xFit | `cuphoton.xfit` | `xfit` | `docs/components/xfit.md` | `measure.qmd` |
| xScan | `cuphoton.xscan` | `xscan` | `docs/components/xscan.md` | `classify.qmd` |
| xImage | `cuphoton.ximage` | `ximage` | `docs/components/ximage.md` | `reconstruct.qmd` |
| xRay | `cuphoton.xray` | `xray` | `docs/xray/README.md` | `xray-traces.qmd` |
| xBeam | `cuphoton.xbeam` | `xbeam` | `docs/xbeam/README.md` | `correlate.qmd` |
| xLens | `cuphoton.xlens` | `xlens` | `docs/components/xlens.md` | `monitor.qmd` |

Documents that span components:

- `docs/cli.md`: command index
- `docs/architecture.md`: how the components chain, and what `auto` selects
- `docs/data-artifacts.md`: array and file contracts
- `docs/quickstarts.md`
- `docs/troubleshooting.md`
- `docs/distributed-execution.md`
- `docs/uncertainty-quantification.md`

## Entry points by task

| Task | Python | Commands |
|---|---|---|
| List image HDUs, read planes or cutouts | `cuphoton.core.fits_io.inspect_fits_images`, `read_fits_images` | none. `cuphoton xdr benchmark-fits` only times GPU reads |
| Load a batch of FITS files to GPU memory | `cuphoton.xdr.batch_to_device`, which reads HDU 1 of each file unless `hdu_indices` says otherwise. It does not run the checks of `read_fits_images`: a GZIP-compressed image with `BZERO` (unsigned 16-bit) or `BLANK` comes back as the stored integers, with no error. Give it only HDUs whose `xdr_unsupported_reason` from `inspect_fits_images` is `None`. For the rest, call `read_fits_images` with `reader="auto"` and `device=True` | none |
| Reproject onto a grid, from the celestial WCS in FITS headers, image planes only | `cuphoton.xrep.reproject_fits`; `build_stack_spec_from_fits` with `reproject_stack` | `cuphoton xrep inspect-image`, `reproject-image`, `reproject-stack`. None reads or writes a variance plane |
| Reproject an image with its variance plane and mask | `cuphoton.xrep.make_wcs_pair_transform` (two Astropy `WCS` objects), `ReprojectionSpec`, `BBox`, `reproject_masked_array` | none |
| Resample arrays through a known destination-to-source pixel mapping, no headers | `cuphoton.xrep.ReprojectionSpec`, `BBox`, `reproject_array`, `reproject_masked_array`. The spec interpolates the mapping between points 100 pixels apart: set `mapping_grid_step=1` for a mapping with distortion. With a source mask, `reproject_array` flags only the bilinear neighbors of a bad pixel, and `reproject_masked_array` flags every pixel that its value reached | none |
| Fit a matching kernel and subtract | `cuphoton.xpois.solve_constant_kernel`, `solve_spatial_als` | `cuphoton xpois fit-kernel`, `subtract`, `fit-batch`, `evaluate-subtraction` |
| Find residual peaks, cut stamps | `cuphoton.xpois.standardize_constant_kernel_residual`, `residual_hotspot_table(..., max_regions=None)` for all regions (`identify_residual_hotspots` defaults to eight), `window_stamps`. The regions are cut on the absolute residual: `peak_residual` is negative for one that faded | none for a full list. `cuphoton xpois fit-kernel` and `subtract` write the 8 strongest 5-sigma residual regions to `artifacts/review_hotspots.json` unless run with `--no-review` |
| Flux and position of one source | `cuphoton.xfit.fit_single_sources`, whose `flux` is a magnitude (signed value: `np.sign(sources.parameters[:, 0]) * sources.flux`), and `forced_psf_photometry`, whose `flux` is signed | none |
| Dipole fits and quality flags | `cuphoton.xfit.fit_dipoles`, `derived_dipole_quantities`, `dipole_quality_flags` | `cuphoton xfit data-inspect`, `data-validate`, `fit-dipoles` |
| Correlated-noise factors for error bars | `cuphoton.xpois.correlation_factor`, `empirical_correlation_factor`, `empty_positions`, `forced_flux_at`, `psf_weights`; `cuphoton.xrep.resampling_weights_at` | none |
| Train a real/bogus model | `cuphoton.xscan.training` | `cuphoton xscan data-validate`, `data-check-training-labels`, `train-inada-pair`, `train-inada-triplet` |
| Score candidates | `cuphoton.xscan.training.load_model_from_checkpoint` takes the run directory and returns the model, the checkpoint, and the performance settings. Call the model on a float32 cutout tensor (runs on a CPU). It returns logits: the score is their sigmoid, which the inference commands write as probabilities. `predict_tensors` and `cuphoton.xscan.fits_inference.predict_fits` both need an explicit CUDA device | `cuphoton xscan infer-real-bogus` on a packaged dataset (runs on a CPU), `evaluate-real-bogus`, `review-queue` |
| Combine registered exposures with equal weights | `cuphoton.ximage.preprocess.coadd`: masked mean or median (the default) along the last axis, image only, no variance. The result keeps a last axis of length one and holds 0 where no sample is valid. For an xRep stack, use `(flags == 0) & np.isfinite(images)` as the valid mask, because xRep sets no flag for a NaN source pixel, and move the exposure axis of images and valid mask from first to last. It is not listed in `cuphoton.ximage.__all__` | none. `cuphoton ximage evaluate-reconstruction` uses it for its comparison image, chosen with `--coadd-method` |
| Reconstruct from registered frames | `cuphoton.ximage.validate_bundle`; `cuphoton.ximage.workflows.run_reconstruction`, `run_psf_solve` | `cuphoton ximage data-validate`, `reconstruct-l2`, `reconstruct-rho`, `psf-solve-adam`, `psf-solve-mm`, `evaluate-reconstruction` |
| X-ray pump-probe traces | `cuphoton.xray.hdf5.load_hdf5_pair_roi_trace`; `cuphoton.xray.linear_prediction.linear_prediction_numpy`, `model_order_sweep` | `cuphoton xray doctor`, `data-probe`, `extract-trace`, `model-order-sweep`, `detector-mask`, `detector-artifacts` |
| Delay or cross-spectrum of sampled signals | `cuphoton.xbeam.ArraySource`, `Hdf5Source`, `CorrelationSpec`, `correlate_series` | `cuphoton xbeam correlate-series` |
| Radio recordings to visibilities | `cuphoton.xbeam.correlate`, `load_job` | `cuphoton xbeam inspect-vdif`, `build-vdif-sidecar`, `correlate`, `merge-shards` |
| Monitor a run | `cuphoton.xlens.Monitor`, `Sample`, `Measurement`, `Finding`, `Dashboard` | `cuphoton xlens quickstart`, `export`, `serve`, `ask` |

## Examples in the checkout

None of these is in the wheel.

| Path | What it is | Needs |
|---|---|---|
| `examples/run_quickstarts.py` | synthetic smoke runs of xFit, xPois, xScan, xRep, xRay | CPU with `--profile cpu` (xScan needs `torch`), or a GPU |
| `examples/transient-chain/` | FITS pair to candidate catalog, with `launch.py`, `config.yaml`, `config-generic.yaml` | GPU, `gpu` and `catalog` extras, run from the checkout |
| `examples/imaging-pipeline/` | notebook and script: load, align, subtract, fit, plot | GPU and xDR, `gpu` and `viz` extras, no CPU fallback |
| `examples/distributed-pipeline/` | manifest and host files for `xscan run-pipeline` under MPI or Dragon | `prepare_example.py` runs on a CPU with the `torch` extra; the launch needs GPUs |
| `examples/xbeam/correlate_series.py` | two signals with a known delay | CPU |
| `examples/ximage/` | synthetic bundle script and four YAML configurations | `ximage` extra |
| `examples/xscan/` | dataset-builder and training YAML examples | `torch` extra |
| `examples/xpois/dragon_batch.py` | Dragon batch of image-pair fits | GPUs, `dragon` extra |
| `examples/xfit/benchmark_gaussian.py`, `examples/benchmarks/` | benchmarks | read each script's header |

## Extras

Read the list from the installed metadata. In 0.2.2 it is `catalog`,
`cutile`, `dev`, `dragon`, `gpu`, `io`, `mpi`, `photometry`, `rubin`,
`torch`, `viz`, `ximage`, `xlens-inference`.

| Extra | Brings | Route to it for |
|---|---|---|
| none | Astropy, h5py, NumPy, PyArrow, PyYAML, SciPy | CPU xRep, xPois, xFit, xBeam, xRay traces, xLens |
| `io` | CuPy, KvikIO, cuFile, nvCOMP (CUDA 13) | xDR, `device=True` reads, `cupy` backends |
| `gpu` | `io`, `photometry`, PyTorch | `cupy` backends, xDR, and xScan on a GPU. It does not cover the `cutile` backend, xImage, the transient chain's `catalog`, the viewers, or the MPI and Dragon executors. Add their extras |
| `torch` | PyTorch | xScan on a CPU |
| `ximage` | `torch`, `photometry`, Pydantic, Zarr | xImage |
| `catalog` | pandas, NumExpr | xScan catalogs, the transient chain |
| `photometry` | Photutils | detection and aperture helpers of dataset builders and evaluation |
| `viz` | Bokeh, Pillow, Tornado | review viewers, xRay and xPois Bokeh pages. xScan's `review-bokeh`, `entity-review-bokeh`, and `review-contact-sheet` also need `torch` |
| `mpi` | mpi4py | `--executor mpi`. Open MPI must already be on the system |
| `dragon` | DragonHPC, Python 3.12 or 3.13 | `--executor dragon` |
| `cutile` | cuTile (`cuda-tile`), CuPy | the `cutile` backend of xPois and xFit, requested by name. `gpu` does not include it |
| `xlens-inference` | httpx | `cuphoton xlens ask` |
| `rubin` | lsst-images | the Rubin adapters of xImage |

On a base install the xScan dataset, training, inference, and review
commands stop at `xScan workflows require PyTorch`, `data-inspect`,
`review-status`, and `review-bokeh` included. The viewers
`review-raw-compare` and `review-alard-lupton` need only `viz`. Without the
`ximage` extra, the xImage solve, reconstruct, and evaluate commands stop
at `xImage workflows require pydantic`, also when PyTorch is installed.

## Many GPUs

| Command | One work item | Executors |
|---|---|---|
| `cuphoton xfit fit-dipoles` | a chunk of cutouts | `local`, `dragon`, `mpi` |
| `cuphoton xscan infer-real-bogus` | whole minibatches | `local`, `dragon`, `mpi` |
| `cuphoton xscan run-pipeline` | one image pair | `processes`, `threads`, `dragon`, `mpi` |
| `cuphoton xpois fit-batch` | one aligned image pair | `dragon`, `mpi`, with `--backend cupy` (`gpu` extra) or `cutile` (`cutile` extra) |
| `examples/transient-chain/launch.py` | one target image | `local`, `dragon`, `mpi` |
| `cuphoton xray detector-artifact-distributed` | one detector shard | `dry-run`, `local`, `slurm` |
| `cuphoton xbeam correlate --devices` | one time shard | local processes |

Distributed xFit needs a GPU backend. `mpi` runs one rank per GPU and uses
the installed `cuphoton-openmpi-rank-exec` helper with Open MPI. `processes`
and `threads` need exactly one visible GPU, which their workers share. The
guide page is `scale.qmd`.

## Outside cuPhoton 0.2.2

Checked by searching the installed package and the tree. cuPhoton has:

- no blind astrometric (plate) solver. xRep applies a WCS or a pixel
  mapping that the caller already has
- no weighted coadd with a propagated variance map and no coadd command.
  `cuphoton.ximage.preprocess.coadd` is an equal-weight masked mean or
  median that returns the image only. `ReprojectedSources` in
  `examples/transient-chain/transient_chain/surveys/base.py` is an
  equal-weight mean of reprojected frames with a combined variance, as
  example code in the checkout
- no gravitational-lens modeling
- no trained xScan checkpoint
- no X-ray event-list analysis
- no model training outside xScan. Its training commands are
  `train-inada-pair` and `train-inada-triplet`. Its comparison commands
  `reproduce-inada`, `reproduce-pair-triplet`, `reproduce-hsc-comparison`,
  and `reproduce-hsc-xpois-sweep` train models too
