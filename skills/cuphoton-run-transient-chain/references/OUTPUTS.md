<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Transient chain outputs in cuPhoton 0.2.2

Field names below were read from `local` runs of the 0.2.2 example on synthetic
pairs. Meanings follow the example README.

## Files of a `local` run

| Path under `--output-dir` | Holds |
| --- | --- |
| `items/<item>/catalog.parquet` | the item's candidates, 93 columns with the generic adapter and no extra keys |
| `items/<item>/summary.json` | the item's provenance and diagnostics (next table) |
| `catalog.parquet` | the rows of all successful items. Absent when no item succeeded |
| `summary.json` | run level: `executor`, `records`, `finalize` (`candidates`, `items`, `failed`), `setup_sec`, `wall_sec`, `worker` |
| `records/<item>.json`, `workers/` | the executor's per-item and per-worker records. A failed item has its `error` here and no `items/<item>/` directory |

Every item writes the same columns, also with zero candidates. In an empty item the
string columns (`candidate_id`, `fit_model`, `exposure_id`, `ccd_id`, `band`,
`astrometry`) have Parquet type `null`, and `pyarrow.concat_tables` rejects the mix.
Merge per-item files with `pandas.concat`, or read the merged `catalog.parquet`.

## Per-item `summary.json`

| Key | Holds |
| --- | --- |
| `candidates`, `item_id`, `identity`, `survey` | what ran |
| `timings_sec` | seconds per stage: `read`, `template`, `refine`, `mask`, `xpois`, `detect`, `stamps`, `xfit`, `uncertainty`, `uq`, `xscan`, `terminal_d2h`, `write` |
| `diagnostics.read.receipts` | per file: `path`, `reader` that ran, `requested_reader`, `fallback_reason`, `location`, `hdus`, `decoded_bytes` |
| `diagnostics.read.has_mask`, `has_variance` | which target planes were found |
| `diagnostics.align.footprint_fraction` | finite fraction of the reference on the target grid |
| `diagnostics.align.refine` | `mode` (`affine`, `shift`, `skipped`, `off`, `template not refinable`), `matches_after`, star residuals, and `misalignment` with its `reason` when there is no model. `skipped` means fewer than `align.min_shift_matches` stars matched. It records `matches_before`, `stars_visit` and `stars_template` only, and no PSF width is measured |
| `diagnostics.detect` | `hotspots`, `candidates`, `edge_margin_px` (half of `stamps.stamp_size`) |
| `psf_sigma_px`, `psf_sigma_source` | PSF width used, from `stars` or `config`, or null when neither exists. With null no forced photometry ran |
| `template_variance` | whether the reference had a variance plane |
| `uq_terms` | the terms inside `<q>_err`, out of `fit`, `corr`, `kfit`, `kmatch`, `mis` |
| `uq.excluded` | each term left out with its reason, such as `no reference variance plane`, `no target variance plane`, `no PSF width`, `no misalignment model` |
| `uq.undefined_factor`, `uq.rotated_grid`, `uq.invalid_window`, `uq.masked_window` | row counts for each condition |
| `uq.single_candidates`, `uq.single_fitted`, `uq.single_fallback`, `uq.single_model` | rows eligible for the one-lobe refit, replaced by it, and left with their dipole values, and the lobe shape (`circular` with a PSF width, else `elliptical`, null when nothing was refit) |
| `uq.sensitivity_capped`, `uq.corr_measured`, `uq.center_reach_exceeded`, `uq.correlation`, `uq.kernel_mismatch`, `uq.kernel_fit_form`, `uq.window_px`, `uq.center_window_px`, `uq.max_lobe_reach_px` | the rest of the error budget's record. `cuphoton-propagate-uncertainty` explains it |
| `checkpoint_sha256`, `inference_policy` | null when no checkpoint was given |
| `transfers` | bytes copied to the host, and `intermediate_files: 0` |
| `schema`, `config_sha256`, `reader_policy`, `catalog`, `wall_sec`, `timings_detail_sec`, `hostname`, `pid`, `gpu` | provenance: the result schema name, the digest of the chain parameters, the `io.reader` setting, the catalog path, the item's wall time, timings outside the stage list (empty without a checkpoint), and the host, process and GPU that ran the item |
| `diagnostics.read.shape`, `image_dtype`, `mask_bits`, `diagnostics.align.xcorr_visit_minus_template_px`, `star_finder`, `template_refinable`, `template_variance`, `template_coverage_max`, `diagnostics.detect.threshold_sigma`, `min_pixels`, `diagnostics.mask`, `diagnostics.xpois`, `diagnostics.stamps` | the remaining diagnostics: the target's shape, pixel type and resolved mask bits, the cross-correlation offset and reference properties, the detection settings, the bad-pixel fractions of both images, the kernel fit's `chi2`, `dof`, `kernel_sum` and `robust_sigma`, and the count of replaced noise factors |

`uq` is null for an item with no candidates. With `uq.enabled=false` it holds only
`terms` (`[fit]`), `excluded` (empty), `disabled` and the four `single_*` keys.

## Catalog columns

| Columns | Notes |
| --- | --- |
| `candidate_id` | `cu-<exposure_id>-<ccd_id>-<index>` |
| `x`, `y`, `peak_abs_sigma`, `pixel_count`, `peak_value`, `sign` | the hotspot |
| `noise_match_factor` | scale applied to the stamps before scoring |
| `amplitude`, `sigma_x`, `sigma_y`, `theta`, `x_pos`, `y_pos`, `x_neg`, `y_neg` | dipole fit parameters, each with `_err` |
| `converged`, `uncertainty_valid`, `chi_square`, `reduced_chi_square`, `evaluations`, `valid_pixel_count` | fit status and solver bookkeeping |
| `quality_flags`, `fit_model` | flag bits (below), and `dipole` or `single` |
| `center_x`, `center_y`, `positive_x`, `positive_y` | lobe midpoint and positive lobe, relative to (`x`, `y`), each with `_err_fit`, `_err` and the four term columns `_err_corr`, `_err_kfit`, `_err_kmatch`, `_err_mis` |
| `center_xy_cov`, `positive_xy_cov` | x-y covariance from the fit |
| `separation`, `lobe_flux` | distance between the lobes and the flux of one lobe of the dipole model, each with `_err`. `lobe_flux` does not stand in for `psf_flux` |
| `source_x`, `source_y` | the measured lobe of either sign, each with `_err_fit`, `_err`. NaN errors when a fading row kept the dipole fit |
| `psf_flux` | the difference flux, with `_err_fit`, `_err`, `_err_corr`, `_err_kfit`, `_err_kmatch`, `_err_mis`. The `psf_flux` row of SKILL.md says what they hold without a PSF width or a variance plane |
| `uq_valid`, `uq_window_masked`, `uq_corr_measured` | error-budget status |
| `sky_err_arcsec`, `sky_err_source` | external astrometric uncertainty per axis and its provenance, from `uq.sky_astrometry_arcsec` and `uq.sky_astrometry_source`. NaN and null when unset |
| `logit`, `probability`, `decision` | classifier output |
| `ra`, `dec`, `astrometry` | header WCS at the integer pixel, and its label (`header-wcs`) |
| `exposure_id`, `ccd_id`, `band` | identity, stored as strings. Columns from the adapter's `extra_keys` follow `band` and keep the type in the selections file |

`quality_flags` bit values:

| Bit | Name |
| --- | --- |
| 1 | `UNCERTAINTY_INVALID` |
| 2 | `WIDTH_OUT_OF_RANGE` |
| 4 | `LOBE_OUTSIDE_STAMP` |
| 8 | `NO_LOBE_AT_CANDIDATE` |
| 16 | `LOBES_OVERLAP` |
| 32 | `NEGATIVE_LOBE_UNSUPPORTED` |
| 64 | `POSITIVE_LOBE_UNSUPPORTED` |

A row with 32 set and 64 clear is a brightening single source. A row with 64 set and
32 clear is a fading one. Other bits can be set as well. With both 32 and 64 set, the
row keeps its dipole values and needs inspection.

## Messages and fixes

| Message | Fix |
| --- | --- |
| `ModuleNotFoundError: No module named 'torch'` or `'cupy'` at launch | the host has no GPU stack. Install the `gpu` extra on a GPU host |
| `config block 'uq' has unknown keys ['enable']` | misspelled key in the file or in `--set`. The message lists the valid keys |
| `survey.params.target has unknown keys [...]` | misspelled adapter key |
| `selection 0 lacks keys [...]` | the entry misses a key the block names |
| `selection 0 (C07-v412): 1 input file(s) not found, first: ...` | wrong or relative path |
| `--only [...] matched nothing` | use `CCD` or `CCD/EXPOSURE`, in the case the selections file uses |
| `--checkpoint-dir ...: no checkpoint.pt inside` | point at the folder that holds `checkpoint.pt` |
| `checkpoint image_size ... != stamps.stamp_size ...` | set `stamps.stamp_size` to the checkpoint's size |
| `mask header lacks MP_ plane cards` | use `strict` or `{bits: N}` |

## Check a finished run

```bash
python "$SRC/examples/transient-chain/compare_catalogs.py" --ours out/catalog.parquet --reference reference.csv --out report.json
python "$SRC/examples/transient-chain/repeat_catalogs.py" out/items/*/catalog.parquet --out repeat.json
```

The first matches candidates to a reference catalog within 1.5 px. The second links
one detector's detections across repeated exposures and tests the error bars.
