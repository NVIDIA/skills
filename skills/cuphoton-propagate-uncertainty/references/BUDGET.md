<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Transient chain error budget reference (cuPhoton 0.2.2)

The budget is step 8c of the transient chain (`transient_chain/uq.py` in
`examples/transient-chain/` of a source checkout). It is experimental. Column
names, keys and terms can change between releases.

## Terms

| Term | Column | Adds | Applies to | Needs |
|---|---|---|---|---|
| `fit` | `<q>_err_fit` | xFit's error, weighted by the target variance plane | all five quantities | the fit. Without a target variance plane xFit scales the covariance by the reduced chi-square |
| `corr` | `<q>_err_corr` | reference noise and its correlation, `<q>_err_fit * sqrt(max(f, 1) - 1)`, `f` relative to the target variance | all five | target and reference variance planes and a PSF width |
| `kfit` | `<q>_err_kfit` | uncertainty of the fitted kernel and background, largest on a bright reference source | all five | a target variance plane, a PSF width, `uq.kernel_fit: true` |
| `kmatch` | `<q>_err_kmatch` | reference flux the kernel did not match, `eta` times the matched reference flux | `psf_flux`, 0 for positions | a target variance plane, a PSF width, at least 5 stars matched by the refine stage |
| `mis` | `<q>_err_mis` | alignment error left after the refine stage | positions, 0 for `psf_flux` | a misalignment model, which needs all of `align.refine: true`, an affine refinement, a star finder other than `daofind`, and a reference the chain reprojects or mosaics onto the target grid |
| `sky` | `sky_err_arcsec` | absolute astrometry of the exposure | reported apart | `uq.sky_astrometry_arcsec` and `uq.sky_astrometry_source` |

`uq.excluded` maps each term left out to one of these reasons.

| Reason in `uq.excluded` | Terms it excludes |
|---|---|
| `no reference variance plane` | `corr` |
| `no target variance plane` | `corr`, `kfit`, `kmatch` |
| `no PSF width` | `corr`, `kfit`, `kmatch` |
| `kernel fit term disabled` | `kfit` |
| `fewer than 5 matched stars` | `kmatch` |
| `no misalignment model` | `mis` |

The reference variance is a survey input, not a `uq` key. With the `generic`
adapter, set `survey.params.template.variance_path_key` for a plane in its own
file, or `survey.params.template.variance_hdu` for a plane in the template's
file. Set `variance_kind` beside it to `variance` or `inverse_variance`.
`config-generic.yaml` ships without a reference variance plane. Its runs
therefore exclude `corr`. The PSF width comes from `xfit.psf_sigma_px`, or from
the refine stage's stars when that key is null. A template already on the
target grid gives no stars, which excludes `kmatch` and `mis`.

## `uq` configuration keys

| Key | Default | Effect |
|---|---|---|
| `uq.enabled` | `true` | `false` writes `<q>_err = <q>_err_fit`, zero terms and `uq_valid` true without checks, and runs no one-lobe refit |
| `uq.kernel_fit` | `true` | compute the `kfit` term |
| `uq.measure_correlation` | `true` | measure the correlation factor at empty positions of each exposure |
| `uq.correlation_positions` | `1000` | empty positions for that measurement. Values below 20 are rejected |
| `uq.max_lobe_reach_px` | `32` | largest center-to-lobe distance that keeps a center error bar |
| `uq.single_source_refit` | `true` | refit a candidate with one unsupported lobe with the one-lobe model (`fit_model = "single"`) |
| `uq.sky_astrometry_arcsec`, `uq.sky_astrometry_source` | null | set both or neither. Copied to `sky_err_arcsec` and `sky_err_source` |

Setting one sky key alone fails validation with `uq.sky_astrometry_arcsec and
uq.sky_astrometry_source are set together`. Override a key at launch with
`--set uq.kernel_fit=false`. A changed key needs a rerun. An existing catalog
cannot be upgraded after the fact.

## How the measured factor is used

The chain measures the factor once per exposure for the flux and the two
position weightings. An exposure adopts the measured value for a weighting only
where it exceeds 1 and exceeds the median closed form at the same positions by
more than two standard errors, `f * sqrt(2 / (0.3675 (n - 1)))`. A candidate
then uses it only where it also exceeds the candidate's own finite closed form.
Such rows carry `uq_corr_measured`. An undefined closed form stays NaN. The
measured factor does not replace it. With fewer than 20 usable empty positions
nothing is measured. The measurement applies fixed PSF and position-derivative
stamps against the variance plane the fit used. It therefore describes a
candidate's estimator only where the variance is near uniform across the
window and no pixel is masked.

## `summary.json` fields

| Field | Holds |
|---|---|
| `uq_terms` | the terms that went into `<q>_err` |
| `template_variance` | whether the reference had a variance plane |
| `psf_sigma_px`, `psf_sigma_source` | the PSF width and whether it came from `config` or `stars`, or null when neither exists |
| `uq.excluded` | term to reason, for each term left out |
| `uq.correlation` | `positions_requested`, `positions_used`, and per weighting (`psf_flux`, `position_x`, `position_y`) `closed_form`, `measured`, `measured_se`, `plain_ratio`, `source` (`"measured"`, `"closed_form"`, or null when `corr` is excluded) |
| `uq.kernel_mismatch` | `eta` and `n`, the stars it was fitted on |
| `uq.kernel_fit_form` | `sandwich` with a reference variance plane, else `plain` |
| `uq.invalid_window`, `uq.masked_window`, `uq.undefined_factor`, `uq.rotated_grid`, `uq.sensitivity_capped`, `uq.corr_measured` | rows with each condition |
| `uq.center_reach_exceeded` | rows whose lobe lies beyond `uq.max_lobe_reach_px` of the center pixel. They have no center error bar and also count in `uq.invalid_window`, as does a fitted position off the image |
| `uq.single_candidates`, `uq.single_fitted`, `uq.single_fallback`, `uq.single_model` | the one-lobe refits: candidates with one unsupported lobe, refits accepted, refits rejected, and the model used |

`uq` is null for an item with no candidates. With `uq.enabled: false` it holds
`"terms": ["fit"]`, `"excluded": {}`, `"disabled": true` and the `single_*`
entries, with `single_fitted` 0 and `single_model` null.

## Catalog columns

| Column | Meaning |
|---|---|
| `<q>_err` | the error bar to quote. NaN where the quantity is not valid |
| `<q>_err_fit` | xFit's standard uncertainty alone |
| `<q>_err_corr`, `_kfit`, `_kmatch`, `_mis` | the other terms. 0 where a term does not apply or was excluded. `_corr` is NaN where the factor is undefined. The `psf_flux` ones are NaN on every row where forced photometry did not run |
| `center_xy_cov`, `positive_xy_cov` | x-y covariance from the fit |
| `source_x`, `source_y`, with `_err_fit` and `_err` | the measured lobe whichever its sign, copied from `positive_*`. A fading row without a one-lobe refit has NaN error bars |
| `fit_model` | `"dipole"`, or `"single"` for a one-lobe refit. Always `"dipole"` with the budget disabled |
| `uq_valid` | every computed `<q>_err` of the row is defined. Always true with the budget disabled |
| `uq_window_masked` | a valid quantity's window held masked pixels and was renormalized over the usable ones |
| `uq_corr_measured` | at least one `corr` term of the row used the measured factor |
| `sky_err_arcsec`, `sky_err_source` | the external astrometric uncertainty per axis and its provenance |

Positions are in pixels relative to the candidate pixel (`x`, `y`). Fluxes are
in image units. Without a PSF width the `psf_flux` columns are NaN except on
one-lobe rows.

Rebuild an error bar without one term. A row whose `<q>_err` is NaN stays NaN:

```python
import numpy as np

terms = ["fit", "corr", "kfit", "kmatch", "mis"]

def error_without(catalog, q, term):
    rest = np.sqrt(sum(catalog[f"{q}_err_{t}"] ** 2 for t in terms if t != term))
    return np.where(np.isfinite(catalog[f"{q}_err"]), rest, np.nan)   # no bar where the chain gave none
```

## Checking scripts

Run both from the root of a checkout at `v0.2.2`, with the `catalog` extra
installed. Both read the chain's catalogs.

```bash
python examples/transient-chain/repeat_catalogs.py out/items/*/catalog.parquet \
    --out repeat.json --link-px 2 --duplicate-px 1
python examples/transient-chain/compare_catalogs.py --ours out/catalog.parquet \
    --reference reference.csv --out report.json
```

`repeat_catalogs.py` links each detector's detections across its exposures
into groups and scores three positions. They are the dipole center
(`center_*`), the positive lobe (`positive_*`) and the measured lobe of either
sign (`source_*`). It does not score `psf_flux`. Each position is scored
overall and per class of candidate (`resolved`, `overlapping`, `single`,
`fading`). The report gives the pooled chi-square per degree of freedom and
the median over groups of each group's chi-square ratio, for six arms. The
arms are `<q>_err`, `<q>_err_fit` alone, and `<q>_err` with `corr`, `kfit`,
`kmatch` or `mis` removed. The term whose removal raises the statistic most
contributes most. The reference is the same in every exposure. An arm that
includes its noise can therefore score below 1 with correct bars.

`compare_catalogs.py` matches candidates within 1.5 pixels. Per item it
reports counts, match fractions, and the largest relative difference of
`peak_abs_sigma`, `pixel_count` and the nine dipole-fit columns. The report
holds no flux, no error column and no normalized residual. For pulls against a
reference with its own errors, match individual rows in the same units. For independent errors
the pull is `(q_a - q_b) / sqrt(var_a + var_b)`. If the catalogs share exposures,
a template, or a calibration, the variance of the difference is
`var_a + var_b - 2 * cov(a, b)`. If the covariance is unknown or the difference
variance is zero, report the differences without interpreting their pull width.
