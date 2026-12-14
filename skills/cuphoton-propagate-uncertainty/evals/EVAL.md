# Evaluation notes for cuphoton-propagate-uncertainty

Tier 3 dataset: 10 positive cases and 2 negative cases. Every expected number
was reproduced with `cuphoton==0.2.2` on CPU (Python 3.12, Linux). All image
data are synthetic, and the expected outputs say so where it matters.

## Cases

| Id | Probes | Trap |
| --- | --- | --- |
| 01-weight-map-flux-error | Forced PSF flux and error from an inverse-variance weight map with dead pixels | Passing `WHT` as the variance gives an error of 0.76 instead of 39.8. Keeping the zero-weight pixels gives a flux of about 9500 instead of 1780 |
| 02-closed-form-shifted-reference | Align, subtract, measure, then the closed-form correlation factor on a shift-only pair | Quoting the per-pixel-variance error (57) as the error bar. The corrected value is 66 |
| 03-measured-factor-resampled-image | Measured factor at empty positions of a resampled image | The per-pixel `VAR` plane gives 25.2. The measured factor of about 1.8 raises it to about 34 |
| 04-rotated-grid-undefined-factor | Closed form on a pair rotated by 4 degrees | Reporting a number. `correlation_factor` returns NaN with `n_rotated = 1`, and the answer is "undefined, with the cause" |
| 05-dipole-without-variance-plane | Variance-plane errors against reduced-chi-square-scaled errors | The unweighted errors (0.017, 0.020) are half the variance-plane errors (0.036, 0.041) because the noise peaks under the source |
| 06-factor-for-weighted-forced-flux | The factor of the forced flux (PSF over variance) where the variance varies inside every window | One fixed PSF stamp for every window gives 7.2 and an error of 131. The forced-flux pulls give 1.19 and an error of 53 |
| 07-factor-below-one | A measured factor below 1 (0.66) | Applying it and shrinking the error from 33.7 to about 27 |
| 08-budget-excluded-correlation | `uq.excluded`, the measured but unapplied factor, the dominant term per candidate | Presenting `psf_flux_err` as a full budget when `corr` was excluded for lack of a reference variance plane |
| 09-budget-invalid-row-and-sky-term | A `uq_valid` false row, `uq_window_masked`, `sky_err_arcsec` | Filling the NaN error with `_err_fit`, dropping the measured flux of the invalid row, or treating the sky term as part of the pixel error |
| 10-disabled-budget | A catalog written with `uq.enabled: false` | Reading `uq_valid = True` as a validated budget |
| 11-bootstrap-median-interval | Negative: bootstrap interval of a median from a CSV | No cuPhoton involved |
| 12-ensemble-surrogate-spread | Negative: spread and coverage of a neural-network ensemble | No cuPhoton involved. Comparing the coverage with 95 percent instead of the 85.8 percent that five members and an exchangeable truth give |

Conformal prediction and classifier calibration are not negative cases with a
cuPhoton answer because 0.2.2 ships neither: a search of the 0.2.2 source and
docs for "conformal" returns nothing.

Positive prompts for cases 01 to 07 name cuPhoton and the CPU. Cases 02 and 04
state the subtraction settings (11 x 11 kernel, Gaussian widths 0.7 and 1.5
pixels of degree 2, constant background), as a user describing a pipeline
would. Five other kernel settings were tried on case 02 (kernels of 9, 13
and 15 pixels, a third Gaussian of 3.0 pixels with degrees 4, 3 and 2, and a
linear background): the flux stayed between 2935 and 2938 and the corrected
error at 66.1.
Cases 03, 06 and 07 say the image is background-subtracted, because
`forced_flux_at` subtracts a local sky by default (case 07 then reads 613.65
instead of 630.31). Prompts that ask for several numbers end with a request
for a short summary, and no case has more than five assertions.

### Ranges for the measured factor (cases 03 and 07)

A measured factor depends on which empty positions are used. The factor was
computed for 56 values of `count` from 40 to 4000 and for all empty positions.
Every sampling that used at least 100 positions gave 1.36 to 1.97 on case 03
and 0.57 to 0.87 on case 07. The assertion ranges are 1.3 to 2.1 (an error of
28.5 to 37 adu) and 0.5 to 0.9. Both reject the uncorrected answer. A reviewer's
sampling of case 03, all 5,175 interior centers farther than 17 pixels from the
source with one PSF stamp, gives 1.99265 and 35.6279 adu, inside both ranges.
Samplings with fewer than 100 positions can fall outside (1.11 from 73
positions on case 03, 0.42 from 55 on case 07). The exact factors of the two
noise models are 1.611 and 0.628.

In these two fixtures the variance is uniform across every empty window and
nothing is masked. One fixed PSF stamp therefore gives the same value as the
forced-flux pulls at the same positions (1.7309 on case 03).

### Fixed against matched weights (case 06)

`host_mosaic.fits` holds 49 stamps whose central 3 x 3 pixels carry 61 times
the background variance and one shared noise draw. The exact factors of that
noise model are 1.34 for the forced flux and 8.62 for fixed PSF weights. On the
48 control stamps the forced-flux pulls give 1.19 (robust), 1.20 (sample
variance) and 1.01 (interquartile range), and windows of 11 to 15 pixels give
1.19. Measured at the candidate's sub-pixel offset the controls give 1.62
(robust) and 1.11 (sample variance). The assertion range is 0.8 to 1.8. The
fixed-weight call gives 7.17. With 48 positions the factor is known to 0.4, so
this case separates the two weightings and does not separate a corrected from
an uncorrected error.

## Fixtures

`files/` holds 17 files, 645 KB in total. The largest are `host_mosaic.fits`
and `ref_field.fits` at 121 KB each. FITS files have an empty primary HDU and
`SCI` plus `VAR` (or `WHT`) image extensions in float32. No file name or
header carries a ground-truth value. The `WHT` extension of `diff_n0412.fits`
has no unit and no comment, so the scatter of `SCI` (7.3 adu, against 7.3 for
`1 / sqrt(WHT)` and 0.14 for `sqrt(WHT)`) decides what the map is.

| File | Content |
| --- | --- |
| `diff_n0412.fits` | 64 x 64 difference image, inverse-variance `WHT`, four zero-weight pixels holding 4000 |
| `ref_field.fits`, `epoch_a.fits`, `epoch_b.fits` | 120 x 120 reference and two 96 x 96 epochs (sub-pixel shift; 4 degree rotation), sky 100, gain 2, 30 stars, one new source of flux 3000 per epoch |
| `coadd_cut.fits`, `stack_cut.fits` | 96 x 96 white noise resampled by a sub-pixel shift with xRep Lanczos-3, with the per-pixel variance xRep returns. `stack_cut.fits` stores 2.6 times that variance |
| `host_mosaic.fits`, `control_centers.csv` | 119 x 119 mosaic of 49 stamps of 17 x 17 pixels, background sigma 5 adu, a correlated core of 61 times the background variance in each, a source of flux 900 in one stamp, and the centers of the other 48 |
| `stamp_c17.fits` | 31 x 31 dipole stamp whose variance rises from 30 to 630 under the dipole |
| `catalog_*.csv`, `summary_*.json` | error budgets, described below |
| `queue_wait_minutes.csv`, `ensemble_predictions.csv` | tables for the negative cases |

The budget tables of cases 08 to 10 are not from a full chain run. They are
the output of the chain's own step 8c, `transient_chain.uq.error_budget` from
`examples/transient-chain` of the cuPhoton source at tag v0.2.2, run with NumPy
on a synthetic scene (a 200 x 200 reference with 24 stars, a 7 x 7 kernel, five
single-source candidates, a half-pixel Lanczos-3 resampling, and masked
blocks). The fit terms come from `fit_single_sources` and `forced_flux_at` on
that scene. The CSV is an excerpt: it keeps the `positive_*` and `psf_flux`
columns and the flags. The dipole-center columns are left out because the
scene has no real dipoles. A stand-in center was passed to the budget and is
not written. The `sky_err_*` columns, the top-level summary keys (`uq_terms`,
`template_variance`, `psf_sigma_px`, `psf_sigma_source`) and the `single_*`
entries of the `uq` block are filled the way the chain's `worker.py` fills
them. The rest of the `uq` block is the function's return value with floats
rounded to six decimals. The disabled catalog of case 10 has `fit_model`
`dipole` on every row and `single_fitted` 0, because a disabled budget runs no
one-lobe refit.

## How the files were made and checked

The fixture generator and the script that recomputes every expected value are
kept with the skill's development sources, outside this directory. They are
not needed to check the shipped files. The generator is byte-reproducible: a
second run produced identical SHA-256 sums for all 17 files. The checking
script recomputes every expected value of `evals.json` with cuPhoton 0.2.2,
including the wrong values a shortcut gives, confirms that each quoted number
appears in the matching case, and fails on any mismatch. It also extracts the
two Python blocks of `SKILL.md` and the one of `references/BUDGET.md` and runs
them as written, on `ref_field.fits` with each epoch and on these inputs:

- One usable empty position, then none: no exception, `n` is 1 or 0, and the
  measured factor and its standard error are NaN.
- Four reference pixels holding 4000 with an infinite variance: as written the
  kernel sum is 0.9950, the flux 2936.8 and the corrected error 66.11. With the
  line that sets the reference image to NaN removed, they are 0.838, 2985.9
  and 63.07, with no warning.
- A source of 13,430 added on the reference star at (35.39, 54.79) of
  `epoch_a.fits`: as written the flux there is 13481.1 (53.6 without the
  source). With `fit_mask=keep` removed it is 11925.2, and the kernel sum
  rises from 0.992 to 1.048. The two kernel fit calls of `SKILL.md` add 77.8
  in quadrature to the star's error of 176.3, and 4.5 to the 66.09 of the
  fixture's own source.
- A position that is NaN and one off the grid beside the source: the first
  block returns NaN for both with `valid` false and keeps them out of the
  mask. The second raises `x and y must be finite` and `positions must lie
  inside the prepared output grid`.
- A position in the edge band: the closed form is NaN with `n_rotated` 0, and
  1.551 with `valid=noise.valid_mask` (`n_masked` 119).
- A reference cropped so that it does not cover the source: the resampling
  weights are all zero, the closed form is NaN with `n_rotated` 0, and
  `valid=` does not restore it.

## Check the shipped files

Each block runs from the skill directory (the one that holds `SKILL.md`) with
only `cuphoton==0.2.2` installed (Linux, Python 3.12 or newer). The lines
after each block are its output. Every case has fixtures, and the blocks print
every number an assertion grades.

Cases 01, 03, 06 and 07, forced fluxes on one image:

```python
import numpy as np
from astropy.io import fits
from cuphoton.xpois import (empirical_correlation_factor, empty_positions, forced_flux_at,
                            psf_weights, window_stamps)

def planes(name, second="VAR"):
    with fits.open(f"evals/files/{name}") as hdus:
        return hdus["SCI"].data.astype(float), hdus[second].data.astype(float)

def robust(pull):
    return (1.4826 * np.median(np.abs(pull - np.median(pull)))) ** 2

def measured(image, variance, xy, count=500):
    valid = np.isfinite(image) & np.isfinite(variance) & (variance > 0)
    scaled = image / np.sqrt(variance)
    empty, _ = empty_positions(valid, exclude_xy=xy, window=17, count=count, loud=(scaled, 5.0))
    whole = window_stamps(valid, empty, 17, fill=0).all(axis=(1, 2))
    blank = forced_flux_at(image, empty[whole], 1.5, window=17, variance=variance, local_sky=False)
    pull = (blank.flux / blank.flux_error)[blank.valid]
    return robust(pull), robust(pull) * np.sqrt(2 / (0.3675 * (pull.size - 1))), pull.size

sci, wht = planes("diff_n0412.fits", "WHT")
with np.errstate(divide="ignore"):
    var = 1 / wht
xy = np.array([[30.3, 33.6]])
right = forced_flux_at(sci, xy, 1.5, window=17, variance=var, local_sky=False)
wrong = forced_flux_at(sci, xy, 1.5, window=17, variance=wht, local_sky=False)
dead = np.argwhere(wht == 0)[:, ::-1]                       # (x, y) of the zero-weight pixels
near = dead[np.abs(dead - np.rint(xy)).max(axis=1) <= 8]    # the ones inside the 17 x 17 window
kept = forced_flux_at(sci, xy, 1.5, window=17, variance=np.where(wht > 0, var, np.median(var[wht > 0])),
                      local_sky=False)
print(f"01 flux {right.flux[0]:.1f} error {right.flux_error[0]:.2f}; WHT as variance: error "
      f"{wrong.flux_error[0]:.2f}; zero-weight pixels {len(dead)}, in the window {near.tolist()}; "
      f"flux with them kept {kept.flux[0]:.0f}")
for case, name, xy in (("03", "coadd_cut.fits", [[61.3, 47.8]]), ("07", "stack_cut.fits", [[40.6, 52.2]])):
    sci, var = planes(name)
    phot = forced_flux_at(sci, np.array(xy), 1.5, window=17, variance=var, local_sky=False)
    factor, se, n = measured(sci, var, np.array(xy))
    print(f"{case} flux {phot.flux[0]:.1f} error {phot.flux_error[0]:.2f}; factor {factor:.2f} +- {se:.2f} "
          f"from {n} positions; error times sqrt(factor) {phot.flux_error[0] * np.sqrt(factor):.1f}")
sci, var = planes("host_mosaic.fits")
controls = np.loadtxt("evals/files/control_centers.csv", delimiter=",", skiprows=1)[:, 1:]
phot = forced_flux_at(sci, np.array([[59.3, 58.8]]), 1.5, window=17, variance=var, local_sky=False)
blank = forced_flux_at(sci, controls, 1.5, window=17, variance=var, local_sky=False)
factor = robust(blank.flux / blank.flux_error)
fixed = float(empirical_correlation_factor(sci, var, psf_weights(1.5, 17), controls).factor)
print(f"06 flux {phot.flux[0]:.1f} error {phot.flux_error[0]:.2f}; forced-flux factor {factor:.2f} from "
      f"{len(controls)} stamps, error {phot.flux_error[0] * np.sqrt(factor):.1f}; fixed weights {fixed:.2f}, "
      f"error {phot.flux_error[0] * np.sqrt(fixed):.1f}")
```

```text
01 flux 1780.2 error 39.76; WHT as variance: error 0.76; zero-weight pixels 4, in the window [[28, 31], [31, 35], [32, 35]]; flux with them kept 9511
03 flux 394.7 error 25.24; factor 1.79 +- 0.24 from 306 positions; error times sqrt(factor) 33.8
07 flux 630.3 error 33.69; factor 0.66 +- 0.09 from 319 positions; error times sqrt(factor) 27.4
06 flux 923.6 error 48.88; forced-flux factor 1.19 from 48 stamps, error 53.3; fixed weights 7.17, error 130.9
```

Cases 02 and 04, the two Python blocks of `SKILL.md` as written:

```python
import re
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

blocks = re.findall(r"```python\n(.*?)```", open("SKILL.md").read(), re.S)

def planes(name):
    with fits.open(f"evals/files/{name}") as hdus:
        return hdus["SCI"].data.astype(float), hdus["VAR"].data.astype(float), hdus["SCI"].header

for case, epoch, xy in (("02", "epoch_a.fits", [[52.4, 40.7]]), ("04", "epoch_b.fits", [[47.8, 55.3]])):
    ref, ref_var, ref_header = planes("ref_field.fits")
    target, target_var, header = planes(epoch)
    ns = dict(ref=ref, ref_var=ref_var, target=target, target_var=target_var, ref_wcs=WCS(ref_header),
              target_wcs=WCS(header), psf_sigma=header["PSFSIG"], xy=np.array(xy))
    for block in blocks:
        exec(block, ns)
    print(f"{case} flux {ns['phot'].flux[0]:.1f} error {ns['phot'].flux_error[0]:.2f} closed form "
          f"{ns['closed'].factor[0]:.3f} n_rotated {ns['closed'].n_rotated} corrected error {ns['error'][0]:.2f}; "
          f"measured {ns['measured']:.2f} +- {ns['se']:.2f} from {ns['n']} positions")
    alone = ns["forced_flux_at"](ns["diff"], ns["xy"], ns["psf_sigma"], window=ns["size"], variance=target_var,
                                 local_sky=False)
    weights = ns["psf_weights"](ns["psf_sigma"], ns["size"], offset=ns["xy"] - np.rint(ns["xy"]))
    factor = ns["correlation_factor"](
        weights / ns["window_stamps"](target_var, ns["xy"], ns["size"]), kernel=ns["fit"].kernel,
        target_variance=target_var, reference_variance=ns["aligned"].variance, positions=ns["xy"],
        resampling_weights=ns["taps"].weights, residual_variance=target_var,
        is_translation=ns["taps"].is_translation).factor[0]
    print(f"{case} epoch variance alone: error {alone.flux_error[0]:.2f} closed form {factor:.3f} corrected error "
          f"{alone.flux_error[0] * np.sqrt(factor):.2f}; Jacobian off-diagonal {abs(ns['taps'].jacobian[0][0, 1]):.4f}")
```

```text
02 flux 2936.7 error 57.51 closed form 1.320 n_rotated 0 corrected error 66.09; measured 1.33 +- 0.19 from 283 positions
02 epoch variance alone: error 56.89 closed form 1.351 corrected error 66.13; Jacobian off-diagonal 0.0000
04 flux 3053.0 error 58.07 closed form nan n_rotated 1 corrected error nan; measured 1.83 +- 0.25 from 292 positions
04 epoch variance alone: error 57.28 closed form nan corrected error nan; Jacobian off-diagonal 0.0698
```

Case 05, the dipole fit with and without the plane:

```python
from astropy.io import fits
from cuphoton.xfit import GaussianDipoleModel, derived_dipole_quantities, fit_dipoles

with fits.open("evals/files/stamp_c17.fits") as hdus:
    sci, var = hdus["SCI"].data.astype(float), hdus["VAR"].data.astype(float)
model = GaussianDipoleModel(sci.shape)
for label, extra in (("with the plane", {"variance": var[None]}), ("without it", {})):
    fit = fit_dipoles(sci[None], model=model, backend="numpy", **extra)
    q = derived_dipole_quantities(fit)
    print(f"05 {label}: reduced chi-square {fit.reduced_chi_square[0]:.2f}, center errors "
          f"{q.center_x_error[0]:.3f} {q.center_y_error[0]:.3f}")
```

```text
05 with the plane: reduced chi-square 0.98, center errors 0.036 0.041
05 without it: reduced chi-square 105.35, center errors 0.017 0.020
```

Cases 08 to 10, the budget tables (standard library only):

```python
import csv
import json

def load(tag):
    with open(f"evals/files/catalog_{tag}_S2.csv") as f:
        rows = list(csv.DictReader(f))
    with open(f"evals/files/summary_{tag}_S2.json") as f:
        return rows, json.load(f)

rows, summary = load("v0518")
correlation = summary["uq"]["correlation"]
print("08", [(r["psf_flux"], r["psf_flux_err"], r["psf_flux_err_fit"], r["psf_flux_err_kmatch"]) for r in rows[1:3]])
print("08", summary["uq_terms"], summary["uq"]["excluded"], "measured", correlation["measured"]["psf_flux"],
      "se", correlation["measured_se"]["psf_flux"], "source", correlation["source"]["psf_flux"])
print("08 kfit", [r["psf_flux_err_kfit"] for r in rows[1:3]], "candidate 2 fit term times sqrt(measured)",
      round(float(rows[2]["psf_flux_err_fit"]) * correlation["measured"]["psf_flux"] ** 0.5, 2))
rows, summary = load("v0731")
keys = ("psf_flux", "psf_flux_err", "psf_flux_err_fit", "positive_x_err", "positive_y_err", "uq_valid",
        "uq_window_masked", "sky_err_arcsec")
for r in rows[3:5]:
    print("09", r["candidate_id"], [r[k] for k in keys])
print("09 invalid_window", summary["uq"]["invalid_window"], "undefined_factor", summary["uq"]["undefined_factor"])
rows, summary = load("v0902")
same = all(r[f"{q}_err"] == r[f"{q}_err_fit"] for r in rows for q in ("positive_x", "positive_y", "psf_flux"))
print("10", summary["uq"], {r["fit_model"] for r in rows}, {r["uq_valid"] for r in rows}, "err equals err_fit:", same)
```

```text
08 [('4499.77', '546.991', '19.1425', '546.639'), ('2536.7', '19.1535', '19.1425', '1.08096e-05')]
08 ['fit', 'kfit', 'kmatch', 'mis'] {'corr': 'no reference variance plane'} measured 1.378384 se 0.130731 source None
08 kfit ['4.31316', '0.650313'] candidate 2 fit term times sqrt(measured) 22.47
09 cu-v0731-S2-3 ['4023.69', 'NaN', '19.9427', 'NaN', 'NaN', 'False', 'False', '0.04']
09 cu-v0731-S2-4 ['1216.08', '22.7648', '19.1426', '0.148711', '0.164667', 'True', 'True', '0.04']
09 invalid_window 1 undefined_factor 0
10 {'terms': ['fit'], 'excluded': {}, 'disabled': True, 'single_candidates': 5, 'single_fitted': 0, 'single_fallback': 0, 'single_model': None} {'dipole'} {'True'} err equals err_fit: True
```

Cases 11 and 12, the negative cases (NumPy and SciPy, which cuPhoton installs):

```python
import numpy as np
from scipy import stats

wait = np.loadtxt("evals/files/queue_wait_minutes.csv", delimiter=",", skiprows=1)[:, 1]
medians = np.median(np.random.default_rng(0).choice(wait, (20000, wait.size)), axis=1)
print(f"11 rows {wait.size} median {np.median(wait):.3f} interval {np.percentile(medians, [2.5, 97.5]).round(2)}")
table = np.loadtxt("evals/files/ensemble_predictions.csv", delimiter=",", skiprows=1)
truth, members = table[:, 1], table[:, 2:]
mean, spread = members.mean(axis=1), members.std(axis=1, ddof=1)
inside = np.abs(truth - mean) <= 2 * spread
ideal = 1 - 2 * stats.t.sf(2 / np.sqrt(1 + 1 / 5), 4)     # the truth is one more draw of the members' distribution
fixed = 1 - 2 * stats.t.sf(2 / np.sqrt(1 / 5), 4)         # the members scatter about a fixed truth
print(f"12 case 7 mean {mean[7]:.4f} spread {spread[7]:.4f}; inside {inside.sum()} of {inside.size} "
      f"({inside.mean():.3f}); mean error {(mean - truth).mean():.4f}; exchangeable truth {ideal:.4f}; "
      f"fixed truth {fixed:.4f}")
```

```text
11 rows 200 median 3.805 interval [3.35 4.2 ]
12 case 7 mean 0.6368 spread 0.0222; inside 87 of 120 (0.725); mean error 0.0219; exchangeable truth 0.8581; fixed truth 0.9889
```

## What was verified by execution, and what is doc-derived

Verified by running 0.2.2 on CPU:

- Both code blocks of `SKILL.md`, run as written on `ref_field.fits` with
  `epoch_a.fits` and with `epoch_b.fits`, and the block of
  `references/BUDGET.md` on `catalog_v0731_S2.csv`.
- The install probe and the two install commands of `SKILL.md`. On Python 3.11
  pip reports `No matching distribution found for cuphoton==0.2.2`.
- The code of `docs/guide/uncertainty.qmd` in the cuPhoton source (every
  evaluated block). Its example measures the factor with fixed PSF stamps and
  says that inverse-variance weighting changes the weights, the effect case 06
  probes.
- `fit_single_sources` and `forced_psf_photometry` require `variance`.
  `fit_dipoles` rejects `backend="cpu"` (`unsupported xFit backend 'cpu';
  expected auto, numpy, cupy, cutile, or native`) and scales the covariance by
  the reduced chi-square without a variance plane.
- What each call does with a pixel whose variance is infinite, NaN or zero:
  `forced_flux_at`, `forced_psf_photometry` and `fit_single_sources` drop it,
  `solve_constant_kernel` drops a non-finite target pixel and raises on a
  zero, and `fit_dipoles` raises without `mask=`. A bad reference pixel
  reaches the kernel fit unless the reference image is NaN there.
- `correlation_factor` returns NaN with `n_rotated = 1` on the rotated pair,
  NaN with `n_rotated = 0` in the edge band and a finite value there with
  `valid=`, and NaN with all-zero resampling weights whatever `valid=` holds.
- On the base install `repeat_catalogs.py --help` and `compare_catalogs.py
  --help` fail with `ModuleNotFoundError: No module named 'pandas'`. With
  `cuphoton[catalog]==0.2.2` both print their usage, and `compare_catalogs.py`
  on two synthetic catalogs wrote counts, match fractions and largest relative
  differences only. No case runs them, so `scripts/requirements.txt` stays
  `cuphoton==0.2.2`.
- The `uq` defaults, the rejection of one sky key without the other, the
  rejection of `uq.correlation_positions` below 20, the `--set` override, the
  exclusion reasons and the terms each one removes, the disabled-budget
  summary, the causes of a NaN `<q>_err` with their counts
  (`invalid_window`, `center_reach_exceeded`, `undefined_factor`), and the
  behavior of `uq_valid`, `uq_window_masked` and `masked_window`, through
  `transient_chain.config` and `transient_chain.uq` on CPU. The example's
  `tests/test_uq.py` passes on CPU (65 tests).

Simulations behind numbers in `SKILL.md` (256 x 256 frames, an xRep Lanczos-3
shift of the reference noise, a Gaussian kernel of 1 pixel, PSF sigma 1.5,
500 requested positions):

- A bright reference source under the candidate, 2,000 realizations: the
  forced flux has a factor of 11.85, the closed form gives 11.58 and the
  background measurement 2.17. A candidate's own photon noise does the
  opposite (1.09 true, 1.09 closed form, 2.16 background).
- On a 96 x 96 frame the measured factor scattered by 0.414 against a nominal
  standard error of 0.285 at 308 positions, a ratio of 1.45.
- Where the variance varies ninefold inside every window, a loud-pixel rule on
  the raw image kept 286 positions on average (63 at worst) and read 1.5
  percent low. On the standardized image it kept 388 and read 0.2 percent low.
- The rule for which factor to quote, 400 realizations each. With a correct
  closed form the measured factor exceeded the median closed form at the same
  empty positions by two standard errors in 3 runs. With photon noise at the
  candidates it did so in 2 runs, and in all 400 when compared with the
  candidates' own closed form instead. With correlated target noise, which the
  closed form does not model (2.17 against a true 7.53), it did so in all 400,
  and the quoted factor left a pull variance of 1.02.
- A position factor of 0.52 for a 0.8 pixel PSF on noise smoothed by a 3 pixel
  Gaussian, computed exactly with a correct variance plane.

Simulations on pairs with the noise model of the pair fixtures (a 128 x 128
target, a 168 x 168 reference, 40 stars, a new source of 3,000 unless stated,
both blocks of `SKILL.md` as written, 2,000 realizations each):

- A changed source inside the kernel fit. A source of 30,000 on a reference
  source of 60,000 read 26,048 with `fit_mask=keep` removed (13.2 percent
  low, 13.9 standard errors, kernel sum 1.068) and 30,117 as written. On blank
  sky the two readings differ by 0.16 percent.
- The kernel fit term. Under reference sources of 20,000, 60,000 and 200,000
  the pull widths were 1.05, 1.14 and 1.39 with the closed form alone and
  1.02, 1.03 and 1.02 with `kernel_fit_variance` added (sampling error 0.016).
  The mean flux was high by 44, 119 and 367, about 0.2 percent of the
  reference flux.
- A sky ramp of one pixel sigma to each side of the target frame: the measured
  factor was 11.68 against a median closed form of 1.60 with a constant
  background, and 1.58 with `background_degree=1`. A ramp of 0.3 sigma gave
  2.22 and passed the two standard error rule in 60 percent of runs.
- A reference without a variance plane, zeros passed in its place and the
  guard line deleted: the closed form returned exactly 1 and left a pull width
  of 1.17. The measured factor was 1.66 and left 0.91.

Doc-derived, not run (they need a GPU chain run or real repeated exposures):

- The `mis` and `kmatch` input requirements that depend on the refine stage
  (`align.refine`, the star finder, a template on its own grid).
- The `single_*` summary entries, the `source_*` columns,
  `uq.single_source_refit`, the skipped one-lobe refit of a disabled budget,
  and the NaN `psf_flux` term columns where forced photometry did not run.
  These rest on reading `worker.py`, `uq.py` and `catalog.py` at the tag.
- The report layout of `repeat_catalogs.py`, and the generic adapter's
  variance keys (`variance_path_key`, `variance_hdu`, `variance_kind`).

## Known limits

- CPU only. The CuPy paths are not exercised.
- Pinned to `cuphoton==0.2.2`. The error budget is marked experimental
  upstream, so column names and keys may change in later releases.
- Small synthetic fields: Gaussian PSFs, independent Gaussian input noise, TAN
  WCS. Measured factors on 96 pixel images carry a sampling error of 10 to 20
  percent, which the assertion ranges allow for.
- The `uq` configuration keys other than `uq.enabled` are not probed. Writing
  a launch configuration belongs to `cuphoton-run-transient-chain`.

## Discrepancies found in the 0.2.2 material

Paths are in the cuPhoton source at tag v0.2.2.

- `docs/guide/uncertainty.qmd` links two pages on the `main` branch, not the
  tag. The skill links the tag.
- `docs/uncertainty-quantification.md` omits `uq.rotated_grid` and
  `uq.corr_measured` from its list of summary counts. `uq.py` writes both.
- `docs/uncertainty-quantification.md` says the report of
  `compare_catalogs.py` "gives position and parameter differences" to divide by
  both catalogs' errors. The script writes one row per detector-exposure with
  counts, match fractions and the largest relative difference of the dipole
  parameters, and no flux, error or per-row difference.
