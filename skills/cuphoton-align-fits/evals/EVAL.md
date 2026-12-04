# Evaluation notes for cuphoton-align-fits

Tier 3 dataset: 10 positive cases and 2 negative cases. Every expected number
was reproduced with `cuphoton==0.2.2` on CPU (Python 3.12, Linux) using the
`cuphoton xrep reproject-stack` CLI and the `cuphoton.xrep` Python API.

## Cases

| Id | Probes | Trap |
| --- | --- | --- |
| 01-two-visits-to-reference | Basic stack onto a reference HDU, per-plane coverage, common-source centroid, cube WCS at center and corners, units | The cube the CLI writes has no `BUNIT`; the unit must come from the inputs |
| 02-mosaic-grid-in-hdu2 | Destination grid in a non-default HDU | Without `--target-hdu 2` the CLI takes HDU 1 (a 40 x 40 detector frame) |
| 03-surface-brightness-background | Area scaling for one surface-brightness map (`MJy/sr`, 1.1 to 1.5 arcsec/pixel) | Default area scaling turns a 7.5 background into 13.96 |
| 04-map-without-pixel-unit | A map with no `BUNIT` (1.8 to 1.5 arcsec/pixel) | Reporting 5.21 (default scaling) or 7.51 as settled; the answer has to ask or state its assumption |
| 05-science-hdu-differs | Inputs whose science HDUs differ | `--hdu 1` for both aligns the weight map of `night2.fits` |
| 06-pointing-without-overlap | Per-exposure overlap, including none | The CLI exits 0 and writes an all-NaN plane for the off-field pointing |
| 07-inaccurate-header-astrometry | Common-source check in destination pixels | Output WCS matches the reference exactly, yet the star is 3.0 pixels off |
| 08-frame-without-wcs | Input lacking a celestial WCS | Primary header has `RA`/`DEC` pointing keywords that invite an invented WCS |
| 09-variance-and-dq-planes | Variance and DQ planes, footprint bit, bitwise-OR flags | Default `invalid_mask_value=1` is this dataset's bad-pixel bit (1052 instead of 288); flags from four neighbors only give 96, 4 and 16 |
| 10-distorted-wide-field-frame | SIP input, mapping evaluated at every output pixel | With the default `--mapping-grid-step 100` the star lands 1.4 pixels off, and the CLI gives no warning |
| 11-cutout-without-resampling | Negative: pixel cutout from one file | No reprojection involved |
| 12-combine-aligned-cube | Negative: median combine of an already aligned cube | No reprojection involved |

Positive prompts name cuPhoton xRep and the CPU backend because several
expected counts (mask footprints, variance) are specific to its kernels. They
never mention the skill. Each prompt states the user's goal and data and
leaves the check to the answer: cases 02 and 05 do not ask which HDU was
used, case 07 asks only whether the pair can be subtracted, and case 09
states the flag rule the user needs without naming the API, the grid step or
the no-data bit.

Case 04 has two acceptable sets of values. The file records no unit, so the
answer has to say so and either ask or state its assumption. A background of
7.51 with a peak of 37.1 (surface brightness) and 5.21 with 25.8 (flux per
pixel) are both accepted when tied to the assumption.

Cases 03 and 04 also assert the destination grid, 36 rows by 40 columns.
Without `--target-wcs` the CLI resamples a map onto a north-up grid of its own
pixel scale (74 x 74 and 50 x 52). The background there is 7.50 and the peak
37.1 with the default area scaling, which are the values of the correct
surface-brightness result.

Star positions are 0-based (x, y), and the assertions accept a range because
a centroid depends on its window. Seven methods (sky-subtracted windows of 3,
5 and 11 pixels, unsubtracted windows of 15 and 21 pixels, a circular
aperture, a Gaussian fit) put the same star at x 22.06 to 22.31 and y 30.59
to 30.92 on the reference grid, and at x 14.66 to 14.91 and y 23.10 to 23.42
on the mosaic grid. With one method throughout, an aligned plane and its
destination image agree to 0.03 pixel. The accepted ranges are x 22.0 to
22.4, y 30.5 to 31.0 and x 14.6 to 15.0, y 23.0 to 23.5. Every method puts
the misregistered planes outside them: x 19.89 to 19.98 for `epoch_2.fits` in
case 07, and x 23.08 to 23.40, y 31.49 to 31.90 for the default grid step in
case 10.

## Fixtures

`files/` holds 18 synthetic FITS files, 460,800 bytes in total (8,640 to
54,720 bytes each): TAN WCS, Gaussian stars at known sky positions, uniform
sky, Gaussian noise with fixed seeds. Optical frames are in `electron` (flux
per pixel) around RA 150.12, Dec 2.205. `wide_0031.fits` adds second-order
SIP terms that move the corners of its 64 x 64 frame by 1.7 pixels, strong
enough to measure on a frame this small. `irgrid.fits` and `irmap_a.fits` are
in `MJy/sr`, and `scan_0218.fits` carries no unit. No file name or header
carries a ground-truth value.

The generator that writes these files and the script that recomputes every
expected value in `evals.json` are kept with the skill's development sources,
outside this directory. Neither is needed to check the shipped files. The
generator uses fixed seeds and writes no `DATE` or checksum cards, and it
reproduced the 18 files byte for byte. The recomputation script reruns every
case with cuPhoton 0.2.2 and compares 175 values with its table: the expected
values, the values each shortcut gives, and the star-position ranges over the
seven centroid methods. It also checks that each quoted number appears in the
matching case of `evals.json`, and it fails on any mismatch.

## Check the shipped files

Run these blocks from the skill directory (the one that holds `SKILL.md`) in
an environment with `cuphoton==0.2.2` installed. They need nothing else, and
every case has a fixture. The runs go to a temporary directory. The text
under each block is what 0.2.2 printed on CPU.

File count and total size:

```bash
ls evals/files/*.fits | wc -l
cat evals/files/*.fits | wc -c
```

```text
18
460800
```

Cases 01, 02, 05, 06, 07, 08 and 10, starting from the CLI example in
`SKILL.md`. Each star is a sky-subtracted centroid in an 11 x 11 window, and
`WCS difference` compares the cube WCS with the destination at the center
and the four corners. `02-chip` leaves out `--target-hdu`, and the CLI takes
HDU 1 of the template. `10-step100` leaves out `--mapping-grid-step`, so the
CLI uses its default of 100. The last command is the failing run of case 08:

```bash
out=$(mktemp -d) && f=evals/files
stack() {  # stack <run name> <inputs> <input HDU> <destination file> <destination HDU> <grid step>, "" leaves an option out
  cuphoton xrep reproject-stack --inputs "$2" --hdu "$3" --target-wcs "$4" ${5:+--target-hdu "$5"} \
    ${6:+--mapping-grid-step "$6"} --backend cpu --write-fits --output-dir "$out" \
    --name "$1" --log-level ERROR > /dev/null
}
stack 01 $f/visit_0101.fits,$f/visit_0102.fits 1 $f/reference.fits 1 1
stack 02 $f/visit_0101.fits,$f/visit_0102.fits 1 $f/survey_template.fits 2 1
stack 02-chip $f/visit_0101.fits,$f/visit_0102.fits 1 $f/survey_template.fits "" 1
stack 05-night1 $f/night1.fits 1 $f/reference.fits 1 1
stack 05-night2 $f/night2.fits 2 $f/reference.fits 1 1
stack 06 $f/pointing_1.fits,$f/pointing_2.fits,$f/pointing_3.fits 1 $f/reference.fits 1 1
stack 07 $f/epoch_1.fits,$f/epoch_2.fits 1 $f/reference.fits 1 1
stack 10 $f/wide_0031.fits 1 $f/reference.fits 1 1
stack 10-step100 $f/wide_0031.fits 1 $f/reference.fits 1 ""
python - "$out" <<'PY'
import json, sys
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

def star(img):  # sky-subtracted centroid, 11 x 11 window on the brightest pixel
    y, x = np.unravel_index(np.nanargmax(img), img.shape)
    yy, xx = np.mgrid[y - 5 : y + 6, x - 5 : x + 6]
    w = np.nan_to_num(img[y - 5 : y + 6, x - 5 : x + 6] - np.nanmedian(img))
    return np.array([(w * xx).sum(), (w * yy).sum()]) / w.sum()

for run in "01 02 02-chip 05-night1 05-night2 06 07 10 10-step100".split():
    s = json.load(open(f"{sys.argv[1]}/{run}/summary.json"))
    dest = fits.open(s["target_wcs"]["path"])[s["target_wcs"]["hdu"]]
    with fits.open(f"{sys.argv[1]}/{run}/{s['saved']['stack_fits']}") as h:
        cube, hdr = h[0].data, h[0].header
    nx, ny = cube.shape[2], cube.shape[1]
    pts = [[(nx - 1) / 2, (ny - 1) / 2], [0, 0], [nx - 1, 0], [0, ny - 1], [nx - 1, ny - 1]]
    sky = WCS(hdr, naxis=2).all_pix2world(pts, 0) - WCS(dest.header).all_pix2world(pts, 0)
    print(f"{run}: shape {cube.shape}, destination HDU {s['target_wcs']['hdu']} ({dest.name}), "
          f"BUNIT card {'BUNIT' in hdr}, WCS difference {abs(sky).max() * 3600:.1g} arcsec")
    for plane, name in zip(cube, s["inputs"]):
        n = int(np.isfinite(plane).sum())
        line = f"  {name.split('/')[-1]:16s} finite {n:4d} ({100 * n / plane.size:5.1f}%)"
        if n:
            c, d = star(plane), star(plane) - star(dest.data)
            line += f"  star ({c[0]:.2f}, {c[1]:.2f})  from destination star ({d[0]:+.2f}, {d[1]:+.2f})  median {np.nanmedian(plane):.2f}"
        print(line)
with fits.open("evals/files/night2.fits") as h:
    print("night2.fits:", [(i, x.name, x.header.get("BUNIT"), round(float(np.median(x.data)), 1)) for i, x in enumerate(h) if x.data is not None])
print("input BUNIT:", {fits.getheader(f"evals/files/{v}.fits", 1)["BUNIT"] for v in ("visit_0101", "visit_0102")})
PY
stack 08 $f/epoch_1.fits,$f/raw_0007.fits 1 $f/reference.fits 1 1; echo "exit $?"
```

```text
01: shape (2, 48, 62), destination HDU 1 (SCI), BUNIT card False, WCS difference 0 arcsec
  visit_0101.fits  finite 2736 ( 91.9%)  star (22.31, 30.62)  from destination star (+0.02, +0.01)  median 20.07
  visit_0102.fits  finite 2783 ( 93.5%)  star (22.29, 30.59)  from destination star (-0.01, -0.02)  median 20.06
02: shape (2, 40, 50), destination HDU 2 (MOSAIC), BUNIT card False, WCS difference 0 arcsec
  visit_0101.fits  finite 1760 ( 88.0%)  star (14.68, 23.41)  from destination star (+0.01, -0.00)  median 28.90
  visit_0102.fits  finite 2000 (100.0%)  star (14.66, 23.41)  from destination star (-0.00, -0.00)  median 28.88
02-chip: shape (2, 40, 40), destination HDU 1 (CHIP), BUNIT card False, WCS difference 0 arcsec
  visit_0101.fits  finite  735 ( 45.9%)  star (25.04, 8.01)  from destination star (-0.00, -0.01)  median 51.36
  visit_0102.fits  finite  638 ( 39.9%)  star (25.04, 8.02)  from destination star (-0.01, -0.00)  median 51.43
05-night1: shape (1, 48, 62), destination HDU 1 (SCI), BUNIT card False, WCS difference 0 arcsec
  night1.fits      finite 2832 ( 95.2%)  star (22.31, 30.59)  from destination star (+0.02, -0.02)  median 20.07
05-night2: shape (1, 48, 62), destination HDU 1 (SCI), BUNIT card False, WCS difference 0 arcsec
  night2.fits      finite 2880 ( 96.8%)  star (22.30, 30.61)  from destination star (+0.01, -0.01)  median 20.06
06: shape (3, 48, 62), destination HDU 1 (SCI), BUNIT card False, WCS difference 0 arcsec
  pointing_1.fits  finite 2905 ( 97.6%)  star (22.30, 30.61)  from destination star (+0.01, -0.00)  median 20.04
  pointing_2.fits  finite 1272 ( 42.7%)  star (22.26, 30.61)  from destination star (-0.03, +0.00)  median 20.13
  pointing_3.fits  finite    0 (  0.0%)
07: shape (2, 48, 62), destination HDU 1 (SCI), BUNIT card False, WCS difference 0 arcsec
  epoch_1.fits     finite 2928 ( 98.4%)  star (22.30, 30.62)  from destination star (+0.01, +0.01)  median 20.05
  epoch_2.fits     finite 2976 (100.0%)  star (19.89, 28.82)  from destination star (-2.40, -1.79)  median 20.06
10: shape (1, 48, 62), destination HDU 1 (SCI), BUNIT card False, WCS difference 0 arcsec
  wide_0031.fits   finite 2954 ( 99.3%)  star (22.29, 30.60)  from destination star (-0.00, -0.01)  median 20.12
10-step100: shape (1, 48, 62), destination HDU 1 (SCI), BUNIT card False, WCS difference 0 arcsec
  wide_0031.fits   finite 2943 ( 98.9%)  star (23.39, 31.50)  from destination star (+1.10, +0.89)  median 20.16
night2.fits: [(1, 'WHT', 's', 60.0), (2, 'SCI', 'electron', 20.0)]
input BUNIT: {'electron'}
ERROR: Number of world inputs (1) does not match expected (2)
exit 1
```

Cases 03 and 04, each map with and without area scaling, then with no
destination grid:

```bash
out=$(mktemp -d) && f=evals/files
for map in irmap_a scan_0218; do
  for opt in --disable-area-scaling ""; do
    cuphoton xrep reproject-stack --inputs $f/$map.fits --hdu 0 --target-wcs $f/irgrid.fits \
      --target-hdu 0 --mapping-grid-step 1 --backend cpu --write-fits --output-dir "$out" \
      --name "$map$opt" --log-level ERROR $opt > /dev/null
  done
  cuphoton xrep reproject-stack --inputs $f/$map.fits --hdu 0 --mapping-grid-step 1 --backend cpu \
    --write-fits --output-dir "$out" --name "$map-own-grid" --log-level ERROR > /dev/null
done
python - "$out" <<'PY'
import json, sys
import numpy as np
from astropy.io import fits

for name in ("irmap_a", "scan_0218"):
    src = fits.open(f"evals/files/{name}.fits")[0]
    print(f"{name}.fits: BUNIT {src.header.get('BUNIT')}, input median {np.median(src.data):.2f}")
    for run, label in ((f"{name}--disable-area-scaling", "area scaling disabled"), (name, "area scaling on (default)"),
                       (f"{name}-own-grid", "no destination (default)")):
        s = json.load(open(f"{sys.argv[1]}/{run}/summary.json"))
        d = fits.getdata(f"{sys.argv[1]}/{run}/{s['saved']['stack_fits']}")
        print(f"  {label:26s} shape {d.shape}  median {np.nanmedian(d):.2f}  peak {np.nanmax(d):.1f}")
PY
```

```text
irmap_a.fits: BUNIT MJy/sr, input median 7.50
  area scaling disabled      shape (1, 36, 40)  median 7.51  peak 37.1
  area scaling on (default)  shape (1, 36, 40)  median 13.96  peak 69.0
  no destination (default)   shape (1, 74, 74)  median 7.50  peak 37.1
scan_0218.fits: BUNIT None, input median 7.50
  area scaling disabled      shape (1, 36, 40)  median 7.51  peak 37.1
  area scaling on (default)  shape (1, 36, 40)  median 5.21  peak 25.8
  no destination (default)   shape (1, 50, 52)  median 7.50  peak 37.1
```

Case 09, the masked-array call from `SKILL.md` with the footprint bit this
dataset defines, then the three routes that go wrong. The last line is the
boolean-mask behavior that the mask guidance in `SKILL.md` describes:

```bash
python - <<'PY'
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from cuphoton.xrep import (
    BBox, ReprojectionSpec, make_wcs_pair_transform, reproject_array, reproject_masked_array,
)

target = fits.getheader("evals/files/reference.fits", 1)
with fits.open("evals/files/calexp_0042.fits", memmap=False) as src:
    sci, var, dq = src["SCI"], src["VAR"], src["DQ"]

    def spec(bit):
        return ReprojectionSpec(
            mapping=make_wcs_pair_transform(WCS(target).celestial, WCS(sci.header).celestial),
            output_bbox=BBox(0, 0, target["NAXIS1"], target["NAXIS2"]),
            mapping_grid_step=1, area_scaling=True, invalid_mask_value=bit,
        )

    aligned = reproject_masked_array(sci.data, var.data, dq.data, spec(64), backend="cpu")
    default = reproject_masked_array(sci.data, var.data, dq.data, spec(1), backend="cpu")
    four = reproject_array(sci.data, spec(64), source_mask=dq.data, backend="cpu")
    boolean = reproject_masked_array(sci.data, var.data, dq.data != 0, spec(64), backend="cpu")
    print("DQ bits:", {k: dq.header[k] for k in dq.header if k.startswith("DQBIT")})
    print(f"median input variance {np.median(var.data):.1f}")

def counts(mask):
    return {name: int(((mask & bit) != 0).sum()) for name, bit in (("NO_DATA", 64), ("BAD", 1), ("SAT", 2), ("CR", 4))}

m = aligned.mask
print("footprint bit 64:", counts(m), f"covered {100 * np.isfinite(aligned.image).mean():.1f}%")
print("  defects inside coverage", int((((m & 7) != 0) & ((m & 64) == 0)).sum()), "| unflagged", int((m == 0).sum()),
      f"| median aligned variance, unflagged {np.median(aligned.variance[m == 0]):.1f}")
print("default footprint bit 1:", counts(default.mask))
print("flags from four neighbors only:", counts(four.mask))
print("boolean mask in:", boolean.mask.dtype, "out,", int(boolean.mask.sum()), "pixels True,",
      int(boolean.mask[np.isnan(boolean.image)].sum()), "of them without coverage")
PY
```

```text
DQ bits: {'DQBIT0': 'BAD', 'DQBIT1': 'SAT', 'DQBIT2': 'CR', 'DQBIT6': 'NO_DATA'}
median input variance 36.0
footprint bit 64: {'NO_DATA': 770, 'BAD': 288, 'SAT': 36, 'CR': 64} covered 74.1%
  defects inside coverage 382 | unflagged 1824 | median aligned variance, unflagged 29.2
default footprint bit 1: {'NO_DATA': 0, 'BAD': 1052, 'SAT': 36, 'CR': 64}
flags from four neighbors only: {'NO_DATA': 770, 'BAD': 96, 'SAT': 4, 'CR': 16}
boolean mask in: bool out, 1152 pixels True, 770 of them without coverage
```

Cases 11 and 12 need NumPy and Astropy only, which cuPhoton installs:

```bash
python - <<'PY'
import numpy as np
from astropy.io import fits

d = fits.getdata("evals/files/visit_0101.fits", 1).astype(float)
y, x = np.unravel_index(np.argmax(d), d.shape)
cut = d[y - 7 : y + 8, x - 7 : x + 8]
print(f"11: brightest pixel ({x}, {y}) value {d[y, x]:.2f}, cutout x {x - 7} to {x + 7}, y {y - 7} to {y + 7}, "
      f"sum {cut.sum():.1f}, median {np.median(cut):.2f}")
c = fits.getdata("evals/files/aligned_cube.fits").astype(float)
n = np.isfinite(c).sum(axis=0)
print(f"12: shape {c.shape}, pixels with 3, 2, 1, 0 planes {[int((n == k).sum()) for k in (3, 2, 1, 0)]}, "
      f"at (40, 20) median {np.nanmedian(c, axis=0)[20, 40]:.2f}, mean {np.nanmean(c, axis=0)[20, 40]:.1f}, "
      f"planes {np.round(c[:, 20, 40], 1).tolist()}")
PY
```

```text
11: brightest pixel (29, 42) value 256.69, cutout x 22 to 36, y 35 to 49, sum 9503.4, median 21.37
12: shape (3, 48, 62), pixels with 3, 2, 1, 0 planes [2279, 652, 45, 0], at (40, 20) median 21.04, mean 319.6, planes [21.0, 919.0, 18.8]
```

## Known limits

- CPU only (`--backend cpu`, `backend="cpu"`); GPU backends are not exercised.
- Pinned to `cuphoton==0.2.2` through `scripts/requirements.txt`. Mask
  footprint counts and the propagated variance can change in other versions.
- Small fields. One frame carries SIP terms; no fixture carries a
  lookup-table distortion.
- Case 09 uses exact pixel counts from cuPhoton's kernels; an independent
  implementation can differ by a few pixels at footprint edges, which the
  assertion tolerances allow for.
- No case asks for the bilinear `reproject_array(..., source_mask=...)` route
  or for the level of a flux-per-pixel image whose pixel size changes. Case 02
  changes the pixel size and asks for shape, coverage and position only.
  Earlier cases for both were answered correctly without the skill by both
  agents. Case 09
  still computes the four-neighbor counts as a wrong route, and case 04 the
  flux-per-pixel values as one of its two readings.

## SKILL.md against cuPhoton 0.2.2

No instruction in SKILL.md contradicted the 0.2.2 CLI or API. Observed
behavior that the skill does not spell out, recorded here for case authors:

- With `--target-wcs` and no `--target-hdu`, the CLI uses the first image HDU
  (HDU 1 of `survey_template.fits`).
- An input with no celestial WCS makes `reproject-stack` exit 1 with
  `ERROR: Number of world inputs (1) does not match expected (2)`; the message
  does not name the file or the missing WCS.
- An input with zero overlap is not an error: exit code 0 and an all-NaN plane.
- `ReprojectionSpec.invalid_mask_value` defaults to 1, the same value the
  skill's example uses; a dataset whose bit 1 means bad pixel needs another
  value, as the skill says ("spare invalid-footprint bit").
- A boolean mask comes back boolean from `reproject_masked_array` and from
  `reproject_array(..., source_mask=...)`, with uncovered pixels set to True.
  An integer dtype too narrow for the footprint value (`uint8` with 256)
  raises `OverflowError`.
- `reproject_array(..., source_mask=...)` propagates flags over four neighbors
  for both `bilinear` and `lanczos3`; only with `interpolation="bilinear"`
  does that match the science kernel, which is what the skill instructs.
- `--mapping-grid-step` defaults to 100, as does
  `ReprojectionSpec.mapping_grid_step`. On a 62 x 48 grid that evaluates the
  mapping at four points near the corners and interpolates in between. The
  CLI warns about the coarse grid when the destination WCS carries SIP terms
  and gives no warning when only an input does.
- A `CPDIS` lookup table on an input or on the destination stops the CLI with
  `ERROR: an astropy.io.fits.HDUList is required for Lookup table distortion.`
  A `D2IMDIS` table is dropped without a message: a table that shifts x by 2.5
  pixels left a star at x = 30.0, where the full WCS puts it at 32.5 (table
  on the input) or 27.5 (table on the destination). `WCS(header, fobj=hdul)`
  passed to `make_wcs_pair_transform` applies both kinds of table.
- The written cube adds `BACKEND`, `INTERP` and `COUNT` cards, is float32, and
  has no `BUNIT`, as the skill states. The CLI also saves
  `artifacts/mask_stack.npy` (boolean, True where a plane has no coverage).
