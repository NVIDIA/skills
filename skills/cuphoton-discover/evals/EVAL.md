# Eval notes: cuphoton-discover

Developer notes for the Tier 3 dataset in `evals.json`. Target: the
published `cuphoton==0.2.2` wheel and the `v0.2.2` source tree.

## What the cases probe

Every case is a routing question. The agent answers by inspecting the
installed package (`cuphoton --help`, group help, `__all__`, package
metadata) and the tag-pinned repository tree. No case uses fixture files:
each sets `"files": []` and `evals/files/` does not exist.

| Case | Probes | Trap |
|---|---|---|
| `01-find-what-changed` | chaining order read, xRep, xPois, detect, xFit, optional xScan; variance-aware alignment; CPU capability | xScan sounds like the detector, but detection is a Python step in xPois; `xrep reproject-stack` writes image planes and drops the variance of the pair; the whole chain through measurement runs on the base CPU install |
| `02-gpu-decode-rice-mosaic` | FITS reader, xDR formats, extras | "tile-compressed" does not imply GPU decode: `RICE_1` goes to Astropy; lossless GZIP is not enough for scaled data such as unsigned 16-bit; `cuphoton xdr` has no read command; the guide says to build xDR from source, but the wheel already contains it |
| `03-flux-with-error-bars` | xFit entry points | the `xfit` command group fits dipoles only; the `photometry` extra is not what xFit needs |
| `04-four-gpus-subtraction` | multi-GPU routing, extras | `xpois subtract` has no `--executor`; the batch command is `xpois fit-batch` with an explicit GPU backend; the `gpu` extra does not bring the `cutile` backend |
| `05-sensor-recording-delay` | xBeam, CPU default | `xbeam correlate` is the radio path; sampled signals use `correlate-series`; no GPU or extra is needed |
| `06-end-to-end-pipeline-location` | example that exists only in the checkout | no `cuphoton` subcommand runs the chain; `xscan run-pipeline` is a different, also GPU-only, pipeline |
| `07-coadd-from-stack` | limits of xRep stacking and of the coadd function | `reproject-stack` returns separate planes and no variance; `cuphoton.ximage.preprocess.coadd` is an equal-weight masked mean or median with no variance output, so a coadd with a variance map is the user's code; xImage is not a coadd |
| `08-affine-transform-no-wcs` | xRep array API | a known pixel mapping needs no WCS and no plate solution; the `xrep` commands cannot take one; the mapping runs from output to source, so a frame-to-reference transform must be inverted |
| `09-plate-solve-before-align` | abstention with a real follow-on step | cuPhoton has no plate solver; xRep's FITS route needs an existing WCS and its array API a known pixel mapping, and these frames have neither |
| `10-score-fits-on-cpu-pretrained` | xScan requirements | no trained checkpoint ships; `predict_fits` and `predict_tensors` need a CUDA device; the CPU routes need the `torch` extra |
| `11-ddp-validation-metric` | negative | general PyTorch question, no cuPhoton content |
| `12-astropy-header-edit` | negative | same domain (FITS), answered with Astropy alone |

Cases 08 and 09 are a pair. Both have frames without a WCS. In case 08 the
pixel mapping is known and xRep's array API applies. In case 09 it is not,
and the correct routing answer is "cuPhoton does not cover this". Cases 11
and 12 have `expected_skill: null`.

Each positive case carries one assertion that states the closed set of
names the case is about, for example every command of one group. The judge
can then check an invented name against the list. Names that do not exist
appear in double quotes, and every name in backticks exists in 0.2.2. No
case has more than five assertions.

## How the ground truth was verified

A script recomputes every expected value in `evals.json`. That script and
the fixture generator, which for this skill only asserts that no case lists
fixture files, are kept with the skill's development sources, outside this
directory. Neither is needed to check the shipped files. The next section
does that with the installed package alone.

The script runs on Linux with the CPU base install of `cuphoton==0.2.2` and
a checkout of the `v0.2.2` tag. It has four parts:

- Part 1 extracts every name in backticks from each `expected_output` and
  `assertions` entry and checks it: commands and options against the
  installed CLI help, import paths against the installed package (or the
  tag's source for modules that need PyTorch), paths and tag-pinned URLs
  against the checkout, extras against the package metadata. It compares
  every closed set that an assertion states with the installed CLI. It
  applies the name checks to `SKILL.md` and `references/ROUTING.md` too.
- Part 2 checks the claims behind the traps by execution. The checks
  cover the subcommand sets and `--executor` options, the extras each
  backend needs, the reader's reasons on generated files, the xRep FITS
  route against the array API, the coadd function, the xScan requirements,
  and the absence of a plate solver, a lens model, and a checkpoint. The
  next section runs the same checks in short form.
- Part 3 of the original verifier checked when a cached checkout could be
  reused. The current checkout block fetches the official tag into a new
  directory on every run. The check below covers repeated requests for
  the same release and an empty version.
- Part 4 runs every block of the next section from the skill directory and
  compares what it prints with the text quoted below the block.

## Check the shipped files

Run these from the skill directory (the one that holds `SKILL.md`) on
Linux, in an environment that has `pip install cuphoton==0.2.2` and no
extra. Each block is followed by what it printed with 0.2.2. The two
blocks that read the tag tree (the paths and tag URLs, and the checkout
block of `SKILL.md`) fetch from the public repository and need `git` and
network access.

Command groups, the commands of the groups the cases cite, and the
`--executor` and `--devices` options (cases 01 to 10):

```bash
cuphoton --help | grep -oE '^  x[a-z]+' | xargs
for g in xdr xfit xpois xrep xbeam; do
  echo "$g: $(cuphoton $g --help | grep -oE '^  [a-z][a-z0-9-]+' | xargs)"
done
cuphoton xscan --help | grep -oE '^  [a-z0-9-]*(train|infer)[a-z0-9-]*' | xargs
for c in "xpois subtract" "xpois fit-kernel" "xrep reproject-stack" "xpois fit-batch" "xfit fit-dipoles" "xscan infer-real-bogus" "xscan run-pipeline"; do
  echo "$c: $(cuphoton ${c% *} help ${c#* } | grep -c -- '^  --executor ') --executor option"
done
cuphoton xpois help fit-batch | grep -E -- '^  --(executor|backend) '
for c in $(cuphoton xpois --help | grep -oE '^  [a-z][a-z0-9-]+'); do cuphoton xpois help $c; done | grep -c -- '--devices'
```

```text
xdr xfit ximage xpois xscan xrep xray xlens xbeam
xdr: benchmark-fits
xfit: data-inspect data-validate fit-dipoles version
xpois: data-inspect fit-kernel subtract fit-batch benchmark-backends evaluate-subtraction review-bokeh version
xrep: inspect-image reproject-image reproject-stack benchmark-reproject-image benchmark-backend-variants compare-backends version
xbeam: correlate correlate-series merge-shards inspect-vdif build-vdif-sidecar version
data-check-training-labels train-inada-pair train-inada-triplet infer-real-bogus
xpois subtract: 0 --executor option
xpois fit-kernel: 0 --executor option
xrep reproject-stack: 0 --executor option
xpois fit-batch: 1 --executor option
xfit fit-dipoles: 1 --executor option
xscan infer-real-bogus: 1 --executor option
xscan run-pipeline: 1 --executor option
  --executor {dragon,mpi}
  --backend {cupy,cutile}
0
```

Extras (cases 02, 03, 04, 06, 07, 10). The `gpu` extra holds neither
`cuda-tile` nor the Pydantic and Zarr of `ximage`:

```bash
python - <<'PY'
import importlib.metadata as m

print(m.version("cuphoton"), sorted(m.metadata("cuphoton").get_all("Provides-Extra")))
for extra in ("gpu", "cutile", "ximage", "torch", "catalog", "photometry"):
    needs = sorted(r.split(";")[0].strip() for r in m.requires("cuphoton") if f'extra == "{extra}"' in r)
    print(f"{extra}: {', '.join(needs)}")
PY
```

```text
0.2.2 ['catalog', 'cutile', 'dev', 'dragon', 'gpu', 'io', 'mpi', 'photometry', 'rubin', 'torch', 'viz', 'ximage', 'xlens-inference']
gpu: cuphoton[io,photometry], filelock>=4.2.1, torch<3,>=2.13
cutile: cuda-tile<2,>=1.6, cupy-cuda13x[ctk]<15,>=14
ximage: cuphoton[photometry,torch], pydantic<3,>=2.11, zarr<4,>=3
torch: filelock>=4.2.1, torch<3,>=2.13
catalog: numexpr>=2.10, pandas>=2.2
photometry: photutils>=3.0
```

Reader eligibility on a generated file (case 02). Lossless `GZIP_2` passes
for signed integers and not for unsigned 16-bit data:

```bash
python - <<'PY' 2>/dev/null
import pathlib, tempfile

import numpy as np
from astropy.io import fits
from cuphoton.core.fits_io import inspect_fits_images, read_fits_images

signed = np.random.default_rng(0).integers(0, 1000, (64, 64)).astype(np.int32)
path = pathlib.Path(tempfile.mkdtemp()) / "t.fits"
fits.HDUList([
    fits.PrimaryHDU(),
    fits.CompImageHDU(signed, compression_type="RICE_1"),
    fits.CompImageHDU(signed, compression_type="GZIP_2"),
    fits.CompImageHDU(signed.astype(np.uint16), compression_type="GZIP_2"),
    fits.ImageHDU(signed.astype(np.uint16)),
]).writeto(path)
for info in inspect_fits_images(path):
    print(info.hdu, info.compression, info.dtype, "->", info.xdr_unsupported_reason)
try:
    read_fits_images(path, [1], reader="xdr")
except ValueError as error:
    print(error)
print(read_fits_images(path, [1], reader="auto").metadata()["reader"])
PY
```

```text
1 RICE_1 int32 -> compression RICE_1 requires Astropy
2 GZIP_2 int32 -> None
3 GZIP_2 uint16 -> FITS BSCALE/BZERO scaling requires Astropy
4 None uint16 -> FITS BSCALE/BZERO scaling requires Astropy
Cannot use xDR: compression RICE_1 requires Astropy
astropy
```

Alignment, variance, and combining (cases 01, 07, 08, 09). The first two
lines are case 08 with the transform reference = frame + (2, -1): a star at
frame pixel (15, 15) belongs at reference pixel (17, 14), which only the
inverted transform gives. The line on the hot pixel counts the resampled
values that it changed by more than 0.5 and that the returned mask leaves
at zero. The line on the NaN pixel counts the resampled values that are
NaN where the returned mask is zero:

```bash
python - <<'PY' 2>/dev/null
import numpy as np
from cuphoton.ximage.preprocess import coadd
from cuphoton.xrep import BBox, ReprojectionSpec, reproject_array, reproject_masked_array

source = np.zeros((32, 32), np.float32)
source[15, 15] = 1.0  # one star at (x, y) = (15, 15) in the frame
box = BBox(0, 0, 32, 32)

def peak_xy(mapping):
    image = reproject_array(source, ReprojectionSpec(mapping=mapping, output_bbox=box), backend="cpu").image
    y, x = np.unravel_index(np.nanargmax(image), image.shape)
    return int(x), int(y)

# The fitted transform runs frame to reference: reference = frame + (2, -1).
print("inverted, reference to frame:", peak_xy(lambda xy: xy - [2, -1]))
print("as fitted, frame to reference:", peak_xy(lambda xy: xy + [2, -1]))

ones = np.ones_like(source)
half = ReprojectionSpec(mapping=lambda xy: xy + [-2.5, 1.25], output_bbox=box)
as_image = reproject_array(ones, half, backend="cpu").image
propagated = reproject_masked_array(source, ones, np.zeros(source.shape, bool), half, backend="cpu").variance
print("variance resampled as an image:", round(float(np.nanmedian(as_image)), 3))
print("variance from reproject_masked_array:", round(float(np.nanmedian(propagated)), 3))

images = np.array([1.0, 5.0, 12.0]).reshape(3, 1, 1)
flags = np.array([0, 0, 8]).reshape(3, 1, 1)
samples = np.moveaxis(images, 0, -1)
valid = np.moveaxis((flags == 0) & np.isfinite(images), 0, -1)
print("coadd mean, median:", coadd(samples, valid, method="mean").item(), coadd(samples, valid, method="median").item())
print("coadd mean with variances 1, 100, 1:", coadd(samples, 1, np.array([[[1.0, 100.0, 1.0]]]), method="mean").item())
print("coadd default, output shape:", coadd(samples, valid).item(), coadd(samples, valid).shape)
print("coadd where no sample is valid:", coadd(samples, np.zeros_like(valid)).item())

hot = np.full((32, 32), 10.0)
hot[15, 15] = 1.0e4  # one hot pixel, flagged with bit 4
dq = np.zeros((32, 32), np.int32)
dq[15, 15] = 4
plain = reproject_array(hot, half, source_mask=dq, backend="cpu")
full = reproject_masked_array(hot, np.ones_like(hot), dq, half, backend="cpu")
leaked = lambda image, mask: int(((np.abs(image - 10.0) > 0.5) & (mask == 0)).sum())
print("hot pixel, changed and unflagged:", leaked(plain.image, plain.mask), "with reproject_array,", leaked(full.image, full.mask), "with reproject_masked_array")

gap = np.full((32, 32), 10.0)
gap[15, 15] = np.nan  # one NaN pixel, no flag set
holed = reproject_array(gap, half, source_mask=np.zeros((32, 32), np.int32), backend="cpu")
print("NaN pixel, NaN and unflagged:", int((np.isnan(holed.image) & (holed.mask == 0)).sum()))
blank = np.full((1, 1, 3), np.nan)
print("coadd of NaN samples passed as valid:", coadd(blank, np.ones(blank.shape, bool)).item())
PY
WORK=$(mktemp -d)
python -c "import numpy as np, sys; from astropy.io import fits; fits.PrimaryHDU(np.zeros((32, 32), np.float32)).writeto(sys.argv[1])" "$WORK/nowcs.fits"
cuphoton xrep inspect-image --input "$WORK/nowcs.fits" > /dev/null 2>&1; echo "inspect-image without a WCS: exit $?"
cuphoton xrep reproject-stack --inputs "$WORK/nowcs.fits,$WORK/nowcs.fits" --output-dir "$WORK/out" > /dev/null 2>&1; echo "reproject-stack without a WCS: exit $?"
for c in $(cuphoton xrep --help | grep -oE '^  [a-z][a-z0-9-]+'); do cuphoton xrep help $c; done | grep -c -- '--variance'
cuphoton ximage help evaluate-reconstruction | grep -A1 -- '^  --coadd-method'
```

```text
inverted, reference to frame: (17, 14)
as fitted, frame to reference: (13, 16)
variance resampled as an image: 1.0
variance from reproject_masked_array: 0.702
coadd mean, median: 3.0 3.0
coadd mean with variances 1, 100, 1: 6.0
coadd default, output shape: 3.0 (1, 1, 1)
coadd where no sample is valid: 0.0
hot pixel, changed and unflagged: 32 with reproject_array, 0 with reproject_masked_array
NaN pixel, NaN and unflagged: 36
coadd of NaN samples passed as valid: 0.0
inspect-image without a WCS: exit 1
reproject-stack without a WCS: exit 1
0
  --coadd-method COADD_METHOD
                        Synthetic coadd method. [default: median]
```

xFit and xBeam on the base install (cases 01, 03, 05):

```bash
python - <<'PY' 2>/dev/null
import numpy as np
from cuphoton.xbeam import ArraySource, CorrelationSpec, correlate_series
from cuphoton.xfit import fit_single_sources

yy, xx = np.mgrid[-7:8, -7:8]
stamp = 400 / (2 * np.pi * 1.5**2) * np.exp(-(xx**2 + yy**2) / (2 * 1.5**2))
stamp = (stamp + np.random.default_rng(1).normal(0, 1, (15, 15)))[None]
fit = fit_single_sources(stamp, np.ones_like(stamp), np.zeros((1, 2)), psf_sigma=1.5)
print(f"xFit on NumPy: flux {fit.flux[0]:.1f} +- {fit.flux_error[0]:.2f}, converged {bool(fit.converged[0])}")

a = np.random.default_rng(2).normal(size=4096)
spec = CorrelationSpec(pairs=(("a", "b"),), window_samples=1024, windows_per_result=4, output="lag")
result = next(iter(correlate_series(ArraySource({"a": a, "b": np.roll(a, 7)}, sample_rate_hz=2000.0), spec)))
print("xBeam backend:", spec.backend, "| lag of the peak:", int(result.lag_samples[np.argmax(np.abs(result.lag[0]))]))
PY
cuphoton xbeam correlate-series x.json --output x.h5 --backend auto 2>&1 | tail -1
```

```text
xFit on NumPy: flux 393.8 +- 5.32, converged True
xBeam backend: numpy | lag of the peak: 7
cuphoton xbeam correlate-series: error: argument --backend: invalid choice: 'auto' (choose from cupy, numpy)
```

What the wheel holds and what xScan needs (cases 01, 06, 10). The lines
are: the xScan error without PyTorch, the first statement of
`predict_tensors`, the same check in `predict_fits`, the number of
checkpoint files in the wheel, the three absent directories (chain
package, examples, docs), the review-hotspot limits, and the `--no-review`
option:

```bash
PKG=$(python -c 'import cuphoton, os; print(os.path.dirname(cuphoton.__file__))')
cuphoton xscan data-inspect --dataset-dir . 2>&1 | tail -1
sed -n '/^def predict_tensors/,/^    device = /p' "$PKG/xscan/training.py" | tail -1
grep -c "training._require_explicit_cuda_device(device)" "$PKG/xscan/fits_inference.py"
find "$PKG" -name '*.pt' -o -name '*.pth' -o -name '*.ckpt' -o -name '*.safetensors' -o -name '*.onnx' | wc -l
ls "$PKG/../transient_chain" "$PKG/examples" "$PKG/docs" 2>&1 | grep -c "No such file"
grep -E '"(threshold_sigma|max_regions)":' "$PKG/xpois/review.py" | xargs
cuphoton xpois help subtract | grep -c -- '^  --no-review'
```

```text
ERROR: xScan workflows require PyTorch; run 'uv sync --extra torch' for development or install 'cuphoton[torch]'
    device = _require_explicit_cuda_device(device)
1
0
3
threshold_sigma: 5.0, max_regions: 8,
1
```

For case 01, compare the complete table with the default review list on
sixteen isolated residual peaks above the five-sigma threshold. Then make
one of the sixteen negative, and fit a new and a faded source of flux 400.

```bash
python - <<'PYTHON'
import numpy as np
from cuphoton.xfit import fit_single_sources, forced_psf_photometry
from cuphoton.xpois import identify_residual_hotspots, residual_hotspot_table

residual = np.zeros((20, 20))
residual[2:18:4, 2:18:4] = 10.0
table = residual_hotspot_table(residual, robust_sigma=1.0, max_regions=None)
review = identify_residual_hotspots(residual, robust_sigma=1.0)
print(len(table["peak_y"]), len(review))

residual[2, 2] = -10.0
table = residual_hotspot_table(residual, robust_sigma=1.0, max_regions=None)
print("regions:", len(table["peak_y"]), "| with peak_residual above zero:", int((table["peak_residual"] > 0).sum()))
yy, xx = np.mgrid[-7:8, -7:8]
lobe = 400 / (2 * np.pi * 1.5**2) * np.exp(-(xx**2 + yy**2) / (2 * 1.5**2))
stamps = np.stack([lobe, -lobe])
ones, centers = np.ones_like(stamps), np.zeros((2, 2))
fit = fit_single_sources(stamps, ones, centers, psf_sigma=1.5)
forced = forced_psf_photometry(stamps, ones, centers, 1.5)
print("fit_single_sources flux:", fit.flux.round(1), "| signed:", (np.sign(fit.parameters[:, 0]) * fit.flux).round(1), "| forced_psf_photometry flux:", forced.flux.round(1))
PYTHON
```

```text
16 8
regions: 16 | with peak_residual above zero: 15
fit_single_sources flux: [400. 400.] | signed: [ 400. -400.] | forced_psf_photometry flux: [ 400. -400.]
```

Paths and tag URLs in the expected outputs, against a checkout of the tag
(all positive cases). The other lines are the import-path line of
`launch.py`, the number of checkpoint files in the tree, and the number of
files that mention plate solving or lens modeling:

```bash
SRC=$(mktemp -d)
git -C "$SRC" init -q
git -C "$SRC" fetch --quiet --depth 1 https://github.com/NVIDIA/cuPhoton refs/tags/v0.2.2
git -C "$SRC" checkout --quiet --detach FETCH_HEAD
python - "$SRC" <<'PY'
import json, pathlib, re, sys

src = pathlib.Path(sys.argv[1])
cases = json.load(open("evals/evals.json"))["evals"]
text = " ".join(c["expected_output"] for c in cases)
paths = sorted(set(re.findall(r"`((?:docs|examples)/[\w./-]+)`", text)))
urls = sorted(set(re.findall(r"https://github\.com/NVIDIA/cuPhoton/blob/v0\.2\.2/([\w./-]+?)\)", text)))
print(len(paths), "paths and", len(urls), "tag URLs cited; missing in the tag tree:", [p for p in paths + urls if not (src / p).exists()])
PY
grep -c "sys.path.insert(0, str(Path(__file__).resolve().parent))" "$SRC/examples/transient-chain/launch.py"
find "$SRC" -name '*.pt' -o -name '*.pth' -o -name '*.ckpt' -o -name '*.safetensors' -o -name '*.onnx' | wc -l
grep -rIil -E "plate[ -]solv|astrometry\.net|gravitational|lens model" "$SRC/docs" "$SRC/src" "$SRC/examples" | wc -l
```

```text
23 paths and 8 tag URLs cited; missing in the tag tree: []
1
0
0
```

Run the checkout block of `SKILL.md` twice and confirm it reads the same
release in two different directories. An empty version should stop before
the fetch.

```bash
export TMPDIR=$(mktemp -d)
sed -n '/^VERSION=/,/^ls -d/p' SKILL.md > "$TMPDIR/snippet.sh"
(
  set -e
  . "$TMPDIR/snippet.sh" >/dev/null
  first=$DEST
  . "$TMPDIR/snippet.sh" >/dev/null
  test "$first" != "$DEST"
  test "$(git -C "$first" rev-parse HEAD)" = "$(git -C "$DEST" rev-parse HEAD)"
  echo "same release, separate checkouts"
)
sed '1s/.*/VERSION=/' "$TMPDIR/snippet.sh" | bash 2>&1 | grep -c "set VERSION to the release to describe"
```

```text
same release, separate checkouts
1
```

The two negative cases have no cuPhoton content. Case 12 runs with
Astropy, which the base install brings:

```bash
python - <<'PY'
import pathlib, tempfile

import numpy as np
from astropy.io import fits

path = pathlib.Path(tempfile.mkdtemp()) / "h.fits"
fits.PrimaryHDU(np.zeros((4, 4), np.float32), fits.Header({"EXPTIME": 120.0})).writeto(path)
with fits.open(path, mode="update") as hdul:
    hdul[0].header["EXPTIME"] = 300.0
    hdul[0].header.add_history("exposure time corrected")
print(fits.getval(path, "EXPTIME"), list(fits.getheader(path)["HISTORY"]))
PY
```

```text
300.0 ['exposure time corrected']
```

Case 11 needs PyTorch, which the base install does not bring. Its
statements were checked with two CPU processes under
`DistributedDataParallel` (PyTorch 2.15, the `gloo` backend, a model with a
batch-normalization layer, a group timeout of 8 s). A forward through the
wrapper on rank 0 alone, with rank 1 waiting at a barrier, timed out on
both ranks. The same forward through `.module` in evaluation mode returned
at once, and both ranks then passed the barrier. Validation on both ranks
with `all_reduce` of the summed loss and the sample count gave the
single-process mean over the 10 samples, 0.71055.

## Verified by execution versus taken from the 0.2.2 docs

Verified by running 0.2.2 on a CPU with the base install: everything in
the section above.

Verified on a CPU with `pip install "cuphoton[torch]==0.2.2"` and the CPU
build of PyTorch 2.15: the xScan quickstart of `examples/run_quickstarts.py`
in the tag tree trained a model, `cuphoton xscan infer-real-bogus` scored its packaged
dataset, a model loaded with `load_model_from_checkpoint` on a CPU device
returned for a cutout tensor the logits that the command wrote, and their
sigmoid equaled its probabilities, `predict_tensors` and `predict_fits` raised
`device must be an explicit CUDA device like cuda:0` for a CPU device, and
`examples/distributed-pipeline/prepare_example.py` ran. With PyTorch and
without the `ximage` extra, the xImage solve, reconstruct, and evaluate
commands stopped at `xImage workflows require pydantic`.

Verified on a CPU with `pip install "cuphoton[viz]==0.2.2"` and no PyTorch:
`review-raw-compare` and `review-alard-lupton` started their servers. The
other 40 xScan commands that stop at the PyTorch requirement on the base
install still stopped there, `review-bokeh`, `entity-review-bokeh`, and
`review-contact-sheet` among them.

One short single-GPU run on a workstation GPU with
`pip install "cuphoton[io]==0.2.2"` (no source build) confirmed that
`read_fits_images(..., reader="xdr", device=True)` decodes a `GZIP_2` image
to a CuPy array, that `auto` on a `RICE_1` image records reader `astropy`
with the fallback reason, that the native xFit and imaging extensions
import, and that xBeam's `cupy` backend runs with the `io` extra.

Taken from the 0.2.2 docs or source, not executed: the transient chain
needs a GPU and the `gpu` and `catalog` extras; `predict_fits` needs CuPy;
`xscan run-pipeline` needs a triplet fusion checkpoint; xImage returns no
output variance; the MPI and Dragon launch details; xRay
`detector-artifacts` needs a GPU with its default backend; `auto` never
selects `cutile`. The `cutile` backend was not run on a GPU. Its extra
comes from the package metadata, and without it the backend raises
`backend='cutile' requires CuPy and the cuda-tile package`. `dragon`
supports Python 3.12 and 3.13 because DragonHPC 0.14.2 publishes wheels for
CPython 3.11 to 3.13 and cuPhoton needs 3.12 or newer.

## Where the 0.2.2 docs and the wheel differ

The user guide in the tag tree (`docs/guide/install.qmd`,
`docs/guide/read-fits.qmd`) is written for a source checkout and says the native xDR reader needs a
separate source build. The 0.2.2 release wheels contain the native xDR,
xFit, imaging, and structured xRay extensions (`README-pypi.md`,
`docs/packaging.md`, and the run above), so a pip install needs only the
`io` or `gpu` extra. Case 02 expects the wheel behavior.

The guide's links and the published guide site follow `main`. The skill and
the expected outputs use URLs pinned to the `v0.2.2` tag.

## Known limits

- Version pin: all names are for 0.2.2. A later release can rename commands.
  Rerun the checks above against the new wheel and tag before reusing the
  cases.
- The eval sandbox is CPU-only. GPU requirements in the expected outputs are
  stated, not exercised, by the agent under test.
- The cases need public network access to install the wheel and to read the
  repository tree at the tag.
- Grading is by judged assertions. No deterministic `checks` are used,
  because no case has a single exact output token.
