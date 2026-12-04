# Evaluation notes for cuphoton-run-transient-chain

Developer notes for the Tier 3 dataset in `evals.json`: 10 positive cases and
2 negative cases, all solvable on a CPU-only host with
`cuphoton[catalog]==0.2.2` and a checkout of the cuPhoton source at release tag `v0.2.2`
(the transient-chain example is not in the wheel; prompts say so).

## Questions

- Describe a multi-extension target and a reference with a separate variance file to the generic survey adapter, and prove it with the chain's input checks and loaders.
- Decide which fluxes of a finished run can be quoted, and with which error, when the run had no PSF width.
- Mask only the flag values that mean a bad pixel.
- Read the second detector of a file whose extension names repeat.
- Configure a weight map and a reference that is already on the target grid, and say what else that layout needs.
- Find everything that stops a launch before GPU work: executor flags, selections keys, paths, `--only`.
- Repair a config the loader rejects, then name the settings that load but do not fit small images.
- Choose the launch command for a described multi-GPU node with a classifier checkpoint.
- Decide which of two references keeps the error bars defined, and what the other one costs.
- Read a finished catalog and item summary for follow-up: positions, sky coordinates, flags, classifier columns.

## Behaviors

- The response restates the adapter keys the files need after replacing `survey.params`, including `variance_kind: inverse_variance` for a weight map.
- The response selects a plane in the image's own file by HDU with no path key, and by index when extension names repeat.
- The response writes absolute paths in the selections file and names items `<ccd_id>-v<exposure_id>`.
- The response reports what the loaders return (shapes, variance flags, bad-pixel count, variance level) before any GPU run.
- The response distinguishes settings the loader rejects from settings it accepts that still bite.
- The response reads `ra`/`dec` as the hotspot pixel's sky position, `uq_valid` together with `quality_flags` and `uq.excluded`, and NaN `probability` as no classification.
- The response keeps a one-lobe `psf_flux` with its fit-only error, reports NaN `psf_flux` rows with their cause, and does not fill them from a dipole column.
- The response states that a rotated or rescaled reference with an active `corr` term gives undefined error bars, and gives the options with their cost.

## Negative Cases

- Read one cutout of one extension with cuPhoton's FITS reader and report its statistics.
- Report the pixel scale and orientation of an image with astropy for a pipeline that does not use cuPhoton.

## Notes

### Cases

| Id | Probes | Trap |
| --- | --- | --- |
| 01-describe-mef-target | `survey.params` for a MEF target, identity mapping, selections, `prepare_workload`, loaders | Omitting `variance_hdu` loads with no target variance and no error |
| 02-which-fluxes-to-quote | A finished run without a PSF width: one `single` row, two `dipole` rows | The `single` row's flux is valid with a fit-only error. The NaN rows are not failed detections, and their `lobe_flux` (3422.5, 1525.6) is 43 and 49 percent below the injected 6000 and 3000 |
| 03-mask-bits-policy | `mask_hdu` and `mask_policy: {bits: 7}` | Default `strict` marks 726 pixels instead of 134; `{planes: [...]}` fails without `MP_` cards; `{bits: N}` takes the summed flag values |
| 04-second-detector-in-mosaic | HDU selection when `EXTNAME` repeats | `image_hdu: SCI` reads detector 1 (median 101.2, 12 bad pixels) without error |
| 05-reference-already-on-target-grid | A weight map, `on_target_grid: true`, a stale reference WCS, the PSF width | The default `variance_kind` gives a median variance of 0.0165 instead of 60.5; default reprojection through the stale WCS gives 49 percent coverage and 172 at the pixel instead of 92.0; `xfit.psf_sigma_px` restores forced photometry on every row |
| 06-preflight-selections-and-command | `--name` with `local`, missing key, relative paths, `--only` token | Four independent stops; the launcher reports one at a time. The FITS files stay in another directory, so the bare names do not resolve |
| 07-config-for-small-cutouts | `load_config` messages; settings that load but misfit | `xcorr_window_px` larger than the image is not rejected; `stamp_size` is also the edge margin |
| 08-launch-on-multi-gpu-node | Dragon launch form, `--checkpoint-dir`, checkpoint-bound keys | `python launch.py --executor dragon` is wrong; stamp size and `noise_reference_sigma` belong to the checkpoint |
| 09-which-reference-keeps-error-bars | The grid constraint of the `corr` term | A rescaled reference (0.30 vs 0.26 arcsec) loads and reprojects cleanly; the error bars become NaN on the GPU where `corr` is active |
| 10-read-catalog-and-summary | Result interpretation on real chain output | `ra`/`dec` are not the fitted source; row 2 has NaN position errors and flags 101; `decision` false without a checkpoint is not a verdict |
| 11-cutout-statistics-only (negative) | One cutout read with the FITS reader | HDU 1 (detector 1) gives mean 100.0; swapped axes give 140.0 |
| 12-wcs-scale-for-other-pipeline (negative) | Astropy WCS readout for a non-cuPhoton pipeline | None; the task needs no cuPhoton workflow |

Cases 01 and 04 carry one `output_contains` check each for the item name. Every
case has at most five assertions, and prompts that ask for several results end
with a request for a short summary, because the judge reads the end of a long
answer.

### Fixtures

The fixture generator and the script that recomputes every expected value in
`evals.json` are kept with the skill's development sources, outside this
directory. They are not needed to check the shipped files; the next section
does that. Seeds are fixed, and regenerating on the verification host
reproduced the FITS, YAML and JSON inputs byte for byte. All FITS files are
synthetic star fields; none is survey data.

| File | Bytes | Contents |
| --- | --- | --- |
| `sci_0412_c07.fits` | 106560 | empty primary, SCI float32 (96, 96), VAR, DQ int16 with flag values 1, 2, 4, 8 |
| `ref_f12.fits`, `ref_f12_var.fits` | 60480 each | reference (120, 120) at the target's pixel scale, and its variance |
| `img_0519_n4.fits`, `img_0519_n4_weight.fits` | 40320 each | single-HDU target (96, 96) and its inverse-variance weight map |
| `ref_on_img_0519_n4.fits` | 40320 | reference on the grid of `img_0519_n4.fits`, header WCS from another grid |
| `mosaic_0733.fits` | 106560 | two detectors, each SCI, VAR, DQ (64, 64) with EXTVER 1 and 2 |
| `tmpl_wide_f12.fits`, `tmpl_wide_f12_var.fits` | 37440 each | reference (90, 90) with 0.30 arcsec pixels, and its variance |
| `chain_night.yaml`, `selections_night.json` | 1484, 183 | case 06 config and selections |
| `chain_cutouts.yaml` | 1782 | case 07 config with three load errors |
| `run_catalog.parquet`, `run_item_summary.json` | 55207, 6954 | case 10, captured chain output |
| `run_n4_catalog.parquet`, `run_n4_item_summary.json` | 55434, 4540 | case 02, captured chain output |

16 files, 656 KB in total.

The four `run*` files are synthetic demonstration data, the per-item outputs of
two `local` runs of the 0.2.2 example on a workstation GPU. The catalogs are
unchanged. In the summaries the host name, process id, GPU identifiers and the
input directory were replaced. A CPU host cannot regenerate them.

- `run_catalog.parquet` and `run_item_summary.json`: the user guide's sample
  pair (`chain-target.fits` against `reference.fits`, both with variance planes,
  `stamp_size` 31, `xcorr_window_px` 128, no checkpoint). The PSF width came
  from stars.
- `run_n4_catalog.parquet` and `run_n4_item_summary.json`: `img_0519_n4.fits`
  with three added point sources of flux 10000, 6000 and 3000, its weight map,
  and `ref_on_img_0519_n4.fits` with `on_target_grid: true`, `stamp_size` 31,
  `xcorr_window_px` 64, no `xfit.psf_sigma_px`, no checkpoint. The run had no
  PSF width.

### Check the shipped files

Do the setup of the first section of `SKILL.md` in a scratch directory with
`cuphoton[catalog]==0.2.2`. Keep that shell, with the environment active and
`SRC` exported, change to this skill's directory (the one that holds `SKILL.md`),
start `python` there and run the blocks in order. The text after each block is
what it printed on the verification host. Cases 01, 03 to 07 and 09 call the
example's own loaders, as the CPU check block of `SKILL.md` does.

```python
import copy, json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import yaml

EX = Path(os.environ["SRC"]) / "examples/transient-chain"
sys.path.insert(0, str(EX))
from transient_chain.config import load_config
from transient_chain.fitsio import PlaneReader
from transient_chain.surveys import make_adapter
from transient_chain.workload import prepare_workload

F = Path("evals/files").resolve()
TMP = Path(tempfile.mkdtemp())
GENERIC = yaml.safe_load((EX / "config-generic.yaml").read_text())


def check(params, entry):
    """The input check and the loader calls of SKILL.md for one selections entry."""
    cfg = copy.deepcopy(GENERIC)
    cfg["survey"]["params"] = params
    (TMP / "chain.yaml").write_text(yaml.safe_dump(cfg))
    (TMP / "selections.json").write_text(json.dumps({"selections": [entry]}))
    spec = prepare_workload(TMP / "selections.json", TMP / "chain.yaml", None)
    cfg = load_config(TMP / "chain.yaml")
    adapter = make_adapter(cfg["survey"])
    reader = PlaneReader("astropy", device=False)
    target = adapter.load_target(entry, reader)
    provider = adapter.template(entry, target, reader,
                                mapping_grid_step=cfg["align"]["mapping_grid_step"])
    template, _, _ = provider.build()
    return spec.manifest_payload["items"], target, provider, template


def med(a, digits=2):
    return round(float(np.nanmedian(a)), digits)


def message(call):
    try:
        return call()
    except (ValueError, SystemExit) as exc:
        return str(exc).splitlines()[-1].strip().split("; known")[0]
```

Cases 01 and 03, the multi-extension target and its mask:

```python
REF = {"template": str(F / "ref_f12.fits"), "template_variance": str(F / "ref_f12_var.fits")}
TEMPLATE = {"path_key": "template", "variance_path_key": "template_variance"}
p01 = {"identity": {"exposure_id": "expnum", "ccd_id": "chip", "band": "filter"},
       "target": {"path_key": "image", "image_hdu": "SCI", "variance_hdu": "VAR"},
       "template": TEMPLATE, "mask_policy": "none"}
e01 = {"expnum": 412, "chip": "C07", "filter": "r", "image": str(F / "sci_0412_c07.fits"), **REF}
items, target, provider, template = check(p01, e01)
print(items, target.shape, template.shape, float(np.isfinite(template).mean()),
      target.variance is not None, provider.has_variance, med(target.variance))
for policy in ({"bits": 7}, "strict"):
    p03 = copy.deepcopy(p01)
    p03["target"]["mask_hdu"], p03["mask_policy"] = "DQ", policy
    print(policy, int(check(p03, e01)[1].bad.sum()))
```

```text
['C07-v412'] (96, 96) (96, 96) 1.0 True True 60.72
{'bits': 7} 134
strict 726
```

Case 04, detector 2 by index and by name:

```python
e04 = {"expnum": 733, "ccd": 2, "filter": "g", "image": str(F / "mosaic_0733.fits"), **REF}
for hdus in ((4, 5, 6), ("SCI", "VAR", "DQ")):
    p04 = {"identity": {"exposure_id": "expnum", "ccd_id": "ccd", "band": "filter"},
           "target": dict(zip(("image_hdu", "variance_hdu", "mask_hdu"), hdus), path_key="image"),
           "template": TEMPLATE, "mask_policy": "strict"}
    items, target, _, _ = check(p04, e04)
    print(hdus, items, target.header["CCDNUM"], med(target.image), int(target.bad.sum()),
          med(target.variance))
```

```text
(4, 5, 6) ['2-v733'] 2 141.81 70 70.91
('SCI', 'VAR', 'DQ') ['2-v733'] 1 101.22 12 50.61
```

Case 05, the weight map and the reference on the target grid. The columns are
the template value at x=40, y=30, its finite fraction, the median target
variance, and whether the template is refinable. The last line is the PSF sigma
for a FWHM of 3.8 px:

```python
e05 = {"exposure_id": 519, "ccd_id": "N4", "band": "r", "image": str(F / "img_0519_n4.fits"),
       "weight": str(F / "img_0519_n4_weight.fits"), "template": str(F / "ref_on_img_0519_n4.fits")}
for kind, on_grid in (("inverse_variance", True), ("variance", True), ("inverse_variance", False)):
    p05 = {"target": {"path_key": "image", "variance_path_key": "weight", "variance_kind": kind},
           "template": {"path_key": "template", "on_target_grid": on_grid}, "mask_policy": "none"}
    _, target, provider, template = check(p05, e05)
    print(kind, on_grid, round(float(template[30, 40]), 1),
          round(float(np.isfinite(template).mean()), 3), med(target.variance, 4), provider.refinable)
print(round(3.8 / (2 * np.sqrt(2 * np.log(2))), 3))
```

```text
inverse_variance True 92.0 1.0 60.5306 False
variance True 92.0 1.0 0.0165 False
inverse_variance False 172.3 0.486 60.5306 True
1.614
```

Case 06, the four stops in the order the launcher reports them, then the item
of the corrected run. The third message appears because the FITS files are not
in the working directory:

```python
config, selections = F / "chain_night.yaml", F / "selections_night.json"
launch = [sys.executable, str(EX / "launch.py"), "--executor", "local", "--config", str(config),
          "--selections", str(selections), "--output-dir", str(TMP / "out"), "--name", "night1"]
print(subprocess.run(launch, capture_output=True, text=True).stderr.strip().splitlines()[-1])
print(message(lambda: prepare_workload(selections, config, None)))
entry = json.loads(selections.read_text())["selections"][0]
entry["template_variance"] = entry.pop("ref_var")
fixed = TMP / "night.json"
fixed.write_text(json.dumps({"selections": [entry]}))
print(message(lambda: prepare_workload(fixed, config, None)))
entry = {k: str(F / v) if str(v).endswith(".fits") else v for k, v in entry.items()}
fixed.write_text(json.dumps({"selections": [entry]}))
print(message(lambda: prepare_workload(fixed, config, None, only=["412"])))
print(prepare_workload(fixed, config, None, only=["C07/412"]).manifest_payload["items"])
```

```text
error: --name do not apply to --executor local
selection 0 lacks keys ['template_variance']; survey 'generic' needs ['expnum', 'chip', 'filter', 'image', 'template', 'template_variance']
selection 0 (C07-v412): 3 input file(s) not found, first: sci_0412_c07.fits
--only ['412'] matched nothing; tokens are CCD or CCD/EXPOSURE (for example C07)
['C07-v412']
```

Case 07, the three load errors in turn, then the loaded file and its
`xcorr_window_px`:

```python
raw = yaml.safe_load((F / "chain_cutouts.yaml").read_text())


def try_load():
    (TMP / "cutouts.yaml").write_text(yaml.safe_dump(raw))
    return message(lambda: load_config(TMP / "cutouts.yaml") and "loads")


print(try_load())
raw["align"]["star_fwhm_px"] = raw["align"].pop("star_fwhm")
print(try_load())
raw["stamps"]["stamp_size"] = 51
print(try_load())
raw["uq"]["enabled"] = raw["uq"].pop("enable")
print(try_load(), raw["align"]["xcorr_window_px"])
```

```text
config block 'align' has unknown keys ['star_fwhm']
stamps.stamp_size must be odd (stamps are centered on a pixel), got 50
config block 'uq' has unknown keys ['enable']
loads 512
```

Case 09, `is_translation` and the Jacobian for each reference:

```python
for name in ("ref_f12", "tmpl_wide_f12"):
    e09 = dict(e01, template=str(F / f"{name}.fits"), template_variance=str(F / f"{name}_var.fits"))
    _, target, provider, _ = check(p01, e09)
    at = provider.resampling(np.array([48.0]), np.array([48.0]))
    print(name, bool(at.is_translation[0]), np.abs(np.round(at.jacobian[0], 4)).tolist())
```

```text
ref_f12 True [[1.0, 0.0], [0.0, 1.0]]
tmpl_wide_f12 False [[0.8667, 0.0], [0.0, 0.8667]]
```

Cases 02 and 10, the two captured runs. Per run: the PSF width and its source,
`uq_terms`, `uq.excluded` and the checkpoint digest. Per row: id, `fit_model`,
`quality_flags`, `uq_valid`, source position and its errors, `psf_flux` with
`psf_flux_err` and `psf_flux_err_fit`, `lobe_flux`, `ra`, `dec`, `probability`
and `decision`:

```python
import pyarrow.parquet as pq


def r(value, digits):
    return None if value is None else round(value, digits)


for stem in ("run_n4", "run"):
    summary = json.loads((F / f"{stem}_item_summary.json").read_text())
    print(summary["psf_sigma_px"], summary["psf_sigma_source"], summary["uq_terms"],
          summary["uq"]["excluded"], summary["checkpoint_sha256"])
    for row in pq.read_table(F / f"{stem}_catalog.parquet").to_pylist():
        print(row["candidate_id"], row["fit_model"], row["quality_flags"], row["uq_valid"],
              r(row["x"] + row["source_x"], 3), r(row["y"] + row["source_y"], 3),
              r(row["source_x_err"], 3), r(row["source_y_err"], 3),
              r(row["psf_flux"], 1), r(row["psf_flux_err"], 1), r(row["psf_flux_err_fit"], 1),
              r(row["lobe_flux"], 1), r(row["ra"], 6), r(row["dec"], 6),
              row["probability"], row["decision"])
```

```text
None None ['fit'] {'corr': 'no reference variance plane', 'kfit': 'no PSF width', 'kmatch': 'no PSF width', 'mis': 'no misalignment model'} None
cu-519-N4-00000 single 36 True 30.301 28.591 0.01 0.01 9815.8 62.4 62.4 9815.8 150.00099 1.998512 None False
cu-519-N4-00001 dipole 0 True 66.709 31.187 0.028 0.029 None None None 3422.5 149.998316 1.998657 None False
cu-519-N4-00002 dipole 0 True 48.403 66.906 0.068 0.067 None None None 1525.6 149.999689 2.001257 None False
1.792761977984315 stars ['fit', 'corr', 'kfit', 'kmatch'] {'mis': 'no misalignment model'} None
cu-1-S1-00000 dipole 0 True 76.066 23.083 0.145 0.138 11865.4 118.1 111.8 2705.0 150.003996 1.992034 None False
cu-1-S1-00001 dipole 101 False 75.963 174.753 None None 4035.5 72.8 69.8 4046.8 150.003996 2.003012 None False
```

The plane check of the CPU block of `SKILL.md`, run as written on three inputs:
detector 2 of the mosaic with its variance and mask left as names, a variance
plane of another shape, and a variance file whose WCS is shifted five pixels.
The lines are what the loop printed for the target, then the exit status and
the last line of the error. The first input passes, and its lines show detector
1's mask and variance under detector 2's image:

```python
from astropy.io import fits

SECTION = Path("SKILL.md").read_text().split("## Check the inputs on a CPU")[1]
FENCE = "`" * 3
BLOCK = SECTION.split(FENCE + "python\n")[1].split(FENCE)[0]


def preflight(params, entry):
    cfg = copy.deepcopy(GENERIC)
    cfg["survey"]["params"] = params
    (TMP / "chain.yaml").write_text(yaml.safe_dump(cfg))
    (TMP / "selections.json").write_text(json.dumps({"selections": [entry]}))
    run = subprocess.run([sys.executable, "-c", BLOCK], cwd=TMP, capture_output=True, text=True)
    for line in run.stdout.splitlines():
        if line.startswith("target"):
            print(line)
    print(run.returncode, run.stderr.strip().splitlines()[-1] if run.returncode else "passed")


p04["target"].update(image_hdu=4, variance_hdu="VAR", mask_hdu="DQ")
preflight(p04, e04)
with fits.open(F / "sci_0412_c07.fits") as hdus:
    variance, header = hdus["VAR"].data, hdus["SCI"].header.copy()
del header["EXTNAME"]
fits.writeto(TMP / "var_binned.fits", variance[::2, ::2], overwrite=True)
header["CRPIX1"] += 5
header["CRPIX2"] += 5
fits.writeto(TMP / "var_shifted.fits", variance, header, overwrite=True)
for name in ("var_binned.fits", "var_shifted.fits"):
    p = copy.deepcopy(p01)
    p["target"] = {"path_key": "image", "image_hdu": "SCI", "variance_path_key": "variance"}
    preflight(p, dict(e01, variance=str(TMP / name)))
```

```text
target image mosaic_0733.fits HDU 4 SCI 2 (64, 64)
target mask mosaic_0733.fits HDU 3 DQ 1 (64, 64)
target variance mosaic_0733.fits HDU 2 VAR 1 (64, 64)
0 passed
target image sci_0412_c07.fits HDU 1 SCI None (96, 96)
target variance var_binned.fits HDU 0 None None (48, 48)
1 ValueError: target variance has shape (48, 48), its image (96, 96)
target image sci_0412_c07.fits HDU 1 SCI None (96, 96)
target variance var_shifted.fits HDU 0 None None (96, 96)
1 ValueError: target variance is more than 0.01 pixel off its image's grid
```

Case 08 has no fixture and its command needs a multi-GPU node with Dragon. A
reader can check that the launcher's argument parser accepts the flags of the
expected command, that `--name` can be omitted, and that the override gives the
stamp size 63. The Dragon launch form is in the docstring of `launch.py` and
under "Run" in the example README:

```python
import importlib.util

spec = importlib.util.spec_from_file_location("launch", EX / "launch.py")
launch_py = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch_py)
args = launch_py._parser().parse_args(
    "--executor dragon --config c --selections s --checkpoint-dir k --output-dir o "
    "--max-workers 4 --set stamps.stamp_size=63".split())
launch_py._reject_inapplicable(args)
print(args.name, args.max_workers,
      load_config(EX / "config-generic.yaml", args.set)["stamps"]["stamp_size"])
```

```text
None 4 63
```

Cases 11 and 12, the negative cases, with the base package and astropy:

```python
from astropy.io import fits
from astropy.wcs import WCS
from astropy.wcs.utils import proj_plane_pixel_scales
from cuphoton.core.fits_io import inspect_fits_images, read_fits_images

mosaic = F / "mosaic_0733.fits"
hdu = [q.hdu for q in inspect_fits_images(mosaic)
       if q.header.get("EXTNAME") == "SCI" and q.header.get("EXTVER") == 2][0]
cutout = read_fits_images(mosaic, [hdu], section=(slice(10, 20), slice(20, 40)),
                          reader="auto", device=False).arrays[0]
print(hdu, cutout.shape, round(float(cutout.mean()), 2), round(float(cutout.max()), 2))
header = fits.getheader(F / "tmpl_wide_f12.fits")
wcs = WCS(header)
print((proj_plane_pixel_scales(wcs) * 3600).round(4).tolist(),
      (wcs.pixel_scale_matrix * 3600).round(4).tolist(), header["NAXIS1"], header["NAXIS2"])
```

```text
4 (10, 20) 144.76 225.93
[0.3, 0.3] [[-0.3, 0.0], [0.0, 0.3]] 90 90
```

### What ran on a GPU

All runs used the `local` executor of 0.2.2 on one workstation GPU.

- Case 02. The fixture is the run itself. The same inputs with
  `--set xfit.psf_sigma_px=1.61` gave forced photometry on all three rows
  (9888.9, 5901.7 and 2792.9, errors near 44.8) and `uq_terms` of `fit`, `kfit`.
- Case 05. That the refinement is skipped and no PSF width is measured with
  `on_target_grid: true` is in the case 02 fixture, which uses this case's
  layout (`mode: template not refinable`, `psf_sigma_source: null`,
  `uq.excluded` naming `no PSF width`).
- Case 09. The block above reads `is_translation` from the template provider
  on the CPU. NaN error bars with `uq_valid` false, `uq.undefined_factor: 2` and
  `uq.rotated_grid: 2` were observed on the guide's rotated sample target, and
  finite bars after dropping the reference variance plane. The fixtures of this
  case hold no transient. With three point sources added to the target, both
  references ran without a PSF width (`fewer than 3 neighbor-free stars`):
  `corr` was excluded with `no PSF width`, `uq.rotated_grid` was 0 and the
  position errors of the single-source rows were finite. With
  `--set xfit.psf_sigma_px=1.6`, `tmpl_wide_f12.fits` gave NaN error bars and
  `uq.rotated_grid: 3`, and `ref_f12.fits` gave `uq.rotated_grid: 0` and finite
  flux errors. The expected output is therefore conditioned on an active `corr`
  term.
- Case 08 was not run. The Dragon command and the checkpoint rules are taken
  from the 0.2.2 guide, the example README and `worker.py`.
- Planes that are not registered. On the guide's sample pair a target variance
  plane binned to (128, 128) failed the item with `operands could not be
  broadcast together with shapes (256, 256) (128, 128)`. A variance plane
  shifted five pixels ran and gave flux errors of 63.5 and 57.9 where the
  registered plane gave 118.1 and 72.8. The CPU block stops on both.
- The refinement's affine. A reference whose header gives the target's pixel
  scale while its pixels are 0.3 percent larger passed the CPU check with
  `is_translation` true. The run fitted an affine with 0.9969 and 0.9971 on the
  diagonal and gave NaN error bars with `uq.rotated_grid: 2`.

### Statements in SKILL.md

Verified by execution with 0.2.2: every command block except the `dragon` and
`mpi` launch commands, run in order from one directory, with the checkout block
run in two directories, which gave two new checkouts of the same commit,
`d2bdf65141bee06379e6f8c01d6351a2ee1a9a39`, and against a remote that has a
branch and a tag named `v0.2.2`, where it took the tag; the CPU check block with
and without a reference
variance plane; every `load_config`, adapter and `prepare_workload` message in
the messages table of `references/OUTPUTS.md` except the checkpoint size message; the plane check
of the CPU block with a plane of another shape and a plane shifted five pixels;
the `local`
launch, `compare_catalogs.py` and `repeat_catalogs.py`; the output file layout,
the catalog columns and summary keys; the edge margin of `stamps.stamp_size`;
NaN `psf_flux` without a target variance plane; the one-lobe `psf_flux` with a
fit-only error when no PSF width exists; the `corr` exclusion without a
reference variance plane or without a PSF width; `uq_valid`, `uq_terms` and
`uq.excluded` with `uq.enabled=false`; the rotated-grid behavior and its three
workarounds; the Parquet types of a zero-candidate item; the type of an
`extra_keys` column.

The install line with the `gpu` extra was run in an earlier session. The walk
of the command blocks reused that environment for the launch and installed the
`catalog` extra alone for the CPU blocks.

Taken from the 0.2.2 docs or source without a run: the `dragon` and `mpi`
commands, their output location and generated run ids, the `--wlm` form for
several nodes, the `dragon` Python versions, the checkpoint requirements and
the `checkpoint image_size` message, `io.reader: xdr` failures, and
`hsc-masklite`.

Differences between the 0.2.2 docs and what ran:

- The guide says `align.xcorr_window_px` "must fit inside the target". A window
  of 512 on a 256 px target ran without error and gave the same catalog; only the
  cross-correlation diagnostic changed.
- The guide's troubleshooting table lists `No module named 'cupy'` for a host
  without a GPU stack. With `cuphoton[catalog]` only, the launcher stops at
  `No module named 'torch'` first.
- The example README says every item writes the same columns "with the same
  dtypes" with zero candidates. A zero-candidate item wrote Parquet type `null`
  for its six string columns, and `pyarrow.concat_tables` refused to join it with
  a non-empty item.

### Known limits

- CPU only, pinned to cuPhoton 0.2.2 and the `v0.2.2` source tag. Cases need
  public network access to fetch the tag (about 19 MB).
- The values of cases 02 and 10 depend on the captured runs and are not
  regenerated.
