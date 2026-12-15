---
name: dicom-series-to-volume
description: Used for DICOM to NIfTI conversion with a JSON geometry and header report, synthetic CT fixture generation, or affine orientation tests. Engineering verification only.
license: Apache-2.0 AND CC-BY-4.0
allowed-tools: Bash
permissions: [file_read, file_write, shell]
metadata:
  author: 'NVIDIA MedTech Team'
  tags:
    - MedTech
    - DICOM
    - NIfTI
---


# DICOM series to volume

## Purpose
- Used for converting one CT DICOM series folder to a HU NIfTI volume with affine evidence. Not for multi-frame DICOM or clinical use.
- Use the wrapper exactly as documented; do not replace the upstream entrypoint with a handwritten implementation.
- Manifest I/O: inputs are `dicom_dir`; outputs are `nifti_volume` and `result_json`.

## Instructions
- Read `skill_manifest.yaml` before changing arguments, side effects, or validation gates.
- Confirm the input directory contains one CT series. For mixed or unknown exports, run `dicom-series-preflight` and separate the series before conversion.
- Run `scripts/series_to_volume.py` from the skill directory with the caller's input and a fresh output path in an existing directory.
- If a host agent exposes `run_script`, use `run_script("scripts/series_to_volume.py", args=[...])`; otherwise run the Bash/Python command shown below.
- Check the JSON as described under Output Format before reporting success.
- Use the paired `dicom_volume_quality_v1` verifier for an independent check of an evidence pack.

## Available Scripts
| Script | Purpose | Arguments |
|---|---|---|
| `scripts/series_to_volume.py` | Reads slices with pydicom, writes a NIfTI with NiBabel and prints JSON. | `PATH_TO_DICOM_DIR [--output OUT.nii.gz]` |
| `fixtures/generate_fixtures.py` | Regenerates synthetic CT inputs for orientation tests. | No arguments. Replaces the `.dcm` files in `fixtures/clean_axial` and `fixtures/flipped_lr`. |

## Prerequisites
- Runtime requirements: Python packages listed in `runtime.side_effects.pip_packages`.
- NiBabel 5.4 or newer is required so extreme-oblique axes remain labeled consistently across reorientation.
- The optional fixture generator uses pydicom 3.x. Run it only in a disposable copy of the skill. The converter reads the supplied input directly.

## Limitations
- The converter reports modality and series count but can combine slices from multiple series.
- Multi-frame DICOM (NumberOfFrames > 1 per file) not supported.
- Compressed transfer syntaxes (JPEG / JPEG2000 / RLE) not supported.
- No voxel reorientation. The affine is derived from DICOM headers and represented in NIfTI/RAS coordinates; a downstream gate (e.g. expected_axcodes) is expected to assert orientation before this volume is fed to a segmentation model.
- Not for clinical deployment, autonomous diagnosis, regulatory submission, production inference (use a vetted converter such as dcm2niix for that).

## Troubleshooting
| Error | Cause | Fix |
|---|---|---|
| Missing dependency or import error | Runtime package drift from `skill_manifest.yaml`. | Install the packages declared in the manifest. |
| `single_series` is false | The input has multiple or missing series identifiers. | Inspect the source headers and isolate one series before retrying. |
| `output.path` is null and `inconsistent_shape` is true | Slice shapes differ. The command can exit zero without writing a volume. | Check the rows and columns of every slice and select a consistent series. |
| Validation gate failure | Output violated a declared engineering invariant. | Keep the failed evidence pack and use the gate message to repair inputs or wrapper code. |

## Inputs

- Required `dicom_dir` comes from the user. Supply a directory containing one CT series. The converter searches recursively and skips unreadable files and datasets without pixel data.
- Optional `--output` selects a filename in the caller's run directory. By default the converter writes beside the input directory.

```bash
python scripts/series_to_volume.py PATH_TO_DICOM_DIR --output PATH_TO_OUT.nii.gz
```

## Output Format

The converter sorts positions along the slice normal and applies each slice's
rescale slope and intercept. Check these fields in the JSON on stdout.

- Require `modality` to be `CT`, `single_series` to be true, `inconsistent_shape` to be false and `output.path` to point to a written volume.
- Compare `n_slices`, `output.affine` and `output.axcodes` with the requested geometry. Report the orientation, `output.shape`, `output.spacing` and `hu_range`.
- Keep `dicom_metadata` private. It can include study and series identifiers, descriptions and a study date.

## Examples

For a synthetic check, run the fixture generator in a disposable copy, then
use `fixtures/clean_axial` as the input. Expect 32 slices, a 64 × 64 × 32
volume, 1 × 1 × 2 mm spacing, LPS axes and a range of −1000 to 60 HU.
The `flipped_lr` fixture yields RPI and should fail the manifest's LPS check.
`tests/test_orientation_regression.py` separately checks an oblique affine
in memory.
