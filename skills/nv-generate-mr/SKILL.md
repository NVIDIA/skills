---
name: nv-generate-mr
description: Runs the NV-Generate-CTMR rflow-mr wrapper for synthetic body MRI. Given a JSON config file or default, it can preview GPU requirements or run inference and report generated NIfTI paths, geometry, intensity statistics and SHA-256 hashes. Engineering verification only.
license: Apache-2.0 AND CC-BY-4.0
allowed-tools: Bash
permissions: [env, file_read, file_write, network, shell]
metadata:
  author: NVIDIA MedTech Team
  tags:
    - MedTech
    - MRI
    - generation
---


# NV-Generate-MR

## Purpose
- Used for generating synthetic body MRI volumes with NV-Generate-CTMR rflow-mr. Not for paired masks or production training data.
- Use the wrapper exactly as documented; do not replace the upstream entrypoint with a handwritten implementation.
- Do not write custom inference code for normal runs. The wrapper owns config staging, output paths, and validation.
- Manifest I/O: inputs are `model_config_override`; outputs are `synthetic_mr_volumes` and `result_json`.

## Instructions
- Read `skill_manifest.yaml` before changing arguments, side effects, or validation gates.
- Run `scripts/run_mr.py` through the documented command below; keep outputs under a caller-provided run directory.
- If a host agent exposes `run_script`, use `run_script("scripts/run_mr.py", args=[...])`; otherwise run the Bash/Python command shown below.
- For a generation request, run the wrapper and check the emitted JSON. Report success only when `invocation.exit_code` is zero and `output` records readable images matching the requested geometry. Give the paths from `output.samples[].image_path`. The JSON also contains weight and image SHA-256 hashes, intensity statistics and upstream process logs. If generation is blocked, report the observed error.
- For a command review, give the invocation for the caller’s environment. Install upstream requirements during setup on a fresh host. For a readiness check on a prepared GPU host, add `--preflight-only`. Its JSON reports `preflight: "ok"`, `estimated_cost`, CUDA information and the model inventory on success. This check requires the checkout, CUDA and weights and skips sampling.
- Do not add `rm`, `mkdir`, or any cleanup of `--output-dir`; the wrapper creates it. Use a fresh `--output-dir` instead of deleting one.
- Check the emitted JSON and paired verifier guidance before treating the run as evidence.

## Available Scripts
| Script | Purpose | Arguments |
|---|---|---|
| `scripts/run_mr.py` | Primary entrypoint declared by skill_manifest.yaml. | `MODEL_CONFIG.json --output-dir OUT_DIR --modality mri_t1 [--random-seed N] [--preflight-only] [--yes]` |

## Prerequisites
- Runtime requirements: GPU/CUDA when declared by the manifest; Python packages listed in `runtime.side_effects.pip_packages`.
- Side effects: writes generated outputs under the caller's `--output-dir`, may cache model assets under `~/.cache/huggingface/`, and may contact `https://huggingface.co` or `https://github.com` during setup.
- Run commands from the repository root unless an existing section below says otherwise.

## Limitations
- This is a thin wrapper. Inference, sampling, and decoding are delegated entirely to NVIDIA-Medtech/NV-Generate-CTMR's `scripts.diff_model_infer`. Do not modify code under $NV_GENERATE_ROOT or the repo-local fallback at .workbench_data/upstreams/NV-Generate-CTMR.
- rflow-mr generates image-only synthetic MRI volumes. It does not emit paired segmentation masks.
- The upstream README recommends `rflow-mr-brain` instead for brain MRI synthesis; use `skills/nv-generate-mr-brain` for that path.
- NV-Generate-MR weights are listed by upstream as NVIDIA Non-Commercial. Do not use outputs as production training data without legal and quality review.
- Not for clinical deployment, clinical interpretation, autonomous diagnosis, regulatory submission.

## Troubleshooting
| Error | Cause | Fix |
|---|---|---|
| Missing dependency or import error | Runtime package drift from `skill_manifest.yaml`. | Install the packages declared in the manifest or use the documented setup command. |
| Empty or schema-invalid output | Wrong input path, unsupported modality, or upstream failure. | Re-run with a known fixture and inspect the wrapper JSON plus stderr. |
| Validation gate failure | Output violated a declared engineering invariant. | Keep the failed evidence pack and use the gate message to repair inputs or wrapper code. |

Wraps the upstream
[`NVIDIA-Medtech/NV-Generate-CTMR`](https://github.com/NVIDIA-Medtech/NV-Generate-CTMR/tree/61c4ec709b84cad468852243c48e250bec732074)
MR image-only generation workflow. The wrapper does not reimplement diffusion
sampling or autoencoder decoding. It stages config overrides, runs the
documented `python -m scripts.diff_model_infer` command for `rflow-mr`, then
summarizes the generated NIfTI volume.


## Prepare a GPU host

Set `NV_GENERATE_ROOT` to a local NV-Generate-CTMR checkout. For a new checkout,
use the repository, revision and install commands under `runtime.external_assets`
in [skill_manifest.yaml](skill_manifest.yaml). Those commands clone from GitHub,
install the upstream requirements into the selected Python environment and fetch
the body MR weights from Hugging Face. The required files are
`models/autoencoder_v2.pt` and `models/diff_unet_3d_rflow-mr.pt`.
For setup, use a Python environment selected by the caller. The generation and
preview commands assume the assets and packages are installed already. A command
review requires neither package installation nor model downloads.

Use a CUDA GPU with at least 16 GB VRAM. The wrapper checks the checkout layout
and records its commit. Its repo-local fallback is
`.workbench_data/upstreams/NV-Generate-CTMR`.

## Examples

From the repository root on a prepared GPU host, generate a T1 body MRI with
the supplied config. This example saves the full wrapper response in a fresh
directory and uses `jq` to print the model inventory and image measurements
only if the run passed the checks below.

```bash
run_dir=$(mktemp -d) &&
python skills/nv-generate-mr/scripts/run_mr.py \
  skills/nv-generate-mr/fixtures/default_mri_t1.json \
  --output-dir "$run_dir" --modality mri_t1 --random-seed 0 > "$run_dir/result.json" &&
jq -e '
  select(.invocation.exit_code == 0 and .preflight.cuda.available and
         .invocation.model_inventory.all_present and .output.num_samples > 0 and
         .output.all_images_readable and .output.all_shapes_match_requested and
         .output.all_spacing_match_requested and .output.all_images_finite and
         .output.all_images_nonconstant and .output.all_images_nonnegative)
  | select(all(.invocation.model_inventory.files[].sha256, .output.samples[].image_sha256;
               type == "string" and test("^[0-9a-f]{64}$")))
  | {weights: .invocation.model_inventory.files,
     images: [.output.samples[] | {image_path, image_shape, image_spacing,
               intensity_min, intensity_max, intensity_std, image_sha256}]}
' "$run_dir/result.json"
```

The wrapper calls the upstream inference subprocess and measures the files it
writes. For the supplied fixture, expect a readable 128 × 256 × 256 image with
1.25 × 1 × 1 mm spacing. If either command exits nonzero, inspect
`$run_dir/result.json` and the wrapper's stderr. For an independent check on an
evidence pack, run the [MR synthesis verifier](../../verifiers/mr-synthesis-quality-v1/SKILL.md).

For a cost and readiness preview, add `--preflight-only` to the Python command
and read its preview JSON directly. For a command review, return the invocation
with the caller's paths.

The first argument can also be `default` to use the upstream config.
JSON overrides include `dim`, `spacing`, `num_inference_steps`,
`cfg_guidance_scale`, and `modality`. Supported body modalities are
`mri`, `mri_t1`, `mri_t2` and `mri_flair`. The CLI modality overrides a
modality in the JSON. Use the [field-of-view guide](references/fov-and-downloads.md)
to choose a grid.
