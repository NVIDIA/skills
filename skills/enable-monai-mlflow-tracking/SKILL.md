---
name: enable-monai-mlflow-tracking
description: Used for adding live MLflow tracking to existing MONAI bundle training, fine-tuning, evaluation or inference, and for recording a bundle model's inference or deployment operation as its own MLflow run. Not for arbitrary custom engines, model registration or clinical use.
license: CC-BY-4.0 AND Apache-2.0
allowed-tools: Bash, Read, Write
metadata:
  author: NVIDIA MedTech <noreply@nvidia.com>
  tags: [MONAI, MLflow, MedTech]
---

# MONAI Bundle MLflow Tracking

## Purpose

Add observability to an existing MONAI workflow using native MONAI MLFlowHandler
callbacks. Preserve its data, model, loss, optimizer, validation and checkpoints.
The manifest describes **overlay generation**: ordered `config_files` and a
tracking destination become a JSON `tracking_overlay`. Executing that overlay
is a separate, caller-requested step in the bundle's supported environment.

## Prerequisites

- Python 3.10+ and `monai>=1.4,<1.6` for config inspection/overlay generation.
- Execution additionally needs the bundle's working Torch/runtime dependencies,
  `pytorch-ignite>=0.5,<0.6` and `mlflow>=3.8,<4`. These ranges bound the tested
  API family; each bundle retains its own demonstrated runtime requirements.
- Identify the bundle root, metadata, ordered JSON/YAML configs, bundled code,
  supported entrypoint, inputs, optional checkpoint and writable output location.
  The helper requires explicit SupervisedTrainer/SupervisedEvaluator nodes.
- Select a tracking URI, experiment and run name. Preparation does not contact
  MLflow. Before execution, confirm the destination is accessible from the
  process running the model and inspect existing tracking handlers/runs.
- Keep the complete skill folder. Add its `scripts/` and the bundle's existing
  code directory to the model interpreter's import path when using the overlay.
  No MONAI Flow repository or package is required.
- No environment variables are required by the planner. Live tracking can use
  existing MLflow/Databricks authentication; see [Databricks](references/databricks.md).
  Preserve managed Torch/MLflow; resolve actual runtime conflicts before running.

## Instructions

1. Read [preparation](references/preparation.md) for the selected mode. Resolve
   missing inputs and retain the original config order and working entrypoint.
2. Run `scripts/add_monai_tracking.py` with the complete config stack and caller's
   destination. Hosts with a script helper can use
   `run_script("scripts/add_monai_tracking.py", args=[...])`.
3. Inspect the JSON plan; add `--apply` only to write a new overlay. Existing
   files are never overwritten. Do not replace the training loop or add duplicate
   tracking. Prefer a canonical model skill's existing tracking flags when suitable.
4. For requested execution, follow [training/evaluation](references/training-validation.md)
   or [inference](references/inference-deployment.md), using the original bundle
   plus the overlay and importable companion. On Databricks, read the reference
   above first; shell subprocesses do not imply notebook authentication.
5. Apply [behavioral acceptance](references/acceptance.md): independently read
   real progress while RUNNING, compare actual evaluator metrics and unchanged
   results/checkpoints, then check terminal status. Report unperformed checks.

## Available Scripts

| Script | Purpose | Arguments |
|---|---|---|
| `scripts/add_monai_tracking.py` | Generate an additive JSON overlay using MONAI ConfigParser. | `--config CONFIG [--config OVERRIDE] --overlay NEW.json --tracking-uri URI --experiment-name NAME --run-name NAME [--mode train\|finetune\|validate\|infer] [--trainer-id ID] [--evaluator-id ID] [--validation-evaluator-id ID] [--checkpoint-config-id ID] [--param-config-id ID] [--artifact-config-id ID] [--apply]`; fixture values: `databricks`, `monai-tracking`, `overlay-review`. |
| `scripts/monai_bundle_tracking.py` | Native MONAI lifecycle companion. | Imported only; do not call directly. |

## Examples

From the repository root, this synthetic fixture generates an overlay only:

```bash
python skills/enable-monai-mlflow-tracking/scripts/add_monai_tracking.py \
  --config skills/enable-monai-mlflow-tracking/fixtures/synthetic_bundle/configs/train.json \
  --overlay runs/monai_tracking/overlay.json \
  --tracking-uri databricks --experiment-name monai-tracking \
  --run-name overlay-review --mode train
```

For a real bundle, substitute its configs and caller-selected destination.
Repeat `--config` in original load order. Without `--apply`, no files, MLflow
store, network request or model run are created. With `--apply`, stdout and the
new file contain the same overlay; a schema-valid overlay proves preparation,
not training success. The only planner write is `<caller-provided --overlay>`
when `--apply` is selected. Keep generated outputs and user data outside the skill.

## Limitations

- Explicit MONAI engines only; custom engine expressions need model-specific review.
- No cross-process transport, distributed-training proof or universal bundle support.
- Registration, serving and post-hoc evidence export are separate capabilities.
- Fine-tuning preserves an existing CheckpointLoader; it does not invent one.
- No medical-image, dataset or weight uploads by default. Select individual
  closed artifacts explicitly. No model-quality or clinical claims.

## Troubleshooting

| Error | Cause | Fix |
|---|---|---|
| Missing dependency or companion | Wrong interpreter/import path. | Check the bundle runtime and expose this skill's `scripts/`; keep managed frameworks. |
| Explicit engine/config ID required | Ambiguous or unsupported config. | Supply the actual ID or use the model's supported tracking route. |
| Tracking already present | Existing handler/overlay found. | Inspect and extend that owner instead of adding another. |
| Overlay path already exists | Output would replace a file. | Select a new path and review against the unchanged source stack. |
| No remote metrics | Wrong reporting process/destination or tracking failure. | Check the actual run and exception; preserve failure and verify native notebook access separately. |

## Licensing

Documentation, including this skill file, is licensed under CC-BY-4.0.
Python source and tests are licensed under Apache-2.0. The combined skill
uses both licenses according to this content split; they are not alternatives.
See the repository [LICENSE](https://github.com/NVIDIA-Medtech/medical-AI-skills/blob/dev/LICENSE) for both complete license texts and
[NOTICE.txt](NOTICE.txt) for dependency attributions.
