# Prepare the selected mode

Inspect source files before executing a bundle: MONAI config expressions and
bundled code are executable. Use the caller's trusted model/version and its
supported runtime. Inspect a MedTech skill's manifest, actual wrapper arguments
and paired verifier instead of guessing flags from another model.

For a MONAI bundle, identify `configs/metadata.json`, the ordered config files,
bundle code import path, model weights, and `initialize`/`run`/`finalize` or
BundleWorkflow entrypoint. Retain the revision and config hashes. Config format
alone does not guarantee a SupervisedTrainer/SupervisedEvaluator: the overlay
helper is for those explicit engine nodes. For a composed JSON/YAML stack, repeat `--config`
in original load order. The helper uses MONAI ConfigParser to merge the files
without resolving executable expressions. Keep that same ordering at execution;
do not silently drop overrides.

| Requested stage | Inputs to resolve before running | Evidence to preserve |
| --- | --- | --- |
| Training | Training/validation datalists, patient split, image/label alignment, label IDs, network/optimizer/loss, schedule, workers/device, existing checkpoint writers | Actual loss, evaluator metrics, checkpoints and terminal state |
| Fine-tuning | All training inputs plus source checkpoint/version/hash, existing loader, freeze policy, class mapping, weight-init vs full optimizer/scheduler resume semantics | Source lineage, actual updates, selected final/best checkpoint and actual validation |
| Validation | Selected checkpoint, labeled evaluation set/split, transforms/spacing, evaluator metrics and reduction | Actual metric names/values/steps and result identity |
| Inference | Selected checkpoint, supported input geometry/modality/prompts, preprocessing/postprocessing and output contract | Actual outputs, geometry/label checks and duration; no accuracy without reference labels |
| Deployment | Existing bundle/app artifacts, export format, target runtime, model signature and representative inference input | Build/export identity, dependency/entrypoint contract and round-trip smoke result if executed |

Check modality order and label conventions against both the dataset and bundle,
not just the channel count or set of integer labels. For example, MSD BrainTumour
needs separate modality files in the BraTS bundle's order and a recorded `3 -> 4`
enhancing-tumor label conversion. Make any conversion explicit in prepared inputs,
preserve the source files and geometry, and use identical inputs before/after.

Verify only the dependencies the selected stage needs in its existing runtime;
use a disposable local environment for missing application packages. Bundle
metadata records reference versions; it does not by itself require replacing
every installed package with those exact versions. Distinguish a demonstrated
model-specific requirement from a historical tested version. On Databricks,
preserve managed Torch/MLflow and use an already validated compatibility recipe
when available. If the model truly requires an incompatible framework version,
report that conflict and propose a supported route rather than silently
downgrading the platform or ignoring the model requirement. Do not
replace a working model-specific pin with the generic example's version. In
particular, NV-Segment-CT fine-tuning's canonical MONAI 1.4 constraint remains
separate from the generic handler's MONAI 1.5 local tests. If the untracked baseline fails, classify input/runtime compatibility before
changing observability. Do not cast labels or replace the original loss simply
to make a tracking comparison pass. Cached weights/data
are preferable; downloading or allocating compute is a separate execution step.

For smoke tests, state reduced epochs/ROI, the comparison tolerance and any
reuse of cases before execution. Apply the same smoke overrides to before and
after. Reusing one case for training and validation tests integration only.
Check for an already configured tracking URI/experiment, selected output files,
and parent training run/checkpoint identity when evaluating a previous result.
Do not infer a checkpoint's quality from its filename or a successful run.

Return a short concrete plan: selected mode and entrypoint, required inputs,
missing prerequisites, output locations, proposed tracking changes and checks.
If only preparation was requested, stop there without executing the workflow.
