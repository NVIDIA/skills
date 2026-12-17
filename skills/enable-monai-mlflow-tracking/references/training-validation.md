# Native bundle training, fine-tuning and evaluation

Use the canonical MedTech wrapper's supported MLflow options first. An explicit
remote experiment/URI is needed when remote tracking is intended. Do not assume
a private training interpreter inherits native notebook authentication. The
host's proven parent-reporting adapter can bridge that boundary; do not copy or
replace the model implementation merely to obtain tracking.

## Generate an overlay

In a supported local MONAI/Torch/Ignite/MLflow environment, with `SKILL_DIR`
pointing to this skill folder:

```bash
python "$SKILL_DIR/scripts/add_monai_tracking.py" \
  --config /path/to/bundle/configs/train.json \
  --overlay /path/to/new/mlflow.json --mode train \
  --trainer-id train#trainer \
  --tracking-uri sqlite:////tmp/selected-experiment.db \
  --experiment-name selected-experiment --run-name UNIQUE_NAME \
  --param-config-id seed
```

Without `--apply`, this prints JSON without executing the config, writing files
or contacting MLflow. Inspect it, then add `--apply` to write the new overlay.
Repeat `--config` in load order for JSON/YAML overrides; MONAI performs the
merge without evaluating bundle expressions. Omit `--trainer-id` when there is
exactly one explicit SupervisedTrainer.
Original handler references and their relative order are preserved. Generate
against the full intended config stack. For inline handler definitions,
regenerate the overlay after changing their fields rather than applying an
overlay made from an older inline snapshot. Non-list
custom expressions are reported for inspection rather than rewritten.

The helper follows the trainer's existing ValidationHandler references to
SupervisedEvaluators. `--validation-evaluator-id ID` can select additional known
separate evaluators. The existing validation cadence is unchanged; merely
selecting an evaluator does not cause it to run. Unreferenced/custom validation
callbacks require inspecting their actual contract; a missing discovery result
is not proof that the workflow lacks validation.

The generated owner starts before existing start handlers, including validation
at epoch zero. Metric observation and finalization are attached after existing
handlers so original metrics and closed checkpoints are available. Separate
validation metrics use `validation/<original-name>` at the trainer's epoch;
multiple evaluators additionally include their config ID to avoid collisions.
Validation failures propagate to the owner; the evaluator never finalizes the
training run. Every invocation creates a fresh run, even if display names match.

Expose the companion and the bundle's existing code path when executing:

```bash
PYTHONPATH="$SKILL_DIR/scripts:$BUNDLE_ROOT/scripts:${PYTHONPATH:-}" \
  python -m monai.bundle run \
    --config_file "['/path/to/bundle/configs/train.json','/path/to/new/mlflow.json']"
```

Use the bundle's documented launch syntax/config stack if it differs from this
example. Preserve its initialize/run/finalize actions. The helper does not
choose datasets, reduce training, invent labels or load checkpoints for you.

## Fine-tuning and standalone validation

For fine-tuning, add `--mode finetune --checkpoint-config-id pretrained_path`.
That ID must already feed a MONAI CheckpointLoader in the inspected config. The
runtime verifies the selected file and records its SHA-256; it does not add or
change the loader. A custom loading expression needs its model-specific recipe.
Distinguish weight initialization from resuming optimizer/scheduler state. Keep
the original best-checkpoint selection and verifier, including cases in which
validation fails to improve.

For standalone labeled validation, use `--mode validate --evaluator-id ID` with
its actual evaluation config. The overlay modifies `val_handlers`, records
iteration progress and the evaluator's actual metrics, and never starts the
trainer. Check the checkpoint/dataset identity. Standalone validation owns a
new run; training-time validation shares the existing owner. Run IDs and source
checkpoint hashes provide lineage without resuming a closed training run.

`--artifact-config-id ID` selects an individual closed output file. Artifact
logging waits until existing completion handlers finish and rejects directories
or missing files. No artifact is uploaded unless selected. Required tracking
errors fail the operation; preserve the model's exception and inspect the run's
terminal status when finalization itself cannot reach the server.
