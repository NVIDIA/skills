# Inference and packaging boundaries

Use the model's existing inference/export/packaging implementation. These modes
must not initialize an optimizer, run a trainer or invent a loss/accuracy score.
Keep the chosen checkpoint, preprocessing, postprocessing, label mapping and
prompt semantics. Preserve output files and run the model's existing verifier
when that is part of the requested workflow.

## Inference

For an explicit MONAI SupervisedEvaluator used for inference, generate an
overlay with `add_monai_tracking.py --mode infer --evaluator-id ID` and the same
required destination/config arguments as the training recipe. It logs iteration
progress and whatever metrics the original evaluator actually computes. It does
not request labels or add evaluation metrics to label-free inference. Compare
baseline/tracked outputs and unchanged weights on a representative input.

For a non-Ignite BundleWorkflow or canonical MedTech wrapper, keep that exact
entrypoint. Use `operation_run` around the existing call if operation tracking is
wanted. It creates one fresh run, exposes its RUNNING state during execution,
records elapsed time, finalizes according to the operation outcome, and logs
only selected files after the call returns. It does not extract arbitrary
metrics from stdout or imply iteration-level instrumentation.

```python
from monai_bundle_tracking import operation_run

# run_existing_inference is the already inspected model entrypoint, not a new
# implementation supplied by this tracking skill.
with operation_run(
    tracking_uri=selected_uri,
    experiment_name=selected_experiment,
    run_name=unique_name,
    model_ref=selected_bundle_or_medtech_revision,
    mode="infer",
    artifacts=[selected_closed_summary_file],
) as (client, run_id):
    result = run_existing_inference(existing_arguments)
    # Check the model's result/verifier contract here. If the wrapper reports
    # failure in JSON rather than raising, raise with that failure before exit.
```

Do not upload images/masks or raw model result JSON automatically. Inspect the
selected summary for input paths, identifiers or embedded data before selecting
it. The existing MedTech evidence exporter is suitable for completed evidence;
that remains different from adding live training callbacks.

## Deploy/export/package

First inspect whether the model has an existing export or MONAI Deploy recipe.
Report target format, dependencies, entrypoint, signature, source checkpoint
identity and a representative inference input. Keep export/packaging separate
from registry publication, container startup or endpoint deployment. Execute
only the portion requested; do not create a cloud resource as a preparation step.

Where pipeline-generator is already configured, inspect `pg gen --help` and the
model's supported configuration. The repository's existing route has the shape:

```text
MONAI bundle -> pipeline-generator -> MONAI Deploy app/MAP
             -> existing MLflow pyfunc wrapper -> representative prediction
```

`pg gen MODEL_ID --output NEW_APP_DIR` generates an app; the installed version
and model recipe determine whether downloads or subsequent container/MAP build
steps are required. Do not treat generation alone as successful deployment.
Wrap an existing export/packaging call in `operation_run(mode="deploy", ...)`
when tracking is requested. Select a small closed build manifest, not an entire
app tree, checkpoint directory or container cache.

Use a host's existing, documented packaging implementation when available;
this skill supplies no pyfunc model adapter, registry publication or serving
implementation. Those are separate capabilities and side effects. A local
context-manager test or tracked stub does not validate a real MAP build,
pyfunc round trip or running service. Report those separately when requested.
