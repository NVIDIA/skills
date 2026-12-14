# Behavioral acceptance by mode

Distinguish helper execution from agent acceptance. To test the skill itself,
start a fresh agent conversation with the skill, untouched source bundle and
the user's task; withhold completed overlays and reviewer answers. Inspect the
generated diff, invoke it only within the test's execution scope, and record any
corrective prompts. On Genie Code, test explicit skill invocation and natural
discovery in separate fresh chats. Passing locally does not establish Genie
behavior, cloud runtime compatibility or MLflow UI inspection.

Start from a working model entrypoint and retain its source/config identity.
The after variant changes observability only. Apply any deliberate smoke
settings identically to both variants and declare numerical tolerances before
execution. Use exact replay for deterministic CPU fixtures; do not loosen a
tolerance after seeing a failure. A valid process exit is not sufficient.

| Mode | Required evidence |
| --- | --- |
| Train | Same actual loss trajectory and final weights; live iteration loss; original validation/checkpoint handlers still run; actual separate-evaluator values and trainer-aligned steps; FINISHED only after outputs close. |
| Fine-tune | Training checks plus the source checkpoint hash, unchanged original loading/resume/freeze policy, and evidence of actual weight updates when expected; retain the original best-checkpoint decision. |
| Standalone validation | Selected checkpoint and evaluation-set identity; same predictions/weights/actual metrics before and after; progress readable while RUNNING; no training started. |
| Label-free inference | Same output tensors/files, geometry, labels and unchanged weights; readable RUNNING progress; no fabricated loss/accuracy and no new label requirement. |
| Deploy/package | Selected artifact/revision, original export/build outcome, dependency/entrypoint/signature contract, and round-trip inference when actually executed. A context-manager unit test or generated app is not an executed MAP build/service. |

For live tracking, use another client while execution is held inside a callback
and before the owning engine can finish. Read a real first loss or inference
progress point from a RUNNING run. Then read back required histories and terminal
state. Final timestamps alone do not prove live behavior.

Exercise separate-evaluator validation at epoch zero and at a non-unit interval;
ensure it shares one run and cannot close training early. Check a failure in
training, validation or checkpoint completion: preserve the original exception,
finalize the owned run as FAILED where possible, and expose any finalization
failure. Two executions with the same display name must create distinct runs.
Check rejection of duplicate tracking and directory/missing-file uploads.

Select only explicit, closed output files. Checkpoint provenance is a hash,
not automatic weight upload. Keep datasets, images, label maps and config trees
out of automatic artifact selection. Verifier/quality evidence is separate
from schema success, progress logging and deterministic replay.

The bundled synthetic CPU fixture and tests exercise the lifecycle companion
without model downloads or a remote service. Retained before/after comparisons
also cover spleen CT, prostate MRI, BraTS MRI, the YAML segmentation template
and the 2D classification template. These are integration smokes, including
declared same-case training/validation reuse; they establish no holdout quality.

The exact saved Genie-generated spleen overlay passed Databricks A10 training
with independent live loss reads, actual evaluator metrics, preserved checkpoints
and matching results. Its job was launched by a notebook runner. Independent
fresh-chat discovery/execution and visual chart inspection remain separate
partner checks. The separate NV-Segment native-parent proof does not establish
cross-process transport in this generic companion. Preserve local-only scope
when requested; cloud acceptance is unnecessary for preparing an overlay.
