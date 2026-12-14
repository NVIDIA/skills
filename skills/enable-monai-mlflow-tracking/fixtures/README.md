# Fixture provenance

`synthetic_bundle/configs/train.json` defines a deterministic CPU linear model
with inline scalar tensors, a separate evaluator at epoch zero and every other
epoch, and an original checkpoint writer. It contains no medical data, weights,
downloads or credentials. The metadata identifies it as a synthetic test model.
The config is executable only when explicitly parsed and run; overlay planning
loads its structure without evaluating its expressions.

The contract smoke uses the configs directory as its fixture. It generates JSON
on stdout without running the model, writing an overlay or contacting MLflow.
CPU lifecycle tests override only the fixture output directory into temporary
storage and execute identical baseline/tracked recipes there.

`duplicate_tracking/train.json` already declares a tracking handler.
`unsupported_engine/train.json` declares an unsupported custom trainer.
Both must fail clearly before writing files or creating MLflow runs.
