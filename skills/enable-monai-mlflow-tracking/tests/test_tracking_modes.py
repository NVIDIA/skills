# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real MONAI engines and a local MLflow store exercise the multi-mode skill."""

import importlib.util
import json
from copy import deepcopy
from pathlib import Path

import jsonschema
import pytest

# The repository's no-GPU CI omits the optional model/tracking stack.
torch = pytest.importorskip("torch")
Events = pytest.importorskip("ignite.engine").Events
MlflowClient = pytest.importorskip("mlflow").MlflowClient
ConfigParser = pytest.importorskip("monai.bundle").ConfigParser

SKILL = Path(__file__).resolve().parents[1]
SCRIPTS = SKILL / "scripts"


@pytest.mark.parametrize("mode", ["train", "validate", "infer"])
def test_manifest_schema_accepts_generated_modes(recipe, mode):
    overlay = overlay_for(recipe, mode=mode)
    schema = json.loads((SKILL / "validators/output_schema.json").read_text())
    jsonschema.validate(overlay, schema)
    changed = deepcopy(overlay)
    changed["monai_flow_mlflow_finalize"]["tracking"] = "@unrelated_owner"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(changed, schema)


@pytest.fixture
def recipe(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(
        "tracking_recipe", SCRIPTS / "add_monai_tracking.py"
    )
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    uri = f"sqlite:///{tmp_path / 'tracking.db'}"
    client = MlflowClient(tracking_uri=uri)
    client.create_experiment("modes", artifact_location=(tmp_path / "artifacts").as_uri())
    config = json.loads((SKILL / "fixtures/synthetic_bundle/configs/train.json").read_text())
    config["output_dir"] = str(tmp_path)
    config["checkpoint_path"] = str(tmp_path / "model.pt")
    return helper, config, uri, client


def execute(config, overlay, engine_id):
    parser = ConfigParser()
    parser.read_config(deepcopy(config))
    parser.update(overlay)
    parser.get_parsed_content("imports")
    parser.get_parsed_content("initialize")
    engine = parser.get_parsed_content(engine_id)
    handler = parser.get_parsed_content("monai_flow_mlflow") if overlay else None
    return engine, handler, parser


def overlay_for(recipe, config=None, **kwargs):
    helper, original, uri, _ = recipe
    return helper.build_overlay(
        config or original,
        tracking_uri=uri,
        experiment_name="modes",
        run_name="same-display-name",
        **kwargs,
    )


def test_separate_validation_shares_one_run_epoch_zero_and_intervals(recipe):
    _, config, uri, client = recipe
    original = deepcopy(config)
    baseline, _, _ = execute(config, {}, "trainer")
    losses, validations, observed = [], [], []
    baseline.add_event_handler(
        Events.ITERATION_COMPLETED,
        lambda e: losses.append(float(e.state.output["loss"].detach())),
    )
    baseline.run()
    reference = {k: v.detach().clone() for k, v in baseline.network.state_dict().items()}
    after, handler, parser = execute(
        config, overlay_for(recipe, artifact_ids=("checkpoint_path",)), "trainer"
    )
    evaluator = parser.get_parsed_content("evaluator")
    evaluator.add_event_handler(
        Events.EPOCH_COMPLETED,
        lambda e: validations.append(float(e.state.metrics["val_mse"])),
    )

    @after.on(Events.ITERATION_COMPLETED)
    def independent_read(engine):
        if observed:
            return
        other = MlflowClient(tracking_uri=uri)
        run = other.get_run(handler.run_id)
        history = other.get_metric_history(handler.run_id, "train_loss")
        assert run.info.status == "RUNNING" and history[0].step == 1
        assert engine.state.iteration == 1
        observed.append(run.info.run_id)

    after.run()
    assert original == config
    assert observed == [handler.run_id]
    assert all(torch.equal(reference[k], v) for k, v in after.network.state_dict().items())
    run = client.get_run(handler.run_id)
    assert run.info.status == "FINISHED" and handler.final_status == "FINISHED"
    history = client.get_metric_history(handler.run_id, "validation/val_mse")
    assert [m.step for m in history] == [0, 2, 4]
    assert [m.value for m in history] == validations
    assert [m.value for m in client.get_metric_history(handler.run_id, "train_loss")] == losses
    assert len(client.search_runs([run.info.experiment_id])) == 1
    assert [x.path for x in client.list_artifacts(handler.run_id)] == ["model.pt"]


@pytest.mark.parametrize("mode", ["validate", "infer"])
def test_standalone_modes_report_progress_without_training(recipe, mode):
    _, config, uri, client = recipe
    config = deepcopy(config)
    if mode == "infer":
        config["data"] = "$[{'image': torch.tensor([float(i), 1.0])} for i in range(4)]"
        config["evaluator"].pop("key_val_metric")
    baseline, _, _ = execute(config, {}, "evaluator")
    baseline.run()
    expected = baseline.state.output["pred"].detach().clone()
    metrics = dict(baseline.state.metrics)
    engine, handler, _ = execute(config, overlay_for(recipe, config, mode=mode), "evaluator")
    before = {k: v.clone() for k, v in engine.network.state_dict().items()}
    observed = []

    @engine.on(Events.ITERATION_COMPLETED)
    def read_progress(current):
        other = MlflowClient(tracking_uri=uri)
        assert other.get_run(handler.run_id).info.status == "RUNNING"
        assert (
            other.get_metric_history(handler.run_id, "workflow/iterations_completed")[-1].step
            == current.state.iteration
        )
        observed.append(current.state.iteration)

    engine.run()
    assert observed == [1, 2]
    assert torch.equal(expected, engine.state.output["pred"])
    assert all(torch.equal(before[k], v) for k, v in engine.network.state_dict().items())
    assert engine.state.metrics == metrics
    run = client.get_run(handler.run_id)
    assert run.info.status == "FINISHED"
    assert run.data.tags["workflow.mode"] == mode
    assert "train_loss" not in run.data.metrics
    assert all(run.data.metrics[k] == v for k, v in metrics.items())
    assert client.list_artifacts(handler.run_id) == []


def test_finetune_keeps_existing_loader_and_records_source_hash(recipe, tmp_path):
    import monai_bundle_tracking

    _, config, _, client = recipe
    config = deepcopy(config)
    source = tmp_path / "pretrained.pt"
    pretrained = torch.nn.Linear(2, 1)
    torch.save(pretrained.state_dict(), source)
    config["pretrained"] = str(source)
    config["trainer"]["train_handlers"].insert(
        0,
        {
            "_target_": "CheckpointLoader",
            "load_path": "@pretrained",
            "load_dict": {"model": "@network"},
        },
    )
    baseline, _, _ = execute(config, {}, "trainer")
    baseline.run()
    reference = {k: v.clone() for k, v in baseline.network.state_dict().items()}
    engine, handler, _ = execute(
        config,
        overlay_for(recipe, config, mode="finetune", checkpoint_id="pretrained"),
        "trainer",
    )
    engine.run()
    assert all(torch.equal(reference[k], v) for k, v in engine.network.state_dict().items())
    assert any(
        not torch.equal(pretrained.state_dict()[k], v)
        for k, v in engine.network.state_dict().items()
    )
    run = client.get_run(handler.run_id)
    assert run.data.params["source_checkpoint_sha256"] == monai_bundle_tracking.checkpoint_digest(
        source
    )
    assert run.data.tags["workflow.mode"] == "finetune"
    assert run.info.status == "FINISHED"
    assert client.list_artifacts(handler.run_id) == []


@pytest.mark.parametrize("failure_site", ["trainer", "evaluator", "checkpoint"])
def test_workflow_errors_preserve_exception_and_finalize_failed(recipe, failure_site, monkeypatch):
    _, config, _, client = recipe
    config = deepcopy(config)

    def fail(current):
        raise RuntimeError("original " + failure_site + " failure")

    if failure_site == "checkpoint":
        monkeypatch.setattr(
            "monai.handlers.CheckpointSaver.completed",
            lambda self, engine: fail(engine),
        )
    engine, handler, parser = execute(config, overlay_for(recipe, config), "trainer")
    if failure_site == "evaluator":
        parser.get_parsed_content("evaluator").add_event_handler(Events.ITERATION_STARTED, fail)
    elif failure_site == "trainer":
        engine.add_event_handler(Events.ITERATION_STARTED, fail)
    with pytest.raises(RuntimeError, match="original " + failure_site + " failure"):
        engine.run()
    assert client.get_run(handler.run_id).info.status == "FAILED"
    assert Path(
        config["checkpoint_path"]
    ).is_file(), "Original exception checkpoint must still be written"


def test_matching_run_names_do_not_adopt_previous_runs(recipe):
    _, config, _, client = recipe
    ids = []
    for _ in range(2):
        engine, handler, _ = execute(config, overlay_for(recipe), "trainer")
        engine.run()
        ids.append(handler.run_id)
    assert ids[0] != ids[1]
    assert all(client.get_run(r).info.status == "FINISHED" for r in ids)


@pytest.mark.parametrize("mode", ["infer", "deploy"])
def test_operation_context_records_existing_output_and_preserves_failures(recipe, tmp_path, mode):
    from monai_bundle_tracking import operation_run

    _, _, uri, client = recipe
    output = tmp_path / "result.json"
    options = {
        "tracking_uri": uri,
        "experiment_name": "modes",
        "run_name": "operation",
        "model_ref": "MONAI/spleen_ct_segmentation",
        "mode": mode,
    }
    with operation_run(**options, artifacts=[output]) as (_, identity):
        assert client.get_run(identity).info.status == "RUNNING"
        output.write_text('{"existing_operation": true}')
    assert client.get_run(identity).info.status == "FINISHED"
    assert [a.path for a in client.list_artifacts(identity)] == ["result.json"]
    with (
        pytest.raises(RuntimeError, match="original operation failed"),
        operation_run(**options) as (_, failed),
    ):
        raise RuntimeError("original operation failed")
    assert client.get_run(failed).info.status == "FAILED"
    with (
        pytest.raises(ValueError, match="not directories"),
        operation_run(**options, artifacts=[tmp_path]) as (_, rejected),
    ):
        pass
    assert client.get_run(rejected).info.status == "FAILED"


def test_multiple_evaluators_have_distinct_metrics_and_one_owner(recipe):
    _, config, _, client = recipe
    config = deepcopy(config)
    config["secondary"] = deepcopy(config["evaluator"])
    config["trainer"]["train_handlers"].append(
        {"_target_": "ValidationHandler", "validator": "@secondary", "interval": 1}
    )
    engine, handler, _ = execute(config, overlay_for(recipe, config), "trainer")
    engine.run()
    assert client.get_run(handler.run_id).info.status == "FINISHED"
    assert [
        m.step for m in client.get_metric_history(handler.run_id, "validation/evaluator/val_mse")
    ] == [0, 2, 4]
    assert [
        m.step for m in client.get_metric_history(handler.run_id, "validation/secondary/val_mse")
    ] == [1, 2, 3, 4]
    assert (
        len(
            client.search_runs(
                [
                    (
                        handler.cur_run.info.experiment_id
                        if handler.cur_run
                        else client.get_run(handler.run_id).info.experiment_id
                    )
                ]
            )
        )
        == 1
    )


def test_config_stack_plan_does_not_execute_expressions_and_keeps_overrides(recipe, tmp_path):
    import json
    import subprocess
    import sys

    _, config, uri, _ = recipe
    source = tmp_path / "source.json"
    source.write_text(json.dumps(config))
    override = tmp_path / "settings.yaml"
    override.write_text(
        "trainer#max_epochs: 2\nunused: \"$raise RuntimeError('must not execute')\"\n"
    )
    overlay = tmp_path / "mlflow.json"
    command = [
        sys.executable,
        str(SCRIPTS / "add_monai_tracking.py"),
        "--config",
        str(source),
        "--config",
        str(override),
        "--overlay",
        str(overlay),
        "--tracking-uri",
        uri,
        "--experiment-name",
        "modes",
        "--run-name",
        "stack",
    ]
    planned = subprocess.run(command, check=True, capture_output=True, text=True, timeout=30)
    assert not overlay.exists()
    parser = ConfigParser()
    parser.read_config([str(source), str(override)])
    parser.update(json.loads(planned.stdout))
    assert parser.get("trainer#max_epochs") == 2
    assert parser.get("trainer#train_handlers")[1:-1] == config["trainer"]["train_handlers"]


@pytest.mark.parametrize("reason", ["duplicate", "unresolved", "custom", "missing_checkpoint"])
def test_preparation_rejects_unsupported_or_duplicate_workflows(recipe, reason):
    _, config, _, _ = recipe
    config = deepcopy(config)
    options = {}
    if reason == "duplicate":
        config["already"] = {"_target_": "monai.handlers.MLFlowHandler"}
    elif reason == "unresolved":
        config["trainer"]["train_handlers"] = "$custom_handler_factory()"
    elif reason == "custom":
        config["trainer"]["_target_"] = "external.CustomTrainer"
    else:
        options["mode"] = "finetune"
    with pytest.raises((ValueError, TypeError)):
        overlay_for(recipe, config, **options)


def test_referenced_handlers_preserve_later_parameter_overrides(recipe):
    _, config, _, client = recipe
    config = deepcopy(config)
    config["handlers"] = config["trainer"]["train_handlers"]
    config["trainer"]["train_handlers"] = "@handlers"
    overlay = overlay_for(recipe, config)
    # A run-specific input/cadence override applied after overlay generation must
    # still reach the original referenced handler, rather than a copied snapshot.
    config["handlers"][0]["interval"] = 1
    engine, handler, _ = execute(config, overlay, "trainer")
    engine.run()
    assert [m.step for m in client.get_metric_history(handler.run_id, "validation/val_mse")] == [
        0,
        1,
        2,
        3,
        4,
    ]
