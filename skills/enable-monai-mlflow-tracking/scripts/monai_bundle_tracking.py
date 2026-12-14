#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small lifecycle companion to MONAI's MLFlowHandler; no model implementation."""

from __future__ import annotations

import hashlib
import logging
import time
from contextlib import contextmanager
from pathlib import Path

from ignite.engine import Events
from mlflow import MlflowClient
from monai.handlers import MLFlowHandler


def checkpoint_digest(path):
    source = Path(path)
    if not source.is_file():
        raise ValueError("The selected source checkpoint must be an existing file")
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def log_files(client, run_id, paths):
    # MONAI's native artifact option recursively walks directories. This recipe
    # intentionally accepts individually selected, closed output files only.
    selected = [Path(p) for p in paths if p]
    if any(not p.is_file() for p in selected):
        raise ValueError("Select existing output files, not directories or missing paths")
    for path in selected:
        client.log_artifact(run_id, str(path))


class BundleMLFlowHandler(MLFlowHandler):
    """One owning engine, with read-only observation of its separate evaluators."""

    def __init__(
        self,
        *,
        mode="train",
        evaluators=None,
        validation_prefix="validation/",
        source_checkpoint=None,
        **kwargs,
    ):
        if mode not in {"train", "finetune", "validate", "infer"}:
            raise ValueError("Select a supported bundle execution mode")
        kwargs["close_on_complete"] = False
        super().__init__(**kwargs)
        self.mode = mode
        self.evaluators = evaluators or {}
        self.validation_prefix = validation_prefix
        self.source_checkpoint = source_checkpoint
        self.run_id = None
        self.final_status = None
        self.finalization_error = None
        self._owner = None

    def attach(self, engine):
        if self._owner is not None:
            raise ValueError("Use one tracking handler per owning engine")
        self._owner = engine
        engine.add_event_handler(Events.STARTED, self.start)
        # Mark tracking first without short-circuiting the bundle's exception
        # handlers (CheckpointSaver may save a recovery checkpoint then raise).
        engine.add_event_handler(Events.EXCEPTION_RAISED, self.record_failure)
        for name, evaluator in self.evaluators.items():
            if evaluator is engine:
                raise ValueError("A separate evaluator cannot be its own owner")
            evaluator.add_event_handler(
                Events.EPOCH_COMPLETED, self.validation_completed, engine, name
            )
            evaluator.add_event_handler(Events.EXCEPTION_RAISED, self.failed)

    def attach_logging(self, engine):
        if engine is not self._owner:
            raise ValueError("The finalizer must reference this engine's tracking owner")
        super().attach(engine)
        if self.mode in {"validate", "infer"}:
            engine.add_event_handler(Events.ITERATION_COMPLETED, self.progress)
        engine.add_event_handler(Events.COMPLETED, self.finish)
        engine.add_event_handler(Events.EXCEPTION_RAISED, self.failed)

    def start(self, engine):
        if self.run_id is not None:
            raise ValueError("Create a fresh handler for each workflow execution")
        provenance = {}
        if self.source_checkpoint:
            provenance["source_checkpoint_sha256"] = checkpoint_digest(self.source_checkpoint)
        if self.mode == "finetune" and not provenance:
            raise ValueError("Fine-tuning requires an existing source checkpoint")
        self._set_experiment()
        # Never adopt another RUNNING/FAILED run by matching a display name.
        self.cur_run = self.client.create_run(
            self.experiment.experiment_id,
            run_name=self.run_name,
            tags={"workflow.mode": self.mode},
        )
        self.run_id = self.cur_run.info.run_id
        self.started = time.monotonic()
        super().start(engine)
        if provenance:
            self._log_params(provenance)

    def validation_completed(self, evaluator, trainer, name):
        if self.cur_run is None:
            raise RuntimeError("Validation ran outside its owning tracking lifecycle")
        prefix = self.validation_prefix
        if len(self.evaluators) > 1:
            prefix += name.replace("#", ".") + "/"
        self._log_metrics(
            {prefix + k: v for k, v in evaluator.state.metrics.items()},
            step=trainer.state.epoch,
        )

    def progress(self, engine):
        self._log_metrics(
            {"workflow/iterations_completed": engine.state.iteration},
            step=engine.state.iteration,
        )

    def complete(self):
        # FinalizeTracking is last in the original engine's handler list, after
        # CheckpointSaver and other completion handlers have closed their files.
        pass

    def finish(self, engine):
        if engine is not self._owner or self.cur_run is None:
            raise RuntimeError("Only the owning engine can finalize this run")
        log_files(self.client, self.run_id, self.artifacts)
        self._log_metrics({"workflow/elapsed_seconds": time.monotonic() - self.started})
        super().close()
        self.final_status = self.client.get_run(self.run_id).info.status

    def record_failure(self, engine, exception):
        if self.run_id and self.final_status != "FAILED":
            try:
                self.client.set_terminated(self.run_id, status="FAILED")
                self.final_status = "FAILED"
                self.cur_run = None
            except Exception as error:  # noqa: BLE001 - preserve the workflow error
                self.finalization_error = type(error).__name__
                logging.getLogger(__name__).warning("Failed-run finalization failed")

    def failed(self, engine, exception):
        self.record_failure(engine, exception)
        # Ignite treats having an exception handler as handling the error; make
        # propagation explicit if no original handler already raised it.
        raise exception


class FinalizeTracking:
    """Close the owner's run after the bundle's existing completion handlers."""

    def __init__(self, tracking):
        self.tracking = tracking

    def attach(self, engine):
        self.tracking.attach_logging(engine)


@contextmanager
def operation_run(*, tracking_uri, experiment_name, run_name, model_ref, mode, artifacts=()):
    """Track an existing MedTech inference or packaging call without rewriting it.

    This records operation state/duration and selected outputs. It is not a
    substitute for iteration callbacks or the canonical model's quality verifier.
    """
    if mode not in {"infer", "deploy"} or not all(
        (tracking_uri, experiment_name, run_name, model_ref)
    ):
        raise ValueError("Select infer/deploy and an explicit model and destination")
    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(experiment_name)
    eid = experiment.experiment_id if experiment else client.create_experiment(experiment_name)
    run = client.create_run(
        eid,
        run_name=run_name,
        tags={"workflow.mode": mode, "workflow.model": model_ref},
    )
    started = time.monotonic()
    try:
        yield client, run.info.run_id
        log_files(client, run.info.run_id, artifacts)
        client.log_metric(run.info.run_id, "workflow/elapsed_seconds", time.monotonic() - started)
        client.set_terminated(run.info.run_id, status="FINISHED")
    except BaseException:
        try:
            client.set_terminated(run.info.run_id, status="FAILED")
        except Exception:  # noqa: BLE001 - preserve the original operation failure
            logging.getLogger(__name__).warning("Failed-run finalization failed")
        raise
