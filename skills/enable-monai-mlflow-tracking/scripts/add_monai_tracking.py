#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plan an additive MLflow overlay for explicit MONAI trainer/evaluator configs."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from typing import Any


def lookup(config: dict, identifier: str) -> Any:
    value = config
    for key in identifier.replace("::", "#").split("#"):
        if isinstance(value, list) and key.isdecimal():
            value = value[int(key)]
        elif isinstance(value, dict) and key in value:
            value = value[key]
        else:
            raise ValueError(f"Config ID does not exist: {identifier}")
    return value


def nodes(value, prefix=""):
    if isinstance(value, dict):
        yield prefix, value
        items = value.items()
    elif isinstance(value, list):
        items = enumerate(value)
    else:
        return
    for key, item in items:
        yield from nodes(item, f"{prefix}#{key}".lstrip("#"))


def target(value, name):
    return isinstance(value, dict) and value.get("_target_") in {
        name,
        "monai.engines." + name,
        "monai.handlers." + name,
    }


def has_tracking(value: Any) -> bool:
    return any(
        str(node.get("_target_", "")).endswith(("MLFlowHandler", "FinalizeTracking"))
        for _, node in nodes(value)
    )


def resolve(config, value):
    seen = set()
    while isinstance(value, str) and value.startswith(("@", "%")):
        if value in seen:
            raise ValueError("Cyclic config reference")
        seen.add(value)
        value = lookup(config, value[1:])
    return value


def select_engine(config, identifier, name):
    if identifier is None:
        matches = [key for key, node in nodes(config) if target(node, name)]
        if len(matches) != 1:
            raise ValueError(f"Select an explicit config ID for {name}: {matches}")
        identifier = matches[0]
    engine = lookup(config, identifier)
    if not target(engine, name):
        raise ValueError(f"This helper requires an explicit MONAI {name} config")
    return identifier, engine


def handler_list(config, engine, field):
    handlers = resolve(config, engine.get(field, []))
    if not isinstance(handlers, list):
        raise TypeError("Review custom handler expressions manually; expected a list/reference")
    return deepcopy(handlers)


def build_overlay(
    config: dict,
    *,
    tracking_uri: str,
    experiment_name: str,
    run_name: str,
    trainer_id: str | None = None,
    evaluator_id: str | None = None,
    mode: str = "train",
    validation_ids: tuple[str, ...] = (),
    checkpoint_id: str | None = None,
    param_ids: tuple[str, ...] = (),
    artifact_ids: tuple[str, ...] = (),
) -> dict:
    if not all((tracking_uri, experiment_name, run_name)):
        raise ValueError("Tracking URI, experiment and a unique run name are required")
    if mode not in {"train", "finetune", "validate", "infer"}:
        raise ValueError("Use the deployment recipe for packaging; select a supported engine mode")
    if has_tracking(config) or any(k.startswith("monai_flow_mlflow") for k in config):
        raise ValueError("Tracking is already present; inspect it instead of adding a duplicate")
    training = mode in {"train", "finetune"}
    if (training and evaluator_id) or (not training and (trainer_id or validation_ids)):
        raise ValueError("Select engine IDs appropriate to the requested mode")
    identifier, engine = select_engine(
        config,
        trainer_id if training else evaluator_id,
        "SupervisedTrainer" if training else "SupervisedEvaluator",
    )
    field = "train_handlers" if training else "val_handlers"
    existing = handler_list(config, engine, field)
    evaluators = list(validation_ids)
    if training:
        for item in existing:
            handler = resolve(config, item)
            if target(handler, "ValidationHandler"):
                reference = handler.get("validator")
                if not isinstance(reference, str) or not reference.startswith("@"):
                    raise ValueError("Select a referenced evaluator for ValidationHandler")
                evaluators.append(reference[1:])
    evaluators = list(dict.fromkeys(evaluators))
    for key in evaluators:
        select_engine(config, key, "SupervisedEvaluator")
    if mode == "finetune" and not checkpoint_id:
        raise ValueError("Fine-tuning requires --checkpoint-config-id for the existing loader")
    if checkpoint_id:
        lookup(config, checkpoint_id)
        if mode == "finetune" and not any(
            target(node, "CheckpointLoader") and node.get("load_path") == "@" + checkpoint_id
            for _, node in nodes(config)
        ):
            raise ValueError("The selected checkpoint must already feed a MONAI CheckpointLoader")
    handler = {
        "_target_": "monai_bundle_tracking.BundleMLFlowHandler",
        "tracking_uri": tracking_uri,
        "experiment_name": experiment_name,
        "run_name": run_name,
        "mode": mode,
        "iteration_log": training,
        "epoch_log": True,
        "tag_name": "train_loss",
    }
    if training:
        decollate = resolve(config, engine.get("decollate", True))
        if not isinstance(decollate, bool):
            raise TypeError("Resolve decollate before selecting a loss transform")
        handler["output_transform"] = (
            "$lambda output: output[0]['loss']" if decollate else "$lambda output: output['loss']"
        )
    if evaluators:
        handler["evaluators"] = {key: "@" + key for key in evaluators}
    if checkpoint_id:
        handler["source_checkpoint"] = "@" + checkpoint_id
    if param_ids:
        for key in param_ids:
            lookup(config, key)
        handler["experiment_param"] = {key.replace("#", "."): "@" + key for key in param_ids}
    if artifact_ids:
        for key in artifact_ids:
            lookup(config, key)
        handler["artifacts"] = ["@" + key for key in artifact_ids]
    original_handlers = engine.get(field, [])
    handlers = (
        f"$[@monai_flow_mlflow] + @{original_handlers[1:]} + [@monai_flow_mlflow_finalize]"
        if isinstance(original_handlers, str) and original_handlers.startswith("@")
        else ["@monai_flow_mlflow", *existing, "@monai_flow_mlflow_finalize"]
    )
    return {
        "monai_flow_mlflow": handler,
        "monai_flow_mlflow_finalize": {
            "_target_": "monai_bundle_tracking.FinalizeTracking",
            "tracking": "@monai_flow_mlflow",
        },
        # Start before validation-at-start; finalize after existing checkpoint
        # callbacks. Preserve the relative order and definitions of originals.
        f"{identifier}#{field}": handlers,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        action="append",
        required=True,
        help="JSON/YAML config in load order; repeat for overrides",
    )
    parser.add_argument("--overlay", type=Path, required=True)
    parser.add_argument("--tracking-uri", required=True)
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument(
        "--mode", choices=["train", "finetune", "validate", "infer"], default="train"
    )
    parser.add_argument("--trainer-id")
    parser.add_argument("--evaluator-id")
    parser.add_argument("--validation-evaluator-id", action="append", default=[])
    parser.add_argument("--checkpoint-config-id")
    parser.add_argument("--param-config-id", action="append", default=[])
    parser.add_argument("--artifact-config-id", action="append", default=[])
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    from monai.bundle import ConfigParser

    # MONAI's own merge supports #/:: IDs and +handler overrides. Loading does
    # not resolve executable expressions, imports or the bundle's run actions.
    config = ConfigParser.load_config_files([str(p) for p in args.config])
    overlay = build_overlay(
        config,
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment_name,
        run_name=args.run_name,
        mode=args.mode,
        trainer_id=args.trainer_id,
        evaluator_id=args.evaluator_id,
        validation_ids=tuple(args.validation_evaluator_id),
        checkpoint_id=args.checkpoint_config_id,
        param_ids=tuple(args.param_config_id),
        artifact_ids=tuple(args.artifact_config_id),
    )
    text = json.dumps(overlay, indent=2) + "\n"
    print(text, end="")
    if args.apply:
        if args.overlay.resolve() in {p.resolve() for p in args.config} or args.overlay.exists():
            raise ValueError("Select a new overlay path; existing files are not overwritten")
        args.overlay.parent.mkdir(parents=True, exist_ok=True)
        with args.overlay.open("x") as output:
            output.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
