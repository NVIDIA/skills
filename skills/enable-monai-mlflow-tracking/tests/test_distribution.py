# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the installable skill and CLI outside its source checkout."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import jsonschema
import pytest

pytest.importorskip("monai", reason="Portable CLI tests require the MONAI runtime")

SKILL = Path(__file__).resolve().parents[1]


def test_extracted_cli_plans_and_applies_without_repository_dependency(tmp_path):
    installed = tmp_path / "unrelated workspace" / "tracking skill"
    shutil.copytree(SKILL, installed, ignore=shutil.ignore_patterns("__pycache__"))
    config = installed / "fixtures/synthetic_bundle/configs/train.json"
    original = config.read_bytes()
    overlay = tmp_path / "new output" / "tracking.json"
    command = [
        sys.executable,
        "-I",
        str(installed / "scripts/add_monai_tracking.py"),
        "--config",
        str(config),
        "--overlay",
        str(overlay),
        "--tracking-uri",
        "databricks",
        "--experiment-name",
        "monai-tracking",
        "--run-name",
        "overlay-review",
        "--mode",
        "train",
    ]
    planned = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=True)
    payload = json.loads(planned.stdout)
    schema = json.loads((installed / "validators/output_schema.json").read_text())
    jsonschema.validate(payload, schema)
    assert payload["monai_flow_mlflow"]["evaluators"] == {"evaluator": "@evaluator"}
    assert not overlay.exists()
    assert config.read_bytes() == original
    applied = subprocess.run(
        [*command, "--apply"], cwd=tmp_path, capture_output=True, text=True, check=True
    )
    assert json.loads(applied.stdout) == payload == json.loads(overlay.read_text())
    assert config.read_bytes() == original
    preserved = overlay.read_bytes()
    repeated = subprocess.run(
        [*command, "--apply"], cwd=tmp_path, capture_output=True, text=True, check=False
    )
    assert repeated.returncode != 0
    assert "existing files are not overwritten" in repeated.stderr
    assert overlay.read_bytes() == preserved
    assert not list(tmp_path.rglob("mlruns"))
    assert not list(tmp_path.rglob("model.pt"))


def test_negative_fixtures_fail_before_writing(tmp_path):
    for name, message in [
        ("duplicate_tracking", "Tracking is already present"),
        ("unsupported_engine", "Select an explicit config ID"),
    ]:
        overlay = tmp_path / name / "overlay.json"
        completed = subprocess.run(
            [
                sys.executable,
                "-I",
                str(SKILL / "scripts/add_monai_tracking.py"),
                "--config",
                str(SKILL / "fixtures" / name / "train.json"),
                "--overlay",
                str(overlay),
                "--tracking-uri",
                "databricks",
                "--experiment-name",
                "monai-tracking",
                "--run-name",
                "rejected",
                "--apply",
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert completed.returncode != 0
        assert message in completed.stderr
        assert not overlay.exists()
