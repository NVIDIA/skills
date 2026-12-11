#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared"))

from script_utils import check_result as _check, emit_json_report, find_cli

from preflight_manifest import (
    load_preflight_manifest,
    preflight_required,
    preflight_status_check,
    ready_executable_from_runtime,
)


SKILL = "simready-validate"
TOOL = "simready-validate"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check portable SimReady profile validation dependencies.")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    if preflight_required():
        preflight_check = preflight_status_check("simready-validate", "simready_validate")
        if not preflight_check["passed"]:
            payload = {"skill": SKILL, "passed": False, "checks": [preflight_check], "errors": [preflight_check["message"]]}
            emit_json_report(payload, args.report)
            return 1
    manifest, _, _ = load_preflight_manifest()
    executable = ready_executable_from_runtime(manifest, "simready_validate") or find_cli(TOOL)
    # The locked PyPI tier supplies validation specs. Git is needed only for
    # separately selected Foundation authoring/package tools.
    tool_message = f"{TOOL} executable: {executable}" if executable else (
        f"{TOOL} runtime is not provisioned; with operator approval, use `--targets validation --install` in preflight to install "
        "the locked PyPI validator/tier runtime (no Foundation checkout is required)"
    )

    checks = [
        _check("python_available", True, f"Python executable: {sys.executable}"),
        _check(f"{TOOL}_available", executable is not None, tool_message),
    ]
    errors = [check["message"] for check in checks if not check["passed"]]
    payload = {"skill": SKILL, "passed": not errors, "checks": checks, "errors": errors}
    emit_json_report(payload, args.report)
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
