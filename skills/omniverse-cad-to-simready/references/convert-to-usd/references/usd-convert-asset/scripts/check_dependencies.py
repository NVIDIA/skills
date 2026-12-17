#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import json
from pathlib import Path
import os
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "shared"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from asset_runtime import check_asset_version
from preflight_manifest import load_preflight_manifest, preflight_required, preflight_status_check, ready_executable_from_runtime
from script_utils import find_cli
from upstream_versions import git_upstreams, package_requirement


SKILL = "usd-convert-asset"
TOOL = "usd-convert-asset"
UPSTREAM_REPO_URL = git_upstreams()["usd_convert_asset"]["url"]
PIP_PACKAGE = package_requirement("usd-convert-asset")
INSTALL_HINT = (
    f"PowerShell: py -3.12 -m pip install '{PIP_PACKAGE}'. Set $env:USD_CONVERT_ASSET_PYTHON "
    "to the full path of that Python executable." if os.name == "nt" else
    "Install the usd-convert-asset CLI with "
    f"`python3.12 -m pip install '{PIP_PACKAGE}'`, then make sure "
    "`usd-convert-asset` is on PATH. If the package is unavailable for the "
    f"target environment, build from {UPSTREAM_REPO_URL}."
)


def _check(name: str, passed: bool, message: str) -> dict[str, Any]:
    return {
        "name": name,
        "passed": passed,
        "severity": "error",
        "message": message,
    }


def _write_report(payload: dict[str, Any], report_path: Path | None) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(text, encoding="utf-8")
    print(text, end="")


def check_dependencies() -> dict[str, Any]:
    if preflight_required():
        preflight_check = preflight_status_check("usd-convert-asset", "usd_convert_asset")
        if not preflight_check["passed"]:
            return {
                "skill": SKILL,
                "passed": False,
                "checks": [preflight_check],
                "errors": [preflight_check["message"]],
                "install_hint": preflight_check["message"],
            }
    manifest, _, _ = load_preflight_manifest()
    executable = ready_executable_from_runtime(manifest, "usd_convert_asset")
    if not executable and os.environ.get("USD_CONVERT_ASSET_PYTHON"):
        python_path = Path(os.environ["USD_CONVERT_ASSET_PYTHON"]).expanduser()
        candidate = python_path.parent / ("usd-convert-asset.exe" if os.name == "nt" else TOOL)
        executable = str(candidate) if candidate.is_file() else None
    executable = executable or find_cli(TOOL)
    checks = [
        _check("python_available", True, f"Python executable: {sys.executable}"),
        _check(f"{TOOL}_available", executable is not None, f"{TOOL} executable: {executable or 'not found'}"),
    ]
    if executable:
        version, issues = check_asset_version(executable)
        checks.append(_check("converter_version", not issues, issues[0] if issues else f"{TOOL} {version}"))
    errors = [check["message"] for check in checks if not check["passed"]]
    payload = {
        "skill": SKILL,
        "passed": not errors,
        "checks": checks,
        "errors": errors,
    }
    if errors:
        payload["install_hint"] = INSTALL_HINT
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check portable usd-convert-asset dependencies.")
    parser.add_argument("--report", type=Path, help="Write dependency check JSON to this path.")
    args = parser.parse_args(argv)

    payload = check_dependencies()
    _write_report(payload, args.report)
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
