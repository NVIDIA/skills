#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from typing import Any

from preflight_manifest import load_preflight_manifest, preflight_required, preflight_status_check, ready_executable_from_runtime


USD_LAYER_SUFFIXES = frozenset({".usd", ".usda", ".usdc", ".usdz"})


def venv_scripts_dir(venv_dir: Path) -> Path:
    """Return a venv's scripts directory without dereferencing interpreter symlinks."""
    return venv_dir / ("Scripts" if sys.platform == "win32" else "bin")


def venv_python(venv_dir: Path) -> Path:
    """Return the venv interpreter path; callers decide whether it must exist."""
    return venv_scripts_dir(venv_dir) / ("python.exe" if sys.platform == "win32" else "python")


def find_cli(name: str) -> str | None:
    """Find a CLI on PATH, then in the running interpreter's scripts directory."""
    executable = shutil.which(name)
    if executable is not None:
        return executable
    scripts = sysconfig.get_path("scripts")
    if not scripts:
        return None
    names = (name,)
    if sys.platform == "win32" and not name.lower().endswith(".exe"):
        names = (f"{name}.exe", name)
    for candidate_name in names:
        candidate = Path(scripts) / candidate_name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def resolve_output_path(
    asset_path: Path,
    output: Path | None,
    output_dir: Path | None,
    in_place: bool,
    *,
    default_stem_suffix: str,
) -> Path:
    if in_place:
        return asset_path
    if output is not None:
        return output
    if output_dir is not None:
        return output_dir / asset_path.name
    return asset_path.with_name(f"{asset_path.stem}{default_stem_suffix}{asset_path.suffix}")


def decode_output(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def subprocess_output(stdout: str | bytes | None, stderr: str | bytes | None) -> str:
    parts = [decode_output(stdout).strip(), decode_output(stderr).strip()]
    return "\n".join(part for part in parts if part)


def tail_text(text: str, limit: int = 4000) -> str:
    if len(text) <= limit:
        return text
    return "..." + text[-limit:]


def inspect_png(path: Path) -> dict[str, Any]:
    try:
        from PIL import Image, ImageStat
    except Exception as exc:
        return {"available": False, "warning": f"Pillow is unavailable: {exc}"}

    try:
        image = Image.open(path).convert("RGB")
    except Exception as exc:
        return {"available": False, "warning": f"Could not inspect PNG pixels: {exc}"}
    small = image.resize((min(64, image.width), min(64, image.height)))
    pixels = small.get_flattened_data() if hasattr(small, "get_flattened_data") else small.getdata()
    unique = len(set(pixels))
    extrema = image.getextrema()
    uniform = unique <= 1 or all(low == high for low, high in extrema)
    all_black = all(high == 0 for _, high in extrema)
    return {
        "available": True,
        "size": [image.width, image.height],
        "extrema": [[int(low), int(high)] for low, high in extrema],
        "unique_colors_after_resize": unique,
        "channel_mean": [float(v) for v in ImageStat.Stat(image).mean],
        "uniform": bool(uniform),
        "all_black": bool(all_black),
    }


def check_result(
    name: str,
    passed: bool,
    message: str,
    severity: str = "error",
    code: str | None = None,
    *,
    include_code: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "name": name,
        "passed": passed,
        "severity": severity,
        "message": message,
    }
    if include_code or code is not None:
        payload["code"] = code
    return payload


def check_result_with_code(
    name: str,
    passed: bool,
    message: str,
    severity: str = "error",
    code: str | None = None,
) -> dict[str, Any]:
    return check_result(name, passed, message, severity, code, include_code=True)


def emit_json_report(
    payload: dict[str, Any],
    report_path: Path | None = None,
    markdown_report_path: Path | None = None,
    markdown_text: str | None = None,
    *,
    print_output: bool = True,
) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(text, encoding="utf-8")
    if markdown_report_path is not None:
        markdown_report_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_report_path.write_text((markdown_text or "").rstrip() + "\n", encoding="utf-8")
    if print_output:
        print(text, end="")


def discover_primary_usd(output_directory: Path, expected_output: Path) -> Path | None:
    if expected_output.exists():
        return expected_output
    if not output_directory.exists():
        return None
    candidates = sorted(
        path
        for path in output_directory.iterdir()
        if path.is_file() and path.suffix.lower() in USD_LAYER_SUFFIXES
    )
    if len(candidates) == 1:
        return candidates[0]
    return None


def issue_counts(issues: list[dict[str, Any]], severities: tuple[str, ...]) -> dict[str, int]:
    counts = {severity: 0 for severity in severities}
    for issue in issues:
        severity = str(issue.get("severity", "UNKNOWN")).upper()
        counts[severity] = counts.get(severity, 0) + 1
    return counts


def usd_bounds_metadata(
    Usd: Any,
    UsdGeom: Any,
    stage: Any,
    *,
    meters_per_unit: float | None,
    use_extents_hint: bool,
    fallback_to_pseudo_root: bool,
    empty_as_null: bool,
) -> dict[str, Any]:
    root = stage.GetDefaultPrim()
    if fallback_to_pseudo_root and (not root or not root.IsValid()):
        root = stage.GetPseudoRoot()

    purposes = [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy]
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), purposes, useExtentsHint=use_extents_hint)
    aligned_box = bbox_cache.ComputeWorldBound(root).ComputeAlignedBox()
    if empty_as_null and aligned_box.IsEmpty():
        return {
            "stage_units": None,
            "meters": None,
        }

    minimum = _vec3_to_list(aligned_box.GetMin())
    maximum = _vec3_to_list(aligned_box.GetMax())
    size = [maximum[index] - minimum[index] for index in range(3)]
    center = [(minimum[index] + maximum[index]) / 2.0 for index in range(3)]
    stage_units = {
        "min": minimum,
        "max": maximum,
        "size": size,
        "center": center,
    }
    meters = None
    if meters_per_unit is not None:
        meters = {
            key: [value * meters_per_unit for value in values]
            for key, values in stage_units.items()
        }
    return {
        "stage_units": stage_units,
        "meters": meters,
    }


def _vec3_to_list(value: Any) -> list[float]:
    return [float(value[index]) for index in range(3)]


def asset_validation_report(
    *,
    asset_path: Path,
    validator_skill: str,
    validator_tool: str,
    category: str,
    command: list[str],
    issues: list[dict[str, Any]],
    warnings: list[str],
    errors: list[str],
    status: str,
    next_step: str,
    severities: tuple[str, ...],
) -> dict[str, Any]:
    return {
        "asset_path": str(asset_path),
        "validator_skill": validator_skill,
        "validator_tool": validator_tool,
        "passed": not errors,
        "status": "PASS" if not errors else status,
        "command": command,
        "categories": [category],
        "rules": [],
        "issue_counts": issue_counts(issues, severities),
        "issues": issues,
        "warnings": warnings,
        "errors": errors,
        "next_step": next_step,
    }


def flatten_asset_validation_issues(payload: dict[str, Any]) -> list[dict[str, Any]]:
    flattened: list[dict[str, Any]] = []
    for rule_result in payload.get("rules", []):
        rule_name = rule_result.get("rule", {}).get("name", "unknown")
        for issue in rule_result.get("issues", []):
            flattened.append(
                {
                    "rule": str(issue.get("rule", {}).get("name", rule_name)),
                    "severity": str(issue.get("severity", "UNKNOWN")).upper(),
                    "message": str(issue.get("message", "")),
                    "location": issue_location(issue),
                    "requirement": issue_requirement(issue),
                    "suggestion": issue_suggestion(issue),
                }
            )
    return flattened


REQUIREMENT_CODE_NAMESPACE = "com.nvidia.usd."
SIMREADY_REQUIREMENT_CODE_NAMESPACE = "com.nvidia.simready."
ASSET_VALIDATOR_TOOL = "nvidia_usd_validate"
ASSET_VALIDATOR_LEGACY_TOOL = "omni_asset_validate"
ASSET_VALIDATOR_MODULE = "usd_validation_nvidia"
ASSET_VALIDATOR_LEGACY_MODULE = "omni.asset_validator"
ASSET_VALIDATOR_MISSING = (
    f"{ASSET_VALIDATOR_TOOL} CLI or {ASSET_VALIDATOR_MODULE} Python module from usd-validation-nvidia "
    "is required but was not found"
)


def resolve_asset_validator_command() -> tuple[list[str] | None, list[str], str]:
    """Return the Asset Validator command, fallback warnings, and the tool actually used.

    Prefers the usd-validation-nvidia CLI, then the legacy omniverse-asset-validator CLI,
    then either package's Python module with the current interpreter.
    """

    if preflight_required():
        manifest, _, _ = load_preflight_manifest()
        prepared = ready_executable_from_runtime(manifest, "asset_validator")
        if prepared and Path(prepared).stem in {ASSET_VALIDATOR_TOOL, ASSET_VALIDATOR_LEGACY_TOOL}:
            return [prepared], [], Path(prepared).stem
    executable = find_cli(ASSET_VALIDATOR_TOOL)
    if executable is not None:
        return [executable], [], ASSET_VALIDATOR_TOOL
    legacy_executable = find_cli(ASSET_VALIDATOR_LEGACY_TOOL)
    if legacy_executable is not None:
        return [legacy_executable], [
            f"{ASSET_VALIDATOR_TOOL} CLI was not found on PATH or in the interpreter's scripts directory; using legacy "
            f"{ASSET_VALIDATOR_LEGACY_TOOL} CLI with {legacy_executable}."
        ], ASSET_VALIDATOR_LEGACY_TOOL
    for module_tool, tool in (
        (ASSET_VALIDATOR_MODULE, ASSET_VALIDATOR_TOOL),
        (ASSET_VALIDATOR_LEGACY_MODULE, ASSET_VALIDATOR_LEGACY_TOOL),
    ):
        if importlib.util.find_spec(module_tool) is not None:
            return [sys.executable, "-m", module_tool], [
                f"{ASSET_VALIDATOR_TOOL} CLI was not found on PATH or in the interpreter's scripts directory; using the {module_tool} Python module "
                f"with {sys.executable}."
            ], tool
    return None, [], ASSET_VALIDATOR_TOOL


def asset_validator_dependency_check(skill: str) -> dict[str, Any]:
    """Dependency report shared by the Asset Validator wrappers."""

    if preflight_required():
        preflight_check = preflight_status_check(skill, "asset_validator")
        if not preflight_check["passed"]:
            return {"skill": skill, "passed": False, "checks": [preflight_check], "errors": [preflight_check["message"]]}
    command, _, tool = resolve_asset_validator_command()
    runtime = f"{tool} via {' '.join(command)}" if command else "not found"
    checks = [
        check_result("python_available", True, f"Python executable: {sys.executable}"),
        check_result(f"{ASSET_VALIDATOR_TOOL}_available", command is not None, f"{ASSET_VALIDATOR_TOOL} runtime: {runtime}"),
    ]
    errors = [check["message"] for check in checks if not check["passed"]]
    return {"skill": skill, "passed": not errors, "checks": checks, "errors": errors}


def run_asset_validator_category(
    *,
    asset_path: Path,
    next_step: str,
    timeout: int,
    validator_skill: str,
    category: str,
    severities: tuple[str, ...],
) -> dict[str, Any]:
    asset_path = asset_path.resolve()
    validator_tool = ASSET_VALIDATOR_TOOL
    command = [validator_tool, "--category", category]
    if preflight_required():
        preflight_check = preflight_status_check(validator_skill, "asset_validator")
        if not preflight_check["passed"]:
            return asset_validation_report(
                asset_path=asset_path,
                validator_skill=validator_skill,
                validator_tool=validator_tool,
                category=category,
                command=command,
                issues=[],
                warnings=[],
                errors=[preflight_check["message"]],
                status="BLOCKED",
                next_step=next_step,
                severities=severities,
            )
    command_base, fallback_warnings, validator_tool = resolve_asset_validator_command()
    if command_base is None:
        return asset_validation_report(
            asset_path=asset_path,
            validator_skill=validator_skill,
            validator_tool=validator_tool,
            category=category,
            command=command,
            issues=[],
            warnings=[],
            errors=[ASSET_VALIDATOR_MISSING],
            status="BLOCKED",
            next_step=next_step,
            severities=severities,
        )
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "asset-validator-report.json"
        run_command = [*command_base, "--category", category, "--json-output", str(output_path), str(asset_path)]
        try:
            completed = subprocess.run(run_command, capture_output=True, text=True, timeout=timeout, check=False)
        except subprocess.TimeoutExpired as exc:
            return asset_validation_report(
                asset_path=asset_path,
                validator_skill=validator_skill,
                validator_tool=validator_tool,
                category=category,
                command=run_command,
                issues=[],
                warnings=fallback_warnings,
                errors=[_asset_validator_timeout_error(validator_tool, timeout, exc)],
                status="TIMEOUT",
                next_step=next_step,
                severities=severities,
            )
        if not output_path.exists():
            return asset_validation_report(
                asset_path=asset_path,
                validator_skill=validator_skill,
                validator_tool=validator_tool,
                category=category,
                command=run_command,
                issues=[],
                warnings=fallback_warnings,
                errors=[f"{validator_tool} did not produce JSON output", completed.stderr.strip()],
                status="ERROR",
                next_step=next_step,
                severities=severities,
            )
        payload = json.loads(output_path.read_text(encoding="utf-8"))
    issues = flatten_asset_validation_issues(payload)
    errors = [f"{issue['rule']}: {issue['message']}" for issue in issues if issue["severity"] in {"ERROR", "FAILURE"}]
    warnings = list(fallback_warnings)
    warnings.extend(f"{issue['rule']}: {issue['message']}" for issue in issues if issue["severity"] == "WARNING")
    if completed.returncode != 0 and not issues:
        errors.append(completed.stderr.strip() or completed.stdout.strip() or f"{validator_tool} exited with {completed.returncode}")
    return asset_validation_report(
        asset_path=asset_path,
        validator_skill=validator_skill,
        validator_tool=validator_tool,
        category=category,
        command=run_command,
        issues=issues,
        warnings=warnings,
        errors=errors,
        status=str(payload.get("status", "UNKNOWN")).upper(),
        next_step=next_step,
        severities=severities,
    )


def _asset_validator_timeout_error(tool: str, timeout: int, exc: subprocess.TimeoutExpired) -> str:
    detail = subprocess_output(getattr(exc, "stdout", ""), getattr(exc, "stderr", ""))
    message = f"{tool} timed out after {timeout}s. Increase --timeout for large USD assets."
    return f"{message} Output: {tail_text(detail, 2000)}" if detail else message


def issue_location(issue: dict[str, Any]) -> str | None:
    location = issue.get("at")
    if isinstance(location, dict):
        path = location.get("path")
        if path is not None:
            return str(path)
    if location is None:
        return None
    return str(location)


def issue_requirement(issue: dict[str, Any]) -> str | None:
    requirement = issue.get("requirement")
    if not isinstance(requirement, dict):
        return None
    code = requirement.get("code")
    if code is None:
        return None
    # usd-validation-nvidia namespaces codes (com.nvidia.usd.VG.002); reports keep the
    # SimReady requirement code (VG.002) that specs and profiles use.
    code = str(code)
    for namespace in (REQUIREMENT_CODE_NAMESPACE, SIMREADY_REQUIREMENT_CODE_NAMESPACE):
        code = code.removeprefix(namespace)
    version = requirement.get("version")
    return f"{code}@{version}" if version else code


def issue_suggestion(issue: dict[str, Any]) -> str | None:
    suggestion = issue.get("suggestion")
    if isinstance(suggestion, dict) and suggestion.get("message"):
        return str(suggestion["message"])
    suggestions = issue.get("suggestions")
    if isinstance(suggestions, list):
        messages = [str(item["message"]) for item in suggestions if isinstance(item, dict) and item.get("message")]
        if messages:
            return "; ".join(messages)
    return None
