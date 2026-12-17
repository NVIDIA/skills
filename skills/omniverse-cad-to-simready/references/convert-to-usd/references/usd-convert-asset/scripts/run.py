#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "shared"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from asset_runtime import check_asset_version
from preflight_manifest import (
    load_preflight_manifest,
    preflight_required,
    preflight_status_check,
    ready_executable_from_runtime,
    ready_path_from_runtime,
    ready_path_from_upstream,
)
from script_utils import find_cli
from upstream_versions import git_upstreams, package_requirement


SKILL = "usd-convert-asset"
TOOL = "usd-convert-asset"
CONVERTER_PYTHON_ENV = "USD_CONVERT_ASSET_PYTHON"
NEXT_STEP = "validate-usd-minimum"
USD_OUTPUT_SUFFIXES = {".usd", ".usda", ".usdc", ".usdz"}
PINNED_ASSET_SUFFIXES = {".fbx", ".obj", ".gltf", ".glb", ".stl", ".ply"}
# usd-convert-asset 2.0 made UsdPreviewSurface the only material output and
# removed this flag; drop it so 1.x-era requests keep converting.
PREVIEW_SURFACE_FLAG = "--preview-surface"
GSPLAT_PLY_PROPERTIES = {"scale_0", "rot_0", "opacity", "f_dc_0"}
UPSTREAM = git_upstreams()["usd_convert_asset"]
UPSTREAM_REPO_URL = UPSTREAM["url"]
UPSTREAM_SKILL_URL = f"{UPSTREAM_REPO_URL}/blob/{UPSTREAM['ref']}/skills/omniverse-asset-to-usd/SKILL.md"
UPSTREAM_ROOT_ENV = "PHYSICAL_AI_SKILL_HUB_UPSTREAM_ROOT"
PIP_PACKAGE = package_requirement("usd-convert-asset")
INSTALL_HINT = (
    f"PowerShell: py -3.12 -m pip install '{PIP_PACKAGE}'. Set $env:USD_CONVERT_ASSET_PYTHON "
    "to the full path of that Python executable." if os.name == "nt" else
    "Install the usd-convert-asset CLI with "
    f"`python3.12 -m pip install '{PIP_PACKAGE}'`, then make sure "
    "`usd-convert-asset` is on PATH. If the package is unavailable for the "
    f"target environment, follow {UPSTREAM_SKILL_URL} and build from "
    f"{UPSTREAM_REPO_URL}."
)
@dataclass(frozen=True)
class ConversionReport:
    source_asset_path: str
    source_format: str
    converter_skill: str
    converter_tool: str
    converter_command: list[str]
    output_directory: str
    output_usd_path: str
    generated_files: list[str]
    sidecar_inputs: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    install_hint: str = ""
    next_step: str = NEXT_STEP

    @property
    def passed(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "source_asset_path": self.source_asset_path,
            "source_format": self.source_format,
            "converter_skill": self.converter_skill,
            "converter_tool": self.converter_tool,
            "converter_command": self.converter_command,
            "output_directory": self.output_directory,
            "output_usd_path": self.output_usd_path,
            "generated_files": self.generated_files,
            "sidecar_inputs": self.sidecar_inputs,
            "warnings": self.warnings,
            "errors": self.errors,
            "next_step": self.next_step,
        }
        if self.install_hint:
            payload["install_hint"] = self.install_hint
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

    def to_markdown(self) -> str:
        lines = [
            "# Conversion Report",
            "",
            f"- Source asset: `{self.source_asset_path}`",
            f"- Source format: `{self.source_format}`",
            f"- Converter skill: `{self.converter_skill}`",
            f"- Converter tool: `{self.converter_tool}`",
            f"- Converter command: `{' '.join(self.converter_command)}`",
            f"- Output directory: `{self.output_directory}`",
            f"- Output USD: `{self.output_usd_path}`",
            f"- Next step: `{self.next_step}`",
            "",
            "## Generated Files",
            "",
        ]
        lines.extend(f"- `{path}`" for path in self.generated_files)
        if not self.generated_files:
            lines.append("- None")
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- {warning}" for warning in self.warnings)
        if not self.warnings:
            lines.append("- None")
        lines.extend(["", "## Errors", ""])
        lines.extend(f"- {error}" for error in self.errors)
        if not self.errors:
            lines.append("- None")
        if self.install_hint:
            lines.extend(["", "## Install Hint", "", self.install_hint])
        lines.append("")
        return "\n".join(lines)


def default_upstream_root() -> Path:
    root = os.environ.get(UPSTREAM_ROOT_ENV)
    if root:
        return Path(root).expanduser() / "usd-convert-asset"
    return Path.home() / ".physical-ai-skill-hub" / "upstreams" / "usd-convert-asset"


def resolve_usd_convert_asset_root() -> Path:
    env_root = os.environ.get("USD_CONVERT_ASSET_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    manifest, _, _ = load_preflight_manifest()
    manifest_root = ready_path_from_runtime(manifest, "usd_convert_asset") or ready_path_from_upstream(manifest, "usd_convert_asset")
    if manifest_root is not None:
        return manifest_root
    default = default_upstream_root().expanduser()
    return default.resolve()


def resolve_usd_convert_asset_executable() -> str | None:
    manifest, _, _ = load_preflight_manifest()
    executable = ready_executable_from_runtime(manifest, "usd_convert_asset")
    if executable:
        return executable
    converter_python = os.environ.get(CONVERTER_PYTHON_ENV)
    if converter_python:
        python_path = Path(converter_python).expanduser()
        candidate = python_path.parent / ("usd-convert-asset.exe" if os.name == "nt" else TOOL)
        if candidate.is_file():
            return str(candidate)
    return find_cli(TOOL)


def real_suffix(source_asset: Path) -> str:
    suffix = source_asset.suffix.lower()
    if suffix.lstrip(".").isdigit():
        return Path(source_asset.stem).suffix.lower()
    return suffix


def looks_like_gsplat_ply(source_asset: Path) -> bool:
    if real_suffix(source_asset) != ".ply":
        return False
    try:
        with source_asset.open("rb") as stream:
            header = stream.read(64 * 1024).decode("ascii", errors="ignore").lower()
    except OSError:
        return False
    header = header.split("end_header", 1)[0]
    properties = {
        line.rsplit(maxsplit=1)[-1]
        for line in header.splitlines()
        if line.strip().startswith("property ")
    }
    return GSPLAT_PLY_PROPERTIES.issubset(properties)


def parse_upstream_asset_suffixes(upstream_root: Path) -> set[str] | None:
    source_path = (
        upstream_root
        / "skills"
        / "omniverse-asset-to-usd"
        / "omniverse-asset-to-usd-asset-conversion"
        / "references"
        / "format-support.md"
    )
    try:
        text = source_path.read_text(encoding="utf-8")
    except OSError:
        return None

    suffixes = {
        extension.lower()
        for extension in re.findall(r"\|\s*`(\.[a-zA-Z0-9]+)`\s*\|", text)
        if extension.lower() not in USD_OUTPUT_SUFFIXES
    }
    return suffixes or None


def supported_asset_suffixes() -> set[str]:
    return parse_upstream_asset_suffixes(resolve_usd_convert_asset_root()) or PINNED_ASSET_SUFFIXES


def source_format(source_asset: Path) -> str:
    suffixes = supported_asset_suffixes()
    suffix = real_suffix(source_asset)
    if suffixes is not None and suffix in suffixes:
        return suffix.removeprefix(".")
    return "unknown"


def probe_source(source_asset: Path) -> dict[str, Any]:
    source_asset = source_asset.resolve()
    if preflight_required():
        preflight_check = preflight_status_check("usd-convert-asset", "usd_convert_asset")
        if not preflight_check["passed"]:
            return {
                "source_asset_path": str(source_asset),
                "source_format": "unknown",
                "converter_skill": SKILL,
                "converter_tool": TOOL,
                "supported": False,
                "warnings": [],
                "errors": [preflight_check["message"]],
                "install_hint": preflight_check["message"],
            }
    suffixes = supported_asset_suffixes()
    suffix = real_suffix(source_asset)
    errors: list[str] = []
    warnings = [f"Manifest-pinned {PIP_PACKAGE} capabilities derive from upstream source: {UPSTREAM_REPO_URL}."]
    supported = suffix in suffixes and not looks_like_gsplat_ply(source_asset)
    if not supported:
        if suffix == ".ply" and looks_like_gsplat_ply(source_asset):
            warnings.append("PLY header contains Gaussian-splat properties; route it to usd-convert-gsplat")
        else:
            warnings.append(f"upstream usd-convert-asset does not list source suffix: {suffix or 'unknown'}")

    source_format_value = suffix.removeprefix(".") if supported else "unknown"
    return {
        "source_asset_path": str(source_asset),
        "source_format": source_format_value,
        "converter_skill": SKILL,
        "converter_tool": TOOL,
        "supported": supported,
        "warnings": warnings,
        "errors": errors,
        "install_hint": "",
    }


def discover_generated_files(output_directory: Path) -> list[str]:
    if not output_directory.exists():
        return []
    return sorted(
        str(path.relative_to(output_directory))
        for path in output_directory.rglob("*")
        if path.is_file()
    )


def convert_asset_to_usd(
    source_asset: Path,
    output_directory: Path,
    *,
    output_extension: str = ".usd",
    extra_args: list[str] | None = None,
) -> ConversionReport:
    source_asset = source_asset.resolve()
    output_directory = output_directory.resolve()
    output_extension = output_extension if output_extension.startswith(".") else f".{output_extension}"
    suffixes = supported_asset_suffixes()
    suffix = real_suffix(source_asset)
    detected_format = suffix.removeprefix(".") if suffix in suffixes and not looks_like_gsplat_ply(source_asset) else "unknown"
    output_usd_path = output_directory / f"{source_asset.stem}{output_extension}"
    converter_executable = resolve_usd_convert_asset_executable()
    passthrough = [arg for arg in extra_args or [] if arg != PREVIEW_SURFACE_FLAG]
    command = [converter_executable or TOOL, "-i", str(source_asset), "-o", str(output_usd_path), *passthrough]
    warnings = [f"Usage is defined upstream: {UPSTREAM_SKILL_URL}"]
    if len(passthrough) != len(extra_args or []):
        warnings.append(
            f"{PREVIEW_SURFACE_FLAG} was removed in usd-convert-asset 2.0, which always authors "
            "UsdPreviewSurface materials; the flag was not passed."
        )

    errors: list[str] = []
    if output_extension not in USD_OUTPUT_SUFFIXES:
        errors.append(f"unsupported USD output extension: {output_extension}")
    # The upstream argparse parser accepts abbreviations and attached values.
    # Do not let forwarded flags redirect either of the wrapper's paths.
    for arg in passthrough:
        flag = arg.partition("=")[0]
        long_path_flag = flag.startswith("--") and len(flag) > 2 and (
            "--input".startswith(flag) or "--output".startswith(flag)
        )
        if flag.startswith(("-i", "-o")) or long_path_flag:
            errors.append("Use the positional source and destination. Additional input/output overrides are not supported.")
            break
    if detected_format == "unknown":
        errors.append(
            f"unsupported asset source format: {suffix or 'unknown'}; "
            f"supported alternatives: {', '.join(sorted(suffixes))}"
        )
    if not source_asset.exists():
        errors.append(f"source asset does not exist: {source_asset}")

    if converter_executable is None:
        errors.append(
            "missing dependency: usd-convert-asset CLI was not found on PATH. "
            f"Follow {UPSTREAM_SKILL_URL} and {UPSTREAM_REPO_URL}."
        )
    if preflight_required():
        preflight_check = preflight_status_check("usd-convert-asset", "usd_convert_asset")
        if not preflight_check["passed"]:
            errors.append(preflight_check["message"])
    version_errors = []
    if not errors and converter_executable:
        installed, version_errors = check_asset_version(converter_executable)
        errors.extend(version_errors)
        if installed:
            warnings.append(f"Installed {TOOL} version: {installed}. Required: {PIP_PACKAGE}.")
    if errors:
        install_hint = INSTALL_HINT if converter_executable is None or version_errors else ""
        return ConversionReport(
            source_asset_path=str(source_asset),
            source_format=detected_format,
            converter_skill=SKILL,
            converter_tool=TOOL,
            converter_command=command,
            output_directory=str(output_directory),
            output_usd_path="",
            generated_files=discover_generated_files(output_directory),
            warnings=warnings,
            errors=errors,
            install_hint=install_hint,
        )

    output_directory.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(
        [converter_executable, *command[1:]],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    run_warnings = warnings.copy()
    if completed.stdout.strip():
        run_warnings.append(f"{TOOL} stdout: {completed.stdout.strip()}")
    if completed.stderr.strip() and completed.returncode == 0:
        run_warnings.append(f"{TOOL} stderr: {completed.stderr.strip()}")

    if completed.returncode != 0:
        errors = [f"{TOOL} failed with exit code {completed.returncode}"]
        if completed.stderr.strip():
            errors.append(completed.stderr.strip())
        if completed.stdout.strip():
            errors.append(completed.stdout.strip())
    if not output_usd_path.exists():
        errors.append(f"converter did not produce expected USD output: {output_usd_path}")

    return ConversionReport(
        source_asset_path=str(source_asset),
        source_format=detected_format,
        converter_skill=SKILL,
        converter_tool=TOOL,
        converter_command=command,
        output_directory=str(output_directory),
        output_usd_path=str(output_usd_path) if output_usd_path.exists() else "",
        generated_files=discover_generated_files(output_directory),
        warnings=run_warnings,
        errors=errors,
    )


def emit_report(
    report: ConversionReport,
    *,
    report_path: Path | None = None,
    markdown_report_path: Path | None = None,
) -> None:
    report_json = report.to_json()
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report_json, encoding="utf-8")
    if markdown_report_path is not None:
        markdown_report_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_report_path.write_text(report.to_markdown(), encoding="utf-8")
    print(report_json, end="")


def emit_probe(payload: dict[str, Any], *, report_path: Path | None = None) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(text, encoding="utf-8")
    print(text, end="")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Convert FBX, OBJ, glTF/GLB, STL, or PLY files without "
            "Gaussian-splat data to OpenUSD with usd-convert-asset."
        ),
        epilog="Additional options after the source and output paths are forwarded to the upstream converter CLI.",
        allow_abbrev=False,
    )
    parser.add_argument("source_asset", type=Path)
    parser.add_argument("output_directory", type=Path, nargs="?")
    parser.add_argument("--probe", action="store_true", help="Report whether upstream usd-convert-asset claims this source format.")
    parser.add_argument("--output-extension", default=".usd", choices=sorted(USD_OUTPUT_SUFFIXES))
    parser.add_argument("--report", type=Path, help="Write a JSON report to this path.")
    parser.add_argument("--markdown-report", type=Path, help="Write a Markdown report to this path.")
    args, passthrough = parser.parse_known_args(argv)

    if args.probe:
        payload = probe_source(args.source_asset)
        emit_probe(payload, report_path=args.report)
        return 0 if payload["supported"] else 1
    if args.output_directory is None:
        parser.error("output_directory is required unless --probe is used")

    report = convert_asset_to_usd(
        args.source_asset, args.output_directory,
        output_extension=args.output_extension, extra_args=passthrough,
    )
    emit_report(report, report_path=args.report, markdown_report_path=args.markdown_report)
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
