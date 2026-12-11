#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, TextIO

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "shared"))

from script_utils import discover_primary_usd, emit_json_report, find_cli


SKILL = "mujoco-usd-converter"
TOOL = "mujoco_usd_converter"
SOURCE_FORMAT = "mjcf"
NEXT_STEP = "validate-usd-minimum"
ROOT_SCAN_CHARS = 64 * 1024
ROOT_TAG = re.compile(r"<([A-Za-z_][\w.:-]*)")
DOCTYPE_TOKEN = re.compile(r"[\[>\"']")
SUBSET_TOKEN = re.compile(r"\]|<!--|<\?|[\"']")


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
    next_step: str = NEXT_STEP

    @property
    def passed(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {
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
        lines.append("")
        return "\n".join(lines)


def discover_generated_files(output_directory: Path) -> list[str]:
    if not output_directory.exists():
        return []
    return sorted(
        str(path.relative_to(output_directory))
        for path in output_directory.rglob("*")
        if path.is_file()
    )


def is_mujoco_source(source_asset: Path) -> bool:
    try:
        with source_asset.open(encoding="utf-8-sig", errors="replace") as handle:
            return root_element_name(handle) == "mujoco"
    except OSError:
        return False


def root_element_name(handle: TextIO) -> str | None:
    # Only the root element name is needed, so skip the prolog as text instead
    # of parsing untrusted XML (no entity expansion or DTD loading). Reads in
    # chunks only as far as the root tag; the prolog may be any length.
    text = ""
    eof = False

    def read() -> None:
        nonlocal text, eof
        chunk = handle.read(ROOT_SCAN_CHARS)
        eof = not chunk
        text += chunk

    def end_of(token: str, start: int) -> int:
        while (index := text.find(token, start)) < 0 and not eof:
            start = max(start, len(text) - len(token) + 1)
            read()
        return index + len(token) if index >= 0 else -1

    def doctype_end(start: int) -> int:
        # Skip quoted literals, and comments and PIs in the internal subset,
        # so a ">", "[" or "]" inside them does not end the declaration.
        position = start
        in_subset = False
        while position >= 0:
            token_pattern = SUBSET_TOKEN if in_subset else DOCTYPE_TOKEN
            match = token_pattern.search(text, position)
            if match is None:
                if eof:
                    return -1
                position = max(position, len(text) - len("<!-"))
                read()
                continue
            token = match.group()
            if token == ">":
                return match.end()
            if token in {"[", "]"}:
                in_subset = token == "["
                position = match.end()
            elif token == "<!--":
                position = end_of("-->", match.end())
            elif token == "<?":
                position = end_of("?>", match.end())
            else:
                position = end_of(token, match.end())
        return -1

    while True:
        text = text.lstrip()
        while len(text) < len("<!DOCTYPE") and not eof:
            read()
            text = text.lstrip()
        if text.startswith("<?"):
            end = end_of("?>", 2)
        elif text.startswith("<!--"):
            end = end_of("-->", 4)
        elif text.startswith("<!DOCTYPE"):
            end = doctype_end(len("<!DOCTYPE"))
        else:
            root = ROOT_TAG.match(text)
            while root and root.end() == len(text) and not eof:
                read()
                root = ROOT_TAG.match(text)
            return root.group(1) if root else None
        if end < 0:
            return None
        text = text[end:]


def probe_source(source_asset: Path) -> dict[str, Any]:
    source_asset = source_asset.resolve()
    supported = is_mujoco_source(source_asset)
    warnings: list[str] = []
    if not supported:
        warnings.append("mujoco_usd_converter expects a source file with a <mujoco> XML root")
    return {
        "source_asset_path": str(source_asset),
        "source_format": SOURCE_FORMAT if supported else "unknown",
        "converter_skill": SKILL,
        "converter_tool": TOOL,
        "supported": supported,
        "warnings": warnings,
        "errors": [],
    }


def run_external_converter(
    source_asset: Path,
    output_directory: Path,
    *,
    no_layer_structure: bool = False,
    no_physics_scene: bool = False,
    verbose: bool = False,
    comment: str | None = None,
) -> ConversionReport:
    source_asset = source_asset.resolve()
    output_directory = output_directory.resolve()
    expected_output = output_directory / f"{source_asset.stem}.usda"
    extra_args: list[str] = []
    if no_layer_structure:
        extra_args.append("--no-layer-structure")
    if no_physics_scene:
        extra_args.append("--no-physics-scene")
    if verbose:
        extra_args.append("--verbose")
    if comment is not None:
        extra_args.extend(["--comment", comment])
    executable = find_cli(TOOL)
    command = [executable or TOOL, str(source_asset), str(output_directory), *extra_args]
    errors: list[str] = []
    warnings: list[str] = []

    if not source_asset.exists():
        errors.append(f"source asset does not exist: {source_asset}")
    elif not is_mujoco_source(source_asset):
        errors.append("source asset is not a MuJoCo XML/MJCF file with a <mujoco> root")
    if executable is None:
        errors.append(f"{TOOL} CLI is required but was not found on PATH or in the interpreter's scripts directory")
    if errors:
        return _report(source_asset, output_directory, expected_output, command, warnings, errors)

    output_directory.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(command, capture_output=True, text=True, timeout=120, check=False)
    if completed.returncode != 0:
        errors.append(completed.stderr.strip() or f"{TOOL} exited with {completed.returncode}")
    primary_usd = discover_primary_usd(output_directory, expected_output)
    if primary_usd is None:
        errors.append(f"converter did not produce an unambiguous primary USD output in: {output_directory}")
        primary_usd = expected_output
    elif primary_usd != expected_output:
        warnings.append(f"Converter produced primary USD `{primary_usd.name}` instead of expected `{expected_output.name}`")
    return _report(source_asset, output_directory, primary_usd, command, warnings, errors)


def _report(
    source_asset: Path,
    output_directory: Path,
    output_usd_path: Path,
    command: list[str],
    warnings: list[str],
    errors: list[str],
) -> ConversionReport:
    return ConversionReport(
        source_asset_path=str(source_asset),
        source_format=SOURCE_FORMAT,
        converter_skill=SKILL,
        converter_tool=TOOL,
        converter_command=command,
        output_directory=str(output_directory),
        output_usd_path=str(output_usd_path) if output_usd_path.exists() else "",
        generated_files=discover_generated_files(output_directory),
        warnings=warnings,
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
    emit_json_report(payload, report_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert a MuJoCo XML (MJCF) asset to OpenUSD and write a conversion report.")
    parser.add_argument("source_asset", type=Path)
    parser.add_argument("output_directory", type=Path, nargs="?")
    parser.add_argument("--probe", action="store_true", help="Report whether mujoco_usd_converter claims this source format.")
    parser.add_argument("--no-layer-structure", action="store_true", help="Pass --no-layer-structure through to mujoco_usd_converter.")
    parser.add_argument("--no-physics-scene", action="store_true", help="Pass --no-physics-scene through to mujoco_usd_converter.")
    parser.add_argument("--verbose", action="store_true", help="Pass --verbose through to mujoco_usd_converter.")
    parser.add_argument("--comment", help="Pass a USD comment through to mujoco_usd_converter.")
    parser.add_argument("--report", type=Path, help="Write a JSON report to this path.")
    parser.add_argument("--markdown-report", type=Path, help="Write a Markdown report to this path.")
    args = parser.parse_args(argv)

    if args.probe:
        payload = probe_source(args.source_asset)
        emit_probe(payload, report_path=args.report)
        return 0 if payload["supported"] else 1
    if args.output_directory is None:
        parser.error("output_directory is required unless --probe is used")

    report = run_external_converter(
        args.source_asset,
        args.output_directory,
        no_layer_structure=args.no_layer_structure,
        no_physics_scene=args.no_physics_scene,
        verbose=args.verbose,
        comment=args.comment,
    )
    emit_report(report, report_path=args.report, markdown_report_path=args.markdown_report)
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
