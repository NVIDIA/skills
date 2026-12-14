#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Capture or parse Unreal Engine ProfileGPU log output.

The direct workflow is `capture`: attach to a running game session prepared by
ue-run, execute the ProfileGPU console command through RemoteControl, wait for a
new LogRHI table, save artifacts, and print JSON for the calling agent.

Use `parse` for a log that already holds a ProfileGPU table:
    python profilegpu_log.py parse <log-file-or-dir> --event ReflectionsResolve
"""

from __future__ import annotations


import argparse
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Importing the sibling module would otherwise leave scripts/__pycache__ inside
# the skill, which the repository's own layout rules reject as a temp artifact.
sys.dont_write_bytecode = True

from ue_profile_common import (
    CVAR_READ_TIMEOUT_S,
    default_capture_dir,
    disable_frame_limits,
    execute_console_command,
    project_log_dir,
    read_viewpos,
    restore_cvars,
    run_gpu_clock,
    snapshot_log_sizes,
    validate_rc_host,
    wait_for_log_payload,
    wait_remote_control,
)


VALUE_ROW_LEFT = ("|", "\u2503")
CELL_SEPARATORS = ("|", "\u2503", "\u2502")
HEADER_RE = re.compile(r"GPU Profile for\s+(?P<rest>.+?)\s*$")
QUEUE_RE = re.compile(
    r"Frame\s+(?P<frame>\d+)\s*-\s*(?P<queue>.+?)\s+(?P<qidx>\d+)\s*-\s*GPU\s+(?P<gpu>\d+)"
)
TIME_RE = re.compile(r"(\d+(?:\.\d+)?)\s*ms")
PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
LOG_PREFIX_RE = re.compile(
    r"^(?:\[[^\]]*\]\s*)*"
    r"(?:Log\w+:\s*)?"
    r"(?:(?:Display|Log|Warning|Verbose|VeryVerbose|Error):\s*)?"
)

@dataclass
class Row:
    name: str
    depth: int
    exclusive_ms: float | None
    inclusive_ms: float | None
    percent: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "depth": self.depth,
            "exclusive_ms": self.exclusive_ms,
            "inclusive_ms": self.inclusive_ms,
            "percent": self.percent,
        }


@dataclass
class Block:
    queue: str
    frame: int | None
    gpu: int | None
    queue_index: int | None = None
    rows: list[Row] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "queue": self.queue,
            "queue_index": self.queue_index,
            "frame": self.frame,
            "gpu": self.gpu,
            "rows": [row.to_dict() for row in self.rows],
        }


def strip_log_prefix(line: str) -> str:
    return LOG_PREFIX_RE.sub("", line)


def split_cells(line: str) -> list[str]:
    pattern = "[" + "".join(re.escape(c) for c in set(CELL_SEPARATORS)) + "]"
    return re.split(pattern, line)


def parse_value_row(raw: str) -> Row | None:
    cells = split_cells(raw)
    trimmed = [cell.strip() for cell in cells]
    name = None
    name_raw = None
    for cell, raw_cell in zip(reversed(trimmed), reversed(cells)):
        if not cell:
            continue
        if TIME_RE.fullmatch(cell) or PERCENT_RE.fullmatch(cell):
            continue
        if cell.split()[0].endswith("%") and PERCENT_RE.match(cell):
            continue
        name = cell
        name_raw = raw_cell
        break
    if name is None or name_raw is None:
        return None

    leading = len(name_raw) - len(name_raw.lstrip(" "))
    times = [float(match) for match in TIME_RE.findall(raw)]
    percents = [float(match) for match in PERCENT_RE.findall(raw)]
    return Row(
        name=name,
        depth=leading // 3,
        exclusive_ms=times[0] if times else None,
        inclusive_ms=times[-1] if times else None,
        percent=percents[-1] if percents else None,
    )


def parse_log(text: str) -> list[Block]:
    blocks: list[Block] = []
    current: Block | None = None
    in_table = False
    for raw_line in text.splitlines():
        line = strip_log_prefix(raw_line).rstrip("\n")
        header = HEADER_RE.search(line)
        if header:
            rest = header.group("rest")
            qm = QUEUE_RE.search(rest)
            if qm:
                current = Block(
                    queue=qm.group("queue"),
                    frame=int(qm.group("frame")),
                    gpu=int(qm.group("gpu")),
                    queue_index=int(qm.group("qidx")),
                )
            else:
                current = Block(queue=rest, frame=None, gpu=None)
            blocks.append(current)
            in_table = False
            continue
        if current is None:
            continue
        stripped = line.lstrip()
        if not stripped:
            continue
        if stripped[0] in VALUE_ROW_LEFT:
            row = parse_value_row(line)
            if row is not None and row.exclusive_ms is not None:
                current.rows.append(row)
                in_table = True
        elif stripped[0] in ("+",) or stripped[0] in "\u250f\u2517\u2520\u2528\u2533\u253b\u2501":
            continue
        elif in_table:
            in_table = False
            current = None
    return [block for block in blocks if block.rows]


def newest_log(path: Path) -> Path | None:
    if path.is_file():
        return path
    candidates = list(path.rglob("*.log"))
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def select_blocks(blocks: list[Block], queue: str | None, all_frames: bool) -> list[Block]:
    selected = [block for block in blocks if not queue or block.queue.lower() == queue.lower()]
    if all_frames:
        return selected
    last_by_queue: dict[str, Block] = {}
    for block in selected:
        last_by_queue[block.queue] = block
    return list(last_by_queue.values())


def row_with_context(block: Block, row: Row) -> dict[str, Any]:
    data = row.to_dict()
    data.update({
        "queue": block.queue,
        "queue_index": block.queue_index,
        "frame": block.frame,
        "gpu": block.gpu,
    })
    return data


def sorted_rows(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    if key == "name":
        return sorted(rows, key=lambda row: str(row["name"]).lower())
    if key == "inclusive":
        return sorted(rows, key=lambda row: row.get("inclusive_ms") or 0.0, reverse=True)
    if key == "exclusive":
        return sorted(rows, key=lambda row: row.get("exclusive_ms") or 0.0, reverse=True)
    return rows


def build_result(
    log_path: Path,
    blocks: list[Block],
    *,
    queue: str | None = None,
    all_frames: bool = False,
    events: list[str] | None = None,
    top: int = 20,
    artifact_dir: Path | None = None,
    diagnostics: dict[str, Any] | None = None,
    commands_sent: list[str] | None = None,
    project: str | None = None,
    map_path: str | None = None,
    rc_host: str | None = None,
    rc_port: int | None = None,
) -> dict[str, Any]:
    selected = select_blocks(blocks, queue, all_frames)
    all_rows = [row_with_context(block, row) for block in selected for row in block.rows]
    event_filters: dict[str, Any] = {}
    for event in events or []:
        needle = event.lower()
        matches = [row for row in all_rows if needle in str(row["name"]).lower()]
        event_filters[event] = {
            "count": len(matches),
            "top_exclusive": sorted_rows(matches, "exclusive")[:top],
            "top_inclusive": sorted_rows(matches, "inclusive")[:top],
        }

    return {
        "status": "ok",
        "artifact_dir": str(artifact_dir) if artifact_dir else None,
        "project": project,
        "map": map_path,
        "rc_host": rc_host,
        "rc_port": rc_port,
        "log_path": str(log_path),
        "commands_sent": commands_sent or [],
        "profile": {
            "blocks": [block.to_dict() for block in selected],
            "top_exclusive": sorted_rows(all_rows, "exclusive")[:top],
            "top_inclusive": sorted_rows(all_rows, "inclusive")[:top],
        },
        "filters": event_filters,
        "diagnostics": diagnostics or {"warnings": []},
    }


def print_text_summary(result: dict[str, Any], events: list[str] | None, sort: str) -> bool:
    print(f"# {result['log_path']}")
    blocks = result["profile"]["blocks"]
    any_match = False
    needles = [event.lower() for event in events or []]
    for block in blocks:
        rows = []
        for row in block["rows"]:
            if needles and not any(needle in row["name"].lower() for needle in needles):
                continue
            data = dict(row)
            data.update({
                "queue": block["queue"],
                "queue_index": block.get("queue_index"),
                "frame": block.get("frame"),
                "gpu": block.get("gpu"),
            })
            rows.append(data)
        rows = sorted_rows(rows, sort)
        if not rows:
            continue
        any_match = True
        frame = f"frame {block['frame']}" if block.get("frame") is not None else "frame ?"
        print(f"\n## {block['queue']} (GPU {block.get('gpu')}, {frame})")
        print(f"{'Excl ms':>10}  {'Incl ms':>10}  {'%':>6}  Event")
        for row in rows:
            excl = f"{row['exclusive_ms']:.3f}" if row.get("exclusive_ms") is not None else "-"
            incl = f"{row['inclusive_ms']:.3f}" if row.get("inclusive_ms") is not None else "-"
            pct = f"{row['percent']:.1f}" if row.get("percent") is not None else "-"
            indent = "  " * int(row.get("depth") or 0)
            print(f"{excl:>10}  {incl:>10}  {pct:>6}  {indent}{row['name']}")
    return any_match


def parse_file_or_dir(args) -> tuple[Path, list[Block]]:
    target = Path(args.log)
    if not target.exists():
        raise FileNotFoundError(f"path not found: {target}")
    log_path = newest_log(target)
    if log_path is None:
        raise FileNotFoundError(f"no .log file found under {target}")
    text = log_path.read_text(encoding="utf-8", errors="replace")
    blocks = parse_log(text)
    if not blocks:
        raise RuntimeError(
            f"No 'GPU Profile for ...' blocks found in {log_path}. "
            "Did you run the ProfileGPU console command?"
        )
    return log_path, blocks


def wait_for_profile_block(log_dir: Path, sizes: dict[Path, int], timeout_s: int) -> tuple[Path, str, list[Block]]:
    return wait_for_log_payload(log_dir, sizes, parse_log, timeout_s, "ProfileGPU log block")


def artifact_default_dir(project: str) -> Path:
    return default_capture_dir(project, "ProfileGPUCaptures")


def write_artifacts(artifact_dir: Path, result: dict[str, Any], raw_log_slice: str) -> None:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    (artifact_dir / "raw-profile-log-slice.txt").write_text(raw_log_slice, encoding="utf-8", errors="replace")
    (artifact_dir / "commands-sent.txt").write_text("\n".join(result.get("commands_sent") or []) + "\n", encoding="utf-8")
    (artifact_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (artifact_dir / "summary.md").write_text(markdown_summary(result), encoding="utf-8")


def markdown_summary(result: dict[str, Any]) -> str:
    lines = [
        "# ProfileGPU Capture",
        "",
        f"- Status: `{result.get('status')}`",
        f"- Log: `{result.get('log_path')}`",
        f"- Project: `{result.get('project')}`",
        f"- Map: `{result.get('map')}`",
        "",
        "## Top Exclusive",
        "",
    ]
    for row in result["profile"]["top_exclusive"][:10]:
        lines.append(f"- `{row['name']}`: `{row.get('exclusive_ms')} ms`")
    lines.extend(["", "## Top Inclusive", ""])
    for row in result["profile"]["top_inclusive"][:10]:
        lines.append(f"- `{row['name']}`: `{row.get('inclusive_ms')} ms`")
    lines.append("")
    return "\n".join(lines)


def add_parse_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("log", help="Path to a .log file, or a directory containing logs.")
    parser.add_argument("--event", action="append", default=[], help="Case-insensitive event substring filter; repeatable.")
    parser.add_argument("--queue", default=None, help="Filter to a queue type, e.g. Graphics or AsyncCompute.")
    parser.add_argument("--all-frames", action="store_true", help="Report every profile block, not just the last per queue.")
    parser.add_argument("--sort", choices=("exclusive", "inclusive", "name", "chrono"), default="chrono")
    parser.add_argument("--top", type=int, default=20, help="Number of top rows included in JSON summaries.")
    parser.add_argument("--json", action="store_true", help="Print the canonical machine-readable result.")


def cmd_parse(args: argparse.Namespace) -> int:
    try:
        log_path, blocks = parse_file_or_dir(args)
        result = build_result(
            log_path,
            blocks,
            queue=args.queue,
            all_frames=args.all_frames,
            events=args.event,
            top=args.top,
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    any_match = print_text_summary(result, args.event, args.sort)
    if args.event and not any_match:
        print(
            "\nNo events matched. Re-run ProfileGPU with "
            "r.ProfileGPU.ThresholdPercent 0 and r.ProfileGPU.ShowLeafEvents 1.",
            file=sys.stderr,
        )
        return 1
    return 0


def add_capture_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--project", required=True, help="Path to the .uproject for log/artifact resolution.")
    # Only the view-position diagnostic reads the map, so --no-viewpos runs
    # without one; utrace_gpu.py treats the same argument the same way.
    parser.add_argument("--map", help="UE content path for viewpos verification, e.g. /Game/Maps/Main.")
    parser.add_argument("--rc-host", default="127.0.0.1", type=validate_rc_host)
    parser.add_argument("--rc-port", type=int, default=30010)
    parser.add_argument("--wait", type=int, default=180, help="Seconds to wait for RemoteControl and log output.")
    parser.add_argument("--output-dir", help="Artifact directory. Defaults under <Project>/Saved/ProfileGPUCaptures.")
    parser.add_argument("--event", action="append", default=[], help="Event filter to include in JSON filters; repeatable.")
    parser.add_argument("--queue", default=None)
    parser.add_argument("--all-frames", action="store_true")
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--root", help="Optional r.ProfileGPU.Root wildcard.")
    parser.add_argument("--no-viewpos", action="store_true", help="Skip the view-position diagnostic.")


def cmd_capture(args: argparse.Namespace) -> int:
    if not args.no_viewpos and not args.map:
        print("error: --map is required for the view-position diagnostic; pass --no-viewpos to skip it", file=sys.stderr)
        return 2

    artifact_dir = Path(args.output_dir) if args.output_dir else artifact_default_dir(args.project)
    diagnostics: dict[str, Any] = {"warnings": []}
    raw_log_slice = ""
    result: dict[str, Any] | None = None
    commands: list[str] = []
    base = f"http://{args.rc_host}:{args.rc_port}"

    def send(command: str) -> None:
        commands.append(command)
        execute_console_command(base, command)

    try:
        log_dir = project_log_dir(args.project)
        deadline = time.monotonic() + args.wait
        wait_remote_control(base, deadline)

        diagnostics["clock_before"] = run_gpu_clock()
        saved_frame_limits: list[tuple[str, str]] = []
        try:
            disable_frame_limits(
                send, log_dir, min(args.wait, CVAR_READ_TIMEOUT_S), diagnostics, saved_frame_limits
            )
            profile_commands = [
                "r.ProfileGPU.ThresholdPercent 0",
                "r.ProfileGPU.ShowLeafEvents 1",
                "r.ProfileGPU.UnicodeOutput 0",
            ]
            if args.root:
                profile_commands.append(f"r.ProfileGPU.Root {args.root}")
            profile_commands.append("ProfileGPU")

            sizes = snapshot_log_sizes(log_dir)
            for command in profile_commands:
                send(command)
                time.sleep(0.05)

            log_path, raw_log_slice, blocks = wait_for_profile_block(log_dir, sizes, args.wait)
        finally:
            restore_cvars(send, saved_frame_limits, diagnostics)
        diagnostics["clock_after"] = run_gpu_clock()
        if not args.no_viewpos:
            try:
                diagnostics["viewpos"] = read_viewpos(base, args.map)
            except Exception as exc:
                diagnostics["warnings"].append(f"viewpos unavailable: {exc}")

        result = build_result(
            log_path,
            blocks,
            queue=args.queue,
            all_frames=args.all_frames,
            events=args.event,
            top=args.top,
            artifact_dir=artifact_dir,
            diagnostics=diagnostics,
            commands_sent=commands,
            project=args.project,
            map_path=args.map,
            rc_host=args.rc_host,
            rc_port=args.rc_port,
        )
        write_artifacts(artifact_dir, result, raw_log_slice)
        print(json.dumps(result, indent=2))
        return 0
    except Exception as exc:
        diagnostics.setdefault("warnings", []).append(str(exc))
        error_result = {
            "status": "error",
            "artifact_dir": str(artifact_dir),
            "project": args.project,
            "map": args.map,
            "rc_host": args.rc_host,
            "rc_port": args.rc_port,
            "log_path": None,
            "commands_sent": commands,
            "profile": {"blocks": [], "top_exclusive": [], "top_inclusive": []},
            "filters": {},
            "diagnostics": diagnostics,
        }
        artifact_dir.mkdir(parents=True, exist_ok=True)
        (artifact_dir / "result.json").write_text(json.dumps(error_result, indent=2) + "\n", encoding="utf-8")
        if raw_log_slice:
            (artifact_dir / "raw-profile-log-slice.txt").write_text(raw_log_slice, encoding="utf-8", errors="replace")
        print(json.dumps(error_result, indent=2))
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Capture or parse Unreal Engine ProfileGPU output.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    add_capture_arguments(
        subparsers.add_parser("capture", help="Trigger ProfileGPU through RemoteControl and return JSON.")
    )
    add_parse_arguments(
        subparsers.add_parser("parse", help="Parse ProfileGPU output from an existing UE log.")
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "capture":
        return cmd_capture(args)
    return cmd_parse(args)


if __name__ == "__main__":
    raise SystemExit(main())
