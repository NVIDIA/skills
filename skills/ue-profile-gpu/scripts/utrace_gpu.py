#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Capture and analyze multi-frame Unreal Engine GPU traces."""

from __future__ import annotations


import argparse
import csv
import fnmatch
import json
import math
import re
import statistics
import subprocess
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
    unique_stamp,
    validate_rc_host,
    wait_for_log_match,
    wait_remote_control,
)


SCHEMA_VERSION = 1
MINIMAL_CHANNELS = ("gpu", "frame", "bookmark", "screenshot", "region")
FULL_CHANNELS = ("default", "stats", "task", "rendercommands", "rhicommands")
INSIGHTS_COLUMNS = (
    "ThreadId",
    "ThreadName",
    "TimerId",
    "TimerName",
    "StartTime",
    "EndTime",
    "Duration",
    "Depth",
)
FRAME_TRACKS = {"game frames": "game", "rendering frames": "rendering"}
GPU_QUEUE_RE = re.compile(r"^GPU(?:\d|$)", re.IGNORECASE)
REGION_INTERVAL_RE = re.compile(
    r"Exporting timing statistics for region '([^']+)'\s*"
    r"\[([+\-0-9.eE]+)\s*\.\.\s*([+\-0-9.eE]+)\]"
)
TRACE_STATUS_RE = re.compile(r"Connection:\s*(Not tracing|Tracing to[^\r\n]*)", re.IGNORECASE)
TRACE_CHANNELS_RE = re.compile(r"Enabled channels:\s*([^\r\n]*)", re.IGNORECASE)
TRACE_START_RE = re.compile(
    r'Trace started \(writing to file "(?P<path>[^"]+)"\)\.|Already tracing!|Trace failed to connect',
    re.IGNORECASE,
)
TRACE_STOP_RE = re.compile(r"Tracing stopped\.", re.IGNORECASE)
EPSILON = 1.0e-9


@dataclass
class TimingEvent:
    queue: str
    name: str
    start_s: float
    end_s: float
    depth: int
    exclusive_s: float | None = None
    child_intervals: list[tuple[float, float]] = field(default_factory=list, repr=False)

    @property
    def inclusive_s(self) -> float:
        return self.end_s - self.start_s


@dataclass
class FrameEvent:
    kind: str
    name: str
    start_s: float
    end_s: float

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


def require_safe_region_name(region: str) -> str:
    value = region.strip()
    if not value:
        raise ValueError("region name cannot be empty")
    if any(char in value for char in ('"', "\r", "\n", ",", "*", "?")):
        raise ValueError("region must be an exact name without quotes, newlines, commas, or wildcards")
    return value


def generated_region_name() -> str:
    return f"GPUProfile_{unique_stamp()}"


def split_channels(values: list[str]) -> list[str]:
    channels: list[str] = []
    seen: set[str] = set()
    for value in values:
        for channel in value.split(","):
            channel = channel.strip()
            key = channel.casefold()
            if channel and key not in seen:
                channels.append(channel)
                seen.add(key)
    return channels


def capture_channels(preset: str, extras: list[str]) -> list[str]:
    base = MINIMAL_CHANNELS if preset == "minimal" else FULL_CHANNELS
    return split_channels([*base, *extras])


def parse_enabled_channels(status_text: str) -> list[str]:
    match = TRACE_CHANNELS_RE.search(status_text)
    if not match:
        raise RuntimeError("Trace.Status did not report the currently enabled channel set")
    value = match.group(1).strip()
    for line in status_text[match.end():].splitlines():
        if "Available channels:" in line:
            break
        if not line.strip():
            continue
        if line[0].isspace():
            value += "," + line.strip()
        else:
            break
    value = value.rstrip(",")
    if not value or value.casefold() in {"none", "(none)", "<none>"}:
        return []
    return split_channels([value])


def artifact_default_dir(project: str) -> Path:
    return default_capture_dir(project, "GPUTraceCaptures")


def ensure_finalized_trace(
    trace_path: Path,
    *,
    timeout_s: float = 30.0,
    poll_s: float = 0.5,
    stable_polls: int = 3,
) -> int:
    if not trace_path.exists():
        raise FileNotFoundError(f"trace not found: {trace_path}")
    deadline = time.monotonic() + timeout_s
    previous: int | None = None
    stable = 0
    while time.monotonic() < deadline:
        size = trace_path.stat().st_size
        if size > 0 and size == previous:
            stable += 1
            if stable >= stable_polls:
                return size
        else:
            stable = 0
        previous = size
        time.sleep(poll_s)
    size = trace_path.stat().st_size
    if size <= 0:
        raise RuntimeError(f"trace is empty after writer shutdown: {trace_path}")
    raise RuntimeError(f"trace size did not stabilize after writer shutdown: {trace_path}")


# Every Windows architecture builds to Binaries/Win64; Arm is the Win64 platform
# with an arm64 architecture, not a separate WinArm64 platform. Non-x64 builds
# append the architecture to the binary's base name, while x64 stays undecorated.
INSIGHTS_EXECUTABLE_NAMES = (
    "UnrealInsights.exe",
    "UnrealInsightsarm64.exe",
    "UnrealInsightsarm64ec.exe",
)


def is_engine_root(root: Path) -> bool:
    """A real engine root, not just a directory shaped like one.

    Build.version must parse as JSON and carry an integer MajorVersion, so
    discovery cannot be steered by an empty file at the right path.
    """
    try:
        data = json.loads((root / "Engine" / "Build" / "Build.version").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and isinstance(data.get("MajorVersion"), int)


def is_engine_checkout(root: Path) -> bool:
    return is_engine_root(root) and not (root / "Engine" / "Build" / "InstalledBuild.txt").is_file()


def analysis_default_dir(
    trace_path: Path,
    *,
    project: str | None,
    engine_root: str | None,
    insights_exe: str | None,
) -> Path:
    analysis_dir = "GPUTraceAnalyses"
    if project:
        return default_capture_dir(project, analysis_dir)

    for parent in trace_path.resolve().parents:
        if any(path.is_file() for path in parent.glob("*.uproject")):
            return parent / "Saved" / analysis_dir / unique_stamp()
        if is_engine_checkout(parent):
            return parent / "Engine" / "Saved" / analysis_dir / unique_stamp()

    checkout_candidates = []
    if engine_root:
        checkout_candidates.append(Path(engine_root).resolve())

    if insights_exe:
        executable = Path(insights_exe).resolve()
        binaries = executable.parent
        root = binaries.parent.parent.parent
        if (
            binaries == root / "Engine" / "Binaries" / "Win64"
            and executable.is_file()
            and executable.name.casefold() in {name.casefold() for name in INSIGHTS_EXECUTABLE_NAMES}
        ):
            checkout_candidates.append(root)

    for root in checkout_candidates:
        if is_engine_checkout(root):
            return root / "Engine" / "Saved" / analysis_dir / unique_stamp()

    raise ValueError(
        "cannot determine a project or engine Saved directory for analysis artifacts; "
        "provide --output-dir, --project, or --engine-root"
    )


def existing_project_path(value: str) -> str:
    project = Path(value).resolve()
    if project.suffix.casefold() != ".uproject" or not project.is_file():
        raise argparse.ArgumentTypeError(f"expected an existing .uproject file: {project}")
    return str(project)


def resolve_insights_exe(
    *,
    engine_root: str | None,
    insights_exe: str | None,
    project: str | None = None,
) -> tuple[Path | None, Path]:
    if insights_exe:
        executable = Path(insights_exe).resolve()
        if executable.name.casefold() not in {n.casefold() for n in INSIGHTS_EXECUTABLE_NAMES}:
            raise ValueError(
                f"--insights-exe must name an UnrealInsights binary "
                f"({', '.join(INSIGHTS_EXECUTABLE_NAMES)}), not {executable.name!r}"
            )
        if not executable.is_file():
            raise FileNotFoundError(f"UnrealInsights executable not found: {executable}")
        root = Path(engine_root).resolve() if engine_root else None
        return root, executable

    candidates: list[Path] = []
    if engine_root:
        candidates.append(Path(engine_root).resolve())
    elif project:
        # Only when no --engine-root was given. The project tree is user-supplied
        # content, so walking it for a binary to execute is a convenience that
        # must never override an explicit root or quietly stand in for one that
        # turned out to be unbuilt.
        project_path = Path(project).resolve()
        for parent in project_path.parents:
            if is_engine_root(parent):
                candidates.append(parent)
                break

    for root in candidates:
        for name in INSIGHTS_EXECUTABLE_NAMES:
            executable = root / "Engine" / "Binaries" / "Win64" / name
            if executable.is_file():
                return root, executable

    if candidates:
        root = candidates[0]
        expected = root / "Engine" / "Binaries" / "Win64" / INSIGHTS_EXECUTABLE_NAMES[0]
        raise FileNotFoundError(
            f"UnrealInsights executable not found: {expected}. "
            "Provide a compatible UnrealInsights executable with --insights-exe."
        )
    raise ValueError("provide --engine-root or --insights-exe so UnrealInsights can be resolved")


def quote_insights_token(value: str) -> str:
    if '"' in value or "\r" in value or "\n" in value:
        raise ValueError(f"value cannot be represented in an Insights response file: {value!r}")
    return f'"{value}"'


def build_export_command(csv_pattern: Path, region: str | None) -> str:
    # FParse::Token uses backslash as an escape character for response-file
    # command arguments. Unreal accepts forward slashes on Windows, preserving
    # the absolute path instead of collapsing it to "X:directoryfile.csv".
    export_path = str(csv_pattern).replace("\\", "/")
    command = (
        f"TimingInsights.ExportTimingEvents {quote_insights_token(export_path)} "
        f"-columns={quote_insights_token(','.join(INSIGHTS_COLUMNS))} "
        f'-threads={quote_insights_token("GPU*,Game Frames,Rendering Frames")}'
    )
    if region:
        command += f" -region={quote_insights_token(require_safe_region_name(region))}"
    return command


def run_insights_export(
    trace_path: Path,
    insights_exe: Path,
    output_dir: Path,
    *,
    region: str | None,
    timeout_s: float,
) -> tuple[Path, Path, Path, list[str], str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    response_path = output_dir / "insights-command.rsp"
    log_path = output_dir / "insights.log"
    csv_pattern = output_dir / ("timing-events-{region}.csv" if region else "timing-events.csv")
    response_path.write_text(build_export_command(csv_pattern, region) + "\n", encoding="utf-8")

    command = [
        str(insights_exe),
        f"-OpenTraceFile={trace_path}",
        f"-ABSLOG={log_path}",
        "-AutoQuit",
        "-NoUI",
        f"-ExecOnAnalysisCompleteCmd=@={response_path}",
        "-log",
    ]
    try:
        proc = subprocess.run(
            command,
            cwd=output_dir,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"UnrealInsights analysis timed out after {timeout_s:g} seconds") from exc
    except OSError as exc:
        raise RuntimeError(f"failed to start UnrealInsights: {exc}") from exc

    if not log_path.exists():
        log_path.write_text(
            f"stdout:\n{proc.stdout or ''}\n\nstderr:\n{proc.stderr or ''}\n",
            encoding="utf-8",
        )
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"UnrealInsights exited with code {proc.returncode}; see {log_path}")
    if region and "Unable to find any region" in log_text:
        raise RuntimeError(f"region {region!r} was not found in {trace_path}")

    if region:
        csv_paths = sorted(output_dir.glob("timing-events-*.csv"))
        if len(csv_paths) != 1:
            raise RuntimeError(
                f"expected one exact-region CSV, found {len(csv_paths)}; "
                "the region may be missing or repeated"
            )
        csv_path = csv_paths[0]
    else:
        csv_path = csv_pattern
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        raise RuntimeError(f"UnrealInsights did not create a nonempty timing export; see {log_path}")
    if not re.search(r"Exported\s+\d+\s+timing events", log_text, re.IGNORECASE):
        raise RuntimeError(f"UnrealInsights did not report a successful timing export; see {log_path}")
    return csv_path, log_path, response_path, command, log_text


def parse_insights_csv(csv_path: Path) -> tuple[list[TimingEvent], list[FrameEvent]]:
    events: list[TimingEvent] = []
    frames: list[FrameEvent] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"ThreadName", "TimerName", "StartTime", "EndTime", "Depth"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise RuntimeError(f"malformed Insights export; missing columns: {', '.join(sorted(missing))}")
        for line_number, row in enumerate(reader, start=2):
            try:
                thread = (row.get("ThreadName") or "").strip()
                name = (row.get("TimerName") or "").strip()
                start_s = float(row["StartTime"])
                end_s = float(row["EndTime"])
                depth = int(row["Depth"])
            except (KeyError, TypeError, ValueError) as exc:
                raise RuntimeError(f"malformed Insights export row {line_number}: {exc}") from exc
            if not name or not math.isfinite(start_s) or not math.isfinite(end_s) or end_s < start_s:
                raise RuntimeError(f"malformed Insights export row {line_number}: invalid name or interval")
            frame_kind = FRAME_TRACKS.get(thread.casefold())
            if frame_kind:
                frames.append(FrameEvent(frame_kind, name, start_s, end_s))
            elif GPU_QUEUE_RE.match(thread):
                events.append(TimingEvent(thread, name, start_s, end_s, depth))
    if not events:
        raise RuntimeError("no GPU timing events were exported; ensure the trace contains the gpu channel")
    return events, frames


def parse_region_bounds(log_text: str, region: str) -> tuple[float, float]:
    intervals = [
        (float(match.group(2)), float(match.group(3)))
        for match in REGION_INTERVAL_RE.finditer(log_text)
        if match.group(1) == region
    ]
    if len(intervals) != 1:
        raise RuntimeError(f"expected one exported interval for exact region {region!r}, found {len(intervals)}")
    return intervals[0]


def wholly_contained(start_s: float, end_s: float, bounds: tuple[float, float]) -> bool:
    return start_s >= bounds[0] - EPSILON and end_s <= bounds[1] + EPSILON


def merge_interval_duration(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    merged = 0.0
    start, end = sorted(intervals)[0]
    for next_start, next_end in sorted(intervals)[1:]:
        if next_start <= end + EPSILON:
            end = max(end, next_end)
        else:
            merged += end - start
            start, end = next_start, next_end
    return merged + end - start


def calculate_exclusive(events: list[TimingEvent]) -> list[str]:
    warnings: list[str] = []
    by_queue: dict[str, list[TimingEvent]] = {}
    for event in events:
        event.child_intervals.clear()
        event.exclusive_s = event.inclusive_s
        by_queue.setdefault(event.queue, []).append(event)

    for queue, queue_events in by_queue.items():
        ordered = sorted(queue_events, key=lambda event: (event.start_s, event.depth, -event.end_s))
        stack: list[TimingEvent] = []
        malformed = 0
        for event in ordered:
            while stack and (
                event.start_s >= stack[-1].end_s - EPSILON or event.depth <= stack[-1].depth
            ):
                stack.pop()
            parent = next(
                (
                    candidate
                    for candidate in reversed(stack)
                    if candidate.depth == event.depth - 1
                    and event.start_s >= candidate.start_s - EPSILON
                    and event.end_s <= candidate.end_s + EPSILON
                ),
                None,
            )
            if parent is not None:
                parent.child_intervals.append((event.start_s, event.end_s))
            elif stack and event.depth > stack[-1].depth:
                malformed += 1
            stack.append(event)
        if malformed:
            warnings.append(f"{queue}: {malformed} events had a depth jump or missing immediate parent")
        for event in ordered:
            child_s = merge_interval_duration(event.child_intervals)
            exclusive = event.inclusive_s - child_s
            if exclusive < -EPSILON:
                warnings.append(f"{queue}/{event.name}: child intervals exceeded the parent interval")
            event.exclusive_s = max(0.0, exclusive)
    return warnings


def nearest_rank_p95(values: list[float]) -> float:
    if not values:
        raise ValueError("cannot calculate p95 of an empty sequence")
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def metric_stats(values_s: list[float], rendering_frames: int | None) -> dict[str, float | None]:
    values_ms = [value * 1000.0 for value in values_s]
    total = sum(values_ms)
    per_frame = total / rendering_frames if rendering_frames else None
    return {
        "total": round(total, 6),
        "min": round(min(values_ms), 6),
        "mean": round(statistics.fmean(values_ms), 6),
        "median": round(statistics.median(values_ms), 6),
        "p95": round(nearest_rank_p95(values_ms), 6),
        "max": round(max(values_ms), 6),
        "per_rendering_frame": round(per_frame, 6) if per_frame is not None else None,
    }


def queue_matches(queue: str, patterns: list[str]) -> bool:
    if not patterns:
        return True
    return any(fnmatch.fnmatchcase(queue.casefold(), pattern.casefold()) for pattern in patterns)


def event_matches(name: str, filters: list[str]) -> bool:
    if not filters:
        return True
    folded = name.casefold()
    return any(value.casefold() in folded for value in filters)


def sort_key_name(sort_mode: str) -> tuple[str, str]:
    mapping = {
        "exclusive-total": ("exclusive_ms", "total"),
        "inclusive-total": ("inclusive_ms", "total"),
        "exclusive-p95": ("exclusive_ms", "p95"),
        "inclusive-p95": ("inclusive_ms", "p95"),
    }
    return mapping[sort_mode]


def aggregate_events(
    events: list[TimingEvent],
    *,
    rendering_frames: int | None,
    event_filters: list[str],
    queue_filters: list[str],
    top: int,
    sort_mode: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], int]:
    selected = [
        event
        for event in events
        if queue_matches(event.queue, queue_filters) and event_matches(event.name, event_filters)
    ]
    grouped: dict[tuple[str, str], list[TimingEvent]] = {}
    for event in selected:
        grouped.setdefault((event.queue, event.name), []).append(event)

    aggregates: list[dict[str, Any]] = []
    for (queue, name), occurrences in grouped.items():
        inclusive = [event.inclusive_s for event in occurrences]
        exclusive = [event.exclusive_s if event.exclusive_s is not None else event.inclusive_s for event in occurrences]
        aggregates.append(
            {
                "queue": queue,
                "name": name,
                "count": len(occurrences),
                "occurrences_per_rendering_frame": (
                    round(len(occurrences) / rendering_frames, 6) if rendering_frames else None
                ),
                "inclusive_ms": metric_stats(inclusive, rendering_frames),
                "exclusive_ms": metric_stats(exclusive, rendering_frames),
            }
        )

    sort_group, sort_metric = sort_key_name(sort_mode)
    aggregates.sort(key=lambda item: item[sort_group][sort_metric], reverse=True)
    top_exclusive = sorted(aggregates, key=lambda item: item["exclusive_ms"]["total"], reverse=True)[:top]
    top_inclusive = sorted(aggregates, key=lambda item: item["inclusive_ms"]["total"], reverse=True)[:top]

    queues: list[dict[str, Any]] = []
    for queue in sorted({event.queue for event in events}):
        queue_aggregates = [item for item in aggregates if item["queue"] == queue]
        raw_count = sum(1 for event in events if event.queue == queue)
        queues.append(
            {
                "name": queue,
                "raw_event_count": raw_count,
                "selected_event_count": sum(item["count"] for item in queue_aggregates),
                "events": queue_aggregates,
                "top_exclusive": sorted(
                    queue_aggregates,
                    key=lambda item: item["exclusive_ms"]["total"],
                    reverse=True,
                )[:top],
                "top_inclusive": sorted(
                    queue_aggregates,
                    key=lambda item: item["inclusive_ms"]["total"],
                    reverse=True,
                )[:top],
            }
        )
    return queues, top_exclusive, top_inclusive, len(selected)


def frame_summary(frames: list[FrameEvent], bounds: tuple[float, float]) -> tuple[dict[str, Any], list[str]]:
    warnings: list[str] = []
    summary: dict[str, Any] = {}
    for kind in ("game", "rendering"):
        all_kind = [frame for frame in frames if frame.kind == kind]
        complete = sorted(
            (frame for frame in all_kind if wholly_contained(frame.start_s, frame.end_s, bounds)),
            key=lambda frame: frame.start_s,
        )
        if not all_kind:
            summary[kind] = {
                "available": False,
                "complete_count": None,
                "observed_fps": None,
                "mean_duration_ms": None,
                "endpoint_drift_percent": None,
            }
            warnings.append(f"{kind} frame pseudo-track is unavailable from this Insights exporter")
            continue
        duration = bounds[1] - bounds[0]
        durations = [frame.duration_s for frame in complete]
        endpoint_drift: float | None = None
        if len(durations) >= 2:
            width = max(1, math.ceil(len(durations) * 0.1))
            first = statistics.fmean(durations[:width])
            last = statistics.fmean(durations[-width:])
            if first > 0:
                endpoint_drift = ((last - first) / first) * 100.0
        summary[kind] = {
            "available": True,
            "complete_count": len(complete),
            "observed_fps": round(len(complete) / duration, 6) if duration > 0 else None,
            "mean_duration_ms": (
                round(statistics.fmean(durations) * 1000.0, 6) if durations else None
            ),
            "endpoint_drift_percent": (
                round(endpoint_drift, 6) if endpoint_drift is not None else None
            ),
        }
        if not complete:
            warnings.append(f"no complete {kind} frames were wholly contained in the selected interval")
    return summary, warnings


def markdown_summary(result: dict[str, Any]) -> str:
    selection = result.get("selection") or {}
    measurement = result.get("measurement") or {}
    rendering = measurement.get("frames", {}).get("rendering", {})
    lines = [
        "# UTrace GPU Profile",
        "",
        f"- Status: {result.get('status')}",
        f"- Trace: `{result.get('trace_path')}`",
        f"- Region: {selection.get('region') or 'full trace'}",
        f"- Interval: {selection.get('start_time_s')} .. {selection.get('end_time_s')} s",
        f"- Complete rendering frames: {rendering.get('complete_count')}",
        "",
        "## Top Exclusive Total",
        "",
    ]
    for event in result.get("top_exclusive", [])[:10]:
        lines.append(
            f"- `{event['queue']} / {event['name']}`: "
            f"`{event['exclusive_ms']['total']:.3f} ms` over `{event['count']}` occurrences"
        )
    lines.extend(["", "## Top Inclusive Total", ""])
    for event in result.get("top_inclusive", [])[:10]:
        lines.append(
            f"- `{event['queue']} / {event['name']}`: "
            f"`{event['inclusive_ms']['total']:.3f} ms` over `{event['count']}` occurrences"
        )
    warnings = result.get("diagnostics", {}).get("warnings", [])
    if warnings:
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- {warning}" for warning in warnings)
    lines.append("")
    return "\n".join(lines)


def write_capture_sidecars(
    artifact_dir: Path,
    commands_sent: list[str] | None,
    lifecycle_text: str | None,
) -> tuple[Path, Path]:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    commands_path = artifact_dir / "commands-sent.txt"
    lifecycle_path = artifact_dir / "trace-lifecycle-log-slice.txt"
    commands_path.write_text(
        "\n".join(commands_sent) + "\n" if commands_sent else "# analyze-only\n",
        encoding="utf-8",
    )
    lifecycle_path.write_text(lifecycle_text or "", encoding="utf-8", errors="replace")
    return commands_path, lifecycle_path


def analyze_trace(
    trace_path: Path,
    *,
    output_dir: Path,
    engine_root: str | None,
    insights_exe: str | None,
    project: str | None,
    region: str | None,
    event_filters: list[str],
    queue_filters: list[str],
    top: int,
    sort_mode: str,
    timeout_s: float,
    commands_sent: list[str] | None = None,
    lifecycle_text: str | None = None,
    capture: dict[str, Any] | None = None,
    capture_diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    trace_path = trace_path.resolve()
    trace_size = ensure_finalized_trace(trace_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_dir = output_dir.resolve()
    resolved_root, executable = resolve_insights_exe(
        engine_root=engine_root,
        insights_exe=insights_exe,
        project=project,
    )
    csv_path, log_path, response_path, insights_command, log_text = run_insights_export(
        trace_path,
        executable,
        output_dir,
        region=region,
        timeout_s=timeout_s,
    )
    events, frames = parse_insights_csv(csv_path)
    if region:
        bounds = parse_region_bounds(log_text, region)
        bounds_source = "insights-region-log"
    else:
        starts = [event.start_s for event in events] + [frame.start_s for frame in frames]
        ends = [event.end_s for event in events] + [frame.end_s for frame in frames]
        bounds = (min(starts), max(ends))
        bounds_source = "exported-event-extent"

    contained_events = [
        event for event in events if wholly_contained(event.start_s, event.end_s, bounds)
    ]
    if not contained_events:
        raise RuntimeError("no complete GPU events were wholly contained in the selected interval")
    boundary_excluded = len(events) - len(contained_events)
    warnings = calculate_exclusive(contained_events)
    frames_result, frame_warnings = frame_summary(frames, bounds)
    warnings.extend(frame_warnings)
    if boundary_excluded:
        warnings.append(
            f"excluded {boundary_excluded} GPU events that only partially intersected the selected interval"
        )

    rendering_count = frames_result["rendering"]["complete_count"]
    queues, top_exclusive, top_inclusive, selected_count = aggregate_events(
        contained_events,
        rendering_frames=rendering_count,
        event_filters=event_filters,
        queue_filters=queue_filters,
        top=top,
        sort_mode=sort_mode,
    )
    if selected_count == 0 and (event_filters or queue_filters):
        warnings.append("the requested event/queue filters matched no GPU events")
    if capture_diagnostics:
        warnings = [*(capture_diagnostics.get("warnings") or []), *warnings]

    commands_path, lifecycle_path = write_capture_sidecars(
        output_dir,
        commands_sent,
        lifecycle_text,
    )
    result_path = output_dir / "result.json"
    summary_path = output_dir / "summary.md"
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "ok",
        "mode": "utrace",
        "artifact_dir": str(output_dir.resolve()),
        "trace_path": str(trace_path),
        "trace_size_bytes": trace_size,
        "engine_root": str(resolved_root) if resolved_root else None,
        "insights_exe": str(executable),
        "capture": capture,
        "selection": {
            "region": region,
            "start_time_s": bounds[0],
            "end_time_s": bounds[1],
            "duration_s": bounds[1] - bounds[0],
            "bounds_source": bounds_source,
        },
        "measurement": {
            "raw_gpu_event_count": len(events),
            "complete_gpu_event_count": len(contained_events),
            "selected_gpu_event_count": selected_count,
            "boundary_gpu_event_count": boundary_excluded,
            "frames": frames_result,
        },
        "filters": {
            "events": event_filters,
            "queues": queue_filters,
            "sort": sort_mode,
            "top": top,
        },
        "queues": queues,
        "top_exclusive": top_exclusive,
        "top_inclusive": top_inclusive,
        "artifacts": {
            "trace": str(trace_path),
            "result_json": str(result_path),
            "summary_markdown": str(summary_path),
            "insights_csv": str(csv_path),
            "insights_log": str(log_path),
            "insights_response": str(response_path),
            "commands_sent": str(commands_path),
            "trace_lifecycle_log": str(lifecycle_path),
        },
        "diagnostics": {
            **(capture_diagnostics or {}),
            "warnings": warnings,
            "insights_command": insights_command,
        },
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(markdown_summary(result), encoding="utf-8")
    return result


def capture_trace(
    *,
    project: str,
    map_path: str | None,
    base: str,
    artifact_dir: Path,
    trace_path: Path,
    region: str,
    channels: list[str],
    warmup_s: float,
    duration_s: float,
    setup_commands: list[str],
    screenshot: bool,
    viewpos: bool,
    wait_s: float,
    override_frame_limits: bool = False,
    commands_out: list[str] | None = None,
    lifecycle_out: list[str] | None = None,
    diagnostics_out: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[str], str]:
    artifact_dir = artifact_dir.resolve()
    trace_path = trace_path.resolve()
    log_dir = project_log_dir(project)
    commands = commands_out if commands_out is not None else []
    lifecycle_parts = lifecycle_out if lifecycle_out is not None else []
    diagnostics = diagnostics_out if diagnostics_out is not None else {"warnings": []}
    diagnostics.setdefault("warnings", [])
    owned_trace = False
    region_open = False
    prior_channels: list[str] = []
    actual_channels: list[str] = []
    saved_frame_limits: list[tuple[str, str]] = []

    def send(command: str) -> None:
        commands.append(command)
        execute_console_command(base, command)

    artifact_dir.mkdir(parents=True, exist_ok=True)
    wait_remote_control(base, time.monotonic() + wait_s)

    status_sizes = snapshot_log_sizes(log_dir)
    send("Trace.Status")
    _, status_text, status_match = wait_for_log_match(log_dir, status_sizes, TRACE_STATUS_RE, wait_s)
    lifecycle_parts.append(status_text)
    if not status_match.group(1).casefold().startswith("not tracing"):
        raise RuntimeError(
            f"refusing to capture because the session already owns a trace: {status_match.group(1)}"
        )
    prior_channels = parse_enabled_channels(status_text)

    try:
        send("Trace.Disable")
        if override_frame_limits:
            disable_frame_limits(
                send, log_dir, min(wait_s, CVAR_READ_TIMEOUT_S), diagnostics, saved_frame_limits
            )
        for command in setup_commands:
            send(command)
            time.sleep(0.05)
        diagnostics["clock_before"] = run_gpu_clock()
        if warmup_s:
            time.sleep(warmup_s)

        start_sizes = snapshot_log_sizes(log_dir)
        send(f'Trace.File "{trace_path}" {",".join(channels)}')
        _, start_text, start_match = wait_for_log_match(log_dir, start_sizes, TRACE_START_RE, wait_s)
        lifecycle_parts.append(start_text)
        if start_match.group(0).casefold().startswith("already tracing"):
            raise RuntimeError("trace ownership changed after preflight; refusing to stop the external trace")
        if "failed to connect" in start_match.group(0).casefold():
            raise RuntimeError(f"Unreal failed to start the trace at {trace_path}")
        started_path = start_match.groupdict().get("path")
        if not started_path or Path(started_path).name.casefold() != trace_path.name.casefold():
            raise RuntimeError(f"trace start marker did not identify the requested file: {start_match.group(0)}")
        owned_trace = True
        try:
            actual_channels = parse_enabled_channels(start_text)
        except RuntimeError as exc:
            diagnostics["warnings"].append(f"active trace channels unavailable: {exc}")

        if screenshot:
            send(f"Trace.Screenshot {region}_Before false")
            time.sleep(0.25)
        send(f"Trace.RegionBegin {region}")
        region_open = True
        if duration_s:
            time.sleep(duration_s)
        send(f"Trace.RegionEnd {region}")
        region_open = False
    finally:
        if owned_trace:
            if region_open:
                try:
                    send(f"Trace.RegionEnd {region}")
                except Exception as exc:
                    diagnostics["warnings"].append(f"failed to close trace region: {exc}")
            stop_sizes = snapshot_log_sizes(log_dir)
            try:
                send("Trace.Stop")
                _, stop_text, _ = wait_for_log_match(log_dir, stop_sizes, TRACE_STOP_RE, wait_s)
                lifecycle_parts.append(stop_text)
            except Exception as exc:
                diagnostics["warnings"].append(f"trace stop confirmation unavailable: {exc}")
        try:
            send("Trace.Disable")
            if prior_channels:
                send(f"Trace.Enable {','.join(prior_channels)}")
        except Exception as exc:
            diagnostics["warnings"].append(f"failed to restore pre-capture trace channels: {exc}")
        restore_cvars(send, saved_frame_limits, diagnostics)

    if not owned_trace:
        raise RuntimeError("capture did not acquire trace ownership")
    trace_size = ensure_finalized_trace(trace_path, timeout_s=wait_s)
    diagnostics["clock_after"] = run_gpu_clock()
    if viewpos and map_path:
        try:
            diagnostics["viewpos"] = read_viewpos(base, map_path)
        except Exception as exc:
            diagnostics["warnings"].append(f"viewpos unavailable: {exc}")
    elif viewpos:
        diagnostics["warnings"].append("viewpos skipped because --map was not supplied")

    capture = {
        "project": project,
        "map": map_path,
        "remote_control_url": base,
        "region": region,
        "warmup_seconds": warmup_s,
        "duration_seconds": duration_s,
        "channels": channels,
        "actual_enabled_channels": actual_channels,
        "prior_enabled_channels": prior_channels,
        "embedded_screenshot_requested": screenshot,
        "trace_size_bytes": trace_size,
    }
    return capture, diagnostics, commands, "\n".join(lifecycle_parts)


def write_error_result(
    artifact_dir: Path | None,
    *,
    trace_path: Path | None,
    project: str | None,
    error: Exception,
    commands: list[str],
    lifecycle_text: str,
    diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    trace = str(trace_path.resolve()) if trace_path and trace_path.exists() else None
    warnings = list((diagnostics or {}).get("warnings") or [])
    warnings.append(str(error))
    result = {
        "schema_version": SCHEMA_VERSION,
        "status": "error",
        "mode": "utrace",
        "artifact_dir": None,
        "trace_path": trace,
        "project": project,
        "queues": [],
        "top_exclusive": [],
        "top_inclusive": [],
        "artifacts": {"trace": trace},
        "diagnostics": {**(diagnostics or {}), "warnings": warnings},
    }
    if artifact_dir is None:
        return result

    artifact_dir = artifact_dir.resolve()
    commands_path, lifecycle_path = write_capture_sidecars(artifact_dir, commands, lifecycle_text)
    result_path = artifact_dir / "result.json"
    summary_path = artifact_dir / "summary.md"
    result["artifact_dir"] = str(artifact_dir)
    result["artifacts"].update({
        "result_json": str(result_path),
        "summary_markdown": str(summary_path),
        "commands_sent": str(commands_path),
        "trace_lifecycle_log": str(lifecycle_path),
    })
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    summary_path.write_text(
        f"# UTrace GPU Profile\n\n- Status: error\n- Error: {error}\n",
        encoding="utf-8",
    )
    return result


def add_analysis_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--engine-root", help="Unreal Engine repository root used to resolve UnrealInsights.exe.")
    parser.add_argument("--insights-exe", help="Explicit UnrealInsights.exe path; overrides --engine-root resolution.")
    parser.add_argument(
        "--region",
        help="Exact region name. Capture generates one when omitted; analyze otherwise uses the full trace.",
    )
    parser.add_argument("--event", action="append", default=[], help="Case-insensitive event substring; repeatable (OR).")
    parser.add_argument("--queue", action="append", default=[], help="Case-insensitive GPU queue wildcard; repeatable.")
    parser.add_argument(
        "--sort",
        choices=("exclusive-total", "inclusive-total", "exclusive-p95", "inclusive-p95"),
        default="exclusive-total",
    )
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--insights-timeout", type=float, default=600.0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Capture or analyze multi-frame Unreal GPU timing traces.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    capture_parser = subparsers.add_parser("capture", help="Capture a trace from an existing RemoteControl session.")
    capture_parser.add_argument("--project", required=True, help="Path to the running session's .uproject.")
    capture_parser.add_argument("--map", help="Map content path used for optional view-position diagnostics.")
    capture_parser.add_argument("--rc-host", default="127.0.0.1", type=validate_rc_host)
    capture_parser.add_argument("--rc-port", type=int, default=30010)
    capture_parser.add_argument("--wait", type=float, default=180.0, help="RemoteControl/log/finalization timeout.")
    capture_parser.add_argument("--output-dir", help="Defaults under <Project>/Saved/GPUTraceCaptures.")
    capture_parser.add_argument("--warmup-seconds", type=float, default=30.0)
    capture_parser.add_argument("--duration-seconds", type=float, default=30.0)
    capture_parser.add_argument("--trace-preset", choices=("minimal", "full"), default="minimal")
    capture_parser.add_argument("--trace-channel", action="append", default=[], help="Additional channel(s); repeatable.")
    capture_parser.add_argument("--console-command", action="append", default=[], help="Extra pre-warmup command; repeatable.")
    capture_parser.add_argument("--preserve-frame-limits", action="store_true")
    capture_parser.add_argument("--no-screenshot", action="store_true")
    capture_parser.add_argument("--no-viewpos", action="store_true")
    capture_parser.add_argument("--capture-only", action="store_true")
    add_analysis_arguments(capture_parser)

    analyze_parser = subparsers.add_parser("analyze", help="Analyze an existing finalized .utrace.")
    analyze_parser.add_argument("trace", help="Path to a finalized .utrace file.")
    analyze_parser.add_argument(
        "--project",
        type=existing_project_path,
        help="Project associated with the trace, for Saved output and Insights resolution.",
    )
    analyze_parser.add_argument(
        "--output-dir",
        help="Defaults to GPUTraceAnalyses under the project or engine checkout's Saved directory.",
    )
    add_analysis_arguments(analyze_parser)
    return parser


def validate_common_args(args: argparse.Namespace) -> None:
    if args.top <= 0:
        raise ValueError("--top must be greater than zero")
    if args.insights_timeout <= 0:
        raise ValueError("--insights-timeout must be greater than zero")
    if args.region:
        args.region = require_safe_region_name(args.region)


def cmd_analyze(args: argparse.Namespace) -> int:
    trace_path = Path(args.trace)
    output_dir = Path(args.output_dir) if args.output_dir else None
    try:
        if output_dir is None:
            output_dir = analysis_default_dir(
                trace_path,
                project=args.project,
                engine_root=args.engine_root,
                insights_exe=args.insights_exe,
            )
        validate_common_args(args)
        result = analyze_trace(
            trace_path,
            output_dir=output_dir,
            engine_root=args.engine_root,
            insights_exe=args.insights_exe,
            project=args.project,
            region=args.region,
            event_filters=args.event,
            queue_filters=args.queue,
            top=args.top,
            sort_mode=args.sort,
            timeout_s=args.insights_timeout,
        )
        print(json.dumps(result, indent=2))
        return 0
    except Exception as exc:
        result = write_error_result(
            output_dir,
            trace_path=trace_path,
            project=args.project,
            error=exc,
            commands=[],
            lifecycle_text="",
        )
        print(json.dumps(result, indent=2))
        return 1


def cmd_capture(args: argparse.Namespace) -> int:
    artifact_dir = (
        Path(args.output_dir)
        if args.output_dir
        else artifact_default_dir(args.project)
    ).resolve()
    trace_path = artifact_dir / "capture.utrace"
    region = args.region or generated_region_name()
    commands: list[str] = []
    lifecycle_parts: list[str] = []
    lifecycle_text = ""
    diagnostics: dict[str, Any] = {"warnings": []}
    try:
        validate_common_args(args)
        if args.warmup_seconds < 0:
            raise ValueError("--warmup-seconds cannot be negative")
        if args.duration_seconds <= 0:
            raise ValueError("--duration-seconds must be greater than zero")
        if args.wait <= 0:
            raise ValueError("--wait must be greater than zero")
        region = require_safe_region_name(region)
        channels = capture_channels(args.trace_preset, args.trace_channel)
        setup_commands = list(args.console_command)
        base = f"http://{args.rc_host}:{args.rc_port}"
        capture, diagnostics, commands, lifecycle_text = capture_trace(
            project=args.project,
            map_path=args.map,
            base=base,
            artifact_dir=artifact_dir,
            trace_path=trace_path,
            region=region,
            channels=channels,
            warmup_s=args.warmup_seconds,
            duration_s=args.duration_seconds,
            setup_commands=setup_commands,
            screenshot=not args.no_screenshot,
            viewpos=not args.no_viewpos,
            wait_s=args.wait,
            override_frame_limits=not args.preserve_frame_limits,
            commands_out=commands,
            lifecycle_out=lifecycle_parts,
            diagnostics_out=diagnostics,
        )
        if args.capture_only:
            commands_path, lifecycle_path = write_capture_sidecars(
                artifact_dir,
                commands,
                lifecycle_text,
            )
            result = {
                "schema_version": SCHEMA_VERSION,
                "status": "ok",
                "mode": "utrace-capture-only",
                "artifact_dir": str(artifact_dir.resolve()),
                "trace_path": str(trace_path.resolve()),
                "capture": capture,
                "artifacts": {
                    "trace": str(trace_path.resolve()),
                    "result_json": str(artifact_dir / "result.json"),
                    "summary_markdown": str(artifact_dir / "summary.md"),
                    "commands_sent": str(commands_path),
                    "trace_lifecycle_log": str(lifecycle_path),
                },
                "diagnostics": diagnostics,
            }
            (artifact_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            (artifact_dir / "summary.md").write_text(
                f"# UTrace GPU Capture\n\n- Status: `ok`\n- Trace: `{trace_path.resolve()}`\n",
                encoding="utf-8",
            )
        else:
            result = analyze_trace(
                trace_path,
                output_dir=artifact_dir,
                engine_root=args.engine_root,
                insights_exe=args.insights_exe,
                project=args.project,
                region=region,
                event_filters=args.event,
                queue_filters=args.queue,
                top=args.top,
                sort_mode=args.sort,
                timeout_s=args.insights_timeout,
                commands_sent=commands,
                lifecycle_text=lifecycle_text,
                capture=capture,
                capture_diagnostics=diagnostics,
            )
        print(json.dumps(result, indent=2))
        return 0
    except Exception as exc:
        lifecycle_text = lifecycle_text or "\n".join(lifecycle_parts)
        result = write_error_result(
            artifact_dir,
            trace_path=trace_path,
            project=args.project,
            error=exc,
            commands=commands,
            lifecycle_text=lifecycle_text,
            diagnostics=diagnostics,
        )
        print(json.dumps(result, indent=2))
        return 1


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "capture":
        return cmd_capture(args)
    return cmd_analyze(args)


if __name__ == "__main__":
    raise SystemExit(main())
