# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import csv
import importlib.util
import io
import json
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock


SCRIPT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_DIR))


def load_module(filename: str, name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPT_DIR / filename)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load {filename}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


utrace = load_module("utrace_gpu.py", "utrace_gpu_tests")


FIELDNAMES = [
    "ThreadId",
    "ThreadName",
    "TimerId",
    "TimerName",
    "StartTime",
    "EndTime",
    "Duration",
    "Depth",
]


def row(thread: str, name: str, start: float, end: float, depth: int, timer: int = 1):
    return {
        "ThreadId": "1",
        "ThreadName": thread,
        "TimerId": str(timer),
        "TimerName": name,
        "StartTime": str(start),
        "EndTime": str(end),
        "Duration": str(end - start),
        "Depth": str(depth),
    }


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


class CsvAndAggregationTests(unittest.TestCase):
    def test_legacy_and_modern_queues_frames_and_exclusive_time(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "events.csv"
            write_csv(
                path,
                [
                    row("GPU1", "Frame", 1.0, 1.1, 0),
                    row("GPU1", "Lighting", 1.01, 1.05, 1),
                    row("GPU1", "Post", 1.05, 1.08, 1),
                    row("GPU0-AsyncCompute0", "Async", 1.02, 1.06, 0),
                    row("Game Frames", "Game Frame 10", 1.0, 1.04, 1, 10),
                    row("Rendering Frames", "Rendering Frame 10", 1.0, 1.05, 1, 10),
                ],
            )
            events, frames = utrace.parse_insights_csv(path)

        self.assertEqual({event.queue for event in events}, {"GPU1", "GPU0-AsyncCompute0"})
        self.assertEqual({frame.kind for frame in frames}, {"game", "rendering"})
        warnings = utrace.calculate_exclusive(events)
        self.assertEqual(warnings, [])
        frame_event = next(event for event in events if event.name == "Frame")
        self.assertAlmostEqual(frame_event.inclusive_s, 0.1)
        self.assertAlmostEqual(frame_event.exclusive_s, 0.03)

    def test_duplicate_names_statistics_percentile_filters_and_queue_isolation(self):
        events = [
            utrace.TimingEvent("GPU0-Graphics0", "Pass", 0.0, 0.001, 0),
            utrace.TimingEvent("GPU0-Graphics0", "Pass", 0.01, 0.012, 0),
            utrace.TimingEvent("GPU0-Graphics0", "Pass", 0.02, 0.024, 0),
            utrace.TimingEvent("GPU0-AsyncCompute0", "Pass", 0.0, 0.010, 0),
            utrace.TimingEvent("GPU0-Graphics0", "Other", 0.0, 0.100, 0),
        ]
        utrace.calculate_exclusive(events)
        queues, top_exclusive, top_inclusive, selected = utrace.aggregate_events(
            events,
            rendering_frames=2,
            event_filters=["pass"],
            queue_filters=["*Graphics*"],
            top=20,
            sort_mode="exclusive-p95",
        )
        self.assertEqual(selected, 3)
        graphics = next(queue for queue in queues if queue["name"] == "GPU0-Graphics0")
        aggregate = graphics["events"][0]
        self.assertEqual(aggregate["count"], 3)
        self.assertEqual(aggregate["exclusive_ms"]["total"], 7.0)
        self.assertEqual(aggregate["exclusive_ms"]["min"], 1.0)
        self.assertAlmostEqual(aggregate["exclusive_ms"]["mean"], 7.0 / 3.0, places=6)
        self.assertEqual(aggregate["exclusive_ms"]["median"], 2.0)
        self.assertEqual(aggregate["exclusive_ms"]["p95"], 4.0)
        self.assertEqual(aggregate["exclusive_ms"]["max"], 4.0)
        self.assertEqual(aggregate["exclusive_ms"]["per_rendering_frame"], 3.5)
        self.assertEqual(aggregate["occurrences_per_rendering_frame"], 1.5)
        self.assertEqual(top_exclusive[0]["queue"], "GPU0-Graphics0")
        self.assertEqual(top_inclusive[0]["queue"], "GPU0-Graphics0")
        async_queue = next(queue for queue in queues if queue["name"] == "GPU0-AsyncCompute0")
        self.assertEqual(async_queue["selected_event_count"], 0)

    def test_malformed_depth_warns_and_does_not_make_negative_exclusive(self):
        events = [
            utrace.TimingEvent("GPU1", "Root", 0.0, 1.0, 0),
            utrace.TimingEvent("GPU1", "DepthJump", 0.1, 0.2, 3),
        ]
        warnings = utrace.calculate_exclusive(events)
        self.assertTrue(any("depth jump" in warning for warning in warnings))
        self.assertGreaterEqual(events[0].exclusive_s, 0.0)
        self.assertGreaterEqual(events[1].exclusive_s, 0.0)

    def test_frame_summary_excludes_boundary_frames_and_reports_drift(self):
        frames = [
            utrace.FrameEvent("rendering", "boundary", 0.9, 1.01),
            utrace.FrameEvent("rendering", "first", 1.01, 1.02),
            utrace.FrameEvent("rendering", "last", 1.02, 1.04),
            utrace.FrameEvent("game", "game", 1.0, 1.02),
        ]
        summary, warnings = utrace.frame_summary(frames, (1.0, 1.04))
        self.assertEqual(summary["rendering"]["complete_count"], 2)
        self.assertAlmostEqual(summary["rendering"]["endpoint_drift_percent"], 100.0)
        self.assertEqual(summary["game"]["complete_count"], 1)
        self.assertEqual(warnings, [])

    def test_missing_frame_tracks_is_graceful(self):
        summary, warnings = utrace.frame_summary([], (1.0, 2.0))
        self.assertIsNone(summary["rendering"]["complete_count"])
        self.assertEqual(len(warnings), 2)

    def test_malformed_csv_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.csv"
            path.write_text("ThreadName,TimerName\nGPU1,Pass\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "missing columns"):
                utrace.parse_insights_csv(path)


class CommandAndArtifactTests(unittest.TestCase):
    def test_response_command_quotes_paths_and_exact_region(self):
        path = Path("C:/Capture Dir/timing-events-{region}.csv")
        command = utrace.build_export_command(path, "Measure Region")
        self.assertIn('"C:/Capture Dir/timing-events-{region}.csv"', command)
        self.assertNotIn("C:\\Capture", command)
        self.assertIn('-threads="GPU*,Game Frames,Rendering Frames"', command)
        self.assertIn('-region="Measure Region"', command)
        with self.assertRaises(ValueError):
            utrace.build_export_command(path, "Bad*")

    def test_resolve_insights_and_report_missing_executable(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            exe = root / "Engine" / "Binaries" / "Win64" / "UnrealInsights.exe"
            exe.parent.mkdir(parents=True)
            exe.write_bytes(b"exe")
            resolved_root, resolved_exe = utrace.resolve_insights_exe(
                engine_root=str(root), insights_exe=None
            )
            self.assertEqual(resolved_root, root.resolve())
            self.assertEqual(resolved_exe, exe.resolve())
            exe.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "--insights-exe") as raised:
                utrace.resolve_insights_exe(engine_root=str(root), insights_exe=None)
            self.assertIn(str(exe), str(raised.exception))

    def test_resolve_insights_accepts_architecture_suffixed_binary(self):
        # Windows is one platform for every architecture: an arm64 build stays
        # in Binaries/Win64 and appends its architecture to the base name, as
        # UBT reports ("Output binary: ...\\Win64\\UnrealInsightsarm64.exe").
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            binaries = root / "Engine" / "Binaries" / "Win64"
            binaries.mkdir(parents=True)
            arm = binaries / "UnrealInsightsarm64.exe"
            arm.write_bytes(b"exe")
            _, resolved = utrace.resolve_insights_exe(engine_root=str(root), insights_exe=None)
            self.assertEqual(resolved, arm.resolve())

            # An x64 build alongside it is preferred, since it needs no emulation.
            x64 = binaries / "UnrealInsights.exe"
            x64.write_bytes(b"exe")
            _, resolved = utrace.resolve_insights_exe(engine_root=str(root), insights_exe=None)
            self.assertEqual(resolved, x64.resolve())

    def test_analysis_directory_uses_project_saved_for_local_and_archived_traces(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            project = root / "Game" / "Game.uproject"
            project.parent.mkdir()
            project.write_text("{}", encoding="utf-8")
            expected = project.parent / "Saved" / "GPUTraceAnalyses"

            inferred = utrace.analysis_default_dir(
                project.parent / "Saved" / "Profiles" / "capture.utrace",
                project=None,
                engine_root=None,
                insights_exe=None,
            )
            archive_trace = root / "Archive" / "capture.utrace"
            with redirect_stdout(io.StringIO()), mock.patch.object(utrace, "analyze_trace", return_value={}) as analyze:
                self.assertEqual(utrace.main(["analyze", str(archive_trace), "--project", str(project)]), 0)
                explicit = analyze.call_args.kwargs["output_dir"]
                self.assertEqual(analyze.call_args.kwargs["project"], str(project))

            self.assertEqual(inferred.parent, expected)
            self.assertEqual(explicit.parent, expected)
            self.assertNotEqual(inferred, explicit)

    def test_analysis_directory_uses_engine_saved_when_no_project_is_known(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            checkout = root / "UnrealEngine"
            engine = checkout / "Engine"
            version = engine / "Build" / "Build.version"
            version.parent.mkdir(parents=True)
            version.write_text('{"MajorVersion": 5}', encoding="utf-8")
            insights = engine / "Binaries" / "Win64" / "UnrealInsightsarm64.exe"
            insights.parent.mkdir(parents=True)
            insights.touch()
            archive_trace = root / "Archive" / "capture.utrace"

            for trace, explicit_root, exe in (
                (engine / "Saved" / "capture.utrace", None, None),
                (archive_trace, str(checkout), None),
                (archive_trace, None, str(insights)),
            ):
                with self.subTest(trace=trace, explicit_root=explicit_root, executable=exe):
                    output = utrace.analysis_default_dir(
                        trace, project=None, engine_root=explicit_root, insights_exe=exe,
                    )
                    self.assertEqual(output.parent, engine / "Saved" / "GPUTraceAnalyses")

            (version.parent / "InstalledBuild.txt").touch()
            with self.assertRaisesRegex(ValueError, "--output-dir"):
                utrace.analysis_default_dir(
                    engine / "Saved" / "capture.utrace",
                    project=None,
                    engine_root=str(checkout),
                    insights_exe=str(insights),
                )

    def test_standalone_trace_requires_an_explicit_destination(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            trace = root / "capture.utrace"
            trace.write_bytes(b"trace")
            insights = root / "UnrealInsights.exe"
            insights.touch()
            output = io.StringIO()
            args = ["analyze", str(trace), "--insights-exe", str(insights)]

            with redirect_stdout(output), mock.patch.object(utrace, "analyze_trace") as analyze:
                self.assertEqual(utrace.main(args), 1)
                analyze.assert_not_called()
            result = json.loads(output.getvalue())
            self.assertIsNone(result["artifact_dir"])
            self.assertIn("--output-dir", result["diagnostics"]["warnings"][0])
            self.assertEqual(set(root.iterdir()), {trace, insights})

            destination = root / "Results"
            with redirect_stdout(io.StringIO()), mock.patch.object(utrace, "analyze_trace", return_value={}) as analyze:
                self.assertEqual(utrace.main([*args, "--output-dir", str(destination)]), 0)
                self.assertEqual(analyze.call_args.kwargs["output_dir"], destination)

    def test_analyze_writes_json_markdown_and_sidecars(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            trace = root / "capture.utrace"
            trace.write_bytes(b"trace")
            output = root / "analysis"
            output.mkdir()
            csv_path = output / "timing-events-Measure.csv"
            write_csv(
                csv_path,
                [
                    row("GPU0-Graphics0", "Frame", 1.0, 1.1, 0),
                    row("GPU0-Graphics0", "Pass", 1.01, 1.02, 1),
                    row("Rendering Frames", "Rendering Frame 1", 1.0, 1.05, 1),
                    row("Game Frames", "Game Frame 1", 1.0, 1.04, 1),
                ],
            )
            log_path = output / "insights.log"
            log_text = (
                "Exporting timing statistics for region 'Measure' [1.000000 .. 1.100000]\n"
                "Exported 4 timing events to file in 0.01s\n"
            )
            log_path.write_text(log_text, encoding="utf-8")
            rsp = output / "insights-command.rsp"
            rsp.write_text("command\n", encoding="utf-8")
            fake_exe = root / "UnrealInsights.exe"
            fake_exe.write_bytes(b"exe")
            with (
                mock.patch.object(utrace, "ensure_finalized_trace", return_value=5),
                mock.patch.object(
                    utrace,
                    "resolve_insights_exe",
                    return_value=(root, fake_exe),
                ),
                mock.patch.object(
                    utrace,
                    "run_insights_export",
                    return_value=(csv_path, log_path, rsp, ["Insights"], log_text),
                ),
            ):
                result = utrace.analyze_trace(
                    trace,
                    output_dir=output,
                    engine_root=str(root),
                    insights_exe=None,
                    project=None,
                    region="Measure",
                    event_filters=[],
                    queue_filters=[],
                    top=20,
                    sort_mode="exclusive-total",
                    timeout_s=30,
                )
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["schema_version"], 1)
            self.assertEqual(result["measurement"]["frames"]["rendering"]["complete_count"], 1)
            self.assertTrue((output / "result.json").is_file())
            self.assertTrue((output / "summary.md").is_file())
            self.assertTrue((output / "commands-sent.txt").is_file())
            loaded = json.loads((output / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(loaded["top_exclusive"][0]["name"], "Frame")


class CaptureLifecycleTests(unittest.TestCase):
    def capture_kwargs(self, root: Path) -> dict:
        return {
            "project": str(root / "Game.uproject"),
            "map_path": "/Game/Map",
            "base": "http://127.0.0.1:30010",
            "artifact_dir": root / "artifacts",
            "trace_path": root / "artifacts" / "capture.utrace",
            "region": "Measure",
            "channels": list(utrace.MINIMAL_CHANNELS),
            "warmup_s": 0,
            "duration_s": 5,
            "setup_commands": [],
            "screenshot": False,
            "viewpos": False,
            "wait_s": 10,
        }

    def match(self, pattern: re.Pattern[str], text: str):
        found = pattern.search(text)
        self.assertIsNotNone(found)
        return found

    def status_text(self, connection: str) -> str:
        return f"Connection: {connection}\nEnabled channels: Gpu, Frame, Cpu, Log\n"

    def test_active_external_trace_is_refused_and_never_stopped(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sent: list[str] = []
            active = self.status_text("Tracing to 'external.utrace', session x trace y")
            with (
                mock.patch.object(utrace, "wait_remote_control"),
                mock.patch.object(utrace, "snapshot_log_sizes", return_value={}),
                mock.patch.object(utrace, "execute_console_command", side_effect=lambda _base, cmd: sent.append(cmd)),
                mock.patch.object(
                    utrace,
                    "wait_for_log_match",
                    return_value=(root / "Game.log", active, self.match(utrace.TRACE_STATUS_RE, active)),
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "already owns a trace"):
                    utrace.capture_trace(**self.capture_kwargs(root))
            self.assertEqual(sent, ["Trace.Status"])
            self.assertNotIn("Trace.Stop", sent)

    def test_owned_trace_closes_region_and_stops_after_capture_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sent: list[str] = []
            status = self.status_text("Not tracing")
            start = f'Trace started (writing to file "{root / "artifacts" / "capture.utrace"}").'
            stop = "Tracing stopped."
            matches = [
                (root / "Game.log", status, self.match(utrace.TRACE_STATUS_RE, status)),
                (root / "Game.log", start, self.match(utrace.TRACE_START_RE, start)),
                (root / "Game.log", stop, self.match(utrace.TRACE_STOP_RE, stop)),
            ]

            def fail_measurement(seconds: float):
                if seconds == 5:
                    raise RuntimeError("measurement failure")

            with (
                mock.patch.object(utrace, "wait_remote_control"),
                mock.patch.object(utrace, "snapshot_log_sizes", return_value={}),
                mock.patch.object(utrace, "execute_console_command", side_effect=lambda _base, cmd: sent.append(cmd)),
                mock.patch.object(utrace, "wait_for_log_match", side_effect=matches),
                mock.patch.object(utrace.time, "sleep", side_effect=fail_measurement),
                mock.patch.object(utrace, "run_gpu_clock", return_value={"ok": True}),
            ):
                with self.assertRaisesRegex(RuntimeError, "measurement failure"):
                    utrace.capture_trace(**self.capture_kwargs(root))
            self.assertIn("Trace.RegionBegin Measure", sent)
            self.assertIn("Trace.RegionEnd Measure", sent)
            self.assertIn("Trace.Stop", sent)
            self.assertEqual(sent[-2:], ["Trace.Disable", "Trace.Enable Gpu,Frame,Cpu,Log"])

    def test_frame_limits_restore_after_trace_stop_even_on_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            sent: list[str] = []
            status = self.status_text("Not tracing")
            start = f'Trace started (writing to file "{root / "artifacts" / "capture.utrace"}").'
            stop = "Tracing stopped."
            matches = [
                (root / "Game.log", status, self.match(utrace.TRACE_STATUS_RE, status)),
                (root / "Game.log", start, self.match(utrace.TRACE_START_RE, start)),
                (root / "Game.log", stop, self.match(utrace.TRACE_STOP_RE, stop)),
            ]

            def fake_disable(send, _log_dir, _timeout, diagnostics, saved):
                for name, prior in (("r.VSync", "1"), ("t.MaxFPS", "60")):
                    send(f"{name} 0")
                    saved.append((name, prior))
                    diagnostics.setdefault("frame_limits", {})[name] = {"prior": prior, "restored": False}

            def fail_measurement(seconds: float):
                if seconds == 5:
                    raise RuntimeError("measurement failure")

            diagnostics: dict = {"warnings": []}
            kwargs = self.capture_kwargs(root)
            kwargs["setup_commands"] = ["r.Custom 1"]
            with (
                mock.patch.object(utrace, "wait_remote_control"),
                mock.patch.object(utrace, "snapshot_log_sizes", return_value={}),
                mock.patch.object(utrace, "execute_console_command", side_effect=lambda _base, cmd: sent.append(cmd)),
                mock.patch.object(utrace, "wait_for_log_match", side_effect=matches),
                mock.patch.object(utrace, "disable_frame_limits", side_effect=fake_disable),
                mock.patch.object(utrace.time, "sleep", side_effect=fail_measurement),
                mock.patch.object(utrace, "run_gpu_clock", return_value={"ok": True}),
            ):
                with self.assertRaisesRegex(RuntimeError, "measurement failure"):
                    utrace.capture_trace(
                        **kwargs, override_frame_limits=True, diagnostics_out=diagnostics
                    )
            self.assertEqual(sent[:5], ["Trace.Status", "Trace.Disable", "r.VSync 0", "t.MaxFPS 0", "r.Custom 1"])
            self.assertEqual(
                sent[-5:],
                ["Trace.Stop", "Trace.Disable", "Trace.Enable Gpu,Frame,Cpu,Log", "r.VSync 1", "t.MaxFPS 60"],
            )
            self.assertTrue(diagnostics["frame_limits"]["r.VSync"]["restored"])
            self.assertTrue(diagnostics["frame_limits"]["t.MaxFPS"]["restored"])

    def test_enabled_channel_parser_preserves_order_and_deduplicates(self):
        status = "Connection: Not tracing\nEnabled channels: Gpu, Frame, GPU, Log,\n"
        self.assertEqual(utrace.parse_enabled_channels(status), ["Gpu", "Frame", "Log"])
        self.assertEqual(utrace.parse_enabled_channels("Enabled channels: <none>\n"), [])
        wrapped = (
            "Enabled channels: Gpu, Frame, Bookmark,\n"
            "    Screenshot, Region, Cpu, Log\n"
            "LogConsoleResponse: Available channels: Task\n"
        )
        self.assertEqual(
            utrace.parse_enabled_channels(wrapped),
            ["Gpu", "Frame", "Bookmark", "Screenshot", "Region", "Cpu", "Log"],
        )

    def test_file_stability_requires_nonempty_stable_size(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "capture.utrace"
            path.write_bytes(b"complete")
            with mock.patch.object(utrace.time, "sleep"):
                size = utrace.ensure_finalized_trace(path, timeout_s=1, poll_s=0, stable_polls=2)
            self.assertEqual(size, 8)


class CliDefaultsTests(unittest.TestCase):
    def test_capture_defaults_are_thirty_second_warmup_and_measurement(self):
        args = utrace.build_parser().parse_args(["capture", "--project", "Game.uproject"])
        self.assertEqual(args.warmup_seconds, 30.0)
        self.assertEqual(args.duration_seconds, 30.0)
        self.assertEqual(args.trace_preset, "minimal")
        self.assertEqual(args.top, 20)

    def test_capture_cli_requests_frame_limit_override_unless_preserved(self):
        for extra, expected in (([], True), (["--preserve-frame-limits"], False)):
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as temp:
                with (
                    mock.patch.object(utrace, "capture_trace", side_effect=RuntimeError("stop")) as capture,
                    redirect_stdout(io.StringIO()),
                ):
                    code = utrace.main(
                        [
                            "capture",
                            "--project", str(Path(temp) / "Game.uproject"),
                            "--output-dir", str(Path(temp) / "out"),
                            "--console-command", "r.Custom 1",
                            *extra,
                        ]
                    )
                self.assertEqual(code, 1)
                kwargs = capture.call_args.kwargs
                self.assertIs(kwargs["override_frame_limits"], expected)
                self.assertEqual(kwargs["setup_commands"], ["r.Custom 1"])

    def test_capture_only_cli_emits_json_on_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "out"
            stream = io.StringIO()
            with redirect_stdout(stream):
                code = utrace.main(
                    [
                        "capture",
                        "--project",
                        str(Path(temp) / "Game.uproject"),
                        "--output-dir",
                        str(output),
                        "--capture-only",
                        "--duration-seconds",
                        "1",
                        "--wait",
                        "0.01",
                    ]
                )
            self.assertEqual(code, 1)
            payload = json.loads(stream.getvalue())
            self.assertEqual(payload["status"], "error")
            self.assertTrue((output / "result.json").is_file())


if __name__ == "__main__":
    unittest.main()
