# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import importlib.util
import io
import json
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


profilegpu = load_module("profilegpu_log.py", "profilegpu_log_tests")
import ue_profile_common  # noqa: E402  (resolved through SCRIPT_DIR above)


PROFILE_LOG = """\
[2026.08.13]LogRHI: Display: GPU Profile for Frame 42 - Graphics 0 - GPU 0
[2026.08.13]LogRHI: Display: | 1.000 ms | 50.0% | 2.000 ms | Frame
[2026.08.13]LogRHI: Display: | 0.500 ms | 25.0% | 0.500 ms |    Lighting
[2026.08.13]LogRHI: Display:
[2026.08.13]LogRHI: Display: GPU Profile for Frame 42 - AsyncCompute 0 - GPU 0
[2026.08.13]LogRHI: Display: | 0.250 ms | 10.0% | 0.250 ms | AsyncWork
"""


class ProfileGpuRegressionTests(unittest.TestCase):
    def test_existing_log_parser_and_result_shape(self):
        blocks = profilegpu.parse_log(PROFILE_LOG)
        self.assertEqual(len(blocks), 2)
        self.assertEqual(blocks[0].queue, "Graphics")
        self.assertEqual(blocks[0].frame, 42)
        self.assertEqual(blocks[0].rows[1].name, "Lighting")
        result = profilegpu.build_result(Path("Game.log"), blocks, top=20)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["profile"]["top_exclusive"][0]["name"], "Frame")
        self.assertIn("warnings", result["diagnostics"])

    def test_parse_cli_emits_canonical_json(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "Game.log"
            log.write_text(PROFILE_LOG, encoding="utf-8")
            output = io.StringIO()
            with redirect_stdout(output):
                code = profilegpu.main(["parse", str(log), "--json"])
            self.assertEqual(code, 0)
            result = json.loads(output.getvalue())
            self.assertEqual(result["log_path"], str(log))
            self.assertEqual(len(result["profile"]["blocks"]), 2)

    def test_cli_requires_a_subcommand_and_advertises_capture(self):
        # The legacy positional form meant `--help` described only the parse
        # path, hiding `capture` -- the subcommand the skill is built around.
        output = io.StringIO()
        with redirect_stdout(output):
            with self.assertRaises(SystemExit):
                profilegpu.main(["--help"])
        text = output.getvalue()
        self.assertIn("capture", text)
        self.assertIn("parse", text)
        with self.assertRaises(SystemExit):
            profilegpu.main(["Game.log"])


class FakeSession:
    """Answers console commands the way UE writes them to the project log."""

    def __init__(self, log_path: Path, cvars: dict[str, str], *, silent_cvars=(), emit_profile=True):
        self.log_path = log_path
        self.cvars = dict(cvars)
        self.silent_cvars = set(silent_cvars)
        self.emit_profile = emit_profile
        self.sent: list[str] = []
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("[2026.10.13-12.00.00:000][  0]LogInit: Display: started\n", encoding="utf-8")

    def write(self, text: str) -> None:
        with self.log_path.open("a", encoding="utf-8") as handle:
            for line in text.splitlines():
                handle.write(f"[2026.10.13-12.00.01:000][  1]{line}\n")

    def __call__(self, _base: str, command: str) -> None:
        self.sent.append(command)
        name, _, value = command.partition(" ")
        if name in self.cvars:
            if value:
                self.cvars[name] = value.strip('"')
                self.write(f'{name} = "{self.cvars[name]}"')
            elif name not in self.silent_cvars:
                self.write(f'{name} = "{self.cvars[name]}"      LastSetBy: Scalability')
        elif command == "ProfileGPU" and self.emit_profile:
            self.write(PROFILE_LOG)


class CaptureFrameLimitTests(unittest.TestCase):
    PROFILE_COMMANDS = [
        "r.ProfileGPU.ThresholdPercent 0",
        "r.ProfileGPU.ShowLeafEvents 1",
        "r.ProfileGPU.UnicodeOutput 0",
        "ProfileGPU",
    ]

    def run_capture(self, root: Path, session: FakeSession, wait: str = "5") -> tuple[int, dict]:
        stream = io.StringIO()
        with (
            mock.patch.object(profilegpu, "execute_console_command", side_effect=session),
            mock.patch.object(profilegpu, "wait_remote_control"),
            mock.patch.object(profilegpu, "run_gpu_clock", return_value={"ok": True}),
            redirect_stdout(stream),
        ):
            code = profilegpu.main(
                [
                    "capture",
                    "--project", str(root / "Game.uproject"),
                    "--map", "/Game/Map",
                    "--output-dir", str(root / "out"),
                    "--wait", wait,
                    "--no-viewpos",
                ]
            )
        return code, json.loads(stream.getvalue())

    def test_capture_restores_prior_vsync_and_frame_cap(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            session = FakeSession(
                root / "Saved" / "Logs" / "Game.log",
                {"r.VSync": "1", "t.MaxFPS": "60.000000"},
            )
            code, result = self.run_capture(root, session)
            commands_file = (root / "out" / "commands-sent.txt").read_text(encoding="utf-8")

        self.assertEqual(code, 0)
        self.assertEqual(
            session.sent,
            ["r.VSync", "r.VSync 0", "t.MaxFPS", "t.MaxFPS 0", *self.PROFILE_COMMANDS,
             "r.VSync 1", "t.MaxFPS 60.000000"],
        )
        self.assertEqual(session.cvars, {"r.VSync": "1", "t.MaxFPS": "60.000000"})
        limits = result["diagnostics"]["frame_limits"]
        self.assertEqual(limits["r.VSync"], {"prior": "1", "prior_set_by": "Scalability", "restored": True})
        self.assertTrue(limits["t.MaxFPS"]["restored"])
        self.assertEqual(result["commands_sent"], session.sent)
        self.assertEqual(commands_file.split(), " ".join(session.sent).split())

    def test_failed_capture_still_restores_frame_limits(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            session = FakeSession(
                root / "Saved" / "Logs" / "Game.log",
                {"r.VSync": "1", "t.MaxFPS": "30"},
                emit_profile=False,
            )
            code, result = self.run_capture(root, session, wait="1")

        self.assertEqual(code, 1)
        self.assertEqual(result["status"], "error")
        self.assertEqual(session.sent[-2:], ["r.VSync 1", "t.MaxFPS 30"])
        self.assertEqual(session.cvars, {"r.VSync": "1", "t.MaxFPS": "30"})
        self.assertEqual(result["commands_sent"], session.sent)

    def test_unreadable_prior_value_is_overridden_but_not_restored(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            session = FakeSession(
                root / "Saved" / "Logs" / "Game.log",
                {"r.VSync": "1", "t.MaxFPS": "60"},
                silent_cvars={"t.MaxFPS"},
            )
            code, result = self.run_capture(root, session, wait="1")

        self.assertEqual(code, 0)
        self.assertEqual(session.cvars, {"r.VSync": "1", "t.MaxFPS": "0"})
        self.assertNotIn("t.MaxFPS 60", session.sent)
        self.assertIsNone(result["diagnostics"]["frame_limits"]["t.MaxFPS"]["prior"])
        self.assertTrue(any("t.MaxFPS" in warning for warning in result["diagnostics"]["warnings"]))

    def test_cvar_state_pattern_ignores_set_echo_and_longer_names(self):
        pattern = ue_profile_common.cvar_state_pattern("r.VSync")
        self.assertIsNone(pattern.search('[0][1]r.VSync = "0"\n'))
        self.assertIsNone(pattern.search('[0][1]r.VSyncEditor = "1"      LastSetBy: Constructor\n'))
        self.assertIsNone(pattern.search('[0][1]xr.VSync = "1"      LastSetBy: Constructor\n'))
        match = pattern.search('[2026.10.13][  1]r.VSync = "1"      LastSetBy: Scalability\n')
        self.assertEqual((match.group("value"), match.group("set_by")), ("1", "Scalability"))


if __name__ == "__main__":
    unittest.main()
