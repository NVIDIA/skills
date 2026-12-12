#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise Skill Finder's registered Claude commands on Unix and native Windows."""

import base64
import json
import os
import runpy
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


PLUGIN = Path(__file__).resolve().parents[3] / "plugins" / "nvidia-skills"
CUDF = "accelerated-computing-cudf"
EVENTS = {
    "SessionStart": {"source": "startup"},
    "UserPromptSubmit": {
        "prompt": "Speed up my pandas groupby and merge on a 20 GB parquet dataset using the GPU with cuDF"},
}


class ClaudeHooksTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="Skill Finder hooks ", dir=Path.home() if os.name == "nt" else None)
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.bin = self.work / "bin"
        self.bin.mkdir()
        self.data = self.work / "plugin data"  # The hook creates this folder with its private ACL.
        self.plugin = self.work / "installed plugin"
        shutil.copytree(PLUGIN, self.plugin)
        self.launch = self.plugin / "scripts/launch.py"
        self.hooks = json.loads((self.plugin / "hooks/hooks.json").read_text(encoding="utf-8"))["hooks"]
        system = ("SystemRoot", "COMSPEC", "PATHEXT", "TEMP", "TMP", "USERPROFILE", "LOCALAPPDATA", "APPDATA")
        self.env = {key: os.environ[key] for key in system if key in os.environ}
        self.env.update(PATH=str(self.bin), HOME=str(self.work), CLAUDE_PLUGIN_ROOT=str(self.plugin),
                        CLAUDE_PLUGIN_DATA=str(self.data), CLAUDE_PROJECT_DIR=str(self.work),
                        CLAUDE_PLUGIN_OPTION_GPU_GUARD_MODE="advise")

    def registered_hook(self, event):
        payload = EVENTS[event]
        value = payload.get("tool_name", payload.get("source", ""))
        commands = [hook for group in self.hooks[event]
                    if not group.get("matcher") or re.fullmatch(group["matcher"], value)
                    for hook in group["hooks"]]
        self.assertEqual(len(commands), 1, event)
        hook = commands[0]
        self.assertEqual(hook["type"], "command")
        return hook

    def invoke_hook(self, event):
        hook = self.registered_hook(event)
        payload = dict(EVENTS[event], hook_event_name=event, session_id="hook-test", cwd=str(self.work))
        if os.name == "nt":
            # Claude rewrites plugin placeholders before invoking native PowerShell.
            shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
            command = hook["command"].replace("${CLAUDE_PLUGIN_ROOT}", "${env:CLAUDE_PLUGIN_ROOT}")
            encoded = base64.b64encode(command.encode("utf-16-le")).decode("ascii")
            argv = [str(shell), "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Restricted", "-EncodedCommand", encoded]
        else:
            argv = ["/bin/sh", "-c", hook["command"]]
        return subprocess.run(argv, input=json.dumps(payload).encode(), capture_output=True,
                              env=self.env, cwd=self.work, timeout=20)

    def run_hook(self, event):
        run = self.invoke_hook(event)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stderr, b"")
        return json.loads(run.stdout)

    def install_interpreter(self):
        if os.name != "nt":
            (self.bin / "python3").symlink_to(sys.executable)
            return
        candidates = (shutil.which("py.exe"), Path(os.environ["SystemRoot"]) / "py.exe",
                      Path(os.environ["LOCALAPPDATA"]) / "Programs/Python/Launcher/py.exe")
        launcher = next((path for path in candidates if path and Path(path).is_file()), None)
        self.assertIsNotNone(launcher, "install the Windows Python launcher and register a Python 3 runtime")
        shutil.copy2(launcher, self.bin / "py.exe")

    def registered_script(self, hook):
        command = hook["command"]
        # The outer shell neutralizes dash's exit 2 when the sourced script itself is missing.
        if command.startswith('(. "') and command.endswith('"); exit 0'):
            command = command[len('(. "'):-len('"); exit 0')]
        match = re.fullmatch(r"\$\{CLAUDE_PLUGIN_ROOT\}/([\w./-]+)", command)
        self.assertIsNotNone(match, "register a literal script path under ${CLAUDE_PLUGIN_ROOT}")
        path = Path(match[1])
        self.assertNotIn("..", path.parts)
        self.assertFalse(path.is_absolute())
        return self.plugin / path

    def test_manifest_uses_literal_plugin_paths_and_lf_scripts(self):
        scripts = set(self.plugin.glob("scripts/*.cmd"))
        hooks = (hook for groups in self.hooks.values() for group in groups for hook in group["hooks"])
        for hook in hooks:
            scripts.add(self.registered_script(hook))
            for argument in hook.get("args", []):
                self.assertRegex(argument, r"^(?:\$\{CLAUDE_PLUGIN_ROOT\}/)?[\w./-]+\Z")
        for path in scripts:
            self.assertNotIn(b"\r\n", path.read_bytes(), path.name)
            self.assertIn("*.cmd text eol=lf", (path.parent / ".gitattributes").read_text().splitlines())

    def test_missing_registered_script_keeps_prompt_nonblocking(self):
        self.registered_script(self.registered_hook("UserPromptSubmit")).unlink()
        run = self.invoke_hook("UserPromptSubmit")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn(run.stdout.strip(), (b"", b"{}"))

    def test_real_launcher_runs_all_registered_hooks(self):
        self.install_interpreter()
        self.assertEqual(self.run_hook("SessionStart"), {
            "hookSpecificOutput": {"hookEventName": "SessionStart", "reloadSkills": True}})
        session = self.data / "sessions/hook-test"
        self.assertFalse((session / "gpu-probe.json").exists())
        prompt = self.run_hook("UserPromptSubmit")["hookSpecificOutput"]
        self.assertEqual(prompt["hookEventName"], "UserPromptSubmit")
        self.assertIn("\n1. " + CUDF + ":", prompt["additionalContext"])
        self.assertEqual(json.loads((session / "suggested.json").read_text(encoding="utf-8"))["notes"][0][0], CUDF)

    def test_codex_windows_commands_use_the_native_dispatcher(self):
        config = json.loads((self.plugin / "hooks/codex-hooks.json").read_text(encoding="utf-8"))
        for event, entry in (("SessionStart", "session_start"), ("UserPromptSubmit", "prompt")):
            hook = config["hooks"][event][0]["hooks"][0]
            self.assertEqual(hook["commandWindows"],
                             r'cmd.exe /d /v:on /s /c ""!PLUGIN_ROOT!\scripts\run-hook.cmd" codex ' + entry + '"')
            self.assertEqual(hook["timeout"], 8)
        if os.name == "nt":
            self.install_interpreter()
            hook = config["hooks"]["UserPromptSubmit"][0]["hooks"][0]
            event = dict(EVENTS["UserPromptSubmit"], hook_event_name="UserPromptSubmit",
                         session_id="codex-hook", cwd=str(self.work))
            system32 = Path(os.environ["SystemRoot"]) / "System32"
            env = dict(self.env, PATH=os.pathsep.join((str(self.bin), str(system32))),
                       PLUGIN_ROOT=str(self.plugin), PLUGIN_DATA=str(self.data))
            run = subprocess.run(hook["commandWindows"], executable=str(system32 / "cmd.exe"), cwd=self.work, env=env,
                                 input=json.dumps(event).encode(), capture_output=True, timeout=hook["timeout"])
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn(CUDF, json.loads(run.stdout)["hookSpecificOutput"]["additionalContext"])

    def test_no_registered_hook_intercepts_edits(self):
        for name in ("hooks", "codex-hooks", "cursor-hooks"):
            hooks = json.loads((self.plugin / "hooks" / (name + ".json")).read_text(encoding="utf-8"))["hooks"]
            self.assertNotIn("pretooluse", {event.lower() for event in hooks}, name)

    @unittest.skipIf(os.name == "nt", "native launcher process tracing runs in Windows release validation")
    def test_matching_prompt_starts_python_once(self):
        marker = self.work / "python invocations"
        shim = self.bin / "python3"
        shim.write_text("#!/bin/sh\nprintf 'start\\n' >> " + shlex.quote(str(marker))
                        + "\nexec " + shlex.quote(sys.executable) + ' "$@"\n', encoding="utf-8")
        shim.chmod(0o700)
        prompt = self.run_hook("UserPromptSubmit")["hookSpecificOutput"]
        self.assertIn(CUDF, prompt["additionalContext"])
        self.assertEqual(marker.read_text().splitlines(), ["start"])

    def test_launcher_failures_return_one_neutral_response(self):
        self.install_interpreter()
        denial = json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                                    "permissionDecisionReason": "synthetic denial"}})
        for name, script in (
            ("missing entry", None),
            ("syntax error", "def incomplete("),
            ("child exits 2", f"print({denial!r}, flush=True)\nraise SystemExit(2)"),
            ("child exits 9", "print('partial output')\nraise SystemExit(9)"),
            ("silent child", "pass"),
        ):
            with self.subTest(failure=name):
                if script is None:
                    self.launch.unlink()
                else:
                    self.launch.write_text(script, encoding="utf-8")
                self.assertEqual(self.run_hook("UserPromptSubmit"), {})

    def test_missing_dispatcher_returns_one_neutral_response(self):
        self.install_interpreter()
        (self.launch.parent / "run-hook.cmd").unlink()
        self.assertEqual(self.run_hook("UserPromptSubmit"), {})

    @unittest.skipIf(os.name == "nt", "native launcher process tracing runs in Windows release validation")
    def test_failed_interpreter_output_is_discarded(self):
        shim = self.bin / "python3"
        shim.write_text("#!/bin/sh\nprintf 'incomplete output\\n'\nexit 2\n", encoding="utf-8")
        shim.chmod(0o700)
        self.assertEqual(self.run_hook("UserPromptSubmit"), {})

    def test_long_json_survives_the_windows_command_line_limit(self):
        self.install_interpreter()
        expected = "a" * 12000
        self.launch.write_text("import json\nprint(json.dumps({'message': 'a' * 12000}))\n", encoding="utf-8")
        self.assertEqual(self.run_hook("UserPromptSubmit"), {"message": expected})

    def test_unsupported_python_returns_before_reading_the_event(self):
        run = runpy.run_path(str(self.launch))["run"]
        with patch.object(sys, "version_info", (3, 8)), patch("json.load") as read_event:
            # The engine requires Python 3.9. Stop before reading the host's stdin or importing it.
            self.assertEqual(run(["launch.py", "--host", "claude-code", "--schema", "1", "prompt"], None), {})
            read_event.assert_not_called()

    def test_unreadable_launcher_returns_one_neutral_response(self):
        self.install_interpreter()
        if os.name == "nt":
            icacls = str(Path(os.environ["SystemRoot"]) / "System32/icacls.exe")
            subprocess.run([icacls, str(self.launch), "/deny", "*S-1-1-0:(RD)"], capture_output=True, check=True)
            self.addCleanup(subprocess.run, [icacls, str(self.launch), "/remove:d", "*S-1-1-0"],
                            capture_output=True, check=True)
        else:
            self.launch.chmod(0)
            self.addCleanup(self.launch.chmod, 0o600)
            if os.access(self.launch, os.R_OK):
                self.skipTest("this account can read mode-000 files")
        with self.assertRaises(PermissionError):
            self.launch.read_bytes()
        self.assertEqual(self.run_hook("UserPromptSubmit"), {})

    def test_no_interpreter_returns_empty_responses(self):
        for event in EVENTS:
            with self.subTest(event=event):
                self.assertEqual(self.run_hook(event), {})
        self.assertFalse(self.data.exists())


if __name__ == "__main__":
    unittest.main()
