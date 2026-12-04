#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise Skill Finder's registered Claude commands on Unix and native Windows."""

import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from fnmatch import fnmatchcase
from pathlib import Path


PLUGIN = Path(__file__).resolve().parents[3] / "plugins" / "nvidia-skills"
CUDF = "accelerated-computing-cudf"
EVENTS = {
    "SessionStart": {"source": "startup"},
    "UserPromptSubmit": {
        "prompt": "Speed up my pandas groupby and merge on a 20 GB parquet dataset using the GPU with cuDF"},
    "PreToolUse": {"tool_name": "Write", "tool_input": {"file_path": "etl.py", "content": "import pandas as pd"}},
}


class ClaudeHooksTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="Skill Finder hooks ")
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
        if event == "PreToolUse":
            self.assertEqual(hook.get("onFailure"), "continue")
        return hook

    def invoke_hook(self, event):
        hook = self.registered_hook(event)
        payload = dict(EVENTS[event], hook_event_name=event, session_id="hook-test", cwd=str(self.work))
        if os.name == "nt":
            # Claude rewrites plugin placeholders and runs native PowerShell with a process-scoped Bypass.
            shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
            command = hook["command"].replace("${CLAUDE_PLUGIN_ROOT}", "${env:CLAUDE_PLUGIN_ROOT}")
            encoded = base64.b64encode(command.encode("utf-16-le")).decode("ascii")
            argv = [str(shell), "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-EncodedCommand", encoded]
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
        scripts = set(self.plugin.glob("scripts/claude-hook.*"))
        hooks = (hook for groups in self.hooks.values() for group in groups for hook in group["hooks"])
        for hook in hooks:
            scripts.add(self.registered_script(hook))
            for argument in hook.get("args", []):
                self.assertRegex(argument, r"^(?:\$\{CLAUDE_PLUGIN_ROOT\}/)?[\w./-]+\Z")
        for path in scripts:
            self.assertNotIn(b"\r\n", path.read_bytes(), path.name)
            attributes = path.parent / ".gitattributes"
            if attributes.is_file():
                for line in attributes.read_text(encoding="utf-8").splitlines():
                    fields = line.split()
                    if fields and fnmatchcase(path.name, fields[0]):
                        self.assertNotIn("eol=crlf", fields[1:], path.name)

    def test_missing_registered_script_keeps_guard_nonblocking(self):
        self.registered_script(self.registered_hook("PreToolUse")).unlink()
        run = self.invoke_hook("PreToolUse")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn(run.stdout.strip(), (b"", b"{}"))

    def test_real_launcher_runs_all_registered_hooks(self):
        self.install_interpreter()
        self.assertEqual(self.run_hook("SessionStart"), {
            "hookSpecificOutput": {"hookEventName": "SessionStart", "reloadSkills": True}})
        session = self.data / "sessions/hook-test"
        probe_path = session / "gpu-probe.json"
        probe = json.loads(probe_path.read_text(encoding="utf-8"))
        self.assertIn(probe["status"], ("present", "absent", "unknown"))
        prompt = self.run_hook("UserPromptSubmit")["hookSpecificOutput"]
        self.assertEqual(prompt["hookEventName"], "UserPromptSubmit")
        self.assertIn("\n1. " + CUDF + ":", prompt["additionalContext"])
        self.assertEqual(json.loads((session / "suggested.json").read_text(encoding="utf-8"))["notes"][0][0], CUDF)
        guard = self.run_hook("PreToolUse")["hookSpecificOutput"]
        self.assertEqual(guard["hookEventName"], "PreToolUse")
        self.assertIn("cudf.pandas", guard["additionalContext"])

        # The same Write must still receive a structured denial when all guard conditions hold.
        probe.update(status="present", present=True, gpu={"name": "test GPU"}, summary="local GPU: test GPU")
        probe_path.write_text(json.dumps(probe), encoding="utf-8")
        self.env["CLAUDE_PLUGIN_OPTION_GPU_GUARD_MODE"] = "refuse"
        guard = self.run_hook("PreToolUse")["hookSpecificOutput"]
        self.assertEqual(guard["permissionDecision"], "deny")
        self.assertIn("cudf.pandas", guard["permissionDecisionReason"])

    def test_launcher_failures_allow_the_tool(self):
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
                self.assertEqual(self.run_hook("PreToolUse"), {})

    def test_unreadable_launcher_allows_the_tool(self):
        self.install_interpreter()
        if os.name == "nt":
            icacls = str(Path(os.environ["SystemRoot"]) / "System32/icacls.exe")
            subprocess.run([icacls, str(self.launch), "/deny", "*S-1-1-0:R"], capture_output=True, check=True)
            self.addCleanup(subprocess.run, [icacls, str(self.launch), "/remove:d", "*S-1-1-0"],
                            capture_output=True, check=True)
        else:
            self.launch.chmod(0)
            self.addCleanup(self.launch.chmod, 0o600)
            if os.access(self.launch, os.R_OK):
                self.skipTest("this account can read mode-000 files")
        with self.assertRaises(PermissionError):
            self.launch.read_bytes()
        self.assertEqual(self.run_hook("PreToolUse"), {})

    def test_no_interpreter_returns_empty_responses(self):
        for event in EVENTS:
            with self.subTest(event=event):
                self.assertEqual(self.run_hook(event), {})
        self.assertFalse(self.data.exists())


if __name__ == "__main__":
    unittest.main()
