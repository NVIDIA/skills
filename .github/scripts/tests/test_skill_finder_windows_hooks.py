#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run Skill Finder's registered Claude hooks with Windows PowerShell 5.1 and the Python launcher."""

import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


PLUGIN = Path(__file__).resolve().parents[3] / "plugins" / "nvidia-skills"
CUDF = "accelerated-computing-cudf"
EVENTS = {
    "SessionStart": {"source": "startup"},
    "UserPromptSubmit": {
        "prompt": "Speed up my pandas groupby and merge on a 20 GB parquet dataset using the GPU with cuDF"},
    "PreToolUse": {"tool_name": "Write", "tool_input": {"file_path": "etl.py", "content": "import pandas as pd"}},
}


@unittest.skipUnless(os.name == "nt", "requires native Windows PowerShell")
class WindowsClaudeHooksTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="Skill Finder hooks ")
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.bin = self.work / "bin"
        self.bin.mkdir()
        self.data = self.work / "plugin data"  # The hook creates this folder with its private ACL.
        plugin = self.work / "installed plugin"
        shutil.copytree(PLUGIN, plugin)
        self.hooks = json.loads((plugin / "hooks/hooks.json").read_text(encoding="utf-8"))["hooks"]
        self.shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        system = ("SystemRoot", "COMSPEC", "PATHEXT", "TEMP", "TMP", "USERPROFILE", "LOCALAPPDATA", "APPDATA")
        self.env = {key: os.environ[key] for key in system if key in os.environ}
        self.env.update(PATH=str(self.bin), CLAUDE_PLUGIN_ROOT=str(plugin), CLAUDE_PLUGIN_DATA=str(self.data),
                        CLAUDE_PROJECT_DIR=str(self.work), CLAUDE_PLUGIN_OPTION_GPU_GUARD_MODE="advise")

    def run_hook(self, event):
        payload = dict(EVENTS[event], hook_event_name=event, session_id="windows-test", cwd=str(self.work))
        value = payload.get("tool_name", payload.get("source", ""))
        commands = [hook for group in self.hooks[event]
                    if not group.get("matcher") or re.fullmatch(group["matcher"], value)
                    for hook in group["hooks"]]
        self.assertEqual(len(commands), 1, event)
        hook = commands[0]
        self.assertEqual(hook["type"], "command")
        if event == "PreToolUse":
            self.assertEqual(hook.get("onFailure"), "continue")
        # Claude rewrites its path placeholder to the PowerShell environment spelling before execution.
        command = hook["command"].replace("${CLAUDE_PLUGIN_ROOT}", "${env:CLAUDE_PLUGIN_ROOT}")
        encoded = base64.b64encode(command.encode("utf-16-le")).decode("ascii")
        run = subprocess.run([str(self.shell), "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
                             input=json.dumps(payload).encode(), capture_output=True, env=self.env,
                             cwd=self.work, timeout=20)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stderr, b"")
        return json.loads(run.stdout)

    def test_real_launcher_runs_all_registered_hooks(self):
        candidates = (shutil.which("py.exe"), Path(os.environ["SystemRoot"]) / "py.exe",
                      Path(os.environ["LOCALAPPDATA"]) / "Programs/Python/Launcher/py.exe")
        launcher = next((path for path in candidates if path and Path(path).is_file()), None)
        self.assertIsNotNone(launcher, "install the Windows Python launcher and register a Python 3 runtime")
        shutil.copy2(launcher, self.bin / "py.exe")
        self.assertEqual(self.run_hook("SessionStart"), {
            "hookSpecificOutput": {"hookEventName": "SessionStart", "reloadSkills": True}})
        session = self.data / "sessions/windows-test"
        probe = json.loads((session / "gpu-probe.json").read_text(encoding="utf-8"))
        self.assertIn(probe["status"], ("present", "absent", "unknown"))
        prompt = self.run_hook("UserPromptSubmit")["hookSpecificOutput"]
        self.assertEqual(prompt["hookEventName"], "UserPromptSubmit")
        self.assertIn("\n1. " + CUDF + ":", prompt["additionalContext"])
        self.assertEqual(json.loads((session / "suggested.json").read_text(encoding="utf-8"))["notes"][0][0], CUDF)
        guard = self.run_hook("PreToolUse")["hookSpecificOutput"]
        self.assertEqual(guard["hookEventName"], "PreToolUse")
        self.assertIn("cudf.pandas", guard["additionalContext"])

    def test_no_interpreter_returns_empty_responses(self):
        for event in EVENTS:
            with self.subTest(event=event):
                self.assertEqual(self.run_hook(event), {})
        self.assertFalse(self.data.exists())


if __name__ == "__main__":
    unittest.main()
