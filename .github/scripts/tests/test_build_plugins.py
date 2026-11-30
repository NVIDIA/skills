#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-host `hooks:`/`commands:` and `agent_plugin: false` in build-plugins.py.

Each path set for a host must land in that host's manifest only, and the
root Agent Plugins plugin.json must never carry it. A spec without these
keys must render exactly as before, which the repo's `build-plugins.sh
--check` also guards for the committed plugins.
"""

import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).resolve().parent.parent / "build-plugins.py"
_spec = importlib.util.spec_from_file_location("build_plugins", SCRIPT)
bp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bp)

BASE = {"name": "demo", "version": "1.0.0", "description": "Demo plugin."}
HOOKED = {
    **BASE,
    "hooks": {
        "claude": "./hooks/claude-hooks.json",
        "codex": "./hooks/codex-hooks.json",
        "cursor": "hooks/cursor-hooks.json",
    },
    "commands": {"claude": "./commands", "cursor": "cursor/commands"},
}


class PerHostPathsTest(unittest.TestCase):
    def test_spec_without_keys_renders_no_hooks_or_commands(self):
        for render in (
            bp.render_claude_plugin_json,
            bp.render_codex_plugin_json,
            bp.render_cursor_plugin_json,
            bp.render_agent_plugin_json,
        ):
            out = render(dict(BASE))
            self.assertNotIn("hooks", out, render.__name__)
            self.assertNotIn("commands", out, render.__name__)

    def test_each_host_gets_only_its_own_path(self):
        claude = bp.render_claude_plugin_json(HOOKED)
        codex = bp.render_codex_plugin_json(HOOKED)
        cursor = bp.render_cursor_plugin_json(HOOKED)
        self.assertEqual(claude["hooks"], "./hooks/claude-hooks.json")
        self.assertEqual(claude["commands"], "./commands")
        self.assertEqual(codex["hooks"], "./hooks/codex-hooks.json")
        self.assertNotIn("commands", codex)
        self.assertEqual(cursor["hooks"], "hooks/cursor-hooks.json")
        self.assertEqual(cursor["commands"], "cursor/commands")

    def test_root_manifest_never_carries_hooks_or_commands(self):
        out = bp.render_agent_plugin_json(HOOKED)
        self.assertNotIn("hooks", out)
        self.assertNotIn("commands", out)

    def test_unset_host_falls_back_to_host_default(self):
        spec = {**BASE, "hooks": {"codex": "./hooks/codex-hooks.json"}}
        self.assertNotIn("hooks", bp.render_claude_plugin_json(spec))
        self.assertNotIn("hooks", bp.render_cursor_plugin_json(spec))

    def test_malformed_values_are_ignored_with_a_warning(self):
        spec = {
            **BASE,
            "hooks": {"codx": "./h.json", "cursor": ""},
            "commands": "cursor/commands",
            "agent_plugin": "no",
        }
        err = io.StringIO()
        with redirect_stderr(err), mock.patch.object(bp, "log", lambda m: print(m, file=err)):
            bp.validate_host_paths(spec)
        text = err.getvalue()
        self.assertIn("`hooks.codx` is ignored", text)
        self.assertIn("`hooks.cursor` must be a non-empty path", text)
        self.assertIn("`commands:` must map a host", text)
        self.assertIn("`agent_plugin` must be true or false", text)
        self.assertNotIn("hooks", bp.render_cursor_plugin_json(spec))
        self.assertNotIn("commands", bp.render_cursor_plugin_json(spec))


class AgentPluginFlagTest(unittest.TestCase):
    def build(self, plugins_dir: Path, spec: dict) -> None:
        with mock.patch.object(bp, "PLUGINS_DIR", plugins_dir), \
                mock.patch.object(bp, "log", lambda _m: None):
            bp.build_catalog_plugin({**spec, "include_skills": []})

    def test_default_writes_root_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            plugins = Path(tmp)
            self.build(plugins, HOOKED)
            root = json.loads((plugins / "demo" / "plugin.json").read_text())
            self.assertEqual(root["name"], "demo")
            self.assertNotIn("hooks", root)
            codex = json.loads((plugins / "demo" / ".codex-plugin" / "plugin.json").read_text())
            self.assertEqual(codex["hooks"], "./hooks/codex-hooks.json")

    def test_false_skips_and_removes_stale_root_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            plugins = Path(tmp)
            self.build(plugins, HOOKED)
            self.assertTrue((plugins / "demo" / "plugin.json").is_file())
            self.build(plugins, {**HOOKED, "agent_plugin": False})
            self.assertFalse((plugins / "demo" / "plugin.json").exists())
            for host in (".claude-plugin", ".codex-plugin", ".cursor-plugin"):
                self.assertTrue((plugins / "demo" / host / "plugin.json").is_file(), host)

    def test_non_bool_value_keeps_root_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            plugins = Path(tmp)
            self.build(plugins, {**BASE, "agent_plugin": "false"})
            self.assertTrue((plugins / "demo" / "plugin.json").is_file())


if __name__ == "__main__":
    unittest.main()
