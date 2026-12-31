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
import runpy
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

    def test_google_manifests_with_portable_manifest_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            plugins = Path(tmp)
            self.build(plugins, {**HOOKED, "agent_plugin": False})
            plugin = plugins / "demo"
            gemini = json.loads((plugin / "gemini-extension.json").read_text())
            self.assertEqual(gemini, {"name": "demo", "version": "1.0.0"})
            antigravity = json.loads((plugin / ".antigravity-plugin" / "plugin.json").read_text())
            self.assertEqual(antigravity, {
                "$schema": "https://antigravity.google/schemas/v1/plugin.json",
                **BASE,
            })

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


class BundledSkillsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name).resolve()
        self.plugins = self.repo / "plugins"
        self.catalog = self.repo / "skills" / "finder"
        self.bundle = self.plugins / "demo" / "skills" / "finder"
        for directory, content in ((self.catalog, b"standalone v1"), (self.bundle, b"bundled v2")):
            directory.mkdir(parents=True)
            (directory / "SKILL.md").write_bytes(content)
        patch = mock.patch.multiple(bp, REPO_ROOT=self.repo, PLUGINS_DIR=self.plugins)
        patch.start()
        self.addCleanup(patch.stop)

    def build(self, mode="bundled"):
        bp.build_catalog_plugin({**BASE, "skill_files": mode, "include_skills": ["skills/finder/"]})

    def assert_rejected(self, message):
        error = io.StringIO()
        with redirect_stderr(error), self.assertRaises(SystemExit):
            self.build()
        self.assertIn(message, error.getvalue())
        self.assertEqual((self.catalog / "SKILL.md").read_bytes(), b"standalone v1")
        self.assertFalse((self.plugins / "demo" / ".claude-plugin").exists())

    def test_bundled_survives_repeated_builds(self):
        example = self.bundle / "examples" / "SKILL.md"
        example.parent.mkdir()
        example.write_bytes(b"plugin only")
        self.build()
        self.build()
        self.assertEqual((self.bundle / "SKILL.md").read_bytes(), b"bundled v2")
        self.assertEqual(example.read_bytes(), b"plugin only")
        self.assertEqual((self.catalog / "SKILL.md").read_bytes(), b"standalone v1")
        self.assertTrue((self.plugins / "demo" / ".codex-plugin" / "plugin.json").is_file())

    def test_missing_and_unexpected_skill(self):
        moved = self.bundle.rename(self.bundle.with_name("other"))
        self.assert_rejected("missing ['finder'], unexpected ['other']")
        self.assertEqual((moved / "SKILL.md").read_bytes(), b"bundled v2")

    def test_standalone_removal_leaves_bundled_build_and_version_unchanged(self):
        versioning = runpy.run_path(str(SCRIPT.with_name("version-plugins.py")))
        names = versioning["_resolved_skill_set"]
        payload = versioning["_hash_plugin_tree"]
        spec = {**BASE, "skill_files": "bundled", "include_skills": ["skills/finder/"]}
        self.build()
        before = names(spec, self.repo)
        hashes = payload(self.plugins / "demo")
        self.catalog.rename(self.repo / "removed-standalone")
        self.build()
        after = names(spec, self.repo)
        self.assertEqual(before, ("finder",))
        self.assertEqual(after, before)
        self.assertEqual(versioning["classify_change"](
            spec, spec, before, after, hashes, payload(self.plugins / "demo")
        ), (versioning["ChangeKind"].NONE, []))
        self.assertEqual((self.bundle / "SKILL.md").read_bytes(), b"bundled v2")
        self.bundle.rename(self.repo / "removed-bundle")
        self.assertEqual(names(spec, self.repo), ())

    def test_bundled_rejects_invalid_catalog_reference(self):
        for entry in ("../skills/finder", "skills/..", "/skills/finder", r"skills/..\finder"):
            with self.subTest(entry=entry), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                bp.check_bundled_skills(self.bundle.parent, [entry])

    def test_unknown_mode_preserves_existing_bundle(self):
        error = io.StringIO()
        with redirect_stderr(error), self.assertRaises(SystemExit):
            self.build("bundle")
        self.assertIn("invalid skill_files='bundle'", error.getvalue())
        self.assertEqual((self.bundle / "SKILL.md").read_bytes(), b"bundled v2")

    def test_missing_root_manifest(self):
        (self.bundle / "SKILL.md").rename(self.bundle / "guide.md")
        self.assert_rejected("expected a real bundled skill")

    def test_linked_roots_and_manifest(self):
        for path in (self.plugins, self.bundle.parent.parent, self.bundle.parent,
                     self.bundle, self.bundle / "SKILL.md"):
            with self.subTest(path=path.relative_to(self.repo)):
                moved = path.rename(self.repo / "saved")
                path.symlink_to(moved, target_is_directory=moved.is_dir())
                try:
                    self.assert_rejected("expected a real bundled skill")
                finally:
                    path.unlink()
                    moved.rename(path)

    def test_existing_copy_and_symlink_use_catalog_bytes(self):
        self.build("copy")
        self.assertFalse(self.bundle.is_symlink())
        self.assertEqual((self.bundle / "SKILL.md").read_bytes(), b"standalone v1")
        self.build("symlink")
        self.assertTrue(self.bundle.is_symlink())
        self.assertEqual(self.bundle.resolve(), self.catalog)


if __name__ == "__main__":
    unittest.main()
