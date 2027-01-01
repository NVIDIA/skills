# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the public hook contract across package manifests, adapters and diagnostics."""

import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


PLUGIN = Path(__file__).resolve().parents[3] / "plugins/nvidia-skills"
sys.dont_write_bytecode = True
sys.path.insert(0, str(PLUGIN / "scripts"))
import doctor
from compass import adapters, entry_session_start, gpu_probe


class ReleaseHooksTest(unittest.TestCase):
    def test_codex_doctor_trusts_only_the_hooks_it_showed(self):
        plugin = "nvidia-skills@nvidia-official"
        hooks = [{"pluginId": plugin, "key": plugin + ":" + event, "command": "run " + event,
                  "currentHash": "sha256:" + "a" * 64, "trustStatus": "untrusted"}
                 for event in ("SessionStart", "UserPromptSubmit")]
        trusted = [dict(hook, trustStatus="trusted") for hook in reversed(hooks)]
        changes = {"command": "different", "currentHash": "sha256:" + "b" * 64,
                   "key": plugin + ":other", "pluginId": "other@marketplace"}
        original = b'[unrelated]\r\nvalue = "keep me"\r\n'
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.toml"

            def run(responses):
                report = doctor.Report()
                report.host("codex", True)
                out = io.StringIO()
                with patch.object(doctor.codex_hook_trust, "list_hooks", side_effect=responses):
                    doctor.check_codex_trust(report, {}, config.parent, plugin, config, "",
                                             fix=True, out=out, which=lambda *args, **kwargs: "codex")
                return report.hosts["codex"]["checks"][-1]["status"], out.getvalue()

            for stage in ("before", "after"):
                for field, value in changes.items():
                    with self.subTest(stage=stage, field=field):
                        config.write_bytes(original)
                        source = hooks if stage == "before" else trusted
                        changed = [dict(source[0], **{field: value}), source[1]]
                        status, _ = run([hooks, changed] if stage == "before" else [hooks, hooks, changed])
                        self.assertEqual(status, doctor.FAIL)
                        self.assertEqual(config.read_bytes(), original)

            config.write_bytes(original)
            status, preview = run([hooks, hooks, trusted])
            self.assertEqual(status, doctor.OK)
            for hook in hooks:
                for field in ("key", "command", "currentHash"):
                    self.assertIn(hook[field], preview)
            self.assertTrue(config.read_bytes().startswith(original))
            self.assertEqual(config.read_bytes().count(b"trusted_hash = "), 2)

    def test_installed_events_match_diagnostics_and_exclude_pre_tool(self):
        for host, (manifest, expected) in doctor.EXPECTED_EVENTS.items():
            with self.subTest(host=host):
                hooks = json.loads((PLUGIN / manifest).read_text(encoding="utf-8"))["hooks"]
                self.assertEqual(set(hooks), set(expected))
                self.assertFalse({"PreToolUse", "preToolUse"}.intersection(hooks))
                names = {"SessionStart": "session_start", "sessionStart": "session_start",
                         "UserPromptSubmit": "prompt", "beforeSubmitPrompt": "prompt",
                         "postToolUse": "post_tool", "postToolUseFailure": "post_tool"}
                adapter = adapters.get(host)
                for event, groups in hooks.items():
                    for group in groups:
                        for hook in group.get("hooks", [group]):
                            self.assertEqual(hook["timeout"], adapter.capabilities.timeout_s[names[event]])
                self.assertEqual(set(adapter.capabilities.timeout_s), {names[event] for event in hooks})
                report = doctor.Report()
                report.host(host, True)["installed"] = True
                doctor.check_hooks_file(report, host, PLUGIN, fix="reinstall")
                self.assertTrue(report.healthy, report.hosts)

        self.assertEqual(adapters.get("hermes").capabilities.timeout_s, {"session_start": 5, "prompt": 5})
        for manifest in ("plugin.yaml", "hermes/plugin.yaml"):
            text = (PLUGIN / manifest).read_text(encoding="utf-8").split("provides_hooks:\n", 1)[1]
            self.assertEqual([s.strip()[2:] for s in text.splitlines() if s.strip().startswith("- ")],
                             ["on_session_start", "pre_llm_call"])

    def test_doctor_identifies_a_leftover_pre_tool_registration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "hooks/hooks.json"
            target.parent.mkdir()
            manifest = json.loads((PLUGIN / "hooks/hooks.json").read_text(encoding="utf-8"))
            manifest["hooks"]["PreToolUse"] = []
            target.write_text(json.dumps(manifest), encoding="utf-8")
            report = doctor.Report()
            report.host("claude-code", True)["installed"] = True
            doctor.check_hooks_file(report, "claude-code", root)
            self.assertFalse(report.healthy)
            self.assertIn("unexpected PreToolUse", report.hosts["claude-code"]["checks"][0]["detail"])

    def test_session_start_preserves_cleanup_and_reload_without_probing_the_gpu(self):
        with patch.object(entry_session_start.hookio, "private_data_dir", return_value=Path("private")), \
                patch.object(entry_session_start, "_sweep") as sweep, patch.object(entry_session_start, "_log"), \
                patch.object(gpu_probe, "probe_session") as probe, patch.object(gpu_probe, "read_session") as read:
            for trigger in ("startup", "clear", "resume", "compact"):
                with self.subTest(trigger=trigger):
                    adapter = adapters.get("claude-code")
                    result = adapters.dispatch(adapter, "session_start",
                                               {"session_id": "smoke", "source": trigger}, entry_session_start.handle)
                    if trigger in ("startup", "clear"):
                        self.assertTrue(result["hookSpecificOutput"]["reloadSkills"])
                    else:
                        self.assertEqual(result, {})
                    sweep.assert_called_with("smoke", "claude-code", Path("private"))
            self.assertEqual(sweep.call_count, 4)
            probe.assert_not_called()
            read.assert_not_called()

    @unittest.skipIf(os.name == "nt", "Windows inherited permissions have a dedicated native test")
    def test_session_start_leaves_files_under_a_refused_link_untouched(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            refused = root / "refused"
            target = root / "target"
            target.mkdir()
            refused.symlink_to(target, target_is_directory=True)
            sentinel = target / "digest.key"
            sentinel.write_bytes(b"must survive housekeeping")
            for logging in ("0", "1"):
                with patch.dict(os.environ, COMPASS_DATA_DIR=str(refused), COMPASS_STAGE_LOG=logging):
                    for trigger in ("startup", "clear", "resume", "compact"):
                        with self.subTest(logging=logging, trigger=trigger):
                            result = adapters.dispatch(adapters.get("claude-code"), "session_start",
                                                       {"session_id": "safe", "source": trigger},
                                                       entry_session_start.handle)
                            self.assertEqual(bool(result), trigger in ("startup", "clear"))
                            self.assertEqual(list(target.iterdir()), [sentinel])
                            self.assertEqual(sentinel.read_bytes(), b"must survive housekeeping")

    def test_hermes_native_yaml_with_later_settings(self):
        for items in ("    - nvidia-skills", "  - nvidia-skills"):
            text = "plugins:\n  enabled:\n" + items + "\nmodel:\n  default: local\n"
            self.assertIs(doctor.hermes_enabled(text), True)
            self.assertIs(doctor.hermes_enabled(text.replace("nvidia-skills", "other")), False)
        self.assertIsNone(doctor.hermes_enabled("model:\n  default: local\n"))

    def test_hermes_enabled_ignores_quotes_and_trailing_comments(self):
        cases = (
            ("    - nvidia-skills  # GPU prompts", True),
            ('    - "nvidia-skills"  # GPU prompts', True),
            ("    - 'nvidia-skills' # x", True),
            ("    - other  # nvidia-skills", False),
            ("    - nvidia-skills#x", False),
            ("    - nvidia-skills'", False),
        )
        for item, expected in cases:
            with self.subTest(item=item):
                self.assertIs(doctor.hermes_enabled("plugins:\n  enabled:\n" + item + "\nmodel: x\n"), expected)
        for flow, expected in (("[nvidia-skills]", True), ("[nvidia-skills]  # GPU prompts", True),
                               ("[other, nvidia-skills]  # x", True), ("[other]  # nvidia-skills", False)):
            with self.subTest(flow=flow):
                self.assertIs(doctor.hermes_enabled("plugins:\n  enabled: " + flow + "\n"), expected)
        self.assertIs(doctor.hermes_enabled("plugins:\n  enabled:  # ours\n    - nvidia-skills\n"), True)


if __name__ == "__main__":
    unittest.main()
