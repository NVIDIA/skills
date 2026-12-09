# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the public hook contract across package manifests, adapters and diagnostics."""

import json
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
    def test_installed_events_match_diagnostics_and_exclude_pre_tool(self):
        for host, (manifest, expected) in doctor.EXPECTED_EVENTS.items():
            with self.subTest(host=host):
                hooks = json.loads((PLUGIN / manifest).read_text(encoding="utf-8"))["hooks"]
                self.assertEqual(set(hooks), set(expected))
                self.assertFalse({"PreToolUse", "preToolUse"}.intersection(hooks))
                report = doctor.Report()
                report.host(host, True)["installed"] = True
                doctor.check_hooks_file(report, host, PLUGIN, fix="reinstall")
                self.assertTrue(report.healthy, report.hosts)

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
        with patch.object(entry_session_start, "_sweep") as sweep, patch.object(entry_session_start, "_log"), \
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
                    sweep.assert_called_with("smoke", "claude-code")
            self.assertEqual(sweep.call_count, 4)
            probe.assert_not_called()
            read.assert_not_called()

    def test_hermes_native_yaml_with_later_settings(self):
        for items in ("    - nvidia-skills", "  - nvidia-skills"):
            text = "plugins:\n  enabled:\n" + items + "\nmodel:\n  default: local\n"
            self.assertIs(doctor.hermes_enabled(text), True)
            self.assertIs(doctor.hermes_enabled(text.replace("nvidia-skills", "other")), False)
        self.assertIsNone(doctor.hermes_enabled("model:\n  default: local\n"))


if __name__ == "__main__":
    unittest.main()
