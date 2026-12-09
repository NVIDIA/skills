#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise prompt routing with private and unavailable state and the Hermes callback boundary."""

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PLUGIN = Path(__file__).resolve().parents[3] / "plugins" / "nvidia-skills"
sys.path.insert(0, str(PLUGIN / "scripts" / "lib"))

from compass import adapters, entry_post_tool, entry_prompt, gate, hookio, route

MATCH = "speed up this pandas groupby on my GPU"
MISS = "write a haiku about autumn"
CUDF = "accelerated-computing-cudf"


class RoutingTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name)
        env = {key: os.environ[key] for key in ("SystemRoot", "PATH", "TEMP", "TMP") if key in os.environ}
        env.update(HOME=str(self.home), USERPROFILE=str(self.home), HERMES_HOME=str(self.home / ".hermes"))
        clean_env = patch.dict(os.environ, env, clear=True)
        clean_env.start()
        self.addCleanup(clean_env.stop)

    def shortlist(self, host, data_dir=None):
        result = route.route(MATCH, self.home, "session", agent=host, data_dir=data_dir, live_shortlist=True)
        self.assertIsNone(result.reason)
        return [skill["id"] for skill in result.pick_record["skills"]]

    def test_immediate_shortlist_ignores_refused_default_and_explicit_state(self):
        private = self.home / "private"
        expected = self.shortlist("claude-code", private)
        self.assertEqual(expected[0], CUDF)
        for host in ("claude-code", "codex", "hermes"):
            self.assertEqual(self.shortlist(host, private), expected)
            default = hookio._data_path(host)
            default.parent.mkdir(parents=True, exist_ok=True)
            default.touch(exist_ok=True)  # Cross-platform refusal: a regular file cannot be a state directory.
            explicit = self.home / "blocked"
            explicit.touch(exist_ok=True)
            for path in (None, explicit):
                with self.subTest(host=host, root=path), \
                        patch.object(hookio, "_read_config_file", side_effect=AssertionError("read refused state")), \
                        patch.object(route.session, "Session", side_effect=AssertionError("opened refused session")):
                    self.assertEqual(self.shortlist(host, path), expected)

    @unittest.skipIf(os.name == "nt", "native inherited-ACL and reparse-point checks run on Windows")
    def test_config_behind_refused_symlink_cannot_disable_routing(self):
        target = self.home / "target"
        target.mkdir()
        (target / "config.json").write_text('{"per_prompt_pick":false,"stage_log":true}', encoding="utf-8")
        link = self.home / "refused"
        link.symlink_to(target, target_is_directory=True)
        with patch.object(hookio, "_read_config_file", side_effect=AssertionError("read through symlink")):
            self.assertEqual(self.shortlist("hermes", link)[0], CUDF)
        self.assertEqual([item.name for item in target.iterdir()], ["config.json"])

    def test_private_config_and_trusted_host_opt_out(self):
        private = hookio.private_data_dir(self.home / "private")
        (private / "config.json").write_text('{"per_prompt_pick":false}', encoding="utf-8")
        self.assertEqual(route.route(MATCH, self.home, "id", agent="hermes", data_dir=private).reason, "disabled")
        refused = self.home / "blocked"
        refused.touch()
        for host, prefix in (("claude-code", "CLAUDE_PLUGIN_OPTION_"), ("cursor", "CURSOR_PLUGIN_OPTION_")):
            with self.subTest(host=host), patch.dict(os.environ, {prefix + "PER_PROMPT_PICK": "false"}):
                self.assertEqual(route.route(MATCH, self.home, "id", agent=host, data_dir=refused).reason, "disabled")

    def test_bm25_skipped_only_for_unlogged_live_shortlist(self):
        private = self.home / "private"
        for live, log, expected in ((True, False, 0), (True, True, 1), (False, False, 1)):
            with self.subTest(live=live, log=log), patch.dict(os.environ, COMPASS_STAGE_LOG=str(int(log))), \
                    patch.object(gate, "_bm25_signal", wraps=gate._bm25_signal) as score:
                result = route.route(MISS, self.home, "id", data_dir=private, live_shortlist=live)
                self.assertIsNone(result.context_text)
                self.assertEqual(score.call_count, expected)
        with patch.object(gate, "_bm25_signal", wraps=gate._bm25_signal) as score:
            gate.decide(MISS, gate.load_config(), data_dir=private, full=True, shortlist_only=True)
            score.assert_called_once()

    def test_cursor_queues_until_first_result_and_skips_unavailable_state(self):
        adapter = adapters.get("cursor")

        def dispatch(entry, hook, **extra):
            payload = dict(conversation_id="session", generation_id="turn", workspace_roots=[str(self.home)],
                           hook_event_name=hook)
            payload.update(extra)
            fn = entry_prompt.handle if entry == "prompt" else entry_post_tool.handle
            return adapters.dispatch(adapter, entry, payload, fn)

        for hook in ("postToolUse", "postToolUseFailure"):
            with self.subTest(hook=hook):
                self.assertNotIn("additional_context", dispatch("prompt", "beforeSubmitPrompt", prompt=MATCH))
                self.assertIn(CUDF, dispatch("post_tool", hook)["additional_context"])
                self.assertNotIn("additional_context", dispatch("post_tool", hook))
        for missing in ("conversation_id", "generation_id"):
            with self.subTest(missing=missing):
                self.assertNotIn("additional_context", dispatch("prompt", "beforeSubmitPrompt", prompt=MATCH,
                                                               **{missing: None}))
                self.assertNotIn("additional_context", dispatch("post_tool", "postToolUse"))
        dispatch("prompt", "beforeSubmitPrompt", prompt=MATCH, generation_id="no-result")
        self.assertNotIn("additional_context", dispatch("post_tool", "postToolUse", generation_id="later"))
        refused = self.home / "blocked"
        refused.touch()
        with patch.dict(os.environ, COMPASS_DATA_DIR=str(refused)):
            self.assertNotIn("additional_context", dispatch("prompt", "beforeSubmitPrompt", prompt=MATCH))
            self.assertNotIn("additional_context", dispatch("post_tool", "postToolUse"))


class HermesTest(unittest.TestCase):
    def test_registered_callbacks_and_unsuccessful_children(self):
        spec = importlib.util.spec_from_file_location("finder_hermes_test", PLUGIN / "hermes" / "__init__.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(set(module.HOOKS), {"on_session_start", "pre_llm_call"})
        for filename in ("plugin.yaml", "hermes/plugin.yaml"):
            manifest = (PLUGIN / filename).read_text(encoding="utf-8").split("provides_hooks:\n", 1)[1]
            self.assertEqual(set(line.strip()[2:] for line in manifest.splitlines()), set(module.HOOKS))
        with tempfile.TemporaryDirectory() as state:
            script = Path(state) / "child.py"
            for code, timeout in (("raise SystemExit(2)", 5), ("import time; time.sleep(3)", 0.1)):
                with self.subTest(code=code):
                    script.write_text("print(" + repr(json.dumps({"context": "discard"})) +
                                      ", flush=True)\n" + code, encoding="utf-8")
                    self.assertEqual(module.run_entry("prompt", {}, timeout_s=timeout, env=dict(os.environ),
                                                      launch=script), {})


if __name__ == "__main__":
    unittest.main()
