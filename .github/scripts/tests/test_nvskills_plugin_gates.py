# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the workflow's actual plugin classifiers without network access."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import textwrap
import unittest


ROOT = Path(__file__).resolve().parents[3]
WORKFLOWS = ROOT / ".github/workflows"


@unittest.skipUnless(shutil.which("jq") and shutil.which("bash"), "workflow tests need bash and jq")
class PluginGateTest(unittest.TestCase):
    def test_required_status_watches_plugin_content_in_both_classifiers(self):
        text = (WORKFLOWS / "require-nvskills-status.yml").read_text()
        classifiers = re.findall(r"def watched:\s*\n(.*?);", text, re.S)
        self.assertEqual(len(classifiers), 2)
        for body in classifiers:
            for path, expected in (("plugins/nvidia-skills/scripts/launch.py", True),
                                   ("plugins/nvidia-skills/.codex-plugin/plugin.json", True),
                                   ("plugins/nvidia-skills/plugin.oms.sig", True),
                                   ("skills/demo/SKILL.md", True),
                                   ("team-skills/team/demo/SKILL.md", True),
                                   ("docs/plugins/overview.md", False)):
                with self.subTest(path=path, classifier=body):
                    result = subprocess.run(["jq", "-en", "--arg", "path", path,
                                             "def watched:\n" + body + "; $path | watched"],
                                            capture_output=True, text=True, check=False)
                    self.assertEqual(result.returncode, 0 if expected else 1, result.stderr)

    def plugin_probe(self, manifest=None, code="200", ref="head", *, removed=False):
        text = (WORKFLOWS / "team-request.yml").read_text()
        start = text.index("          is_plugin_dir_at() {")
        end = text.index("\n          }", start) + len("\n          }")
        function = textwrap.dedent(text[start:end])
        # Stub the network boundary; run the real shell classifier and URL encoding.
        script = '''
set -eu
owner=NVIDIA
repo=skills
GH_TOKEN=unused-fixture
curl() {
    for url; do :; done
    if [ "$url" = "$MATCH_URL" ]; then printf '%s' "$HTTP_CODE"; else printf 404; fi
}
'''
        script += function + '\n'
        script += ('is_plugin_dir_at plugins/demo head || is_plugin_dir_at plugins/demo base'
                   if removed else 'is_plugin_dir_at plugins/demo head')
        env = dict(os.environ, MATCH_URL=("https://api.github.com/repos/NVIDIA/skills/contents/plugins/demo/"
                                         + manifest + "?ref=" + ref) if manifest else "no-match",
                   HTTP_CODE=code)
        return subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)

    def test_request_detects_each_native_manifest_without_a_root_manifest(self):
        for manifest in ("plugin.json", ".claude-plugin/plugin.json", ".codex-plugin/plugin.json",
                         ".cursor-plugin/plugin.json"):
            with self.subTest(manifest=manifest):
                result = self.plugin_probe(manifest)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_request_detects_a_removed_plugin_from_the_base(self):
        result = self.plugin_probe(".codex-plugin/plugin.json", ref="base", removed=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_request_skips_non_plugin_and_fails_closed_on_api_errors(self):
        self.assertNotEqual(self.plugin_probe().returncode, 0)
        for code in ("403", "429", "500", "000"):
            with self.subTest(code=code):
                result = self.plugin_probe("plugin.json", code=code)
                self.assertEqual(result.returncode, 0)
                self.assertIn("treating plugins/demo as a plugin", result.stderr)


if __name__ == "__main__":
    unittest.main()
