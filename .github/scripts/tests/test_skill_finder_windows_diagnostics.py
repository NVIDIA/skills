#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the diagnostic CLIs under private and inherited-writable Windows paths."""

import csv
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


PLUGIN = Path(__file__).resolve().parents[3] / "plugins" / "nvidia-skills"
PROMPT = "Speed up pandas groupby and parquet joins with cuDF on my GPU"
CUDF = "accelerated-computing-cudf"
SIDS = ("S-1-5-32-545", "S-1-15-3-1024-117-223-331-449-557-661-773-881")


@unittest.skipUnless(os.name == "nt", "requires native Windows ACLs")
class DiagnosticCliTest(unittest.TestCase):
    def setUp(self):
        # The user's TEMP can itself have the ACL this test is reproducing.
        temp = tempfile.TemporaryDirectory(dir=Path.home(), prefix="skill-finder-diagnostic-test-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        system = Path(os.environ["SystemRoot"]) / "System32"
        who = subprocess.check_output([str(system / "whoami.exe"), "/user", "/fo", "csv", "/nh"]).decode("mbcs")
        user_sid = next(csv.reader(who.splitlines()))[1]
        icacls = str(system / "icacls.exe")
        subprocess.run([icacls, str(self.root), "/inheritance:r", "/grant:r", f"*{user_sid}:(OI)(CI)(F)"],
                       capture_output=True, check=True)
        profile = self.root / "synthetic profile"
        profile.mkdir()
        # The grant applies to children. AppData becomes the first effective, inherited Modify grant.
        subprocess.run([icacls, str(profile), "/grant", *(f"*{sid}:(OI)(CI)(IO)(M)" for sid in SIDS)],
                       capture_output=True, check=True)
        self.appdata = profile / "AppData"
        tmp = self.appdata / "Local/Temp"
        tmp.mkdir(parents=True)
        self.work = self.root / "private work"
        self.work.mkdir()
        self.hermes = self.appdata / "Local/Hermes"
        shutil.copytree(PLUGIN, self.hermes / "plugins/nvidia-skills")
        (self.hermes / "config.yaml").write_text("plugins:\n  enabled:\n    - nvidia-skills\n", encoding="utf-8")
        self.env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "PATH", "COMSPEC", "PATHEXT") if k in os.environ}
        self.env.update(USERPROFILE=str(profile), HOME=str(profile), LOCALAPPDATA=str(tmp.parent),
                        APPDATA=str(self.appdata / "Roaming"), HERMES_HOME=str(self.hermes),
                        TMPDIR=str(tmp), TEMP=str(tmp), TMP=str(tmp), PYTHONUTF8="1")
        self.before = set(self.root.rglob("*"))

    def cli(self, name, *args):
        return subprocess.run([sys.executable, "-B", str(PLUGIN / "scripts" / name), *args], env=self.env,
                              cwd=self.root, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              encoding="utf-8", timeout=90)

    def assert_refusal(self, text):
        self.assertIn(str(self.appdata), text)
        for sid in SIDS:
            self.assertIn(sid, text)

    def test_selftest_distinguishes_unsafe_scratch_from_a_routing_result(self):
        for args in ((), ("--prompt", PROMPT)):
            with self.subTest(args=args):
                failed = self.cli("selftest.py", *args)
                self.assertNotEqual(failed.returncode, 0)
                self.assert_refusal(failed.stdout + failed.stderr)
                self.assertIn("--work-dir", failed.stdout + failed.stderr)
                self.assertNotIn("No note", failed.stdout)
                passed = self.cli("selftest.py", "--work-dir", str(self.work), *args)
                self.assertEqual(passed.returncode, 0, passed.stderr)
                self.assertIn(CUDF, passed.stdout)
                if not args:
                    self.assertIn("selftest: PASS (0 failed)", passed.stdout)
        self.assertEqual(set(self.root.rglob("*")), self.before)

    def test_doctor_keeps_the_hermes_data_check_independent_of_routing(self):
        for args in ((), ("--work-dir", str(self.work))):
            with self.subTest(args=args):
                result = self.cli("doctor.py", "--host", "hermes", "--json", *args)
                self.assertEqual(result.returncode, 1, result.stderr)
                checks = {c["check"]: c for c in json.loads(result.stdout)["hosts"]["hermes"]["checks"]}
                data = checks["data folder"]
                self.assertEqual(data["status"], "fail")
                self.assert_refusal(data["detail"])
                route = checks["routing dry run"]
                self.assertEqual(route["status"], "ok" if args else "fail")
                if args:
                    self.assertIn(CUDF, route["detail"])
                else:
                    self.assert_refusal(route["detail"])
        self.assertEqual(set(self.root.rglob("*")), self.before)

    def test_registered_hermes_callback_ranks_with_private_and_refused_state(self):
        private = self.work / "Hermes"
        shutil.copytree(self.hermes, private)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root)
        for home in (private, self.hermes):
            with self.subTest(hermes_home=home):
                installed = home / "plugins/nvidia-skills"
                spec = importlib.util.spec_from_file_location("skill_finder_test_hermes", installed / "__init__.py",
                                                             submodule_search_locations=[str(installed)])
                plugin = importlib.util.module_from_spec(spec)
                env = dict(self.env, HERMES_HOME=str(home))
                if home == private:
                    for name in ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "TMPDIR", "TMP", "TEMP"):
                        env[name] = str(self.work)
                callbacks = {}
                with patch.dict(sys.modules, {spec.name: plugin}), patch.dict(os.environ, env, clear=True), \
                        patch.object(tempfile, "tempdir", None), patch.object(sys, "dont_write_bytecode", True):
                    spec.loader.exec_module(plugin)
                    plugin.register(SimpleNamespace(register_hook=callbacks.__setitem__))
                    result = callbacks["pre_llm_call"](session_id="diagnostic-proof", turn_id="one", user_message=PROMPT)
                self.assertEqual(set(callbacks), {"on_session_start", "pre_llm_call"})
                self.assertIn(CUDF, (result or {}).get("context", ""))
                data = home / "plugin-data/nvidia-skills"
                if home == private:
                    self.assertTrue((data / "sessions/diagnostic-proof/suggested.json").is_file())
                else:
                    self.assertFalse(data.exists())


if __name__ == "__main__":
    unittest.main()
