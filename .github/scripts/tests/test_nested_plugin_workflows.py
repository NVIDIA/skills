#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
"""Run the real caller/status Bash with isolated GitHub API fixtures."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest


WORKFLOWS = Path(__file__).resolve().parents[2] / "workflows"
ROOT = "plugins/nemo-customizer/src/nemo_customizer/skills/review"
BASE = "0" * 40
TITLE = "Attach NVSkills validation signatures"


def commit(sha, path, *, signature=False, login="contributor", previous=None):
    changed = {"filename": path}
    if previous:
        changed["previous_filename"] = previous
    return {
        "sha": sha,
        "commit": {"message": TITLE if signature else "Update content"},
        "author": {"login": login},
        "committer": {"login": login},
        "files": [changed],
    }


class WorkflowFixture(unittest.TestCase):
    def run_workflow(self, kind, commits, *, roots=None, changed=None,
                     statuses=None, manifests=False, overrides=None,
                     fork=True, head_ref="feature", event="issue_comment",
                     actor="maintainer", run_sha=None, title=""):
        head = commits[-1]["sha"]
        roots = {head: [ROOT], BASE: [ROOT]} if roots is None else roots
        changed = commits[-1]["files"] if changed is None else changed
        statuses = {} if statuses is None else statuses
        routes = {
            "/repos/NVIDIA/example/pulls/42": {
                "head": {"sha": head, "repo": {"full_name": "contributor/example" if fork else "NVIDIA/example"}},
                "base": {"sha": BASE, "ref": "main", "repo": {"full_name": "NVIDIA/example"}},
            },
            "/repos/NVIDIA/example/pulls/42/commits?per_page=100&page=1": commits,
            f"/repos/NVIDIA/example/commits/{head}": commits[-1],
            f"/repos/NVIDIA/example/commits/{run_sha or head}/pulls": [{"number": 42, "state": "open"}],
        }
        pages = [changed[i:i + 100] for i in range(0, len(changed), 100)] or [[]]
        if len(pages[-1]) == 100:
            pages.append([])
        for page, files in enumerate(pages, 1):
            routes[f"/repos/NVIDIA/example/pulls/42/files?per_page=100&page={page}"] = files
        for item in commits:
            sha = item["sha"]
            routes[f"/repos/NVIDIA/example/commits/{sha}?per_page=100&page=1"] = item
            routes[f"/repos/NVIDIA/example/commits/{sha}/statuses?per_page=100"] = (
                [{"context": "NVSkills CI", "state": statuses[sha], "target_url": "https://example.test/run"}]
                if sha in statuses else []
            )
        plugin_dirs = {"/".join(path.split("/")[:2]) for f in changed
                       for path in (f.get("filename", ""), f.get("previous_filename", ""))
                       if path.startswith("plugins/") and len(path.split("/")) >= 2}
        for ref in (head, BASE):
            listing = []
            for directory in sorted(plugin_dirs):
                tree_sha = hashlib.sha1(f"{ref}:{directory}".encode()).hexdigest()
                listing.append({"path": directory, "type": "dir", "sha": tree_sha})
                tree = [{"path": path[len(directory) + 1:] + "/SKILL.md", "type": "blob", "mode": "100644"}
                        for path in roots.get(ref, []) if path.startswith(directory + "/")]
                if directory in roots.get(ref, []):
                    tree.append({"path": "SKILL.md", "type": "blob", "mode": "100644"})
                routes[f"/repos/NVIDIA/example/git/trees/{tree_sha}?recursive=1"] = {"truncated": False, "tree": tree}
                routes[f"/repos/NVIDIA/example/contents/{directory}/plugin.json?ref={ref}"] = (
                    {} if manifests else {"_status": 404, "_body": {"message": "Not Found"}}
                )
            routes[f"/repos/NVIDIA/example/contents/plugins?ref={ref}"] = listing
        routes.update(overrides or {})
        if kind == "request":
            step = (WORKFLOWS / "team-request.yml").read_text().split("      - name: Resolve request context", 1)[1]
            script = textwrap.dedent(step.split("        run: |\n", 1)[1].split("      - name:", 1)[0])
        else:
            script = textwrap.dedent((WORKFLOWS / "require-nvskills-status.yml").read_text().split("        run: |\n", 1)[1])
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "routes.json").write_text(json.dumps(routes))
            (directory / "curl").write_text(f"#!{sys.executable}\n" + textwrap.dedent('''\
                import json, os, sys
                from pathlib import Path
                from urllib.parse import urlsplit
                root = Path(os.environ["FIXTURE_ROOT"])
                args = sys.argv[1:]
                url = urlsplit(args[-1])
                route = url.path + ("?" + url.query if url.query else "")
                with (root / "calls").open("a") as log:
                    log.write(route + "\\n")
                routes = json.loads((root / "routes.json").read_text())
                if route not in routes:
                    sys.exit("Unexpected GitHub request: " + route)
                value = routes[route]
                status = value.get("_status", 200) if isinstance(value, dict) else 200
                body = json.dumps(value.get("_body", {}) if isinstance(value, dict) and "_status" in value else value)
                if "-o" in args:
                    destination = args[args.index("-o") + 1]
                    if destination != "/dev/null":
                        Path(destination).write_text(body)
                else:
                    print(body)
                if "-w" in args:
                    print(status, end="")
                if status >= 400 and any(a.startswith("-") and "f" in a[1:] for a in args):
                    sys.exit(22)
            '''))
            (directory / "sleep").write_text("#!/bin/sh\nexit 0\n")
            for name in ("curl", "sleep"):
                (directory / name).chmod(0o700)
            env = {
                "PATH": f"{directory}:{os.environ['PATH']}",
                "FIXTURE_ROOT": str(directory),
                "GITHUB_OUTPUT": str(directory / "output"),
                "GITHUB_STEP_SUMMARY": str(directory / "summary"),
                "GH_TOKEN": "fixture-only",
                "REPO": "NVIDIA/example", "PR_NUMBER": "42", "ISSUE_PR_NUMBER": "42",
                "HEAD_REF": head_ref, "HEAD_SHA": run_sha or head,
                "EVENT_NAME": event, "ACTOR": actor, "HEAD_COMMIT_MESSAGE": title,
                "STATUS_CONTEXT": "NVSkills CI", "SIGNATURE_COMMIT_TITLE": TITLE,
                "SIGNATURE_PUSH_ACTOR": "nv-skills-ci[bot]",
                "SIGNATURE_SERVICE_ACCOUNT_LOGIN": "svc-nvskills-signing",
                "STATUS_POLL_SECONDS": "1", "MISSING_STATUS_GRACE_SECONDS": "1",
                "MAX_STATUS_WAIT_SECONDS": "2",
            }
            bash = "/opt/homebrew/bin/bash" if Path("/opt/homebrew/bin/bash").exists() else shutil.which("bash")
            result = subprocess.run([bash], input=script, text=True, capture_output=True, env=env, timeout=30)
            calls = (directory / "calls").read_text().splitlines() if (directory / "calls").exists() else []
            output = (directory / "output").read_text() if (directory / "output").exists() else ""
            return result, output, calls

    def assert_result(self, kind, files, *, expected, **kwargs):
        item = commit("a" * 40, files[0]["filename"])
        item["files"] = files
        result, output, calls = self.run_workflow(kind, [item], changed=files, **kwargs)
        if kind == "request":
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual("should_dispatch=true" in output, expected, result.stdout + result.stderr)
        else:
            self.assertEqual(result.returncode, 1 if expected else 0, result.stdout + result.stderr)
        return calls


class PluginDiscoveryTests(WorkflowFixture):
    def test_existing_skill_paths_keep_dispatch_and_required_status(self):
        for kind in ("request", "required"):
            for path in ("skills/example/SKILL.md", "team-skills/team/example/guide.md"):
                self.assert_result(kind, [{"filename": path}], roots={}, expected=True)

    def test_nested_skill_changes_deletions_and_renames_reach_both_workflows(self):
        scenarios = [
            ([{"filename": ROOT + "/SKILL.md"}], None),
            ([{"filename": ROOT + "/references/guide.md"}], None),
            ([{"filename": ROOT + "/SKILL.md", "status": "removed"}], {BASE: [ROOT]}),
            ([{"filename": "docs/retired.md", "previous_filename": ROOT + "/SKILL.md"}], {BASE: [ROOT]}),
            ([{"filename": "plugins/nemo-customizer/src"}], None),
        ]
        for kind in ("request", "required"):
            for files, roots in scenarios:
                with self.subTest(kind=kind, files=files):
                    self.assert_result(kind, files, roots=roots, expected=True)

    def test_non_skill_plugin_files_keep_existing_behavior(self):
        files = [{"filename": "plugins/nemo-customizer/src/module.py"}]
        self.assert_result("request", files, roots={}, expected=False)
        self.assert_result("required", files, roots={}, expected=False)
        self.assert_result("request", files, roots={}, manifests=True, expected=True)
        self.assert_result("required", files, roots={}, manifests=True, expected=False)
        for kind in ("request", "required"):
            self.assert_result(kind, files, expected=False)

    def test_unrelated_paths_and_prefix_lookalikes_are_not_watched(self):
        for kind in ("request", "required"):
            for path in ("docs/usage.md", "plugins-other/skill/SKILL.md"):
                self.assert_result(kind, [{"filename": path}], expected=False)

    def test_all_pr_file_pages_are_inspected(self):
        files = [{"filename": f"docs/{index}.md"} for index in range(100)]
        files.append({"filename": ROOT + "/SKILL.md"})
        for kind in ("request", "required"):
            calls = self.assert_result(kind, files, expected=True)
            self.assertIn("/repos/NVIDIA/example/pulls/42/files?per_page=100&page=2", calls)

    def test_failed_or_incomplete_tree_lookup_cannot_exempt_a_skill(self):
        item = commit("a" * 40, ROOT + "/SKILL.md")
        tree_sha = hashlib.sha1(f"{item['sha']}:plugins/nemo-customizer".encode()).hexdigest()
        scenarios = [
            {f"/repos/NVIDIA/example/contents/plugins?ref={item['sha']}": {"_status": 403}},
            {f"/repos/NVIDIA/example/git/trees/{tree_sha}?recursive=1": {"truncated": True, "tree": []}},
        ]
        for kind in ("request", "required"):
            for overrides in scenarios:
                result, output, _ = self.run_workflow(kind, [item], overrides=overrides)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertNotIn("should_dispatch=true", output)

    def test_symlink_named_skill_is_not_a_regular_skill_root(self):
        item = commit("a" * 40, ROOT + "/guide.md")
        overrides = {}
        for ref in (item["sha"], BASE):
            tree_sha = hashlib.sha1(f"{ref}:plugins/nemo-customizer".encode()).hexdigest()
            overrides[f"/repos/NVIDIA/example/git/trees/{tree_sha}?recursive=1"] = {
                "truncated": False,
                "tree": [{"path": ROOT.split("/", 2)[2] + "/SKILL.md", "type": "blob", "mode": "120000"}],
            }
        for kind in ("request", "required"):
            self.assert_result(kind, item["files"], overrides=overrides, expected=False)

    def test_lowercase_skill_entry_matches_central_discovery(self):
        item = commit("a" * 40, ROOT + "/guide.md")
        overrides = {}
        for ref in (item["sha"], BASE):
            tree_sha = hashlib.sha1(f"{ref}:plugins/nemo-customizer".encode()).hexdigest()
            overrides[f"/repos/NVIDIA/example/git/trees/{tree_sha}?recursive=1"] = {
                "truncated": False,
                "tree": [{"path": ROOT.split("/", 2)[2] + "/skill.md", "type": "blob", "mode": "100644"}],
            }
        for kind in ("request", "required"):
            self.assert_result(kind, item["files"], overrides=overrides, expected=True)

    def test_contents_directory_limit_cannot_silently_hide_a_skill(self):
        item = commit("a" * 40, ROOT + "/SKILL.md")
        listing = [{"path": f"plugins/other-{i}", "type": "dir", "sha": "c" * 40}
                   for i in range(1000)]
        overrides = {f"/repos/NVIDIA/example/contents/plugins?ref={item['sha']}": listing}
        for kind in ("request", "required"):
            result, output, _ = self.run_workflow(kind, [item], overrides=overrides)
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("1000-entry", result.stderr)
            self.assertNotIn("should_dispatch=true", output)

    def test_missing_head_plugins_still_uses_base_tree(self):
        item = commit("a" * 40, ROOT + "/SKILL.md")
        override = {f"/repos/NVIDIA/example/contents/plugins?ref={item['sha']}": {"_status": 404}}
        for kind in ("request", "required"):
            self.assert_result(kind, item["files"], roots={BASE: [ROOT]}, overrides=override, expected=True)

    def test_push_still_requires_exact_signing_actor_and_title(self):
        item = commit("a" * 40, ROOT + "/SKILL.md")
        for actor, title in (("contributor", TITLE), ("nv-skills-ci[bot]", "Untrusted title")):
            result, output, calls = self.run_workflow("request", [item], event="push", actor=actor, title=title)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertNotIn("should_dispatch=true", output)
            self.assertEqual(calls, [])


class RequiredEvidenceTests(WorkflowFixture):
    def test_deep_signatures_preserve_content_and_validation_boundaries(self):
        content = commit("a" * 40, ROOT + "/SKILL.md")
        signed = commit("b" * 40, ROOT + "/skill.oms.sig", signature=True, login="svc-nvskills-signing")
        signed["files"].extend({"filename": ROOT + "/" + name} for name in ("BENCHMARK.md", "skill-card.md"))
        later = commit("c" * 40, ROOT + "/references/guide.md")
        spoofed = commit("b" * 40, ROOT + "/skill.oms.sig", signature=True)
        renamed = commit("b" * 40, ROOT + "/skill.oms.sig", signature=True, login="svc-nvskills-signing", previous=ROOT + "/SKILL.md")
        mixed = json.loads(json.dumps(signed))
        mixed["files"].append({"filename": ROOT + "/SKILL.md"})
        traversal = json.loads(json.dumps(signed))
        traversal["files"].append({"filename": ROOT + "/../BENCHMARK.md"})
        cases = [
            ([content], {}, 1),
            ([content], {content["sha"]: "success"}, 0),
            ([content, signed], {content["sha"]: "success"}, 1),
            ([content, signed], {signed["sha"]: "success"}, 0),
            ([content, signed, later], {signed["sha"]: "success"}, 1),
            ([content, spoofed], {content["sha"]: "success"}, 1),
            ([content, renamed], {content["sha"]: "success"}, 1),
            ([content, mixed], {content["sha"]: "success"}, 1),
            ([content, traversal], {content["sha"]: "success"}, 1),
            ([signed], {signed["sha"]: "success"}, 1),
        ]
        for commits, statuses, expected in cases:
            with self.subTest(commits=[x["sha"] for x in commits], statuses=statuses, expected=expected):
                head = commits[-1]["sha"]
                result, _, _ = self.run_workflow("required", commits, changed=content["files"],
                                                 roots={head: [ROOT], BASE: [ROOT]}, statuses=statuses)
                self.assertEqual(result.returncode, expected, result.stdout + result.stderr)

    def test_successful_old_status_does_not_cover_deleted_or_renamed_skill(self):
        content = commit("a" * 40, ROOT + "/SKILL.md")
        renamed = commit("b" * 40, "docs/retired.md", previous=ROOT + "/SKILL.md")
        result, _, _ = self.run_workflow("required", [content, renamed], roots={BASE: [ROOT]},
                                         statuses={content["sha"]: "success"})
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)

    def test_stale_workflow_and_upstream_bot_exemptions_are_preserved(self):
        item = commit("a" * 40, ROOT + "/SKILL.md")
        result, _, _ = self.run_workflow("required", [item], run_sha="b" * 40)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("stale head", result.stdout)
        result, _, _ = self.run_workflow("required", [item], head_ref="automated/sync-skills", fork=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        result, _, _ = self.run_workflow("required", [item], head_ref="automated/sync-skills", fork=True)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)

    def test_pending_validation_still_times_out(self):
        item = commit("a" * 40, ROOT + "/SKILL.md")
        result, _, _ = self.run_workflow("required", [item], statuses={item["sha"]: "pending"})
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("timeout", result.stdout)


if __name__ == "__main__":
    unittest.main()
