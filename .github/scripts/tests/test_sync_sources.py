# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA Corporation & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for the upstream skill moves in #1129."""

import unittest
from pathlib import Path

import yaml

COMPONENTS = Path(__file__).resolve().parents[3] / "components.d"


class SyncSourcesTest(unittest.TestCase):
    def test_signed_release_paths(self):
        # Signed skill directories in the upstream release trees.
        for slug, ref, paths in (
            ("bionemo-codonfm", "v1.1", {
                "skills/codonfm-setup", "skills/codonfm-embed",
                "skills/codonfm-score", "skills/codonfm-finetune",
            }),
            ("nemoclaw", "v0.0.123", {"skills/nemoclaw-user-guide"}),
        ):
            with self.subTest(component=slug):
                config = yaml.safe_load((COMPONENTS / f"{slug}.yml").read_text())
                self.assertEqual(config.get("ref", "main"), ref)
                self.assertEqual({s["path"].rstrip("/") for s in config["skills"]}, paths)

    def test_deepstream_calibration_is_consolidated(self):
        config = yaml.safe_load((COMPONENTS / "deepstream.yml").read_text())
        calibration = [
            (s["path"].rstrip("/"), s["catalog_dir"])
            for s in config["skills"] if s["path"].startswith("skills/amc-")
        ]
        self.assertEqual(calibration, [
            ("skills/amc-run-auto-calibration", "amc-run-auto-calibration"),
        ])
