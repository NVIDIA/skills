# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import runpy
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image


SCRIPT = Path(__file__).resolve().parents[1] / "ue-run.py"
ssim_compare = runpy.run_path(str(SCRIPT))["ssim_compare"]


class SsimTests(unittest.TestCase):
    def test_brightened_patch_on_grayscale_ramp(self):
        baseline = np.tile(np.arange(32, dtype=np.uint8) * 8, (32, 1))
        current = baseline.copy()
        current[12:20, 12:20] += 32

        with tempfile.TemporaryDirectory() as directory:
            baseline_path = Path(directory) / "baseline.png"
            current_path = Path(directory) / "current.png"
            Image.fromarray(baseline).save(baseline_path)
            Image.fromarray(current).save(current_path)
            score = ssim_compare(str(baseline_path), str(current_path))["score"]

        # Reference: scikit-image 0.26.0 structural_similarity with data_range=255,
        # gaussian_weights=True, sigma=1.5, and use_sample_covariance=False.
        self.assertAlmostEqual(score, 0.89095563622601, delta=1e-10)


if __name__ == "__main__":
    unittest.main()
