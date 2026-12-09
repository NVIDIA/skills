# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Emit one JSON reply, including when launch.py cannot be loaded."""

import contextlib
from pathlib import Path
import runpy
import sys


if __name__ == "__main__":
    try:
        # A damaged or incomplete launcher can print before raising or calling sys.exit(2).
        with contextlib.redirect_stdout(sys.stderr):
            reply = runpy.run_path(str(Path(__file__).with_name("launch.py")))["response"]()
    except BaseException:
        reply = "{}"
    print(reply)
