# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Skill Finder hook library. Standard library only; see docs/implementation/build-plan.md.

``IMPORT_WALL`` is the wall clock when the hook process first imported this package; ``route.process_elapsed_ms``
falls back to it where the operating system does not expose the process start time (roadmap 0.3.6 step A7).
"""
import time as _time

IMPORT_WALL = _time.time()
