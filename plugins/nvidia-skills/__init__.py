# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hermes Agent entry point at the plugin root, for ``hermes plugins install NVIDIA/skills/plugins/nvidia-skills``.

Hermes loads a directory plugin from its ``plugin.yaml`` and ``__init__.py``; installing the plugin root (rather than
``hermes/``) keeps ``scripts/launch.py`` next to it, which the hooks run.
The hooks themselves live in ``hermes/__init__.py``; this file only re-exports its ``register``.
``plugin.yaml`` here is a copy of ``hermes/plugin.yaml`` (tests keep them identical).
Claude Code, Codex and Cursor ignore both files.
"""
from .hermes import register  # noqa: F401
