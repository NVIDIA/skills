# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Codex adapter (CLI, IDE extension and desktop app, which share one runtime; https://learn.chatgpt.com/docs/hooks).

Codex speaks the Claude Code hook protocol with two differences that matter to Compass (issue B3,
experiments/harness-adapters/codex-cloud-ide/evidence/hook-runs.md, Codex 0.171.0, 0.171.0-alpha.13
and 0.167.0-alpha.4.1):
    - SessionStart output with ``reloadSkills`` is rejected as invalid, so ``reload_skills`` is dropped;
    - PreToolUse ``permissionDecision: "allow"`` is rejected without ``updatedInput``; since plugin 0.3.7 no
      adapter can render an approval, so the host's own permission flow decides every call.
Codex loads workspace skills from ``<cwd>/.agents/skills`` and edits files with ``apply_patch``, whose
``tool_input.command`` carries the patch text (canonical kind ``patch``).
"""
from dataclasses import replace

from .. import contract, hookio
from .base import CLAUDE_TOOL_KINDS, Adapter, text_or_none


class CodexAdapter(Adapter):
    id = hookio.CODEX
    name = "codex"
    hooks_file = "codex-hooks.json"
    capabilities = replace(
        Adapter.capabilities,
        can_reload_skills=False,
        tested_versions=("0.171.0", "0.171.0-alpha.13", "0.167.0-alpha.4.1"),
    )
    tool_kinds = dict(CLAUDE_TOOL_KINDS, apply_patch=contract.PATCH)

    def canonical_fields(self, kind, name, tool_input):
        if kind == contract.PATCH and isinstance(tool_input, dict):
            return {"patch": text_or_none(tool_input.get("command"))}
        return super().canonical_fields(kind, name, tool_input)

    def paths(self, env=None):
        return replace(super().paths(env=env), skill_dir=".agents/skills")


ADAPTER = CodexAdapter
