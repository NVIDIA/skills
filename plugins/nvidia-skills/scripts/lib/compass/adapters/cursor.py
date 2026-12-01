# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cursor adapter (Cursor CLI ``agent``, interactive and headless, and the desktop IDE; https://cursor.com/docs/hooks).

Wire format: Cursor hook payloads carry ``conversation_id``, ``generation_id``, ``cursor_version``,
``workspace_roots`` and camelCase ``hook_event_name``; outputs are top-level ``additional_context``,
``permission`` (Compass sends only ``deny``, with ``user_message`` and ``agent_message``), and ``continue``.
Session start sends no ``source``, so a non-empty payload without one counts as ``startup``.
Data lives in ``$COMPASS_DATA_DIR``, else ``$CURSOR_PLUGIN_DATA``, else ``<cursor home>/plugins/data/...``,
and options come from ``CURSOR_PLUGIN_OPTION_*`` and ``<data>/config.json``.
Cursor never reads Claude Code's ``CLAUDE_PLUGIN_DATA`` or ``CLAUDE_PLUGIN_OPTION_*`` (ISSUES.md B6): Cursor's
hook environment builder (Cursor CLI 2026.11.22, Desktop 3.29.15) sets ``CURSOR_PROJECT_DIR``,
``CURSOR_VERSION``, ``CURSOR_USER_EMAIL``, ``CURSOR_TRANSCRIPT_PATH``, ``CLAUDE_PROJECT_DIR``,
``CURSOR_PLUGIN_ROOT`` and ``CLAUDE_PLUGIN_ROOT`` only, so either name could only be inherited from a Claude
Code session's shell, and reading it wrote Cursor state into Claude Code's data folder.

Prompt source (plugin 0.3.7, Product Legal review): the prompt is read only from the ``prompt`` field of the
``beforeSubmitPrompt`` payload (https://cursor.com/docs/hooks). The adapter never opens Cursor's transcript
file, ``transcript_path``, ``$CURSOR_TRANSCRIPT_PATH`` or the chat ``store.db``; a payload without a ``prompt``
or a ``generation_id`` gets no note.

Prompt channel ``post_result``: ``beforeSubmitPrompt`` output accepts only ``continue`` and ``user_message``, so it
cannot add context. ``entry_prompt`` therefore routes the prompt there and queues the note in the session state
under ``note:<generation_id>``; ``entry_post_tool`` takes it once on the first ``postToolUse`` or
``postToolUseFailure`` of the same generation and returns it as ``additional_context``. The note text is queued,
never the prompt. Known consequences: a turn with no tool call shows no note, and Cursor CLI builds that do not
fire plugin ``beforeSubmitPrompt`` hooks (observed on Cursor CLI 2026.11.22) show none either.
"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

from .. import contract, hookio
from .base import CLAUDE_TOOL_KINDS, POST_RESULT, Adapter, Options, home_dir


def _cursor_home(env=None) -> Path:
    source = os.environ if env is None else env
    cfg = source.get("CURSOR_CONFIG_DIR", "").strip()
    return Path(cfg).expanduser() if cfg else (home_dir(env) / ".cursor")


class CursorAdapter(Adapter):
    id = hookio.CURSOR
    name = "cursor"
    hooks_file = "cursor-hooks.json"
    capabilities = replace(
        Adapter.capabilities,
        # beforeSubmitPrompt cannot add context (https://cursor.com/docs/hooks), so the note it routes is
        # queued and delivered on the first tool result of the same generation.
        can_inject_prompt_context=False,
        prompt_channel=POST_RESULT,
        # sessionStart output has no skill-rescan field; Cursor scans .cursor/skills itself.
        can_reload_skills=False,
        timeout_s={"session_start": 5, "prompt": 5, "guard": 3, "post_tool": 10},
        tested_versions=("3.29.15",),
    )
    tool_kinds = dict(CLAUDE_TOOL_KINDS, Shell=contract.SHELL, StrReplace=contract.EDIT)

    # ---------------------------------------------------------------- input
    def host_version(self, payload):
        version = payload.get("cursor_version")
        return version if isinstance(version, str) and version.strip() else None

    def trigger_of(self, payload):
        if payload and "source" not in payload:
            return "startup"
        return payload.get("source")

    def turn_id_of(self, payload):
        value = payload.get("generation_id")
        return value if isinstance(value, str) and value else None

    # --------------------------------------------------------------- output
    def render_session_start(self, reload, text):
        return {"additional_context": hookio.cap(text)} if text else {}

    def render_prompt_context(self, text):
        # beforeSubmitPrompt has no context field; the note travels on the tool result (entry_post_tool).
        return {"continue": True} if text else {}

    def render_deny(self, reason):
        capped = hookio.cap(reason)
        return {"permission": "deny", "user_message": capped, "agent_message": capped}

    def render_pre_tool_context(self, text):
        return {"additional_context": hookio.cap(text)} if text else {}

    def render_post_tool_context(self, text):
        return {"additional_context": hookio.cap(text)} if text else {}

    # ---------------------------------------------------------- environment
    def paths(self, env=None):
        return replace(super().paths(env=env), data_env=("CURSOR_PLUGIN_DATA",),  # never CLAUDE_PLUGIN_DATA (B6)
                       default_data_dir=_cursor_home(env) / "plugins" / "data" / hookio.DATA_FOLDER,
                       skill_dir=".cursor/skills",
                       # G1: every folder Cursor loads skills from (https://cursor.com/docs/context/skills).
                       skill_roots_cwd=((".cursor", "skills"), (".claude", "skills"), (".agents", "skills")),
                       skill_roots_home=((".cursor", "skills"), (".agents", "skills"), (".claude", "skills"),
                                         (".codex", "skills")))

    def options(self):
        return Options(env_prefixes=("CURSOR_PLUGIN_OPTION_",), reads_config_file=True)  # B6


ADAPTER = CursorAdapter
