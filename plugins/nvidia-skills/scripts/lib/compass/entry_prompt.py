# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prompt entry: ``launch.py prompt`` calls ``main(event)``.

Reads ``prompt``, workspace ``cwd`` (or Cursor ``workspace_roots``) and ``session_id`` (or Cursor
``conversation_id``) from the prompt hook's own payload, calls ``compass.route.route`` and returns
one ``inject_context`` effect or none, which the host adapter renders (``compass.adapters``).
Only the current prompt is used: no transcript, chat history or earlier prompt is read.
Claude Code and Codex receive the note only as ``hookSpecificOutput.additionalContext``; no ``systemMessage`` is set.
On a host with ``prompt_channel: post_result`` (Cursor) the note is queued for the first tool result of the turn
(``entry_post_tool.queue_note``) and no effect is returned; without a turn id the prompt gets no note.
It never returns ``decision: "block"`` or ``continue: false`` and never raises past the launcher's fail-open boundary.
"""

from __future__ import annotations

import os

from . import adapters, contract, entry_post_tool, route
from .adapters.base import POST_RESULT


def handle(event, adapter) -> list:
    """prompt.submitted: route the prompt; one ``inject_context`` effect when a note applies."""
    if not isinstance(event.prompt, str):
        return []
    queued = adapter.capabilities.prompt_channel == POST_RESULT
    if queued and not (event.turn_id and event.session_id):
        return []
    cwd = event.cwd if event.cwd is not None else os.getcwd()
    session_id = event.session_id if event.session_id is not None else "unknown"
    result = route.route(event.prompt, cwd, session_id, agent=adapter.id, live_shortlist=True)
    if not result.context_text:
        return []
    if queued:
        entry_post_tool.queue_note(event, adapter, result.context_text)
        return []
    return [contract.inject_context(result.context_text)]


def main(event) -> dict:
    """Pre-adapter entry point: sniff the host from the payload and environment, then dispatch."""
    if not isinstance(event, dict):
        return {}
    return adapters.dispatch(adapters.sniff(event), "prompt", event, handle, host_source="sniffed")
