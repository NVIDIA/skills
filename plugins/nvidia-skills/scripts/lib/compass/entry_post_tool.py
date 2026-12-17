# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""tool.after entry for the post-result channel: ``launch.py --host <id> post_tool``.

Two host-neutral jobs, each enabled by the adapter's declared capabilities, return at most one
``inject_context`` effect that the adapter renders on the tool result:

1. Advice delivery (``advise_channel: post_result``). On hosts whose pre-tool hook cannot add context
   beside an allowed call, ``entry_guard`` queues its advice in the session state under the tool-call id
   (or the turn id when the host sends no call id); this entry takes it exactly once on the matching
   tool.after (``Session.take_advice``).
2. Note delivery (``prompt_channel: post_result``). On hosts whose prompt hook cannot add context (Cursor),
   ``entry_prompt`` routes the prompt from the prompt hook's own payload and queues the note under
   ``note:<turn id>``; the first tool.after of that turn takes it once. This entry never reads a prompt,
   a transcript or any chat history.

Hosts that declare neither (Claude Code, Codex) do not register this entry. Never raises past the launcher.
"""
from __future__ import annotations

import time

from . import contract, hookio, session
from .adapters.base import POST_RESULT

NOTE_KEY_PREFIX = "note:"


def advice_key(event) -> str | None:
    """The key that pairs a tool.before with its tool.after: the tool-call id, else the turn id, else None."""
    call_id = event.tool.call_id if event.tool is not None else None
    if call_id:
        return "call:" + call_id
    if event.turn_id:
        return "turn:" + event.turn_id
    return None


def note_key(event) -> str | None:
    """The key that pairs a prompt with the first tool.after of its turn: ``note:<turn id>``, else None."""
    return NOTE_KEY_PREFIX + event.turn_id if event.turn_id else None


def _session(event, adapter):
    root = hookio.private_data_dir(agent=adapter.id)
    return session.Session(event.session_id, root=root) if root is not None else None


def handle(event, adapter) -> list:
    caps = adapter.capabilities
    if not event.session_id:
        return []
    if caps.advise_channel != POST_RESULT and caps.prompt_channel != POST_RESULT:
        return []
    sess = _session(event, adapter)
    if sess is None:
        return []
    texts = []
    if caps.advise_channel == POST_RESULT:
        advice = sess.take_advice(advice_key(event))
        if advice:
            texts.append(advice)
    if caps.prompt_channel == POST_RESULT:
        note = sess.take_advice(note_key(event))
        if note:
            texts.append(note)
    return [contract.inject_context("\n\n".join(texts))] if texts else []


def queue_advice(event, adapter, text) -> bool:
    """Called by ``entry_guard`` on a post_result host: queue ``text`` for this call's tool.after."""
    key = advice_key(event)
    if key is None or not event.session_id:
        return False
    sess = _session(event, adapter)
    return sess is not None and sess.queue_advice(key, text, time.time())


def queue_note(event, adapter, text) -> bool:
    """Called by ``entry_prompt`` on a host with ``prompt_channel: post_result``: queue the note for the turn."""
    key = note_key(event)
    if key is None or not event.session_id:
        return False
    sess = _session(event, adapter)
    return sess is not None and sess.queue_advice(key, text, time.time())
