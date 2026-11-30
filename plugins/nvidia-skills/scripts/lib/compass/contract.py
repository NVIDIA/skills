# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Canonical hook contract between host adapters and the Compass core: ``compass.event/1`` in, effects out.

An adapter (``compass.adapters``) turns one host hook payload into an ``Event`` and renders the core's
list of ``Effect`` values back into that host's output JSON, so the core never reads host payloads or
writes host JSON.
The JSON forms are ``docs/implementation/contracts/compass-event.schema.json`` and
``compass-effects.schema.json``; the major version is an integer (``SCHEMA_MAJOR``) and fields are only
ever added, never renamed or retyped, within a major.

Events: ``session.started``, ``prompt.submitted``, ``tool.before``, ``tool.after``.
Tool kinds: ``shell``, ``write``, ``edit``, ``read``, ``patch`` (apply_patch-style edits of one or more files),
``process`` (start or drive a long-running process), and ``other`` for any tool the adapter cannot map.
The core reads only the canonical tool fields ``command`` and ``workdir`` (shell, process), ``path`` and
``content`` (write: the whole file; edit: the replacement text; read: the path only) and ``patch`` (patch),
never the host tool name or input (issue D3); ``name`` and ``input`` are kept for logs and fixtures.
Effects: ``inject_context``, ``deny_tool``, ``advise_tool``, ``noop`` (the four core effects), plus
``reload_skills`` (ask the host to rescan skill folders), which Claude Code consumes today and which adapters
without the feature drop.
There is no effect that approves a tool call: since plugin 0.3.7 the host's own permission mode decides every call.

Public API:
    SCHEMA_ID, SCHEMA_MAJOR, EVENTS, TOOL_KINDS, EFFECT_KINDS, ENTRY_EVENTS
    Host(id, version=None), Tool(name, kind, input, ...canonical fields), Event(...)
    Effect(kind, text=None)
    inject_context(text), deny_tool(reason), advise_tool(text), reload_skills(), noop()
    Event.to_dict() -> dict    JSON form; ``None`` fields are omitted.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

SCHEMA_MAJOR = 1
SCHEMA_ID = "compass.event/%d" % SCHEMA_MAJOR

SESSION_STARTED = "session.started"
PROMPT_SUBMITTED = "prompt.submitted"
TOOL_BEFORE = "tool.before"
TOOL_AFTER = "tool.after"
EVENTS = (SESSION_STARTED, PROMPT_SUBMITTED, TOOL_BEFORE, TOOL_AFTER)

# Launcher entry name (scripts/launch.py <entry>) to canonical event.
ENTRY_EVENTS = {
    "session_start": SESSION_STARTED,
    "prompt": PROMPT_SUBMITTED,
    "guard": TOOL_BEFORE,
    "post_tool": TOOL_AFTER,
}

SHELL, WRITE, EDIT, READ, PATCH, PROCESS, OTHER = "shell", "write", "edit", "read", "patch", "process", "other"
TOOL_KINDS = (SHELL, WRITE, EDIT, READ, PATCH, PROCESS, OTHER)
# Kinds that change the workspace or run code: the guard inspects them.
MUTATING_KINDS = frozenset({SHELL, WRITE, EDIT, PATCH, PROCESS})

INJECT_CONTEXT = "inject_context"
DENY_TOOL = "deny_tool"
ADVISE_TOOL = "advise_tool"
NOOP = "noop"
RELOAD_SKILLS = "reload_skills"
EFFECT_KINDS = (INJECT_CONTEXT, DENY_TOOL, ADVISE_TOOL, NOOP, RELOAD_SKILLS)


@dataclass(frozen=True)
class Host:
    id: str
    version: str | None = None


@dataclass(frozen=True)
class Tool:
    """One tool call. ``kind`` and the canonical fields are what the core reads; ``name`` and ``input`` are the host's own.

    ``call_id`` is the host's id for this tool call when it sends one; the post-result advice channel uses it
    to deliver advice computed on ``tool.before`` on the matching ``tool.after``.
    """
    name: Any
    kind: str
    input: Any = None
    background: bool = False
    call_id: str | None = None
    command: str | None = None
    workdir: str | None = None
    path: str | None = None
    content: str | None = None
    patch: str | None = None

    CANONICAL = ("call_id", "command", "workdir", "path", "content", "patch")


@dataclass(frozen=True)
class Event:
    """One hook call. ``cwd`` and ``session_id`` are None when the host sent none; entries apply defaults.

    ``turn_id`` is the host's id for the current user turn when it sends one.
    ``payload`` is the raw host payload, kept only so an entry can hand it back to the same adapter
    (``Adapter.turn_prompt``); the core never reads it and it is not part of the JSON form.
    """
    event: str
    host: Host
    session_id: str | None = None
    cwd: str | None = None
    prompt: Any = None
    tool: Tool | None = None
    trigger: Any = None
    turn_id: str | None = None
    schema: str = SCHEMA_ID
    payload: Any = field(default=None, compare=False, repr=False)

    def to_dict(self) -> dict:
        out: dict[str, Any] = {"schema": self.schema, "event": self.event,
                               "host": {"id": self.host.id}}
        if self.host.version is not None:
            out["host"]["version"] = self.host.version
        for key in ("session_id", "cwd", "prompt", "trigger", "turn_id"):
            value = getattr(self, key)
            if value is not None:
                out[key] = value
        if self.tool is not None:
            tool: dict[str, Any] = {"name": self.tool.name, "kind": self.tool.kind}
            if self.tool.input is not None:
                tool["input"] = self.tool.input
            if self.tool.background:
                tool["background"] = True
            for key in Tool.CANONICAL:
                value = getattr(self.tool, key)
                if value is not None:
                    tool[key] = value
            out["tool"] = tool
        return out


@dataclass(frozen=True)
class Effect:
    kind: str
    text: str | None = None

    def to_dict(self) -> dict:
        return {"kind": self.kind} if self.text is None else {"kind": self.kind, "text": self.text}


def inject_context(text):
    return Effect(INJECT_CONTEXT, text)


def deny_tool(reason):
    return Effect(DENY_TOOL, reason)


def advise_tool(text):
    return Effect(ADVISE_TOOL, text)


def reload_skills():
    return Effect(RELOAD_SKILLS)


def noop():
    return Effect(NOOP)


def first(effects, kind):
    """The first effect of ``kind`` in ``effects``, or None."""
    for eff in effects or ():
        if eff.kind == kind:
            return eff
    return None
