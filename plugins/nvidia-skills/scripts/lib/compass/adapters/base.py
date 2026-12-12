# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Adapter base: one host's codec (payload to ``compass.event/1``, effects to host JSON), paths, options and capabilities.

An adapter holds everything that differs per host, so the entries and the core stay host-neutral:
    normalize_in(entry_event, payload) -> Event      host payload to canonical event, tool kinds and fields included
    shape_out(event, effects) -> dict                canonical effects to the host's output JSON
    paths() -> Paths                                 data dir, workspace skill dir, skill roots
    options() -> Options                             where userConfig options are read from
    capabilities -> Capabilities                     the events and effects the host supports
    delivery(event_name, effect_kind) -> str         delivered, degraded or dropped for that effect
The module that defines an adapter exports it as ``ADAPTER``; ``compass.adapters`` finds it by file name.

The base class implements the Claude Code hook protocol (https://code.claude.com/docs/en/hooks); the output
renderers are the ``hookio`` helpers, so the bytes match the pre-adapter plugin exactly.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .. import contract, hookio

DELIVERED = "delivered"
DEGRADED = "degraded"
DROPPED = "dropped"

NATIVE_HOOK = "native_hook"
PRE = "pre"
POST_RESULT = "post_result"

# Claude Code tool names to canonical kinds (https://code.claude.com/docs/en/hooks#pretooluse-input).
CLAUDE_TOOL_KINDS = {
    "Bash": contract.SHELL,
    "Write": contract.WRITE,
    "Edit": contract.EDIT,
    "MultiEdit": contract.EDIT,
    "NotebookEdit": contract.EDIT,
    "Read": contract.READ,
}


def text_or_none(value):
    return value if isinstance(value, str) else None


def home_dir(env=None) -> Path:
    """Home directory from ``env["HOME"]`` when an explicit mapping is given, else ``Path.home()``."""
    if env is not None:
        raw = env.get("HOME", "").strip()
        if raw:
            return Path(raw)
    return Path.home()


@dataclass(frozen=True)
class Capabilities:
    """Declared host capabilities; ``adapters/capabilities.json`` is generated from these and checked by the kit."""
    can_inject_prompt_context: bool
    can_block_tool: bool
    can_advise_tool: bool
    advise_channel: str              # "pre" (context beside the tool decision) or "post_result" (on the tool result)
    can_reload_skills: bool
    fail_mode: str                   # "open": a hook error lets the prompt or tool continue
    timeout_s: dict                  # per entry, as set in the hooks file
    context_cap: int                 # characters (and UTF-16 units) Compass sends at most
    tested_versions: tuple           # host versions a real run covered
    rung: str = NATIVE_HOOK          # degradation-ladder rung this adapter delivers on
    prompt_channel: str = PRE        # "pre" (prompt hook adds context) or "post_result" (queued, first tool result of the turn)

    def to_dict(self) -> dict:
        return {
            "can_inject_prompt_context": self.can_inject_prompt_context,
            "can_block_tool": self.can_block_tool,
            "can_advise_tool": self.can_advise_tool,
            "advise_channel": self.advise_channel,
            "prompt_channel": self.prompt_channel,
            "can_reload_skills": self.can_reload_skills,
            "fail_mode": self.fail_mode,
            "timeout_s": dict(self.timeout_s),
            "context_cap": self.context_cap,
            "tested_versions": list(self.tested_versions),
            "rung": self.rung,
        }


@dataclass(frozen=True)
class Paths:
    data_env: tuple                  # env vars naming the plugin data dir, first non-empty wins
    default_data_dir: Path           # used when none of data_env is set
    skill_dir: str                   # workspace-relative folder the host loads skills from
    skill_roots_cwd: tuple           # workspace-relative folders the host loads skills from (read only, for [installed])
    skill_roots_home: tuple          # home-relative folders the host loads skills from (read only, for [installed])

    def data_path(self) -> Path:
        """``$COMPASS_DATA_DIR`` for every host, else the first set ``data_env``, else ``default_data_dir``."""
        for name in (hookio.COMPASS_DATA_ENV,) + tuple(self.data_env):
            value = (hookio.getenv(name) or "").strip()
            if value:
                return Path(value)
        return self.default_data_dir


@dataclass(frozen=True)
class Options:
    env_prefixes: tuple              # e.g. ("CLAUDE_PLUGIN_OPTION_",); OPTION name is upper-cased
    reads_config_file: bool          # also read <data>/config.json


# A cold Windows PowerShell process can take several seconds to start the command hook.
_HOOK_TIMEOUTS = {"session_start": 8, "prompt": 8}
_CLAUDE_SKILL_ROOTS_CWD = ((".claude", "skills"), (".agents", "skills"))
_CLAUDE_SKILL_ROOTS_HOME = ((".claude", "skills"),)


class Adapter:
    """Claude Code hook protocol; subclasses override what differs."""

    id = hookio.CLAUDE_CODE
    name = "claude-code"         # adapter name in the stage log (``adapter``)
    hooks_file = "hooks.json"    # under plugins/nvidia-skills/hooks/; None for in-process shims
    capabilities = Capabilities(
        can_inject_prompt_context=True,
        can_block_tool=True,
        can_advise_tool=True,
        advise_channel=PRE,
        can_reload_skills=True,
        fail_mode="open",
        timeout_s=_HOOK_TIMEOUTS,
        context_cap=hookio.MAX_CONTEXT_CHARS,
        tested_versions=("2.1.325",),
    )
    tool_kinds = CLAUDE_TOOL_KINDS

    # ---------------------------------------------------------------- input
    def host_version(self, payload) -> str | None:
        return None

    def tool_kind(self, name) -> str:
        return self.tool_kinds.get(name, contract.OTHER) if isinstance(name, str) else contract.OTHER

    def trigger_of(self, payload):
        return payload.get("source")

    def session_id_of(self, payload):
        return hookio.session_id_of(payload, default=None)

    def cwd_of(self, payload):
        return hookio.cwd_of(payload, default=None, agent=self.id)

    def call_id_of(self, payload):
        """The host's id for this tool call (Claude Code and Codex: ``tool_use_id``)."""
        return text_or_none(payload.get("tool_use_id")) or None

    def prompt_of(self, payload):
        """The text the user submitted, as the router should see it; a host that adds its own text overrides this."""
        return payload.get("prompt")

    def turn_id_of(self, payload):
        """The host's id for the current user turn (Codex: ``turn_id``); Claude Code sends none."""
        return text_or_none(payload.get("turn_id")) or None

    def background_of(self, payload) -> bool:
        """True when the tool call returned before its command finished (``ToolCall.background``)."""
        tool_input = payload.get("tool_input")
        if isinstance(tool_input, dict):
            if tool_input.get("run_in_background") is True:
                return True
            block_ms = tool_input.get("block_until_ms")
            if block_ms == 0 and not isinstance(block_ms, bool):
                return True
        response = payload.get("tool_response")
        return isinstance(response, dict) and bool(response.get("backgroundTaskId"))

    def canonical_fields(self, kind, name, tool_input) -> dict:
        """Canonical tool fields (``contract.Tool``) from the host's tool input, for the Claude Code input names.

        shell and process: ``command``, ``workdir`` (``cwd`` or ``working_directory``); write: ``path``
        (``file_path`` or ``path``) and the whole file as ``content`` (``content``, else ``contents``); edit:
        ``path`` and the replacement text ``new_string`` as ``content`` (MultiEdit and NotebookEdit send none,
        so the guard does not inspect them); read: ``path``; patch: ``patch``.
        """
        if not isinstance(tool_input, dict):
            return {}
        if kind in (contract.SHELL, contract.PROCESS):
            return {"command": text_or_none(tool_input.get("command")),
                    "workdir": text_or_none(tool_input.get("cwd") or tool_input.get("working_directory"))}
        if kind == contract.PATCH:
            return {"patch": text_or_none(tool_input.get("patch"))}
        path = text_or_none(tool_input.get("file_path") or tool_input.get("path"))
        if kind == contract.WRITE:
            content = tool_input.get("content")
            if content is None:
                content = tool_input.get("contents")
            return {"path": path, "content": text_or_none(content)}
        if kind == contract.EDIT:
            return {"path": path, "content": text_or_none(tool_input.get("new_string"))}
        if kind == contract.READ:
            return {"path": path}
        return {}

    def tool_of(self, event_name, payload) -> contract.Tool:
        name = payload.get("tool_name")
        tool_input = payload.get("tool_input")
        kind = self.tool_kind(name)
        background = event_name == contract.TOOL_AFTER and self.background_of(payload)
        return contract.Tool(name, kind, tool_input, background, call_id=self.call_id_of(payload),
                             **self.canonical_fields(kind, name, tool_input))

    def normalize_in(self, event_name: str, payload) -> contract.Event:
        payload = payload if isinstance(payload, dict) else {}
        host = contract.Host(self.id, self.host_version(payload))
        tool = trigger = prompt = turn_id = None
        if event_name == contract.SESSION_STARTED:
            trigger = self.trigger_of(payload)
        elif event_name == contract.PROMPT_SUBMITTED:
            prompt = self.prompt_of(payload)
            turn_id = self.turn_id_of(payload)
        else:
            tool = self.tool_of(event_name, payload)
            turn_id = self.turn_id_of(payload)
        return contract.Event(event=event_name, host=host, session_id=self.session_id_of(payload),
                              cwd=self.cwd_of(payload), prompt=prompt, tool=tool, trigger=trigger,
                              turn_id=turn_id, payload=payload)

    # --------------------------------------------------------------- output
    def delivery(self, event_name: str, effect_kind: str) -> str:
        caps = self.capabilities
        if effect_kind == contract.RELOAD_SKILLS:
            return DELIVERED if caps.can_reload_skills else DROPPED
        if effect_kind == contract.DENY_TOOL:
            return DELIVERED if caps.can_block_tool else DROPPED
        if effect_kind == contract.ADVISE_TOOL:
            if not caps.can_advise_tool:
                return DROPPED
            return DELIVERED if caps.advise_channel == PRE else DEGRADED
        if effect_kind == contract.INJECT_CONTEXT and event_name == contract.PROMPT_SUBMITTED:
            return DELIVERED if caps.can_inject_prompt_context else DROPPED
        if effect_kind == contract.INJECT_CONTEXT and event_name == contract.TOOL_AFTER:
            return DEGRADED   # context on a tool result arrives after the first model call of the turn
        return DELIVERED

    # Renderers for one host's JSON; a subclass with another wire format overrides these five.
    def render_session_start(self, reload, text):
        return hookio.session_start(reload, text)

    def render_prompt_context(self, text):
        return hookio.prompt_context(text)

    def render_deny(self, reason):
        return hookio.pre_tool_deny(reason)

    def render_pre_tool_context(self, text):
        return hookio.pre_tool_context(text)

    def render_post_tool_context(self, text):
        return hookio.post_tool_context(text)

    def shape_out(self, event: contract.Event, effects) -> dict:
        name = event.event
        inject = contract.first(effects, contract.INJECT_CONTEXT)
        if name == contract.SESSION_STARTED:
            reload = (contract.first(effects, contract.RELOAD_SKILLS) is not None
                      and self.delivery(name, contract.RELOAD_SKILLS) != DROPPED)
            return self.render_session_start(reload, inject.text if inject else None)
        if name == contract.PROMPT_SUBMITTED:
            # Rendered even where delivery is "dropped" (Cursor): the pre-adapter output is kept byte for byte,
            # and the stage log carries the drop.
            return self.render_prompt_context(inject.text) if inject and inject.text else hookio.empty()
        if name == contract.TOOL_BEFORE:
            deny = contract.first(effects, contract.DENY_TOOL)
            if deny is not None and self.delivery(name, contract.DENY_TOOL) != DROPPED:
                return self.render_deny(deny.text)
            advise = contract.first(effects, contract.ADVISE_TOOL)
            if advise is not None and self.delivery(name, contract.ADVISE_TOOL) == DELIVERED:
                return self.render_pre_tool_context(advise.text)
            return hookio.empty()
        if name == contract.TOOL_AFTER:
            return self.render_post_tool_context(inject.text) if inject and inject.text else hookio.empty()
        return hookio.empty()

    # ---------------------------------------------------------- environment
    def foreign_host(self) -> str | None:
        """The id of another host that is running this adapter's hooks file, or None.

        A non-None value makes ``dispatch`` return the host's empty output without running the entry, because the
        other host's own adapter already handles the call.
        """
        return None

    def paths(self, env=None) -> Paths:
        return Paths(
            data_env=("CLAUDE_PLUGIN_DATA",),
            default_data_dir=home_dir(env) / ".claude" / "plugins" / "data" / hookio.DATA_FOLDER,
            skill_dir=".claude/skills",
            skill_roots_cwd=_CLAUDE_SKILL_ROOTS_CWD,
            skill_roots_home=_CLAUDE_SKILL_ROOTS_HOME,
        )

    def options(self) -> Options:
        return Options(env_prefixes=("CLAUDE_PLUGIN_OPTION_",), reads_config_file=True)

    def declaration(self, env=None) -> dict:
        """The JSON row for ``capabilities.json``."""
        p = self.paths() if env is None else self.paths(env=env)
        o = self.options()
        return {
            "adapter": self.name,
            "hooks_file": self.hooks_file,
            "capabilities": self.capabilities.to_dict(),
            "tool_kinds": dict(sorted(self.tool_kinds.items())),
            "paths": {
                "data_env": list(p.data_env),
                "skill_dir": p.skill_dir,
                "skill_roots_cwd": ["/".join(r) for r in p.skill_roots_cwd],
                "skill_roots_home": ["/".join(r) for r in p.skill_roots_home],
            },
            "options": {"env_prefixes": list(o.env_prefixes), "reads_config_file": o.reads_config_file},
        }


ADAPTER = None   # the base module defines no host
