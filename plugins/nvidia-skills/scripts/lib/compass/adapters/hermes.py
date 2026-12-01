# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hermes Agent adapter (NousResearch Hermes Agent; https://hermes-agent.nousresearch.com/docs/user-guide/features/hooks).

Hermes runs Python plugins inside its gateway process. The shipped plugin (``plugins/nvidia-skills/hermes/``)
keeps the core out of that process: each hook callback serializes the Hermes keyword arguments it needs as one
JSON object and runs ``launch.py --host hermes --schema 1 <entry>``; this adapter reads that object and renders
the effects as the value the callback returns. Observed on Hermes v0.23.3 (commit caafe538):

    Hermes hook            entry          payload keys (Hermes names)                         callback return
    on_session_start       session_start  session_id, model, platform                         ignored by Hermes
    pre_llm_call           prompt         session_id, turn_id, user_message (str or parts)    {"context": text}
    pre_tool_call          guard          tool_name, args, tool_call_id, turn_id, session_id  deny: {"action": "block", ...}
    post_tool_call         (not used)     since plugin 0.3.7 no entry runs after a tool call

The plugin adds ``cwd`` (``agent.runtime_cwd.resolve_agent_cwd``, the published plugin API), ``hermes_version`` and
``hook``. Hermes sends no ``cwd`` itself, and ``on_session_start`` fires only on the first turn of a new session,
never on resume.

Undocumented or surprising behaviour, observed on v0.23.3:
    - ``pre_tool_call`` cannot carry advice beside an allowed call (issue G16). Since plugin 0.3.7 (Product Legal
      review) the plugin no longer registers ``transform_tool_result`` and never appends text to a tool result:
      the note reaches the model only through ``pre_llm_call`` context, and the guard's optional ``advise`` text
      is dropped on Hermes (``can_advise_tool: false``); ``refuse`` still blocks through ``pre_tool_call``;
    - a ``pre_tool_call`` callback that raises or outlives ``plugins.hook_callback_timeout`` (default 30 s) fails
      closed and blocks the tool, so the plugin catches every exception and runs the core under a shorter
      timeout (G19);
    - ``approve`` escalates a call to the human approval gate; the plugin never returns it, and since plugin 0.3.7
      no adapter can render an approval; Hermes does not gate file reads;
    - Hermes loads skills from ``$HERMES_HOME/skills`` (default ``~/.hermes/skills``), so that folder is a skill
      root (G15), read only for the ``[installed]`` mark; project skills under ``.hermes/skills`` and ``.agents/skills`` load only from trusted roots.

Deny renders as ``{"permission": "deny", "message": reason}``; the plugin turns it into Hermes's
``{"action": "block", "message": reason}``, the only output the plugin rewrites, because the cross-host
conformance kit forbids the word ``block`` in any adapter output (it guards against blocking a prompt).
Options come only from ``<data>/config.json``: the plugin passes no option variables, so gateway profiles cannot
leak settings into each other through the shared process environment.
"""
from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

from .. import contract, hookio
from .base import Adapter, Options, Paths, home_dir, text_or_none

HERMES_TOOL_KINDS = {
    "terminal": contract.SHELL,
    "write_file": contract.WRITE,
    "patch": contract.EDIT,
    "read_file": contract.READ,
}
_DEFAULT_HOME_PARTS = (".hermes",)
DATA_SUBDIR = "plugin-data"


def hermes_home(env=None) -> Path:
    """``$HERMES_HOME`` (the plugin passes the active profile's home), else ``~/.hermes``."""
    source = os.environ if env is None else env
    raw = source.get("HERMES_HOME", "").strip()
    return Path(raw).expanduser() if raw else home_dir(env).joinpath(*_DEFAULT_HOME_PARTS)


def _home_relative_parts(path: Path, home: Path | None = None):
    """``path`` as components under the home directory, or None when it lies outside it."""
    base = os.path.abspath(str(home)) if home is not None else os.path.abspath(os.path.expanduser("~"))
    rel = os.path.relpath(os.path.abspath(str(path)), base)
    if rel == os.curdir or rel.startswith(os.pardir) or os.path.isabs(rel):
        return None
    return tuple(Path(rel).parts)


def _prompt_text(message):
    """The text of a Hermes user message: a string, or the text parts of a multimodal list."""
    if isinstance(message, str):
        return message
    if isinstance(message, list):
        parts = [p.get("text") for p in message if isinstance(p, dict) and p.get("type") == "text"]
        text = "\n".join(p for p in parts if isinstance(p, str))
        return text or None
    return None


class HermesAdapter(Adapter):
    id = "hermes"
    name = "hermes"
    hooks_file = None   # in-process Hermes plugin that calls launch.py by subprocess
    capabilities = replace(
        Adapter.capabilities,
        can_advise_tool=False,   # no tool-result channel since 0.3.7; advice is dropped, never appended
        can_reload_skills=False,
        timeout_s={"session_start": 5, "prompt": 5, "guard": 3},
        tested_versions=("0.23.3",),
    )
    tool_kinds = HERMES_TOOL_KINDS

    # ---------------------------------------------------------------- input
    def host_version(self, payload):
        return text_or_none(payload.get("hermes_version")) or None

    def trigger_of(self, payload):
        # on_session_start fires only on the first turn of a new session and sends no source.
        source = payload.get("source")
        return source if source is not None else ("startup" if payload else None)

    def call_id_of(self, payload):
        return text_or_none(payload.get("tool_call_id")) or None

    def background_of(self, payload) -> bool:
        args = payload.get("args")
        return isinstance(args, dict) and args.get("background") is True

    def canonical_fields(self, kind, name, tool_input) -> dict:
        """terminal: ``command`` and ``workdir``; write_file: ``path`` and ``content``; patch: ``path`` and
        ``new_string`` as ``content``; read_file: ``path``."""
        if not isinstance(tool_input, dict):
            return {}
        if kind == contract.SHELL:
            return {"command": text_or_none(tool_input.get("command")),
                    "workdir": text_or_none(tool_input.get("workdir"))}
        path = text_or_none(tool_input.get("path"))
        if kind == contract.WRITE:
            return {"path": path, "content": text_or_none(tool_input.get("content"))}
        if kind == contract.EDIT:
            return {"path": path, "content": text_or_none(tool_input.get("new_string"))}
        if kind == contract.READ:
            return {"path": path}
        return {}

    def tool_of(self, event_name, payload) -> contract.Tool:
        name = payload.get("tool_name")
        tool_input = payload.get("args")
        kind = self.tool_kind(name)
        background = event_name == contract.TOOL_AFTER and self.background_of(payload)
        return contract.Tool(name, kind, tool_input, background, call_id=self.call_id_of(payload),
                             **self.canonical_fields(kind, name, tool_input))

    def normalize_in(self, event_name, payload):
        event = super().normalize_in(event_name, payload)
        if event_name == contract.PROMPT_SUBMITTED:
            message = payload.get("user_message") if isinstance(payload, dict) else None
            event = replace(event, prompt=_prompt_text(message))
        return event

    # --------------------------------------------------------------- output
    def delivery(self, event_name, effect_kind):
        if event_name == contract.SESSION_STARTED and effect_kind == contract.INJECT_CONTEXT:
            return "dropped"     # Hermes ignores what on_session_start returns
        return super().delivery(event_name, effect_kind)

    def render_session_start(self, reload, text):
        return {}

    def render_prompt_context(self, text):
        return {"context": hookio.cap(text)} if text else {}

    def render_deny(self, reason):
        return {"permission": "deny", "message": hookio.cap(reason)}

    def render_pre_tool_context(self, text):
        return {}

    def render_post_tool_context(self, text):
        return {}   # no tool-result channel since 0.3.7: nothing is ever appended to a tool result

    # ---------------------------------------------------------- environment
    def paths(self, env=None):
        hhome = hermes_home(env)
        home_skills = _home_relative_parts(hhome, home=home_dir(env))
        return Paths(
            data_env=(),
            default_data_dir=hhome / DATA_SUBDIR / hookio.DATA_FOLDER,
            # Hermes loads skills only from HERMES_HOME/skills, never from the workspace, so pinned installs keep the
            # shared .claude/skills folder; the directive names the absolute SKILL.md path the model reads.
            skill_dir=".claude/skills",
            skill_roots_cwd=((".claude", "skills"), (".agents", "skills"), (".hermes", "skills")),
            skill_roots_home=((home_skills + ("skills",)) if home_skills else (_DEFAULT_HOME_PARTS + ("skills",)),),
        )

    def options(self):
        return Options(env_prefixes=(), reads_config_file=True)


ADAPTER = HermesAdapter
