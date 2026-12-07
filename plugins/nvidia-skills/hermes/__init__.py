# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA Skill Finder plugin for Hermes Agent (tested on v0.23.3).

Install by linking this folder into the active Hermes home, so the plugin finds the core next to it:

    ln -s <repo>/plugins/nvidia-skills/hermes "$HERMES_HOME/plugins/nvidia-skills"

Each hook callback runs the neutral core in a child process and never imports it:

    <python> -B <plugin root>/scripts/launch.py --host hermes --schema 1 <entry>

with one JSON object on stdin (the Hermes keyword arguments the adapter reads, plus ``cwd``, ``hermes_version``
and ``hook``) and the rendered effect on stdout. All host knowledge lives in ``scripts/lib/compass/adapters/hermes.py``;
this file only moves data and enforces fail-open.

Hermes serves several profiles from one gateway process.
Running each hook in a child process lets it resolve paths and options from that profile's environment.

Fail open: Hermes blocks the tool when a ``pre_tool_call`` callback raises or outlives
``plugins.hook_callback_timeout``. Every callback here therefore catches every exception and returns None (no
effect), and every child runs under a deadline shorter than both the adapter's per-entry budget and 80 % of the
Hermes hook timeout, after which the child is killed and the callback returns None.

The child gets ``PATH``, ``HOME``, locale, ``TMPDIR``, the stage-log opt-in ``COMPASS_STAGE_LOG``, and
``HERMES_HOME`` set to the active Hermes profile. On Windows it also gets the system root and the variables
Python uses to find the Windows user profile. Provider keys stay in the gateway process (issue S1).
"""
from __future__ import annotations

import functools
import json
import os
import subprocess
import sys
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
LAUNCH = PLUGIN_ROOT / "scripts" / "launch.py"
HOST = "hermes"
SCHEMA = "1"
# Per-entry budgets in seconds; equal to HermesAdapter.capabilities.timeout_s.
BUDGET_S = {"session_start": 5.0, "prompt": 5.0, "guard": 3.0}
HERMES_TIMEOUT_SHARE = 0.8     # a child may use at most this share of plugins.hook_callback_timeout
HERMES_DEFAULT_TIMEOUT_S = 30.0
_ENV_KEEP = ("PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR", "COMPASS_STAGE_LOG")  # the last: user opt-in to the local stage log
if os.name == "nt":
    # Path.home() uses USERPROFILE or HOMEDRIVE/HOMEPATH on Windows. The child also needs its system DLL path.
    _ENV_KEEP += ("USERPROFILE", "HOMEDRIVE", "HOMEPATH", "SystemRoot")
_TOOL_KEYS = ("tool_name", "args", "session_id", "tool_call_id", "turn_id", "task_id", "conversation_id")
# Hermes keyword arguments forwarded per hook; conversation history and tool results are never sent.
PAYLOAD_KEYS = {
    "on_session_start": ("session_id", "model", "platform"),
    "pre_llm_call": ("session_id", "turn_id", "task_id", "user_message", "is_first_turn", "model", "platform"),
    "pre_tool_call": _TOOL_KEYS,
}
ENTRY_FOR_HOOK = {"on_session_start": "session_start", "pre_llm_call": "prompt", "pre_tool_call": "guard"}


@functools.lru_cache(maxsize=1)
def _hermes_version():
    """The running Hermes release, via ``hermes_cli.version_info.hermes_user_agent`` (published plugin API).

    ``hermes_cli.__version__`` reads only the install stamp and is ``0.0.0`` in a source install (v0.23.3).
    """
    try:
        from hermes_cli.version_info import hermes_user_agent
        version = hermes_user_agent("hermes").split("/", 1)[1].strip()
        return version or None
    except Exception:  # noqa: BLE001 - outside Hermes (tests) there is no version
        return None


def _hermes_home():
    """The active profile's home (``hermes_state.get_hermes_home``, published plugin API), else the environment."""
    try:
        from hermes_state import get_hermes_home
        return str(get_hermes_home())
    except Exception:  # noqa: BLE001
        raw = os.environ.get("HERMES_HOME", "").strip()
        return raw or str(Path.home() / ".hermes")


def _cwd():
    """The session's working directory (``agent.runtime_cwd.resolve_agent_cwd``, published plugin API)."""
    try:
        from agent.runtime_cwd import resolve_agent_cwd
        return str(resolve_agent_cwd())
    except Exception:  # noqa: BLE001
        return os.getcwd()


def hermes_hook_timeout():
    """Hermes's ``plugins.hook_callback_timeout`` in seconds (30 by default), or None when it is disabled (<= 0)."""
    try:
        from hermes_cli.config import load_config_readonly
        plugins = (load_config_readonly() or {}).get("plugins")
        raw = plugins.get("hook_callback_timeout") if isinstance(plugins, dict) else None
        value = HERMES_DEFAULT_TIMEOUT_S if raw is None else float(raw)
    except Exception:  # noqa: BLE001 - unreadable config: assume the documented default
        value = HERMES_DEFAULT_TIMEOUT_S
    return value if value > 0 else None


def budget(entry, hermes_timeout):
    """Seconds a child may run: the entry budget, capped at a share of the Hermes hook timeout."""
    out = BUDGET_S[entry]
    if hermes_timeout is not None:
        out = min(out, hermes_timeout * HERMES_TIMEOUT_SHARE)
    return out


def child_env(hermes_home):
    env = {name: os.environ[name] for name in _ENV_KEEP if os.environ.get(name)}
    env["HERMES_HOME"] = hermes_home
    return env


def _slim(value):
    """A multimodal user message keeps its text parts only, so image bytes never reach the child."""
    if isinstance(value, list):
        return [p for p in value if isinstance(p, dict) and p.get("type") == "text"]
    return value


def build_payload(hook, kwargs, cwd, version):
    """The JSON object the adapter reads for one Hermes hook call."""
    payload = {key: _slim(kwargs[key]) for key in PAYLOAD_KEYS[hook] if key in kwargs}
    payload.update(hook=hook, cwd=cwd)
    if version:
        payload["hermes_version"] = version
    return payload


def run_entry(entry, payload, *, timeout_s, env, launch=LAUNCH, python=sys.executable):
    """Run one core entry; the parsed dict it prints, or {} when it times out (the child is killed).

    Other failures raise and are turned into no effect by the callback wrapper.
    """
    cwd = payload.get("cwd")
    try:
        proc = subprocess.run([python, "-B", str(launch), "--host", HOST, "--schema", SCHEMA, entry],
                              input=json.dumps(payload, ensure_ascii=True, default=str), capture_output=True,
                              text=True, timeout=timeout_s, env=env,
                              cwd=cwd if isinstance(cwd, str) and os.path.isdir(cwd) else None)
    except subprocess.TimeoutExpired:
        return {}
    out = json.loads(proc.stdout.strip() or "{}")
    return out if isinstance(out, dict) else {}


def call(hook, kwargs):
    """Build the payload for ``hook``, run its entry, and return the rendered dict ({} on anything unexpected)."""
    entry = ENTRY_FOR_HOOK[hook]
    if not LAUNCH.is_file():
        return {}
    payload = build_payload(hook, kwargs, _cwd(), _hermes_version())
    return run_entry(entry, payload, timeout_s=budget(entry, hermes_hook_timeout()),
                     env=child_env(_hermes_home()), launch=LAUNCH)


def _fail_open(fn):
    """Return None instead of raising: a raising Hermes callback blocks the tool (pre_tool_call) or is logged."""
    def wrapper(**kwargs):
        try:
            return fn(**kwargs)
        except (Exception, SystemExit):  # noqa: BLE001 - never raise to Hermes
            return None
    wrapper.__name__ = fn.__name__
    wrapper.__doc__ = fn.__doc__
    return wrapper


@_fail_open
def on_session_start(**kwargs):
    call("on_session_start", kwargs)
    return None


@_fail_open
def pre_llm_call(**kwargs):
    context = call("pre_llm_call", kwargs).get("context")
    return {"context": context} if isinstance(context, str) and context.strip() else None


@_fail_open
def pre_tool_call(**kwargs):
    out = call("pre_tool_call", kwargs)
    message = out.get("message")
    if out.get("permission") == "deny" and isinstance(message, str) and message.strip():
        return {"action": "block", "message": message}
    return None


# No transform_tool_result: advice reaches the model only through pre_llm_call context and is never
# appended to a tool result. No post_tool_call either: nothing runs after a tool call.
HOOKS = {"on_session_start": on_session_start, "pre_llm_call": pre_llm_call, "pre_tool_call": pre_tool_call}


def register(ctx):
    for name, callback in HOOKS.items():
        ctx.register_hook(name, callback)


__all__ = ["register", "HOOKS", "build_payload", "budget", "child_env", "hermes_hook_timeout", "run_entry", "call"]
