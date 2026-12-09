# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hook input and output helpers shared by every Compass entry module.

Public API:
    MAX_CONTEXT_CHARS                      cap applied to every context or reason string (below Claude Code and Cursor's 10,000).
    PLUGIN_NAME, DATA_FOLDER               plugin id and data folder name from data/names.json (compass.names).
    getenv(name, default=None)             os.environ.get, plus former spellings of Compass's own variables (names).
    read_stdin_json(stream=None) -> dict   parse one JSON object from stdin; raises ValueError if it is not an object.
    data_dir(agent=None) -> Path           $COMPASS_DATA_DIR for every host, else the host adapter's data dir (adapter ``paths()``; Claude Code: $CLAUDE_PLUGIN_DATA, else ~/.claude/plugins/data/...); created 0700.
    agent_of(event) -> str                 "cursor", "codex" or "claude-code": the sniffing fallback when a hooks file passes no --host.
    session_id_of(event, default="unknown") -> str
    cwd_of(event, default=None, *, agent=None) -> str | None
    option_sources(agent=None) -> (prefixes, reads_config_file)
    option(name, default, choices=None, *, data_dir=None, agent=None)   adapter ``options()``: env prefixes, then config.json where the host reads one
    config_value(name, *, data_dir=None, agent=None)
    cap(text) -> str                       text cut to MAX_CONTEXT_CHARS characters and UTF-16 code units.
    session_start(reload_skills, additional_context=None) -> dict      Claude Code hook protocol renderers,
    prompt_context(text) -> dict                                         used by the adapters (``compass.adapters``);
    pre_tool_deny(reason) -> dict                                        hosts with another wire format (Cursor)
    pre_tool_context(text) -> dict                                       render in their adapter.
    post_tool_context(text) -> dict
    empty() -> dict                        {} (no output, the fail-open answer).

Output shapes follow https://code.claude.com/docs/en/hooks.
Compass never emits "ask", "allow", "block" or updatedInput: the host controls tool approval.
"""
import contextvars
import json
import math
import os
import stat
import sys
from pathlib import Path

try:
    from . import names
except ImportError:  # loaded standalone by directive.py, without the compass package
    import importlib.util as _importlib_util
    _names_spec = _importlib_util.spec_from_file_location("compass_names", Path(__file__).with_name("names.py"))
    names = _importlib_util.module_from_spec(_names_spec)
    _names_spec.loader.exec_module(names)

try:
    from . import private_dir as _private
except ImportError:  # loaded standalone, without the compass package
    import importlib.util as _importlib_util_pd
    _pd_spec = _importlib_util_pd.spec_from_file_location("compass_private_dir", Path(__file__).with_name("private_dir.py"))
    _private = _importlib_util_pd.module_from_spec(_pd_spec)
    _pd_spec.loader.exec_module(_private)

PLUGIN_NAME = names.PLUGIN_ID
DATA_FOLDER = names.DATA_FOLDER
getenv = names.getenv
CONFIG_FILE = "config.json"
MAX_CONTEXT_CHARS = 9_900
_MAX_CONFIG_BYTES = 65_536
_TRUNCATION_MARK = " [truncated]"
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}

CODEX = "codex"
CLAUDE_CODE = "claude-code"
CURSOR = "cursor"
CODEX_ONLY_ENV = "PLUGIN_ROOT"
CURSOR_ONLY_ENV = "CURSOR_PLUGIN_ROOT"
COMPASS_DATA_ENV = names.ENV_PREFIX + "_DATA_DIR"
CURSOR_HOOK_EVENTS = frozenset({
    "sessionStart", "sessionEnd", "beforeSubmitPrompt", "preToolUse", "postToolUse",
    "postToolUseFailure", "beforeShellExecution", "afterShellExecution", "beforeReadFile",
    "afterFileEdit", "beforeMCPExecution", "afterMCPExecution", "stop", "preCompact",
    "subagentStart", "subagentStop", "afterAgentResponse", "afterAgentThought",
    "beforeTabFileRead", "afterTabFileEdit",
})
_CURRENT_AGENT = contextvars.ContextVar("compass_current_agent", default=None)


def bind_agent(agent):
    """Bind ``agent`` as the default for ``data_dir()``, ``option()`` and output helpers in this hook call."""
    return _CURRENT_AGENT.set(agent)


def reset_agent(token):
    _CURRENT_AGENT.reset(token)


def _effective_agent(agent=None):
    if agent:
        return agent
    bound = _CURRENT_AGENT.get()
    if bound:
        return bound
    if os.environ.get(CURSOR_ONLY_ENV, "").strip():
        return CURSOR
    if os.environ.get(CODEX_ONLY_ENV, "").strip():
        return CODEX
    return CLAUDE_CODE


def read_stdin_json(stream=None):
    """Read the hook event object from stream (default sys.stdin)."""
    value = json.load(stream if stream is not None else sys.stdin)
    if not isinstance(value, dict):
        raise ValueError("hook_input_not_object")
    return value


def _adapter(agent):
    """The host adapter for ``agent`` (Claude Code's for unknown ids); imported lazily (cycle).

    ``directive.py`` can load this file standalone (no ``compass`` package), where the relative import fails;
    then None is returned and callers use the Claude Code values the adapter declares.
    """
    try:
        from . import adapters
    except ImportError:
        return None
    return adapters.get(agent) or adapters.get(CLAUDE_CODE)


_CLAUDE_DATA_ENV = "CLAUDE_PLUGIN_DATA"
_CLAUDE_OPTION_PREFIXES = ("CLAUDE_PLUGIN_OPTION_",)


def _claude_data_path():
    configured = os.environ.get(_CLAUDE_DATA_ENV, "").strip()
    return Path(configured) if configured else Path.home() / ".claude" / "plugins" / "data" / DATA_FOLDER


def _data_path(agent=None):
    """Resolve the plugin state directory path without creating it on disk."""
    override = (getenv(COMPASS_DATA_ENV) or "").strip()
    if override:
        return Path(override)
    adapter = _adapter(_effective_agent(agent))
    return adapter.paths().data_path() if adapter is not None else _claude_data_path()


def private_data_dir(data_dir=None, *, agent=None):
    """Return a validated state root, or None when the host cannot keep private state."""
    path = Path(data_dir) if data_dir is not None else _data_path(agent)
    try:
        ok, _ = _private.ensure_private_dir(path)
    except OSError:
        return None
    return path if ok else None


def data_dir(agent=None):
    """Return the plugin state directory: created 0700 when absent, tightened to 0700 when this user owns it and
    the group or others have any access (``private_dir.ensure_private_dir``, the stage log's rule too).

    A folder the rule refuses (a link, another user's folder) is still returned: the stage log refuses to write
    there on its own, and the session files keep working as before. Windows refuses an unsafe ACL or reparse point."""
    path = _data_path(agent=agent)
    ok, reason = _private.ensure_private_dir(path)
    if os.name == "nt" and not ok:
        raise _private.PrivateDirRefused(path, reason)
    return path


def has_explicit_data_env(agent=None):
    """True when $COMPASS_DATA_DIR or one of the host adapter's data-dir env vars is set and non-empty."""
    adapter = _adapter(_effective_agent(agent))
    env_names = adapter.paths().data_env if adapter is not None else (_CLAUDE_DATA_ENV,)
    return any((getenv(name) or "").strip() for name in (COMPASS_DATA_ENV,) + tuple(env_names))


def agent_of(event):
    """``cursor``, ``codex`` or ``claude-code``: which agent runs this hook, for the stage-log ``agent`` field.

    Cursor sends ``cursor_version`` and camelCase ``hook_event_name`` on every hook payload and exports
    ``CURSOR_PLUGIN_ROOT`` to plugin hooks; normal shells inside Cursor do not set ``CURSOR_PLUGIN_ROOT``.
    Codex puts ``turn_id`` in every turn-scoped payload (UserPromptSubmit, PreToolUse, PostToolUse) and
    exports the unprefixed ``PLUGIN_ROOT`` (beside ``CLAUDE_PLUGIN_ROOT``) to every plugin hook, SessionStart
    included; Claude Code sends neither (observed on Cursor 3.29.15, Codex 0.162.1 and Claude Code 2.1.325).
    """
    if isinstance(event, dict):
        cursor_ver = event.get("cursor_version")
        if isinstance(cursor_ver, str) and cursor_ver.strip():
            return CURSOR
        hook_name = event.get("hook_event_name")
        if isinstance(hook_name, str) and hook_name in CURSOR_HOOK_EVENTS:
            return CURSOR
        if isinstance(event.get("turn_id"), str):
            return CODEX
    if os.environ.get(CURSOR_ONLY_ENV, "").strip():
        return CURSOR
    return CODEX if os.environ.get(CODEX_ONLY_ENV, "").strip() else CLAUDE_CODE


def session_id_of(event, default="unknown"):
    """Session id from ``session_id`` (Claude Code, Codex, Cursor sessionStart) or ``conversation_id`` (Cursor turns)."""
    if isinstance(event, dict):
        for key in ("session_id", "conversation_id"):
            val = event.get(key)
            if isinstance(val, str) and val:
                return val
    return default


def cwd_of(event, default=None, *, agent=None):
    """Workspace path from ``cwd``, else Cursor's ``workspace_roots[0]`` or ``CURSOR_PROJECT_DIR``, else ``default``."""
    if isinstance(event, dict):
        if "cwd" in event:
            cwd = event.get("cwd")
            if cwd is not None and not isinstance(cwd, str):
                return default
            if isinstance(cwd, str) and cwd:
                return cwd
        roots = event.get("workspace_roots")
        if isinstance(roots, list):
            for item in roots:
                if isinstance(item, str) and item:
                    return item
    if (agent or agent_of(event)) == CURSOR:
        proj = os.environ.get("CURSOR_PROJECT_DIR", "").strip()
        if proj:
            return proj
    return default


def _read_config_file(root):
    """Read ``<root>/config.json`` as a dict without following symlinks or creating directories."""
    try:
        path = Path(root) / CONFIG_FILE
        fd = _private.open_file(path, os.O_RDONLY)
    except OSError:
        return {}
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > _MAX_CONFIG_BYTES:
            return {}
        data = os.read(fd, _MAX_CONFIG_BYTES + 1)
        if len(data) > _MAX_CONFIG_BYTES:
            return {}
        parsed = json.loads(data.decode("utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except (OSError, UnicodeDecodeError, ValueError):
        return {}
    finally:
        os.close(fd)


def config_value(name, *, data_dir=None, agent=None):
    """Raw option value from ``<data_dir>/config.json`` (case-insensitive key lookup), or None."""
    root = Path(data_dir) if data_dir is not None else _data_path(agent=agent)
    if not os.path.lexists(root) or private_data_dir(root) is None:
        return None
    cfg = _read_config_file(root)
    if not cfg:
        return None
    lower = name.lower()
    if lower in cfg:
        return cfg[lower]
    if name in cfg:
        return cfg[name]
    for k, v in cfg.items():
        if isinstance(k, str) and k.lower() == lower:
            return v
    return None


def _coerce_option(raw, default, choices):
    if isinstance(default, bool):
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, int) and raw in (0, 1):
            return bool(raw)
        if isinstance(raw, str):
            lowered = raw.strip().lower()
            if lowered in _TRUE:
                return True
            if lowered in _FALSE:
                return False
        return default
    if isinstance(default, (int, float)):
        if isinstance(raw, bool):
            return default
        if isinstance(raw, (int, float, str)):
            try:
                value = type(default)(raw.strip() if isinstance(raw, str) else raw)
            except (TypeError, ValueError):
                return default
            if isinstance(value, float) and not math.isfinite(value):
                return default
            return value
        return default
    if not isinstance(raw, str):
        return default
    text = raw.strip()
    if not text:
        return default
    if choices is not None and text not in choices:
        return default
    return text


def option_sources(agent=None):
    """``(env_prefixes, reads_config_file)`` of the host adapter's options (Claude Code's when none loads)."""
    adapter = _adapter(_effective_agent(agent))
    if adapter is None:
        return _CLAUDE_OPTION_PREFIXES, True
    opts = adapter.options()
    return tuple(opts.env_prefixes), bool(opts.reads_config_file)


def option(name, default, choices=None, *, data_dir=None, agent=None, env=None):
    """Read option ``name`` from the host adapter's env prefixes (Claude Code: ``CLAUDE_PLUGIN_OPTION_*``),
    then from ``<data>/config.json`` when the adapter declares one.

    ``env`` is the mapping holding the option variables (default ``os.environ``); only those variables are read."""
    upper = name.upper()
    eff = _effective_agent(agent)
    prefixes, reads_file = option_sources(eff)
    for prefix in prefixes:
        raw = getenv(prefix + upper, env=env)
        if raw is not None and raw.strip() != "":
            return _coerce_option(raw.strip(), default, choices)
    if not reads_file:
        return default
    file_val = config_value(name, data_dir=data_dir, agent=eff)
    if file_val is None or (isinstance(file_val, str) and file_val.strip() == ""):
        return default
    return _coerce_option(file_val, default, choices)


def _utf16_units(text):
    return len(text.encode("utf-16-le", errors="surrogatepass")) // 2


def _cap(text):
    text = str(text)
    if len(text) <= MAX_CONTEXT_CHARS and _utf16_units(text) <= MAX_CONTEXT_CHARS:
        return text
    budget = MAX_CONTEXT_CHARS - len(_TRUNCATION_MARK)
    prefix = text[:budget]
    while _utf16_units(prefix) > budget:
        excess = _utf16_units(prefix) - budget
        prefix = prefix[: max(0, len(prefix) - max(1, (excess + 1) // 2))]
    return prefix + _TRUNCATION_MARK


cap = _cap


def session_start(reload_skills, additional_context=None):
    out = {"hookEventName": "SessionStart"}
    if reload_skills:
        out["reloadSkills"] = True
    if additional_context:
        out["additionalContext"] = _cap(additional_context)
    if len(out) == 1:
        return {}
    return {"hookSpecificOutput": out}


def prompt_context(text):
    if not text:
        return {}
    return {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": _cap(text)}}


def pre_tool_deny(reason):
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": _cap(reason),
        }
    }


def pre_tool_context(text):
    if not text:
        return {}
    return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "additionalContext": _cap(text)}}


def post_tool_context(text):
    if not text:
        return {}
    return {"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": _cap(text)}}


def empty():
    return {}
