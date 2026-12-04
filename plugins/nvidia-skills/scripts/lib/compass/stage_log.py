# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stage log writer for Skill Finder hooks.

The stage log is off by default: ``log`` writes nothing, creates no
folder and no digest key unless the user turns it on with the environment variable ``COMPASS_STAGE_LOG=1``
or the plugin option ``stage_log`` (Claude Code userConfig, ``CLAUDE_PLUGIN_OPTION_STAGE_LOG``; Cursor and the
other hosts that read ``<data>/config.json``: ``"stage_log": true``). ``enabled()`` is the one check.
The log stays on the user's machine; the plugin never sends it anywhere.

When it is on, every hook call appends one JSON line to ``<data>/stage-log.jsonl``, where
``<data>`` is ``$CLAUDE_PLUGIN_DATA`` or, when that is unset, the fallback
directory the caller passes. This module validates required fields and allowed values using the standard library.

Prompt text is never written. A caller that has the prompt passes it as
``prompt=`` and, only while the log is on, the record gets ``prompt_digest``, the
hex HMAC-SHA256 of the UTF-8 prompt keyed with ``<data>/digest.key`` (32 random
bytes, created 0600 on first use, never logged or returned). ``log`` is the only
caller of ``prompt_digest`` in the plugin, so with the log off no key is created; the only prompt-derived data
then on disk is the session's suggested skill names (``session.record_suggested``).

No public function raises. Writers return ``False`` and readers return ``None``
or an error list on any failure, so a hook can never fail because of logging.

Privacy of the log:
    * ``stage-log.jsonl`` is created 0600 (``os.open`` with ``O_CREAT`` and the mode, never chmod after),
      and an existing log with any group or other bit is set back to 0600 before the next write.
    * A data folder that is group- or world-writable, or a log owned by another user, is refused:
      nothing is written or keyed there, ``degraded_reason()`` names the cause, and one line goes to
      stderr per process and cause.
    * Before a write would take the log past ``LOG_MAX_BYTES`` it is rotated under the same lock:
      ``stage-log.jsonl`` becomes ``stage-log.jsonl.1`` and older copies shift up to ``LOG_KEEP``.

Public API:

    enabled(*, data_dir=None, agent=None, env=None) -> bool
        True only when the user turned the stage log on (see above).
    log(stage, outcome, session_id, *, data_dir=None, prompt=None,
        agent="claude-code", source="hook", **fields) -> bool
        When ``enabled()``: build, digest, validate and append one record. The usual entry point.
    build(stage, outcome, session_id, *, agent="claude-code", source="hook",
          **fields) -> dict
        Return a record with ``schema`` and ``ts`` filled in; no validation.
    validate(record) -> list[str]
        Return the schema violations of ``record``; empty means valid.
    append(record, data_dir=None) -> bool
        Validate ``record`` and append it as one line under an exclusive file lock.
    prompt_digest(prompt, data_dir=None) -> str | None
        Keyed digest of ``prompt``, or None when no safe key is available.
    resolve_data_dir(data_dir=None) -> Path | None
        ``$COMPASS_DATA_DIR`` or ``$CLAUDE_PLUGIN_DATA`` if set, else ``data_dir``.
    degraded_reason() -> str | None
        Why the last write or key lookup in this process was refused, or None.

    bind_context(fields, delivery=None) -> token / reset_context(token)
        Fields every record built in one hook call carries (set by compass.adapters.dispatch):
        schema_version, adapter, host_version, host_source, rung, and effect_delivered for the
        stage's effect (``STAGE_EFFECTS``).

An ``agent`` outside ``AGENTS`` is written as ``other`` with the raw name in ``agent_raw``
instead of the record being dropped.

Constants: ``STAGES``, ``SOURCES``, ``OUTCOMES``, ``AGENTS``, ``REASONS``,
``TRIGGERS``, ``PROMPT_LANES``, ``REQUIRED``, ``FIELDS``, ``SCHEMA_VERSION``,
``LOG_NAME``, ``KEY_NAME``, ``LOG_MAX_BYTES``, ``LOG_KEEP``.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import hmac
import json
import os
import re
import stat
import sys
import tempfile
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path
from typing import Any

if os.name != "nt":
    import fcntl

try:
    from . import private_dir as _private
except ImportError:  # loaded standalone, without the compass package
    import importlib.util as _importlib_util_pd
    _pd_spec = _importlib_util_pd.spec_from_file_location("compass_private_dir", Path(__file__).with_name("private_dir.py"))
    _private = _importlib_util_pd.module_from_spec(_pd_spec)
    _pd_spec.loader.exec_module(_private)

__all__ = [
    "enabled", "log", "build", "validate", "append", "prompt_digest", "resolve_data_dir", "bind_context", "reset_context",
    "degraded_reason", "LOG_MAX_BYTES", "LOG_KEEP",
    "STAGES", "SOURCES", "OUTCOMES", "AGENTS", "REASONS", "TRIGGERS",
    "PROMPT_LANES", "REQUIRED", "FIELDS", "SCHEMA_VERSION", "LOG_NAME", "KEY_NAME",
    "RUNGS", "DELIVERY", "HOST_SOURCES", "STAGE_EFFECTS",
]

LOG_NAME = "stage-log.jsonl"
KEY_NAME = "digest.key"
# A record is a few hundred bytes, so 16 MiB holds tens of thousands of hook calls; with LOG_KEEP = 2 the
# log and its rotated copies (stage-log.jsonl.1 newest, .2 oldest) stay under 48 MiB per data folder.
LOG_MAX_BYTES = 16 << 20
LOG_KEEP = 2
_LOG_MODE = 0o600
_REOPEN_TRIES = 4  # a writer that waited on a log another writer just rotated reopens the new file
_KEY_BYTES = 32
_ENV = "CLAUDE_PLUGIN_DATA"
_COMPASS_ENV = "COMPASS_DATA_DIR"  # one override for every host; hookio.COMPASS_DATA_ENV wins when loaded
ENABLE_ENV = "COMPASS_STAGE_LOG"   # user opt-in for the local stage log; off when unset (<env prefix>_STAGE_LOG)
ENABLE_OPTION = "stage_log"        # the same opt-in as a plugin option (userConfig or <data>/config.json)
_TRUE = frozenset({"1", "true", "yes", "on"})

# Allowed stage log values.
SCHEMA_VERSION = 1
STAGES = frozenset({
    "triggered", "selected", "read", "installed", "library_ran", "checked",
    "session_started", "guard_advised", "guard_refused", "evals_stripped", "abstained", "read_allowed",
})
SOURCES = frozenset({"hook", "scorer", "harness"})
OUTCOMES = frozenset({"ok", "no_match", "degraded", "failed", "timeout"})
AGENTS = frozenset({"claude-code", "codex", "cursor", "hermes", "other"})
OTHER_AGENT = "other"
RUNGS = frozenset({"native_hook", "session_context", "signpost", "pull"})
DELIVERY = frozenset({"delivered", "degraded", "dropped"})
HOST_SOURCES = frozenset({"flag", "sniffed"})
# The effect each stage stands for, so a record can carry the adapter's declared delivery of it.
STAGE_EFFECTS = {
    "selected": "inject_context",
    "guard_advised": "advise_tool",
    "guard_refused": "deny_tool",
    "session_started": "reload_skills",
}
REASONS = frozenset({
    "gate_skip", "below_threshold", "already_advised", "over_budget", "not_reviewed",
    "no_gpu", "below_size_threshold", "non_interactive", "disabled", "background_call",
})
TRIGGERS = frozenset({"startup", "resume", "clear", "compact", "fork"})
PROMPT_LANES = frozenset({"original", "neutral"})
REQUIRED = ("schema", "ts", "session_id", "agent", "stage", "source", "outcome")

_LEVEL_RE = re.compile(r"^L[0-7]$")
_DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")
_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})$")

# Field kinds: "str", "int", "int>=0", "num01", "bool", "strlist", "strmap", "nummap", "rankmap", "gpu",
# or a frozenset of allowed values.
_FIELDS: dict[str, Any] = {
    "schema": "schema",
    "ts": "ts",
    "session_id": "str",
    "agent": AGENTS,
    "agent_version": "str",
    "agent_raw": "str",
    "schema_version": "int>=1",
    "adapter": "str",
    "host_version": "str",
    "host_source": HOST_SOURCES,
    "rung": RUNGS,
    "effect_delivered": DELIVERY,
    "stage": STAGES,
    "source": SOURCES,
    "outcome": OUTCOMES,
    "level": "level",
    "prompt_digest": "digest",
    "catalog_digest": "str",
    "candidate_ids": "strlist",
    "selected_ids": "strlist",
    "skill_digests": "strmap",
    "library": "str",
    "gpu": "gpu",
    "latency_ms": "int>=0",
    "evals_removed": "int>=0",
    "degraded_reasons": "strlist",
    "trigger": TRIGGERS,
    "reason": REASONS,
    "turn_index": "int>=0",
    "task_row": "int",
    "trial_id": "str",
    "prompt_lane": PROMPT_LANES,
    "expected_library": "str",
    "advised_library": "str",
    "checker": "str",
    "router_version": "str",
    "candidate_scores": "nummap",
    "propensity": "num01",
    "shadow_selected_ids": "strlist",
    "shadowed_by_personal": "bool",
    "gate_signals": "strlist",
    "hint_style": "str",
    "router_ranks": "rankmap",
    "listed_ranks": "rankmap",
    "unstaged_ids": "strlist",
    "installed_ids": "strlist",
    "process_ms": "int>=0",
    "over_budget_count": "int>=1",
}
FIELDS = frozenset(_FIELDS)

# Hook-call context bound by compass.adapters.dispatch: fields added to every record built in the call.
_CONTEXT_OVERRIDES = ("agent", "agent_raw")
_CONTEXT: ContextVar = ContextVar("compass_stage_log_context", default=None)


def bind_context(fields: dict, delivery: dict | None = None):
    """Add ``fields`` to every record built in this hook call; ``delivery`` maps an effect kind to its delivery."""
    return _CONTEXT.set((dict(fields), dict(delivery or {})))


def reset_context(token) -> None:
    _CONTEXT.reset(token)


def _with_known_agent(record: dict) -> dict:
    """A record whose unrecognised string ``agent`` is ``other`` with the raw name in ``agent_raw``."""
    agent = record.get("agent")
    if isinstance(agent, str) and agent not in AGENTS:
        record = dict(record, agent=OTHER_AGENT)
        record.setdefault("agent_raw", agent)
    return record


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return (isinstance(v, (int, float)) and not isinstance(v, bool)
            and v == v and v not in (float("inf"), float("-inf")))


def _check(name: str, kind: Any, v: Any) -> str | None:
    if isinstance(kind, frozenset):
        return None if isinstance(v, str) and v in kind else f"{name}: value not allowed"
    ok = {
        "schema": lambda: _is_int(v) and v == SCHEMA_VERSION,
        "ts": lambda: isinstance(v, str) and bool(_TS_RE.match(v)),
        "str": lambda: isinstance(v, str),
        "level": lambda: isinstance(v, str) and bool(_LEVEL_RE.match(v)),
        "digest": lambda: isinstance(v, str) and bool(_DIGEST_RE.match(v)),
        "int": lambda: _is_int(v),
        "int>=0": lambda: _is_int(v) and v >= 0,
        "int>=1": lambda: _is_int(v) and v >= 1,
        "num01": lambda: _is_num(v) and 0 <= v <= 1,
        "bool": lambda: isinstance(v, bool),
        "strlist": lambda: isinstance(v, list) and all(isinstance(x, str) for x in v),
        "strmap": lambda: isinstance(v, dict) and all(
            isinstance(k, str) and isinstance(x, str) for k, x in v.items()),
        "nummap": lambda: isinstance(v, dict) and all(
            isinstance(k, str) and _is_num(x) for k, x in v.items()),
        "rankmap": lambda: isinstance(v, dict) and all(
            isinstance(k, str) and _is_int(x) and x >= 1 for k, x in v.items()),
        "gpu": lambda: _gpu_ok(v),
    }[kind]()
    return None if ok else f"{name}: wrong type or format"


def _gpu_ok(v: Any) -> bool:
    if not isinstance(v, dict):
        return False
    for key, want in (("name", str), ("compute_capability", str)):
        if key in v and not isinstance(v[key], want):
            return False
    return "memory_mib" not in v or _is_int(v["memory_mib"])


def validate(record: Any) -> list[str]:
    """Return the list of schema violations in ``record``; empty means valid."""
    try:
        if not isinstance(record, dict):
            return ["record: not an object"]
        errors = [f"{k}: required" for k in REQUIRED if k not in record]
        for name, value in record.items():
            kind = _FIELDS.get(name)
            if kind is None:
                errors.append(f"{name}: unknown field")
                continue
            err = _check(name, kind, value)
            if err:
                errors.append(err)
        return errors
    except Exception:  # noqa: BLE001 - validation must never raise
        return ["record: validation error"]


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def build(stage: str, outcome: str, session_id: str, *, agent: str = "claude-code",
          source: str = "hook", **fields: Any) -> dict:
    """Return a record with ``schema`` and ``ts`` set; ``validate`` checks it."""
    record: dict[str, Any] = {
        "schema": SCHEMA_VERSION,
        "ts": _now(),
        "session_id": session_id,
        "agent": agent,
        "stage": stage,
        "source": source,
        "outcome": outcome,
    }
    record.update(fields)
    bound = _CONTEXT.get()
    if bound is not None:
        context, delivery = bound
        for key, value in context.items():
            if key in _CONTEXT_OVERRIDES:
                record[key] = value      # an unregistered --host: the hook call's agent is "other"
            else:
                record.setdefault(key, value)
        effect = STAGE_EFFECTS.get(stage)
        if effect in delivery:
            record.setdefault("effect_delivered", delivery[effect])
    return _with_known_agent(record)


def _data_envs(agent: str | None) -> tuple:
    """The host adapter's data-dir env vars (``Adapter.paths().data_env``); Claude Code's when no adapter loads.

    ``agent`` None means the agent bound for this hook call (``hookio.bind_agent``), else sniffing.
    """
    hmod = sys.modules.get("compass.hookio")
    if hmod is not None:
        try:
            adapter = hmod._adapter(hmod._effective_agent(agent))
            if adapter is not None:
                return tuple(adapter.paths().data_env)
        except Exception:  # noqa: BLE001 - fall back to the Claude Code default
            pass
    return (_ENV,)


def resolve_data_dir(data_dir: Path | str | None = None, *, agent: str | None = None) -> Path | None:
    """``$COMPASS_DATA_DIR``, then the host adapter's data-dir env vars when set, else ``data_dir``, else None."""
    hmod = sys.modules.get("compass.hookio")
    compass_env = getattr(hmod, "COMPASS_DATA_ENV", _COMPASS_ENV)
    getenv = getattr(hmod, "getenv", os.environ.get)
    envs = (compass_env,) + _data_envs(agent)
    for name in envs:
        env = (getenv(name) or "").strip()
        if env:
            return Path(env)
    return Path(data_dir) if data_dir else None


_DEGRADED: list = [None]   # the last refusal cause in this process
_WARNED: set = set()       # causes already written to stderr in this process


def degraded_reason() -> str | None:
    """Why the last write or key lookup was refused in this process (e.g. ``data_dir_writable_by_others``)."""
    return _DEGRADED[0]


def _degrade(reason: str, where: Path) -> None:
    """Remember ``reason`` and write it to stderr once per process; never raises."""
    _DEGRADED[0] = reason
    if reason in _WARNED:
        return
    _WARNED.add(reason)
    try:
        hmod = sys.modules.get("compass.hookio")
        plugin_id = getattr(hmod, "PLUGIN_NAME", "nvidia-skills")
        sys.stderr.write("%s: stage log refused (%s): %s\n" % (plugin_id, reason, where))
    except Exception:  # noqa: BLE001 - a closed stderr must not fail the hook
        pass


def _private_dir(root: Path) -> bool:
    """``private_dir.ensure_private_dir``: create ``root`` 0700 when missing, tighten our own group- or
    other-writable folder to 0700; False (with a degraded reason) for a link, a non-folder, another user's
    writable folder or a failed chmod."""
    ok, reason = _private.ensure_private_dir(root)
    if not ok:
        _degrade(reason, root)
    return ok


def _read_key(path: Path) -> bytes | None:
    """Read the key only if it is a regular file we own with no group or other bits."""
    try:
        fd = _private.open_file(path, os.O_RDONLY)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size != _KEY_BYTES:
            return None
        if os.name != "nt" and (st.st_uid != os.getuid() or st.st_mode & 0o077):
            return None
        key = os.read(fd, _KEY_BYTES + 1)
        return key if len(key) == _KEY_BYTES else None
    finally:
        os.close(fd)


def _create_key(root: Path) -> None:
    """Write a fresh key to a 0600 temp file and link it into place, so no reader sees a partial key."""
    if os.name == "nt":
        fd, tmp = _private.windows.temporary(root, ".digest.key.")
    else:
        fd, tmp = tempfile.mkstemp(prefix=".digest.key.", dir=root)
    try:
        if os.name != "nt":
            os.fchmod(fd, 0o600)
        os.write(fd, os.urandom(_KEY_BYTES))
        os.fsync(fd)
        os.close(fd)
        fd = -1
        try:
            if os.name == "nt":
                os.rename(tmp, root / KEY_NAME)  # Windows rename atomically refuses an existing destination.
            else:
                os.link(tmp, root / KEY_NAME)
        except FileExistsError:
            pass  # another process won the race; its key is used
    finally:
        if fd >= 0:
            os.close(fd)
        try:
            os.unlink(tmp)
        except OSError:
            pass


def _key(root: Path) -> bytes | None:
    path = root / KEY_NAME
    if not _private_dir(root):
        return None
    with _private.windows.directory(root) if os.name == "nt" else nullcontext():
        if not os.path.lexists(path):
            _create_key(root)
        return _read_key(path)


def prompt_digest(prompt: str, data_dir: Path | str | None = None, *,
                  agent: str | None = None) -> str | None:
    """Hex HMAC-SHA256 of ``prompt`` under the data-root key; None when no safe key exists."""
    try:
        root = resolve_data_dir(data_dir, agent=agent)
        if root is None or not isinstance(prompt, str):
            return None
        key = _key(root)
        if key is None:
            return None
        return hmac.new(key, prompt.encode("utf-8", "surrogatepass"), hashlib.sha256).hexdigest()
    except Exception:  # noqa: BLE001 - never raise to a hook
        return None


def _rotate(path: Path) -> None:
    """Shift ``path.1`` .. ``path.<LOG_KEEP-1>`` up by one (dropping the oldest) and move ``path`` to ``path.1``."""
    for i in range(LOG_KEEP, 1, -1):
        older = path.with_name("%s.%d" % (path.name, i - 1))
        if os.path.lexists(older):
            os.replace(older, path.with_name("%s.%d" % (path.name, i)))
    os.replace(path, path.with_name(path.name + ".1"))


def _open_locked_log(root: Path, incoming: int) -> int | None:
    """A 0600 log descriptor we own, under an exclusive flock, rotated so ``incoming`` bytes fit; None to refuse."""
    path = root / LOG_NAME
    for _ in range(_REOPEN_TRIES):
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, _LOG_MODE)
        keep = False
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                _degrade("log_not_a_regular_file", path)
                return None
            if st.st_uid != os.getuid():
                _degrade("log_owned_by_another_user", path)
                return None
            if stat.S_IMODE(st.st_mode) != _LOG_MODE:
                os.fchmod(fd, _LOG_MODE)       # an older plugin created it 0644
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                now = os.stat(path, follow_symlinks=False)
            except FileNotFoundError:
                continue                       # rotated away while we waited for the lock
            if (now.st_ino, now.st_dev) != (st.st_ino, st.st_dev):
                continue                       # another writer rotated it; write to the new file
            size = os.fstat(fd).st_size
            if size and size + incoming > LOG_MAX_BYTES:
                _rotate(path)                  # still under our lock; waiters see the inode change
                continue
            keep = True
            return fd
        finally:
            if not keep:
                os.close(fd)                   # closing also drops the flock
    _degrade("log_rotation_contended", path)
    return None


@contextmanager
def _locked_log(root, incoming):
    if os.name == "nt":
        # Serialize rotation on a stable sidecar. Close the log before renaming it on Windows.
        with _private.windows.locked(root, "stage-log"):
            path = root / LOG_NAME
            flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT
            fd = _private.open_file(path, flags)
            try:
                size = os.fstat(fd).st_size
                if size and size + incoming > LOG_MAX_BYTES:
                    os.close(fd)
                    fd = None
                    with _private.windows.rotation_files(path, LOG_KEEP):
                        _rotate(path)
                    fd = _private.open_file(path, flags)
                yield fd
            finally:
                if fd is not None:
                    os.close(fd)
    else:
        fd = _open_locked_log(root, incoming)
        try:
            yield fd
        finally:
            if fd is not None:
                os.close(fd)  # releases the flock


def append(record: dict, data_dir: Path | str | None = None) -> bool:
    """Validate ``record`` and append it as one JSON line under an exclusive lock.

    The log is created 0600, repaired to 0600, rotated at ``LOG_MAX_BYTES``, and never written in a data
    folder others can write to (``degraded_reason()`` then says why)."""
    try:
        record = _with_known_agent(record) if isinstance(record, dict) else record
        if validate(record):
            return False
        rec_agent = record.get("agent") if isinstance(record.get("agent"), str) else None
        root = resolve_data_dir(data_dir, agent=rec_agent)
        if root is None:
            return False
        if not _private_dir(root):
            return False
        line = (json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                + "\n").encode("utf-8")
        with _locked_log(root, len(line)) as fd:
            if fd is None:
                return False
            view = memoryview(line)
            while view:
                view = view[os.write(fd, view):]
        return True
    except Exception:  # noqa: BLE001 - never raise to a hook
        return False


def enabled(*, data_dir: Path | str | None = None, agent: str | None = None, env=None) -> bool:
    """True only when the user turned the stage log on: ``$COMPASS_STAGE_LOG`` truthy, else the ``stage_log`` option.

    ``COMPASS_STAGE_LOG`` set to any other non-empty value (``0``, ``false``) turns it off even when the option is on.
    Never raises; any doubt means off."""
    try:
        source = os.environ if env is None else env
        hmod = sys.modules.get("compass.hookio")
        names = getattr(hmod, "names", None)
        name = (names.ENV_PREFIX + "_STAGE_LOG") if names is not None else ENABLE_ENV
        raw = source.get(name)
        if isinstance(raw, str) and raw.strip():
            return raw.strip().lower() in _TRUE
        if hmod is None:
            return False
        value = hmod.option(ENABLE_OPTION, False, data_dir=data_dir, agent=agent, env=env)
        if isinstance(value, str):
            return value.strip().lower() in _TRUE
        return value is True
    except Exception:  # noqa: BLE001 - never raise to a hook
        return False


def remove_unused_key(data_dir: Path | str | None = None, *, agent: str | None = None) -> bool:
    """Delete ``<data>/digest.key`` while the stage log is off and unused; True when a key was removed. Never raises.

    The hook creates the key only when logging is enabled, so a key left by an
    upgrade is removed at session start.  The key stays while ``<data>/stage-log.jsonl`` exists, because another
    shell on the same data folder may have the log on, and deleting the key would make its digests stop matching
    mid-run; deleting the log releases the key at the next session start.  Only the plugin's own key file is
    touched: a symlink is unlinked, never followed."""
    try:
        if enabled(data_dir=data_dir, agent=agent):
            return False
        root = resolve_data_dir(data_dir, agent=agent)
        if root is None:
            return False
        with _private.windows.directory(root) if os.name == "nt" else nullcontext():
            if os.path.lexists(Path(root) / LOG_NAME):
                return False
            path = Path(root) / KEY_NAME
            if not os.path.lexists(path):
                return False
            os.unlink(path)
            return True
    except Exception:  # noqa: BLE001 - never raise to a hook
        return False


def log(stage: str, outcome: str, session_id: str, *, data_dir: Path | str | None = None,
        prompt: str | None = None, agent: str = "claude-code", source: str = "hook",
        **fields: Any) -> bool:
    """Build one record, add the keyed prompt digest when ``prompt`` is given, validate and append it.

    The prompt itself is never stored. Returns True only when the line was written, so False whenever the stage
    log is off (``enabled``), the default.
    """
    try:
        if not enabled(data_dir=data_dir, agent=agent):
            return False
        if prompt is not None:
            digest = prompt_digest(prompt, data_dir, agent=agent)
            if digest is not None:
                fields["prompt_digest"] = digest
        record = build(stage, outcome, session_id, agent=agent, source=source, **fields)
        return append(record, data_dir)
    except Exception:  # noqa: BLE001 - never raise to a hook
        return False
