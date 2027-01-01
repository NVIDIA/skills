#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check that Skill Finder is installed, enabled and working on every host found on this machine.

Usage:
    python3 doctor.py [--json] [--host ID ...] [--cwd DIR] [--work-dir DIR] [--no-codex]
    python3 doctor.py --fix [--host codex] [--cwd DIR]

For Claude Code, Codex, Cursor and Hermes Agent, when the host's home folder exists, it reports:
- whether the plugin is installed, from which marketplace, at which version, and whether it is enabled;
- whether the plugin data folder exists with private permissions;
- whether the host's hooks file for the plugin is in place, and on Codex how many of the plugin's hooks are trusted;
- a dry run of the prompt hook in a temporary HOME (``selftest.turn``): a pandas GPU prompt must get a note and a
  haiku prompt must not.
It also checks the Python version and the platform's file-locking backend.
Use ``--work-dir DIR`` to run the temporary hook checks under an existing directory of your choice.

It is read-only by default, and the plugin's own code makes no network request.
On Codex it reads hook trust from ``codex app-server`` (``hooks/list``, a local call with no model request) through
``codex_hook_trust.py``; ``--no-codex`` skips the Codex binary and only counts the trust entries saved in config.toml.
``--fix`` changes one thing only: it trusts this plugin's Codex hooks through ``codex_hook_trust.apply_trust``, after
printing what it will write.
Exit codes: 0 healthy, 1 a check failed or the plugin is installed on no host, 2 bad arguments.
Standard library only.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import stat
import sys
from pathlib import Path

sys.dont_write_bytecode = True   # never write __pycache__ into an installed plugin copy

SCRIPTS = Path(__file__).resolve().parent
PLUGIN_ROOT = SCRIPTS.parent
LIB = SCRIPTS / "lib"
for _p in (str(SCRIPTS), str(LIB)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import codex_hook_trust  # noqa: E402
import selftest  # noqa: E402
from compass import names  # noqa: E402

PLUGIN = names.PLUGIN_ID
# Earlier plugin names; an earlier marketplace of the same name counts as a second copy, not an old name.
FORMER_IDS = tuple(dict.fromkeys(f["plugin_id"] for f in names.FORMER if f.get("plugin_id") not in (None, PLUGIN)))
HOSTS = ("claude-code", "codex", "cursor", "hermes")
MIN_PYTHON = (3, 9)
NOTE_PROMPT = "speed up this pandas groupby on my GPU"
NOTE_SKILL = "accelerated-computing-cudf"
QUIET_PROMPT = "write a haiku about autumn"
EXPECTED_EVENTS = {
    "claude-code": ("hooks/hooks.json", ("SessionStart", "UserPromptSubmit")),
    "codex": ("hooks/codex-hooks.json", ("SessionStart", "UserPromptSubmit")),
    "cursor": ("hooks/cursor-hooks.json", ("sessionStart", "beforeSubmitPrompt", "postToolUse", "postToolUseFailure")),
}

# One-line commands the report prints; the install and use guide (docs/install.md) shows the same ones.
INSTALL = {
    "claude-code": "claude plugin install nvidia-skills --marketplace NVIDIA/skills",
    "codex": "codex plugin marketplace add NVIDIA/skills && codex plugin add nvidia-skills@nvidia-official",
    "hermes": "hermes plugins install NVIDIA/skills/plugins/nvidia-skills --enable",
}

HERMES_HOOKS = ("on_session_start", "pre_llm_call")

OK, WARN, FAIL, INFO = "ok", "warn", "fail", "info"


class Report:
    """Checks grouped by host; ``healthy`` is False after any ``fail``."""

    def __init__(self):
        self.hosts: dict = {}

    def host(self, host, present, detail=""):
        self.hosts[host] = {"present": present, "detail": detail, "installed": False, "checks": []}
        return self.hosts[host]

    def add(self, host, check, status, detail, fix=None):
        self.hosts[host]["checks"].append({"check": check, "status": status, "detail": detail, "fix": fix})

    @property
    def healthy(self):
        failed = any(c["status"] == FAIL for h in self.hosts.values() for c in h["checks"])
        return not failed and any(h["installed"] for h in self.hosts.values())


# ------------------------------------------------------------------ small readers
def _home(env):
    home = env.get("USERPROFILE") if os.name == "nt" else env.get("HOME")
    return Path(home or str(Path.home())).expanduser()


def _dir_from_env(env, name, default):
    raw = (env.get(name) or "").strip()
    return Path(raw).expanduser() if raw else default


def _read_json(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _version_key(text):
    parts = []
    for piece in str(text).split("."):
        parts.append(int(piece) if piece.isdigit() else -1)
    return tuple(parts)


def _manifest_version(root, manifest):
    data = _read_json(Path(root) / manifest / "plugin.json")
    return (data or {}).get("version")


def toml_tables(text):
    """``{table header: {key: value}}`` for the flat ``key = value`` lines of a config.toml (strings and booleans).

    Only what the doctor reads: ``[plugins."<id>"]``, ``[marketplaces.<name>]`` and ``[features]``. Values that are
    not a quoted string or ``true``/``false`` are kept as their raw text; arrays and inline tables are not parsed.
    """
    tables, current = {}, None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[["):   # an array of tables: nothing the doctor reads, and its keys belong to it
            current = None
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1].strip()
            tables.setdefault(current, {})
            continue
        if current is None or "=" not in line:
            continue
        key, value = (part.strip() for part in line.split("=", 1))
        if not value.startswith('"') and "#" in value:   # a trailing comment after a bare value
            value = value.split("#", 1)[0].strip()
        if value.startswith('"') and value.endswith('"') and len(value) >= 2:
            value = value[1:-1]
        elif value in ("true", "false"):
            value = value == "true"
        tables[current][key.strip('"')] = value
    return tables


def _table_id(header, prefix):
    """``nvidia-skills@m`` for the header ``plugins."nvidia-skills@m"`` and prefix ``plugins``; else None."""
    if not header.startswith(prefix + "."):
        return None
    rest = header[len(prefix) + 1:].strip()
    return rest[1:-1] if rest.startswith('"') and rest.endswith('"') else rest


def _plugin_of(plugin_id):
    return plugin_id.split("@", 1)[0]


def _ours(plugin_id):
    return _plugin_of(plugin_id) == PLUGIN


def _former(plugin_id):
    return _plugin_of(plugin_id) in FORMER_IDS


def check_hooks_file(report, host, root, fix=None):
    """The plugin copy at ``root`` carries the host's hooks file, with every event calling the host launcher.

    ``fix`` replaces the host's install command as the suggested fix."""
    fix = fix or INSTALL.get(host)
    rel, events = EXPECTED_EVENTS[host]
    data = _read_json(Path(root) / rel)
    hooks = data.get("hooks") if isinstance(data, dict) else None
    if not isinstance(hooks, dict):
        report.add(host, "hooks registered", FAIL, "%s is missing or unreadable in %s" % (rel, root), fix)
        return
    unexpected = sorted(hooks.keys() - set(events))
    missing = [event for event in events if event not in hooks]
    if missing or unexpected:
        changes = (["missing " + ", ".join(missing)] if missing else [])
        if unexpected:
            changes.append("unexpected " + ", ".join(unexpected))
        report.add(host, "hooks registered", FAIL, "%s: %s" % (rel, "; ".join(changes)), fix)
        return

    scripts = Path(root) / "scripts"
    for filename in ("run-hook.cmd", "launch.py"):
        if not (scripts / filename).is_file():
            report.add(host, "hooks registered", FAIL, "missing %s in %s" % (filename, scripts), fix)
            return

    for event in events:
        groups = hooks[event]
        entries = []
        if isinstance(groups, list):
            for group in groups:
                commands = group.get("hooks") if isinstance(group, dict) and host != "cursor" else [group]
                if not isinstance(commands, list) or not commands:
                    entries = []
                    break
                entries.extend(commands)
        launcher = "run-hook.cmd"
        if host == "claude-code":
            launcher = "claude-session-start.cmd" if event == "SessionStart" else "claude-prompt.cmd"
        keys = ("command", "commandWindows") if host == "codex" else ("command",)
        valid = entries and all(isinstance(entry, dict) and all(
            "scripts/" + launcher in str(entry.get(key, "")).replace("\\", "/") for key in keys)
            for entry in entries)
        if not valid or not (scripts / launcher).is_file():
            report.add(host, "hooks registered", FAIL, "%s lacks a working launcher for %s" % (rel, event), fix)
            return
    report.add(host, "hooks registered", OK, "%d hooks in %s (%s)" % (len(events), rel, ", ".join(events)))


def check_bytecode(report, host, root):
    """Stray ``__pycache__`` folders inside an installed copy change its file tree (and Codex hook trust hashes)."""
    root = Path(root)
    found = sorted(p for p in root.rglob("__pycache__") if p.is_dir()) if root.is_dir() else []
    if found:
        report.add(host, "clean copy", WARN, "%d __pycache__ folder(s) inside %s, for example %s"
                   % (len(found), root, found[0]), "find %s -name __pycache__ -type d -prune -exec rm -rf {} +" % _q(root))
    else:
        report.add(host, "clean copy", OK, "no __pycache__ inside %s" % root)


def check_data_dir(report, host, path, created_by="the first session"):
    """Check the data folder's type and private permissions without creating or changing it."""
    path = Path(path)
    if os.name == "nt":
        try:
            from compass import windows_fs
            exists = windows_fs.check_directory(path)
        except (AttributeError, ImportError, OSError) as error:
            fix = ("Use a private directory for HERMES_HOME." if host == "hermes"
                   else "Choose a host data location under a private directory.")
            detail = ("%s (%s)" % (error.filename, error.strerror)
                      if isinstance(error, OSError) and error.filename else str(error))
            report.add(host, "data folder", FAIL, "The hooks cannot use %s for state. %s" % (path, detail), fix)
            return
        if exists:
            report.add(host, "data folder", OK, "%s (private Windows ACL)" % path)
        else:
            report.add(host, "data folder", INFO, "%s does not exist yet. Existing parent permissions passed." % path)
        return
    if not os.path.lexists(path):
        report.add(host, "data folder", INFO, "%s does not exist yet; %s creates it" % (path, created_by))
        return
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        report.add(host, "data folder", FAIL, "%s is not a plain folder, so the hooks refuse it" % path,
                   "rm %s  # the hooks recreate it" % _q(path))
        return
    mode = stat.S_IMODE(st.st_mode)
    if mode != 0o700:
        report.add(host, "data folder", FAIL, "%s has mode %o, expected 700" % (path, mode), "chmod 700 %s" % _q(path))
        return
    report.add(host, "data folder", OK, "%s (mode 700)" % path)


def _q(path):
    return shlex.quote(str(path))


# ------------------------------------------------------------------ common
def check_python(report, host, version=None, has_fcntl=None, platform=None):
    version = version or sys.version_info[:3]
    platform = platform or sys.platform
    backend = "LockFileEx" if platform == "win32" else "fcntl"
    shown = ".".join(str(v) for v in version)
    if tuple(version[:2]) < MIN_PYTHON:
        report.add(host, "python", FAIL, "Python is %s; the hooks need 3.9 or later" % shown,
                   "install Python 3.9 or later and put it first on PATH")
        return
    try:
        if platform == "win32":
            from compass import windows_fs  # noqa: F401 - loads the Win32 functions used by the hooks
        elif has_fcntl is False:
            raise ImportError
        elif has_fcntl is None:
            import fcntl  # noqa: F401
    except (AttributeError, ImportError, OSError):
        report.add(host, "python", FAIL, "Python %s could not load %s" % (shown, backend))
    else:
        report.add(host, "python", OK, "Python %s with %s (%s)" % (shown, backend, sys.executable))


def check_routing(report, host, work_dir=None):
    """Dry run of the host's prompt hook in a temporary HOME, reusing the self-test's ``turn``."""
    try:
        with selftest.temporary_home(work_dir, prefix="skill-finder-doctor-") as home:
            _, note = selftest.turn(host, NOTE_PROMPT, home, 1)
            _, quiet = selftest.turn(host, QUIET_PROMPT, home, 2)
    except selftest.WorkspaceError as exc:
        report.add(host, "routing dry run", FAIL, str(exc))
        return
    except Exception as exc:  # noqa: BLE001
        report.add(host, "routing dry run", FAIL, "the prompt hook did not run: %s: %s" % (type(exc).__name__, exc),
                   "python3 %s" % _q(SCRIPTS / "selftest.py"))
        return
    note = note if isinstance(note, str) else ""
    got_note = note.startswith(selftest.HEADER) and NOTE_SKILL in note
    if got_note and not quiet:
        report.add(host, "routing dry run", OK, "%r gets a note naming %s; %r gets none"
                   % (NOTE_PROMPT, NOTE_SKILL, QUIET_PROMPT))
        return
    problem = "no note for %r" % NOTE_PROMPT if not got_note else "a note for %r" % QUIET_PROMPT
    report.add(host, "routing dry run", FAIL, problem, "python3 %s" % _q(SCRIPTS / "selftest.py"))


# ------------------------------------------------------------------ Claude Code
def check_claude_code(report, env, cwd):
    base = _dir_from_env(env, "CLAUDE_CONFIG_DIR", _home(env) / ".claude")
    if not base.is_dir():
        report.host("claude-code", False, "%s not found" % base)
        return
    info = report.host("claude-code", True, str(base))
    installed = (_read_json(base / "plugins" / "installed_plugins.json") or {}).get("plugins") or {}
    enabled = {}
    for settings in (base / "settings.json", Path(cwd) / ".claude" / "settings.json",
                     Path(cwd) / ".claude" / "settings.local.json"):
        data = _read_json(settings) or {}
        for pid, on in (data.get("enabledPlugins") or {}).items():
            enabled[pid] = bool(on)
        if data.get("disableAllHooks") is True:
            report.add("claude-code", "hooks allowed", FAIL, "%s sets disableAllHooks" % settings,
                       "remove disableAllHooks from %s" % _q(settings))
        if data.get("allowManagedHooksOnly") is True:
            report.add("claude-code", "hooks allowed", FAIL, "%s sets allowManagedHooksOnly, which blocks plugin hooks"
                       % settings, "ask your administrator")
    ours = sorted(pid for pid in installed if _ours(pid))
    if not ours:
        report.add("claude-code", "installed", INFO, "%s is not installed" % PLUGIN, INSTALL["claude-code"])
        _check_former(report, "claude-code", installed, enabled, "claude plugin uninstall %s")
        return
    info["installed"] = True
    on = [pid for pid in ours if enabled.get(pid)]
    for pid in ours:
        entries = installed[pid] if isinstance(installed[pid], list) else [installed[pid]]
        for entry in entries:
            entry = entry if isinstance(entry, dict) else {}
            report.add("claude-code", "installed", OK, "%s %s, scope %s, from %s" % (
                pid, entry.get("version", "?"), entry.get("scope", "?"), entry.get("installPath", "?")))
        if enabled.get(pid):
            report.add("claude-code", "enabled", OK, "%s is enabled" % pid)
        else:
            report.add("claude-code", "enabled", FAIL if not on else INFO, "%s is not enabled" % pid,
                       "claude plugin enable %s" % pid)
    if len(on) > 1:
        report.add("claude-code", "one copy", WARN, "%d copies are enabled (%s), so notes repeat" % (len(on), ", ".join(on)),
                   "claude plugin disable %s" % on[-1])
    _check_former(report, "claude-code", installed, enabled, "claude plugin uninstall %s")
    pid = on[0] if on else ours[0]
    entries = installed[pid] if isinstance(installed[pid], list) else [installed[pid]]
    root = next((e.get("installPath") for e in entries if isinstance(e, dict) and e.get("installPath")), None)
    if root:
        check_hooks_file(report, "claude-code", root)
        check_bytecode(report, "claude-code", root)
    check_data_dir(report, "claude-code", base / "plugins" / "data" / pid.replace("@", "-"))


def _check_former(report, host, installed, enabled, remove_cmd):
    for pid in sorted(p for p in installed if _former(p) and enabled.get(p, True)):
        report.add(host, "old name", WARN, "%s is an earlier name of this plugin and gives duplicate notes" % pid,
                   remove_cmd % pid)


# ------------------------------------------------------------------ Codex
def codex_installed(base):
    """``{plugin id: (version, copy folder)}`` for every cached copy of this plugin (and its former names)."""
    out = {}
    cache = base / "plugins" / "cache"
    if not cache.is_dir():
        return out
    for market in sorted(p for p in cache.iterdir() if p.is_dir()):
        for name in (PLUGIN,) + FORMER_IDS:
            folder = market / name
            if not folder.is_dir():
                continue
            copies = sorted((p for p in folder.iterdir() if p.is_dir()), key=lambda p: _version_key(p.name))
            if copies:
                newest = copies[-1]
                out["%s@%s" % (name, market.name)] = (_manifest_version(newest, ".codex-plugin") or newest.name, newest)
    return out


def check_codex(report, env, cwd, use_codex=True, fix=False, out=sys.stdout, which=shutil.which):
    base = _dir_from_env(env, "CODEX_HOME", _home(env) / ".codex")
    if not base.is_dir():
        report.host("codex", False, "%s not found" % base)
        return
    info = report.host("codex", True, str(base))
    config = base / "config.toml"
    try:
        text = config.read_text(encoding="utf-8") if config.is_file() else ""
    except (OSError, ValueError) as exc:
        report.add("codex", "config.toml", FAIL, "%s is unreadable: %s" % (config, exc))
        return
    tables = toml_tables(text)
    state = {}
    for header, values in tables.items():
        pid = _table_id(header, "plugins")
        if pid and "@" in pid:
            state[pid] = values.get("enabled", True) is not False
    markets = {_table_id(h, "marketplaces"): v for h, v in tables.items() if _table_id(h, "marketplaces")}
    if tables.get("features", {}).get("hooks") is False:
        report.add("codex", "hooks allowed", FAIL, "%s sets [features] hooks = false" % config,
                   "set hooks = true under [features] in %s" % _q(config))
    copies = codex_installed(base)
    ours = sorted(pid for pid in set(copies) | set(state) if _ours(pid))
    if not ours:
        report.add("codex", "installed", INFO, "%s is not installed" % PLUGIN, INSTALL["codex"])
    for pid in sorted(p for p in set(copies) | set(state) if _former(p) and state.get(p)):
        report.add("codex", "old name", WARN, "%s is an earlier name of this plugin and gives duplicate notes" % pid,
                   "codex plugin remove %s" % pid)
    _check_stale_trust(report, text, set(copies) | {p for p, on in state.items() if on}, config)
    if not ours:
        return
    on = [pid for pid in ours if state.get(pid) and pid in copies]
    for pid in ours:
        market = pid.split("@", 1)[1]
        source = (markets.get(market) or {}).get("source", "source not recorded in config.toml")
        if pid not in copies:
            report.add("codex", "installed", FAIL, "%s is listed in config.toml but has no copy under %s"
                       % (pid, base / "plugins" / "cache"), "codex plugin add %s" % pid)
            continue
        info["installed"] = True
        version, root = copies[pid]
        report.add("codex", "installed", OK, "%s %s from marketplace %s (%s), copy %s" % (pid, version, market, source, root))
        if state.get(pid):
            report.add("codex", "enabled", OK, "%s is enabled" % pid)
        else:
            report.add("codex", "enabled", FAIL if not on else INFO, "%s is not enabled in config.toml" % pid,
                       "codex plugin add %s" % pid)
    if len(on) > 1:
        report.add("codex", "one copy", WARN, "%d copies are enabled (%s), so notes repeat" % (len(on), ", ".join(on)),
                   "codex plugin remove %s" % on[-1])
    pid = on[0] if on else next((p for p in ours if p in copies), None)
    if pid is None:
        return
    root = copies[pid][1]
    check_hooks_file(report, "codex", root)
    check_bytecode(report, "codex", root)
    check_codex_trust(report, env, cwd, pid, config, text, use_codex=use_codex, fix=fix, out=out, which=which)
    check_data_dir(report, "codex", base / "plugins" / "data" / pid.replace("@", "-"))


def _trust_fix(pid):
    return "python3 %s --fix" % _q(SCRIPTS / "doctor.py") if pid else None


def check_codex_trust(report, env, cwd, pid, config, text, use_codex=True, fix=False, out=sys.stdout,
                      which=shutil.which):
    """How many of the plugin's hooks Codex trusts; with ``fix``, trust them through ``codex_hook_trust``."""
    expected = len(EXPECTED_EVENTS["codex"][1])
    codex = which("codex", path=env.get("PATH")) if use_codex else None
    if codex is None:
        _, saved = codex_hook_trust.strip_plugin_trust(text, pid)
        why = "--no-codex given" if not use_codex else "codex is not on PATH"
        status = OK if saved == expected else FAIL
        report.add("codex", "hook trust", status, "%d of %d trust entries saved in %s (hash not verified: %s)"
                   % (saved, expected, config, why), None if status == OK else _trust_fix(pid))
        return
    child_env = dict(env)
    child_env.setdefault("CODEX_HOME", str(config.parent))
    try:
        hooks = codex_hook_trust.list_hooks(codex, str(cwd), pid, env=child_env)
    except Exception as exc:  # noqa: BLE001
        report.add("codex", "hook trust", FAIL, "codex app-server hooks/list failed: %s: %s" % (type(exc).__name__, exc),
                   "codex  # then choose Review hooks and trust the hooks from %s" % PLUGIN)
        return
    trusted = [h for h in hooks if h.get("trustStatus") == "trusted"]
    if len(hooks) != expected:
        report.add("codex", "hook trust", FAIL, "Codex lists %d hooks for %s; expected %d" % (len(hooks), pid, expected),
                   INSTALL["codex"])
        return
    if len(trusted) == len(hooks):
        report.add("codex", "hook trust", OK, "%d of %d hooks trusted" % (len(trusted), len(hooks)))
        return
    detail = "%d of %d hooks trusted; Codex skips the others" % (len(trusted), len(hooks)) if hooks \
        else "Codex lists no hook for %s" % pid
    if not fix or not hooks:
        report.add("codex", "hook trust", FAIL, detail, _trust_fix(pid))
        return
    out.write("doctor --fix: trusting %d hooks of %s in %s through codex_hook_trust.apply_trust:\n" % (len(hooks), pid, config))
    for h in hooks:
        out.write("  %s  %s  %s\n" % (h.get("key"), h.get("command"), h.get("currentHash")))
    try:
        summary = codex_hook_trust.apply_trust(codex, str(cwd), pid, config, env=child_env, reviewed_hooks=hooks)
    except Exception as exc:  # noqa: BLE001
        report.add("codex", "hook trust", FAIL, "%s; --fix failed: %s: %s"
                   % (detail, type(exc).__name__, exc), _trust_fix(pid))
        return
    report.add("codex", "hook trust", OK, "trusted by --fix: %d of %d hooks (%s)"
               % (summary["trusted"], summary["tables_written"], json.dumps(summary)))


def _check_stale_trust(report, text, installed_ids, config):
    """Trust entries left behind by a removed copy (``codex plugin remove`` keeps them)."""
    for pid in sorted({_hook_owner(line) for line in text.splitlines() if _hook_owner(line)}):
        if (_ours(pid) or _former(pid)) and pid not in installed_ids:
            _, count = codex_hook_trust.strip_plugin_trust(text, pid)
            report.add("codex", "leftover trust", WARN, "%d trust entries for %s remain in %s after removal"
                       % (count, pid, config),
                       "python3 %s remove --plugin %s" % (_q(SCRIPTS / "codex_hook_trust.py"), pid))


def _hook_owner(line):
    prefix = '[hooks.state."'
    stripped = line.strip()
    if not stripped.startswith(prefix):
        return None
    key = stripped[len(prefix):]
    return key.split(":", 1)[0] if ":" in key and "@" in key.split(":", 1)[0] else None


# ------------------------------------------------------------------ Cursor
def cursor_copy_command(root, replace=False):
    """The shell line that copies this plugin copy to Cursor's ``root``, run by the user with Cursor closed.

    Cursor has no install command, so the doctor prints a plain copy; no plugin script writes into Cursor's folder."""
    source = SCRIPTS.parent
    if not os.path.islink(root) and os.path.realpath(root) == str(source):   # the doctor runs from Cursor's copy
        return "replace %s with a copy of the plugin installed for Claude Code or Codex (docs/install.md#cursor)" % _q(root)
    line = "mkdir -p %s && cp -R %s %s" % (_q(root.parent), _q(source), _q(root))
    return ("rm -rf %s && " % _q(root) if replace else "") + line + "   # with Cursor closed"


def check_cursor(report, env):
    base = _dir_from_env(env, "CURSOR_CONFIG_DIR", _home(env) / ".cursor")
    if not base.is_dir():
        report.host("cursor", False, "%s not found" % base)
        return
    info = report.host("cursor", True, str(base))
    root = base / "plugins" / "local" / PLUGIN
    if not os.path.lexists(root):
        report.add("cursor", "installed", INFO, "%s is not in %s" % (PLUGIN, root.parent), cursor_copy_command(root))
        return
    if root.is_symlink():
        report.add("cursor", "installed", FAIL, "%s is a link; Cursor loads only a real copy" % root,
                   cursor_copy_command(root, replace=True))
        return
    version = _manifest_version(root, ".cursor-plugin")
    if version is None:
        report.add("cursor", "installed", FAIL, "%s has no readable .cursor-plugin/plugin.json" % root,
                   cursor_copy_command(root, replace=True))
        return
    info["installed"] = True
    report.add("cursor", "installed", OK, "%s %s, local copy %s" % (PLUGIN, version, root))
    report.add("cursor", "enabled", INFO, "Cursor keeps this in its app settings; check Settings > Plugins")
    check_hooks_file(report, "cursor", root, fix=cursor_copy_command(root, replace=True))
    check_bytecode(report, "cursor", root)
    data = _dir_from_env(env, "COMPASS_DATA_DIR", _dir_from_env(env, "CURSOR_PLUGIN_DATA",
                                                                base / "plugins" / "data" / names.DATA_FOLDER))
    check_data_dir(report, "cursor", data)


# ------------------------------------------------------------------ Hermes
def _yaml_item(text):
    """One YAML list item or flow list without a trailing ``# comment`` or the quote pair around it."""
    text, quote = text.strip(), None
    for i, ch in enumerate(text):
        if quote:
            quote = None if ch == quote else quote
        elif ch in "'\"" and (i == 0 or text[i - 1] in " \t[,"):
            quote = ch
        elif ch == "#" and i and text[i - 1] in " \t":
            text = text[:i].rstrip()
            break
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        text = text[1:-1]
    return text


def hermes_enabled(config_text):
    """True, False or None (unknown) for this plugin in Hermes's config.yaml ``plugins.enabled`` list."""
    in_plugins = in_list = saw_plugins = False
    listed = []
    for raw in config_text.splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip())
        line = raw.strip()
        if indent == 0:
            in_plugins, in_list = line.partition("#")[0].rstrip() == "plugins:", False
            saw_plugins |= in_plugins
            continue
        if not in_plugins:
            continue
        if line.startswith("enabled:"):
            in_list = True
            rest = _yaml_item(line[len("enabled:"):])
            if rest.startswith("[") and rest.endswith("]"):
                listed.extend(_yaml_item(x) for x in rest[1:-1].split(",") if x.strip())
                in_list = False
            continue
        if in_list and line.startswith("- "):
            listed.append(_yaml_item(line[2:]))
        elif in_list and not line.startswith("-"):
            in_list = False
    return PLUGIN in listed if saw_plugins else None


def check_hermes(report, env, which=shutil.which):
    raw = (env.get("HERMES_HOME") or "").strip()
    base = Path(raw).expanduser() if raw else _home(env) / ".hermes"
    if not base.is_dir():
        report.host("hermes", False, "%s not found" % base)
        return
    info = report.host("hermes", True, str(base))
    link = base / "plugins" / PLUGIN
    if not os.path.lexists(link):
        report.add("hermes", "installed", INFO, "%s is not in %s" % (PLUGIN, link.parent), INSTALL["hermes"])
        return
    target = link.resolve()
    # `hermes plugins install` copies the plugin root (plugin.yaml, __init__.py and scripts/ side by side); the
    # clone flow links the plugin's hermes/ folder, whose parent holds scripts/.
    root = target if (target / "scripts" / "launch.py").is_file() else target.parent
    if not (target / "plugin.yaml").is_file() or not (target / "__init__.py").is_file() \
            or not (root / "scripts" / "launch.py").is_file():
        report.add("hermes", "installed", FAIL, "%s (%s) is not a complete copy of the plugin" % (link, target),
                   INSTALL["hermes"] + " --force")
        return
    info["installed"] = True
    version = _manifest_version(root, ".claude-plugin") or "?"
    how = "linked to %s" % target if link.is_symlink() else "copy"
    report.add("hermes", "installed", OK, "%s %s, %s (%s)" % (PLUGIN, version, link, how))
    check_bytecode(report, "hermes", root)
    config = base / "config.yaml"
    try:
        enabled = hermes_enabled(config.read_text(encoding="utf-8")) if config.is_file() else None
    except (OSError, ValueError):
        enabled = None
    if enabled:
        report.add("hermes", "enabled", OK, "%s is in plugins.enabled in %s" % (PLUGIN, config))
    elif enabled is False or enabled is None:
        report.add("hermes", "enabled", FAIL, "%s is not in plugins.enabled in %s" % (PLUGIN, config),
                   "hermes plugins enable %s" % PLUGIN)
    provided = (target / "plugin.yaml").read_text(encoding="utf-8", errors="replace")
    # Both bundled manifests declare a top-level block list of callback names.
    block = re.search(r"(?m)^provides_hooks:[ \t]*\n((?:[ \t]*-[ \t]+[^\n]+\n?)+)", provided)
    hooks = [line.lstrip()[1:].strip() for line in block.group(1).splitlines()] if block else []
    matches = sorted(hooks) == sorted(HERMES_HOOKS)
    report.add("hermes", "hooks registered", OK if matches else FAIL,
               "plugin.yaml provides %s" % (", ".join(hooks) or "no callbacks") +
               ("" if matches else "; expected " + ", ".join(HERMES_HOOKS)),
               None if matches else INSTALL["hermes"] + " --force")
    check_data_dir(report, "hermes", base / "plugin-data" / names.DATA_FOLDER)


# ------------------------------------------------------------------ driver
def run(hosts=HOSTS, env=None, cwd=None, use_codex=True, fix=False, out=sys.stdout, which=shutil.which, work_dir=None):
    env = dict(os.environ if env is None else env)
    cwd = Path(cwd or os.getcwd())
    report = Report()
    if "claude-code" in hosts:
        check_claude_code(report, env, cwd)
    if "codex" in hosts:
        check_codex(report, env, cwd, use_codex=use_codex, fix=fix, out=out, which=which)
    if "cursor" in hosts:
        check_cursor(report, env)
    if "hermes" in hosts:
        check_hermes(report, env, which=which)
    for host, info in report.hosts.items():
        if info["installed"]:
            if host != "hermes":  # Hermes runs the hooks with its own Python
                check_python(report, host)
            check_routing(report, host, work_dir)
    return report


def render_text(report, out):
    out.write("Skill Finder doctor, plugin copy %s (%s)\n" % (PLUGIN_ROOT, _manifest_version(PLUGIN_ROOT, ".claude-plugin")))
    for host, info in report.hosts.items():
        if not info["present"]:
            out.write("\n%s: not found (%s)\n" % (host, info["detail"]))
            continue
        out.write("\n%s (%s)\n" % (host, info["detail"]))
        for c in info["checks"]:
            out.write("  %-4s  %-16s %s\n" % (c["status"].upper(), c["check"], c["detail"]))
            if c["fix"] and c["status"] != OK:
                out.write("        fix: %s\n" % c["fix"])
    if not any(h["installed"] for h in report.hosts.values()):
        out.write("\ndoctor: the plugin is not installed on any host found here\n")
    out.write("\ndoctor: %s\n" % ("healthy" if report.healthy else "problems found"))


def main(argv=None, env=None, out=sys.stdout, err=sys.stderr, which=shutil.which):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", action="append", choices=HOSTS, help="check only this host (repeatable)")
    ap.add_argument("--cwd", default=None, help="project folder for Codex hook listing and Claude Code project settings")
    ap.add_argument("--work-dir", metavar="DIR", help="existing parent directory for temporary routing dry runs")
    ap.add_argument("--json", action="store_true", help="print one JSON object")
    ap.add_argument("--no-codex", action="store_true", help="never start the codex binary; count saved trust entries")
    ap.add_argument("--fix", action="store_true", help="trust this plugin's Codex hooks (the only change it makes)")
    try:
        a = ap.parse_args(argv)
    except SystemExit as exc:
        return 2 if exc.code else 0
    if a.fix and a.no_codex:
        print("doctor: --fix needs the codex binary, so it cannot be combined with --no-codex", file=err)
        return 2
    report = run(tuple(a.host or HOSTS), env=env, cwd=a.cwd, use_codex=not a.no_codex, fix=a.fix, out=out, which=which,
                 work_dir=a.work_dir)
    if a.json:
        out.write(json.dumps({"healthy": report.healthy, "plugin_root": str(PLUGIN_ROOT), "hosts": report.hosts},
                             sort_keys=True) + "\n")
    else:
        render_text(report, out)
    return 0 if report.healthy else 1


if __name__ == "__main__":
    sys.exit(main())
