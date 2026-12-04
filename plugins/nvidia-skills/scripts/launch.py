# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fail-open launcher for every Skill Finder hook.

Usage: python3 launch.py [--host <id> --schema 1] <entry>, with the hook event JSON on stdin.
The Claude bootstrap uses ``claude_event`` to select the entry from Claude's ``hook_event_name``.

With ``--host``, the launcher hands the event to that host's adapter (scripts/lib/compass/adapters/<host>.py, found
by file name in the adapters registry, never by importing a name built from argv): the adapter turns it into a
``compass.event/1`` event, scripts/lib/compass/entry_<entry>.py's ``handle(event, adapter)`` returns effects, and the
adapter renders them as the host's JSON.
``--schema`` names the contract major the hooks file was written for; a major this core does not
speak prints {}.
Without ``--host`` the host is sniffed from the payload and
environment and stage-log records say ``host_source: "sniffed"``; with a ``--host`` that has no adapter
file, the sniffed adapter renders the output and records also say ``agent: "other"`` with the raw id in
``agent_raw``.
The result is printed as one JSON line.
On any failure (bad or missing argv, malformed stdin, missing module, exception,
SystemExit, non-dict or non-serializable result) it prints {} and exits 0.
It never exits 2, because exit 2 blocks the prompt or the tool call.
Anything an entry module writes to stdout is diverted to stderr, so stdout carries only
the JSON answer.
"""
import contextlib
import importlib
import json
import re
import sys

# Hooks run from the installed plugin folder: never write bytecode there or into a shared cache (Codex hook trust
# hashes the plugin, and the plugin writes only to its data folder).
sys.dont_write_bytecode = True
from pathlib import Path

ENTRY_NAME = re.compile(r"[a-z][a-z0-9_]{0,63}")
HOST_NAME = re.compile(r"[a-z][a-z0-9_-]{0,63}")
SCHEMA_MAJORS = ("1",)
# Entries the launcher runs: scripts/lib/compass/entry_<name>.py (contract.ENTRY_EVENTS).
ENTRY_EVENTS = ("session_start", "prompt", "guard", "post_tool")
CLAUDE_ENTRIES = {"SessionStart": "session_start", "UserPromptSubmit": "prompt", "PreToolUse": "guard"}
LIB = Path(__file__).resolve().parent / "lib"


def parse_args(argv):
    """(host, schema, entry) from argv, or None when argv is malformed."""
    args = list(argv[1:])
    host = schema = None
    while len(args) > 1:
        flag, value = args[0], args[1]
        if flag == "--host" and host is None and HOST_NAME.fullmatch(value):
            host = value
        elif flag == "--schema" and schema is None:
            schema = value
        else:
            return None
        args = args[2:]
    if len(args) != 1 or not ENTRY_NAME.fullmatch(args[0]):
        return None
    return host, schema, args[0]


def run(argv, stdin):
    parsed = parse_args(argv)
    if parsed is None:
        return {}
    host, schema, entry = parsed
    if schema is not None and schema not in SCHEMA_MAJORS:
        return {}
    try:
        event = json.load(stdin)
    except Exception:
        return {}
    if not isinstance(event, dict):
        return {}
    if host == "claude-code" and entry == "claude_event":
        name = event.get("hook_event_name")
        entry = CLAUDE_ENTRIES.get(name) if isinstance(name, str) else None
    if entry not in ENTRY_EVENTS:
        return {}
    if str(LIB) not in sys.path:
        sys.path.insert(0, str(LIB))
    with contextlib.redirect_stdout(sys.stderr):
        module = importlib.import_module("compass.entry_" + entry)
        adapters = importlib.import_module("compass.adapters")
        adapter = adapters.get(host) if host is not None else None
        if adapter is not None:
            result = adapters.dispatch(adapter, entry, event, module.handle, host_source="flag")
        else:
            result = adapters.dispatch(adapters.sniff(event), entry, event, module.handle,
                                       host_source="sniffed", host_raw=host)
    if not isinstance(result, dict):
        return {}
    return result


def main():
    text = "{}"
    try:
        text = json.dumps(run(sys.argv, sys.stdin), ensure_ascii=True, allow_nan=False)
    except BaseException:
        text = "{}"
    try:
        sys.stdout.write(text + "\n")
        sys.stdout.flush()
    except BaseException:
        pass
    return 0


if __name__ == "__main__":
    try:
        main()
    finally:
        # os._exit is not used so buffered stdout is flushed; the exit code is always 0.
        sys.exit(0)
