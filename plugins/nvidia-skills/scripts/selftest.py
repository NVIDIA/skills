# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline self-test: run each host's prompt hook through scripts/launch.py and check what it returns.

Usage:
    python3 scripts/selftest.py                                  run every check on every host
    python3 scripts/selftest.py --prompt "TEXT" [--host ID]      print the note one prompt gets (default claude-code)

For Claude Code, Codex, Cursor and Hermes it starts ``launch.py --host <id> --schema 1 <entry>`` the way the
host's hooks file (or, for Hermes, ``hermes/__init__.py``) does, with that host's payload shape, in a temporary
HOME that is deleted afterwards, so the user's real plugin data is never read or written.
It prints one PASS or FAIL line per host and check:

- note:    a prompt about NVIDIA work gets the note in the channel the model reads
           (Cursor: on the first tool result of the turn, as Cursor delivers it);
- empty:   a generic prompt gets ``{}``;
- no-systemMessage: no output carries a ``systemMessage`` key;
- install: the note ends with the pinned ``npx skills@...`` command for that host's ``-a`` agent name, then ``-y``
           (on Hermes: ``hermes skills install NVIDIA/skills/skills/<name>``, as the upstream skill requires).

It uses the Python standard library only, makes no network request, and exits 1 when any check fails.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAUNCH = ROOT / "scripts" / "launch.py"
MATCHING = "Speed up my pandas groupby and merge on a 20 GB parquet dataset using the GPU with cuDF"
GENERIC = "Write a Python one-liner that reverses a string"
HEADER = "NVIDIA Skill Finder: these NVIDIA skills may be relevant to this prompt"
INSTALL = "To install: "
TIMEOUT_S = 60
# host id -> (how the install line must end, the key that carries the note to the model); Hermes uses its own
# `hermes skills install` command, never npx.
HOSTS = {
    "claude-code": (" -a claude-code -y", "additionalContext"),
    "codex": (" -a codex -y", "additionalContext"),
    "cursor": (" -a cursor -y", "additional_context"),
    "hermes": ("hermes skills install NVIDIA/skills/skills/<name>", "context"),
}


def run(host, entry, payload, home):
    """One launcher call with a clean environment rooted at ``home``; the parsed JSON it prints."""
    env = {"PATH": os.environ.get("PATH", ""), "HOME": str(home), "HERMES_HOME": str(home / ".hermes")}
    if os.name == "nt":
        env.update(SystemRoot=os.environ["SystemRoot"], USERPROFILE=str(home),
                   LOCALAPPDATA=str(home / "AppData" / "Local"), APPDATA=str(home / "AppData" / "Roaming"))
    done = subprocess.run([sys.executable, "-B", str(LAUNCH), "--host", host, "--schema", "1", entry],
                          input=json.dumps(payload), text=True, capture_output=True, env=env,
                          cwd=str(home), timeout=TIMEOUT_S)
    try:
        out = json.loads(done.stdout)
    except ValueError:
        return {"_unparsed": done.stdout.strip(), "_stderr": done.stderr.strip()[-400:]}
    return out if isinstance(out, dict) else {"_unparsed": done.stdout.strip()}


def turn(host, prompt, home, n):
    """The outputs the host would receive for one turn of ``prompt``, as (outputs, model-visible note)."""
    ws = str(home)
    sid, tid = "selftest-%s-%d" % (host, n), "turn-%d" % n
    if host == "cursor":
        base = {"conversation_id": sid, "generation_id": tid, "workspace_roots": [ws], "cursor_version": "selftest"}
        tool = dict(base, tool_name="Shell", tool_input={"command": "ls"}, tool_use_id="call-1")
        outs = [run(host, "prompt", dict(base, prompt=prompt), home),
                run(host, "post_tool", tool, home)]
        return outs, outs[1].get(HOSTS[host][1])
    if host == "hermes":
        payload = {"hook": "pre_llm_call", "session_id": sid, "turn_id": tid, "user_message": prompt, "cwd": ws}
    else:
        payload = {"session_id": sid, "turn_id": tid, "cwd": ws, "prompt": prompt,
                   "hook_event_name": "UserPromptSubmit"}
    out = run(host, "prompt", payload, home)
    note = out.get(HOSTS[host][1])
    if note is None and isinstance(out.get("hookSpecificOutput"), dict):
        note = out["hookSpecificOutput"].get(HOSTS[host][1])
    return [out], note


def check_host(host, home):
    """[(check, passed, detail)] for one host."""
    ending = HOSTS[host][0]
    hit_outs, note = turn(host, MATCHING, home, 1)
    miss_outs, miss_note = turn(host, GENERIC, home, 2)
    note = note if isinstance(note, str) else ""
    first_skill = next((line for line in note.splitlines() if line.startswith("1. ")), "")
    install = next((line for line in note.splitlines() if line.startswith(INSTALL)), "")
    with_message = [o for o in hit_outs + miss_outs if "systemMessage" in o]
    return [
        ("note", note.startswith(HEADER) and bool(first_skill),
         first_skill.split(":")[0] if first_skill else "no note: %s" % json.dumps(hit_outs)[:300]),
        ("empty", all(o == {} for o in miss_outs) and not miss_note, json.dumps(miss_outs)[:300]),
        ("no-systemMessage", not with_message, "%d output(s) carry systemMessage" % len(with_message)),
        ("install", install.endswith(ending), install or "no install line"),
    ]


def show(prompt, host):
    """Print the note ``host`` would add for ``prompt``, or say that there is none; always exits 0."""
    with tempfile.TemporaryDirectory(prefix="skill-finder-selftest-") as tmp:
        _, note = turn(host, prompt, Path(tmp), 1)
    print(note if isinstance(note, str) and note else "No note: no skill cleared the match threshold for this prompt.")
    return 0


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args:
        if args[0] != "--prompt" or len(args) not in (2, 4) or (len(args) == 4 and args[2] != "--host") \
                or (len(args) == 4 and args[3] not in HOSTS):
            print("usage: selftest.py [--prompt TEXT [--host %s]]" % "|".join(HOSTS), file=sys.stderr)
            return 2
        return show(args[1], args[3] if len(args) == 4 else "claude-code")
    failed = 0
    with tempfile.TemporaryDirectory(prefix="skill-finder-selftest-") as tmp:
        for host in HOSTS:
            home = Path(tmp) / host
            home.mkdir()
            for name, passed, detail in check_host(host, home):
                failed += not passed
                print("%s %-12s %-17s %s" % ("PASS" if passed else "FAIL", host, name, detail))
    print("selftest: %s (%d failed)" % ("FAIL" if failed else "PASS", failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
