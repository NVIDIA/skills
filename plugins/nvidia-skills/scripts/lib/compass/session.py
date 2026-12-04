# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-session hook state and pick record IO.

Layout under the data root (hookio.data_dir() unless `root` is given):
    sessions/<safe session id>/suggested.json {"schema", "notes": [[skill id, ...], ...]}: the skills each note of
                                              this session listed, best first; the oldest notes are dropped so the
                                              file never holds more than MAX_SUGGESTED_NAMES names.
    sessions/<safe session id>/state.json    {"schema", "next_turn", "injected", "advised",
                                              "refusals", "cap_noticed",
                                              "turns", "pending_advice", "over_budget"}
    sessions/<safe session id>/pick.json     latest full pick record, and
    sessions/<safe session id>/picks.jsonl   every full pick record: written only while the user has the local stage
                                              log turned on (route.py decides), never read by the guard.
Every read-modify-write runs under an exclusive file lock on sessions/<id>/.session.lock.
With default settings the only prompt-derived data here is ``suggested.json``: skill names, with no prompt text, no
digest of it, no reason, gate signal or turn index.  A ``prompt_claims`` map from a legacy session is
dropped by ``sweep`` at session start and on the next write, because ``_load_state`` keeps only the keys above.
While the stage log is off, ``sweep`` also deletes ``pick.json`` and ``picks.jsonl`` from every folder it keeps, the
starting session's included, so old pick records do not outlive the log.

Session folders are removed by ``sweep`` at session start once nothing in them changed for ``SESSION_MAX_AGE_S``
(24 hours): no host's hooks file registers a session-end event in this release, so age is the end-of-session signal.

Public API:
    safe_session_id(raw) -> str                      filesystem-safe directory name for a session id.
    skill_set_key(skill_ids) -> str                  order-independent key for a set of skill ids.
    make_pick(session_id, turn_index, skills, load, reason, router_version, *,
              expected_library=None, ruled_out_libraries=None, rule_ids=None,
              gpu_summary=None) -> dict              pick record matching contracts/pick-record.schema.json.
    sweep(root, *, keep=None, now=None, max_age_s=SESSION_MAX_AGE_S, log_on=None) -> dict
                                                     session start housekeeping of the plugin's own data: removes
                                                     session folders idle longer than max_age_s (never ``keep``),
                                                     drops ``prompt_claims`` from every remaining state.json and,
                                                     while the stage log is off, deletes their pick records.
    Session(session_id, root=None)
        .dir, .pick_path, .picks_path, .state_path, .suggested_path   Paths.
        .record_suggested(skill_ids)                 append one note's listed skill ids to suggested.json (bounded).
        .suggested() -> list[list[str]]              the session's notes, oldest first; [] when none.
        .write_pick(record)                          stage log on only: append to picks.jsonl, replace pick.json.
        .latest_pick() -> dict | None
        .picks() -> list[dict]                       all picks in order; malformed lines are skipped.
        .next_turn() -> int                          0, 1, 2, ... atomically per session.
        .count_over_budget() -> int                  count one over_budget abstention; returns the session total.
        .has_injected(key) -> bool
        .mark_injected(key)
        .reset_on_compact()                          clears the injected set and the turn claims.
        .has_turn(key) -> bool / .claim_turn(key) -> bool
                                                     post-result routing: claim a host turn once per session
                                                     (the most recent MAX_TURNS keys are kept).
        .queue_advice(key, text, now) / .take_advice(key) -> str | None
                                                     post-result advice channel: guard advice queued on
                                                     tool.before under a tool-call (or turn) key and taken
                                                     exactly once on the matching tool.after; at most
                                                     MAX_PENDING_ADVICE entries, oldest evicted first.
        .has_advised(library) -> bool
        .advised_once(library) -> bool               True on the first call for a library (caller advises), False after.
        .claim_refusal(library, cap) -> bool         True and count one refusal while fewer than ``cap`` were
                                                     counted for the library this session, else False.
        .refusals(library) -> int                    refusals counted for the library this session.
        .cap_notice_once(library) -> bool            True on the first call for a library, False after.
"""
import hashlib
import json
import os
import re
import shutil
import time
from contextlib import nullcontext
from pathlib import Path

from . import hookio, private_dir, stage_log
from ._vendor.storage import atomic_json, read_json, state_lock

SCHEMA = 1
LOAD_VALUES = ("on_disk", "install_pinned", "none")
_UNSAFE = re.compile(r"[^A-Za-z0-9_-]")
_MAX_ID = 96
MAX_TURNS = 64
MAX_PENDING_ADVICE = 32
MAX_ADVICE_CHARS = 9_900
MAX_SUGGESTED_NAMES = 50          # suggested.json never holds more skill names than this
MAX_SKILL_NAME = 128
SESSION_MAX_AGE_S = 24 * 3600     # sweep removes a session folder nothing changed in for this long
SUGGESTED_NAME = "suggested.json"
_DROPPED_STATE_KEYS = ("prompt_claims",)   # legacy prompt digests
_PICK_NAMES = ("pick.json", "picks.jsonl")  # full pick records: kept only while the stage log is on


def safe_session_id(raw):
    """Map any session id to [A-Za-z0-9_-]; ids that change get a hash suffix so two ids never collide."""
    raw = "" if raw is None else str(raw)
    cleaned = _UNSAFE.sub("_", raw)[:_MAX_ID]
    # NTFS folds case and reserves device names even when the name is used as a directory.
    if os.name == "nt" and (cleaned != cleaned.lower() or private_dir.windows.reserved(cleaned)):
        cleaned = "_" + cleaned.lower()
    if cleaned == raw and raw:
        return cleaned
    suffix = hashlib.sha256(raw.encode("utf-8", "surrogatepass")).hexdigest()[:16]
    return (cleaned or "session") + "-" + suffix


def skill_set_key(skill_ids):
    joined = "\n".join(sorted(set(str(s) for s in skill_ids)))
    return hashlib.sha256(joined.encode()).hexdigest()[:32]


def make_pick(session_id, turn_index, skills, load, reason, router_version, *,
              expected_library=None, ruled_out_libraries=None, rule_ids=None, gpu_summary=None):
    if load not in LOAD_VALUES:
        raise ValueError("bad_load")
    if len(skills) > 3:
        raise ValueError("too_many_skills")
    record = {
        "schema": SCHEMA,
        "session_id": str(session_id),
        "turn_index": int(turn_index),
        "skills": [
            {"id": s["id"], "name": s["name"], "path": s["path"], "reviewed_digest": s["reviewed_digest"]}
            for s in skills
        ],
        "load": load,
        "reason": str(reason),
        "router_version": str(router_version),
    }
    if expected_library:
        record["expected_library"] = str(expected_library)
    if ruled_out_libraries is not None:
        record["ruled_out_libraries"] = [str(x) for x in ruled_out_libraries]
    if rule_ids is not None:
        record["rule_ids"] = [str(x) for x in rule_ids]
    if gpu_summary:
        record["gpu_summary"] = str(gpu_summary)
    return record


def _read_object(path):
    try:
        value = read_json(path)
    except (FileNotFoundError, ValueError):
        return None
    except OSError:
        if os.name == "nt":
            raise  # An unreadable or unsafe state file must never become an empty state in a read-modify-write.
        return None
    return value if isinstance(value, dict) else None


def _newest_mtime(folder):
    """Newest modification time of the folder and the files directly in it (session folders are flat)."""
    newest = os.lstat(folder).st_mtime
    with os.scandir(folder) as entries:
        for entry in entries:
            try:
                newest = max(newest, entry.stat(follow_symlinks=False).st_mtime)
            except OSError:
                continue
    return newest


def _drop_prompt_claims(state_path):
    """Rewrite a legacy state.json without its ``prompt_claims``; True when something was dropped."""
    state = _read_object(state_path)
    if state is None or not any(k in state for k in _DROPPED_STATE_KEYS):
        return False
    with state_lock(state_path.parent, "session"):
        state = _read_object(state_path) or {}
        for key in _DROPPED_STATE_KEYS:
            state.pop(key, None)
        atomic_json(state_path, state)
    return True


def _drop_pick_records(folder):
    """Delete ``pick.json`` and ``picks.jsonl`` from one session folder; True when one was deleted.

    A symlink in their place is unlinked, never followed."""
    dropped = False
    for name in _PICK_NAMES:
        path = folder / name
        if os.path.lexists(path):
            os.unlink(path)
            dropped = True
    return dropped


def sweep(root, *, keep=None, now=None, max_age_s=SESSION_MAX_AGE_S, log_on=None):
    """Session-start housekeeping of the plugin's own ``<root>/sessions``; never raises.

    Removes every session folder whose newest file is older than ``max_age_s`` (the folder of session ``keep``, the
    one starting, is never removed), and drops ``prompt_claims`` from the ``state.json`` of every folder it keeps.
    While the stage log is off (``log_on`` false, or ``stage_log.enabled(data_dir=root)`` false when it is None) it
    also deletes ``pick.json`` and ``picks.jsonl`` from every folder it keeps, the starting session's included.
    Only real directories directly under ``<root>/sessions`` are touched; a symlink is skipped, never followed.
    Returns {"removed": n, "cleaned": n}, where a folder counts as cleaned once whatever was dropped from it.
    """
    out = {"removed": 0, "cleaned": 0}
    try:
        base = Path(root) / "sessions"
        with private_dir.windows.directory(base) if os.name == "nt" else nullcontext():
            if base.is_symlink() or not base.is_dir():
                return out
            now = time.time() if now is None else now
            if log_on is None:
                log_on = stage_log.enabled(data_dir=root)
            kept = safe_session_id(keep) if keep is not None else None
            with os.scandir(base) as entries:
                folders = [e for e in entries if e.is_dir(follow_symlinks=False)]
            for entry in folders:
                folder = Path(entry.path)
                try:
                    # A Windows junction can satisfy is_dir(follow_symlinks=False); pin the plain folder during cleanup.
                    with private_dir.windows.directory(folder) if os.name == "nt" else nullcontext():
                        expired = entry.name != kept and now - _newest_mtime(folder) > max_age_s
                        if not expired:
                            cleaned = _drop_prompt_claims(folder / "state.json")
                            if not log_on and _drop_pick_records(folder):
                                cleaned = True
                            if cleaned:
                                out["cleaned"] += 1
                    if expired:
                        shutil.rmtree(folder)  # Windows requires releasing the child's handle before removing it.
                        out["removed"] += 1
                except OSError:
                    continue
    except Exception:  # noqa: BLE001 - housekeeping never fails a hook
        pass
    return out


def _clean_names(names):
    out = []
    for name in names if isinstance(names, list) else []:
        if isinstance(name, str) and name and len(name) <= MAX_SKILL_NAME and name not in out:
            out.append(name)
    return out[:3]


class Session:
    def __init__(self, session_id, root=None):
        self.session_id = str(session_id)
        base = Path(root) if root is not None else hookio.data_dir()
        self.dir = base / "sessions" / safe_session_id(session_id)
        self.pick_path = self.dir / "pick.json"
        self.picks_path = self.dir / "picks.jsonl"
        self.state_path = self.dir / "state.json"
        self.suggested_path = self.dir / SUGGESTED_NAME

    def _ensure_dir(self):
        """``sessions/`` and ``sessions/<id>/`` at 0700 under any umask; a refused level raises an OSError."""
        private_dir.ensure_private_path(self.dir.parent.parent, self.dir.parent.name, self.dir.name)

    def _lock(self):
        self._ensure_dir()
        return state_lock(self.dir, "session")

    # state.json -----------------------------------------------------------
    def _load_state(self):
        state = _read_object(self.state_path) or {}
        turns = state.get("turns", state.get("cursor_turns"))   # legacy ring buffer key
        turns = [k for k in turns if isinstance(k, str)][-MAX_TURNS:] if isinstance(turns, list) else []
        advice = state.get("pending_advice")
        advice = {k: v for k, v in advice.items()
                  if isinstance(k, str) and isinstance(v, dict) and isinstance(v.get("text"), str)
                  and isinstance(v.get("ts"), (int, float)) and not isinstance(v.get("ts"), bool)} \
            if isinstance(advice, dict) else {}
        turn = state.get("next_turn")
        refusals = state.get("refusals")
        refusals = refusals if isinstance(refusals, dict) else {}
        over_budget = state.get("over_budget")
        return {
            "schema": SCHEMA,
            "next_turn": turn if isinstance(turn, int) and turn >= 0 else 0,
            "injected": [k for k in state.get("injected", []) if isinstance(k, str)],
            "advised": [k for k in state.get("advised", []) if isinstance(k, str)],
            "refusals": {k: v for k, v in refusals.items()
                         if isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool) and v >= 0},
            "cap_noticed": [k for k in state.get("cap_noticed", []) if isinstance(k, str)],
            "turns": turns,
            "pending_advice": advice,
            "over_budget": over_budget if isinstance(over_budget, int) and not isinstance(over_budget, bool)
            and over_budget >= 0 else 0,
        }

    def _update_state(self, change):
        with self._lock():
            state = self._load_state()
            result = change(state)
            atomic_json(self.state_path, state)
            return result

    def next_turn(self):
        def change(state):
            turn = state["next_turn"]
            state["next_turn"] = turn + 1
            return turn
        return self._update_state(change)

    def count_over_budget(self):
        """Count one ``over_budget`` abstention for this session and return the session total (1, 2, ...)."""
        def change(state):
            state["over_budget"] += 1
            return state["over_budget"]
        return self._update_state(change)

    def has_injected(self, key):
        return key in self._load_state()["injected"]

    def mark_injected(self, key):
        def change(state):
            if key not in state["injected"]:
                state["injected"].append(key)
        self._update_state(change)

    def reset_on_compact(self):
        def change(state):
            state["injected"] = []
            state["turns"] = []
        self._update_state(change)

    # post-result channel ----------------------------------------------------
    def has_turn(self, key):
        """True when turn ``key`` was already claimed for post-result routing in this session."""
        return isinstance(key, str) and key in self._load_state()["turns"]

    def claim_turn(self, key):
        """Atomically claim turn ``key`` once per session; True only for the first claim."""
        if not isinstance(key, str) or not key:
            return False

        def change(state):
            turns = state["turns"]
            if key in turns:
                return False
            turns.append(key)
            if len(turns) > MAX_TURNS:
                del turns[:-MAX_TURNS]
            return True

        return self._update_state(change)

    def queue_advice(self, key, text, now):
        """Queue guard advice for the tool.after that matches ``key``; a later text for the same key replaces it."""
        if not isinstance(key, str) or not key or not isinstance(text, str) or not text:
            return False

        def change(state):
            pending = state["pending_advice"]
            pending.pop(key, None)
            pending[key] = {"text": text[:MAX_ADVICE_CHARS], "ts": float(now)}
            if len(pending) > MAX_PENDING_ADVICE:
                for old in sorted(pending, key=lambda k: pending[k]["ts"])[:len(pending) - MAX_PENDING_ADVICE]:
                    del pending[old]
            return True

        return self._update_state(change)

    def take_advice(self, key):
        """Remove and return the advice queued for ``key``, or None; a second call for the key returns None."""
        if not isinstance(key, str) or not key:
            return None
        if key not in self._load_state()["pending_advice"]:
            return None                  # common case: no lock, no write

        def change(state):
            item = state["pending_advice"].pop(key, None)
            return item["text"] if item else None

        return self._update_state(change)

    def has_advised(self, library):
        return library in self._load_state()["advised"]

    def advised_once(self, library):
        def change(state):
            if library in state["advised"]:
                return False
            state["advised"].append(library)
            return True
        return self._update_state(change)

    def claim_refusal(self, library, cap):
        """Count one refusal of ``library`` and return True while fewer than ``cap`` were counted, else False.

        Check and count happen under the session lock, so two concurrent hook calls cannot both
        refuse past the cap.
        """
        def change(state):
            count = state["refusals"].get(library, 0)
            if count >= cap:
                return False
            state["refusals"][library] = count + 1
            return True
        return self._update_state(change)

    def refusals(self, library):
        return self._load_state()["refusals"].get(library, 0)

    def cap_notice_once(self, library):
        def change(state):
            if library in state["cap_noticed"]:
                return False
            state["cap_noticed"].append(library)
            return True
        return self._update_state(change)

    # suggested skills ------------------------------------------------------
    def _load_suggested(self):
        notes = (_read_object(self.suggested_path) or {}).get("notes")
        notes = [_clean_names(n) for n in notes] if isinstance(notes, list) else []
        return [n for n in notes if n]

    def suggested(self):
        """The skill ids each note of this session listed, oldest note first, best skill first within a note."""
        return self._load_suggested()

    def record_suggested(self, skill_ids):
        """Append one note's listed skill ids; the oldest notes are dropped past ``MAX_SUGGESTED_NAMES`` names."""
        names = _clean_names(list(skill_ids or []))
        if not names:
            return
        with self._lock():
            notes = self._load_suggested() + [names]
            while sum(len(n) for n in notes) > MAX_SUGGESTED_NAMES:
                notes.pop(0)
            atomic_json(self.suggested_path, {"schema": SCHEMA, "notes": notes})

    # picks (stage log on only) ----------------------------------------------
    def write_pick(self, record):
        if not isinstance(record, dict):
            raise TypeError("pick_record_not_dict")
        line = json.dumps(record, ensure_ascii=True, allow_nan=False, sort_keys=True)
        with self._lock():
            fd = private_dir.open_file(self.picks_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
            try:
                os.write(fd, (line + "\n").encode())
            finally:
                os.close(fd)
            atomic_json(self.pick_path, record)

    def latest_pick(self):
        return _read_object(self.pick_path)

    def picks(self):
        try:
            if os.name == "nt":
                with os.fdopen(private_dir.open_file(self.picks_path, os.O_RDONLY), encoding="utf-8") as stream:
                    lines = stream.read().splitlines()
            else:
                lines = self.picks_path.read_text().splitlines()
        except OSError:
            return []
        out = []
        for line in lines:
            try:
                value = json.loads(line)
            except ValueError:
                continue
            if isinstance(value, dict):
                out.append(value)
        return out
