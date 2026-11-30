# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pin lock loader, tree digest and verifier for L4 verified install (ADR 0004).

The lock at ``data/pins.lock.json`` is the only allow list.
Each entry records ``installed_digest``: the digest of the skill tree after the
answer-key folder (``evals/``) is excluded.
The plugin never holds a tree that contains that folder, so there is no
``reviewed_digest`` of a full tree here.
The pick record (``contracts/pick-record.schema.json``) names its per-skill
field ``reviewed_digest``; that field carries the pin's ``installed_digest``
value unchanged.

Digest definition, stable across platforms:
  one line per regular file, ``"<mode> <sha256 of content> <relative POSIX path>\\n"``,
  where mode is ``100755`` when any execute bit is set and ``100644`` otherwise,
  lines sorted by the UTF-8 bytes of the relative path, and the tree digest is
  the sha256 of the concatenated lines.
The walk opens every path component with ``O_NOFOLLOW`` and reads files
relative to a directory descriptor, so a symlink or special file anywhere in
the tree (or at the root) raises ``PinError`` instead of being followed.
A directory named ``evals`` at any depth is never opened, so its contents
never enter the digest input.

Public API:
  PinError(ValueError)
  EXCLUDED_DIRS, MAX_TREE_BYTES, LOCK_PATH, SCHEMA_PATH
  tree_entries(path) -> list[(relpath, mode, sha256)]
  tree_digest(path) -> str
  load(path=LOCK_PATH) -> dict           (schema-checked in code, stdlib only)
  check_lock(lock) -> dict               (the in-code schema check, for locks built in memory)
  pin_for(skill_id, lock=None) -> dict | None   (revoked entries are returned)
  is_pinned(skill_id, lock=None) -> bool        (False when revoked or absent)
  verify(path, pin) -> bool                     (installed_digest only; False, never raises)

Standard library only.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import stat
from pathlib import Path

__all__ = [
    "PinError", "EXCLUDED_DIRS", "MAX_TREE_BYTES", "LOCK_PATH", "SCHEMA_PATH",
    "tree_entries", "tree_digest", "load", "check_lock", "pin_for", "is_pinned", "verify",
]

PLUGIN_ROOT = Path(__file__).resolve().parents[3]
LOCK_PATH = PLUGIN_ROOT / "scripts" / "data" / "pins.lock.json"
SCHEMA_PATH = PLUGIN_ROOT / "scripts" / "data" / "pins.lock.schema.json"

EXCLUDED_DIRS = frozenset({"evals"})
MAX_TREE_BYTES = 64_000_000
MAX_TREE_FILES = 2_000

_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_DATE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
_TIMESTAMP = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$")
_FOLDER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_KINDS = ("review", "harness_pin")
_ENTRY_KEYS = frozenset({"id", "folder", "source", "installed_digest", "reviewer", "reviewed_at", "kind", "revoked"})
_LOCK_KEYS = frozenset({"schema", "generated_at", "bundle_id", "skills"})


class PinError(ValueError):
    """Raised with a short snake_case reason; never carries file contents."""


# Ancestors are opened with O_PATH where it exists (Linux): it needs only search (x) permission, so a
# project under a traverse-only parent (mode 711, common for shared-host homes) still digests. O_RDONLY
# would need read permission on every ancestor and made every pin look "missing" (BUG_PATTERNS.md).
_ANCESTOR_FLAGS = getattr(os, "O_PATH", os.O_RDONLY) | os.O_DIRECTORY | os.O_NOFOLLOW


def _open_dir_nofollow(path: Path) -> int:
    """Open an absolute directory, refusing a symlink at any component."""
    parts = path.parts[1:]
    handle = os.open("/", (_ANCESTOR_FLAGS & ~os.O_NOFOLLOW) if parts else os.O_RDONLY | os.O_DIRECTORY)
    try:
        for index, part in enumerate(parts):
            last = index == len(parts) - 1
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW if last else _ANCESTOR_FLAGS
            try:
                nxt = os.open(part, flags, dir_fd=handle)
            except OSError as error:
                raise PinError("tree_root_not_a_plain_directory") from error
            os.close(handle)
            handle = nxt
        return handle
    except BaseException:
        os.close(handle)
        raise


def _check_name(name: str) -> None:
    if not name or name in (".", "..") or "/" in name or "\\" in name or "\x00" in name:
        raise PinError("unsafe_entry_name")
    try:
        name.encode("utf-8")
    except UnicodeEncodeError as error:
        raise PinError("non_utf8_entry_name") from error


def _walk(handle: int, prefix: str, out: list, budget: dict) -> None:
    for name in sorted(os.listdir(handle)):
        _check_name(name)
        entry = os.stat(name, dir_fd=handle, follow_symlinks=False)
        relative = prefix + name
        if stat.S_ISLNK(entry.st_mode):
            raise PinError("symlink_in_tree")
        if stat.S_ISDIR(entry.st_mode):
            if name in EXCLUDED_DIRS:
                continue
            child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=handle)
            try:
                _walk(child, relative + "/", out, budget)
            finally:
                os.close(child)
        elif stat.S_ISREG(entry.st_mode):
            budget["files"] += 1
            budget["bytes"] += entry.st_size
            if budget["files"] > MAX_TREE_FILES or budget["bytes"] > MAX_TREE_BYTES:
                raise PinError("tree_too_large")
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=handle)
            hasher = hashlib.sha256()  # chunked loop, not hashlib.file_digest: that is Python 3.11+
            with os.fdopen(fd, "rb") as stream:
                for chunk in iter(lambda: stream.read(1 << 20), b""):
                    hasher.update(chunk)
            sha = hasher.hexdigest()
            mode = "100755" if entry.st_mode & (stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH) else "100644"
            out.append((relative, mode, sha))
        else:
            raise PinError("special_file_in_tree")


def tree_entries(path) -> list:
    """Return sorted (relative POSIX path, mode, content sha256) for every regular file.

    Excluded directories are never opened; symlinks and special files raise PinError.
    """
    root = Path(path).absolute()
    handle = _open_dir_nofollow(root)
    try:
        entries: list = []
        _walk(handle, "", entries, {"files": 0, "bytes": 0})
    finally:
        os.close(handle)
    entries.sort(key=lambda e: e[0].encode("utf-8"))
    return entries


def tree_digest(path) -> str:
    """sha256 over the sorted entry lines of ``tree_entries(path)``."""
    h = hashlib.sha256()
    for relative, mode, sha in tree_entries(path):
        h.update(f"{mode} {sha} {relative}\n".encode("utf-8"))
    return h.hexdigest()


def _check_entry(entry, index: int) -> None:
    where = f"skills[{index}]"
    if not isinstance(entry, dict):
        raise PinError(f"{where}: not_an_object")
    extra = set(entry) - _ENTRY_KEYS
    missing = _ENTRY_KEYS - set(entry)
    if extra or missing:
        raise PinError(f"{where}: bad_keys")
    if not isinstance(entry["id"], str) or not entry["id"]:
        raise PinError(f"{where}: bad_id")
    if not isinstance(entry["folder"], str) or not _FOLDER.match(entry["folder"]):
        raise PinError(f"{where}: bad_folder")
    source = entry["source"]
    if not isinstance(source, dict) or set(source) != {"repo", "commit"}:
        raise PinError(f"{where}: bad_source")
    if not isinstance(source["repo"], str) or not source["repo"]:
        raise PinError(f"{where}: bad_source_repo")
    if not isinstance(source["commit"], str) or not _COMMIT.match(source["commit"]):
        raise PinError(f"{where}: bad_source_commit")
    if not isinstance(entry["installed_digest"], str) or not _SHA256.match(entry["installed_digest"]):
        raise PinError(f"{where}: bad_installed_digest")
    if entry["kind"] not in _KINDS:
        raise PinError(f"{where}: bad_kind")
    reviewer = entry["reviewer"]
    if reviewer is not None and not isinstance(reviewer, str):
        raise PinError(f"{where}: bad_reviewer")
    if entry["kind"] == "review" and (not isinstance(reviewer, str) or len(reviewer) < 3):
        raise PinError(f"{where}: review_requires_reviewer")
    if not isinstance(entry["reviewed_at"], str) or not _DATE.match(entry["reviewed_at"]):
        raise PinError(f"{where}: bad_reviewed_at")
    if not isinstance(entry["revoked"], bool):
        raise PinError(f"{where}: bad_revoked")


def check_lock(lock) -> dict:
    """Validate a parsed lock against the schema rules in code; return it unchanged."""
    if not isinstance(lock, dict):
        raise PinError("lock_not_an_object")
    if set(lock) - _LOCK_KEYS or not {"schema", "generated_at", "skills"} <= set(lock):
        raise PinError("lock_bad_keys")
    if lock["schema"] != 1:
        raise PinError("lock_bad_schema_version")
    if not isinstance(lock["generated_at"], str) or not _TIMESTAMP.match(lock["generated_at"]):
        raise PinError("lock_bad_generated_at")
    if "bundle_id" in lock and (not isinstance(lock["bundle_id"], str) or not lock["bundle_id"]):
        raise PinError("lock_bad_bundle_id")
    if not isinstance(lock["skills"], list):
        raise PinError("lock_skills_not_a_list")
    seen = set()
    for i, entry in enumerate(lock["skills"]):
        _check_entry(entry, i)
        if entry["id"] in seen:
            raise PinError("duplicate_skill_id")
        seen.add(entry["id"])
    return lock


def load(path=LOCK_PATH) -> dict:
    """Read and check the lock. Raises PinError when missing, unparsable or invalid."""
    try:
        with open(path, "rb") as stream:
            lock = json.load(stream)
    except FileNotFoundError as error:
        raise PinError("lock_missing") from error
    except (OSError, ValueError) as error:
        raise PinError("lock_unreadable") from error
    return check_lock(lock)


def pin_for(skill_id: str, lock=None):
    """Return the entry for ``skill_id`` or None. Revoked entries are returned so callers can sweep them."""
    if lock is None:
        lock = load()
    for entry in lock["skills"]:
        if entry["id"] == skill_id:
            return entry
    return None


def is_pinned(skill_id: str, lock=None) -> bool:
    """True only for an entry that exists and is not revoked."""
    entry = pin_for(skill_id, lock)
    return entry is not None and not entry["revoked"]


def verify(path, pin) -> bool:
    """True when the tree at ``path`` digests to ``pin['installed_digest']`` and the pin is not revoked.

    Any walk failure (symlink, special file, missing tree) returns False; nothing is raised.
    """
    if not isinstance(pin, dict) or pin.get("revoked") is not False:
        return False
    expected = pin.get("installed_digest")
    if not isinstance(expected, str) or not _SHA256.match(expected):
        return False
    try:
        actual = tree_digest(path)
    except (PinError, OSError):
        return False
    return hmac.compare_digest(actual, expected)
