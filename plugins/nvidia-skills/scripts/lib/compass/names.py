# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The plugin's names, read from ``data/names.json``, and what keeps a renamed plugin working for its users.

``data/names.json`` is the only place the plugin id, data folder name and environment-variable prefix are
written for the runtime; ``tools/rename/rename.py`` changes it and appends the previous values to ``former``.
With ``former`` empty, every function here behaves exactly like the code before names existed: ``getenv`` is
``os.environ.get`` and ``migrate_data_dir`` returns its argument without touching the disk.

Public API:
    NAMES_FILE, NAMES                      the file and its parsed content (read once per process).
    PLUGIN_ID, DATA_FOLDER, ENV_PREFIX     current values.
    FORMER                                 list of former name sets, oldest first.
    env_aliases(name) -> list[str]         former spellings of an environment variable that carries ENV_PREFIX.
    getenv(name, default=None)             ``name``, else a former spelling (one stderr note per alias per process).
    former_data_paths(path) -> list[Path]  where the same folder lived under former names (same parent folder).
    migrate_data_dir(path) -> Path         first run under a new name: copy a former data folder into ``path``,
                                           mark the old one, and return the folder to use.

Aliases never cross hosts: only the ENV_PREFIX token is mapped, so a host's own variable such as
``CLAUDE_PLUGIN_DATA`` has no alias and an adapter still reads only its own host's names (BUG_PATTERNS B6).
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
import shutil
import sys
import uuid
from pathlib import Path

PLUGIN_ROOT = Path(__file__).resolve().parents[3]
NAMES_FILE = PLUGIN_ROOT / "scripts" / "data" / "names.json"
MIGRATED_MARKER = "MIGRATED.json"
_SKIP_ON_COPY = ("skill-cache",)       # a catalog copy staged by plugin 0.3.6 or earlier; 0.3.7 never reads it, and it is large


def _load(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        value = json.load(fh)
    if not isinstance(value, dict) or value.get("schema") != 1:
        raise ValueError("names.json: schema 1 expected")
    return value


NAMES = _load(NAMES_FILE)
PLUGIN_ID = NAMES["plugin_id"]
DATA_FOLDER = NAMES["data_folder"]
ENV_PREFIX = NAMES["env_prefix"]
FORMER = [f for f in NAMES.get("former", []) if isinstance(f, dict)]
_NOTED: set = set()


def _token(prefix: str) -> re.Pattern:
    return re.compile(r"(?<![A-Z0-9])%s(?=_)" % re.escape(prefix))


def env_aliases(name: str) -> list:
    """Former spellings of ``name``: the ENV_PREFIX token replaced by each former prefix, newest first."""
    out = []
    current = _token(ENV_PREFIX)
    for old in reversed(FORMER):
        prefix = old.get("env_prefix")
        if not prefix or prefix == ENV_PREFIX:
            continue
        alias = current.sub(prefix, name)
        if alias != name and alias not in out:
            out.append(alias)
    return out


def getenv(name: str, default=None, env=None):
    """``env.get(name)`` (``env`` defaults to ``os.environ``); when that is unset or blank, the first non-blank
    former spelling."""
    env = os.environ if env is None else env
    value = env.get(name)
    if value is not None and value.strip():
        return value
    for alias in env_aliases(name):
        found = env.get(alias)
        if found is not None and found.strip():
            if alias not in _NOTED:
                _NOTED.add(alias)
                sys.stderr.write("%s: %s is deprecated; set %s instead.\n" % (PLUGIN_ID, alias, name))
            return found
    return value if value is not None else default


def _name_map(old: dict) -> dict:
    """Current value -> former value for every name that can appear in a data-folder name."""
    pairs = {}
    for key in ("plugin_id", "data_folder"):
        if old.get(key) and old[key] != NAMES[key]:
            pairs[NAMES[key]] = old[key]
    for host, market in NAMES.get("marketplaces", {}).items():
        before = (old.get("marketplaces") or {}).get(host)
        if before and before != market:
            pairs[market] = before
    return pairs


def _swap(text: str, pairs: dict) -> str:
    if not pairs:
        return text
    pattern = re.compile("|".join(re.escape(k) for k in sorted(pairs, key=len, reverse=True)))
    return pattern.sub(lambda m: pairs[m.group(0)], text)


def _candidates(path: Path) -> list:
    """``(folder, former name set)`` for each former name set that gives ``path`` another name, newest first."""
    out = []
    for old in reversed(FORMER):
        leaf = _swap(path.name, _name_map(old))
        if leaf != path.name and all(path.parent / leaf != seen for seen, _ in out):
            out.append((path.parent / leaf, old))
    return out


def former_data_paths(path) -> list:
    """The folders ``path`` would have been under each former name set, newest first, same parent folder."""
    return [folder for folder, _ in _candidates(Path(path))]


def _has_content(path: Path) -> bool:
    try:
        return any(path.iterdir())
    except OSError:
        return False


def _ignore_for(root: Path):
    """copytree filter: a skill cache left by plugin 0.3.6 or earlier, staging folders and an older migration marker."""
    def ignore(directory, entries):
        top = Path(directory) == root
        return [e for e in entries if (top and e in _SKIP_ON_COPY) or ".staging-" in e or e == MIGRATED_MARKER]
    return ignore


def _tighten_tree(root: Path) -> None:
    """Set ``root`` and every folder below it to 0700; links are skipped, never followed.

    ``copytree`` copies each folder's mode from the former data folder, which an older plugin may have left 0775
    under umask 002 (``sessions/``); the copy is ours, so it gets the same 0700 rule as ``private_dir``.
    """
    os.chmod(root, 0o700)
    for folder, subfolders, _files in os.walk(root, followlinks=False):
        for name in subfolders:
            child = os.path.join(folder, name)
            if not os.path.islink(child):
                os.chmod(child, 0o700)


def _copy_into(old: Path, new: Path) -> None:
    """Copy ``old`` to a temporary sibling of ``new``, then rename it into place (an empty ``new`` is replaced)."""
    # ``new.parent`` is above the data folder (the host's folder), so it is only created when missing, never
    # tightened; the folders the plugin owns are the copied tree, made 0700 below before it is renamed into place.
    new.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = new.parent / (".%s.migrating-%s" % (new.name, uuid.uuid4().hex[:12]))
    try:
        shutil.copytree(old, tmp, symlinks=True, ignore=_ignore_for(old))
        _tighten_tree(tmp)
        try:
            os.rename(tmp, new)
        except OSError:
            if not _has_content(new):   # anything but "another hook process migrated first"
                raise
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)


def _mark(old: Path, new: Path, source: dict) -> None:
    record = {"schema": 1, "migrated_to": str(new), "from_plugin_id": source.get("plugin_id"),
              "to_plugin_id": PLUGIN_ID,
              "at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "note": "Copied on the first run under the new name; this folder is kept and no longer used."}
    try:
        with open(old / MIGRATED_MARKER, "x", encoding="utf-8") as fh:
            json.dump(record, fh, indent=1)
            fh.write("\n")
    except OSError:   # already marked, or a read-only old folder: the copy in place is what matters
        pass


def migrate_data_dir(path):
    """The data folder to use for ``path``, migrating a former one first.

    When ``path`` is missing or empty and a former folder exists without a migration marker, the former folder
    is copied into ``path`` and marked with ``MIGRATED.json``; nothing is deleted.
    If the copy fails, the former folder is returned and ``<ENV_PREFIX>_DATA_DIR`` is set for this process, so
    every reader in this hook call uses it.
    """
    if not FORMER:
        return path
    target = Path(path)
    if _has_content(target):
        return target
    for old_path, source in _candidates(target):
        if not old_path.is_dir() or (old_path / MIGRATED_MARKER).exists():
            continue
        try:
            _copy_into(old_path, target)
        except OSError:
            os.environ[ENV_PREFIX + "_DATA_DIR"] = str(old_path)
            return old_path
        _mark(old_path, target, source)
        return target
    return target
