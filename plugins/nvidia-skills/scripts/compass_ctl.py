#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inspect recent Skill Finder routing decisions and manage plugin options.

Bundled inside ``plugins/nvidia-skills/scripts/`` so Cursor slash commands and CLI users can
view ``stage-log.jsonl`` or edit ``<plugin data>/config.json`` with standard library Python 3.9+ only.
Never prints or logs prompt text.

Usage:
    python3 compass_ctl.py last [--data-dir DIR] [--session ID] [--count N] [--json]
    python3 compass_ctl.py config [show] [--data-dir DIR] [--json]
    python3 compass_ctl.py config set KEY=VALUE [KEY=VALUE ...] [--data-dir DIR] [--json]
    python3 compass_ctl.py config unset KEY [KEY ...] [--data-dir DIR] [--json]
    python3 compass_ctl.py config reset [--data-dir DIR] [--json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import stat
import sys

# Hooks run from the installed plugin folder: never write bytecode there or into a shared cache (Codex hook trust
# hashes the plugin, and the plugin writes only to its data folder).
sys.dont_write_bytecode = True
from pathlib import Path

LIB = Path(__file__).resolve().parent / "lib"
if str(LIB) not in sys.path:
    sys.path.insert(0, str(LIB))

from compass import directive, entry_guard, hookio, private_dir, route, stage_log  # noqa: E402
from compass._vendor.storage import atomic_json, read_json  # noqa: E402


class RefusedPath(ValueError):
    """Raised when a target config path or data directory is a symlink or non-regular file."""

LOG_NAME = "stage-log.jsonl"
TAIL_BYTES = 256 * 1024
DECISION_STAGES = ("selected", "abstained")
DECISION_LEVEL = "L2"
PLUGIN_GLOB = hookio.PLUGIN_NAME + "*"

BOOL_TRUE = {"1", "true", "yes", "on"}
BOOL_FALSE = {"0", "false", "no", "off"}
REMOVED_STYLES = ("pointer", "inline")   # legacy install styles
VALID_KEYS = ("per_prompt_pick", "hint_style", "gpu_guard_mode", "stage_log")


def _default_cursor_data_dir(environ=os.environ, home: Path | None = None) -> Path:
    """The data dir Skill Finder uses on Cursor: ``$COMPASS_DATA_DIR``, else ``$CURSOR_PLUGIN_DATA``, else the default."""
    home = home or Path.home()
    for name in (hookio.COMPASS_DATA_ENV, "CURSOR_PLUGIN_DATA"):
        raw = environ.get(name, "").strip()
        if raw:
            return Path(raw).expanduser()
    cfg = environ.get("CURSOR_CONFIG_DIR", "").strip()
    base = Path(cfg).expanduser() if cfg else (home / ".cursor")
    return base / "plugins" / "data" / hookio.DATA_FOLDER


def _candidate_log_dirs(data_dir: Path | None, environ=os.environ, home: Path | None = None) -> list[Path]:
    if data_dir is not None:
        return [Path(data_dir)]
    home = home or Path.home()
    out: list[Path] = [_default_cursor_data_dir(environ, home)]
    cfg = Path(environ.get("CURSOR_CONFIG_DIR", "").strip() or (home / ".cursor")).expanduser()
    out.extend(sorted((cfg / "plugins" / "data").glob(PLUGIN_GLOB)))
    return [d for d in dict.fromkeys(out) if (d / LOG_NAME).is_file()]


def _tail_records(path: Path, tail_bytes: int = TAIL_BYTES) -> list[dict]:
    try:
        stream = os.fdopen(private_dir.open_file(path, os.O_RDONLY), "rb") if os.name == "nt" else open(path, "rb")
        with stream as fh:
            size = fh.seek(0, os.SEEK_END)
            start = max(0, size - tail_bytes)
            fh.seek(start)
            raw_bytes = fh.read()
    except OSError:
        return []
    lines = raw_bytes.split(b"\n")
    if start > 0:
        lines = lines[1:]
    out = []
    for raw in lines:
        try:
            rec = json.loads(raw)
        except ValueError:
            continue
        if isinstance(rec, dict):
            out.append(rec)
    return out


def _num(val) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _ids(rec: dict, key: str) -> str:
    ids = rec.get(key)
    return ", ".join(str(i) for i in ids) if isinstance(ids, list) and ids else "none"


def _format_record(rec: dict) -> str:
    st = rec.get("stage", "?")
    head = f"  {rec.get('ts', '?')}  {st} ({rec.get('outcome', '?')})"
    if isinstance(rec.get("latency_ms"), int):
        head += f", Skill Finder hook {rec['latency_ms']} ms"
    lines = [head]
    if st == "abstained":
        lines.append(f"    reason: {rec.get('reason', 'not recorded')}")
    lines.append(f"    hint style: {rec.get('hint_style', 'not recorded')}; gate signals: {_ids(rec, 'gate_signals')}")
    raw_scores = rec.get("candidate_scores")
    scores = {str(k): v for k, v in raw_scores.items() if _num(v)} if isinstance(raw_scores, dict) else {}
    ids = rec.get("candidate_ids")
    if isinstance(ids, list) and ids:
        cands = ", ".join(f"{c} ({scores[str(c)]})" if str(c) in scores else str(c) for c in ids)
    else:
        cands = "none"
    lines.append(f"    candidates: {cands}")
    if st == "selected":
        named = _ids(rec, "selected_ids") if rec.get("selected_ids") else "Skill Finder only"
        lines.append(f"    named in note: {named}")
    if scores:
        ordered = [str(c) for c in (rec.get("candidate_ids") or []) if str(c) in scores]
        ordered.extend(k for k in scores if k not in ordered)
        lines.append("    scores: " + ", ".join(f"{k} {scores[k]}" for k in ordered))
    else:
        lines.append("    scores: not recorded")
    return "\n".join(lines)


def _cmd_last(args, environ, out, err, home) -> int:
    if args.count < 1:
        print("--count must be at least 1", file=err)
        return 2
    dirs = _candidate_log_dirs(args.data_dir, environ, home)
    logs = sorted((d / LOG_NAME for d in dirs if (d / LOG_NAME).is_file()),
                  key=lambda p: p.stat().st_mtime, reverse=True)
    chosen_log = None
    found: list[dict] = []
    for log_path in logs:
        recs = [
            r for r in _tail_records(log_path)
            if r.get("stage") in DECISION_STAGES
            and r.get("level") == DECISION_LEVEL
            and (args.session is None or r.get("session_id") == args.session)
        ]
        if recs:
            chosen_log = log_path
            found = recs[-args.count:]
            break
    if chosen_log is None:
        suffix = f" for session {args.session}" if args.session else ""
        print(f"no Skill Finder decision found{suffix}", file=err)
        return 1
    if args.json:
        for rec in found:
            out.write(json.dumps(rec, sort_keys=True) + "\n")
        return 0
    out.write(f"Stage log {chosen_log}:\n")
    out.write("\n".join(_format_record(r) for r in found) + "\n")
    return 0


def _parse_kv(pair: str):
    if "=" not in pair:
        raise ValueError(f"expected KEY=VALUE, got {pair!r}")
    raw_key, raw_val = pair.split("=", 1)
    key = raw_key.strip().lower()
    val = raw_val.strip()
    if key not in VALID_KEYS:
        raise ValueError(f"unknown option {key!r}; valid keys: {', '.join(VALID_KEYS)}")
    if key in ("per_prompt_pick", "stage_log"):
        low = val.lower()
        if low in BOOL_TRUE:
            return key, True
        if low in BOOL_FALSE:
            return key, False
        raise ValueError(f"{key} expects true or false, got {val!r}")
    if key == "hint_style":
        canon = directive.canonical_style(val)
        if canon in REMOVED_STYLES:
            raise ValueError(
                f"hint_style {val!r} is no longer supported. Skill Finder "
                "only recommends skills. Use config, ask-finder or shortlist-top3."
            )
        if canon not in ("config", *directive.STYLES):
            raise ValueError(
                f"hint_style must be one of config, ask-finder, shortlist-top3 (got {val!r})"
            )
        return key, canon
    if key == "gpu_guard_mode":
        if val not in ("off", "advise", "refuse"):
            raise ValueError(f"gpu_guard_mode must be off, advise or refuse (got {val!r})")
        return key, val
    raise ValueError(f"unhandled option {key!r}")


def _read_existing_config(path: Path) -> dict:
    if os.path.lexists(path):
        st = os.lstat(path)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            raise RefusedPath(f"refusing non-regular config path: {path}")
        data = read_json(path) if os.name == "nt" else json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"{path} does not contain a JSON object")
        return dict(data)
    return {}


def _ensure_private_dir(path: Path) -> None:
    if os.name == "nt":
        ok, reason = private_dir.ensure_private_dir(path)
        if not ok:
            raise RefusedPath(f"refusing data directory {path}: {reason}")
        return
    if os.path.lexists(path) and os.path.islink(path):
        raise RefusedPath(f"refusing symlinked data dir: {path}")
    if not path.is_dir():
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(path, 0o700)


def _effective_snapshot(data_dir: Path, environ) -> dict:
    try:
        rcfg = route.load_config()
    except Exception:  # noqa: BLE001
        rcfg = {"hint_style": directive.ASK_FINDER}
    # Every reader gets the agent, the data folder (the snapshot reads exactly this folder) and the option mapping
    # explicitly; the process environment is never mutated.
    where = {"data_dir": data_dir, "agent": "cursor", "env": environ}
    return {
        "per_prompt_pick": hookio.option("per_prompt_pick", True, **where),
        "hint_style": directive.effective_style(rcfg, **where),
        "gpu_guard_mode": entry_guard.mode_from_env(**where),
        "stage_log": stage_log.enabled(**where),
    }


def _cmd_config(args, environ, out, err, home) -> int:
    data_dir = Path(args.data_dir) if args.data_dir else _default_cursor_data_dir(environ, home)
    cfg_path = data_dir / hookio.CONFIG_FILE
    action = args.config_action or "show"
    try:
        if action == "show":
            stored = _read_existing_config(cfg_path) if os.path.lexists(cfg_path) else {}
        elif action == "set":
            if not args.items:
                print("config set requires at least one KEY=VALUE argument", file=err)
                return 2
            updates = dict(_parse_kv(item) for item in args.items)
            _ensure_private_dir(data_dir)
            stored = _read_existing_config(cfg_path)
            stored.update(updates)
            atomic_json(cfg_path, stored)
        elif action == "unset":
            if not args.items:
                print("config unset requires at least one KEY argument", file=err)
                return 2
            for key in args.items:
                if key.strip().lower() not in VALID_KEYS:
                    raise ValueError(f"unknown option {key!r}; valid keys: {', '.join(VALID_KEYS)}")
            if os.path.lexists(cfg_path):
                stored = _read_existing_config(cfg_path)
                targets = {key.strip().lower() for key in args.items}
                stored = {k: v for k, v in stored.items() if k.lower() not in targets}
                atomic_json(cfg_path, stored)
            else:
                stored = {}
        elif action == "reset":
            if os.path.lexists(cfg_path):
                st = os.lstat(cfg_path)
                if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                    raise RefusedPath(f"refusing non-regular config path: {cfg_path}")
                if os.name == "nt":
                    with private_dir.windows.directory(data_dir):
                        cfg_path.unlink()
                else:
                    cfg_path.unlink()
            stored = {}
        else:
            print(f"unknown config action {action!r}", file=err)
            return 2
    except (ValueError, RefusedPath, OSError) as exc:
        print(f"error: {exc}", file=err)
        return 2

    effective = _effective_snapshot(data_dir, environ)
    payload = {
        "config_path": str(cfg_path),
        "stored": stored,
        "effective": effective,
    }
    if args.json:
        out.write(json.dumps(payload, sort_keys=True) + "\n")
        return 0
    out.write(f"Config file: {cfg_path}\n")
    out.write(f"Stored overrides: {json.dumps(stored, sort_keys=True) if stored else 'none (defaults)'}\n")
    out.write("Effective options:\n")
    for key in VALID_KEYS:
        out.write(f"  {key}: {effective[key]}\n")
    return 0


def main(argv=None, environ=os.environ, out=sys.stdout, err=sys.stderr, home: Path | None = None) -> int:
    ap = argparse.ArgumentParser(description="Inspect Skill Finder routing decisions and Cursor options.")
    sub = ap.add_subparsers(dest="subcommand")

    p_last = sub.add_parser("last", help="Show the most recent L2 per-prompt routing decision.")
    p_last.add_argument("--data-dir", type=Path, default=None)
    p_last.add_argument("--session", default=None)
    p_last.add_argument("-n", "--count", "--limit", dest="count", type=int, default=1)
    p_last.add_argument("--json", action="store_true")

    p_cfg = sub.add_parser("config", help="Show or update <plugin data>/config.json.")
    p_cfg.add_argument("config_action", nargs="?", default="show", choices=("show", "set", "unset", "reset"))
    p_cfg.add_argument("items", nargs="*")
    p_cfg.add_argument("--data-dir", type=Path, default=None)
    p_cfg.add_argument("--json", action="store_true")

    try:
        args = ap.parse_args(argv)
    except SystemExit as exc:
        return 2 if exc.code else 0
    if args.subcommand == "last":
        return _cmd_last(args, environ, out, err, home)
    if args.subcommand == "config":
        return _cmd_config(args, environ, out, err, home)
    ap.print_help(file=err)
    return 2


if __name__ == "__main__":
    sys.exit(main())
