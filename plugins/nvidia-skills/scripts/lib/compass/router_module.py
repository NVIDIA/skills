# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Loader and validator for the per-prompt router module in ``gate-config.json`` ``v2_module.router_module_dir``.

The module is a directory holding ``router.py`` whose ``route(prompt)`` follows the contract in
``experiments/wsp-router/SPEC.md`` section 3:

    route(prompt: str) -> {"skills": [{"id": str, "score": float, "reason": str}], "abstain": bool}

with at most 3 skills in descending score and ``abstain`` true exactly when ``skills`` is empty.
The module loads its own artifacts relative to its own file and must not print to stdout,
because stdout carries the hook's JSON output.

Since 0.3.7 the relevance gate (``gate._v2_signal``) loads the module for every prompt it scores while
``v2.enabled`` is true; ``router-config.json`` ``"router"`` is read only by the legacy BM25 pick in
``tools/compass/compass_legacy/``.
``pick()`` imports and calls the module in a daemon thread bounded by ``budget_ms`` and validates
the result. Every failure raises ``Fallback`` with a short ``kind``; the gate records ``v2:<kind>`` in
``degraded_reasons`` and loses only the v2 signal, so without v2 skills there is no note.
A thread that overruns is abandoned, not killed; it is a daemon, so it never delays process exit.

Standard library only.
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
import sys
import threading
from pathlib import Path

__all__ = ["Fallback", "pick", "resolve_dir", "validate", "DEFAULT_DIR", "ROUTER_FILE", "MAX_SKILLS"]

DEFAULT_DIR = "scripts/lib/compass/routers/wsp"
ROUTER_FILE = "router.py"
MAX_SKILLS = 3

_modules: dict = {}
_modules_lock = threading.Lock()


class Fallback(Exception):
    """The module could not give a usable answer; ``kind`` names why, for the stage log."""

    def __init__(self, kind: str):
        super().__init__(kind)
        self.kind = kind


def resolve_dir(cfg: dict, plugin_root: Path) -> Path:
    """``router_module_dir`` relative to the plugin root (an absolute path is used as is)."""
    configured = cfg.get("router_module_dir", DEFAULT_DIR)
    if not isinstance(configured, str) or not configured.strip():
        raise Fallback("bad_module_dir")
    return Path(plugin_root) / configured


def _load(path: Path):
    """Import ``path`` once per process under a name derived from its absolute path."""
    key = str(path.resolve())
    with _modules_lock:
        if key in _modules:
            return _modules[key]
    name = "compass_router_" + hashlib.sha256(key.encode()).hexdigest()[:16]
    spec = importlib.util.spec_from_file_location(name, key)
    if spec is None or spec.loader is None:
        raise ImportError("no loader for " + key)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    # The plugin folder may be read-only or shared; importing the router and anything it imports
    # must not write __pycache__ beside it (SPEC C4), so bytecode writing is off for this import.
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    finally:
        sys.dont_write_bytecode = previous
    if not callable(getattr(module, "route", None)):
        sys.modules.pop(name, None)
        raise ImportError("module has no callable route")
    with _modules_lock:
        _modules[key] = module
    return module


def _is_score(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate(result, known_ids) -> list:
    """Return the skills list of a well-formed contract result, else raise ``Fallback("malformed:<what>")``."""
    if not isinstance(result, dict):
        raise Fallback("malformed:not_a_dict")
    skills = result.get("skills")
    abstain = result.get("abstain")
    if not isinstance(skills, list):
        raise Fallback("malformed:skills_not_a_list")
    if not isinstance(abstain, bool):
        raise Fallback("malformed:abstain_not_a_bool")
    if len(skills) > MAX_SKILLS:
        raise Fallback("malformed:too_many_skills")
    if abstain != (not skills):
        raise Fallback("malformed:abstain_mismatch")
    seen = set()
    previous = math.inf
    out = []
    for skill in skills:
        if not isinstance(skill, dict):
            raise Fallback("malformed:skill_not_a_dict")
        skill_id, score, reason = skill.get("id"), skill.get("score"), skill.get("reason")
        if not isinstance(skill_id, str) or not isinstance(reason, str) or not _is_score(score):
            raise Fallback("malformed:skill_fields")
        if skill_id not in known_ids:
            raise Fallback("malformed:unknown_id")
        if skill_id in seen:
            raise Fallback("malformed:duplicate_id")
        if score > previous:
            raise Fallback("malformed:not_descending")
        seen.add(skill_id)
        previous = score
        out.append({"id": skill_id, "score": float(score), "reason": reason})
    return out


class _ThreadStdout:
    """Send writes from the router thread to stderr; stdout carries the hook output.

    The router runs on a daemon thread that may outlive the budget, so a scoped redirect is not
    enough: a late print would land on the real stdout and corrupt the hook response.
    """

    def __init__(self, real, thread_name: str):
        self._real = real
        self._name = thread_name

    def _target(self):
        return sys.stderr if threading.current_thread().name == self._name else self._real

    def write(self, data):
        return self._target().write(data)

    def flush(self):
        try:
            self._target().flush()
        except Exception:  # noqa: BLE001 - flushing must never break the hook
            pass

    def __getattr__(self, attr):
        return getattr(self._real, attr)


def _guard_stdout(thread_name: str) -> None:
    if not isinstance(sys.stdout, _ThreadStdout):
        sys.stdout = _ThreadStdout(sys.stdout, thread_name)


def pick(prompt: str, cfg: dict, plugin_root: Path, known_ids, now) -> list:
    """Run the configured module for ``prompt`` within ``budget_ms``; return its validated skills.

    ``now`` is the caller's monotonic clock in seconds, so tests that inject a clock also control
    the budget check. Raises ``Fallback`` for a missing module, an import error, an exception in
    ``route``, a malformed result, or an overrun.
    """
    path = resolve_dir(cfg, plugin_root) / ROUTER_FILE
    if not path.is_file():
        raise Fallback("missing")
    budget_s = float(cfg["budget_ms"]) / 1000.0
    box: dict = {}

    def work():
        try:
            module = _load(path)
        except BaseException as exc:  # noqa: BLE001 - any import failure means fall back
            box["error"] = "import_error:" + type(exc).__name__
            return
        try:
            box["result"] = module.route(prompt)
        except BaseException as exc:  # noqa: BLE001 - the contract says never raise; enforce it
            box["error"] = "exception:" + type(exc).__name__

    start = now()
    _guard_stdout("compass-router-module")
    # A router may import its helpers lazily on the first route call, after _load has restored the
    # flag; bytecode stays off for the whole hook process so nothing lands beside the plugin (C4).
    sys.dont_write_bytecode = True
    worker = threading.Thread(target=work, name="compass-router-module", daemon=True)
    worker.start()
    worker.join(budget_s)
    if worker.is_alive() or (now() - start) > budget_s:
        raise Fallback("over_budget")
    if "error" in box:
        raise Fallback(box["error"])
    if "result" not in box:
        raise Fallback("exception:no_result")
    return validate(box["result"], known_ids)
