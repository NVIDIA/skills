# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-prompt Skill Finder note shared by every host adapter.

``route(prompt, cwd, session_id, ...)`` decides whether the current prompt gets the Skill Finder note and returns
the note text plus the pick record it wrote, or ``None`` for both when it abstained.
It is agent-neutral: nothing here reads stdin or prints, and every failure is an abstention.

Steps (``_route_v1``; each abstention names its ``reason`` from the stage-log enum):
  1. ``disabled``          userConfig ``per_prompt_pick`` is false.
  2. ``background_call``   a harness task notification, not a user prompt.
  3. ``gate_skip``         empty prompt, slash command, or fewer index tokens than ``gate.min_tokens``.
  4. ``below_threshold``   ``compass.gate`` (lexicon, wsp v2 and BM25 union; BM25 never names a skill) does not
                           fire, or no candidate can be listed.
  5. ``over_budget``       routing compute exceeded ``budget_ms``.
  6. note                  ``compass.directive``: up to three of wsp v2's candidates with a one-line description,
                           the pinned GitHub link and an ``[installed]`` mark, and the pinned install command for
                           the user. The listed skill ids are added to the session's ``suggested.json``
                           (``session.record_suggested``), which is all the opt-in GPU guard reads.

The plugin never installs, copies or downloads a skill. It keeps only the names of the skills it suggested in the
current session, for the optional GPU guard; it never stores the prompt or a digest of it, and each delivery of a
prompt gets its own note. ``hint_style`` ``ask-finder`` and ``shortlist-top3`` (and the aliases ``finder`` and
``finder-top3``) both render the note. The legacy styles ``pointer`` and ``inline``, which installed the picked
skill into the workspace, now render the note and log ``hint_style_unsupported:<style>`` in ``degraded_reasons``.

Only when the user turns the stage log on does a call count turns, write one full pick record
(``session.write_pick``; abstentions carry ``skills: []`` and ``load: "none"``) and append one stage-log record
carrying the keyed prompt digest (``compass.stage_log``); with the log off a note's skill ids are the only thing
written, and an abstention writes nothing.
Stage-log outcomes: ``ok`` for a pick and ``disabled``; ``no_match`` for ``gate_skip``, ``below_threshold``
and ``background_call``; ``timeout`` for ``over_budget``; ``failed`` for an exception or a config error.

Public API:
    RouteResult(context_text, pick_record, reason, latency_ms)
    route(prompt, cwd, session_id, *, agent="claude-code", data_dir=None, now=None,
          index_path=INDEX_PATH, config=None, gate_config=None, live_shortlist=False) -> RouteResult
    gate(prompt, min_tokens) -> str | None        the gate reason, or None when the prompt passes.
    load_config(path=CONFIG_PATH) -> dict
    CONFIG_PATH, CORPUS_PATH, INDEX_PATH, LEVEL

Standard library only.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

from . import accel_map, directive, gate as relevance_gate, hookio, index, session, stage_log

__all__ = ["RouteResult", "route", "gate", "load_config", "CONFIG_PATH", "CORPUS_PATH", "INDEX_PATH", "LEVEL"]
LEGACY_STYLES = ("pointer", "inline")   # a config naming one gets the note instead

PLUGIN_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = PLUGIN_ROOT / "scripts" / "data" / "router-config.json"
CORPUS_PATH = PLUGIN_ROOT / "scripts" / "data" / "corpus.json.gz"
INDEX_PATH = PLUGIN_ROOT / "scripts" / "data" / "gate-index.json.gz"
LEVEL = "L2"
_UNKNOWN_VERSION = "l2-unknown"


def process_elapsed_ms(wall=time.time) -> int:
    """Wall time in ms since this hook process started, so the log covers interpreter and import time.

    Linux reads the start time from ``/proc/self/stat`` (field 22, clock ticks since boot) against
    ``/proc/uptime``; elsewhere it is measured from the first import of the ``compass`` package
    (``compass.IMPORT_WALL``), which leaves out interpreter start-up only."""
    try:
        with open("/proc/self/stat", "rb") as f:
            stat_fields = f.read().rsplit(b")", 1)[1].split()
        with open("/proc/uptime", "rb") as f:
            uptime = float(f.read().split()[0])
        started = int(stat_fields[19]) / os.sysconf("SC_CLK_TCK")   # field 22 is index 19 after "pid (comm)"
        return max(0, int((uptime - started) * 1000))
    except (OSError, ValueError, IndexError, AttributeError):
        pass
    try:
        from . import IMPORT_WALL
    except ImportError:
        return 0
    return max(0, int((wall() - IMPORT_WALL) * 1000))

_OUTCOME_FOR_REASON = {
    "disabled": "ok",
    "gate_skip": "no_match",
    "below_threshold": "no_match",
    "not_reviewed": "no_match",
    "over_budget": "timeout",
    "background_call": "no_match",
}


@dataclass(frozen=True)
class RouteResult:
    """``context_text`` and ``pick_record`` are both None when Compass abstained; ``reason`` says why."""

    context_text: str | None
    pick_record: dict | None
    reason: str | None
    latency_ms: int


# ------------------------------------------------------------------ config and rules

def _read_json(path) -> dict:
    with open(path, "rb") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError("not_an_object")
    return value


def load_config(path=CONFIG_PATH) -> dict:
    """Read ``router-config.json``; raises on a missing file or a missing threshold field."""
    cfg = _read_json(path)
    thresholds = cfg["thresholds"]
    for key in ("absolute", "relative", "max_skills", "candidates_logged"):
        if not isinstance(thresholds[key], (int, float)) or isinstance(thresholds[key], bool):
            raise ValueError(f"thresholds.{key}: not a number")
    if not isinstance(cfg["gate"]["min_tokens"], int) or not isinstance(cfg["budget_ms"], (int, float)):
        raise ValueError("gate.min_tokens or budget_ms: not a number")
    if not isinstance(cfg.get("router_version"), str) or not cfg["router_version"]:
        raise ValueError("router_version: missing")
    return cfg


# ------------------------------------------------------------------ pure steps

def gate(prompt, min_tokens: int):
    """Return ``"gate_skip"`` for prompts not worth routing, else None.

    Conservative on purpose: only empty text, slash commands (which arrive typed, not expanded)
    and prompts with fewer than ``min_tokens`` index tokens are skipped. Everything else goes to
    the ranker, where the absolute threshold does the real filtering.
    """
    if not isinstance(prompt, str):
        return "gate_skip"
    text = prompt.strip()
    if not text or text.startswith("/"):
        return "gate_skip"
    if len(index.tokenize(text)) < min_tokens:
        return "gate_skip"
    return None


# ------------------------------------------------------------------ route

class _Call:
    """State of one route() call: timing, paths and the two records every exit writes."""

    def __init__(self, prompt, cwd, session_id, agent, root, now, cfg, logging):
        self.prompt = prompt
        self.cwd = cwd
        self.session_id = str(session_id)
        self.agent = agent
        self.root = root
        self.now = now
        self.start = now()
        self.budget_start = self.start
        self.cfg = cfg
        self.router_version = cfg.get("router_version", _UNKNOWN_VERSION) if cfg else _UNKNOWN_VERSION
        self.session = session.Session(session_id, root=root) if root is not None else None
        self.turn = None
        self.catalog_digest = None
        self.candidates = []
        self.scores = {}
        self.rule_ids = []
        self.degraded = []
        self.gate_fields = {}
        self.note_fields = {}
        self.logging = root is not None and logging

    def elapsed_ms(self) -> int:
        return max(0, int((self.now() - self.start) * 1000))

    def over_budget(self) -> bool:
        """Measured from ``budget_start``, which restarts once when a router module falls back to BM25."""
        return max(0, int((self.now() - self.budget_start) * 1000)) > float(self.cfg["budget_ms"])

    def _log(self, stage, outcome, **fields):
        if not self.logging:
            return
        base = {"level": LEVEL, "router_version": self.router_version, "latency_ms": self.elapsed_ms(),
                "process_ms": process_elapsed_ms()}
        if self.turn is not None:
            base["turn_index"] = self.turn
        if self.catalog_digest:
            base["catalog_digest"] = self.catalog_digest
        if self.candidates:
            base["candidate_ids"] = list(self.candidates)
        if self.scores:
            base["candidate_scores"] = dict(self.scores)
        base.update(self.gate_fields)
        base.update(self.note_fields)
        if self.degraded:
            base["degraded_reasons"] = list(self.degraded)
        base.update(fields)
        stage_log.log(stage, outcome, self.session_id, data_dir=self.root, prompt=self.prompt,
                      agent=self.agent, **base)

    def abstain(self, reason) -> RouteResult:
        outcome = _OUTCOME_FOR_REASON.get(reason, "failed")
        if self.logging and reason in _OUTCOME_FOR_REASON and self.turn is not None:
            record = session.make_pick(self.session_id, self.turn, [], "none", "abstained: " + reason,
                                       self.router_version, rule_ids=self.rule_ids)
            try:
                self.session.write_pick(record)
            except (OSError, TypeError, ValueError):
                self.degraded.append("pick_write_failed")
        fields = {"reason": reason} if reason in stage_log.REASONS else {}
        if reason == "over_budget" and self.logging:
            try:
                fields["over_budget_count"] = self.session.count_over_budget()
            except (OSError, TypeError, ValueError):
                self.degraded.append("over_budget_count_failed")
        self._log("abstained", outcome, **fields)
        return RouteResult(None, None, reason, self.elapsed_ms())


def route(prompt, cwd, session_id, *, agent="claude-code", data_dir=None, now=None,
          index_path=INDEX_PATH, config=None, gate_config=None, live_shortlist=False) -> RouteResult:
    """Decide whether ``prompt`` gets the Skill Finder note and record the decision. Never raises.

    ``cwd`` is the agent workspace, read only for the ``[installed]`` mark. ``now`` is a monotonic clock in seconds
    (default ``time.monotonic``), injectable for tests. ``index_path``, ``config`` and ``gate_config`` default to
    the plugin's own files. A live shortlist may skip the BM25-only diagnostic on an unlogged abstention.
    A ``hint_style`` that is not a note style (the removed ``pointer`` and ``inline``, or anything unknown) never
    installs: the call renders the default note and logs ``hint_style_unsupported:<style>``.
    """
    now = now or time.monotonic
    path = stage_log.resolve_data_dir(data_dir, agent=agent) or hookio._data_path(agent)
    enabled = hookio.option("per_prompt_pick", True, data_dir=path, agent=agent)
    logging = stage_log.enabled(data_dir=path, agent=agent)
    root = hookio.private_data_dir(path)
    try:
        cfg = config if config is not None else load_config()
    except (OSError, ValueError, KeyError, TypeError):
        cfg = None
    call = _Call(prompt, cwd, session_id, agent, root, now, cfg or {"budget_ms": 1000}, logging)
    if cfg is None:
        call.degraded.append("router_config_unreadable")
        return call.abstain("config_error")
    try:
        style = directive.effective_style(cfg, data_dir=path, agent=agent)
        if style not in directive.STYLES:
            call.degraded.append("hint_style_unsupported:" + str(style)[:40])
            style = directive.SHORTLIST_TOP3
        if style != cfg.get("hint_style"):
            call.cfg = cfg = dict(cfg, hint_style=style)  # userConfig option, alias normalised, or legacy replaced
        return _route_v1(call, index_path, gate_config, enabled, live_shortlist and not logging)
    except Exception as exc:  # noqa: BLE001 - a hook never fails the prompt
        call.degraded.append(type(exc).__name__)
        return call.abstain("exception")


# ------------------------------------------------------------------ relevance gate and recommendation

BACKGROUND_PREFIXES = ("<task-notification", "<task_notification")


def is_background_prompt(prompt) -> bool:
    """A harness-generated turn (a background task finishing), not something the user typed."""
    return isinstance(prompt, str) and prompt.lstrip().lower().startswith(BACKGROUND_PREFIXES)


def _route_v1(call: _Call, index_path, gate_config, enabled, live_shortlist) -> RouteResult:
    """Compass v1: the relevance gate decides whether to fire; the note recommends and never installs.

    Steps: ``disabled``, ``background_call`` (task notifications), ``gate_skip``, the gate
    (``below_threshold`` when no signal fires or no candidate can be listed), then the note.
    Skill Finder keeps only the names of the skills it suggested in the current session, for the optional GPU guard;
    it never stores the prompt or a digest of it, so a second delivery of the same prompt gets its own note.
    No install, no network and no file copy: the ``[installed]`` mark is a read-only ``stat``.
    """
    cfg = call.cfg
    style = cfg["hint_style"]
    if call.logging:
        try:
            call.turn = call.session.next_turn()
        except OSError:
            call.logging = False
    call.budget_start = call.now()  # measure routing compute, not state.json fsync latency
    if not enabled:
        return call.abstain("disabled")
    if is_background_prompt(call.prompt):
        return call.abstain("background_call")
    skip = gate(call.prompt, cfg["gate"]["min_tokens"])
    if skip:
        return call.abstain(skip)
    try:
        gcfg = gate_config if gate_config is not None else relevance_gate.load_config()
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        call.degraded.append("gate_config_unreadable")
        return call.abstain("config_error")
    res = relevance_gate.decide(call.prompt, gcfg, data_dir=call.root, index_path=index_path,
                                need_v2_skills=True, shortlist_only=live_shortlist, now=call.now)
    call.degraded.extend(res.degraded)
    call.candidates = list(res.v2_skills)
    scores = {
        cid: round(float(sc), 4)
        for cid, sc in res.v2_skill_scores.items()
        if cid in res.v2_skills and isinstance(sc, (int, float)) and not isinstance(sc, bool) and math.isfinite(sc)
    }
    if res.v2_score is not None and math.isfinite(res.v2_score):
        scores["gate:v2"] = round(float(res.v2_score), 3)
    if res.bm25_score is not None and math.isfinite(res.bm25_score):
        scores["gate:bm25"] = round(float(res.bm25_score), 3)
    call.scores = scores
    call.gate_fields = {"gate_signals": list(res.signals), "hint_style": style}
    if not res.fire:
        return call.abstain("below_threshold")
    try:
        note = directive.build_note(res.v2_skills, agent=call.agent, cwd=call.cwd)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        call.degraded.append("catalog_metadata_unreadable")
        return call.abstain("config_error")
    call.note_fields = _note_fields(res.v2_skills, note)
    if note.text is None:
        call.degraded.append("no_listable_candidates")
        return call.abstain("below_threshold")
    if call.over_budget():
        return call.abstain("over_budget")
    record = _v1_pick(call, note.listed, res.signals)
    try:
        if call.session is not None:
            call.session.record_suggested(note.listed)
        if call.logging:
            call.session.write_pick(record)
    except (OSError, TypeError, ValueError):
        call.degraded.append("pick_write_failed")
    call._log("selected", "ok", selected_ids=list(note.listed), propensity=1.0)
    return RouteResult(note.text, record, None, call.elapsed_ms())


def _note_fields(routed, note) -> dict:
    """Stage-log fields that make recall loss in the note visible.

    ``router_ranks`` maps each routed candidate to its 1-based rank; ``listed_ranks`` maps each skill the note
    lists to its 1-based position in the note; ``installed_ids`` are listed skills found in a host skill folder."""
    routed = [cid for cid in dict.fromkeys(routed or []) if isinstance(cid, str)]
    fields = {"router_ranks": {cid: n for n, cid in enumerate(routed, 1)},
              "listed_ranks": {cid: n for n, cid in enumerate(note.listed, 1)}}
    if note.installed:
        fields["installed_ids"] = list(note.installed)
    return fields


CATALOG_PIN_PATH = PLUGIN_ROOT / "scripts" / "data" / "catalog.pin.json"


def _catalog_digest() -> str:
    """``catalog:<tree_digest>`` of data/catalog.pin.json, the reviewed tree the note links to."""
    try:
        digest = _read_json(CATALOG_PIN_PATH).get("tree_digest")
    except (OSError, ValueError):
        digest = None
    return "catalog:" + digest if isinstance(digest, str) and digest else "catalog:unknown"


def _v1_pick(call: _Call, listed, signals) -> dict:
    """Pick record for a note, so the GPU guard uses the choice shown to the agent.

    ``skills`` are the skills the note listed, best first, each with its pinned GitHub link as ``path``.
    ``expected_library`` and ``ruled_out_libraries`` come from ``data/accelerator-map.json`` for the top listed
    skill only, and only when it maps to a GPU library.  ``reviewed_digest`` is the catalog pin digest.
    """
    listed = list(listed)[:3]                     # the pick record holds at most three skills
    digest = _catalog_digest() if listed else None
    pin = directive.catalog_pin()
    skills = [{"id": sid, "name": sid, "path": directive.skill_link(sid, pin), "reviewed_digest": digest}
              for sid in listed]
    try:
        expected = accel_map.expected_library_for(listed[0]) if listed else None
        ruled_out = accel_map.ruled_out_for(listed[0]) if expected else None
    except (accel_map.MapError, OSError, ValueError):
        expected, ruled_out = None, None
        call.degraded.append("accel_map_unreadable")
    sig = ", ".join(s for s in signals if isinstance(s, str)) or "none"
    return session.make_pick(call.session_id, call.turn or 0, skills, "none",
                             "relevance gate signals: " + sig, call.router_version,
                             expected_library=expected, ruled_out_libraries=ruled_out)
