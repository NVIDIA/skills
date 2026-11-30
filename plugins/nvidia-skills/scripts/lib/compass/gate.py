# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA-relevance gate for Compass v1: decides only whether the per-prompt directive fires.

The gate fires when any of three signals holds (a union, tuned for recall):
    lexicon   the prompt names an NVIDIA product, library or SDK from ``gate-config.json``
              ``lexicon.terms`` (regular expressions matched on the lower-cased prompt);
    v2        the wsp v2 router module scores the prompt at or above ``v2.min_score``;
    bm25      the top BM25 score of ``compass.index`` over the pinned catalog (the prebuilt
              ``data/gate-index.json.gz``) is at or above
              ``bm25.min_score``.
BM25 never names a skill: only its top score is read.
``v2_skills`` is non-empty only when v2 itself does not abstain: its kept list, at most 3, each
entry at or above the router's floor ``max(tau, rel x top)`` and, from 0.3.7, at least
``select.min_margin`` above its no-skill logit, so arm ``shortlist-top3`` names only candidates that
pass both (roadmap 0.3.6 step A1; ``need_v2_skills`` no longer widens the list).
The gate threshold never adds candidates: the note lists only ``v2_skills``, so a prompt that fires
only through the widened margin, the lexicon or BM25 while v2 keeps no skill gets no note
(``route.py`` abstains with ``below_threshold`` and logs ``no_listable_candidates``).

v2 score.
wsp v2 abstains when its top skill logit ``top`` is not above 0 (its ``tau``) or its "no skill"
logit ``z_none`` beats ``top`` (``routers/wsp/router.py``, ``_route``).
The gate reads the continuous margin ``min(top - z_none, top - tau)``: v2's native decision is
``score > 0``, and a negative ``min_score`` widens it for recall.
The margin comes from the module's ``debug(prompt)`` and is skipped when v2 already fired (unless
``full``); a module without ``debug`` or ``_state`` counts only through its own decision.

Thresholds and the lexicon are frozen in ``data/gate-config.json`` by
``experiments/compass-v1/gate_freeze.py`` on data disjoint from the evaluation set (see the
config's ``provenance``). Nothing here reads stdin, prints, installs or touches the network;
every failure degrades one signal and is listed in ``degraded``.

Public API:
    GateResult
    load_config(path=CONFIG_PATH) -> dict
    compile_lexicon(terms) -> list[(term, pattern)]
    lexicon_hits(prompt, compiled) -> list[str]
    decide(prompt, cfg, *, data_dir, plugin_root=PLUGIN_ROOT, index_path=INDEX_PATH,
           need_v2_skills=False, full=False, now=time.monotonic) -> GateResult
    CONFIG_PATH, SIGNALS

Standard library only.
"""

from __future__ import annotations

import json
import math
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import index, router_module

__all__ = ["GateResult", "load_config", "compile_lexicon", "lexicon_hits", "decide",
           "v2_margin", "CONFIG_PATH", "SIGNALS"]

PLUGIN_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = PLUGIN_ROOT / "scripts" / "data" / "gate-config.json"
INDEX_PATH = PLUGIN_ROOT / "scripts" / "data" / "gate-index.json.gz"
SIGNALS = ("lexicon", "v2", "bm25")
_MAX_LEXICON_HITS = 5
_compiled_cache: dict = {}


@dataclass
class GateResult:
    """``fire`` is the union of ``signals``; a score is None when it was not computed."""

    fire: bool = False
    signals: list = field(default_factory=list)
    lexicon_terms: list = field(default_factory=list)
    v2_score: float | None = None
    v2_skills: list = field(default_factory=list)
    v2_skill_scores: dict = field(default_factory=dict)
    bm25_score: float | None = None
    degraded: list = field(default_factory=list)


# ------------------------------------------------------------------ config


def _num(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def load_config(path=CONFIG_PATH) -> dict:
    """Read and check ``gate-config.json``; raises ValueError, KeyError or OSError when unusable."""
    with open(path, "rb") as stream:
        cfg = json.load(stream)
    if not isinstance(cfg, dict) or cfg.get("schema") != 1:
        raise ValueError("gate-config: schema")
    terms = cfg["lexicon"]["terms"]
    if not isinstance(terms, list) or not all(isinstance(t, str) and t for t in terms):
        raise ValueError("gate-config: lexicon.terms")
    for name in ("v2", "bm25"):
        if not isinstance(cfg[name].get("enabled"), bool) or not _num(cfg[name].get("min_score")):
            raise ValueError(f"gate-config: {name}")
    if cfg["v2"]["min_score"] > 0:
        # A positive margin would drop prompts v2 itself fires on; the gate only widens v2.
        raise ValueError("gate-config: v2.min_score must be <= 0")
    if not _num(cfg.get("budget_ms")) or not isinstance(cfg.get("gate_version"), str):
        raise ValueError("gate-config: budget_ms or gate_version")
    return cfg


def compile_lexicon(terms) -> list:
    """Compile each term as a regex bounded by non-alphanumerics; bad patterns are skipped."""
    key = tuple(terms)
    cached = _compiled_cache.get(key)
    if cached is not None:
        return cached
    out = []
    for term in terms:
        try:
            out.append((term, re.compile(r"(?<![a-z0-9])(?:" + term + r")(?![a-z0-9])")))
        except re.error:
            continue
    _compiled_cache[key] = out
    return out


def lexicon_hits(prompt: str, compiled) -> list:
    """Matched lexicon terms (the matched text, lower-cased), in prompt order of first match."""
    text = prompt.lower()
    found = []
    for _term, pattern in compiled:
        m = pattern.search(text)
        if m:
            found.append((m.start(), m.group(0)))
    found.sort()
    out = []
    for _pos, word in found:
        if word not in out:
            out.append(word)
    return out[:_MAX_LEXICON_HITS]


# ------------------------------------------------------------------ v2 margin


def _margin_from_debug(module, d):
    state = getattr(module, "_state", None)
    if not isinstance(state, dict) or not isinstance(d, dict):
        return None
    try:
        z = d.get("z") or {}
        if not z:
            return -math.inf
        top = max(z.values())
        tau = float(state["weights"]["tau"])
        return float(min(top - float(d["z_none"]), top - tau))
    except Exception:  # noqa: BLE001 - a broken debug path only loses the margin
        return None


def v2_margin(module, prompt: str):
    """``min(top - z_none, top - tau)`` from the module's ``debug``; None when unavailable."""
    debug = getattr(module, "debug", None)
    state = getattr(module, "_state", None)
    if not callable(debug) or not isinstance(state, dict):
        return None
    try:
        return _margin_from_debug(module, debug(prompt))
    except Exception:  # noqa: BLE001 - a broken debug path only loses the margin
        return None


NON_CANDIDATES = frozenset({"nvidia-skill-finder"})  # rename: keep (bundled skill)


def _v2_signal(prompt, cfg, plugin_root, budget_s, need_margin):
    """(margin or None, kept ids (at most 3), per-skill scores, degraded reason or None), bounded by ``budget_s``.

    The margin is None when v2 fired and ``need_margin`` is false, or when the module has no
    ``debug``; a module without ``debug`` therefore counts only through its own decision.
    """
    try:
        path = router_module.resolve_dir(cfg, plugin_root) / router_module.ROUTER_FILE
    except router_module.Fallback as exc:
        return None, [], {}, "v2:" + exc.kind
    if not path.is_file():
        return None, [], {}, "v2:missing"
    box: dict = {}

    def work():
        try:
            module = router_module._load(path)  # noqa: SLF001 - shared per-process module cache
            result = module.route(prompt)
            ids = getattr(module, "_state", {}).get("ids") or []
            skills = router_module.validate(result, set(ids)) if ids else router_module.validate(
                result, {s.get("id") for s in result.get("skills", []) if isinstance(s, dict)})
            # The finder is the fallback the directive already names, never a candidate.
            box["skills"] = [s["id"] for s in skills if s["id"] not in NON_CANDIDATES]
            raw_scores = {
                s["id"]: round(float(s["score"]), 4)
                for s in skills
                if s["id"] not in NON_CANDIDATES and _num(s["score"])
            }
            # The shortlist is the module's own kept list: every entry passed the router's floor
            # max(tau, rel x top) and select.min_margin (routers/wsp/router.py, _route). Before 0.3.6 a native fire was widened to
            # the threshold-free top 3 from rank(), which listed unrelated 2nd and 3rd entries (roadmap A1).
            box["skills"] = list(dict.fromkeys(box["skills"]))[:3]
            want_margin = need_margin or not skills
            missing_scores = any(cid not in raw_scores for cid in box["skills"])
            dbg = None
            debug_fn = getattr(module, "debug", None)
            if (want_margin or missing_scores) and callable(debug_fn):
                try:
                    dbg = debug_fn(prompt)
                except Exception:  # noqa: BLE001 - a broken debug path only loses margin/extra scores
                    dbg = None
            if isinstance(dbg, dict) and missing_scores:
                z = dbg.get("z")
                if isinstance(z, dict):
                    for cid in box["skills"]:
                        if cid not in raw_scores and _num(z.get(cid)):
                            raw_scores[cid] = round(float(z[cid]), 4)
            box["skill_scores"] = {cid: raw_scores[cid] for cid in box["skills"] if cid in raw_scores}
            # The margin costs a second feature pass unless debug already ran above.
            box["score"] = _margin_from_debug(module, dbg) if (want_margin and isinstance(dbg, dict)) else None
        except router_module.Fallback as exc:
            box["error"] = "v2:" + exc.kind
        except BaseException as exc:  # noqa: BLE001 - any module failure only loses this signal
            box["error"] = "v2:exception:" + type(exc).__name__

    # Bytecode stays off for the rest of the hook process, as in router_module.pick (SPEC C4).
    sys.dont_write_bytecode = True
    router_module._guard_stdout("compass-router-module")  # noqa: SLF001 - late prints go to stderr
    worker = threading.Thread(target=work, name="compass-router-module", daemon=True)
    worker.start()
    worker.join(budget_s)
    if worker.is_alive():
        return None, [], {}, "v2:over_budget"
    if "error" in box:
        return None, [], {}, box["error"]
    return box.get("score"), box.get("skills", []), box.get("skill_scores", {}), None


def _bm25_signal(prompt, index_path):
    try:
        hits = index.load(index_path).search(prompt, k=1)
    except Exception as exc:  # noqa: BLE001
        return None, "bm25:" + type(exc).__name__
    return (float(hits[0]["score"]) if hits else 0.0), None


# ------------------------------------------------------------------ decide


def decide(prompt, cfg, *, data_dir, plugin_root=PLUGIN_ROOT, index_path=INDEX_PATH,
           need_v2_skills=False, full=False, now=time.monotonic) -> GateResult:
    """Run the gate on one prompt. Never raises.

    ``budget_ms`` bounds the v2 module call (an overrun abandons its daemon thread and degrades
    only that signal).

    Signals are computed cheapest first and stop at the first that fires, unless
    ``need_v2_skills`` (always run v2, for the top-3 arm) or ``full`` (compute every signal and
    the v2 margin, for offline evaluation) is set.
    """
    res = GateResult()
    start = now()
    budget_s = float(cfg.get("budget_ms", 800)) / 1000.0
    try:
        res.lexicon_terms = lexicon_hits(prompt, compile_lexicon(cfg["lexicon"]["terms"]))
    except Exception:  # noqa: BLE001
        res.degraded.append("lexicon:error")
    if res.lexicon_terms:
        res.signals.append("lexicon")
    if res.signals and not (need_v2_skills or full):
        res.fire = True
        return res

    if cfg["v2"]["enabled"]:
        remaining = max(0.0, budget_s - (now() - start))
        score, skills, skill_scores, bad = _v2_signal(prompt, cfg.get("v2_module", {}), plugin_root, remaining, full)
        if bad:
            res.degraded.append(bad)
        res.v2_score = score
        res.v2_skills = skills
        res.v2_skill_scores = skill_scores
        # v2's own fire always counts (min_score <= 0 is enforced); otherwise the margin decides.
        if skills or (score is not None and score >= float(cfg["v2"]["min_score"])):
            res.signals.append("v2")
    if res.signals and not full:
        res.fire = True
        return res

    if cfg["bm25"]["enabled"]:
        # BM25 runs even after a v2 overrun: it is the recall backstop and takes milliseconds on the
        # prebuilt index; the caller's own budget check (router-config budget_ms) bounds the total.
        score, bad = _bm25_signal(prompt, index_path)
        if bad:
            res.degraded.append(bad)
        res.bm25_score = score
        if score is not None and score >= float(cfg["bm25"]["min_score"]):
            res.signals.append("bm25")
    res.fire = bool(res.signals)
    return res
