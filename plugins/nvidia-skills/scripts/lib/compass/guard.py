# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GPU guard decision for the PreToolUse hook (L5-T5, ADR 0005).

The guard answers one question per Bash, Write or Edit call: may the agent run a CPU library that
the skill pick ruled out?  It denies only when all four ADR 0005 conditions hold, advises once per
library per session otherwise, and never uses "ask" or updatedInput.

Conditions (all read from state on disk; nothing here runs a subprocess or touches the network):
  1. gpu_picked     a note of this session listed a GPU skill first (``_gpu_picks``, built from the skill ids in
                    the session's ``suggested.json`` and the bundled accelerator map), so a later abstaining
                    prompt does not clear it.  The ruled-out list is the union over every GPU pick of the
                    session of accel_map.ruled_out_for(top skill id), normalized to map ``cpu_library`` keys.
  2. gpu_present    this session's GPU probe result (gpu_probe.read_session, written by the
                    SessionStart hook) has status present.  Absent is False; unknown (a timed-out or
                    failed probe, or no stored result for the session) is "GPU not confirmed" and
                    also False, so the guard advises and does not deny.
                    nvidia-smi is never run on this path.
  3. detected       detect.detect finds an install, import or run of a ruled-out library.
  4. not_known_small  see KNOWN SMALL below.

KNOWN SMALL (condition 4), exactly:
  A problem is known small only when every one of these holds:
    (a) accel_map.size_threshold_for(library) is a number.  The shipped map has null for every row
        until the L5-T4 sweep sets it; null means unknown, and unknown does NOT block a refusal.
    (b) the call names at least one existing regular data file inside ``cwd`` by a literal path
        (extensions in DATA_EXTENSIONS, realpath containment, so no ``..`` or symlink escape);
    (c) the byte size of the largest such file is strictly below the threshold, read as bytes.
  A threshold with no file evidence is NOT known small, so the call is refusable.
  Literal array shapes (PLAN 4.4) are not read in this version; see the open questions in the
  L5-T5 report.

Decision table (library detected means condition 3 holds):
  mode off                              -> allow,  record abstained / disabled
  nothing detected                      -> allow,  record abstained / gate_skip
  mode refuse and 1, 2 and 4 hold       -> deny,   record guard_refused, for the first REFUSE_CAP (2)
                                                   attempts per library per session
  the same, after REFUSE_CAP refusals   -> advise once with cap_advice_text (the user may need to decide),
                                           record guard_advised with degraded_reasons [refuse_cap_reached];
                                           later attempts allow, record abstained / already_advised.
                                           The guard is a steer, not a security control: an agent can
                                           work around a refusal, for example by running code through runpy.
  otherwise, first time for the library -> advise, record guard_advised
  otherwise, library already advised    -> allow,  record abstained / no_gpu, below_size_threshold
                                                   or already_advised (advise mode, all four hold)

Public API:
    MODES = ("off", "advise", "refuse")
    Decision(action, library, reason_text, record_fields)
        action        "allow" | "advise" | "deny"
        library       detected cpu_library key, or None
        reason_text   permissionDecisionReason for deny, additionalContext for advise (factual, recommend-only
                  wording since 0.3.7), else a short
                      label for the log ("disabled", "gate_skip", ...)
        record_fields stage-log fields: stage, outcome and the optional ones (library,
                      advised_library, selected_ids, gpu, reason, degraded_reasons)
    decide(tool, cwd, session_id, mode, *, data_dir=None) -> Decision   tool: canonical contract.Tool
        Never raises: on any internal error it returns allow with record stage abstained,
        outcome failed (hook-io.md rule 1).
    size_evidence_bytes(tool, cwd) -> int | None
        Largest referenced data file in bytes, or None when the call names none.

Standard library only.
"""
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import accel_map, contract, detect, directive, gpu_probe, hookio, session

MODES = ("off", "advise", "refuse")
REFUSE_CAP = 2  # refusals per library per session before the guard advises instead (ADR 0005 amendment)
REFUSE_CAP_REASON = "refuse_cap_reached"
DATA_EXTENSIONS = (
    "csv", "tsv", "json", "jsonl", "parquet", "txt", "lp", "mps", "npy", "npz", "pkl", "pickle",
    "h5", "hdf5", "feather", "xlsx", "mtx", "dat",
)
MAX_PATH_TOKENS = 64
_PATH_TOKEN = re.compile(
    r"[\w./~-]+\.(?:" + "|".join(DATA_EXTENSIONS) + r")(?![\w.])", re.IGNORECASE
)


@dataclass
class Decision:
    action: str
    library: object = None
    reason_text: str = ""
    record_fields: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- helpers
def _text_of(tool):
    """The text a call writes or runs, from the canonical fields (never the host tool name; issue D3)."""
    kind = getattr(tool, "kind", None)
    if kind in (contract.SHELL, contract.PROCESS):
        value = tool.command
    elif kind in (contract.WRITE, contract.EDIT):
        value = tool.content
    elif kind == contract.PATCH:
        value = detect.patch_added_text(tool.patch)
    else:
        value = None
    return value if isinstance(value, str) else ""


def size_evidence_bytes(tool, cwd):
    """Byte size of the largest existing regular data file the call names inside cwd, else None."""
    text = _text_of(tool)[: detect.FILE_CAP]
    if not text or not cwd:
        return None
    try:
        root = Path(cwd).resolve(strict=True)
    except (OSError, RuntimeError):
        return None
    base_dir = root
    if tool.kind in (contract.SHELL, contract.PROCESS):
        sub_pair = detect._sub_cwd_inside(tool.workdir, cwd)
        if isinstance(sub_pair, tuple):
            try:
                base_dir = Path(sub_pair[0]).resolve(strict=True)
            except (OSError, RuntimeError):
                base_dir = root
    largest = None
    for token in _PATH_TOKEN.findall(text)[:MAX_PATH_TOKENS]:
        try:
            candidate = Path(os.path.expanduser(token))
            if not candidate.is_absolute():
                candidate = base_dir / candidate
            resolved = candidate.resolve(strict=True)
            resolved.relative_to(root)
            if not resolved.is_file():
                continue
            size = resolved.stat().st_size
        except (OSError, RuntimeError, ValueError):
            continue
        if largest is None or size > largest:
            largest = size
    return largest


def _known_small(library, tool, cwd, m):
    """Condition 4 negated; see KNOWN SMALL in the module docstring."""
    threshold = accel_map.size_threshold_for(library, m)
    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
        return False
    evidence = size_evidence_bytes(tool, cwd)
    if evidence is None:
        return False
    return evidence < threshold


def _normalize_library(name, m):
    """Map a pick's ruled-out entry (a cpu_library key or a signal such as highspy) to the map key."""
    if not isinstance(name, str) or not name.strip():
        return None
    row = accel_map.row_for_signal(name, m)
    if row is not None:
        return row["cpu_library"]
    needle = name.strip().lower()
    for row in accel_map.rows(m):
        if row["cpu_library"].lower() == needle:
            return row["cpu_library"]
    return name.strip()


def _gpu_picks(sess, m=None):
    """One pick per note of this session whose top skill maps to a GPU library, oldest first.

    Rebuilt from the skill ids in ``suggested.json`` exactly as ``route._v1_pick`` builds a note's pick record:
    each skill's name is its id and its path the pinned GitHub link, and ``expected_library`` and
    ``ruled_out_libraries`` come from the accelerator map for the top skill."""
    picks, pin = [], None
    for names in sess.suggested():
        expected = accel_map.expected_library_for(names[0], m)
        if not expected:
            continue
        pin = pin or directive.catalog_pin()
        picks.append({"skills": [{"id": n, "name": n, "path": directive.skill_link(n, pin)} for n in names],
                      "expected_library": expected,
                      "ruled_out_libraries": accel_map.ruled_out_for(names[0], m)})
    return picks


def _ruled_out(picks, m):
    """Union over GPU picks of each pick's ruled-out libraries: the record's ``ruled_out_libraries`` plus the
    map row of the pick's top skill only (ISSUES.md I1: a shortlist lists up to three skills, and a lower-ranked
    skill's CPU libraries must not be steered away from on a task the top skill owns)."""
    out = []
    for pick in picks:
        names = list(pick.get("ruled_out_libraries") or [])
        for skill in (pick.get("skills") or [])[:1]:
            if isinstance(skill, dict):
                names.extend(accel_map.ruled_out_for(str(skill.get("id", "")), m))
        for name in names:
            key = _normalize_library(name, m)
            if key and key not in out:
                out.append(key)
    return out


def _pick_for(library, picks, m):
    """The most recent GPU pick whose ruled-out set covers library, else the most recent GPU pick."""
    for pick in reversed(picks):
        if library in _ruled_out([pick], m):
            return pick
    return picks[-1] if picks else None


def _skill_phrase(pick):
    parts = []
    for skill in (pick or {}).get("skills") or []:
        if isinstance(skill, dict):
            parts.append("%s (%s)" % (skill.get("name") or skill.get("id"), skill.get("path")))
    return ", ".join(parts) if parts else "the selected skill"


def _expected_library(library, pick, m):
    expected = (pick or {}).get("expected_library")
    if isinstance(expected, str) and expected:
        return expected
    row = accel_map.row_for_signal(library, m)
    return row["expected_library"] if row else "the GPU library"


def _switch(library, m):
    row = accel_map.row_for_signal(library, m)
    return row["switch"] if row else ""


def deny_reason(library, expected, pick, gpu):
    """The deny text the model sees in refuse mode; factual, names no path other than the skill's link.

    Refuse mode is opt-in (``gpu_guard_mode: refuse``), so the text says the user turned it on."""
    gpu_name = (gpu or {}).get("name")
    gpu_part = "a GPU is available (%s)" % gpu_name if gpu_name else "a GPU is available"
    return (
        "The Skill Finder guard, which the user set to refuse, refused this call because it uses %s. "
        "The skill listed for this prompt, %s, uses %s for this task and %s, so %s may be relevant here."
        % (library, _skill_phrase(pick), expected, gpu_part, expected)
    )


def advice_text(library, expected, pick, gpu_present, known_small, switch, gpu_unknown=False):
    """Advice for one library: what the listed skill uses and what this step uses, stated as facts."""
    skills = _skill_phrase(pick)
    hint = (" GPU option for %s: %s" % (library, switch)) if switch else ""
    if known_small:
        return (
            "The data this step names is below the size threshold for %s, so %s may be enough here. "
            "The listed skill %s uses %s for larger problems." % (expected, library, skills, expected)
        )
    if not gpu_present and gpu_unknown:
        return (
            "Skill Finder could not confirm a local NVIDIA GPU in this session. If one is available, the listed "
            "skill %s uses %s; this step uses %s.%s" % (skills, expected, library, hint)
        )
    if not gpu_present:
        return (
            "No local NVIDIA GPU was detected, so %s runs on CPU here. The listed skill %s uses %s "
            "when a GPU is available." % (library, skills, expected)
        )
    return (
        "A GPU is available and the listed skill %s uses %s. This step uses %s, and %s may be relevant.%s "
        "%s may be enough if the problem is small." % (skills, expected, library, expected, hint, library)
    )


def cap_advice_text(library, expected, pick):
    """Sent once per library when the refuse cap is reached; says the guard stops refusing and the choice is the user's."""
    return (
        "The Skill Finder guard has refused %s %d times in this session and will not refuse it again. "
        "The listed skill %s uses %s; whether %s is acceptable here may be the user's decision."
        % (library, REFUSE_CAP, _skill_phrase(pick), expected, library)
    )


# ----------------------------------------------------------------------------- decision
def _decide(tool, cwd, session_id, mode, data_dir):
    if mode not in MODES:
        mode = "advise"
    if mode == "off":
        return Decision("allow", None, "disabled",
                        {"stage": "abstained", "outcome": "no_match", "reason": "disabled"})

    root = Path(data_dir) if data_dir is not None else hookio.data_dir()
    m = accel_map.load()
    sess = session.Session(session_id, root=root)

    picks = _gpu_picks(sess, m)
    gpu_picked = bool(picks)                                                # condition 1
    ruled_out = _ruled_out(picks, m) if gpu_picked else []
    findings = detect.detect(tool, cwd, ruled_out, m) if ruled_out else []
    if not findings:                                                        # condition 3 false
        return Decision("allow", None, "gate_skip",
                        {"stage": "abstained", "outcome": "no_match", "reason": "gate_skip"})

    probed = gpu_probe.read_session(session_id, root=root)                 # never runs nvidia-smi
    gpu = gpu_probe.gpu_object(probed)
    gpu_present = gpu is not None                                           # condition 2
    gpu_unknown = gpu_probe.status(probed) == gpu_probe.UNKNOWN

    libraries = []
    for finding in findings:
        key = _normalize_library(finding.get("library"), m)
        if key and key not in libraries:
            libraries.append(key)

    # Phase 1: a refusal of any library wins, before any advice state changes, so a capped library's
    # one-time notice is never spent on a call that ends in a deny for another library.
    infos, capped = [], set()
    for library in libraries:
        pick = _pick_for(library, picks, m)
        expected = _expected_library(library, pick, m)
        known_small = _known_small(library, tool, cwd, m)  # condition 4 negated
        base = {
            "library": library,
            "advised_library": expected,
            "selected_ids": [str(s.get("id")) for s in (pick or {}).get("skills") or [] if isinstance(s, dict)],
        }
        if gpu:
            base["gpu"] = gpu
        if mode == "refuse" and gpu_picked and gpu_present and not known_small:
            if sess.claim_refusal(library, REFUSE_CAP):
                fields = dict(base, stage="guard_refused", outcome="ok")
                return Decision("deny", library, deny_reason(library, expected, pick, gpu), fields)
            capped.add(library)                                             # refuse cap reached
        infos.append((library, pick, expected, known_small, base))

    # Phase 2: advice, once per library; a capped library gets the cap notice once instead.
    advice, advised_library, first_fields = [], None, None
    for library, pick, expected, known_small, base in infos:
        if library in capped:
            if sess.cap_notice_once(library):
                sess.advised_once(library)
                advice.append(cap_advice_text(library, expected, pick))
                if advised_library is None:
                    advised_library = library
                    first_fields = dict(base, stage="guard_advised", outcome="ok",
                                        degraded_reasons=[REFUSE_CAP_REASON])
                continue
        gates = []
        if not gpu_present:
            gates.append("no_gpu")
        if known_small:
            gates.append("below_size_threshold")
        if sess.advised_once(library):
            advice.append(advice_text(library, expected, pick, gpu_present, known_small, _switch(library, m),
                                      gpu_unknown))
            if advised_library is None:
                advised_library = library
                first_fields = dict(base, stage="guard_advised", outcome="ok")
                if gates:
                    first_fields["degraded_reasons"] = gates
        elif first_fields is None:
            first_fields = dict(base, stage="abstained", outcome="no_match",
                                reason=gates[0] if gates else "already_advised")
    if advice:
        return Decision("advise", advised_library, " ".join(advice), first_fields)
    if first_fields is None:
        return Decision("allow", None, "gate_skip",
                        {"stage": "abstained", "outcome": "no_match", "reason": "gate_skip"})
    return Decision("allow", libraries[0], first_fields.get("reason", "already_advised"), first_fields)


def decide(tool, cwd, session_id, mode, *, data_dir=None):
    """Decide one tool.before call for the canonical ``contract.Tool``; see the module docstring. Never raises."""
    try:
        return _decide(tool, cwd, session_id, mode, data_dir)
    except Exception:  # noqa: BLE001 - fail open, hook-io.md rule 1
        return Decision("allow", None, "error", {"stage": "abstained", "outcome": "failed"})
