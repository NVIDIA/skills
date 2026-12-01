# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SessionStart plumbing hook (build plan S-T3; the L1 primer text was dropped Nov 5).

Sources `resume` and `compact` return {} and do nothing else (compass v1: the hook never runs
again for a resumed or compacted session; the Claude Code and Codex hooks files match `resume` and `compact` only so the probe below can run), except that
a session with no stored GPU probe result is probed once, so a session a host reports as a resume under a new
session id still gives its guard a result.

Nothing is downloaded and nothing is created under the user's cwd (compass v1 removed the <cwd>/.claude/skills step and,
with the early return, the compact reset of L2's injected set).

Every source first runs ``session.sweep`` on the plugin's own data folder: session folders nothing changed in for
24 hours are removed (never the starting session's), so the skill names a session suggested do not outlive it, and a
0.3.6 ``prompt_claims`` map is dropped from every remaining ``state.json``.  While the stage log is off, the sweep
also deletes ``pick.json`` and ``picks.jsonl`` from every remaining folder, the starting session's included, and a
``digest.key`` left by 0.3.6 is deleted unless a ``stage-log.jsonl`` is still in the data folder
(``stage_log.remove_unused_key``).  No host's hooks file registers a session-end event in this release, so this
age-based sweep is how a finished session's folder goes away.

Steps for the other sources, each guarded on its own so one failure never skips the others:
    (Plugin 0.3.7 removed the revocation sweep with the install path: the plugin never installs, copies, downloads
    or removes a skill, so it never writes into a skills folder.)
    1. GPU probe for this session (gpu_probe.probe_session: nvidia-smi once with a 2 s timeout, stored in
       <data>/sessions/<id>/gpu-probe.json; not stored when the host sent no session id).  A timeout or
       a failed query adds ``gpu_probe_timeout`` or ``gpu_probe_failed`` and is stored as unknown.
    2. Exactly one stage-log record (only when the stage log is turned on, ``stage_log.enabled``) (``agent`` from hookio.agent_of, so Codex sessions record ``codex``): stage `session_started`, `trigger` = source (omitted when the
       source is not a schema value, which adds `unknown_source`), `gpu` when a GPU was found,
       `latency_ms`, and `degraded_reasons` with outcome `degraded` when any step failed.

Output: one ``reload_skills`` effect, which the Claude Code adapter renders as
    {"hookSpecificOutput": {"hookEventName": "SessionStart", "reloadSkills": true}}
with no additionalContext; the Codex adapter renders it as {} (issue B3) and Cursor as {}.

Public API:
    main(stdin_obj) -> dict              never raises.
    handle(event, adapter) -> [Effect]   the host-neutral step ``compass.adapters.dispatch`` calls.
"""
import time

from . import adapters, contract, gpu_probe, hookio, session, stage_log

SKIPPED_SOURCES = ("resume", "compact")
_UNKNOWN_SESSION = "unknown"


def _data_dir_arg():
    """Fallback data dir for stage_log when $COMPASS_DATA_DIR and the host's data-dir env vars are unset."""
    if hookio.has_explicit_data_env():
        return None
    return hookio.data_dir()


def _probe(session_id, reasons):
    try:
        result = gpu_probe.probe_session(session_id)
        if not isinstance(result, dict):
            reasons.append("gpu_probe_failed")
            return None
        if gpu_probe.status(result) == gpu_probe.UNKNOWN:
            reasons.append("gpu_probe_" + ("timeout" if result.get("error") == "timeout" else "failed"))
        return gpu_probe.gpu_object(result)
    except Exception:  # noqa: BLE001 - one step must not stop the others
        reasons.append("gpu_probe_failed")
        return None


def _log(session_id, source, gpu, reasons, started, agent):
    try:
        fields = {"latency_ms": max(0, int((time.monotonic() - started) * 1000))}
        if source in stage_log.TRIGGERS:
            fields["trigger"] = source
        else:
            reasons.append("unknown_source")
        if gpu:
            fields["gpu"] = gpu
        if reasons:
            fields["degraded_reasons"] = list(reasons)
        stage_log.log("session_started", "degraded" if reasons else "ok", session_id,
                      data_dir=_data_dir_arg(), agent=agent, **fields)
    except Exception:  # noqa: BLE001
        pass


def _sweep(session_id, agent):
    try:
        root = hookio.data_dir(agent=agent)
        session.sweep(root, keep=session_id, log_on=stage_log.enabled(data_dir=root, agent=agent))
        stage_log.remove_unused_key(root, agent=agent)
    except Exception:  # noqa: BLE001 - housekeeping never fails a hook
        pass


def handle(event, adapter):
    """session.started: plumbing steps, one session_started record, a ``reload_skills`` effect."""
    started = time.monotonic()
    agent = adapter.id
    try:
        session_id = event.session_id if event.session_id is not None else _UNKNOWN_SESSION
        _sweep(event.session_id, agent)
        source = event.trigger
        if source in SKIPPED_SOURCES:
            if event.session_id is not None and gpu_probe.read_session(event.session_id) is None:
                gpu_probe.probe_session(event.session_id)
            return []
        reasons = []
        gpu = _probe(event.session_id, reasons)
        _log(session_id, source, gpu, reasons, started, agent)
    except Exception:  # noqa: BLE001 - never raise to a hook
        pass
    return [contract.reload_skills()]


def main(stdin_obj):
    """Pre-adapter entry point: sniff the host from the payload and environment, then dispatch."""
    event = stdin_obj if isinstance(stdin_obj, dict) else {}
    return adapters.dispatch(adapters.sniff(event), "session_start", event, handle, host_source="sniffed")
