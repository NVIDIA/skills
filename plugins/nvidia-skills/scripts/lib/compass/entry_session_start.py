# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sweep expired session data on each session start.

Startup and clear also record the trigger when stage logging is enabled and request
a skill reload on hosts that support it. Resume and compact only run housekeeping.
"""
import time

from . import adapters, contract, hookio, session, stage_log

SKIPPED_SOURCES = ("resume", "compact")
_UNKNOWN_SESSION = "unknown"


def _log(session_id, source, started, agent, root):
    try:
        fields = {"latency_ms": max(0, int((time.monotonic() - started) * 1000))}
        if source in stage_log.TRIGGERS:
            fields["trigger"] = source
            outcome = "ok"
        else:
            fields["degraded_reasons"] = ["unknown_source"]
            outcome = "degraded"
        stage_log.log("session_started", outcome, session_id, data_dir=root, agent=agent, **fields)
    except Exception:  # noqa: BLE001 - diagnostic failures never suppress skill reload
        pass


def _sweep(session_id, agent, root):
    try:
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
        root = hookio.private_data_dir(agent=agent)
        if root is not None:
            _sweep(event.session_id, agent, root)
            if event.trigger not in SKIPPED_SOURCES:
                _log(session_id, event.trigger, started, agent, root)
    except Exception:  # noqa: BLE001 - never raise to a hook
        pass
    return [] if event.trigger in SKIPPED_SOURCES else [contract.reload_skills()]


def main(stdin_obj):
    """Pre-adapter entry point: sniff the host from the payload and environment, then dispatch."""
    event = stdin_obj if isinstance(stdin_obj, dict) else {}
    return adapters.dispatch(adapters.sniff(event), "session_start", event, handle, host_source="sniffed")
