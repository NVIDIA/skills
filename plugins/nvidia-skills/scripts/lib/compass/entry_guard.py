# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PreToolUse entry for the GPU guard (L5-T5), run through scripts/launch.py guard.

The guard never approves a tool call: since plugin 0.3.7 no hook returns ``permissionDecision: "allow"`` (the
staged-skill read allow was removed with the skill cache), so the host's own permission mode decides every call.
The guard is off by default (``gpu_guard_mode`` ``off``); ``advise`` and ``refuse`` are user opt-ins.

Reads the canonical tool (kind and fields, never the host tool name; issue D3), cwd and session_id from
the event, picks the mode from the
gpu_guard_mode userConfig option, calls guard.decide and returns at most one effect, which the host
adapter renders (``compass.adapters``; Claude Code shapes in parentheses):
    deny_tool(reason)      permissionDecision "deny" with permissionDecisionReason
    advise_tool(text)      additionalContext only; on a host with ``advise_channel: post_result`` the advice
                           is queued instead and delivered on the matching tool.after (``entry_post_tool``)
    no effect              {}
Never "ask", never updatedInput, never exit 2 (the launcher prints {} on any exception).

Mode: hookio.option with ``choices`` maps an unrecognized value to the default, which here would
turn a typo into ``refuse``; hook-io.md says an unrecognized gpu_guard_mode means ``advise``.
This module therefore reads the raw option string and maps it itself (``mode_from_env``).

When the stage log is on (``stage_log.enabled``), every call writes one stage-log record (hook-io.md rule 5): guard_refused, guard_advised or
abstained with a reason (disabled, gate_skip, no_gpu, below_size_threshold, already_advised),
plus level L5 and latency_ms.  A malformed event still writes an abstained record.
"""
import os
import time

from . import adapters, contract, entry_post_tool, guard, hookio, stage_log
from .adapters.base import POST_RESULT

OPTION = "gpu_guard_mode"
DEFAULT_MODE = "off"  # public default (compass v1); the harness sets the mode explicitly
UNKNOWN_MODE = "advise"


def mode_from_env(*, data_dir=None, agent=None, env=None):
    """gpu_guard_mode: unset or empty means off; off, advise and refuse as written; anything else advise.

    data_dir, agent and env default to the running hook's; compass_ctl passes them explicitly."""
    raw = hookio.option(OPTION, DEFAULT_MODE, data_dir=data_dir, agent=agent, env=env)
    raw = raw.strip().lower() if isinstance(raw, str) else DEFAULT_MODE
    return raw if raw in guard.MODES else UNKNOWN_MODE


def _log(session_id, started, fields, data_dir, level="L5", agent=hookio.CLAUDE_CODE):
    try:
        fields = dict(fields)
        stage = fields.pop("stage", "abstained")
        outcome = fields.pop("outcome", "failed")
        latency = max(0, int((time.monotonic() - started) * 1000))
        stage_log.log(stage, outcome, session_id, data_dir=data_dir, level=level, agent=agent,
                      latency_ms=latency, **fields)
    except Exception:  # noqa: BLE001 - never raise to a hook
        pass


def handle(event, adapter):
    """tool.before: decide, log one record, return the effects for the host adapter to render."""
    started = time.monotonic()
    session_id = "unknown"
    data_dir = None
    agent = adapter.id
    try:
        data_dir = hookio.data_dir(agent=agent)
        if event.session_id is not None:
            session_id = event.session_id
        tool = event.tool if event.tool is not None else contract.Tool(None, contract.OTHER)
        cwd = event.cwd if event.cwd is not None else os.getcwd()
        if tool.kind == contract.READ:
            return []
        decision = guard.decide(tool, cwd, session_id, mode_from_env(), data_dir=data_dir)
        _log(session_id, started, decision.record_fields, data_dir, agent=agent)
        if decision.action == "deny":
            return [contract.deny_tool(decision.reason_text)]
        if decision.action == "advise":
            if adapter.capabilities.advise_channel == POST_RESULT:
                entry_post_tool.queue_advice(event, adapter, decision.reason_text)
                return []
            return [contract.advise_tool(decision.reason_text)]
        return []
    except Exception:  # noqa: BLE001 - never raise to a hook
        _log(session_id, started, {"stage": "abstained", "outcome": "failed"}, data_dir, agent=agent)
        return []


def main(stdin_obj):
    """Pre-adapter entry point: sniff the host from the payload and environment, then dispatch."""
    return adapters.dispatch(adapters.sniff(stdin_obj), "guard", stdin_obj, handle, host_source="sniffed")
