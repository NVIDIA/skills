# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host adapters: the only place that knows a host's payload shape, output JSON, paths and options.

Registry: every ``<module>.py`` in this folder except ``base``, ``__init__``, ``__main__`` and files starting with
``_`` is one host adapter, whose host id is the module name with ``_`` replaced by ``-`` (``claude_code.py`` is
``claude-code``) and which exports its class as ``ADAPTER``.
The allow-list is the set of file names present, computed once; ``get`` imports a module only when the id is
in it, so no import is ever built from user input. Adding a host is adding a file (see README.md here).

Public API:
    KNOWN_HOSTS                      host ids the stage log and the event schema accept
    REGISTERED                       host id -> module name, for hosts with an adapter file
    get(host_id) -> Adapter | None   adapter instance for ``host_id``
    sniff(payload) -> Adapter        pre-adapter detection (``hookio.agent_of``), the fallback when no ``--host`` is given
    dispatch(adapter, entry, payload, handle, *, host_source="flag", host_raw=None) -> dict
        normalize the payload, run the entry's ``handle(event, adapter)``, render its effects
    declarations() -> dict           the content of ``capabilities.json``
"""
from __future__ import annotations

import importlib
from pathlib import Path

from .. import contract, hookio, names, stage_log
from .base import Adapter, Capabilities, Options, Paths

KNOWN_HOSTS = ("claude-code", "codex", "cursor", "hermes")
CAPABILITIES_FILE = "capabilities.json"
_NOT_ADAPTERS = {"__init__", "__main__", "base"}


def _registered() -> dict:
    """Host id -> module name for every adapter file in this folder (the allow-list)."""
    out = {}
    for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
        stem = path.stem
        if stem in _NOT_ADAPTERS or stem.startswith("_") or not stem.isidentifier():
            continue
        out[stem.replace("_", "-")] = stem
    return out


REGISTERED = _registered()
_CLASSES: dict = {}

__all__ = ["KNOWN_HOSTS", "REGISTERED", "Adapter", "Capabilities", "Options", "Paths", "get",
           "sniff", "dispatch", "declarations"]


def adapter_class(host_id):
    """The adapter class for a registered ``host_id``, else None."""
    module_name = REGISTERED.get(host_id) if isinstance(host_id, str) else None
    if module_name is None:
        return None
    if host_id not in _CLASSES:
        module = importlib.import_module("%s.%s" % (__name__, module_name))
        cls = getattr(module, "ADAPTER", None)
        if not (isinstance(cls, type) and issubclass(cls, Adapter) and cls.id == host_id):
            raise TypeError("adapters/%s.py must export ADAPTER with id %r" % (module_name, host_id))
        _CLASSES[host_id] = cls
    return _CLASSES[host_id]


def get(host_id):
    cls = adapter_class(host_id)
    return cls() if cls is not None else None


def sniff(payload):
    """The adapter the pre-adapter env and payload sniffing picks; always returns one."""
    return get(hookio.agent_of(payload)) or get(hookio.CLAUDE_CODE)


def dispatch(adapter, entry, payload, handle, *, host_source="flag", host_raw=None):
    """Run one hook call through ``adapter``: payload -> Event -> handle -> effects -> host JSON.

    ``host_raw`` is a ``--host`` value with no adapter: the call is rendered by the sniffed ``adapter`` and its
    stage-log records say ``agent: other`` with ``agent_raw: host_raw`` (ISSUES.md I4).
    """
    if adapter.foreign_host() is not None:
        return hookio.empty()
    event = adapter.normalize_in(contract.ENTRY_EVENTS[entry], payload)
    context = {"schema_version": contract.SCHEMA_MAJOR, "adapter": adapter.name,
               "rung": adapter.capabilities.rung, "host_source": host_source}
    if host_raw is not None:
        context.update(agent=stage_log.OTHER_AGENT, agent_raw=host_raw)
    if event.host.version is not None:
        context["host_version"] = event.host.version
    delivery = {kind: adapter.delivery(event.event, kind) for kind in contract.EFFECT_KINDS}
    token = hookio.bind_agent(adapter.id)
    if names.FORMER:  # first run under a new plugin name: bring the user's data folder along
        try:
            names.migrate_data_dir(hookio._data_path(adapter.id))
        except Exception:  # noqa: BLE001 - migration must never cost the user a hook call
            pass
    log_token = stage_log.bind_context(context, delivery)
    try:
        effects = handle(event, adapter)
    finally:
        stage_log.reset_context(log_token)
        hookio.reset_agent(token)
    return adapter.shape_out(event, effects or [])


# Declarations are rendered with only this environment, so the committed matrix never depends on the machine
# that wrote it: an adapter whose paths() read a host variable (HERMES_HOME, PI_CODING_AGENT_DIR) declares its
# documented defaults.
DECLARATION_ENV = {"HOME": "/home/user", "PATH": "/usr/bin:/bin"}


def declarations():
    """One row per known host, sorted by id; ``None`` for a host whose adapter file is not present yet."""
    rows = {}
    for host in sorted(set(KNOWN_HOSTS) | set(REGISTERED)):
        cls = adapter_class(host)
        rows[host] = cls().declaration(env=DECLARATION_ENV) if cls is not None else None
    return {"schema": contract.SCHEMA_ID, "adapters": rows}
