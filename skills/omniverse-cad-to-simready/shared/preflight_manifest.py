#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


PREFLIGHT_MANIFEST_ENV = "PHYSICAL_AI_PREFLIGHT_MANIFEST"
PREFLIGHT_REQUIRED_ENV = "PHYSICAL_AI_REQUIRE_PREFLIGHT"
DEFAULT_MANIFEST_NAME = "cad-to-simready-preflight.json"
_ENTRY_PATH_KEYS = ("root", "path", "venv")


def cad_to_simready_home() -> Path:
    return Path(os.environ.get("OMNIVERSE_CAD_TO_SIMREADY_HOME", "~/.omniverse-cad-to-simready")).expanduser()


def default_manifest_path() -> Path:
    state_root = os.environ.get("OMNIVERSE_CAD_TO_SIMREADY_STATE")
    if state_root:
        return Path(state_root).expanduser() / DEFAULT_MANIFEST_NAME
    return cad_to_simready_home() / "state" / DEFAULT_MANIFEST_NAME


def configured_manifest_path() -> Path:
    explicit = os.environ.get(PREFLIGHT_MANIFEST_ENV)
    return Path(explicit).expanduser() if explicit else default_manifest_path()


def load_preflight_manifest(path: Path | None = None) -> tuple[dict[str, Any] | None, Path, str | None]:
    manifest_path = path.expanduser() if path is not None else configured_manifest_path()
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, manifest_path, f"preflight manifest was not found: {manifest_path}"
    except (OSError, json.JSONDecodeError) as exc:
        return None, manifest_path, f"preflight manifest could not be read: {exc}"
    if not isinstance(payload, dict):
        return None, manifest_path, f"preflight manifest is not a JSON object: {manifest_path}"
    return payload, manifest_path, None


def preflight_required() -> bool:
    return os.environ.get(PREFLIGHT_REQUIRED_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def preflight_block_message(target: str, path: Path | None = None) -> str:
    manifest_path = path or configured_manifest_path()
    return (
        f"cad-to-simready preflight has not prepared `{target}`. "
        "Run `preflight/scripts/preflight.py` for the required targets and source the generated env file, "
        f"or set {PREFLIGHT_MANIFEST_ENV} to a ready manifest. Expected manifest: {manifest_path}"
    )


def _path_is_present(value: Any) -> bool:
    if not value:
        return False
    return Path(str(value)).expanduser().exists()


def _executable_is_present(value: Any) -> bool:
    # Local import: script_utils also uses the preflight guard helpers.
    from script_utils import find_cli

    if not value:
        return False
    text = str(value)
    if _path_is_present(text):
        return True
    has_separator = os.sep in text or (os.altsep is not None and os.altsep in text)
    return not has_separator and find_cli(text) is not None


def _entry_freshness_error(entry: dict[str, Any]) -> str | None:
    """Return a reason if a recorded `ready`/`present` entry no longer reflects reality.

    A preflight manifest is a point-in-time snapshot. If the checkout, venv,
    executable it recorded as `ready` has since disappeared, callers must not keep trusting the cached status.
    Returns None when the entry still checks out.
    """
    for key in _ENTRY_PATH_KEYS:
        value = entry.get(key)
        if value and not _path_is_present(value):
            return f"recorded {key} no longer exists: {value}"
    for key in ("executable", "usd_cli_executable"):
        executable = entry.get(key)
        if executable and not _executable_is_present(executable):
            return f"recorded executable no longer exists: {executable}"
    return None


def runtime_entry(manifest: dict[str, Any] | None, name: str) -> dict[str, Any] | None:
    if not manifest:
        return None
    runtimes = manifest.get("runtimes")
    if not isinstance(runtimes, dict):
        return None
    entry = runtimes.get(name)
    return entry if isinstance(entry, dict) else None


def upstream_entry(manifest: dict[str, Any] | None, name: str) -> dict[str, Any] | None:
    if not manifest:
        return None
    upstreams = manifest.get("upstreams")
    if not isinstance(upstreams, dict):
        return None
    entry = upstreams.get(name)
    return entry if isinstance(entry, dict) else None


def manifest_env_value(manifest: dict[str, Any] | None, name: str) -> str | None:
    if not manifest:
        return None
    env = manifest.get("env")
    if not isinstance(env, dict):
        return None
    value = env.get(name)
    return str(value) if value else None


def manifest_path_value(entry: dict[str, Any] | None, key: str) -> Path | None:
    if not entry:
        return None
    value = entry.get(key)
    if not value:
        return None
    path = Path(str(value)).expanduser().resolve()
    return path if path.exists() else None


def ready_path_from_runtime(manifest: dict[str, Any] | None, runtime_name: str, key: str = "root") -> Path | None:
    entry = runtime_entry(manifest, runtime_name)
    if not entry or entry.get("status") != "ready":
        return None
    return manifest_path_value(entry, key)


def ready_path_from_upstream(manifest: dict[str, Any] | None, upstream_name: str) -> Path | None:
    entry = upstream_entry(manifest, upstream_name)
    if not entry or entry.get("status") not in {"ready", "present"}:
        return None
    return manifest_path_value(entry, "path")


def ready_executable_from_runtime(manifest: dict[str, Any] | None, runtime_name: str) -> str | None:
    entry = runtime_entry(manifest, runtime_name)
    if not entry or entry.get("status") != "ready":
        return None
    executable = entry.get("executable")
    if not executable or not _executable_is_present(executable):
        return None
    if _path_is_present(executable):
        return str(executable)
    from script_utils import find_cli

    return find_cli(str(executable))


def preflight_status_check(target: str, component: str) -> dict[str, Any]:
    manifest, path, error = load_preflight_manifest()
    if error:
        return {
            "name": f"preflight_{target}_ready",
            "passed": False,
            "severity": "error",
            "message": preflight_block_message(target, path),
        }
    entry = runtime_entry(manifest, component) or upstream_entry(manifest, component)
    passed = bool(entry and entry.get("status") in {"ready", "present"})
    staleness_reason: str | None = None
    if passed:
        staleness_reason = _entry_freshness_error(entry)
        if staleness_reason:
            passed = False
    detail = f"Preflight manifest: {path}"
    if entry:
        detail = f"{detail}; {component} status: {entry.get('status')}"
    block_message = preflight_block_message(target, path)
    if staleness_reason:
        block_message = f"{block_message}; {component}: {staleness_reason}"
    return {
        "name": f"preflight_{target}_ready",
        "passed": passed,
        "severity": "error",
        "message": detail if passed else block_message,
    }
