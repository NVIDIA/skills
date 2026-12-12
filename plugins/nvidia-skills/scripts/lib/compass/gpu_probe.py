# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Per-session local GPU probe: run by the SessionStart hook and read by the recommendation and GPU guard hooks.

The SessionStart hook runs
`nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader`
once, with a 2 s timeout, and stores the result in that session's own folder,
``<data root>/sessions/<safe session id>/gpu-probe.json``.
Nothing is shared between sessions: every session probes again, so there is no expiry and no host or
boot key.
The guard (PreToolUse, 3 s budget) and the route summary line only read the stored result and never
run nvidia-smi.

Status of a result:
    present   nvidia-smi listed at least one GPU.
    absent    no nvidia-smi was found (nothing is run), or it exited 0 and listed no GPU.
    unknown   the query timed out, exited non-zero or could not be started.
A session with no stored result (no SessionStart for that id, or a host that sent no session id)
reads as unknown too.  Unknown is never stored as absent, and the next session probes again; the
guard treats unknown like "GPU not confirmed" (advise once, do not deny).

nvidia-smi is resolved from ``PATH`` and, failing that, from FALLBACK_DIRS, made absolute with
realpath and recorded as ``smi_path`` because hook processes can carry a reduced PATH.

Result dict:
    {"schema": 2, "status": "present" | "absent" | "unknown", "present": bool,
     "smi_path": str | None,
     "gpu": {"name", "memory_mib", "compute_capability"} | None,   # stage-log `gpu` object, first GPU
     "gpu_count": int, "driver_version": str | None, "summary": str,
     "error": str | None, "probed_at": float}

Public API:
    NO_GPU_SUMMARY, UNKNOWN_SUMMARY, QUERY, TIMEOUT_S, RECORD_NAME
    parse(stdout) -> list[dict]          rows with name, memory_mib, driver_version, compute_capability.
    smi_path() -> str | None             realpath of nvidia-smi from PATH, else FALLBACK_DIRS; None if absent.
    run_query(timeout=TIMEOUT_S, smi=None) -> list[dict]   raises on missing binary, timeout, nonzero
                                         exit or no rows.
    probe() -> dict                      run the query once now; never raises, writes nothing.
    record_path(session_id, root=None) -> Path   the session's stored result.
    probe_session(session_id, root=None) -> dict probe, then store the result for that session
                                         (not stored when session_id is None); never raises.
    read_session(session_id, root=None) -> dict | None   the stored result; never runs nvidia-smi.
    status(result) -> str                "present", "absent" or "unknown" (None reads as unknown).
    gpu_object(result) -> dict | None    the stage-log `gpu` object, or None when no GPU.
    summary_line(result) -> str          one line for a skill recommendation.
"""
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from . import hookio, private_dir, session
from ._vendor.storage import atomic_json, read_json

SCHEMA = 2
PRESENT, ABSENT, UNKNOWN = "present", "absent", "unknown"
NO_GPU_SUMMARY = "no local NVIDIA GPU detected"
UNKNOWN_SUMMARY = "local NVIDIA GPU not confirmed"
QUERY = ["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap", "--format=csv,noheader"]
TIMEOUT_S = 2.0
RECORD_NAME = "gpu-probe.json"
# Where drivers install nvidia-smi: distro packages, the NVIDIA container toolkit, WSL.
FALLBACK_DIRS = ("/usr/bin", "/usr/local/bin", "/usr/local/nvidia/bin", "/usr/lib/wsl/lib")
_NA = {"", "[n/a]", "n/a", "[not supported]", "not supported", "[unknown error]"}
_INT = re.compile(r"\d+")


def _field(value):
    value = value.strip()
    return None if value.lower() in _NA else value


def parse(stdout):
    rows = []
    for line in str(stdout).splitlines():
        if not line.strip():
            continue
        parts = line.split(",")
        if len(parts) != 4:
            continue
        name, memory, driver, cap = (_field(p) for p in parts)
        if not name:
            continue
        row = {"name": name}
        match = _INT.search(memory or "")
        if match:
            mib = int(match.group())
            # Without nounits nvidia-smi prints MiB; convert the rare GiB/MB forms explicitly.
            unit = (memory or "").lower()
            if "gib" in unit:
                mib *= 1024
            row["memory_mib"] = mib
        if driver:
            row["driver_version"] = driver
        if cap and re.fullmatch(r"\d+\.\d+", cap):
            row["compute_capability"] = cap
        rows.append(row)
    return rows


def smi_path():
    """Absolute, symlink-resolved nvidia-smi: from PATH first, else FALLBACK_DIRS; None when absent."""
    try:
        if os.name == "nt":
            # On Windows shutil.which may implicitly search the current project or run a PATHEXT script.
            # Use full executable paths from driver locations and explicitly configured absolute PATH entries.
            drivers = (("SystemRoot", "System32"), ("ProgramFiles", "NVIDIA Corporation/NVSMI"))
            folders = [os.path.join(os.environ[key], sub) for key, sub in drivers if os.environ.get(key)]
            folders.extend(os.get_exec_path())
            for folder in folders:
                if os.path.isabs(folder) and os.path.splitdrive(folder)[0]:
                    candidate = os.path.join(folder, "nvidia-smi.exe")
                    if os.path.isfile(candidate):
                        return os.path.realpath(candidate)
            return None
        found = shutil.which(QUERY[0])
        if found is None:
            for directory in FALLBACK_DIRS:
                candidate = os.path.join(directory, QUERY[0])
                if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                    found = candidate
                    break
        return os.path.realpath(found) if found else None
    except Exception:
        return None


def run_query(timeout=TIMEOUT_S, smi=None):
    smi = smi or smi_path()
    if smi is None:
        raise FileNotFoundError(QUERY[0])
    done = subprocess.run([smi] + QUERY[1:], capture_output=True, text=True, timeout=timeout, check=False)
    if done.returncode != 0:
        raise RuntimeError("exit_%d" % done.returncode)
    rows = parse(done.stdout)
    if not rows:
        raise ValueError("no_rows")
    return rows


def gpu_object(result):
    if not result or not result.get("present") or not isinstance(result.get("gpu"), dict):
        return None
    return dict(result["gpu"])


def _summary(gpu, count):
    parts = [gpu["name"]]
    if "memory_mib" in gpu:
        parts.append("%d MiB" % gpu["memory_mib"])
    if "compute_capability" in gpu:
        parts.append("compute capability " + gpu["compute_capability"])
    line = "local GPU: " + ", ".join(parts)
    if count > 1:
        line += " (%d GPUs, first shown)" % count
    return line


def _result(rows, error, smi, state):
    base = {"schema": SCHEMA, "status": state, "smi_path": smi, "probed_at": time.time(), "error": error}
    if not rows:
        base.update(present=False, gpu=None, gpu_count=0, driver_version=None,
                    summary=NO_GPU_SUMMARY if state == ABSENT else UNKNOWN_SUMMARY)
        return base
    first = rows[0]
    gpu = {k: first[k] for k in ("name", "memory_mib", "compute_capability") if k in first}
    base.update(present=True, gpu=gpu, gpu_count=len(rows), driver_version=first.get("driver_version"),
                summary=_summary(gpu, len(rows)))
    return base


def probe():
    """Run the query once now. A missing nvidia-smi or an empty list is absent; any other failure is unknown."""
    try:
        smi = smi_path()
        try:
            return _result(run_query(smi=smi), None, smi, PRESENT)
        except FileNotFoundError:
            return _result([], "not_found", smi, ABSENT)
        except ValueError as exc:
            if str(exc) == "no_rows":
                return _result([], "no_rows", smi, ABSENT)
            return _result([], str(exc)[:64] or type(exc).__name__, smi, UNKNOWN)
        except subprocess.TimeoutExpired:
            return _result([], "timeout", smi, UNKNOWN)
        except Exception as exc:  # noqa: BLE001 - non-zero exit, permission error, ...
            return _result([], str(exc)[:64] or type(exc).__name__, smi, UNKNOWN)
    except Exception:  # noqa: BLE001
        return _result([], "probe_failed", None, UNKNOWN)


def record_path(session_id, root=None):
    return session.Session(session_id, root=root).dir / RECORD_NAME


def probe_session(session_id, root=None):
    """Probe, then store the result in the session's folder; a None session id stores nothing."""
    result = probe()
    if session_id is not None:
        try:
            base = Path(root) if root is not None else hookio.data_dir()
            path = record_path(session_id, root=base)
            private_dir.ensure_private_path(base, *path.parent.relative_to(base).parts)
            atomic_json(path, result)
        except Exception:  # noqa: BLE001 - the probe result is still returned for the stage log
            pass
    return result


def read_session(session_id, root=None):
    """The result stored for this session, or None; never runs nvidia-smi."""
    if session_id is None:
        return None
    try:
        stored = read_json(record_path(session_id, root=root))
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(stored, dict) or stored.get("schema") != SCHEMA:
        return None
    if stored.get("status") not in (PRESENT, ABSENT, UNKNOWN) or not isinstance(stored.get("summary"), str):
        return None
    if not isinstance(stored.get("present"), bool) or stored["present"] != (stored["status"] == PRESENT):
        return None
    return stored


def status(result):
    if isinstance(result, dict) and result.get("status") in (PRESENT, ABSENT, UNKNOWN):
        return result["status"]
    return UNKNOWN


def summary_line(result):
    """One line for a skill recommendation: the GPU summary, the no-GPU line, or the not-confirmed line (also for None)."""
    state = status(result)
    if state == PRESENT and isinstance(result.get("summary"), str):
        return result["summary"]
    return NO_GPU_SUMMARY if state == ABSENT else UNKNOWN_SUMMARY
