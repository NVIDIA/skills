# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for Unreal GPU profiling support scripts."""

from __future__ import annotations

import functools
import http.client
import ipaddress
import json
import os
import re
import subprocess
import time
import uuid
import urllib.parse
from pathlib import Path
from typing import Any, Callable


WORLD_CTX = "/Engine/Transient.GameEngine_0:GameViewportClient_0"
FRAME_LIMIT_CVARS = ("r.VSync", "t.MaxFPS")
CVAR_READ_TIMEOUT_S = 15.0


@functools.lru_cache(maxsize=None)
def system_executable(name: str) -> str:
    """Absolute path to an OS-provided binary, or `name` when it is not found.

    Windows CreateProcess searches the current directory before PATH, and
    shutil.which prepends it too, so launching a bare name lets an executable
    dropped in the working directory win the lookup. Resolve against the system
    directory first, then walk PATH with the current directory excluded.
    Returning `name` unchanged keeps the caller's existing failure handling.
    """
    directories: list[Path] = []
    if os.name == "nt":
        directories.append(Path(os.environ.get("SystemRoot") or r"C:\Windows") / "System32")
    directories += [Path(entry) for entry in os.environ.get("PATH", "").split(os.pathsep) if entry]
    try:
        cwd = Path.cwd().resolve()
    except OSError:
        cwd = None
    suffixes = ("", ".exe") if os.name == "nt" else ("",)
    for directory in directories:
        try:
            if cwd is not None and directory.resolve() == cwd:
                continue
            for suffix in suffixes:
                candidate = directory / f"{name}{suffix}"
                if candidate.is_file():
                    return str(candidate)
        except OSError:
            continue
    return name


_HOSTNAME_RE = re.compile(
    r"^(?!-)[A-Za-z0-9-]{1,63}(?<!-)(\.(?!-)[A-Za-z0-9-]{1,63}(?<!-))*\.?$")


def validate_rc_host(host: str) -> str:
    """Accept only a bare hostname or IP literal.

    The value is interpolated into f"http://{host}:{port}", so anything
    carrying userinfo, a path, or a fragment silently retargets every
    RemoteControl call: "localhost@example.com" is parsed by urllib as
    the host example.com, with "localhost" as the username.
    """
    candidate = (host or "").strip()
    if not candidate:
        raise ValueError("--rc-host must not be empty")
    literal = (candidate[1:-1] if candidate.startswith("[") and candidate.endswith("]")
               else candidate)
    try:
        ipaddress.ip_address(literal)
        return candidate
    except ValueError:
        pass
    if not _HOSTNAME_RE.match(candidate):
        raise ValueError(f"--rc-host must be a hostname or IP address, not {host!r}")
    return candidate


def http_json(method: str, url: str, body: dict[str, Any] | None, timeout: float) -> Any:
    """Call only the requested HTTP(S) endpoint; never follow redirects."""
    target = urllib.parse.urlsplit(url)
    if target.scheme not in {"http", "https"} or not target.hostname:
        raise ValueError("RemoteControl URL must use HTTP or HTTPS and include a host")
    if target.username is not None or target.password is not None or target.fragment:
        raise ValueError("RemoteControl URL must not contain credentials or a fragment")
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body, separators=(",", ":")).encode("utf-8")
        headers["Content-Type"] = "application/json"
    # A protocol-specific client cannot open local files or custom schemes.
    connection_type = http.client.HTTPSConnection if target.scheme == "https" else http.client.HTTPConnection
    connection = connection_type(target.hostname, port=target.port, timeout=timeout)
    path = urllib.parse.urlunsplit(("", "", target.path or "/", target.query, ""))
    try:
        connection.request(method, path, body=data, headers=headers)
        response = connection.getresponse()
        payload = response.read()
        if not 200 <= response.status < 300:
            detail = payload.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"{response.status} {response.reason}: {detail[:500]}")
        if not payload:
            return None
        return json.loads(payload.decode("utf-8"))
    except (OSError, http.client.HTTPException) as exc:
        raise RuntimeError(str(exc)) from exc
    finally:
        connection.close()


def wait_remote_control(base: str, deadline: float) -> None:
    last_error = ""
    while time.monotonic() < deadline:
        try:
            http_json("GET", f"{base}/remote/info", None, 2.0)
            return
        except RuntimeError as exc:
            last_error = str(exc)
            time.sleep(0.25)
    raise RuntimeError(f"RemoteControl did not answer before timeout: {last_error}")


def execute_console_command(base: str, command: str, timeout: float = 10.0) -> None:
    http_json(
        "PUT",
        f"{base}/remote/object/call",
        {
            "ObjectPath": "/Script/Engine.Default__KismetSystemLibrary",
            "FunctionName": "ExecuteConsoleCommand",
            "Parameters": {
                "WorldContextObject": WORLD_CTX,
                "Command": command,
            },
            "GenerateTransaction": False,
        },
        timeout,
    )


def resolve_level(map_content_path: str) -> str:
    leaf = map_content_path.rstrip("/").split("/")[-1]
    return f"{map_content_path}.{leaf}:PersistentLevel"


def read_viewpos(base: str, map_content_path: str, timeout: float = 10.0) -> dict[str, Any]:
    level = resolve_level(map_content_path)
    response = http_json(
        "PUT",
        f"{base}/remote/object/property",
        {
            "ObjectPath": f"{level}.PlayerCameraManager_0",
            "PropertyName": "ViewTarget",
            "Access": "READ_ACCESS",
        },
        timeout,
    )
    view_target = response["ViewTarget"]
    pov = view_target["POV"]
    return {
        "target": view_target.get("Target"),
        "location": pov.get("Location"),
        "rotation": pov.get("Rotation"),
        "fov": pov.get("FOV"),
    }


def run_gpu_clock() -> dict[str, Any]:
    cmd = [
        system_executable("nvidia-smi"),
        "--query-gpu=clocks.sm,clocks.mem,temperature.gpu",
        "--format=csv,noheader",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ok": False, "command": " ".join(cmd), "error": str(exc)}
    result: dict[str, Any] = {
        "ok": proc.returncode == 0,
        "command": " ".join(cmd),
        "stdout": (proc.stdout or "").strip(),
        "stderr": (proc.stderr or "").strip(),
        "returncode": proc.returncode,
    }
    line = result["stdout"].splitlines()[0] if result["stdout"] else ""
    fields = [part.strip() for part in line.split(",")]
    if len(fields) >= 3:
        result["sm_clock"] = fields[0]
        result["mem_clock"] = fields[1]
        result["temperature"] = fields[2]
    return result


def project_log_dir(project: str) -> Path:
    project_path = Path(project)
    return project_path.parent / "Saved" / "Logs"


def unique_stamp() -> str:
    """Return a timestamp with a short random suffix.

    Two captures started in the same second would otherwise share a directory
    and overwrite each other's artifacts.
    """
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"


def default_capture_dir(project: str, subdir: str) -> Path:
    """Return the default artifact directory for a capture under a project."""
    return Path(project).parent / "Saved" / subdir / unique_stamp()


def snapshot_log_sizes(log_dir: Path) -> dict[Path, int]:
    if not log_dir.is_dir():
        return {}
    return {path: path.stat().st_size for path in log_dir.glob("*.log") if path.is_file()}


def read_tail(path: Path, start: int) -> str:
    with path.open("rb") as handle:
        handle.seek(min(start, path.stat().st_size))
        return handle.read().decode("utf-8", errors="replace")


def wait_for_log_payload(
    log_dir: Path,
    sizes: dict[Path, int],
    extract: Callable[[str], Any],
    timeout_s: float,
    description: str,
    poll_s: float = 0.25,
) -> tuple[Path, str, Any]:
    """Poll the newest growing project log until ``extract`` returns something.

    ``extract`` is handed the text written since the snapshot and returns a
    falsy value to keep waiting. Callers differ only in what they are looking
    for, so the polling, newest-first ordering, and timeout reporting live here.
    """
    deadline = time.monotonic() + timeout_s
    last_seen = ""
    while time.monotonic() < deadline:
        if log_dir.is_dir():
            candidates = sorted(log_dir.glob("*.log"), key=lambda path: path.stat().st_mtime, reverse=True)
            for path in candidates:
                start = sizes.get(path, 0)
                if path.stat().st_size <= start:
                    continue
                text = read_tail(path, start)
                last_seen = str(path)
                found = extract(text)
                if found:
                    return path, text, found
        time.sleep(poll_s)
    raise RuntimeError(f"timed out waiting for {description} under {log_dir}; last_seen={last_seen}")


def wait_for_log_match(
    log_dir: Path,
    sizes: dict[Path, int],
    pattern: re.Pattern[str],
    timeout_s: float,
) -> tuple[Path, str, re.Match[str]]:
    return wait_for_log_payload(log_dir, sizes, pattern.search, timeout_s, "Unreal log marker")


def cvar_state_pattern(name: str) -> re.Pattern[str]:
    # A bare cvar name prints `<name> = "<value>"      LastSetBy: <source>`;
    # setting one prints the same prefix without LastSetBy.
    return re.compile(
        rf'(?<![\w.]){re.escape(name)} = "(?P<value>[^"]*)"\s+LastSetBy:\s*(?P<set_by>\w+)',
        re.IGNORECASE,
    )


def read_cvar(
    send: Callable[[str], None],
    log_dir: Path,
    name: str,
    timeout_s: float,
) -> dict[str, str]:
    """Read a cvar through the console echo; the capture grant only allows ExecuteConsoleCommand."""
    sizes = snapshot_log_sizes(log_dir)
    send(name)
    _, _, match = wait_for_log_match(log_dir, sizes, cvar_state_pattern(name), timeout_s)
    return {"value": match.group("value"), "set_by": match.group("set_by")}


def disable_frame_limits(
    send: Callable[[str], None],
    log_dir: Path,
    timeout_s: float,
    diagnostics: dict[str, Any],
    saved: list[tuple[str, str]],
) -> None:
    """Set VSync and the frame-rate cap to 0, appending each overridden prior value to saved."""
    states = diagnostics.setdefault("frame_limits", {})
    for name in FRAME_LIMIT_CVARS:
        try:
            prior = read_cvar(send, log_dir, name, timeout_s)
        except Exception as exc:
            prior = None
            states[name] = {"prior": None, "prior_set_by": None, "restored": False}
            diagnostics.setdefault("warnings", []).append(
                f"could not read {name} before overriding it, so it stays 0 after capture: {exc}"
            )
        else:
            states[name] = {"prior": prior["value"], "prior_set_by": prior["set_by"], "restored": False}
        send(f"{name} 0")
        if prior is not None:
            saved.append((name, prior["value"]))


def restore_cvars(
    send: Callable[[str], None],
    saved: list[tuple[str, str]],
    diagnostics: dict[str, Any],
) -> None:
    states = diagnostics.setdefault("frame_limits", {})
    for name, value in saved:
        argument = f'"{value}"' if not value or any(char.isspace() for char in value) else value
        try:
            send(f"{name} {argument}")
        except Exception as exc:
            diagnostics.setdefault("warnings", []).append(f"failed to restore {name} to {value!r}: {exc}")
        else:
            states.setdefault(name, {})["restored"] = True
