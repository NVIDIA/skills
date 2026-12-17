#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare local cad-to-simready dependencies and write a preflight manifest.

Usage:
    python3 scripts/preflight.py [--check-only | --install]
    python3 scripts/preflight.py --report preflight.json --env-file preflight.env

Arguments:
    --check-only              Check local readiness (default).
    --install                 Approve downloads and package changes. Provision Content Agents tooling separately.
    --skip-content-agents     Skip upstream agentic tooling when no Content Agents capability is needed.
    --report PATH             Write the preflight manifest JSON.
    --env-file PATH           Write shell exports for downstream references.
    --powershell-env-file PATH
                              Write PowerShell env assignments for downstream references.
    --markdown-report PATH    Write a human-readable readiness report.

Exit codes:
    0 - dependency tooling is ready or explicitly skipped; domain readiness is separate
    1 - one or more selected dependency tooling is blocked
    2 - unexpected error (crash or malformed input)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any
from urllib.parse import urlparse, urlunparse


sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared"))

from script_utils import (
    ASSET_VALIDATOR_TOOL,
    ASSET_VALIDATOR_LEGACY_TOOL,
    ASSET_VALIDATOR_MODULE,
    ASSET_VALIDATOR_LEGACY_MODULE,
    find_cli, tail_text, venv_python, venv_scripts_dir, windows_arm64_cad_limitation,
)
from upstream_versions import (
    UPSTREAM_VERSION_MANIFEST_PATH,
    expected_versions,
    compatible_version,
    compatible_range,
    git_upstreams,
    package_requirement,
    package_version,
    runtime_package_names,
    runtime_requirements,
    runtime_version_mismatches,
    version_mismatches,
    version_probe_code,
)


SKILL = "cad-to-simready-preflight"
SCHEMA_VERSION = "1.0"
GIT_IDLE_SECONDS = 60
DEFAULT_TARGETS = ("conversion", "validation", "foundation-tools", "content-agents")
SECRET_NAME_PARTS = ("KEY", "TOKEN", "SECRET", "PASSWORD")
SIMREADY_RUNTIME_REQUIREMENTS = runtime_requirements("simready_validate")
SIMREADY_NO_DEPS_REQUIREMENTS = runtime_requirements("simready_validate", no_deps=True)
SIMREADY_RUNTIME_PACKAGE_NAMES = (
    *runtime_package_names("simready_validate"),
    *runtime_package_names("simready_validate", no_deps=True),
)
DEFAULT_CONVERSION_TOOLS = {
    "repo-python",
    "usd-convert-asset",
    "usd-convert-cad",
    "usd-convert-gsplat",
}
UV_INSTALL_HINT = "Install uv with: curl -LsSf https://astral.sh/uv/install.sh | sh"
OPENUSD_IMPORT_CHECK = "from pxr import Usd, UsdGeom, UsdPhysics; print(Usd.GetVersion())"
USD_CONVERT_CAD_PYTHON_ENV = "USD_CONVERT_CAD_PYTHON"
USD_CONVERT_ASSET_PYTHON_ENV = "USD_CONVERT_ASSET_PYTHON"
USD_CONVERT_ASSET_VERSION = package_version("usd-convert-asset")
USD_CONVERT_ASSET_IMPORT_CHECK = "import usd_convert_asset as m; print(m.__version__)"
USD_CONVERT_ASSET_INSTALL_HINT = (
    f"Install {package_requirement('usd-convert-asset')} into an isolated Python 3.12 (3.12.4 or later) environment and expose "
    f"that interpreter via {USD_CONVERT_ASSET_PYTHON_ENV}."
)
USD_CONVERT_GSPLAT_VERSION = package_version("usd-convert-gsplat")
USD_CONVERT_GSPLAT_IMPORT_CHECK = "import usd_convert_gsplat"
USD_CONVERT_GSPLAT_INSTALL_HINT = (
    f"Run uv sync with the manifest-pinned usd-convert-gsplat=={USD_CONVERT_GSPLAT_VERSION} package."
)
USD_CONVERT_CAD_PIP_PACKAGE = package_requirement("usd-convert-cad")
USD_CONVERT_CAD_VERSION = package_version("usd-convert-cad")
USD_CONVERT_CAD_IMPORT_CHECK = (
    "import usd_convert_cad as m; "
    "print(getattr(m, '__version__', None) or "
    "(m.get_version() if hasattr(m, 'get_version') else 'unknown'))"
)
USD_CONVERT_CAD_INSTALL_HINT = (
    "usd-convert-cad is a self-contained wheel. Install the manifest-pinned version into an isolated Python 3.12 "
    f"environment and expose that interpreter via {USD_CONVERT_CAD_PYTHON_ENV}: "
    'python3.12 -m venv "$HOME/.omniverse-cad-to-simready/venvs/usd-convert-cad" '
    '&& "$HOME/.omniverse-cad-to-simready/venvs/usd-convert-cad/bin/python" -m pip install '
    f"'{USD_CONVERT_CAD_PIP_PACKAGE}' --extra-index-url https://pypi.nvidia.com "
    f'&& export {USD_CONVERT_CAD_PYTHON_ENV}="$HOME/.omniverse-cad-to-simready/venvs/usd-convert-cad/bin/python"'
)
if platform.system() == "Windows":
    USD_CONVERT_CAD_INSTALL_HINT = (
        "In PowerShell, create the isolated interpreter and install the supported wheel:\n"
        'py -3.12 -m venv "$HOME/.omniverse-cad-to-simready/venvs/usd-convert-cad"\n'
        '$env:USD_CONVERT_CAD_PYTHON = "$HOME/.omniverse-cad-to-simready/venvs/usd-convert-cad/Scripts/python.exe"\n'
        f'& $env:USD_CONVERT_CAD_PYTHON -m pip install "{USD_CONVERT_CAD_PIP_PACKAGE}" --extra-index-url https://pypi.nvidia.com'
    )
ASSET_VALIDATOR_IMPORT_CHECK = f"import {ASSET_VALIDATOR_MODULE}"
USD_SUFFIXES = {".usd", ".usda", ".usdc", ".usdz"}
REPO_PYTHON_SOURCE_FORMATS = {"urdf", "mjcf", "mujoco"}
# Source suffixes usd-convert-cad advertises in its Supported Formats table
# (`.agents/skills/usd-convert-cad/SKILL.md`). PLY selection uses the same
# Gaussian-splat header signature as the converter references.
CAD_SOURCE_SUFFIXES = {
    ".3dm",
    ".3ds",
    ".3dxml",
    ".3mf",
    ".asm",
    ".catpart",
    ".catproduct",
    ".cgr",
    ".dae",
    ".dgn",
    ".dwg",
    ".dxf",
    ".fbx",
    ".glb",
    ".gltf",
    ".iam",
    ".ifc",
    ".ifczip",
    ".iges",
    ".igs",
    ".ipt",
    ".jt",
    ".obj",
    ".par",
    ".prt",
    ".psm",
    ".pwd",
    ".rfa",
    ".rvt",
    ".sab",
    ".sat",
    ".sldasm",
    ".sldprt",
    ".step",
    ".stl",
    ".stp",
    ".x_b",
    ".x_t",
    ".xmt",
    ".xmt_txt",
}
ASSET_SOURCE_SUFFIXES = {".fbx", ".obj", ".gltf", ".glb", ".stl"}
GSPLAT_SOURCE_SUFFIXES = {".spz"}
GSPLAT_PLY_PROPERTIES = {"scale_0", "rot_0", "opacity", "f_dc_0"}
# usd-convert-cad conversion runs from the manifest-pinned self-contained pip wheel (see
# `_check_usd_convert_cad`). This checkout is cloned only as the capability and
# agent-guidance source: `usd-convert-cad`'s SKILL.md holds the authoritative
# Supported Formats table and conversion workflow guidance. It is not used as a
# conversion runtime.
UPSTREAMS = git_upstreams()


@dataclass
class Step:
    name: str
    status: str
    message: str
    command: list[str] = field(default_factory=list)
    returncode: int | None = None
    stdout_tail: str = ""
    stderr_tail: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "status": self.status,
            "message": self.message,
        }
        if self.command:
            payload["command"] = self.command
        if self.returncode is not None:
            payload["returncode"] = self.returncode
        if self.stdout_tail:
            payload["stdout_tail"] = self.stdout_tail
        if self.stderr_tail:
            payload["stderr_tail"] = self.stderr_tail
        return payload


def _checkout_name_from_repo_url(repo_url: str) -> str:
    name = urlparse(repo_url).path.rstrip("/").rsplit("/", 1)[-1]
    return name[:-4] if name.endswith(".git") else name


def _default_home() -> Path:
    return Path(os.environ.get("OMNIVERSE_CAD_TO_SIMREADY_HOME", "~/.omniverse-cad-to-simready")).expanduser()


def _default_state_root(home: Path) -> Path:
    return Path(os.environ.get("OMNIVERSE_CAD_TO_SIMREADY_STATE", home / "state")).expanduser()


def _default_upstream_root(home: Path) -> Path:
    return Path(os.environ.get("PHYSICAL_AI_SKILL_HUB_UPSTREAM_ROOT") or os.environ.get("OMNIVERSE_CAD_TO_SIMREADY_UPSTREAM_ROOT") or "~/.physical-ai-skill-hub/upstreams").expanduser()


def _default_venv_root(home: Path) -> Path:
    return Path(os.environ.get("OMNIVERSE_CAD_TO_SIMREADY_VENV_ROOT", home / "venvs")).expanduser()


def _is_secret_name(name: str) -> bool:
    upper = name.upper()
    return any(part in upper for part in SECRET_NAME_PARTS)


def _redaction_values(env: dict[str, str]) -> list[str]:
    return [value for name, value in env.items() if value and _is_secret_name(name) and len(value) >= 4]


def _redact(text: str, secrets: list[str]) -> str:
    redacted = text
    for secret in secrets:
        redacted = redacted.replace(secret, "<redacted>")
    return redacted


def _git_transfer(command: list[str], env: dict[str, str], timeout: int) -> subprocess.CompletedProcess[str]:
    """Bound silent transfers, including a proxy that never answers CONNECT."""
    # Git's HTTP helper inherits the pipes. Killing just the parent can leave
    # communicate() blocked on Windows, with the helper still holding the clone.
    with tempfile.TemporaryFile() as log, subprocess.Popen(
        command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=os.name == "posix",
    ) as child:
        deadline = time.monotonic() + timeout
        last_progress = time.monotonic()
        while child.poll() is None:
            before = os.fstat(log.fileno()).st_size
            try:
                child.wait(timeout=min(2, GIT_IDLE_SECONDS, max(0, deadline - time.monotonic())))
            except subprocess.TimeoutExpired:
                now = time.monotonic()
                if os.fstat(log.fileno()).st_size > before:
                    last_progress = now
                if now < deadline and now - last_progress < GIT_IDLE_SECONDS:
                    continue
                if child.poll() is None:
                    try:
                        if os.name == "nt":
                            # Only the tree rooted at this newly launched Git process.
                            taskkill = Path(os.environ["SystemRoot"]) / "System32" / "taskkill.exe"
                            subprocess.run([str(taskkill), "/PID", str(child.pid), "/T", "/F"],
                                           capture_output=True, timeout=10, check=False)
                        else:
                            os.killpg(child.pid, signal.SIGKILL)
                    finally:
                        child.kill()
                raise
        log.seek(0)
        return subprocess.CompletedProcess(command, child.returncode, "", log.read().decode(errors="replace"))


def _run(
    command: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: int = 900,
    transfer: str | None = None,
) -> Step:
    command_env = env or os.environ.copy()
    secrets = _redaction_values(command_env)
    try:
        if transfer:
            print(f"Running {transfer} (idle limit {GIT_IDLE_SECONDS}s)", file=sys.stderr, flush=True)
            completed = _git_transfer(command, command_env, timeout)
        else:
            completed = subprocess.run(
                command,
                cwd=str(cwd) if cwd else None,
                env=command_env,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
    except (OSError, subprocess.TimeoutExpired) as exc:
        if transfer and isinstance(exc, subprocess.TimeoutExpired):
            return Step(transfer, "blocked", f"{transfer} timed out. Check connectivity and proxy settings.", command)
        return Step(
            name=Path(command[0]).name,
            status="blocked",
            message=f"command could not complete: {exc}",
            command=command,
        )
    status = "ready" if completed.returncode == 0 else "blocked"
    return Step(
        name=Path(command[0]).name,
        status=status,
        message="command completed" if completed.returncode == 0 else f"{transfer or 'command'} failed with exit {completed.returncode}",
        command=command,
        returncode=completed.returncode,
        stdout_tail=tail_text(_redact(completed.stdout or "", secrets)),
        stderr_tail=tail_text(_redact(completed.stderr or "", secrets)),
    )


def _package_versions_step(
    python: Path,
    package_names: tuple[str, ...],
    *,
    name: str,
    import_check: str = "",
    runtime: str | None = None,
) -> tuple[Step, dict[str, str | None]]:
    code = version_probe_code(package_names)
    if import_check:
        code = f"{import_check}; {code}"
    step = _run([str(python), "-c", code], timeout=120)
    step.name = name
    if step.status == "blocked":
        step.message = f"could not verify pinned Python runtime: {step.stderr_tail or step.message}"
        return step, {}
    try:
        installed = json.loads(step.stdout_tail.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        step.status = "blocked"
        step.message = f"Python version probe did not return JSON: {exc}"
        return step, {}
    mismatches = runtime_version_mismatches(runtime, installed) if runtime else version_mismatches(expected_versions(package_names), installed)
    if mismatches:
        step.status = "blocked"
        step.message = "; ".join(mismatches)
    else:
        step.message = "Python package versions satisfy the runtime version policy"
    return step, installed


def _path_entries(*entries: Path | None) -> list[str]:
    seen: set[str] = set()
    values: list[str] = []
    for entry in entries:
        if entry is None:
            continue
        value = str(entry.expanduser())
        if value in seen or not Path(value).is_dir():
            continue
        seen.add(value)
        values.append(value)
    return values


def _path_env_with_entries(*entries: Path | None) -> str | None:
    extra = _path_entries(*entries)
    if not extra:
        return None
    return os.pathsep.join([*extra, os.environ.get("PATH", "")])


def _user_tool_dirs() -> list[str]:
    home = Path.home()
    uv_python_dirs = sorted((home / ".local" / "share" / "uv" / "python").glob("*/bin"))
    return _path_entries(home / ".local" / "bin", home / "bin", *uv_python_dirs)


def _which(name: str, *, extra_dirs: list[str] | None = None) -> str | None:
    search_dirs = [*(extra_dirs or []), *_user_tool_dirs()]
    search_path = os.environ.get("PATH", "")
    if search_dirs:
        search_path = os.pathsep.join([*search_dirs, search_path])
    return shutil.which(name, path=search_path)


def _env_with_extra_path(*entries: Path | None) -> dict[str, str]:
    env = os.environ.copy()
    path_value = _path_env_with_entries(*entries, *[Path(value) for value in _user_tool_dirs()])
    if path_value:
        env["PATH"] = path_value
    return env


def _csv_values(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def _selected_targets(raw: str, *, skip_content_agents: bool) -> tuple[str, ...]:
    values = _csv_values(raw)
    if values:
        selected = tuple(target for target in values if target in DEFAULT_TARGETS)
    else:
        selected = tuple(DEFAULT_TARGETS)
    if skip_content_agents:
        selected = tuple(target for target in selected if target != "content-agents")
    return selected


def _looks_like_gsplat_ply(source_asset: Path) -> bool:
    try:
        with source_asset.open("rb") as stream:
            header = stream.read(64 * 1024).decode("ascii", errors="ignore").lower()
    except OSError:
        return False
    header = header.split("end_header", 1)[0]
    properties = {
        line.split()[-1]
        for line in header.splitlines()
        if line.strip().startswith("property ") and line.split()
    }
    return GSPLAT_PLY_PROPERTIES.issubset(properties)


def _normalized_source_format(source_asset: Path | None, source_format: str) -> str:
    if source_format:
        return source_format.strip().lower().lstrip(".")
    if source_asset is None:
        return ""
    suffix = source_asset.suffix.lower()
    if suffix in USD_SUFFIXES:
        return "usd"
    if suffix == ".urdf":
        return "urdf"
    if suffix in {".mjcf", ".xml"}:
        return "mujoco"
    if suffix in GSPLAT_SOURCE_SUFFIXES:
        return "gsplat"
    if suffix == ".ply":
        return "gsplat" if _looks_like_gsplat_ply(source_asset) else "ply"
    if suffix in ASSET_SOURCE_SUFFIXES:
        return "asset"
    if suffix in CAD_SOURCE_SUFFIXES:
        return "cad"
    return suffix.lstrip(".")


def _inferred_conversion_tools(source_format: str) -> set[str] | None:
    if not source_format:
        return None
    if source_format in {"usd", "openusd"}:
        return set()
    if source_format in REPO_PYTHON_SOURCE_FORMATS:
        return {"repo-python"}
    if source_format in {"asset", "mesh", "scene", "obj", "stl", "gltf", "glb", "fbx"}:
        return {"usd-convert-asset"}
    if source_format == "ply":
        return {"usd-convert-asset"}
    if source_format in {"cad", "dae", "step", "stp"}:
        return {"usd-convert-cad"}
    if source_format in {"gsplat", "spz"}:
        return {"usd-convert-gsplat"}
    return None


def _selected_conversion_tools(raw: str, source_asset: Path | None, source_format: str) -> tuple[set[str], dict[str, Any]]:
    explicit_tools = {tool for tool in _csv_values(raw) if tool in DEFAULT_CONVERSION_TOOLS}
    normalized_source_format = _normalized_source_format(source_asset, source_format)
    inferred_tools = _inferred_conversion_tools(normalized_source_format)
    if explicit_tools:
        tools = explicit_tools
        reason = "explicit"
    elif inferred_tools is not None:
        tools = inferred_tools
        reason = "source-format"
    else:
        tools = set(DEFAULT_CONVERSION_TOOLS)
        reason = "default"
    return tools, {
        "source_asset": str(source_asset) if source_asset else "",
        "source_format": normalized_source_format,
        "conversion_tools_reason": reason,
    }


def _project_venv_dir(project_root: Path | None) -> Path | None:
    if project_root is None:
        return None
    venv = project_root / ".venv"
    return venv if venv.exists() else None


def _project_venv_bin(project_root: Path | None) -> Path | None:
    venv = _project_venv_dir(project_root)
    if venv is None:
        return None
    return _venv_bin_dir(venv)


def _project_venv_python(project_root: Path | None) -> Path | None:
    venv_bin = _project_venv_bin(project_root)
    if venv_bin is None:
        return None
    python = venv_python(venv_bin.parent)
    return python if python.exists() else None


def _find_executable(name: str, *, project_root: Path | None = None) -> str | None:
    extra_dirs = _path_entries(_project_venv_bin(project_root))
    return find_cli(name) or _which(name, extra_dirs=extra_dirs)


def _find_project_root(explicit: Path | None) -> Path | None:
    candidates: list[Path] = []
    if explicit:
        candidates.append(explicit.expanduser().resolve())
    candidates.append(Path.cwd().resolve())
    candidates.extend(Path(__file__).resolve().parents)
    for candidate in candidates:
        current = candidate
        while True:
            if (current / "pyproject.toml").is_file():
                return current
            if current.parent == current:
                break
            current = current.parent
    return None


def _upstream_path(name: str, upstream_root: Path) -> Path:
    spec = UPSTREAMS[name]
    override = os.environ.get(str(spec["env"]))
    if override:
        return Path(override).expanduser().resolve()
    checkout = str(spec["checkout"]) or _checkout_name_from_repo_url(str(spec["url"]))
    return (upstream_root / checkout).expanduser().resolve()


def _git_commit(path: Path) -> str | None:
    if not (path / ".git").exists():
        return None
    completed = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30, check=False)
    return completed.stdout.strip() if completed.returncode == 0 else None


def _git_dirty(path: Path) -> bool:
    completed = subprocess.run(["git", "-C", str(path), "status", "--porcelain"], capture_output=True, text=True, timeout=30, check=False)
    return bool(completed.stdout.strip()) if completed.returncode == 0 else False


def _compatible_checkout_tag(path: Path, minimum: str) -> str | None:
    if not path.exists():
        return None
    result = subprocess.run(["git", "-C", str(path), "tag", "--points-at", "HEAD"],
                            capture_output=True, text=True, check=False)
    if result.returncode:
        return None
    return next((tag for tag in result.stdout.splitlines()
                 if compatible_version(minimum, tag)), None)


def _ensure_upstream(name: str, upstream_root: Path, *, check_only: bool, no_update: bool) -> tuple[dict[str, Any], list[Step]]:
    spec = UPSTREAMS[name]
    path = _upstream_path(name, upstream_root)
    expected_ref = str(spec["ref"])
    expected_commit = str(spec["commit"])
    explicitly_overridden = bool(os.environ.get(str(spec["env"])))
    steps: list[Step] = []
    if not path.exists():
        if check_only:
            return (
                {
                    "status": "blocked",
                    "path": str(path),
                    "url": spec["url"],
                    "ref": expected_ref,
                    "expected_commit": expected_commit,
                    "version_manifest": str(UPSTREAM_VERSION_MANIFEST_PATH),
                    "message": f"checkout is missing: {path}; requires {expected_ref} ({expected_commit})",
                },
                steps,
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        clone_env = os.environ.copy()
        clone_env["GIT_LFS_SKIP_SMUDGE"] = "1"
        command = [
            "git",
            "clone",
            "--progress",
            "--filter=blob:none",
            "--depth",
            "1",
            "--single-branch",
            "--branch",
            expected_ref,
            str(spec["url"]),
        ]
        # A timed-out clone can leave a partial .git directory that blocks a
        # clean retry and turns optional guidance into a broken checkout.
        with tempfile.TemporaryDirectory(dir=path.parent, ignore_cleanup_errors=True) as temporary:
            checkout = Path(temporary) / "checkout"
            step = _run([*command, str(checkout)], env=clone_env, timeout=1800, transfer="git clone")
            steps.append(step)
            if step.status == "ready":
                try:
                    checkout.rename(path)
                except OSError as exc:
                    step.status = "blocked"
                    step.message = f"git clone could not install checkout: {exc}"
    elif (path / ".git").exists() and not check_only and not no_update:
        if explicitly_overridden:
            steps.append(
                Step(
                    name=f"{name}_update",
                    status="skipped",
                    message="explicit upstream override is never mutated; verifying its pinned commit",
                )
            )
        elif _compatible_checkout_tag(path, expected_ref):
            steps.append(Step(name=f"{name}_update", status="skipped", message="compatible release retained"))
        elif _git_dirty(path):
            steps.append(Step(name=f"{name}_update", status="skipped", message="checkout has local changes; skipped automatic update"))
        else:
            steps.append(_run(["git", "-C", str(path), "fetch", "--progress", "--depth", "1", "origin", expected_ref],
                              timeout=600, transfer="git fetch"))
            if steps[-1].status != "blocked":
                steps.append(_run(["git", "-C", str(path), "checkout", "--detach", expected_commit], timeout=120))

    present = path.exists()
    actual_commit = _git_commit(path)
    actual_ref = _compatible_checkout_tag(path, expected_ref)
    matches_pin = actual_commit == expected_commit or (actual_ref is not None and actual_ref.lstrip("v") != expected_ref.lstrip("v"))
    status = "ready" if present and matches_pin else "blocked"
    if any(step.status == "blocked" for step in steps) or not (path / ".git").exists():
        status = "blocked"
    if steps and steps[-1].status == "blocked":
        message = steps[-1].message
    elif not present:
        message = f"checkout is missing: {path}; requires {expected_ref} ({expected_commit})"
    elif actual_commit is None:
        message = f"checkout at {path} is not a Git worktree; requires {expected_ref} ({expected_commit})"
    elif not matches_pin:
        message = f"requires {expected_ref} ({expected_commit}), found {actual_commit} at {path}"
    else:
        message = f"checkout accepts {actual_ref or expected_ref} ({actual_commit}); baseline {expected_ref}"
    return (
        {
            "status": status,
            "path": str(path),
            "url": spec["url"],
            "ref": expected_ref,
            "expected_commit": expected_commit,
            "commit": actual_commit,
            "actual_ref": actual_ref,
            "accepted_versions": compatible_range(expected_ref),
            "version_manifest": str(UPSTREAM_VERSION_MANIFEST_PATH),
            "message": message,
        },
        steps,
    )


def _runtime_entry(status: str, message: str, **extra: Any) -> dict[str, Any]:
    payload = {"status": status, "message": message}
    payload.update({key: value for key, value in extra.items() if value is not None and value != ""})
    return payload


def _manifest_blockers(
    upstreams: dict[str, dict[str, Any]],
    runtimes: dict[str, dict[str, Any]],
    services: dict[str, dict[str, Any]],
) -> list[str]:
    blockers: list[str] = []
    for category, entries in (
        ("upstream", upstreams),
        ("runtime", runtimes),
        ("service", services),
    ):
        for name, entry in sorted(entries.items()):
            if entry.get("status") == "blocked":
                message = f"{category} {name}: {entry.get('message')}"
                if category == "upstream" and name in UPSTREAMS:
                    pin = UPSTREAMS[name]
                    if pin["commit"] not in message:
                        message += f" (requires {pin['ref']} at {pin['commit']})"
                blockers.append(message)
    return blockers


def _nearest_existing_parent(path: Path) -> Path:
    current = path
    while not current.exists() and current.parent != current:
        current = current.parent
    return current


def _ensure_guidance_upstream(name: str, upstream_root: Path, *, check_only: bool, no_update: bool) -> tuple[dict[str, Any], list[Step]]:
    """Prepare an optional converter guidance checkout without gating conversion.

    The converter wrappers read the Supported Formats table from this checkout
    when it is present and fall back to their pinned built-in snapshot when it
    is not, so a missing checkout (offline, `--check-only`, failed clone) is
    reported as skipped rather than blocked. A present checkout is still held
    to the pin like any other upstream.
    """
    path = _upstream_path(name, upstream_root)
    if path.exists() or not check_only:
        entry, steps = _ensure_upstream(name, upstream_root, check_only=check_only, no_update=no_update)
        if path.exists():
            return entry, steps
        for step in steps:  # A failed clone is advisory for a guidance checkout.
            if step.status == "blocked":
                step.status = "skipped"
    else:
        steps = []
    spec = UPSTREAMS[name]
    return (
        {
            "status": "skipped",
            "optional": True,
            "path": str(path),
            "url": spec["url"],
            "ref": str(spec["ref"]),
            "expected_commit": str(spec["commit"]),
            "version_manifest": str(UPSTREAM_VERSION_MANIFEST_PATH),
            "message": (
                f"optional guidance checkout is not present at {path}; the converter wrapper uses its pinned "
                f"built-in Supported Formats snapshot (clone {spec['url']} at {spec['ref']} for the live table)"
            ),
        },
        steps,
    )


def _check_request_inputs(source_asset: Path | None, output_root: Path | None, *, check_only: bool) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []

    if source_asset is None:
        checks.append({"name": "source_asset", "status": "skipped", "message": "no source asset was provided"})
    elif not source_asset.exists():
        message = f"source asset does not exist: {source_asset}"
        checks.append({"name": "source_asset", "status": "blocked", "message": message})
        blockers.append(message)
    elif not os.access(source_asset, os.R_OK):
        message = f"source asset is not readable: {source_asset}"
        checks.append({"name": "source_asset", "status": "blocked", "message": message})
        blockers.append(message)
    else:
        checks.append({"name": "source_asset", "status": "ready", "message": "source asset exists and is readable"})

    if output_root is None:
        checks.append({"name": "output_root", "status": "skipped", "message": "no output root was provided"})
    else:
        try:
            if output_root.exists():
                if not output_root.is_dir():
                    message = f"output root exists but is not a directory: {output_root}"
                    checks.append({"name": "output_root", "status": "blocked", "message": message})
                    blockers.append(message)
                elif not os.access(output_root, os.W_OK):
                    message = f"output root is not writable: {output_root}"
                    checks.append({"name": "output_root", "status": "blocked", "message": message})
                    blockers.append(message)
                else:
                    checks.append({"name": "output_root", "status": "ready", "message": "output root exists and is writable"})
            elif check_only:
                parent = _nearest_existing_parent(output_root.parent)
                if parent.exists() and os.access(parent, os.W_OK):
                    checks.append({"name": "output_root", "status": "ready", "message": f"output root can be created under {parent}"})
                else:
                    message = f"output root parent is not writable or does not exist: {output_root.parent}"
                    checks.append({"name": "output_root", "status": "blocked", "message": message})
                    blockers.append(message)
            else:
                output_root.mkdir(parents=True, exist_ok=True)
                checks.append({"name": "output_root", "status": "ready", "message": "output root was created"})
        except OSError as exc:
            message = f"output root could not be prepared: {exc}"
            checks.append({"name": "output_root", "status": "blocked", "message": message})
            blockers.append(message)

    status = "blocked" if blockers else ("skipped" if source_asset is None and output_root is None else "ready")
    message = "request inputs are ready" if status == "ready" else "request input checks were skipped" if status == "skipped" else "; ".join(blockers)
    return _runtime_entry(
        status,
        message,
        source_asset=str(source_asset) if source_asset else "",
        output_root=str(output_root) if output_root else "",
        checks=checks,
    )


def _check_repo_python(project_root: Path | None, *, check_only: bool, skip_uv_sync: bool) -> tuple[dict[str, Any], list[Step]]:
    uv = _which("uv")
    steps: list[Step] = []
    if project_root is None:
        return _runtime_entry("skipped", "no pyproject.toml found near cwd or preflight script", executable=sys.executable), steps
    if uv is None:
        return _runtime_entry(
            "blocked",
            "`uv` was not found on PATH",
            project_root=str(project_root),
            executable=sys.executable,
            install_hint=UV_INSTALL_HINT,
        ), steps
    if not check_only and not skip_uv_sync:
        steps.append(_run([uv, "sync", "--dev", "--python", "3.12"], cwd=project_root, timeout=1800))
    status = "blocked" if any(step.status == "blocked" for step in steps) else "ready"
    message = "repo Python environment is synchronized" if status == "ready" else "repo Python environment sync failed"
    if check_only or skip_uv_sync:
        message = "repo Python environment sync was not run"
    venv = _project_venv_dir(project_root)
    repo_python = _project_venv_python(project_root)
    return _runtime_entry(
        status,
        message,
        project_root=str(project_root),
        executable=str(repo_python or sys.executable),
        uv=uv,
        venv=str(venv) if venv else "",
    ), steps


def _check_openusd_python(project_root: Path | None, *, validation_python: Path | None = None) -> tuple[dict[str, Any], list[Step]]:
    python = str(validation_python or _project_venv_python(project_root) or Path(sys.executable))
    step = _run([python, "-c", OPENUSD_IMPORT_CHECK], env=_env_with_extra_path(_project_venv_bin(project_root)), timeout=60)
    status = "ready" if step.status == "ready" else "blocked"
    message = "OpenUSD Python APIs are importable" if status == "ready" else "OpenUSD Python APIs are not importable"
    return _runtime_entry(status, message, executable=python), [step]


def _check_asset_validator(project_root: Path | None, *, validation_python: Path | None = None) -> tuple[dict[str, Any], list[Step]]:
    if validation_python is None:
        for tool in (ASSET_VALIDATOR_TOOL, ASSET_VALIDATOR_LEGACY_TOOL):
            executable = _find_executable(tool, project_root=project_root)
            if executable:
                return _runtime_entry("ready", f"{tool} CLI is on PATH", executable=executable), []
    python = str(validation_python or _project_venv_python(project_root) or Path(sys.executable))
    steps = []
    for module in (ASSET_VALIDATOR_MODULE, ASSET_VALIDATOR_LEGACY_MODULE):
        step = _run([python, "-c", f"import {module}"], env=_env_with_extra_path(_project_venv_bin(project_root)), timeout=60)
        if step.status == "ready":
            # A failed preferred-module probe is diagnostic, not a readiness gate
            # when the supported legacy fallback succeeds.
            return _runtime_entry("ready", f"{module} Python module is importable", executable=python), [step]
        steps.append(step)
    message = f"{ASSET_VALIDATOR_TOOL} / {ASSET_VALIDATOR_LEGACY_TOOL} CLI and Python modules are unavailable"
    return _runtime_entry("blocked", message, executable=python), steps


def _check_git_lfs(*, install_lfs: bool, check_only: bool) -> tuple[dict[str, Any], list[Step]]:
    git_lfs = _which("git-lfs") or _which("git")
    if _which("git-lfs") is None:
        return _runtime_entry("blocked", "`git-lfs` was not found on PATH"), []
    steps: list[Step] = []
    if install_lfs and not check_only:
        steps.append(_run(["git", "lfs", "install"], timeout=120))
        steps.append(_run(["git", "lfs", "pull"], timeout=1800))
    status = "blocked" if any(step.status == "blocked" for step in steps) else "ready"
    return _runtime_entry(status, "Git LFS is available", executable=git_lfs), steps


def _resolve_usd_convert_cad_python(project_root: Path | None) -> Path:
    """Resolve the interpreter expected to hold the usd-convert-cad wheel.

    The wheel bundles its own ``pxr`` runtime, so it belongs in a dedicated
    interpreter. Order: ``USD_CONVERT_CAD_PYTHON`` env -> the project ``.venv``
    -> the current interpreter.
    """
    env_python = os.environ.get(USD_CONVERT_CAD_PYTHON_ENV)
    if env_python:
        # Do not call Path.resolve(): venv/bin/python is commonly a symlink to
        # the base interpreter, and dereferencing it loses the venv package
        # context when that target is executed directly.
        return Path(os.path.abspath(os.fspath(Path(env_python).expanduser())))
    return _project_venv_python(project_root) or Path(sys.executable)


def _usd_convert_cad_skill_md(skill_source: dict[str, Any] | None) -> str | None:
    """Locate the SKILL.md inside a cloned usd-convert-cad checkout, if present."""
    if not skill_source:
        return None
    root = skill_source.get("path")
    if not root:
        return None
    checkout = Path(str(root))
    candidates = [
        checkout / "skills" / "omniverse-cad-to-usd" / "SKILL.md",
        checkout / ".agents" / "skills" / "usd-convert-cad" / "SKILL.md",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    if checkout.exists():
        matches = sorted(checkout.glob("**/SKILL.md"))
        if matches:
            return str(matches[0])
    return None


def _check_usd_convert_cad(
    *,
    project_root: Path | None,
    check_only: bool,
    skill_source: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[Step]]:
    limitation = windows_arm64_cad_limitation()
    if limitation:
        return _runtime_entry("blocked", limitation), []

    steps: list[Step] = []
    python = _resolve_usd_convert_cad_python(project_root)
    skill_md = _usd_convert_cad_skill_md(skill_source)
    if not python.exists():
        runtime = _runtime_entry(
            "blocked",
            f"usd-convert-cad interpreter was not found: {python}. {USD_CONVERT_CAD_INSTALL_HINT}",
            executable=str(python),
            skill_md=skill_md,
        )
        return runtime, steps

    # A self-contained wheel is "ready" when it imports in the resolved
    # interpreter. This is a fast check, so run it even in --check-only mode;
    # preflight never pip-installs the wheel implicitly (see the install hint).
    import_step = _run([str(python), "-c", USD_CONVERT_CAD_IMPORT_CHECK], timeout=120)
    steps.append(import_step)
    installed_versions: dict[str, str | None] = {}
    if import_step.status == "ready":
        version_step, installed_versions = _package_versions_step(
            python,
            ("usd-convert-cad",),
            name="usd_convert_cad_version_gate",
        )
        steps.append(version_step)
    status = "ready" if steps[-1].status == "ready" else "blocked"
    if status == "ready":
        version = installed_versions["usd-convert-cad"]
        message = f"usd-convert-cad wheel matches pinned version {version}"
        if skill_md:
            message = f"{message}; capability/guidance SKILL.md: {skill_md}"
    elif import_step.status == "ready":
        message = steps[-1].message
    else:
        detail = "\n".join(part for part in (import_step.stdout_tail, import_step.stderr_tail) if part)
        message = (
            f"usd-convert-cad wheel is not importable with {python}. {USD_CONVERT_CAD_INSTALL_HINT}"
        )
        if detail:
            message = f"{message} Output: {tail_text(detail)}"
    runtime = _runtime_entry(
        status,
        message,
        executable=str(python),
        skill_md=skill_md,
        version=installed_versions.get("usd-convert-cad"),
        required_version=USD_CONVERT_CAD_VERSION,
        version_manifest=str(UPSTREAM_VERSION_MANIFEST_PATH),
    )
    if status == "blocked":
        runtime["install_hint"] = USD_CONVERT_CAD_INSTALL_HINT
    return runtime, steps


def _check_usd_convert_gsplat(root: Path, *, project_root: Path | None) -> tuple[dict[str, Any], list[Step]]:
    executable = _find_executable("usd-convert-gsplat", project_root=project_root)
    cli_source = root / "source" / "python" / "usd_convert_gsplat" / "cli.py"
    if not root.exists():
        return _runtime_entry("blocked", "usd-convert-gsplat checkout is missing", root=str(root), executable=executable), []
    if not cli_source.is_file():
        return _runtime_entry("blocked", "usd-convert-gsplat CLI source is missing", root=str(root), executable=executable), []
    if executable is None:
        return _runtime_entry(
            "blocked",
            f"usd-convert-gsplat CLI is not on PATH. {USD_CONVERT_GSPLAT_INSTALL_HINT}",
            root=str(root),
        ), []

    python = _project_venv_python(project_root) or Path(sys.executable)
    version_step, installed_versions = _package_versions_step(
        python,
        ("usd-convert-gsplat",),
        name="usd_convert_gsplat_version_gate",
        import_check=USD_CONVERT_GSPLAT_IMPORT_CHECK,
    )
    status = "ready" if version_step.status == "ready" else "blocked"
    version = installed_versions.get("usd-convert-gsplat")
    message = (
        f"usd-convert-gsplat wheel matches pinned version {version}; upstream capability source is available"
        if status == "ready"
        else version_step.message
    )
    runtime = _runtime_entry(
        status,
        message,
        root=str(root),
        executable=executable,
        version=version,
        required_version=USD_CONVERT_GSPLAT_VERSION,
        version_manifest=str(UPSTREAM_VERSION_MANIFEST_PATH),
    )
    if status == "blocked":
        runtime["install_hint"] = USD_CONVERT_GSPLAT_INSTALL_HINT
    return runtime, [version_step]


def _venv_bin_dir(venv_dir: Path) -> Path:
    return venv_scripts_dir(venv_dir)


def _simready_executable(venv_dir: Path) -> Path:
    suffix = ".exe" if os.name == "nt" else ""
    return _venv_bin_dir(venv_dir) / f"simready-validate{suffix}"


def _simready_runtime_import_check(venv_dir: Path, *, runtime: str = "simready_validate") -> Step:
    python = _venv_bin_dir(venv_dir) / ("python.exe" if os.name == "nt" else "python")
    step, _ = _package_versions_step(
        python,
        (*runtime_package_names(runtime), *runtime_package_names(runtime, no_deps=True)),
        name=f"{runtime}_runtime_check",
        runtime=runtime,
        import_check=f"import numpy; import {ASSET_VALIDATOR_MODULE}; from pxr import Usd" + ("; import simready.foundation.tier_core" if runtime == "simready_validate" else "; import importlib.util; assert importlib.util.find_spec('simready') is None, 'Base validator must exclude Foundation plugins'"),
    )
    return step


def _simready_pip_install_command(python: Path, requirements: list[str], *, uv: str | None) -> list[str]:
    if uv:
        return [uv, "pip", "install", "--python", str(python), *requirements]
    return [str(python), "-m", "pip", "install", "--disable-pip-version-check", *requirements]


def _simready_pip_install_step(python: Path, requirements: list[str], *, uv: str | None) -> Step:
    return _run(_simready_pip_install_command(python, requirements, uv=uv), timeout=1800)


def _install_simready_locked_runtime(python: Path, *, uv: str | None, runtime: str = "simready_validate") -> list[Step]:
    steps = [_simready_pip_install_step(python, list(runtime_requirements(runtime)), uv=uv)]
    no_deps = runtime_requirements(runtime, no_deps=True)
    if steps[-1].status != "blocked" and no_deps:
        steps.append(_simready_pip_install_step(python, ["--no-deps", *no_deps], uv=uv))
    return steps


def _check_simready(root: Path | None, venv_root: Path, *, project_root: Path | None, check_only: bool, runtime: str = "simready_validate") -> tuple[dict[str, Any], list[Step]]:
    steps: list[Step] = []
    label = "simready-validate" if runtime == "simready_validate" else "asset-validator"
    packages = (*runtime_package_names(runtime), *runtime_package_names(runtime, no_deps=True))
    venv_dir = venv_root / label
    venv_executable = _simready_executable(venv_dir) if runtime == "simready_validate" else _venv_bin_dir(venv_dir) / (ASSET_VALIDATOR_TOOL + (".exe" if os.name == "nt" else ""))
    if venv_executable.is_file():
        import_check = _simready_runtime_import_check(venv_dir, runtime=runtime)
        if import_check.status == "blocked":
            if check_only:
                return _runtime_entry(
                    "blocked",
                    f"existing {label} runtime does not match the pinned package set: {import_check.message}",
                    root=str(root) if root else None,
                    executable=str(venv_executable),
                    venv=str(venv_dir),
                    required_versions=expected_versions(packages),
                    version_manifest=str(UPSTREAM_VERSION_MANIFEST_PATH),
                ), [import_check]
            steps.append(
                Step(
                    name="simready_validate_runtime_check",
                    status="ready",
                    message="existing preflight venv is missing runtime dependencies; reinstalling",
                    stderr_tail=import_check.stderr_tail,
                )
            )
        else:
            steps.append(import_check)
            return _runtime_entry(
                "ready",
                f"{label} pinned runtime is available from the preflight venv",
                root=str(root) if root else None,
                executable=str(venv_executable),
                venv=str(venv_dir),
                required_versions=expected_versions(packages),
                version_manifest=str(UPSTREAM_VERSION_MANIFEST_PATH),
            ), steps
    if check_only:
        return _runtime_entry(
            "blocked",
            f"the pinned {label} runtime was not installed in check-only mode. Required packages: "
            + ", ".join((*runtime_requirements(runtime), *runtime_requirements(runtime, no_deps=True))),
            root=str(root) if root else None,
            required_versions=expected_versions(packages),
            version_manifest=str(UPSTREAM_VERSION_MANIFEST_PATH),
        ), []
    uv = _which("uv")
    if uv:
        venv_command = [uv, "venv", "--python", "3.12"]
        if venv_dir.exists():
            venv_command.append("--clear")
        steps = [_run([*venv_command, str(venv_dir)], timeout=300)]
    else:
        steps = [_run([sys.executable, "-m", "venv", str(venv_dir)], env=_env_with_extra_path(_project_venv_bin(project_root)), timeout=300)]
    python = _venv_bin_dir(venv_dir) / ("python.exe" if os.name == "nt" else "python")
    if steps[-1].status != "blocked":
        steps.extend(_install_simready_locked_runtime(python, uv=uv, runtime=runtime))
    if steps[-1].status != "blocked":
        steps.append(_simready_runtime_import_check(venv_dir, runtime=runtime))
    status = "ready" if venv_executable.is_file() and steps[-1].status != "blocked" else "blocked"
    return _runtime_entry(
        status,
        f"{label} was installed into the preflight venv" if status == "ready" else f"{label} install failed",
        root=str(root) if root else None,
        executable=str(venv_executable) if venv_executable.exists() else "",
        venv=str(venv_dir),
        required_versions=expected_versions(packages),
        version_manifest=str(UPSTREAM_VERSION_MANIFEST_PATH),
    ), steps


USERNS_SYSCTL = Path("/proc/sys/kernel")


def _check_content_agents(root: Path, *, check_only: bool) -> tuple[dict[str, Any], list[Step]]:
    """Check operator-provisioned agentic tooling; domain skills own execution readiness."""
    steps: list[Step] = []
    skill_names = ("content-workflow-material", "content-workflow-physics", "content-workflow-texture", "usd-cli")
    missing = [name for name in skill_names if not (root / ".agents" / "skills" / name / "SKILL.md").is_file()]
    if missing:
        return _runtime_entry("blocked", "Missing upstream skills: " + ", ".join(missing), root=str(root)), steps
    if platform.system() != "Linux":
        return _runtime_entry("blocked", "Content Agents v0.6 requires native Linux or WSL2", root=str(root)), steps
    kernel = USERNS_SYSCTL
    try:
        restricted = kernel / "apparmor_restrict_unprivileged_userns"
        clone = kernel / "unprivileged_userns_clone"
        if ((restricted.is_file() and restricted.read_text().strip() == "1")
                or (clone.is_file() and clone.read_text().strip() == "0")):
            return _runtime_entry(
                "blocked", "User namespaces restricted. Check kernel.apparmor_restrict_unprivileged_userns "
                "and kernel.unprivileged_userns_clone. Ask the host administrator for an approved "
                "sandbox profile or a provisioned host before launch. Do not retry or disable host policy.",
                root=str(root),
            ), steps
    except OSError as exc:
        return _runtime_entry("blocked", f"Cannot check user namespace policy: {exc}", root=str(root)), steps
    bin_dir = root / ".venv" / "bin"
    workflow_cli = bin_dir / "content-workflow-cli"
    usd_cli = bin_dir / "usd-cli"
    if not all(path.is_file() and os.access(path, os.X_OK) for path in (workflow_cli, usd_cli)):
        return _runtime_entry(
            "blocked",
            f"Content Agents entry points are missing in {root}. "
            "Have the operator complete the pinned Content Agents Quickstart on Linux or WSL2, "
            "then rerun preflight --check-only.",
            root=str(root),
        ), steps
    for executable in (workflow_cli, usd_cli):
        probe = _run([str(executable), "--help"], cwd=root, timeout=120)
        probe.name = "agentic_" + executable.name
        steps.append(probe)
        if probe.status != "ready":
            return _runtime_entry("blocked", f"Agentic tool unavailable: {executable.name}", root=str(root)), steps
    return _runtime_entry(
        "ready", "Agentic tooling ready; domain auth/render/simulation checks remain required",
        root=str(root), executable=str(workflow_cli), usd_cli_executable=str(usd_cli),
        readiness_scope="tooling-only", workflow="agentic", skills=list(skill_names),
        required_stage_checks=["selected runner authentication", "usd-cli OVRTX render-probe", "Physics runtime preflight when selected", "Texture generator and scope when selected"],
    ), steps


def _env_payload(manifest_path: Path, manifest: dict[str, Any]) -> dict[str, str]:
    env: dict[str, str] = {
        "PHYSICAL_AI_PREFLIGHT_MANIFEST": str(manifest_path),
        "PHYSICAL_AI_REQUIRE_PREFLIGHT": "1",
        "OMNIVERSE_CAD_TO_SIMREADY_HOME": manifest["paths"]["home"],
        "OMNIVERSE_CAD_TO_SIMREADY_UPSTREAM_ROOT": manifest["paths"]["upstream_root"],
        "OMNIVERSE_CAD_TO_SIMREADY_STATE": manifest["paths"]["state_root"],
    }
    for name, entry in manifest.get("upstreams", {}).items():
        env_name = UPSTREAMS.get(name, {}).get("env")
        if env_name and entry.get("path") and entry.get("status") != "skipped":
            env[str(env_name)] = str(entry["path"])
    simready = manifest.get("runtimes", {}).get("simready_validate", {})
    if simready.get("venv"):
        env["PHYSICAL_AI_SIMREADY_VALIDATE_VENV"] = str(simready["venv"])
    repo_python = manifest.get("runtimes", {}).get("repo_python", {})
    if repo_python.get("venv"):
        path_value = _path_env_with_entries(_venv_bin_dir(Path(str(repo_python["venv"]))))
        if path_value:
            env["PATH"] = path_value
    if simready.get("status") == "ready" and simready.get("venv"):
        validation_bin = _venv_bin_dir(Path(str(simready["venv"])))
        env["PATH"] = os.pathsep.join([str(validation_bin), env.get("PATH", os.environ.get("PATH", ""))])
    for key, value in manifest.get("env", {}).items():
        env[key] = str(value)
    return env


def _write_env_file(path: Path, env: dict[str, str]) -> None:
    lines = [
        "# Source this file before running cad-to-simready references.",
    ]
    for key in sorted(env):
        value = env[key].replace("'", "'\"'\"'")
        lines.append(f"export {key}='{value}'")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_powershell_env_file(path: Path, env: dict[str, str]) -> None:
    lines = [
        "# Dot-source this file before running cad-to-simready references.",
    ]
    for key in sorted(env):
        value = env[key].replace("'", "''")
        lines.append(f"$env:{key} = '{value}'")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_markdown(path: Path, manifest: dict[str, Any]) -> None:
    lines = [
        "# CAD to SimReady Preflight",
        "",
        f"- Status: `{manifest['status']}`",
        f"- Platform: `{manifest['platform']['system']}`",
        f"- Manifest: `{manifest['manifest_path']}`",
        "",
        "## Runtimes",
        "",
    ]
    for name, entry in sorted(manifest.get("runtimes", {}).items()):
        lines.append(f"- `{name}`: `{entry.get('status')}` - {entry.get('message', '')}")
    lines.extend(["", "## Services", ""])
    for name, entry in sorted(manifest.get("services", {}).items()):
        lines.append(f"- `{name}`: `{entry.get('status')}` - {entry.get('base_url', '')}")
    lines.extend(["", "## Blockers", ""])
    blockers = manifest.get("blockers", [])
    lines.extend(f"- {blocker}" for blocker in blockers)
    if not blockers:
        lines.append("- None")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def build_manifest(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, str]]:
    home = args.home.expanduser().resolve() if args.home else _default_home().resolve()
    state_root = args.state_root.expanduser().resolve() if args.state_root else _default_state_root(home).resolve()
    upstream_root = args.upstream_root.expanduser().resolve() if args.upstream_root else _default_upstream_root(home).resolve()
    venv_root = args.venv_root.expanduser().resolve() if args.venv_root else _default_venv_root(home).resolve()
    manifest_path = args.report.expanduser().resolve() if args.report else state_root / "cad-to-simready-preflight.json"
    project_root = _find_project_root(args.project_root)
    source_asset = args.source_asset.expanduser().resolve() if args.source_asset else None
    output_root = args.output_root.expanduser().resolve() if args.output_root else None
    targets = _selected_targets(args.targets, skip_content_agents=args.skip_content_agents)
    conversion_tools, route_selection = _selected_conversion_tools(args.conversion_tools, source_asset, args.source_format)
    legacy_options_ignored: list[str] = []

    steps: list[Step] = []
    upstreams: dict[str, Any] = {}
    runtimes: dict[str, Any] = {}
    services: dict[str, Any] = {}
    env: dict[str, str] = {}

    request_runtime = _check_request_inputs(source_asset, output_root, check_only=args.check_only)
    runtimes["request"] = request_runtime

    if not args.check_only:
        home.mkdir(parents=True, exist_ok=True)
        state_root.mkdir(parents=True, exist_ok=True)
        upstream_root.mkdir(parents=True, exist_ok=True)
        venv_root.mkdir(parents=True, exist_ok=True)

    repo_runtime, repo_steps = _check_repo_python(project_root, check_only=args.check_only, skip_uv_sync=args.skip_uv_sync)
    runtimes["repo_python"] = repo_runtime
    steps.extend(repo_steps)
    git_lfs_runtime, git_lfs_steps = _check_git_lfs(install_lfs=args.lfs, check_only=args.check_only)
    runtimes["git_lfs"] = git_lfs_runtime
    steps.extend(git_lfs_steps)

    if "conversion" in targets:
        # The usd-convert-cad and usd-convert-asset wheels are the runtimes;
        # their checkouts are optional capability/guidance sources and never
        # gate conversion. usd-convert-gsplat is a git-checkout runtime.
        upstreams_by_tool = {
            "usd-convert-asset": ("usd_convert_asset", _ensure_guidance_upstream),
            "usd-convert-gsplat": ("usd_convert_gsplat", _ensure_upstream),
        }
        if not windows_arm64_cad_limitation():
            upstreams_by_tool["usd-convert-cad"] = ("usd_convert_cad", _ensure_guidance_upstream)
        for tool_name in sorted(conversion_tools & set(upstreams_by_tool)):
            upstream_name, ensure = upstreams_by_tool[tool_name]
            upstreams[upstream_name], upstream_steps = ensure(upstream_name, upstream_root, check_only=args.check_only, no_update=args.no_update)
            steps.extend(upstream_steps)
        if "usd-convert-cad" in conversion_tools:
            cad_runtime, cad_steps = _check_usd_convert_cad(
                project_root=project_root,
                check_only=args.check_only,
                skill_source=upstreams.get("usd_convert_cad"),
            )
            runtimes["usd_convert_cad"] = cad_runtime
            steps.extend(cad_steps)
        if "usd-convert-asset" in conversion_tools:
            asset_python = Path(os.environ.get(USD_CONVERT_ASSET_PYTHON_ENV, sys.executable))
            asset_import = _run([str(asset_python), "-c", USD_CONVERT_ASSET_IMPORT_CHECK], timeout=120)
            steps.append(asset_import)
            asset_versions: dict[str, str | None] = {}
            asset_version_ready = False
            if asset_import.status == "ready":
                asset_version_step, asset_versions = _package_versions_step(
                    asset_python,
                    ("usd-convert-asset",),
                    name="usd_convert_asset_version_gate",
                )
                steps.append(asset_version_step)
                asset_version_ready = asset_version_step.status == "ready"
            asset_cli = asset_python.parent / ("usd-convert-asset.exe" if os.name == "nt" else "usd-convert-asset")
            asset_ready = asset_import.status == "ready" and asset_version_ready and asset_cli.is_file()
            runtimes["usd_convert_asset"] = _runtime_entry(
                "ready" if asset_ready else "blocked",
                f"usd-convert-asset wheel matches pinned version {asset_versions.get('usd-convert-asset')}" if asset_ready else USD_CONVERT_ASSET_INSTALL_HINT,
                executable=str(asset_cli),
                version=asset_versions.get("usd-convert-asset"),
                required_version=USD_CONVERT_ASSET_VERSION,
            )
        if "usd-convert-gsplat" in conversion_tools:
            runtimes["usd_convert_gsplat"], gsplat_steps = _check_usd_convert_gsplat(Path(upstreams["usd_convert_gsplat"]["path"]), project_root=project_root)
            steps.extend(gsplat_steps)
        if "repo-python" in conversion_tools:
            runtimes["source_conversion_repo_python"] = _runtime_entry(
                "ready" if repo_runtime.get("status") == "ready" else "blocked",
                "repo Python conversion tools are available" if repo_runtime.get("status") == "ready" else "repo Python conversion tools require repo Python readiness",
                project_root=str(project_root) if project_root else "",
            )

    if "foundation-tools" in targets:
        upstreams["simready_foundation"], simready_upstream_steps = _ensure_upstream("simready_foundation", upstream_root, check_only=args.check_only, no_update=args.no_update)
        steps.extend(simready_upstream_steps)
    if "validation" in targets:
        simready_runtime, simready_steps = _check_simready(
            Path(upstreams["simready_foundation"]["path"]) if "simready_foundation" in upstreams else None,
            venv_root,
            project_root=project_root,
            check_only=args.check_only,
        )
        runtimes["simready_validate"] = simready_runtime
        steps.extend(simready_steps)
        # Installed skills have no project venv. Probe the locked validation
        # environment after preparing it, rather than the system interpreter.
        validation_python = None
        if simready_runtime.get("status") == "ready" and simready_runtime.get("venv"):
            validation_python = _venv_bin_dir(Path(simready_runtime["venv"])) / ("python.exe" if os.name == "nt" else "python")
        openusd_runtime, openusd_steps = _check_openusd_python(project_root, validation_python=validation_python)
        runtimes["openusd_python"] = openusd_runtime
        steps.extend(openusd_steps)
        asset_validator_runtime, asset_validator_steps = _check_simready(
            None, venv_root, project_root=project_root, check_only=args.check_only, runtime="asset_validator"
        )
        runtimes["asset_validator"] = asset_validator_runtime
        steps.extend(asset_validator_steps)

    if "content-agents" in targets:
        upstreams["content_agents"], world_steps = _ensure_upstream("content_agents", upstream_root, check_only=args.check_only, no_update=args.no_update)
        steps.extend(world_steps)
        if upstreams["content_agents"]["status"] in {"ready", "present"}:
            content_runtime, content_steps = _check_content_agents(
                Path(upstreams["content_agents"]["path"]), check_only=args.check_only,
            )
            steps.extend(content_steps)
        else:
            content_runtime = _runtime_entry("blocked", "Pinned Content Agents checkout is not ready")
        runtimes["content_agents"] = content_runtime
        if content_runtime.get("status") == "ready":
            env["CONTENT_WORKFLOW_CLI"] = content_runtime["executable"]
            env["USD_CLI"] = content_runtime["usd_cli_executable"]

    blockers = _manifest_blockers(upstreams, runtimes, services)
    status = "ready" if not blockers else "blocked"
    if args.skip_content_agents and "content-agents" not in targets:
        runtimes["content_agents"] = _runtime_entry("skipped", "Content Agents preflight was explicitly skipped")

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "skill": SKILL,
        "status": status,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "manifest_path": str(manifest_path),
        "preflight_mode": "route-aware-dependency-bootstrap",
        "install_requested": not args.check_only,
        "dependency_policy": "selected-target-dependencies",
        "upstream_version_policy": "stable-patches-within-minor",
        "upstream_version_manifest": str(UPSTREAM_VERSION_MANIFEST_PATH),
        "platform": {
            "system": platform.system().lower(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
        },
        "targets": list(targets),
        "conversion_tools": sorted(conversion_tools),
        "legacy_options_ignored": legacy_options_ignored,
        "route_selection": route_selection,
        "paths": {
            "home": str(home),
            "state_root": str(state_root),
            "upstream_root": str(upstream_root),
            "venv_root": str(venv_root),
            "project_root": str(project_root) if project_root else "",
            "output_root": str(output_root) if output_root else "",
        },
        "upstreams": upstreams,
        "runtimes": runtimes,
        "services": services,
        "env": env,
        "steps": [step.to_dict() for step in steps],
        "blockers": blockers,
    }
    return manifest, _env_payload(manifest_path, manifest)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check local readiness. Dependency setup requires --install.",
        allow_abbrev=False,
    )
    parser.add_argument("--targets", default="", help="Comma-separated targets to prepare: conversion, validation, foundation-tools, content-agents.")
    parser.add_argument("--home", type=Path)
    parser.add_argument("--state-root", type=Path)
    parser.add_argument("--upstream-root", type=Path)
    parser.add_argument("--venv-root", type=Path)
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--source-asset", type=Path, help="Optional source asset used to infer the conversion route.")
    parser.add_argument("--output-root", type=Path, help="Optional output root to verify or create before downstream stages.")
    parser.add_argument("--source-format", default="", help="Optional source format used to infer the conversion route when no source asset is available.")
    parser.add_argument("--conversion-tools", default="", help="Comma-separated conversion tools to prepare: repo-python, usd-convert-asset, usd-convert-cad, usd-convert-gsplat.")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--powershell-env-file", type=Path)
    parser.add_argument("--markdown-report", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", dest="check_only", action="store_true",
                      help="Check dependencies and write readiness reports (default).")
    mode.add_argument("--install", dest="check_only", action="store_false",
                      help="Confirm operator approval to download code over the network, update checkouts, "
                           "install packages for selected targets. Content Agents setup requires the operator.")
    parser.set_defaults(check_only=True)
    parser.add_argument("--skip-uv-sync", action="store_true")
    parser.add_argument("--skip-content-agents", action="store_true")
    parser.add_argument("--lfs", action="store_true", help="With --install, set up Git LFS and pull repo fixtures.")
    parser.add_argument("--no-update", action="store_true", help="Do not update existing upstream checkouts.")
    args = parser.parse_args(argv)

    if not args.check_only:
        print(
            "WARNING: --install confirms operator approval for network downloads, checkout updates, "
            "package installation and upstream scripts that may modify the local environment.",
            file=sys.stderr,
            flush=True,
        )
    manifest, env = build_manifest(args)
    manifest_path = Path(manifest["manifest_path"])
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.env_file:
        _write_env_file(args.env_file.expanduser().resolve(), env)
    if args.powershell_env_file:
        _write_powershell_env_file(args.powershell_env_file.expanduser().resolve(), env)
    if args.markdown_report:
        _write_markdown(args.markdown_report.expanduser().resolve(), manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0 if manifest["status"] == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
