#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic resolution and launch-policy helpers for ue-run.

This module contains the logic that should not be reimplemented by an agent:
executable/project/map discovery, validation, transient RemoteControl policy,
structured results, and verified session metadata.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import uuid
from pathlib import Path
from typing import Iterable


SCHEMA_VERSION = 1
EXIT_INVALID = 2
EXIT_NEEDS_CHOICE = 3
EXIT_NEEDS_SETUP = 4
EXIT_NEEDS_BUILD = 5

RC_SECTION = "[/Script/RemoteControlCommon.RemoteControlSettings]"
HTTP_SECTION = "[HTTPServer.Listeners]"

RESOLUTION_ALIASES = {
    "720p": (1280, 720),
    "1080p": (1920, 1080),
    "1440p": (2560, 1440),
    "2160p": (3840, 2160),
    "4k": (3840, 2160),
    "uhd": (3840, 2160),
}

# Exact allowlists selected per requested capability.  Never replace these
# with bAllowAnyRemoteFunctionCall.
CAPABILITY_FUNCTIONS: dict[str, tuple[tuple[str, str, bool], ...]] = {
    "inspect": (
        ("/Script/Engine.GameplayStatics", "GetCurrentLevelName", False),
        ("/Script/Engine.GameplayStatics", "GetPlayerController", False),
        ("/Script/Engine.KismetSystemLibrary", "GetCommandLine", False),
        ("/Script/Engine.KismetSystemLibrary", "GetConsoleVariableStringValue", False),
        ("/Script/Engine.Controller", "GetViewTarget", True),
        ("/Script/Engine.Controller", "GetPlayerViewPoint", True),
        ("/Script/Engine.Controller", "K2_GetPawn", True),
    ),
    "camera": (
        ("/Script/Engine.Actor", "K2_SetActorLocation", True),
        ("/Script/Engine.Actor", "K2_SetActorRotation", True),
        ("/Script/Engine.Actor", "K2_GetActorLocation", True),
        ("/Script/Engine.Actor", "K2_GetActorRotation", True),
        ("/Script/Engine.Controller", "SetControlRotation", True),
    ),
    "sequence": (
        ("/Script/Engine.GameplayStatics", "GetAllActorsOfClass", False),
        ("/Script/MovieScene.MovieSceneSequencePlayer", "Stop", True),
        ("/Script/MovieScene.MovieSceneSequencePlayer", "Pause", True),
        ("/Script/Engine.PlayerController", "SetViewTargetWithBlend", True),
    ),
    "capture": (
        ("/Script/Engine.KismetSystemLibrary", "ExecuteConsoleCommand", False),
    ),
    "recording": (
        ("/Script/Engine.KismetSystemLibrary", "ExecuteConsoleCommand", False),
    ),
    "input": (
        ("/Script/UMG.WidgetBlueprintLibrary", "SetInputMode_UIOnlyEx", False),
        ("/Script/UMG.WidgetBlueprintLibrary", "SetInputMode_GameOnly", False),
    ),
    "play": (),
}

EDITOR_PLUGINS = ("RemoteControl", "EditorScriptingUtilities", "LevelSequenceEditor")
EDITOR_CAPABILITY_FUNCTIONS = {
    "inspect": (
        ("/Script/UnrealEd.EditorSubsystemBlueprintLibrary", "GetEditorSubsystem", False),
        ("/Script/UnrealEd.UnrealEditorSubsystem", "GetEditorWorld", False),
        ("/Script/EditorScriptingUtilities.EditorLevelLibrary", "GetPIEWorlds", False),
        ("/Script/LevelEditor.LevelEditorSubsystem", "IsInPlayInEditor", False),
        ("/Script/LevelEditor.LevelEditorSubsystem", "GetActiveViewportConfigKey", False),
        ("/Script/LevelEditor.LevelEditorSubsystem", "GetLevelViewportCameraInfo", False),
        ("/Script/LevelEditor.LevelEditorSubsystem", "GetPilotLevelActor", False),
        ("/Script/LevelEditor.LevelEditorSubsystem", "GetAllowsCinematicControl", False),
        ("/Script/LevelEditor.LevelEditorSubsystem", "EditorGetGameView", False),
        ("/Script/LevelSequenceEditor.LevelSequenceEditorBlueprintLibrary", "IsPlaying", False),
        ("/Script/LevelSequenceEditor.LevelSequenceEditorBlueprintLibrary", "IsCameraCutLockedToViewport", False),
    ),
    "camera": (
        ("/Script/LevelEditor.LevelEditorSubsystem", "SetLevelViewportCameraInfo", False),
    ),
    "sequence": (
        ("/Script/LevelEditor.LevelEditorSubsystem", "EjectPilotLevelActor", False),
        ("/Script/LevelSequenceEditor.LevelSequenceEditorBlueprintLibrary", "Pause", False),
        ("/Script/LevelSequenceEditor.LevelSequenceEditorBlueprintLibrary", "SetLockCameraCutToViewport", False),
    ),
    "capture": (
        ("/Script/FunctionalTesting.AutomationBlueprintFunctionLibrary", "TakeHighResScreenshot", False),
        ("/Script/FunctionalTesting.AutomationEditorTask", "IsValidTask", False),
        ("/Script/FunctionalTesting.AutomationEditorTask", "IsTaskDone", False),
    ),
    "play": (
        ("/Script/LevelEditor.LevelEditorSubsystem", "EditorRequestBeginPlay", False),
        ("/Script/LevelEditor.LevelEditorSubsystem", "EditorRequestEndPlay", False),
    ),
}


class ResolutionError(RuntimeError):
    def __init__(self, message: str, *, status: str = "invalid",
                 exit_code: int = EXIT_INVALID, candidates: Iterable[str] = (),
                 details: dict | None = None):
        super().__init__(message)
        self.status = status
        self.exit_code = exit_code
        self.candidates = list(candidates)
        self.details = details or {}


def result(status: str, **values) -> dict:
    return {"schema_version": SCHEMA_VERSION, "status": status, **values}


def print_json(value: dict) -> None:
    print(json.dumps(value, indent=2, sort_keys=True))


def normalize_query(value: str) -> str:
    return re.sub(r"[\s_\-.]+", "", value).casefold()


def parse_resolution(value: str | None, default: tuple[int, int] = (1920, 1080)) -> tuple[int, int]:
    if value is None:
        return default
    key = value.strip().casefold()
    if key in RESOLUTION_ALIASES:
        return RESOLUTION_ALIASES[key]
    match = re.fullmatch(r"(\d{2,5})\s*[x×]\s*(\d{2,5})", key)
    if not match:
        raise ResolutionError(f"invalid resolution: {value!r}")
    width, height = (int(match.group(1)), int(match.group(2)))
    if width <= 0 or height <= 0 or width > 16384 or height > 16384:
        raise ResolutionError(f"resolution out of range: {width}x{height}")
    return width, height


def validate_port(value: int, label: str) -> int:
    if not 1 <= value <= 65535:
        raise ResolutionError(f"{label} must be in 1..65535")
    return value


def validate_nonnegative(value: int | float, label: str) -> None:
    if not math.isfinite(float(value)) or value < 0:
        raise ResolutionError(f"{label} must be finite and non-negative")


def validate_camera(values: Iterable[float] | None) -> tuple[float, ...] | None:
    if values is None:
        return None
    camera = tuple(float(v) for v in values)
    if len(camera) != 6 or not all(math.isfinite(v) for v in camera):
        raise ResolutionError("camera requires six finite values: X Y Z Pitch Yaw Roll")
    return camera


def infer_engine_root(executable: str | Path) -> Path | None:
    path = Path(executable).resolve()
    for parent in path.parents:
        if (parent / "Engine" / "Build" / "Build.version").is_file():
            return parent
    return None


# Every Windows architecture builds to Binaries/Win64; Arm is the Win64 platform
# with an arm64 architecture, not a separate WinArm64 platform. Non-x64 builds
# append the architecture to the binary's base name (UnrealEditorarm64.exe),
# while x64 stays undecorated. Longest suffix first so arm64ec is not mistaken
# for arm64.
WINDOWS_ARCHITECTURE_SUFFIXES = ("arm64ec", "arm64")


def strip_architecture_suffix(stem: str) -> str:
    """Return ``stem`` without its Windows architecture suffix, if any."""
    for suffix in WINDOWS_ARCHITECTURE_SUFFIXES:
        if stem.casefold().endswith(suffix) and len(stem) > len(suffix):
            return stem[: -len(suffix)]
    return stem


def resolve_executable(exe: str | None, engine_root: str | None,
                       configuration: str = "development") -> tuple[Path, Path]:
    if exe and engine_root:
        raise ResolutionError("use either --exe or --engine-root, not both")
    if exe:
        executable = Path(exe).expanduser().resolve()
        root = infer_engine_root(executable)
        if root is None:
            raise ResolutionError(f"could not infer engine root from executable: {executable}")
    else:
        if engine_root:
            root = Path(engine_root).expanduser().resolve()
        else:
            root = Path.cwd().resolve()
            while root.parent != root and not (root / "Engine" / "Build" / "Build.version").is_file():
                root = root.parent
        stem = ("UnrealEditor-Win64-Debug"
                if configuration.casefold() == "debug" else "UnrealEditor")
        binaries = root / "Engine" / "Binaries" / "Win64"
        # Undecorated x64 first, then each architecture variant.
        executable = binaries / f"{stem}.exe"
        if not executable.is_file():
            for suffix in WINDOWS_ARCHITECTURE_SUFFIXES:
                candidate = binaries / f"{stem}{suffix}.exe"
                if candidate.is_file():
                    executable = candidate
                    break
    if not executable.is_file():
        raise ResolutionError(f"missing executable: {executable}")
    return executable, root


def _rank_paths(paths: Iterable[Path], query: str) -> tuple[list[Path], list[Path]]:
    needle = normalize_query(query)
    exact: list[Path] = []
    substring: list[Path] = []
    for path in paths:
        stem = normalize_query(path.stem)
        if stem == needle:
            exact.append(path)
        elif needle and needle in stem:
            substring.append(path)
    return sorted(exact), sorted(substring)


def resolve_project(project: str | None, query: str | None,
                    search_roots: Iterable[str], engine_root: Path | None = None) -> Path | None:
    if project and query:
        raise ResolutionError("use either --project or --project-query, not both")
    if project:
        path = Path(project).expanduser().resolve()
        if not path.is_file() or path.suffix.casefold() != ".uproject":
            raise ResolutionError(f"project file not found: {path}")
        return path
    if not query:
        return None
    roots = [Path(p).expanduser().resolve() for p in search_roots]
    if not roots and engine_root:
        roots = [engine_root]
    hits: list[Path] = []
    for root in roots:
        if root.is_file() and root.suffix.casefold() == ".uproject":
            hits.append(root)
        elif root.is_dir():
            hits.extend(root.rglob("*.uproject"))
    exact, substring = _rank_paths(dict.fromkeys(hits), query)
    choices = exact or substring
    if len(choices) == 1:
        return choices[0].resolve()
    if len(choices) > 1:
        raise ResolutionError(
            f"project query is ambiguous: {query}", status="needs-choice",
            exit_code=EXIT_NEEDS_CHOICE, candidates=[str(p.resolve()) for p in choices],
        )
    raise ResolutionError(f"no project matched query: {query}")


def discover_maps(project: Path) -> list[tuple[str, Path]]:
    content = project.parent / "Content"
    if not content.is_dir():
        return []
    found: list[tuple[str, Path]] = []
    for path in content.rglob("*.umap"):
        rel = path.relative_to(content).with_suffix("").as_posix()
        found.append((f"/Game/{rel}", path))
    return sorted(found)


def _default_game_map(project: Path) -> str | None:
    ini = project.parent / "Config" / "DefaultEngine.ini"
    if not ini.is_file():
        return None
    text = ini.read_text(encoding="utf-8", errors="replace")
    section = re.search(
        r"(?ms)^\[/Script/EngineSettings\.GameMapsSettings\]\s*(.*?)(?=^\[|\Z)", text
    )
    if not section:
        return None
    match = re.search(r"(?mi)^\s*GameDefaultMap\s*=\s*([^\r\n]+)", section.group(1))
    if not match:
        return None
    value = match.group(1).strip().split(".", 1)[0]
    return value if value.startswith("/Game/") else None


def resolve_map(project: Path | None, map_path: str | None, query: str | None,
                *, mode: str, project_query: str | None = None) -> str | None:
    if map_path and query:
        raise ResolutionError("use either --map or --map-query, not both")
    if (map_path or query) and project is None:
        raise ResolutionError("a map requires a project")
    if project is None:
        return None
    maps = discover_maps(project)
    by_content = {content.casefold(): (content, disk) for content, disk in maps}
    if map_path:
        if not map_path.startswith("/Game/"):
            raise ResolutionError(f"map must be a /Game/... content path: {map_path}")
        hit = by_content.get(map_path.split(".", 1)[0].casefold())
        if not hit or not hit[1].is_file():
            raise ResolutionError(f"map does not exist under project Content: {map_path}")
        return hit[0]
    effective_query = query
    if not effective_query and project_query:
        # Preserve the important project-name/map-name collision behavior, but
        # only accept an exact normalized match when the user did not name a map.
        exact = [content for content, path in maps
                 if normalize_query(path.stem) == normalize_query(project_query)]
        if len(exact) == 1:
            return exact[0]
    if effective_query:
        needle = normalize_query(effective_query)
        exact = [content for content, path in maps if normalize_query(path.stem) == needle]
        choices = exact or [content for content, path in maps if needle in normalize_query(path.stem)]
        if len(choices) == 1:
            return choices[0]
        if len(choices) > 1:
            raise ResolutionError(
                f"map query is ambiguous: {effective_query}", status="needs-choice",
                exit_code=EXIT_NEEDS_CHOICE, candidates=choices,
            )
        raise ResolutionError(
            f"no map matched query: {effective_query}", status="needs-choice",
            exit_code=EXIT_NEEDS_CHOICE, candidates=[content for content, _ in maps],
        )
    if mode == "game" and len(maps) == 1:
        return maps[0][0]
    default_map = _default_game_map(project)
    if default_map and default_map.casefold() in by_content:
        return by_content[default_map.casefold()][0]
    return None


def plugin_state(project: Path | None, plugin_name: str) -> str:
    if project is None:
        return "absent"
    data = json.loads(project.read_text(encoding="utf-8"))
    for entry in data.get("Plugins", []):
        if isinstance(entry, dict) and entry.get("Name") == plugin_name:
            return "enabled" if entry.get("Enabled", False) else "disabled"
    return "absent"


def _read_binary_json(path: Path) -> dict:
    text = path.read_text(encoding="utf-8-sig")
    # UE descriptors permit comments and trailing commas. Preserve quoted strings
    # (including URLs and escaped quotes) while removing those JSON extensions.
    text = re.sub(r'"(?:\\.|[^"\\])*"|//[^\r\n]*|/\*.*?\*/',
                  lambda match: match[0] if match[0].startswith('"') else ' ',
                  text, flags=re.DOTALL)
    text = re.sub(r'("(?:\\.|[^"\\])*")|,(?=\s*[}\]])',
                  lambda match: match[1] or '', text)
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    return data


def _descriptor_applies(data: dict, configuration: str) -> bool:
    # UnrealEditor -game still has target type Editor. Match the descriptor
    # compilation filters, not the current viewport mode (ModuleDescriptor.cpp).
    for prefix, legacy, value in (
        ("Platform", "Platforms", "Win64"),
        ("Target", "Targets", "Editor"),
        ("TargetConfiguration", "TargetConfigurations", configuration),
    ):
        allowed = data.get(prefix + "AllowList", data.get("Whitelist" + legacy, []))
        denied = data.get(prefix + "DenyList", data.get("Blacklist" + legacy, []))
        explicit = prefix == "Platform" and data.get("HasExplicitPlatforms", False)
        if (allowed or explicit) and value not in allowed:
            return False
        if value in denied:
            return False
    return True


def _editor_module_applies(module: dict, configuration: str) -> bool:
    return (_descriptor_applies(module, configuration)
            and module.get("Type") not in ("Program", "CookedOnly"))


def _plugin_descriptor_paths(root: Path) -> Iterable[Path]:
    # Do not traverse plugin content, source, binaries, or generated build trees.
    # Unreal does not discover nested plugins below a plugin descriptor either.
    for directory, directories, files in os.walk(root):
        descriptors = sorted(name for name in files if name.endswith(".uplugin"))
        if descriptors:
            directories[:] = []
            yield from (Path(directory) / name for name in descriptors)
        else:
            directories[:] = sorted(name for name in directories if name.casefold() not in {
                "binaries", "content", "deriveddatacache", "intermediate", "resources",
                "saved", "source", ".git",
            })


def validate_launch_binaries(executable: Path, engine_root: Path, project: Path | None,
                             required_plugins: Iterable[str] = (), *,
                             required_modules: Iterable[str] = ()) -> dict:
    """Read-only check of editor module manifests and enabled plugin dependencies.

    This checks binary presence/BuildId, not source freshness, PE imports, or
    arbitrary Target.cs/config code. No DLL is loaded and no build is started.
    """
    stem = executable.stem.removesuffix("-Cmd")
    # Manifests carry the architecture suffix the binary does, but the host-name
    # and configuration checks must read the undecorated base: an arm64 debug
    # editor is UnrealEditor-Win64-Debugarm64, which does not end in "-debug".
    base = strip_architecture_suffix(stem)
    if not base.casefold().startswith(("unrealeditor", "ue4editor")):
        return {"status": "not-applicable", "reason": "requires a modular UnrealEditor host"}
    configuration = "Debug" if base.casefold().endswith("-debug") else "Development"
    manifest_name = stem + ".modules"
    host_manifest = executable.parent / manifest_name
    required_plugins = list(required_plugins)
    report = {"status": "ok", "host_manifest": str(host_manifest),
              "configuration": configuration, "expected_build_id": None,
              "plugins": [], "checked_modules": 0, "issues": []}
    issues = report["issues"]

    def issue(reason: str, **values) -> None:
        issues.append({"reason": reason, **values})

    manifests: dict[Path, dict | None] = {}

    def read_manifest(path: Path) -> dict | None:
        if path not in manifests:
            try:
                data = _read_binary_json(path)
                if not isinstance(data.get("BuildId"), str) or not data["BuildId"]:
                    raise ValueError("missing or empty BuildId")
                if not isinstance(data.get("Modules"), dict):
                    raise ValueError("missing Modules mapping")
                manifests[path] = data
            except (OSError, ValueError) as error:
                reason = "missing_manifest" if not path.exists() else "invalid_manifest"
                issue(reason, manifest=str(path), error=str(error))
                manifests[path] = None
        return manifests[path]

    host = read_manifest(host_manifest)
    if host:
        report["expected_build_id"] = host["BuildId"]
        for name in required_modules:
            report["checked_modules"] += 1
            filename = host["Modules"].get(name)
            if not isinstance(filename, str) or not filename:
                issue("module_not_in_manifest", owner="UnrealEditor", module=name,
                      required_by=["editor operations"], manifest=str(host_manifest))
            elif not (host_manifest.parent / filename).is_file():
                issue("missing_binary", owner="UnrealEditor", module=name,
                      required_by=["editor operations"], manifest=str(host_manifest),
                      binary=str(host_manifest.parent / filename))
        project_data = _read_binary_json(project) if project else {}
        # Project plugins override engine plugins with the same name. Additional
        # directories are project plugin search paths, relative to the project.
        roots = [(engine_root / "Engine" / "Plugins", False)]
        if project:
            roots.extend((project.parent / path, True) for path in
                         project_data.get("AdditionalPluginDirectories", []))
            roots.append((project.parent / "Plugins", True))
        catalog: dict[str, tuple[Path, bool]] = {}
        for root, is_project in roots:
            for path in _plugin_descriptor_paths(root):
                catalog[path.stem.casefold()] = (path, is_project)
        descriptors: dict[str, dict] = {}

        def descriptor(key: str) -> dict:
            if key not in descriptors:
                descriptors[key] = _read_binary_json(catalog[key][0])
            return descriptors[key]

        references = {entry["Name"].casefold(): entry
                      for entry in project_data.get("Plugins", [])}
        pending = [(name, [name], False) for name in required_plugins]
        pending.extend((entry["Name"], [entry["Name"]], entry.get("Optional", False))
                       for entry in references.values() if entry.get("Enabled", False)
                       and _descriptor_applies(entry, configuration))
        for key, (path, is_project) in sorted(catalog.items()):
            if key in references:
                continue
            try:
                data = descriptor(key)
            except (OSError, ValueError):
                # An unrelated, disabled plugin must not block the launch.
                continue
            default = data.get("EnabledByDefault", is_project)
            if default and (is_project or not project_data.get("DisableEnginePluginsByDefault")):
                pending.append((path.stem, [path.stem], False))

        def check_modules(data: dict, directory: Path, owner: str, chain: list[str]) -> None:
            modules = [module for module in data.get("Modules", [])
                       if _editor_module_applies(module, configuration)]
            if not modules:
                return
            manifest_path = directory / "Binaries" / "Win64" / manifest_name
            manifest = read_manifest(manifest_path)
            if manifest is None:
                # Attach ownership to the single manifest error for actionable output.
                for item in issues:
                    if item.get("manifest") == str(manifest_path):
                        item.update(owner=owner, required_by=chain,
                                    modules=[module["Name"] for module in modules])
                return
            if manifest["BuildId"] != host["BuildId"]:
                issue("build_id_mismatch", owner=owner, required_by=chain,
                      manifest=str(manifest_path), expected_build_id=host["BuildId"],
                      actual_build_id=manifest["BuildId"],
                      modules=[module["Name"] for module in modules])
            for module in modules:
                name = module["Name"]
                report["checked_modules"] += 1
                filename = manifest["Modules"].get(name)
                if not isinstance(filename, str) or not filename:
                    issue("module_not_in_manifest", owner=owner, module=name,
                          required_by=chain, manifest=str(manifest_path))
                elif not (manifest_path.parent / filename).is_file():
                    issue("missing_binary", owner=owner, module=name, required_by=chain,
                          manifest=str(manifest_path), binary=str(manifest_path.parent / filename))

        visited: set[str] = set()
        for name, chain, optional in pending:
            key = name.casefold()
            if key in visited:
                continue
            if key not in catalog:
                if not optional:
                    issue("missing_plugin", owner=name, required_by=chain)
                continue
            try:
                data = descriptor(key)
            except (OSError, ValueError) as error:
                issue("invalid_descriptor", owner=name, required_by=chain,
                      descriptor=str(catalog[key][0]), error=str(error))
                visited.add(key)
                continue
            supported = data.get("SupportedTargetPlatforms", [])
            if (supported or data.get("HasExplicitPlatforms")) and "Win64" not in supported:
                continue
            visited.add(key)
            path = catalog[key][0]
            report["plugins"].append(path.stem)
            check_modules(data, path.parent, path.stem, chain)
            for dependency in data.get("Plugins", []):
                if dependency.get("Enabled", False) and _descriptor_applies(dependency, configuration):
                    pending.append((dependency["Name"], chain + [dependency["Name"]],
                                    dependency.get("Optional", False)))
        if project:
            check_modules(project_data, project.parent, project.stem, [project.stem])
    if issues:
        report["status"] = "needs-build"
        summary = "; ".join(
            f'{item.get("owner", "editor")}: {item["reason"]}' for item in issues[:6])
        raise ResolutionError(
            f"editor/plugin binaries are not ready ({summary}); build the editor dependencies and rerun",
            status="needs-build", exit_code=EXIT_NEEDS_BUILD,
            details={"binary_validation": report, "remediation": {
                "code": "build-required", "engine_root": str(engine_root),
                "project": str(project) if project else None, "configuration": configuration,
                "enable_plugins": required_plugins,
                "message": "Restore missing plugins, then build the project editor (or UnrealEditor) "
                           "with these enabled plugins and ShaderCompileWorker; rerun the same command.",
            }},
        )
    return report


def ini_override(ini_name: str, section: str, key: str, value: str) -> str:
    return f"-ini:{ini_name}:{section}:{key}={value}"


def remote_control_port_override(kind: str, port: int) -> str:
    validate_port(port, f"RemoteControl {kind} port")
    return ini_override("RemoteControl", RC_SECTION,
                        f"RemoteControl{kind}ServerPort", str(port))


def _allow_function_arg(class_path: str, function: str, children: bool) -> str:
    value = (f'(ClassPath="{class_path}",FunctionName="{function}",'
             f'bAllowChildClasses={str(children)})')
    return ini_override("RemoteControl", RC_SECTION,
                        "+CustomAllowedRemoteFunctionCalls", value)


def transient_remote_control_args(capabilities: Iterable[str], http_port: int,
                                  websocket_port: int, *, editor: bool = False) -> list[str]:
    capabilities = sorted(set(capabilities))
    validate_port(http_port, "RemoteControl HTTP port")
    validate_port(websocket_port, "RemoteControl WebSocket port")
    if http_port == websocket_port:
        raise ResolutionError("RemoteControl HTTP and WebSocket ports must differ")
    if editor and {"recording", "input"}.intersection(capabilities):
        raise ResolutionError("recording and input locking are unsupported in editor processes, including PIE")
    if not editor and "play" in capabilities:
        raise ResolutionError("play capability requires --mode editor")
    plugins = list(EDITOR_PLUGINS) if editor else ["RemoteControl"]
    if "recording" in capabilities:
        plugins.append("HardwareEncoders")
    args = [
        f"-EnablePlugins={','.join(plugins)}",
        remote_control_port_override("Http", http_port),
        remote_control_port_override("WebSocket", websocket_port),
        ini_override("Engine", HTTP_SECTION, "DefaultBindAddress", "127.0.0.1"),
        ini_override("RemoteControl", RC_SECTION, "bAutoStartWebServer", "True"),
        ini_override("RemoteControl", RC_SECTION, "bAutoStartWebSocketServer", "False"),
        ini_override("RemoteControl", RC_SECTION, "bEnableRemotePythonExecution", "False"),
    ]
    functions: set[tuple[str, str, bool]] = set()
    for capability in capabilities:
        if capability not in CAPABILITY_FUNCTIONS:
            raise ResolutionError(f"unknown RemoteControl capability: {capability}")
        functions.update(CAPABILITY_FUNCTIONS[capability])
        if editor:
            functions.update(EDITOR_CAPABILITY_FUNCTIONS.get(capability, ()))
    if {"capture", "recording"}.intersection(capabilities):
        args.append(ini_override("RemoteControl", RC_SECTION,
                                 "bAllowConsoleCommandRemoteExecution", "True"))
    args.extend(_allow_function_arg(*entry) for entry in sorted(functions))
    return args


def prepare_remote_control(project: Path, apply: bool, recording: bool = False,
                           editor: bool = False) -> dict:
    if editor and recording:
        raise ResolutionError("--editor and --recording are mutually exclusive")
    plugin_names = list(EDITOR_PLUGINS) if editor else ["RemoteControl"]
    if recording:
        plugin_names.append("HardwareEncoders")
    states = {name: plugin_state(project, name) for name in plugin_names}
    disabled = [name for name, state in states.items() if state == "disabled"]
    if not disabled:
        return result("ok", project=str(project), plugin_states=states,
                      plugin_state=states["RemoteControl"], changed=False,
                      message="persistent setup is not required")
    if not apply:
        return result(
            "needs-setup", project=str(project), plugin_states=states,
            plugin_state=states["RemoteControl"], changed=False,
            proposed_changes=[f"set Plugins[{name}].Enabled to true" for name in disabled],
        )
    data = json.loads(project.read_text(encoding="utf-8"))
    for entry in data.get("Plugins", []):
        if isinstance(entry, dict) and entry.get("Name") in disabled:
            entry["Enabled"] = True
    project.write_text(json.dumps(data, indent="\t") + "\n", encoding="utf-8")
    return result(
        "ok", project=str(project),
        plugin_states={name: ("enabled" if name in disabled else state)
                       for name, state in states.items()},
        plugin_state="enabled", changed=True, changed_files=[str(project)],
    )


def make_session_id() -> str:
    return uuid.uuid4().hex


class SessionStorageError(OSError):
    """The target session directory could not be written."""


def runtime_dir(project: str | Path | None, engine_root: str | Path | None) -> Path:
    if project:
        return Path(project).resolve().parent / "Saved" / "ue-run"
    if engine_root:
        return Path(engine_root).resolve() / "Engine" / "Saved" / "ue-run"
    raise ResolutionError("could not resolve the project or engine checkout for ue-run files")


def session_file(root: Path, session_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", session_id):
        raise ResolutionError("invalid session id")
    return root / "sessions" / f"{session_id}.json"


def _write_json_atomic(path: Path, payload: dict) -> Path:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return path


def probe_session_storage(root: Path) -> None:
    """Prove a session record can be written before anything is launched."""
    path = root / "sessions" / f".probe.{uuid.uuid4().hex}.tmp"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
        path.unlink()
    except OSError as error:
        raise SessionStorageError(f"cannot write session files in {path.parent}: {error}") from error


def write_session(root: Path, payload: dict) -> Path:
    path = session_file(root, payload["session_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    return _write_json_atomic(path, {**payload, "written_at": time.time()})


def read_session(path: Path) -> dict:
    if not path.is_file():
        raise ResolutionError(f"session file not found: {path}")
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict) or record.get("session_id") != path.stem:
        raise ResolutionError(f"session id does not match its record: {path}")
    return record


def remove_session(root: Path, session_id: str) -> None:
    session_file(root, session_id).unlink(missing_ok=True)


