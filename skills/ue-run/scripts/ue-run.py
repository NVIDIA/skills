#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ue-run.py — launches Unreal Engine editor/game and drives the RemoteControl
HTTP API for camera moves and screenshots.

Run with --help for the subcommand list, or <subcommand> --help for its
arguments; SKILL.md routes requests to the right one.

Runs natively on Windows. Paths passed via --exe / --project / --baseline /
--current / --compare-to are Windows paths (C:\\...). --map is always a UE
content path such as /Game/Levels/Main, not a filesystem path.

The RemoteControl HTTP server binds to 127.0.0.1 on the Windows host.
Override the host explicitly with --rc-host.

Dependencies: Pillow, numpy, requests.
"""

from __future__ import annotations


import argparse
import base64
import functools
import importlib.util
import ipaddress
import json
import math
import ntpath
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

# This script is executed directly from an installed skill. Keep runtime
# artifacts out of the skill tree even when callers omit Python's -B flag.
sys.dont_write_bytecode = True

try:
    import numpy as np
    import requests
    from PIL import Image, UnidentifiedImageError
except ImportError as error:
    _missing = [
        package
        for module, package in (("numpy", "numpy"), ("requests", "requests"), ("PIL", "Pillow"))
        if importlib.util.find_spec(module) is None
    ]
    _names = " and ".join(", ".join(_missing).rsplit(", ", 1))
    _verb = "is" if len(_missing) == 1 else "are"
    _pronoun = "it" if len(_missing) == 1 else "them"
    raise SystemExit(
        f"ue-run cannot start: {_names} {_verb} not installed for {sys.executable}\n"
        f"\nInstall {_pronoun} with:\n"
        f'    "{sys.executable}" -m pip install {" ".join(_missing)}'
    ) from error

_SCRIPT_DIR = Path(__file__).resolve().parent
_LIB_SPEC = importlib.util.spec_from_file_location('ue_run_lib', _SCRIPT_DIR / 'ue_run_lib.py')
if _LIB_SPEC is None or _LIB_SPEC.loader is None:
    raise RuntimeError('could not load ue_run_lib.py')
uelib = importlib.util.module_from_spec(_LIB_SPEC)
sys.modules[_LIB_SPEC.name] = uelib
_LIB_SPEC.loader.exec_module(uelib)

_CONTEXT_SPEC = importlib.util.spec_from_file_location('ue_run_context', _SCRIPT_DIR / 'ue_run_context.py')
uecontext = importlib.util.module_from_spec(_CONTEXT_SPEC)
sys.modules[_CONTEXT_SPEC.name] = uecontext
_CONTEXT_SPEC.loader.exec_module(uecontext)


# ---------- platform helpers ------------------------------------------------

@functools.lru_cache(maxsize=None)
def system_executable(name: str) -> str:
    """Absolute path to an OS-provided binary, or `name` when it is not found.

    Windows CreateProcess searches the current directory before PATH, and
    shutil.which prepends it too, so launching a bare name lets an executable
    dropped in the working directory win the lookup. Resolve against the system
    directory first, then walk PATH with the current directory excluded.
    Returning `name` unchanged keeps the caller's existing failure handling."""
    directories: list[Path] = []
    if os.name == 'nt':
        directories.append(Path(os.environ.get('SystemRoot') or r'C:\Windows') / 'System32')
    directories += [Path(entry) for entry in os.environ.get('PATH', '').split(os.pathsep) if entry]
    try:
        cwd = Path.cwd().resolve()
    except OSError:
        cwd = None
    suffixes = ('', '.exe') if os.name == 'nt' else ('',)
    for directory in directories:
        try:
            if cwd is not None and directory.resolve() == cwd:
                continue
            for suffix in suffixes:
                candidate = directory / f'{name}{suffix}'
                if candidate.is_file():
                    return str(candidate)
        except OSError:
            continue
    return name


_HOSTNAME_RE = re.compile(
    r'^(?!-)[A-Za-z0-9-]{1,63}(?<!-)(\.(?!-)[A-Za-z0-9-]{1,63}(?<!-))*\.?$')


def validate_rc_host(host: str) -> str:
    """Accept only a bare hostname or IP literal.

    The value is interpolated into f'http://{host}:{port}', so anything
    carrying userinfo, a path, or a fragment silently retargets every
    RemoteControl call: 'localhost@example.com' is parsed by urllib as
    the host example.com, with 'localhost' as the username."""
    candidate = (host or '').strip()
    if not candidate:
        raise ValueError('--rc-host must not be empty')
    literal = (candidate[1:-1] if candidate.startswith('[') and candidate.endswith(']')
               else candidate)
    try:
        ipaddress.ip_address(literal)
        return candidate
    except ValueError:
        pass
    if not _HOSTNAME_RE.match(candidate):
        raise ValueError(f'--rc-host must be a hostname or IP address, not {host!r}')
    return candidate


def resolve_rc_host(preferred: str) -> str:
    """Validate and return the RemoteControl host.

    Reachability is not probed here: the main poll surfaces a non-answering
    host consistently, with its own timeout and diagnostics."""
    return validate_rc_host(preferred)


# ---------- HTTP helpers ----------------------------------------------------

def _run_powershell(script: str, timeout: float = 30.0) -> subprocess.CompletedProcess:
    encoded = base64.b64encode(script.encode('utf-16le')).decode('ascii')
    return subprocess.run(
        [system_executable('powershell.exe'), '-NoProfile', '-NonInteractive',
         '-EncodedCommand', encoded],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _http_request(method: str, url: str, body: dict | None = None,
                  timeout: float = 10.0):
    if method == 'GET':
        return requests.get(url, timeout=timeout)
    if method == 'PUT':
        return requests.put(url, json=body, timeout=timeout)
    raise ValueError(f'unsupported HTTP method: {method}')


def _put_json(base: str, path: str, body: dict, timeout: float = 10.0):
    """PUT JSON, raise with response body on non-2xx, return parsed JSON
    (or None) on success."""
    r = _http_request('PUT', f'{base}{path}', body, timeout=timeout)
    if not r.ok:
        msg = (r.text or '').strip().replace('\n', ' ')[:500]
        raise requests.HTTPError(f'{r.status_code} {r.reason}: {msg}', response=r)
    if r.content:
        try:
            return r.json()
        except ValueError:
            return None
    return None


_FUNCTION_SETTINGS_DENIAL = re.compile(
    r"Function: .+ is not allowed by remote control settings\."
)
_CONSOLE_SETTINGS_DENIAL = (
    "Executing console commands remotely is not enabled in the remote control settings."
)


def _http_error_status_and_body(error: Exception | str) -> tuple[int | None, str]:
    """Extract only the status/body shape emitted by ``_put_json``."""
    response = getattr(error, "response", None)
    if response is not None:
        try:
            return int(response.status_code), str(response.text or "").strip()
        except (TypeError, ValueError, AttributeError):
            return None, ""
    text = str(error).strip()
    match = re.fullmatch(r"(\d{3})(?:\s+[^:]*)?:\s*(.*)", text, flags=re.DOTALL)
    return (int(match.group(1)), match.group(2).strip()) if match else (None, text)


def _rc_capability_remediation(error: Exception | str, capabilities: list[str], *,
                               allow_console: bool = False) -> dict | None:
    """Return launch-time remediation for one exact RC settings denial only."""
    status, body = _http_error_status_and_body(error)
    is_function_denial = status == 403 and _FUNCTION_SETTINGS_DENIAL.fullmatch(body) is not None
    is_console_denial = allow_console and status == 400 and body == _CONSOLE_SETTINGS_DENIAL
    if not (is_function_denial or is_console_denial):
        return None
    required = sorted(set(capabilities))
    flags: list[str] = []
    for capability in required:
        flags.extend(["--rc-capability", capability])
    return {
        "code": "rc-capability-required",
        "required_rc_capabilities": required,
        "capability_scope": "process-startup",
        "relaunch_args": flags,
        "message": "RemoteControl capabilities are fixed when the process starts; relaunch with the required capability flags.",
        "safe_to_auto_retry": False,
    }


def wait_remote_control_live(base: str, deadline: float) -> bool:
    while time.monotonic() < deadline:
        try:
            r = _http_request('GET', f'{base}/remote/info', timeout=2.0)
            if r.ok:
                return True
        except requests.RequestException:
            pass
        time.sleep(0.25)
    return False


# ---------- direct-object helpers ------------------------------------------

def resolve_level(map_content_path: str) -> str:
    # /Game/Path/Foo.Foo:PersistentLevel — only the asset-within-package
    # boundary becomes '.', the package path keeps forward slashes.
    leaf = map_content_path.rstrip('/').split('/')[-1]
    return f'{map_content_path}.{leaf}:PersistentLevel'


def _object_path(value, label: str) -> str:
    if isinstance(value, dict):
        value = value.get('ObjectPath') or value.get('Path') or value.get('Name')
    if not isinstance(value, str) or not value:
        raise RuntimeError(f'{label} was not resolvable')
    match = re.search(r"'([^']+)'$", value)
    return match.group(1) if match else value


def get_player_controller(base: str, player_index: int = 0, *, world_ctx: str | None = None) -> str:
    response = _object_call(
        base, '/Script/Engine.Default__GameplayStatics', 'GetPlayerController',
        {'WorldContextObject': world_ctx or WORLD_CTX, 'PlayerIndex': player_index},
    )
    return _object_path(_return_value(response), f'player controller {player_index}')


def get_view_target(base: str, level: str, *, world_ctx: str | None = None) -> dict:
    del level  # Kept in the stable public signature; runtime discovery is authoritative.
    controller = get_player_controller(base, world_ctx=world_ctx)
    target = _object_path(
        _return_value(_object_call(base, controller, 'GetViewTarget')),
        'view target',
    )
    pov = _object_call(base, controller, 'GetPlayerViewPoint')
    location = pov.get('Location') or pov.get('out_Location')
    rotation = pov.get('Rotation') or pov.get('out_Rotation')
    if not isinstance(location, dict) or not isinstance(rotation, dict):
        raise RuntimeError(f'live POV was not returned by {controller}')
    return {'Target': target, 'POV': {'Location': location, 'Rotation': rotation}}


def get_view_target_actor(base: str, level: str, *, world_ctx: str | None = None) -> str:
    return get_view_target(base, level, world_ctx=world_ctx)['Target']


def set_game_input_lock(base: str, map_content_path: str, lock: bool,
                        mouse_lock: str = 'DoNotLock',
                        flush_input: bool = True) -> str:
    """Toggle the game viewport's input ignore path through reflected UMG
    helpers. UI-only mode calls UGameViewportClient::SetIgnoreInput(true),
    which blocks mouse/key/axis input from reaching the game viewport while the
    visible window continues rendering. Game-only mode restores normal input.
    """
    del map_content_path  # Retained for CLI compatibility and map correlation.
    pc = get_player_controller(base)
    if lock:
        call = {
            'ObjectPath': '/Script/UMG.Default__WidgetBlueprintLibrary',
            'FunctionName': 'SetInputMode_UIOnlyEx',
            'Parameters': {
                'PlayerController': pc,
                'InMouseLockMode': mouse_lock,
                'bFlushInput': flush_input,
            },
            'GenerateTransaction': False,
        }
    else:
        call = {
            'ObjectPath': '/Script/UMG.Default__WidgetBlueprintLibrary',
            'FunctionName': 'SetInputMode_GameOnly',
            'Parameters': {
                'PlayerController': pc,
                'bFlushInput': flush_input,
            },
            'GenerateTransaction': False,
        }
    _put_json(base, '/remote/object/call', call)
    return pc


class _SequenceControlSettingsDenied(RuntimeError):
    """Both sequence-control calls hit the exact startup allowlist denial."""


def stop_level_sequences(base: str, level: str, max_index: int = 255,
                         *, world_ctx: str | None = None) -> list[str]:
    """Stop actual sequence players in the selected world, regardless of actor name."""
    del level, max_index  # Retained for callers; discovery is world-scoped.
    response = _object_call(base, '/Script/Engine.Default__GameplayStatics',
                            'GetAllActorsOfClass', {
        'WorldContextObject': world_ctx or WORLD_CTX,
        'ActorClass': '/Script/LevelSequence.LevelSequenceActor',
    })
    actors = response.get('OutActors', []) if isinstance(response, dict) else []
    stopped = []
    for value in actors:
        actor = _object_path(value, 'sequence actor')
        response = _put_json(base, '/remote/object/property', {
            'ObjectPath': actor, 'PropertyName': 'SequencePlayer', 'Access': 'READ_ACCESS',
        })
        player = response.get('SequencePlayer') if isinstance(response, dict) else None
        if not player or player == 'None':
            continue
        denials = []
        for function in ('Stop', 'Pause'):
            try:
                _object_call(base, _object_path(player, 'sequence player'), function)
            except requests.RequestException as error:
                if _rc_capability_remediation(error, ['camera', 'sequence']):
                    denials.append(error)
                else:
                    raise
        if denials:
            raise _SequenceControlSettingsDenied(str(denials[0]))
        stopped.append(actor)
    return stopped


def set_pawn_control_rotation(base: str, pawn_path: str,
                              pitch: float, yaw: float, roll: float) -> bool:
    """Set PlayerController rotation through its allowlisted function.

    Returns False when the view target is not a pawn/controller pair. Required when
    the view target is a pawn with bUseControllerRotationYaw/Pitch/Roll=true:
    APawn::FaceRotation rewrites the actor rotation from ControlRotation
    every tick, so K2_SetActorRotation alone lasts a single frame.
    Silently no-ops for non-pawn view targets (CineCameraActor, static-mesh)."""
    try:
        resp = _put_json(base, '/remote/object/property', {
            'ObjectPath':   pawn_path,
            'PropertyName': 'Controller',
            'Access':       'READ_ACCESS',
        })
    except requests.RequestException:
        return False
    ctrl = resp.get('Controller') if resp else None
    if not ctrl:
        return False
    _object_call(base, ctrl, 'SetControlRotation', {
        'NewRotation': {'Pitch': pitch, 'Yaw': yaw, 'Roll': roll},
    })
    return True


# ---------- SSIM ------------------------------------------------------------

_GAUSS_WIN = 11
_GAUSS_SIGMA = 1.5
_SSIM_K1 = 0.01
_SSIM_K2 = 0.03
_SSIM_L = 255.0
_LUMA = (0.2125, 0.7154, 0.0721)  # Luma weights in R, G, B order.


def _gauss_kernel() -> np.ndarray:
    half = _GAUSS_WIN // 2
    xs = np.arange(_GAUSS_WIN) - half
    k = np.exp(-(xs ** 2) / (2.0 * _GAUSS_SIGMA ** 2))
    return k / k.sum()


def _gauss_blur(arr: np.ndarray) -> np.ndarray:
    """Separable Gaussian convolution with clamp-to-edge padding."""
    k = _gauss_kernel()
    half = _GAUSS_WIN // 2
    padded = np.pad(arr, ((0, 0), (half, half)), mode='edge')
    tmp = np.zeros_like(arr)
    for i in range(_GAUSS_WIN):
        tmp += k[i] * padded[:, i:i + arr.shape[1]]
    padded2 = np.pad(tmp, ((half, half), (0, 0)), mode='edge')
    out = np.zeros_like(arr)
    for i in range(_GAUSS_WIN):
        out += k[i] * padded2[i:i + arr.shape[0], :]
    return out


def _png_luminance(path: str) -> tuple[np.ndarray, int, int]:
    with Image.open(path) as source:
        img = source.convert('RGB')
        w, h = img.size
        arr = np.asarray(img, dtype=np.float64)  # H × W × 3
    lum = _LUMA[0] * arr[..., 0] + _LUMA[1] * arr[..., 1] + _LUMA[2] * arr[..., 2]
    return lum, w, h


def ssim_compare(baseline_path: str, current_path: str) -> dict:
    """Compute mean single-scale SSIM on 8-bit RGB images converted to luma.

    Use an 11x11 Gaussian window (sigma=1.5), population covariance,
    K1=0.01, K2=0.03, and a data range of 255. Average only pixels
    whose full window lies inside the image.

    Reference: Wang et al. (2004), https://doi.org/10.1109/TIP.2003.819861
    """
    bx, bw, bh = _png_luminance(baseline_path)
    cx, cw, ch = _png_luminance(current_path)
    if (bw, bh) != (cw, ch):
        raise ValueError(f'dimension mismatch: {bw}x{bh} vs {cw}x{ch}')
    if bw < _GAUSS_WIN or bh < _GAUSS_WIN:
        raise ValueError(f'images must be at least {_GAUSS_WIN}x{_GAUSS_WIN}; got {bw}x{bh}')
    x, y = bx, cx
    mux = _gauss_blur(x)
    muy = _gauss_blur(y)
    muxx = _gauss_blur(x * x)
    muyy = _gauss_blur(y * y)
    muxy = _gauss_blur(x * y)
    c1 = (_SSIM_K1 * _SSIM_L) ** 2
    c2 = (_SSIM_K2 * _SSIM_L) ** 2
    sx2 = muxx - mux * mux
    sy2 = muyy - muy * muy
    sxy = muxy - mux * muy
    num = (2 * mux * muy + c1) * (2 * sxy + c2)
    den = (mux * mux + muy * muy + c1) * (sx2 + sy2 + c2)
    ssim_map = num / den
    half = _GAUSS_WIN // 2
    crop = ssim_map[half:-half, half:-half]
    score = float(crop.mean())
    if not math.isfinite(score):
        raise ValueError('SSIM produced a non-finite score')
    return {'score': score, 'width': bw, 'height': bh}


def ssim_verdict(score: float) -> str:
    if score >= 0.99: return 'identical'
    if score >= 0.95: return 'near-identical'
    if score >= 0.90: return 'small-change'
    if score >= 0.80: return 'moderate-change'
    return 'large-change'


def wait_for_new_screenshot(project_dir: str, since: float,
                            timeout_s: int = 15,
                            expected_resolution: tuple[int, int] | None = None) -> str | None:
    """Return only a stable, decodable screenshot with expected dimensions."""
    native_dir = Path(project_dir) / 'Saved' / 'Screenshots' / 'WindowsEditor'
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if native_dir.is_dir():
            cands = sorted(
                (p for p in native_dir.glob('HighresScreenshot*.png')
                 if p.stat().st_mtime > since),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if cands:
                candidate = cands[0]
                try:
                    size1 = candidate.stat().st_size
                    time.sleep(0.25)
                    size2 = candidate.stat().st_size
                    if size1 <= 0 or size1 != size2:
                        continue
                    with Image.open(candidate) as image:
                        image.verify()
                    with Image.open(candidate) as image:
                        dimensions = image.size
                    if expected_resolution and dimensions != expected_resolution:
                        continue
                    return str(candidate)
                except (OSError, UnidentifiedImageError):
                    continue
        time.sleep(0.25)
    return None


# ---------- RC capture primitives (shared by screenshot and integrations) ----

# GameViewportClient_0 is owned by GEngine and persists across map transitions
# — unlike PlayerCameraManager_0. KismetSystemLibrary::ExecuteConsoleCommand
# walks the WorldContextObject's outer chain to find the active UWorld, so any
# UObject under the engine's world tree works as the context.
WORLD_CTX = '/Engine/Transient.GameEngine_0:GameViewportClient_0'
def probe_world_context(base: str, deadline: float, world_ctx: str = WORLD_CTX) -> bool:
    """Poll until the engine's world context resolves. RC liveness fires before
    the engine finishes booting and the call API silently no-ops on an unknown
    context (200 + empty body), so without this probe a black PNG would look
    like success. Private-access errors confirm the object exists."""
    probe_body = {'ObjectPath': world_ctx, 'PropertyName': 'GameInstance', 'Access': 'READ_ACCESS'}
    while time.monotonic() < deadline:
        try:
            _put_json(base, '/remote/object/property', probe_body)
            return True
        except requests.HTTPError as e:
            body = e.response.text if e.response is not None else ''
            if 'protected' in body or 'AllowPrivateAccess' in body:
                return True
            time.sleep(0.5)
        except requests.RequestException:
            time.sleep(0.5)
    return False


def execute_console_command(base: str, command: str, world_ctx: str = WORLD_CTX) -> None:
    """Execute one console command through the KismetSystemLibrary CDO."""
    _put_json(base, '/remote/object/call', {
        'ObjectPath':          '/Script/Engine.Default__KismetSystemLibrary',
        'FunctionName':        'ExecuteConsoleCommand',
        'Parameters':          {
            'WorldContextObject': world_ctx,
            'Command':            command,
        },
        'GenerateTransaction': False,
    })


def issue_highresshot(base: str, resolution: str, world_ctx: str = WORLD_CTX) -> None:
    """Queue a HighResShot via the KismetSystemLibrary CDO. Raises on RC error."""
    execute_console_command(base, f'HighResShot {resolution}', world_ctx)



# ---------- HighlightRecorder / MP4 primitives ------------------------------

RECORDING_RESOLUTIONS = {
    '720p': (1280, 720),
    '1080p': (1920, 1080),
}
RECORDING_MUX_SLACK_SECONDS = 0.25
RECORDING_MAX_SAVE_ATTEMPTS = 3
RECORDING_BUFFER_HEADROOM_SECONDS = 5
RECORDING_MIN_PRESENT_RATIO = 0.80
RECORDING_KEYFRAME_INTERVAL_FRAMES = 300
RECORDING_TIMING_POLICY = 'periodic-minimum-cadence-v1'
RECORDING_KEYFRAME_CVARS = (
    'NVENC.KeyframeInterval',
    'AMF.KeyframeInterval',
)
RECORDING_EMPTY_SAMPLE_MARKERS = (
    'no samples found to write',
    'no samples to save to .mp4',
    'saving done: 0',
)
RECORDING_FAILURE_MARKERS = (
    'no video encoders found',
    'no h264 video encoder found',
    'no audio encoder for aac found',
    'cannot start recording',
    'cannot save clip',
    'saving is busy',
    'no samples found to write',
    'no samples to save to .mp4',
    'saving done: 0',
    'recording failed',
    'failed to create video encoder',
    'command not recognized',
)


class RecordingError(RuntimeError):
    def __init__(self, step: str, message: str, **details):
        super().__init__(message)
        self.step = step
        self.details = details


def _validate_recording_range(value: int, minimum: int, maximum: int,
                              label: str) -> int:
    try:
        value = int(value)
    except (TypeError, ValueError):
        raise uelib.ResolutionError(f'{label} must be an integer')
    if value < minimum or value > maximum:
        raise uelib.ResolutionError(
            f'{label} must be between {minimum} and {maximum}'
        )
    return value


def resolve_recording_config(a) -> dict:
    resolution = getattr(a, 'recording_resolution', '1080p')
    if resolution not in RECORDING_RESOLUTIONS:
        raise uelib.ResolutionError('recording resolution must be 720p or 1080p')
    fps = _validate_recording_range(
        getattr(a, 'recording_fps', 30), 10, 60, 'recording FPS'
    )
    bitrate_mbps = _validate_recording_range(
        getattr(a, 'recording_bitrate_mbps', 20), 1, 20,
        'recording bitrate Mbps',
    )
    width, height = RECORDING_RESOLUTIONS[resolution]
    return {
        'resolution': resolution,
        'width': width,
        'height': height,
        'fps': fps,
        'bitrate_mbps': bitrate_mbps,
        'bitrate': bitrate_mbps * 1_000_000,
        'keyframe_mode': 'periodic',
        'keyframe_interval_frames': RECORDING_KEYFRAME_INTERVAL_FRAMES,
        'keyframe_interval_seconds': (
            RECORDING_KEYFRAME_INTERVAL_FRAMES / fps
        ),
        'maximum_keyframe_interval_seconds': (
            RECORDING_KEYFRAME_INTERVAL_FRAMES
            / (fps * RECORDING_MIN_PRESENT_RATIO)
        ),
        'minimum_present_ratio': RECORDING_MIN_PRESENT_RATIO,
        'keyframe_timing_policy': RECORDING_TIMING_POLICY,
        'keyframe_cvars': list(RECORDING_KEYFRAME_CVARS),
        'container': 'mp4',
        'codec': 'h264',
    }


def _iter_iso_boxes(data: bytes, start: int, end: int):
    position = start
    while position < end:
        if end - position < 8:
            raise ValueError(f'truncated ISO-BMFF box header at byte {position}')
        size32, box_type = struct.unpack_from('>I4s', data, position)
        header_size = 8
        if size32 == 1:
            if end - position < 16:
                raise ValueError(f'truncated extended ISO-BMFF box at byte {position}')
            size = struct.unpack_from('>Q', data, position + 8)[0]
            header_size = 16
        elif size32 == 0:
            size = end - position
        else:
            size = size32
        if size < header_size or position + size > end:
            name = box_type.decode('latin-1', errors='replace')
            raise ValueError(f'invalid {name} box boundary at byte {position}')
        yield box_type, position + header_size, position + size
        position += size
    if position != end:
        raise ValueError('ISO-BMFF boxes do not end on a valid boundary')


def _child_box(data: bytes, start: int, end: int, wanted: bytes):
    for box_type, payload_start, box_end in _iter_iso_boxes(data, start, end):
        if box_type == wanted:
            return payload_start, box_end
    return None


def _movie_duration_seconds(data: bytes, moov_start: int, moov_end: int) -> float:
    mvhd = _child_box(data, moov_start, moov_end, b'mvhd')
    if mvhd is None:
        return 0.0
    start, end = mvhd
    payload = data[start:end]
    if len(payload) < 20:
        raise ValueError('truncated mvhd box')
    version = payload[0]
    if version == 0:
        timescale = struct.unpack_from('>I', payload, 12)[0]
        duration = struct.unpack_from('>I', payload, 16)[0]
    elif version == 1:
        if len(payload) < 32:
            raise ValueError('truncated version-1 mvhd box')
        timescale = struct.unpack_from('>I', payload, 20)[0]
        duration = struct.unpack_from('>Q', payload, 24)[0]
    else:
        raise ValueError(f'unsupported mvhd version {version}')
    return duration / timescale if timescale and duration else 0.0


def _track_handler(data: bytes, trak_start: int, trak_end: int) -> str | None:
    mdia = _child_box(data, trak_start, trak_end, b'mdia')
    if mdia is None:
        return None
    hdlr = _child_box(data, mdia[0], mdia[1], b'hdlr')
    if hdlr is None:
        return None
    payload = data[hdlr[0]:hdlr[1]]
    if len(payload) < 12:
        raise ValueError('truncated hdlr box')
    return payload[8:12].decode('latin-1')


def _track_timing_metadata(data: bytes, trak_start: int, trak_end: int) -> dict:
    mdia = _child_box(data, trak_start, trak_end, b'mdia')
    if mdia is None:
        raise ValueError('video track is missing mdia')
    mdhd = _child_box(data, mdia[0], mdia[1], b'mdhd')
    if mdhd is None:
        raise ValueError('video track is missing mdhd')
    payload = data[mdhd[0]:mdhd[1]]
    if len(payload) < 20:
        raise ValueError('truncated mdhd box')
    version = payload[0]
    if version == 0:
        timescale = struct.unpack_from('>I', payload, 12)[0]
        mdhd_duration = struct.unpack_from('>I', payload, 16)[0]
    elif version == 1:
        if len(payload) < 32:
            raise ValueError('truncated version-1 mdhd box')
        timescale = struct.unpack_from('>I', payload, 20)[0]
        mdhd_duration = struct.unpack_from('>Q', payload, 24)[0]
    else:
        raise ValueError(f'unsupported mdhd version {version}')
    if not timescale:
        raise ValueError('video track timescale is zero')

    minf = _child_box(data, mdia[0], mdia[1], b'minf')
    stbl = _child_box(data, minf[0], minf[1], b'stbl') if minf else None
    if stbl is None:
        raise ValueError('video track is missing stbl')
    stts = _child_box(data, stbl[0], stbl[1], b'stts')
    if stts is None:
        raise ValueError('video track is missing stts')
    stts_payload = data[stts[0]:stts[1]]
    if len(stts_payload) < 8:
        raise ValueError('truncated stts box')
    entry_count = struct.unpack_from('>I', stts_payload, 4)[0]
    if len(stts_payload) < 8 + entry_count * 8:
        raise ValueError('truncated stts entries')
    sample_count = 0
    sample_duration = 0
    sample_deltas: list[int] = []
    for index in range(entry_count):
        count, delta = struct.unpack_from('>II', stts_payload, 8 + index * 8)
        sample_count += count
        sample_duration += count * delta
        sample_deltas.extend([delta] * count)
    if sample_count <= 0:
        raise ValueError('video track has no timed samples')

    stss = _child_box(data, stbl[0], stbl[1], b'stss')
    if stss is None:
        sync_sample_count = sample_count
        all_samples_sync = True
        first_sample_sync = True
    else:
        stss_payload = data[stss[0]:stss[1]]
        if len(stss_payload) < 8:
            raise ValueError('truncated stss box')
        sync_sample_count = struct.unpack_from('>I', stss_payload, 4)[0]
        if len(stss_payload) < 8 + sync_sample_count * 4:
            raise ValueError('truncated stss entries')
        sync_samples = tuple(
            struct.unpack_from('>I', stss_payload, 8 + index * 4)[0]
            for index in range(sync_sample_count)
        )
        all_samples_sync = sync_samples == tuple(range(1, sample_count + 1))
        first_sample_sync = bool(sync_samples) and sync_samples[0] == 1

    duration_units = sample_duration or mdhd_duration
    window_samples = min(RECORDING_KEYFRAME_INTERVAL_FRAMES, sample_count)
    maximum_window_units = 0
    if sample_duration and window_samples:
        rolling_units = sum(sample_deltas[:window_samples])
        maximum_window_units = rolling_units
        for index in range(window_samples, sample_count):
            rolling_units += sample_deltas[index]
            rolling_units -= sample_deltas[index - window_samples]
            maximum_window_units = max(maximum_window_units, rolling_units)
    return {
        'video_duration': duration_units / timescale,
        'video_sample_count': sample_count,
        'sync_sample_count': sync_sample_count,
        'first_video_sample_sync': first_sample_sync,
        'all_video_samples_sync': all_samples_sync,
        'video_keyframe_window_samples': window_samples,
        'maximum_video_keyframe_window_duration': (
            maximum_window_units / timescale if maximum_window_units else None
        ),
    }


def inspect_mp4(path: Path | str) -> dict:
    path = Path(path)
    data = path.read_bytes()
    if not data:
        raise ValueError('MP4 is empty')
    top_level = list(_iter_iso_boxes(data, 0, len(data)))
    top_types = [box_type for box_type, _, _ in top_level]
    required = (b'ftyp', b'moov', b'mdat')
    missing = [item.decode('ascii') for item in required if item not in top_types]
    if missing:
        raise ValueError(f'MP4 is missing required boxes: {", ".join(missing)}')
    moov = next((start, end) for kind, start, end in top_level if kind == b'moov')
    duration = _movie_duration_seconds(data, moov[0], moov[1])
    if duration <= 0:
        raise ValueError('MP4 movie duration is zero')
    handlers: list[str] = []
    video_metadata: dict | None = None
    for kind, start, end in _iter_iso_boxes(data, moov[0], moov[1]):
        if kind == b'trak':
            handler = _track_handler(data, start, end)
            if handler:
                handlers.append(handler)
                if handler == 'vide':
                    video_metadata = _track_timing_metadata(data, start, end)
    if 'vide' not in handlers:
        raise ValueError('MP4 does not contain a video track')
    if video_metadata is None:
        raise ValueError('MP4 video track timing metadata is missing')
    if b'avc1' in data[moov[0]:moov[1]]:
        codec = 'h264'
    elif b'hvc1' in data[moov[0]:moov[1]] or b'hev1' in data[moov[0]:moov[1]]:
        codec = 'hevc'
    else:
        codec = 'unknown'
    tracks = ['video' if handler == 'vide' else
              'audio' if handler == 'soun' else handler for handler in handlers]
    return {
        'size': len(data),
        'duration': round(duration, 3),
        'container_duration': round(duration, 6),
        'container': 'mp4',
        'codec': codec,
        'tracks': tracks,
        'boxes': [kind.decode('latin-1') for kind in top_types],
        **{key: round(value, 6) if key == 'video_duration' else value
           for key, value in video_metadata.items()},
    }


def wait_for_finalized_mp4(path: Path, issued_at: float, timeout_s: float) -> dict:
    deadline = time.monotonic() + timeout_s
    previous_size: int | None = None
    stable_polls = 0
    last_error = 'file did not appear'
    while time.monotonic() < deadline:
        try:
            stat = path.stat()
            if stat.st_size <= 0 or stat.st_mtime < issued_at - 2.0:
                raise ValueError('file is empty or predates the save command')
            if stat.st_size == previous_size:
                stable_polls += 1
            else:
                previous_size = stat.st_size
                stable_polls = 0
            metadata = inspect_mp4(path)
            if stable_polls >= 2:
                return metadata
        except (OSError, ValueError) as error:
            last_error = str(error)
        time.sleep(0.25)
    raise RecordingError('record-finalize', f'MP4 finalization timed out: {last_error}')


def _log_position(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _read_log_from(path: Path, offset: int) -> str:
    try:
        with path.open('rb') as handle:
            handle.seek(offset)
            return handle.read().decode('utf-8', errors='replace')
    except OSError:
        return ''


def wait_for_recorder_log(path: Path, offset: int, success_markers: tuple[str, ...],
                          timeout_s: float, step: str,
                          require_all: bool = True) -> str:
    deadline = time.monotonic() + timeout_s
    last_text = ''
    while time.monotonic() < deadline:
        text = _read_log_from(path, offset)
        folded = text.casefold()
        for marker in RECORDING_FAILURE_MARKERS:
            if marker in folded:
                line = next((line.strip() for line in text.splitlines()
                             if marker in line.casefold()), marker)
                if marker in RECORDING_EMPTY_SAMPLE_MARKERS:
                    raise RecordingError(
                        step,
                        'no encoded H.264 video samples reached HighlightRecorder; '
                        f'the hardware encoder did not complete a frame (engine log: {line})',
                    )
                raise RecordingError(step, line)
        matches = [marker.casefold() in folded for marker in success_markers]
        confirmed = all(matches) if require_all else any(matches)
        if confirmed:
            return next((line.strip() for line in reversed(text.splitlines())
                         if any(marker.casefold() in line.casefold()
                                for marker in success_markers)), success_markers[-1])
        last_text = text
        time.sleep(0.25)
    tail = ' | '.join(last_text.splitlines()[-3:]) or 'no recorder log event appeared'
    raise RecordingError(step, f'timed out waiting for recorder log confirmation: {tail}')


def _internal_recording_path(project: Path, session_id: str) -> tuple[str, Path]:
    token = uelib.make_session_id()[:12]
    filename = f'ue-run-{session_id[:12]}-{token}.mp4'
    # HighlightRecorder resolves its argument relative to Saved/VideoCaptures.
    # This fixed relative path keeps the muxer output in the skill's runtime directory.
    return f'../ue-run/recordings/{filename}', uelib.runtime_dir(project, None) / 'recordings' / filename


def _recording_destination(internal_path: Path, requested_output: str | None) -> Path:
    if not requested_output:
        return internal_path
    requested = Path(requested_output).expanduser().resolve()
    if requested.suffix:
        if requested.suffix.casefold() != '.mp4':
            raise uelib.ResolutionError('recording output file must use the .mp4 extension')
        requested.parent.mkdir(parents=True, exist_ok=True)
        destination = requested
    else:
        requested.mkdir(parents=True, exist_ok=True)
        destination = requested / internal_path.name
    if destination != internal_path:
        shutil.copy2(internal_path, destination)
    return destination


def _recording_max_keyframe_interval_seconds(config: dict) -> float:
    fps = max(1, int(config.get('fps') or 30))
    frames = max(1, int(config.get('keyframe_interval_frames') or 300))
    ratio = float(config.get('minimum_present_ratio') or RECORDING_MIN_PRESENT_RATIO)
    return frames / (fps * max(0.01, ratio))


def _ceil_milliseconds(value: float) -> float:
    return math.ceil(value * 1000.0) / 1000.0


def _recording_config_is_managed(config: dict) -> bool:
    try:
        ratio = float(config.get('minimum_present_ratio'))
        frames = int(config.get('keyframe_interval_frames'))
    except (TypeError, ValueError):
        return False
    return (
        config.get('keyframe_mode') == 'periodic'
        and frames == RECORDING_KEYFRAME_INTERVAL_FRAMES
        and config.get('keyframe_timing_policy') == RECORDING_TIMING_POLICY
        and math.isclose(ratio, RECORDING_MIN_PRESENT_RATIO)
    )


def _recording_duration_tolerance(config: dict) -> float:
    fps = max(1, int(config.get('fps') or 30))
    return max(RECORDING_MUX_SLACK_SECONDS, 3.0 / fps)


def _recording_actual_duration(metadata: dict) -> float:
    return float(metadata.get('video_duration', metadata['duration']))


def _validate_recording_keyframes(metadata: dict) -> None:
    sample_count = int(metadata.get('video_sample_count') or 0)
    sync_count = int(metadata.get('sync_sample_count') or 0)
    first_sample_sync = metadata.get('first_video_sample_sync')
    if first_sample_sync is None:
        first_sample_sync = metadata.get('all_video_samples_sync', False)
    if sync_count <= 0 or not first_sample_sync:
        raise RecordingError(
            'record-keyframes',
            f'finalized MP4 has {sync_count} sync samples for {sample_count} '
            'video samples and does not begin with a sync sample',
        )


def _validate_recording_presentation(metadata: dict, config: dict) -> None:
    sample_count = int(metadata.get('video_sample_count') or 0)
    actual_duration = _recording_actual_duration(metadata)
    fps = max(1, int(config.get('fps') or 30))
    frames = max(1, int(config.get('keyframe_interval_frames') or 300))
    ratio = float(config.get('minimum_present_ratio') or RECORDING_MIN_PRESENT_RATIO)
    minimum_samples = max(2, math.ceil(actual_duration * fps * ratio))
    if sample_count < minimum_samples:
        raise RecordingError(
            'record-presentation',
            f'finalized MP4 has only {sample_count} video samples; at least '
            f'{minimum_samples} are required for {actual_duration:.3f}s at '
            f'{ratio:.0%} of the configured {fps} FPS',
        )
    window_samples = int(
        metadata.get('video_keyframe_window_samples')
        or min(frames, sample_count)
    )
    maximum_window = metadata.get('maximum_video_keyframe_window_duration')
    if maximum_window is None and sample_count > 0:
        maximum_window = actual_duration * window_samples / sample_count
    maximum_interval = _recording_max_keyframe_interval_seconds(config)
    if (window_samples != min(frames, sample_count)
            or maximum_window is None
            or float(maximum_window) > maximum_interval + 1e-6):
        rendered = (
            'missing' if maximum_window is None
            else f'{float(maximum_window):.3f}s'
        )
        raise RecordingError(
            'record-presentation',
            f'finalized MP4 maximum {window_samples}-sample span is {rendered}; '
            f'it must not exceed {maximum_interval:.3f}s',
        )


def _recording_duration_limits(requested_duration: int,
                               config: dict) -> tuple[float, float]:
    # HighlightRecorder advances the requested start to the next IDR, so a
    # valid clip can be one conservative GOP plus mux tolerance longer.
    maximum = _ceil_milliseconds(
        requested_duration
        + _recording_max_keyframe_interval_seconds(config)
        + _recording_duration_tolerance(config)
    )
    return float(requested_duration), maximum


def _validate_recording_duration(metadata: dict, requested_duration: int,
                                 config: dict) -> tuple[float, float]:
    actual = _recording_actual_duration(metadata)
    minimum, maximum = _recording_duration_limits(requested_duration, config)
    if actual < minimum or actual > maximum:
        raise RecordingError(
            'record-duration',
            f'finalized MP4 video duration {actual:.3f}s is outside the accepted '
            f'{minimum:.3f}s..{maximum:.3f}s range for a requested '
            f'{requested_duration}s clip',
        )
    return minimum, maximum


def _video_artifact(path: Path, requested_duration: int, config: dict,
                    metadata: dict) -> dict:
    tolerance = _recording_duration_tolerance(config)
    actual = _recording_actual_duration(metadata)
    minimum, maximum = _recording_duration_limits(requested_duration, config)
    return {
        'type': 'video',
        'path': str(path),
        'size': metadata['size'],
        'requested_duration': requested_duration,
        'duration': actual,
        'video_duration': actual,
        'container_duration': metadata.get('container_duration', metadata['duration']),
        'duration_delta': actual - requested_duration,
        'duration_tolerance': tolerance,
        'duration_policy': 'minimum',
        'minimum_duration': minimum,
        'maximum_expected_duration': maximum,
        'maximum_keyframe_overrun': _recording_max_keyframe_interval_seconds(config),
        'video_sample_count': metadata.get('video_sample_count'),
        'sync_sample_count': metadata.get('sync_sample_count'),
        'first_video_sample_sync': metadata.get('first_video_sample_sync'),
        'all_video_samples_sync': metadata.get('all_video_samples_sync'),
        'video_keyframe_window_samples': metadata.get(
            'video_keyframe_window_samples'
        ),
        'maximum_video_keyframe_window_duration': metadata.get(
            'maximum_video_keyframe_window_duration'
        ),
        'resolution': config['resolution'],
        'dimensions': f"{config['width']}x{config['height']}",
        'fps': config['fps'],
        'bitrate': config['bitrate'],
        'bitrate_mbps': config['bitrate_mbps'],
        'container': metadata['container'],
        'codec': metadata['codec'],
        'tracks': metadata['tracks'],
    }
# ---------- attach helpers --------------------------------------------------

def _object_call(base: str, object_path: str, function_name: str,
                 parameters: dict | None = None, *, timeout: float = 10.0):
    return _put_json(base, '/remote/object/call', {
        'ObjectPath':          object_path,
        'FunctionName':        function_name,
        'Parameters':          parameters or {},
        'GenerateTransaction': False,
    }, timeout=timeout)


def _return_value(resp):
    if isinstance(resp, dict):
        if 'ReturnValue' in resp:
            return resp['ReturnValue']
        if len(resp) == 1:
            return next(iter(resp.values()))
    return resp


def _normalize_tokens(text: str | None) -> list[str]:
    if not text:
        return []
    return [t for t in re.split(r'[^a-z0-9]+', text.lower()) if len(t) >= 2]


def _compact(text: str | None) -> str:
    return ''.join(_normalize_tokens(text))


def _strip_quotes(text: str) -> str:
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        return text[1:-1]
    return text


def _tokenize_command_line(command_line: str) -> list[str]:
    try:
        return [_strip_quotes(t) for t in shlex.split(command_line, posix=False)]
    except ValueError:
        return [_strip_quotes(t) for t in re.findall(r'"[^"]+"|\S+', command_line)]


def _extract_project_from_command_line(command_line: str) -> str | None:
    m = re.search(r'"([^"]+\.uproject)"|(\S+\.uproject)', command_line, re.IGNORECASE)
    if not m:
        return None
    return _strip_quotes(m.group(1) or m.group(2))


def _extract_map_from_command_line(command_line: str) -> str | None:
    for token in _tokenize_command_line(command_line):
        if token.startswith('/Game/'):
            return token
    m = re.search(r'(?<!\S)(/Game/[^\s"]+)', command_line)
    return m.group(1) if m else None


def _extract_rc_port_from_command_line(command_line: str) -> int | None:
    m = re.search(r'RemoteControlHttpServerPort=(\d+)', command_line, re.IGNORECASE)
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def _extract_launch_cvars(command_line: str) -> dict[str, str]:
    cvars: dict[str, str] = {}
    cvar_name = r'[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)+'
    for m in re.finditer(rf'(?<!\S)-({cvar_name})=("[^"]*"|[^\s]+)', command_line):
        cvars[m.group(1)] = _strip_quotes(m.group(2))

    for m in re.finditer(r'-ExecCmds=(?:"([^"]*)"|\'([^\']*)\'|([^\s]+))',
                         command_line, re.IGNORECASE):
        exec_cmds = m.group(1) or m.group(2) or m.group(3) or ''
        for cmd in re.split(r'[,;]', exec_cmds):
            cmd = cmd.strip()
            eq = re.match(rf'^({cvar_name})=([^\s]+)', cmd)
            if eq:
                cvars[eq.group(1)] = _strip_quotes(eq.group(2))
                continue
            ws = re.match(rf'^({cvar_name})\s+([^\s]+)', cmd)
            if ws:
                cvars[ws.group(1)] = _strip_quotes(ws.group(2))
    return cvars


# Shells and interpreters that carry an Unreal command line in their own command
# line without being Unreal. bash.exe is Git for Windows' native Bash, not WSL:
# a live `bash.exe -lc "UnrealEditor.exe Example.uproject"` wrapper matches the
# .uproject filter alongside the editor it launched, so attach would see two
# plausible processes instead of one.
_HOST_PROCESS_NAMES = ('python.exe', 'python3.exe', 'pythonw.exe', 'powershell.exe',
                       'pwsh.exe', 'cmd.exe', 'conhost.exe', 'bash.exe')


class ProcessInspectionError(RuntimeError):
    """Windows did not say whether a process exists; never read this as exit."""


def _list_unreal_processes() -> list[dict]:
    """Unreal-like processes, including ones whose command line is unreadable here.

    A failed process query raises rather than returning an empty list. Records
    carry IdentityReadable=False when Windows lists an Unreal*.exe process but
    withholds its command line, as it does for sandboxed or lower-privilege
    callers.
    """
    host_processes = ', '.join(f"'{name}'" for name in _HOST_PROCESS_NAMES)
    ps_script = f"""
$ErrorActionPreference = 'SilentlyContinue'
$hostProcesses = @({host_processes})
$procs = Get-CimInstance Win32_Process -ErrorAction Stop |
    Where-Object {{
        $_.Name -notin $hostProcesses -and (
            $_.Name -like 'Unreal*.exe' -or
            $_.CommandLine -like '*.uproject*' -or
            $_.CommandLine -like '*-RCWebControlEnable*'
        )
    }} |
    ForEach-Object {{
        $gp = Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue
        [PSCustomObject]@{{
            Pid = [int]$_.ProcessId
            Name = [string]$_.Name
            ExecutablePath = [string]$_.ExecutablePath
            CommandLine = [string]$_.CommandLine
            CreationDate = [string]$_.CreationDate
            WindowTitle = if ($gp) {{ [string]$gp.MainWindowTitle }} else {{ '' }}
            IdentityReadable = [bool]$_.CommandLine
        }}
    }}
@($procs) | ConvertTo-Json -Compress
"""
    proc = _run_powershell(ps_script, timeout=10.0)
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout or 'process enumeration failed').strip())
    text = (proc.stdout or '').strip()
    if not text:
        return []
    data = json.loads(text)
    if isinstance(data, dict):
        data = [data]
    return data if isinstance(data, list) else []


def _enumerate_unreal_processes() -> list[dict]:
    return [p for p in _list_unreal_processes() if p.get('IdentityReadable', True)]


def _runtime_dir_for_process(process: dict) -> Path:
    executable = process.get('ExecutablePath')
    project_arg = _extract_project_from_command_line(process.get('CommandLine') or '')
    project = Path(project_arg) if project_arg else None
    if project is not None and project.is_absolute():
        return uelib.runtime_dir(project, None)
    engine_root = uelib.infer_engine_root(executable) if executable else None
    if project is not None:
        if not engine_root or not (engine_root / project).is_file():
            raise uelib.ResolutionError(f'could not resolve the running project: {project}')
        project = engine_root / project
    return uelib.runtime_dir(project, engine_root)


def _runtime_dir_for_session(session: dict) -> Path:
    return uelib.runtime_dir(session.get('project'), session.get('engine_root'))


def _read_session_file(path: Path) -> dict:
    if path.suffix.casefold() != '.json' or not re.fullmatch(r'[0-9a-f]{32}', path.stem):
        raise uelib.ResolutionError(f'invalid session file name: {path}')
    record = uelib.read_session(path)
    expected = uelib.session_file(_runtime_dir_for_session(record), path.stem)
    if path.resolve() != expected.resolve():
        raise uelib.ResolutionError(f'session file is outside its project or engine runtime directory: {path}')
    return record


def _read_session(reference: str) -> dict:
    """Find a live session by marker or open its reported record path."""
    path = Path(reference)
    if path.is_absolute():
        return _read_session_file(path)

    if not re.fullmatch(r'[0-9a-f]{32}', reference):
        raise uelib.ResolutionError('--session requires a session ID or the absolute session file path')

    marker = f'-ue-run-session={reference}'
    processes = _list_unreal_processes()
    for process in processes:
        if marker in _tokenize_command_line(process.get('CommandLine') or ''):
            record = _read_session_file(uelib.session_file(_runtime_dir_for_process(process), reference))
            if record.get('pid') != process.get('Pid'):
                raise uelib.ResolutionError(f'process identity does not match the record for session {reference}')
            return record

    raise uelib.ResolutionError(
        f'could not discover live session {reference}. Pass the absolute session_file path '
        'reported by launch if Unreal has exited or its command line is unreadable.'
    )


def _inspect_windows_process(pid: int) -> dict | None:
    """Return one process's identity fields, or None when Windows reports no such PID.

    Fields are empty when the process exists but this caller may not read them.
    Raises ProcessInspectionError when Windows cannot be asked at all.
    """
    pid = int(pid)
    ps_script = f"""
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$process = Get-CimInstance Win32_Process -Filter "ProcessId = {pid}"
if (-not $process) {{
    # CIM can omit a process this caller may not query. Only the process list
    # reporting the PID unknown proves that it is gone.
    try {{ $listed = Get-Process -Id {pid} -ErrorAction Stop }}
    catch {{
        if ($_.FullyQualifiedErrorId -like 'NoProcessFoundForGivenId*') {{ Write-Output 'absent'; exit 0 }}
        throw
    }}
    @{{ Pid = {pid}; Name = [string]$listed.ProcessName + '.exe' }} | ConvertTo-Json -Compress
    exit 0
}}
[PSCustomObject]@{{
    Pid = [int]$process.ProcessId
    Name = [string]$process.Name
    ExecutablePath = [string]$process.ExecutablePath
    CommandLine = [string]$process.CommandLine
    CreationDate = if ($process.CreationDate) {{ $process.CreationDate.ToUniversalTime().ToString('o') }} else {{ '' }}
}} | ConvertTo-Json -Compress
"""
    try:
        completed = _run_powershell(ps_script, timeout=10.0)
    except (subprocess.SubprocessError, OSError) as error:
        raise ProcessInspectionError(f'process query failed: {error}') from error
    text = (completed.stdout or '').strip()
    if completed.returncode != 0:
        raise ProcessInspectionError((completed.stderr or text or 'process query failed').strip())
    if text == 'absent':
        return None
    try:
        record = json.loads(text)
    except json.JSONDecodeError as error:
        raise ProcessInspectionError(f'process query returned no record: {text!r}') from error
    if not isinstance(record, dict):
        raise ProcessInspectionError(f'process query returned no record: {text!r}')
    return record


def _listening_pid(port: int) -> int | None:
    """Best-effort owner of a loopback listener; None when Windows will not say."""
    ps_script = f"""
$ErrorActionPreference = 'SilentlyContinue'
Get-NetTCPConnection -LocalPort {int(port)} -State Listen |
    Select-Object -First 1 -ExpandProperty OwningProcess
"""
    try:
        completed = _run_powershell(ps_script, timeout=10.0)
    except (subprocess.SubprocessError, OSError):
        return None
    text = (completed.stdout or '').strip()
    return int(text) if completed.returncode == 0 and text.isdigit() else None


def _call_get_current_level_name(base: str) -> str | None:
    resp = _object_call(base, '/Script/Engine.Default__GameplayStatics',
                        'GetCurrentLevelName',
                        {'WorldContextObject': WORLD_CTX,
                         'bRemovePrefixString': True})
    value = _return_value(resp)
    return str(value) if value is not None else None


def _call_get_command_line(base: str) -> str | None:
    resp = _object_call(base, '/Script/Engine.Default__KismetSystemLibrary',
                        'GetCommandLine')
    value = _return_value(resp)
    return str(value) if value is not None else None


def _call_get_cvar_string(base: str, name: str) -> str | None:
    resp = _object_call(base, '/Script/Engine.Default__KismetSystemLibrary',
                        'GetConsoleVariableStringValue',
                        {'VariableName': name})
    value = _return_value(resp)
    return str(value) if value is not None else None


def _probe_attach_remote(rc_host: str, rc_port: int, wait_s: int) -> tuple[bool, str | None, str | None]:
    rc_host = resolve_rc_host(rc_host)
    base = f'http://{rc_host}:{rc_port}'
    deadline = time.monotonic() + wait_s
    if not wait_remote_control_live(base, deadline):
        return False, None, None
    current_map = None
    command_line = None
    try:
        current_map = _call_get_current_level_name(base)
    except requests.RequestException:
        pass
    try:
        command_line = _call_get_command_line(base)
    except requests.RequestException:
        pass
    return True, current_map, command_line


def _resolve_map_path(project: str | None, requested_map: str | None,
                      current_level: str | None) -> str | None:
    if requested_map and requested_map.startswith('/Game/'):
        return requested_map
    if not project or not current_level:
        return requested_map if requested_map and requested_map.startswith('/Game/') else None

    project_native = Path(project)
    content_dir = project_native.parent / 'Content'
    if not content_dir.is_dir():
        return None

    want = _compact(Path(current_level).stem)
    if requested_map:
        want = _compact(requested_map)
    matches = []
    for umap in content_dir.rglob('*.umap'):
        stem = _compact(umap.stem)
        if stem == want or (want and want in stem):
            rel = umap.relative_to(content_dir).with_suffix('')
            matches.append('/Game/' + '/'.join(rel.parts))
    return matches[0] if len(matches) == 1 else None


def _candidate_text(candidate: dict) -> str:
    return ' '.join(str(candidate.get(k) or '') for k in (
        'Name', 'ExecutablePath', 'CommandLine', 'WindowTitle',
        'project', 'map_arg', 'current_map',
    ))


def _score_candidate(candidate: dict, hints: list[str],
                     project_hint: str | None, map_hint: str | None) -> int:
    score = 0
    text = _candidate_text(candidate).lower()
    text_compact = _compact(text)

    if project_hint:
        project_compact = _compact(project_hint)
        cand_project = _compact(candidate.get('project'))
        if cand_project and cand_project == project_compact:
            score += 12
        elif project_compact and project_compact in text_compact:
            score += 8

    if map_hint:
        map_compact = _compact(map_hint)
        cand_map = _compact(candidate.get('map_arg') or candidate.get('current_map'))
        if cand_map and cand_map == map_compact:
            score += 12
        elif map_compact and map_compact in text_compact:
            score += 8

    for hint in hints:
        hint_tokens = _normalize_tokens(hint)
        hint_compact = _compact(hint)
        if hint_compact and hint_compact in text_compact:
            score += 5
        score += min(8, sum(1 for t in hint_tokens if t in text))

    cmd = str(candidate.get('CommandLine') or '').lower()
    if '-game' in cmd or '-client' in cmd:
        score += 1
    if candidate.get('remote_live'):
        score += 1
    return score


def _candidate_summary(candidate: dict) -> str:
    return (f'pid={candidate.get("Pid")} score={candidate.get("score", 0)} '
            f'live={"yes" if candidate.get("remote_live") else "no"} '
            f'project="{candidate.get("project") or ""}" '
            f'map="{candidate.get("map_arg") or candidate.get("current_map") or ""}" '
            f'window="{candidate.get("WindowTitle") or ""}" '
            f'exe="{candidate.get("ExecutablePath") or candidate.get("Name") or ""}"')


def cmd_attach(a) -> int:
    if a.session:
        try:
            session = _read_session(a.session)
            candidate, detail, _ = _session_process_state(session)
            if not candidate:
                raise RuntimeError(detail)
            if a.pid and a.pid != session['pid']:
                raise uelib.ResolutionError('--pid conflicts with --session')
            if a.rc_port not in (None, session['rc_port']):
                raise uelib.ResolutionError('--rc-port conflicts with the managed session')
            a.pid, a.rc_port = session['pid'], session['rc_port']
        except Exception as error:
            return _context_failure(a, error, ['inspect'])
    try:
        processes = _list_unreal_processes()
    except Exception as e:
        return _emit_failure(a, e, status='process-list')

    if a.pid is not None:
        processes = [p for p in processes if int(p.get('Pid') or -1) == a.pid]
    candidates = [p for p in processes if p.get('IdentityReadable', True)]
    if processes and not candidates:
        # Listed but withheld: these may be the very process being sought.
        return _emit_failure(
            a, 'Unreal processes are running, but their command lines are unreadable '
               'from this environment', status='process-list',
            unreadable_processes=[{'pid': p.get('Pid'), 'name': p.get('Name'),
                                   'creation_date': p.get('CreationDate')} for p in processes],
        )

    if a.pid is not None:
        if not candidates:
            return _emit_failure(
                a, f'no Unreal process with pid={a.pid}', status='invalid',
                exit_code=uelib.EXIT_INVALID,
            )

    hints = a.hint or []
    project_hint = a.project if a.project else None
    map_hint = a.map

    for c in candidates:
        cmd = str(c.get('CommandLine') or '')
        c['project'] = _extract_project_from_command_line(cmd)
        c['map_arg'] = _extract_map_from_command_line(cmd)
        c['rc_port'] = a.rc_port or _extract_rc_port_from_command_line(cmd) or 30010
        if a.pid is not None or '-rcwebcontrolenable' in cmd.lower() or len(candidates) <= 4:
            live, current_map, rc_command_line = _probe_attach_remote(
                a.rc_host, int(c['rc_port']), min(a.wait, 2))
            c['remote_live'] = live
            c['current_map'] = current_map
            c['rc_command_line'] = rc_command_line
        else:
            c['remote_live'] = False
            c['current_map'] = None
            c['rc_command_line'] = None
        c['score'] = _score_candidate(c, hints, project_hint, map_hint)

    if not candidates:
        return _emit_failure(
            a, 'no running Unreal client/editor processes found', status='invalid',
            exit_code=uelib.EXIT_INVALID,
        )

    candidates.sort(key=lambda c: (int(c.get('score') or 0), str(c.get('CreationDate') or '')),
                    reverse=True)

    selected = None
    if a.pid is not None or len(candidates) == 1:
        selected = candidates[0]
    else:
        best = int(candidates[0].get('score') or 0)
        second = int(candidates[1].get('score') or 0)
        if best >= 5 and best >= second + 3:
            selected = candidates[0]

    if selected is None:
        return _emit_failure(
            a, 'multiple plausible Unreal processes; rerun with --pid',
            status='needs-choice', exit_code=uelib.EXIT_NEEDS_CHOICE,
            candidates=[_candidate_summary(c) for c in candidates[:8]],
        )

    cmd = str(selected.get('CommandLine') or '')
    project = project_hint or selected.get('project')
    rc_port = int(selected.get('rc_port') or 30010)
    rc_host = resolve_rc_host(a.rc_host)
    base = f'http://{rc_host}:{rc_port}'
    deadline = time.monotonic() + a.wait

    remote_live = bool(selected.get('remote_live'))
    current_map = selected.get('current_map')
    rc_command_line = selected.get('rc_command_line')
    if not remote_live and wait_remote_control_live(base, deadline):
        remote_live = True
        try:
            current_map = _call_get_current_level_name(base)
        except requests.RequestException:
            current_map = None
        try:
            rc_command_line = _call_get_command_line(base)
        except requests.RequestException:
            rc_command_line = None

    if remote_live and rc_command_line and not uecontext.identity_matches(sys.modules[__name__], selected, rc_command_line):
        remote_live = False
        current_map = None
        rc_command_line = None

    launch_cvars = _extract_launch_cvars(cmd)
    map_path = _resolve_map_path(project, map_hint or selected.get('map_arg'), current_map)

    attach_result = {
        'pid': selected.get('Pid'),
        'executable': selected.get('ExecutablePath') or selected.get('Name') or '',
        'window': selected.get('WindowTitle') or '',
        'project': project,
        'commandline': cmd,
        'ue_commandline': rc_command_line,
        'remote_control': {'available': remote_live, 'host': rc_host, 'port': rc_port},
        'map': {'name': current_map, 'path': map_path},
    }
    if not a.json:
        print(f'attached: pid={selected.get("Pid")} '
              f'exe="{attach_result["executable"]}" window="{attach_result["window"]}"')
        if project:
            print(f'project: {project}')
        print(f'commandline: {cmd}')
        if rc_command_line and rc_command_line != cmd:
            print(f'ue-commandline: {rc_command_line}')
        if current_map or map_path:
            print(f'map: name={current_map or ""} path={map_path or ""}')
        else:
            print('map: unavailable reason="RemoteControl unavailable or map path could not be resolved"')

    if remote_live and rc_command_line:
        try:
            client = uecontext.Client(sys.modules[__name__], base,
                                      uecontext.process_mode(sys.modules[__name__], rc_command_line,
                                                             selected.get('ExecutablePath') or ''),
                                      pid=selected['Pid'])
            target = _selected_context(client, a)
            attach_result['context'] = target
            attach_result['map'] = {'name': target['map'].split('/')[-1], 'path': target['map']}
            attach_result['view'] = client.view(target)
            client.ensure_target(target)
            if not a.json: print(f"viewpos: {attach_result['view']} context={target}")
        except uelib.ResolutionError as error:
            return _context_failure(a, error, ['inspect'])
        except Exception as error:
            attach_result['view_error'] = str(error)
    else:
        attach_result['view_error'] = 'RemoteControl identity or endpoint unavailable'

    if launch_cvars:
        cvar_text = ' '.join(f'{k}={v}' for k, v in launch_cvars.items())
        attach_result['launch_cvars'] = launch_cvars
        if not a.json: print(f'launch-cvars: {cvar_text}')
        if remote_live:
            live_values = {}
            for name in launch_cvars:
                try:
                    live_values[name] = _call_get_cvar_string(base, name)
                except requests.RequestException:
                    pass
            if live_values:
                live_text = ' '.join(f'{k}={v}' for k, v in live_values.items())
                attach_result['live_cvars'] = live_values
                if not a.json: print(f'live-cvars: {live_text}')
    else:
        attach_result['launch_cvars'] = {}
        if not a.json: print('launch-cvars: none')

    if a.json:
        uelib.print_json(uelib.result('ok', ok=True, attach=attach_result))

    return 0


def _angle_delta(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _verify_actor_transform(base: str, actor: str, expected_location: tuple[float, float, float],
                            expected_rotation: tuple[float, float, float],
                            timeout_s: float = 5.0) -> tuple[bool, str]:
    deadline = time.monotonic() + timeout_s
    last = ''
    while time.monotonic() < deadline:
        try:
            loc_resp = _object_call(base, actor, 'K2_GetActorLocation')
            rot_resp = _object_call(base, actor, 'K2_GetActorRotation')
            loc = _return_value(loc_resp) or {}
            rot = _return_value(rot_resp) or {}
            loc_error = max(abs(float(loc.get(axis, math.inf)) - value)
                            for axis, value in zip(('X', 'Y', 'Z'), expected_location))
            rot_error = max(_angle_delta(float(rot.get(axis, math.inf)), value)
                            for axis, value in zip(('Pitch', 'Yaw', 'Roll'), expected_rotation))
            last = f'location-error={loc_error:.3f} rotation-error={rot_error:.3f}'
            if loc_error <= 1.0 and rot_error <= 0.5:
                return True, last
        except (requests.RequestException, TypeError, ValueError) as e:
            last = str(e)
        time.sleep(0.1)
    return False, last or 'transform did not converge'


def _verify_live_pov(base: str, level: str, expected_target: str,
                     expected_rotation: tuple[float, float, float],
                     timeout_s: float = 5.0, *, world_ctx: str | None = None) -> tuple[bool, str]:
    deadline = time.monotonic() + timeout_s
    last = ''
    while time.monotonic() < deadline:
        try:
            view = get_view_target(base, level, world_ctx=world_ctx)
            target = _object_path(view.get('Target'), 'view target')
            location = view['POV']['Location']
            rotation = view['POV']['Rotation']
            finite_location = all(math.isfinite(float(location.get(axis, math.nan)))
                                  for axis in ('X', 'Y', 'Z'))
            rotation_error = max(
                _angle_delta(float(rotation.get(axis, math.inf)), value)
                for axis, value in zip(('Pitch', 'Yaw', 'Roll'), expected_rotation)
            )
            target_matches = target.casefold() == expected_target.casefold()
            last = (f'target-match={target_matches} finite-location={finite_location} '
                    f'rotation-error={rotation_error:.3f}')
            if target_matches and finite_location and rotation_error <= 0.5:
                return True, last
        except (requests.RequestException, KeyError, TypeError, ValueError, RuntimeError) as e:
            last = str(e)
        time.sleep(0.1)
    return False, last or 'live POV did not converge'


def apply_camera_direct(base: str, map_path: str, x: float, y: float, z: float,
                        pitch: float, yaw: float, roll: float,
                        take_camera_control: bool = True, *, world_ctx: str | None = None) -> tuple[bool, str, str]:
    """Direct-object 6DOF camera placement (move-camera Path B), returning
    (ok, step, detail). On success step and detail are empty.

    Halts sequencers BEFORE reading ViewTarget — while a Sequencer drives a
    CineCameraActor, that's the camera manager's view target; teleporting it
    would either get reset on the next tick or move the wrong actor."""
    level = resolve_level(map_path)
    if take_camera_control:
        try:
            stop_level_sequences(base, level, world_ctx=world_ctx)
        except _SequenceControlSettingsDenied as error:
            return False, 'sequence-control', str(error)
    try:
        cam_actor = get_view_target_actor(base, level, world_ctx=world_ctx)
        controller = get_player_controller(base, world_ctx=world_ctx)
        if cam_actor == controller:
            if not take_camera_control:
                return False, 'view-target', 'player view has no camera actor; use --take-camera-control to restore the controlled pawn'
            pawn = uecontext.optional_path(sys.modules[__name__], _return_value(
                _object_call(base, controller, 'K2_GetPawn')))
            if not pawn:
                return False, 'view-target', 'the selected player has no controlled pawn to receive camera control'
            _object_call(base, controller, 'SetViewTargetWithBlend',
                         {'NewViewTarget': pawn, 'BlendTime': 0.0})
            cam_actor = get_view_target_actor(base, level, world_ctx=world_ctx)
            if cam_actor != pawn:
                return False, 'view-target', 'the selected player did not restore its controlled pawn as the view target'
    except requests.RequestException as e:
        return False, 'view-target', str(e)
    try:
        _put_json(base, '/remote/object/call', {
            'ObjectPath':          cam_actor,
            'FunctionName':        'K2_SetActorLocation',
            'Parameters':          {
                'NewLocation': {'X': x, 'Y': y, 'Z': z},
                'bSweep':      False,
                'bTeleport':   True,
            },
            'GenerateTransaction': False,
        })
        _put_json(base, '/remote/object/call', {
            'ObjectPath':          cam_actor,
            'FunctionName':        'K2_SetActorRotation',
            'Parameters':          {
                'NewRotation':      {'Pitch': pitch, 'Yaw': yaw, 'Roll': roll},
                'bTeleportPhysics': True,
            },
            'GenerateTransaction': False,
        })
    except requests.RequestException as e:
        return False, 'teleport', str(e)
    try:
        set_pawn_control_rotation(base, cam_actor, pitch, yaw, roll)
    except requests.RequestException as e:
        return False, 'control-rotation', str(e)
    verified, detail = _verify_actor_transform(
        base, cam_actor, (x, y, z), (pitch, yaw, roll)
    )
    if not verified:
        return False, 'verify-transform', detail
    verified, detail = _verify_live_pov(
        base, level, cam_actor, (pitch, yaw, roll), world_ctx=world_ctx
    )
    if not verified:
        return False, 'verify-pov', detail
    return True, '', ''


# ---------- launch ----------------------------------------------------------

CRASH_MODE_ARGS = {
    'normal': [],
    'monitored-no-dialog': ['-unattended', '-nocrashreports'],
    'immediate': ['-unattended', '-nocrashreports', '-noexceptionhandler'],
}


def _crash_mode_args(crash_mode: str) -> list[str]:
    return list(CRASH_MODE_ARGS.get(crash_mode, CRASH_MODE_ARGS['monitored-no-dialog']))


def build_launch_args(mode: str, project: str | None, map_path: str | None,
                      resx: int, resy: int, window: str,
                      bugitgo: str | None, gpu_vendor: str,
                      headless: bool = False,
                      crash_mode: str = 'monitored-no-dialog',
                      graphics_adapter: int | None = None) -> list[str]:
    args: list[str] = []
    if project:
        args.append(project)
    if map_path and project and mode == 'editor':
        args.append(map_path)
    if mode == 'game':
        args.append('-game')
    if map_path and project and mode == 'game':
        args.append(map_path)
    args += [f'-ResX={resx}', f'-ResY={resy}', f'-{window}']
    args += _crash_mode_args(crash_mode)
    # -RenderOffScreen removes the focusable window so a user click can't steal
    # input and move the camera between a move-camera and a screenshot. The game
    # viewport still renders and HighResShot still captures, so it is screenshot-
    # safe — but ONLY in game mode. A headless editor has no realtime level
    # viewport to read back (HighResShot no-ops offscreen), so it is gated here.
    if headless and mode == 'game':
        args.append('-RenderOffScreen')
    if mode == 'game':
        args.append('-RCWebControlEnable')
    if gpu_vendor == 'nvidia':
        args.append('-preferNvidia')
    elif gpu_vendor == 'amd':
        args.append('-preferAMD')
    elif gpu_vendor == 'intel':
        args.append('-preferIntel')
    if graphics_adapter is not None:
        args.append(f'-graphicsadapter={graphics_adapter}')
    return args


def _windows_process_exists(pid: int) -> bool:
    """False only when Windows positively reports that no such process exists."""
    try:
        return _inspect_windows_process(pid) is not None
    except ProcessInspectionError:
        return True


def _candidate_log_dirs(project: str | None, exe_path: str | None) -> list[Path]:
    dirs: list[Path] = []
    if project:
        project_native = Path(project)
        dirs.append(project_native.parent / 'Saved' / 'Logs')
    if exe_path:
        exe_native = Path(exe_path)
        # Engine/Binaries/Win64/UnrealEditor.exe -> Engine/Saved/Logs.
        try:
            engine_dir = exe_native.parents[2]
            dirs.append(engine_dir / 'Saved' / 'Logs')
        except IndexError:
            pass
    unique: list[Path] = []
    seen = set()
    for d in dirs:
        key = str(d).lower()
        if key not in seen:
            unique.append(d)
            seen.add(key)
    return unique


def _newest_log_file(project: str | None, exe_path: str | None,
                     since: float) -> Path | None:
    candidates: list[Path] = []
    for log_dir in _candidate_log_dirs(project, exe_path):
        if not log_dir.is_dir():
            continue
        candidates.extend(
            p for p in log_dir.glob('*.log')
            if p.is_file() and p.stat().st_mtime >= since - 2.0
        )
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _print_log_tail(log_path: Path, max_lines: int = 40) -> None:
    try:
        lines = log_path.read_text(encoding='utf-8', errors='replace').splitlines()
    except OSError as e:
        print(f'log: {log_path}')
        print(f'log-tail: unavailable reason="{e}"')
        return

    interesting = [line for line in lines
                   if re.search(r'\b(Fatal|Error|ensure|assert|Assertion failed)\b',
                                line, re.IGNORECASE)]
    tail = interesting[-max_lines:]
    if len(tail) < max_lines:
        needed = max_lines - len(tail)
        tail = lines[-needed:] + tail

    print(f'log: {log_path}')
    print('log-tail:')
    for line in tail[-max_lines:]:
        print(f'  {line}')


def _monitor_early_exit(proc: subprocess.Popen, project: str | None,
                        exe_path: str | None, started_at: float,
                        seconds: int, quiet: bool = False) -> int:
    if seconds <= 0:
        return 0

    deadline = time.monotonic() + seconds
    exit_code: int | None = None
    while time.monotonic() < deadline:
        exit_code = proc.poll()
        if exit_code is not None:
            break
        time.sleep(0.25)

    if exit_code is None:
        if not quiet:
            print(f'monitor: survived={seconds}s')
        return 0

    if not quiet:
        print(f'exited: code={exit_code}')
    log_path = _newest_log_file(project, exe_path, started_at)
    if log_path and not quiet:
        _print_log_tail(log_path)
    elif not quiet:
        searched = ', '.join(str(p) for p in _candidate_log_dirs(project, exe_path))
        print(f'log: unavailable searched="{searched}"')
    return exit_code if exit_code != 0 else 1


def _emit_failure(a, error: Exception | str, *, status: str = 'failed',
                  exit_code: int = 1, candidates: list[str] | None = None,
                  remediation: dict | None = None, **values) -> int:
    payload = uelib.result(status, ok=False, error=str(error), **values)
    if isinstance(error, uelib.ResolutionError):
        payload.update(error.details)
    if candidates:
        payload['candidates'] = candidates
    if remediation:
        payload['remediation'] = remediation
    if getattr(a, 'json', False):
        uelib.print_json(payload)
    else:
        print(f'failed: step={status} body="{error}"')
        for candidate in candidates or []:
            print(f'candidate: {candidate}')
    return exit_code


def _camera_sequence_policy(a, camera: tuple[float, ...] | None = None) -> str:
    """Resolve the launch-local camera policy without changing public helpers."""
    camera = uelib.validate_camera(camera if camera is not None else getattr(a, 'camera', None))
    if camera is None:
        return 'not-applicable'
    if getattr(a, 'take_camera_control', False):
        return 'eager'
    if getattr(a, 'preserve_sequences', False):
        return 'preserve'
    return 'auto'


def _camera_failure_remediation(step: str, detail: str) -> dict | None:
    if step == 'view-target':
        return _rc_capability_remediation(detail, ['inspect'])
    if step in ('teleport', 'control-rotation'):
        return _rc_capability_remediation(detail, ['camera'])
    if step == 'sequence-control':
        return _rc_capability_remediation(detail, ['camera', 'sequence'])
    return None


def _apply_launch_camera(base: str, spec: dict) -> tuple[bool, dict, str, str]:
    """Apply a game launch camera with the resolved one-shot policy."""
    x, y, z, pitch, yaw, roll = spec['camera']
    policy = spec['camera_sequence_policy']
    fallback_attempted = False
    initial_failure: dict | None = None
    ok, step, detail = apply_camera_direct(
        base, spec['map'], x, y, z, pitch, yaw, roll, policy == 'eager'
    )
    if (not ok and policy == 'auto' and step in ('verify-transform', 'verify-pov')):
        fallback_attempted = True
        initial_failure = {'step': step, 'detail': detail}
        ok, step, detail = apply_camera_direct(
            base, spec['map'], x, y, z, pitch, yaw, roll, True
        )
    action = {
        'type': 'camera',
        'status': 'verified' if ok else 'failed',
        'sequence_policy': policy,
        'fallback_attempted': fallback_attempted,
    }
    if initial_failure:
        action['initial_failure'] = initial_failure
    return ok, action, step, detail


def _resolve_launch(a, extra_capabilities: set[str] | None = None) -> dict:
    if getattr(a, 'headless', False) and getattr(a, 'visible', False):
        raise uelib.ResolutionError('--headless and --visible are mutually exclusive')
    if getattr(a, 'gpu_vendor', None) and getattr(a, 'graphics_adapter', None) is not None:
        raise uelib.ResolutionError('--gpu-vendor and --graphics-adapter are mutually exclusive')
    uelib.validate_nonnegative(a.monitor_seconds, 'monitor seconds')
    uelib.validate_nonnegative(a.lock_wait, 'lock wait')
    executable, engine_root = uelib.resolve_executable(
        getattr(a, 'exe', None), getattr(a, 'engine_root', None),
        getattr(a, 'configuration', 'development'),
    )
    project_path = uelib.resolve_project(
        getattr(a, 'project', None), getattr(a, 'project_query', None),
        getattr(a, 'search_root', []) or [], engine_root,
    )
    if a.mode == 'game' and project_path is None:
        raise uelib.ResolutionError('game mode requires a project')
    map_path = uelib.resolve_map(
        project_path, getattr(a, 'map', None), getattr(a, 'map_query', None),
        mode=a.mode, project_query=getattr(a, 'project_query', None),
    )
    resolution = getattr(a, 'resolution', None)
    width, height = uelib.parse_resolution(resolution, (a.resx, a.resy))
    camera = uelib.validate_camera(getattr(a, 'camera', None))
    if getattr(a, 'bugitgo', None) and camera:
        raise uelib.ResolutionError('--bugitgo and --camera are mutually exclusive')
    if getattr(a, 'take_camera_control', False) and getattr(a, 'preserve_sequences', False):
        raise uelib.ResolutionError('--take-camera-control and --preserve-sequences are mutually exclusive')
    if getattr(a, 'preserve_sequences', False) and (camera is None):
        raise uelib.ResolutionError('--preserve-sequences requires --camera')
    bugitgo = getattr(a, 'bugitgo', None)
    if bugitgo:
        if a.mode != 'editor':
            raise uelib.ResolutionError('--bugitgo requires --mode editor; use --camera for game mode')
        camera = uelib.validate_camera(shlex.split(bugitgo))

    if a.visible:
        headless = False
    elif a.headless:
        headless = True
    else:
        headless = a.mode == 'game'
    warnings: list[str] = []
    if headless and a.mode == 'editor':
        warnings.append('headless editor is unsupported; launching visible')
        headless = False
    if a.lock_input and (a.mode != 'game' or not a.visible or not map_path):
        raise uelib.ResolutionError('--lock-input requires --mode game --visible and a resolved map')

    camera_sequence_policy = _camera_sequence_policy(a, camera)
    capabilities = set(extra_capabilities or ())
    capabilities.update(getattr(a, 'rc_capability', []) or [])
    if a.mode == 'editor' and project_path is None and (capabilities or camera):
        raise uelib.ResolutionError('projectless editor launch is a project browser; specify --project for camera or capabilities')
    # Capability/mode compatibility is enforced once, in
    # uelib.transient_remote_control_args, which every launch path reaches with
    # this same capability set.
    recording_config = (resolve_recording_config(a)
                        if 'recording' in capabilities else None)
    if recording_config and headless:
        # HighlightRecorder consumes Slate's present delegate. RenderOffScreen
        # uses the null application, while an occluded off-desktop swapchain can
        # stop presenting after its first frame. Keep recording windows visible
        # so the encoder receives a continuous backbuffer stream.
        warnings.append('recording requires a visible window for continuous backbuffer capture')
        headless = False
    plugin_names = []
    if a.mode == 'game' or project_path is not None:
        capabilities.add('inspect')
        # HighResShot is a baseline remote-control operation for every game
        # session. Video encoding remains separately gated by recording.
        capabilities.add('capture')
        if camera:
            capabilities.add('camera')
            if camera_sequence_policy in ('auto', 'eager'):
                capabilities.add('sequence')
        if a.lock_input:
            capabilities.add('input')
        plugin_names = list(uelib.EDITOR_PLUGINS) if a.mode == 'editor' else ['RemoteControl']
        if recording_config:
            plugin_names.append('HardwareEncoders')
        disabled_plugins = [name for name in plugin_names
                            if uelib.plugin_state(project_path, name) == 'disabled']
        if disabled_plugins:
            prepare_recording = ' --editor' if a.mode == 'editor' else (' --recording' if recording_config else '')
            raise uelib.ResolutionError(
                f'{", ".join(disabled_plugins)} explicitly disabled; run prepare '
                f'--project <path>{prepare_recording} --apply',
                status='needs-setup', exit_code=uelib.EXIT_NEEDS_SETUP,
            )

    project_launch = str(project_path) if project_path else None
    executable_launch = str(executable)
    session_id = uelib.make_session_id()
    runtime_dir = uelib.runtime_dir(project_path, engine_root)
    recording_log_path: Path | None = None
    arg_list = build_launch_args(
        a.mode, project_launch, map_path, width, height, a.window,
        bugitgo, (a.gpu_vendor or '').lower(), headless and not recording_config, a.crash_mode,
        getattr(a, 'graphics_adapter', None),
    )
    if plugin_names:
        arg_list.extend(uelib.transient_remote_control_args(
            capabilities, a.rc_port, a.rc_ws_port, editor=a.mode == 'editor',
        ))
    if recording_config:
        recording_log_path = runtime_dir / 'logs' / f'{session_id}.log'
        log_launch_path = str(recording_log_path)
        arg_list.extend([
            f"-GameplayMediaEncoder.ResY={recording_config['height']}",
            f"-GameplayMediaEncoder.FPS={recording_config['fps']}",
            f"-GameplayMediaEncoder.Bitrate={recording_config['bitrate']}",
            '-ini:Engine:[ConsoleVariables]:NVENC.KeyframeInterval=300',
            '-ini:Engine:[ConsoleVariables]:AMF.KeyframeInterval=300',
            f'-AbsLog={log_launch_path}',
        ])
    unsafe_prefixes = ('-enableplugins=', '-disableplugins=', '-rcwebcontrol',
                       '-ini:remotecontrol:', '-ini:engine:[httpserver.listeners]', '-ue-run-session=')
    for raw in getattr(a, 'launch_args', []) or []:
        raw_folded = raw.casefold()
        recording_unsafe = (
            '-gameplaymediaencoder.', '-nvenckeyframeinterval=', '-abslog=',
            '-amfkeyframeinterval=',
            '-ini:engine:[consolevariables]:nvenc.keyframeinterval=',
            '-ini:engine:[consolevariables]:amf.keyframeinterval=',
            '-log=', '-logfilename=', '-nolog',
        )
        recording_exec_conflict = (
            recording_config
            and raw_folded.startswith('-execcmds=')
            and any(name.casefold() in raw_folded for name in RECORDING_KEYFRAME_CVARS)
        )
        if (raw_folded.startswith(unsafe_prefixes)
                or (recording_config and raw_folded.startswith(recording_unsafe))
                or recording_exec_conflict):
            raise uelib.ResolutionError(f'raw launch argument conflicts with managed safety policy: {raw}')
    arg_list.extend(getattr(a, 'launch_args', []) or [])
    arg_list.append(f'-ue-run-session={session_id}')
    binary_validation = uelib.validate_launch_binaries(
        executable, engine_root, project_path, plugin_names,
        required_modules=('UnrealEd', 'LevelEditor', 'FunctionalTesting')
        if a.mode == 'editor' and project_path else (),
    )
    if binary_validation['status'] == 'not-applicable':
        warnings.append('binary compatibility check skipped: ' + binary_validation['reason'])
    return {
        'executable': executable,
        'executable_launch': executable_launch,
        'engine_root': engine_root,
        'project': project_path,
        'project_launch': project_launch,
        'map': map_path,
        'width': width,
        'height': height,
        'headless': headless,
        'camera': camera,
        'camera_sequence_policy': camera_sequence_policy,
        'capabilities': sorted(capabilities),
        'recording_config': recording_config,
        'recording_log_path': recording_log_path,
        'runtime_dir': runtime_dir,
        'binary_validation': binary_validation,
        'warnings': warnings,
        'session_id': session_id,
        'argv': arg_list,
    }


def _session_record(spec: dict, a, pid: int, proc: subprocess.Popen) -> dict:
    return {
        'session_schema_version': 2,
        'session_id': spec['session_id'],
        'pid': pid,
        'interop_pid': proc.pid if pid != proc.pid else None,
        'executable': str(spec['executable']),
        'engine_root': str(spec['engine_root']),
        'project': str(spec['project']) if spec['project'] else None,
        'map': spec['map'],
        'mode': a.mode,
        'headless': bool(spec['headless']),
        'rc_port': a.rc_port,
        'rc_ws_port': a.rc_ws_port,
        'rc_capabilities': sorted(spec['capabilities']),
        'recording_config': spec['recording_config'],
        'recording_log_path': (str(spec['recording_log_path'])
                               if spec['recording_log_path'] else None),
        'recording_state': {'active': False} if spec['recording_config'] else None,
        'camera_requested': spec['camera'] is not None,
        'take_camera_control': bool(getattr(a, 'take_camera_control', False)),
        'preserve_sequences': bool(getattr(a, 'preserve_sequences', False)),
        'camera_sequence_policy': spec['camera_sequence_policy'],
        'argv': [spec['executable_launch'], *spec['argv']],
    }


def _retained_camera_failure_payload(session: dict, session_file: Path,
                                     step: str, detail: str) -> dict:
    session_remediation = {
        'code': 'camera-placement-failed-session-alive',
        'message': 'Camera placement failed after RemoteControl became live; the verified game session remains available for inspection or stop.',
        'stop_args': ['stop', '--session', str(session_file)],
        'safe_to_auto_retry': False,
    }
    capability_remediation = _camera_failure_remediation(step, detail)
    if capability_remediation:
        remediation = {
            **capability_remediation,
            'camera_failure_code': session_remediation['code'],
            'stop_args': session_remediation['stop_args'],
        }
    else:
        remediation = session_remediation
    payload = uelib.result(
        'failed', ok=False, mode=session['mode'], error=detail, step=step,
        pid=session['pid'], port=session['rc_port'], process_retained=True,
        launch={
            'pid': session['pid'], 'session_id': session['session_id'],
            'session_file': str(session_file), 'port': session['rc_port'],
            'argv': session['argv'],
            'display': 'headless' if session['headless'] else 'visible',
        },
        rc_capabilities=session['rc_capabilities'], remediation=remediation,
    )
    return payload


def _launch_cleanup(spec: dict, a, pid: int, proc: subprocess.Popen,
                    started_at: float) -> dict:
    """Stop the process a failed launch started, and report what remains.

    Returns result fields. Cleanup is claimed only when exit is proven; a
    process that may still run is reported as retained, with its session
    recorded where possible so the emitted stop arguments can reach it.
    """
    session = _session_record(spec, a, pid, proc)
    try:
        exited, detail = _terminate_verified_session(session, True)
    except Exception as error:
        exited, detail = False, f'termination failed: {error}'
    if proc.pid == pid:
        # The Popen handle is the Unreal process itself: immune to PID reuse,
        # and usable where process queries are denied.
        if proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=15)
            except (OSError, subprocess.TimeoutExpired) as error:
                detail = f'{detail}; launch process handle: {error}'
        if proc.poll() is not None and not exited:
            detail = f'exit confirmed through the launch process handle ({detail})'
        exited = proc.poll() is not None
    values: dict = {'process_retained': not exited, 'cleanup_detail': detail}
    if exited:
        return values
    try:
        creation_date = (_inspect_windows_process(pid) or {}).get('CreationDate') or None
    except ProcessInspectionError:
        creation_date = None
    retained = {
        'pid': pid, 'session_id': session['session_id'], 'creation_date': creation_date,
        'launched_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(started_at)),
    }
    values['retained_process'] = retained
    try:
        retained['session_file'] = str(uelib.write_session(spec['runtime_dir'], session))
    except Exception as error:
        values['remediation'] = {
            'code': 'launch-process-unrecorded',
            'message': (f'The failed launch left PID {pid} running, and no session record '
                        f'could be written ({error}), so no stop arguments exist. Ask the '
                        'user to close that Unreal process before retrying the launch.'),
            'safe_to_auto_retry': False,
        }
    else:
        values['remediation'] = {
            'code': 'launch-process-retained',
            'message': ('The failed launch left this process running. Run stop_args from an '
                        'environment allowed to inspect and terminate processes before '
                        'retrying the launch.'),
            'stop_args': ['stop', '--session', retained['session_file'], '--force'],
            'safe_to_auto_retry': False,
        }
    return values


def _rc_endpoint_holder(port: int, remote_command: str | None) -> dict:
    """Describe whatever already answers on a RemoteControl port, as far as Windows says."""
    holder: dict = {'port': port, 'command_line': remote_command, 'pid': None}
    marker = re.search(r'-ue-run-session=([0-9a-f]{32})(?![0-9a-f])', remote_command or '')
    if marker:
        holder['session_id'] = marker.group(1)
        try:
            record = _read_session(marker.group(1))
        except (RuntimeError, OSError, ValueError):
            holder['session_recorded'] = False
        else:
            holder['session_recorded'] = True
            holder['pid'] = record.get('pid')
    holder['pid'] = holder['pid'] or _listening_pid(port)
    if holder['pid']:
        try:
            process = _inspect_windows_process(holder['pid']) or {}
        except (ProcessInspectionError, TypeError, ValueError):
            process = {}
        holder.update(name=process.get('Name') or None,
                      executable_path=process.get('ExecutablePath') or None,
                      creation_date=process.get('CreationDate') or None)
    return holder


def _describe_endpoint_holder(holder: dict) -> str:
    process = (f"PID {holder['pid']}" + (f" {holder['name']}" if holder.get('name') else '')
               if holder.get('pid') else 'a process Windows did not identify')
    if holder.get('session_id'):
        return f"ue-run session {holder['session_id']} ({process})"
    return process


def _endpoint_holder_remediation(holder: dict, launched: dict | None = None) -> dict:
    """Guidance for the port holder, plus the launched process's own when it survived."""
    who = _describe_endpoint_holder(holder)
    remediation: dict = {'code': 'rc-port-in-use', 'safe_to_auto_retry': False}
    if holder.get('session_recorded'):
        remediation['holder_stop_args'] = ['stop', '--session', holder['session_id']]
        message = (f"RemoteControl port {holder['port']} is held by {who}. If that session "
                   'was started for this task, stop it with holder_stop_args; otherwise ask '
                   'the user. Then rerun the launch.')
    else:
        message = (f"RemoteControl port {holder['port']} is held by {who}, which has no "
                   'ue-run session record. Ask the user to close it, then rerun the launch; '
                   'do not terminate it yourself.')
    if launched:
        if launched.get('stop_args'):
            remediation['stop_args'] = launched['stop_args']
        message += ' ' + launched['message']
    remediation['message'] = message
    return remediation


def _launch_session(a, extra_capabilities: set[str] | None = None,
                    emit: bool = True, *, capture_owner: bool = False) -> tuple[int, dict | None, subprocess.Popen | None]:
    try:
        spec = _resolve_launch(a, extra_capabilities)
    except uelib.ResolutionError as e:
        if emit:
            _emit_failure(a, e, status=e.status, exit_code=e.exit_code, candidates=e.candidates)
        return e.exit_code, uelib.result(e.status, ok=False, error=str(e),
                                        candidates=e.candidates, **e.details), None
    except Exception as e:
        if emit:
            _emit_failure(a, e)
        return 1, uelib.result('failed', ok=False, error=str(e)), None

    if getattr(a, 'dry_run', False):
        payload = uelib.result(
            'ok', ok=True, dry_run=True, mode=a.mode,
            resolved={
                'executable': str(spec['executable']),
                'engine_root': str(spec['engine_root']),
                'project': str(spec['project']) if spec['project'] else None,
                'runtime_dir': str(spec['runtime_dir']),
                'map': spec['map'], 'resolution': f"{spec['width']}x{spec['height']}",
            },
            launch={'argv': [spec['executable_launch'], *spec['argv']],
                    'display': 'headless' if spec['headless'] else 'visible'},
            binary_validation=spec['binary_validation'],
            rc_capabilities=spec['capabilities'], recording_config=spec['recording_config'],
            recording_log_path=str(spec['recording_log_path']) if spec['recording_log_path'] else None, warnings=spec['warnings'],
        )
        if emit:
            if getattr(a, 'json', False):
                uelib.print_json(payload)
            else:
                print(f"exe: {spec['executable_launch']}")
                print(f"mode: {'headless' if spec['headless'] else 'visible'}")
                print(f"args: {' '.join(spec['argv'])}")
        return 0, payload, None

    # Without a session record nothing can stop the process later, so prove a
    # record can be written before there is a process to lose track of.
    try:
        uelib.probe_session_storage(spec['runtime_dir'])
        if spec['recording_log_path']:
            spec['recording_log_path'].parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        payload = uelib.result('failed', ok=False, mode=a.mode, error=str(error),
                               step='session-write', process_started=False)
        if emit:
            if getattr(a, 'json', False): uelib.print_json(payload)
            else: print(f'failed: step=session-write body="{error}"')
        return 1, payload, None

    if not getattr(a, 'json', False) and emit:
        for warning in spec['warnings']:
            print(f'note: {warning}')
        print(f"exe: {spec['executable_launch']}")
        print(f"mode: {'headless' if spec['headless'] else 'visible'}")
        print(f'crash-mode: {a.crash_mode}')
        print(f"args: {' '.join(spec['argv'])}")

    popen_kwargs: dict = dict(
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        cwd=str(spec['engine_root']),
    )
    if os.name == 'nt':
        # Launching is native Windows only; main() refuses the command elsewhere.
        # The guard stays because these constants exist only on Windows, and the
        # tests that cover failed-launch cleanup also run on Linux CI.
        popen_kwargs['creationflags'] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    started_at = time.time()
    try:
        proc = subprocess.Popen([spec['executable_launch'], *spec['argv']], **popen_kwargs)
    except Exception as e:
        if emit:
            _emit_failure(a, e, status='spawn')
        return 1, uelib.result('failed', ok=False, error=str(e)), None
    pid = proc.pid
    monitor_rc = _monitor_early_exit(
        proc, str(spec['project']) if spec['project'] else None,
        str(spec['executable']), started_at, a.monitor_seconds,
        quiet=getattr(a, 'json', False) or not emit,
    )
    if monitor_rc != 0:
        payload = uelib.result('failed', ok=False, error='process exited during launch monitor',
                               step='launch-monitor', pid=pid,
                               **_launch_cleanup(spec, a, pid, proc, started_at))
        if emit and getattr(a, 'json', False):
            uelib.print_json(payload)
        return monitor_rc, payload, proc

    actions: list[dict] = []
    if a.mode == 'editor' and spec['project']:
        endpoint_holder = None
        try:
            base = f'http://{resolve_rc_host(a.rc_host)}:{a.rc_port}'
            if not wait_remote_control_live(base, time.monotonic() + a.lock_wait):
                raise RuntimeError('RemoteControl did not become live')
            try:
                command_line = _call_get_command_line(base)
            except requests.RequestException:
                command_line = None
            expected_marker = f'-ue-run-session={spec["session_id"]}'
            if not command_line or expected_marker not in command_line:
                endpoint_holder = _rc_endpoint_holder(a.rc_port, command_line)
                raise RuntimeError(
                    'RemoteControl endpoint identity does not match the launched editor: '
                    f'port {a.rc_port} is answered by {_describe_endpoint_holder(endpoint_holder)}')
            client = uecontext.Client(sys.modules[__name__], base, 'editor', pid=pid)
            target = client.wait_target('editor', timeout=a.lock_wait)
            actions.append({'type': 'remote-control', 'status': 'available', 'context': target})
            if spec['camera']:
                policy = spec['camera_sequence_policy']
                fallback = False
                try:
                    action = client.move(target, spec['camera'], policy == 'eager')
                except (uelib.ResolutionError, RuntimeError) as error:
                    blocked = isinstance(error, uelib.ResolutionError) and 'controlling_state' in error.details
                    if policy != 'auto' or not (blocked or str(error).startswith('camera verification failed')):
                        raise
                    fallback = True
                    action = client.move(target, spec['camera'], True)
                action.update(sequence_policy=policy, fallback_attempted=fallback)
                actions.append(action)
        except Exception as error:
            session = _session_record(spec, a, pid, proc)
            try:
                session_file = uelib.write_session(spec['runtime_dir'], session)
            except Exception as write_error:
                # An unrecorded editor could never be stopped later; stop it now.
                payload = uelib.result('failed', ok=False, error=str(error), step='editor-ready',
                                       pid=pid, session_write_error=str(write_error),
                                       **_launch_cleanup(spec, a, pid, proc, started_at))
            else:
                retained = True
                cleanup_detail = None
                if capture_owner:
                    cleaned, cleanup_detail = _terminate_verified_session(session, False)
                    retained = not cleaned
                    if cleaned:
                        uelib.remove_session(spec['runtime_dir'], session['session_id'])
                remediation = {'safe_to_auto_retry': False}
                if retained:
                    remediation.update(
                        stop_args=['stop', '--session', str(session_file)],
                        message="This launch's editor remains running; stop_args stops it.")
                payload = uelib.result('failed', ok=False, error=str(error), step='editor-ready',
                                       process_retained=retained, cleanup_detail=cleanup_detail,
                                       launch={'pid': pid, 'session_id': session['session_id'],
                                               'session_file': str(session_file)},
                                       remediation=remediation)
            if endpoint_holder:
                payload['endpoint_holder'] = endpoint_holder
                launched = payload.get('remediation')
                payload['remediation'] = _endpoint_holder_remediation(
                    endpoint_holder, launched if launched and launched.get('message') else None)
            if emit:
                if a.json: uelib.print_json(payload)
                else: print(f'failed: {error}')
            return 1, payload, proc
    elif a.mode == 'editor':
        actions.append({'type': 'remote-control', 'status': 'unavailable',
                        'reason': 'project browser: open a project before using world-dependent commands'})
    if a.mode == 'game':
        host = resolve_rc_host(a.rc_host)
        base = f'http://{host}:{a.rc_port}'
        if not wait_remote_control_live(base, time.monotonic() + a.lock_wait):
            payload = uelib.result('failed', ok=False, error='RemoteControl did not become live',
                                   step='remote-control', pid=pid,
                                   **_launch_cleanup(spec, a, pid, proc, started_at))
            if emit:
                if getattr(a, 'json', False): uelib.print_json(payload)
                else: print('failed: step=remote-control body="server did not become live"')
            return 1, payload, proc
        try:
            remote_command = _call_get_command_line(base)
        except requests.RequestException:
            remote_command = None
        if not remote_command or f'-ue-run-session={spec["session_id"]}' not in remote_command:
            cleanup = _launch_cleanup(spec, a, pid, proc, started_at)
            holder = _rc_endpoint_holder(a.rc_port, remote_command)
            remediation = _endpoint_holder_remediation(holder, cleanup.pop('remediation', None))
            error = (f'RemoteControl endpoint identity mismatch: port {a.rc_port} is answered '
                     f'by {_describe_endpoint_holder(holder)}')
            payload = uelib.result('failed', ok=False, error=error, step='endpoint-identity',
                                   pid=pid, endpoint_holder=holder, remediation=remediation,
                                   **cleanup)
            if emit:
                if getattr(a, 'json', False): uelib.print_json(payload)
                else: print(f'failed: step=endpoint-identity body="{error}"')
            return 1, payload, proc
        actions.append({'type': 'remote-control', 'status': 'available', 'port': a.rc_port})
        if spec['camera']:
            ok, camera_action, step, detail = _apply_launch_camera(base, spec)
            if not ok:
                if capture_owner:
                    payload = uelib.result('failed', ok=False, mode=a.mode,
                                           error=detail, step=step, pid=pid,
                                           **_launch_cleanup(spec, a, pid, proc, started_at))
                else:
                    session = _session_record(spec, a, pid, proc)
                    try:
                        session_file = uelib.write_session(spec['runtime_dir'], session)
                    except Exception as write_error:
                        payload = uelib.result(
                            'failed', ok=False, mode=a.mode, error=str(write_error),
                            step='session-write', pid=pid,
                            **_launch_cleanup(spec, a, pid, proc, started_at),
                        )
                    else:
                        payload = _retained_camera_failure_payload(
                            session, session_file, step, detail
                        )
                if emit:
                    if getattr(a, 'json', False): uelib.print_json(payload)
                    else: print(f'failed: step={step} body="{detail}"')
                return 1, payload, proc
            actions.append(camera_action)
        if a.lock_input:
            if getattr(a, 'json', False):
                try:
                    set_game_input_lock(base, spec['map'], True, a.mouse_lock, not a.no_flush)
                    lock_rc = 0
                except requests.RequestException:
                    lock_rc = 1
            else:
                lock_rc = apply_input_lock_command(
                    spec['map'], False, a.rc_host, a.rc_port, a.lock_wait,
                    a.mouse_lock, not a.no_flush,
                )
            if lock_rc != 0:
                payload = uelib.result('failed', ok=False, error='input lock failed',
                                       step='input-lock', pid=pid,
                                       **_launch_cleanup(spec, a, pid, proc, started_at))
                if emit and getattr(a, 'json', False):
                    uelib.print_json(payload)
                return lock_rc, payload, proc
            actions.append({'type': 'input', 'status': 'locked'})

    session = _session_record(spec, a, pid, proc)
    try:
        session_file = uelib.write_session(spec['runtime_dir'], session)
    except Exception as error:
        payload = uelib.result('failed', ok=False, mode=a.mode, error=str(error),
                               step='session-write', pid=pid,
                               **_launch_cleanup(spec, a, pid, proc, started_at))
        if emit:
            if getattr(a, 'json', False): uelib.print_json(payload)
            else: print(f'failed: step=session-write body="{error}"')
        return 1, payload, proc
    payload = uelib.result(
        'ok', ok=True, mode=a.mode,
        resolved={'executable': str(spec['executable']), 'engine_root': str(spec['engine_root']),
                  'project': session['project'], 'map': spec['map'],
                  'runtime_dir': str(spec['runtime_dir']),
                  'resolution': f"{spec['width']}x{spec['height']}"},
        launch={'pid': pid, 'session_id': spec['session_id'],
                'session_file': str(session_file),
                'argv': session['argv'],
                'display': 'headless' if spec['headless'] else 'visible'},
        binary_validation=spec['binary_validation'],
        rc_capabilities=spec['capabilities'], recording_config=spec['recording_config'],
        recording_log_path=session['recording_log_path'], actions=actions, warnings=spec['warnings'],
    )
    if emit:
        if getattr(a, 'json', False):
            uelib.print_json(payload)
        else:
            print(f'launched: pid={pid}')
            print(f'session: {spec["session_id"]}')
            print(f'session-file: {session_file}')
            if a.mode == 'game':
                print(f'remote-control: available port={a.rc_port}')
    return 0, payload, proc


def cmd_preflight(a) -> int:
    a.dry_run = True
    rc, _, _ = _launch_session(a, emit=True)
    return rc


def cmd_launch(a) -> int:
    rc, _, _ = _launch_session(a, emit=True)
    return rc


def _windows_full_path(value: str) -> str:
    return ntpath.normcase(ntpath.normpath(value.replace('/', '\\')))


def _is_unreal_like(process: dict) -> bool:
    """The filter _list_unreal_processes applies, for one inspected process."""
    name = str(process.get('Name') or '').casefold()
    command_line = str(process.get('CommandLine') or '').casefold()
    if name in _HOST_PROCESS_NAMES:
        return False
    return ((name.startswith('unreal') and name.endswith('.exe'))
            or '.uproject' in command_line or '-rcwebcontrolenable' in command_line)


def _session_process_state(session: dict) -> tuple[dict | None, str, bool]:
    """Return (candidate, detail, absent) after a complete PID identity check.

    absent means Windows positively reported the PID gone, or reassigned to a
    process that is not Unreal. A failed query or an unreadable command line
    is never absent: the process may still be running.
    """
    try:
        pid = int(session['pid'])
    except (KeyError, TypeError, ValueError):
        return None, 'PID identity mismatch: session PID is invalid', False
    try:
        candidate = _inspect_windows_process(pid)
    except ProcessInspectionError as error:
        return None, f'process state unknown: {error}', False
    if candidate is None or (candidate.get('Name') and not _is_unreal_like(candidate)):
        return None, 'process already exited', True
    command_line = str(candidate.get('CommandLine') or '')
    if not command_line:
        return None, ('PID identity not proven: the process is running but its '
                      'command line is unreadable from this environment'), False
    session_id = str(session.get('session_id') or '')
    if not session_id or session_id not in command_line:
        return None, 'PID identity mismatch: session marker not present', False
    expected_project = str(session.get('project') or '')
    if expected_project:
        normalized_command = uelib.normalize_query(command_line)
        if uelib.normalize_query(expected_project) not in normalized_command:
            return None, 'PID identity mismatch: project not present in command line', False
    expected_executable = str(session.get('executable') or '')
    actual_executable = str(candidate.get('ExecutablePath') or '')
    if not expected_executable or not actual_executable:
        return None, 'PID identity not proven: executable path unavailable', False
    if _windows_full_path(expected_executable) != _windows_full_path(actual_executable):
        return None, 'PID identity mismatch: executable path changed', False
    return candidate, '', False


def _terminate_verified_session(session: dict, force: bool = False) -> tuple[bool, str]:
    try:
        pid = int(session['pid'])
    except (KeyError, TypeError, ValueError):
        return False, 'PID identity mismatch: session PID is invalid'
    candidate, detail, absent = _session_process_state(session)
    if absent:
        return True, detail
    if candidate is None:
        return False, detail
    if os.name != 'nt':
        # Unreachable in practice: the identity check above queries Windows and
        # fails closed off-Windows. Fail explicitly rather than appear to stop a
        # session this build cannot address.
        return False, 'session termination requires native Windows'
    if not force and session.get('mode') == 'editor':
        # Address the editor's main window while preserving normal save
        # prompts and its refusal to close; never escalate this to force.
        completed = _run_powershell(
            f'$editorProcess = Get-Process -Id {pid} -ErrorAction Stop; '
            'if (-not $editorProcess.CloseMainWindow()) { exit 1 }', timeout=10.0)
    else:
        command = [system_executable('taskkill'),
                   '/PID', str(pid), '/T']
        if force:
            command.append('/F')
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        return False, completed.stderr.strip() or completed.stdout.strip()
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        exists = _windows_process_exists(pid)
        if not exists:
            return True, 'terminated'
        time.sleep(0.25)
    return False, 'termination was requested but process exit was not confirmed within 15 seconds'


def _session_stop_policy(session: dict, force: bool) -> str:
    if force:
        return 'explicit-force'
    if session.get('session_schema_version') == 2 and session.get('mode') == 'game':
        return 'game-auto'
    if session.get('mode') == 'editor':
        return 'editor-graceful-only'
    return 'legacy-graceful-only'


def cmd_stop(a) -> int:
    try:
        session = _read_session(a.session)
        policy = _session_stop_policy(session, a.force)
        graceful_detail: str | None = None
        force_detail: str | None = None
        force_attempted = False
        if a.force:
            force_attempted = True
            ok, force_detail = _terminate_verified_session(session, True)
            detail = force_detail
        else:
            ok, graceful_detail = _terminate_verified_session(session, False)
            detail = graceful_detail
            if not ok and policy == 'game-auto':
                candidate, state_detail, absent = _session_process_state(session)
                if absent:
                    ok, detail = True, state_detail
                elif candidate is None:
                    detail = state_detail
                else:
                    force_attempted = True
                    ok, force_detail = _terminate_verified_session(session, True)
                    detail = force_detail
        if ok:
            uelib.remove_session(_runtime_dir_for_session(session), session['session_id'])
    except Exception as e:
        return _emit_failure(a, e, status='stop')
    payload = uelib.result('ok' if ok else 'failed', ok=ok,
                           session_id=session['session_id'], pid=session['pid'], detail=detail,
                           policy=policy, force_attempted=force_attempted,
                           graceful_detail=graceful_detail, force_detail=force_detail)
    if a.json: uelib.print_json(payload)
    else: print(f"stop: {'ok' if ok else 'failed'} pid={session['pid']} detail=\"{detail}\"")
    return 0 if ok else 1


def cmd_prepare(a) -> int:
    try:
        project = Path(a.project).expanduser().resolve()
        payload = uelib.prepare_remote_control(project, a.apply, a.recording, a.editor)
    except Exception as e:
        return _emit_failure(a, e, status='prepare')
    if a.json: uelib.print_json(payload)
    else:
        print(f"prepare: status={payload['status']} project=\"{payload['project']}\" changed={payload['changed']}")
        for change in payload.get('proposed_changes', []): print(f'proposed: {change}')
    return 0 if payload['status'] == 'ok' else uelib.EXIT_NEEDS_SETUP


def _cleanup_capture_session(a, session_payload: dict) -> tuple[bool, str]:
    errors: list[str] = []
    if a.lock_input and session_payload['resolved'].get('map'):
        try:
            host = resolve_rc_host(a.rc_host)
            set_game_input_lock(
                f'http://{host}:{a.rc_port}', session_payload['resolved']['map'],
                False, a.mouse_lock, not a.no_flush,
            )
        except Exception as e:
            errors.append(f'input unlock failed: {e}')
    try:
        session = _read_session(session_payload['launch']['session_file'])
        terminated, detail = _terminate_verified_session(session, session.get('mode') != 'editor')
        if terminated:
            uelib.remove_session(_runtime_dir_for_session(session), session['session_id'])
        else:
            errors.append(f'termination failed: {detail}')
    except Exception as e:
        errors.append(f'session cleanup failed: {e}')
    return not errors, '; '.join(errors) if errors else 'input unlocked and process terminated'



def _recording_recovery(session: dict, retry_args: list[str] | None = None) -> dict:
    recovery = {
        'code': 'recording-session-retained',
        'safe_to_auto_retry': False,
    }
    recording_ready = (
        'recording' in (session.get('rc_capabilities') or [])
        and _recording_config_is_managed(session.get('recording_config') or {})
    )
    if retry_args and recording_ready:
        recovery['retry_args'] = retry_args
    session_id = session.get('session_id')
    if (session.get('recording_state') or {}).get('active'):
        recovery['record_stop_args'] = [
            'record-stop', '--session', session_id
        ]
    recovery['session_stop_args'] = ['stop', '--session', session_id, '--force']
    if not recording_ready:
        launch_args = [
            'launch', '--mode', 'game', '--project', session.get('project') or '',
            '--rc-capability', 'recording',
        ]
        if session.get('map'):
            launch_args.extend(['--map', session['map']])
        config = session.get('recording_config') or {}
        if config.get('resolution') in RECORDING_RESOLUTIONS:
            launch_args.extend([
                '--recording-resolution', str(config['resolution'])
            ])
        if config.get('fps'):
            launch_args.extend(['--recording-fps', str(config['fps'])])
        if config.get('bitrate_mbps'):
            launch_args.extend([
                '--recording-bitrate-mbps', str(config['bitrate_mbps'])
            ])
        recovery.update({
            'code': 'recording-capability-required',
            'message': 'Relaunch the session with managed recording timing.',
            'relaunch_args': launch_args,
        })
    return recovery


def _recording_failure(a, error: Exception, session: dict | None = None,
                       retry_args: list[str] | None = None, **values) -> int:
    if isinstance(error, RecordingError):
        step, exit_code, candidates = error.step, 1, None
        values = {**values, **error.details}
    elif isinstance(error, uelib.ResolutionError):
        step, exit_code, candidates = error.status, error.exit_code, error.candidates
    else:
        step, exit_code, candidates = 'recording', 1, None
    retained = bool(session)
    return _emit_failure(
        a, error, status=step, exit_code=exit_code, candidates=candidates,
        process_retained=retained,
        session_id=session.get('session_id') if session else None,
        remediation=_recording_recovery(session, retry_args) if retained else None,
        **values,
    )


def _load_recording_session(a, session: dict | None = None) -> tuple[dict, str, Path]:
    session = session or _read_session(a.session)
    if session.get('mode') == 'editor':
        raise RecordingError('recording-capability', 'recording is unsupported in editor processes, including PIE')
    if 'recording' not in (session.get('rc_capabilities') or []):
        raise RecordingError(
            'recording-capability',
            'session was not launched with --rc-capability recording',
        )
    if not session.get('recording_config') or not session.get('recording_log_path'):
        raise RecordingError('recording-capability', 'session has no managed recording configuration')
    candidate, detail, absent = _session_process_state(session)
    if absent:
        raise RecordingError('recording-session', detail)
    if candidate is None:
        raise RecordingError('recording-session', detail)
    rc_port = int(session['rc_port'])
    host = resolve_rc_host(getattr(a, 'rc_host', '127.0.0.1'))
    base = f'http://{host}:{rc_port}'
    deadline = time.monotonic() + getattr(a, 'wait', 60)
    if not wait_remote_control_live(base, deadline):
        raise RecordingError('recording-liveness', 'RemoteControl did not become live')
    # _session_process_state proved the PID is ours; this proves the endpoint is
    # too. They are separate claims: the port is fixed and predictable, so
    # something else answering on it would otherwise receive these commands.
    session_id = str(session.get('session_id') or '')
    if not session_id:
        raise RecordingError('recording-session', 'session record carries no session id')
    try:
        remote_command = _call_get_command_line(base)
    except requests.RequestException:
        remote_command = None
    if not remote_command or f'-ue-run-session={session_id}' not in remote_command:
        raise RecordingError(
            'recording-session',
            f'RemoteControl endpoint identity mismatch: whatever is answering on '
            f'port {rc_port} does not report this session marker')
    if not probe_world_context(base, deadline):
        raise RecordingError('recording-world', f'{WORLD_CTX} did not become available')
    return session, base, Path(session['recording_log_path'])


def _write_recording_state(session: dict, *, active: bool,
                           buffer_seconds: int | None = None,
                           physical_buffer_seconds: float | None = None) -> None:
    previous = session.get('recording_state') or {}
    state = {**previous, 'active': active}
    if active:
        state.update({
            'buffer_seconds': buffer_seconds,
            'physical_buffer_seconds': physical_buffer_seconds,
            'started_at': time.time(),
        })
    else:
        state['stopped_at'] = time.time()
    session['recording_state'] = state
    uelib.write_session(_runtime_dir_for_session(session), session)


def _verify_recording_keyframe_config(session: dict, base: str) -> dict:
    config = session.get('recording_config') or {}
    expected = RECORDING_KEYFRAME_INTERVAL_FRAMES
    if not _recording_config_is_managed(config):
        raise RecordingError(
            'recording-capability',
            'session predates managed periodic keyframe timing; relaunch it with '
            '--rc-capability recording',
        )
    names = config.get('keyframe_cvars') or RECORDING_KEYFRAME_CVARS
    values: dict[str, str] = {}
    for name in names:
        value = _call_get_cvar_string(base, name)
        if value is not None and value.strip():
            values[name] = value.strip()
    if not values:
        raise RecordingError(
            'record-keyframes',
            'no managed hardware-encoder keyframe CVar is registered',
        )
    invalid = {}
    for name, value in values.items():
        try:
            valid = float(value) == float(expected)
        except ValueError:
            valid = False
        if not valid:
            invalid[name] = value
    if invalid:
        rendered = ', '.join(f'{name}={value}' for name, value in invalid.items())
        raise RecordingError(
            'record-keyframes',
            f'managed {expected}-frame keyframe timing failed runtime '
            f'readback: {rendered}',
        )
    return values


def _prepare_recording_encoder(session: dict, base: str, log_path: Path,
                               timeout_s: float) -> tuple[str, dict]:
    cvars = _verify_recording_keyframe_config(session, base)
    offset = _log_position(log_path)
    execute_console_command(base, 'GameplayMediaEncoder.Initialize')
    detail = wait_for_recorder_log(
        log_path, offset, ('Capping FPS', 'Already initialized'),
        timeout_s, 'record-initialize', require_all=False,
    )
    return detail, cvars


def _start_recording(session: dict, base: str, log_path: Path,
                     buffer_seconds: int, timeout_s: float) -> dict:
    initialize_detail, keyframe_cvars = _prepare_recording_encoder(
        session, base, log_path, timeout_s
    )
    # Retain an IDR before the logical tail plus encoder-lag headroom. Callers
    # continue to see buffer_seconds as the usable ring capacity.
    keyframe_headroom_seconds = _recording_max_keyframe_interval_seconds(
        session.get('recording_config') or {}
    )
    physical_buffer_seconds = _ceil_milliseconds(
        buffer_seconds + keyframe_headroom_seconds
        + RECORDING_BUFFER_HEADROOM_SECONDS
    )
    offset = _log_position(log_path)
    execute_console_command(
        base, f'HighlightRecorder.Start {physical_buffer_seconds:.3f}'
    )
    detail = wait_for_recorder_log(
        log_path, offset, ('recording started',), timeout_s, 'record-start'
    )
    _write_recording_state(
        session, active=True, buffer_seconds=buffer_seconds,
        physical_buffer_seconds=physical_buffer_seconds,
    )
    return {
        'type': 'recording', 'action': 'start', 'status': 'confirmed',
        'buffer_seconds': buffer_seconds,
        'physical_buffer_seconds': physical_buffer_seconds, 'detail': detail,
        'encoder_initialize_detail': initialize_detail,
        'keyframe_headroom_seconds': keyframe_headroom_seconds,
        'keyframe_cvars': keyframe_cvars,
    }


def _stop_recording(session: dict, base: str, log_path: Path,
                    timeout_s: float) -> dict:
    offset = _log_position(log_path)
    execute_console_command(base, 'HighlightRecorder.Stop')
    detail = wait_for_recorder_log(
        log_path, offset, ('recording stopped',), timeout_s, 'record-stop'
    )
    _write_recording_state(session, active=False)
    return {
        'type': 'recording', 'action': 'stop', 'status': 'confirmed',
        'detail': detail,
    }


def _save_recording_candidate(session: dict, base: str, log_path: Path,
                              save_window: float, timeout_s: float) -> dict:
    project = Path(session['project'])
    filename, internal_path = _internal_recording_path(project, session['session_id'])
    internal_path.parent.mkdir(parents=True, exist_ok=True)
    offset = _log_position(log_path)
    issued_at = time.time()
    execute_console_command(
        base, f'HighlightRecorder.Save {filename} {save_window:.3f}'
    )
    deadline = time.monotonic() + timeout_s
    try:
        detail = wait_for_recorder_log(
            log_path, offset, ('saving to', 'succeeded'), timeout_s, 'record-save'
        )
        remaining = max(1.0, deadline - time.monotonic())
        metadata = wait_for_finalized_mp4(internal_path, issued_at, remaining)
    except RecordingError as error:
        error.details.setdefault('pending_internal_path', str(internal_path))
        raise
    return {
        'internal_path': internal_path,
        'save_window': save_window,
        'metadata': metadata,
        'detail': detail,
    }


def _recording_candidate_summary(candidate: dict, requested_duration: int,
                                 attempt: int) -> dict:
    metadata = candidate['metadata']
    actual = _recording_actual_duration(metadata)
    return {
        'attempt': attempt,
        'internal_path': str(candidate['internal_path']),
        'save_window': round(float(candidate['save_window']), 6),
        'video_duration': actual,
        'duration_delta': actual - requested_duration,
        'video_sample_count': metadata.get('video_sample_count'),
        'sync_sample_count': metadata.get('sync_sample_count'),
        'first_video_sample_sync': metadata.get('first_video_sample_sync'),
        'all_video_samples_sync': metadata.get('all_video_samples_sync'),
        'video_keyframe_window_samples': metadata.get(
            'video_keyframe_window_samples'
        ),
        'maximum_video_keyframe_window_duration': metadata.get(
            'maximum_video_keyframe_window_duration'
        ),
    }


def _wait_for_additional_recording_history(session: dict, required_seconds: float,
                                deadline: float) -> bool:
    end_time = time.monotonic() + max(0.0, required_seconds)
    while True:
        remaining = deadline - time.monotonic()
        delay_remaining = end_time - time.monotonic()
        if delay_remaining <= 0:
            break
        if remaining <= 0:
            return False
        time.sleep(min(0.25, delay_remaining, remaining))
    candidate, detail, absent = _session_process_state(session)
    if absent or candidate is None:
        raise RecordingError('recording-session', detail)
    return True


def _save_recording(session: dict, base: str, log_path: Path, duration: int,
                    requested_output: str | None,
                    timeout_s: float, *,
                    wait_for_history: bool = False) -> tuple[dict, dict, Path]:
    config = session['recording_config']
    if not _recording_config_is_managed(config):
        raise RecordingError(
            'recording-capability',
            'session predates managed periodic keyframe timing; relaunch it with '
            '--rc-capability recording',
        )
    state = session.get('recording_state') or {}
    physical_buffer_seconds = float(
        state.get('physical_buffer_seconds')
        or state.get('buffer_seconds') or 60
    )
    deadline = time.monotonic() + timeout_s
    # Start the save window one GOP early because HighlightRecorder advances
    # its requested start to the next IDR.
    keyframe_padding = _recording_max_keyframe_interval_seconds(config)
    lag_compensation = 0.0
    save_window = min(
        physical_buffer_seconds,
        _ceil_milliseconds(
            duration + keyframe_padding + RECORDING_MUX_SLACK_SECONDS
        ),
    )
    candidates: list[dict] = []
    selected: dict | None = None
    tolerance = _recording_duration_tolerance(config)
    minimum, maximum = _recording_duration_limits(duration, config)
    retry_wait = 0.0

    for attempt in range(1, RECORDING_MAX_SAVE_ATTEMPTS + 1):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        if attempt > 1 and wait_for_history and retry_wait > 0:
            if not _wait_for_additional_recording_history(
                    session, retry_wait, deadline):
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
        try:
            candidate = _save_recording_candidate(
                session, base, log_path, save_window, remaining
            )
        except RecordingError as error:
            recoverable_empty_ring = (
                wait_for_history
                and attempt < RECORDING_MAX_SAVE_ATTEMPTS
                and 'no encoded H.264 video samples' in str(error)
            )
            if not recoverable_empty_ring:
                raise
            # A fresh ring may begin just after an IDR; one full GOP guarantees
            # another sync sample can enter before the next save attempt.
            retry_wait = keyframe_padding + tolerance
            continue
        summary = _recording_candidate_summary(candidate, duration, attempt)
        candidates.append(summary)
        try:
            _validate_recording_keyframes(candidate['metadata'])
        except RecordingError as error:
            error.details['recording_candidates'] = candidates
            raise
        actual = summary['video_duration']
        try:
            _validate_recording_duration(candidate['metadata'], duration, config)
        except RecordingError:
            if actual > maximum:
                raise RecordingError(
                    'record-duration',
                    f'finalized MP4 video duration {actual:.3f}s exceeds the '
                    f'{maximum:.3f}s maximum for a requested {duration}s clip',
                    recording_candidates=candidates,
                )
            shortfall = max(0.0, minimum - actual)
            # A fresh ring must advance by real missing history before retrying;
            # a populated ring uses the same delta to widen its saved window.
            retry_wait = shortfall + tolerance
            lag_compensation += retry_wait
            next_window = (
                duration + keyframe_padding + RECORDING_MUX_SLACK_SECONDS
                + lag_compensation
            )
            next_window = min(
                physical_buffer_seconds, _ceil_milliseconds(next_window)
            )
            if attempt == RECORDING_MAX_SAVE_ATTEMPTS or (
                    abs(next_window - save_window) < 1.0 / max(
                        1, int(config.get('fps') or 30)
                    )):
                break
            save_window = next_window
            continue
        try:
            _validate_recording_presentation(
                candidate['metadata'], config
            )
        except RecordingError as error:
            error.details['recording_candidates'] = candidates
            raise
        selected = candidate
        break

    if selected is None:
        if candidates:
            longest = max(candidates, key=lambda item: item['video_duration'])
            message = (
                f'could not produce a clip at least {duration}s long; longest '
                f'video duration was {longest["video_duration"]:.3f}s'
            )
        else:
            message = f'timed out before a {duration}s recording candidate finalized'
        raise RecordingError(
            'record-duration', message, recording_candidates=candidates
        )

    internal_path = selected['internal_path']
    metadata = selected['metadata']
    output = _recording_destination(internal_path, requested_output)
    artifact = _video_artifact(output, duration, config, metadata)
    state = session.get('recording_state') or {}
    state['last_saved_at'] = time.time()
    state['last_internal_path'] = str(internal_path)
    state['last_save_attempts'] = candidates
    session['recording_state'] = state
    uelib.write_session(_runtime_dir_for_session(session), session)
    action = {
        'type': 'recording', 'action': 'save', 'status': 'verified',
        'requested_duration': duration, 'internal_path': str(internal_path),
        'save_window': selected['save_window'],
        'output_path': str(output), 'detail': selected['detail'],
        'attempts': candidates,
    }
    return action, artifact, internal_path


def cmd_record_start(a) -> int:
    session: dict | None = None
    try:
        buffer_seconds = _validate_recording_range(
            a.buffer_seconds, 1, 60, 'recording buffer seconds'
        )
        session = _read_session(a.session)
        session, base, log_path = _load_recording_session(a, session)
        if (session.get('recording_state') or {}).get('active'):
            raise RecordingError('record-start', 'recording is already active')
        action = _start_recording(session, base, log_path, buffer_seconds, a.wait)
        payload = uelib.result(
            'ok', ok=True, session_id=session['session_id'], actions=[action],
            recording_state=session['recording_state'],
        )
    except Exception as error:
        return _recording_failure(
            a, error, session,
            ['record-start', '--session', a.session, '--buffer-seconds', str(a.buffer_seconds)],
        )
    if a.json: uelib.print_json(payload)
    else: print(f"record-start: confirmed session={session['session_id']} buffer={buffer_seconds}s")
    return 0


def cmd_record_save(a) -> int:
    session: dict | None = None
    internal_path: Path | None = None
    duration = a.duration
    try:
        session = _read_session(a.session)
        session, base, log_path = _load_recording_session(a, session)
        state = session.get('recording_state') or {}
        if not state.get('active'):
            raise RecordingError('record-save', 'recording is not active')
        buffer_seconds = int(state.get('buffer_seconds') or 60)
        duration = _validate_recording_range(
            duration if duration is not None else 10, 1, 60, 'recording duration'
        )
        if duration > buffer_seconds:
            raise uelib.ResolutionError(
                f'recording duration {duration}s exceeds the {buffer_seconds}s ring buffer'
            )
        action, artifact, internal_path = _save_recording(
            session, base, log_path, duration, a.output, a.finalize_wait
        )
        payload = uelib.result(
            'ok', ok=True, session_id=session['session_id'], actions=[action],
            artifacts=[artifact], recording_state=session['recording_state'],
        )
    except Exception as error:
        retry = ['record-save', '--session', a.session]
        if duration is not None:
            retry.extend(['--duration', str(duration)])
        if a.output:
            retry.extend(['--output', a.output])
        return _recording_failure(
            a, error, session, retry,
            pending_internal_path=str(internal_path) if internal_path else None,
        )
    if a.json: uelib.print_json(payload)
    else: print(f'file: {artifact["path"]}')
    return 0


def cmd_record_stop(a) -> int:
    session: dict | None = None
    try:
        session = _read_session(a.session)
        session, base, log_path = _load_recording_session(a, session)
        if not (session.get('recording_state') or {}).get('active'):
            raise RecordingError('record-stop', 'recording is not active')
        action = _stop_recording(session, base, log_path, a.wait)
        payload = uelib.result(
            'ok', ok=True, session_id=session['session_id'], actions=[action],
            recording_state=session['recording_state'],
        )
    except Exception as error:
        return _recording_failure(
            a, error, session, ['record-stop', '--session', a.session]
        )
    if a.json: uelib.print_json(payload)
    else: print(f"record-stop: confirmed session={session['session_id']}")
    return 0


def _wait_recording_duration(session: dict, duration: int) -> None:
    config = session.get('recording_config') or {}
    fps = max(1, int(config.get('fps') or 30))
    encoder_preroll = max(0.10, 2.0 / fps)
    end_time = time.monotonic() + duration + encoder_preroll
    while time.monotonic() < end_time:
        time.sleep(min(0.25, end_time - time.monotonic()))
    candidate, detail, absent = _session_process_state(session)
    if absent or candidate is None:
        raise RecordingError('recording-session', detail)


def cmd_record_clip(a) -> int:
    session: dict | None = None
    base: str | None = None
    log_path: Path | None = None
    recorder_started = False
    internal_path: Path | None = None
    duration = a.duration
    try:
        duration = _validate_recording_range(
            duration, 1, 60, 'recording duration'
        )
        session = _read_session(a.session)
        session, base, log_path = _load_recording_session(a, session)
        if (session.get('recording_state') or {}).get('active'):
            raise RecordingError(
                'record-clip',
                'recording is already active; use record-save for the current '
                'ring or record-stop before starting a forward clip',
            )
        if not _recording_config_is_managed(session['recording_config']):
            raise RecordingError(
                'recording-capability',
                'session predates managed keyframe timing; relaunch it with '
                '--rc-capability recording',
            )
        start_action = _start_recording(
            session, base, log_path, 60, a.wait
        )
        recorder_started = True
        _wait_recording_duration(session, duration)
        save_action, artifact, internal_path = _save_recording(
            session, base, log_path, duration, a.output, a.finalize_wait,
            wait_for_history=True,
        )
        stop_action = _stop_recording(session, base, log_path, a.wait)
        recorder_started = False
        payload = uelib.result(
            'ok', ok=True, session_id=session['session_id'],
            actions=[start_action, save_action, stop_action],
            artifacts=[artifact], recording_state=session['recording_state'],
        )
    except Exception as error:
        if recorder_started and session and base and log_path:
            try:
                _stop_recording(session, base, log_path, 10)
            except Exception:
                pass
        retry = [
            'record-clip', '--session', a.session,
            '--duration', str(duration),
        ]
        if a.output:
            retry.extend(['--output', a.output])
        return _recording_failure(
            a, error, session, retry,
            pending_internal_path=str(internal_path) if internal_path else None,
        )
    if a.json: uelib.print_json(payload)
    else: print(f'file: {artifact["path"]}')
    return 0


def cmd_record(a) -> int:
    a.mode = 'game'
    a.headless = not a.visible
    a.lock_input = bool(a.visible and a.lock_input)
    session_payload: dict | None = None
    session: dict | None = None
    base: str | None = None
    log_path: Path | None = None
    recorder_started = False
    recorder_stopped = False
    cleanup_done = False
    succeeded = False
    error: Exception | None = None
    try:
        duration = _validate_recording_range(a.duration, 1, 60, 'recording duration')
        capabilities = {'recording'}
        if a.camera:
            # Grant sequence alongside camera so the resolved policy (default
            # auto) can escalate, but never force eager control here: stopping
            # level sequences freezes the scene motion a recording exists to
            # prove. Explicit --take-camera-control / --preserve-sequences
            # still select eager or strict preservation.
            capabilities.update({'camera', 'sequence'})
        rc, session_payload, _ = _launch_session(
            a, capabilities, emit=False, capture_owner=True
        )
        if rc != 0 or not session_payload or not session_payload.get('ok'):
            if a.json: uelib.print_json(session_payload or uelib.result('failed', ok=False))
            else: print(f'failed: step=launch body="{(session_payload or {}).get("error", "launch failed")}"')
            return rc or 1
        if a.dry_run:
            if a.json: uelib.print_json(session_payload)
            else: print(f"args: {' '.join(session_payload['launch']['argv'][1:])}")
            return 0
        session = _read_session(session_payload['launch']['session_file'])
        host = resolve_rc_host(a.rc_host)
        base = f'http://{host}:{a.rc_port}'
        log_path = Path(session['recording_log_path'])
        if not probe_world_context(base, time.monotonic() + a.lock_wait):
            raise RecordingError('recording-world', f'{WORLD_CTX} did not become available')
        start_action = _start_recording(session, base, log_path, 60, a.lock_wait)
        recorder_started = True
        _wait_recording_duration(session, duration)
        encoder_deadline = time.monotonic() + a.finalize_wait
        while True:
            try:
                save_action, artifact, _ = _save_recording(
                    session, base, log_path, duration, a.output,
                    max(1.0, encoder_deadline - time.monotonic()),
                    wait_for_history=True,
                )
                break
            except RecordingError as save_error:
                # Some hardware paths accept frames before their first encoded
                # H.264 sample is ready. Empty saves are non-destructive, so let
                # the managed ring buffer warm up within the existing finalization
                # bound. All other recorder failures remain immediate.
                remaining = encoder_deadline - time.monotonic()
                if ('no encoded H.264 video samples' not in str(save_error)
                        or remaining <= 0):
                    raise
                time.sleep(min(5.0, remaining))
        stop_action = _stop_recording(session, base, log_path, a.lock_wait)
        recorder_stopped = True
        session_payload.setdefault('actions', []).extend(
            [start_action, save_action, stop_action]
        )
        session_payload['artifacts'] = [artifact]
        if not a.keep_running:
            cleaned, detail = _cleanup_capture_session(a, session_payload)
            cleanup_done = True
            if not cleaned:
                raise RecordingError('recording-cleanup', detail)
            session_payload['actions'].append(
                {'type': 'cleanup', 'status': 'verified', 'detail': detail}
            )
        succeeded = True
    except Exception as caught:
        error = caught
    finally:
        if recorder_started and not recorder_stopped and session and base and log_path:
            try:
                _stop_recording(session, base, log_path, 10)
            except Exception:
                pass
        if (session_payload and session_payload.get('ok') and not a.dry_run
                and not cleanup_done and (not succeeded or not a.keep_running)):
            _cleanup_capture_session(a, session_payload)
            cleanup_done = True
    if error:
        return _recording_failure(a, error, None)
    if a.json: uelib.print_json(session_payload)
    else: print(f'file: {artifact["path"]}')
    return 0


def _context_client(a):
    uelib.validate_nonnegative(a.wait, 'wait')
    return uecontext.connect(sys.modules[__name__], a)


def _selected_context(client, a):
    target = client.wait_target(getattr(a, 'context', 'auto'),
                                getattr(a, 'pie_world', None), a.wait)
    expected = getattr(a, 'map', None)
    if expected and expected.startswith('/Game/') and target['map'].casefold() != expected.split('.', 1)[0].casefold():
        client.error('the live map does not match --map', expected_map=expected, context=target)
    return target


def _require_capability(client, capability):
    if client.session and capability not in client.session.get('rc_capabilities', []):
        raise uelib.ResolutionError(f'missing startup capability: {capability}', status='failed', exit_code=1, details={'remediation': {
            'code': 'rc-capability-required', 'required_rc_capabilities': [capability],
            'relaunch_args': ['--rc-capability', capability], 'safe_to_auto_retry': False,
        }})


def _context_failure(a, error, capabilities):
    if isinstance(error, uelib.ResolutionError):
        return _emit_failure(a, error, status=error.status, exit_code=error.exit_code,
                             candidates=error.candidates)
    remediation = _rc_capability_remediation(error, capabilities, allow_console=True)
    # Direct gameplay placement retains its public (ok, step, detail) interface.
    # Unwrap only its known steps so an exact RC denial still gets remediation.
    step, separator, detail = str(error).partition(': ')
    if remediation is None and separator:
        remediation = _camera_failure_remediation(step, detail)
    return _emit_failure(a, error, status='failed', remediation=remediation)


def _capture_target(client, target, width, height, timeout, output=None):
    runtime_dir = (_runtime_dir_for_session(client.session) if client.session
                   else _runtime_dir_for_process(client.process))
    staged = client.screenshot(target, width, height, runtime_dir / 'captures', timeout)
    destination = staged
    if output:
        requested = Path(output).expanduser().resolve()
        destination = requested if requested.suffix.casefold() == '.png' else requested / staged.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination != staged:
            shutil.copy2(staged, destination)
    return {'type': 'screenshot', 'path': str(destination), 'resolution': f'{width}x{height}'}


def cmd_capture(a) -> int:
    if a.mode == 'game':
        a.headless = a.headless or not a.visible
    payload = None
    cleanup_done = False
    capture_succeeded = False
    try:
        capabilities = {'capture'}
        if a.camera or a.bugitgo:
            capabilities.update(('camera', 'sequence'))
            a.take_camera_control = True
        code, payload, _ = _launch_session(a, capabilities, emit=False, capture_owner=True)
        if code or not payload or not payload.get('ok'):
            if a.json: uelib.print_json(payload)
            else: print(f'failed: {payload}')
            return code or 1
        if not a.dry_run:
            a.session = payload['launch']['session_file']
            a.wait = a.lock_wait
            a.context = 'editor' if a.mode == 'editor' else 'game'
            a.pie_world = None
            client = _context_client(a)
            target = _selected_context(client, a)
            width, height = (int(v) for v in payload['resolved']['resolution'].split('x'))
            artifact = _capture_target(client, target, width, height, a.capture_wait, a.output)
            payload.update(context=target, artifacts=[artifact])
            if a.compare_to:
                result = ssim_compare(a.compare_to, artifact['path'])
                payload['comparison'] = {**result, 'verdict': ssim_verdict(result['score'])}
            if not a.keep_running:
                ok, detail = _cleanup_capture_session(a, payload)
                cleanup_done = True
                if not ok:
                    raise RuntimeError(detail)
                payload.setdefault('actions', []).append({'type': 'cleanup', 'status': 'verified'})
        if a.json: uelib.print_json(payload)
        else: print(f"capture: {payload.get('artifacts', payload.get('launch'))}")
        capture_succeeded = True
        return 0
    except Exception as error:
        return _context_failure(a, error, ['capture', 'inspect'])
    finally:
        if payload and payload.get('ok') and not a.dry_run and not cleanup_done:
            if not a.keep_running or not capture_succeeded:
                _cleanup_capture_session(a, payload)


# ---------- move-camera -----------------------------------------------------

def cmd_move_camera(a) -> int:
    started = time.monotonic()
    try:
        camera = uelib.validate_camera((a.x, a.y, a.z, a.pitch, a.yaw, a.roll))
        client = _context_client(a)
        target = _selected_context(client, a)
        _require_capability(client, 'camera')
        if a.take_camera_control:
            _require_capability(client, 'sequence')
        action = client.move(target, camera, a.take_camera_control)
        payload = uelib.result('ok', ok=True, action='move-camera',
                               context=target,
                               elapsed=round(time.monotonic() - started, 2),
                               port=urlparse(client.base).port,
                               actions=[action], take_camera_control=a.take_camera_control)
        if a.json: uelib.print_json(payload)
        else: print(f'applied: {action}')
        return 0
    except Exception as error:
        return _context_failure(a, error, ['camera', 'sequence'] if a.take_camera_control else ['camera'])


# ---------- viewpos ---------------------------------------------------------

def cmd_viewpos(a) -> int:
    try:
        client = _context_client(a)
        target = _selected_context(client, a)
        view = client.view(target)
        client.ensure_target(target)
        payload = uelib.result('ok', ok=True, target=view['target'],
                               view={k: v for k, v in view.items() if k != 'target'},
                               actor_transform=None, context=target)
        if view['target']:
            try:
                location = client.value(view['target'], 'K2_GetActorLocation')
                rotation = client.value(view['target'], 'K2_GetActorRotation')
                if isinstance(location, dict) and isinstance(rotation, dict):
                    payload['actor_transform'] = {'location': location, 'rotation': rotation}
            except requests.RequestException:
                pass  # Actor-transform reads require the separate camera capability.
        if a.json: uelib.print_json(payload)
        else: print(f"viewpos: {view} context={target}")
        return 0
    except Exception as error:
        return _context_failure(a, error, ['inspect'])


def cmd_play(a) -> int:
    try:
        if not a.session and not a.pid:
            raise uelib.ResolutionError('play/end-play require --session or --pid')
        client = _context_client(a)
        if client.mode != 'editor':
            client.error('play/end-play require an editor process')
        _require_capability(client, 'play')
        state = client.play(a.cmd == 'play', a.wait)
        payload = uelib.result('ok', ok=True, action=a.cmd, pid=client.pid,
                               process_mode=client.mode, **state)
        if a.json: uelib.print_json(payload)
        else: print(f'{a.cmd}: {state}')
        return 0
    except Exception as error:
        return _context_failure(a, error, ['play', 'inspect'])


# ---------- input-lock ------------------------------------------------------

def apply_input_lock_command(map_path: str, unlock: bool, rc_host_arg: str,
                             rc_port: int, wait_s: int, mouse_lock: str,
                             flush_input: bool) -> int:
    rc_host = resolve_rc_host(rc_host_arg)
    base = f'http://{rc_host}:{rc_port}'
    deadline = time.monotonic() + wait_s
    start = time.monotonic()

    if not wait_remote_control_live(base, deadline):
        print(f'failed: step=liveness body="server did not come up within {wait_s}s (host={rc_host})"')
        return 1

    try:
        pc = set_game_input_lock(base, map_path, not unlock, mouse_lock, flush_input)
    except requests.RequestException as e:
        print(f'failed: step=object-call body="{e}"')
        return 1

    elapsed = round(time.monotonic() - start, 2)
    state = 'unlocked' if unlock else 'locked'
    mode = 'GameOnly' if unlock else 'UIOnly'
    print(f'applied: input={state} mode={mode} player-controller="{pc}" elapsed={elapsed}s port={rc_port}')
    return 0


def cmd_input_lock(a) -> int:
    try:
        client = _context_client(a)
        if client.mode == 'editor':
            client.error('input locking is unsupported in editor processes, including PIE')
        target = _selected_context(client, a)
        _require_capability(client, 'input')
        pc = set_game_input_lock(client.base, target['map'], not a.unlock,
                                 a.mouse_lock, not a.no_flush)
        client.ensure_target(target)
        payload = uelib.result('ok', ok=True, action='input-lock', context=target,
                               state='unlocked' if a.unlock else 'locked', player_controller=pc,
                               port=urlparse(client.base).port)
        if a.json: uelib.print_json(payload)
        else: print(f"input: {payload['state']}")
        return 0
    except Exception as error:
        return _context_failure(a, error, ['input', 'inspect'])


# ---------- screenshot ------------------------------------------------------

def cmd_screenshot(a) -> int:
    try:
        width, height = uelib.parse_resolution(a.resolution)
        client = _context_client(a)
        target = _selected_context(client, a)
        _require_capability(client, 'capture')
        artifact = _capture_target(client, target, width, height, a.wait, a.output)
        payload = uelib.result('ok', ok=True, action='screenshot', file=artifact['path'],
                               resolution=artifact['resolution'], artifacts=[artifact], context=target,
                               port=urlparse(client.base).port)
        if a.compare_to:
            comparison = ssim_compare(a.compare_to, artifact['path'])
            payload['comparison'] = {**comparison, 'score': round(comparison['score'], 4),
                                     'verdict': ssim_verdict(comparison['score']),
                                     'baseline': a.compare_to, 'current': artifact['path']}
        if a.json: uelib.print_json(payload)
        else: print(f"file: {artifact['path']}")
        return 0
    except Exception as error:
        return _context_failure(a, error, ['capture', 'inspect'])


# ---------- compare ---------------------------------------------------------

def cmd_compare(a) -> int:
    try:
        r = ssim_compare(a.baseline, a.current)
    except Exception as e:
        return _emit_failure(a, e, status='ssim')
    score = round(r['score'], 4)
    verdict = ssim_verdict(r['score'])
    if a.json:
        uelib.print_json(uelib.result('ok', ok=True, action='compare',
                                      comparison={**r, 'score': score, 'verdict': verdict,
                                                  'baseline': a.baseline, 'current': a.current}))
    else:
        print(f'ssim: score={score} size={r["width"]}x{r["height"]} '
              f'baseline="{a.baseline}" current="{a.current}"')
        print(f'verdict: {verdict}')
    return 0


# ---------- argparse / dispatch --------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog='ue-run.py',
        description='Drive Unreal Engine launch + RemoteControl HTTP API.',
    )
    sub = p.add_subparsers(dest='cmd', required=True)

    def add_launch_options(parser: argparse.ArgumentParser, *, include_mode: bool = True,
                           sequence_policy_group: bool | None = None) -> None:
        if include_mode:
            parser.add_argument('--mode', choices=['editor', 'game'], required=True)
        engine = parser.add_mutually_exclusive_group()
        engine.add_argument('--exe')
        engine.add_argument('--engine-root')
        parser.add_argument('--configuration', choices=['development', 'debug'], default='development')
        project = parser.add_mutually_exclusive_group()
        project.add_argument('--project')
        project.add_argument('--project-query')
        parser.add_argument('--search-root', action='append', default=[])
        map_group = parser.add_mutually_exclusive_group()
        map_group.add_argument('--map')
        map_group.add_argument('--map-query')
        parser.add_argument('--resx', type=int, default=1920)
        parser.add_argument('--resy', type=int, default=1080)
        parser.add_argument('--resolution', help='720p, 1080p, 1440p, 4k, or WxH')
        parser.add_argument('--recording-resolution', choices=['720p', '1080p'],
                            default='1080p')
        parser.add_argument('--recording-fps', type=int, default=30)
        parser.add_argument('--recording-bitrate-mbps', '--recording-bitrate',
                            dest='recording_bitrate_mbps', type=int, default=20,
                            help='recording bitrate in Mbps (1-20)')
        parser.add_argument('--window', choices=['windowed', 'fullscreen', 'windowedFullscreen'],
                            default='windowed')
        parser.add_argument('--bugitgo', help='legacy editor camera: "X Y Z Pitch Yaw Roll"; uses verified API placement')
        parser.add_argument('--camera', type=float, nargs=6,
                            metavar=('X', 'Y', 'Z', 'PITCH', 'YAW', 'ROLL'))
        if include_mode if sequence_policy_group is None else sequence_policy_group:
            camera_control = parser.add_mutually_exclusive_group()
            camera_control.add_argument('--take-camera-control', action='store_true',
                                        help='stop active level sequences before moving the camera')
            camera_control.add_argument('--preserve-sequences', action='store_true',
                                        help='preserve active level sequences while moving the camera')
        else:
            parser.add_argument('--take-camera-control', action='store_true',
                                help='capture camera placement always takes control when a camera is requested')
        gpu = parser.add_mutually_exclusive_group()
        gpu.add_argument('--gpu-vendor', choices=['nvidia', 'amd', 'intel'])
        gpu.add_argument('--graphics-adapter', type=int)
        display = parser.add_mutually_exclusive_group()
        display.add_argument('--headless', action='store_true')
        display.add_argument('--visible', action='store_true')
        parser.add_argument('--crash-mode', choices=['normal', 'monitored-no-dialog', 'immediate'],
                            default='monitored-no-dialog')
        parser.add_argument('--monitor-seconds', type=int, default=10)
        parser.add_argument('--lock-input', action='store_true')
        parser.add_argument('--rc-port', type=int, default=30010)
        parser.add_argument('--rc-ws-port', type=int, default=30020)
        parser.add_argument('--rc-host', default='127.0.0.1')
        parser.add_argument('--rc-capability', action='append', default=[],
                            choices=['inspect', 'camera', 'sequence', 'capture', 'recording', 'input', 'play'],
                            help='startup permission; inspect/capture are baseline, play is editor-only, recording/input are game-only')
        parser.add_argument('--lock-wait', type=int, default=120)
        parser.add_argument('--mouse-lock',
                            choices=['DoNotLock', 'LockOnCapture', 'LockAlways', 'LockInFullscreen'],
                            default='DoNotLock')
        parser.add_argument('--no-flush', action='store_true')
        parser.add_argument('--dry-run', action='store_true')
        parser.add_argument('--json', action='store_true')
        parser.add_argument('--launch-args', nargs=argparse.REMAINDER, default=[], metavar='ARG')

    pp = sub.add_parser('preflight', help='Resolve and validate without launching or editing.')
    add_launch_options(pp)
    pp.set_defaults(func=cmd_preflight)

    pl = sub.add_parser('launch', help='Resolve and spawn the editor/game detached.')
    add_launch_options(pl)
    pl.set_defaults(func=cmd_launch)

    pcap = sub.add_parser('capture', help='Launch game or visible editor, capture a verified PNG, and clean up.')
    add_launch_options(pcap, include_mode=False)
    pcap.add_argument('--mode', choices=['game', 'editor'], default='game')
    pcap.add_argument('--output')
    pcap.add_argument('--compare-to')
    pcap.add_argument('--capture-wait', type=int, default=30)
    pcap.add_argument('--keep-running', action='store_true')
    pcap.set_defaults(func=cmd_capture, mode='game')


    prec = sub.add_parser('record', help='Launch, record an MP4, verify, and clean up.')
    add_launch_options(prec, include_mode=False, sequence_policy_group=True)
    prec.add_argument('--duration', type=int, default=10)
    prec.add_argument('--output')
    prec.add_argument('--finalize-wait', type=int, default=60)
    prec.add_argument('--keep-running', action='store_true')
    prec.set_defaults(func=cmd_record, mode='game')

    prs = sub.add_parser('record-start', help='Start a session-owned recording ring buffer.')
    prs.add_argument('--session', required=True)
    prs.add_argument('--buffer-seconds', type=int, default=60)
    prs.add_argument('--rc-host', default='127.0.0.1')
    prs.add_argument('--wait', type=int, default=60)
    prs.add_argument('--json', action='store_true')
    prs.set_defaults(func=cmd_record_start)

    prsave = sub.add_parser('record-save', help='Save a verified MP4 while recording continues.')
    prsave.add_argument('--session', required=True)
    prsave.add_argument('--duration', type=int, default=10)
    prsave.add_argument('--output')
    prsave.add_argument('--rc-host', default='127.0.0.1')
    prsave.add_argument('--wait', type=int, default=60)
    prsave.add_argument('--finalize-wait', type=int, default=60)
    prsave.add_argument('--json', action='store_true')
    prsave.set_defaults(func=cmd_record_save)

    prclip = sub.add_parser(
        'record-clip',
        help='Record a verified forward-duration MP4 and leave Unreal running.',
    )
    prclip.add_argument('--session', required=True)
    prclip.add_argument('--duration', type=int, default=10)
    prclip.add_argument('--output')
    prclip.add_argument('--rc-host', default='127.0.0.1')
    prclip.add_argument('--wait', type=int, default=60)
    prclip.add_argument('--finalize-wait', type=int, default=60)
    prclip.add_argument('--json', action='store_true')
    prclip.set_defaults(func=cmd_record_clip)

    prstop = sub.add_parser('record-stop', help='Stop recording and discard unsaved frames.')
    prstop.add_argument('--session', required=True)
    prstop.add_argument('--rc-host', default='127.0.0.1')
    prstop.add_argument('--wait', type=int, default=60)
    prstop.add_argument('--json', action='store_true')
    prstop.set_defaults(func=cmd_record_stop)
    pst = sub.add_parser('stop', help='Stop an identity-verified ue-run session.')
    pst.add_argument('--session', required=True)
    pst.add_argument('--force', action='store_true')
    pst.add_argument('--json', action='store_true')
    pst.set_defaults(func=cmd_stop)

    pprep = sub.add_parser('prepare', help='Preview or apply explicit persistent plugin setup.')
    pprep.add_argument('--project', required=True)
    pprep.add_argument('--apply', action='store_true')
    setup = pprep.add_mutually_exclusive_group()
    setup.add_argument('--recording', action='store_true')
    setup.add_argument('--editor', action='store_true')
    pprep.add_argument('--json', action='store_true')
    pprep.set_defaults(func=cmd_prepare)

    pm = sub.add_parser('move-camera', help='Apply a 6DOF camera move via RC.')
    pm.add_argument('--x', type=float, required=True)
    pm.add_argument('--y', type=float, required=True)
    pm.add_argument('--z', type=float, required=True)
    pm.add_argument('--pitch', type=float, required=True)
    pm.add_argument('--yaw', type=float, required=True)
    pm.add_argument('--roll', type=float, required=True)
    pm.add_argument('--map')
    pm.add_argument('--rc-port', type=int, default=30010)
    pm.add_argument('--rc-host', default='127.0.0.1')
    pm.add_argument('--wait', type=int, default=60)
    pm.add_argument('--take-camera-control', action='store_true')
    pm.add_argument('--json', action='store_true')
    pm.set_defaults(func=cmd_move_camera)

    pv = sub.add_parser('viewpos', help='Read current camera view position via RC.')
    pv.add_argument('--map', help='optional expected map')
    pv.add_argument('--rc-port', type=int, default=30010)
    pv.add_argument('--rc-host', default='127.0.0.1')
    pv.add_argument('--wait', type=int, default=60)
    pv.add_argument('--json', action='store_true')
    pv.set_defaults(func=cmd_viewpos)

    pil = sub.add_parser('input-lock',
                         help='Toggle UI-only input lock for a visible game window via RC.')
    pil.add_argument('--map',
                     help='expected UE content path; the live player controller is discovered at runtime')
    pil.add_argument('--unlock', action='store_true',
                     help='restore game-only input instead of locking input')
    pil.add_argument('--mouse-lock',
                     choices=['DoNotLock', 'LockOnCapture', 'LockAlways', 'LockInFullscreen'],
                     default='DoNotLock',
                     help='EMouseLockMode passed to SetInputMode_UIOnlyEx')
    pil.add_argument('--no-flush', action='store_true',
                     help='do not flush pressed keys while toggling input mode')
    pil.add_argument('--rc-port', type=int, default=30010)
    pil.add_argument('--rc-host', default='127.0.0.1')
    pil.add_argument('--wait', type=int, default=60)
    pil.add_argument('--json', action='store_true')
    pil.set_defaults(func=cmd_input_lock)

    ps = sub.add_parser('screenshot', help='Capture and verify the selected editor, PIE, or game viewport through RC.')
    ps.add_argument('--resolution', default='1920x1080')
    ps.add_argument('--rc-port', type=int, default=30010)
    ps.add_argument('--rc-host', default='127.0.0.1')
    ps.add_argument('--wait', type=int, default=60)
    ps.add_argument('--compare-to')
    ps.add_argument('--output')
    ps.add_argument('--map', help='optional expected live map')
    ps.add_argument('--json', action='store_true')
    ps.set_defaults(func=cmd_screenshot)

    pa = sub.add_parser('attach', help='Attach to a running Unreal process read-only.')
    pa.add_argument('--pid', type=int, help='exact process id to attach to')
    pa.add_argument('--hint', action='append',
                    help='text derived from the user request or screenshot; may repeat')
    pa.add_argument('--project', help='expected .uproject path')
    pa.add_argument('--map', help='expected /Game/... map path or level name')
    pa.add_argument('--rc-port', type=int,
                    help='RemoteControl HTTP port; defaults to command-line override or 30010')
    pa.add_argument('--rc-host', default='127.0.0.1')
    pa.add_argument('--wait', type=int, default=10)
    pa.add_argument('--json', action='store_true')
    pa.set_defaults(func=cmd_attach)

    pc = sub.add_parser('compare', help='Compare two PNGs via SSIM.')
    pc.add_argument('--baseline', required=True)
    pc.add_argument('--current', required=True)
    pc.add_argument('--json', action='store_true')
    # SSIM comparison is deliberately portable: it reads two PNGs and never
    # touches a process, a session, or RemoteControl.
    pc.set_defaults(func=cmd_compare, offline=True)

    for command in ('play', 'end-play'):
        parser = sub.add_parser(command, help='Begin or end PIE in an identity-verified editor.')
        parser.add_argument('--rc-host', default='127.0.0.1')
        parser.add_argument('--wait', type=int, default=60)
        parser.add_argument('--json', action='store_true')
        parser.set_defaults(func=cmd_play)
    for name in ('attach', 'viewpos', 'move-camera', 'screenshot', 'input-lock', 'play', 'end-play'):
        parser = sub.choices[name]
        parser.add_argument('--session', help='managed session ID or absolute session file path')
        if '--pid' not in parser._option_string_actions:
            parser.add_argument('--pid', type=int, help='exact Unreal process identity')
        if '--rc-port' not in parser._option_string_actions:
            parser.add_argument('--rc-port', type=int)
        parser.set_defaults(rc_port=None)
        parser.add_argument('--context', choices=['auto', 'editor', 'pie', 'game'], default='auto',
                            help='auto prefers live PIE in an editor, otherwise the active editor viewport or standalone game')
        parser.add_argument('--pie-world', help='exact live client-world object path from needs-choice')
    return p


def main(argv=None) -> None:
    a = build_parser().parse_args(argv)
    if os.name != 'nt' and not getattr(a, 'offline', False):
        # Launching, attaching, driving, and stopping an Unreal session all go
        # through Win32 process APIs and PowerShell. Say so here rather than
        # failing later inside a half-run command.
        sys.exit(_emit_failure(
            a, 'ue-run requires native Windows; only `compare` runs off Windows',
            status='unsupported-platform', exit_code=uelib.EXIT_INVALID))
    try:
        code = a.func(a)
    except uelib.ResolutionError as e:
        code = _emit_failure(a, e, status=e.status, exit_code=e.exit_code,
                             candidates=e.candidates)
    except Exception as e:
        code = _emit_failure(a, e)
    sys.exit(code)


if __name__ == '__main__':
    main()
