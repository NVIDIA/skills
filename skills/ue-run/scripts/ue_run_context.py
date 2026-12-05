# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Remote Control contexts for standalone games, level editing, and PIE.

The entry script supplies its existing HTTP, process identity, and media helpers.
No editor function is called before the endpoint's process mode is established.
"""
from __future__ import annotations

import math
import re
import time
import uuid
from pathlib import Path


EDITOR_LIBRARY = '/Script/UnrealEd.Default__EditorSubsystemBlueprintLibrary'
PIE_LIBRARY = '/Script/EditorScriptingUtilities.Default__EditorLevelLibrary'
SEQUENCE_LIBRARY = '/Script/LevelSequenceEditor.Default__LevelSequenceEditorBlueprintLibrary'
AUTOMATION_LIBRARY = '/Script/FunctionalTesting.Default__AutomationBlueprintFunctionLibrary'
def asset_path(world: str) -> str:
    """Keep the live object path intact elsewhere; normalize only asset identity."""
    return re.sub(r'(?<=/)UEDPIE_\d+_', '', world.split('.', 1)[0])


def optional_path(host, value) -> str | None:
    if value is None or value == '' or value == 'None' or value == 'null':
        return None
    return host._object_path(value, 'returned object')


def process_mode(host, command_line: str, executable: str = '') -> str:
    tokens = {token.casefold() for token in host._tokenize_command_line(command_line)}
    if tokens.intersection({'-game', '-client', '-server'}):
        return 'game'
    if executable and not Path(executable.replace('\\', '/')).name.casefold().startswith('unrealeditor'):
        return 'game'
    return 'editor'


def identity_matches(host, process: dict, remote_command_line: str) -> bool:
    command = process.get('CommandLine') or ''
    marker = re.search(r'-ue-run-session=([0-9a-f]{32})', command, re.I)
    if marker:
        return f'-ue-run-session={marker[1]}'.casefold() in {
            token.casefold() for token in host._tokenize_command_line(remote_command_line)
        }
    expected = [token.casefold() for token in host._tokenize_command_line(command)]
    actual = [token.casefold() for token in host._tokenize_command_line(remote_command_line)]
    if expected and expected[0].endswith('.exe'):
        expected = expected[1:]
    if actual and actual[0].endswith('.exe'):
        actual = actual[1:]
    return bool(expected) and expected == actual


class Client:
    def __init__(self, host, base: str, mode: str, *, pid=None, session=None, process=None):
        self.h = host
        self.base = base
        self.mode = mode
        self.pid = pid
        self.session = session
        self.process = process

    def error(self, message, *, choice=None, **details):
        raise self.h.uelib.ResolutionError(
            message, status='needs-choice' if choice else 'invalid',
            exit_code=3 if choice else 2, candidates=choice or (), details=details,
        )

    def call(self, obj, function, parameters=None, *, timeout=None):
        options = {} if timeout is None else {'timeout': timeout}
        return self.h._object_call(self.base, obj, function, parameters, **options)

    def value(self, obj, function, parameters=None, *, timeout=None):
        return self.h._return_value(self.call(obj, function, parameters, timeout=timeout))

    def subsystem(self, name):
        if self.mode != 'editor':
            self.error('editor subsystems cannot be called in a standalone game')
        value = self.value(EDITOR_LIBRARY, 'GetEditorSubsystem', {'Class': name})
        result = optional_path(self.h, value)
        if not result:
            self.error(f'editor subsystem is not ready: {name}')
        return result

    def worlds(self):
        result = self.value(PIE_LIBRARY, 'GetPIEWorlds', {'bIncludeDedicatedServer': False})
        if not isinstance(result, list):
            raise RuntimeError('GetPIEWorlds did not return an array')
        return [path for value in result if (path := optional_path(self.h, value))]

    def discover(self, context='auto', pie_world=None):
        if pie_world and context not in ('auto', 'pie'):
            self.error('--pie-world requires --context auto or pie')
        target = {'process_mode': self.mode, 'pid': self.pid}
        if self.mode == 'game':
            if context not in ('auto', 'game') or pie_world:
                self.error('this endpoint is a standalone game; use --context game')
            controller = self.h.get_player_controller(self.base)
            if ':PersistentLevel.' not in controller:
                raise RuntimeError('player controller did not identify its live world')
            world = controller.split(':', 1)[0]
            target.update(context='game', world=world, controller=controller)
        else:
            if context == 'game':
                self.error('this endpoint is an editor; use --context editor or pie')
            level = self.subsystem('/Script/LevelEditor.LevelEditorSubsystem')
            playing = bool(self.value(level, 'IsInPlayInEditor'))
            worlds = self.worlds()
            if context == 'pie' or (context == 'auto' and (playing or worlds)):
                if not worlds:
                    self.error('PIE is initializing or has no playable client world')
                if pie_world and pie_world not in worlds:
                    self.error('the requested PIE world no longer exists', available_worlds=worlds)
                if not pie_world and len(worlds) != 1:
                    self.error('multiple PIE client worlds; rerun with --pie-world', choice=worlds)
                world = pie_world or worlds[0]
                controller = self.h.get_player_controller(self.base, world_ctx=world)
                target.update(context='pie', world=world, controller=controller)
            else:
                if playing or worlds:
                    self.error('editor-context operations require PIE to end first',
                               remediation={'command': 'end-play', 'safe_to_auto_retry': False})
                editor = self.subsystem('/Script/UnrealEd.UnrealEditorSubsystem')
                world = optional_path(self.h, self.value(editor, 'GetEditorWorld'))
                key = self.value(level, 'GetActiveViewportConfigKey')
                if not world or not key or key == 'None':
                    self.error('no active level-editor world and viewport are available')
                target.update(context='editor', world=world, viewport=key,
                              level_subsystem=level)
        target['map'] = asset_path(target['world'])
        return target

    def wait_target(self, context='auto', pie_world=None, timeout=60):
        deadline = time.monotonic() + timeout
        while True:
            try:
                return self.discover(context, pie_world)
            except self.h.uelib.ResolutionError as error:
                if error.status == 'needs-choice' or 'requested PIE world' in str(error):
                    raise
                if not any(text in str(error) for text in ('initializing', 'not ready', 'no active')):
                    raise
                if time.monotonic() >= deadline:
                    raise
            except RuntimeError:
                if time.monotonic() >= deadline:
                    raise
            except self.h.requests.HTTPError as error:
                if error.response is None or error.response.status_code not in (400, 404):
                    raise
                if time.monotonic() >= deadline:
                    raise
            time.sleep(0.25)

    def ensure_target(self, target):
        recovery = {'code': 'target-changed', 'action': 'viewpos', 'safe_to_auto_retry': False}
        try:
            current = self.discover(target['context'], target['world'] if target['context'] == 'pie' else None)
        except self.h.uelib.ResolutionError as error:
            error.details.setdefault('initial_target', target)
            error.details.setdefault('remediation', recovery)
            raise
        keys = ('context', 'world', 'viewport', 'controller')
        if any(target.get(key) != current.get(key) for key in keys):
            self.error('the world, player, or active viewport changed during the operation',
                       initial_target=target, current_target=current, remediation=recovery)

    def view(self, target):
        if target['context'] == 'editor':
            response = self.call(target['level_subsystem'], 'GetLevelViewportCameraInfo',
                                 {'ViewportConfigKey': target['viewport']})
            if not response or not response.get('ReturnValue'):
                self.error('the selected editor viewport has no camera')
            location, rotation = response['CameraLocation'], response['CameraRotation']
            actor = None
        else:
            response = self.h.get_view_target(self.base, '', world_ctx=target['world'])
            location, rotation = response['POV']['Location'], response['POV']['Rotation']
            actor = response['Target']
        for value, names in ((location, ('X', 'Y', 'Z')), (rotation, ('Pitch', 'Yaw', 'Roll'))):
            if not isinstance(value, dict) or not all(math.isfinite(float(value[name])) for name in names):
                raise RuntimeError('camera did not return six finite coordinates')
        return {'target': actor, 'location': location, 'rotation': rotation, 'fov': None}

    def editor_control(self, target):
        args = {'ViewportConfigKey': target['viewport']}
        return {
            'pilot_actor': optional_path(self.h, self.value(target['level_subsystem'], 'GetPilotLevelActor', args)),
            'allows_cinematic_control': bool(self.value(target['level_subsystem'], 'GetAllowsCinematicControl', args)),
            'sequence_playing': bool(self.value(SEQUENCE_LIBRARY, 'IsPlaying')),
            'camera_cut_locked': bool(self.value(SEQUENCE_LIBRARY, 'IsCameraCutLockedToViewport')),
        }

    def move(self, target, camera, takeover=False):
        self.ensure_target(target)
        changes = {}
        if target['context'] == 'editor':
            state = self.editor_control(target)
            controlled = state['pilot_actor'] or (state['allows_cinematic_control'] and state['camera_cut_locked'])
            if controlled and not takeover:
                self.error('editor camera is controlled by piloting or Sequencer; use --take-camera-control',
                           controlling_state=state)
            if takeover:
                self.call(SEQUENCE_LIBRARY, 'Pause')
                self.call(SEQUENCE_LIBRARY, 'SetLockCameraCutToViewport', {'bLock': False})
                self.call(target['level_subsystem'], 'EjectPilotLevelActor',
                          {'ViewportConfigKey': target['viewport']})
                changes['previous_control'] = state
                changes['sequence_paused'] = True
                changes['camera_cut_unlocked'] = True
                changes['pilot_ejected'] = bool(state['pilot_actor'])
            self.call(target['level_subsystem'], 'SetLevelViewportCameraInfo', {
                'ViewportConfigKey': target['viewport'],
                'CameraLocation': dict(zip(('X', 'Y', 'Z'), camera[:3])),
                'CameraRotation': dict(zip(('Pitch', 'Yaw', 'Roll'), camera[3:])),
            })
        else:
            ok, step, detail = self.h.apply_camera_direct(
                self.base, target['map'], *camera, takeover, world_ctx=target['world'])
            if not ok:
                raise RuntimeError(f'{step}: {detail}')
        deadline = time.monotonic() + 5
        while True:
            self.ensure_target(target)
            view = self.view(target)
            location_error = max(abs(float(view['location'][axis]) - value)
                                 for axis, value in zip(('X', 'Y', 'Z'), camera[:3]))
            rotation_error = max(self.h._angle_delta(float(view['rotation'][axis]), value)
                                 for axis, value in zip(('Pitch', 'Yaw', 'Roll'), camera[3:]))
            if location_error <= 1 and rotation_error <= 0.5:
                return {'type': 'camera', 'status': 'verified', 'target': target,
                        'view': view, 'changes': changes}
            if time.monotonic() >= deadline:
                raise RuntimeError(f'camera verification failed: location-error={location_error}, rotation-error={rotation_error}')
            time.sleep(0.1)

    def screenshot(self, target, width, height, directory, timeout=60):
        self.ensure_target(target)
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        # Unique engine-owned staging filename prevents stale or cross-session matches.
        filename = directory / f'HighresScreenshot-{uuid.uuid4().hex}.png'
        since = time.time()
        deadline = time.monotonic() + timeout
        task = None
        if target['context'] == 'editor':
            task = optional_path(self.h, self.value(AUTOMATION_LIBRARY, 'TakeHighResScreenshot', {
                'ResX': width, 'ResY': height,
                'Filename': str(filename), 'Camera': None,
                'bMaskEnabled': False, 'bCaptureHDR': False, 'Delay': 0.0,
                'bForceGameView': False,
            }, timeout=max(0.1, timeout)))
            if not task or not self.value(task, 'IsValidTask'):
                raise RuntimeError('editor screenshot task was not scheduled')
        else:
            # Filename is generated here, never interpolated from a caller's output.
            path = str(filename)
            self.h.execute_console_command(self.base, f'HighResShot {width}x{height} filename="{path}"',
                                           target['world'])
        while time.monotonic() < deadline:
            self.ensure_target(target)
            if filename.is_file() and filename.stat().st_mtime >= since - 1:
                try:
                    with self.h.Image.open(filename) as image:
                        image.verify()
                    with self.h.Image.open(filename) as image:
                        valid = image.size == (width, height)
                        image.load()
                    if valid and (not task or self.value(task, 'IsTaskDone')):
                        return filename
                except (OSError, self.h.UnidentifiedImageError):
                    pass
            time.sleep(0.25)
        raise RuntimeError('no complete PNG with the requested dimensions was captured before the deadline')

    def play(self, begin, timeout):
        if self.mode != 'editor':
            self.error('play/end-play require an editor process')
        level = self.subsystem('/Script/LevelEditor.LevelEditorSubsystem')
        playing = bool(self.value(level, 'IsInPlayInEditor'))
        changed = playing != begin
        if changed:
            self.call(level, 'EditorRequestBeginPlay' if begin else 'EditorRequestEndPlay')
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            playing = bool(self.value(level, 'IsInPlayInEditor'))
            worlds = self.worlds()
            if begin and playing and worlds:
                try:
                    for world in worlds:
                        self.h.get_player_controller(self.base, world_ctx=world)
                except RuntimeError:
                    pass  # World registration precedes local-player initialization.
                except self.h.requests.HTTPError as error:
                    if error.response is None or error.response.status_code not in (400, 404):
                        raise
                else:
                    return {'playing': True, 'changed': changed, 'worlds': worlds}
            if not begin and not playing and not worlds:
                return {'playing': False, 'changed': changed, 'target': self.wait_target('editor', timeout=max(0, deadline-time.monotonic()))}
            time.sleep(0.25)
        raise RuntimeError('PIE transition timed out; editor retained for inspection')


def connect(host, args):
    session = None
    selected = None
    if getattr(args, 'session', None) and getattr(args, 'pid', None):
        raise host.uelib.ResolutionError('use either --session or --pid')
    if getattr(args, 'session', None):
        session = host._read_session(args.session)
        selected, detail, _ = host._session_process_state(session)
        if not selected:
            raise RuntimeError(detail)
        port = session['rc_port']
        if getattr(args, 'rc_port', None) not in (None, port):
            raise host.uelib.ResolutionError('--rc-port conflicts with the managed session')
    else:
        port = getattr(args, 'rc_port', None) or 30010
        if getattr(args, 'pid', None):
            matches = [p for p in host._enumerate_unreal_processes() if p['Pid'] == args.pid]
            if len(matches) != 1:
                raise RuntimeError('the selected Unreal process does not exist')
            selected = matches[0]
            port = getattr(args, 'rc_port', None) or host._extract_rc_port_from_command_line(selected['CommandLine']) or 30010
    base = f'http://{host.resolve_rc_host(args.rc_host)}:{port}'
    if not host.wait_remote_control_live(base, time.monotonic() + args.wait):
        raise RuntimeError('RemoteControl did not become live')
    command = host._call_get_command_line(base)
    if not command:
        raise RuntimeError('RemoteControl did not return its command line; endpoint identity is unverified')
    if not selected:
        matches = [p for p in host._enumerate_unreal_processes() if identity_matches(host, p, command)]
        if len(matches) != 1:
            raise host.uelib.ResolutionError('endpoint process is ambiguous; specify --pid or --session',
                                            status='needs-choice', exit_code=3,
                                            candidates=[str(p['Pid']) for p in matches])
        selected = matches[0]
    if not identity_matches(host, selected, command):
        raise RuntimeError('RemoteControl endpoint identity does not match the selected process')
    return Client(host, base, process_mode(host, command, selected.get('ExecutablePath') or ''),
                  pid=selected['Pid'], session=session, process=selected)
