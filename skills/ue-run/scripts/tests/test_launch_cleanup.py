# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import contextlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


SCRIPT_DIR = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('ue_run_launch_cleanup_tests', SCRIPT_DIR / 'ue-run.py')
run = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = run
spec.loader.exec_module(run)
lib = run.uelib
WRITE_SESSION = lib.write_session

SESSION_ID = 'a' * 32
HOLDER_ID = 'c' * 32


def launch_spec(project: Path, runtime_dir: Path) -> dict:
    return {
        'executable': Path('Engine/Binaries/Win64/UnrealEditor.exe'),
        'executable_launch': 'UnrealEditor.exe',
        'engine_root': Path('.'),
        'project': project,
        'project_launch': str(project),
        'runtime_dir': runtime_dir,
        'map': '/Game/Maps/Test',
        'width': 1280, 'height': 720, 'headless': True,
        'camera': None, 'camera_sequence_policy': 'not-applicable',
        'capabilities': ['capture', 'inspect'],
        'recording_config': None, 'recording_log_path': None,
        'binary_validation': {'status': 'ok'}, 'warnings': [],
        'session_id': SESSION_ID,
        'argv': [str(project), '-game', f'-ue-run-session={SESSION_ID}'],
    }


class FakeProcess:
    """The Popen object of a launched Unreal process."""

    def __init__(self, pid: int = 4242, *, dies_on_kill: bool = True):
        self.pid = pid
        self.returncode = None
        self.dies_on_kill = dies_on_kill
        self.killed = False

    def poll(self):
        return self.returncode

    def kill(self):
        self.killed = True
        if self.dies_on_kill:
            self.returncode = 1

    def wait(self, timeout=None):
        if self.returncode is None:
            raise run.subprocess.TimeoutExpired('UnrealEditor.exe', timeout)
        return self.returncode


def powershell(returncode: int = 0, stdout: str = '', stderr: str = ''):
    return run.subprocess.CompletedProcess([], returncode, stdout, stderr)


class StateTestCase(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.project = self.root / 'Project With Spaces' / 'Sample.uproject'
        self.runtime_dir = lib.runtime_dir(self.project, None)

    def blocked(self, name: str) -> Path:
        """A location no write can reach: its parent is a regular file."""
        blocker = self.root / name
        blocker.write_text('', encoding='utf-8')
        return blocker / 'ue-run'


class SessionStorageTests(StateTestCase):
    def test_locates_project_record_by_live_marker_and_by_absolute_path(self):
        path = lib.write_session(self.runtime_dir, {
            'session_id': SESSION_ID, 'project': str(self.project), 'pid': 7,
        })
        self.assertEqual(path, self.project.parent / 'Saved' / 'ue-run' / 'sessions' / f'{SESSION_ID}.json')
        live = {'Pid': 7, 'CommandLine': f'UnrealEditor.exe "{self.project}" -ue-run-session={SESSION_ID}'}
        with mock.patch.object(run, '_list_unreal_processes', return_value=[live]):
            self.assertEqual(run._read_session(SESSION_ID)['pid'], 7)
        with mock.patch.object(run, '_list_unreal_processes', return_value=[]):
            self.assertEqual(run._read_session(str(path))['pid'], 7)
            with self.assertRaisesRegex(lib.ResolutionError, 'absolute session_file path'):
                run._read_session(SESSION_ID)
        lib.remove_session(self.runtime_dir, SESSION_ID)
        self.assertFalse(path.exists())

    def test_engine_only_session_resolves_from_executable(self):
        executable = self.root / 'Engine' / 'Binaries' / 'Win64' / 'UnrealEditor.exe'
        version = self.root / 'Engine' / 'Build' / 'Build.version'
        version.parent.mkdir(parents=True)
        version.touch()
        runtime_dir = lib.runtime_dir(None, self.root)
        path = lib.write_session(runtime_dir, {'session_id': SESSION_ID, 'engine_root': str(self.root), 'pid': 8})
        self.assertEqual(path.parent, self.root / 'Engine' / 'Saved' / 'ue-run' / 'sessions')
        live = {'Pid': 8, 'ExecutablePath': str(executable), 'CommandLine': f'"{executable}" -ue-run-session={SESSION_ID}'}
        with mock.patch.object(run, '_list_unreal_processes', return_value=[live]):
            self.assertEqual(run._read_session(SESSION_ID)['pid'], 8)

    def test_probe_reports_the_project_location_when_unwritable(self):
        blocked = self.blocked('read-only')
        with self.assertRaises(lib.SessionStorageError) as caught:
            lib.probe_session_storage(blocked)
        self.assertIn(str(blocked / 'sessions'), str(caught.exception))


class ProcessStateTests(unittest.TestCase):
    SESSION = {'pid': 4242, 'session_id': SESSION_ID, 'mode': 'game',
               'executable': 'UnrealEditor.exe', 'project': None}

    def setUp(self):
        # Nothing here may signal a process; a denied query must stop short of it.
        patch = mock.patch.object(run.subprocess, 'run',
                                  side_effect=AssertionError('a process was signalled'))
        patch.start()
        self.addCleanup(patch.stop)

    def query(self, **result):
        return mock.patch.object(run, '_run_powershell', return_value=powershell(**result))

    def test_denied_query_is_never_read_as_exit(self):
        with self.query(returncode=1, stderr='Get-CimInstance : Access denied'):
            with self.assertRaises(run.ProcessInspectionError):
                run._inspect_windows_process(4242)
            candidate, detail, absent = run._session_process_state(self.SESSION)
            self.assertTrue(run._windows_process_exists(4242))
            terminated, stop_detail = run._terminate_verified_session(self.SESSION, True)
        self.assertIsNone(candidate)
        self.assertFalse(absent)
        self.assertIn('Access denied', detail)
        self.assertFalse(terminated)
        self.assertIn('process state unknown', stop_detail)

    def test_unreadable_unreal_process_is_running_not_exited(self):
        record = {'Pid': 4242, 'Name': 'UnrealEditor.exe', 'ExecutablePath': '',
                  'CommandLine': '', 'CreationDate': '2026-10-21T00:00:00Z'}
        with self.query(stdout=json.dumps(record)):
            candidate, detail, absent = run._session_process_state(self.SESSION)
        self.assertIsNone(candidate)
        self.assertFalse(absent)
        self.assertIn('unreadable', detail)

    def test_missing_and_reassigned_pids_are_exit(self):
        reused = {'Pid': 4242, 'Name': 'notepad.exe', 'ExecutablePath': '', 'CommandLine': ''}
        for stdout in ('absent', json.dumps(reused)):
            with self.subTest(stdout=stdout), self.query(stdout=stdout):
                self.assertEqual(run._session_process_state(self.SESSION),
                                 (None, 'process already exited', True))

    def test_failed_enumeration_raises_instead_of_listing_nothing(self):
        with self.query(returncode=1, stderr='Access denied'):
            with self.assertRaisesRegex(RuntimeError, 'Access denied'):
                run._enumerate_unreal_processes()

    def test_enumeration_keeps_unreadable_processes_out_of_identity_matching(self):
        listed = [{'Pid': 1, 'CommandLine': 'Game.uproject', 'IdentityReadable': True},
                  {'Pid': 2, 'Name': 'UnrealEditor.exe', 'CommandLine': '', 'IdentityReadable': False}]
        with self.query(stdout=json.dumps(listed)):
            self.assertEqual([p['Pid'] for p in run._enumerate_unreal_processes()], [1])

    def test_attach_reports_unreadable_processes_instead_of_none_running(self):
        args = run.build_parser().parse_args(['attach', '--json'])
        listed = [{'Pid': 11088, 'Name': 'UnrealEditor.exe', 'CommandLine': '',
                   'CreationDate': '2026-10-21T00:00:00Z', 'IdentityReadable': False}]
        with mock.patch.object(run, '_list_unreal_processes', return_value=listed), \
                mock.patch.object(lib, 'print_json') as emit:
            self.assertEqual(run.cmd_attach(args), 1)
        payload = emit.call_args.args[0]
        self.assertEqual(payload['status'], 'process-list')
        self.assertEqual(payload['unreadable_processes'][0]['pid'], 11088)
        self.assertNotIn('no running', payload['error'])

    # A Git for Windows wrapper around the editor is native Windows, not WSL:
    # its own command line carries the .uproject, so discovery must drop it or
    # attach sees two plausible processes where one editor is running.
    BASH_WRAPPER = {
        'Pid': 7001, 'Name': 'bash.exe',
        'ExecutablePath': r'C:\Program Files\Git\bin\bash.exe',
        'CommandLine': ('bash.exe -lc "UnrealEditor.exe '
                        'C:/Projects/Example/Example.uproject; echo finished"'),
        'CreationDate': '2026-10-21T00:00:00Z', 'WindowTitle': '', 'IdentityReadable': True,
    }
    WRAPPED_EDITOR = {
        'Pid': 7002, 'Name': 'UnrealEditor.exe',
        'ExecutablePath': r'C:\UE\Engine\Binaries\Win64\UnrealEditor.exe',
        'CommandLine': 'UnrealEditor.exe C:/Projects/Example/Example.uproject',
        'CreationDate': '2026-10-21T00:00:01Z', 'WindowTitle': 'Example', 'IdentityReadable': True,
    }

    def test_native_bash_wrapper_is_not_an_unreal_process(self):
        self.assertFalse(run._is_unreal_like(self.BASH_WRAPPER))
        self.assertTrue(run._is_unreal_like(self.WRAPPED_EDITOR))

    def test_attach_selects_the_editor_a_native_bash_wrapper_launched(self):
        args = run.build_parser().parse_args(['attach', '--json'])
        # Stand in for the enumeration's host-process exclusion, which Windows
        # applies, using the predicate that mirrors it.
        listed = [p for p in (self.BASH_WRAPPER, self.WRAPPED_EDITOR) if run._is_unreal_like(p)]
        with mock.patch.object(run, '_list_unreal_processes', return_value=listed), \
                mock.patch.object(run, '_probe_attach_remote', return_value=(False, None, None)), \
                mock.patch.object(run, 'resolve_rc_host', return_value='127.0.0.1'), \
                mock.patch.object(run, 'wait_remote_control_live', return_value=False), \
                mock.patch.object(lib, 'print_json') as emit:
            self.assertEqual(run.cmd_attach(args), 0)
        payload = emit.call_args.args[0]
        self.assertEqual(payload['status'], 'ok')
        self.assertEqual(payload['attach']['pid'], 7002)
        self.assertEqual(payload['attach']['project'], 'C:/Projects/Example/Example.uproject')


class PlatformSupportTests(unittest.TestCase):
    """Launch, session, and attach entry points are native Windows only."""

    def test_session_commands_refuse_to_run_off_windows(self):
        commands = (
            ['launch', '--mode', 'game', '--project', 'Sample.uproject', '--json'],
            ['stop', '--session', SESSION_ID, '--json'],
            ['attach', '--json'],
        )
        for argv in commands:
            with self.subTest(command=argv[0]):
                with mock.patch.object(run.os, 'name', 'posix'), \
                        mock.patch.object(run, '_list_unreal_processes',
                                          side_effect=AssertionError('process query attempted')), \
                        mock.patch.object(run.subprocess, 'Popen',
                                          side_effect=AssertionError('a process was spawned')), \
                        mock.patch.object(lib, 'print_json') as emit:
                    with self.assertRaises(SystemExit) as caught:
                        run.main(argv)
                self.assertEqual(caught.exception.code, lib.EXIT_INVALID)
                payload = emit.call_args.args[0]
                self.assertEqual(payload['status'], 'unsupported-platform')
                self.assertIn('native Windows', payload['error'])

    def test_offline_comparison_still_runs_off_windows(self):
        with mock.patch.object(run, 'cmd_compare', return_value=0) as compare, \
                mock.patch.object(run.os, 'name', 'posix'):
            with self.assertRaises(SystemExit) as caught:
                run.main(['compare', '--baseline', 'a.png', '--current', 'b.png'])
        self.assertEqual(caught.exception.code, 0)
        compare.assert_called_once()

class FailedLaunchTests(StateTestCase):
    """A failed launch must prove its process exited or say how to stop it."""

    def launch(self, *, process=None, write=None, inspect=None, command_line=None,
               listener=None, processes=()):
        process = process or FakeProcess()
        args = run.build_parser().parse_args([
            'launch', '--mode', 'game', '--project', 'Sample.uproject', '--json'])
        if command_line is None:
            command_line = f'"{self.project}" -game -ue-run-session={SESSION_ID}'
        denied = run.ProcessInspectionError('Access is denied')
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(run, '_resolve_launch', return_value=launch_spec(self.project, self.runtime_dir)))
            stack.enter_context(mock.patch.object(run, '_list_unreal_processes', return_value=processes))
            self.spawn = stack.enter_context(
                mock.patch.object(run.subprocess, 'Popen', return_value=process))
            stack.enter_context(mock.patch.object(
                run.subprocess, 'run', side_effect=AssertionError('a process was signalled by PID')))
            stack.enter_context(mock.patch.object(run, '_monitor_early_exit', return_value=0))
            stack.enter_context(mock.patch.object(run, 'resolve_rc_host', return_value='127.0.0.1'))
            stack.enter_context(mock.patch.object(run, 'wait_remote_control_live', return_value=True))
            stack.enter_context(mock.patch.object(
                run, '_call_get_command_line', return_value=command_line or None))
            stack.enter_context(mock.patch.object(
                run, '_inspect_windows_process', side_effect=inspect or denied))
            stack.enter_context(mock.patch.object(run, '_listening_pid', return_value=listener))
            if write is not None:
                stack.enter_context(mock.patch.object(lib, 'write_session', side_effect=write))
            stack.enter_context(mock.patch.object(lib, 'print_json'))
            code, payload, _ = run._launch_session(args)
        self.assertEqual(code, 1)
        return payload, process

    def test_session_write_failure_never_claims_cleanup_it_cannot_prove(self):
        payload, process = self.launch(
            process=FakeProcess(dies_on_kill=False),
            write=PermissionError(13, 'Permission denied'))
        self.assertTrue(process.killed)
        self.assertEqual(payload['step'], 'session-write')
        self.assertTrue(payload['process_retained'])
        self.assertIn('process state unknown', payload['cleanup_detail'])
        retained = payload['retained_process']
        self.assertEqual(retained['pid'], 4242)
        self.assertIn('launched_at', retained)
        self.assertIn('creation_date', retained)
        remediation = payload['remediation']
        self.assertEqual(remediation['code'], 'launch-process-unrecorded')
        self.assertNotIn('stop_args', remediation)
        self.assertIn('4242', remediation['message'])

    def test_retained_process_is_recorded_for_the_emitted_stop_path(self):
        attempts = []

        def write_once_denied(root, payload):
            attempts.append(payload)
            if len(attempts) == 1:
                raise PermissionError(13, 'Permission denied')
            return WRITE_SESSION(root, payload)

        payload, _ = self.launch(process=FakeProcess(dies_on_kill=False), write=write_once_denied)
        self.assertTrue(payload['process_retained'])
        session_file = payload['retained_process']['session_file']
        self.assertEqual(payload['remediation']['stop_args'], ['stop', '--session', session_file, '--force'])
        self.assertTrue(Path(session_file).is_file())
        self.assertEqual(run._read_session(session_file)['pid'], 4242)

    def test_launch_handle_proves_exit_where_process_queries_are_denied(self):
        payload, process = self.launch(write=PermissionError(13, 'Permission denied'))
        self.assertTrue(process.killed)
        self.assertFalse(payload['process_retained'])
        self.assertIn('launch process handle', payload['cleanup_detail'])
        self.assertNotIn('remediation', payload)

    def test_launch_stops_before_spawning_when_no_session_can_be_recorded(self):
        self.runtime_dir = self.blocked('read-only-project')
        payload, _ = self.launch()
        self.spawn.assert_not_called()
        self.assertEqual(payload['step'], 'session-write')
        self.assertFalse(payload['process_started'])

    def test_endpoint_mismatch_names_the_recorded_holder_and_its_stop_path(self):
        other_project = self.root / 'Other' / 'Other.uproject'
        WRITE_SESSION(lib.runtime_dir(other_project, None), {
            'session_id': HOLDER_ID, 'project': str(other_project), 'pid': 777,
        })
        holder = {'Pid': 777, 'Name': 'UnrealEditor.exe', 'ExecutablePath': '',
                  'CommandLine': f'UnrealEditor.exe "{other_project}" -game -ue-run-session={HOLDER_ID}',
                  'CreationDate': '2026-10-21T00:00:00Z'}
        payload, process = self.launch(
            command_line=holder['CommandLine'], processes=[holder],
            inspect=lambda pid: holder if pid == 777 else None)
        self.assertEqual(payload['step'], 'endpoint-identity')
        self.assertIn(f'ue-run session {HOLDER_ID} (PID 777 UnrealEditor.exe)', payload['error'])
        self.assertFalse(payload['process_retained'])
        self.assertEqual(payload['endpoint_holder']['pid'], 777)
        self.assertEqual(payload['endpoint_holder']['creation_date'], holder['CreationDate'])
        remediation = payload['remediation']
        self.assertEqual(remediation['code'], 'rc-port-in-use')
        self.assertEqual(remediation['holder_stop_args'], ['stop', '--session', HOLDER_ID])
        self.assertNotIn('stop_args', remediation)

    def test_unrecorded_holder_is_left_to_the_user_and_own_survivor_gets_stop_args(self):
        def inspect(pid):
            if pid == 555:
                return {'Pid': 555, 'Name': 'UnrealEditor.exe'}
            raise run.ProcessInspectionError('Access is denied')

        payload, _ = self.launch(process=FakeProcess(dies_on_kill=False), command_line='',
                                 inspect=inspect, listener=555)
        self.assertEqual(payload['endpoint_holder']['pid'], 555)
        self.assertNotIn('session_id', payload['endpoint_holder'])
        self.assertTrue(payload['process_retained'])
        remediation = payload['remediation']
        self.assertNotIn('holder_stop_args', remediation)
        self.assertIn('Ask the user', remediation['message'])
        self.assertEqual(remediation['stop_args'],
                         ['stop', '--session', payload['retained_process']['session_file'], '--force'])


if __name__ == '__main__':
    unittest.main()
