# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


SCRIPT_DIR = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('ue_run_editor_tests', SCRIPT_DIR / 'ue-run.py')
run = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = run
spec.loader.exec_module(run)
contexts = run.uecontext
lib = run.uelib


class Engine:
    """Small protocol fixture: returned object names deliberately differ from defaults."""
    def __init__(self):
        self.playing = False
        self.worlds = []
        self.calls = []
        self.key = 'Viewport_Custom'
        self.camera = (1, 2, 3, 4, 5, 6)
        self.pilot = None
        self.cut_lock = False
        self.sequence_playing = False
        self.valid_task = True
        self.task_done = True
        self.moves = 0
        self.timeouts = {}

    def call(self, base, obj, function, parameters=None, **options):
        parameters = parameters or {}
        self.calls.append((obj, function, parameters))
        self.timeouts[function] = options.get('timeout')
        result = None
        if function == 'GetEditorSubsystem':
            result = '/Engine/Transient.CustomEditor:Returned_' + parameters['Class'].split('.')[-1]
        elif function == 'GetPIEWorlds':
            result = self.worlds
        elif function == 'GetEditorWorld':
            result = '/Game/Maps/Edit.Edit'
        elif function == 'IsInPlayInEditor':
            result = self.playing
        elif function == 'GetActiveViewportConfigKey':
            result = self.key
        elif function == 'GetPlayerController':
            world = parameters['WorldContextObject']
            if 'GameEngine' in world:
                world = '/Game/Maps/Game.Game'
            result = world + ':PersistentLevel.ReturnedController_17'
        elif function == 'GetViewTarget':
            result = obj.split(':')[0] + ':PersistentLevel.ReturnedCamera_29'
        elif function in ('GetLevelViewportCameraInfo', 'GetPlayerViewPoint'):
            return {'ReturnValue': True, 'CameraLocation': dict(zip(('X','Y','Z'), self.camera[:3])),
                    'CameraRotation': dict(zip(('Pitch','Yaw','Roll'), self.camera[3:])),
                    'Location': dict(zip(('X','Y','Z'), self.camera[:3])),
                    'Rotation': dict(zip(('Pitch','Yaw','Roll'), self.camera[3:]))}
        elif function == 'GetPilotLevelActor':
            result = self.pilot
        elif function == 'GetAllowsCinematicControl':
            result = True
        elif function == 'IsPlaying':
            result = self.sequence_playing
        elif function == 'IsCameraCutLockedToViewport':
            result = self.cut_lock
        elif function == 'SetLevelViewportCameraInfo':
            self.moves += 1
            self.camera = tuple(parameters['CameraLocation'][axis] for axis in ('X','Y','Z')) + tuple(
                parameters['CameraRotation'][axis] for axis in ('Pitch','Yaw','Roll'))
        elif function == 'Pause':
            self.sequence_playing = False
        elif function == 'SetLockCameraCutToViewport':
            self.cut_lock = parameters['bLock']
        elif function == 'EjectPilotLevelActor':
            self.pilot = None
        elif function == 'EditorRequestBeginPlay':
            self.playing = True
            self.worlds = ['/Game/Maps/UEDPIE_0_Edit.Edit']
        elif function == 'EditorRequestEndPlay':
            self.playing = False
            self.worlds = []
        elif function == 'TakeHighResScreenshot':
            run.Image.new('RGB', (parameters['ResX'], parameters['ResY']), (10, 20, 30)).save(parameters['Filename'])
            result = '/Engine/Transient.ReturnedScreenshotTask_23'
        elif function == 'IsValidTask':
            result = self.valid_task
        elif function == 'IsTaskDone':
            result = self.task_done
        else:
            raise AssertionError(f'unexpected function: {function}')
        return {'ReturnValue': result}


class EditorTests(unittest.TestCase):
    def setUp(self):
        self.engine = Engine()
        self.patch = mock.patch.object(run, '_object_call', side_effect=self.engine.call)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.client = contexts.Client(run, 'http://example', 'editor', pid=123)

    def test_editor_view_is_read_only_and_uses_returned_subsystem(self):
        target = self.client.discover()
        view = self.client.view(target)
        self.assertEqual(target['context'], 'editor')
        self.assertIsNone(view['target'])
        self.assertEqual(view['location'], {'X':1, 'Y':2, 'Z':3})
        self.assertEqual(self.engine.moves, 0)
        self.assertTrue(any(obj.endswith('Returned_LevelEditorSubsystem') and fn == 'GetLevelViewportCameraInfo'
                            for obj, fn, _ in self.engine.calls))

    def test_auto_prefers_pie_then_returns_to_editor(self):
        self.engine.playing = True
        self.engine.worlds = ['/Game/Maps/UEDPIE_7_Edit.Edit']
        target = self.client.discover()
        self.assertEqual(target['context'], 'pie')
        self.assertEqual(target['map'], '/Game/Maps/Edit')
        self.assertIn('UEDPIE_7_', target['world'])
        self.client.view(target)
        self.assertTrue(any(params.get('WorldContextObject') == target['world'] for _, _, params in self.engine.calls))
        self.engine.playing = False
        self.engine.worlds = []
        self.assertEqual(self.client.discover()['context'], 'editor')

    def test_editor_functions_are_never_probed_in_game(self):
        client = contexts.Client(run, 'http://example', 'game')
        self.assertEqual(client.discover()['context'], 'game')
        self.assertFalse(any(fn == 'GetEditorSubsystem' for _, fn, _ in self.engine.calls))
        with self.assertRaises(lib.ResolutionError):
            client.subsystem('/Script/LevelEditor.LevelEditorSubsystem')

    def test_multiple_pie_worlds_require_explicit_selection(self):
        self.engine.playing = True
        self.engine.worlds = ['/Game/UEDPIE_0_A.A', '/Game/UEDPIE_1_A.A']
        with self.assertRaises(lib.ResolutionError) as caught:
            self.client.discover()
        self.assertEqual(caught.exception.status, 'needs-choice')
        self.assertEqual(caught.exception.candidates, self.engine.worlds)
        self.assertEqual(self.client.discover('pie', self.engine.worlds[1])['world'], self.engine.worlds[1])
        with self.assertRaises(lib.ResolutionError):
            self.client.discover('pie', '/Game/UEDPIE_99_A.A')

    def test_pie_initialization_never_falls_back_to_editor(self):
        self.engine.playing = True
        with self.assertRaisesRegex(lib.ResolutionError, 'initializing'):
            self.client.wait_target(timeout=0)
        self.assertFalse(any(fn == 'GetEditorWorld' for _, fn, _ in self.engine.calls))

    def test_explicit_editor_during_pie_has_end_play_recovery(self):
        self.engine.playing = True
        with self.assertRaises(lib.ResolutionError) as caught:
            self.client.discover('editor')
        self.assertEqual(caught.exception.details['remediation']['command'], 'end-play')

    def test_viewport_change_invalidates_target(self):
        target = self.client.discover()
        self.engine.key = 'DifferentViewport'
        with self.assertRaisesRegex(lib.ResolutionError, 'changed'):
            self.client.ensure_target(target)

    def test_disappearing_viewport_retains_initial_target_and_recovery(self):
        target = self.client.discover()
        self.engine.key = None
        with self.assertRaises(lib.ResolutionError) as caught:
            self.client.ensure_target(target)
        self.assertEqual(caught.exception.details['initial_target'], target)
        self.assertEqual(caught.exception.details['remediation']['code'], 'target-changed')

    def test_piloting_is_preserved_without_takeover(self):
        target = self.client.discover()
        self.engine.pilot = '/Game/Maps/Edit.Edit:PersistentLevel.CinematicCamera'
        with self.assertRaisesRegex(lib.ResolutionError, 'controlled'):
            self.client.move(target, (10, 20, 30, 40, 50, 60))
        self.assertEqual(self.engine.moves, 0)
        self.assertIsNotNone(self.engine.pilot)

    def test_takeover_reports_changes_and_verifies_camera(self):
        target = self.client.discover()
        self.engine.pilot = '/Game/Maps/Edit.Edit:PersistentLevel.CinematicCamera'
        self.engine.cut_lock = True
        self.engine.sequence_playing = True
        action = self.client.move(target, (10,20,30,40,50,60), True)
        self.assertEqual(action['status'], 'verified')
        self.assertTrue(action['changes']['pilot_ejected'])
        self.assertFalse(self.engine.sequence_playing)
        self.assertFalse(self.engine.cut_lock)

    def test_editor_screenshot_has_no_camera_or_game_view_override(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.client.screenshot(self.client.discover(), 8, 6, directory, 1)
            with run.Image.open(path) as image:
                self.assertEqual(image.size, (8,6))
            params = next(p for _, fn, p in self.engine.calls if fn == 'TakeHighResScreenshot')
            self.assertIsNone(params['Camera'])
            self.assertFalse(params['bForceGameView'])
            self.assertTrue(any(fn == 'IsTaskDone' for _, fn, _ in self.engine.calls))
            self.assertEqual(self.engine.timeouts['TakeHighResScreenshot'], 1)

    def test_screenshot_stages_in_the_project_and_copies_an_explicit_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            project = root / 'Project With Spaces' / 'Sample.uproject'
            self.client.process = {'CommandLine': f'UnrealEditor.exe "{project}"'}
            target = self.client.discover()
            first = Path(run._capture_target(self.client, target, 8, 6, 1)['path'])
            self.assertEqual(first.parent, project.parent / 'Saved' / 'ue-run' / 'captures')
            output = root / 'other' / 'proof.png'
            second = run._capture_target(self.client, target, 8, 6, 1, str(output))
            self.assertEqual(Path(second['path']), output)
            self.assertEqual(output.read_bytes(), first.read_bytes())

    def test_invalid_screenshot_task_cannot_report_success(self):
        self.engine.valid_task = False
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, 'not scheduled'):
                self.client.screenshot(self.client.discover(), 8, 6, directory, 1)

    def test_incomplete_screenshot_task_times_out(self):
        self.engine.task_done = False
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, 'deadline'):
                self.client.screenshot(self.client.discover(), 8, 6, directory, 0)

    def test_repeated_play_end_play_is_idempotent(self):
        for _ in range(3):
            self.assertTrue(self.client.play(True, 1)['changed'])
            self.assertFalse(self.client.play(True, 1)['changed'])
            self.assertEqual(self.client.discover()['context'], 'pie')
            self.assertTrue(self.client.play(False, 1)['changed'])
            self.assertFalse(self.client.play(False, 1)['changed'])
            self.assertEqual(self.client.discover()['context'], 'editor')

    def test_play_waits_for_registered_worlds_to_have_controllers(self):
        response = run.requests.Response()
        response.status_code = 404
        error = run.requests.HTTPError('controller not registered yet',response=response)
        with mock.patch.object(run,'get_player_controller',side_effect=[error,'returned-controller']) as controller:
            self.assertTrue(self.client.play(True,1)['playing'])
        self.assertEqual(controller.call_count, 2)

    def test_play_does_not_retry_a_denied_controller_function(self):
        response = run.requests.Response()
        response.status_code = 403
        error = run.requests.HTTPError('function denied',response=response)
        with mock.patch.object(run,'get_player_controller',side_effect=error) as controller:
            with self.assertRaises(run.requests.HTTPError):
                self.client.play(True,1)
        self.assertEqual(controller.call_count, 1)

    def test_capability_flags_and_remote_python_policy(self):
        args = lib.transient_remote_control_args({'inspect','camera','capture','sequence','play'}, 31210,31220,editor=True)
        self.assertIn('-EnablePlugins=RemoteControl,EditorScriptingUtilities,LevelSequenceEditor', args)
        self.assertTrue(any('bAutoStartWebServer=True' in arg for arg in args))
        self.assertTrue(any('bEnableRemotePythonExecution=False' in arg for arg in args))
        self.assertTrue(any('TakeHighResScreenshot' in arg for arg in args))
        for capability in ('recording','input'):
            with self.assertRaises(lib.ResolutionError):
                lib.transient_remote_control_args({'inspect',capability},31210,31220,editor=True)

    def test_prepare_editor_preserves_other_project_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory) / 'Example.uproject'
            data = {'FileVersion':3,'Description':'keep','Plugins':[{'Name':name,'Enabled':False} for name in lib.EDITOR_PLUGINS]}
            project.write_text(json.dumps(data))
            before = project.read_bytes()
            self.assertEqual(lib.prepare_remote_control(project,False,editor=True)['status'], 'needs-setup')
            self.assertEqual(project.read_bytes(), before)
            lib.prepare_remote_control(project,True,editor=True)
            self.assertEqual(json.loads(project.read_text())['Description'], 'keep')
            self.assertTrue(all(p['Enabled'] for p in json.loads(project.read_text())['Plugins']))

    def test_process_mode_parses_switches_not_substrings(self):
        self.assertEqual(contexts.process_mode(run, '"X:/my-game/project.uproject"'), 'editor')
        self.assertEqual(contexts.process_mode(run, 'project.uproject -game'), 'game')

    def test_endpoint_identity_rejects_another_session(self):
        process = {'CommandLine':'UnrealEditor.exe example.uproject -ue-run-session=' + 'a'*32}
        self.assertFalse(contexts.identity_matches(run,process,'example.uproject -ue-run-session=' + 'b'*32))
        self.assertTrue(contexts.identity_matches(run,process,'example.uproject -ue-run-session=' + 'a'*32))
        self.assertFalse(contexts.identity_matches(run,process,'example.uproject -ue-run-session=' + 'a'*32 + 'extra'))

    def test_attach_rejects_a_conflicting_session_port(self):
        args = run.build_parser().parse_args(['attach','--session','a'*32,'--rc-port','31212','--json'])
        with mock.patch.object(run,'_read_session',return_value={'pid':123,'rc_port':31210}), \
             mock.patch.object(run,'_session_process_state',return_value=({'Pid':123},'ok',False)), \
             mock.patch.object(run,'_list_unreal_processes') as enumerate_processes, \
             mock.patch.object(lib,'print_json'):
            self.assertEqual(run.cmd_attach(args), 2)
        enumerate_processes.assert_not_called()

    def test_gameplay_denial_keeps_startup_remediation(self):
        args = run.build_parser().parse_args(['move-camera','--x','1','--y','2','--z','3',
                                               '--pitch','4','--yaw','5','--roll','6','--json'])
        error = RuntimeError('teleport: 403 Forbidden: Function: K2_SetActorLocation is not allowed by remote control settings.')
        with mock.patch.object(lib,'print_json') as emit:
            self.assertEqual(run._context_failure(args,error,['camera']), 1)
        self.assertEqual(emit.call_args.args[0]['remediation']['required_rc_capabilities'], ['camera'])

    def test_parser_editor_capture_and_optional_map(self):
        parser = run.build_parser()
        self.assertEqual(parser.parse_args(['capture']).mode, 'game')
        self.assertEqual(parser.parse_args(['capture','--mode','editor']).mode, 'editor')
        self.assertIsNone(parser.parse_args(['viewpos','--session','a'*32]).map)
        self.assertEqual(parser.parse_args(['play','--pid','123']).func, run.cmd_play)

    def test_followon_results_keep_existing_game_fields(self):
        client = mock.Mock(base='http://127.0.0.1:31210', session=None, mode='game')
        target = {'context':'game','world':'/Game/Map.Map','map':'/Game/Map'}
        client.move.return_value = {'type':'camera','status':'verified'}
        parser = run.build_parser()
        cases = [
            (['move-camera','--x','1','--y','2','--z','3','--pitch','4','--yaw','5','--roll','6'],
             {'elapsed','port','take_camera_control'}),
            (['screenshot','--compare-to','baseline.png'], {'file','resolution','port','comparison'}),
            (['input-lock'], {'state','player_controller','port'}),
        ]
        for command, fields in cases:
            with self.subTest(command=command[0]), \
                 mock.patch.object(run,'_context_client',return_value=client), \
                 mock.patch.object(run,'_selected_context',return_value=target), \
                 mock.patch.object(run,'set_game_input_lock',return_value='returned-controller'), \
                 mock.patch.object(run,'_capture_target',return_value={'path':'output.png','resolution':'1280x720'}), \
                 mock.patch.object(run,'ssim_compare',return_value={'score':0.99}), \
                 mock.patch.object(lib,'print_json') as emit:
                args = parser.parse_args([*command,'--json'])
                self.assertEqual(args.func(args), 0)
                payload = emit.call_args.args[0]
                self.assertTrue(fields.issubset(payload))
                self.assertEqual(payload['port'], 31210)
                if 'comparison' in payload:
                    self.assertEqual(payload['comparison']['baseline'], 'baseline.png')
                    self.assertEqual(payload['comparison']['current'], 'output.png')

    def test_sequence_enumeration_uses_returned_custom_names(self):
        actor = '/Game/UEDPIE_4_Map.Map:PersistentLevel.NamedByTheArtist'
        player = '/Engine/Transient.CustomSequencePlayer'
        with mock.patch.object(run,'_object_call',return_value={'OutActors':[actor]}) as call, \
             mock.patch.object(run,'_put_json',return_value={'SequencePlayer':player}):
            self.assertEqual(run.stop_level_sequences('base','unused',world_ctx='/Game/UEDPIE_4_Map.Map'), [actor])
        self.assertEqual(call.call_args_list[0].args[3]['WorldContextObject'], '/Game/UEDPIE_4_Map.Map')
        self.assertEqual(call.call_args_list[1].args[1],player)

    def test_required_editor_host_module_is_checked_before_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = root / 'Engine/Binaries/Win64'
            binary.mkdir(parents=True)
            exe = binary / 'UnrealEditor.exe'
            exe.touch()
            manifest = binary / 'UnrealEditor.modules'
            manifest.write_text(json.dumps({'BuildId':'same','Modules':{}}))
            with self.assertRaises(lib.ResolutionError) as caught:
                lib.validate_launch_binaries(exe,root,None,required_modules=['FunctionalTesting'])
            self.assertEqual(caught.exception.status, 'needs-build')
            self.assertEqual(caught.exception.details['binary_validation']['issues'][0]['module'], 'FunctionalTesting')

    def test_ungranted_play_never_calls_play(self):
        args = run.build_parser().parse_args(['play','--session','a'*32,'--json'])
        client = mock.Mock(mode='editor',session={'rc_capabilities':['inspect','capture']})
        with mock.patch.object(run,'_context_client',return_value=client), \
             mock.patch.object(lib,'print_json') as emit:
            self.assertEqual(run.cmd_play(args), 1)
        client.play.assert_not_called()
        self.assertEqual(emit.call_args.args[0]['remediation']['required_rc_capabilities'], ['play'])

    def test_mismatched_endpoint_is_rejected_before_editor_calls(self):
        args = run.build_parser().parse_args(['viewpos','--session','a'*32])
        session = {'rc_port':31210}
        candidate = {'Pid':1,'ExecutablePath':'UnrealEditor.exe',
                     'CommandLine':'UnrealEditor.exe project.uproject -ue-run-session='+'a'*32}
        with mock.patch.object(run,'_read_session',return_value=session), \
             mock.patch.object(run,'_session_process_state',return_value=(candidate,'ok',False)), \
             mock.patch.object(run,'resolve_rc_host',return_value='127.0.0.1'), \
             mock.patch.object(run,'wait_remote_control_live',return_value=True), \
             mock.patch.object(run,'_call_get_command_line',return_value='project.uproject -ue-run-session='+'b'*32):
            with self.assertRaisesRegex(RuntimeError,'identity'):
                contexts.connect(run,args)
        self.assertEqual(self.engine.calls, [])

    def test_missing_viewport_does_not_become_a_game_target(self):
        self.engine.key = None
        with self.assertRaisesRegex(lib.ResolutionError,'no active'):
            self.client.discover()
        self.assertFalse(any(fn == 'GetPlayerController' for _,fn,_ in self.engine.calls))

    def test_failed_editor_capture_cleans_up_even_with_keep_running(self):
        args = run.build_parser().parse_args(['capture','--mode','editor','--keep-running','--json'])
        payload = {'ok':True,'launch':{'session_id':'a'*32,'session_file':'session.json'},
                   'resolved':{'resolution':'8x6'}}
        with mock.patch.object(run,'_launch_session',return_value=(0,payload,None)), \
             mock.patch.object(run,'_context_client'), \
             mock.patch.object(run,'_selected_context',return_value={'context':'editor'}), \
             mock.patch.object(run,'_capture_target',side_effect=RuntimeError('timeout')), \
             mock.patch.object(run,'_cleanup_capture_session',return_value=(True,'closed')) as cleanup, \
             mock.patch.object(lib,'print_json'):
            self.assertEqual(run.cmd_capture(args),1)
        cleanup.assert_called_once()

    def test_editor_capture_cleanup_never_forces_termination(self):
        args = run.build_parser().parse_args(['capture','--mode','editor'])
        session = {'session_id':'a'*32,'mode':'editor','project':'Sample.uproject'}
        with mock.patch.object(run,'_read_session',return_value=session), \
             mock.patch.object(lib,'remove_session'), \
             mock.patch.object(run,'_terminate_verified_session',return_value=(True,'closed')) as stop:
            self.assertTrue(run._cleanup_capture_session(args,{'launch':{'session_file':'session.json'}})[0])
        stop.assert_called_once_with(session,False)

    def test_graceful_editor_close_addresses_main_window(self):
        with mock.patch.object(run,'_session_process_state',return_value=({'Pid':123},'verified',False)), \
             mock.patch.object(run.os,'name','nt'), \
             mock.patch.object(run,'_run_powershell',return_value=mock.Mock(returncode=0)) as powershell, \
             mock.patch.object(run,'_windows_process_exists',return_value=False):
            self.assertTrue(run._terminate_verified_session({'pid':123,'mode':'editor'},False)[0])
        self.assertIn('CloseMainWindow',powershell.call_args.args[0])

    def test_takeover_restores_returned_pawn_in_selected_world(self):
        controller='/Game/UEDPIE_1_Map.Map:PersistentLevel.ReturnedController'
        pawn='/Game/UEDPIE_1_Map.Map:PersistentLevel.ReturnedPawn'
        with mock.patch.object(run,'stop_level_sequences'), \
             mock.patch.object(run,'get_player_controller',return_value=controller), \
             mock.patch.object(run,'get_view_target_actor',side_effect=[controller,pawn]), \
             mock.patch.object(run,'_object_call',return_value={'ReturnValue':pawn}) as call, \
             mock.patch.object(run,'_put_json') as put, \
             mock.patch.object(run,'set_pawn_control_rotation'), \
             mock.patch.object(run,'_verify_actor_transform',return_value=(True,'')), \
             mock.patch.object(run,'_verify_live_pov',return_value=(True,'')):
            self.assertTrue(run.apply_camera_direct('base','/Game/Map',1,2,3,4,5,6,True,
                                                    world_ctx='/Game/UEDPIE_1_Map.Map')[0])
        self.assertEqual(call.call_args_list[0].args,( 'base',controller,'K2_GetPawn'))
        self.assertEqual(call.call_args_list[1].args[2],'SetViewTargetWithBlend')
        self.assertEqual(call.call_args_list[1].args[3]['NewViewTarget'],pawn)
        self.assertTrue(all(c.args[2]['ObjectPath']==pawn for c in put.call_args_list))

    def test_controller_self_view_is_never_teleported_without_takeover(self):
        with mock.patch.object(run,'get_player_controller',return_value='controller'), \
             mock.patch.object(run,'get_view_target_actor',return_value='controller'), \
             mock.patch.object(run,'_put_json') as put:
            ok,step,detail=run.apply_camera_direct('base','/Game/Map',1,2,3,4,5,6,False)
        self.assertFalse(ok)
        self.assertEqual(step,'view-target')
        self.assertIn('--take-camera-control',detail)
        put.assert_not_called()

    def test_takeover_without_a_pawn_fails_before_teleport(self):
        with mock.patch.object(run,'stop_level_sequences'), \
             mock.patch.object(run,'get_player_controller',return_value='controller'), \
             mock.patch.object(run,'get_view_target_actor',return_value='controller'), \
             mock.patch.object(run,'_object_call',return_value={'ReturnValue':None}), \
             mock.patch.object(run,'_put_json') as put:
            ok,step,detail=run.apply_camera_direct('base','/Game/Map',1,2,3,4,5,6,True)
        self.assertFalse(ok)
        self.assertEqual(step,'view-target')
        self.assertIn('no controlled pawn',detail)
        put.assert_not_called()



if __name__ == '__main__':
    unittest.main()
