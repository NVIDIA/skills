# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import importlib.util
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


SCRIPT_DIR = Path(__file__).resolve().parents[1]


def load_module(filename: str, name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPT_DIR / filename)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'could not load {filename}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


uerun = load_module('ue-run.py', 'ue_run_recording_tests')
uelib = uerun.uelib


def box(kind: bytes, payload: bytes = b'') -> bytes:
    return struct.pack('>I4s', len(payload) + 8, kind) + payload


def minimal_mp4(*, duration: int = 5000, handler: bytes = b'vide',
                sample_count: int = 150,
                sync_sample_count: int | None = None,
                sync_samples: list[int] | None = None) -> bytes:
    ftyp = box(b'ftyp', b'isom\x00\x00\x02\x00isom')
    mvhd_payload = (b'\x00\x00\x00\x00' + b'\x00' * 8
                    + struct.pack('>II', 1000, duration))
    mvhd = box(b'mvhd', mvhd_payload)
    hdlr = box(b'hdlr', b'\x00\x00\x00\x00' + b'\x00' * 4 + handler)
    if handler == b'vide':
        timescale = 30_000
        track_duration = duration * 30
        sample_delta = track_duration // sample_count if duration else 1000
        mdhd_payload = (b'\x00\x00\x00\x00' + b'\x00' * 8
                        + struct.pack('>II', timescale, track_duration))
        mdhd = box(b'mdhd', mdhd_payload)
        stts = box(
            b'stts',
            b'\x00\x00\x00\x00' + struct.pack('>I', 1)
            + struct.pack('>II', sample_count, sample_delta),
        )
        stss = b''
        if sync_sample_count is not None:
            values = (sync_samples if sync_samples is not None
                      else list(range(1, sync_sample_count + 1)))
            entries = b''.join(struct.pack('>I', value) for value in values)
            stss = box(
                b'stss', b'\x00\x00\x00\x00'
                + struct.pack('>I', len(values)) + entries,
            )
        minf = box(b'minf', box(b'stbl', stts + stss))
        mdia = box(b'mdia', mdhd + hdlr + minf)
    else:
        mdia = box(b'mdia', hdlr)
    trak = box(b'trak', mdia)
    codec_marker = box(b'free', b'avc1')
    moov = box(b'moov', mvhd + trak + codec_marker)
    return ftyp + box(b'mdat', b'encoded-video') + moov


class RecordingValidationTests(unittest.TestCase):
    def test_config_boundaries_and_defaults(self):
        config = uerun.resolve_recording_config(SimpleNamespace(
            recording_resolution='1080p', recording_fps=30,
            recording_bitrate_mbps=20,
        ))
        self.assertEqual(config['height'], 1080)
        self.assertEqual(config['bitrate'], 20_000_000)
        self.assertEqual(config['keyframe_mode'], 'periodic')
        self.assertEqual(config['keyframe_interval_frames'], 300)
        self.assertAlmostEqual(config['keyframe_interval_seconds'], 10)
        self.assertAlmostEqual(
            config['maximum_keyframe_interval_seconds'], 300 / 24
        )
        self.assertEqual(config['minimum_present_ratio'], 0.80)
        self.assertEqual(config['keyframe_timing_policy'], uerun.RECORDING_TIMING_POLICY)
        for fps in (9, 61):
            with self.assertRaises(uelib.ResolutionError):
                uerun.resolve_recording_config(SimpleNamespace(
                    recording_resolution='1080p', recording_fps=fps,
                    recording_bitrate_mbps=20,
                ))
        for bitrate in (0, 21):
            with self.assertRaises(uelib.ResolutionError):
                uerun.resolve_recording_config(SimpleNamespace(
                    recording_resolution='720p', recording_fps=30,
                    recording_bitrate_mbps=bitrate,
                ))
        for seconds in (0, 61):
            with self.assertRaises(uelib.ResolutionError):
                uerun._validate_recording_range(seconds, 1, 60, 'duration')

    def test_unspecified_clip_duration_defaults_to_ten_seconds(self):
        parser = uerun.build_parser()
        self.assertEqual(parser.parse_args(['record']).duration, 10)
        self.assertEqual(
            parser.parse_args(['record-save', '--session', 'test']).duration, 10
        )
        self.assertEqual(
            parser.parse_args(['record-clip', '--session', 'test']).duration, 10
        )

    def test_timing_bounds_scale_at_ten_and_sixty_fps(self):
        cases = (
            (10, 30.0, 300 / 8, 47.8),
            (60, 5.0, 300 / 48, 16.5),
        )
        for fps, nominal, conservative, maximum in cases:
            config = uerun.resolve_recording_config(SimpleNamespace(
                recording_resolution='1080p', recording_fps=fps,
                recording_bitrate_mbps=20,
            ))
            self.assertAlmostEqual(config['keyframe_interval_seconds'], nominal)
            self.assertAlmostEqual(
                config['maximum_keyframe_interval_seconds'], conservative
            )
            self.assertEqual(
                uerun._recording_duration_limits(10, config),
                (10.0, maximum),
            )

    def test_recording_remote_control_args_are_single_managed_plugin_arg(self):

        args = uelib.transient_remote_control_args({'inspect', 'recording'}, 30010, 30020)
        plugin_args = [arg for arg in args if arg.casefold().startswith('-enableplugins=')]
        self.assertEqual(plugin_args, ['-EnablePlugins=RemoteControl,HardwareEncoders'])
        self.assertTrue(any('bAllowConsoleCommandRemoteExecution=True' in arg for arg in args))
        self.assertTrue(any('ExecuteConsoleCommand' in arg for arg in args))

    def test_prepare_recording_previews_and_applies_explicit_disables(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory) / 'Test.uproject'
            project.write_text(json.dumps({'Plugins': [
                {'Name': 'RemoteControl', 'Enabled': False},
                {'Name': 'HardwareEncoders', 'Enabled': False},
            ]}), encoding='utf-8')
            preview = uelib.prepare_remote_control(project, False, True)
            self.assertEqual(preview['status'], 'needs-setup')
            self.assertEqual(len(preview['proposed_changes']), 2)
            applied = uelib.prepare_remote_control(project, True, True)
            self.assertTrue(applied['changed'])
            states = {entry['Name']: entry['Enabled']
                      for entry in json.loads(project.read_text(encoding='utf-8'))['Plugins']}
            self.assertTrue(states['RemoteControl'])
            self.assertTrue(states['HardwareEncoders'])


class ManagedLaunchTests(unittest.TestCase):
    def make_record_args(self, root: Path, extra: list[str] | None = None):
        exe = root / 'Engine' / 'Binaries' / 'Win64' / 'UnrealEditor.exe'
        exe.parent.mkdir(parents=True)
        exe.touch()
        exe.with_suffix('.modules').write_text(json.dumps({
            'BuildId': 'test-build', 'Modules': {},
        }), encoding='utf-8')
        for plugin in ('RemoteControl', 'HardwareEncoders'):
            descriptor = root / 'Engine' / 'Plugins' / plugin / f'{plugin}.uplugin'
            descriptor.parent.mkdir(parents=True)
            descriptor.write_text('{}', encoding='utf-8')
        project = root / 'Sample' / 'Sample.uproject'
        project.parent.mkdir(parents=True)
        project.write_text('{}', encoding='utf-8')
        map_file = project.parent / 'Content' / 'Maps' / 'StarterMap.umap'
        map_file.parent.mkdir(parents=True)
        map_file.touch()
        argv = [
            'record', '--engine-root', str(root), '--project', str(project),
            '--map', '/Game/Maps/StarterMap', '--dry-run',
        ]
        if extra:
            argv.extend(extra)
        return uerun.build_parser().parse_args(argv)

    def test_record_launch_has_managed_encoder_and_log_args(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.make_record_args(Path(directory))
            spec = uerun._resolve_launch(args, {'recording'})
            self.assertIn('-GameplayMediaEncoder.ResY=1080', spec['argv'])
            self.assertIn('-GameplayMediaEncoder.FPS=30', spec['argv'])
            self.assertIn('-GameplayMediaEncoder.Bitrate=20000000', spec['argv'])
            self.assertIn('-ini:Engine:[ConsoleVariables]:NVENC.KeyframeInterval=300',
                          spec['argv'])
            self.assertFalse(any(arg.startswith('-NVENCKeyframeInterval=')
                                 for arg in spec['argv']))
            self.assertEqual(sum(arg.startswith('-AbsLog=') for arg in spec['argv']), 1)
            log = spec['project'].parent / 'Saved' / 'ue-run' / 'logs' / f"{spec['session_id']}.log"
            self.assertEqual(spec['recording_log_path'], log)
            self.assertIn(f'-AbsLog={log}', spec['argv'])
            self.assertNotIn('-RenderOffScreen', spec['argv'])
            self.assertNotIn('-WinX=-32000', spec['argv'])
            self.assertNotIn('-WinY=-32000', spec['argv'])
            self.assertFalse(spec['headless'])
            self.assertTrue(any('visible window' in warning for warning in spec['warnings']))

    def test_record_camera_preserves_scene_motion_by_default(self):
        camera = ['--camera', '1', '2', '3', '4', '5', '6']
        with tempfile.TemporaryDirectory() as directory:
            args = self.make_record_args(Path(directory), camera)
            spec = uerun._resolve_launch(args, {'recording'})
            self.assertEqual(spec['camera_sequence_policy'], 'auto')
            self.assertIn('sequence', spec['capabilities'])
        with tempfile.TemporaryDirectory() as directory:
            args = self.make_record_args(
                Path(directory), camera + ['--take-camera-control'])
            spec = uerun._resolve_launch(args, {'recording'})
            self.assertEqual(spec['camera_sequence_policy'], 'eager')
        with tempfile.TemporaryDirectory() as directory:
            args = self.make_record_args(
                Path(directory), camera + ['--preserve-sequences'])
            spec = uerun._resolve_launch(args, {'recording'})
            self.assertEqual(spec['camera_sequence_policy'], 'preserve')

    def test_game_launch_always_enables_still_capture_without_video_encoder(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.make_record_args(Path(directory))
            spec = uerun._resolve_launch(args, set())
            self.assertIn('inspect', spec['capabilities'])
            self.assertIn('capture', spec['capabilities'])
            self.assertNotIn('recording', spec['capabilities'])
            self.assertTrue(any(
                'bAllowConsoleCommandRemoteExecution=True' in arg
                for arg in spec['argv']
            ))
            self.assertTrue(any('ExecuteConsoleCommand' in arg for arg in spec['argv']))
            self.assertFalse(any('HardwareEncoders' in arg for arg in spec['argv']))
            self.assertFalse(any(arg.startswith('-NVENCKeyframeInterval=')
                                 for arg in spec['argv']))

    def test_empty_recorder_ring_reports_encoder_completion_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / 'recording.log'
            messages = (
                'No samples found to write to .mp4',
                'No samples to save to .mp4',
                'Saving done: 0',
            )
            for message in messages:
                log_path.write_text(
                    f'HighlightRecorder: Error: {message}\n',
                    encoding='utf-8',
                )
                with self.assertRaisesRegex(
                    uerun.RecordingError, 'no encoded H.264 video samples',
                ):
                    uerun.wait_for_recorder_log(
                        log_path, 0, ('succeeded',), 1, 'record-save'

                    )
    def test_record_launch_rejects_raw_managed_overrides(self):
        with tempfile.TemporaryDirectory() as directory:
            for index, override in enumerate(('-GameplayMediaEncoder.FPS=10',
                                              '-NVENCKeyframeInterval=300',
                                              '-AMFKeyframeInterval=300',
                                              '-ini:Engine:[ConsoleVariables]:'
                                              'NVENC.KeyframeInterval=300',
                                              '-ini:Engine:[ConsoleVariables]:'
                                              'AMF.KeyframeInterval=300',
                                              '-ExecCmds=NVENC.KeyframeInterval 1')):
                args = self.make_record_args(
                    Path(directory) / str(index), ['--launch-args', override]
                )
                with self.assertRaises(uelib.ResolutionError):
                    uerun._resolve_launch(args, {'recording'})


class Mp4ValidationTests(unittest.TestCase):
    def test_valid_mp4_reports_duration_codec_and_video_track(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'clip.mp4'
            path.write_bytes(minimal_mp4())
            metadata = uerun.inspect_mp4(path)
            self.assertEqual(metadata['container'], 'mp4')
            self.assertEqual(metadata['codec'], 'h264')
            self.assertEqual(metadata['duration'], 5.0)
            self.assertEqual(metadata['video_duration'], 5.0)
            self.assertEqual(metadata['video_sample_count'], 150)
            self.assertEqual(metadata['sync_sample_count'], 150)
            self.assertTrue(metadata['all_video_samples_sync'])
            self.assertTrue(metadata['first_video_sample_sync'])
            self.assertEqual(
                metadata['video_keyframe_window_samples'], 150
            )
            self.assertEqual(
                metadata['maximum_video_keyframe_window_duration'], 5.0
            )
            self.assertIn('video', metadata['tracks'])

    def test_periodic_video_must_begin_with_sync_sample(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'clip.mp4'
            path.write_bytes(minimal_mp4(sync_sample_count=1))
            metadata = uerun.inspect_mp4(path)
            self.assertFalse(metadata['all_video_samples_sync'])
            self.assertTrue(metadata['first_video_sample_sync'])
            uerun._validate_recording_keyframes(metadata)

            path.write_bytes(minimal_mp4(
                sync_sample_count=1, sync_samples=[2]
            ))
            non_sync_start = uerun.inspect_mp4(path)
            self.assertFalse(non_sync_start['first_video_sample_sync'])
            with self.assertRaises(uerun.RecordingError) as caught:
                uerun._validate_recording_keyframes(non_sync_start)
            self.assertEqual(caught.exception.step, 'record-keyframes')

            path.write_bytes(minimal_mp4(sync_sample_count=0))
            no_sync = uerun.inspect_mp4(path)
            with self.assertRaises(uerun.RecordingError) as caught:
                uerun._validate_recording_keyframes(no_sync)
            self.assertEqual(caught.exception.step, 'record-keyframes')


    def test_missing_video_track_and_zero_duration_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'clip.mp4'
            path.write_bytes(minimal_mp4(handler=b'soun'))
            with self.assertRaisesRegex(ValueError, 'video track'):
                uerun.inspect_mp4(path)
            path.write_bytes(minimal_mp4(duration=0))
            with self.assertRaisesRegex(ValueError, 'duration is zero'):
                uerun.inspect_mp4(path)

    def test_invalid_box_boundary_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'clip.mp4'
            path.write_bytes(struct.pack('>I4s', 999, b'ftyp') + b'x')
            with self.assertRaisesRegex(ValueError, 'boundary'):
                uerun.inspect_mp4(path)


    def test_requested_duration_is_a_strict_minimum_with_one_gop_overrun(self):
        config = uerun.resolve_recording_config(SimpleNamespace(
            recording_resolution='1080p', recording_fps=30,
            recording_bitrate_mbps=20,
        ))
        metadata = {
            'size': 100, 'duration': 10.0, 'container_duration': 10.0,
            'video_duration': 10.0, 'video_sample_count': 300,
            'sync_sample_count': 1, 'first_video_sample_sync': True,
            'all_video_samples_sync': False,
            'container': 'mp4',
            'codec': 'h264', 'tracks': ['video'],
        }
        limits = uerun._validate_recording_duration(metadata, 10, config)
        self.assertEqual(limits, (10.0, 22.75))
        artifact = uerun._video_artifact(
            Path('clip.mp4'), 10, config, metadata
        )
        self.assertEqual(artifact['duration_delta'], 0.0)
        self.assertEqual(artifact['duration_policy'], 'minimum')
        self.assertEqual(artifact['minimum_duration'], 10.0)
        self.assertEqual(artifact['maximum_expected_duration'], 22.75)
        self.assertEqual(artifact['container_duration'], 10.0)

        for actual in (9.999, 22.751):
            outside = {**metadata, 'video_duration': actual}
            with self.assertRaises(uerun.RecordingError) as caught:
                uerun._validate_recording_duration(outside, 10, config)
            self.assertEqual(caught.exception.step, 'record-duration')
            self.assertIn('outside the accepted', str(caught.exception))

        for actual in (10.0, 22.75):
            uerun._validate_recording_duration(
                {**metadata, 'video_duration': actual}, 10, config
            )


    def test_presentation_starvation_is_rejected(self):
        config = uerun.resolve_recording_config(SimpleNamespace(
            recording_resolution='1080p', recording_fps=30,
            recording_bitrate_mbps=20,
        ))
        starved = {
            'duration': 0.81, 'video_duration': 0.81,
            'video_sample_count': 19,
        }
        with self.assertRaises(uerun.RecordingError) as caught:
            uerun._validate_recording_presentation(starved, config)
        self.assertEqual(caught.exception.step, 'record-presentation')
        self.assertIn('only 19 video samples', str(caught.exception))

        acceptable = {
            'duration': 0.81, 'video_duration': 0.81,
            'video_sample_count': 20,
        }
        uerun._validate_recording_presentation(acceptable, config)

        localized_stall = {
            'duration': 20.0, 'video_duration': 20.0,
            'video_sample_count': 600,
            'video_keyframe_window_samples': 300,
            'maximum_video_keyframe_window_duration': 13.0,
        }
        with self.assertRaises(uerun.RecordingError) as caught:
            uerun._validate_recording_presentation(localized_stall, config)
        self.assertEqual(caught.exception.step, 'record-presentation')
        self.assertIn('maximum 300-sample span', str(caught.exception))

        uerun._validate_recording_presentation({
            **localized_stall,
            'maximum_video_keyframe_window_duration': 12.5,
        }, config)


class RecordingLifecycleTests(unittest.TestCase):
    def session(self, project: Path) -> dict:
        return {
            'session_id': 'a' * 32,
            'project': str(project),
            'rc_capabilities': ['recording'],
            'recording_config': {
                'resolution': '1080p', 'width': 1920, 'height': 1080,
                'fps': 30, 'bitrate': 20_000_000, 'bitrate_mbps': 20,
                'keyframe_mode': 'periodic', 'keyframe_interval_frames': 300,
                'keyframe_interval_seconds': 10,
                'maximum_keyframe_interval_seconds': 300 / 24,
                'minimum_present_ratio': 0.80,
                'keyframe_timing_policy': uerun.RECORDING_TIMING_POLICY,
                'keyframe_cvars': ['NVENC.KeyframeInterval',
                                   'AMF.KeyframeInterval'],
            },
            'recording_state': {'active': False},
        }

    def test_start_stop_state_transitions(self):
        with tempfile.TemporaryDirectory() as directory:
            session = self.session(Path(directory) / 'Sample.uproject')
            with mock.patch.object(
                    uerun, '_call_get_cvar_string',
                    side_effect=lambda base, name: (
                        '300' if name == 'NVENC.KeyframeInterval' else ''
                    ),
            ), mock.patch.object(uerun, 'execute_console_command') as execute, \
                    mock.patch.object(uerun, 'wait_for_recorder_log', return_value='confirmed'), \
                    mock.patch.object(uelib, 'write_session'):
                uerun._start_recording(session, 'http://localhost', Path('log'), 60, 1)
                self.assertTrue(session['recording_state']['active'])
                self.assertEqual(
                    [call.args[1] for call in execute.call_args_list],
                    ['GameplayMediaEncoder.Initialize', 'HighlightRecorder.Start 77.500'],
                )
                self.assertEqual(session['recording_state']['buffer_seconds'], 60)
                self.assertEqual(session['recording_state']['physical_buffer_seconds'], 77.5)
                uerun._stop_recording(session, 'http://localhost', Path('log'), 1)
                self.assertFalse(session['recording_state']['active'])
                self.assertEqual(execute.call_args.args[1], 'HighlightRecorder.Stop')

    def test_start_fails_closed_on_keyframe_readback_mismatch(self):
        session = self.session(Path('Sample.uproject'))
        with mock.patch.object(
                uerun, '_call_get_cvar_string', return_value='1',
        ), mock.patch.object(uerun, 'execute_console_command') as execute:
            with self.assertRaises(uerun.RecordingError) as caught:
                uerun._start_recording(
                    session, 'http://localhost', Path('log'), 60, 1
                )
        self.assertEqual(caught.exception.step, 'record-keyframes')
        execute.assert_not_called()


    def test_user_output_never_enters_console_command_and_repeated_saves_are_unique(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory) / 'Sample.uproject'
            project.touch()
            session = self.session(project)
            session['recording_state'] = {'active': True, 'buffer_seconds': 60}
            commands: list[str] = []
            metadata = {'size': 100, 'duration': 5.0, 'container': 'mp4',
                        'video_duration': 5.0, 'video_sample_count': 150,
                        'sync_sample_count': 150,
                        'all_video_samples_sync': True,
                        'codec': 'h264', 'tracks': ['video']}
            malicious = 'C:/tmp/clip.mp4;HighlightRecorder.Stop'
            with mock.patch.object(uerun, 'execute_console_command',
                                   side_effect=lambda base, command: commands.append(command)), \
                    mock.patch.object(uerun, 'wait_for_recorder_log', return_value='saved'), \
                    mock.patch.object(uerun, 'wait_for_finalized_mp4', return_value=metadata), \
                    mock.patch.object(uerun, '_recording_destination', return_value=Path('clip.mp4')), \
                    mock.patch.object(uelib, 'write_session'):
                first = uerun._save_recording(
                    session, 'http://localhost', Path('log'), 5, malicious, 1
                )[2]
                second = uerun._save_recording(
                    session, 'http://localhost', Path('log'), 5, malicious, 1
                )[2]
            self.assertNotEqual(first, second)
            self.assertTrue(all(malicious not in command for command in commands))
            self.assertEqual(first.parent, project.parent / 'Saved' / 'ue-run' / 'recordings')
            self.assertTrue(all(command.startswith('HighlightRecorder.Save ../ue-run/recordings/ue-run-')
                                for command in commands))

    def test_save_compensates_stable_encoder_lag_and_copies_only_selected(self):
        session = self.session(Path('Sample.uproject'))
        session['recording_state'] = {'active': True, 'buffer_seconds': 60}

        def metadata(duration: float) -> dict:
            samples = round(duration * 30)
            return {
                'size': 100, 'duration': duration,
                'container_duration': duration,
                'video_duration': duration,
                'video_sample_count': samples,
                'sync_sample_count': 2,
                'first_video_sample_sync': True,
                'all_video_samples_sync': False,
                'container': 'mp4', 'codec': 'h264', 'tracks': ['video'],
            }

        candidates = [
            {
                'internal_path': Path('first.mp4'), 'save_window': 20.777,
                'metadata': metadata(7.5), 'detail': 'saved',
            },
            {
                'internal_path': Path('second.mp4'), 'save_window': 23.527,
                'metadata': metadata(10.0), 'detail': 'saved',
            },
        ]
        with mock.patch.object(
                uerun, '_save_recording_candidate', side_effect=candidates,
        ) as save_candidate, mock.patch.object(
                uerun, '_recording_destination', return_value=Path('proof.mp4'),
        ) as destination, mock.patch.object(uelib, 'write_session'):
            action, artifact, internal = uerun._save_recording(
                session, 'http://localhost', Path('log'), 10, 'proof.mp4', 5
            )

        self.assertEqual(internal, Path('second.mp4'))
        self.assertEqual(artifact['video_duration'], 10.0)
        self.assertEqual(len(action['attempts']), 2)
        self.assertAlmostEqual(save_candidate.call_args_list[0].args[3], 22.75)
        self.assertAlmostEqual(save_candidate.call_args_list[1].args[3], 25.5)
        destination.assert_called_once_with(Path('second.mp4'), 'proof.mp4')
        self.assertTrue(session['recording_state']['active'])

    def test_fresh_save_waits_for_next_idr_after_empty_ring(self):
        session = self.session(Path('Sample.uproject'))
        session['recording_state'] = {
            'active': True, 'buffer_seconds': 60,
            'physical_buffer_seconds': 75.527,
        }
        metadata = {
            'size': 100, 'duration': 10.0, 'video_duration': 10.0,
            'video_sample_count': 300, 'sync_sample_count': 2,
            'first_video_sample_sync': True,
            'all_video_samples_sync': False,
            'container': 'mp4', 'codec': 'h264', 'tracks': ['video'],
        }
        candidate = {
            'internal_path': Path('second.mp4'), 'save_window': 20.777,
            'metadata': metadata, 'detail': 'saved',
        }
        empty = uerun.RecordingError(
            'record-save',
            'no encoded H.264 video samples reached HighlightRecorder',
        )
        with mock.patch.object(
                uerun, '_save_recording_candidate',
                side_effect=[empty, candidate],
        ) as save_candidate, mock.patch.object(
                uerun, '_wait_for_additional_recording_history',
                return_value=True,
        ) as history, mock.patch.object(
                uerun, '_recording_destination', return_value=Path('proof.mp4'),
        ), mock.patch.object(uelib, 'write_session'):
            action, artifact, internal = uerun._save_recording(
                session, 'http://localhost', Path('log'), 10, None, 5,
                wait_for_history=True,
            )

        self.assertEqual(internal, Path('second.mp4'))
        self.assertEqual(artifact['video_duration'], 10.0)
        self.assertEqual(len(action['attempts']), 1)
        self.assertEqual(save_candidate.call_count, 2)
        history.assert_called_once()
        self.assertAlmostEqual(
            history.call_args.args[1],
            300 / 24 + uerun.RECORDING_MUX_SLACK_SECONDS,
        )

    def test_fresh_one_sample_candidate_waits_for_measured_shortfall(self):
        session = self.session(Path('Sample.uproject'))
        session['recording_state'] = {
            'active': True, 'buffer_seconds': 60,
            'physical_buffer_seconds': 75.527,
        }
        short_metadata = {
            'size': 100, 'duration': 0.033, 'video_duration': 0.033,
            'video_sample_count': 1, 'sync_sample_count': 1,
            'first_video_sample_sync': True,
            'all_video_samples_sync': True,
            'container': 'mp4', 'codec': 'h264', 'tracks': ['video'],
        }
        complete_metadata = {
            **short_metadata,
            'duration': 10.0, 'video_duration': 10.0,
            'video_sample_count': 300, 'sync_sample_count': 2,
            'all_video_samples_sync': False,
        }
        candidates = [
            {'internal_path': Path('short.mp4'), 'save_window': 20.777,
             'metadata': short_metadata, 'detail': 'saved'},
            {'internal_path': Path('complete.mp4'), 'save_window': 30.994,
             'metadata': complete_metadata, 'detail': 'saved'},
        ]
        with mock.patch.object(
                uerun, '_save_recording_candidate', side_effect=candidates,
        ), mock.patch.object(
                uerun, '_wait_for_additional_recording_history',
                return_value=True,
        ) as history, mock.patch.object(
                uerun, '_recording_destination', return_value=Path('proof.mp4'),
        ), mock.patch.object(uelib, 'write_session'):
            _, artifact, internal = uerun._save_recording(
                session, 'http://localhost', Path('log'), 10, None, 5,
                wait_for_history=True,
            )

        self.assertEqual(internal, Path('complete.mp4'))
        self.assertEqual(artifact['video_duration'], 10.0)
        history.assert_called_once()
        self.assertAlmostEqual(
            history.call_args.args[1],
            10.0 - 0.033 + uerun.RECORDING_MUX_SLACK_SECONDS,
        )

    def test_maximum_duration_can_use_physical_ring_headroom(self):
        session = self.session(Path('Sample.uproject'))
        session['recording_state'] = {
            'active': True, 'buffer_seconds': 60,
            'physical_buffer_seconds': 75.527,
        }

        def candidate(path: str, window: float, duration: float) -> dict:
            samples = round(duration * 30)
            return {
                'internal_path': Path(path), 'save_window': window,
                'detail': 'saved',
                'metadata': {
                    'size': 100, 'duration': duration,
                    'video_duration': duration,
                    'video_sample_count': samples,
                    'sync_sample_count': 2,
                    'first_video_sample_sync': True,
                    'all_video_samples_sync': False,
                    'container': 'mp4', 'codec': 'h264',
                    'tracks': ['video'],
                },
            }

        with mock.patch.object(
                uerun, '_save_recording_candidate',
                side_effect=[
                    candidate('first.mp4', 70.777, 59.5),
                    candidate('second.mp4', 71.527, 60.0),
                ],
        ) as save_candidate, mock.patch.object(
                uerun, '_recording_destination', return_value=Path('proof.mp4'),
        ), mock.patch.object(
                uerun, '_wait_for_additional_recording_history', return_value=True,
        ) as history, mock.patch.object(uelib, 'write_session'):
            action, artifact, internal = uerun._save_recording(
                session, 'http://localhost', Path('log'), 60, None, 5,
                wait_for_history=True,
            )

        self.assertEqual(internal, Path('second.mp4'))
        self.assertEqual(artifact['video_duration'], 60.0)
        self.assertEqual(len(action['attempts']), 2)
        self.assertAlmostEqual(save_candidate.call_args_list[1].args[3], 73.5)
        history.assert_called_once()
        self.assertAlmostEqual(history.call_args.args[1], 0.75)


    def test_save_reports_persistent_shortfall_without_resetting_ring(self):
        session = self.session(Path('Sample.uproject'))
        session['recording_state'] = {'active': True, 'buffer_seconds': 60}

        def candidate(path: str, window: float, duration: float) -> dict:
            samples = round(duration * 30)
            return {
                'internal_path': Path(path), 'save_window': window,
                'detail': 'saved',
                'metadata': {
                    'size': 100, 'duration': duration,
                    'video_duration': duration,
                    'video_sample_count': samples,
                    'sync_sample_count': 2,
                    'first_video_sample_sync': True,
                    'all_video_samples_sync': False,
                    'container': 'mp4', 'codec': 'h264',
                    'tracks': ['video'],
                },
            }

        with mock.patch.object(
                uerun, '_save_recording_candidate',
                side_effect=[
                    candidate('first.mp4', 20.777, 7.5),
                    candidate('second.mp4', 23.527, 7.0),
                    candidate('third.mp4', 26.777, 6.5),
                ],
        ), mock.patch.object(
                uerun, '_recording_destination',
        ) as destination:
            with self.assertRaises(uerun.RecordingError) as caught:
                uerun._save_recording(
                    session, 'http://localhost', Path('log'), 10, None, 5
                )

        self.assertEqual(caught.exception.step, 'record-duration')
        self.assertEqual(
            len(caught.exception.details['recording_candidates']), 3
        )
        destination.assert_not_called()
        self.assertTrue(session['recording_state']['active'])


    def test_output_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            internal = Path(directory) / 'internal.mp4'
            internal.write_bytes(b'mp4-data')
            output = Path(directory) / 'proof.mp4'
            result = uerun._recording_destination(internal, str(output))
            self.assertEqual(result, output.resolve())
            self.assertEqual(output.read_bytes(), b'mp4-data')

    def test_record_clip_starts_waits_saves_stops_and_retains_session(self):
        parsed = uerun.build_parser().parse_args([
            'record-clip', '--session', 'session', '--duration', '10',
        ])
        self.assertIs(parsed.func, uerun.cmd_record_clip)
        args = SimpleNamespace(
            session='session', duration=10, output=None,
            rc_host='127.0.0.1', wait=1, finalize_wait=1, json=True,
        )
        session = self.session(Path('Sample.uproject'))
        start_action = {'type': 'recording', 'action': 'start'}
        save_action = {'type': 'recording', 'action': 'save'}
        stop_action = {'type': 'recording', 'action': 'stop'}
        artifact = {'type': 'video', 'path': 'clip.mp4'}
        with mock.patch.object(uerun, '_read_session', return_value=session), \
                mock.patch.object(
                    uerun, '_load_recording_session',
                    return_value=(session, 'http://localhost', Path('log')),
                ), \
                mock.patch.object(
                    uerun, '_start_recording', return_value=start_action,
                ) as start, \
                mock.patch.object(uerun, '_wait_recording_duration') as wait, \
                mock.patch.object(
                    uerun, '_save_recording',
                    return_value=(save_action, artifact, Path('internal.mp4')),
                ) as save, \
                mock.patch.object(
                    uerun, '_stop_recording', return_value=stop_action,
                ) as stop, \
                mock.patch.object(uelib, 'print_json'):
            self.assertEqual(uerun.cmd_record_clip(args), 0)
        start.assert_called_once_with(
            session, 'http://localhost', Path('log'), 60, 1
        )
        wait.assert_called_once_with(session, 10)
        save.assert_called_once_with(
            session, 'http://localhost', Path('log'), 10, None, 1,
            wait_for_history=True,
        )
        stop.assert_called_once_with(
            session, 'http://localhost', Path('log'), 1
        )


    def test_recovery_offers_record_stop_only_for_active_ring(self):
        session = self.session(Path('Sample.uproject'))
        retry = ['record-save', '--session', session['session_id']]
        inactive = uerun._recording_recovery(session, retry)
        self.assertNotIn('record_stop_args', inactive)
        self.assertIn('session_stop_args', inactive)
        self.assertEqual(
            inactive['retry_args'], retry
        )
        session['recording_state']['active'] = True
        active = uerun._recording_recovery(session)
        self.assertEqual(
            active['record_stop_args'],
            ['record-stop', '--session', session['session_id']],
        )

    def test_legacy_timing_recovery_relaunches_without_same_session_retry(self):
        session = self.session(Path('Sample.uproject'))
        session['recording_config'].pop('keyframe_timing_policy')
        recovery = uerun._recording_recovery(
            session, ['record-save', '--session', session['session_id']]
        )
        self.assertEqual(recovery['code'], 'recording-capability-required')
        self.assertNotIn('retry_args', recovery)
        self.assertEqual(recovery['relaunch_args'][:4], [
            'launch', '--mode', 'game', '--project',
        ])
        self.assertIn('--rc-capability', recovery['relaunch_args'])
        self.assertIn('--recording-fps', recovery['relaunch_args'])
        self.assertIn('--recording-bitrate-mbps', recovery['relaunch_args'])

    def test_finalization_candidate_path_overrides_none_from_caller(self):
        session = self.session(Path('Sample.uproject'))
        error = uerun.RecordingError(
            'record-finalize', 'failed',
            pending_internal_path='candidate.mp4',
        )
        with mock.patch.object(
                uerun, '_emit_failure', return_value=1,
        ) as emit:
            result = uerun._recording_failure(
                SimpleNamespace(), error, session,
                pending_internal_path=None,
            )
        self.assertEqual(result, 1)
        self.assertEqual(
            emit.call_args.kwargs['pending_internal_path'], 'candidate.mp4'
        )


    def test_one_shot_failure_stops_and_cleans_owned_session(self):
        args = SimpleNamespace(
            mode='game', visible=False, headless=True, lock_input=False,
            camera=None, duration=5, rc_host='127.0.0.1', rc_port=30010,
            lock_wait=1, finalize_wait=1, output=None, keep_running=False,
            dry_run=False, json=True,
        )
        payload = {
            'ok': True,
            'launch': {'session_id': 'session', 'session_file': 'session.json'},
            'resolved': {'map': '/Game/Maps/StarterMap'},
        }
        session = self.session(Path('Sample.uproject'))
        session['recording_log_path'] = 'record.log'
        with mock.patch.object(uerun, '_launch_session', return_value=(0, payload, None)), \
                mock.patch.object(uerun, '_read_session', return_value=session), \
                mock.patch.object(uerun, 'resolve_rc_host', return_value='127.0.0.1'), \
                mock.patch.object(uerun, 'probe_world_context', return_value=True), \
                mock.patch.object(uerun, '_start_recording',
                                  side_effect=uerun.RecordingError('record-start', 'encoder failed')), \
                mock.patch.object(uerun, '_cleanup_capture_session',
                                  return_value=(True, 'terminated')) as cleanup, \
                mock.patch.object(uerun.uelib, 'print_json'):
            self.assertEqual(uerun.cmd_record(args), 1)
        cleanup.assert_called_once()


class RecordingEndpointIdentityTests(unittest.TestCase):
    """The PID check proves the process is ours; this proves the endpoint is."""

    SESSION_ID = 'b' * 32

    def session(self) -> dict:
        return {
            'mode': 'game',
            'session_id': self.SESSION_ID,
            'rc_capabilities': ['recording'],
            'recording_config': {'fps': 30},
            'recording_log_path': 'record.log',
            'rc_port': 30010,
            'pid': 4242,
        }

    def load(self, remote_command_line=None, raises=None):
        args = SimpleNamespace(session=self.SESSION_ID, rc_host='127.0.0.1', wait=1)
        patch_command = (
            mock.patch.object(uerun, '_call_get_command_line', side_effect=raises)
            if raises is not None else
            mock.patch.object(uerun, '_call_get_command_line',
                              return_value=remote_command_line)
        )
        with mock.patch.object(uerun, '_session_process_state',
                               return_value=({'Pid': 4242}, '', False)), \
                mock.patch.object(uerun, 'resolve_rc_host', return_value='127.0.0.1'), \
                mock.patch.object(uerun, 'wait_remote_control_live', return_value=True), \
                mock.patch.object(uerun, 'probe_world_context', return_value=True), \
                patch_command:
            return uerun._load_recording_session(args, self.session())

    def test_accepts_the_sessions_own_process(self):
        session, base, log = self.load(
            f'UnrealGame.exe -game -ue-run-session={self.SESSION_ID}')
        self.assertEqual(base, 'http://127.0.0.1:30010')
        self.assertEqual(log, Path('record.log'))
        self.assertEqual(session['session_id'], self.SESSION_ID)

    def test_rejects_a_different_session_on_the_same_port(self):
        with self.assertRaises(uerun.RecordingError) as caught:
            self.load(f'UnrealGame.exe -game -ue-run-session={"c" * 32}')
        self.assertEqual(caught.exception.step, 'recording-session')
        self.assertIn('identity mismatch', str(caught.exception))

    def test_rejects_an_endpoint_that_is_not_ue_run(self):
        with self.assertRaises(uerun.RecordingError):
            self.load('SomeOtherTool.exe --serve')

    def test_fails_closed_when_the_endpoint_will_not_identify_itself(self):
        with self.assertRaises(uerun.RecordingError):
            self.load(None)

    def test_fails_closed_when_the_identity_call_raises(self):
        with self.assertRaises(uerun.RecordingError):
            self.load(raises=uerun.requests.RequestException('boom'))


if __name__ == '__main__':
    unittest.main()
