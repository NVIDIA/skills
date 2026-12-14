# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the manifest and binary checks that guard ue-run project launches."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


SCRIPT_DIR = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('ue_run_binary_tests', SCRIPT_DIR / 'ue-run.py')
uerun = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = uerun
spec.loader.exec_module(uerun)
uelib = uerun.uelib


class BinaryPreflightTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.exe = self.root / 'Engine' / 'Binaries' / 'Win64' / 'UnrealEditor.exe'
        self.exe.parent.mkdir(parents=True)
        self.exe.touch()
        self.write_json(self.exe.with_suffix('.modules'), {'BuildId': 'current', 'Modules': {}})
        self.project = self.root / 'Project' / 'Sample.uproject'
        self.write_json(self.project, {'DisableEnginePluginsByDefault': True})
        map_path = self.project.parent / 'Content' / 'Maps' / 'Test.umap'
        map_path.parent.mkdir(parents=True)
        map_path.touch()
        self.plugin('RemoteControl')

    @staticmethod
    def write_json(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding='utf-8')

    def plugin(self, name, *, data=None, build_id='current', project=False, modules=None):
        base = self.project.parent if project else self.root / 'Engine'
        descriptor = base / 'Plugins' / name / f'{name}.uplugin'
        modules = modules if modules is not None else [{'Name': name, 'Type': 'Runtime'}]
        self.write_json(descriptor, {'Modules': modules, **(data or {})})
        binaries = descriptor.parent / 'Binaries' / 'Win64'
        mapping = {module['Name']: f'UnrealEditor-{module["Name"]}.dll' for module in modules}
        self.write_json(binaries / self.exe.with_suffix('.modules').name,
                        {'BuildId': build_id, 'Modules': mapping})
        for filename in mapping.values():
            (binaries / filename).touch()
        return descriptor

    def validate(self, **kwargs):
        return uelib.validate_launch_binaries(
            self.exe, self.root, self.project, kwargs.get('required_plugins', ['RemoteControl']))

    def failure(self):
        with self.assertRaises(uelib.ResolutionError) as caught:
            self.validate()
        error = caught.exception
        self.assertEqual(error.status, 'needs-build')
        self.assertEqual(error.exit_code, uelib.EXIT_NEEDS_BUILD)
        return error.details['binary_validation']['issues']

    def test_transitive_build_id_mismatch_is_reported_with_chain(self):
        self.plugin('RemoteControl', data={'Plugins': [{'Name': 'Concert', 'Enabled': True}]})
        self.plugin('Concert', data={'Plugins': [{'Name': 'SQLiteCore', 'Enabled': True}]})
        self.plugin('SQLiteCore', build_id='previous')
        issues = self.failure()
        self.assertEqual(len(issues), 1)
        self.assertEqual(issues[0]['reason'], 'build_id_mismatch')
        self.assertEqual(issues[0]['required_by'], ['RemoteControl', 'Concert', 'SQLiteCore'])
        self.assertEqual(issues[0]['expected_build_id'], 'current')
        self.assertEqual(issues[0]['actual_build_id'], 'previous')
        self.assertEqual(issues[0]['modules'], ['SQLiteCore'])
        self.plugin('SQLiteCore')
        self.assertEqual(self.validate()['status'], 'ok')

    def test_missing_dll_and_missing_module_mapping(self):
        path = self.plugin('RemoteControl')
        binaries = path.parent / 'Binaries' / 'Win64'
        (binaries / 'UnrealEditor-RemoteControl.dll').unlink()
        self.assertEqual(self.failure()[0]['reason'], 'missing_binary')
        self.write_json(binaries / 'UnrealEditor.modules', {'BuildId': 'current', 'Modules': {}})
        self.assertEqual(self.failure()[0]['reason'], 'module_not_in_manifest')

    def test_missing_and_invalid_host_manifest(self):
        manifest = self.exe.with_suffix('.modules')
        manifest.unlink()
        self.assertEqual(self.failure()[0]['reason'], 'missing_manifest')
        for data in ({'Modules': {}}, {'BuildId': '', 'Modules': {}},
                     {'BuildId': 'current', 'Modules': []}):
            with self.subTest(data=data):
                self.write_json(manifest, data)
                self.assertEqual(self.failure()[0]['reason'], 'invalid_manifest')

    def test_missing_and_malformed_plugin_manifest(self):
        path = self.plugin('RemoteControl')
        manifest = path.parent / 'Binaries' / 'Win64' / 'UnrealEditor.modules'
        manifest.unlink()
        issue = self.failure()[0]
        self.assertEqual(issue['reason'], 'missing_manifest')
        self.assertEqual(issue['owner'], 'RemoteControl')
        self.assertEqual(issue['modules'], ['RemoteControl'])
        manifest.write_text('{', encoding='utf-8')
        self.assertEqual(self.failure()[0]['reason'], 'invalid_manifest')

    def test_project_modules_are_checked(self):
        self.write_json(self.project, {'DisableEnginePluginsByDefault': True,
                                      'Modules': [{'Name': 'Sample', 'Type': 'Runtime'}]})
        issues = self.failure()
        self.assertEqual(issues[0]['owner'], 'Sample')
        self.assertEqual(issues[0]['reason'], 'missing_manifest')

    def test_content_only_plugins_need_no_manifest(self):
        path = self.plugin('RemoteControl', modules=[])
        (path.parent / 'Binaries' / 'Win64' / 'UnrealEditor.modules').unlink()
        self.assertEqual(self.validate()['checked_modules'], 0)

    def test_defaults_explicit_disables_and_project_overrides(self):
        self.plugin('BrokenDefault', data={'EnabledByDefault': True}, build_id='old')
        self.assertEqual(self.validate()['status'], 'ok')  # engine defaults disabled
        self.write_json(self.project, {})
        self.assertEqual(self.failure()[0]['owner'], 'BrokenDefault')
        self.write_json(self.project, {'Plugins': [{'Name': 'BrokenDefault', 'Enabled': False}]})
        self.assertEqual(self.validate()['status'], 'ok')
        self.plugin('BrokenDefault', project=True)
        self.write_json(self.project, {})
        result = self.validate()
        self.assertIn('BrokenDefault', result['plugins'])
        self.assertEqual(result['status'], 'ok')

    def test_explicit_project_plugin_and_additional_plugin_directory(self):
        descriptor = self.plugin('External', project=True)
        external_root = self.root / 'ExternalPlugins'
        external_root.mkdir()
        descriptor.parent.rename(external_root / 'External')
        self.write_json(self.project, {
            'DisableEnginePluginsByDefault': True,
            'AdditionalPluginDirectories': ['../ExternalPlugins'],
            'Plugins': [{'Name': 'External', 'Enabled': True}],
        })
        self.assertIn('External', self.validate()['plugins'])

    def test_optional_missing_dependency_and_cycles(self):
        self.plugin('RemoteControl', data={'Plugins': [
            {'Name': 'NotInstalled', 'Enabled': True, 'Optional': True},
            {'Name': 'Cycle', 'Enabled': True},
        ]})
        self.plugin('Cycle', data={'Plugins': [{'Name': 'RemoteControl', 'Enabled': True}]})
        self.assertEqual(self.validate()['checked_modules'], 2)
        self.plugin('RemoteControl', data={'Plugins': [{'Name': 'Required', 'Enabled': True}]})
        self.assertEqual(self.failure()[0]['reason'], 'missing_plugin')

    def test_platform_target_and_configuration_filters(self):
        filters = (
            {'PlatformAllowList': ['Linux']}, {'WhitelistPlatforms': ['Linux']},
            {'PlatformDenyList': ['Win64']}, {'HasExplicitPlatforms': True},
            {'TargetAllowList': ['Game']}, {'TargetDenyList': ['Editor']},
            {'TargetConfigurationAllowList': ['Shipping']},
            {'TargetConfigurationDenyList': ['Development']},
        )
        for value in filters:
            with self.subTest(value=value):
                self.plugin('RemoteControl', modules=[
                    {'Name': 'RemoteControl', 'Type': 'Runtime'},
                    {'Name': 'Unsupported', 'Type': 'Runtime', **value},
                ])
                path = self.root / 'Engine' / 'Plugins' / 'RemoteControl' / 'Binaries' / 'Win64'
                (path / 'UnrealEditor-Unsupported.dll').unlink()
                self.assertEqual(self.validate()['checked_modules'], 1)
                self.plugin('RemoteControl', data={'Plugins': [
                    {'Name': 'FilteredMissing', 'Enabled': True, **value},
                ]})
                self.assertEqual(self.validate()['status'], 'ok')

    def test_editor_modules_are_checked_in_editor_host_game_mode(self):
        self.plugin('RemoteControl', modules=[{'Name': 'EditorDependency', 'Type': 'Editor'}],
                    build_id='old')
        self.assertEqual(self.failure()[0]['modules'], ['EditorDependency'])

    def test_program_and_cooked_modules_are_not_editor_requirements(self):
        self.plugin('RemoteControl', modules=[
            {'Name': 'Standalone', 'Type': 'Program'}, {'Name': 'Cooked', 'Type': 'CookedOnly'},
        ], build_id='old')
        self.assertEqual(self.validate()['checked_modules'], 0)

    def test_debug_host_uses_debug_manifest_and_configuration(self):
        self.exe = self.exe.with_name('UnrealEditor-Win64-Debug.exe')
        self.exe.touch()
        self.write_json(self.exe.with_suffix('.modules'), {'BuildId': 'debug', 'Modules': {}})
        self.plugin('RemoteControl', build_id='debug', modules=[
            {'Name': 'RemoteControl', 'Type': 'Runtime', 'TargetConfigurationAllowList': ['Debug']},
        ])
        report = self.validate()
        self.assertEqual(report['configuration'], 'Debug')
        self.assertEqual(report['expected_build_id'], 'debug')
        self.assertEqual(report['checked_modules'], 1)

    def test_arm64_debug_host_reads_configuration_past_the_architecture(self):
        # Windows is one platform for every architecture: an arm64 editor stays
        # in Binaries/Win64 with its architecture appended to the base name, so
        # the configuration suffix is no longer last.
        self.exe = self.exe.with_name('UnrealEditor-Win64-Debugarm64.exe')
        self.exe.touch()
        self.write_json(self.exe.with_suffix('.modules'), {'BuildId': 'debug', 'Modules': {}})
        self.plugin('RemoteControl', build_id='debug', modules=[
            {'Name': 'RemoteControl', 'Type': 'Runtime', 'TargetConfigurationAllowList': ['Debug']},
        ])
        report = self.validate()
        self.assertEqual(report['configuration'], 'Debug')
        self.assertEqual(report['expected_build_id'], 'debug')
        self.assertEqual(report['checked_modules'], 1)

    def test_engine_root_resolves_architecture_suffixed_editor(self):
        binaries = self.exe.parent
        self.exe.unlink()
        arm = binaries / 'UnrealEditorarm64.exe'
        arm.touch()
        executable, _ = uelib.resolve_executable(None, str(self.root))
        self.assertEqual(executable, arm.resolve())

        # An x64 build alongside it is preferred, since it needs no emulation.
        (binaries / 'UnrealEditor.exe').touch()
        executable, _ = uelib.resolve_executable(None, str(self.root))
        self.assertEqual(executable.name, 'UnrealEditor.exe')

    def test_cmd_host_uses_editor_manifest(self):
        self.exe = self.exe.with_name('UnrealEditor-Cmd.exe')
        self.exe.touch()
        self.assertEqual(self.validate()['status'], 'ok')

    def test_ue_json_extensions_preserve_strings(self):
        path = self.plugin('RemoteControl')
        path.write_text('\ufeff{\n// comment\n"URL":"https://example.invalid/a,}",\n'
                        '"Quoted":"\\"/*literal*/\\"",/* comment */\n'
                        '"Modules":[{"Name":"RemoteControl","Type":"Runtime",},],\n}',
                        encoding='utf-8')
        data = uelib._read_binary_json(path)
        self.assertEqual(data['URL'], 'https://example.invalid/a,}')
        self.assertEqual(data['Quoted'], '"/*literal*/"')
        self.assertEqual(self.validate()['status'], 'ok')

    def test_unrelated_invalid_disabled_descriptor_does_not_block(self):
        path = self.plugin('Unused', data={'EnabledByDefault': False})
        path.write_text('{', encoding='utf-8')
        self.assertEqual(self.validate()['status'], 'ok')

    def test_preflight_and_launch_block_before_spawn_with_json_details(self):
        self.plugin('RemoteControl', build_id='old')
        for command in ('preflight', 'launch'):
            with self.subTest(command=command):
                args = uerun.build_parser().parse_args([
                    command, '--mode', 'game', '--visible', '--engine-root', str(self.root),
                    '--project', str(self.project), '--map', '/Game/Maps/Test', '--json',
                ])
                output = io.StringIO()
                with mock.patch.object(uerun.subprocess, 'Popen') as spawn, \
                        contextlib.redirect_stdout(output):
                    code = args.func(args)
                spawn.assert_not_called()
                self.assertEqual(code, uelib.EXIT_NEEDS_BUILD)
                response = json.loads(output.getvalue())
                self.assertEqual(response['status'], 'needs-build')
                self.assertEqual(response['binary_validation']['issues'][0]['reason'],
                                 'build_id_mismatch')
                self.assertEqual(response['remediation']['enable_plugins'], ['RemoteControl'])

    def test_healthy_preflight_is_read_only_and_checks_recording_plugin(self):
        self.plugin('HardwareEncoders', build_id='old')
        args = uerun.build_parser().parse_args([
            'preflight', '--mode', 'game', '--visible', '--engine-root', str(self.root),
            '--project', str(self.project), '--map', '/Game/Maps/Test',
        ])
        before = {path: path.read_bytes() for path in self.root.rglob('*') if path.is_file()}
        result = uerun._resolve_launch(args)
        self.assertEqual(result['binary_validation']['status'], 'ok')
        with self.assertRaises(uelib.ResolutionError) as caught:
            uerun._resolve_launch(args, {'recording'})
        self.assertEqual(caught.exception.details['binary_validation']['issues'][0]['owner'],
                         'HardwareEncoders')
        after = {path: path.read_bytes() for path in self.root.rglob('*') if path.is_file()}
        self.assertEqual(before, after)


if __name__ == '__main__':
    unittest.main()
