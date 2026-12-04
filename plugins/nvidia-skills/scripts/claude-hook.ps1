# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The manifest groups the source command and exits 0 because dash exits 2 if this file is missing.
# PowerShell reads the POSIX section as a here-string. In sh, $0 is set and the first command is true.
${0+true} = @'
'
run_hook() {
    if "$@" -I -S -c 'import sys; sys.exit(sys.version_info < (3, 9))' </dev/null >/dev/null 2>&1; then
        if result=$("$@" -B -X utf8 "$CLAUDE_PLUGIN_ROOT/scripts/launch.py" --host claude-code --schema 1 claude_event 2>/dev/null) && [ -n "$result" ]; then
            printf '%s\n' "$result"
        else
            printf '%s\n' '{}'
        fi
        exit 0
    fi
}
if [ "${OS:-}" = Windows_NT ]; then
    export PYTHON_MANAGER_AUTOMATIC_INSTALL=false
    unset PYLAUNCHER_ALLOW_INSTALL PYLAUNCHER_ALWAYS_INSTALL
    run_hook py -3
fi
run_hook python3
run_hook python
printf '%s\n' '{}'
exit 0
: <<'#'
'@
$PSModuleAutoLoadingPreference = 'None'
$ProgressPreference = 'SilentlyContinue'
$env:PYTHON_MANAGER_AUTOMATIC_INSTALL = 'false'
$env:PYLAUNCHER_ALLOW_INSTALL = $null
$env:PYLAUNCHER_ALWAYS_INSTALL = $null
foreach ($name in 'py.exe', 'python3.exe', 'python.exe') {
    $python = Get-Command $name -CommandType Application -ErrorAction SilentlyContinue
    if (!$python) { continue }
    $flags = @()
    if ($name -eq 'py.exe') { $flags = @('-3') }
    try {
        & $python @flags -I -S -c 'import sys; sys.exit(sys.version_info < (3, 9))' *> $null
        if (!$? -or $LASTEXITCODE -ne 0) { continue }
    } catch { continue }
    try {
        $result = & $python @flags -B -X utf8 "$PSScriptRoot/launch.py" --host claude-code --schema 1 claude_event 2>$null
        if ($? -and $LASTEXITCODE -eq 0 -and $result) { $result; exit 0 }
    } catch { }
    break
}
'{}'
exit 0
#
