: <<'WINDOWS'
@echo off
setlocal DisableDelayedExpansion
rem SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
rem SPDX-License-Identifier: Apache-2.0
set "FINDER_PYTHON="
set "FINDER_PY_FLAG="
set "FINDER_LAUNCH=%~dp0launch.py"
set "FINDER_HOST=%~1"
set "FINDER_ENTRY=%~2"
set "PYTHON_MANAGER_AUTOMATIC_INSTALL=false"
set "PYLAUNCHER_ALLOW_INSTALL="
set "PYLAUNCHER_ALWAYS_INSTALL="
rem Search only PATH and skip the Store's WindowsApps execution aliases.
for %%N in (py.exe python.exe python3.exe) do if not defined FINDER_PYTHON (
    for /f "delims=" %%P in ('"%SystemRoot%\System32\where.exe" $PATH:%%N 2^>nul') do (
        for %%D in ("%%~dpP.") do if /i not "%%~nxD"=="WindowsApps" if not defined FINDER_PYTHON (
            set "FINDER_PYTHON=%%P"
            if "%%N"=="py.exe" set "FINDER_PY_FLAG=-3"
        )
    )
)
if not defined FINDER_PYTHON goto neutral
rem Capture stdout without cmd's 8K line limit. Use PowerShell language primitives only.
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -NonInteractive -Command ^
  "$PSModuleAutoLoadingPreference='None'; $flags=@(); if ($env:FINDER_PY_FLAG) { $flags=@('-3') };" ^
  "try { $reply=@(& $env:FINDER_PYTHON @flags -I -S -B -X utf8 $env:FINDER_LAUNCH --host $env:FINDER_HOST --schema 1 $env:FINDER_ENTRY 2>$null);" ^
  "if ($LASTEXITCODE -eq 0 -and $reply.Count -eq 1 -and $reply[0]) { [Console]::WriteLine($reply[0]); exit 0 } } catch {}; [Console]::WriteLine('{}')" 2>nul
if not errorlevel 1 exit /b 0
:neutral
echo {}
exit /b 0
WINDOWS
# Publish stdout only when the one Python invocation succeeds.
neutral() { printf '%s\n' '{}'; exit 0; }
run_python() {
    if reply=$("$@" 2>/dev/null) && [ -n "$reply" ]; then printf '%s\n' "$reply"; else neutral; fi
    exit 0
}
runner=${0%/*}/launch.py
host=$1
entry=$2
if [ "${OS:-}" = Windows_NT ]; then
    export PYTHON_MANAGER_AUTOMATIC_INSTALL=false
    unset PYLAUNCHER_ALLOW_INSTALL PYLAUNCHER_ALWAYS_INSTALL
    runner=$(cygpath -w "$runner" 2>/dev/null) || neutral
    # Traverse PATH so an earlier Store alias cannot hide a real installation.
    IFS=:
    set -f
    for name in py.exe python.exe python3.exe; do
        for dir in $PATH; do
            case "${dir%/}" in ''|*/[Ww][Ii][Nn][Dd][Oo][Ww][Ss][Aa][Pp][Pp][Ss]) continue;; esac
            python=$dir/$name
            [ -f "$python" ] && [ -x "$python" ] || continue
            if [ "$name" = py.exe ]; then set -- -3; else set --; fi
            run_python "$python" "$@" -I -S -B -X utf8 "$runner" --host "$host" --schema 1 "$entry"
        done
    done
else
    for name in python3 python; do
        python=$(command -v "$name") || continue
        run_python "$python" -I -S -B -X utf8 "$runner" --host "$host" --schema 1 "$entry"
    done
fi
neutral
