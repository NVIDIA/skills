: <<'WINDOWS'
@echo off
setlocal DisableDelayedExpansion
rem SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
rem SPDX-License-Identifier: Apache-2.0
set "interpreter="
set "launcher="
set "PYTHON_MANAGER_AUTOMATIC_INSTALL=false"
set "PYLAUNCHER_ALLOW_INSTALL="
set "PYLAUNCHER_ALWAYS_INSTALL="
rem Search only PATH. Skip WindowsApps execution aliases, which can open the Store.
for %%N in (py.exe python.exe python3.exe) do if not defined interpreter (
    for /f "delims=" %%P in ('"%SystemRoot%\System32\where.exe" $PATH:%%N 2^>nul') do (
        for %%D in ("%%~dpP.") do if /i not "%%~nxD"=="WindowsApps" if not defined interpreter (
            set "interpreter=%%P"
            if "%%N"=="py.exe" set "launcher=-3"
        )
    )
)
if defined interpreter (
    "%interpreter%" %launcher% -I -S -B -X utf8 "%~dp0run_hook.py" --host "%~1" --schema 1 "%~2" 2>nul
    if not errorlevel 1 exit /b 0
)
echo {}
exit /b 0
WINDOWS
# A successful invocation writes the single JSON reply from run_hook.py.
neutral() { printf '%s\n' '{}'; exit 0; }
runner=${0%/*}/run_hook.py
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
            "$python" "$@" -I -S -B -X utf8 "$runner" --host "$host" --schema 1 "$entry" 2>/dev/null || neutral
            exit 0
        done
    done
else
    for name in python3 python; do
        python=$(command -v "$name") || continue
        "$python" -I -S -B -X utf8 "$runner" --host "$host" --schema 1 "$entry" 2>/dev/null || neutral
        exit 0
    done
fi
neutral
