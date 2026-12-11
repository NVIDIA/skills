: <<'WINDOWS'
@echo off
REM SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
REM SPDX-License-Identifier: Apache-2.0
if exist "%~dp0run-hook.cmd" "%~dp0run-hook.cmd" claude-code session_start
echo {}
exit /b 0
WINDOWS
if [ -r "$CLAUDE_PLUGIN_ROOT/scripts/run-hook.cmd" ]; then
    exec /bin/sh "$CLAUDE_PLUGIN_ROOT/scripts/run-hook.cmd" claude-code session_start
fi
printf '%s\n' '{}'
