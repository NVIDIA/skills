# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# In the manifest, ${0+true} expands to the sh builtin true. PowerShell assigns its here-string to that variable.
# The sh here-document then skips the Windows command.
run_hook() {
    if "$@" -I -S -c 'import sys; sys.exit(sys.version_info < (3, 9))' </dev/null >/dev/null 2>&1; then
        exec "$@" -B -X utf8 "$CLAUDE_PLUGIN_ROOT/scripts/launch.py" --host claude-code --schema 1 claude_event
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
