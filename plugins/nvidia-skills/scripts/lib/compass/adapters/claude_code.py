# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Claude Code adapter: the hook protocol the base class implements (https://code.claude.com/docs/en/hooks)."""
import os
import re

from .base import Adapter

# Devin CLI loads Claude Code plugin hooks (``hooks/hooks.json``) and imported Claude Code user-config hooks. This
# plugin does not support Devin, so when Devin runs a Claude Code hook the call returns the empty output and does
# nothing. Devin sets this variable for every hook command it runs, and not for the agent's own shell commands.
DEVIN_HOOK_ENV = "DEVIN_PROJECT_DIR"

# The Claude desktop app (Code tab, Claude Code 2.1.331) puts its own ``<system-reminder>`` block in front of the
# first message of a session, and the UserPromptSubmit hook receives that block inside ``prompt``.
# The block is about 4,400 characters of workspace and branch instructions, so routing it with the user's words
# hid the right skill ("below_threshold") or picked an unrelated one.
# Only complete blocks are removed; text outside them, including an unmatched tag, is kept as the user's.
_HOST_REMINDER = re.compile(r"<system-reminder>.*?</system-reminder>", re.DOTALL)


def without_host_reminders(prompt):
    """``prompt`` with every complete ``<system-reminder>`` block removed and outer whitespace trimmed."""
    if not isinstance(prompt, str) or "<system-reminder>" not in prompt:
        return prompt
    return _HOST_REMINDER.sub("", prompt).strip()


class ClaudeCodeAdapter(Adapter):
    def foreign_host(self):
        return "devin" if os.environ.get(DEVIN_HOOK_ENV) else None

    def prompt_of(self, payload):
        return without_host_reminders(super().prompt_of(payload))


ADAPTER = ClaudeCodeAdapter
