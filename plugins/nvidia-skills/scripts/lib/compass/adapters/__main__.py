# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render adapters/capabilities.json from the adapters' declarations (``render``); run as a module, print it.

Layout: one row per known host (``adapters.KNOWN_HOSTS`` plus any adapter file), sorted by host id, each row
separated from the next by a blank line, and ``null`` for a host whose adapter file is not present yet.
Every host therefore owns a fixed block with an unchanged line on either side, so parallel branches that each
add one adapter change only their own row and merge without conflicts.
"""
import json
import sys

from . import declarations


def render() -> str:
    data = declarations()
    rows = []
    for host, row in data["adapters"].items():
        body = json.dumps(row, indent=2, sort_keys=True).replace("\n", "\n  ")
        rows.append("  %s: %s" % (json.dumps(host), body))
    return '{\n  "schema": %s,\n  "adapters": {\n\n%s\n\n  }\n}\n' % (
        json.dumps(data["schema"]), ",\n\n".join(rows))


if __name__ == "__main__":
    sys.stdout.write(render())
