# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the selected CLI's isolated wheel without importing its native runtime."""

from importlib import metadata
import os
from pathlib import Path

from upstream_versions import expected_versions, version_mismatches


def check_asset_version(executable: str) -> tuple[str | None, list[str]]:
    root = Path(executable).resolve().parent.parent
    site = root / ("Lib/site-packages" if os.name == "nt" else "lib/python3.12/site-packages")
    package = "usd-convert-asset"
    try:
        versions = [
            dist.version for dist in metadata.distributions(name=package, path=[str(site)])
        ]
    except (OSError, ValueError):
        versions = []
    if len(versions) != 1 or not versions[0]:
        return None, ["Cannot verify usd-convert-asset in the selected CLI environment. Re-run preflight."]
    installed = versions[0]
    return installed, version_mismatches(expected_versions([package]), {package: installed})
