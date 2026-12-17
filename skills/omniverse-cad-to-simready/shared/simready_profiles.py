#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve targets from the installed Foundation catalog, without a release table.

Matches WU #2347/#2384: bare names select the highest stable version whose
entry is not marked draft, deprecated, prerelease or pre_release.
"""
from __future__ import annotations

import argparse
from importlib.resources import files
import json
from pathlib import Path
import re
import tomllib

from upstream_versions import load_upstream_version_manifest
from script_utils import issue_requirement

DEFAULT_PROFILE = load_upstream_version_manifest()["simready"]["default_profile"]
DEFAULT_PROFILE_VERSION = None


def profile_arguments(profile: str, version: str | None) -> list[str]:
    return ["--profile", profile, *(["--profile-version", version] if version else [])]


def profile_versions(spec_root: Path) -> dict[str, dict[str, bool]]:
    catalog: dict[str, dict[str, bool]] = {}
    for path in sorted((spec_root / "profiles").glob("*.toml")):
        payload = tomllib.loads(path.read_text(encoding="utf-8"))
        for name, versions in payload.items():
            if not isinstance(versions, dict):
                continue
            for version, entry in versions.items():
                catalog.setdefault(name, {})[version] = (
                    isinstance(entry, dict)
                    and not any(entry.get(flag) is True for flag in ("draft", "deprecated", "prerelease", "pre_release"))
                    and re.fullmatch(r"\d+\.\d+\.\d+", version) is not None
                )
    return catalog


def resolve_profile(profile: str, version: str | None = None, *, spec_root: Path | None = None) -> tuple[str, str]:
    root = spec_root or Path(str(files("simready.foundation.tier_core")))
    versions = profile_versions(root).get(profile, {})
    if version is not None:
        if version not in versions:
            raise ValueError(f"{profile}@{version} is not registered in the selected Foundation catalog")
        return profile, version
    eligible = [value for value, released in versions.items() if released]
    if not eligible:
        raise ValueError(f"{profile} has no released version in the selected Foundation catalog; select a registered profile/version explicitly")
    return profile, max(eligible, key=lambda value: tuple(map(int, value.split("."))))


def profile_requires_requirement(profile: str, version: str | None, requirement: str, *, spec_root: Path | None = None) -> bool:
    """Inspect required features and dependencies in the same installed catalog."""
    root = spec_root or Path(str(files("simready.foundation.tier_core")))
    name, selected = resolve_profile(profile, version, spec_root=root)
    entry = {}
    for path in sorted((root / "profiles").glob("*.toml")):
        entry.update(tomllib.loads(path.read_text(encoding="utf-8")).get(name, {}).get(selected, {}))
    pending = list(entry.get("features", []))
    seen = set()
    while pending:
        feature = pending.pop()
        if feature.get("optional") is True:
            continue
        for feature_id, details in feature.items():
            if feature_id == "optional":
                continue
            key = (feature_id, details["version"])
            if key in seen:
                continue
            seen.add(key)
            payload = json.loads((root / "features" / f"{key[0]}-{key[1]}.json").read_text(encoding="utf-8"))
            if any((issue_requirement({"requirement": {"code": item}}) or "").split("@", 1)[0] == requirement for item in payload.get("requirements", [])):
                return True
            pending.extend(payload.get("dependencies", []))
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default=DEFAULT_PROFILE)
    parser.add_argument("--profile-version")
    parser.add_argument("--spec-root", type=Path)
    parser.add_argument("--include-catalog", action="store_true")
    args = parser.parse_args()
    if args.include_catalog:
        root = args.spec_root or Path(str(files("simready.foundation.tier_core")))
        available = [
            {"name": name, "version": version}
            for name, versions in profile_versions(root).items()
            for version, released in versions.items() if released
        ]
        try:
            name, version = resolve_profile(args.profile, args.profile_version, spec_root=root)
        except ValueError as exc:
            print(json.dumps({"error": str(exc), "available_profiles": available}))
            return
        print(json.dumps({"name": name, "version": version, "available_profiles": available}))
        return
    name, version = resolve_profile(args.profile, args.profile_version, spec_root=args.spec_root)
    print(json.dumps({"name": name, "version": version}))


if __name__ == "__main__":
    main()
