#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load the CAD-to-SimReady tested upstream lock manifest."""

from __future__ import annotations

from functools import lru_cache
import json
import re
from pathlib import Path
from typing import Any, Iterable


UPSTREAM_VERSION_MANIFEST_PATH = Path(__file__).resolve().parents[1] / "upstream-versions.lock.json"


@lru_cache(maxsize=1)
def load_upstream_version_manifest() -> dict[str, Any]:
    payload = json.loads(UPSTREAM_VERSION_MANIFEST_PATH.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "1.0":
        raise ValueError(f"unsupported upstream version manifest: {UPSTREAM_VERSION_MANIFEST_PATH}")
    return payload


def git_upstreams() -> dict[str, dict[str, str]]:
    return load_upstream_version_manifest()["git_upstreams"]


def package_version(name: str) -> str:
    return str(load_upstream_version_manifest()["python_packages"][name])


def package_requirement(name: str) -> str:
    return f"{name}{compatible_range(package_version(name))}"


def runtime_package_names(runtime: str, *, no_deps: bool = False) -> tuple[str, ...]:
    key = "no_deps" if no_deps else "packages"
    return tuple(load_upstream_version_manifest()["runtime_sets"][runtime][key])


def runtime_requirements(runtime: str, *, no_deps: bool = False) -> tuple[str, ...]:
    names = runtime_package_names(runtime, no_deps=no_deps)
    if load_upstream_version_manifest()["runtime_sets"][runtime].get("version_policy") == "exact":
        return tuple(f"{name}=={package_version(name)}" for name in names)
    return tuple(package_requirement(name) for name in names)


def expected_versions(names: Iterable[str]) -> dict[str, str]:
    return {name: package_version(name) for name in names}


def version_probe_code(names: Iterable[str]) -> str:
    distributions = tuple(names)
    return (
        "import importlib.metadata as m, json; "
        f"names={distributions!r}; "
        "norm=lambda value: value.lower().replace('_', '-').replace('.', '-'); "
        "installed={norm(d.metadata['Name']): d.version for d in m.distributions() if d.metadata['Name']}; "
        "print(json.dumps({name: installed.get(norm(name)) for name in names}, sort_keys=True))"
    )


def release_tuple(value: str | None) -> tuple[int, int, int] | None:
    """Accept stable three-part release tags, including calendar versions.

    Pre/dev/local builds are not implicitly qualified by a stable release range.
    This stdlib-only module also runs before any dependency environment exists.
    """
    match = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)", value or "")
    return tuple(map(int, match.groups())) if match else None


def compatible_range(minimum: str) -> str:
    release = release_tuple(minimum)
    if release is None:
        raise ValueError(f"not a stable release version: {minimum}")
    major, minor, patch = release
    return f">={major}.{minor}.{patch},<{major}.{minor + 1}"


def compatible_version(minimum: str, actual: str | None) -> bool:
    lower, found = release_tuple(minimum), release_tuple(actual)
    return bool(lower and found and found[:2] == lower[:2] and found >= lower)


def version_mismatches(expected: dict[str, str], installed: dict[str, str | None]) -> list[str]:
    return [
        f"requires {name}{compatible_range(version)}, found {installed.get(name) or 'not installed'}"
        for name, version in expected.items()
        if not compatible_version(version, installed.get(name))
    ]


def runtime_version_mismatches(runtime: str, installed: dict[str, str | None]) -> list[str]:
    names = (*runtime_package_names(runtime), *runtime_package_names(runtime, no_deps=True))
    expected = expected_versions(names)
    if load_upstream_version_manifest()["runtime_sets"][runtime].get("version_policy") == "exact":
        return [
            f"requires {name}=={version}, found {installed.get(name) or 'not installed'}"
            for name, version in expected.items()
            if installed.get(name) != version
        ]
    return version_mismatches(expected, installed)
