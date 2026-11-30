# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Loader for ``data/accelerator-map.json``, the L5 substitution map (ADR 0005, L5 PLAN 4.4).

Each row maps one CPU library to the NVIDIA library that replaces it, the skill ids whose
pick enables the guard for that row, the switch to suggest, a size rule and a size threshold.
Thresholds are ``null`` until the L5-T4 sweep sets them; ``size_threshold_for`` then returns
None and callers must treat the problem size as unknown.
``cpu_library`` keys are the values L2 writes to ``ruled_out_libraries`` in the pick record
(``highs``, ``cbc``, ``pulp``, ...); ``signals`` are the import and package tokens the L5-T3
detector matches to a row.

Public API:
  MAP_PATH, SIZE_RULES
  load(path=MAP_PATH) -> dict                 (checked in code; raises MapError)
  rows(m=None) -> list[dict]
  is_gpu_skill(skill_id, m=None) -> bool
  gpu_skill_ids(m=None) -> list[str]           (sorted, unique)
  expected_library_for(skill_id, m=None) -> str | None
  ruled_out_for(skill_id, m=None) -> list[str] (cpu_library keys, map order)
  size_threshold_for(library, m=None) -> None | int | float
      (library is a cpu_library key or an expected_library; None when unknown or unset)
  row_for_signal(token, m=None) -> dict | None (case-insensitive signal match)

Standard library only.
"""

from __future__ import annotations

import json
from pathlib import Path

__all__ = [
    "MapError", "MAP_PATH", "SIZE_RULES", "load", "rows", "is_gpu_skill", "gpu_skill_ids",
    "expected_library_for", "ruled_out_for", "size_threshold_for", "row_for_signal",
]

PLUGIN_ROOT = Path(__file__).resolve().parents[3]
MAP_PATH = PLUGIN_ROOT / "scripts" / "data" / "accelerator-map.json"

SIZE_RULES = (
    "advise_unless_known_small",
    "advise_above_threshold",
    "advise_if_skill_selected_above_threshold",
)
_ROW_KEYS = frozenset({"cpu_library", "signals", "expected_library", "skill_ids", "switch", "size_rule", "size_threshold"})
_TOP_KEYS = frozenset({"schema", "version", "source", "rows"})


class MapError(ValueError):
    """Raised with a short reason when the map is missing or malformed."""


def _str_list(value, where: str) -> None:
    if not isinstance(value, list) or any(not isinstance(v, str) or not v for v in value):
        raise MapError(f"{where}: not_a_list_of_strings")
    if len(set(value)) != len(value):
        raise MapError(f"{where}: duplicates")


def check_map(m) -> dict:
    if not isinstance(m, dict) or set(m) != _TOP_KEYS:
        raise MapError("map_bad_keys")
    if m["schema"] != 1:
        raise MapError("map_bad_schema_version")
    for key in ("version", "source"):
        if not isinstance(m[key], str) or not m[key]:
            raise MapError(f"map_bad_{key}")
    if not isinstance(m["rows"], list) or not m["rows"]:
        raise MapError("map_rows_not_a_list")
    seen = set()
    for i, row in enumerate(m["rows"]):
        where = f"rows[{i}]"
        if not isinstance(row, dict) or set(row) != _ROW_KEYS:
            raise MapError(f"{where}: bad_keys")
        for key in ("cpu_library", "expected_library", "switch"):
            if not isinstance(row[key], str) or not row[key]:
                raise MapError(f"{where}: bad_{key}")
        if row["cpu_library"] in seen:
            raise MapError(f"{where}: duplicate_cpu_library")
        seen.add(row["cpu_library"])
        _str_list(row["signals"], where + ".signals")
        _str_list(row["skill_ids"], where + ".skill_ids")
        if row["size_rule"] not in SIZE_RULES:
            raise MapError(f"{where}: bad_size_rule")
        threshold = row["size_threshold"]
        if threshold is not None and (isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or threshold <= 0):
            raise MapError(f"{where}: bad_size_threshold")
    return m


def load(path=MAP_PATH) -> dict:
    try:
        with open(path, "rb") as stream:
            m = json.load(stream)
    except FileNotFoundError as error:
        raise MapError("map_missing") from error
    except (OSError, ValueError) as error:
        raise MapError("map_unreadable") from error
    return check_map(m)


def rows(m=None) -> list:
    return list((m or load())["rows"])


def _rows_for_skill(skill_id: str, m) -> list:
    return [row for row in rows(m) if skill_id in row["skill_ids"]]


def is_gpu_skill(skill_id: str, m=None) -> bool:
    return bool(_rows_for_skill(skill_id, m))


def gpu_skill_ids(m=None) -> list:
    return sorted({sid for row in rows(m) for sid in row["skill_ids"]})


def expected_library_for(skill_id: str, m=None):
    """The one NVIDIA library the skill teaches; None when the skill is not in the map.

    Raises MapError if the map lists the same skill under two different expected libraries.
    """
    libs = {row["expected_library"] for row in _rows_for_skill(skill_id, m)}
    if not libs:
        return None
    if len(libs) > 1:
        raise MapError(f"skill_maps_to_several_libraries: {skill_id}")
    return libs.pop()


def ruled_out_for(skill_id: str, m=None) -> list:
    """CPU library keys the pick of ``skill_id`` rules out, in map order; empty when not a GPU skill."""
    return [row["cpu_library"] for row in _rows_for_skill(skill_id, m)]


def size_threshold_for(library: str, m=None):
    """Threshold for a cpu_library key, or the shared threshold of an expected_library; None if unset.

    For an expected_library whose rows carry different thresholds, the smallest is returned,
    because any row above it is already worth advising.
    """
    values = []
    for row in rows(m):
        if row["cpu_library"] == library:
            return row["size_threshold"]
        if row["expected_library"] == library and row["size_threshold"] is not None:
            values.append(row["size_threshold"])
    return min(values) if values else None


def row_for_signal(token: str, m=None):
    """Row whose ``signals`` contain ``token`` (case-insensitive), or None."""
    needle = token.strip().lower()
    for row in rows(m):
        if needle in (s.lower() for s in row["signals"]):
            return row
    return None
