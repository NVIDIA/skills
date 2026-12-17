#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Declare the length unit and up axis of a converted asset whose source format has neither.

STL, OBJ, and ordinary PLY store unitless coordinates with no up axis, so converters
choose both (for example centimetres and Y-up). When the real source unit or up axis
is known, this script re-declares the converted stage's `metersPerUnit` or `upAxis`.
Coordinates are not changed: they are the source's own numbers, and only the
converter's guess about what they mean is replaced.

With `--suggest-for-size MIN MAX` it changes nothing and reports which source
units put the largest dimension inside the expected size range for the identified
object; `suggested_unit` is set only when exactly one unit fits.

With `--suggest-up-axis` it changes nothing and reports the face the object rests
on: for each of -X/+X/-Y/+Y/-Z/+Z, the area of faces lying flat at that extreme of the
bounds. The largest is the resting face; `suggested_up_axis` is set only when it maps
to +Y or +Z (anything else needs a rotation, not a declaration).

Usage:
    python3 scripts/declare_source_units.py <converted.usd> --source-units m [--report PATH]
    python3 scripts/declare_source_units.py <converted.usd> --source-up-axis Z [--report PATH]
    python3 scripts/declare_source_units.py <converted.usd> --suggest-for-size 0.07 0.15 [--report PATH]
    python3 scripts/declare_source_units.py <converted.usd> --suggest-up-axis [--report PATH]

Arguments:
    converted.usd           USD written by convert-to-usd for an STL, OBJ, or PLY source.
    --source-units UNIT     Real length unit of the source coordinates: m, dm, cm, mm, um, in, or ft.
    --source-up-axis AXIS   Real up axis of the source coordinates: Y or Z.
    --suggest-for-size MIN MAX
                            Expected largest dimension of the real object, in metres.
    --suggest-up-axis       Report the resting face and the up axis it implies.
    --report PATH           Optional path to write the report (JSON).

Exit codes:
    0 - unit or up axis declared (or already matching), or suggestion reported
    1 - expected failure (missing file, OpenUSD unavailable, unreadable stage)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared"))

from script_utils import usd_bounds_metadata

SOURCE_UNIT_METERS = {
    "m": 1.0,
    "dm": 0.1,
    "cm": 0.01,
    "mm": 0.001,
    "um": 1e-6,
    "in": 0.0254,
    "ft": 0.3048,
}
UNIT_TOLERANCE = 1e-12


def _bounds(Usd: Any, UsdGeom: Any, stage: Any, meters_per_unit: float) -> dict[str, Any]:
    return usd_bounds_metadata(
        Usd,
        UsdGeom,
        stage,
        meters_per_unit=meters_per_unit,
        use_extents_hint=False,
        fallback_to_pseudo_root=True,
        empty_as_null=True,
    )["meters"]


def _open_stage(usd_path: Path, report: dict[str, Any]) -> tuple[Any, Any, Any] | None:
    """Return (Usd, UsdGeom, stage), or record why the converted USD cannot be opened."""

    if not usd_path.is_file():
        report["errors"].append(f"Converted USD does not exist: {usd_path}")
        return None
    try:
        from pxr import Usd, UsdGeom
    except ImportError:
        report["errors"].append(
            "OpenUSD Python (pxr) is required. Run this script with the repo or validation environment Python."
        )
        return None
    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        report["errors"].append(f"Could not open converted USD: {usd_path}")
        return None
    return Usd, UsdGeom, stage


def _declare_stage_metadata(stage: Any, report: dict[str, Any], key: str, target: Any, same: Any) -> Any:
    """Set stage metadata `key` on the root layer and every layer that agrees with it; return the old value."""

    root_layer = stage.GetRootLayer()
    before = root_layer.pseudoRoot.GetInfo(key) if root_layer.pseudoRoot.HasInfo(key) else None
    # Keep every converter-written layer that declares the same value in agreement with the root.
    layers = [root_layer] + [
        layer
        for layer in stage.GetUsedLayers()
        if layer is not root_layer
        and not layer.anonymous
        and layer.pseudoRoot.HasInfo(key)
        and before is not None
        and same(layer.pseudoRoot.GetInfo(key), before)
    ]
    if before is not None and same(before, target):
        report["warnings"].append(f"{key} already matches the declared source value `{target}`.")
        return before
    for layer in layers:
        layer.pseudoRoot.SetInfo(key, target)
        if not layer.Save():
            report["errors"].append(f"Could not save layer: {layer.identifier}")
        report["layers_updated"].append(layer.identifier)
    return before


def declare_source_units(usd_path: Path, source_units: str) -> dict[str, Any]:
    """Set `metersPerUnit` on the converted layers to the declared source unit."""

    target = SOURCE_UNIT_METERS[source_units]
    report: dict[str, Any] = {
        "usd_path": str(usd_path),
        "source_units": source_units,
        "meters_per_unit_before": None,
        "meters_per_unit_after": None,
        "layers_updated": [],
        "bounds_meters_before": None,
        "bounds_meters_after": None,
        "warnings": [],
        "errors": [],
    }
    opened = _open_stage(usd_path, report)
    if opened is None:
        return report
    Usd, UsdGeom, stage = opened
    before = UsdGeom.GetStageMetersPerUnit(stage)
    report["meters_per_unit_before"] = before
    report["bounds_meters_before"] = _bounds(Usd, UsdGeom, stage, before)
    _declare_stage_metadata(
        stage, report, UsdGeom.Tokens.metersPerUnit, target, lambda value, other: abs(value - other) <= UNIT_TOLERANCE
    )
    after = UsdGeom.GetStageMetersPerUnit(Usd.Stage.Open(str(usd_path)))
    report["meters_per_unit_after"] = after
    before_bounds = report["bounds_meters_before"]
    report["bounds_meters_after"] = (
        {key: [value * after / before for value in values] for key, values in before_bounds.items()}
        if before_bounds
        else None
    )
    return report


def declare_source_up_axis(usd_path: Path, source_up_axis: str) -> dict[str, Any]:
    """Set `upAxis` on the converted layers to the declared source up axis; coordinates are unchanged."""

    report: dict[str, Any] = {
        "usd_path": str(usd_path),
        "source_up_axis": source_up_axis,
        "up_axis_before": None,
        "up_axis_after": None,
        "layers_updated": [],
        "warnings": [],
        "errors": [],
    }
    opened = _open_stage(usd_path, report)
    if opened is None:
        return report
    Usd, UsdGeom, stage = opened
    report["up_axis_before"] = UsdGeom.GetStageUpAxis(stage)
    _declare_stage_metadata(stage, report, UsdGeom.Tokens.upAxis, source_up_axis, lambda value, other: value == other)
    report["up_axis_after"] = UsdGeom.GetStageUpAxis(Usd.Stage.Open(str(usd_path)))
    return report


def suggest_source_units(usd_path: Path, expected_min_m: float, expected_max_m: float) -> dict[str, Any]:
    """List the source units that put the asset's largest dimension inside the expected size range."""

    report: dict[str, Any] = {
        "usd_path": str(usd_path),
        "expected_size_m": [expected_min_m, expected_max_m],
        "meters_per_unit": None,
        "largest_dimension_source_units": None,
        "candidates": [],
        "suggested_unit": None,
        "warnings": [],
        "errors": [],
    }
    if not 0 < expected_min_m <= expected_max_m:
        report["errors"].append("Expected size range must satisfy 0 < MIN <= MAX metres.")
        return report
    opened = _open_stage(usd_path, report)
    if opened is None:
        return report
    Usd, UsdGeom, stage = opened
    meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
    bounds = _bounds(Usd, UsdGeom, stage, meters_per_unit)
    if not bounds:
        report["errors"].append("Converted USD has no geometry bounds.")
        return report
    largest_raw = max(bounds["size"]) / meters_per_unit
    report["meters_per_unit"] = meters_per_unit
    report["largest_dimension_source_units"] = largest_raw
    report["candidates"] = [
        {"unit": unit, "largest_dimension_m": largest_raw * meters}
        for unit, meters in SOURCE_UNIT_METERS.items()
        if expected_min_m <= largest_raw * meters <= expected_max_m
    ]
    if len(report["candidates"]) == 1:
        report["suggested_unit"] = report["candidates"][0]["unit"]
    else:
        report["warnings"].append(
            f"{len(report['candidates'])} source units fit the expected size range; ask the user for the unit."
        )
    return report


def _world_triangles(Usd: Any, UsdGeom: Any, stage: Any) -> list[tuple[Any, Any, Any]]:
    triangles = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = mesh.GetPointsAttr().Get() or []
        counts = mesh.GetFaceVertexCountsAttr().Get() or []
        indices = mesh.GetFaceVertexIndicesAttr().Get() or []
        to_world = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        world = [to_world.Transform(point) for point in points]
        start = 0
        for count in counts:
            face = indices[start : start + count]
            start += count
            for corner in range(1, count - 1):
                triangles.append((world[face[0]], world[face[corner]], world[face[corner + 1]]))
    return triangles


def suggest_up_axis(usd_path: Path, *, flat: float = 0.95, slab: float = 0.02) -> dict[str, Any]:
    """Find the face the object rests on and the up axis it implies.

    For each axis direction, sum the area of triangles whose normal is within `flat` of that
    axis and that lie in the outermost `slab` of the bounds on that side. The side with the
    largest flat area is the resting face. Its position decides the sign, so winding order
    does not matter. This is the most stable pose: a tall box-shaped object would rest on its
    side, so compare the result with the identified object's normal resting orientation.
    """

    report: dict[str, Any] = {
        "usd_path": str(usd_path),
        "stage_up_axis": None,
        "flat_area_by_side": {},
        "resting_face": None,
        "suggested_up_axis": None,
        "warnings": [],
        "errors": [],
    }
    opened = _open_stage(usd_path, report)
    if opened is None:
        return report
    Usd, UsdGeom, stage = opened
    report["stage_up_axis"] = UsdGeom.GetStageUpAxis(stage)
    triangles = _world_triangles(Usd, UsdGeom, stage)
    if not triangles:
        report["errors"].append("Converted USD has no mesh triangles.")
        return report
    low = [min(vertex[axis] for triangle in triangles for vertex in triangle) for axis in range(3)]
    high = [max(vertex[axis] for triangle in triangles for vertex in triangle) for axis in range(3)]
    areas = {f"{sign}{name}": 0.0 for name in "XYZ" for sign in "-+"}
    for a, b, c in triangles:
        normal = (b - a) ^ (c - a)
        area = normal.GetLength() / 2.0
        if area <= 0.0:
            continue
        for axis, name in enumerate("XYZ"):
            if abs(normal[axis]) < flat * 2.0 * area:
                continue
            centre = (a[axis] + b[axis] + c[axis]) / 3.0
            band = slab * max(high[axis] - low[axis], 1e-12)
            if centre - low[axis] <= band:
                areas[f"-{name}"] += area
            elif high[axis] - centre <= band:
                areas[f"+{name}"] += area
    report["flat_area_by_side"] = {side: round(value, 12) for side, value in areas.items()}
    resting = max(areas, key=areas.get)
    if areas[resting] <= 0.0:
        report["warnings"].append("No flat resting face found; ask the user for the up axis.")
        return report
    report["resting_face"] = resting
    up = {"-Y": "Y", "-Z": "Z"}.get(resting)
    if up is None:
        report["warnings"].append(
            f"The object rests on its {resting} side; declaring upAxis cannot stand it upright. "
            "Ask the user; it needs a rotation."
        )
    else:
        report["suggested_up_axis"] = up
    return report


def inspect_stage(usd_path: Path) -> dict[str, Any]:
    """Read the output stage units and geometry without editing layers."""
    try:
        from pxr import Usd, UsdGeom

        stage = Usd.Stage.Open(str(usd_path), Usd.Stage.LoadAll)
        return {
            "has_geometry": any(
                prim.IsA(UsdGeom.PointBased)
                for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies())
            ),
            "meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage),
            "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
            "errors": [],
        }
    except Exception as exc:
        return {"errors": [f"Could not inspect converted USD: {exc}"]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("usd_path", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source-units", choices=sorted(SOURCE_UNIT_METERS))
    mode.add_argument("--source-up-axis", choices=("Y", "Z"))
    mode.add_argument(
        "--suggest-for-size",
        nargs=2,
        type=float,
        metavar=("MIN_M", "MAX_M"),
        help="Report which source units put the largest dimension inside this expected range; changes nothing.",
    )
    mode.add_argument(
        "--suggest-up-axis",
        action="store_true",
        help="Report the resting face and the up axis it implies; changes nothing.",
    )
    mode.add_argument(
        "--inspect-stage",
        action="store_true",
        help="Report metersPerUnit and upAxis without modifying the stage.",
    )
    parser.add_argument("--report", type=Path, help="Write a JSON report to this path.")
    args = parser.parse_args(argv)

    usd_path = args.usd_path.resolve()
    if args.inspect_stage:
        report = inspect_stage(usd_path)
    elif args.suggest_for_size:
        report = suggest_source_units(usd_path, *args.suggest_for_size)
    elif args.suggest_up_axis:
        report = suggest_up_axis(usd_path)
    elif args.source_up_axis:
        report = declare_source_up_axis(usd_path, args.source_up_axis)
    else:
        report = declare_source_units(usd_path, args.source_units)
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 1 if report["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
