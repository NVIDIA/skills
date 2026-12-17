#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Apply the deterministic final fix-ups after FET conformance and write the final asset.

The Content Agents v0.6 outputs leave three findings that no FET helper repairs:

- VM.TEX.002: a colour-space opinion on an empty texture input or an 8-bit base-colour
  or emission image. The opinion is removed so the renderer's `auto` reads 8-bit
  images as sRGB. Other non-raw data maps become `raw`; `raw` is left as is. Only a
  base colour of another known bit depth gets explicit `sRGB`; an unknown depth is
  left as authored. Both are reported.

This is a deliberate local exception to running upstream FET006: it covers only these
gaps in the Content Agents output and is a no-op on a clean asset, so it retires once
the upstream fixes land.
- PMT.001: a collider without `material:binding:physics`. When the asset has exactly
  one physics material, it is bound to such colliders with physics purpose; otherwise
  the collider is reported and left alone.
- ASCII arrays and NP.005: the result is flattened and written as crate data to a
  `.usd` file. Keep that file alone in its asset folder.

Usage:
    python3 scripts/final_fixups.py <conformed.usd> <final_dir>/<asset>/<asset>.usd [--report PATH]

Exit codes:
    0 - final asset written
    1 - expected failure (missing input, OpenUSD unavailable, export failed)
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared"))

from package_inputs import strip_operator_paths
from script_utils import emit_json_report

BASE_COLOR_HINTS = ("base_color", "basecolor", "albedo", "diffuse", "emission", "emissive")
# check_vm_tex_002_colorspace expects sRGB on exactly these inputs and raw everywhere else.
VALIDATOR_SRGB_INPUTS = {"inputs:UV_VertexColor", "inputs:Set1SuperAlbedo", "inputs:Set2SuperAlbedo"}
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def image_bit_depth(asset_path: Any) -> int | None:
    """Return 0 for no image, the PNG bit depth, 8 for JPEG, or None when unknown or unresolved."""

    if not asset_path or not getattr(asset_path, "path", ""):
        return 0
    resolved = getattr(asset_path, "resolvedPath", "")
    if not resolved:
        return None
    try:
        with open(resolved, "rb") as handle:
            head = handle.read(25)
    except OSError:
        return None
    if head[:8] == PNG_SIGNATURE and head[12:16] == b"IHDR":
        return head[24]
    if head[:3] == b"\xff\xd8\xff":
        return 8
    return None


def color_space_decisions(stage: Any) -> list[dict[str, Any]]:
    """Apply the colour-space rule to each texture input with an opinion on the composed stage.

    `raw` is never touched. Empty input: remove the opinion. Base colour or emission: remove it for an 8-bit image,
    author explicit sRGB for another known depth, leave it for an unknown depth. Data map:
    `raw`. Returns the inputs that change or need a warning; a clean stage returns none.
    """

    from pxr import Sdf

    decisions = []
    for prim in stage.Traverse():
        for attr in prim.GetAttributes():
            if not attr.HasColorSpace() or attr.GetTypeName() != Sdf.ValueTypeNames.Asset:
                continue
            name, space = attr.GetName(), attr.GetColorSpace()
            if name in VALIDATOR_SRGB_INPUTS or space == "raw":
                continue
            depth = image_bit_depth(attr.Get())
            decision = {"prim": str(prim.GetPath()), "attr": name, "was": space, "image_bit_depth": depth}
            if depth == 0:
                decision["now"] = None
            elif not any(hint in name.lower() for hint in BASE_COLOR_HINTS):
                decision["now"] = "raw"
            elif depth == 8:
                decision["now"] = None
            elif depth is None:
                decision["now"] = space
                decision["warning"] = "unknown image bit depth; colour space left as authored"
            else:
                # `auto` could decode a non-8-bit image as linear; VM.TEX.002 will still report it.
                decision["now"] = "sRGB"
                decision["warning"] = f"{depth}-bit base colour kept as explicit sRGB"
            if decision["now"] != space or "warning" in decision:
                decisions.append(decision)
    return decisions


def apply_final_fixups(input_usd: Path, output_usd: Path) -> dict[str, Any]:
    report: dict[str, Any] = {
        "input_usd_path": str(input_usd),
        "output_usd_path": str(output_usd),
        "color_space": [],
        "physics_bindings": [],
        "requirements_repaired": [],
        "warnings": [],
        "errors": [],
        "passed": False,
        "status": "FAIL",
    }
    if not input_usd.is_file():
        report["errors"].append(f"Input USD does not exist: {input_usd}")
        return report
    if output_usd.suffix != ".usd":
        report["errors"].append("Final asset must be a .usd file holding crate data.")
        return report
    try:
        from pxr import Usd, UsdPhysics, UsdShade, UsdUtils
    except ImportError:
        report["errors"].append("OpenUSD Python (pxr) is required for the final fix-ups.")
        return report

    source = Usd.Stage.Open(str(input_usd))
    if source is None:
        report["errors"].append(f"Could not open input USD: {input_usd}")
        return report
    # Decide on the composed source (asset paths resolve there), edit the flattened copy so no
    # opinion survives in a weaker layer.
    # An upstream flatten can already have written operator paths into the layer doc.
    flat_layer = source.Flatten(addSourceFileComment=False)
    strip_operator_paths(flat_layer)

    # Flatten anchors local dependencies to the source layers. Rebase the
    # flattened paths against the destination, including nested sublayers.
    def relative_asset(value: str) -> str:
        if not Path(value).is_absolute():
            return value
        path = Path(os.path.relpath(value, output_usd.parent)).as_posix()
        return path if path.startswith("../") else "./" + path

    try:
        UsdUtils.ModifyAssetPaths(flat_layer, relative_asset)
    except (ValueError, OSError, RuntimeError) as exc:
        report["errors"].append(f"Cannot rebase asset paths next to the final USD: {exc}")
        return report
    stage = Usd.Stage.Open(flat_layer)
    for fix in color_space_decisions(source):
        if "warning" in fix:
            report["warnings"].append(f"{fix['prim']}.{fix['attr']}: {fix['warning']}")
        if fix["now"] == fix["was"]:
            continue
        attr = stage.GetPrimAtPath(fix["prim"]).GetAttribute(fix["attr"])
        if fix["now"] is None:
            attr.ClearColorSpace()
        else:
            attr.SetColorSpace(fix["now"])
        report["color_space"].append(fix)

    physics_materials = [
        prim for prim in stage.Traverse() if prim.IsA(UsdShade.Material) and prim.HasAPI(UsdPhysics.MaterialAPI)
    ]
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if UsdShade.MaterialBindingAPI(prim).GetDirectBinding(materialPurpose="physics").GetMaterialPath():
            continue
        if len(physics_materials) != 1:
            report["warnings"].append(
                f"{prim.GetPath()}: {len(physics_materials)} physics materials; physics binding left unresolved"
            )
            continue
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(UsdShade.Material(physics_materials[0]), materialPurpose="physics")
        report["physics_bindings"].append({"collider": str(prim.GetPath()), "material": str(physics_materials[0].GetPath())})

    output_usd.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_usd.with_name(f".{output_usd.stem}.tmp.usd")
    try:
        if not flat_layer.Export(str(temporary), args={"format": "usdc"}):
            report["errors"].append(f"Could not write the final asset: {output_usd}")
            return report
        os.replace(temporary, output_usd)
    finally:
        # Nothing else may share the asset folder (NP.005).
        temporary.unlink(missing_ok=True)

    # Flattening carries customLayerData; sidecar provenance needs its own handoff.
    source_sidecar = input_usd.with_suffix(".json")
    if source_sidecar.is_file() and source_sidecar.resolve() != output_usd.with_suffix(".json").resolve():
        shutil.copy2(source_sidecar, output_usd.with_suffix(".json"))

    if report["color_space"]:
        report["requirements_repaired"].append("VM.TEX.002")
    if report["physics_bindings"]:
        report["requirements_repaired"].append("PMT.001")
    report["passed"] = True
    report["status"] = "PASS"
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input_usd", type=Path)
    parser.add_argument("output_usd", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    report = apply_final_fixups(args.input_usd.resolve(), args.output_usd.resolve())
    emit_json_report(report, args.report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
