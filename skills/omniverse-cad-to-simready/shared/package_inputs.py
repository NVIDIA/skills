# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inspect local USD dependencies one layer at a time, before copying or composing them."""

from pathlib import Path


def local_dependencies(root: Path, source_root: Path, *, rebase_identifier: bool = False) -> tuple[list[Path], set[Path]]:
    from pxr import Sdf, UsdUtils

    pending = [root.resolve()]
    layers: list[Path] = []
    seen: set[Path] = set()
    files: set[Path] = set()
    while pending:
        layer = pending.pop()
        if layer in seen:
            continue
        seen.add(layer)
        if not layer.is_relative_to(source_root):
            raise ValueError("A USD layer is outside the source asset folder.")
        layers.append(layer)
        inspected = Sdf.Layer.OpenAsAnonymous(str(layer))
        if inspected is None:
            raise ValueError(f"Cannot read USD layer: {layer.name}")
        # Assembly replaces the root's asset identity when it renames the file.
        if rebase_identifier and layer == root and inspected.defaultPrim:
            prim = inspected.GetPrimAtPath("/" + inspected.defaultPrim)
            if prim and "identifier" in prim.assetInfo:
                info = dict(prim.assetInfo)
                del info["identifier"]
                prim.assetInfo = info
        paths: set[str] = set()

        def collect(authored: str) -> str:
            paths.add(authored)
            return authored

        UsdUtils.ModifyAssetPaths(inspected, collect)
        for authored in sorted(paths):
            if not authored:
                continue
            if "://" in authored:
                if rebase_identifier and authored.lower().startswith(("http://", "https://", "omniverse://", "s3://", "ngc://", "mdl://")):
                    continue
                raise ValueError("A dependency requires an external resolver.")

            dependency = (layer.parent / authored).resolve()
            if not dependency.is_relative_to(source_root):
                raise ValueError("A USD dependency is outside the source asset folder.")
            if not dependency.is_file():
                raise ValueError(f"A USD dependency is missing: {authored}")
            files.add(dependency)
            if dependency.suffix.lower() in {".usd", ".usda", ".usdc"}:
                pending.append(dependency)
    return layers, files
