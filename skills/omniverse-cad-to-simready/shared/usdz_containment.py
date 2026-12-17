# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check USDZ dependencies without extracting files or composing a stage."""

from pathlib import Path, PurePosixPath
import posixpath
import re


def validate_usdz(path: Path) -> None:
    from pxr import Ar, Sdf, UsdUtils

    archive = Sdf.ZipFile.Open(str(path))
    names = archive.GetFileNames() if archive else []
    members = set(names)
    layer_suffixes = {".usd", ".usda", ".usdc"}
    if not names or len(members) != len(names) or PurePosixPath(names[0]).suffix.lower() not in layer_suffixes:
        raise ValueError(f"USDZ has no unambiguous root layer: {path.name}")

    for name in names:
        member = PurePosixPath(name)
        if (member.is_absolute() or ".." in member.parts or member.as_posix() != name
                or any(c in name for c in "\\:[]") or member.suffix.lower() == ".usdz"):
            raise ValueError(f"Unsafe or unsupported USDZ member: {name}")

    # Check even disconnected layers. Only authored member paths are inspected,
    # never the host filesystem or an external resolver for their targets.
    for name in names:
        if PurePosixPath(name).suffix.lower() not in layer_suffixes:
            continue
        layer = Sdf.Layer.OpenAsAnonymous(Ar.JoinPackageRelativePath(str(path), name))
        if layer is None:
            raise ValueError(f"Cannot read USDZ layer: {name}")

        def check(target: str) -> str:
            if not target:
                return target
            if any(c in target for c in "\\:") or target.startswith("/"):
                raise ValueError(f"External dependency in USDZ layer: {name}")
            resolved = posixpath.normpath(posixpath.join(posixpath.dirname(name), target))
            if resolved not in members:
                if "<UDIM>" in resolved:
                    pattern = re.compile(re.escape(resolved).replace("<UDIM>", r"1[0-9]{3}"))
                    if any(pattern.fullmatch(item) for item in members):
                        return target
                raise ValueError(f"Missing or escaping USDZ dependency in layer: {name}")
            return target

        UsdUtils.ModifyAssetPaths(layer, check)
