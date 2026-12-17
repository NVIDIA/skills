# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inspect local USD dependencies one layer at a time, before copying or composing them."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any


SUPPORTED_REFERENCED_SUFFIXES = {".usd", ".usda", ".usdc", ".usdz", ".png", ".jpg", ".jpeg", ".exr", ".m4a", ".mp3", ".wav"}
KNOWN_ASSET_SUFFIXES = {".mdl", ".tif", ".tiff", ".tga", ".hdr"}


_SR004_STRING_FIELDS = frozenset({
    "author",
    "asset_license",
    "asset_type",
    "category",
    "asset_name",
    "source_file",
    "usd_date_generated",
})
_SR004_ALL_FIELDS = _SR004_STRING_FIELDS | frozenset({"qcode", "rigid_body_count", "asset_extents", "mass"})
_FET000_REQUIRED_STRING_FIELDS = frozenset({
    "identifier",
    "version",
    "description",
    "profile",
    "profile_version",
    "source_asset",
    "generated_by",
})
_FET000_ALL_FIELDS = _FET000_REQUIRED_STRING_FIELDS | frozenset({"pipeline", "author", "tags"}) | _SR004_ALL_FIELDS
_QCODE_RE = re.compile(r"^Q[0-9]+$")
_MAX_RIGID_BODY_COUNT = (1 << 63) - 1


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key}")
        obj[key] = value
    return obj


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Unsupported JSON constant: {token}")


def _loads_strict_json(text: str) -> Any:
    return json.loads(
        text,
        object_pairs_hook=_reject_duplicate_json_keys,
        parse_constant=_reject_json_constant,
    )


def _is_nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        numeric = float(value)
    except OverflowError:
        return None
    return numeric if math.isfinite(numeric) else None


def _is_valid_sr004_field(name: str, value: Any, *, allow_usd_sequence: bool = False) -> bool:
    if name in _SR004_STRING_FIELDS:
        return _is_nonempty_str(value)
    if name == "qcode":
        return isinstance(value, str) and _QCODE_RE.fullmatch(value) is not None
    if name == "rigid_body_count":
        return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= _MAX_RIGID_BODY_COUNT
    if name == "mass":
        numeric = _finite_float(value)
        return numeric is not None and numeric > 0
    if name == "asset_extents":
        if isinstance(value, list):
            parts = value
        elif allow_usd_sequence and not isinstance(value, (str, bytes, dict)):
            try:
                parts = list(value)
            except TypeError:
                return False
        else:
            return False
        if len(parts) != 3:
            return False
        for part in parts:
            numeric = _finite_float(part)
            if numeric is None or numeric < 0:
                return False
        return True
    return False


def _extract_sr004_fields(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Return validated SR.004 fields from a pure flat object or pure SimReady_Metadata wrapper."""
    if not payload:
        return None
    if "SimReady_Metadata" in payload:
        # Reject conflicting mixed flat + SimReady_Metadata representations.
        if len(payload) != 1:
            return None
        nested = payload["SimReady_Metadata"]
        if not isinstance(nested, dict) or not nested:
            return None
        source = nested
    else:
        source = payload
    extracted: dict[str, Any] = {}
    for key, value in source.items():
        if key not in _SR004_ALL_FIELDS or not _is_valid_sr004_field(key, value):
            return None
        extracted[key] = value
    return extracted or None


def _extract_root_usd_sr004_fields(root_usd: Path) -> dict[str, Any] | None:
    """Return validated SR.004 fields from ``root_usd`` root-layer customLayerData, or None on conflict/error."""
    try:
        from pxr import Sdf
    except Exception:
        return None
    try:
        layer = Sdf.Layer.OpenAsAnonymous(str(root_usd))
    except Exception:
        return None
    if layer is None:
        return None
    layer_data = dict(layer.customLayerData)
    top_sr004 = {key: value for key, value in layer_data.items() if key in _SR004_ALL_FIELDS}
    nested_sr004: dict[str, Any] = {}
    if "SimReady_Metadata" in layer_data:
        raw_nested = layer_data["SimReady_Metadata"]
        if isinstance(raw_nested, str):
            try:
                parsed_nested = _loads_strict_json(raw_nested)
            except (json.JSONDecodeError, ValueError):
                return None
            if not isinstance(parsed_nested, dict):
                return None
            nested_dict = parsed_nested
        elif isinstance(raw_nested, dict):
            nested_dict = raw_nested
        else:
            return None
        nested_sr004 = {key: value for key, value in nested_dict.items() if key in _SR004_ALL_FIELDS}
    # Reject conflicting top-level and SimReady_Metadata definitions inside the USD layer.
    if set(top_sr004) & set(nested_sr004):
        return None
    combined = {**top_sr004, **nested_sr004}
    for key, value in combined.items():
        if not _is_valid_sr004_field(key, value, allow_usd_sequence=True):
            return None
    return combined


def _is_valid_fet000_provenance(payload: dict[str, Any]) -> bool:
    required = _FET000_REQUIRED_STRING_FIELDS | {"pipeline"}
    if not required.issubset(payload):
        return False
    if not set(payload).issubset(_FET000_ALL_FIELDS):
        return False
    for key in _FET000_REQUIRED_STRING_FIELDS:
        if not _is_nonempty_str(payload[key]):
            return False
    pipeline = payload["pipeline"]
    if not isinstance(pipeline, list) or not pipeline or not all(_is_nonempty_str(item) for item in pipeline):
        return False
    if "tags" in payload:
        tags = payload["tags"]
        if not isinstance(tags, list) or not all(_is_nonempty_str(item) for item in tags):
            return False
    for key, value in payload.items():
        if key in _SR004_ALL_FIELDS and not _is_valid_sr004_field(key, value):
            return False
    return True


def is_recognized_provenance_sidecar(path: Path, *, root_usd: Path | None = None) -> bool:
    """Return True only when ``path`` satisfies a confirmed SimReady provenance producer contract.

    Recognized shapes (all strictly parsed without duplicate JSON keys or non-standard constants):
    - Complete ``FET_000_CORE`` sidecar (all 8 core fields, pure flat JSON object, no unknown keys).
    - Complete standalone ``SR.004`` (``FET_033_STANDARD``) sidecar (all 11 SR.004 fields, pure flat
      or pure ``SimReady_Metadata`` wrapper, no conflicting USD-layer SR.004 keys).
    - Complementary ``SR.004`` USD/sidecar union when ``root_usd`` is provided: a nonempty SR.004
      sidecar whose keys are disjoint from ``root_usd`` root-layer ``customLayerData`` SR.004 keys
      such that their union covers all 11 SR.004 fields.
    """
    try:
        if path.is_symlink() or path.stat().st_nlink != 1:
            return False
        payload = _loads_strict_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return False
    if not isinstance(payload, dict):
        return False
    if _is_valid_fet000_provenance(payload):
        return True
    sr004_fields = _extract_sr004_fields(payload)
    if sr004_fields is None:
        return False
    if set(sr004_fields) == _SR004_ALL_FIELDS:
        if root_usd is not None:
            usd_fields = _extract_root_usd_sr004_fields(root_usd)
            if usd_fields is None or (set(usd_fields) & set(sr004_fields)):
                return False
        return True
    if root_usd is None:
        return False
    usd_fields = _extract_root_usd_sr004_fields(root_usd)
    if not usd_fields:
        return False
    if set(usd_fields) & set(sr004_fields):
        return False
    return (set(usd_fields) | set(sr004_fields)) == _SR004_ALL_FIELDS


def strip_operator_paths(layer: Any) -> bool:
    """Remove documentation lines containing absolute filesystem paths on a staged copy."""
    original = layer.documentation
    absolute = re.compile(r"""(?:^|[\s="'(\[<@:])(?:[A-Za-z]:[\\/]|\\\\|/(?!/|\s|$))""")
    lines = original.splitlines(keepends=True)
    kept = [line for line in lines if not absolute.search(line)]
    if len(kept) == len(lines):
        return False
    layer.documentation = "".join(kept)
    return True


def udim_tiles(pattern: Path) -> list[Path]:
    from pxr import UsdShade

    if not UsdShade.UdimUtils.IsUdimIdentifier(str(pattern)):
        return []
    return [Path(path).resolve() for path, _ in UsdShade.UdimUtils.ResolveUdimTilePaths(pattern.as_posix(), None)]


def local_mdl_siblings(module: Path, source_root: Path) -> set[Path]:
    """Resolve relative imports beside the importer and :: names from the entry module folder."""
    pending = [module]
    seen = set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        source = current.read_text(encoding="utf-8-sig")
        # Only literal local textures can be copied without an MDL resolver.
        tokens = re.sub(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"',
                        lambda match: match[0] if match[0].startswith('"') else ' ', source, flags=re.S)
        for call in re.finditer(r'"(?:\\.|[^"\\])*"|\btexture_2d\s*\(\s*', tokens):
            if call[0].startswith('"'):
                continue
            arguments = tokens[call.end():]
            if arguments.startswith(")") or re.match(r'""\s*[,)]', arguments):
                # Default constructors have no file dependency.
                continue
            resource = re.match(r'"([^"\\]+)"\s*[,)]', arguments)
            if not resource:
                raise ValueError(f"Unsupported texture_2d resource in {current.name}")
            relative = Path(resource[1])
            path = current.parent / relative
            if (relative.anchor or ":" in resource[1] or ".." in relative.parts or path.resolve() != path
                    or not path.is_file() or path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".exr"}):
                raise ValueError(f"Missing or unsupported texture_2d resource in {current.name}")
            seen.add(path)
        # Comments and string literals can contain example import statements.
        source = re.sub(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"', ' ', source, flags=re.S)
        for statement in re.finditer(r'\b(import|using)\s+([^;]+);', source):
            kind, clause = statement.groups()
            # A using clause names the module before its imported symbol list.
            names = [re.split(r'\s+import\s+', clause, maxsplit=1)[0]] if kind == "using" else clause.split(",")
            for name in names:
                name = name.strip()
                if not name.startswith((".", "::")):
                    continue
                match = re.fullmatch(r'\.?::([A-Za-z_]\w*(?:::[A-Za-z_]\w*)*)(::\*)?', name)
                if not match:
                    raise ValueError(f"Unsupported MDL import in {current.name}: {name}")
                parts = match[1].split("::")
                # In import .::pkg::mod::symbol the last component is the
                # symbol. A wildcard or a using clause already names the module.
                if kind == "import" and not match[2] and len(parts) > 1:
                    parts.pop()
                absolute = name.startswith("::")
                # Built-in MDL modules are provided by the renderer. Never search
                # host MDL paths or silently omit an unresolved custom module.
                if absolute and len(parts) == 1 and parts[0] in {
                    "anno", "base", "debug", "df", "limits", "math", "nvidia_distilling_support", "builtins",
                    "scene", "state", "tex",
                }:
                    continue
                anchor = module.parent if absolute else current.parent
                path = anchor.joinpath(*parts).with_suffix(".mdl")
                sibling = path.resolve()
                if sibling != path or not sibling.is_relative_to(source_root) or not sibling.is_file():
                    raise ValueError(f"Missing or unsupported local MDL import in {current.name}: {name}")
                pending.append(sibling)
    return seen - {module}


def local_dependencies(
    root: Path,
    source_root: Path,
    *,
    rebase_identifier: bool = False,
    require_anchored: bool = False,
) -> tuple[list[Path], set[Path]]:
    from pxr import Sdf, UsdUtils

    from usdz_containment import validate_usdz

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
        if layer.suffix.lower() == ".usdz":
            validate_usdz(layer)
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

            if require_anchored and ("\\" in authored or not authored.startswith(("./", "../"))):
                raise ValueError(f"A USD dependency must use ./ or ../ and forward slashes: {authored}")
            dependency = (layer.parent / authored).resolve()
            if not dependency.is_relative_to(source_root):
                raise ValueError("A USD dependency is outside the source asset folder.")
            if "<UDIM>" in authored:
                tiles = udim_tiles(dependency)
                if not tiles or any(not tile.is_relative_to(source_root) for tile in tiles):
                    raise ValueError(f"A local UDIM tile set is missing or outside the source asset folder: {authored}")
                files.update(tiles)
                continue
            if not dependency.is_file():
                raise ValueError(f"A USD dependency is missing: {authored}")
            if dependency.suffix.lower() == ".usdz" and dependency not in files:
                validate_usdz(dependency)
            files.add(dependency)
            if dependency.suffix.lower() == ".mdl":
                files.update(local_mdl_siblings(dependency, source_root))
            if dependency.suffix.lower() in {".usd", ".usda", ".usdc"}:
                pending.append(dependency)
    return layers, files
