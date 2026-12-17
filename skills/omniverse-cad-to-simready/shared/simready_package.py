#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import sys
import tempfile
from typing import Any

from script_utils import check_result_with_code as _check, emit_json_report, inspect_png, thumbnail_pixel_check
from upstream_versions import git_upstreams, load_upstream_version_manifest

from package_inputs import (
    KNOWN_ASSET_SUFFIXES,
    SUPPORTED_REFERENCED_SUFFIXES,
    is_recognized_provenance_sidecar,
    local_dependencies,
)
from preflight_manifest import preflight_required, preflight_status_check
from usdz_containment import validate_usdz


PACKAGING_DEFINITION_FILENAME = "com.nvidia.simready.packaging.json"
METADATA_FOLDER = ".metadata"
BOM_FILENAME = "com.nvidia.simready.packaging.bom.json"
ROOT_USDS_FILENAME = "com.nvidia.simready.root_usds.json"
STANDARD_FORMAT_VERSION = "1.0"
SIMREADY_PROFILE_VERSION = load_upstream_version_manifest()["simready"]["package_receipt"]["version"]
LOCAL_CONFORMANCE_FILENAME = f"com.nvidia.simready.conformance.Package-Candidate@{SIMREADY_PROFILE_VERSION}.json"
LOCAL_METADATA_FILENAMES = frozenset({
    BOM_FILENAME,
    ROOT_USDS_FILENAME,
    LOCAL_CONFORMANCE_FILENAME,
    "com.nvidia.simready.local-package-preflight.json",
})
_REVERSE_DOMAIN_JSON_RE = re.compile(r"^[a-z0-9-]+(?:\.[a-z0-9-]+)+\.[A-Za-z0-9._@-]+\.json$")
PACKAGE_ID_PREFIX = "com.nvidia.simready"
PACKAGE_ROOT_USD_SUFFIXES = {".usd", ".usda", ".usdc"}
PROFILE_CHOICES = ("Package", "Package-NoBOM")


def _skill_name() -> str:
    return Path(sys.argv[0]).resolve().parents[1].name


def _phase(name: str, checks: list[dict[str, Any]], success_message: str, fail_message: str) -> dict[str, Any]:
    passed = not _errors_from_checks(checks)
    return {
        "name": name,
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
        "message": success_message if passed else fail_message,
        "checks": checks,
    }


def _errors_from_checks(checks: list[dict[str, Any]]) -> list[str]:
    return [check["message"] for check in checks if check["severity"] == "error" and not check["passed"]]


def _warnings_from_checks(checks: list[dict[str, Any]]) -> list[str]:
    return [check["message"] for check in checks if check["severity"] == "warning" and not check["passed"]]


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_text_atomic(destination: Path, text: str) -> None:
    """Write text to a same-directory temp file and atomically replace ``destination``.

    Writing to a fresh file and replacing the directory entry avoids truncating
    any existing inode in place (for example when a hard-linked backup exists).
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(text)
            handle.flush()
        os.replace(tmp_path, destination)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    _write_text_atomic(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _hash_bytes(data: bytes) -> dict[str, str]:
    return {"sha256": hashlib.sha256(data).hexdigest()}


def _hash_file(path: Path) -> dict[str, str]:
    return _hash_bytes(path.read_bytes())


def _is_reserved_package_path(rel: str) -> bool:
    return rel == PACKAGING_DEFINITION_FILENAME or rel == METADATA_FOLDER or rel.startswith(f"{METADATA_FOLDER}/")


def _safe_display_rel(root: Path, target: Path | None) -> str:
    if target is None:
        return "."
    try:
        return target.relative_to(root).as_posix() or "."
    except ValueError:
        pass
    try:
        return target.resolve().relative_to(root.resolve()).as_posix() or "."
    except (OSError, RuntimeError, ValueError):
        pass
    return target.name or "<directory>"


class PackageTreeTraversalError(OSError):
    """Raised when walking a package or reserved metadata tree encounters an OS error."""

    def __init__(self, display_root: Path, failed_path: Path | None, reason: OSError) -> None:
        self.display_root = display_root
        self.failed_path = failed_path
        self.reason = reason
        rel = _safe_display_rel(display_root, failed_path)
        detail = reason.strerror or str(reason) or type(reason).__name__
        super().__init__(f"Failed to enumerate package directory '{rel}': {detail}")


def _target_roots_for_source(source: Path) -> tuple[Path, ...] | None:
    roots: list[Path] = [Path(os.path.abspath(source))]
    try:
        resolved = source.resolve()
    except (OSError, RuntimeError):
        return None
    if resolved not in roots:
        roots.append(resolved)
    return tuple(roots)


def _target_roots_for_definition(package_definition: Path) -> tuple[Path, ...] | None:
    roots: list[Path] = [Path(os.path.abspath(package_definition)).parent]
    try:
        parent_resolved = package_definition.parent.resolve()
        def_resolved_parent = package_definition.resolve().parent
    except (OSError, RuntimeError):
        return None
    for candidate in (parent_resolved, def_resolved_parent):
        if candidate not in roots:
            roots.append(candidate)
    return tuple(roots)


def _is_path_inside_roots(path: Path, roots: tuple[Path, ...] | None) -> bool:
    if roots is None:
        return True
    candidates: list[Path] = [Path(os.path.abspath(path))]
    try:
        resolved = path.resolve()
        if resolved not in candidates:
            candidates.append(resolved)
        realpath = Path(os.path.realpath(path))
        if realpath not in candidates:
            candidates.append(realpath)
    except (OSError, RuntimeError):
        return True
    for candidate in candidates:
        for root in roots:
            try:
                if candidate.is_relative_to(root):
                    return True
            except ValueError:
                continue
    return False


def _report_destination_identity_error(
    candidate: Path,
    roots: tuple[Path, ...] | None,
    flag: str,
) -> str | None:
    try:
        lstat_info = os.lstat(candidate)
    except FileNotFoundError:
        return None
    except OSError as exc:
        detail = exc.strerror or str(exc) or type(exc).__name__
        return f"Report destination ({flag}) must be a verified file outside the package directory ({detail})."

    if stat.S_ISLNK(lstat_info.st_mode):
        try:
            target_stat = os.stat(candidate)
        except FileNotFoundError:
            # Dangling symlink: _is_path_inside_roots already verified its resolved target.
            return None
        except OSError as exc:
            detail = exc.strerror or str(exc) or type(exc).__name__
            return (
                f"Report destination ({flag}) symlink target must be a verified file "
                f"outside the package directory ({detail})."
            )
    else:
        target_stat = lstat_info

    if not stat.S_ISREG(target_stat.st_mode):
        return f"Report destination ({flag}) must be a regular file outside the package directory."

    if target_stat.st_nlink > 1:
        return (
            f"Report destination ({flag}) has multiple hard links (st_nlink={target_stat.st_nlink}) "
            "and may share file identity with package content; use a dedicated single-link file outside "
            "the package directory."
        )

    if roots is None:
        return f"Report destination ({flag}) must be outside the package directory."

    walked_roots: set[Path] = set()
    for root in roots:
        if not root.exists() or not root.is_dir():
            continue
        try:
            resolved_root = root.resolve()
        except (OSError, RuntimeError):
            return f"Report destination ({flag}) could not be verified outside the package directory."
        if resolved_root in walked_roots:
            continue
        walked_roots.add(resolved_root)
        try:
            entries = _iter_tree_entries(resolved_root)
        except PackageTreeTraversalError as exc:
            return f"Report destination ({flag}) could not be verified outside the package directory: {exc}"
        for entry in entries:
            try:
                entry_stat = os.lstat(entry)
            except FileNotFoundError:
                continue
            except OSError as exc:
                detail = exc.strerror or str(exc) or type(exc).__name__
                return f"Report destination ({flag}) could not be verified outside the package directory: {detail}"
            if stat.S_ISREG(entry_stat.st_mode) and os.path.samestat(target_stat, entry_stat):
                return (
                    f"Report destination ({flag}) shares file identity with a packaged file; "
                    "use a dedicated file outside the package directory."
                )
    return None


def _validate_report_destinations(
    roots: tuple[Path, ...] | None,
    report_path: Path | None,
    markdown_report_path: Path | None,
) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for flag, candidate in (("--report", report_path), ("--markdown-report", markdown_report_path)):
        if candidate is None:
            continue
        if _is_path_inside_roots(candidate, roots):
            checks.append(
                _check(
                    f"report_destination_outside_package:{flag}",
                    False,
                    f"Report destination ({flag}) must be outside the package directory.",
                    code="AA.001",
                )
            )
            continue
        identity_error = _report_destination_identity_error(candidate, roots, flag)
        if identity_error is not None:
            checks.append(
                _check(
                    f"report_destination_outside_package:{flag}",
                    False,
                    identity_error,
                    code="AA.001",
                )
            )
    return checks


def _iter_tree_entries(root: Path, *, display_root: Path | None = None) -> list[Path]:
    label_root = display_root or root

    def _on_walk_error(exc: OSError) -> None:
        filename = exc.filename
        if isinstance(filename, bytes):
            failed: Path | None = Path(os.fsdecode(filename))
        elif filename:
            failed = Path(filename)
        else:
            failed = None
        raise PackageTreeTraversalError(label_root, failed, exc) from exc

    entries: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False, onerror=_on_walk_error):
        base = Path(dirpath)
        dirnames.sort()
        for name in dirnames:
            entries.append(base / name)
        for name in sorted(filenames):
            entries.append(base / name)
    return entries


def _content_entries(package_root: Path) -> list[Path]:
    entries: list[Path] = []
    for path in _iter_tree_entries(package_root):
        if path.is_dir() and not path.is_symlink():
            continue
        rel = path.relative_to(package_root).as_posix()
        if _is_reserved_package_path(rel):
            continue
        entries.append(path)
    return sorted(entries, key=lambda value: value.relative_to(package_root).as_posix())


def _content_files(package_root: Path) -> list[Path]:
    return [path for path in _content_entries(package_root) if path.is_file()]


def _build_bom(package_root: Path) -> dict[str, Any]:
    items = []
    for path in _content_files(package_root):
        items.append(
            {
                "relative_path": path.relative_to(package_root).as_posix(),
                "size": path.stat().st_size,
                "hash": _hash_file(path),
            }
        )
    return {
        "format_version": STANDARD_FORMAT_VERSION,
        "content_root": ".",
        "items": items,
    }


def _valid_digest(value: Any) -> bool:
    return isinstance(value, dict) and isinstance(value.get("sha256"), str) and re.fullmatch(r"[0-9a-fA-F]{64}", value["sha256"]) is not None


def _compute_content_hash(items: list[dict[str, Any]]) -> dict[str, str] | None:
    buffer = bytearray()
    if any(not isinstance(item, dict) or not isinstance(item.get("relative_path"), str) or not _valid_digest(item.get("hash")) for item in items):
        return None
    for item in sorted(items, key=lambda value: value["relative_path"].encode("utf-8")):
        sha256 = item["hash"]["sha256"]
        buffer.extend(str(item["relative_path"]).encode("utf-8"))
        buffer.append(0)
        buffer.extend(bytes.fromhex(sha256))
    return _hash_bytes(bytes(buffer))


def _compute_package_hash(
    package_id: str,
    license_id: str,
    content_hash: dict[str, str],
    metadata_entries: list[dict[str, Any]],
) -> dict[str, str]:
    buffer = bytearray()
    buffer.extend(package_id.encode("utf-8"))
    buffer.append(0)
    buffer.extend(license_id.encode("utf-8"))
    buffer.append(0)
    buffer.extend(bytes.fromhex(content_hash["sha256"]))
    for entry in sorted(metadata_entries, key=lambda value: str(value["name"]).encode("utf-8")):
        buffer.extend(str(entry["name"]).encode("utf-8"))
        buffer.append(0)
        buffer.extend(bytes.fromhex(entry["hash"]["sha256"]))
    return _hash_bytes(bytes(buffer))


def _is_valid_posix_relative_path(value: str) -> bool:
    pure = PurePosixPath(value)
    if "\\" in value or pure.is_absolute() or Path(value).drive or ".." in pure.parts:
        return False
    if not value or value.startswith("../") or value == ".." or "/../" in value:
        return False
    return True


def _open_usd(path: Path) -> bool:
    try:
        from pxr import Usd
    except Exception:
        return False
    try:
        return Usd.Stage.Open(str(path)) is not None
    except Exception:
        return False


def _validate_root_usds(package_root: Path, root_usds: list[str] | None, referenced: set[Path]) -> tuple[list[dict[str, Any]], list[str]]:
    checks: list[dict[str, Any]] = []
    entries = sorted(root_usds or [])
    checks.append(
        _check(
            "root_usds_declared",
            bool(entries),
            "Root USD entries are declared" if entries else "No root USD entries were declared",
            code="PKG.CONF.002",
        )
    )
    valid_entries: list[str] = []
    seen: set[str] = set()
    for entry in entries:
        canonical = PurePosixPath(entry).as_posix()
        duplicate = canonical in seen
        seen.add(canonical)
        checks.append(_check(f"root_usd_unique:{entry}", not duplicate, f"Root USD entry is unique: {entry}" if not duplicate else f"Duplicate root USD entry: {entry}", code="PKG.CONF.002"))
        rel_ok = _is_valid_posix_relative_path(entry)
        checks.append(_check(f"root_usd_relative:{entry}", rel_ok, f"Root USD entry is relative: {entry}" if rel_ok else f"Root USD entry must be a forward-slash relative package path: {entry}", code="PKG.CONF.002"))
        suffix_ok = Path(entry).suffix.lower() in PACKAGE_ROOT_USD_SUFFIXES
        checks.append(_check(f"root_usd_suffix:{entry}", suffix_ok, f"Root USD entry has supported suffix: {entry}" if suffix_ok else f"Root USD entry must end with .usd, .usda, or .usdc: {entry}", code="PKG.CONF.002"))
        if not rel_ok:
            continue
        canonical = PurePosixPath(entry).as_posix()
        not_reserved = not _is_reserved_package_path(canonical)
        checks.append(_check(f"root_usd_not_reserved:{entry}", not_reserved, f"Root USD entry is outside reserved metadata: {entry}" if not_reserved else f"Root USD entry must not be inside reserved package metadata: {entry}", code="PKG.CONF.002"))
        if not not_reserved:
            continue
        path = package_root / PurePosixPath(entry)
        not_symlink = not path.is_symlink()
        checks.append(_check(f"root_usd_not_symlink:{entry}", not_symlink, f"Root USD entry is a regular file: {entry}" if not_symlink else f"Root USD entry must not be a symbolic link: {entry}", code="AA.001"))
        if not not_symlink:
            continue
        exists = path.is_file()
        checks.append(_check(f"root_usd_exists:{entry}", exists, f"Root USD exists: {entry}" if exists else f"Root USD does not exist: {entry}", code="PKG.CONF.002"))
        if exists:
            try:
                _, dependencies = local_dependencies(path, package_root, require_anchored=True)
                referenced.update(dependencies)
            except (OSError, RuntimeError, ValueError) as exc:
                checks.append(_check(f"root_usd_dependencies:{entry}", False, str(exc), code="AA.001"))
                continue
            opens = _open_usd(path)
            checks.append(_check(f"root_usd_opens:{entry}", opens, f"Root USD opens: {entry}" if opens else f"Root USD cannot be opened: {entry}", code="PKG.CONF.002"))
            if opens:
                valid_entries.append(entry)
    return checks, valid_entries


def _validate_content_types(package_root: Path, referenced: set[Path]) -> list[dict[str, Any]]:
    reserved_refs = sorted(
        path.relative_to(package_root).as_posix()
        for path in referenced
        if path.is_relative_to(package_root) and _is_reserved_package_path(path.relative_to(package_root).as_posix())
    )
    unportable = sorted(
        path.relative_to(package_root).as_posix() for path in referenced
        if path.suffix.lower() not in SUPPORTED_REFERENCED_SUFFIXES
    )
    non_assets = [rel for rel in unportable if PurePosixPath(rel).suffix.lower() not in KNOWN_ASSET_SUFFIXES]
    assets = [rel for rel in unportable if rel not in non_assets]
    checks = []
    if reserved_refs:
        checks.append(
            _check(
                "referenced_reserved_metadata",
                False,
                f"USD dependencies must not reference reserved package metadata: {reserved_refs}",
                code="AA.001",
            )
        )
    if non_assets:
        checks.append(_check("referenced_file_types", False, f"Unsupported USD dependencies: {non_assets}", code="AA.002"))
    if assets:
        checks.append(_check("referenced_asset_portability", False, f"USD dependencies outside the portable file types: {assets}", severity="warning", code="AA.002"))
    return checks


def _validate_content_membership(
    package_root: Path,
    valid_root_entries: list[str],
    root_referenced: set[Path],
    all_referenced: set[Path],
) -> list[dict[str, Any]]:
    thumbnail_checks = []
    allowed_rel_paths: set[str] = set()
    unrecognized_sidecars: set[str] = set()
    for entry in valid_root_entries:
        root_path = (package_root / PurePosixPath(entry)).resolve()
        allowed_rel_paths.add(root_path.relative_to(package_root).as_posix())
        thumb_path = root_path.parent / ".thumbs" / "256x256" / f"{root_path.name}.png"
        if thumb_path.is_file() and not thumb_path.is_symlink() and thumb_path.resolve().is_relative_to(package_root):
            allowed_rel_paths.add(thumb_path.relative_to(package_root).as_posix())
            thumbnail_checks.append(thumbnail_pixel_check(thumb_path, inspect_png(thumb_path)))
        sidecar_path = root_path.with_suffix(".json")
        if sidecar_path.is_file() and not sidecar_path.is_symlink() and sidecar_path.resolve().is_relative_to(package_root):
            sidecar_rel = sidecar_path.relative_to(package_root).as_posix()
            if is_recognized_provenance_sidecar(sidecar_path, root_usd=root_path):
                allowed_rel_paths.add(sidecar_rel)
            else:
                unrecognized_sidecars.add(sidecar_rel)
    allowed_referenced_suffixes = SUPPORTED_REFERENCED_SUFFIXES | KNOWN_ASSET_SUFFIXES
    for dep in root_referenced:
        if not dep.is_relative_to(package_root):
            continue
        dep_rel = dep.relative_to(package_root).as_posix()
        if not _is_reserved_package_path(dep_rel) and dep.suffix.lower() in allowed_referenced_suffixes:
            allowed_rel_paths.add(dep_rel)
    disallowed_referenced_rels = {
        dep.relative_to(package_root).as_posix()
        for dep in all_referenced
        if dep.is_relative_to(package_root) and dep.suffix.lower() not in allowed_referenced_suffixes
    }
    try:
        content_entries = _content_entries(package_root)
    except PackageTreeTraversalError as exc:
        return [_check("package_content_membership", False, str(exc), code="AA.002")]
    unexpected = sorted(
        path.relative_to(package_root).as_posix()
        for path in content_entries
        if path.relative_to(package_root).as_posix() not in allowed_rel_paths
        and path.relative_to(package_root).as_posix() not in disallowed_referenced_rels
    )
    if not unexpected:
        return [
            *thumbnail_checks,
            _check(
                "package_content_membership",
                True,
                "Package contains only declared root USDs, allowed transitive dependencies, expected thumbnails, and recognized provenance",
                code="AA.002",
            )
        ]
    bad_sidecars = sorted(unrecognized_sidecars & set(unexpected))
    other_unexpected = [rel for rel in unexpected if rel not in bad_sidecars]
    parts: list[str] = []
    if other_unexpected:
        parts.append(f"Unintended files in package folder: {other_unexpected}")
    if bad_sidecars:
        parts.append(
            f"Unrecognized root sidecar JSON (not a recognized SimReady provenance payload): {bad_sidecars}"
        )
    # AA.002 concerns referenced file types. A warning must never authorize
    # copying unrelated files or untrusted provenance into a deliverable.
    return [
        *thumbnail_checks,
        _check("unreferenced_sidecar", False, "; ".join(parts), severity="warning", code="AA.002"),
        _check("package_content_membership", False, "; ".join(parts), code="PKG.CONTENT"),
    ]


def _validate_package_usds(package_root: Path, root_usds: list[str], referenced: set[Path]) -> list[dict[str, Any]]:
    """Check every USD layer in the package, not only those the roots reach."""
    checks: list[dict[str, Any]] = []
    try:
        files = _content_files(package_root)
    except PackageTreeTraversalError as exc:
        return [_check("package_tree_enumerated", False, str(exc), code="AA.001")]
    for path in files:
        rel = path.relative_to(package_root).as_posix()
        if path.suffix.lower() not in PACKAGE_ROOT_USD_SUFFIXES | {".usdz"} or rel in root_usds:
            continue
        try:
            if path.suffix.lower() == ".usdz":
                if path not in referenced:
                    validate_usdz(path)
                continue
            _, dependencies = local_dependencies(path, package_root, require_anchored=True)
            referenced.update(dependencies)
        except (OSError, RuntimeError, ValueError) as exc:
            checks.append(_check(f"package_usd_dependencies:{rel}", False, f"{rel}: {exc}", code="AA.001"))
    return checks


def _is_valid_metadata_filename(name: str) -> bool:
    return (
        "/" not in name
        and "\\" not in name
        and _is_valid_posix_relative_path(name)
        and _REVERSE_DOMAIN_JSON_RE.fullmatch(name) is not None
    )


def _contained_package_tree(root: Path) -> dict[str, Any]:
    try:
        entries = _iter_tree_entries(root)
    except PackageTreeTraversalError as exc:
        return _check("package_tree_enumerated", False, str(exc), code="AA.001")
    # Include directories and reserve generated names even before creation.
    portable_paths = {name.casefold(): name for name in (METADATA_FOLDER, PACKAGING_DEFINITION_FILENAME)}
    for path in entries:
        rel = path.relative_to(root).as_posix()
        previous = portable_paths.setdefault(rel.casefold(), rel)
        if previous != rel:
            return _check(
                "package_paths_unique", False,
                f"Package paths collide after case folding: {previous} and {rel}",
                code="PKG.BOM.001",
            )
        try:
            resolved = path.resolve()
        except (OSError, RuntimeError):
            return _check("package_files_contained", False, "A package entry resolves outside the package.", code="AA.001")
        if not resolved.is_relative_to(root):
            return _check("package_files_contained", False, "A package entry resolves outside the package.", code="AA.001")
        if path.is_symlink() and not resolved.exists():
            return _check("package_files_contained", False, "A package contains a broken symbolic link.", code="AA.001")
    return _check("package_files_contained", True, "Package files stay inside the package.", code="AA.001")


def _is_local_legacy_receipt(receipt: Any) -> bool:
    """Only migrate the old local preflight record, never another validator's evidence."""
    if not isinstance(receipt, dict) or set(receipt) != {
        "format_version", "profile", "profile_version", "timestamp", "validator", "assets", "content_hash"
    }:
        return False
    if (
        receipt["format_version"] != STANDARD_FORMAT_VERSION
        or receipt["profile"] != "Package-Candidate"
        or receipt["profile_version"] != SIMREADY_PROFILE_VERSION
        or receipt["validator"] != "nv-core-package-sample/scripts/run.py"
        or not isinstance(receipt["timestamp"], str)
        or not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", receipt["timestamp"])
        or not _valid_digest(receipt["content_hash"])
        or set(receipt["content_hash"]) != {"sha256"}
        or not isinstance(receipt["assets"], list)
        or not receipt["assets"]
    ):
        return False
    for asset in receipt["assets"]:
        if not isinstance(asset, dict) or set(asset) != {"asset", "features"}:
            return False
        features = asset["features"]
        if (not isinstance(asset["asset"], str) or not _is_valid_posix_relative_path(asset["asset"])
                or not isinstance(features, list) or len(features) != 1 or not isinstance(features[0], dict)
                or set(features[0]) != {"portable_simready_package_preflight"}):
            return False
        result = features[0]["portable_simready_package_preflight"]
        if (not isinstance(result, dict) or set(result) != {"version", "passed", "failing_requirements", "dependencies"}
                or result["version"] != "0.1.0" or not isinstance(result["passed"], bool)
                or result["dependencies"] != [] or not isinstance(result["failing_requirements"], list)
                or not all(isinstance(code, str) for code in result["failing_requirements"])):
            return False
    return True


def _validate_reserved_metadata_for_create(
    package_root: Path,
    *,
    allow_existing_valid_metadata: bool,
) -> list[dict[str, Any]]:
    definition_path = package_root / PACKAGING_DEFINITION_FILENAME
    metadata_dir = package_root / METADATA_FOLDER
    if definition_path.is_symlink() or (definition_path.exists() and not definition_path.is_file()):
        return [
            _check(
                "reserved_metadata_clean",
                False,
                f"Reserved {PACKAGING_DEFINITION_FILENAME} entry must be a regular file inside the package.",
                code="PKG.META.001",
            )
        ]
    if metadata_dir.is_symlink() or (metadata_dir.exists() and not metadata_dir.is_dir()):
        return [
            _check(
                "reserved_metadata_clean",
                False,
                f"Reserved {METADATA_FOLDER} entry must be a directory inside the package.",
                code="PKG.META.001",
            )
        ]
    if not definition_path.exists() and not metadata_dir.exists():
        return [
            _check(
                "reserved_metadata_clean",
                True,
                "Reserved package metadata paths are clean",
                code="PKG.META.001",
            )
        ]
    if definition_path.is_file() and not allow_existing_valid_metadata:
        return [
            _check(
                "reserved_metadata_clean",
                False,
                "The package definition already exists; pass --overwrite to replace it.",
                code="PKG.DEF.001",
            )
        ]
    if metadata_dir.is_dir() and (not allow_existing_valid_metadata or not definition_path.is_file()):
        try:
            entries = sorted(
                path.relative_to(package_root).as_posix()
                for path in _iter_tree_entries(metadata_dir, display_root=package_root)
            )
        except PackageTreeTraversalError as exc:
            return [_check("reserved_metadata_clean", False, str(exc), code="PKG.META.001")]
        message = (
            f"Unexpected entries in reserved {METADATA_FOLDER}/ directory: {entries}"
            if entries
            else f"Reserved {METADATA_FOLDER}/ directory already exists without a valid package definition."
        )
        return [_check("reserved_metadata_clean", False, message, code="PKG.META.001")]

    # Overwrite of an existing package: allow only valid, supported local metadata.
    try:
        payload = _read_json(definition_path)
    except (OSError, ValueError, RecursionError):
        return [
            _check(
                "reserved_metadata_clean",
                False,
                f"Existing {PACKAGING_DEFINITION_FILENAME} is not valid JSON; use a clean package folder.",
                code="PKG.DEF.001",
            )
        ]
    field_errors = _errors_from_checks(_validate_package_definition_fields(definition_path, payload))
    if field_errors:
        return [
            _check(
                "reserved_metadata_clean",
                False,
                f"Existing {PACKAGING_DEFINITION_FILENAME} is invalid; use a clean package folder.",
                code="PKG.DEF.001",
            )
        ]
    entries = payload.get("metadata", [])
    if not isinstance(entries, list):
        return [
            _check(
                "reserved_metadata_clean",
                False,
                f"Existing {PACKAGING_DEFINITION_FILENAME} metadata array is invalid; use a clean package folder.",
                code="PKG.DEF.001",
            )
        ]
    registered: dict[str, str] = {}
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str) or not isinstance(entry.get("hash"), dict):
            return [
                _check(
                    "reserved_metadata_clean",
                    False,
                    f"Existing {PACKAGING_DEFINITION_FILENAME} contains an invalid metadata entry; use a clean package folder.",
                    code="PKG.META.001",
                )
            ]
        name = entry["name"]
        expected_hash = entry["hash"].get("sha256")
        if name in registered or name not in LOCAL_METADATA_FILENAMES or not isinstance(expected_hash, str) or not expected_hash:
            return [
                _check(
                    "reserved_metadata_clean",
                    False,
                    f"Existing reserved metadata entry is unsupported or invalid: {METADATA_FOLDER}/{name}",
                    code="PKG.META.001",
                )
            ]
        registered[name] = expected_hash
    if registered and not metadata_dir.is_dir():
        return [
            _check(
                "reserved_metadata_clean",
                False,
                f"Existing {PACKAGING_DEFINITION_FILENAME} references missing {METADATA_FOLDER}/ files; use a clean package folder.",
                code="PKG.META.001",
            )
        ]
    if metadata_dir.is_dir():
        try:
            actual_entries = _iter_tree_entries(metadata_dir, display_root=package_root)
        except PackageTreeTraversalError as exc:
            return [_check("reserved_metadata_clean", False, str(exc), code="PKG.META.001")]
        unexpected_meta: list[str] = []
        actual_names: set[str] = set()
        for entry_path in actual_entries:
            rel = entry_path.relative_to(package_root).as_posix()
            if entry_path.parent != metadata_dir or entry_path.is_symlink() or not entry_path.is_file():
                unexpected_meta.append(rel)
                continue
            if entry_path.name not in registered or entry_path.name not in LOCAL_METADATA_FILENAMES:
                unexpected_meta.append(rel)
                continue
            actual_names.add(entry_path.name)
            try:
                parsed = _read_json(entry_path)
            except (OSError, ValueError, RecursionError):
                unexpected_meta.append(rel)
                continue
            if entry_path.name == LOCAL_CONFORMANCE_FILENAME and not _is_local_legacy_receipt(parsed):
                unexpected_meta.append(rel)
                continue
            if not isinstance(parsed, dict) or _hash_file(entry_path).get("sha256") != registered[entry_path.name]:
                unexpected_meta.append(rel)
        missing_registered = sorted(f"{METADATA_FOLDER}/{name}" for name in set(registered) - actual_names)
        if unexpected_meta or missing_registered:
            problems = sorted(set(unexpected_meta) | set(missing_registered))
            return [
                _check(
                    "reserved_metadata_clean",
                    False,
                    f"Unexpected or invalid entries in reserved {METADATA_FOLDER}/ directory: {problems}",
                    code="PKG.META.001",
                )
            ]
    return [
        _check(
            "reserved_metadata_clean",
            True,
            "Existing reserved package metadata is valid for overwrite",
            code="PKG.META.001",
        )
    ]


def validate_package_source(
    package_root: Path,
    root_usds: list[str] | None,
    *,
    allow_existing_valid_metadata: bool = False,
    thumbnail_review: str | None = None,
) -> dict[str, Any]:
    package_root = package_root.resolve()
    checks = [
        _check(
            "source_is_directory",
            package_root.is_dir(),
            "Source package root exists" if package_root.is_dir() else "Source package root does not exist or is not a directory",
        )
    ]
    if package_root.is_dir():
        checks.append(_contained_package_tree(package_root))
        checks.extend(
            _validate_reserved_metadata_for_create(
                package_root,
                allow_existing_valid_metadata=allow_existing_valid_metadata,
            )
        )
    if package_root.is_dir() and checks[1]["passed"]:
        root_referenced: set[Path] = set()
        root_checks, valid_roots = _validate_root_usds(package_root, root_usds, root_referenced)
        checks.extend(root_checks)
        all_referenced = set(root_referenced)
        checks.extend(_validate_package_usds(package_root, root_usds or [], all_referenced))
        checks.extend(_validate_content_types(package_root, all_referenced))
        if valid_roots and len(valid_roots) == len(root_usds or []):
            checks.extend(
                _validate_content_membership(package_root, valid_roots, root_referenced, all_referenced)
            )
    if any(check["name"].startswith("thumbnail_") for check in checks):
        checks.append(_check(
            "thumbnail_visual_review", thumbnail_review == "visible",
            "Subject visible in every thumbnail" if thumbnail_review == "visible" else
            "No visible subject. Reframe and rerender." if thumbnail_review == "empty" else
            "Inspect every thumbnail and record --thumbnail-review visible or empty before packaging.",
            code="SR.002",
        ))
    return _phase("pre-validation", checks, "Source passed package candidate checks", "Source failed package candidate checks")


def _write_root_usds_metadata(package_root: Path, root_usds: list[str]) -> Path:
    path = package_root / METADATA_FOLDER / ROOT_USDS_FILENAME
    _write_json(path, {"format_version": STANDARD_FORMAT_VERSION, "entries": sorted(root_usds)})
    return path


def _write_bom_metadata(package_root: Path, bom: dict[str, Any]) -> Path:
    path = package_root / METADATA_FOLDER / BOM_FILENAME
    _write_json(path, bom)
    return path


def _write_conformance_metadata(
    package_root: Path,
    root_usds: list[str],
    pre_checks: list[dict[str, Any]],
    content_hash: dict[str, str] | None,
) -> Path:
    path = package_root / METADATA_FOLDER / "com.nvidia.simready.local-package-preflight.json"
    payload: dict[str, Any] = {
        "format_version": STANDARD_FORMAT_VERSION,
        "check_scope": "local_package_preflight",
        "native_profile_evaluated": False,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "validator": "nv-core-package-sample/scripts/run.py",
        "assets": [
            {
                "asset": entry,
                "features": [
                    {
                        "portable_simready_package_preflight": {
                            "version": "0.1.0",
                            "passed": not _errors_from_checks(pre_checks),
                            "failing_requirements": sorted({check["code"] for check in pre_checks if check["code"] and not check["passed"]}),
                            "dependencies": [],
                        }
                    }
                ],
            }
            for entry in root_usds
        ],
    }
    if content_hash is not None:
        payload["content_hash"] = content_hash
    _write_json(path, payload)
    legacy = path.parent / LOCAL_CONFORMANCE_FILENAME
    if legacy.is_file():
        if not _is_local_legacy_receipt(_read_json(legacy)):
            raise ValueError("The prior package receipt changed during creation.")
        legacy.unlink()
    return path


def _metadata_entry(path: Path) -> dict[str, Any]:
    return {"name": path.name, "hash": _hash_file(path)}


def _write_package_definition(
    package_root: Path,
    name: str,
    version: str,
    license_id: str,
    metadata_files: list[Path],
    content_hash: dict[str, str] | None,
    overwrite: bool,
) -> Path:
    path = package_root / PACKAGING_DEFINITION_FILENAME
    if path.exists() and not overwrite:
        raise FileExistsError(f"Package definition already exists at {path}; pass --overwrite to replace it")
    metadata_entries = [_metadata_entry(path) for path in sorted(metadata_files, key=lambda value: value.name)]
    package_id = f"{PACKAGE_ID_PREFIX}.{name}.{version}"
    payload: dict[str, Any] = {
        "format_version": STANDARD_FORMAT_VERSION,
        "package_id": package_id,
        "license": license_id,
        "metadata": metadata_entries,
    }
    if content_hash is not None:
        payload["content_hash"] = content_hash
        payload["package_hash"] = _compute_package_hash(package_id, license_id, content_hash, metadata_entries)
    _write_json(path, payload)
    return path


def _base_report(package_root: Path, skill: str, operation: str, backend: str, profile: str) -> dict[str, Any]:
    return {
        "package_root": str(package_root.resolve()),
        "package_definition_path": None,
        "skill": skill,
        "tool": "portable SimReady package script",
        "operation": operation,
        "backend": backend,
        "profile": profile,
        "passed": False,
        "status": "FAIL",
        "checks": [],
        "phases": [],
        "metadata": {},
        "warnings": [],
        "errors": [],
        "command": [],
        "next_step": "report-validation-result",
    }


def _finalize(report: dict[str, Any]) -> dict[str, Any]:
    checks = list(report.get("checks", []))
    for phase in report.get("phases", []):
        checks.extend(phase.get("checks", []))
    errors = list(dict.fromkeys(report.get("errors", []) + _errors_from_checks(checks)))
    warnings = list(dict.fromkeys(report.get("warnings", []) + _warnings_from_checks(checks)))
    report["errors"] = errors
    report["warnings"] = warnings
    report["passed"] = not errors
    report["status"] = "PASS" if not errors else report.get("status", "FAIL")
    if errors and report["status"] == "PASS":
        report["status"] = "FAIL"
    if errors and report.get("next_step") == "publish-or-consume-package":
        report["next_step"] = "fix-package-candidate"
    return report


def _pinned_foundation_checkouts() -> list[Path]:
    """Managed SimReady Foundation checkouts; the only roots WRAPP may run a package script from."""
    spec = git_upstreams()["simready_foundation"]
    override = os.environ.get(spec["env"])
    if override:
        return [Path(override).expanduser().resolve()]
    roots = [
        os.environ.get("PHYSICAL_AI_SKILL_HUB_UPSTREAM_ROOT"),
        os.environ.get("OMNIVERSE_CAD_TO_SIMREADY_UPSTREAM_ROOT"),
        "~/.physical-ai-skill-hub/upstreams",
        "~/.omniverse-cad-to-simready/upstreams",
    ]
    return [(Path(root).expanduser() / spec["checkout"]).resolve() for root in roots if root]


def _run_wrapp_sample(args: argparse.Namespace) -> dict[str, Any]:
    """Run the WRAPP backend via create_simready_package.py from a pinned SimReady Foundation checkout."""
    source = args.source.resolve()
    report = _base_report(source, "nv-core-package-sample", "package", "wrapp", "Package")
    report_dest_checks = _validate_report_destinations(
        _target_roots_for_source(args.source),
        getattr(args, "report", None),
        getattr(args, "markdown_report", None),
    )
    if report_dest_checks:
        report["checks"] = report_dest_checks
        report["next_step"] = "fix-package-create-inputs"
        return _finalize(report)
    sample_dir = args.upstream_sample_dir.resolve() if args.upstream_sample_dir else None
    checks = [
        _check(
            "upstream_sample_dir_provided",
            sample_dir is not None,
            "WRAPP upstream package script directory provided"
            if sample_dir is not None
            else (
                "WRAPP backend requires --upstream-scripts-dir pointing at "
                "skills/simready-foundation-create-package/assets/scripts"
            ),
        )
    ]
    if sample_dir is not None:
        trusted_roots = _pinned_foundation_checkouts()
        script_path = sample_dir / "create_simready_package.py"
        try:
            trusted = any(
                sample_dir.is_relative_to(root) and script_path.resolve(strict=True).is_relative_to(root)
                for root in trusted_roots
            )
        except (OSError, RuntimeError):
            trusted = False
        checks.append(
            _check(
                "upstream_sample_dir_trusted",
                trusted,
                f"Runs create_simready_package.py from the pinned SimReady Foundation checkout: {sample_dir}"
                if trusted
                else (
                    "Refusing to run a package script outside the pinned SimReady Foundation checkout "
                    f"({', '.join(str(root) for root in trusted_roots)}): {sample_dir}"
                ),
            )
        )
        if not trusted:
            sample_dir = None
    script = sample_dir / "create_simready_package.py" if sample_dir is not None else None
    checks.append(
        _check(
            "upstream_sample_script_exists",
            script is not None and script.is_file(),
            f"Found upstream package sample script: {script}" if script is not None and script.is_file() else "Upstream create_simready_package.py was not found",
        )
    )
    checks.append(_check("wrapp_repo_provided", args.repo is not None, "WRAPP repository path provided" if args.repo else "WRAPP backend requires --repo"))
    checks.append(_check("root_usds_provided", bool(args.root_usd), "Root USD entries provided" if args.root_usd else "WRAPP backend requires at least one --root-usd entry", code="PKG.CONF.002"))
    report["checks"] = checks
    if _errors_from_checks(checks):
        report["status"] = "BLOCKED"
        report["next_step"] = "provide-wrapp-package-inputs"
        return _finalize(report)

    pre_phase = validate_package_source(
        source,
        args.root_usd,
        allow_existing_valid_metadata=args.overwrite,
        thumbnail_review=getattr(args, "thumbnail_review", None),
    )
    if getattr(args, "thumbnail_review", None):
        report["thumbnail_review"] = args.thumbnail_review
    if not args.skip_pre_validation or not pre_phase["passed"]:
        report["phases"].append(pre_phase)
        if not pre_phase["passed"]:
            report["next_step"] = "fix-package-candidate"
            return _finalize(report)

    command = [
        sys.executable,
        str(script),
        args.name,
        args.version,
        args.license_id,
        str(source),
        str(args.repo.resolve()),
    ]
    for root_usd in args.root_usd:
        command.extend(["--root-usd", root_usd])
    report["command"] = command
    env = os.environ.copy()
    if sample_dir.parts[-4:] == ("skills", "simready-foundation-create-package", "assets", "scripts"):
        env.setdefault("SIMREADY_FOUNDATIONS_ROOT", str(sample_dir.parents[3]))
    completed = subprocess.run(
        command,
        cwd=sample_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    report["metadata"] = {"stdout": completed.stdout, "stderr": completed.stderr, "returncode": completed.returncode}
    report["checks"].append(_check("upstream_sample_completed", completed.returncode == 0, "Upstream package sample completed" if completed.returncode == 0 else "Upstream package sample failed"))
    report["next_step"] = "nv-core-package-sample-validation" if completed.returncode == 0 else "fix-package-workflow-inputs"
    return _finalize(report)


def create_package(args: argparse.Namespace) -> dict[str, Any]:
    report_dest_checks = _validate_report_destinations(
        _target_roots_for_source(args.source),
        getattr(args, "report", None),
        getattr(args, "markdown_report", None),
    )
    if report_dest_checks:
        report = _base_report(args.source, "nv-core-package-sample", "package", args.backend, "Package")
        report["checks"] = report_dest_checks
        report["next_step"] = "fix-package-create-inputs"
        return _finalize(report)

    if preflight_required():
        preflight_check = preflight_status_check("nv-core-package-sample", "openusd_python")
        if not preflight_check["passed"]:
            report = _base_report(args.source.resolve(), "nv-core-package-sample", "package", args.backend, "Package")
            report["errors"] = [preflight_check["message"]]
            return _finalize(report)

    if args.backend == "wrapp":
        return _run_wrapp_sample(args)

    source = args.source.resolve()
    report = _base_report(source, "nv-core-package-sample", "package", "local", "Package")
    report["command"] = [str(Path(__file__).name), str(source), "--name", args.name, "--version", args.version, "--license", args.license_id]

    if (source / PACKAGING_DEFINITION_FILENAME).exists() and not args.overwrite:
        report["errors"].append("The package definition already exists; pass --overwrite to replace it.")
        report["next_step"] = "fix-package-create-inputs"
        return _finalize(report)
    definition_path = source / PACKAGING_DEFINITION_FILENAME
    identity = {"format_version": STANDARD_FORMAT_VERSION, "package_id": f"{PACKAGE_ID_PREFIX}.{args.name}.{args.version}", "license": args.license_id}
    identity_errors = _errors_from_checks(_validate_package_definition_fields(definition_path, identity))
    if identity_errors:
        report["errors"] = identity_errors
        report["next_step"] = "fix-package-candidate"
        return _finalize(report)
    pre_phase = validate_package_source(
        source, args.root_usd, allow_existing_valid_metadata=args.overwrite,
        thumbnail_review=getattr(args, "thumbnail_review", None),
    )
    if getattr(args, "thumbnail_review", None):
        report["thumbnail_review"] = args.thumbnail_review
    if not args.skip_pre_validation or not pre_phase["passed"]:
        report["phases"].append(pre_phase)
        if not pre_phase["passed"]:
            report["next_step"] = "fix-package-candidate"
            return _finalize(report)

    try:
        normalized_roots = sorted(args.root_usd)
        bom = _build_bom(source)
        content_hash = _compute_content_hash(bom["items"])
        root_metadata = _write_root_usds_metadata(source, normalized_roots)
        bom_path = _write_bom_metadata(source, bom)
        conformance_path = _write_conformance_metadata(source, normalized_roots, pre_phase["checks"], content_hash)
        metadata_files = [root_metadata, bom_path, conformance_path]
        package_definition = _write_package_definition(
            source,
            args.name,
            args.version,
            args.license_id,
            metadata_files,
            content_hash,
            args.overwrite,
        )
    except Exception as exc:
        create_checks = [_check("package_definition_written", False, f"Package creation failed: {exc}")]
        report["phases"].append(_phase("create", create_checks, "Package definition and metadata were written", str(exc)))
        report["next_step"] = "fix-package-create-inputs"
        return _finalize(report)

    create_checks = [
        _check("package_definition_written", package_definition.is_file(), f"Wrote package definition: {package_definition}"),
        _check("bom_written", bom_path.is_file(), f"Wrote BOM metadata: {bom_path}", code="PKG.BOM.001"),
        _check("root_usds_written", root_metadata.is_file(), f"Wrote root USD metadata: {root_metadata}", code="PKG.CONF.002"),
    ]
    report["phases"].append(_phase("create", create_checks, "Package definition and metadata were written", "Package creation failed"))
    report["package_definition_path"] = str(package_definition)
    report["metadata"] = {
        "package_id": f"{PACKAGE_ID_PREFIX}.{args.name}.{args.version}",
        "root_usds": normalized_roots,
        "metadata_files": [str(path) for path in metadata_files],
        "bom_item_count": len(bom["items"]),
        "content_hash": content_hash,
    }

    if not args.skip_post_validation:
        validation_report = validate_package(package_definition, profile="Package")
        report["phases"].append(
            {
                "name": "post-validation",
                "passed": validation_report["passed"],
                "status": validation_report["status"],
                "message": "Package post-validation passed" if validation_report["passed"] else "Package post-validation failed",
                "checks": validation_report["checks"],
            }
        )
        report["metadata"]["post_validation"] = validation_report["metadata"]
    report["next_step"] = "publish-or-consume-package"
    return _finalize(report)


def _validate_package_definition_fields(path: Path, payload: Any) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    is_object = isinstance(payload, dict)
    checks.append(_check("package_definition_is_object", is_object, "Package definition is a JSON object" if is_object else "Package definition must be a JSON object", code="PKG.DEF.001"))
    if not isinstance(payload, dict):
        return checks
    missing = sorted({"format_version", "package_id", "license"} - set(payload))
    checks.append(_check("package_definition_required_fields", not missing, "Package definition has required fields" if not missing else f"Package definition missing required fields: {missing}", code="PKG.DEF.001"))
    checks.append(_check("format_version_valid", isinstance(payload.get("format_version"), str) and re.fullmatch(r"\d+\.\d+", payload["format_version"]) is not None, "format_version is major.minor" if isinstance(payload.get("format_version"), str) else "format_version must be a major.minor string", code="PKG.DEF.001"))
    package_id = payload.get("package_id")
    forbidden = set('<>:"/\\|?*')
    package_id_ok = isinstance(package_id, str) and bool(package_id) and len(package_id) <= 255 and not any(ch.isspace() or ch in forbidden or ord(ch) < 32 or 127 <= ord(ch) <= 159 for ch in package_id)
    checks.append(_check("package_id_valid", package_id_ok, "package_id is valid" if package_id_ok else "package_id is empty, too long, or contains forbidden characters", code="PKG.DEF.001"))
    checks.append(_check("license_valid", isinstance(payload.get("license"), str) and bool(payload.get("license")), "license is present" if payload.get("license") else "license must be a non-empty string", code="PKG.DEF.001"))
    checks.append(_check("package_definition_canonical_location", path.name == PACKAGING_DEFINITION_FILENAME, "Package definition uses the canonical file name" if path.name == PACKAGING_DEFINITION_FILENAME else f"Package definition must be named {PACKAGING_DEFINITION_FILENAME}", code="PKG.DEF.001"))
    return checks


def _validate_metadata_files(package_root: Path, payload: dict[str, Any], require_metadata_dir: bool) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    metadata_dir = package_root / METADATA_FOLDER
    if metadata_dir.is_symlink() or (metadata_dir.exists() and not metadata_dir.is_dir()):
        checks.append(_check("metadata_directory_valid", False, f"Reserved {METADATA_FOLDER} entry must be a directory inside the package.", code="PKG.META.001"))
        return checks
    checks.append(_check("metadata_directory_exists", metadata_dir.is_dir(), "Metadata directory exists" if metadata_dir.is_dir() else "Metadata directory is missing", severity="error" if require_metadata_dir else "warning", code="PKG.DEF.001"))
    entries = payload.get("metadata", [])
    if not isinstance(entries, list):
        checks.append(_check("metadata_array_valid", False, "metadata must be an array when present", code="PKG.DEF.001"))
        return checks
    seen: set[str] = set()
    for entry in entries:
        entry_ok = isinstance(entry, dict) and isinstance(entry.get("name"), str) and isinstance(entry.get("hash"), dict)
        checks.append(_check(f"metadata_entry_valid:{entry}", entry_ok, "Metadata entry has name and hash" if entry_ok else "Metadata entry must include name and hash", code="PKG.DEF.001"))
        if not entry_ok:
            continue
        name = entry["name"]
        if not _is_valid_posix_relative_path(name):
            checks.append(_check("metadata_name_relative", False, "Metadata must be inside the metadata folder.", code="PKG.META.001"))
            continue
        name_valid = _is_valid_metadata_filename(name)
        checks.append(_check(f"metadata_name_valid:{name}", name_valid, f"Metadata filename is valid: {name}" if name_valid else f"Metadata file must be a reverse-domain JSON file directly under {METADATA_FOLDER}/: {name}", code="PKG.META.001"))
        duplicate = name in seen
        seen.add(name)
        checks.append(_check(f"metadata_entry_unique:{name}", not duplicate, f"Metadata entry is unique: {name}" if not duplicate else f"Duplicate metadata entry: {name}", code="PKG.DEF.001"))
        if not name_valid:
            continue
        metadata_file = metadata_dir / name
        is_regular = metadata_file.is_file() and not metadata_file.is_symlink() and metadata_file.resolve().is_relative_to(metadata_dir.resolve())
        checks.append(_check(f"metadata_file_exists:{name}", is_regular, f"Metadata file exists: {name}" if is_regular else f"Metadata file listed but missing: {name}", code="PKG.META.001"))
        if is_regular:
            try:
                parsed = _read_json(metadata_file)
                json_ok = isinstance(parsed, dict)
            except (OSError, ValueError, RecursionError):
                json_ok = False
            checks.append(_check(f"metadata_json_valid:{name}", json_ok, f"Metadata file is valid JSON: {name}" if json_ok else f"Metadata file is not a valid JSON object: {name}", code="PKG.META.001"))
            actual_hash = _hash_file(metadata_file).get("sha256")
            expected_hash = entry["hash"].get("sha256")
            checks.append(_check(f"metadata_hash_matches:{name}", bool(expected_hash) and actual_hash == expected_hash, f"Metadata file hash matches: {name}" if actual_hash == expected_hash else f"Metadata file hash mismatch: {name}", code="PKG.DEF.001"))
    if metadata_dir.is_dir():
        try:
            meta_entries = _iter_tree_entries(metadata_dir, display_root=package_root)
        except PackageTreeTraversalError as exc:
            checks.append(_check("metadata_directory_enumerated", False, str(exc), code="PKG.META.001"))
        else:
            unregistered: list[str] = []
            for path in meta_entries:
                rel = path.relative_to(package_root).as_posix()
                if path.parent != metadata_dir or path.is_symlink() or not path.is_file() or path.name not in seen:
                    unregistered.append(rel)
            checks.append(
                _check(
                    "metadata_directory_clean",
                    not unregistered,
                    f"All entries in {METADATA_FOLDER}/ are registered metadata files"
                    if not unregistered
                    else f"Unregistered or invalid entries in reserved {METADATA_FOLDER}/ directory: {sorted(unregistered)}",
                    code="PKG.META.001",
                )
            )
    return checks


def _validate_bom(package_root: Path, payload: dict[str, Any], require_bom: bool) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    checks: list[dict[str, Any]] = []
    bom_path = package_root / METADATA_FOLDER / BOM_FILENAME
    exists = bom_path.is_file()
    checks.append(_check("bom_exists", exists, "BOM metadata exists" if exists else "BOM metadata is missing", severity="error" if require_bom else "warning", code="PKG.BOM.001"))
    if not exists:
        return checks, None
    try:
        bom = _read_json(bom_path)
    except Exception as exc:
        checks.append(_check("bom_json_valid", False, f"BOM is not valid JSON: {exc}", code="PKG.BOM.001"))
        return checks, None
    items = bom.get("items") if isinstance(bom, dict) else None
    checks.append(_check("bom_items_array", isinstance(items, list), "BOM items is an array" if isinstance(items, list) else "BOM items must be an array", code="PKG.BOM.001"))
    if not isinstance(items, list):
        return checks, bom if isinstance(bom, dict) else None
    seen: set[str] = set()
    for item in items:
        rel = str(item.get("relative_path", "")) if isinstance(item, dict) else ""
        path_ok = isinstance(item, dict) and _is_valid_posix_relative_path(rel)
        checks.append(_check(f"bom_relative_path:{rel}", path_ok, f"BOM item path is valid: {rel}" if path_ok else f"BOM item path must be a forward-slash relative path: {rel}", code="PKG.BOM.001"))
        key = PurePosixPath(rel).as_posix().casefold()
        duplicate = key in seen
        seen.add(key)
        checks.append(_check(f"bom_relative_path_unique:{rel}", not duplicate, f"BOM item path is unique: {rel}" if not duplicate else f"Duplicate BOM item path: {rel}", code="PKG.BOM.001"))
        if not path_ok:
            continue
        path = package_root / PurePosixPath(rel)
        file_exists = path.is_file()
        checks.append(_check(f"bom_file_exists:{rel}", file_exists, f"BOM item file exists: {rel}" if file_exists else f"BOM item file is missing: {rel}", code="PKG.BOM.001"))
        if file_exists:
            checks.append(_check(f"bom_file_size:{rel}", isinstance(item.get("size"), int) and item["size"] == path.stat().st_size, f"BOM item size matches: {rel}" if item.get("size") == path.stat().st_size else f"BOM item size mismatch: {rel}", code="PKG.BOM.001"))
            expected = item.get("hash", {}).get("sha256") if isinstance(item.get("hash"), dict) else None
            actual = _hash_file(path).get("sha256")
            checks.append(_check(f"bom_file_hash:{rel}", bool(expected) and expected == actual, f"BOM item hash matches: {rel}" if expected == actual else f"BOM item sha256 hash mismatch: {rel}", code="PKG.BOM.001"))
    try:
        actual_content = {path.relative_to(package_root).as_posix() for path in _content_files(package_root)}
    except PackageTreeTraversalError as exc:
        checks.append(_check("bom_enumerated", False, str(exc), code="PKG.BOM.001"))
        return checks, bom
    bom_content = {str(item.get("relative_path", "")) for item in items if isinstance(item, dict)}
    checks.append(_check("bom_complete", actual_content == bom_content, "BOM lists every package content file" if actual_content == bom_content else f"BOM content mismatch; missing={sorted(actual_content - bom_content)}, extra={sorted(bom_content - actual_content)}", code="PKG.BOM.001"))
    computed_content_hash = _compute_content_hash(items)
    content_hash = payload.get("content_hash")
    if isinstance(content_hash, dict) and computed_content_hash is not None:
        checks.append(_check("content_hash_matches", content_hash.get("sha256") == computed_content_hash.get("sha256"), "content_hash matches BOM items" if content_hash.get("sha256") == computed_content_hash.get("sha256") else "content_hash does not match BOM items", code="PKG.HASH.001"))
    return checks, bom


def _root_usds_metadata(package_root: Path, referenced: set[Path]) -> tuple[list[dict[str, Any]], list[str], int]:
    path = package_root / METADATA_FOLDER / ROOT_USDS_FILENAME
    if not path.is_file() or path.is_symlink():
        return [
            _check(
                "root_usds_metadata_exists",
                False,
                "Root USD metadata is missing; cannot verify package membership without declared root USDs",
                code="PKG.CONF.002",
            )
        ], [], 0
    try:
        payload = _read_json(path)
    except Exception:
        return [_check("root_usds_json_valid", False, "Root USD metadata is not valid JSON", code="PKG.CONF.002")], [], 0
    entries = payload.get("entries") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        return [_check("root_usds_entries_array", False, "Root USD metadata must include entries array", code="PKG.CONF.002")], [], 0
    declared = [str(entry) for entry in entries]
    root_checks, valid_entries = _validate_root_usds(package_root, declared, referenced)
    return root_checks, valid_entries, len(declared)


def _validate_package_hash(payload: dict[str, Any]) -> list[dict[str, Any]]:
    package_hash = payload.get("package_hash")
    content_hash = payload.get("content_hash")
    entries = payload.get("metadata", [])
    if package_hash is None:
        return [_check("package_hash_available", False, "package_hash is not present", severity="warning", code="PKG.HASH.001")]
    can_compute = isinstance(payload.get("package_id"), str) and isinstance(payload.get("license"), str) and isinstance(content_hash, dict) and isinstance(content_hash.get("sha256"), str) and isinstance(entries, list)
    if not can_compute:
        return [_check("package_hash_computable", False, "package_hash cannot be computed from package definition fields", code="PKG.HASH.001")]
    for field, value in (("content_hash", content_hash), ("package_hash", package_hash)):
        if not _valid_digest(value):
            return [_check(field, False, f"{field}.sha256 must contain 64 hexadecimal digits", code="PKG.HASH.001")]
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str) or not _valid_digest(entry.get("hash")):
            return [_check("metadata_hash", False, f"metadata_files[{index}] must have a name and a valid hash.sha256", code="PKG.HASH.001")]
    computed = _compute_package_hash(payload["package_id"], payload["license"], content_hash, entries)
    return [_check("package_hash_matches", package_hash.get("sha256") == computed.get("sha256"), "package_hash matches package definition" if package_hash.get("sha256") == computed.get("sha256") else "package_hash does not match package definition", code="PKG.HASH.001")]


def validate_package(
    package_definition: Path,
    *,
    profile: str,
    report_path: Path | None = None,
    markdown_report_path: Path | None = None,
) -> dict[str, Any]:
    report_dest_checks = _validate_report_destinations(
        _target_roots_for_definition(package_definition),
        report_path,
        markdown_report_path,
    )
    if report_dest_checks:
        report = _base_report(package_definition.parent, "nv-core-package-sample-validation", "validate", "local", profile)
        report["package_definition_path"] = str(Path(os.path.abspath(package_definition)))
        report["checks"] = report_dest_checks
        report["next_step"] = "fix-package-candidate"
        return _finalize(report)

    package_definition = package_definition.resolve()
    package_root = package_definition.parent
    report = _base_report(package_root, "nv-core-package-sample-validation", "validate", "local", profile)
    report["package_definition_path"] = str(package_definition)
    checks = report["checks"]
    if preflight_required():
        preflight_check = preflight_status_check("nv-core-package-sample-validation", "openusd_python")
        if not preflight_check["passed"]:
            report["errors"] = [preflight_check["message"]]
            return _finalize(report)
    exists = package_definition.is_file()
    checks.append(_check("package_definition_exists", exists, "Package definition exists" if exists else "Package definition does not exist", code="PKG.DEF.001"))
    if not exists:
        return _finalize(report)
    checks.append(_contained_package_tree(package_root))
    if not checks[-1]["passed"]:
        report["next_step"] = "fix-package-candidate"
        return _finalize(report)
    try:
        payload = _read_json(package_definition)
    except Exception as exc:
        checks.append(_check("package_definition_json_valid", False, f"Package definition is not valid JSON: {exc}", code="PKG.DEF.001"))
        return _finalize(report)
    checks.append(_check("package_definition_json_valid", True, "Package definition is valid JSON", code="PKG.DEF.001"))
    checks.extend(_validate_package_definition_fields(package_definition, payload))
    metadata = {"package_id": None, "metadata_entries": [], "bom_item_count": 0, "root_usds": []}
    if isinstance(payload, dict):
        metadata["package_id"] = payload.get("package_id")
        entries = payload.get("metadata", [])
        if isinstance(entries, list):
            metadata["metadata_entries"] = [entry.get("name") for entry in entries if isinstance(entry, dict)]
        checks.extend(_validate_metadata_files(package_root, payload, require_metadata_dir=profile == "Package"))
        bom_checks, bom = _validate_bom(package_root, payload, require_bom=profile == "Package")
        checks.extend(bom_checks)
        if bom and isinstance(bom.get("items"), list):
            metadata["bom_item_count"] = len(bom["items"])
        root_referenced: set[Path] = set()
        root_checks, root_entries, declared_root_count = _root_usds_metadata(package_root, root_referenced)
        checks.extend(root_checks)
        metadata["root_usds"] = root_entries
        all_referenced = set(root_referenced)
        checks.extend(_validate_package_usds(package_root, root_entries, all_referenced))
        checks.extend(_validate_content_types(package_root, all_referenced))
        if root_entries and len(root_entries) == declared_root_count:
            checks.extend(
                _validate_content_membership(package_root, root_entries, root_referenced, all_referenced)
            )
        checks.extend(_validate_package_hash(payload))
    report["metadata"] = metadata
    report["next_step"] = "publish-or-consume-package"
    return _finalize(report)


def _markdown(report: dict[str, Any]) -> str:
    lines = [
        "# SimReady Package Report",
        "",
        f"- Package root: `{report['package_root']}`",
        f"- Package definition: `{report['package_definition_path']}`",
        f"- Skill: `{report['skill']}`",
        f"- Operation: `{report['operation']}`",
        f"- Backend: `{report['backend']}`",
        f"- Profile: `{report['profile']}`",
        f"- Passed: `{report['passed']}`",
        f"- Status: `{report['status']}`",
        f"- Next step: `{report['next_step']}`",
        "",
        "## Checks",
        "",
    ]
    checks = list(report.get("checks", []))
    for phase in report.get("phases", []):
        checks.extend(phase.get("checks", []))
    for check in checks:
        state = "PASS" if check["passed"] else "FAIL"
        code = f" `{check['code']}`" if check.get("code") else ""
        lines.append(f"- `{state}` `{check['name']}`{code}: {check['message']}")
    if report["errors"]:
        lines.extend(["", "## Errors", ""])
        lines.extend(f"- {error}" for error in report["errors"])
    if report["warnings"]:
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- {warning}" for warning in report["warnings"])
    lines.append("")
    return "\n".join(lines)


def _write_external_report_atomic(destination: Path, text: str) -> None:
    """Write a report to a fresh temp file and atomically replace ``destination``."""
    _write_text_atomic(destination, text)


def _emit(
    report: dict[str, Any],
    report_path: Path | None,
    markdown_report_path: Path | None,
    *,
    protected_roots: tuple[Path, ...] | None = None,
) -> None:
    if protected_roots is not None and _validate_report_destinations(protected_roots, report_path, markdown_report_path):
        emit_json_report(report, None, None, _markdown(report))
        return
    if report_path is not None:
        _write_external_report_atomic(report_path, json.dumps(report, indent=2, sort_keys=True) + "\n")
    if markdown_report_path is not None:
        _write_external_report_atomic(markdown_report_path, _markdown(report).rstrip() + "\n")
    emit_json_report(report, None, None, _markdown(report))


def _package_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create a SimReady package definition and metadata.")
    parser.add_argument("source", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--version", default="1.0.0")
    parser.add_argument("--license", dest="license_id", required=True)
    parser.add_argument("--root-usd", action="append", default=[])
    parser.add_argument("--thumbnail-review", choices=("visible", "empty"),
                        help="Record visual inspection of all supplied thumbnails before packaging.")
    parser.add_argument("--backend", choices=("local", "wrapp"), default="local")
    parser.add_argument("--repo", type=Path)
    parser.add_argument(
        "--upstream-sample-dir",
        "--upstream-scripts-dir",
        dest="upstream_sample_dir",
        type=Path,
    )
    parser.add_argument("--skip-pre-validation", action="store_true")
    parser.add_argument("--skip-post-validation", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--markdown-report", type=Path)
    return parser


def _validate_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate a SimReady package definition and metadata.")
    parser.add_argument("package_definition", type=Path)
    parser.add_argument("--profile", choices=PROFILE_CHOICES, default="Package")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--markdown-report", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    if _skill_name() == "nv-core-package-sample-validation":
        args = _validate_parser().parse_args(argv)
        protected_roots = _target_roots_for_definition(args.package_definition)
        dest_checks = _validate_report_destinations(protected_roots, args.report, args.markdown_report)
        if dest_checks:
            report = _base_report(
                args.package_definition.parent,
                "nv-core-package-sample-validation",
                "validate",
                "local",
                args.profile,
            )
            report["package_definition_path"] = str(Path(os.path.abspath(args.package_definition)))
            report["checks"] = dest_checks
            report["next_step"] = "fix-package-candidate"
            _emit(_finalize(report), None, None)
            return 1
        report = validate_package(
            args.package_definition,
            profile=args.profile,
            report_path=args.report,
            markdown_report_path=args.markdown_report,
        )
    else:
        args = _package_parser().parse_args(argv)
        protected_roots = _target_roots_for_source(args.source)
        dest_checks = _validate_report_destinations(protected_roots, args.report, args.markdown_report)
        if dest_checks:
            report = _base_report(
                args.source,
                "nv-core-package-sample",
                "package",
                args.backend,
                "Package",
            )
            report["checks"] = dest_checks
            report["next_step"] = "fix-package-create-inputs"
            _emit(_finalize(report), None, None)
            return 1
        report = create_package(args)
    _emit(report, args.report, args.markdown_report, protected_roots=protected_roots)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
