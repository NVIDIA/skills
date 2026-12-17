#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import hashlib
import unicodedata
import json
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import NamedTemporaryFile, mkdtemp
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared"))

from script_utils import check_result_with_code as _check, inspect_png, thumbnail_pixel_check

from package_inputs import (
    KNOWN_ASSET_SUFFIXES,
    SUPPORTED_REFERENCED_SUFFIXES,
    is_recognized_provenance_sidecar,
    local_dependencies,
    local_mdl_siblings,
    strip_operator_paths,
    udim_tiles,
)
from preflight_manifest import preflight_required, preflight_status_check


USD_SUFFIXES = {".usd", ".usda", ".usdc"}
TEXTURE_SUFFIXES = {".png", ".jpg", ".jpeg", ".exr", ".tif", ".tiff", ".bmp", ".tga"}
URI_PREFIXES = ("http://", "https://", "omniverse://", "s3://", "ngc://", "mdl://")


def _normalize_asset_name(value: str) -> str:
    value = unicodedata.normalize("NFC", value)
    normalized = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    normalized = re.sub(r"_+", "_", normalized)
    if not value.isascii():
        digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]
        return f"{normalized or 'asset'}_{digest}"
    return normalized or "asset"


def _is_uri(value: str) -> bool:
    lower = value.lower()
    return lower.startswith(URI_PREFIXES) or "://" in lower


def _resolve_authored_path(source_layer_path: Path, authored_path: str) -> Path | None:
    if not authored_path or _is_uri(authored_path):
        return None
    path = Path(authored_path)
    if not path.is_absolute():
        path = source_layer_path.parent / path
    try:
        return path.resolve()
    except OSError:
        return path


def _safe_relative_to(path: Path, base: Path) -> Path | None:
    try:
        rel = path.resolve().relative_to(base.resolve())
    except (OSError, ValueError):
        return None
    if any(part == ".." for part in rel.parts):
        return None
    return rel


def _anchored_relative(from_dir: Path, target: Path) -> str:
    try:
        rel = Path(os.path.relpath(target.resolve(), from_dir.resolve()))
    except OSError:
        rel = Path(os.path.relpath(target, from_dir))
    value = rel.as_posix()
    if not value.startswith(("./", "../")):
        value = f"./{value}"
    return value


def _file_same(left: Path, right: Path) -> bool:
    if not left.exists() or not right.exists():
        return False
    return left.stat().st_size == right.stat().st_size and left.read_bytes() == right.read_bytes()


def _copy_with_collision(source: Path, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    target = destination
    counter = 1
    while target.exists():
        # Equal USD bytes can resolve relative assets from different folders.
        # Every source layer needs its own target before rewriting begins.
        if source.suffix.lower() not in USD_SUFFIXES and _file_same(source, target):
            return target
        target = destination.with_name(f"{destination.stem}_{counter}{destination.suffix}")
        counter += 1
    shutil.copy2(source, target)
    return target


def _target_layer_path(source_layer: Path, final_usd: Path, simready_root: Path, root_usd_name: str) -> Path:
    if source_layer.resolve() == final_usd.resolve():
        return simready_root / root_usd_name
    source_root = final_usd.resolve().parent
    rel = _safe_relative_to(source_layer, source_root)
    if rel is None or rel.name == final_usd.name:
        rel = Path("layers") / source_layer.name
    return simready_root / rel


def _target_asset_path(source_asset: Path, final_usd: Path, simready_root: Path) -> Path:
    suffix = source_asset.suffix.lower()
    source_root = final_usd.resolve().parent
    rel = _safe_relative_to(source_asset, source_root)
    if suffix == ".mdl":
        return simready_root / "materials" / source_asset.parent.name / source_asset.name
    if suffix in TEXTURE_SUFFIXES:
        if rel is not None and "textures" in rel.parts:
            index = rel.parts.index("textures")
            return simready_root.joinpath(*rel.parts[index:])
        return simready_root / "textures" / source_asset.name
    if suffix in USD_SUFFIXES:
        if rel is not None:
            return simready_root / rel
        return simready_root / "layers" / source_asset.name
    if rel is not None:
        return simready_root / rel
    return simready_root / "assets" / source_asset.name


def _mdl_destination(module: Path, target: Path, siblings: set[Path]) -> Path:
    """Choose one directory for the module and its relative imports before copying."""
    # Identical entry modules can import different files. Check the whole set
    # before reusing a directory, since renaming individual files breaks imports.
    files = [(path, path.relative_to(module.parent)) for path in (module, *siblings)]

    def conflicts(directory: Path) -> bool:
        if not directory.is_dir():
            return directory.exists()
        for source, relative in files:
            existing = directory / relative
            if existing.exists() and (not existing.is_file() or not _file_same(source, existing)):
                return True
        return False

    directory = target.parent
    index = 1
    while conflicts(directory):
        directory = target.parent.with_name(f"{target.parent.name}_{index}")
        index += 1
    return directory / module.name


def _rewrite_asset_path_value(
    *,
    value: Any,
    source_layer_path: Path,
    source_root: Path,
    target_layer_path: Path,
    final_usd: Path,
    simready_root: Path,
    copied: dict[Path, Path],
    copied_records: list[dict[str, str]],
    unresolved: list[str],
) -> tuple[Any, dict[str, str] | None]:
    from pxr import Sdf

    if not isinstance(value, Sdf.AssetPath):
        return value, None
    original = str(value.path)
    if not original or _is_uri(original):
        return value, None
    source_asset = _resolve_authored_path(source_layer_path, original)
    if source_asset is not None and "<UDIM>" in original:
        pattern = _target_asset_path(source_asset, final_usd, simready_root)
        tiles = udim_tiles(source_asset)
        if not tiles or any(not tile.is_relative_to(source_root) for tile in tiles):
            unresolved.append(f"{source_layer_path}:{original}")
            return value, None
        for tile in tiles:
            target = pattern.with_name(tile.name)
            if target.exists() and not _file_same(tile, target):
                raise ValueError(f"Conflicting UDIM tile destination: {target.name}")
            if tile not in copied:
                copied[tile] = _copy_with_collision(tile, target)
                copied_records.append({"source": str(tile), "destination": str(target), "relative_path": target.relative_to(simready_root).as_posix()})
        rewritten = _anchored_relative(target_layer_path.parent, pattern)
        return Sdf.AssetPath(rewritten), {"layer": str(target_layer_path), "original": original, "rewritten": rewritten}
    if source_asset is None or not source_asset.is_relative_to(source_root) or not source_asset.is_file():
        unresolved.append(f"{source_layer_path}:{original}")
        return value, None
    source_asset = source_asset.resolve()
    target_asset = copied.get(source_asset)
    if target_asset is None:
        destination = _target_asset_path(source_asset, final_usd, simready_root)
        if source_asset.suffix.lower() == ".mdl":
            siblings = local_mdl_siblings(source_asset, source_root)
            destination = _mdl_destination(source_asset, destination, siblings)
            target_asset = _copy_with_collision(source_asset, destination)
            if target_asset.name != source_asset.name:
                raise ValueError(f"Conflicting MDL module destination: {source_asset.name}")
            for sibling in sorted(siblings):
                target = target_asset.parent / sibling.relative_to(source_asset.parent)
                if target.exists() and not _file_same(sibling, target):
                    raise ValueError(f"Conflicting MDL sibling destination: {sibling.name}")
                if copied.get(sibling) != target:
                    _copy_with_collision(sibling, target)
                    copied.setdefault(sibling, target)
                    copied_records.append({"source": str(sibling), "destination": str(target), "relative_path": target.relative_to(simready_root).as_posix()})
        else:
            target_asset = _copy_with_collision(source_asset, destination)
        copied[source_asset] = target_asset
        copied_records.append(
            {
                "source": str(source_asset),
                "destination": str(target_asset),
                "relative_path": target_asset.relative_to(simready_root).as_posix(),
            }
        )
    rewritten = _anchored_relative(target_layer_path.parent, target_asset)
    return Sdf.AssetPath(rewritten), {"layer": str(target_layer_path), "kind": "asset", "original_path": original, "new_path": rewritten}


def _rewrite_layer(
    *,
    source_layer_path: Path,
    source_root: Path,
    target_layer_path: Path,
    final_usd: Path,
    simready_root: Path,
    copied: dict[Path, Path],
    copied_records: list[dict[str, str]],
    unresolved: list[str],
) -> list[dict[str, str]]:
    from pxr import Sdf

    layer = Sdf.Layer.OpenAsAnonymous(str(target_layer_path))
    if layer is None:
        unresolved.append(f"could not open assembled layer: {target_layer_path}")
        return []

    rewritten_paths: list[dict[str, str]] = []

    from pxr import UsdUtils

    # assetInfo.identifier denotes this asset's identity, not an extra source
    # stage to ship after renaming. Rebase only the default prim's identifier.
    default_prim = layer.GetPrimAtPath("/" + layer.defaultPrim) if layer.defaultPrim else None
    if source_layer_path == final_usd and default_prim:
        info = dict(default_prim.assetInfo)
        if isinstance(info.get("identifier"), Sdf.AssetPath):
            original = info["identifier"].path
            info["identifier"] = Sdf.AssetPath(str(source_layer_path))
            default_prim.assetInfo = info
            rewritten_paths.append({"layer": str(target_layer_path), "kind": "assetInfo.identifier",
                                    "original_path": original, "new_path": "./" + target_layer_path.name})

    def rewrite(original: str) -> str:
        value, record = _rewrite_asset_path_value(
            value=Sdf.AssetPath(original), source_layer_path=source_layer_path, source_root=source_root,
            target_layer_path=target_layer_path, final_usd=final_usd,
            simready_root=simready_root, copied=copied,
            copied_records=copied_records, unresolved=unresolved,
        )
        if record is not None:
            rewritten_paths.append(record)
        return value.path

    # Native traversal includes assetInfo, dictionaries, arrays, time samples
    # and variants, in addition to composition and attribute defaults.
    UsdUtils.ModifyAssetPaths(layer, rewrite)
    # Export a fresh layer so removed documentation cannot linger in an
    # incrementally saved binary crate.
    if strip_operator_paths(layer) or rewritten_paths:
        if not layer.Export(str(target_layer_path)):
            raise OSError(f"Cannot export assembled layer: {target_layer_path.name}")
    return rewritten_paths


def _self_containment_checks(deliverable_root: Path, simready_root: Path) -> list[dict[str, Any]]:
    from pxr import Sdf, Usd, UsdUtils

    checks: list[dict[str, Any]] = []
    root_layers = sorted(path for path in simready_root.rglob("*") if path.is_file() and path.suffix.lower() in USD_SUFFIXES)
    checks.append(
        _check(
            "usd_layers_present",
            bool(root_layers),
            "Assembled USD layers are present" if root_layers else "No assembled USD layers were found",
        )
    )
    for usd_path in root_layers:
        stage_opens = Usd.Stage.Open(str(usd_path)) is not None
        checks.append(
            _check(
                f"usd_opens:{usd_path.relative_to(deliverable_root).as_posix()}",
                stage_opens,
                f"USD opens: {usd_path}" if stage_opens else f"USD cannot be opened: {usd_path}",
            )
        )
        layer = Sdf.Layer.FindOrOpen(str(usd_path))
        if layer is None:
            continue
        sublayers, assets, payloads = UsdUtils.ExtractExternalReferences(str(usd_path))
        for authored in [*sublayers, *assets, *payloads]:
            if not authored or _is_uri(str(authored)):
                continue
            resolved = _resolve_authored_path(usd_path, str(authored))
            paths = udim_tiles(resolved) if resolved and "<UDIM>" in str(authored) else [resolved]
            exists = bool(paths) and all(path is not None and path.is_file() for path in paths)
            inside = exists and all(_safe_relative_to(path, deliverable_root) is not None for path in paths)
            checks.append(
                _check(
                    f"dependency_self_contained:{usd_path.relative_to(deliverable_root).as_posix()}:{authored}",
                    bool(exists and inside),
                    f"Dependency is self-contained: {authored}" if exists and inside else f"Dependency is missing or outside deliverable: {authored}",
                    code="FET031",
                )
            )
    return checks


def _errors_from_checks(checks: list[dict[str, Any]]) -> list[str]:
    return [check["message"] for check in checks if check["severity"] == "error" and not check["passed"]]


def _warnings_from_checks(checks: list[dict[str, Any]]) -> list[str]:
    return [check["message"] for check in checks if check["severity"] == "warning" and not check["passed"]]


def _check_report_destination(path: Path, inputs: set[Path], reserved: tuple[Path, ...]) -> None:
    """Refuse aliases of inputs and paths managed by the output transaction."""
    resolved = path.resolve()
    if (
        resolved in inputs
        or path.is_symlink()
        or any(resolved.is_relative_to(root) or path.absolute().is_relative_to(root) for root in reserved)
    ):
        raise ValueError("Choose a report path outside the inputs, deliverable and assembly control paths.")
    try:
        info = path.stat()
    except FileNotFoundError:
        return
    if not path.is_file() or info.st_nlink != 1:
        raise ValueError("Choose a dedicated, unlinked assembly report file.")


def _write_report(report_path: Path, report: dict[str, Any]) -> None:
    report["assembly_report_path"] = str(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=report_path.parent, encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    try:
        temporary.replace(report_path)
    finally:
        temporary.unlink(missing_ok=True)


def _acquire_output_lock(lock: Path):
    handle = lock.with_suffix(".kernel-lock").open("a+b")
    try:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        raise OSError("Another assembly owns this asset's output. Retry when that process finishes.") from exc
    # Older assemblers protect their output with mkdir(). Keep that marker
    # for the duration of this write so both generations exclude one another.
    marker = lock / "kernel-owner"
    try:
        try:
            lock.mkdir()
        except FileExistsError:
            if lock.is_symlink() or not marker.is_file():
                raise OSError(f"Legacy assembly lock {lock}. Confirm the previous writer has stopped, then remove its empty lock directory and retry.")
        else:
            marker.touch(exist_ok=False)
    except OSError:
        handle.close()
        raise
    return handle


def _quarantine_incomplete(deliverable_root: Path, pipeline_root: Path, report: dict[str, Any]) -> None:
    incomplete = Path(mkdtemp(prefix=".assembly-incomplete-", dir=pipeline_root))
    deliverable_root.rename(incomplete / "incomplete")
    report["warnings"].append(f"Moved incomplete assembly out of delivery to {incomplete}")


def assemble(args: argparse.Namespace) -> dict[str, Any]:
    final_usd = args.final_usd.resolve()
    output_root = args.output_root.resolve()
    pipeline_root = output_root / "pipeline"
    asset_name = _normalize_asset_name(args.asset_name or final_usd.stem)
    deliverable_root = output_root / "deliverable" / asset_name
    simready_root = deliverable_root / "simready_usd"
    root_usd_name = f"sm_{asset_name}_01.usd"
    root_usd_path = simready_root / root_usd_name
    thumbnail_target = simready_root / ".thumbs" / "256x256" / f"{root_usd_name}.png"
    report_path = args.report or pipeline_root / "assembly-report.json"

    report: dict[str, Any] = {
        "skill": "assemble-package-source",
        "operation": "assemble",
        "asset_name": asset_name,
        "output_root": str(output_root),
        "pipeline_root": str(pipeline_root),
        "deliverable_root": str(deliverable_root),
        "root_usd_path": str(root_usd_path),
        "root_usd_relative_path": f"simready_usd/{root_usd_name}",
        "thumbnail_path": str(thumbnail_target),
        "copied_files": [],
        "rewritten_paths": [],
        "checks": [],
        "warnings": [],
        "errors": [],
        "passed": False,
        "status": "FAIL",
        "next_step": "fix-assembly-inputs",
    }
    checks = report["checks"]
    if preflight_required():
        preflight_check = preflight_status_check("assemble-package-source", "openusd_python")
        if not preflight_check["passed"]:
            report["errors"] = [preflight_check["message"]]
            return report

    source_root = pipeline_root if final_usd.is_relative_to(pipeline_root) else final_usd.parent
    lock = pipeline_root / f".assemble-{asset_name}.lock"
    recovery = pipeline_root / f".assemble-{asset_name}.previous"
    try:
        # Until we know the entire input set, even a failure report could destroy a dependency.
        if not final_usd.is_file():
            raise ValueError(f"Final USD does not exist: {final_usd}")
        sidecar = final_usd.with_suffix(".json")
        inputs = {final_usd, args.thumbnail.resolve(), sidecar.resolve()}
        reserved = (deliverable_root.parent, recovery, lock, lock.with_suffix(".kernel-lock"))
        for folder in (pipeline_root, deliverable_root, *reserved):
            if folder.is_symlink() or folder.resolve() != folder:
                raise ValueError("Assembly output and recovery paths must not redirect through links.")
        _check_report_destination(report_path, inputs, reserved)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        report["errors"].append(str(exc))
        return report

    try:
        layers, dependencies = local_dependencies(final_usd, source_root, rebase_identifier=True)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        report["errors"].append(str(exc))
        # Dependency discovery failed. Never replace an existing file here:
        # even a dedicated-looking report could be an unknown input.
        if (args.report and report_path.suffix.lower() == ".json"
                and not report_path.resolve().is_relative_to(pipeline_root)
                and report_path.parent.resolve() == report_path.parent.absolute()):
            try:
                with report_path.open("x", encoding="utf-8") as stream:
                    report["assembly_report_path"] = str(report_path)
                    json.dump(report, stream, indent=2, sort_keys=True)
            except OSError as write_error:
                report.pop("assembly_report_path", None)
                report["errors"].append(str(write_error))
        return report

    inputs.update(layers)
    inputs.update(dependencies)
    try:
        _check_report_destination(report_path, inputs, reserved)
    except (OSError, RuntimeError, ValueError) as exc:
        report["errors"].append(str(exc))
        return report

    def save_report() -> bool:
        try:
            _check_report_destination(report_path, inputs, reserved)
            _write_report(report_path, report)
        except (OSError, RuntimeError, ValueError) as exc:
            report.pop("assembly_report_path", None)
            report.update(passed=False, status="FAIL", next_step="fix-assembly-inputs")
            report["errors"].append(str(exc))
            return False
        return True

    checks.append(_check("final_usd_exists", True, f"Final USD exists: {final_usd}"))
    checks.append(_check("thumbnail_exists", args.thumbnail.is_file(), f"Thumbnail exists: {args.thumbnail}" if args.thumbnail.is_file() else f"Thumbnail does not exist: {args.thumbnail}", code="SR.002"))
    if args.thumbnail.is_file():
        thumbnail_inspection = inspect_png(args.thumbnail)
        report["thumbnail_inspection"] = thumbnail_inspection
        checks.append(thumbnail_pixel_check(args.thumbnail, thumbnail_inspection))
    if _errors_from_checks(checks):
        report["errors"] = _errors_from_checks(checks)
        save_report()
        return report

    try:
        allowed = SUPPORTED_REFERENCED_SUFFIXES | KNOWN_ASSET_SUFFIXES
        if any(asset.suffix.lower() not in allowed for asset in dependencies):
            raise ValueError("Unsupported USD dependency. Use only supported assets in the source folder.")
        if sidecar.exists() and not sidecar.resolve().is_relative_to(source_root):
            raise ValueError("The provenance sidecar is outside the source asset folder.")
        if any(p.is_relative_to(deliverable_root) or p.is_relative_to(recovery) for p in inputs):
            raise ValueError("An assembly input is inside the deliverable. Use the original pipeline inputs.")
        pipeline_root.mkdir(parents=True, exist_ok=True)
        deliverable_root.parent.mkdir(parents=True, exist_ok=True)
    except (OSError, RuntimeError, ValueError) as exc:
        report["errors"].append(str(exc))
        save_report()
        return report

    try:
        owner = _acquire_output_lock(lock)
    except OSError as exc:
        report["errors"].append(str(exc))
        save_report()
        return report
    try:
        report["status"] = "RUNNING"
        if not save_report():
            return report
        backup = None
        if recovery.is_dir():
            if deliverable_root.exists():
                _quarantine_incomplete(deliverable_root, pipeline_root, report)
            recovery.rename(deliverable_root)
        if args.overwrite and deliverable_root.exists():
            backup = recovery
            deliverable_root.rename(backup)
        elif deliverable_root.exists() and any(deliverable_root.iterdir()):
            raise ValueError("The deliverable is not empty. Use a clean folder or explicitly approve --overwrite.")
        try:
            _write_deliverable(final_usd, args.thumbnail, deliverable_root, source_root, layers, report)
        finally:
            if not report["passed"]:
                if deliverable_root.exists():
                    _quarantine_incomplete(deliverable_root, pipeline_root, report)
                if backup is not None:
                    backup.rename(deliverable_root)
            elif backup is not None:
                report["warnings"].append(f"Overwrote existing deliverable root: {deliverable_root}")
                # Retire the complete backup atomically before deleting any of it.
                # Only .previous is eligible for recovery after an interruption.
                retired = Path(mkdtemp(prefix=".assembly-retired-", dir=pipeline_root))
                backup.rename(retired / "previous")
                try:
                    shutil.rmtree(retired)
                except OSError as exc:
                    report["warnings"].append(f"Could not remove retired backup {retired}: {exc}")
    except (OSError, RuntimeError, ValueError) as exc:
        report.update(passed=False, status="FAIL", next_step="fix-assembly-inputs")
        report["errors"].append(str(exc))
    finally:
        try:
            if report.get("assembly_report_path"):
                save_report()
        finally:
            try:
                (lock / "kernel-owner").unlink()
                lock.rmdir()
            finally:
                owner.close()
    return report


def _write_deliverable(final_usd: Path, thumbnail: Path, deliverable_root: Path,
                       source_root: Path, layers: list[Path], report: dict[str, Any]) -> None:
    checks = report["checks"]
    root_usd_path = Path(report["root_usd_path"])
    simready_root = root_usd_path.parent
    root_usd_name = root_usd_path.name
    thumbnail_target = Path(report["thumbnail_path"])
    simready_root.mkdir(parents=True, exist_ok=False)
    copied: dict[Path, Path] = {}
    layer_pairs: list[tuple[Path, Path]] = []
    for source_layer in layers:
        target_layer = _target_layer_path(source_layer, final_usd, simready_root, root_usd_name)
        copied_target = _copy_with_collision(source_layer, target_layer)
        copied[source_layer.resolve()] = copied_target
        layer_pairs.append((source_layer.resolve(), copied_target))
        report["copied_files"].append(
            {
                "source": str(source_layer.resolve()),
                "destination": str(copied_target),
                "relative_path": copied_target.relative_to(simready_root).as_posix(),
            }
        )

    thumbnail_target.parent.mkdir(parents=True, exist_ok=True)
    # Preserve recognized provenance union when the root USD is renamed for delivery.
    source_sidecar = final_usd.with_suffix(".json")
    if source_sidecar.is_file():
        if is_recognized_provenance_sidecar(source_sidecar, root_usd=final_usd):
            target_sidecar = root_usd_path.with_suffix(".json")
            shutil.copy2(source_sidecar, target_sidecar)
            report["copied_files"].append({
                "source": str(source_sidecar), "destination": str(target_sidecar),
                "relative_path": target_sidecar.relative_to(simready_root).as_posix(),
            })
        else:
            report["warnings"].append(
                f"Skipped unrecognized same-stem JSON sidecar (not a recognized SimReady provenance payload): {source_sidecar.name}"
            )
    shutil.copy2(thumbnail, thumbnail_target)
    report["copied_files"].append(
        {
            "source": str(thumbnail.resolve()),
            "destination": str(thumbnail_target),
            "relative_path": thumbnail_target.relative_to(simready_root).as_posix(),
        }
    )

    unresolved: list[str] = []
    for source_layer, target_layer in layer_pairs:
        report["rewritten_paths"].extend(
            _rewrite_layer(
                source_layer_path=source_layer,
                source_root=source_root,
                target_layer_path=target_layer,
                final_usd=final_usd,
                simready_root=simready_root,
                copied=copied,
                copied_records=report["copied_files"],
                unresolved=unresolved,
            )
        )

    checks.append(_check("root_usd_assembled", root_usd_path.is_file(), f"Assembled root USD: {root_usd_path}" if root_usd_path.is_file() else f"Assembled root USD is missing: {root_usd_path}"))
    checks.append(_check("thumbnail_assembled", thumbnail_target.is_file(), f"Assembled thumbnail: {thumbnail_target}" if thumbnail_target.is_file() else f"Assembled thumbnail is missing: {thumbnail_target}", code="SR.002"))
    checks.append(_check("authored_paths_resolved", not unresolved, "All local authored asset paths resolved" if not unresolved else f"Unresolved local authored asset paths: {unresolved}", code="AA.001"))
    checks.extend(_self_containment_checks(deliverable_root, simready_root))
    report["errors"] = list(dict.fromkeys(_errors_from_checks(checks) + report["errors"]))
    report["warnings"] = list(dict.fromkeys(report["warnings"] + _warnings_from_checks(checks)))
    report["passed"] = not report["errors"]
    report["status"] = "PASS" if report["passed"] else "FAIL"
    report["next_step"] = "nv-core-package-sample" if report["passed"] else "fix-assembly-inputs"


def parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Assemble a clean SimReady package source folder.")
    parser.add_argument("final_usd", type=Path)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--asset-name")
    parser.add_argument("--thumbnail", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    report = assemble(args)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
