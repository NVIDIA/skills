# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Atomic state and containment primitives. No credentials belong in state."""
import hashlib
import json
import os
import tempfile
import stat
import secrets
from contextlib import contextmanager, nullcontext
from pathlib import Path, PurePosixPath

if os.name == "nt":
    from .. import windows_fs
else:
    import fcntl


def digest(content):
    if isinstance(content, str):
        content = content.encode()
    return hashlib.sha256(content).hexdigest()


def atomic_json(path, value):
    path = Path(os.path.abspath(path)) if os.name == "nt" else Path(path)
    # Windows readers share DELETE so a concurrent read sees one full version during replacement.
    with windows_fs.directory(path.parent, create=True) if os.name == "nt" else nullcontext():
        if os.name == "nt":
            fd, name = windows_fs.temporary(path.parent, ".write-")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, name = tempfile.mkstemp(prefix=".write-", dir=path.parent)
        try:
            with os.fdopen(fd, "w") as stream:
                json.dump(value, stream, indent=2, ensure_ascii=True, allow_nan=False)
                stream.write("\n")
            if os.name == "nt":
                windows_fs.replace_private(name, path)
            else:
                os.chmod(name, 0o600)
                os.replace(name, path)
        except BaseException:
            # Hooks have no end-of-run cleanup; discard a temporary file left by a failed write.
            try:
                os.unlink(name)
            except OSError:
                pass
            raise


def read_json(path):
    if os.name == "nt":
        with os.fdopen(windows_fs.open_file(path, os.O_RDONLY), "rb") as stream:
            return json.load(stream)
    return json.loads(Path(path).read_text())


def contained_file(root, relative):
    """Reject traversal, symlinks, Windows paths, and ambiguous separators."""
    root = Path(root)
    if not isinstance(relative, str) or not relative or "\\" in relative or ":" in relative or "\x00" in relative:
        raise ValueError("unsafe_artifact_path")
    parts = PurePosixPath(relative).parts
    if PurePosixPath(relative).is_absolute() or any(p in (".", "..") for p in parts):
        raise ValueError("unsafe_artifact_path")
    target = root.joinpath(*parts)
    if root.is_symlink() or any(p.is_symlink() for p in [target, *target.parents] if p != root.parent):
        raise ValueError("symlink_artifact_path")
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError("unsafe_artifact_path")
    return target


def open_directory(path):
    """Walk an absolute directory with no symlink following at any component."""
    path = Path(path).absolute()
    parts = path.parts[1:]
    # Ancestors with O_PATH where it exists: search permission suffices under a traverse-only (711) parent.
    ancestor = getattr(os, "O_PATH", os.O_RDONLY) | os.O_DIRECTORY | os.O_NOFOLLOW
    handle = os.open("/", (ancestor & ~os.O_NOFOLLOW) if parts else os.O_RDONLY | os.O_DIRECTORY)
    try:
        for index, part in enumerate(parts):
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW if index == len(parts) - 1 else ancestor
            next_handle = os.open(part, flags, dir_fd=handle)
            os.close(handle)
            handle = next_handle
        return handle
    except BaseException:
        os.close(handle)
        raise


def inventory(handle, prefix=""):
    """Hash the complete regular-file inventory using descriptor-relative reads."""
    result = {}
    for name in sorted(os.listdir(handle)):
        entry = os.stat(name, dir_fd=handle, follow_symlinks=False)
        relative = prefix + name
        if stat.S_ISDIR(entry.st_mode):
            child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=handle)
            try:
                result.update(inventory(child, relative + "/"))
            finally:
                os.close(child)
        elif stat.S_ISREG(entry.st_mode):
            file = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=handle)
            with os.fdopen(file, "rb") as stream:
                result[relative] = digest(stream.read())
        else:
            raise ValueError("non_regular_artifact_entry")
    return result


@contextmanager
def state_lock(state, name):
    if os.name == "nt":
        with windows_fs.locked(state, name):
            yield
        return
    root = Path(state).resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)  # local change: state folders sit under the private data folder
    handle = open_directory(root)
    try:
        lock_name = "." + name + ".lock"
        try:
            lock = os.open(lock_name, os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_NOFOLLOW, 0o600, dir_fd=handle)
        except FileExistsError:
            lock = os.open(lock_name, os.O_RDWR | os.O_NOFOLLOW, dir_fd=handle)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
            os.close(lock)
    finally:
        os.close(handle)


def publish_tree(state, files, hashes, tree_digest):
    """Stage privately and atomically publish a full no-follow artifact tree."""
    base = Path(state).resolve() / "artifacts"
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    with state_lock(state, "artifacts"):
        handle = open_directory(base)
        try:
            try:
                existing = os.open(tree_digest, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=handle)
            except FileNotFoundError:
                existing = None
            if existing is not None:
                try:
                    if inventory(existing) != hashes:
                        raise ValueError("artifact_cache_tampered")
                finally:
                    os.close(existing)
                return base / tree_digest
            stage = ".stage-" + secrets.token_hex(12)
            os.mkdir(stage, mode=0o700, dir_fd=handle)
            stage_handle = os.open(stage, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=handle)
            try:
                for name, content in files.items():
                    parts = PurePosixPath(name).parts
                    directory = os.dup(stage_handle)
                    try:
                        for part in parts[:-1]:
                            try:
                                os.mkdir(part, mode=0o700, dir_fd=directory)
                            except FileExistsError:
                                pass
                            nested = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=directory)
                            os.close(directory)
                            directory = nested
                        file = os.open(parts[-1], os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
                        with os.fdopen(file, "wb") as stream:
                            stream.write(content.encode())
                            stream.flush()
                            os.fsync(stream.fileno())
                    finally:
                        os.close(directory)
                if inventory(stage_handle) != hashes:
                    raise ValueError("artifact_staging_integrity_failed")
                os.fsync(stage_handle)
            finally:
                os.close(stage_handle)
            os.rename(stage, tree_digest, src_dir_fd=handle, dst_dir_fd=handle)
            os.fsync(handle)
            return base / tree_digest
        finally:
            os.close(handle)
