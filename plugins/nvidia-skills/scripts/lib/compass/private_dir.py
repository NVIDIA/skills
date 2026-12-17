# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One rule for the plugin's private data folder, shared by ``hookio.data_dir`` and the stage log.

``mkdir(mode=0o700)`` alone is not enough: the mode is masked by the umask, intermediate folders made by
``parents=True`` get the umask default, and the mode is ignored for a folder that already exists (the host, or an
earlier ``mkdir``, may have created it 0775 under Ubuntu's default umask 002). So the rule runs on every open:

- missing folder: create it (parents as needed) with mode 0700, then ``chmod`` it to 0700;
- existing folder: ``lstat`` it without following links; a link or a non-folder is refused
  (``data_dir_not_a_folder``); a folder this user owns is tightened to 0700 whenever the group or others have any
  access; a folder another user owns is refused when the group or others can write it
  (``data_dir_writable_by_others``, the tamper check);
- a failed ``chmod`` is refused (``data_dir_chmod_failed``); nothing here raises for it.

Only the data folder and the folders the plugin keeps below it (such as ``sessions/<id>/``) are tightened, never
the data folder's parents: ``ensure_private_path`` applies the rule to each plugin-owned level in turn, because
``mkdir(parents=True)`` would leave the intermediate ones (``sessions/``) at the umask default.

Public API:
    ensure_private_dir(path) -> (ok, reason)   reason is None when ok; a mkdir failure raises OSError, as before.
    ensure_private_path(base, *parts) -> Path   ``base/part1/.../partN``, each part made private in turn; a refused
                                           level raises PrivateDirRefused (an OSError) carrying the reason.
    PrivateDirRefused                      OSError subclass with ``reason`` and ``filename``.

On Windows, directory handles reject reparse points and the owner and access control list are checked instead of mode bits.
Standard library only.
"""

from __future__ import annotations

import errno
import os
import stat
from pathlib import Path

if os.name == "nt":
    if __package__:
        from . import windows_fs as windows
    else:  # hookio and stage_log can be loaded directly from a file outside the compass package.
        import importlib.util
        _spec = importlib.util.spec_from_file_location("compass_windows_fs", Path(__file__).with_name("windows_fs.py"))
        windows = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(windows)

NOT_A_FOLDER = "data_dir_not_a_folder"
WRITABLE_BY_OTHERS = "data_dir_writable_by_others"
CHMOD_FAILED = "data_dir_chmod_failed"
_OPEN_BITS = stat.S_IWGRP | stat.S_IWOTH
_GROUP_OTHER_BITS = stat.S_IRWXG | stat.S_IRWXO


def _chmod_private(path: Path) -> bool:
    """``chmod 0700`` through a descriptor opened without following links; False when it fails."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return False
    try:
        os.fchmod(fd, 0o700)
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


def ensure_private_dir(path) -> tuple:
    """Make ``path`` a 0700 folder this user owns, or say why not: ``(True, None)`` or ``(False, reason)``."""
    path = Path(path)
    if os.name == "nt":
        try:
            with windows.directory(path, create=True):
                return True, None
        except PermissionError:
            return False, WRITABLE_BY_OTHERS
        except OSError:
            return False, NOT_A_FOLDER
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not _chmod_private(path):
            return False, CHMOD_FAILED
        st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        return False, NOT_A_FOLDER
    if st.st_uid != os.getuid():
        if st.st_mode & _OPEN_BITS:
            return False, WRITABLE_BY_OTHERS
    elif st.st_mode & _GROUP_OTHER_BITS and not _chmod_private(path):
        return False, CHMOD_FAILED
    return True, None


class PrivateDirRefused(OSError):
    """A plugin folder the rule refuses; an ``OSError`` so callers that handled a failed ``mkdir`` handle it too."""

    def __init__(self, path, reason):
        super().__init__(errno.EACCES, reason, str(path))
        self.reason = reason


def ensure_private_path(base, *parts) -> Path:
    """Return ``base/parts...`` with every level below ``base`` a 0700 folder this user owns.

    ``base`` is the data folder: it is created by the same rule when missing, and otherwise left to
    ``hookio.data_dir``, so nothing above it is ever changed.
    Each part must be one plain path component.
    """
    path = Path(base)
    if os.name == "nt" or not os.path.lexists(path):
        ok, reason = ensure_private_dir(path)
        if not ok:
            raise PrivateDirRefused(path, reason)
    for part in parts:
        part = str(part)
        if not part or part in (".", "..") or os.sep in part or (os.altsep and os.altsep in part):
            raise ValueError("not_a_plain_path_component")
        path = path / part
        ok, reason = ensure_private_dir(path)
        if not ok:
            raise PrivateDirRefused(path, reason)
    return path


def open_file(path, flags, mode=0o600):
    """Open a state file without following the final link. Windows also pins and checks its parent."""
    if os.name == "nt":
        return windows.open_file(path, flags)
    return os.open(path, flags | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0), mode)
