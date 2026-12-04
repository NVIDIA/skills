# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Handle-based file access for the hook's private Windows state (Python standard library only)."""
import ctypes as ct
import errno
import os
import secrets
import stat
from contextlib import ExitStack, contextmanager
from ctypes import wintypes as wt
from functools import lru_cache
from pathlib import Path

import msvcrt

_kernel = ct.WinDLL("kernel32", use_last_error=True)
_security = ct.WinDLL("advapi32", use_last_error=True)


def _bind(dll, name, result, *arguments):
    fn = getattr(dll, name)
    fn.restype, fn.argtypes = result, arguments
    return fn


_POINTER = ct.c_void_p
_OUT = ct.POINTER(_POINTER)
_create_file = _bind(_kernel, "CreateFileW", wt.HANDLE, wt.LPCWSTR, wt.DWORD, wt.DWORD, _POINTER,
                     wt.DWORD, wt.DWORD, wt.HANDLE)
_close = _bind(_kernel, "CloseHandle", wt.BOOL, wt.HANDLE)
_file_type = _bind(_kernel, "GetFileType", wt.DWORD, wt.HANDLE)
_file_info = _bind(_kernel, "GetFileInformationByHandleEx", wt.BOOL, wt.HANDLE, ct.c_int, _POINTER, wt.DWORD)
_mkdir = _bind(_kernel, "CreateDirectoryW", wt.BOOL, wt.LPCWSTR, _POINTER)
_free = _bind(_kernel, "LocalFree", _POINTER, _POINTER)
_lock = _bind(_kernel, "LockFileEx", wt.BOOL, wt.HANDLE, wt.DWORD, wt.DWORD, wt.DWORD, wt.DWORD, _POINTER)
_unlock = _bind(_kernel, "UnlockFileEx", wt.BOOL, wt.HANDLE, wt.DWORD, wt.DWORD, wt.DWORD, _POINTER)
_from_sddl = _bind(_security, "ConvertStringSecurityDescriptorToSecurityDescriptorW", wt.BOOL,
                   wt.LPCWSTR, wt.DWORD, _OUT, wt.LPDWORD)
_security_info = _bind(_security, "GetSecurityInfo", wt.DWORD, wt.HANDLE, ct.c_int, wt.DWORD, _OUT, _OUT,
                       _OUT, _OUT, _OUT)
_get_ace = _bind(_security, "GetAce", wt.BOOL, _POINTER, wt.DWORD, _OUT)
_sid_string = _bind(_security, "ConvertSidToStringSidW", wt.BOOL, _POINTER, _OUT)
_token_info = _bind(_security, "GetTokenInformation", wt.BOOL, wt.HANDLE, ct.c_int, _POINTER, wt.DWORD, wt.LPDWORD)

_READ_CONTROL = 0x20000
_READ_ATTRIBUTES = 0x80
_OPEN_EXISTING, _OPEN_ALWAYS, _CREATE_NEW = 3, 4, 1
_SHARE_READ, _SHARE_WRITE, _SHARE_DELETE = 1, 2, 4
_INVALID_HANDLE = _POINTER(-1).value
_TRUSTED_INSTALLER = "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464"
# FILE_WRITE_DATA or FILE_WRITE_ATTRIBUTES can set a junction. WRITE_DAC/WRITE_OWNER can grant those rights.
_ANCESTOR_MUTATION = 0x2 | 0x100 | 0x40000 | 0x80000 | 0x40000000 | 0x10000000  # includes GENERIC_WRITE / ALL


class _SecurityAttributes(ct.Structure):
    _fields_ = [("length", wt.DWORD), ("descriptor", _POINTER), ("inherit", wt.BOOL)]


class _Overlapped(ct.Structure):
    _fields_ = [("internal", ct.c_size_t), ("internal_high", ct.c_size_t), ("offset", wt.DWORD),
                ("offset_high", wt.DWORD), ("event", wt.HANDLE)]


def _check(result):
    if not result:
        raise ct.WinError(ct.get_last_error())


@lru_cache(maxsize=1)
def _private_descriptor():
    # The same protected, inheritable DACL CPython applies for mkdir(mode=0o700) on current Windows builds.
    sddl = "D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;OW)"
    sd, size = _POINTER(), wt.DWORD()
    _check(_from_sddl(sddl, 1, ct.byref(sd), ct.byref(size)))
    try:
        return ct.create_string_buffer(ct.string_at(sd, size.value))
    finally:
        _free(sd)


def _attributes():
    return _SecurityAttributes(ct.sizeof(_SecurityAttributes), ct.cast(_private_descriptor(), _POINTER), False)


def _sid(sid):
    string = _POINTER()
    _check(_sid_string(sid, ct.byref(string)))
    try:
        return ct.wstring_at(string)
    finally:
        _free(string)


@lru_cache(maxsize=1)
def _trusted_owners():
    # GetCurrentProcessToken() is the -4 pseudo-handle. TOKEN_USER starts with a pointer to the user's SID.
    size = wt.DWORD()
    _token_info(-4, 1, None, 0, ct.byref(size))
    if ct.get_last_error() != 122:  # ERROR_INSUFFICIENT_BUFFER
        raise ct.WinError(ct.get_last_error())
    token = ct.create_string_buffer(size.value)
    _check(_token_info(-4, 1, token, len(token), ct.byref(size)))
    return {_sid(_POINTER.from_buffer(token)), "S-1-5-18", "S-1-5-32-544"}  # user, SYSTEM, Administrators


def _check_access(handle, ancestor):
    """Require private state; allow shared ancestors only when other accounts cannot redirect the path."""
    owner, acl, descriptor = _POINTER(), _POINTER(), _POINTER()
    # SE_FILE_OBJECT, OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION
    err = _security_info(handle, 1, 5, ct.byref(owner), None, ct.byref(acl), None, ct.byref(descriptor))
    if err:
        raise ct.WinError(err)
    try:
        trusted = _trusted_owners()
        if ancestor:
            trusted = trusted | {_TRUSTED_INSTALLER}  # Windows owns system directories through this service.
        if not acl or not owner or _sid(owner) not in trusted:
            raise PermissionError("state has no private ACL or has an untrusted owner")
        allowed = trusted | {"S-1-3-0", "S-1-3-4"}  # CREATOR OWNER, OWNER RIGHTS
        # The ACL header's WORD AceCount is at byte 4; a basic ACCESS_ALLOWED_ACE's SID starts at byte 8.
        count = wt.WORD.from_address(acl.value + 4).value
        for i in range(count):
            ace = _POINTER()
            _check(_get_ace(acl, i, ct.byref(ace)))
            kind = ct.c_ubyte.from_address(ace.value).value
            if kind == 1:  # ACCESS_DENIED_ACE never grants access.
                continue
            if ancestor:
                flags = ct.c_ubyte.from_address(ace.value + 1).value
                mask = wt.DWORD.from_address(ace.value + 4).value
                if flags & 0x08 or (kind == 0 and not mask & _ANCESTOR_MUTATION):
                    continue  # INHERIT_ONLY or an ordinary grant without rights to redirect this directory.
            if kind != 0 or _sid(ace.value + 8) not in allowed:
                raise PermissionError("unsafe ancestor ACL" if ancestor else "state ACL grants access to other accounts")
    finally:
        _free(descriptor)


def _open(path, access, share, creation, *, folder, ancestor=False):
    # FILE_FLAG_OPEN_REPARSE_POINT opens the link itself; BACKUP_SEMANTICS is required for directories.
    flags = 0x00200000 | (0x02000000 if folder else 0)
    sa = _attributes() if creation != _OPEN_EXISTING else None
    handle = _create_file(str(path), access | _READ_ATTRIBUTES | _READ_CONTROL,
                          share, ct.byref(sa) if sa is not None else None, creation, flags, None)
    if handle == _INVALID_HANDLE:
        error = ct.WinError(ct.get_last_error())
        error.filename = str(path)
        raise error
    try:
        info = (wt.DWORD * 2)()  # FILE_ATTRIBUTE_TAG_INFO
        _check(_file_info(handle, 9, info, ct.sizeof(info)))
        if (_file_type(handle) != 1 or info[0] & stat.FILE_ATTRIBUTE_REPARSE_POINT
                or bool(info[0] & stat.FILE_ATTRIBUTE_DIRECTORY) != folder):
            raise OSError(errno.EINVAL, "refusing a reparse point or non-plain state path", str(path))
        _check_access(handle, ancestor)
        return handle
    except BaseException:
        _close(handle)
        raise


def reserved(name):
    if hasattr(os.path, "isreserved"):  # Python 3.13+; pathlib removed is_reserved in 3.15.
        return os.path.isreserved(name)
    return Path(name).is_reserved()


def _check_name(name):
    if (not name or Path(name).name != name or ":" in name or name.endswith((" ", "."))
            or reserved(name)):
        raise OSError(errno.EINVAL, "refusing an ambiguous Windows state path", name)


def _pin_directory(path, *, leaf):
    # Deny delete sharing to pin the name. MoveFileEx requires FILE_ADD_FILE on its destination
    # directory, so allow write sharing. The ACL check separately covers writes to reparse attributes.
    return _open(path, 0x20, _SHARE_READ | _SHARE_WRITE, _OPEN_EXISTING, folder=True, ancestor=not leaf)


@contextmanager
def directory(path, *, create=False):
    """Pin the checked directory chain until the caller finishes using the path."""
    path = Path(os.path.abspath(path))
    if path.drive.startswith(("\\\\?\\", "\\\\.\\")) or not path.name:
        raise OSError("refusing a device path or drive root as plugin state")
    current = Path(path.anchor)
    with ExitStack() as held:
        for part in (None, *path.parts[1:]):
            if part is not None:
                _check_name(part)
                current /= part
            leaf = current == path
            try:
                handle = _pin_directory(current, leaf=leaf)
            except FileNotFoundError:
                if not create:
                    raise
                # Only the plugin's own leaf gets a private ACL; the host owns its ancestors.
                sa = _attributes() if leaf else None
                if not _mkdir(str(current), ct.byref(sa) if sa is not None else None) and ct.get_last_error() != 183:
                    raise ct.WinError(ct.get_last_error())
                handle = _pin_directory(current, leaf=leaf)
            held.callback(_close, handle)
        yield path


def open_file(path, flags):
    """Open a regular private file, including checked ancestors and an atomic no-follow leaf open."""
    path = Path(path)
    _check_name(path.name)
    with directory(path.parent) as root:
        return _file_fd(root / path.name, flags)


def _file_fd(path, flags, *, share_delete=True, delete_access=False):
    access = 0x80000000  # GENERIC_READ
    if flags & os.O_RDWR:
        access |= 0x40000000
    elif flags & os.O_WRONLY:
        access = 0x40000000  # GENERIC_WRITE
    if delete_access:
        access |= 0x10000  # DELETE
    creation = _CREATE_NEW if flags & os.O_EXCL else _OPEN_ALWAYS if flags & os.O_CREAT else _OPEN_EXISTING
    share = _SHARE_READ | _SHARE_WRITE | (_SHARE_DELETE if share_delete else 0)
    handle = _open(path, access, share, creation, folder=False)
    try:
        fd = msvcrt.open_osfhandle(handle, flags & (os.O_APPEND | os.O_RDWR | os.O_WRONLY) | os.O_BINARY)
    except BaseException:
        _close(handle)
        raise
    try:
        info = os.fstat(fd)
        if delete_access and info.st_file_attributes & stat.FILE_ATTRIBUTE_READONLY:
            raise PermissionError(errno.EACCES, "refusing to rotate a read-only log", str(path))
        if info.st_nlink != 1:
            raise PermissionError(errno.EACCES, "refusing a state file with multiple hard links", str(path))
        return fd
    except BaseException:
        os.close(fd)  # open_osfhandle transferred ownership to the CRT descriptor.
        raise


def temporary(root, prefix):
    """Create an exclusive temporary file with the private ACL in an already pinned directory."""
    path = Path(root) / (prefix + secrets.token_hex(16))
    return _file_fd(path, os.O_RDWR | os.O_CREAT | os.O_EXCL), str(path)


def replace_private(source, target):
    """Publish within a pinned private directory, preserving any existing target that we cannot safely read."""
    _check_name(target.name)
    try:
        fd = _file_fd(target, os.O_RDONLY)
    except FileNotFoundError:
        pass
    else:
        os.close(fd)
    os.replace(source, target)


@contextmanager
def rotation_files(path, keep):
    """Reserve DELETE on the rotation sources before any backup is shifted."""
    with ExitStack() as held:
        for generation in range(keep + 1):
            current = path if generation == 0 else path.with_name(f"{path.name}.{generation}")
            try:
                fd = _file_fd(current, os.O_RDONLY, delete_access=True)
            except FileNotFoundError:
                continue
            if generation == keep:
                # The first rename must replace the oldest file. Windows can refuse an open destination
                # even when it shares deletion; failure at this first step has changed no generations.
                os.close(fd)
            else:
                held.callback(os.close, fd)
        yield


@contextmanager
def locked(root, name):
    """Block on a byte of a stable sidecar; the lock may extend past EOF on an empty new file."""
    lock_name = "." + name + ".lock"
    _check_name(lock_name)
    with directory(root, create=True) as root:
        fd = _file_fd(root / lock_name, os.O_RDWR | os.O_CREAT, share_delete=False)
        try:
            handle = msvcrt.get_osfhandle(fd)
            offset = _Overlapped()
            _check(_lock(handle, 2, 0, 1, 0, ct.byref(offset)))  # LOCKFILE_EXCLUSIVE_LOCK, synchronous handle
            try:
                yield
            finally:
                _check(_unlock(handle, 0, 1, 0, ct.byref(offset)))
        finally:
            os.close(fd)
