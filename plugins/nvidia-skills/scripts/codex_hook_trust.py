#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""List, apply or remove Codex hook trust for a plugin.

Codex skips a plugin hook silently in non-interactive `codex exec` runs until the hook is trusted.
This helper reads the plugin's hooks from the Codex app-server (`hooks/list`, no model request, no key needed)
and records their trust in `$CODEX_HOME/config.toml` (default `~/.codex/config.toml`).
Trust is stored as one table per hook:
    [hooks.state."<hook key>"]
    trusted_hash = "<first half of currentHash>"
    trusted_content_hash = "<second half of currentHash>"
Any edit to a hook's config or script changes its hash, so run `apply` again after upgrading the plugin.

Usage:
    codex_hook_trust.py list   --codex BIN --cwd DIR [--plugin ID]   print the hooks as JSON
    codex_hook_trust.py toml   --codex BIN --cwd DIR --plugin ID     print the trust tables without writing
    codex_hook_trust.py apply  --codex BIN --cwd DIR --plugin ID     write the trust tables into config.toml
    codex_hook_trust.py remove --plugin ID                           delete the plugin's trust tables
`--cwd` defaults to the current directory.
`remove` needs no Codex binary; run it before `codex plugin remove`, which leaves these tables behind.
`apply` is safe to repeat: it first removes the plugin's existing tables, then writes one fresh table per hook.
Do not append `toml` output by hand twice, because duplicate tables stop Codex from loading config.toml.
On failure the helper rolls back its own write, preserving any concurrent user edit.
Exit codes: 0 ok, 1 no hook of the plugin was listed, 2 the app-server failed or config.toml could not be written.
Standard library only.
"""
import argparse
import json
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

TIMEOUT_S = 30


def _rpc(codex, cwd, method, params, timeout=TIMEOUT_S, env=None):
    """Start `codex app-server`, initialize, send one request and return its result (raises on error)."""
    proc = subprocess.Popen([codex, "app-server"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, encoding="utf-8", cwd=cwd, env=env)
    responses = queue.Queue()

    def read_responses():
        try:
            for line in proc.stdout:
                responses.put(line)
        finally:
            responses.put(None)

    # Windows select() accepts sockets only. A reader thread also drains already-buffered
    # JSON lines on POSIX, including notifications followed immediately by our response.
    reader = threading.Thread(target=read_responses, daemon=True)
    reader.start()
    try:
        def send(obj):
            proc.stdin.write(json.dumps(obj) + "\n")
            proc.stdin.flush()

        def recv(rid):
            end = time.monotonic() + timeout
            while True:
                try:
                    line = responses.get(timeout=max(0, end - time.monotonic()))
                except queue.Empty:
                    break
                if line is None or time.monotonic() > end:
                    break
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if msg.get("id") == rid:
                    if "error" in msg:
                        raise RuntimeError("app-server %s error: %s" % (method, json.dumps(msg["error"])[:300]))
                    return msg.get("result")
            raise TimeoutError("app-server gave no answer to %s within %ss" % (method, timeout))

        send({"method": "initialize", "id": 0, "params": {"clientInfo": {"name": "sc-harness", "version": "1"},
                                                          "capabilities": {"experimentalApi": True}}})
        recv(0)
        send({"method": "initialized"})
        send({"method": method, "id": 1, "params": params})
        return recv(1)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        reader.join(timeout=1)
        proc.stdin.close()
        proc.stdout.close()


def list_hooks(codex, cwd, plugin=None, env=None):
    """Every hook `hooks/list` reports for cwd (only plugin `plugin` when given), as compact dicts.

    env replaces the process environment (it must carry CODEX_HOME); None inherits it."""
    result = _rpc(codex, cwd, "hooks/list", {"cwds": [cwd]}, env=env)
    out = []
    for entry in (result or {}).get("data", []):
        for h in entry.get("hooks", []):
            if plugin and h.get("pluginId") != plugin:
                continue
            out.append({k: h.get(k) for k in ("key", "eventName", "matcher", "command", "timeoutSec", "source",
                                               "pluginId", "enabled", "currentHash", "trustStatus")})
    return out


def trust_toml(hooks):
    """[hooks.state."<key>"] blocks pinning each hook's current hash; refuses a malformed hash."""
    blocks = []
    for h in sorted(hooks, key=lambda h: h["key"]):
        # Codex 0.166.0 reports "<hash>/<content hash>"; 0.162.1 reports a single "<hash>" and reads only trusted_hash.
        parts = (h.get("currentHash") or "").split("/")
        if len(parts) not in (1, 2) or not all(re.fullmatch(r"sha256:[0-9a-fA-F]{64}", p) for p in parts):
            raise ValueError("unexpected currentHash for %s: %r" % (h.get("key"), h.get("currentHash")))
        if '"' in h["key"] or "\\" in h["key"] or "\n" in h["key"]:
            raise ValueError("hook key needs TOML escaping: %r" % h["key"])
        block = '[hooks.state."%s"]\ntrusted_hash = "%s"\n' % (h["key"], parts[0])
        if len(parts) == 2:
            block += 'trusted_content_hash = "%s"\n' % parts[1]
        blocks.append(block)
    return "\n".join(blocks)


def strip_plugin_trust(text, plugin):
    """config.toml text without the [hooks.state."<plugin>:..."] tables; returns (text, number removed).

    A table runs from its header line to the next table header ("[" at the start of a line) or the end of the file.
    Only headers that name this plugin's hook keys are removed; everything else is kept byte for byte."""
    prefix = '[hooks.state."%s:' % plugin
    out, removed, skipping = [], 0, False
    for line in text.splitlines(keepends=True):
        stripped = line.lstrip()
        if stripped.startswith("["):
            skipping = stripped.startswith(prefix)
            removed += skipping
        if not skipping:
            out.append(line)
    return "".join(out), removed


def _hook_identities(hooks, plugin):
    identities = {}
    for hook in hooks:
        key = hook["key"]
        if hook["pluginId"] != plugin or not isinstance(key, str) or not key.startswith(plugin + ":"):
            raise ValueError("hook is outside the selected plugin: %r" % key)
        if key in identities or not isinstance(hook["command"], str) or not hook["command"]:
            raise ValueError("duplicate hook key or missing command: %r" % key)
        identities[key] = (hook["command"], hook["currentHash"])
    return identities


def apply_trust(codex, cwd, plugin, config_path, env=None, *, reviewed_hooks=None):
    """Persist only the reviewed hook identities and verify them against the app-server."""
    def read_config():
        try:
            return config_path.read_bytes()
        except FileNotFoundError:
            return None

    original = current = read_config()
    stripped, removed = strip_plugin_trust((original or b"").decode("utf-8"), plugin)

    def replace(contents):
        nonlocal current
        if read_config() != current:
            raise RuntimeError("config.toml changed during hook review; rerun the doctor")
        _write_atomic(config_path, contents)
        current = contents

    try:
        # The standalone repair command can also clean duplicate old trust tables
        # before the app-server reads them. The doctor's preview already loaded the config.
        if reviewed_hooks is None and removed:
            replace(stripped.encode("utf-8"))
        hooks = list_hooks(codex, cwd, plugin, env=env)
        if not hooks:
            raise LookupError("no hook listed for plugin %s" % plugin)
        approved = reviewed_hooks if reviewed_hooks is not None else hooks
        identities = _hook_identities(approved, plugin)
        if _hook_identities(hooks, plugin) != identities:
            raise RuntimeError("hooks changed after review; review them again")
        block = trust_toml(approved)
        newline = "\r\n" if b"\r\n" in (original or b"") else "\n"
        body = stripped.rstrip("\r\n")
        replace(((body + newline * 2 if body else "") + block.replace("\n", newline)).encode("utf-8"))
        verified = list_hooks(codex, cwd, plugin, env=env)
        if (_hook_identities(verified, plugin) != identities
                or any(h["trustStatus"] != "trusted" for h in verified)):
            raise RuntimeError("reviewed hooks changed or were not trusted after apply")
    except BaseException:
        if current != original and read_config() == current:
            if original is None:
                config_path.unlink(missing_ok=True)
            else:
                _write_atomic(config_path, original)
        raise
    return {"config": str(config_path), "tables_removed": removed, "tables_written": len(approved),
            "trusted": len(verified)}


def remove_trust(plugin, config_path):
    """Delete every [hooks.state."<plugin>:..."] table from config_path; returns a summary dict."""
    original = config_path.read_text() if config_path.exists() else ""
    stripped, removed = strip_plugin_trust(original, plugin)
    if removed:
        _write_atomic(config_path, (stripped.rstrip("\n") + "\n" if stripped.strip() else "").encode("utf-8"))
    return {"config": str(config_path), "tables_removed": removed}


def _write_atomic(path, contents):
    path = path.resolve()  # write through a symlinked config.toml (dotfiles setups) instead of replacing the link
    path.parent.mkdir(parents=True, exist_ok=True)
    # config.toml can hold credentials, so the temp copy is created private (0600) and only then given the
    # original file's mode; a new config.toml stays 0600.
    mode = path.stat().st_mode & 0o777 if path.exists() else 0o600
    fd, tmp = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp-hook-trust", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(contents)
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=("list", "toml", "apply", "remove"))
    ap.add_argument("--codex", default="codex")
    ap.add_argument("--cwd", default=".")
    ap.add_argument("--plugin", default=None)
    a = ap.parse_args(argv)
    if not os.environ.get("CODEX_HOME"):
        os.environ["CODEX_HOME"] = os.path.expanduser("~/.codex")  # Codex's own default
    if a.mode in ("apply", "remove") and not a.plugin:
        print("codex_hook_trust: %s needs --plugin" % a.mode, file=sys.stderr)
        return 1
    if a.mode == "remove":
        try:
            summary = remove_trust(a.plugin, Path(os.environ["CODEX_HOME"]) / "config.toml")
        except (OSError, ValueError) as exc:  # ValueError covers a config.toml that is not UTF-8
            print("codex_hook_trust: %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
            return 2
        print(json.dumps(summary))
        return 0
    if a.mode == "apply":
        try:
            summary = apply_trust(a.codex, a.cwd, a.plugin, Path(os.environ["CODEX_HOME"]) / "config.toml")
        except LookupError as exc:
            print("codex_hook_trust: %s" % exc, file=sys.stderr)
            return 1
        except Exception as exc:  # noqa: BLE001
            print("codex_hook_trust: %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
            return 2
        print(json.dumps(summary))
        return 0
    try:
        hooks = list_hooks(a.codex, a.cwd, a.plugin)
    except Exception as exc:  # noqa: BLE001
        print("codex_hook_trust: %s: %s" % (type(exc).__name__, exc), file=sys.stderr)
        return 2
    if a.mode == "list":
        print(json.dumps({"hooks": hooks}))
        return 0 if hooks or not a.plugin else 1
    if not a.plugin or not hooks:
        print("codex_hook_trust: no hook listed for plugin %s" % a.plugin, file=sys.stderr)
        return 1
    sys.stdout.write(trust_toml(hooks))
    return 0


if __name__ == "__main__":
    sys.exit(main())
