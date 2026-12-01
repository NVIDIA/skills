# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Static detector of ruled-out CPU libraries in a PreToolUse call (L5-T3, ADR 0005 condition 3).

The guard asks one question: does this tool call install, import or run one of the libraries the
skill pick ruled out?  The answer comes from the text of the call alone: no network, no subprocess,
no import of the detected library.

Public API:
  detect(tool, cwd, libraries, m=None) -> list[dict]
      tool        the canonical ``contract.Tool`` a host adapter built (issue D3); only ``kind`` and the
                  canonical fields are read: shell and process ``command`` and ``workdir``; write and
                  edit ``path`` and ``content``; patch ``patch`` (each file's added lines). Any other
                  kind gives [].
      cwd         the session working directory; the only directory a ``python FILE.py`` or
                  ``pip install -r FILE`` argument may be read from.
      libraries   the ruled-out ``cpu_library`` keys from the pick record (``highs``, ``pulp``, ...).
      m           an accelerator map dict (default: ``accel_map.load()``), used to map signals such as
                  ``highspy`` or ``sklearn`` to their row.
      Returns findings ``{"library": key, "kind": "install" | "import" | "run", "evidence": str}``,
      one per (library, kind), evidence at most EVIDENCE_MAX characters, never the whole file.
      Never raises: any internal error yields [] (fail open, hook-io.md rule 1).

Kinds:
  install  a package manager command or a dependency file names the library
           (pip, pip3, python -m pip, uv pip, uv add, conda, mamba, micromamba, poetry add, pipenv,
           pdm add; requirements*.txt, pyproject.toml, environment.yml, notebook ``%pip``/``!pip``).
  import   Python text that imports the library (``import x``, ``from x import y``,
           ``importlib.import_module("x")``, ``__import__("x")``, ``python -m x``), whether written
           with Write or Edit, passed to ``python -c``, fed through a heredoc or here-string, or
           stored in a notebook code cell.
  run      a shell command executes code that imports the library: ``python FILE.py`` where FILE resolves to a
           regular ``.py`` file inside ``cwd`` (realpath containment, so no ``..`` or symlink escape)
           and is at most FILE_CAP bytes; or the program name itself is a signal (``cbc model.lp``).

What is never a finding: comments, string literals that mention a name, ``pip uninstall``,
``pip show``, a signal as a substring of another name (``highspyx``, ``mypulp``), arguments of
programs the detector does not know (``grep highspy``, ``echo import highspy``).

Bounds: every pass is linear in the input.  Bash commands and file contents are cut at FILE_CAP
bytes, shell wrappers (``sudo``, ``bash -c``, ``uv run``) recurse at most MAX_DEPTH deep, and the
regex fallback runs per line.  Measured worst case on this Mac: a 256 KB Python file of import
statements through ``ast.parse`` plus ``ast.walk`` is well under 100 ms (see test_detect.py).

Standard library only.
"""

from __future__ import annotations

import ast
import json
import os
import re
import shlex
import stat
from pathlib import PurePosixPath

from compass import accel_map

__all__ = ["detect", "EVIDENCE_MAX", "FILE_CAP", "KINDS"]

EVIDENCE_MAX = 120
FILE_CAP = 256 * 1024
MAX_DEPTH = 3
KINDS = ("install", "import", "run")

_PYTHON_PROG = re.compile(r"^(?:python|pypy)\d?(?:\.\d+)?$")
_PIP_PROG = re.compile(r"^pip\d?(?:\.\d+)?$")
_CONDA_PROGS = {"conda", "mamba", "micromamba"}
_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_SEPARATOR = re.compile(r"^[;&|\n()]+$")
_REDIRECT = re.compile(r"^[<>&]+$|^\d*[<>]+&?\d*$")
_HEREDOC = re.compile(r"<<(-?)\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\2")
_REQ_NAME = re.compile(r"^\s*([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)")
_REQUIREMENTS_FILE = re.compile(r"^(?:requirements|constraints)[^/]*\.(?:txt|in)$", re.IGNORECASE)
_ENVIRONMENT_FILE = re.compile(r"^environment[^/]*\.ya?ml$", re.IGNORECASE)
_IMPORT_LINE = re.compile(r"^\s*(?:import\s+([A-Za-z_][\w.]*(?:\s*,\s*[A-Za-z_][\w.]*)*)|from\s+([A-Za-z_][\w.]*)\s+import\b)")
_QUOTED_IMPORT_LINE = re.compile(r"^\s*\"\s*(?:import\s+([A-Za-z_][\w.]*(?:\s*,\s*[A-Za-z_][\w.]*)*)|from\s+([A-Za-z_][\w.]*)\s+import\b)")
_YAML_ITEM = re.compile(r"^\s*-\s+([^#\s][^#]*?)\s*(?:#.*)?$")
_TOML_STRING = re.compile(r"""["']([^"'\n]{1,200})["']""")
_TOML_TABLE = re.compile(r"^\s*\[+\s*([^\]]+?)\s*\]+\s*(?:#.*)?$")
_TOML_KEY = re.compile(r"""^\s*["']?([A-Za-z0-9][A-Za-z0-9._-]*)["']?\s*=""")
_SKIP_SOURCE_PREFIX = ("http://", "https://", "git+", "file:", "ssh://", "./", "../", "/", "~")
_PIP_VALUE_OPTIONS = {
    "-r", "--requirement", "-c", "--constraint", "-e", "--editable", "-i", "--index-url",
    "--extra-index-url", "-f", "--find-links", "-t", "--target", "--prefix", "--root", "--platform",
    "--python-version", "--implementation", "--abi", "--src", "-b", "--build", "--cache-dir", "--log",
    "--proxy", "--retries", "--timeout", "--trusted-host", "--cert", "--client-cert", "--progress-bar",
    "--root-user-action", "--report", "--config-settings", "-C", "--upgrade-strategy", "--no-binary",
    "--only-binary", "--python", "-p", "--index", "--default-index", "--group", "--exclude-newer",
}
_CONDA_VALUE_OPTIONS = {"-n", "--name", "-p", "--prefix", "-c", "--channel", "--file", "--solver", "--repodata-fn"}
_PLAIN_WRAPPERS = {"sudo", "env", "nohup", "time", "exec", "command", "nice", "doas"}


# ----------------------------------------------------------------------------- public entry point


def detect(tool, cwd, libraries, m=None) -> list:
    try:
        return _detect(tool, cwd, libraries, m)
    except Exception:  # noqa: BLE001 - fail open by contract
        return []


def _detect(tool, cwd, libraries, m) -> list:
    if tool is None or not libraries:
        return []
    index = _SignalIndex(libraries, m)
    if not index.signals:
        return []
    sink = _Sink(index)
    kind = tool.kind
    if kind in ("shell", "process"):
        if isinstance(tool.command, str):
            _scan_bash(tool.command[:FILE_CAP], _sub_cwd_inside(tool.workdir, cwd), sink, depth=0)
    elif kind in ("write", "edit"):
        if isinstance(tool.path, str) and tool.path and isinstance(tool.content, str):
            _scan_file_text(PurePosixPath(tool.path).name, tool.content[:FILE_CAP], sink, origin="")
    elif kind == "patch":
        for path, added in patch_files(tool.patch):
            _scan_file_text(PurePosixPath(path).name, added[:FILE_CAP], sink, origin="")
    return sink.findings


_PATCH_FILE = re.compile(r"^\*\*\* (?:Add|Update) File: (.+?)\s*$")
_PATCH_MOVE = re.compile(r"^\*\*\* (?:Delete File|Move to|End Patch|Begin Patch)")
_DIFF_FILE = re.compile(r"^\+\+\+ (?:b/)?(.+?)\s*$")


def patch_files(patch) -> list:
    """``[(path, added_text)]`` from an apply_patch envelope (``*** Add File:`` / ``*** Update File:``) or a
    unified diff (``+++ b/path``); added text is the ``+`` lines without the marker. Bounded by FILE_CAP."""
    if not isinstance(patch, str) or not patch:
        return []
    files, path, lines = [], None, []

    def flush():
        if path is not None and lines:
            files.append((path, "\n".join(lines) + "\n"))

    for line in patch[:FILE_CAP].splitlines():
        header = _PATCH_FILE.match(line) or _DIFF_FILE.match(line)
        if header:
            flush()
            path, lines = header.group(1), []
        elif _PATCH_MOVE.match(line) or line.startswith("--- "):
            continue
        elif path is not None and line.startswith("+"):
            lines.append(line[1:])
    flush()
    return files


def patch_added_text(patch) -> str:
    """All added lines of a patch, for size evidence (``guard.size_evidence_bytes``)."""
    return "".join(text for _, text in patch_files(patch))


# ----------------------------------------------------------------------------- helpers


def _pep503(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


class _SignalIndex:
    """Lower-cased signal -> cpu_library key, restricted to the ruled-out libraries."""

    def __init__(self, libraries, m):
        wanted = {lib for lib in libraries if isinstance(lib, str) and lib}
        self.signals = {}
        self.packages = {}
        for row in accel_map.rows(m):
            key = row["cpu_library"]
            if key not in wanted:
                continue
            for signal in list(row["signals"]) + [key]:
                self.signals.setdefault(signal.lower(), key)
                self.packages.setdefault(_pep503(signal), key)
        for key in wanted:
            self.signals.setdefault(key.lower(), key)
            self.packages.setdefault(_pep503(key), key)

    def module(self, dotted: str):
        return self.signals.get(dotted.split(".", 1)[0].strip().lower())

    def package(self, requirement: str):
        """Library for a pip or conda requirement string, or None."""
        text = requirement.strip()
        if not text or text.startswith(_SKIP_SOURCE_PREFIX) or text.startswith("-"):
            return None
        if "::" in text:  # conda channel::package
            text = text.rsplit("::", 1)[1]
        match = _REQ_NAME.match(text)
        if not match:
            return None
        name = match.group(1)
        rest = text[match.end():].lstrip()
        if rest and rest[0] not in "[=<>!~;@ \t":
            return None  # "highspyx" style: the name continues with a character we do not know
        return self.packages.get(_pep503(name))


class _Sink:
    def __init__(self, index):
        self.index = index
        self.findings = []
        self._seen = set()

    def add(self, library, kind, evidence):
        if library is None or (library, kind) in self._seen:
            return
        self._seen.add((library, kind))
        self.findings.append({"library": library, "kind": kind, "evidence": _clip(evidence)})


def _clip(text: str) -> str:
    flat = " ".join(str(text).split())
    if len(flat) <= EVIDENCE_MAX:
        return flat
    return flat[: EVIDENCE_MAX - 3] + "..."


def _with_origin(origin: str, detail: str) -> str:
    return f"{origin}: {detail}" if origin else detail


# ----------------------------------------------------------------------------- Python text


def _scan_python(text: str, sink: _Sink, kind: str, origin: str) -> None:
    try:
        tree = ast.parse(text)
    except Exception:  # noqa: BLE001 - SyntaxError, RecursionError, MemoryError: regex fallback
        _scan_import_lines(text, sink, kind, origin)
        return
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                sink.add(sink.index.module(alias.name), kind, _with_origin(origin, f"import {alias.name}"))
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                sink.add(sink.index.module(node.module), kind, _with_origin(origin, f"from {node.module} import ..."))
        elif isinstance(node, ast.Call):
            name = _call_name(node.func)
            if name in ("importlib.import_module", "import_module", "__import__") and node.args:
                first = node.args[0]
                if isinstance(first, ast.Constant) and isinstance(first.value, str):
                    sink.add(sink.index.module(first.value), kind, _with_origin(origin, f'{name}("{first.value}")'))


def _call_name(func) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        return f"{func.value.id}.{func.attr}"
    return ""


def _scan_import_lines(text: str, sink: _Sink, kind: str, origin: str, quoted: bool = False) -> None:
    """Conservative line regex for fragments that do not parse (an Edit new_string).

    ``quoted`` also accepts a line that starts with a double quote, for a fragment of notebook JSON."""
    pattern = _QUOTED_IMPORT_LINE if quoted else _IMPORT_LINE
    for line in text.splitlines():
        match = pattern.match(line)
        if not match:
            continue
        if match.group(2):
            sink.add(sink.index.module(match.group(2)), kind, _with_origin(origin, line.strip()))
        else:
            for name in match.group(1).split(","):
                sink.add(sink.index.module(name), kind, _with_origin(origin, line.strip()))


# ----------------------------------------------------------------------------- dependency files


def _scan_file_text(basename: str, text: str, sink: _Sink, origin: str) -> None:
    lower = basename.lower()
    if lower.endswith((".py", ".pyw")):
        _scan_python(text, sink, "import", origin)
    elif lower.endswith(".ipynb"):
        _scan_notebook(text, sink, origin or basename)
    elif _REQUIREMENTS_FILE.match(lower):
        _scan_requirements(text, sink, origin or basename)
    elif lower == "pyproject.toml":
        _scan_pyproject(text, sink, origin or basename)
    elif _ENVIRONMENT_FILE.match(lower):
        _scan_environment_yaml(text, sink, origin or basename)


def _scan_notebook(text: str, sink: _Sink, origin: str) -> None:
    try:
        cells = json.loads(text).get("cells", [])
    except Exception:  # noqa: BLE001 - an Edit fragment of a notebook: fall back to import lines
        _scan_import_lines(text, sink, "import", origin, quoted=True)
        return
    for cell in cells:
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        if isinstance(source, list):
            source = "".join(s for s in source if isinstance(s, str))
        if not isinstance(source, str):
            continue
        code_lines = []
        for line in source.splitlines():
            stripped = line.lstrip()
            if stripped.startswith(("%", "!")):
                _scan_bash(stripped.lstrip("%!"), None, sink, depth=1)
            else:
                code_lines.append(line)
        _scan_python("\n".join(code_lines), sink, "import", origin)


def _scan_requirements(text: str, sink: _Sink, origin: str) -> None:
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        sink.add(sink.index.package(line), "install", _with_origin(origin, line))


def _scan_pyproject(text: str, sink: _Sink, origin: str) -> None:
    try:
        import tomllib  # Python 3.11+

        data = tomllib.loads(text)
    except Exception:  # noqa: BLE001 - no tomllib (Python 3.10 or older), or an Edit fragment
        _scan_pyproject_lines(text, sink, origin)
        return
    requirements = []
    project = data.get("project", {}) if isinstance(data, dict) else {}
    requirements += _str_items(project.get("dependencies"))
    for group in _dict_values(project.get("optional-dependencies")):
        requirements += _str_items(group)
    for group in _dict_values(data.get("dependency-groups")):
        requirements += _str_items(group)
    build = data.get("build-system")
    if isinstance(build, dict):
        requirements += _str_items(build.get("requires"))
    tool = data.get("tool") if isinstance(data.get("tool"), dict) else {}
    poetry = tool.get("poetry") if isinstance(tool.get("poetry"), dict) else {}
    for section in ("dependencies", "dev-dependencies"):
        requirements += list(poetry.get(section, {}).keys()) if isinstance(poetry.get(section), dict) else []
    for group in _dict_values(poetry.get("group")):
        if isinstance(group, dict) and isinstance(group.get("dependencies"), dict):
            requirements += list(group["dependencies"].keys())
    for requirement in requirements:
        sink.add(sink.index.package(requirement), "install", _with_origin(origin, requirement))


def _scan_pyproject_lines(text: str, sink: _Sink, origin: str) -> None:
    """Line fallback: quoted requirement strings (PEP 621 lists, fragments) plus the keys of
    Poetry dependency tables (`[tool.poetry.dependencies]`, `[tool.poetry.group.<g>.dependencies]`),
    whose names are bare keys rather than quoted strings."""
    table = ""
    for line in text.splitlines():
        header = _TOML_TABLE.match(line)
        if header:
            table = header.group(1).replace('"', "").replace("'", "")
            continue
        if table.startswith("tool.poetry") and table.endswith("dependencies"):
            key = _TOML_KEY.match(line)
            if key:
                sink.add(sink.index.package(key.group(1)), "install", _with_origin(origin, key.group(1)))
                continue
        for match in _TOML_STRING.finditer(line):
            candidate = match.group(1)
            if " " in candidate.strip():
                continue
            sink.add(sink.index.package(candidate), "install", _with_origin(origin, candidate))


def _str_items(value) -> list:
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


def _dict_values(value) -> list:
    return list(value.values()) if isinstance(value, dict) else []


def _scan_environment_yaml(text: str, sink: _Sink, origin: str) -> None:
    for line in text.splitlines():
        match = _YAML_ITEM.match(line)
        if not match:
            continue
        item = match.group(1).strip().strip("\"'")
        if item.endswith(":"):
            continue  # "- pip:" opens the pip sub-list
        sink.add(sink.index.package(item), "install", _with_origin(origin, item))


# ----------------------------------------------------------------------------- Bash


def _scan_bash(command: str, cwd, sink: _Sink, depth: int) -> None:
    if depth > MAX_DEPTH or not command.strip():
        return
    command, heredocs = _extract_heredocs(command)
    try:
        tokens = _tokenize(command)
    except ValueError:
        _scan_bash_fallback(command, sink)
        return
    for segment in _segments(tokens, heredocs):
        _scan_segment(segment["argv"], segment["stdin"], segment["targets"], cwd, sink, depth)


def _extract_heredocs(command: str):
    """Cut heredoc bodies out of the command text; return (text without bodies, bodies in order)."""
    bodies = []
    out = []
    lines = command.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        i += 1
        for match in _HEREDOC.finditer(line):
            strip_tabs, _quote, delimiter = match.groups()
            body = []
            while i < len(lines):
                candidate = lines[i]
                i += 1
                if (candidate.lstrip("\t") if strip_tabs else candidate) == delimiter:
                    break
                body.append(candidate)
            bodies.append("\n".join(body))
    return "\n".join(out), bodies


def _tokenize(command: str) -> list:
    lex = shlex.shlex(command, posix=True, punctuation_chars="();<>|&\n")
    lex.whitespace = " \t\r"
    lex.whitespace_split = True
    lex.commenters = ""
    return list(lex)


def _segments(tokens: list, heredocs: list) -> list:
    segments = []
    current = {"argv": [], "stdin": [], "targets": []}
    heredoc_iter = iter(heredocs)
    i = 0
    while i < len(tokens):
        token = tokens[i]
        i += 1
        if _SEPARATOR.match(token):
            if current["argv"]:
                segments.append(current)
            current = {"argv": [], "stdin": [], "targets": []}
        elif token == "<<<":
            if i < len(tokens):
                current["stdin"].append(tokens[i])
                i += 1
        elif token in ("<<", "<<-"):
            i += 1  # the delimiter word
            body = next(heredoc_iter, None)
            if body is not None:
                current["stdin"].append(body)
        elif _REDIRECT.match(token):
            if i < len(tokens):
                if ">" in token:
                    current["targets"].append(tokens[i])
                i += 1
        else:
            current["argv"].append(token)
    if current["argv"]:
        segments.append(current)
    return segments


def _scan_segment(argv: list, stdin: list, targets: list, cwd, sink: _Sink, depth: int) -> None:
    argv = _strip_wrappers(argv)
    if not argv:
        return
    prog = PurePosixPath(argv[0]).name
    rest = argv[1:]
    if prog in ("bash", "sh", "zsh", "dash"):
        for j, token in enumerate(rest):
            if token in ("-c", "-lc", "-ec", "-cl") and j + 1 < len(rest):
                _scan_bash(rest[j + 1], cwd, sink, depth + 1)
                return
        return
    if prog == "uv":
        _scan_uv(rest, stdin, cwd, sink, depth)
    elif prog in ("poetry", "pipenv", "pdm"):
        if rest and rest[0] == "run":
            _scan_segment(rest[1:], stdin, targets, cwd, sink, depth + 1)
        elif rest and rest[0] in ("add", "install"):
            _scan_install_args(rest[1:], _PIP_VALUE_OPTIONS, f"{prog} {rest[0]}", cwd, sink)
    elif prog in _CONDA_PROGS:
        if rest and rest[0] == "run":
            _scan_segment(_drop_valued_options(rest[1:], _CONDA_VALUE_OPTIONS), stdin, targets, cwd, sink, depth + 1)
        elif rest and rest[0] in ("install", "create"):
            _scan_install_args(rest[1:], _CONDA_VALUE_OPTIONS, f"{prog} {rest[0]}", None, sink)
    elif _PIP_PROG.match(prog):
        _scan_pip(rest, cwd, sink)
    elif _PYTHON_PROG.match(prog):
        _scan_python_argv(rest, stdin, cwd, sink)
    elif prog in ("cat", "tee") and stdin:
        for target in targets + [t for t in rest if not t.startswith("-")]:
            for body in stdin:
                _scan_file_text(PurePosixPath(target).name, body, sink, origin=f"heredoc > {PurePosixPath(target).name}")
    else:
        sink.add(sink.index.signals.get(prog.lower()), "run", " ".join(argv))


def _strip_wrappers(argv: list) -> list:
    argv = list(argv)
    while argv:
        head = PurePosixPath(argv[0]).name
        if _ASSIGNMENT.match(argv[0]):
            argv.pop(0)
        elif head in _PLAIN_WRAPPERS:
            argv.pop(0)
            while argv and argv[0].startswith("-"):
                flag = argv.pop(0)
                if head == "sudo" and flag in ("-u", "-g", "-C", "-D", "-h", "-p", "-r", "-t", "-T", "-U") and argv:
                    argv.pop(0)
                if head == "nice" and flag == "-n" and argv:
                    argv.pop(0)
        elif head == "timeout":
            argv.pop(0)
            while argv and argv[0].startswith("-"):
                flag = argv.pop(0)
                if flag in ("-s", "--signal", "-k", "--kill-after") and argv:
                    argv.pop(0)
            if argv:
                argv.pop(0)  # the duration
        else:
            break
    return argv


def _drop_valued_options(argv: list, valued: set) -> list:
    i = 0
    while i < len(argv):
        token = argv[i]
        if token in valued:
            i += 2
        elif token.startswith("-"):
            i += 1
        else:
            return argv[i:]
    return []


def _scan_uv(rest: list, stdin: list, cwd, sink: _Sink, depth: int) -> None:
    if not rest:
        return
    if rest[0] == "pip" and len(rest) > 1 and rest[1] == "install":
        _scan_install_args(rest[2:], _PIP_VALUE_OPTIONS, "uv pip install", cwd, sink)
    elif rest[0] == "add":
        _scan_install_args(rest[1:], _PIP_VALUE_OPTIONS, "uv add", cwd, sink)
    elif rest[0] == "run":
        args = _drop_valued_options(rest[1:], {"--python", "-p", "--with", "-w", "--project", "--directory", "--package", "--group", "--env-file"})
        if args and args[0].endswith(".py"):
            args = ["python"] + args
        _scan_segment(args, stdin, [], cwd, sink, depth + 1)


def _scan_pip(rest: list, cwd, sink: _Sink) -> None:
    for j, token in enumerate(rest):
        if token.startswith("-"):
            continue
        if token == "install":
            _scan_install_args(rest[j + 1:], _PIP_VALUE_OPTIONS, "pip install", cwd, sink)
        return  # uninstall, show, download, list, ... are not installs


def _scan_install_args(args: list, valued: set, label: str, cwd, sink: _Sink) -> None:
    i = 0
    while i < len(args):
        token = args[i]
        i += 1
        if token in ("-r", "--requirement") and i < len(args):
            path = args[i]
            i += 1
            text = _read_contained(path, cwd, _REQUIREMENTS_FILE)
            if text is not None:
                _scan_requirements(text, sink, f"{label} -r {PurePosixPath(path).name}")
        elif token in valued:
            i += 1
        elif token.startswith("-"):
            continue
        else:
            sink.add(sink.index.package(token), "install", f"{label} {token}")


def _scan_python_argv(rest: list, stdin: list, cwd, sink: _Sink) -> None:
    i = 0
    while i < len(rest):
        token = rest[i]
        i += 1
        if token == "-":
            for body in stdin:
                _scan_python(body, sink, "import", "python -")
            return
        if token.startswith("-") and len(token) > 1:
            flags = token[1:]
            if flags.startswith("-"):
                continue  # --long options
            for pos, char in enumerate(flags):
                if char in "cm":
                    value = flags[pos + 1:] or (rest[i] if i < len(rest) else None)
                    if value is None:
                        return
                    if not flags[pos + 1:]:
                        i += 1
                    if char == "c":
                        _scan_python(value, sink, "import", "python -c")
                    elif value == "pip":
                        _scan_pip(rest[i:], cwd, sink)
                    else:
                        sink.add(sink.index.module(value), "import", f"python -m {value}")
                    return
                if char in "XW":
                    if not flags[pos + 1:]:
                        i += 1
                    break
            continue
        if token.lower().endswith(".py"):
            text = _read_contained(token, cwd, re.compile(r"\.py$", re.IGNORECASE))
            if text is not None:
                _scan_python(text, sink, "run", f"python {PurePosixPath(token).name}")
        elif stdin:
            for body in stdin:
                _scan_python(body, sink, "import", "python -")
        return
    for body in stdin:  # bare `python <<EOF`
        _scan_python(body, sink, "import", "python -")


def _scan_bash_fallback(command: str, sink: _Sink) -> None:
    """Unbalanced quotes: still catch plain install commands, nothing else."""
    for match in re.finditer(r"(?:pip\d?|uv pip|conda|mamba|poetry|uv)\s+(?:install|add)\s+([^\n;&|]*)", command):
        for token in match.group(1).split():
            if not token.startswith("-"):
                sink.add(sink.index.package(token), "install", match.group(0))


# ----------------------------------------------------------------------------- bounded file read


def _sub_cwd_inside(workdir, cwd):
    """Return ``(sub_cwd, cwd)`` when ``workdir`` names a subdirectory inside ``cwd``, else ``cwd``."""
    if not isinstance(cwd, str) or not cwd:
        return cwd
    raw = workdir
    if not isinstance(raw, str) or not raw:
        return cwd
    try:
        root = os.path.realpath(cwd)
        sub = os.path.realpath(raw if os.path.isabs(raw) else os.path.join(root, os.path.expanduser(raw)))
        if os.path.commonpath([sub, root]) == root and os.path.isdir(sub):
            return (sub, root)
    except (OSError, ValueError):
        pass
    return cwd


def _read_contained(path: str, cwd, name_pattern):
    """Text of ``path`` if it resolves inside ``cwd``, is a regular file matching ``name_pattern``
    and is at most FILE_CAP bytes; otherwise None.  Symlinks are resolved before the containment
    check, so a link that points outside ``cwd`` is refused."""
    if isinstance(cwd, tuple):
        base_cwd, bound_cwd = cwd
    else:
        base_cwd = bound_cwd = cwd
    if not isinstance(bound_cwd, str) or not bound_cwd or not isinstance(path, str) or not path:
        return None
    if not name_pattern.search(PurePosixPath(path).name):
        return None
    try:
        root = os.path.realpath(bound_cwd)
        start = os.path.realpath(base_cwd) if isinstance(base_cwd, str) and base_cwd else root
        real = os.path.realpath(os.path.join(start, os.path.expanduser(path)))
        if real == root or os.path.commonpath([real, root]) != root:
            return None
        info = os.stat(real)
        if not stat.S_ISREG(info.st_mode) or info.st_size > FILE_CAP:
            return None
        with open(real, "rb") as stream:
            data = stream.read(FILE_CAP + 1)
        if len(data) > FILE_CAP:
            return None
        return data.decode("utf-8", errors="replace")
    except (OSError, ValueError):
        return None
