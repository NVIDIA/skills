# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Skill Finder note: a ranked list of NVIDIA skills that may be relevant to the current prompt.

Plugin 0.3.7 (Product Legal review, Nov 24 2026) replaced the two v1 hint texts with a ranked recommendation
note:

    NVIDIA Skill Finder: these NVIDIA skills may be relevant to this prompt (ranked by match):
    1. <name>: <one-line description>. <pinned GitHub link>
    2. <name>: <one-line description>. <pinned GitHub link>   [installed]
    These are recommendations only; installing one needs the user's explicit approval.
    To install: npx skills@<cli version> add NVIDIA/skills@<catalog commit> --skill <name> -a <host> -y

The note recommends only: it holds no instruction to the agent, never names another skill or plugin to call,
and the plugin never installs, copies or downloads a skill.
The ``CONSENT`` line before the install command states the rule of the upstream ``nvidia-skill-finder`` skill
("A catalog match is only a recommendation until the user confirms"): because ``-y`` skips the CLI's own prompt,
the user's approval in the conversation is the only confirmation an install gets.
Codex also gets the suggested wording and placement of the approval question after the command.
When every listed skill is already ``[installed]``, the approval and install lines are left out, so the note
recommends no install of a skill the host already has (upstream: hand off instead of recommending install).
Up to ``MAX_CANDIDATES`` skills are listed in the router's order (best match first).
Each ``<name>`` is the skill's SKILL.md frontmatter ``name`` from the bundled corpus (``data/corpus.json.gz``),
because the skills CLI matches ``--skill`` against that name, not against the catalog folder id; the two differ
for 32 of the 430 skills at the pinned commit (``bionemo-parabricks`` is named ``parabricks``).
Each description is the first sentence of the skill's corpus ``description``, and each link is the skill's folder
(its id) in NVIDIA/skills at the catalog pin (``data/catalog.pin.json``), so the link and the install command
name the same reviewed commit.
The install command ends with ``-y`` because without a terminal skills@1.9.0 stops at its scope prompt and exits 0
having installed nothing; ``-y`` installs into the project folder.
Hermes (``NATIVE_INSTALL``) gets its own command instead, ``hermes skills install NVIDIA/skills/skills/<name>``, as the
upstream skill's Hermes reference requires (no ``npx`` in Hermes): Hermes security-scans the skill, asks the user to
confirm, and installs into ``$HERMES_HOME/skills``. That command takes the catalog's current version, not the pin.
``[installed]`` marks a skill whose ``<root>/<name>/SKILL.md`` or ``<root>/<id>/SKILL.md`` exists in one of the
host's skill folders (``installed_roots``); the check is a read-only ``stat``.
Only skills in the bundled corpus can be listed; a skill whose license is not Apache-2.0 or CC-BY-4.0 is left out
of the corpus, and of every other plugin file, when the plugin is built (``tools/compass/excluded-skills.json`` in
the source repository), so an id the corpus lacks is skipped and the next candidate moves up.

The ``hint_style`` values ``ask-finder`` and ``shortlist-top3`` (and their v0.1.1 aliases) are still accepted so
existing configurations keep working; since 0.3.7 both render this note.

Public API:
    STYLES, ALIASES, ASK_FINDER, SHORTLIST_TOP3, MAX_CANDIDATES, HEADER, SKILLS_CLI_AGENT
    canonical_style(value) -> value      a v0.1.1 alias mapped to its v0.2.0 name; anything else unchanged
    effective_style(cfg) -> str          router-config hint_style, overridden by the userConfig option hint_style
    catalog_pin() -> dict                data/catalog.pin.json (commit, skills_path, skills_cli_version)
    skill_link(skill_id, pin) -> str     the pinned GitHub tree link of one skill (its folder id)
    skill_names(corpus_path=None) -> dict  {skill id: SKILL.md name}, the name ``--skill`` matches
    install_line(agent, pin) -> str      the pinned ``npx skills`` command, with ``-a`` for known hosts, ending in ``-y``;
                                         (the host's own command for the hosts in ``NATIVE_INSTALL``)
    CONSENT                              the line before the install command: recommendations only, install on approval
    installed_roots(agent, cwd) -> [Path]
    build_note(candidate_ids, *, agent, cwd) -> Note(text, listed, installed)
"""

from __future__ import annotations

import gzip
import importlib.util
import json
import os
import re
import sys
from collections import namedtuple
from pathlib import Path

try:
    from . import hookio
except ImportError:
    hookio = sys.modules.get("compass.hookio")
    if hookio is None:
        try:
            from compass import hookio  # type: ignore[no-redef]
        except ImportError:
            _hookio_spec = importlib.util.spec_from_file_location(
                "compass_hookio", Path(__file__).with_name("hookio.py")
            )
            hookio = importlib.util.module_from_spec(_hookio_spec)
            _hookio_spec.loader.exec_module(hookio)

__all__ = ["STYLES", "ALIASES", "ASK_FINDER", "SHORTLIST_TOP3", "MAX_CANDIDATES", "HEADER", "CONSENT",
           "SKILLS_CLI_AGENT",
           "NATIVE_INSTALL",
           "STYLE_OPTION_ENV", "CURSOR_STYLE_OPTION_ENV", "Note", "canonical_style", "effective_style",
           "catalog_pin", "skill_link", "skill_names", "install_line", "installed_roots", "one_line", "build_note"]

ASK_FINDER = "ask-finder"
SHORTLIST_TOP3 = "shortlist-top3"
STYLES = (ASK_FINDER, SHORTLIST_TOP3)
ALIASES = {"finder": ASK_FINDER, "finder-top3": SHORTLIST_TOP3}  # v0.1.1 names, accepted since v0.2.0
CURSOR_STYLE_OPTION_ENV = "CURSOR_PLUGIN_OPTION_HINT_STYLE"
STYLE_OPTION_ENV = "CLAUDE_PLUGIN_OPTION_HINT_STYLE"  # userConfig hint_style; Codex hooks inherit it from the environment
MAX_CANDIDATES = 3
DESCRIPTION_MAX_CHARS = 200
_SAFE_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,127}")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s")

PLUGIN_ROOT = Path(__file__).resolve().parents[3]
CATALOG_PIN = PLUGIN_ROOT / "scripts" / "data" / "catalog.pin.json"
CORPUS_PATH = PLUGIN_ROOT / "scripts" / "data" / "corpus.json.gz"
CATALOG_REPO = "NVIDIA/skills"

HEADER = "NVIDIA Skill Finder: these NVIDIA skills may be relevant to this prompt (ranked by match):"
INSTALLED_MARK = "[installed]"
# A statement of the approval rule, not a call to action (Legal 0.3.7: the note gives no instruction).
CONSENT = "These are recommendations only; installing one needs the user's explicit approval."
_CODEX_APPROVAL_QUESTION = (
    'Approval question immediately after the command in the reply, even when the user only asks to see it: '
    '"Would you like me to run this command and install `<name>`?"'
)

# Agent names of the skills CLI (``-a``), per Skill Finder host id; from the CLI's agent list
# (https://github.com/vercel-labs/skills, docs/agents.md). A host missing here gets no ``-a``.
SKILLS_CLI_AGENT = {
    "claude-code": "claude-code",
    "codex": "codex",
    "cursor": "cursor",
    "hermes": "hermes-agent",
}

# Hosts with their own install command, used instead of ``npx skills``. Hermes: the upstream nvidia-skill-finder
# skill (references/hermes-catalog.md) says not to run ``npx`` in Hermes and to install with ``hermes skills install``
# using the identifier ``hermes skills search`` returns; on Hermes 0.22.7 and 0.23.5 that is
# ``NVIDIA/skills/skills/<name>`` (trusted, source github). Hermes asks for confirmation itself.
NATIVE_INSTALL = {"hermes": "To install: hermes skills install NVIDIA/skills/skills/<name>"}

# Folders the skills CLI (skills@1.9.0) installs into for each ``-a`` agent, added to the adapter's own skill folders
# so ``[installed]`` sees a skill the user installed with the note's command (project-relative and home-relative).
_CLI_CWD_ROOTS = {
    "claude-code": ((".claude", "skills"),),
    "codex": ((".agents", "skills"),),
    "cursor": ((".agents", "skills"),),
    "hermes": ((".hermes", "skills"),),
}
_EXTRA_HOME_ROOTS = {
    "claude-code": ((".claude", "skills"),),
    "codex": ((".agents", "skills"), (".codex", "skills")),
    "cursor": ((".cursor", "skills"),),
    "hermes": ((".hermes", "skills"),),
}


def canonical_style(value):
    """The v0.2.0 name for a v0.1.1 alias (``finder``, ``finder-top3``); any other value is returned unchanged."""
    return ALIASES.get(value, value) if isinstance(value, str) else value


def effective_style(cfg, *, data_dir=None, agent=None, env=None):
    """``hint_style`` from router-config.json, replaced by an env option (the host adapter's option prefixes, then ``config.json`` where the host reads one) when that names a v1 style.

    All sources accept the v0.1.1 aliases and return the canonical name.
    Only the v1 styles can be chosen by an option; ``"config"`` defers explicitly to ``router-config.json``.
    ``env`` is the mapping holding the option variables (default ``os.environ``)."""
    prefixes, reads_file = hookio.option_sources(agent)
    for prefix in prefixes:
        raw = (hookio.getenv(prefix + "HINT_STYLE", env=env) or "").strip()
        if raw:
            opt = canonical_style(raw)
            if opt in STYLES:
                return opt
            break
    else:
        if reads_file:
            raw_file = hookio.config_value("hint_style", data_dir=data_dir, agent=agent)
            if isinstance(raw_file, str) and raw_file.strip():
                opt = canonical_style(raw_file.strip())
                if opt in STYLES:
                    return opt
    return canonical_style(cfg.get("hint_style")) if isinstance(cfg, dict) else None


# ------------------------------------------------------------------ pinned catalog metadata

_CACHE: dict = {}


def catalog_pin(path=None) -> dict:
    """``data/catalog.pin.json``; raises ``ValueError`` when ``commit``, ``skills_path`` or ``skills_cli_version`` is missing."""
    path = Path(path) if path is not None else CATALOG_PIN
    key = ("pin", str(path))
    if key not in _CACHE:
        with open(path, "rb") as stream:
            pin = json.load(stream)
        for field in ("commit", "skills_path", "skills_cli_version"):
            if not isinstance(pin.get(field), str) or not pin[field].strip():
                raise ValueError("catalog pin lacks " + field)
        if not re.fullmatch(r"[0-9a-f]{40}", pin["commit"]):
            raise ValueError("catalog pin commit is not a full sha")
        _CACHE[key] = pin
    return _CACHE[key]


def _corpus_records(corpus_path=None) -> list:
    """The bundled corpus's skill records that carry a string id (read once per process)."""
    path = Path(corpus_path) if corpus_path is not None else CORPUS_PATH
    key = ("corpus", str(path))
    if key not in _CACHE:
        with gzip.open(path, "rb") as stream:
            corpus = json.load(stream)
        _CACHE[key] = [rec for rec in corpus.get("skills", [])
                       if isinstance(rec, dict) and isinstance(rec.get("id"), str)]
    return _CACHE[key]


def _descriptions(corpus_path=None) -> dict:
    """``{skill id: description}`` from the bundled corpus (built once per process)."""
    key = ("descriptions", str(corpus_path))
    if key not in _CACHE:
        _CACHE[key] = {rec["id"]: rec.get("description", "") for rec in _corpus_records(corpus_path)}
    return _CACHE[key]


def skill_names(corpus_path=None) -> dict:
    """``{skill id: SKILL.md name}`` from the bundled corpus, for records whose name is a safe folder name.

    The skills CLI matches ``--skill`` against this name and installs into a folder of this name."""
    key = ("names", str(corpus_path))
    if key not in _CACHE:
        _CACHE[key] = {rec["id"]: rec["name"] for rec in _corpus_records(corpus_path)
                       if isinstance(rec.get("name"), str) and _SAFE_ID.fullmatch(rec["name"])}
    return _CACHE[key]


def one_line(description) -> str:
    """The first sentence of ``description``, whitespace collapsed, without its final period, at most 200 characters."""
    if not isinstance(description, str):
        return ""
    text = " ".join(description.split())
    match = _SENTENCE_END.search(text)
    if match:
        text = text[:match.start()]
    text = text.rstrip(".").strip()
    if len(text) > DESCRIPTION_MAX_CHARS:
        cut = text[:DESCRIPTION_MAX_CHARS - 3].rsplit(" ", 1)[0].rstrip(",;:")
        text = cut + "..."
    return text


def skill_link(skill_id, pin) -> str:
    """``https://github.com/NVIDIA/skills/tree/<commit>/<skills_path>/<skill id>``."""
    return "https://github.com/%s/tree/%s/%s/%s" % (CATALOG_REPO, pin["commit"], pin["skills_path"].strip("/"),
                                                    skill_id)


def install_line(agent, pin) -> str:
    """The pinned skills CLI command; ``<name>`` stays a placeholder for a listed name because the note lists several skills.

    ``-y`` comes last: without it skills@1.9.0 waits at its scope prompt when there is no terminal and exits 0 with
    nothing installed; with it the skill goes into the project folder.  Hosts in ``NATIVE_INSTALL`` (Hermes) get
    their own command instead."""
    if agent in NATIVE_INSTALL:
        return NATIVE_INSTALL[agent]
    line = "To install: npx skills@%s add %s@%s --skill <name>" % (pin["skills_cli_version"], CATALOG_REPO,
                                                                  pin["commit"])
    cli_agent = SKILLS_CLI_AGENT.get(agent)
    line = line + " -a " + cli_agent if cli_agent else line
    return line + " -y"


def installed_roots(agent, cwd) -> list:
    """Skill folders checked for ``[installed]``: the host's workspace and home skill folders.

    They are the adapter's ``skill_dir`` and skill roots (``Adapter.paths()``), plus the folders the skills CLI
    installs into for the host (``_CLI_CWD_ROOTS``, ``_EXTRA_HOME_ROOTS``, ``$CLAUDE_CONFIG_DIR/skills``,
    ``$HERMES_HOME/skills``).
    Nothing is created or read beyond a ``stat`` of ``<root>/<skill id>/SKILL.md``."""
    roots: list = []
    try:
        from . import adapters   # lazy: adapters import modules that import this one
        cls = adapters.adapter_class(agent)
        paths = cls().paths() if cls is not None else None
    except Exception:  # noqa: BLE001 - no adapter means no roots, never a failed note
        paths = None
    home = Path.home()
    if paths is not None:
        if isinstance(cwd, str) and cwd:
            base = Path(cwd)
            roots.append(base.joinpath(*paths.skill_dir.split("/")))
            roots += [base.joinpath(*parts) for parts in paths.skill_roots_cwd]
        roots += [home.joinpath(*parts) for parts in paths.skill_roots_home]
    if isinstance(cwd, str) and cwd:
        roots += [Path(cwd).joinpath(*parts) for parts in _CLI_CWD_ROOTS.get(agent, ())]
    roots += [home.joinpath(*parts) for parts in _EXTRA_HOME_ROOTS.get(agent, ())]
    for env_name, host in (("CLAUDE_CONFIG_DIR", "claude-code"), ("HERMES_HOME", "hermes")):
        value = os.environ.get(env_name, "").strip()
        if agent == host and value:
            roots.append(Path(value).expanduser() / "skills")
    return list(dict.fromkeys(roots))


def _is_installed(folders, roots) -> bool:
    """True when ``<root>/<folder>/SKILL.md`` exists for any of ``folders`` (the SKILL.md name, then the id)."""
    for root in roots:
        for folder in folders:
            try:
                if (root / folder / "SKILL.md").is_file():
                    return True
            except OSError:
                continue
    return False


# A namedtuple, not a dataclass: the harness loads this file by path without registering it in sys.modules,
# and a dataclass looks its module up there.
Note = namedtuple("Note", ("text", "listed", "installed"))
Note.__doc__ = ("One note: ``text`` (None when no candidate could be listed), the skill ids it ``listed`` (best "
                "first) and the subset marked ``installed``.")


def build_note(candidate_ids, *, agent, cwd, pin_path=None, corpus_path=None) -> Note:
    """The note for up to three of ``candidate_ids`` (router order); ``Note(None, [], [])`` when none is listable.

    Install guidance appears only when at least one listed skill is missing.

    A candidate is listable when its id is a safe folder name and the corpus has it with a safe SKILL.md ``name``.
    Each line shows that ``name``, the one ``--skill`` takes; the link keeps the folder id.
    Raises ``OSError`` or ``ValueError`` when the pin or the corpus is unreadable; ``route`` turns that into an
    abstention."""
    pin = catalog_pin(pin_path)
    descriptions = _descriptions(corpus_path)
    names = skill_names(corpus_path)
    roots = installed_roots(agent, cwd)
    listed, installed, lines = [], [], [HEADER]
    for skill_id in candidate_ids or []:
        if len(listed) == MAX_CANDIDATES:
            break
        if (not isinstance(skill_id, str) or not _SAFE_ID.fullmatch(skill_id) or skill_id in listed
                or skill_id not in names):
            continue
        listed.append(skill_id)
        name = names[skill_id]
        line = "%d. %s: " % (len(listed), name)
        desc = one_line(descriptions[skill_id])
        line += (desc + ". " if desc else "") + skill_link(skill_id, pin)
        if _is_installed(dict.fromkeys((name, skill_id)), roots):
            installed.append(skill_id)
            line += "   " + INSTALLED_MARK
        lines.append(line)
    if not listed:
        return Note(None, [], [])
    if len(installed) < len(listed):  # at least one listed skill is not installed yet
        lines += [CONSENT, install_line(agent, pin)]
        if agent == "codex":
            lines.append(_CODEX_APPROVAL_QUESTION)
    return Note("\n".join(lines), listed, installed)
