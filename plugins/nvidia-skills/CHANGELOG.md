# Changelog

Release notes for `nvidia-skills` (NVIDIA Skill Finder), newest first.

## 2.0.2

- Skill Finder registers session and prompt hooks on all four hosts. Cursor also uses tool-result hooks to deliver a queued recommendation. File edits and shell commands stay under the host's normal permission rules.
- Claude Code, Codex, and Cursor use a shared launcher that can find Python 3.9+ through `py -3` on Windows. Session startup keeps its housekeeping and skips the GPU probe.
- Claude Code, Codex, and Hermes can rank skills even if the data folder has unsafe permissions. Cursor delivers a note once when it has a private writable queue. The bundled Finder skill is also available directly on hosts that load it.

## 2.0.1

This documentation release clarifies how to install, verify, and remove Skill Finder on each host, with separate instructions for Cursor's Claude Code import and for Hermes scanner review.
The runtime and bundled Finder skill are unchanged from 2.0.0.

- The [tested-host table](README.md#tested-hosts) records the package and host versions used for the baseline checks.
- The [install guide](docs/install.md) pairs a relevant prompt with an unrelated control and explains how to inspect the recommendation.

## 2.0.0

This release adds local skill suggestions to the plugin.
Up to 1.5.0, the plugin shipped only the `nvidia-skill-finder` skill.

- **Local skill suggestions.** A prompt hook checks each prompt against a pinned copy of the [`NVIDIA/skills`](https://github.com/NVIDIA/skills) catalog and, when a skill fits, adds a short note for the agent naming up to three skills.
  Each suggestion has a one-line description, a link at the pinned commit and a pinned install command; the plugin never runs that command, and installing a skill needs your approval.
  The hook runs locally, reads only the current prompt, makes no network request and sends no telemetry; when nothing fits, the turn is left unchanged.
- **Supported hosts.** Claude Code, Codex, Cursor and Hermes Agent, each with its own hooks file.
  On Cursor the note is not yet confirmed, as [README.md](README.md) explains.
- **No root `plugin.json`.** The plugin ships no Agent Plugins manifest at its root, because Codex loads no plugin hooks when one is present.
  Claude Code, Codex and Cursor read their own manifests in `.claude-plugin/`, `.codex-plugin/` and `.cursor-plugin/`; a client that reads only the root `plugin.json` no longer finds the plugin, which is why this is a major version.
- **Hook trust on Codex.** Codex asks you to review and trust the plugin's hooks before they run; [`docs/install.md`](docs/install.md) explains why and how.
- **Finder skill unchanged.** The bundled `nvidia-skill-finder` skill is a byte-identical copy of the same skill in `NVIDIA/skills`.
- **First prompt in the Claude desktop app.** The Claude Code adapter removes the app's own `<system-reminder>` blocks before matching, because matched together with the user's words they hid the right skill.
- **Options.** Options live in `<plugin data>/config.json` or in environment variables; the optional GPU guard and the local stage log are off by default.
- **Data folder.** The data folder is created with mode 0700, and every hook command runs `python3 -B`, so Python writes no bytecode cache.
- **Licenses.** Catalog skills whose license is not Apache-2.0 or CC-BY-4.0 are left out of the plugin.
- **Checks.** `scripts/selftest.py` shows the note a host would receive for a prompt, offline, and `scripts/doctor.py` reports what is installed, enabled and trusted.
- **Documentation.** [`docs/install.md`](docs/install.md) walks through each host from install to removal, and [`SECURITY.md`](SECURITY.md) gives the PSIRT reporting channels, a short threat model and the security assumptions.

## Earlier releases

Version 1.5.0 and earlier shipped only the `nvidia-skill-finder` skill, with no hooks.
