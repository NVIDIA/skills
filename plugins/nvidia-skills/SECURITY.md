# Security Policy: NVIDIA Skill Finder (nvidia-skills)

## Reporting a Vulnerability

If you discover a potential security vulnerability, please **do not open a public issue.**

* Report via: [NVIDIA Vulnerability Disclosure Program](https://www.nvidia.com/en-us/security/) (preferred)
* E-Mail: [psirt@nvidia.com](mailto:psirt@nvidia.com)
  - We encourage you to use the following PGP key for secure email communication:
    [NVIDIA public PGP Key](https://www.nvidia.com/en-us/security/pgp-key)

Please include the following information:
- Product/project name and version (for example `nvidia-skills` 2.0.0), and the host agent and its version
- Type of vulnerability
- Step-by-step reproduction instructions
- Proof-of-concept code (if available)
- Impact assessment

Leave out credentials and confidential prompt text.

**Detailed reports help NVIDIA evaluate and address issues faster.**

NVIDIA's PSIRT team will acknowledge receipt, validate severity, develop fixes, and publish security bulletins as appropriate.

## Security Architecture & Context

NVIDIA Skill Finder is a set of hooks for coding agents (Claude Code, Codex, Cursor and Hermes Agent) that compares each prompt with a catalog of NVIDIA skills bundled in the plugin and adds a short note naming up to three relevant skills.

This software operates at the CLI Tool level, as hook commands the host agent runs on the user's machine.
Its primary security responsibility is to keep the user's prompt text on the machine and to add nothing to the model's context beyond the bundled skill names, descriptions and links, one install command line, and, only when the user turns the guard on, its advice.

**Repository Exposure Classification:** Public.
Basis: published as an open-source repository.

**Service Exposure Classification:** Internal-Isolated.
Basis: runs locally as the user, opens no network connection and holds no credentials.

The host agent and the user's account are trusted.
Untrusted or semi-trusted inputs are the hook payload the host passes on stdin and the upstream skill catalog text bundled at release time.
Data leaves the hook only as the note on stdout to the host that called it; state is written only to the plugin's data folder. The one exception is the first run after the plugin's name changed: it copies an earlier-named data folder through a temporary folder next to it and writes a `MIGRATED.json` marker into that earlier folder, which it never deletes.
[How it works](docs/how-it-works.md) has the hook path and the files the plugin keeps, and `python3 scripts/selftest.py` checks offline that each host's prompt hook returns only model context, or `{}` when nothing matches.

### What the plugin does and does not do

- **Local hook processing only.** Every hook runs Python 3 standard-library code on the user's machine with zero network requests and zero telemetry.
- **Hook trust stays with the host.** Each host decides whether the plugin's hooks may run: Codex requires the user to review and trust each hook, and Claude Code, Cursor and Hermes treat installing or enabling the plugin as that decision ([Install and use](docs/install.md#why-hooks-need-your-trust)).
- **Bundled Finder skill.** `skills/nvidia-skill-finder/` is a byte-identical copy of the same skill in `NVIDIA/skills`, so its install commands are not pinned to the hook's catalog commit. <!-- rename: keep (bundled skill) -->
  When an agent explicitly invokes that skill, it can look up the live catalog through GitHub URLs or the `skills` CLI `--list` command, which is not pinned, so `npx` downloads and runs the latest published `skills` package; listing installs no skill, and the skill asks for user confirmation before any `npx skills add` install, while the plugin's own hooks run strictly locally.
- **Current prompt only.** Each prompt hook reads the prompt from the host's hook payload; it never reads a transcript, chat history or chat database.
- **Recommend only.** The note lists up to three NVIDIA skills that may be relevant, each with a one-line description and a link to `NVIDIA/skills` at commit `a79ed3dca393fd894ddfb907f4b5e70a4098ec80`, and the pinned `npx skills@1.9.0` command the user may run to install one.
  On Hermes the install line is `hermes skills install NVIDIA/skills/skills/<name>` instead, which is not pinned: it installs the catalog's current version of the skill, and Hermes scans it and asks for its own confirmation.
  Installing a suggested skill is the user's choice; the note gives the agent no instruction to install it, and the bundled Finder skill tells the agent to run an install command only after the user approves it in the conversation.
  When no skill clears the match floor there is no note.
- **Never installs or grants tool permission.** The plugin hooks never install, copy or download a skill and never grant tool permission.
  Only two optional commands persist Codex hook trust in `config.toml`, and only when the user runs them: `scripts/codex_hook_trust.py apply` and `scripts/doctor.py --fix`, which uses the same code.
- **Guard off by default.** The optional GPU guard is `off` unless the user sets `gpu_guard_mode` in `<plugin data>/config.json` (via `scripts/compass_ctl.py`) or through `CLAUDE_PLUGIN_OPTION_GPU_GUARD_MODE` or `CURSOR_PLUGIN_OPTION_GPU_GUARD_MODE`; `refuse`, which can deny a narrow set of tool calls, is an opt-in.
- **Validation material ships with the plugin.** The plugin's own evaluation suite (`evals/`) and the bundled upstream Finder skill's evaluation suite and report (`skills/nvidia-skill-finder/evals/`, `skills/nvidia-skill-finder/BENCHMARK.md`) ship so that users can validate and verify the plugin; no hook reads them. <!-- rename: keep (bundled skill) -->
  The `evals/` folders of the catalog skills are never bundled, downloaded or suggested.
- **Excluded skills.** Catalog skills whose license is not Apache-2.0 or CC-BY-4.0 are left out when the plugin is built, so no plugin file holds or names them.
- **Fail open.** On any error the launcher prints `{}` and exits 0, so a fault never blocks a prompt or a tool call.

### Data kept on the machine

- The hooks keep their state in the host's plugin data folder and make no network requests.
- At every new session start, the session-start hook runs the local `nvidia-smi` GPU probe once, with a 2 s limit, even when the GPU guard is off.
  The probe runs only on the local machine, makes no network request, and stores its result in the session's folder for the optional guard.
- Options saved with `scripts/compass_ctl.py` live in `<plugin data>/config.json`; `.claude-plugin/plugin.json` carries no `userConfig` block, and `CLAUDE_PLUGIN_OPTION_*` and `CURSOR_PLUGIN_OPTION_*` environment variables override `config.json`.
- The local stage log is off by default; when the user turns it on (`COMPASS_STAGE_LOG=1` or the `stage_log` option), it stores each prompt only as a keyed HMAC-SHA256 digest, never the text.
- With the stage log off, the only prompt-derived data stored are the names of the skills Skill Finder suggested in the current session, for the optional GPU guard.
  A session's folder is removed at a later session start once nothing in it changed for 24 hours.
  Hermes fires session start only on the first turn of a new session, so there the sweep runs at the next new session.
- The other files hold no prompt text: per-session counters and flags in `state.json`, an empty `.session.lock` used for file locking, and the session's GPU probe result; [Files it keeps](docs/how-it-works.md#files-it-keeps) lists each one.
- The stage log and its key file `digest.key` are created with mode 0600.
- The data folder is created with mode 0700.
  A data folder the user owns is tightened to 0700 whenever the group or others have any access to it.
  A data folder that another user owns is refused if the group or others can write to it.

### Threat Model

The following scenarios represent the primary security concerns for this project (including auxiliary/support code):

1. **Instructions hidden in a catalog description:** a skill description from the pinned `NVIDIA/skills` commit reaches the model in the note; each description is cut to its first sentence and at most 200 characters, and the note lists at most three skills.
2. **Unattended skill install:** the note's install command ends in `-y`; an agent allowed to run shell commands could install a suggested skill without the `skills` CLI prompt, so the host's tool permission is the control; the bundled Finder skill also tells the agent to ask first and run the command only after the user says yes.
   On Hermes the command is the unpinned `hermes skills install`, which takes the catalog's current version of the skill rather than the reviewed commit and asks for Hermes's own confirmation.
3. **Prompt disclosure on a shared machine:** the prompt is never stored, the optional decision log keeps only a keyed digest, and the data folder is kept at mode 0700 with links refused.
4. **Malformed hook payload:** a bad or oversized payload makes the launcher print `{}` and exit 0, so a fault never blocks a prompt or a tool call.
5. **Session id used as a folder name:** ids are mapped to a safe character set and hashed when changed, so they cannot point outside the data folder.
6. **Helper scripts:** `scripts/codex_hook_trust.py` and `scripts/doctor.py --fix` rewrite the user's Codex `config.toml` only when the user runs them; `nvidia-smi` is run with a 2 second limit and no shell.

### Critical Security Assumptions

- Assumes the host agent is trusted, passes a well-formed payload and enforces its own tool permissions.
- Assumes the user's account, `PATH` and environment variables are not controlled by an attacker; an attacker with that control already runs code as the user.
- Assumes the plugin files are unchanged since installation; the plugin does not verify its own files at run time.
- Assumes the operating system enforces file permissions, which the private data folder relies on.
- Assumes the upstream `NVIDIA/skills` catalog at the pinned commit is reviewed before a release moves the pin.
