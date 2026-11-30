# How it works

Skill Finder is a set of hooks that run a small Python program on your machine each time you send a prompt.
The program compares the prompt with a catalog of NVIDIA skills that ships inside the plugin, and when a skill matches well enough it adds a short note to what the agent reads for that turn.
This page describes that path, the hooks each host runs, the options, and the files the plugin keeps.
For install, hook trust and first use on each host, see [Install and use](install.md).

![The catalog is indexed once before release, the plugin is installed once per agent, and each prompt then takes a quick local lookup that ends in a note or in no change.](figures/skill-finder-overview.png)

## One prompt, end to end

```text
 Your machine: Python 3 standard library only, no network request
+------------------+   hook payload    +----------------------+   event    +-----------------------------+
| Host agent       |   (this prompt    | scripts/launch.py    | ---------> | Core (scripts/lib/compass/) |
|  Claude Code     |    only)          |  --host <id>         |            |  1. gate: is this a match?  |
|  Codex           | ----------------> |  host adapter        |            |  2. rank the pinned catalog |
|  Cursor          |                   |  scripts/lib/compass/|  note, or  |  3. drop excluded skills    |
|  Hermes          | <---------------- |  adapters/<host>.py  | <--------- |  4. write up to 3 skills    |
+------------------+  note as context  +----------------------+  nothing   +-----------------------------+
                      for the model,                                         reads:  scripts/data/ (bundled, pinned)
                      or {}                                                  writes: plugin data folder (*)
```

(*) The first run after a plugin rename also copies the earlier-named data folder and leaves a `MIGRATED.json` marker in it.

- **The host calls a hook.**
  Each host's hooks file runs `python3 -B scripts/launch.py --host <id> --schema 1 <entry>` with the hook's JSON payload on stdin.
  Hermes calls the same launcher from `hermes/__init__.py`.
- **The adapter translates.**
  `launch.py` hands the payload to that host's adapter in `scripts/lib/compass/adapters/`, which turns it into one host-neutral event and later renders the core's answer in the host's own JSON ([adapter contract](../scripts/lib/compass/adapters/README.md)).
  The prompt adapter reads only the prompt of the current turn: no transcript, chat history or earlier prompt.
- **The core decides.**
  A relevance gate with calibrated thresholds (`scripts/data/gate-config.json`) decides whether the prompt looks like NVIDIA work.
  If it does, the router ranks the skills of the pinned `NVIDIA/skills` catalog and keeps up to three; skills whose license is not Apache-2.0 or CC-BY-4.0 were left out when the plugin was built, so the router never sees them.
  Every input is bundled with the plugin: each catalog skill's name, description and tags in `scripts/data/corpus.json.gz` (no `SKILL.md` body), its commit in `scripts/data/catalog.pin.json`, the gate's keyword index in `scripts/data/gate-index.json.gz` and the router index under `scripts/lib/compass/routers/`, both prebuilt from the skills' `SKILL.md` text when the plugin is built.
- **The note goes back, or nothing does.**
  When at least one skill is kept, the adapter returns the note in the channel the host gives the model; otherwise it returns `{}` and the turn is unchanged.
- **It fails open.**
  On any error, bad input or unknown host, the launcher prints `{}` and exits 0, so a fault in Skill Finder never blocks a prompt or a tool call.

## The note

```text
NVIDIA Skill Finder: these NVIDIA skills may be relevant to this prompt (ranked by match):
1. <name>: <first sentence of its catalog description> https://github.com/NVIDIA/skills/tree/<commit>/skills/<folder>
These are recommendations only; installing one needs the user's explicit approval.
To install: npx skills@1.9.0 add NVIDIA/skills@<commit> --skill <name> -a <agent> -y
```

On Hermes the last line is `To install: hermes skills install NVIDIA/skills/skills/<name>`, because the upstream Finder skill says not to run `npx` inside Hermes.
Hermes scans the skill, asks you to confirm, and installs the catalog's current version of it rather than the pinned commit.

- Skills are listed in the router's order, up to three, each linked to its folder at the pinned commit.
- Each skill is listed by the `name` in its SKILL.md frontmatter, because the `skills` CLI matches `--skill` against that name, not the folder.
  The two differ for 43 of the 486 bundled skills at the pinned commit, such as the folder `bionemo-parabricks` whose skill is named `parabricks`.
- `[installed]` follows a skill whose `SKILL.md` already exists in one of the host's skill folders, under its name or its folder id; the check is a read-only `stat` (`installed_roots` in `scripts/lib/compass/directive.py`).
  When every listed skill is `[installed]`, the note keeps the list and omits the approval and install guidance.
- The line before the command states the approval rule of the upstream [`nvidia-skill-finder`](../skills/nvidia-skill-finder/SKILL.md) skill: a match is only a recommendation, and a skill is installed only after the user explicitly approves.
  It matters because `-y` skips the command's own confirmation, so the user's approval in the conversation is the only check an install gets.
- On Claude Code, Codex and Cursor the install line is the pinned [`skills` CLI](https://www.npmjs.com/package/skills) command with the host's agent name: `claude-code`, `codex` or `cursor`.
  It ends with `-y`, because without a terminal `skills@1.9.0` otherwise stops at its scope prompt and exits 0 with nothing installed; with `-y` the skill goes into the project folder.
  On Codex, the note adds the approval question that belongs immediately after the command in the reply, including when the user only asks to see the command.
- On Hermes the last line is `hermes skills install NVIDIA/skills/skills/<name>` instead, as the upstream skill requires.
  That command installs the catalog's current version of the skill, not the pinned commit, and Hermes asks for its own confirmation before it installs.
- The plugin's hooks never run either command; installing a skill is your decision.
  The bundled Finder skill, when your agent uses it, tells the agent to ask before running an install command and to run it only after you say yes.
- Apart from that approval rule, the note gives the agent no instruction and names no other tool to call.
- The note is shown only for NVIDIA work; generic tasks such as an Express route, CSS or bundle-size tuning, a generic Kubernetes deploy or ordinary video editing get no note, matching the upstream skill's "When Not to Use" list.
- Skills added to `NVIDIA/skills` after the pinned commit are not suggested until a release moves the pin.

## How each host receives the note

| Host | Prompt hook | Where the note goes | When there is no match |
|---|---|---|---|
| Claude Code | `UserPromptSubmit` | `hookSpecificOutput.additionalContext`, read by the model with the prompt | `{}` |
| Codex | `UserPromptSubmit` | `hookSpecificOutput.additionalContext` | `{}` |
| Cursor | `beforeSubmitPrompt` | Queued for the turn's `generation_id`, then returned once as `additional_context` on the turn's first `postToolUse` or `postToolUseFailure` | `{}` on both hooks |
| Hermes | `pre_llm_call` | `context`, added to the user message for that call | no context |

Cursor's `beforeSubmitPrompt` output cannot carry context, which is why the note waits for the first tool result.
A Cursor turn with no tool call shows no note, and Cursor CLI builds that do not run plugin `beforeSubmitPrompt` hooks show none either.

## Hooks

Every hooks command has the form `python3 -B "<plugin root>/scripts/launch.py" --host <id> --schema 1 <entry>`.

| Claude Code and Codex event | Cursor event | Hermes hook | Entry | What it does | Timeout |
|---|---|---|---|---|---|
| `SessionStart` (`startup\|clear\|resume\|compact`) | `sessionStart` | `on_session_start` | `session_start` | Runs `nvidia-smi` once per new session, locally, with a 2 s limit and no network request, even when the guard is off, and stores the result for the optional guard | 5 s |
| `UserPromptSubmit` | `beforeSubmitPrompt` | `pre_llm_call` | `prompt` | Routes the prompt and returns the note or `{}` | 5 s |
| `PreToolUse` (`Bash\|Write\|Edit`) | `preToolUse` (`Shell\|Bash\|Write\|Edit\|StrReplace`) | `pre_tool_call` | `guard` | Optional GPU guard; `off` by default, so it returns `{}` | 3 s |
| none | `postToolUse`, `postToolUseFailure` | none | `post_tool` | Cursor only: delivers the queued note | 10 s |

The files are [`hooks/hooks.json`](../hooks/hooks.json) (Claude Code), [`hooks/codex-hooks.json`](../hooks/codex-hooks.json), [`hooks/cursor-hooks.json`](../hooks/cursor-hooks.json) and [`hermes/plugin.yaml`](../hermes/plugin.yaml).
Cursor also gets two commands from [`cursor/commands/`](../cursor/commands/): `/compass-last` shows the most recent decision and `/compass-config` shows or changes options.
Claude Code and Codex register three hooks and no `PostToolUse` hook; Hermes registers `on_session_start`, `pre_llm_call` and `pre_tool_call`.
On Claude Code, Codex and Cursor, no `PreToolUse` hook matches file reads.
Cursor's `postToolUse` and `postToolUseFailure` hooks run after every tool call, only to deliver the queued note, and Hermes's `pre_tool_call` runs before every tool call for the optional guard.
No hook returns `permissionDecision: "allow"`, so the host's own permission rules decide every tool call.

Each hook starts one short Python process.
On an Apple M4 Pro Mac with Python 3.12 on Nov 25, 2026, the median of 10 runs of `launch.py --host claude-code` was 132 ms for a matching prompt and 66 ms for a `PreToolUse` guard call with the guard off.

## Options

| Key | Default | Values and effect |
|---|---|---|
| `per_prompt_pick` | `true` | `false` turns the note off while leaving the plugin installed |
| `stage_log` | `false` | `true` writes the local decision log `stage-log.jsonl`; `COMPASS_STAGE_LOG=1` does the same |
| `gpu_guard_mode` | `off` | `advise` adds a hint when a shell or edit call uses a CPU library that the top listed GPU skill replaces; `refuse` can deny a narrow set of such calls |
| `hint_style` | `config` | `config` uses `scripts/data/router-config.json` (`shortlist-top3`); `ask-finder` and `shortlist-top3` render the same note; `compass_ctl.py` refuses the unsupported styles `pointer` and `inline`, and a `router-config.json` that still names one gets the note and logs `hint_style_unsupported` |

Each host sets the options in its own way.

- **Claude Code** reads `CLAUDE_PLUGIN_OPTION_<KEY>` from the environment first, then `<plugin data>/config.json`.
  Write `<plugin data>/config.json` with `python3 scripts/compass_ctl.py config set gpu_guard_mode=advise --data-dir "${CLAUDE_PLUGIN_DATA:?set CLAUDE_PLUGIN_DATA or pass the plugin data path}"`, or pass `CLAUDE_PLUGIN_OPTION_GPU_GUARD_MODE=advise` in the environment when starting Claude Code.
- **Codex** reads `CLAUDE_PLUGIN_OPTION_<KEY>` from the environment Codex starts with, then `<plugin data>/config.json`, for example `CLAUDE_PLUGIN_OPTION_GPU_GUARD_MODE=advise codex`.
- **Cursor** reads `CURSOR_PLUGIN_OPTION_<KEY>`, then `<plugin data>/config.json`; `python3 scripts/compass_ctl.py config set gpu_guard_mode=advise` writes that file.
- **Hermes** reads only `$HERMES_HOME/plugin-data/nvidia-skills/config.json`, for example `{"gpu_guard_mode": "advise"}`.
  Hermes drops the guard's advice, so on Hermes only `refuse` changes what the guard does.

## Files it keeps

![What it touches on your machine: the hook reads the current prompt, the skill index shipped in the plugin and one local nvidia-smi check per session; it gives the agent a short note or nothing and writes only its own data folder.](figures/skill-finder-boundary.png)

The data folder holds `config.json`, session state and, if enabled, `stage-log.jsonl`.
The Claude Code and Codex paths below are for the `nvidia-official` marketplace, with plugin id `nvidia-skills`.

| Host | Default during the documented install | Host override or fallback |
|---|---|---|
| Claude Code | `~/.claude/plugins/data/nvidia-skills-nvidia-official` | The host supplies `CLAUDE_PLUGIN_DATA`, under `${CLAUDE_CONFIG_DIR:-$HOME/.claude}` by default; without that variable the hook falls back to `~/.claude/plugins/data/nvidia-skills`. |
| Codex local | `~/.codex/plugins/data/nvidia-skills-nvidia-official` | The host supplies `CLAUDE_PLUGIN_DATA`, under `${CODEX_HOME:-$HOME/.codex}` by default; without `CLAUDE_PLUGIN_DATA` the raw adapter uses the same `~/.claude/plugins/data/nvidia-skills` fallback as Claude Code. |
| Codex Cloud | None | Codex Cloud does not run the local hooks, so there is no data folder, config or log. |
| Cursor | `~/.cursor/plugins/data/nvidia-skills` | `CURSOR_PLUGIN_DATA`, then `${CURSOR_CONFIG_DIR:-$HOME/.cursor}/plugins/data/nvidia-skills`. |
| Hermes | `~/.hermes/plugin-data/nvidia-skills` | `${HERMES_HOME:-$HOME/.hermes}/plugin-data/nvidia-skills`. |

When set in the Python hook's environment, `COMPASS_DATA_DIR` takes precedence over the adapter paths above.
`compass_ctl.py` defaults to the Cursor data folder; pass `--data-dir` when reading or writing settings for another host.

- `sessions/<session id>/` holds the session's GPU probe result and `suggested.json`, the names of the skills each note listed (at most 50, oldest dropped first), which the optional guard reads.
  Skill Finder keeps only the names of the skills it suggested in the current session, for the optional GPU guard; it never stores the prompt or a digest of it.
  At each session start the plugin removes the folder of any session in which nothing changed for 24 hours; no host's hooks file registers a session-end event in this release.
  Hermes fires session start only on the first turn of a new session, so there the sweep runs at the next new session.
  A session left idle for more than 24 hours loses its suggested names and GPU probe when another session starts, so the GPU guard treats its next prompt as a fresh session.
  Full pick records (`pick.json`, `picks.jsonl`) exist only while the stage log is on; while it is off, session start deletes them from every remaining session folder.
- `sessions/<session id>/state.json` holds small per-session counters and flags: the next turn number, which libraries the guard already advised on or refused and how often, Cursor turns already handled, a Cursor note or guard advice waiting for its tool result (removed once delivered), and a count of prompts that ran over the time budget.
  It holds no prompt text.
- `sessions/<session id>/.session.lock` is an empty file the hooks lock with `fcntl` while they update that session's files, so two hooks of one session never write at the same time.
- `sessions/<session id>/gpu-probe.json` holds the result of the one `nvidia-smi` run at session start.
  The probe runs at every new session start even when the GPU guard is off; it runs locally and makes no network request.
- No keyword index is kept here: the gate reads the prebuilt `scripts/data/gate-index.json.gz` from the plugin folder.
  An `index-<catalog digest>.json` left by an earlier version holds only catalog text and is not read; you can delete it.
- `config.json` holds options saved through `compass_ctl.py`.
- `stage-log.jsonl` exists only when you turn the log on.
  Each record holds the decision, the candidate skills and their scores, and the prompt only as a keyed HMAC digest; the key is `digest.key` (mode 0600), and the prompt text is never written.
  `python3 scripts/compass_ctl.py last` prints the most recent decision.
  The data folder is kept at mode 0700.
  It is created 0700, and a folder you own is tightened to 0700 on every hook run whenever the group or others have any access to it (for example 0775 under the umask 002 default on Ubuntu).
  A folder that another user owns is refused if the group or others can write to it.
  The folders below it, `sessions/` and each `sessions/<session id>/`, follow the same rule one level at a time, and a linked `sessions/` is refused.
  The log is refused, with one line on stderr, when the data folder is a link, is not a folder, belongs to another user and the group or others can write it, or cannot be tightened.
  While the log is off, session start deletes a `digest.key` left by an earlier version, unless a `stage-log.jsonl` is still in the data folder, because another shell may have the log on; delete the log to release the key.
- The hooks write nothing into your project, nothing into any skills folder and nothing outside the plugin's data folder, except the one-time copy from an earlier-named data folder described above, which leaves a `MIGRATED.json` marker there.
  Only commands you run yourself write outside it: `doctor.py --fix` and `codex_hook_trust.py apply` add hook trust to Codex's `config.toml`, and `codex_hook_trust.py remove` takes it out again.

## What ships in the plugin

- The hooks, the adapters and the router (`hooks/`, `scripts/`, `cursor/`, `hermes/`), and the bundled catalog data and router data (`scripts/data/`, `scripts/lib/compass/routers/`): each catalog skill's name, description and tags, and keyword and vector indexes built from the skills' `SKILL.md` text; no `SKILL.md` body ships.
- The bundled Finder skill (`skills/nvidia-skill-finder/`), with its evaluation report `BENCHMARK.md`.
- The plugin's own evaluation suite, `evals/evals.json` (14 cases covering discovery, shortlist, approval, unknown slugs, reload guidance and negative routing).
  It ships so that you can validate and verify the plugin; no hook reads it.
- The `evals/` folders of the catalog skills are not bundled, and the plugin never downloads them or points the agent at them.

## Requirements

- `python3` 3.9 or later on the `PATH` that Claude Code, Codex or Cursor gives its hooks.
- Hermes runs the plugin with the Python Hermes itself runs on (`sys.executable` in `hermes/__init__.py`), so the `PATH` Python does not matter there; Hermes 0.19.0 needs Python 3.11 to 3.13.
- macOS or Linux; WSL 2 on Windows is not yet tested, and the hooks rely on POSIX file locks, so on native Windows the plugin is expected to install while `launch.py` prints `{}` and exits 0; this is not yet tested.
- No package installs and no network access: the plugin imports only the Python standard library and its own `scripts/lib/`.
