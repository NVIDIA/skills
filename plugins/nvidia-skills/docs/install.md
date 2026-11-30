# Install and use

This page walks through Skill Finder on each supported host, from install to removal.
Pick your host below and follow its section from top to bottom.
Every command is meant to be copied as is, and each step says what you should see.

## Pick your host

| Host | Where it works | Separate hook-trust step | Go to |
|---|---|---|---|
| Claude Code | CLI and the Claude desktop app (Code tab; hooks ran in local sessions on macOS, see [limits](#claude-desktop-app-limits)) | No | [Claude Code](#claude-code) |
| Codex | Codex CLI; the ChatGPT desktop app (Codex) is not yet confirmed | Yes | [Codex](#codex) |
| Cursor | Cursor desktop app, not yet confirmed for this release | No | [Cursor](#cursor) |
| Hermes Agent | Hermes Agent | No | [Hermes Agent](#hermes-agent) |

Every host section has the same shape: install, trust the hooks (Codex only), check that it works, and turn it off or remove it.
No host needs a clone of the repository, except Cursor on a machine where no other host has the plugin.
After the host sections come [Use it](#use-it), the [doctor](#check-your-setup-with-the-doctor), the [offline self-test](#offline-self-test), [why hooks need your trust](#why-hooks-need-your-trust) and [Troubleshooting](#troubleshooting).

## Before you start

**Checklist:** `python3` 3.9 or later, macOS or Linux, and no GPU needed.

- `python3` must be on the `PATH` your host gives its hooks; Hermes uses its own Python instead.
- macOS and Linux are supported; WSL 2 on Windows is not yet tested.
  On native Windows the plugin is expected to install and stay silent, because the hooks need POSIX file locks; this is not yet tested.
- Tested minimum host versions: Claude Code 2.1.8, Codex 0.131.0 and Hermes Agent 0.6.0; newer versions are recommended.
- You do not need a GPU, an account or a network connection for the suggestions themselves.
- Enable only one copy of the plugin per host, so you do not get duplicate notes.

## Claude Code

### Install

1. Install the plugin from the [NVIDIA/skills](https://github.com/NVIDIA/skills) marketplace.

    ```bash
    claude plugin install nvidia-skills --marketplace NVIDIA/skills
    ```

    Claude Code adds the `nvidia-official` marketplace and installs the plugin, with no clone on your side.
    You should see a message that `nvidia-skills@nvidia-official` was installed.
    This form needs Claude Code 2.1.292 or later; on an older version, use [the two-command install](#older-claude-code-versions).

2. Confirm that the plugin is listed.

    ```bash
    claude plugin list
    ```

    You should see `nvidia-skills@nvidia-official` with scope `user` and status enabled.

**Claude desktop app (Code tab).**
A plugin installed with the command above also appears in the desktop app, because the terminal, the desktop app's local sessions and the VS Code extension on one computer read the same settings files ([install plugins](https://code.claude.com/docs/en/plugins/install)).
To install from the app instead, open a local session in the **Code** tab, click **+** next to the prompt box, choose **Add plugins**, select `nvidia-skills` and choose a scope.
If `nvidia-official` is not listed there, or before you rely on the app, read [Claude desktop app limits](#claude-desktop-app-limits).

**Trust the hooks.**
Claude Code has no separate hook-trust step: installing and enabling the plugin is your approval, and its hooks run from the next session you start.
To read them first, see [Where to read the hooks](#where-to-read-the-hooks).

### Check it works

1. Run the doctor for Claude Code.

    ```bash
    python3 ~/.claude/plugins/cache/nvidia-official/nvidia-skills/2.0.0/scripts/doctor.py --host claude-code
    ```

    You should see `OK` on every line and `doctor: healthy`.

2. Start a new session with `claude` in your project and send `speed up this pandas groupby on my GPU`.
   The agent should receive a note listing `accelerated-computing-cudf`; [Use it](#use-it) shows how to see the note.

### Turn it off or remove it

- To pause the plugin (`enable` turns it back on):

    ```bash
    claude plugin disable nvidia-skills@nvidia-official
    ```

- To remove the plugin, including its data folder:

    ```bash
    claude plugin uninstall nvidia-skills@nvidia-official
    ```

    `uninstall` also deletes the plugin's data folder, `~/.claude/plugins/data/nvidia-skills-nvidia-official/`, unless you add `--keep-data`.

- `claude plugin marketplace remove nvidia-official` removes the marketplace and every plugin installed from it.

## Codex

These steps cover the Codex CLI and the Codex desktop app; Codex Cloud does not run local hooks.
The Codex IDE extension (VS Code, Cursor, Windsurf) does not support plugins ([Codex plugins](https://learn.chatgpt.com/docs/plugins)), so it cannot run this plugin.

### Install

1. Add the NVIDIA/skills marketplace.
   Codex fetches it itself, so there is nothing to clone.

    ```bash
    codex plugin marketplace add NVIDIA/skills
    ```

2. Install the plugin.

    ```bash
    codex plugin add nvidia-skills@nvidia-official
    ```

3. Confirm that the plugin is listed.

    ```bash
    codex plugin list
    ```

    You should see `nvidia-skills@nvidia-official` with status `installed, enabled`.

In the CLI you can also type `/plugins` to open the plugin browser and install it from `nvidia-official`.

**ChatGPT desktop app (Codex).**
Open the **Plugins** tab, find `nvidia-skills` in the `nvidia-official` marketplace and install it.
This release has not yet confirmed that the app runs the plugin's hooks, so check it with the prompt in [Check it works](#check-it-works-1) before relying on it.
Then review its hooks under **Review hooks** or **Settings > Hooks**, as in the next step.

### Trust the hooks

Codex runs a plugin's hooks only after you trust them, and installing the plugin does not grant that trust ([why](#why-hooks-need-your-trust)).
Trust is tied to a hash of each hook, so you may need to trust the hooks again after a plugin update that changes them.

1. Start `codex` in your project.
2. Codex shows **Hooks need review**; choose **Review hooks**.
3. Check the three hooks whose source is `nvidia-skills` and whose command runs `scripts/launch.py`, and trust them.

**Trust all and continue** also trusts other plugins' waiting hooks, so use it only if you have reviewed them all.
Later, `/hooks` in the CLI, or **Settings > Hooks** in the desktop app, shows the same list.

**Headless use (`codex exec`).**
`codex exec` and other headless setups skip untrusted hooks without a message.
There, let the doctor trust this plugin's three hooks and nothing else:

```bash
python3 ~/.codex/plugins/cache/nvidia-official/nvidia-skills/2.0.0/scripts/doctor.py --host codex --fix
```

Its `hook trust` line should end with `trusted by --fix: 3 of 3 hooks`.
[Codex trust written by the doctor](#codex-trust-written-by-the-doctor) explains exactly what it writes.

### Check it works

1. Run the doctor for Codex.

    ```bash
    python3 ~/.codex/plugins/cache/nvidia-official/nvidia-skills/2.0.0/scripts/doctor.py --host codex
    ```

    You should see a `hook trust` line saying `3 of 3 hooks trusted`, and `doctor: healthy`.

2. Start a `codex` session in your project and send `speed up this pandas groupby on my GPU`.
   The agent should receive a note listing `accelerated-computing-cudf`; [Use it](#use-it) shows how to see the note.

### Turn it off or remove it

- To pause, disable the three hooks in `/hooks`, or start Codex for one session with the plugin off:

    ```bash
    CLAUDE_PLUGIN_OPTION_PER_PROMPT_PICK=false codex
    ```

- To remove, delete the saved trust first and then the plugin, because `codex plugin remove` leaves the trust in `config.toml`.

    1. Remove the saved trust.
       You should see `"tables_removed": 3` if the hooks were trusted.

        ```bash
        python3 ~/.codex/plugins/cache/nvidia-official/nvidia-skills/2.0.0/scripts/codex_hook_trust.py remove --plugin nvidia-skills@nvidia-official
        ```

    2. Once that succeeds, remove the plugin.

        ```bash
        codex plugin remove nvidia-skills@nvidia-official
        ```

    3. If `~/.codex/plugins/data/nvidia-skills-nvidia-official/` remains, you can delete that one folder.

- `codex plugin marketplace remove nvidia-official` removes the marketplace and every plugin installed from it.

## Cursor

The note is meant for the Cursor desktop app, but this release has not yet confirmed it there.
On one Cursor team account, Cursor 3.30.14 skipped local plugins (its log showed `userLocal=false`) and so showed no note.
The Cursor agent CLI (tested on 2026.11.22) does not fire the `beforeSubmitPrompt` hook for plugins or projects, so it shows no note.

### Install

Cursor loads a plugin copied into `~/.cursor/plugins/local/` ([Cursor plugins](https://cursor.com/docs/plugins)), and Cursor has no command that installs one from a repository for a single user.
These steps reuse the copy you already installed for Claude Code, with no clone.

1. Quit Cursor.
2. Create the local plugins folder.

    ```bash
    mkdir -p ~/.cursor/plugins/local
    ```

3. Copy the installed plugin into it.

    ```bash
    cp -R ~/.claude/plugins/cache/nvidia-official/nvidia-skills/2.0.0 ~/.cursor/plugins/local/nvidia-skills
    ```

    From a Codex install, copy `~/.codex/plugins/cache/nvidia-official/nvidia-skills/2.0.0` instead.
    Copy the folder rather than linking it, because Cursor does not load a link.
    With no other host on this machine, use [the shallow-clone install](#cursor-without-another-host) instead.

4. Reopen Cursor.
   You should see `nvidia-skills` 2.0.0 in its plugin settings.

**Trust the hooks.**
Cursor shows no separate hook-trust prompt for a local plugin: copying the folder into `~/.cursor/plugins/local/` is your approval.
To read the hooks before you reopen Cursor, see [Where to read the hooks](#where-to-read-the-hooks).

To update later, or on a team account, see [Cursor updates and team accounts](#cursor-updates-and-team-accounts).

### Check it works

1. Run the doctor for Cursor.

    ```bash
    python3 ~/.cursor/plugins/local/nvidia-skills/scripts/doctor.py --host cursor
    ```

    You should see `doctor: healthy`.
    Whether the plugin is turned on lives in Cursor's settings, which the doctor cannot read.

2. In a project with at least one file, send `speed up this pandas groupby on my GPU` and let the agent read a file.
   The agent should receive a note listing `accelerated-computing-cudf`; [Use it](#use-it) shows how to see the note.
   Cursor cannot attach context at prompt time, so the note arrives with the turn's first tool result, and a turn in which the agent runs no tool shows no note.

### Turn it off or remove it

- To pause, turn it off in Cursor's plugin settings.
- To remove, uninstall it there, or delete the folder with Cursor closed:

    ```bash
    rm -rf ~/.cursor/plugins/local/nvidia-skills
    ```

- Its data folder is `$CURSOR_PLUGIN_DATA`, or `~/.cursor/plugins/data/nvidia-skills/` when that is unset.

## Hermes Agent

### Install

1. Install and enable the plugin.

    ```bash
    hermes plugins install NVIDIA/skills/plugins/nvidia-skills --enable
    ```

    Hermes downloads that folder of [NVIDIA/skills](https://github.com/NVIDIA/skills) into `${HERMES_HOME:-~/.hermes}/plugins/nvidia-skills/` and enables it ([Hermes plugins](https://hermes-agent.nousresearch.com/docs/user-guide/features/plugins)), with no clone on your side.
    This command is documented by Hermes but has not yet been run end to end for this release.
    If your Hermes has no `plugins install`, use [the linked install](#hermes-without-plugins-install) instead.

2. Confirm that the plugin is listed.

    ```bash
    hermes plugins list
    ```

    You should see `nvidia-skills` as enabled.

Hermes runs the plugin with its own Python (Hermes 0.19.0 needs 3.11 to 3.13), so the `python3` on your `PATH` does not matter.

**Trust the hooks.**
Hermes has no separate hook-trust prompt: `hermes plugins install --enable`, or `hermes plugins enable`, is your approval, and Hermes treats its plugins folder as part of your own profile.
To read the hooks, see [Where to read the hooks](#where-to-read-the-hooks).

### Check it works

1. Run the doctor for Hermes.

    ```bash
    python3 "${HERMES_HOME:-$HOME/.hermes}/plugins/nvidia-skills/scripts/doctor.py" --host hermes
    ```

    You should see `doctor: healthy` (with the linked install, run the same script from the clone).

2. Start Hermes and send `speed up this pandas groupby on my GPU`.
   The agent should receive a note listing `accelerated-computing-cudf`; [Use it](#use-it) shows how to see the note.

### Turn it off or remove it

- To pause:

    ```bash
    hermes plugins disable nvidia-skills
    ```

- To remove an installed copy:

    ```bash
    hermes plugins remove nvidia-skills
    ```

    `hermes plugins remove` refuses a linked plugin, so for the linked install run `rm "${HERMES_HOME:-$HOME/.hermes}/plugins/nvidia-skills"`, which removes the link only.

- Its data folder is `${HERMES_HOME:-$HOME/.hermes}/plugin-data/nvidia-skills/`.

## Use it

Send these two prompts in a new session of the host where you installed the plugin.

| Prompt | What you should see |
|---|---|
| `speed up this pandas groupby on my GPU` | A note listing `accelerated-computing-cudf` |
| `write a haiku about autumn` | No note: a prompt that is not NVIDIA work is left unchanged |

The note goes to the model, not to your screen, so the agent decides whether to mention it.
To see it, ask in the same session: `Quote the NVIDIA Skill Finder note you received for my last prompt.`
The quote should begin `NVIDIA Skill Finder: these NVIDIA skills may be relevant to this prompt (ranked by match):`, followed by up to three skills, each with a link to [NVIDIA/skills](https://github.com/NVIDIA/skills) at the pinned commit, a line stating that installing one needs your explicit approval, and an install line.

The install line is a suggestion; the plugin never runs it, and the agent should run it only after you approve.
On Claude Code, Codex and Cursor it uses the pinned `npx skills@1.9.0` command and ends with `-y`, so it does not ask again in the terminal; your approval in the conversation is the only confirmation.
On Codex the note also includes the approval question for the agent's reply.
On Hermes it is `hermes skills install NVIDIA/skills/skills/<name>`, which installs the catalog's current version rather than the pinned commit and asks for Hermes's own confirmation.
When every listed skill is already installed, the note omits the approval and install guidance.
Open the link and review the skill before you run it.

## Check your setup with the doctor

Every installed copy of the plugin carries `scripts/doctor.py`, a read-only check of every host it finds on your machine, except with `--fix`, which writes Codex hook trust.
Each host section above gives the `<plugin copy>` path for that host.

```bash
python3 <plugin copy>/scripts/doctor.py
```

- For each host it reports whether the plugin is installed and enabled, and from which marketplace and version.
- It also checks the data folder (mode 0700), the Python version and POSIX file locks, the hooks file, and on Codex how many of the plugin's hooks are trusted.
- Last, it runs the prompt hook in a temporary home: `speed up this pandas groupby on my GPU` must get a note and `write a haiku about autumn` must not.
- Each problem comes with the one command that fixes it, the last line says `doctor: healthy` or `doctor: problems found`, and the exit code is 0 only when healthy.
- The plugin's own code makes no network request and changes nothing, with one exception: `--fix` writes Codex hook trust for the plugin's hooks into Codex's `config.toml`, after printing them.
- To read Codex hook state, a Codex check (the default, or `--host codex`) starts the local `codex app-server` binary unless you pass `--no-codex`.

Options: `--json` prints a machine-readable report, `--host <id>` checks one host, and `--no-codex` skips starting the Codex binary (it then counts the trust entries saved in `config.toml` without checking their hashes).

## Offline self-test

From any copy of the plugin, this checks every host's prompt hook in temporary homes, with no network request and without touching your own plugin data.

```bash
python3 <plugin copy>/scripts/selftest.py
```

You should see four `PASS` lines per host, ending with `selftest: PASS (0 failed)`; the command exits 1 if any check fails.
Add `--prompt "your prompt" --host codex` to print the exact note that host would receive, or `No note: ...`.

## Why hooks need your trust

Skill Finder works through hooks: small commands your agent runs on your machine, as you, at fixed moments such as each time you send a prompt.
Any hook can run arbitrary local code, so every host gives you a point where you decide to allow a plugin's hooks, and a way to read what they run.
Skill Finder's hooks all run one command, `python3 -B scripts/launch.py`, which reads the current prompt, makes no network request and prints either a note or `{}` ([How it works](how-it-works.md#hooks)).
Codex runs trusted hooks outside its sandbox, so it asks you to [review and trust each exact hook definition](https://learn.chatgpt.com/docs/hooks) before it runs; Claude Code, Cursor and Hermes treat installing or enabling the plugin as that decision.

### Where to read the hooks

- **Claude Code:** type `/hooks` in a session.
  The [hooks browser](https://code.claude.com/docs/en/hooks) is read-only, labels each hook with its source, and shows the full command when you select one; you should see three hooks from this plugin (`SessionStart`, `UserPromptSubmit` and `PreToolUse`).
- **Codex:** **Review hooks** when Codex starts, and later `/hooks` in the CLI or **Settings > Hooks** in the desktop app.
- **Cursor:** read `~/.cursor/plugins/local/nvidia-skills/hooks/cursor-hooks.json` before you reopen Cursor.
- **Hermes Agent:** the hooks are listed under `provides_hooks` in `plugin.yaml` (`on_session_start`, `pre_llm_call`, `pre_tool_call`), and `hermes/__init__.py` shows how each calls `scripts/launch.py`.

## Troubleshooting

| What you see | Why, and what to do |
|---|---|
| No note on a prompt | Prompts that are not NVIDIA work get no note by design. Try the first prompt in [Use it](#use-it), and run the [doctor](#check-your-setup-with-the-doctor). |
| No note in Codex, or only in some runs | Codex skips untrusted hooks; `codex exec` skips them without a message. The doctor shows how many are trusted; trust them as in [Codex](#codex), and again if an update changes them. |
| Codex says hooks need review | The count covers every hook Codex has loaded, not only this plugin's three. Review each source before trusting it. |
| No note on Cursor | The note arrives with the turn's first tool result, and the Cursor agent CLI does not run the prompt hook. Try the desktop app (not yet confirmed for this release) with a prompt that makes the agent read a file. |
| No note on Claude Code under managed settings | An organization setting `allowManagedHooksOnly` blocks plugin hooks. Ask your administrator. |
| No note on native Windows | The hooks need POSIX file locks and return `{}`. Use macOS or Linux; WSL 2 is not yet tested. |
| A new NVIDIA skill is never suggested | The catalog is pinned to one commit; skills added later appear when a release moves the pin. |

To see why a prompt did or did not get a note, turn on the local decision log (`stage_log`, see [Options](how-it-works.md#options)) and run `python3 scripts/compass_ctl.py last --data-dir "<plugin data folder>"` from the plugin folder.

### Older Claude Code versions

`claude plugin install ... --marketplace` needs Claude Code 2.1.292 or later.
On an older version, add the marketplace and then install the plugin:

```bash
claude plugin marketplace add NVIDIA/skills
```

```bash
claude plugin install nvidia-skills@nvidia-official
```

That two-command form and `claude plugin list` need Claude Code 2.1.8 or later; on an earlier version, update Claude Code first.

### Claude desktop app limits

- The app's documentation does not describe adding a marketplace from the app, so run `claude plugin marketplace add NVIDIA/skills` once in a terminal if `nvidia-official` is not listed.
- Plugins are not available in WSL sessions or cloud sessions of the desktop app ([desktop](https://code.claude.com/docs/en/desktop)).
- The app's documentation does not say whether it runs plugin hooks; in local sessions on macOS with its bundled Claude Code 2.1.331, all three hooks of this plugin ran.
- The app adds its own `<system-reminder>` text to the first message of a session, and Claude Code passes it to the prompt hook; the plugin removes such blocks before matching, so only your words choose the skills.

### Codex trust written by the doctor

`doctor.py --host codex --fix` prints each hook it will trust, then writes one `[hooks.state."nvidia-skills@nvidia-official:..."]` table per hook into `~/.codex/config.toml` (or `$CODEX_HOME/config.toml`) through the bundled `codex_hook_trust.py`.
It trusts this plugin's three hooks and nothing else.
It is safe to rerun after an update, and on any failure it restores `config.toml` byte for byte.

### Cursor without another host

With no Claude Code or Codex install on this machine, take the plugin from a shallow clone in a new temporary folder, then delete that folder.
Quit Cursor first, run the command, then reopen Cursor.
Each step runs only if the one before it succeeded, and the delete touches only the temporary folder.

```bash
tmp="$(mktemp -d)" && git clone --depth 1 https://github.com/NVIDIA/skills.git "$tmp/skills" && mkdir -p ~/.cursor/plugins/local && cp -R "$tmp/skills/plugins/nvidia-skills" ~/.cursor/plugins/local/nvidia-skills && rm -rf "$tmp"
```

### Cursor updates and team accounts

- To update later, delete `~/.cursor/plugins/local/nvidia-skills` with Cursor closed and copy the new version the same way.
- On a team account, Cursor loads local plugins only if the team admin allows local plugin imports, and an admin can instead add NVIDIA/skills as a team marketplace in the Cursor dashboard.

### Hermes without plugins install

On a Hermes without `plugins install`, link the plugin's `hermes/` folder from a clone instead, and keep the clone, because the link points into it.

```bash
git clone --depth 1 https://github.com/NVIDIA/skills.git
```

```bash
mkdir -p "${HERMES_HOME:-$HOME/.hermes}/plugins"
```

```bash
ln -s "$PWD/skills/plugins/nvidia-skills/hermes" "${HERMES_HOME:-$HOME/.hermes}/plugins/nvidia-skills"
```

```bash
hermes plugins enable nvidia-skills
```

To check this install, run `doctor.py --host hermes` from the clone; to remove it, follow the removal steps in [Hermes Agent](#hermes-agent).
