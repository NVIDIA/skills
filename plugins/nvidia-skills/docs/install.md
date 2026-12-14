# Install and use

Use this guide to install NVIDIA Skill Finder in a local project, check that your agent receives a recommendation, and turn off the plugin when you no longer need it.

## Pick your host

- [Claude Code](#claude-code) covers the CLI and local Claude Desktop Code sessions on macOS.
- [Codex](#codex) covers the CLI and local projects in Codex Desktop.
- [Cursor](#cursor) covers the desktop Agent and plugin sources allowed by your account.
- [Hermes Agent](#hermes-agent) covers installing from GitHub and linking a reviewed checkout.

## Before you start

- On macOS and Linux, install Python 3.9 or later on the path your agent gives its hooks.
  Hermes Agent uses its own Python.
- For native Windows, use Claude Code 2.1.295 or later with Python 3.9 or later. In PowerShell, run `py -3 --version` to check the Windows Python launcher. The hooks can also use a Python installation that provides `python.exe` on PATH. A Microsoft Store shortcut alone cannot run them. The native launcher uses the Windows PowerShell included with Windows to collect the hook’s response. If policy blocks that executable, the agent can still continue. Git Bash is optional.
- The examples use the default configuration folders and the 2.0.2 cache path.
  If you set `CLAUDE_CONFIG_DIR` or `CODEX_HOME`, use the configured folder where the examples show `~/.claude` or `~/.codex`.
  Use the version reported by your host if it differs from the example.
- Use one copy of the plugin per host to avoid duplicate recommendations.
- Without Python, you can still ask the bundled Finder skill directly on hosts that load skills. In Claude Code, enter `/nvidia-skills:nvidia-skill-finder` followed by your question. In Codex, select `nvidia-skill-finder` from the skills picker.
- Skill suggestions run locally and need no GPU.
  Your agent and skill installation may need a network connection.

## Claude Code

### Install

1. Install the plugin from the [NVIDIA/skills](https://github.com/NVIDIA/skills) marketplace

    ```bash
    claude plugin install nvidia-skills --marketplace NVIDIA/skills
    ```

    Claude Code adds the `nvidia-official` marketplace and installs the plugin, with no clone on your side.
    You should see a message that `nvidia-skills@nvidia-official` was installed.
    This form needs Claude Code 2.1.292 or later; on an older version, use [the two-command install](#older-claude-code-versions).

2. Confirm that the plugin is listed

    ```bash
    claude plugin list
    ```

    You should see `nvidia-skills@nvidia-official` with scope `user` and status enabled.

**Claude Desktop:** Open the **Code** tab and start a local session on macOS.

You can reuse the CLI installation or open **+ > Plugins > Browse plugins > On this computer > nvidia-official**, then choose **NVIDIA Skills**.
Review the workspace and plugin prompts before continuing, then open a fresh local Code session. [Claude Desktop setup details](#claude-desktop-app-limits)

**Trust the hooks.**
Claude Code has no separate hook-trust step: installing and enabling the plugin is your approval, and its hooks run from the next session you start.

To read them first, see [Where to read the hooks](#where-to-read-the-hooks).

### Check it works

1. Run the doctor for Claude Code

    ```bash
    python3 ~/.claude/plugins/cache/nvidia-official/nvidia-skills/2.0.2/scripts/doctor.py --host claude-code
    ```

    In Windows PowerShell, use `py -3 "$HOME/.claude/plugins/cache/nvidia-official/nvidia-skills/2.0.2/scripts/doctor.py" --host claude-code`.

    Look for `doctor: healthy`
    The data folder may be absent until the first session.

2. Start a new session with `claude` in your project and ask `How can I speed up this pandas groupby on my GPU?`.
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

Use Codex CLI or open a local project in Codex Desktop.
If you use the Codex IDE extension, open the project in the CLI to run plugin hooks. [Codex plugin availability](https://learn.chatgpt.com/docs/plugins)

### Install

1. Add the NVIDIA/skills marketplace

    ```bash
    codex plugin marketplace add NVIDIA/skills
    ```

2. Install the plugin

    ```bash
    codex plugin add nvidia-skills@nvidia-official
    ```

3. Confirm that the plugin is listed

    ```bash
    codex plugin list
    ```

    You should see `nvidia-skills@nvidia-official` with status `installed, enabled`.

In the CLI you can also type `/plugins` to open the plugin browser and install it from `nvidia-official`.

### Install in Codex Desktop

1. Open **Codex** in the ChatGPT desktop app and open a local project.
2. Open **Plugins**, choose **NVIDIA Official**, and install or enable **NVIDIA Skills**.
   If the marketplace is missing, add it with the CLI command above, or open a local checkout of [NVIDIA/skills](https://github.com/NVIDIA/skills) to use its repository marketplace.
   If your workspace restricts plugin sources, ask your administrator which installation route is available.
3. Review the hooks as described below, then start a new chat in the local project. [Codex plugins](https://learn.chatgpt.com/docs/plugins)

### Trust the hooks

Codex runs a plugin's hooks only after you trust them, and installing the plugin does not grant that trust ([why](#why-hooks-need-your-trust)).
Trust is tied to a hash of each hook, so you may need to trust the hooks again after a plugin update that changes them.

1. In the CLI, start `codex` in your project and choose **Review hooks** when prompted.
   In Codex Desktop, open **Review hooks** in the chat or **Settings > Hooks**.
2. Review `SessionStart` and `UserPromptSubmit` from `nvidia-skills`.
   Each starts the shared launcher in `scripts/run-hook.cmd`.
   Trust the hooks to enable them.

**Trust all and continue** also trusts other plugins' waiting hooks, so use it only if you have reviewed them all.
Later, `/hooks` in the CLI, or **Settings > Hooks** in the desktop app, shows the same list.

**Headless use (`codex exec`).**
`codex exec` and other headless setups skip untrusted hooks without a message.
There, let the doctor trust this plugin's two hooks:

```bash
python3 ~/.codex/plugins/cache/nvidia-official/nvidia-skills/2.0.2/scripts/doctor.py --host codex --fix
```

Look for `trusted by --fix: 2 of 2 hooks` or `2 of 2 hooks trusted` if the hooks were already trusted.
[Codex trust written by the doctor](#codex-trust-written-by-the-doctor) explains exactly what it writes.

### Check it works

1. Run the doctor for Codex.

    ```bash
    python3 ~/.codex/plugins/cache/nvidia-official/nvidia-skills/2.0.2/scripts/doctor.py --host codex
    ```

    You should see a `hook trust` line saying `2 of 2 hooks trusted`, and `doctor: healthy`.

2. In a fresh local chat in Codex Desktop or the CLI, ask `How can I speed up this pandas groupby on my GPU?`.
   Look for `accelerated-computing-cudf` in the Skill Finder note.
   In a second fresh chat, ask for an autumn haiku and confirm that it receives no Skill Finder note. [Check the note](#use-it)

### Turn it off or remove it

- To pause the hooks, disable them in `/hooks`.
  To suppress recommendations for one session, start Codex with:

    ```bash
    CLAUDE_PLUGIN_OPTION_PER_PROMPT_PICK=false codex
    ```

- To remove, delete the saved trust first and then the plugin, because `codex plugin remove` leaves the trust in `config.toml`.

    1. Remove the saved trust.
       You should see `"tables_removed": 2` if the hooks were trusted.

        ```bash
        python3 ~/.codex/plugins/cache/nvidia-official/nvidia-skills/2.0.2/scripts/codex_hook_trust.py remove --plugin nvidia-skills@nvidia-official
        ```

    2. Once that succeeds, remove the plugin.

        ```bash
        codex plugin remove nvidia-skills@nvidia-official
        ```

    3. If `~/.codex/plugins/data/nvidia-skills-nvidia-official/` remains, you can delete that one folder.

- `codex plugin marketplace remove nvidia-official` removes the marketplace and every plugin installed from it.

## Cursor

Use Cursor Desktop and choose an installation route that your account allows.
The GitHub marketplace and local-copy routes work without Claude Code.

### Install from the NVIDIA marketplace

If your Cursor account allows GitHub marketplaces, add the NVIDIA marketplace with Cursor CLI:

```bash
cursor-agent plugin marketplace add https://github.com/NVIDIA/skills.git &&
  cursor-agent plugin marketplace list
```

In Cursor Desktop, open **Customize > Plugins > Browse Marketplace**, select **nvidia-official**, and install **NVIDIA Skills**.
After installation, confirm that `nvidia-skills` appears under **Customize > Plugins**.

You can also add the marketplace in Cursor Desktop by choosing **Add Marketplace > Import from GitHub**, entering `https://github.com/NVIDIA/skills.git`, and selecting **User** scope.
If your organization manages marketplace access, choose the source your administrator provides or use the Claude Code import below if your account permits it. [Cursor plugin documentation](https://cursor.com/docs/plugins)

### Import from Claude Code

If you use Claude Code and your Cursor account allows third-party imports, install the plugin from the NVIDIA marketplace:

```bash
claude plugin install nvidia-skills --marketplace NVIDIA/skills
```

If your Claude Code version lacks the `--marketplace` option, use the [two-command install for older versions](#older-claude-code-versions).

1. In Cursor, open **Cursor Settings > Agents > Third-Party Imports** and turn on **Include Third-Party Plugins, Skills, and Other Configs** if your account permits it.
2. Reopen the window and confirm that `nvidia-skills` appears as **Imported** under **Customize > Plugins**.

### Install a local copy from GitHub

If your Cursor account allows local plugins, you can copy the plugin from GitHub into Cursor’s local plugins folder.
Quit Cursor before copying the plugin, and if the destination already exists, follow the [update steps](#cursor-updates-and-team-accounts) before proceeding.

Run these commands from a directory where you can create a new checkout:

```bash
git clone --depth 1 https://github.com/NVIDIA/skills.git nvidia-skills-cursor-source &&
  mkdir -p "$HOME/.cursor/plugins/local" &&
  test ! -e "$HOME/.cursor/plugins/local/nvidia-skills" &&
  test ! -L "$HOME/.cursor/plugins/local/nvidia-skills" &&
  cp -R nvidia-skills-cursor-source/plugins/nvidia-skills "$HOME/.cursor/plugins/local/nvidia-skills"
```

Reopen Cursor and confirm that `nvidia-skills` is enabled under **Customize > Plugins**.
On a managed account, your administrator can tell you whether local plugins or a team marketplace are available.

### Check it works

1. Confirm that `nvidia-skills` is enabled in **Customize > Plugins**.
   For a Claude Code import, use the **Imported** listing and the Agent check below.
   The Cursor doctor checks installs under `~/.cursor/plugins/local/`.
   For that route, run:

    ```bash
    python3 ~/.cursor/plugins/local/nvidia-skills/scripts/doctor.py --host cursor
    ```

    Check the `installed` and `hooks` results.
    If the routing dry run fails, run the [offline self-test](#offline-self-test) from the same copy and use the two Agent prompts below to verify what Cursor receives.

2. In a new Agent chat, ask Cursor to read a file in the project and help speed up a pandas groupby on your GPU.
   Look for `accelerated-computing-cudf` in the Skill Finder recommendation.
   In a separate chat, ask Agent to read the same file and write an autumn haiku.
   That turn should contain no Skill Finder recommendation.
   Cursor delivers the note with the first tool result, so include the file read in both prompts.

### Turn it off or remove it

- To pause, turn it off in Cursor's plugin settings.
- To stop importing the plugin, turn it off in Cursor if available, or disable the plugin for the project in Claude Code.
- To remove a local copy, uninstall it in Cursor, or close Cursor and move `~/.cursor/plugins/local/nvidia-skills` to the Trash.

- Its data folder is `$CURSOR_PLUGIN_DATA`, or `~/.cursor/plugins/data/nvidia-skills/` when that is unset.

## Hermes Agent

### Install from GitHub

Open a terminal for the Hermes profile where you want to use the plugin, then install and enable it.

```bash
hermes plugins install NVIDIA/skills/plugins/nvidia-skills --enable
```

Hermes scans the GitHub package before installing it, which may pause the install for interactive review.
Review the findings and proceed only if your plugin policy permits it and the installer offers a confirmation. [Hermes plugin installation](https://hermes-agent.nousresearch.com/docs/user-guide/features/plugins)

Run `hermes plugins list` in the same profile and look for `nvidia-skills` with the installed version and enabled status.
For a reviewed checkout that your profile permits you to link, follow the [linked install steps](#hermes-without-plugins-install).

### Check it works

In a new Hermes session, ask how to speed up a pandas groupby on your GPU and look for the `accelerated-computing-cudf` recommendation.
Run the unrelated control in a second session. [Check the recommendation](#use-it)

If the doctor reports the plugin as disabled while `hermes plugins list` shows it enabled, use the native list and the prompt check to confirm the active profile.
The doctor can misread the configuration when another top-level section follows `plugins`.

### Turn it off or remove it

- To pause:

    ```bash
    hermes plugins disable nvidia-skills
    ```

- To remove an installed copy:

    ```bash
    hermes plugins remove nvidia-skills
    ```

    For a linked install, disable the plugin first.
    Remove the link with the command below.
    Your checkout stays on disk.

    ```bash
    link="${HERMES_HOME:-$HOME/.hermes}/plugins/nvidia-skills"
    test -L "$link" && rm "$link"
    ```

- Hermes keeps plugin data under `${HERMES_HOME:-$HOME/.hermes}/plugin-data/nvidia-skills/`.

## Use it

Try each prompt in a fresh session of the host where you installed the plugin.
In Cursor, include a file read on both turns to exercise the same hook.

| Prompt | What you should see |
|---|---|
| `How can I speed up this pandas groupby on my GPU?` | A note listing `accelerated-computing-cudf` |
| `Write a haiku about autumn.` | No Skill Finder note |

Your agent receives the recommendation as context and may leave it out of its reply, so ask what NVIDIA Skill Finder suggested on the previous turn if you do not see it.
The note identifies matching skills and links to the catalog snapshot used for the recommendation.
When a skill is missing, the note may also include an install command for your review.

The prompt hook supplies the recommendation, and your agent asks for approval before installing a skill.
On Claude Code, Codex, and Cursor, a suggested install command pins the installer and skill revision and can skip terminal confirmation.
On Hermes, the skill installer fetches the current catalog version and asks for confirmation in the terminal.

## Check your setup with the doctor

Each plugin copy includes `scripts/doctor.py`, which checks the hosts it can detect on your machine.
Use the install path for your host in place of the example path below, or use the host-specific command earlier in this guide.

```bash
plugin_dir="/path/to/installed/nvidia-skills"
python3 "$plugin_dir/scripts/doctor.py"
```

- For each host it reports whether the plugin is installed and enabled, and from which marketplace and version.
- It also checks the data folder (mode 0700), the Python version and POSIX file locks, the hooks file, and on Codex how many of the plugin's hooks are trusted.
- Last, it runs the prompt hook in a temporary home: `speed up this pandas groupby on my GPU` must get a note and `write a haiku about autumn` must not.
- Each problem comes with the one command that fixes it, the last line says `doctor: healthy` or `doctor: problems found`, and the exit code is 0 only when healthy.
- The doctor runs locally, and it changes Codex hook trust only when you pass `--fix`.
- To read Codex hook state, a Codex check (the default, or `--host codex`) starts the local `codex app-server` binary unless you pass `--no-codex`.

Options: `--json` prints a machine-readable report, `--host <id>` checks one host, and `--no-codex` skips starting the Codex binary (it then counts the trust entries saved in `config.toml` without checking their hashes).

## Offline self-test

From any copy of the plugin, this checks every host's prompt hook in temporary homes, with no network request and without touching your own plugin data.

```bash
plugin_dir="/path/to/installed/nvidia-skills"
python3 "$plugin_dir/scripts/selftest.py"
```

You should see four `PASS` lines per host, ending with `selftest: PASS (0 failed)`; the command exits 1 if any check fails.
Add `--prompt "your prompt" --host codex` to print the exact note that host would receive, or `No note: ...`.

## Why hooks need your trust

Skill Finder works through hooks: small commands your agent runs on your machine, as you, at fixed moments such as each time you send a prompt.
Any hook can run arbitrary local code, so every host gives you a point where you decide to allow a plugin's hooks, and a way to read what they run.
Skill Finder passes each hook event to `scripts/launch.py` using Python 3. It processes the event locally and returns its response as JSON. [How it works](how-it-works.md#hooks).
Codex runs trusted hooks outside its sandbox, so it asks you to [review and trust each exact hook definition](https://learn.chatgpt.com/docs/hooks) before it runs; Claude Code, Cursor and Hermes treat installing or enabling the plugin as that decision.

### Where to read the hooks

- **Claude Code:** type `/hooks` in a session.
  The [hooks browser](https://code.claude.com/docs/en/hooks) is read-only, labels each hook with its source, and shows the full command when you select one; you should see two hooks from this plugin (`SessionStart` and `UserPromptSubmit`).
- **Codex:** **Review hooks** when Codex starts, and later `/hooks` in the CLI or **Settings > Hooks** in the desktop app.
- **Cursor:** read `hooks/cursor-hooks.json` in the Claude Code cache for an import or in `~/.cursor/plugins/local/nvidia-skills/` for a local copy.
- **Hermes Agent:** the hooks are listed under `provides_hooks` in `plugin.yaml` (`on_session_start` and `pre_llm_call`), and `hermes/__init__.py` shows how each calls `scripts/launch.py`.

## Troubleshooting

| What you see | Why, and what to do |
|---|---|
| No note on a prompt | Prompts that are not NVIDIA work get no note by design. Try the first prompt in [Use it](#use-it), and run the [doctor](#check-your-setup-with-the-doctor). |
| No note in Codex, or only in some runs | Codex skips untrusted hooks; `codex exec` skips them without a message. The doctor shows how many are trusted; trust them as in [Codex](#codex), and again if an update changes them. |
| Codex says hooks need review | The count covers every hook Codex has loaded, not only this plugin's two. Review each source before trusting it. |
| No note in Cursor Desktop | Confirm that the plugin is enabled, then ask Agent to read a file before answering. The first tool result can deliver the note once if Cursor supplied a generation ID and the plugin data folder is private and writable. With a refused folder, the edit still proceeds and the note is skipped. |
| No note on Claude Code under managed settings | An organization setting `allowManagedHooksOnly` blocks plugin hooks. Ask your administrator. |
| No note in Claude Code on Windows | Run `py -3 --version` in the shell that starts Claude. Use the Claude Code doctor command above to check routing and the plugin data folder. |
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

- Open a local Code session on macOS.
  The desktop app uses the same plugin settings as the Claude Code CLI for local sessions.
- If the NVIDIA marketplace is missing, run `claude plugin marketplace add NVIDIA/skills` in a terminal.
- Use the CLI install above, or open **+ > Plugins > Browse plugins** from the prompt box in a local Code session.
  Under **On this computer**, open **nvidia-official** and select **NVIDIA Skills**.
  [Claude Code on desktop](https://code.claude.com/docs/en/desktop)

### Codex trust written by the doctor

`doctor.py --host codex --fix` prints each hook it will trust, then writes one `[hooks.state."nvidia-skills@nvidia-official:..."]` table per hook into `~/.codex/config.toml` (or `$CODEX_HOME/config.toml`) through the bundled `codex_hook_trust.py`.
It trusts this plugin's two hooks.
If a hook changes during review, the doctor stops. Rerun it to review the new commands and hashes.
If verification fails after the write, the doctor restores its previous configuration unless another process has edited the file.

### Cursor updates and team accounts

- To update a local copy, close Cursor and move the existing `~/.cursor/plugins/local/nvidia-skills` folder to the Trash, then repeat the [GitHub installation steps](#install-a-local-copy-from-github) from a fresh directory.
- On a team account, Cursor loads local plugins only if the team admin allows local plugin imports, and an admin can instead add NVIDIA/skills as a team marketplace in the Cursor dashboard.

### Hermes without plugins install

If your Hermes profile permits local plugins, you can link the plugin from a reviewed NVIDIA/skills checkout.
Keep the checkout on disk while the install is linked, and use the same Hermes profile for install, prompt checks, and removal.
For a named or sticky profile, find its directory with `hermes profile show <name>` and set `HERMES_HOME` to that directory before creating the link. [Hermes profiles](https://hermes-agent.nousresearch.com/docs/user-guide/profiles)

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

Run `hermes plugins list` to confirm the linked copy is enabled, then follow the prompt and removal steps under [Hermes Agent](#hermes-agent).

[Back to NVIDIA Skill Finder](../README.md) · [How it works](how-it-works.md)
