# Host adapters

An adapter is the only code that knows one coding agent's hook payloads, output JSON, paths and options.
The core (routing, the guard, the post-result channel, the stage log) reads a canonical `compass.event/1` event and returns effects, and never names a host tool or reads a host payload.
Keeping host details in the adapters lets the core stay the same on every host, and adding a host touches only its adapter, its hooks file and its capability row.

## The contract

Each adapter subclasses `base.Adapter` and exports it as `ADAPTER` from `scripts/lib/compass/adapters/<host>.py`.
The host id is the file name with `_` replaced by `-`, so `claude_code.py` serves `--host claude-code`.
The launcher finds adapters by listing this folder, so a `--host` value that names no file is never imported: the call is sniffed and logged as `agent: other` with the raw id in `agent_raw`.

An adapter declares:

- `id`, `name` and `hooks_file` (the file under `hooks/`, or `None` for an in-process shim);
- `capabilities`: whether the host can inject prompt context, block or advise on a tool call, and rescan skills (no adapter emits host tool-approval decisions), plus `advise_channel` and `prompt_channel` (`pre` or `post_result`), `fail_mode`, `timeout_s` per entry, `context_cap` and `tested_versions`;
- `tool_kinds`: host tool name to canonical kind (`shell`, `write`, `edit`, `read`, `patch`, `process`, `other`);
- `paths()` and `options()`: data directory env vars and default, workspace skill folder, skill roots (read only, for the `[installed]` mark), option env prefixes (`CLAUDE_PLUGIN_OPTION_*` on Claude Code and Codex, `CURSOR_PLUGIN_OPTION_*` on Cursor) and whether `<plugin data>/config.json` is read (written by `scripts/compass_ctl.py`; `.claude-plugin/plugin.json` carries no `userConfig`).

An adapter implements, where its host differs from the Claude Code protocol in `base.py`:

- `normalize_in`, or the smaller hooks it calls: `session_id_of`, `cwd_of`, `prompt_of` (the Claude Code adapter removes host `<system-reminder>` blocks there), `call_id_of`, `turn_id_of`, `trigger_of`, `host_version` and `canonical_fields` (the `command`, `workdir`, `path`, `content` and `patch` the core reads);
- the six `render_*` methods, which turn effects into the host's JSON;
- nothing more when the host's prompt hook cannot add context: it declares `prompt_channel: post_result` (as on Cursor), and the core queues the note for the first tool result of the turn (no adapter reads a transcript).

Hosts whose pre-tool hook cannot carry advice beside an allowed call declare `advise_channel: post_result`.
The guard then queues its advice in the session state under the tool-call id (or the turn id), and `entry_post_tool` delivers it once on the matching tool result.
Such a host registers the `post_tool` entry on its tool-result hook.

Every adapter must fail open: a hook error lets the prompt or the tool call continue, and the launcher prints `{}` on any exception.

## Adding a host

1. Write `scripts/lib/compass/adapters/<host>.py` with the class and `ADAPTER = <Class>`; keep the host's undocumented behaviour in its docstring with the version you observed it on.
2. Record the host's payloads, one per entry the host registers, noting whether the key names were captured from a real run or taken from the host's documentation, together with the canonical event and the expected output bytes for each effect list.
3. Add the hooks file under `hooks/` that passes `scripts/launch.py --host <host> --schema 1 <entry>` for every entry, or the in-process shim that builds the adapter directly.
4. Add the host's row to the capability matrix, [`capabilities.json`](capabilities.json) in this folder; no other row changes.
5. Document the tested host version, install steps, hook mapping, capabilities, limits and security notes for the new host.
6. Check the new adapter against this contract and its recorded payloads, and confirm the hooks file and the capability row agree with the adapter.

No edit to `__init__.py`, `launch.py`, `contract.py` or any core module is needed, unless the host's id is new to `KNOWN_HOSTS` (the stage-log and event-schema enum), which lists `claude-code`, `codex`, `cursor` and `hermes`.
