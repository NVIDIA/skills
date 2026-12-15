# nvidia-skills Plugin

## Description:
NVIDIA Skill Finder (nvidia-skills 2.0.2) is a plugin for Claude Code, Codex, Cursor and Hermes Agent that locally matches each prompt against a bundled, pinned NVIDIA skills catalog, adds a short note naming up to three relevant skills with an install command, and bundles a Finder skill that can look up the live catalog.

Commercial, research or demonstration readiness: not established from the supplied package.

This plugin is ready for external use

## Owner:
NVIDIA

### License/Terms of Use:
[Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) AND [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/legalcode.en)

## Use Case:
Helps developers find and install NVIDIA skills for GPU acceleration, CUDA, AI agents, training, inference, robotics, Omniverse, simulation and related workflows. Recommendations appear automatically during work, and users can also invoke the Finder skill directly. It is meant to stay quiet on generic requests.

### Compatible Agents:
Codex

### Release Management:
**Release Date:** 2026-12-15

**Release URL:** [Plugin](./)

### Deployment Geography for Use:
Not established from the supplied package.

## Plugin Package:
**Package Format:** Claude Code plugin, Codex plugin, Cursor plugin
**Manifest Location(s):** .claude-plugin/plugin.json; .codex-plugin/plugin.json; .cursor-plugin/plugin.json
**Package Unit:** Directory
**Client Extension Namespace(s):** Not established from the supplied package.
**Directory Layout:**
```
nvidia-skills/
├── .claude-plugin/
├── .codex-plugin/
├── .cursor-plugin/
├── assets/
├── cursor/
├── docs/
├── evals/
├── hermes/
├── hooks/
├── scripts/
├── skills/  # 1 skill; listed below
└── …  # Other package files
```

## Plugin Components:

### Skills:
| Skill | Verified |
|---|---|
| nvidia-skill-finder | Not verified |

### Hooks:
| Hook | Trigger Event | What It Executes | Blocks or Modifies Agent Action |
|---|---|---|---|
| beforeSubmitPrompt handler 1.1 (hooks/cursor-hooks.json) | beforeSubmitPrompt | ./scripts/run-hook.cmd cursor prompt | On each Cursor prompt, routes only the current prompt against the bundled catalog. A matching note is queued in session state for the turn's generation ID, because this hook cannot return context; otherwise it returns {}. |
| postToolUse handler 1.1 (hooks/cursor-hooks.json) | postToolUse | ./scripts/run-hook.cmd cursor post_tool | After any Cursor tool call, delivers the queued note for that generation once as additional_context on the turn's first tool result, and otherwise returns {}. It reads no prompt or transcript and does not block or grant tools. |
| postToolUseFailure handler 1.1 (hooks/cursor-hooks.json) | postToolUseFailure | ./scripts/run-hook.cmd cursor post_tool | After a failed Cursor tool call, delivers the queued note once if it was not already delivered for that generation, and otherwise returns {}. It does not block tools. |
| SessionStart handler 1.1 (hooks/codex-hooks.json) | SessionStart | /bin/sh "${PLUGIN_ROOT}/scripts/run-hook.cmd" codex session_start | Runs on Codex startup, clear, resume or compact, and only after the user trusts the hook. It sweeps expired session data in the plugin data folder. Codex drops the skill reload output. Sources conflict on whether it runs the GPU probe. |
| sessionStart handler 1.1 (hooks/cursor-hooks.json) | sessionStart | ./scripts/run-hook.cmd cursor session_start | On Cursor session start, sweeps expired session data in the plugin data folder. It does not request a skill rescan, because Cursor scans its own skills. The changelog says the GPU probe is skipped, while the probe module says it runs at session start. |
| SessionStart handler 1.1 (hooks/hooks.json) | SessionStart | (. "${CLAUDE_PLUGIN_ROOT}/scripts/claude-session-start.cmd"); exit 0 | On Claude Code startup, clear, resume or compact, sweeps expired session data. It asks Claude Code to reload skills at startup and clear. The command always exits 0. |
| UserPromptSubmit handler 1.1 (hooks/codex-hooks.json) | UserPromptSubmit | /bin/sh "${PLUGIN_ROOT}/scripts/run-hook.cmd" codex prompt | On each Codex prompt, and only after user trust, routes the current prompt locally against the bundled catalog. A match returns a note of up to three skills as additionalContext, otherwise {}. Setting per_prompt_pick=false suppresses notes. |
| UserPromptSubmit handler 1.1 (hooks/hooks.json) | UserPromptSubmit | (. "${CLAUDE_PLUGIN_ROOT}/scripts/claude-prompt.cmd"); exit 0 | On each Claude Code prompt, removes host system-reminder blocks, then routes the prompt locally. A match returns a note of up to three skills as additionalContext, otherwise {}. The command always exits 0 and fails open. |

### Commands, Rules, and Other Client-Specific Components:
commands (cursor/commands)

### Bundled Dependencies:
The runtime uses only the Python standard library plus bundled scripts/lib code. Bundled data includes the pinned catalog corpus and indexes, and MIT-licensed model-derived embedding and vocabulary tables; the original model weights are not shipped. Optional external tools are the npx skills CLI, Hermes, Windows PowerShell for the Windows launcher, nvidia-smi and the codex binary. Evaluation suites ship but no hook reads them.

## Requirements / Dependencies:
Requires API Key or External Credential: No
Credential Type(s): None; the hooks hold no credentials, and the Hermes child process does not receive provider keys.
Credential Supplied By: None; the hooks hold no credentials, and the Finder catalog request sends no authentication.

Do not include secrets in prompts/logs/output or in the package (`plugin.json`, `mcp.json`, headers, env); use least-privilege credentials; rotate keys as appropriate.

**Runtime Environment:** Runs as local hook commands inside Claude Code, Codex, Cursor and Hermes Agent on the user's machine. Claude Code, Codex and Cursor need Python 3.9 or later for automatic recommendations, and Hermes 0.19.0 needs Python 3.11 to 3.13. Codex Cloud does not run the hooks.
**Network Access Required:** The hooks open no network connections and send no telemetry. When invoked, the Finder skill fetches catalog metadata over HTTPS from GitHub with a 15 second timeout and no redirects. Npx downloads of the skills CLI and installs the user chooses to run also use the network.
**Subprocess Execution:** Hooks start a Python process for launch.py, and Hermes runs it with subprocess.run. codex_hook_trust.py and doctor.py start codex app-server. Sources conflict on whether session start still runs nvidia-smi with a 2 second timeout. The Finder skill's commands invoke python3, npx and hermes.
**File System Access:** State lives in a host-specific plugin data folder, which COMPASS_DATA_DIR can override. Folders are kept at 0700 and the log at 0600, and links are not followed. The Finder skill writes an optional snapshot to a caller-chosen scratch path. Confirmed installs write skill files globally or into the active profile.

## Capability and Permission Summary:
**Operations Allowed:**

| Operation | Scope |
|---|---|
| Create | Hooks create a private data folder holding per-session state, suggested-skill lists and lock files. When enabled, the stage log adds a log file and a digest key. compass_ctl.py writes config.json. The Finder skill may write a catalog snapshot to scratch. User-run helpers write Codex trust tables into config.toml. Confirmed installs add skills. |
| Read | Prompt hooks read only the current prompt from the host payload, never transcripts or chat history. They also read the bundled catalog and indexes and the data-folder config and state. Host skill folders get only a read-only stat. Helpers read the stage log and Codex config.toml. The Finder skill reads the remote catalog (up to 8 MiB) or a local snapshot. |
| Update | Hooks update session counters and queued Cursor notes under a file lock, tighten data folder permissions to 0700, and append to and rotate the stage log when enabled. compass_ctl.py config set or unset rewrites config.json. Codex trust helpers rewrite config.toml, but only when the user runs them. |
| Delete | Session start deletes session folders idle for 24 hours. While the stage log is off, it also deletes pick records and an unused digest key. Log rotation drops old copies. compass_ctl.py config reset deletes config.json, and codex_hook_trust.py remove deletes the plugin's trust tables from config.toml. |
| Execute | Hooks run a local Python 3 launcher, and Hermes runs it as a child process. Cursor commands have the agent run compass_ctl.py through Shell. The Finder skill runs its catalog search script and, after human confirmation, npx skills add or hermes skills install. The doctor can start codex app-server. |
| Search | Hooks rank the bundled, pinned catalog against the current prompt locally using a relevance gate, BM25 and embedding indexes, and keep up to three skills, with no LLM call or network request. The Finder skill ranks the live catalog locally by keyword and returns up to six matches. |
| Web Search | No general web search is described. The hooks make no network calls. When invoked, the Finder skill queries only the live NVIDIA skills catalog, through GitHub URLs or the skills CLI list command. |

**Changes Host Agent Autonomy:** Hooks run automatically on session start and prompt submit on every host, and Cursor also runs them after tool calls, to inject recommendation notes and do housekeeping. Codex runs them only after the user trusts each hook. Claude Code, Cursor and Hermes treat installing or enabling the plugin as that decision. The Finder skill allows implicit invocation. Skill installs need human confirmation. A GPU guard entry exists in code but is off by default.

## Known Technical Limitations:
Automatic notes cover only skills in the pinned catalog snapshot, and routing abstains on over-budget or failure. On Cursor a note needs a tool call in the turn. Codex silently skips untrusted hooks in headless runs. The plugin does not check its own files at run time. Sources conflict on whether the GPU probe still runs at session start, while the GPU guard is documented as inactive in 2.0.2. If the live lookup fails, the Finder skill names no slug, and new installs may need an agent reload.

## Known Risks and Mitigations:
Risk: Skills and tool descriptions bundled in a plugin can introduce incorrect, misleading, or malicious guidance into the agent's context.
Mitigation: Review and scan the plugin and every component before deployment.

Risk: MCP servers and hooks can execute code and reach external systems with the user's or agent's authority.
Mitigation: Hook trust stays with the host, and Codex ties per-hook trust to a hash. Hook commands run python3 -B so no bytecode is written, and hooks fail open. Helpers that change Codex config.toml run only on user request and roll back their own write on failure.

Risk: The suggested install command ends in -y, so an agent allowed to run shell commands could install a suggested skill without the skills CLI prompt. Live lookups through npx run the latest unpinned skills package. The Hermes install takes the current, unpinned skill version. Catalog descriptions reach the model and could carry injected instructions.
Mitigation: Notes say installs need the user's explicit approval, and the Finder skill tells the agent to install only after human confirmation in the conversation. Host tool permissions remain the control, and no pre-tool callbacks are registered. Hermes scans skills and asks for its own confirmation. Catalog text is treated as data and truncated in notes.

## Disable and Revoke:
Source instructions are host-specific. On Claude Code, run claude plugin disable or uninstall. On Codex, disable the hooks, and before removal delete the saved trust first because codex plugin remove leaves it. On Cursor, turn the plugin off in plugin settings. On Hermes, run hermes plugins disable. Setting per_prompt_pick=false stops notes while leaving the plugin installed.
Measured Time to Effect: Not measured (target ≤ 300 s)

## Data Flow and Security:
**Logging and Traceability:** An optional local stage log (stage-log.jsonl) is off by default and is turned on with COMPASS_STAGE_LOG=1 or the stage_log option. Records hold the decision, candidate skills, scores and a keyed HMAC-SHA256 prompt digest, never prompt text. The log rotates and is never sent anywhere.
**Data Persisted by Plugin (PLUGIN_DATA or equivalent):** The plugin persists config.json options and per-session state: suggested skill names, counters, queued Cursor notes and a lock file. When enabled, it also keeps a stage log with HMAC prompt digests. It never stores prompt text. Session folders expire after 24 hours of inactivity. The Finder skill may keep a catalog snapshot for the task.
**Data Sent to External Services:** The hooks send nothing off the machine, and the optional stage log stays local. When invoked, the Finder skill makes a GET request for the public NVIDIA skills catalog metadata and matches the query locally, so the query is not sent. Npx downloads of the skills CLI and user-confirmed installs retrieve external materials governed by their own terms. The bundled catalog text comes from a pinned NVIDIA/skills commit.

**Database Name:** No database is used. The plugin reads bundled catalog and index files, keeps JSON state files in its data folder, and may keep a JSON catalog snapshot file. It never reads a host chat database.
**Database Type**
**☐ Commercial**
**☐ Confidential**
**☐ Internal**
**☐ Open-Source**
**☐ Proprietary**
**☐ Public**
**☐ Regulated**
**☑ None**

**Security Controls**
The data folder is private: 0700 on POSIX, and limited to owner, SYSTEM and Administrators on Windows. Broader access and reparse points are refused, and session ids are sanitized. Catalog descriptions are truncated, and hooks fail open. The Finder skill refuses redirects, caps catalog size and validates records. The GPU guard is described as a steer, not a security control.

**Exposure to Threats**
**☑ External API/Connector/Service**
**☐ Internal API/Connector/Service**
**☐ Agent-to-Agent Inbound**
**☐ Unattended / Scheduled Execution**
**Exceptions:** Not established from the supplied package.

## Testing Completed:
**☑ Plugin Static Analysis / Scan**
**☐ MCP Server Security Review**
**☐ Dependency / SBOM Review**
**☐ Network Security**
**☐ Product Security**

Evaluation: Self-assessed; completed; 32 tasks; 32 with-plugin attempts; 32 baseline attempts.

**Package validation:** PASSED

**Blocking findings:** 0

**Advisory findings:** 1654

| Recorded check state | Count |
|---|---|
| COMPLETE | 6398 |
| NOT_APPLICABLE | 2628 |
| NOT_REQUESTED | 1099 |
| WARNING | 2123 |

| Reported severity | Findings |
|---|---|
| MEDIUM | 1045 |
| LOW | 369 |
| INFO | 240 |

[Benchmark results](./BENCHMARK.md)

## Plugin Version(s):
**Version:** 2.0.2
**Signing Identifier:** Not recorded for this generated card.
**Content Digest:** N/A
**Signature / Provenance:** Whole-plugin signature file: [plugin.oms.sig](./plugin.oms.sig).

## Reference(s):
- [Plugin](./)

## Ethical Considerations:
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications.  Developers should work with their internal team to ensure this plugin meets requirements for the relevant industry and use case and addresses unforeseen product misuse.

Please report quality, risk, security vulnerabilities or AI Concerns privately, not as public issues, through the NVIDIA Vulnerability Disclosure Program or NVIDIA PSIRT, leaving out credentials and confidential prompt text.
