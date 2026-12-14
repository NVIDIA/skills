# nvidia-skills Plugin

## Description:
NVIDIA Skill Finder (nvidia-skills) uses local hooks to match each prompt against a bundled, pinned NVIDIA skills catalog and suggest up to three relevant skills, and it bundles a Finder skill that can query the live catalog and install a skill after user confirmation.

Commercial, research or demonstration readiness: not established from the supplied package.

This plugin is ready for external use

## Owner:
NVIDIA

### License/Terms of Use:
[Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) AND [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/legalcode.en)

## Use Case:
Helps coding agents discover NVIDIA skills for GPU, CUDA, AI agent, training, inference, robotics and simulation work. It suggests up to three matching skills with links and an install command, and the Finder skill helps the user choose and install one. It stays quiet on generic requests without an NVIDIA signal.

### Compatible Agents:
N/A

### Release Management:
**Release Date:** 2026-12-14

**Release URL:** [Plugin](./)

### Deployment Geography for Use:
Global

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
| nvidia-skill-finder | [Verified](./skills/nvidia-skill-finder/skill-card.md) |

### Hooks:
| Hook | Trigger Event | What It Executes | Blocks or Modifies Agent Action |
|---|---|---|---|
| beforeSubmitPrompt handler 1.1 (hooks/cursor-hooks.json) | beforeSubmitPrompt | ./scripts/run-hook.cmd cursor prompt | On each Cursor prompt, this hook routes the prompt locally against the bundled catalog. It returns no context itself; when skills match, it queues the note under the turn's generation ID for delivery with the first tool result. It never blocks the prompt. |
| postToolUse handler 1.1 (hooks/cursor-hooks.json) | postToolUse | ./scripts/run-hook.cmd cursor post_tool | After each Cursor tool call, this hook delivers the turn's queued note once as additional context. It needs a generation ID and a private, writable queue, and it never reads the prompt. |
| postToolUseFailure handler 1.1 (hooks/cursor-hooks.json) | postToolUseFailure | ./scripts/run-hook.cmd cursor post_tool | After a failed Cursor tool call, this hook runs the same post_tool entry and delivers the turn's queued note once if it has not already been delivered. Otherwise it returns an empty result. |
| SessionStart handler 1.1 (hooks/codex-hooks.json) | SessionStart | /bin/sh "${PLUGIN_ROOT}/scripts/run-hook.cmd" codex session_start | On Codex session start, once the user trusts the hook, it sweeps session folders idle for 24 hours. While the stage log is off, it also removes pick records and an unused digest key. On resume and compact it only does housekeeping. |
| sessionStart handler 1.1 (hooks/cursor-hooks.json) | sessionStart | ./scripts/run-hook.cmd cursor session_start | On Cursor session start, this hook sweeps expired session data in the plugin data folder. It does not invoke a GPU probe. |
| SessionStart handler 1.1 (hooks/hooks.json) | SessionStart | (. "${CLAUDE_PLUGIN_ROOT}/scripts/claude-session-start.cmd"); exit 0 | On Claude Code startup, clear, resume or compact, this hook sweeps expired session data. At startup and clear it also asks Claude Code to reload skills. The command always exits 0. |
| UserPromptSubmit handler 1.1 (hooks/codex-hooks.json) | UserPromptSubmit | /bin/sh "${PLUGIN_ROOT}/scripts/run-hook.cmd" codex prompt | On each Codex prompt, once trusted, this hook routes only the current prompt. When skills match, it injects a note of up to three skills as additionalContext, ending with a question asking the user to confirm any install. Otherwise it returns an empty result. |
| UserPromptSubmit handler 1.1 (hooks/hooks.json) | UserPromptSubmit | (. "${CLAUDE_PLUGIN_ROOT}/scripts/claude-prompt.cmd"); exit 0 | On each Claude Code prompt, this hook routes the current prompt locally. When skills match, it returns a note of up to three skills as additionalContext; otherwise it returns an empty result. It fails open and never blocks the prompt. |

### Commands, Rules, and Other Client-Specific Components:
commands (cursor/commands)

### Bundled Dependencies:
Requires Python 3.9 or later and uses only the standard library and its own scripts/lib, with no package installs. It bundles catalog data and model-derived embedding tables (potion-base-8M, bge-base-en-v1.5 vocabulary) without original weights. npx with the skills CLI, Hermes tools, curl and jq, and optionally nvidia-smi are runtime prerequisites used only when invoked.

## Requirements / Dependencies:
Requires API Key or External Credential: No
Credential Type(s): None; the hooks hold no credentials, and on Hermes provider keys stay in the gateway process rather than reaching hook child processes.
Credential Supplied By: Not established from the supplied package.

Do not include secrets in prompts/logs/output or in the package (`plugin.json`, `mcp.json`, headers, env); use least-privilege credentials; rotate keys as appropriate.

**Runtime Environment:** Runs as local hook commands on Claude Code, Codex, Cursor and Hermes Agent. Claude Code, Codex and Cursor need Python 3.9 or later, while Hermes uses its own Python. Codex Cloud does not run the local hooks, and suggestions need no GPU.
**Network Access Required:** The hooks make no network requests and send no telemetry. When an agent invokes the Finder skill, it queries the live catalog through the unpinned skills CLI via npx, with GitHub or the NVIDIA build site as a fallback, or with curl on Hermes. Installing a skill also uses the network, but only after the user chooses to install.
**Subprocess Execution:** Hooks spawn Python processes, and on Hermes each callback runs a child process. Doctor and the Codex trust helper start the local codex app-server unless --no-codex is passed. The Finder skill runs npx, curl, jq and hermes. A GPU probe module can run nvidia-smi, but SECURITY.md says session start does not invoke it, which conflicts with the module docstring.
**File System Access:** The hooks write only to the plugin's private data folder, which is mode 0700 on POSIX and restricted to the owner, SYSTEM and Administrators on Windows, and they refuse links and reparse points. Writes outside it come only from user-run Codex trust helpers and from skill installs.

## Capability and Permission Summary:
**Operations Allowed:**

| Operation | Scope |
|---|---|
| Create | Hooks create a private (0700) plugin data folder with config.json, per-session state and lock files, and, when logging is enabled, a stage log and digest key. User-run helpers can add hook-trust tables to Codex config.toml. After user confirmation, the Finder skill can install new skills globally. |
| Read | Hooks read only the current prompt from the hook payload, plus config.json, the bundled catalog and indexes. They also stat SKILL.md in host skill folders and never read transcripts or chat history. Doctor reads host configs such as Codex config.toml. The Finder skill reads the remote catalog and checks installed skills. |
| Update | Hooks update session state under a lock, tighten data folder permissions, rotate the stage log at 16 MiB, and migrate a former data folder by copying it. compass_ctl and the Cursor compass-config command rewrite config.json. User-run Codex trust helpers rewrite Codex config.toml. |
| Delete | Session start removes plugin session folders idle for 24 hours and, while logging is off, pick records and an unused digest key; log rotation drops the oldest log. compass_ctl config reset deletes config.json, and codex_hook_trust.py remove deletes this plugin's trust tables from Codex config.toml. |
| Execute | Each hook starts a local Python process through a shell launcher. Cursor slash commands have the agent run compass_ctl.py via the Shell tool. The Finder skill runs npx skills, curl, jq and hermes commands to list, search and install skills, with installs only after user confirmation. |
| Search | Hooks search locally: a relevance gate (lexicon and BM25) plus a semantic embedding router rank the bundled, pinned catalog and keep up to three skills. When invoked, the Finder skill searches the live NVIDIA catalog, then falls back to npx skills find or hermes skills search. |
| Web Search | Not established from the supplied package. |

**Changes Host Agent Autonomy:** Hooks run automatically on session start and on every prompt, and on Cursor also after each tool result or failure, injecting or queuing a recommendation note without user action. Codex runs them only after the user trusts each hook, while Claude Code treats install and enable as that decision. The Finder skill allows implicit invocation but installs only after user confirmation.

## Known Technical Limitations:
Notes list at most three skills from the pinned catalog, so newer upstream skills are not suggested until a release moves the pin. Cursor turns without a tool call show no note. Python is needed for automatic recommendations, and Codex Cloud does not run the hooks. The GPU guard is inactive in 2.0.2. If a live catalog lookup fails, the Finder must not name a skill.

## Known Risks and Mitigations:
Risk: Skills and tool descriptions bundled in a plugin can introduce incorrect, misleading, or malicious guidance into the agent's context.
Mitigation: Review and scan the plugin and every component before deployment.

Risk: MCP servers and hooks can execute code and reach external systems with the user's or agent's authority.
Mitigation: Hooks have short timeouts and fail open: on any error the launcher prints an empty result and exits 0. Hermes child processes are bounded by a per-entry deadline.

Risk: The note's install command ends in -y and skips the skills CLI prompt, so an agent allowed to run shell commands could install a suggested skill without a prompt. The Finder skill's live lookup runs the latest unpinned skills package through npx. Catalog descriptions reach the model and are only semi-trusted.
Mitigation: The note says installing needs the user's explicit approval, and the Finder skill tells the agent to ask before running an install. On Hermes the agent should not pass --yes. Host tool permissions remain the control, and the plugin registers no pre-tool callbacks in 2.0.2.

## Disable and Revoke:
Source instructions: run claude plugin disable on Claude Code; on Codex disable the hooks, and before removing the plugin delete the saved trust; turn the plugin off in Cursor's plugin settings; run hermes plugins disable on Hermes. Setting per_prompt_pick to false turns notes off while leaving the plugin installed.
Measured Time to Effect: Not measured (target ≤ 300 s)

## Data Flow and Security:
**Logging and Traceability:** A local stage log is off by default and is enabled with COMPASS_STAGE_LOG or the stage_log option. When enabled, it stores decisions, candidates and scores, and records each prompt only as a keyed HMAC-SHA256 digest. It is kept local, and there is no telemetry.
**Data Persisted by Plugin (PLUGIN_DATA or equivalent):** The data folder keeps options, the skill names suggested in the current session, counters, the Cursor note queue and lock files. Prompt text is never stored, and the optional stage log keeps only keyed digests. Session folders expire after 24 hours of inactivity.
**Data Sent to External Services:** The hooks send nothing out and keep the optional stage log local; they use NVIDIA skills catalog text bundled from a pinned commit. When invoked, the Finder skill fetches public catalog metadata from GitHub or through the skills CLI, and installs retrieve skills that are not distributed with the plugin and carry their own terms.

**Database Name:** No database is used; state is kept as plain files in the plugin data folder, and the hooks never read a chat database.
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
Controls are a fail-open launcher and a private data folder that refuses links, other owners and broad permissions. Prompt text is never stored, and catalog descriptions are truncated to one sentence and 200 characters. Codex requires per-hook trust, and Hermes children run without provider keys. The plugin does not check its own files at run time.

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

**Package validation:** PASSED

**Blocking findings:** 0

**Advisory findings:** 1573

| Recorded check state | Count |
|---|---|
| COMPLETE | 6414 |
| NOT_APPLICABLE | 2627 |
| NOT_REQUESTED | 1099 |
| WARNING | 2108 |

| Reported severity | Findings |
|---|---|
| MEDIUM | 952 |
| LOW | 380 |
| INFO | 241 |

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

Please report quality, risk, security vulnerabilities or AI Concerns privately through the NVIDIA Vulnerability Disclosure Program or by email to NVIDIA PSIRT as described in SECURITY.md, not through a public issue.
