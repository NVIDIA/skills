# nvidia-skills Plugin

This card records version 2.0.2. The [changelog](CHANGELOG.md) and [install guide](docs/install.md) describe the hooks in 2.0.2.

## Description:
NVIDIA Skills recommends relevant NVIDIA skills through local prompt matching and live catalog discovery, with human-confirmed skill installation.

Commercial, research or demonstration readiness: not established from the supplied package.

This plugin is ready for external use

## Owner:
NVIDIA

### License/Terms of Use:
[Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) AND [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/legalcode.en)

## Use Case:
Helps coding-agent users discover and install relevant NVIDIA skills for GPU acceleration, AI, data workflows, robotics and simulation, with local contextual recommendations.

### Compatible Agents:
Declared integrations: Claude Code, Codex, Cursor, and Hermes Agent. See the installation guide for host and platform limitations.

### Release Management:
**Release URL:** [Plugin](./)

### Deployment Geography for Use:
Global

## Plugin Package:
**Package Format:** Claude Code plugin, Codex plugin, Cursor plugin, Hermes Agent plugin
**Manifest Location(s):** .claude-plugin/plugin.json; .codex-plugin/plugin.json; .cursor-plugin/plugin.json; plugin.yaml; hermes/plugin.yaml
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

**Agents:** None declared. **MCP servers:** None declared.

### Skills:
| Skill | Verified |
|---|---|
| nvidia-skill-finder | [Verified](./skills/nvidia-skill-finder/skill-card.md) |

### Hooks:
| Hook | Trigger Event | What It Executes | Blocks or Modifies Agent Action |
|---|---|---|---|
| beforeSubmitPrompt handler 1.1 (hooks/cursor-hooks.json) | beforeSubmitPrompt | ./scripts/run-hook.cmd cursor prompt | Defaults to enabled prompt matching and queues relevant recommendations for one-time delivery after the first tool result, rather than injecting prompt-time context. Missing prompt, session or turn identifiers prevents a note; it never blocks submission. Delivery requires a private writable queue. |
| postToolUse handler 1.1 (hooks/cursor-hooks.json) | postToolUse | ./scripts/run-hook.cmd cursor post_tool | After tool use, consumes the turn's recommendation note once, injecting pending text into tool-result context. Without a session identifier or pending text it has no effect; it reads no prompt or chat history. |
| postToolUseFailure handler 1.1 (hooks/cursor-hooks.json) | postToolUseFailure | ./scripts/run-hook.cmd cursor post_tool | After tool failure, uses the same handler to deliver the turn's recommendation once. Requires a session identifier and pending text; tool failure does not prevent delivery, and no prompt or chat history is read. |
| SessionStart handler 1.1 (hooks/codex-hooks.json) | SessionStart | /bin/sh "${PLUGIN_ROOT}/scripts/run-hook.cmd" codex session_start | Sweeps session folders inactive for 24 hours except the starting session. Logging is optional; resume and compact only run housekeeping. Codex renders the reload request as empty output. |
| sessionStart handler 1.1 (hooks/cursor-hooks.json) | sessionStart | ./scripts/run-hook.cmd cursor session_start | Sweeps inactive session data except the starting session. Logging is optional; resume and compact perform housekeeping. Cursor returns empty startup context and requests no skill rescan or download. |
| SessionStart handler 1.1 (hooks/hooks.json) | SessionStart | (. "${CLAUDE_PLUGIN_ROOT}/scripts/claude-session-start.cmd"); exit 0 | Sweeps session folders inactive for 24 hours except the starting session, and optionally logs metadata. Normal starts request skill reload without context; resume and compact stop after housekeeping. No workspace installation occurs. |
| UserPromptSubmit handler 1.1 (hooks/codex-hooks.json) | UserPromptSubmit | /bin/sh "${PLUGIN_ROOT}/scripts/run-hook.cmd" codex prompt | Enabled by default, locally routes only the current prompt and adds relevant recommendations as model context without blocking submission. No match leaves the turn unchanged; per_prompt_pick=false suppresses notes. Missing skills trigger install guidance and a human-confirmation question, not execution. |
| UserPromptSubmit handler 1.1 (hooks/hooks.json) | UserPromptSubmit | (. "${CLAUDE_PLUGIN_ROOT}/scripts/claude-prompt.cmd"); exit 0 | Enabled by default, locally routes the current prompt and adds relevant recommendations as model context, leaving unmatched turns unchanged. Removes complete host reminder blocks before matching; per_prompt_pick=false suppresses notes. It never blocks submission or runs installation commands; missing skills trigger human-confirmation guidance. |
| Hermes session start | on_session_start | hermes/__init__.py → scripts/launch.py (session_start) | Performs session cleanup; errors fail open. |
| Hermes prompt processing | pre_llm_call | hermes/__init__.py → scripts/launch.py (prompt) | Adds skill recommendations to model context; does not install skills. |

On native Windows, Codex uses the `commandWindows` dispatcher declared in `hooks/codex-hooks.json` to run the same entries.

### Commands, Rules, and Other Client-Specific Components:
Cursor provides `/compass-last` and `/compass-config`. Optional helpers inspect the installation and manage Codex hook trust when explicitly invoked.

### Bundled Dependencies:
Hooks use Python's standard library, bundled code, catalog indexes, vocabulary, embeddings and weights. Separate discovery workflows use npx or Hermes plus curl and jq or Python shell filters; Hermes source filtering needs version 0.22 or a documented fallback.

## Requirements / Dependencies:
Requires API Key or External Credential: No plugin-specific credential is required for hook processing.
Credential Type(s): None for hooks; host or external-service authentication depends on the selected workflow.
Credential Supplied By: User or host administrator, when required.

Do not include secrets in prompts/logs/output or in the package (`plugin.json`, `mcp.json`, headers, env); use least-privilege credentials; rotate keys as appropriate.

**Runtime Environment:** Hooks require local Python 3.9 or later on macOS, Linux or native Windows; no GPU is required. Windows launchers can use `py -3`; Windows state uses native ACL checks and locks instead of POSIX permissions and locks. Hermes uses its own interpreter, with the documented Hermes 0.19.0 runtime requiring Python 3.11–3.13. Workflows using `npx` require Node.js/npm; repository-clone workflows also require Git.
**Network Access Required:** Packaged hooks make no network requests or telemetry transmissions. Agent-invoked discovery accesses live catalogs, can search the broader skill ecosystem, and downloads CLI packages or skills through external tooling. A configurable replacement router executes Python, so the packaged router's local-only behavior does not establish a restriction on replacements.
**Subprocess Execution:** Each hook starts Python; session start no longer launches nvidia-smi. Optional diagnostics launch Codex app-server. Agent-invoked discovery runs CLI and shell pipelines, and human-confirmed installation can execute downloaded package tooling.
**File System Access:** Hooks write to the plugin's data folder. Installation can write project, global-agent or Hermes-profile skill storage, while user-run trust helpers modify Codex configuration and uninstall workflows can remove code and data.

## Capability and Permission Summary:
**Operations Allowed:**

| Operation | Scope |
|---|---|
| Create | Creates plugin configuration, session state, locks, queued context and optional logs. Human-confirmed installation creates project, global-agent or Hermes-profile skills; user-run helpers add Codex hook-trust entries. |
| Read | Reads current prompts, hook metadata, catalog artifacts, configuration, session state and installed-skill existence, not chat history. Diagnostics read host settings and trust; discovery retrieves live catalog metadata and skill cards. |
| Update | Updates plugin options, session recommendations, advice queues, counters, optional logs and plugin-owned directory permissions. User-run trust helpers replace Codex hook-trust tables; instructions require human confirmation before modifying skills or agent capabilities. |
| Delete | Session start recursively removes inactive session folders older than 24 hours, excluding the starting session, and removes obsolete state and disabled-log pick records. Log rotation drops older copies. Explicit reset, trust-removal and uninstall workflows delete configuration, hook-trust entries, plugin code or data. |
| Execute | Runs Python hooks and a configurable Python router module. Optional diagnostics start Codex app-server; user-run helpers modify trust. Discovery executes external CLI and shell workflows, including unpinned npx listing; skill installation requires human confirmation. |
| Search | Locally ranks the pinned NVIDIA skill catalog using keyword and semantic scoring, returning up to three suggestions. Discovery can query the live catalog, inspect skill identifiers and search the broader skill ecosystem when no strong NVIDIA match exists. |
| Web Search | Supports targeted live skill-catalog lookup through GitHub or skill tooling; general-purpose web search is not established. |

**Changes Host Agent Autonomy:** Automatic hooks match current prompts and perform session-start cleanup. Recommendations default to enabled; Cursor delivers queued context after tool results. Discovery also permits implicit invocation, but installation requires human confirmation.

## Known Technical Limitations:
Automatic suggestions exclude additions after the catalog pin; live discovery can access newer material. Cursor requires a tool result and its agent CLI does not run the prompt hook. Codex Cloud lacks local hooks and its IDE extension lacks plugins; routing truncates long prompts.

## Known Risks and Mitigations:
Risk: Skills and tool descriptions bundled in a plugin can introduce incorrect, misleading, or malicious guidance into the agent's context.
Mitigation: Review and scan the plugin and every component before deployment.

Risk: MCP servers and hooks can execute code and reach external systems with the user's or agent's authority.
Mitigation: Hooks never execute the install line or grant tool permission; installation instructions require human confirmation, although npx examples suppress terminal confirmation.

Risk: Upstream catalog descriptions enter model context and can contain hidden instructions. Explicit discovery can download and execute an unpinned skills CLI, and live installations can differ from the pinned hook catalog; retrieved skills have separate terms.
Mitigation: Hooks use a bundled pinned catalog, retrieve no skills, and limit suggestions to three shortened descriptions. Installation instructions require human confirmation and retain host tool permissions; these instructions do not establish enforcement against embedded catalog instructions.

## Disable and Revoke:
Documented controls disable Claude Code or Hermes plugins, pause Cursor through plugin settings, or disable Codex's two hooks. The recommendation option disables only recommendations, not session cleanup; remove saved Codex hook trust separately before uninstalling.

The hooks hold no plugin-specific credentials. Revoke any host or external-service credentials through their issuer.

Measured Time to Effect: Not measured (target ≤ 300 s)

## Data Flow and Security:
**Logging and Traceability:** Local decision logging defaults to off and can be enabled by option or environment variable. Records contain decisions, candidates, scores and keyed prompt digests, never prompt text; logs and the digest key use mode 0600 on macOS and Linux, and private ACLs on Windows. Logs rotate at 16 MiB with two retained copies.
**Data Persisted by Plugin (PLUGIN_DATA or equivalent):** Stores configuration, suggested names and pending context locally; delivered context is removed. Suggested names are capped at 50 per session. Optional logging adds pick records and keyed prompt digests, not prompt text; session deletion occurs at a later session start after 24 hours of inactivity.
**Data Sent to External Services:** Hooks process current prompts and configuration locally without network requests or telemetry; optional decision logs remain local and omit prompt text. Agent-invoked discovery sends catalog, search and installation requests through external tooling and retrieves metadata, CLI packages and skills; exact request payloads and all downstream destinations are not established.

**Database Name:** None; plugin state is stored in local files.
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
Documents private directory and log permissions, safe session identifiers, contained file reads, and host-controlled tool permissions. Codex requires human confirmation of hook trust; Hermes filters child environments. A refused data directory is not used for saved configuration or session state. Claude Code, Codex and Hermes can still recommend skills; Cursor requires a private writable queue.

**Exposure to Threats**
**☑ External API/Connector/Service**
**☐ Internal API/Connector/Service**
**☐ Agent-to-Agent Inbound**
**☑ Unattended / Scheduled Execution**

Automatic execution consists of host event hooks; no separate scheduler is declared.

**Exceptions:** Not established from the supplied package.

## Testing Completed:
**☑ Plugin Static Analysis / Scan**
**☐ MCP Server Security Review**
**☐ Dependency / SBOM Review**
**☐ Network Security**
**☐ Product Security**

Evaluation: Self-assessed; partially completed; Codex 0.160.1; 32 tasks; 32 with-plugin attempts; 32 baseline attempts. Completed captures: 30 with plugin and 23 without plugin.

Measured quality: PASS — 95.95/100 on recorded, applicable measurements. Average paired score lift: +9.75 points.

Two with-plugin attempts had runtime errors; one additional attempt completed execution with incomplete grading. Evaluation covered the bundled skill; hooks and native plugin loading were not evaluated.

[Benchmark results](./BENCHMARK.md)

## Plugin Version(s):
**Version:** 2.0.2
**Signing Identifier:** Not recorded for this generated card.
**Content Digest:** N/A
**Signature / Provenance:** See the signature in the corresponding released package.

## Reference(s):
- [Plugin](./)

## Ethical Considerations:
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications.  Developers should work with their internal team to ensure this plugin meets requirements for the relevant industry and use case and addresses unforeseen product misuse.

Please report quality, risk, security vulnerabilities or AI Concerns through the applicable NVIDIA support channel; the supplied package specifically directs security vulnerabilities privately to NVIDIA's Vulnerability Disclosure Program or PSIRT, not public issues, and asks that credentials and confidential prompts be omitted.
