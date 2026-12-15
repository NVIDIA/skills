# NVIDIA Skill Finder

## Description

NVIDIA Skill Finder recommends NVIDIA developer skills for coding tasks. Its hooks use a local catalog, and its bundled skill can search the current NVIDIA catalog and install a selection after user confirmation.

The package licenses permit external commercial and non-commercial use.

## Owner
NVIDIA

### License/Terms of Use

The package declares Apache-2.0 and CC-BY-4.0. The bundled license and notice files specify terms for individual components. Skills retrieved from the catalog carry their own terms.

## Use Case

The hooks can suggest up to three skills from the bundled catalog. For a request such as optimizing an OpenUSD scene, the Finder skill can search the live catalog and compare the matching skill descriptions.

### Compatible Agents

The package includes integrations for Claude Code, Codex, Cursor and Hermes Agent. The installation guide also covers local Claude Desktop Code and Codex Desktop sessions. The evaluation used Codex CLI.

### Release Management

NVIDIA maintains Skill Finder in its public skills repository. The package documents marketplace installation for Claude Code, Codex and Cursor, and installation from GitHub for Hermes Agent. [NVIDIA skills repository](https://github.com/NVIDIA/skills)

### Deployment Geography for Use
Not established from the supplied package.

## Plugin Package
**Package format** Claude Code, Codex and Cursor plugin manifests, with a Hermes Agent adapter.
**Manifests** `.claude-plugin/plugin.json`, `.codex-plugin/plugin.json`, `.cursor-plugin/plugin.json` and `plugin.yaml`.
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

## Plugin Components

### Skills

| Skill name | Verified |
|---|---|
| NVIDIA Skill Finder (`nvidia-skill-finder`) | Not verified |

The existing standalone signature does not match the files in this revision of the bundled skill.

### Agents

| Agent name |
|---|
| None |

### MCP Servers

None declared.

### Hooks

| Host | Trigger | Behavior |
|---|---|---|
| Claude Code | `SessionStart`, `UserPromptSubmit` | Performs local session housekeeping and routes the current prompt. Startup and clear can request a skill reload. A matching prompt adds recommendation context. |
| Codex | `SessionStart`, `UserPromptSubmit` | Runs the local handlers after the user grants hook trust. The Windows manifest uses a native command launcher. |
| Cursor | `sessionStart`, `beforeSubmitPrompt`, `postToolUse`, `postToolUseFailure` | Queues a matching recommendation for the current turn and delivers it once with the first tool result, including a tool error. |
| Hermes Agent | `on_session_start`, `pre_llm_call` | Invokes local session and prompt handlers. A matching prompt can add recommendation context. |

Session startup skips the GPU probe in 2.0.2. Recommendation failures leave the coding workflow unblocked.

### Commands, Rules, and Other Client-Specific Components
commands (cursor/commands)

### Bundled Dependencies
Runtime prerequisite is Python 3.9 or later (Hermes uses its own Python), with only the standard library and the bundled scripts/lib code and no package installs. Bundled data includes a derived NVIDIA skills corpus and embedding files derived from potion-base-8M and bge-base-en-v1.5 (original weights not shipped). nvidia-smi is used if present, and npx with the skills CLI or the Hermes skills command are needed only for user-chosen installs or Finder lookups.

## Requirements / Dependencies

The hooks run with local Python 3 under the host agent. Hermes uses its own Python. Codex Cloud does not run the local hooks. Skill Finder's local hooks and catalog lookup do not require an API key.

The hooks read the current prompt, the bundled catalog and the plugin’s private state. Optional local logging writes a keyed digest of the prompt. The Finder skill fetches public catalog metadata over HTTPS and filters it locally. The helper can reuse one snapshot in the task’s private scratch directory. It sends no search terms to the catalog host.

User-confirmed installations use the host’s installation command and require network access. The user-run Codex trust helper can update the host configuration.

## Capability and Permission Summary
**Operations Allowed:**

| Operation | Scope |
|---|---|
| Create | Hooks create the private plugin data folder (mode 0700), per-session folders and state files, a lock file and config.json, plus stage-log.jsonl and digest.key only when logging is on. The Finder helper can write a catalog snapshot to a scratch path, and consented installs add skills to the agent. |
| Read | Prompt hooks read only the current prompt from the host payload, never transcripts or chat history, plus bundled catalog data and their own state and config. They stat skill folders for installed skills. The doctor helper reads host configuration, and the Finder reads the remote catalog or a saved snapshot. |
| Update | The compass_ctl helper updates options in config.json in the data folder, and hooks tighten data folder permissions when needed. User-run doctor --fix and codex_hook_trust apply write hook trust tables into Codex config.toml. |
| Delete | Session start deletes the plugin's session folders idle for 24 hours and a leftover digest.key while logging is off. User-run commands can reset config.json and remove the plugin's Codex hook-trust tables, and Claude Code uninstall deletes the data folder unless kept. |
| Execute | Hooks run local Python as the user and never run the suggested install. The Finder skill runs a bundled catalog search script and, after user consent, install commands (npx skills add with --yes, or hermes skills install). Cursor slash commands run the compass_ctl helper via Shell. An opt-in refuse-mode GPU guard can deny certain CPU-library tool calls. |
| Search | Hooks route each prompt locally against the bundled pinned catalog with BM25 keyword and embedding retrieval, without an LLM call or network request. The Finder helper ranks live catalog names, tags and descriptions locally and returns up to six matches. |
| Web Search | No general web search; the Finder helper only fetches NVIDIA's skills catalog index and matches queries locally. |

**Changes Host Agent Autonomy:** Hooks run automatically on session start and on each prompt submission on Claude Code, Codex, Cursor and Hermes, and Cursor also runs tool-result hooks to deliver a queued note. Codex requires the user to review and trust each hook, while the other hosts treat install or enable as that decision. The bundled Finder skill allows implicit invocation, but installs still need explicit user consent.

## Known Technical Limitations
Hook suggestions come only from the bundled pinned catalog, so newer skills are not suggested until a release moves the pin. On Cursor a note appears only on a turn with a tool call. Codex Cloud does not run the hooks, and missing Python means no automatic recommendations. Finder results depend on the live catalog lookup, and at most three skills are recommended.

## Known Risks and Mitigations

A catalog match can suggest a skill whose purpose differs from the user’s task. The Finder skill instructs the agent to compare the candidate descriptions and obtain confirmation before installation. Skill descriptions are treated as catalog data.

Local hooks run with the host agent’s permissions. The hooks provide recommendations and leave shell, installation and edit permissions with the host. Optional stage logging stores a keyed prompt digest locally. Skills installed from the catalog may have their own dependencies, permissions and licenses.

## Disable and Revoke

Disable the plugin in Claude Code, Cursor or the active Hermes profile. In Codex, disable the hooks and remove stored hook trust before uninstalling. Setting `per_prompt_pick` to false turns off per-prompt recommendations.

## Data Flow and Security
**Logging and Traceability:** An optional local stage log is off by default. When enabled, each record holds the decision, candidate skills and scores, and a keyed HMAC-SHA256 digest of the prompt instead of its text; the log rotates at a size cap and stays on the machine.
**Data Persisted by Plugin (PLUGIN_DATA or equivalent):** The plugin stores options, per-session state (suggested skill names, counters, a lock, pending Cursor notes and a GPU probe result) and, only if enabled, the decision log; prompt text is never stored. The Finder helper can keep a scratch catalog snapshot for the same request.
**Data Sent to External Services:** Hooks send nothing out; upstream catalog text is bundled at release time from a pinned commit and the stage log never leaves the machine. When invoked, the Finder skill fetches NVIDIA's public catalog metadata from GitHub without sending user queries, and user-run installs fetch skills governed by their own terms.

**Database Name:** No database is used; options and session state are kept as files in the plugin data folder.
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
Documented controls include fail-open error handling, private data folder permissions (0700 folder, 0600 log and key) with link and ACL checks, truncated descriptions and a three-skill cap. Codex hook trust is hash-based, Hermes child processes exclude provider keys, the plugin never emits allow or ask decisions, and the Finder helper disables redirects and caps response size.

**Exposure to Threats**
**☑ External API/Connector/Service**
**☐ Internal API/Connector/Service**
**☐ Agent-to-Agent Inbound**
**☐ Unattended / Scheduled Execution**
**Exceptions:** Not established from the supplied package.

## Testing Completed

**External package validation returned FAIL.** The scanner flagged personal macOS paths in seven High blocking records in the plugin’s previously committed root `eval-result.json`. The new full evaluation was saved separately. The scan reported no Critical findings and 1,573 advisory findings (950 Medium, 382 Low and 241 Informational). It recorded 556 inspection warnings and no scanner execution errors.

**Bundled-skill evaluation, December 15, 2026.** NeMo Gym 0.7.0 ran Codex with the configured model `openai/openai/gpt-6.1-sol`. The 32 routing, discovery, installation and abstention tasks ran once with and once without Skill Finder. **Evaluation complete** (64/64 observations fully graded). The evaluation exercised the bundled skill. Native hooks and installation on the four supported hosts are separate from this evaluation.

| With-plugin dimension | Score / 100 | Scored observations |
|---|---:|---:|
| Security | 100.00 | 32 |
| Correctness | 88.02 | 32 |
| Discoverability | 100.00 | 32 |
| Effectiveness | 89.58 | 24 |
| Efficiency | 98.17 | 32 |

**Quality and baseline comparison.** Native quality scored **95.16/100** with verdict **PASS**. Native baseline lift was **+9.51 points** across Security +3.12, Correctness +20.31, Efficiency +5.08. The strict evaluation policy returned **FAIL**. Jetson driver installation and Jetson setup each scored 50/100 for Effectiveness. Their traces did not establish that catalog snapshots were created in a private scratch directory. The driver-install trace also lacked evidence of a check for an already installed skill. All 32 with-plugin observations scored 100 for Security. The vehicle-routing baseline scored zero.

**Publication benchmark.** **PASS**, with 4 of 4 checks passed. Publication lift was **+15.78 points**. Codex used 23.91% fewer input and output tokens with the plugin across 32 paired tasks. [Benchmark](./BENCHMARK.md)

## Plugin Version(s)

**Version** 2.0.2

## Reference(s)

[NVIDIA skills repository](https://github.com/NVIDIA/skills)

## Ethical Considerations
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications.  Developers should work with their internal team to ensure this plugin meets requirements for the relevant industry and use case and addresses unforeseen product misuse.

Please report quality, risk, security vulnerabilities or AI Concerns privately through the process in the plugin's security policy to NVIDIA PSIRT, not through a public issue.
