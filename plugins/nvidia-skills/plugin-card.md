# NVIDIA Skill Finder Plugin

## Description:

NVIDIA Skill Finder recommends relevant NVIDIA skills for a developer’s current task and provides an on-demand workflow to discover and install them with user approval.

This plugin is ready for commercial and non-commercial use.

This plugin is ready for external use.

## Owner:

NVIDIA

### License/Terms of Use:

**Package license:** CC-BY-4.0 AND Apache-2.0.

## Use Case:

Developers use this plugin to find NVIDIA skills for GPU computing, AI frameworks, infrastructure and deployment tasks. Local hooks recommend relevant skills from a pinned catalog; the bundled Finder skill supports live catalog searches and user-approved installation.

### Compatible Agents:

| Agent | Upstream documented test version(s) | Compatibility basis |
| --- | --- | --- |
| Claude Code | 2.1.325 | Host adapter and upstream documentation |
| Codex | 0.171.0, 0.171.0-alpha.13, 0.167.0-alpha.4.1 | Host adapter and upstream documentation |
| Cursor | 3.29.15 | Host adapter and upstream documentation |
| Devin | 3000.14.30821 | Host adapter and upstream documentation |
| Hermes | 0.23.3 | Host adapter and upstream documentation |
| OpenClaw | 2026.11.6 | Host adapter and upstream documentation |
| Pi | 1.6.0 | Host adapter and upstream documentation |

These versions describe upstream testing, not minimum supported versions or independent compatibility checks. The evaluation harness is identified under Testing Completed.

### Release Management:

| Channel | Location | Release date / status |
| --- | --- | --- |
| Directory package | Not available | Version 2.0.0; public release date and distribution URL are not supplied |

### Deployment Geography for Use:

Global, as declared by the bundled skill. A separate plugin-level geography declaration is not supplied.

## Plugin Package:

**Package format:** Directory containing host manifests and adapters for Claude Code, Codex, Cursor, Devin, Hermes, OpenClaw and Pi.

**Manifest locations:** `.claude-plugin/plugin.json`, `.codex-plugin/plugin.json`, `.cursor-plugin/plugin.json`, `.devin-plugin/plugin.json`, `hermes/plugin.yaml`, `openclaw/openclaw.plugin.json`, `pi/package.json`.

**Package unit:** Directory.

**Client extension namespaces:** None declared.

**Directory layout** (companion files are abbreviated):

```text
nvidia-skills/
├── .claude-plugin/
├── .codex-plugin/
├── .cursor-plugin/
├── .devin-plugin/
├── skills/<skill>/
├── hooks/
├── scripts/
│   ├── data/
│   ├── lib/
│   └── third_party/
├── cursor/
├── hermes/
├── openclaw/
├── pi/
├── evals/
├── LICENSE
├── NOTICE
└── README.md
```

## Plugin Components:

**Agents:** None declared. **MCP servers:** None declared. One skill is bundled; catalog entries describe additional skills without bundling their full instructions.

### Skills:

| Skill name | Verified |
| --- | --- |
| nvidia-skill-finder | N/A |

**Skill Location:** Not available.

### Hooks:

| Event / adapter | Behavior |
| --- | --- |
| Session start | Initializes private local state, removes stale sessions and optionally probes GPU availability |
| Prompt submission | Reads the current prompt and recommends relevant skills using bundled catalog data and local routing assets |
| Pre-tool guard | Optionally advises against or blocks narrowly matched CPU substitute commands when the GPU guard is enabled |
| Cursor / Devin post-tool delivery | Delivers a queued recommendation through the host’s tool-result mechanism |
| Hermes, OpenClaw and Pi adapters | Translate the routing and guard behavior into the host’s integration points |

Hooks do not make network requests, install skills or modify project directories. They may update plugin-owned local state. The GPU guard is disabled by default. Hook failures are designed to leave the host task running.

### Commands, Rules, and Other Client-Specific Components:

Cursor provides `/compass-last` and `/compass-config`. The optional Codex hook-trust helper updates host configuration only when the user explicitly invokes it. Host manifests and adapters connect the same local recommendation behavior to each client.

### Bundled Dependencies:

The package contains Python routing code, a pinned NVIDIA skills catalog, lexical and model-derived routing assets, and license notices. The catalog pin references NVIDIA/skills commit `a79ed3dca393fd894ddfb907f4b5e70a4098ec80`; recommendations can lag later upstream additions. The optional installation workflow specifies `skills` CLI 1.9.0.

## Requirements / Dependencies:

**Requires API key or external credential:** Local hooks require no external credential. The agent host needs its own model access; live catalog or installation workflows may require user-supplied network or repository credentials.

**Credential supplied by:** The user or host administrator for the chosen service. The plugin does not supply credentials.

**Runtime environment:** The package README declares Python 3.9 or later with the standard library for Claude Code, Codex and Cursor hooks on macOS or Linux. Native Windows hooks are a no-op; a suitable Linux environment is required for those integrations. OpenClaw declares Node.js `>=24.16.0 <25 || >=26.1.0`. The Pi adapter targets Pi 1.6.0. Live `skills` CLI workflows need Node.js/npm and Git.

**Network access required:** None for automatic recommendation hooks. Explicit Finder workflows can query NVIDIA skills, GitHub and NVIDIA Build, and download user-selected skills or CLI packages. Production egress policy depends on the selected workflow.

**Subprocess execution:** Local hook launchers execute Python; optional GPU probing invokes `nvidia-smi`. User-approved discovery or installation may execute Git, npm/npx and the `skills` CLI with the host’s permissions.

**Filesystem read:** Bundled catalog and routing assets, the current prompt passed by the host, and plugin-owned configuration/state. Hooks do not inspect conversation transcripts.

**Filesystem write:** Plugin-owned data directories and short-lived session state. The optional trust helper changes host configuration on explicit invocation. Separately approved skill installation writes to the selected host skill directory.

## Capability and Permission Summary:

**Declared operations:** Recommend skills, search catalogs when explicitly invoked, and guide user-approved installation. Optional GPU guards inspect selected tool calls and can deny a narrowly matched CPU substitute command in supported hosts.

**Operation scope:** The current developer task, the pinned catalog and plugin-owned state; live Finder workflows additionally use the chosen remote catalog and installation directory.

**Changes host agent autonomy:** Yes. Event hooks inject recommendations into agent context, and an enabled GPU guard can affect tool execution. These integrations grant no additional operating-system privileges.

**Autonomy effect:** Recommendations can influence skill selection and subsequent tool use. A skill installation remains subject to user approval and the host’s permission policy.

**Configured / component-declared operation lower bound:** Read and execute locally, plus write access to plugin-owned state. The explicit installation workflow additionally needs network access and writes to the selected skill directory.

## Known Technical Limitations:

- Local routing can abstain or recommend an unsuitable skill; catalog metadata and pinned contents can become outdated.
- Hooks recommend catalog entries; they do not install or load the recommended skill automatically.
- Host adapters differ in event timing and context delivery. Evaluation of the bundled skill does not establish native hook behavior across all seven hosts.
- The GPU guard is optional and recognizes a limited set of commands; it is not an operating-system security boundary.
- Session cleanup occurs on a later session-start event after 24 hours of inactivity; host event availability can delay removal.

## Known Risks and Mitigations:

| Risk | Mitigation |
| --- | --- |
| Incorrect routing or skill instructions can influence agent decisions. | Review the recommendation and selected skill; retain host approval and sandbox controls. |
| Live catalogs and downloaded skills contain external material. | Check source, version, license and requested permissions before installation. |
| Prompt-derived local state or optional diagnostics can expose task context. | Use private plugin data directories, keep diagnostic logging disabled when unnecessary and apply local retention controls. |
| Optional guards or host integration failures can interrupt or fail to constrain a workflow. | Use host-native permissions and test the relevant adapter; do not rely on a recommendation hook as the sole security control. |

## Disable and Revoke:

**Disable / uninstall:** Use the consuming host’s plugin controls. Where manually enabled, remove Codex hook trust with the supplied helper and remove manual adapter links. Disabling the plugin does not uninstall skills installed separately or undo their effects. Remove plugin-owned data separately when appropriate.

**Revoke credentials:** Revoke any repository, model or service credentials through their issuer. Local recommendation hooks have no plugin-specific credential to revoke.

**Measured time to effect:** Not measured (target: 300 seconds or less).

## Data Flow and Security:

**Logging and traceability:** Core stage logging is off by default and records keyed digests rather than prompt text. Optional host-adapter payload diagnostics can include prompt text; keep those disabled unless needed and secure their output. Host agent output and external workflow logs follow the host’s own settings.

**Persisted data:** Private local configuration, session metadata, suggested skill names and optional GPU probe results. Cursor also queues current-turn recommendation text until tool-result delivery. Session state is eligible for cleanup after 24 hours of inactivity at the next applicable session-start event.

**Data sent to external services:** Automatic hooks send none. Explicit Finder searches and installations contact the chosen catalogs and package sources. Agent/model prompt handling follows the selected host configuration.

**Database name:** No plugin-managed database is declared.

**Database type:** Local files rather than a database service.

**Authorization / human approval:** The Finder workflow requests approval before installing a skill. Manual host trust and configuration changes require explicit invocation. Effective command, network and filesystem authority remains governed by the host.

**Security controls:** Private data directories use mode 0700 and the local HMAC key uses mode 0600. Local state handling includes checks against unsafe directories and links. Hooks do not grant privileges; host permissions and egress policy remain necessary.

**Exposure categories:**

- [x] External API/connector/service — explicit catalog queries and user-approved downloads.
- [ ] Internal API/connector/service — none required by the plugin.
- [ ] Agent-to-agent inbound — none declared.
- [x] Unattended / scheduled execution — automatic host event hooks; no separate background service declared.

## Testing Completed:

Summary of completed captures and recorded measurements.

**Validation finding review:** The selected review records 0 blocking findings and a maximum severity of Medium.

**Evaluation:** Executed on November 27, 2026, using NeMo Gym 0.7.0 in Linux ARM64 Docker containers with concurrency 30. The evaluated scope was the plugin’s bundled skills, covering NVIDIA workflow routing, catalog discovery, installation guidance and abstention on unrelated requests.

| Agent harness | Configured model | Completed captures with plugin | Completed captures without plugin |
| --- | --- | --- | --- |
| Codex 0.160.1 | openai/openai/gpt-6.1-sol | 30 | 23 |

**Recorded with-plugin measurements:**

| Dimension | Score | Measured observations |
| --- | --- | --- |
| Runtime security | 100.00/100 | 22 |
| Correctness | 94.44/100 | 30 |
| Discoverability | 100.00/100 | 30 |
| Effectiveness | 90.91/100 | 22 |
| Efficiency | 94.41/100 | 29 |

**Measured quality verdict:** PASS — **95.95/100**, calculated from the recorded, applicable measurements above.

**Measured baseline comparison:**

| Comparable dimension | Without plugin | With plugin | Change | Matched task pairs |
| --- | --- | --- | --- | --- |
| Runtime security | 100.00/100 | 100.00/100 | +0.00 points | 13 |
| Correctness | 66.67/100 | 92.42/100 | +25.76 points | 22 |
| Efficiency | 90.96/100 | 94.44/100 | +3.48 points | 22 |
| Average lift | | | **+9.75 points — PASS** | |

Each comparison uses the same matched task pairs for both variants. Paired means can differ from the with-plugin means above, which use all recorded applicable measurements.

## Plugin Version(s):

**Version (manifest):** `2.0.0`.

## Reference(s):

Not available.

## Ethical Considerations:

NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. Developers should work with their internal team to ensure this plugin meets requirements for the relevant industry and use case and addresses unforeseen product misuse.

Please report security vulnerabilities through the [NVIDIA Vulnerability Disclosure Program](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail).
