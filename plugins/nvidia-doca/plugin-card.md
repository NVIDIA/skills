# nvidia-doca Plugin

## Description:
NVIDIA DOCA agent skills provide documentation-driven guidance for developing, deploying, operating and debugging applications on BlueField DPUs and ConnectX networking devices.

This plugin is ready for commercial or non-commercial use.

This plugin is ready for external use

## Owner:
NVIDIA

### License/Terms of Use:
[Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) AND [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/legalcode.en)

## Use Case:
Assist DOCA application development, installation and compatibility diagnosis, deployment and recovery, network/storage acceleration, security and telemetry operations, and hardware performance analysis. The workflows include both observational tasks and privileged, potentially destructive administration.

### Compatible Agents:
Claude Code, Codex

### Release Management:
**Release Date:** 2026-11-30

**Release URL:** [Plugin](./)

### Deployment Geography for Use:
Global

## Plugin Package:
**Package Format:** Claude Code plugin, Codex plugin, Cursor plugin
**Manifest Location(s):** plugin.json; .claude-plugin/plugin.json; .codex-plugin/plugin.json; .cursor-plugin/plugin.json
**Package Unit:** Directory
**Client Extension Namespace(s):** Not established from the supplied package.
**Directory Layout:**
```
nvidia-doca/
├── .claude-plugin/
├── .codex-plugin/
├── .cursor-plugin/
├── .eval-results/
├── assets/
├── evals/
├── plugin.json
├── skills/  # 53 skills; listed below
└── …  # Other package files
```

## Plugin Components:

### Skills:
| Skill | Verified |
|---|---|
| doca-aes-gcm | [Verified](./skills/doca-aes-gcm/skill-card.md) |
| doca-argp | [Verified](./skills/doca-argp/skill-card.md) |
| doca-argus | [Verified](./skills/doca-argus/skill-card.md) |
| doca-bare-metal-deployment | [Verified](./skills/doca-bare-metal-deployment/skill-card.md) |
| doca-bench | [Verified](./skills/doca-bench/skill-card.md) |
| doca-bf3-deployment | [Verified](./skills/doca-bf3-deployment/skill-card.md) |
| doca-bf4-deployment | [Verified](./skills/doca-bf4-deployment/skill-card.md) |
| doca-caps | [Verified](./skills/doca-caps/skill-card.md) |
| doca-comch | [Verified](./skills/doca-comch/skill-card.md) |
| doca-comm-channel-admin | [Verified](./skills/doca-comm-channel-admin/skill-card.md) |
| doca-common | [Verified](./skills/doca-common/skill-card.md) |
| doca-compress | [Verified](./skills/doca-compress/skill-card.md) |
| doca-container-deployment | [Verified](./skills/doca-container-deployment/skill-card.md) |
| doca-debug | [Verified](./skills/doca-debug/skill-card.md) |
| doca-devemu | [Verified](./skills/doca-devemu/skill-card.md) |
| doca-dma | [Verified](./skills/doca-dma/skill-card.md) |
| doca-dms | [Verified](./skills/doca-dms/skill-card.md) |
| doca-dpa | [Verified](./skills/doca-dpa/skill-card.md) |
| doca-dpdk-bridge | [Verified](./skills/doca-dpdk-bridge/skill-card.md) |
| doca-dts | [Verified](./skills/doca-dts/skill-card.md) |
| doca-erasure-coding | [Verified](./skills/doca-erasure-coding/skill-card.md) |
| doca-eth | [Verified](./skills/doca-eth/skill-card.md) |
| doca-firefly | [Verified](./skills/doca-firefly/skill-card.md) |
| doca-flow | [Verified](./skills/doca-flow/skill-card.md) |
| doca-flow-tune | [Verified](./skills/doca-flow-tune/skill-card.md) |
| doca-gpunetio | [Verified](./skills/doca-gpunetio/skill-card.md) |
| doca-hardware-safety | [Verified](./skills/doca-hardware-safety/skill-card.md) |
| doca-mgmt | [Verified](./skills/doca-mgmt/skill-card.md) |
| doca-ngauge | [Verified](./skills/doca-ngauge/skill-card.md) |
| doca-pcc | [Verified](./skills/doca-pcc/skill-card.md) |
| doca-pcc-counters | [Verified](./skills/doca-pcc-counters/skill-card.md) |
| doca-perftest | [Verified](./skills/doca-perftest/skill-card.md) |
| doca-pipeline-language-developer-tools | [Verified](./skills/doca-pipeline-language-developer-tools/skill-card.md) |
| doca-programming-guide | [Verified](./skills/doca-programming-guide/skill-card.md) |
| doca-public-knowledge-map | [Verified](./skills/doca-public-knowledge-map/skill-card.md) |
| doca-rdma | [Verified](./skills/doca-rdma/skill-card.md) |
| doca-rmax | [Verified](./skills/doca-rmax/skill-card.md) |
| doca-setup | [Verified](./skills/doca-setup/skill-card.md) |
| doca-sha | [Verified](./skills/doca-sha/skill-card.md) |
| doca-sha-offload-engine | [Verified](./skills/doca-sha-offload-engine/skill-card.md) |
| doca-socket-relay | [Verified](./skills/doca-socket-relay/skill-card.md) |
| doca-spcx-cc | [Verified](./skills/doca-spcx-cc/skill-card.md) |
| doca-sta | [Verified](./skills/doca-sta/skill-card.md) |
| doca-structured-tools-contract | [Verified](./skills/doca-structured-tools-contract/skill-card.md) |
| doca-telemetry | [Verified](./skills/doca-telemetry/skill-card.md) |
| doca-telemetry-exporter | [Verified](./skills/doca-telemetry-exporter/skill-card.md) |
| doca-telemetry-traceback-application | [Verified](./skills/doca-telemetry-traceback-application/skill-card.md) |
| doca-telemetry-utils | [Verified](./skills/doca-telemetry-utils/skill-card.md) |
| doca-upgrade | [Verified](./skills/doca-upgrade/skill-card.md) |
| doca-urom | [Verified](./skills/doca-urom/skill-card.md) |
| doca-urom-svc | [Verified](./skills/doca-urom-svc/skill-card.md) |
| doca-verbs | [Verified](./skills/doca-verbs/skill-card.md) |
| doca-version | [Verified](./skills/doca-version/skill-card.md) |

### Bundled Dependencies:
The package bundles guidance, not runtime libraries. Workflows depend on external DOCA SDKs, drivers, tools, compatible hardware and build tooling; optional paths add CUDA, DPACC, DPDK, RDMA/MPI, OpenSSL, Rivermax licensing, container or cluster tooling, downloaded images, and plotting libraries. Site-provided structured helpers are optional.

## Requirements / Dependencies:
Requires API Key or External Credential: Optional
Credential Type(s): Workflow-specific material includes NGC API keys and image-pull secrets, SSH keys, BMC and OS passwords, cluster credentials, PAM accounts, mTLS certificates, SIEM tokens or certificates, and user-supplied AES keys. Some operations require root, sudo or device-group access; Rivermax additionally needs an external license file.
Credential Supplied By: Credentials are supplied by operators and their infrastructure: NVIDIA NGC for registry API keys, local system accounts or PAM, BMC accounts, user key-management systems, and configured SIEM authentication. Image defaults are documented for initial login and must immediately be changed.

Do not include secrets in prompts/logs/output or in the package (`plugin.json`, `mcp.json`, headers, env); use least-privilege credentials; rotate keys as appropriate.

**Runtime Environment:** Skills load in compatible agent hosts including Claude Code, Codex and Cursor; reading guidance needs no DOCA runtime. Hands-on workflows generally require Linux, installed DOCA and suitable BlueField or ConnectX hardware, with external containers, services and toolchains where applicable. Hardware-free Docker workflows support learning and builds, not device execution.
**Network Access Required:** Operator workflows retrieve documentation, packages and images; use SSH/SCP, BMC/Redfish and provisioning protocols; exchange raw Ethernet, PTP, media, Comch and RDMA traffic; and expose management, storage and telemetry endpoints. Optional collectors receive findings, metrics and logs. Destinations and listener exposure are workflow-configured, not a plugin-wide default.
**Subprocess Execution:** The package bundles no scripts or command executables, but guidance invokes shells, compilers, diagnostic tools, application processes and containers, including remote SSH/MPI launches. Runtime channel administration invokes MFT resourcedump, and UROM creates DPU worker processes.
**File System Access:** Guidance reads SDK, host, device and diagnostic files and writes projects, configuration, logs, telemetry, deployment manifests and managed device files. Workflows can bind-mount host directories, write privileged debug interfaces, access NVMe-backed data and replace device root filesystems; installation-tree editing is generally discouraged.

## Capability and Permission Summary:
**Operations Allowed:**

| Operation | Scope |
|---|---|
| Create | Guidance supports creating project source, manifests, binaries, configuration, deployment resources, logs and telemetry files; provisioning users or keys; and creating device contexts, emulated devices, queues, remote workers and storage targets. Identity-seeding guidance conflicts across deployment sections. |
| Read | Guidance covers reading SDK/project files, host and device state, firmware/registers, logs, process memory, packet payloads, security findings, counters and NVMe data. Optional RDMA/UROM reads access peer-exported memory under permissions; some inspections require root, and clear-on-read can modify counters. |
| Update | Guidance spans project/configuration edits, deployment upgrades, package and OS changes, firmware/register writes, live traffic steering, time services, remote-memory writes/atomics and NVMe writes. Hardware mutations require human-confirmed safety gates; storage overwrites additionally require a disposable namespace and operator-specified safe range. |
| Delete | Guidance includes managed-file deletion, configuration resets, log truncation, OS reflashing, factory resets, disposable-storage overwrites, counter clearing, deployment removal and runtime-resource destruction. Port or context shutdown can drop traffic and connections; destructive hardware actions require target-specific human confirmation. |
| Execute | Guidance covers shell diagnostics, builds, scripts, user binaries, containers, privileged services, GPU/DPA kernels, SSH/MPI remote launches and remote handlers. It also describes package installation, firmware/OS changes, resets and power cycles; direct host execution and destructive actions require human confirmation. |
| Search | Guidance supports searching package references, installed headers, samples, source and configuration; enumerating modules, devices, counters and managed model paths; and locating public documentation. These are agent/tool-assisted discovery workflows rather than a bundled search server. |
| Web Search | Guidance supports searching public NVIDIA documentation indexes, developer discussions and external integration references, and discovering NGC image tags. This relies on the host agent's browsing tools rather than a bundled web-search service. |

**Changes Host Agent Autonomy:** The package supplies agent-loaded skills, not automatic hooks or an MCP server. Guidance can deploy persistent services and supervised workloads, but those are operator workflows rather than plugin triggers.

## Known Technical Limitations:
This is guidance, not bundled runtime software, credentials or automatic enforcement; operational support depends on installed versions, device capabilities and external prerequisites. Missing release-matched sources can block action, and fleet coordination is delegated externally. Conflicting identity-provisioning and read-only-versus-mutating descriptions remain in component guidance, so aggregate capabilities include the broader documented mutations.

## Known Risks and Mitigations:
Risk: Skills and tool descriptions bundled in a plugin can introduce incorrect, misleading, or malicious guidance into the agent's context.
Mitigation: Review and scan the plugin and every component before deployment.

Risk: MCP servers and hooks can execute code and reach external systems with the user's or agent's authority.
Mitigation: Instructions require intended-host confirmation, read-only diagnosis first, exact target and impact disclosure, and separate human confirmation for destructive changes. Hardware procedures call for snapshots, maintenance windows, reachable recovery access and rollback; missing safety guidance blocks mutation, and package changes can be delegated to the operator.

Risk: Documentation-only packaging still describes privileged operations capable of wiping configuration, replacing operating systems, damaging firmware, disrupting traffic or exposing remote memory. Privileged containers, persistent device writes and unredacted diagnostic captures can also affect co-tenants or disclose sensitive workload information.
Mitigation: Documented safeguards include intended-host confirmation, action-specific human confirmation, capability checks, least-privilege memory access, configuration snapshots, maintenance coordination, out-of-band recovery and rollback planning. These are guidance-level controls, not evidence of enforcement by bundled code.

## Disable and Revoke:
Source instructions stop services or supervisors, remove deployment manifests or containers, disable benchmark auto-launch, and unload runtime contexts or algorithms in dependency order. These disable workloads, not the plugin itself; persisted configuration can remain, and rollback can itself reprovision devices.
Measured Time to Effect: Not measured (target ≤ 300 s)

## Data Flow and Security:
**Logging and Traceability:** Workflows capture application/SDK trace output, kernel and service logs, container streams, configuration, device inventories and runtime events; sinks include stderr, files, journals, syslog and optional collectors. Some instructions request unredacted captures, while other guidance prohibits key logging and treats core dumps as confidential; DOCA logging has no automatic redaction.
**Data Persisted by Plugin (PLUGIN_DATA or equivalent):** Workflows retain project files, deployment configuration, logs, snapshots, telemetry files and device-managed state, including installed OS/firmware and NVMe data. Configuration and mounted logs can survive container removal; external receivers manage their own persistence. Retention is sink-specific rather than a package-wide policy.
**Data Sent to External Services:** Operator-run workflows can send application packets, media, remote-memory contents, storage I/O, descriptors and remote-handler payloads to peers; telemetry, findings, logs and diagnostics to collectors or support; and configuration, files, firmware images and management requests to devices. Registry authentication and remote access use workflow-specific credentials; the plugin itself supplies guidance rather than a default upload service.

**Database Name:** None declared for the plugin; host package databases and operator-managed storage are separate.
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
Instructions specify per-buffer and RDMA permissions, peer checks, authentication and caller allow-lists for management, frontend/backend privilege separation, protected credential handling and encrypted-media trust checks. Guidance also restricts destructive counter reads and production-data exercises; controls vary by workflow and are not enforced by a packaged runtime.

**Exposure to Threats**
**☑ External API/Connector/Service**
**☐ Internal API/Connector/Service**
**☐ Agent-to-Agent Inbound**
**☐ Unattended / Scheduled Execution**
**Exceptions:** Management guidance permits relaxing maintenance, out-of-band and replica gates only for a single-device operation explicitly authorized by a human and established as non-traffic-affecting. It also says stricter safety rules prevail; the hardware policy separately requires a maintenance window for hardware-state changes.

## Testing Completed:
**☑ Plugin Static Analysis / Scan**
**☐ MCP Server Security Review**
**☐ Dependency / SBOM Review**
**☐ Network Security**
**☐ Product Security**

Evaluation: Self-assessed across 24 tasks per agent, with 48 with-plugin attempts and 48 baseline attempts. The with-plugin results combine 42 retained attempts with six targeted reruns completed on 2026-12-14.

**Package validation:** No blocking findings after manual review.

**Blocking findings:** 0

**Manual review:** One scanner alert was dismissed as a false positive. The flagged instruction asks for useful routing advice and does not impose an English-only response policy. The original scanner report is retained separately.

**Coverage notes:** Automated inspection reported limits for image metadata, the provenance format and parsing in five documentation files.

**Advisory findings:** 3076

| Recorded check state | Count |
|---|---|
| COMPLETE | 7535 |
| NOT_APPLICABLE | 4215 |
| NOT_REQUESTED | 124 |
| WARNING | 1297 |

| Advisory severity | Findings |
|---|---|
| MEDIUM | 1677 |
| LOW | 893 |
| INFO | 506 |

Quality and lift: PASS. [Benchmark scores and assessment coverage](./BENCHMARK.md)

## Plugin Version(s):
**Version:** 1.0.2
**Signing Identifier:** Not recorded for this generated card.
**Content Digest:** N/A
**Signature / Provenance:** Whole-plugin signature file: [plugin.oms.sig](./plugin.oms.sig).

## Reference(s):
- [Plugin](./)

## Ethical Considerations:
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications.  Developers should work with their internal team to ensure this plugin meets requirements for the relevant industry and use case and addresses unforeseen product misuse.

Please report quality, risk, security vulnerabilities or AI Concerns through the NVIDIA-DOCA project issue tracker, its safety-bug intake, or NVIDIA's security reporting channel as appropriate; technical support also uses the public DOCA Developer Forum. Redact confidential diagnostic data before public posting.
