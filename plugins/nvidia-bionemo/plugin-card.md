# nvidia-bionemo Plugin

## Description:
NVIDIA BioNeMo provides life-science agent skills for structure prediction, molecular docking, generative chemistry, genomics, protein design, simulation, and biomarker workflows, including tool selection, input preparation, execution, and interpretation.

Commercial, research or demonstration readiness: not established from the supplied package.

This plugin is ready for external use

## Owner:
NVIDIA BioNeMo

### License/Terms of Use:
Apache-2.0 AND CC-BY-4.0

## Use Case:
Supports research workflows spanning biomolecular prediction/design, molecular screening and analysis, genomics acceleration, representation learning and model training, equivariant programming, and molecular simulation. Operators can request offline plans or artifacts, hosted inference, local GPU execution, or cluster campaigns according to available resources and authorization.

### Compatible Agents:
Claude Code, Codex

### Release Management:
N/A

### Deployment Geography for Use:
Not established from the supplied package.

## Plugin Package:
**Package Format:** Claude Code plugin, Codex plugin
**Manifest Location(s):** plugin.json; .claude-plugin/plugin.json; .codex-plugin/plugin.json
**Package Unit:** Directory
**Client Extension Namespace(s):** Registers the com.openai client extension namespace.
**Directory Layout:**
```
nvidia-bionemo/
├── .claude-plugin/
├── .codex-plugin/
├── assets/
├── evals/
├── plugin.json
├── skills/  # 43 skills; listed below
└── …  # Other package files
```

## Plugin Components:

### Skills:
| Skill | Verified |
|---|---|
| boltz2-nim | Verified |
| codonfm-embed | Not verified |
| codonfm-finetune | Not verified |
| codonfm-score | Not verified |
| codonfm-setup | Not verified |
| complexa-binder-design | Not verified |
| complexa-design | Not verified |
| complexa-evaluate-pdbs | Not verified |
| complexa-setup | Not verified |
| complexa-sweep | Not verified |
| complexa-target | Not verified |
| cuequivariance | Not verified |
| cuequivariance-jax | Not verified |
| cuequivariance-torch | Not verified |
| cupotential-benchmark | Not verified |
| cupotential-custom-potentials | Not verified |
| cupotential-install | Not verified |
| cupotential-openmm | Not verified |
| cupotential-validate | Not verified |
| diffdock-nim | Verified |
| drug-discovery-pipeline | Not verified |
| evo2-nim | Not verified |
| genmol-nim | Not verified |
| genomics-workflow-acceleration | Not verified |
| kermt-add-cmim-pretrain | Not verified |
| kermt-continue-pretrain | Not verified |
| kermt-embed | Not verified |
| kermt-finetune | Not verified |
| kermt-infer | Not verified |
| kermt-monitor | Not verified |
| kermt-pretrain-scratch | Not verified |
| kermt-setup | Not verified |
| molmim-nim | Verified |
| msa-search-nim | Not verified |
| msa-structure-prediction-pipeline | Not verified |
| nvmolkit-usage | Not verified |
| openfold2-nim | Verified |
| openfold3-nim | Not verified |
| parabricks | Not verified |
| protein-binder-design | Not verified |
| proteinmpnn-nim | Not verified |
| rfd4-proteina-nim | Not verified |
| rfdiffusion-nim | Verified |

### Commands, Rules, and Other Client-Specific Components:
com.openai (plugin.json)

### Bundled Dependencies:
Bundles skills, Python/Bash helpers, modified DeepMind scientific helpers, and offline CodonFM source snapshots, not scientific runtimes or checkpoints. Runtime paths separately require scientific Python packages, model checkouts/weights, and sometimes Docker, CUDA/NVIDIA drivers, Container Toolkit, cluster tooling, or optional external analysis and literature tools; snapshot fixtures are for offline inspection.

## Requirements / Dependencies:
Requires API Key or External Credential: Optional
Credential Type(s): Supports NVIDIA/NGC API keys and Bearer headers, Docker registry authentication, Hugging Face tokens, optional W&amp;B credentials, and Paperclip login. Key variable names and precedence vary by client; local inference generally sends no key, although provisioning may require one. An optional development container mounts the operator's SSH directory read-only.
Credential Supplied By: NVIDIA/NGC credentials support hosted inference, registry login, entitlement checks, and model downloads; optional integrations use Hugging Face, W&amp;B, Paperclip, and private-registry credentials. Operators supply secrets through environment variables, secret managers, or client-specific dotenv/login workflows; credential-file instructions differ across components.

Do not include secrets in prompts/logs/output or in the package (`plugin.json`, `mcp.json`, headers, env); use least-privilege credentials; rotate keys as appropriate.

**Runtime Environment:** Runs through agent skill support with Python/Bash helpers, CPU numerical paths, hosted services, or separately provisioned local CUDA/GPU environments and Docker containers. Optional workflows support SLURM clusters and detached training. Python versions, GPU memory, model storage, precision and platform requirements vary by workload; hosted inference can avoid local Docker/GPU requirements.
**Network Access Required:** Supports hosted NVIDIA and configurable self-hosted HTTP inference, public scientific/literature/documentation queries, package/model/database downloads, registry authentication, optional W&amp;B logging, and SSH/rsync cluster deployment. Local-mode addresses can be remote, and local inference is generally unauthenticated. Container examples differ: some bind loopback, others publish unrestricted host ports or use host networking/IPC.
**Subprocess Execution:** Launches modeling stages, external CLIs, Python helpers, Docker/cluster commands, and host inventory utilities; optional genomic partitioning forks workers. Some helpers use argument lists without a shell, capture output, forward signals or apply timeouts, but these controls vary and do not constrain all documented shell execution.
**File System Access:** Reads operator-selected scientific data, repositories, configurations and checkpoints, and writes outputs, environments, caches, logs, and manifests. Optional containers mount data, checkpoints and caches; one development launcher also mounts SSH material read-only and uses host networking/IPC. Preservation and output-directory restrictions vary by workflow rather than establishing a package-wide sandbox.

## Capability and Permission Summary:
**Operations Allowed:**

| Operation | Scope |
|---|---|
| Create | Creates scientific outputs, prepared datasets, embeddings, checkpoints, reports, logs, manifests, indexes, target definitions, and workflow code/configuration. Optional setup creates environments, container images/services, downloaded tool files, and persistent model caches; some genomic tools write beside writable input copies. |
| Read | Reads user scientific/genomic inputs, full structures, datasets, checkpoints, source archives, repositories, configurations, manifests, logs, environment credentials, and selected dotenv files. Authorized diagnostics inspect OS, CPU/RAM, GPUs, Docker state, storage and loaded libraries; optional containers expose mounted data, checkpoints, caches, and read-only SSH material. |
| Update | Can train full models/adapters, edit workflow trees, target YAML, environment/configuration and design requests, mutate simulation parameters, and rewrite manifests or outputs. Forced initialization/target options discard edits or bypass prompts; other paths require fresh destinations, preserve source checkpoints, or request human confirmation before replacement. |
| Delete | Can delete filtered sample directories, staged configurations, temporary outputs, downloaded archives, containers, images, and superseded workflow stages. Filtering deletion defaults vary; stopped-container removal, image removal, and workflow consolidation require human confirmation, while exact-name running-container replacement requires disclosure. Production-dataset deletion is prohibited by genomics guidance. |
| Execute | Can execute shell/Python commands, install dependencies, train models, perform CPU/GPU computations, submit inference requests, build/pull/launch GPU containers, and submit parallel or detached cluster workloads. Requested execution and human confirmation govern selected paths; offline planning does not authorize workload execution. |
| Search | Searches local source/results, protein databases, structural templates, and optional scientific literature; supports bulk identifier mapping and structural novelty comparisons. Molecular operations include substructure, similarity and common-substructure search. Optional reward-guided trajectory search branches/prunes model candidates; ordinary replicate generation does not enable it. |
| Web Search | Permits conditional web search for scientific literature when Paperclip is unavailable or unauthenticated, plus online module-catalog and vendor-documentation lookups. Optional documentation MCP use is referenced, but no MCP server component is supplied. |

**Changes Host Agent Autonomy:** Not established from the supplied package.

## Known Technical Limitations:
Scientific predictions, scores and rewards are research proxies, not experimental or clinical conclusions; external resources and compatible runtimes remain necessary. The package excludes Studio integration, local open-model RFD4 bundles and checkpoints, but includes a separate RFD4 service client. Source indicates that some scoring paths tolerate missing evidence or fail open, while binder guidance conflicts with code/reference behavior; component-specific unsupported features must not be treated as plugin-wide exclusions.

## Known Risks and Mitigations:
Risk: Skills and tool descriptions bundled in a plugin can introduce incorrect, misleading, or malicious guidance into the agent's context.
Mitigation: Review and scan the plugin and every component before deployment.

Risk: MCP servers and hooks can execute code and reach external systems with the user's or agent's authority.
Mitigation: Guidance calls for human confirmation of campaign parameters, sweep costs, selected uploads, and destructive replacement; offline/dry-run paths avoid selected service or GPU work. Prerequisite checks and no-retry submission rules are scoped safeguards. Binder campaign guidance conflicts between a two-round entry-point cap and an eight-round reference default.

Risk: Optional setup retrieves executable third-party code from moving branches; the supplied fetch excerpt shows no version pin or integrity check. Root notices state that ipSAE executable code is not bundled, while a vendor document describes it as vendored; separately downloaded runtimes, images, models, and datasets introduce additional external dependencies.
Mitigation: Documented safeguards include retaining TLS certificate checks, using fresh environments and output directories, preserving existing data, and obtaining human confirmation before selected destructive or costly operations. These are scoped instructions, not evidence of package-wide enforcement or isolation.

## Disable and Revoke:
Documented workload controls include leaving optional GPU acceleration off, omitting opt-in external logging, and stopping detached training containers when explicitly requested. Plugin-wide uninstall, credential revocation, and revocation timing are not established.
Measured Time to Effect: Not measured (target ≤ 300 s)

## Data Flow and Security:
**Logging and Traceability:** Produces local console output, request/response files, training metrics, TensorBoard data, model logs, commands, configuration provenance, and manifests. Logs/artifacts may contain scientific payloads, sequences, paths and device inventory; W&amp;B training logging is optional and defaults off where documented. Instructions prohibit exposing keys, authorization headers or full credential-bearing environments.
**Data Persisted by Plugin (PLUGIN_DATA or equivalent):** Persists biological inputs in request files, service responses, generated structures/sequences, datasets, embeddings, model checkpoints, simulation snapshots, logs, commands, configuration, and resumable campaign manifests. Downloaded weights, database indexes and host-mounted caches can outlive containers; manifests may record absolute input paths. Optional external experiment logging retains run information outside local artifacts.
**Data Sent to External Services:** Executed hosted workflows transmit biological inputs, complete structures, sequences, alignments, design conditions, parameters, and authentication to selected services; data/literature searches disclose queries. Optional operator-run deployment authenticates to registries/model providers, retrieves software, images, weights and databases, and synchronizes code/configuration and job instructions to clusters. Optional W&amp;B integration sends training losses and run information; documentation lookups must exclude sample data and credentials. These transfers are workflow-dependent, not established installation-time behavior.

**Database Name:** Accesses public protein sequence and structure databases, including UniProt collections, AlphaFold Database, PDB collections, and ColabFold environmental data. Optional local deployments download database indexes or use operator-supplied indexed databases; structural novelty searches can use local reference indexes. File caches and campaign manifests are not databases.
**Database Type**
**☐ Commercial**
**☐ Confidential**
**☐ Internal**
**☐ Open-Source**
**☐ Proprietary**
**☑ Public**
**☐ Regulated**
**☐ None**

**Security Controls**
Scoped controls include redirect refusal, fixed hosted destinations in selected clients, safe output filenames, restrictive alignment-output permissions, file locking, and atomic target-file replacement. Guidance suppresses credentials and protects originals, but differs on dotenv loading and registry-password handling; endpoint scheme checks are not host restrictions, and tool declarations do not establish isolation.

**Exposure to Threats**
**☑ External API/Connector/Service**
**☑ Internal API/Connector/Service**
**☐ Agent-to-Agent Inbound**
**☑ Unattended / Scheduled Execution**
**Exceptions:** Some scanner baselines document narrowly scoped suppressions for particular environment-file or inference-client findings; suppressed findings remain in report JSON. Other baselines explicitly contain no suppressions, so these exceptions are not package-wide permissions.

## Testing Completed:
**☑ Plugin Static Analysis / Scan**
**☐ MCP Server Security Review**
**☐ Dependency / SBOM Review**
**☐ Network Security**
**☐ Product Security**

Recorded evaluation (v0.2.1): Self-assessed; completed; 28 tasks; 56 with-plugin attempts; 56 baseline attempts. [Benchmark results](./BENCHMARK.md).

**Static validation:** Incomplete coverage.

## Plugin Version(s):
**Version:** 0.2.5
**Signing Identifier:** Not recorded for this generated card.
**Content Digest:** N/A
**Signature / Provenance:** Whole-plugin signature file: [plugin.oms.sig](./plugin.oms.sig).

## Reference(s):

## Ethical Considerations:
NVIDIA BioNeMo believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications.  Developers should work with their internal team to ensure this plugin meets requirements for the relevant industry and use case and addresses unforeseen product misuse.

Please report quality, risk, security vulnerabilities or AI Concerns to the package owner; a public reporting channel is not established from the supplied package.
