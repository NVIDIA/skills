# nvidia-nvflare Plugin

## Description:
NVIDIA FLARE skills bundle for converting PyTorch, Lightning and Hugging Face training code into federated jobs, diagnosing jobs, computing federated statistics, and running and reporting Auto-FL optimization campaigns.

This plugin is ready for commercial or non-commercial use.

This plugin is ready for external use

## Owner:
NVIDIA FLARE Team (NVIDIA Corporation)

### License/Terms of Use:
Apache-2.0 AND CC-BY-4.0

## Use Case:
Uses include routing open-ended NVIDIA FLARE questions and converting PyTorch, Lightning or Hugging Face training code into federated jobs validated in simulation. They also include diagnosing failed or stalled jobs and computing federated statistics over tabular or image data. Finally, the skills optimize existing jobs through Auto-FL campaigns and report on campaigns once stopped.

### Compatible Agents:
Claude Code, Codex

### Release Management:
N/A

### Deployment Geography for Use:
Global

## Plugin Package:
**Package Format:** Claude Code plugin, Codex plugin, Cursor plugin
**Manifest Location(s):** plugin.json; .claude-plugin/plugin.json; .codex-plugin/plugin.json; .cursor-plugin/plugin.json
**Package Unit:** Directory
**Client Extension Namespace(s):** Not established from the supplied package.
**Directory Layout:**
```
nvidia-nvflare/
├── .claude-plugin/
├── .codex-plugin/
├── .cursor-plugin/
├── assets/
├── evals/
├── plugin.json
├── skills/  # 9 skills; listed below
└── …  # Other package files
```

## Plugin Components:

### Skills:
| Skill | Verified |
|---|---|
| nvflare-autofl | Verified |
| nvflare-autofl-report | Verified |
| nvflare-convert-huggingface | Verified |
| nvflare-convert-lightning | Verified |
| nvflare-convert-pytorch | Verified |
| nvflare-diagnose-job | Verified |
| nvflare-fed-stats | Verified |
| nvflare-orient | Verified |
| nvflare-shared | Verified |

### Bundled Dependencies:
Runtime prerequisites are not bundled. They include NVFLARE 2.9.0 or later, Python, and PyYAML. Depending on the workflow, they also include PyTorch, Lightning, Transformers, huggingface_hub, pandas, numpy, Pillow, fastdigest, pydicom or nibabel. Matplotlib is optional and is used for plots. Missing packages are installed only after the user confirms a redacted install plan. Build and validation tools are development-only and excluded from the bundle.

## Requirements / Dependencies:
Requires API Key or External Credential: Optional
Credential Type(s): FLARE startup-kit authentication or registered kit IDs, used only for POC or production submission and diagnosis. Simulation needs no credentials. Skills must not inspect credential material or echo credentials embedded in package-index URLs.
Credential Supplied By: POC and production work relies on NVIDIA FLARE startup kits or registered kit IDs that the user supplies from their own FLARE deployment. The plugin defines no credentials of its own.

Do not include secrets in prompts/logs/output or in the package (`plugin.json`, `mcp.json`, headers, env); use least-privilege credentials; rotate keys as appropriate.

**Runtime Environment:** Requires a local executor with Python and NVFLARE 2.9.0 or later, plus the framework dependencies of the selected workflow. Auto-FL trial execution requires Linux pidfd support; Auto-FL reporting requires POSIX file locking.
**Network Access Required:** Network use is optional. With user authorization, Hugging Face Hub downloads pinned to a commit SHA are allowed. Package installs contact package indexes, and the nvflare CLI talks to POC or production servers for submission and diagnosis. Simulator children receive proxy variables. Network-connected loggers and remote tracking stay off unless requested, and the skills grant no advance permission for network actions.
**Subprocess Execution:** The Auto-FL runner starts job.py simulator children with subprocess.Popen, without a shell, in a new session, and with a sanitized environment. It ends them with SIGTERM and then SIGKILL on timeout. Skills also launch nvflare CLI commands, installers and torchrun, and DDP conversions launch training as an external process. No executable hook is bundled.
**File System Access:** The skills read and edit user training and job source within the project and Auto-FL job workspace, with candidate paths confined to that workspace. They write runtime workspaces, exports and logs to a host-provided runtime directory or a temporary directory. On Linux, the Auto-FL runner also reads /proc process environments to track trial processes.

## Capability and Permission Summary:
**Operations Allowed:**

| Operation | Scope |
|---|---|
| Create | Conversion generates client, model and job files beside training code, plus optional aggregator and data-prep files. Auto-FL writes campaign config, state, ledger, manifests, snapshots, run artifacts, plots and reports, and may add Python modules to candidates. Reporting writes Markdown, JSON, plot and lock files. |
| Read | The skills statically read user training source, configs, requirements, site data and checkpoints without importing user modules. They also read campaign state, ledgers, metric artifacts and bounded job logs, including server logs in POC or production. Diagnosis and orientation are read-only and never read private key contents. |
| Update | Conversion rewrites training entrypoints and edits only training, model, job and small config files, without overwriting non-generated files unless asked. Auto-FL applies candidate edits within trust-contract allowed paths, then keeps or restores the best source and appends to the ledger. Reporting and diagnosis modify no sources or state. |
| Delete | During restore or rollback, the Auto-FL runner removes files that candidates created. It also replaces old artifact and snapshot directories, deletes temporary trial workspaces, and may kill stuck simulator children. Other cleanup is limited to generated runtime or output directories. Destructive cleanup of the source tree or Git state, package uninstalls, and cache clearing are prohibited. |
| Execute | Runs nvflare CLI commands and python job.py simulations, and runs torchrun checks. The Auto-FL runner executes user and candidate job code with host privileges. Package installs need user confirmation. POC or production submission happens only after explicit human authorization; conversion never submits jobs. |
| Search | Searches project source with rg when available; otherwise uses nvflare agent inspect source, find, git ls-files or a small Python search. |
| Web Search | No search tool is bundled. Auto-FL campaigns may call for source-backed literature reviews, which would be agent-driven lookups with unchecked source markers. Shared conversion guidance forbids replacing a failed local public check with web search. |

**Changes Host Agent Autonomy:** No hooks, MCP server, or automatic installer are bundled, so skills act only when the agent host invokes them. An uncapped Auto-FL campaign keeps running candidates without pausing until it is interrupted or reaches a stop condition. Federated statistics runs without confirming defaults, except that dependency installation needs confirmation. POC and production submissions require human authorization.

## Known Technical Limitations:
Installing the plugin does not install NVFlare, download models, provision GPUs, or grant permission to submit jobs, and the complete bundle is needed for shared references. Conversion workflows produce simulator jobs and do not implement homomorphic encryption or differential privacy. Statistics privacy filters are heuristic. Auto-FL rollback covers managed source only, and its importer handles only static, supported job patterns.

## Known Risks and Mitigations:
Risk: Skills and tool descriptions bundled in a plugin can introduce incorrect, misleading, or malicious guidance into the agent's context.
Mitigation: Review and scan the plugin and every component before deployment.

Risk: MCP servers and hooks can execute code and reach external systems with the user's or agent's authority.
Mitigation: Instructions include several safeguards. Autonomous campaigns should run in a disposable container or VM. Runs have a default 900-second timeout and a no-progress watchdog, and repeated crashes stop a campaign. Raising the candidate cap needs user approval and a confirmation flag. Logs never authorize execution, and POC or production submission requires human authorization.

Risk: The bundle ships executable Python scripts: a campaign runner, an importer, a guard, a plotter, a report generator, and a Hugging Face snapshot resolver. The runner executes user and candidate job code with host privileges, and the Auto-FL skill declares a blast radius that includes production submission. Full skill directories also include evaluation fixtures, which are grading data and not runtime instructions.
Mitigation: Packaging copies real tracked files, preserves permissions, and uses no symlinks. The builder checks bundled skill files against retained per-skill resource lists. The source says to install the complete skill set together and treats evaluation suites as grading data. It recommends a disposable container or dedicated VM for autonomous Auto-FL campaigns.

## Disable and Revoke:
Source instruction: create a stop file, STOP_AUTOFL or .nvflare/autofl/STOP in the job directory, to halt the Auto-FL candidate prepare and evaluate actions. Abandon any pending candidate, and remove the stop file to resume. No plugin uninstall procedure is described in the source.
Measured Time to Effect: Not measured (target ≤ 300 s)

## Data Flow and Security:
**Logging and Traceability:** Each Auto-FL baseline and candidate run writes its stdout and stderr to a per-run run.log under autofl_runs, with in-memory capture capped at 1 MiB. Conversion diagnostics go to a runtime logs directory. Install plans are recorded in redacted form.
**Data Persisted by Plugin (PLUGIN_DATA or equivalent):** Auto-FL keeps the following in the job directory: autofl.yaml, results.tsv, campaign state, metadata and lock files under .nvflare/autofl, candidate manifests, snapshots, run artifacts, progress plots and reports. Environment variable values are not stored. Simulation workspaces, exports, metrics, statistics output and logs persist in a runtime or temporary directory.
**Data Sent to External Services:** When the user authorizes it, the Hugging Face resolver queries the Hub for commit SHAs and downloads pinned snapshots. Package installs contact package indexes. Operator-authorized POC or production submissions send job packages to FLARE servers, and diagnosis pulls their logs. Remote tracking stays off unless requested. Site data stays external, and generated code must not send weights, data or credentials elsewhere.

**Database Name:** No database is described. Campaign state, ledgers and results are stored as files in the job workspace and runtime directories.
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
Instructions treat source, logs and requirements as untrusted evidence and redact secrets. Checkpoints load with weights_only, statistics privacy filters stay wired, and the HF resolver requires full commit SHAs. Auto-FL gives children an allowlisted environment, confines edits to trust-contract paths, uses a workspace lock, and requires human confirmation for command prefixes and production submissions. Sandboxing is left to the host.

**Exposure to Threats**
**☑ External API/Connector/Service**
**☐ Internal API/Connector/Service**
**☐ Agent-to-Agent Inbound**
**☐ Unattended / Scheduled Execution**
**Exceptions:** Auto-FL declares a scanner baseline for partial inspection of bundled scripts and SKILL.md.

## Testing Completed:
**☑ Plugin Static Analysis / Scan**
**☐ MCP Server Security Review**
**☐ Dependency / SBOM Review**
**☐ Network Security**
**☐ Product Security**

Evaluation: PASS with partial coverage; best agent Codex, 85.38/100; 5 tasks; 10 with-plugin attempts; 10 baseline attempts.

3 with-plugin attempts recorded execution errors.

Static validation: Incomplete coverage; 177 files represented; 3,148 check records completed. Gitleaks, Bandit and Semgrep completed.

## Plugin Version(s):
**Version:** 1.0.1
**Signing Identifier:** Not recorded for this generated card.
**Content Digest:** N/A
**Signature / Provenance:** The whole-plugin signature is included as `plugin.oms.sig`.

## Reference(s):

- [NVIDIA FLARE source repository](https://github.com/NVIDIA/NVFlare)
- [Benchmark](BENCHMARK.md)

## Ethical Considerations:
NVIDIA FLARE Team (NVIDIA Corporation) believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications.  Developers should work with their internal team to ensure this plugin meets requirements for the relevant industry and use case and addresses unforeseen product misuse.

For ordinary bugs and product feedback, use the NVIDIA/skills issue tracker. Report potential security vulnerabilities privately to NVIDIA PSIRT at psirt@nvidia.com.
