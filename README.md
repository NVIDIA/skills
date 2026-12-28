<!-- SPDX-License-Identifier: Apache-2.0 AND CC-BY-4.0 -->
<!-- Copyright (c) 2026 NVIDIA Corporation. All rights reserved. -->

# NVIDIA Agent Skills and Plugins

**Official, NVIDIA-verified Agent Skills & Plugins for Claude Code, Codex, and other coding agents.**

[![NVIDIA](https://img.shields.io/badge/NVIDIA-Verified-76B900?style=flat&logo=nvidia&logoColor=white)](https://nvidia.com)
[![Agent Skills Spec](https://img.shields.io/badge/Agent%20Skills-Specification-blue)](https://agentskills.io)
[![Agent Plugins Spec](https://img.shields.io/badge/Agent%20Plugins-Specification-blue)](https://agent-plugins.org)
[![Claude Code Plugins](https://img.shields.io/badge/Claude%20Code-Plugins-D97757)](https://code.claude.com/docs/en/plugins-reference)
[![License](https://img.shields.io/badge/License-Apache%202.0%20%2B%20CC--BY--4.0-green.svg)](#license)

> 📖 **Docs:** [docs.nvidia.com/skills](https://docs.nvidia.com/skills) &nbsp;·&nbsp;
> 📺 **Livestream:** [From Vulnerable to Verified](https://www.youtube.com/watch?v=sVpKonYJ4D4&list=PL5B692fm6--vEL0FwctKghCpyEnBGAQJA&index=1) &nbsp;·&nbsp;
> 📝 **Blog:** [NVIDIA Verified Agent Skills: Capability Governance for AI Agents](https://developer.nvidia.com/blog/nvidia-verified-agent-skills-provide-capability-governance-for-ai-agents/)

---

Skills are portable instruction sets that teach AI agents how to use NVIDIA software optimally: Physical AI and robotics workflows, simulation, CUDA-X libraries, RAG and AI Blueprints, and platform tools. Plugins bundle a product's skills, plus a local MCP server where the product needs one, into a single install for Claude Code, Codex, Cursor, and other agents.

This repository is a catalog of both. Skills are maintained in their respective product repos and mirrored here daily through an automated sync pipeline. Plugins are maintained by product teams in their own repos, mirrored here through a matching plugin sync, and published to build.nvidia.com and the major agent marketplaces. Every skill and every NVIDIA Verified Plugin is signed, scanned, and evaluated before it ships. New skills and plugins are added continuously, so check back for updates. We are building this infrastructure in the open, and contributions are welcome. See the [Roadmap](#roadmap) for what is planned next.

---

## Quickstart

Install individual **skills** with the [`skills` CLI](https://github.com/vercel-labs/skills), or install a whole product toolset as an NVIDIA Verified **plugin**:

<!-- TODO: run a real install test of every plugin command, and confirm the OpenClaw and Hermes skill paths, before merge. -->

| Agent | Skills | Plugins |
|-------|--------|---------|
| **Claude Code** | `npx skills add nvidia/skills --agent claude-code` | `/plugin marketplace add NVIDIA/skills`<br>`/plugin install <plugin>@nvidia-official` |
| **Codex** | `npx skills add nvidia/skills --agent codex` | `codex plugin marketplace add NVIDIA/skills`<br>`codex plugin add <plugin>@nvidia-official` |
| **Cursor** | `npx skills add nvidia/skills --agent cursor` | [Cursor Marketplace](https://cursor.com/marketplace), or add the `NVIDIA/skills` marketplace |
| **Gemini CLI** | `npx skills add nvidia/skills --agent gemini-cli` | — |
| **Google Antigravity** | `npx skills add nvidia/skills --agent antigravity` | — |
| **OpenClaw** | [ClawHub](https://clawhub.ai) | [ClawHub](https://clawhub.ai) |
| **Hermes** | Hermes Hub | [Hermes plugin marketplace](https://hermes-agent.nousresearch.com/docs/plugins) |
| **Other agents** (Kiro, Snowflake CoCo, …) | `npx skills add nvidia/skills --agent <agent>` | — |

- **Skills:** the CLI prompts you to choose skills and an install destination; you do not need to clone this repo. Browse the [Skill Catalog](#skill-catalog).
- **Plugins:** replace `<plugin>` with a name from the **Plugin** column of the [Plugin Catalog](#plugin-catalog). Verified Plugins are also listed in the Anthropic, Codex, and Cursor plugin directories.
- **Not sure what you need?** Start with the NVIDIA Skill Finder skill, which searches this catalog and installs the right skills for your use case: `npx skills add nvidia/skills --skill nvidia-skill-finder --yes`. As a plugin, install `nvidia-skills`, which also recommends Verified Plugins first.

> **Requires a current `skills` CLI (v1.5.16 or newer).** Installing via `npx skills@latest add nvidia/skills` always uses the latest. On older CLIs (v1.5.15 and earlier), skills may install but not appear in Claude Code — see [Troubleshooting](docs/advanced-install.mdx#troubleshooting).

A skill is available the next time your agent loads skills and encounters a relevant task. For example, ask your agent to "solve a linear programming problem with cuOpt" and the skill guides it through the cuOpt Python API. In Claude Code, run `/reload-skills` to load newly installed skills in your current session.

### Install One Skill Without Prompts

Use this when you already know the skill name and want to skip prompts.

```bash
npx skills add nvidia/skills --skill cuopt-numerical-optimization-api --yes
```

Replace `cuopt-numerical-optimization-api` with any skill name from the [Skill Catalog](#skill-catalog).

### Install for a Specific Agent

Use `--agent` to target a specific AI coding agent. Initially, we'll support common client targets, expanding the list over time. For the full list of clients supported by the spec, see the [`skills` CLI Supported Agents table](https://github.com/vercel-labs/skills#supported-agents).

**Claude Code**

```bash
npx skills add nvidia/skills --skill cuopt-numerical-optimization-api --agent claude-code
```

**Codex**

```bash
npx skills add nvidia/skills --skill cuopt-numerical-optimization-api --agent codex
```

**Snowflake CoCo**

```bash
npx skills add nvidia/skills --skill cuopt-numerical-optimization-api --agent cortex
```

**Cursor**

```bash
npx skills add nvidia/skills --skill cuopt-numerical-optimization-api --agent cursor
```

**Kiro**

```bash
npx skills add nvidia/skills --skill cuopt-numerical-optimization-api --agent kiro-cli
```

**Gemini CLI**

```bash
npx skills add nvidia/skills --skill cuopt-numerical-optimization-api --agent gemini-cli
```

**Google Antigravity**

```bash
npx skills add nvidia/skills --skill cuopt-numerical-optimization-api --agent antigravity
```

Use `--agent` more than once to install the same skill into multiple agents.

```bash
npx skills add nvidia/skills \
  --skill cuopt-numerical-optimization-api \
  --agent claude-code \
  --agent codex \
  --agent cursor \
  --agent gemini-cli \
  --agent antigravity \
  --agent kiro-cli
```

### Keep Skills Up to Date

New skills land continuously, and existing ones are revised, renamed, or consolidated as the catalog evolves. Refresh what you have installed with:

```bash
npx skills update
```

Run it interactively and the CLI also flags skills that were removed or merged upstream (for example, when several skills are consolidated into one) and offers to remove the stale local copies. Use `npx skills list` to see what is installed and `npx skills check` to preview what is out of date first.

### Browse the Catalog

Use this when you want to see available NVIDIA skills before installing anything.

```bash
npx skills add nvidia/skills --list
```

For non-interactive installs, global installs, agent-specific installs, updates, removals, and fallback manual copying, see [Advanced installation](docs/advanced-install.mdx).

---

## Skill Catalog

<!-- skills-table-start -->
| Product | Description | Skills |
|---------|-------------|--------|
| **Aerial CUDA-Accelerated RAN** | GPU-accelerated 5G/6G RAN software (Aerial SDK, cuBB), including troubleshooting of build, container deploy and runtime failures such as nvIPC attach, cell configuration, test vectors, and host setup (hugepages, PTP, CUDA). | [`aerial-sdk-troubleshooting`](skills/aerial-sdk-troubleshooting/SKILL.md) |
| **AISim** | Plan LLM inference serving offline with the AISim simulator, on CPU only — size how many GPUs of which type a request rate and latency SLA need, and rank serving configurations for a chosen GPU type and budget. | [`aisim-deployment-search`](skills/aisim-deployment-search/SKILL.md), [`aisim-gpu-selection-and-sizing`](skills/aisim-gpu-selection-and-sizing/SKILL.md) |
| **ALCHEMI Toolkit** | GPU-accelerated atomistic simulation and machine-learned interatomic potential workflows, including batched relaxation, molecular dynamics, training and fine-tuning, and Zarr datasets. | [`nvalchemi-toolkit`](skills/nvalchemi-toolkit/SKILL.md) |
| **Audio Effects (AFX) SDK** | Install the NVIDIA Audio Effects SDK, run sample apps, build C/C++ applications using its APIs, and troubleshoot. | [`ai4m-afx-sdk-setup`](skills/ai4m-afx-sdk-setup/SKILL.md), [`ai4m-afx-sdk-run`](skills/ai4m-afx-sdk-run/SKILL.md), [`ai4m-afx-sdk-dev`](skills/ai4m-afx-sdk-dev/SKILL.md), [`ai4m-afx-sdk-troubleshoot`](skills/ai4m-afx-sdk-troubleshoot/SKILL.md) |
| **Augmented Reality (AR) SDK** | Install the NVIDIA Augmented Reality SDK, run sample apps, build C/C++ applications using its APIs, and troubleshoot. | [`ai4m-ar-sdk-setup`](skills/ai4m-ar-sdk-setup/SKILL.md), [`ai4m-ar-sdk-run`](skills/ai4m-ar-sdk-run/SKILL.md), [`ai4m-ar-sdk-dev`](skills/ai4m-ar-sdk-dev/SKILL.md), [`ai4m-ar-sdk-troubleshoot`](skills/ai4m-ar-sdk-troubleshoot/SKILL.md) |
| **Auto Ontology** | Set up Auto Ontology, model and publish its semantic layer, and run validated text-to-SQL queries through it. | [`nvidia-ontology-setup`](skills/nvidia-ontology-setup/SKILL.md), [`nvidia-ontology-management`](skills/nvidia-ontology-management/SKILL.md), [`nvidia-ontology-query`](skills/nvidia-ontology-query/SKILL.md) |
| **BioNeMo Libraries** | Accelerate cheminformatics, genomic analysis, biomolecular structure prediction, molecular dynamics, and equivariant model development with NVIDIA GPU libraries and tools. | [`bioir-bench-perf-oss`](skills/bioir-bench-perf-oss/SKILL.md), [`bioir-make-data-pipeline`](skills/bioir-make-data-pipeline/SKILL.md), [`bioir-model-onboard`](skills/bioir-model-onboard/SKILL.md), [`bionemo-cuequivariance`](skills/bionemo-cuequivariance/SKILL.md), [`bionemo-cuequivariance-jax`](skills/bionemo-cuequivariance-jax/SKILL.md), [`bionemo-cuequivariance-torch`](skills/bionemo-cuequivariance-torch/SKILL.md), [`bionemo-cupotential-install`](skills/bionemo-cupotential-install/SKILL.md), [`bionemo-cupotential-openmm`](skills/bionemo-cupotential-openmm/SKILL.md), [`bionemo-cupotential-custom-potentials`](skills/bionemo-cupotential-custom-potentials/SKILL.md), [`bionemo-cupotential-validate`](skills/bionemo-cupotential-validate/SKILL.md), [`bionemo-cupotential-benchmark`](skills/bionemo-cupotential-benchmark/SKILL.md), [`bionemo-nvmolkit-usage`](skills/bionemo-nvmolkit-usage/SKILL.md), [`bionemo-parabricks`](skills/bionemo-parabricks/SKILL.md), [`bionemo-genomics-workflow-acceleration`](skills/bionemo-genomics-workflow-acceleration/SKILL.md) |
| **BioNeMo NIMs** | Run and combine BioNeMo NIM microservices for biomolecular research and drug discovery through hosted APIs or local deployments. | [`bionemo-drug-discovery-pipeline`](skills/bionemo-drug-discovery-pipeline/SKILL.md), [`bionemo-msa-structure-prediction-pipeline`](skills/bionemo-msa-structure-prediction-pipeline/SKILL.md), [`bionemo-openfold2-nim`](skills/bionemo-openfold2-nim/SKILL.md), [`bionemo-molmim-nim`](skills/bionemo-molmim-nim/SKILL.md), [`bionemo-diffdock-nim`](skills/bionemo-diffdock-nim/SKILL.md), [`bionemo-genmol-nim`](skills/bionemo-genmol-nim/SKILL.md), [`bionemo-evo2-nim`](skills/bionemo-evo2-nim/SKILL.md), [`bionemo-rfdiffusion-nim`](skills/bionemo-rfdiffusion-nim/SKILL.md), [`bionemo-rfd4-proteina-nim`](skills/bionemo-rfd4-proteina-nim/SKILL.md), [`bionemo-openfold3-nim`](skills/bionemo-openfold3-nim/SKILL.md), [`bionemo-proteinmpnn-nim`](skills/bionemo-proteinmpnn-nim/SKILL.md), [`bionemo-msa-search-nim`](skills/bionemo-msa-search-nim/SKILL.md), [`bionemo-boltz2-nim`](skills/bionemo-boltz2-nim/SKILL.md) |
| **BioNeMo Open Models** | Apply BioNeMo open models to molecular property prediction and generative protein design. | [`bionemo-codonfm-setup`](skills/bionemo-codonfm-setup/SKILL.md), [`bionemo-codonfm-embed`](skills/bionemo-codonfm-embed/SKILL.md), [`bionemo-codonfm-score`](skills/bionemo-codonfm-score/SKILL.md), [`bionemo-codonfm-finetune`](skills/bionemo-codonfm-finetune/SKILL.md), [`bionemo-complexa-evaluate-pdbs`](skills/bionemo-complexa-evaluate-pdbs/SKILL.md), [`bionemo-complexa-sweep`](skills/bionemo-complexa-sweep/SKILL.md), [`bionemo-complexa-target`](skills/bionemo-complexa-target/SKILL.md), [`bionemo-kermt-add-cmim-pretrain`](skills/bionemo-kermt-add-cmim-pretrain/SKILL.md), [`bionemo-kermt-continue-pretrain`](skills/bionemo-kermt-continue-pretrain/SKILL.md), [`bionemo-kermt-embed`](skills/bionemo-kermt-embed/SKILL.md), [`bionemo-kermt-finetune`](skills/bionemo-kermt-finetune/SKILL.md), [`bionemo-kermt-infer`](skills/bionemo-kermt-infer/SKILL.md), [`bionemo-kermt-monitor`](skills/bionemo-kermt-monitor/SKILL.md), [`bionemo-kermt-pretrain-scratch`](skills/bionemo-kermt-pretrain-scratch/SKILL.md), [`bionemo-kermt-setup`](skills/bionemo-kermt-setup/SKILL.md) |
| **CCCL** | Official NVIDIA guidance for CUDA C++ with CCCL (Thrust, CUB, libcu++), including replacing hand-written kernels with CCCL algorithms, porting to CCCL 3.x / CUDA 13, performance, streams, and deterministic results. | [`cccl`](skills/cccl/SKILL.md) |
| **CDF AnomalyGen** | Run Cosmos Data Factory AnomalyGen workflows for fine-tuning, synthetic defect generation, evaluation, refinement, and pseudo-labeling. | [`cdf-anomalygen`](skills/cdf-anomalygen/SKILL.md) |
| **CDF Augmentation** | Author, validate, and run Cosmos Data Factory augmentation pipelines for image and video generation and transformation. | [`cdf-augmentation`](skills/cdf-augmentation/SKILL.md) |
| **CDF Auto-Labeling** | Build and run Cosmos Data Factory auto-labeling pipelines for video enhancement, tracking, captioning, and question generation. | [`cdf-auto-labeling`](skills/cdf-auto-labeling/SKILL.md) |
| **CDF Curation and Retrieval** | Author, validate, and run Cosmos Data Factory curation and retrieval pipelines. | [`cdf-curation-and-retrieval`](skills/cdf-curation-and-retrieval/SKILL.md) |
| **CDF Simulation** | Build and validate Cosmos Data Factory Simulation jobs and compiled payloads for PCB-AOI workflows. | [`cdf-simulation`](skills/cdf-simulation/SKILL.md) |
| **CompileIQ** | Compiler autotuning for CUDA C++, Triton, and Helion kernels; set up CompileIQ, apply Booster Packs, pick a search space, write the objective, run and debug the search, and validate the winning configuration. | [`compileiq-author-objective`](skills/compileiq-author-objective/SKILL.md), [`compileiq-booster-pack`](skills/compileiq-booster-pack/SKILL.md), [`compileiq-bootstrap`](skills/compileiq-bootstrap/SKILL.md), [`compileiq-debug`](skills/compileiq-debug/SKILL.md), [`compileiq-run-search`](skills/compileiq-run-search/SKILL.md), [`compileiq-search-space`](skills/compileiq-search-space/SKILL.md), [`compileiq-validate-result`](skills/compileiq-validate-result/SKILL.md) |
| **Cosmos Data Factory Orchestration** | Build, run and monitor Cosmos Data Factory pipelines for image and video generation and transformation. | [`cdf-orchestration-preflight`](skills/cdf-orchestration-preflight/SKILL.md), [`cdf-orchestration-setup`](skills/cdf-orchestration-setup/SKILL.md), [`cdf-orchestration-write-dag`](skills/cdf-orchestration-write-dag/SKILL.md), [`cdf-autonomous-vehicle-dataset-generation`](skills/cdf-autonomous-vehicle-dataset-generation/SKILL.md), [`cdf-defect-image-generation`](skills/cdf-defect-image-generation/SKILL.md), [`cdf-event-video-generation`](skills/cdf-event-video-generation/SKILL.md), [`cdf-image-attribute-augmentation`](skills/cdf-image-attribute-augmentation/SKILL.md), [`cdf-video-data-augmentation`](skills/cdf-video-data-augmentation/SKILL.md) |
| **CUDA Python** | Official NVIDIA guidance for CUDA Python (cuda-core, cuda-bindings, cuda-pathfinder), including compiling and launching kernels from Python, porting from PyCUDA, interop with CuPy/PyTorch/Numba, and locating CUDA headers and libraries. | [`cuda-python`](skills/cuda-python/SKILL.md) |
| **CUDA-Q** | Use for CUDA-Q setup, simulation targets, QPU access, and @cudaq.kernel authoring guidance. | [`cudaq-guide`](skills/cudaq-guide/SKILL.md), [`cudaq-importing`](skills/cudaq-importing/SKILL.md) |
| **CUDA-Q Algorithms** | Use CUDA-Q Algorithms contracts for state-preparation injection, QSP/QSVT, chemistry, dynamics, and primitives; excludes CUDA-Q setup and standalone kernels. | [`cudaq-algorithms`](skills/cudaq-algorithms/SKILL.md) |
| **cuDF** | Official NVIDIA-authored guidance for NVIDIA cuDF GPU DataFrames, pandas acceleration, dask-cuDF, ETL, joins, groupby, CSV/Parquet I/O, nullable semantics, and multi-GPU DataFrame workloads. | [`accelerated-computing-cudf`](skills/accelerated-computing-cudf/SKILL.md), [`cudf-query-engine-builder`](skills/cudf-query-engine-builder/SKILL.md) |
| **cuDNN Frontend** | Install cuDNN and compile, serialize, and reload C++ execution plans. | [`cudnn-compile-and-serialize`](skills/cudnn-compile-and-serialize/SKILL.md), [`cudnn-install`](skills/cudnn-install/SKILL.md) |
| **cuGraph** | Accelerate graph analytics with cuGraph and pylibcugraph, including multi-GPU and multi-node workflows. | [`accelerated-computing-cugraph`](skills/accelerated-computing-cugraph/SKILL.md) |
| **cuML** | Official NVIDIA-authored guidance for cuML GPU machine learning, scikit-learn acceleration with cuml.accel, API compatibility, multi-GPU process execution, and model export. | [`cuml`](skills/cuml/SKILL.md) |
| **cuOpt** | GPU-accelerated optimization — LP, MILP, QP, and VRP. | [`cuopt-multi-objective-exploration`](skills/cuopt-multi-objective-exploration/SKILL.md), [`cuopt-mip-algorithm-discovery`](skills/cuopt-mip-algorithm-discovery/SKILL.md), [`cuopt`](skills/cuopt/SKILL.md) |
| **cuPhoton** | CUDA-accelerated Python tools for astronomical imaging, radio interferometry, and X-ray trace analysis. | [`cuphoton-discover`](skills/cuphoton-discover/SKILL.md), [`cuphoton-read-fits`](skills/cuphoton-read-fits/SKILL.md), [`cuphoton-align-fits`](skills/cuphoton-align-fits/SKILL.md), [`cuphoton-measure-signal-delay`](skills/cuphoton-measure-signal-delay/SKILL.md), [`cuphoton-run-transient-chain`](skills/cuphoton-run-transient-chain/SKILL.md), [`cuphoton-propagate-uncertainty`](skills/cuphoton-propagate-uncertainty/SKILL.md) |
| **CUTLASS** | Help developers migrate CuTe DSL code across releases using official deprecation guidance. | [`cute-dsl-deprecation-migration`](skills/cute-dsl-deprecation-migration/SKILL.md) |
| **DALI** | GPU-accelerated data loading and processing with NVIDIA DALI. | [`dali-dynamic-mode`](skills/dali-dynamic-mode/SKILL.md) |
| **DAQIRI** | Guide DAQIRI setup, configuration, troubleshooting, and first benchmarks. | [`daqiri-onboarding`](skills/daqiri-onboarding/SKILL.md) |
| **DeepStream** | Agentic skills for guided DeepStream development. | [`amc-run-rtsp-calibration`](skills/amc-run-rtsp-calibration/SKILL.md), [`amc-run-sample-calibration`](skills/amc-run-sample-calibration/SKILL.md), [`amc-run-video-calibration`](skills/amc-run-video-calibration/SKILL.md), [`amc-setup-calibration-stack`](skills/amc-setup-calibration-stack/SKILL.md), [`deepstream-dev`](skills/deepstream-dev/SKILL.md), [`deepstream-generate-pipeline`](skills/deepstream-generate-pipeline/SKILL.md), [`deepstream-import-vision-model`](skills/deepstream-import-vision-model/SKILL.md), [`deepstream-profile-pipeline`](skills/deepstream-profile-pipeline/SKILL.md), [`deepstream-run-mv3dt`](skills/deepstream-run-mv3dt/SKILL.md), [`deepstream-sop`](skills/deepstream-sop/SKILL.md), [`rtvi-cv-customize-model`](skills/rtvi-cv-customize-model/SKILL.md), [`rtvi-cv-scaffold-vss-service`](skills/rtvi-cv-scaffold-vss-service/SKILL.md), [`rtvi-vlm-customize-model`](skills/rtvi-vlm-customize-model/SKILL.md) |
| **DGX Spark Skills** | Agent guidance for DGX Spark and related GB10 system identification, troubleshooting, updates, playbooks, NVIDIA Sync, diagnostics, and support. | [`dgx-spark-skills`](skills/dgx-spark-skills/SKILL.md) |
| **Digital Health** | Agent skills for (1) the clinical ASR evaluation flywheel — term curation, synthetic clinical-speech benchmark generation, KER (Keyword Error Rate) scoring, and fine-tune guidance; (2) the ambient healthcare agent creation with Nemotron Voice Agent. | [`digital-health-clinical-asr-setup`](skills/digital-health-clinical-asr-setup/SKILL.md), [`digital-health-clinical-asr-build`](skills/digital-health-clinical-asr-build/SKILL.md), [`digital-health-clinical-asr-eval`](skills/digital-health-clinical-asr-eval/SKILL.md), [`digital-health-clinical-asr-finetune`](skills/digital-health-clinical-asr-finetune/SKILL.md), [`ambient-healthcare-agent-with-nemotron-voice-agent`](skills/ambient-healthcare-agent-with-nemotron-voice-agent/SKILL.md) |
| **DOCA** | Teach AI agents to use the NVIDIA DOCA SDK on BlueField DPUs and ConnectX NICs — setup, libraries, services, tools, deployment, and debugging. | [`doca-bare-metal-deployment`](skills/doca-bare-metal-deployment/SKILL.md), [`doca-bf3-deployment`](skills/doca-bf3-deployment/SKILL.md), [`doca-bf4-deployment`](skills/doca-bf4-deployment/SKILL.md), [`doca-container-deployment`](skills/doca-container-deployment/SKILL.md), [`doca-debug`](skills/doca-debug/SKILL.md), [`doca-hardware-safety`](skills/doca-hardware-safety/SKILL.md), [`doca-programming-guide`](skills/doca-programming-guide/SKILL.md), [`doca-public-knowledge-map`](skills/doca-public-knowledge-map/SKILL.md), [`doca-setup`](skills/doca-setup/SKILL.md), [`doca-structured-tools-contract`](skills/doca-structured-tools-contract/SKILL.md), [`doca-upgrade`](skills/doca-upgrade/SKILL.md), [`doca-version`](skills/doca-version/SKILL.md), [`doca-aes-gcm`](skills/doca-aes-gcm/SKILL.md), [`doca-argp`](skills/doca-argp/SKILL.md), [`doca-comch`](skills/doca-comch/SKILL.md), [`doca-common`](skills/doca-common/SKILL.md), [`doca-compress`](skills/doca-compress/SKILL.md), [`doca-devemu`](skills/doca-devemu/SKILL.md), [`doca-dma`](skills/doca-dma/SKILL.md), [`doca-dpa`](skills/doca-dpa/SKILL.md), [`doca-dpdk-bridge`](skills/doca-dpdk-bridge/SKILL.md), [`doca-erasure-coding`](skills/doca-erasure-coding/SKILL.md), [`doca-eth`](skills/doca-eth/SKILL.md), [`doca-flow`](skills/doca-flow/SKILL.md), [`doca-gpunetio`](skills/doca-gpunetio/SKILL.md), [`doca-mgmt`](skills/doca-mgmt/SKILL.md), [`doca-pcc`](skills/doca-pcc/SKILL.md), [`doca-rdma`](skills/doca-rdma/SKILL.md), [`doca-rmax`](skills/doca-rmax/SKILL.md), [`doca-sha`](skills/doca-sha/SKILL.md), [`doca-sta`](skills/doca-sta/SKILL.md), [`doca-telemetry`](skills/doca-telemetry/SKILL.md), [`doca-telemetry-exporter`](skills/doca-telemetry-exporter/SKILL.md), [`doca-urom`](skills/doca-urom/SKILL.md), [`doca-verbs`](skills/doca-verbs/SKILL.md), [`doca-argus`](skills/doca-argus/SKILL.md), [`doca-dms`](skills/doca-dms/SKILL.md), [`doca-dts`](skills/doca-dts/SKILL.md), [`doca-firefly`](skills/doca-firefly/SKILL.md), [`doca-urom-svc`](skills/doca-urom-svc/SKILL.md), [`doca-bench`](skills/doca-bench/SKILL.md), [`doca-caps`](skills/doca-caps/SKILL.md), [`doca-comm-channel-admin`](skills/doca-comm-channel-admin/SKILL.md), [`doca-flow-tune`](skills/doca-flow-tune/SKILL.md), [`doca-ngauge`](skills/doca-ngauge/SKILL.md), [`doca-pcc-counters`](skills/doca-pcc-counters/SKILL.md), [`doca-perftest`](skills/doca-perftest/SKILL.md), [`doca-pipeline-language-developer-tools`](skills/doca-pipeline-language-developer-tools/SKILL.md), [`doca-sha-offload-engine`](skills/doca-sha-offload-engine/SKILL.md), [`doca-socket-relay`](skills/doca-socket-relay/SKILL.md), [`doca-spcx-cc`](skills/doca-spcx-cc/SKILL.md), [`doca-telemetry-traceback-application`](skills/doca-telemetry-traceback-application/SKILL.md), [`doca-telemetry-utils`](skills/doca-telemetry-utils/SKILL.md) |
| **Dynamo** | NVIDIA Dynamo workflows for recipe selection and deployment, router modes, disaggregated NIXL/UCX/NCCL interconnect validation, Nsight Operator profiling, frontend benchmarking, coding-agent harnesses, and day-2 failure triage. | [`dynamo-agent-harness`](skills/dynamo-agent-harness/SKILL.md), [`dynamo-deploy-recipe`](skills/dynamo-deploy-recipe/SKILL.md), [`dynamo-find-serving-recipe`](skills/dynamo-find-serving-recipe/SKILL.md), [`dynamo-frontend-benchmark`](skills/dynamo-frontend-benchmark/SKILL.md), [`dynamo-interconnect-check`](skills/dynamo-interconnect-check/SKILL.md), [`dynamo-profile-with-nsight-operator`](skills/dynamo-profile-with-nsight-operator/SKILL.md), [`dynamo-router-starter`](skills/dynamo-router-starter/SKILL.md), [`dynamo-troubleshoot`](skills/dynamo-troubleshoot/SKILL.md) |
| **Earth2Studio** | Open-source deep-learning framework for exploring, building and deploying AI weather/climate workflows. | [`earth2studio-create-datasource`](skills/earth2studio-create-datasource/SKILL.md), [`earth2studio-create-diagnostic`](skills/earth2studio-create-diagnostic/SKILL.md), [`earth2studio-create-prognostic`](skills/earth2studio-create-prognostic/SKILL.md), [`earth2studio-data-fetch`](skills/earth2studio-data-fetch/SKILL.md), [`earth2studio-deterministic-forecast`](skills/earth2studio-deterministic-forecast/SKILL.md), [`earth2studio-discover`](skills/earth2studio-discover/SKILL.md), [`earth2studio-install`](skills/earth2studio-install/SKILL.md) |
| **ETHOS.md** | Capture an AI agent's purpose, boundaries, and success criteria in a portable ethos.md that developers, reviewers, and evaluators share. | [`ethos-orchestrate`](skills/ethos-orchestrate/SKILL.md), [`ethos-explore`](skills/ethos-explore/SKILL.md), [`ethos-write`](skills/ethos-write/SKILL.md) |
| **FastGen** | Set up FastGen, prepare datasets, run inference and diffusion distillation, and extend networks, modalities, and methods. | [`fastgen-add-method`](skills/fastgen-add-method/SKILL.md), [`fastgen-add-modality`](skills/fastgen-add-modality/SKILL.md), [`fastgen-add-network`](skills/fastgen-add-network/SKILL.md), [`fastgen-configure`](skills/fastgen-configure/SKILL.md), [`fastgen-dataset`](skills/fastgen-dataset/SKILL.md), [`fastgen-develop`](skills/fastgen-develop/SKILL.md), [`fastgen-inference`](skills/fastgen-inference/SKILL.md), [`fastgen-runtime`](skills/fastgen-runtime/SKILL.md), [`fastgen-setup`](skills/fastgen-setup/SKILL.md), [`fastgen-train`](skills/fastgen-train/SKILL.md), [`fastgen-validate`](skills/fastgen-validate/SKILL.md) |
| **FoundationPose Perception Pipeline** | Set up the FoundationPose perception stack, adapt BOP datasets, and run or evaluate pose inference with TAO Deploy depth. | [`foundationpose-setup`](skills/foundationpose-setup/SKILL.md), [`foundationpose-pipeline`](skills/foundationpose-pipeline/SKILL.md) |
| **G-Assist** | Check or change a machine's NVIDIA display and GPU settings such as resolution, refresh rate, V-Sync, G-SYNC, brightness, color, and GPU performance, via the G-Assist MCP server. | [`g-assist-mcp-skill`](skills/g-assist-mcp-skill/SKILL.md) |
| **HoloHub** | Build, run, debug, benchmark, and develop Holoscan applications and Holoscan Modules with validated lifecycle workflows. | [`holoscan-app-debug-build-run`](skills/holoscan-app-debug-build-run/SKILL.md), [`holoscan-app-lifecycle`](skills/holoscan-app-lifecycle/SKILL.md), [`holoscan-module-lifecycle`](skills/holoscan-module-lifecycle/SKILL.md) |
| **Holoscan SDK** | Install and set up the Holoscan SDK on any platform (container, Debian, Python, Conda, or source). | [`holoscan-install-debian`](skills/holoscan-install-debian/SKILL.md), [`holoscan-install-source`](skills/holoscan-install-source/SKILL.md), [`holoscan-install-wheel`](skills/holoscan-install-wheel/SKILL.md), [`holoscan-install-conda`](skills/holoscan-install-conda/SKILL.md), [`holoscan-install-container`](skills/holoscan-install-container/SKILL.md), [`holoscan-setup`](skills/holoscan-setup/SKILL.md) |
| **Holoscan Sensor Bridge** | Agent-ready skills for Holoscan Sensor Bridge devkit workflows, including demo environment bring-up, FPGA flashing for Lattice and VB1940 hardware, example application execution, QA test-plan automation, and support for configuring and using the Holoscan Sensor Bridge FPGA intellectual property (IP) core. | [`hsb-setup`](skills/hsb-setup/SKILL.md), [`hsb-flash`](skills/hsb-flash/SKILL.md), [`hsb-app`](skills/hsb-app/SKILL.md), [`hsb-test`](skills/hsb-test/SKILL.md), [`hsb-ip-def`](skills/hsb-ip-def/SKILL.md), [`hsb-ip-packetizer`](skills/hsb-ip-packetizer/SKILL.md), [`hsb-ip-create-top`](skills/hsb-ip-create-top/SKILL.md) |
| **Isaac for Healthcare Workflows** | Agent-ready skills for Isaac for Healthcare agentic and catheter-navigation workflows, covering task authoring, data pipelines, policy training and validation, and performance profiling. | [`i4h-workflow`](skills/i4h-workflow/SKILL.md), [`i4h-workflow-setup`](skills/i4h-workflow-setup/SKILL.md), [`i4h-workflow-create`](skills/i4h-workflow-create/SKILL.md), [`i4h-workflow-scene-edit`](skills/i4h-workflow-scene-edit/SKILL.md), [`i4h-workflow-dataset-teleop`](skills/i4h-workflow-dataset-teleop/SKILL.md), [`i4h-workflow-dataset-replay`](skills/i4h-workflow-dataset-replay/SKILL.md), [`i4h-workflow-dataset-mimic`](skills/i4h-workflow-dataset-mimic/SKILL.md), [`i4h-workflow-dataset-annotate`](skills/i4h-workflow-dataset-annotate/SKILL.md), [`i4h-workflow-dataset-convert`](skills/i4h-workflow-dataset-convert/SKILL.md), [`i4h-workflow-finetune`](skills/i4h-workflow-finetune/SKILL.md), [`i4h-workflow-train-rl`](skills/i4h-workflow-train-rl/SKILL.md), [`i4h-workflow-validate`](skills/i4h-workflow-validate/SKILL.md), [`i4h-workflow-profile`](skills/i4h-workflow-profile/SKILL.md), [`i4h-workflow-e2e`](skills/i4h-workflow-e2e/SKILL.md), [`i4h-lerobot-viz`](skills/i4h-lerobot-viz/SKILL.md) |
| **Ising** | Connect to the NVIDIA Ising Calibration model through the hosted API or a self-hosted NIM, with credential setup and connectivity checks. | [`ising-calibration-setup`](skills/ising-calibration-setup/SKILL.md) |
| **Jetson BSP** | Agentic skills for setting up and customizing an NVIDIA Jetson Linux Board Support Package (BSP) — pick a target, prepare image and sources, customize IO (camera, PCIe, USB, pinmux, clocks, and more), then promote, flash, and validate. | [`jetson-build-source`](skills/jetson-build-source/SKILL.md), [`jetson-customize-camera`](skills/jetson-customize-camera/SKILL.md), [`jetson-customize-clocks`](skills/jetson-customize-clocks/SKILL.md), [`jetson-customize-fan`](skills/jetson-customize-fan/SKILL.md), [`jetson-customize-mgbe`](skills/jetson-customize-mgbe/SKILL.md), [`jetson-customize-nvpmodel`](skills/jetson-customize-nvpmodel/SKILL.md), [`jetson-customize-pcie`](skills/jetson-customize-pcie/SKILL.md), [`jetson-customize-pinmux`](skills/jetson-customize-pinmux/SKILL.md), [`jetson-customize-uphy`](skills/jetson-customize-uphy/SKILL.md), [`jetson-customize-usb`](skills/jetson-customize-usb/SKILL.md), [`jetson-derive-carrier`](skills/jetson-derive-carrier/SKILL.md), [`jetson-download-bsp`](skills/jetson-download-bsp/SKILL.md), [`jetson-flash-image`](skills/jetson-flash-image/SKILL.md), [`jetson-generate-kb`](skills/jetson-generate-kb/SKILL.md), [`jetson-init-image`](skills/jetson-init-image/SKILL.md), [`jetson-init-source`](skills/jetson-init-source/SKILL.md), [`jetson-init-target`](skills/jetson-init-target/SKILL.md), [`jetson-link-docs`](skills/jetson-link-docs/SKILL.md), [`jetson-optimize-memory`](skills/jetson-optimize-memory/SKILL.md), [`jetson-print-bsp-info`](skills/jetson-print-bsp-info/SKILL.md), [`jetson-promote-image`](skills/jetson-promote-image/SKILL.md), [`jetson-quick-start`](skills/jetson-quick-start/SKILL.md), [`jetson-set-target`](skills/jetson-set-target/SKILL.md), [`jetson-validate-image`](skills/jetson-validate-image/SKILL.md) |
| **Jetson Device** | Device-side agent skills for working with a live NVIDIA Jetson after boot — diagnostics, memory auditing, headless setup, inference memory tuning, LLM serving and benchmarking, packaging guidance, and speculative decoding. | [`jetson-diagnostic`](skills/jetson-diagnostic/SKILL.md), [`jetson-headless-mode`](skills/jetson-headless-mode/SKILL.md), [`jetson-inference-mem-tune`](skills/jetson-inference-mem-tune/SKILL.md), [`jetson-llm-benchmark`](skills/jetson-llm-benchmark/SKILL.md), [`jetson-llm-serve`](skills/jetson-llm-serve/SKILL.md), [`jetson-memory-audit`](skills/jetson-memory-audit/SKILL.md), [`jetson-package`](skills/jetson-package/SKILL.md), [`jetson-print-device-info`](skills/jetson-print-device-info/SKILL.md), [`jetson-speculative-decoding`](skills/jetson-speculative-decoding/SKILL.md), [`jetson-video-benchmark`](skills/jetson-video-benchmark/SKILL.md), [`jetson-video-capability`](skills/jetson-video-capability/SKILL.md), [`jetson-video-pipeline`](skills/jetson-video-pipeline/SKILL.md), [`jetson-video-recipe`](skills/jetson-video-recipe/SKILL.md), [`jetson-video-setup`](skills/jetson-video-setup/SKILL.md) |
| **Kumo Engine** | Build, train and run inference with Kumo relational models from a coding agent. | [`kumo-data-science`](skills/kumo-data-science/SKILL.md), [`kumoai-reference`](skills/kumoai-reference/SKILL.md), [`kumo-model-tuning`](skills/kumo-model-tuning/SKILL.md), [`kumo-model-persistence`](skills/kumo-model-persistence/SKILL.md), [`kumo-model-explanations`](skills/kumo-model-explanations/SKILL.md), [`kumo-training-diagnostics`](skills/kumo-training-diagnostics/SKILL.md), [`kumo-custom-populations`](skills/kumo-custom-populations/SKILL.md), [`kumo-graph-visualization`](skills/kumo-graph-visualization/SKILL.md) |
| **Medical AI Skills** | Agent-ready medical AI skills built on MONAI for DICOM handling, NVIDIA-hosted medical imaging model workflows, segmentation, synthesis, and evidence-oriented evaluation. | [`dicom-metadata-extract`](skills/dicom-metadata-extract/SKILL.md), [`dicom-series-preflight`](skills/dicom-series-preflight/SKILL.md), [`dicom-series-to-volume`](skills/dicom-series-to-volume/SKILL.md), [`enable-monai-mlflow-tracking`](skills/enable-monai-mlflow-tracking/SKILL.md), [`medtech-model-evidence-export`](skills/medtech-model-evidence-export/SKILL.md), [`nv-generate-ct-rflow`](skills/nv-generate-ct-rflow/SKILL.md), [`nv-generate-mr`](skills/nv-generate-mr/SKILL.md), [`nv-generate-mr-brain`](skills/nv-generate-mr-brain/SKILL.md), [`nv-generate-mr-brain-finetune`](skills/nv-generate-mr-brain-finetune/SKILL.md), [`nv-generate-vae-finetune`](skills/nv-generate-vae-finetune/SKILL.md), [`nv-monai-autoresearch`](skills/nv-monai-autoresearch/SKILL.md), [`nv-reason-ct`](skills/nv-reason-ct/SKILL.md), [`nv-reason-cxr`](skills/nv-reason-cxr/SKILL.md), [`nv-reason-pathwsi`](skills/nv-reason-pathwsi/SKILL.md), [`nv-segment-ct`](skills/nv-segment-ct/SKILL.md), [`nv-segment-ct-finetune`](skills/nv-segment-ct-finetune/SKILL.md), [`nv-segment-ctmr`](skills/nv-segment-ctmr/SKILL.md) |
| **Megatron-Core** | Large-scale distributed training — model parallelism, pipeline parallelism, and mixed precision. | [`mcore-create-issue`](skills/mcore-create-issue/SKILL.md), [`mcore-linting-and-formatting`](skills/mcore-linting-and-formatting/SKILL.md), [`mcore-run-on-slurm`](skills/mcore-run-on-slurm/SKILL.md), [`mcore-split-pr`](skills/mcore-split-pr/SKILL.md), [`mcore-testing`](skills/mcore-testing/SKILL.md) |
| **Model Optimizer** | Search quantization recipes and coordinate Day-0 model release validation with NVIDIA Model Optimizer. | [`modelopt-quant-recipe-search`](skills/modelopt-quant-recipe-search/SKILL.md), [`modelopt-day0-release`](skills/modelopt-day0-release/SKILL.md) |
| **NCCL** | Build NCCL and its examples, consult version-matched documentation, and learn GPU communication through guided tutorials. | [`nccl-build`](skills/nccl-build/SKILL.md), [`nccl-docs`](skills/nccl-docs/SKILL.md), [`nccl-tutorial`](skills/nccl-tutorial/SKILL.md) |
| **NeMo AutoModel** | NeMo AutoModel - PyTorch-native distributed training for LLMs/VLMs with Hugging Face support, recipes, launchers, and validation workflows. | [`nemo-automodel-distributed-training`](skills/nemo-automodel-distributed-training/SKILL.md), [`nemo-automodel-launcher-config`](skills/nemo-automodel-launcher-config/SKILL.md), [`nemo-automodel-model-onboarding`](skills/nemo-automodel-model-onboarding/SKILL.md), [`nemo-automodel-recipe-development`](skills/nemo-automodel-recipe-development/SKILL.md) |
| **NeMo Data Designer** | Build declarative synthetic dataset generation pipelines with NeMo Data Designer. | [`data-designer`](skills/data-designer/SKILL.md) |
| **NeMo Fabric** | Portable skills for integrating applications with NeMo Fabric through its public SDK and building compatible third-party adapters. | [`nemo-fabric-integrate`](skills/nemo-fabric-integrate/SKILL.md), [`nemo-fabric-build-adapter`](skills/nemo-fabric-build-adapter/SKILL.md) |
| **NeMo Gym** | Build RL training environments, evaluate models and agents in them, and profile per-task rewards to choose RL training tasks. | [`nemo-gym-reward-profiling`](skills/nemo-gym-reward-profiling/SKILL.md), [`nemo-gym-run-and-babysit-eval`](skills/nemo-gym-run-and-babysit-eval/SKILL.md), [`nemo-gym-analyzing-results`](skills/nemo-gym-analyzing-results/SKILL.md) |
| **NeMo MBridge** | NeMo MBridge - PyTorch-native bridge between Hugging Face and Megatron-Core for checkpoint conversion, training recipes, and NVIDIA GPU performance workflows. | [`nemo-mbridge-mlm-bridge-training`](skills/nemo-mbridge-mlm-bridge-training/SKILL.md), [`nemo-mbridge-multi-node-slurm`](skills/nemo-mbridge-multi-node-slurm/SKILL.md), [`nemo-mbridge-perf-activation-recompute`](skills/nemo-mbridge-perf-activation-recompute/SKILL.md), [`nemo-mbridge-perf-cpu-offloading`](skills/nemo-mbridge-perf-cpu-offloading/SKILL.md), [`nemo-mbridge-perf-cuda-graphs`](skills/nemo-mbridge-perf-cuda-graphs/SKILL.md), [`nemo-mbridge-perf-expert-parallel-overlap`](skills/nemo-mbridge-perf-expert-parallel-overlap/SKILL.md), [`nemo-mbridge-perf-hierarchical-context-parallel`](skills/nemo-mbridge-perf-hierarchical-context-parallel/SKILL.md), [`nemo-mbridge-perf-megatron-fsdp`](skills/nemo-mbridge-perf-megatron-fsdp/SKILL.md), [`nemo-mbridge-perf-memory-tuning`](skills/nemo-mbridge-perf-memory-tuning/SKILL.md), [`nemo-mbridge-perf-moe-comm-overlap`](skills/nemo-mbridge-perf-moe-comm-overlap/SKILL.md), [`nemo-mbridge-perf-moe-dispatcher-selection`](skills/nemo-mbridge-perf-moe-dispatcher-selection/SKILL.md), [`nemo-mbridge-perf-moe-hardware-configs`](skills/nemo-mbridge-perf-moe-hardware-configs/SKILL.md), [`nemo-mbridge-perf-moe-long-context`](skills/nemo-mbridge-perf-moe-long-context/SKILL.md), [`nemo-mbridge-perf-moe-optimization-workflow`](skills/nemo-mbridge-perf-moe-optimization-workflow/SKILL.md), [`nemo-mbridge-perf-moe-vlm-training`](skills/nemo-mbridge-perf-moe-vlm-training/SKILL.md), [`nemo-mbridge-perf-parallelism-strategies`](skills/nemo-mbridge-perf-parallelism-strategies/SKILL.md), [`nemo-mbridge-perf-sequence-packing`](skills/nemo-mbridge-perf-sequence-packing/SKILL.md), [`nemo-mbridge-perf-tp-dp-comm-overlap`](skills/nemo-mbridge-perf-tp-dp-comm-overlap/SKILL.md), [`nemo-mbridge-recipe-recommender`](skills/nemo-mbridge-recipe-recommender/SKILL.md), [`nemo-mbridge-resiliency`](skills/nemo-mbridge-resiliency/SKILL.md) |
| **NeMo Relay** | Skills to help get started and use NeMo Relay - a runtime for instrumenting and controlling AI agents across harnesses, applications, and frameworks. | [`nemo-relay-install`](skills/nemo-relay-install/SKILL.md), [`nemo-relay-get-started`](skills/nemo-relay-get-started/SKILL.md), [`nemo-relay-instrument-calls`](skills/nemo-relay-instrument-calls/SKILL.md), [`nemo-relay-instrument-context-isolation`](skills/nemo-relay-instrument-context-isolation/SKILL.md), [`nemo-relay-instrument-typed-wrappers`](skills/nemo-relay-instrument-typed-wrappers/SKILL.md), [`nemo-relay-plugin-adaptive-tuning`](skills/nemo-relay-plugin-adaptive-tuning/SKILL.md), [`nemo-relay-plugin-build`](skills/nemo-relay-plugin-build/SKILL.md), [`nemo-relay-plugin-observability`](skills/nemo-relay-plugin-observability/SKILL.md), [`nemo-relay-migrate-from-flow`](skills/nemo-relay-migrate-from-flow/SKILL.md), [`nemo-relay-debug-runtime-integration`](skills/nemo-relay-debug-runtime-integration/SKILL.md) |
| **NeMo Retriever** | NeMo Retriever - deploy NeMo Retriever Library locally, extract information from corpus of data, and answer questions against the corpus. | [`nemo-retriever`](skills/nemo-retriever/SKILL.md), [`nemo-retriever-mcp`](skills/nemo-retriever-mcp/SKILL.md) |
| **NeMo-RL** | RLHF training on Ray — GRPO, DPO, and SFT for LLMs and VLMs with FSDP2 and Megatron-Core. | [`launch-nemo-rl`](skills/launch-nemo-rl/SKILL.md), [`nemo-rl-auto-research`](skills/nemo-rl-auto-research/SKILL.md), [`nemo-rl-brev-etiquette`](skills/nemo-rl-brev-etiquette/SKILL.md), [`nemo-rl-docs`](skills/nemo-rl-docs/SKILL.md), [`nemo-rl-session-memory`](skills/nemo-rl-session-memory/SKILL.md) |
| **NemoClaw** | Secure agent sandboxing — run OpenClaw inside NVIDIA OpenShell with managed inference, policy management, remote deployment, sandbox monitoring. | [`nemoclaw-user-guide`](skills/nemoclaw-user-guide/SKILL.md) |
| **Nemotron** | Author end-to-end model development, customization, evaluation, and deployment pipelines using the NVIDIA AI stack. | [`nemotron-customize`](skills/nemotron-customize/SKILL.md), [`nemotron-retrieval-recipes`](skills/nemotron-retrieval-recipes/SKILL.md), [`nemotron-policy-generator`](skills/nemotron-policy-generator/SKILL.md) |
| **Nemotron Speech** | Deploy and operate NVIDIA Nemotron Speech (Riva) NIMs — ASR, TTS, and NMT, cloud-hosted via build.nvidia.com or self-hosted on your own GPU. | [`nemotron-speech`](skills/nemotron-speech/SKILL.md), [`nemotron-asr-finetune`](skills/nemotron-asr-finetune/SKILL.md) |
| **Nemotron Voice Agent** | Create or refine NVIDIA voice agents (Cascaded or Omni) with Pipecat or LiveKit — speech customization, model selection, cloud or local deployment, and iteration. | [`nemotron-voice-agent-builder`](skills/nemotron-voice-agent-builder/SKILL.md) |
| **Newton** | Agent skills for setting up, debugging, and optimizing Newton physics simulations using public documentation and packaged examples. | [`newton-usage`](skills/newton-usage/SKILL.md), [`newton-performance`](skills/newton-performance/SKILL.md) |
| **NIM** | Select an NVIDIA NIM that fits your GPUs, deploy NIM LLMs with Docker, Helm or the NIM Operator, smoke-check which features work, tune runtime settings on measured evidence, and benchmark speed and accuracy. | [`nim-benchmark`](skills/nim-benchmark/SKILL.md), [`nim-deploy`](skills/nim-deploy/SKILL.md), [`nim-select`](skills/nim-select/SKILL.md), [`nim-smoke-check`](skills/nim-smoke-check/SKILL.md), [`nim-tune`](skills/nim-tune/SKILL.md) |
| **NIXL** | NVIDIA Inference Xfer Library (NIXL) — point-to-point data transfer for AI inference across GPU/CPU memory and storage: APIs, pluggable backends, builds, configuration, telemetry, troubleshooting, and benchmarks. | [`nixl-docs`](skills/nixl-docs/SKILL.md), [`nixl-install`](skills/nixl-install/SKILL.md) |
| **Nsight** | Agent-facing assets for Nsight developer workflows, including skills that help agents work with NVIDIA developer tools. | [`compute-sanitizer-diagnose-cuda-bugs`](skills/compute-sanitizer-diagnose-cuda-bugs/SKILL.md), [`nsight-port-cpu-to-gpu`](skills/nsight-port-cpu-to-gpu/SKILL.md) |
| **NVIDIA App** | NVIDIA App MCP: drivers, games, laptops, overlay. Check drivers, manage and optimize games, configure laptop features. | [`nvidia-app`](skills/nvidia-app/SKILL.md) |
| **NVIDIA Attestation SDK** | Installation, CoRIM attestation, and troubleshooting guidance for NVAT. | [`nvat-install-and-guide`](skills/nvat-install-and-guide/SKILL.md), [`nvat-corim-attestation`](skills/nvat-corim-attestation/SKILL.md), [`nvat-troubleshooting`](skills/nvat-troubleshooting/SKILL.md) |
| **NVIDIA Broadcast** | Control NVIDIA Broadcast through its MCP gateway: apply audio and video effects, process local media, select devices, and change camera resolution. | [`nvidia-broadcast`](skills/nvidia-broadcast/SKILL.md) |
| **NVIDIA FLARE** | Agent skills for converting training code to federated workflows, diagnosing jobs, collecting federated statistics, and running Auto-FL with NVIDIA FLARE. Install the complete NVIDIA FLARE skill set together so each workflow has its required shared references. | [`nvflare-autofl`](skills/nvflare-autofl/SKILL.md), [`nvflare-autofl-report`](skills/nvflare-autofl-report/SKILL.md), [`nvflare-convert-huggingface`](skills/nvflare-convert-huggingface/SKILL.md), [`nvflare-convert-lightning`](skills/nvflare-convert-lightning/SKILL.md), [`nvflare-convert-pytorch`](skills/nvflare-convert-pytorch/SKILL.md), [`nvflare-diagnose-job`](skills/nvflare-diagnose-job/SKILL.md), [`nvflare-fed-stats`](skills/nvflare-fed-stats/SKILL.md), [`nvflare-orient`](skills/nvflare-orient/SKILL.md), [`nvflare-shared`](skills/nvflare-shared/SKILL.md) |
| **NVSHMEM** | Install, build, run, tune, and debug the NVSHMEM library and applications. | [`nvshmem-install`](skills/nvshmem-install/SKILL.md), [`nvshmem-get-started`](skills/nvshmem-get-started/SKILL.md), [`nvshmem-docs`](skills/nvshmem-docs/SKILL.md), [`nvshmem-troubleshoot-and-report-bugs`](skills/nvshmem-troubleshoot-and-report-bugs/SKILL.md), [`nvshmem-tune-performance`](skills/nvshmem-tune-performance/SKILL.md), [`nvshmem-enable-tma`](skills/nvshmem-enable-tma/SKILL.md), [`nvshmem-configure-nic-pe-mapping`](skills/nvshmem-configure-nic-pe-mapping/SKILL.md), [`nvshmem-select-remote-transport`](skills/nvshmem-select-remote-transport/SKILL.md), [`nvshmem-collect-performance-data`](skills/nvshmem-collect-performance-data/SKILL.md) |
| **ovannotators** | Turn ovrtx render output or your own arrays into labeled, training-ready ML datasets (COCO, KITTI, YOLO, BOP, LeRobot, Cosmos). | [`ovannotators-dataset-quickstart`](skills/ovannotators-dataset-quickstart/SKILL.md), [`ovannotators-dataset-capture`](skills/ovannotators-dataset-capture/SKILL.md) |
| **ovnewton** | Connect Newton physics to ovstage and Omniverse simulations. | [`ovnewton-usage`](skills/ovnewton-usage/SKILL.md) |
| **Physical AI** | Physical AI skills for simulation, synthetic data generation, training, validation and deployment and more. | [`isaac-humanoid-cloud-control`](skills/isaac-humanoid-cloud-control/SKILL.md), [`isaac-cable-insertion-policy-deployment`](skills/isaac-cable-insertion-policy-deployment/SKILL.md), [`isaac-cable-insertion-policy-training`](skills/isaac-cable-insertion-policy-training/SKILL.md), [`isaac-mission-control-showcase`](skills/isaac-mission-control-showcase/SKILL.md), [`omniverse-cad-to-simready`](skills/omniverse-cad-to-simready/SKILL.md), [`omniverse-content-services`](skills/omniverse-content-services/SKILL.md), [`omniverse-realtime-viewer`](skills/omniverse-realtime-viewer/SKILL.md), [`omniverse-usd-performance-tuning`](skills/omniverse-usd-performance-tuning/SKILL.md), [`physical-ai-infrastructure-setup-and-resilient-scaling`](skills/physical-ai-infrastructure-setup-and-resilient-scaling/SKILL.md), [`physical-ai-neural-reconstruction`](skills/physical-ai-neural-reconstruction/SKILL.md), [`physical-ai-defect-image-generation`](skills/physical-ai-defect-image-generation/SKILL.md), [`physical-ai-video-data-augmentation`](skills/physical-ai-video-data-augmentation/SKILL.md), [`physical-ai-physics-selection`](skills/physical-ai-physics-selection/SKILL.md) |
| **PhysicsNeMo** | NVIDIA PhysicsNeMo - Open-source deep-learning framework for building, training, and fine-tuning deep learning models using state-of-the-art Physics-ML methods. | [`physicsnemo-discover`](skills/physicsnemo-discover/SKILL.md), [`physicsnemo-shard-tensor`](skills/physicsnemo-shard-tensor/SKILL.md) |
| **Portfolio Optimization** | GPU-accelerated Mean-CVaR portfolio optimization with NVIDIA cuOpt — CVaR optimization, efficient frontier, scenario generation, backtesting, and rebalancing. | [`portfolio-optimization`](skills/portfolio-optimization/SKILL.md) |
| **PVA SDK** | NVIDIA Programmable Vision Accelerator (PVA) SDK skills for environment setup, host readiness checks, operator specification, generation, build and test, and debugging. | [`pva-build-test`](skills/pva-build-test/SKILL.md), [`pva-debug`](skills/pva-debug/SKILL.md), [`pva-doctor`](skills/pva-doctor/SKILL.md), [`pva-opgen`](skills/pva-opgen/SKILL.md), [`pva-setup`](skills/pva-setup/SKILL.md), [`pva-spec`](skills/pva-spec/SKILL.md) |
| **RAG Blueprint** | RAG pipeline — deploy, configure, troubleshoot, and manage retrieval augmented generation with Docker Compose or Helm. | [`rag-blueprint`](skills/rag-blueprint/SKILL.md), [`rag-eval`](skills/rag-eval/SKILL.md), [`rag-perf`](skills/rag-perf/SKILL.md) |
| **RTX Remix** | Mod and remaster classic games with RTX Remix: manage projects and USD layers, and replace textures and models through the Toolkit MCP server. | [`rtx-remix-modding`](skills/rtx-remix-modding/SKILL.md) |
| **Run:ai** | Diagnose failed Run:ai workloads, summarize workload and cluster health, audit GPU quota fairness, and find idle GPU capacity through the Run:ai MCP server. | [`runai-diagnose-failed-workload`](skills/runai-diagnose-failed-workload/SKILL.md), [`runai-get-workload-health-summary`](skills/runai-get-workload-health-summary/SKILL.md), [`runai-get-utilization-overview`](skills/runai-get-utilization-overview/SKILL.md), [`runai-audit-assigned-quota`](skills/runai-audit-assigned-quota/SKILL.md), [`runai-get-cluster-health-summary`](skills/runai-get-cluster-health-summary/SKILL.md) |
| **Sionna** | Agentic skills for Sionna setup and usage guidance. | [`sionna-install`](skills/sionna-install/SKILL.md) |
| **Sionna Bench** | Agentic skills for SionnaBench. | [`sionna-bench-paper2sionna`](skills/sionna-bench-paper2sionna/SKILL.md) |
| **Sionna RT** | Agentic skills for Sionna RT setup and usage guidance. | [`sionna-rt-install`](skills/sionna-rt-install/SKILL.md) |
| **Skill Card Generator** | Reads an agent skill's source files and produces a skill card plus a review table. Use when a skill directory exists and a governance card needs to be generated or updated. | [`skill-card-generator`](skills/skill-card-generator/SKILL.md) |
| **SkillEvaluator** | Run and interpret SkillEvaluator to validate, benchmark, and CI-gate agent skills. | [`skillevaluator`](skills/skillevaluator/SKILL.md) |
| **Structured Data Models** | Run and evaluate pretrained tabular foundation models for classification and regression in PyTorch. | [`sdm-tabular-prediction`](skills/sdm-tabular-prediction/SKILL.md) |
| **TAO Toolkit** | NVIDIA TAO Toolkit - fine-tune and optimize 100+ pretrained vision AI models with your own data using low-code microservices, then export production-ready models for edge or cloud deployment. | [`tao-analyze-changenet-rca`](skills/tao-analyze-changenet-rca/SKILL.md), [`tao-finetune-huggingface-model`](skills/tao-finetune-huggingface-model/SKILL.md), [`tao-port-huggingface-model`](skills/tao-port-huggingface-model/SKILL.md), [`tao-run-automl`](skills/tao-run-automl/SKILL.md), [`tao-run-automl-deft-pipeline`](skills/tao-run-automl-deft-pipeline/SKILL.md), [`tao-run-deft-aoi`](skills/tao-run-deft-aoi/SKILL.md), [`tao-run-deft-aoi-cosmos3`](skills/tao-run-deft-aoi-cosmos3/SKILL.md), [`tao-run-deft-cr-its-mining`](skills/tao-run-deft-cr-its-mining/SKILL.md), [`tao-run-deft-object-detection`](skills/tao-run-deft-object-detection/SKILL.md), [`tao-run-deft-od-aoi`](skills/tao-run-deft-od-aoi/SKILL.md), [`tao-run-deft-pas`](skills/tao-run-deft-pas/SKILL.md), [`tao-run-dinov3-ssl-deft`](skills/tao-run-dinov3-ssl-deft/SKILL.md), [`tao-run-inference-service`](skills/tao-run-inference-service/SKILL.md), [`tao-train-single-step`](skills/tao-train-single-step/SKILL.md), [`tao-validate-recipe-transfer`](skills/tao-validate-recipe-transfer/SKILL.md), [`tao-generate-cosmos-predict-videos`](skills/tao-generate-cosmos-predict-videos/SKILL.md), [`tao-analyze-detection-kpi`](skills/tao-analyze-detection-kpi/SKILL.md), [`tao-analyze-gaps-od-map`](skills/tao-analyze-gaps-od-map/SKILL.md), [`tao-analyze-gaps-visual-changenet`](skills/tao-analyze-gaps-visual-changenet/SKILL.md), [`tao-analyze-gaps-vlm-bcq`](skills/tao-analyze-gaps-vlm-bcq/SKILL.md), [`tao-convert-dataset-format`](skills/tao-convert-dataset-format/SKILL.md), [`tao-finetune-anomalygennext`](skills/tao-finetune-anomalygennext/SKILL.md), [`tao-generate-anomalies`](skills/tao-generate-anomalies/SKILL.md), [`tao-generate-image-embeddings`](skills/tao-generate-image-embeddings/SKILL.md), [`tao-generate-image-grounding`](skills/tao-generate-image-grounding/SKILL.md), [`tao-generate-od-defects`](skills/tao-generate-od-defects/SKILL.md), [`tao-generate-referring-expressions`](skills/tao-generate-referring-expressions/SKILL.md), [`tao-generate-video-reasoning-annotations`](skills/tao-generate-video-reasoning-annotations/SKILL.md), [`tao-mine-aoi-images`](skills/tao-mine-aoi-images/SKILL.md), [`tao-mine-nearest-neighbors`](skills/tao-mine-nearest-neighbors/SKILL.md), [`tao-mine-od-images`](skills/tao-mine-od-images/SKILL.md), [`tao-prepare-anomalygennext-inputs`](skills/tao-prepare-anomalygennext-inputs/SKILL.md), [`tao-route-visual-changenet-samples`](skills/tao-route-visual-changenet-samples/SKILL.md), [`tao-validate-dataset-format`](skills/tao-validate-dataset-format/SKILL.md), [`tao-finetune-clip`](skills/tao-finetune-clip/SKILL.md), [`tao-finetune-cosmos-embed`](skills/tao-finetune-cosmos-embed/SKILL.md), [`tao-finetune-cosmos-reason`](skills/tao-finetune-cosmos-reason/SKILL.md), [`tao-finetune-kumo-anomaly`](skills/tao-finetune-kumo-anomaly/SKILL.md), [`tao-finetune-kumo-forecast`](skills/tao-finetune-kumo-forecast/SKILL.md), [`tao-finetune-video-clip`](skills/tao-finetune-video-clip/SKILL.md), [`tao-train-action-recognition`](skills/tao-train-action-recognition/SKILL.md), [`tao-train-bevfusion`](skills/tao-train-bevfusion/SKILL.md), [`tao-train-centerpose`](skills/tao-train-centerpose/SKILL.md), [`tao-train-codetr`](skills/tao-train-codetr/SKILL.md), [`tao-train-deformable-detr`](skills/tao-train-deformable-detr/SKILL.md), [`tao-train-depth-anything-v2`](skills/tao-train-depth-anything-v2/SKILL.md), [`tao-train-dino`](skills/tao-train-dino/SKILL.md), [`tao-train-dinov3`](skills/tao-train-dinov3/SKILL.md), [`tao-train-fast-foundation-stereo`](skills/tao-train-fast-foundation-stereo/SKILL.md), [`tao-train-foundation-stereo`](skills/tao-train-foundation-stereo/SKILL.md), [`tao-train-grounding-dino`](skills/tao-train-grounding-dino/SKILL.md), [`tao-train-image-classification`](skills/tao-train-image-classification/SKILL.md), [`tao-train-mask-auto-encoder`](skills/tao-train-mask-auto-encoder/SKILL.md), [`tao-train-mask-auto-label`](skills/tao-train-mask-auto-label/SKILL.md), [`tao-train-mask-grounding-dino`](skills/tao-train-mask-grounding-dino/SKILL.md), [`tao-train-mask2former`](skills/tao-train-mask2former/SKILL.md), [`tao-train-metric-learning-recognition`](skills/tao-train-metric-learning-recognition/SKILL.md), [`tao-train-nvdinov2`](skills/tao-train-nvdinov2/SKILL.md), [`tao-train-nvpanoptix3d`](skills/tao-train-nvpanoptix3d/SKILL.md), [`tao-train-ocdnet`](skills/tao-train-ocdnet/SKILL.md), [`tao-train-ocrnet`](skills/tao-train-ocrnet/SKILL.md), [`tao-train-oneformer`](skills/tao-train-oneformer/SKILL.md), [`tao-train-optical-inspection`](skills/tao-train-optical-inspection/SKILL.md), [`tao-train-pointpillars`](skills/tao-train-pointpillars/SKILL.md), [`tao-train-pose-classification`](skills/tao-train-pose-classification/SKILL.md), [`tao-train-reid`](skills/tao-train-reid/SKILL.md), [`tao-train-rtdetr`](skills/tao-train-rtdetr/SKILL.md), [`tao-train-segformer`](skills/tao-train-segformer/SKILL.md), [`tao-train-sparse4d`](skills/tao-train-sparse4d/SKILL.md), [`tao-train-visual-changenet`](skills/tao-train-visual-changenet/SKILL.md), [`tao-data-io`](skills/tao-data-io/SKILL.md), [`tao-run-on-brev`](skills/tao-run-on-brev/SKILL.md), [`tao-run-on-docker`](skills/tao-run-on-docker/SKILL.md), [`tao-run-on-kubernetes`](skills/tao-run-on-kubernetes/SKILL.md), [`tao-run-on-slurm`](skills/tao-run-on-slurm/SKILL.md), [`tao-run-on-virtualenv`](skills/tao-run-on-virtualenv/SKILL.md), [`tao-setup-nvidia-gpu-host`](skills/tao-setup-nvidia-gpu-host/SKILL.md), [`tao-artifacts`](skills/tao-artifacts/SKILL.md), [`tao-launch-workflow`](skills/tao-launch-workflow/SKILL.md), [`tao-list-capabilities`](skills/tao-list-capabilities/SKILL.md), [`tao-setup`](skills/tao-setup/SKILL.md), [`tao-token-efficient-execution`](skills/tao-token-efficient-execution/SKILL.md) |
| **TensorRT Edge-LLM** | Install, convert, serve, and benchmark LLMs and VLMs with TensorRT Edge-LLM, NVIDIA's high-performance inference runtime for edge platforms (Jetson, DRIVE) and GPUs. | [`edge-llm-install`](skills/edge-llm-install/SKILL.md), [`edge-llm-convert-model`](skills/edge-llm-convert-model/SKILL.md), [`edge-llm-serve`](skills/edge-llm-serve/SKILL.md), [`edge-llm-benchmark-performance`](skills/edge-llm-benchmark-performance/SKILL.md), [`edge-llm-benchmark-accuracy`](skills/edge-llm-benchmark-accuracy/SKILL.md) |
| **TensorRT-LLM** | TensorRT LLM provides users with an easy-to-use Python API to define Large Language Models (LLMs) and supports state-of-the-art optimizations to perform inference efficiently on NVIDIA GPUs. TensorRT LLM also contains components to create Python and C++ runtimes that orchestrate the inference execution in a performant way. | [`trtllm-serve-config-guide`](skills/trtllm-serve-config-guide/SKILL.md) |
| **TileGym** | Tile-based GPU programming — adding new kernels, cross-framework conversion, and performance optimization. | [`tilegym-adding-cutile-kernel`](skills/tilegym-adding-cutile-kernel/SKILL.md), [`tilegym-converting-cutile-to-julia`](skills/tilegym-converting-cutile-to-julia/SKILL.md), [`tilegym-converting-cutile-to-triton`](skills/tilegym-converting-cutile-to-triton/SKILL.md), [`tilegym-cutile-autotuning`](skills/tilegym-cutile-autotuning/SKILL.md), [`tilegym-cutile-python`](skills/tilegym-cutile-python/SKILL.md), [`tilegym-improve-cutile-kernel-perf`](skills/tilegym-improve-cutile-kernel-perf/SKILL.md), [`tilegym-monkey-patch-kernels-to-transformers`](skills/tilegym-monkey-patch-kernels-to-transformers/SKILL.md) |
| **Transformer Engine** | Adapt Hugging Face PyTorch models for training with Transformer Engine. | [`convert-hf-to-te`](skills/convert-hf-to-te/SKILL.md) |
| **Triton Inference Server** | Agent skills for serving ONNX and PyTorch models on NVIDIA Triton Inference Server — config.pbtxt generation, naming rules, version policy, datatype crosswalk, dynamic batching, sequence batching, and client-side HTTP / gRPC usage. | [`triton-onnx-model-repository`](skills/triton-onnx-model-repository/SKILL.md), [`triton-pytorch-model-repository`](skills/triton-pytorch-model-repository/SKILL.md) |
| **Unreal Engine** | Launch and drive Unreal Engine sessions on Windows, capture and compare screenshots, record video, and measure GPU cost with ProfileGPU, UTrace and Nsight Graphics. | [`ue-profile-gpu`](skills/ue-profile-gpu/SKILL.md), [`ue-run`](skills/ue-run/SKILL.md) |
| **Video Effects (VFX) SDK** | Install the NVIDIA Video Effects SDK, run sample apps, build C/C++ applications using its APIs, and troubleshoot. | [`ai4m-vfx-sdk-setup`](skills/ai4m-vfx-sdk-setup/SKILL.md), [`ai4m-vfx-sdk-run`](skills/ai4m-vfx-sdk-run/SKILL.md), [`ai4m-vfx-sdk-dev`](skills/ai4m-vfx-sdk-dev/SKILL.md), [`ai4m-vfx-sdk-troubleshoot`](skills/ai4m-vfx-sdk-troubleshoot/SKILL.md) |
| **Video Search and Summarization** | VSS Blueprint — build and deploy a vision AI stack (dense captioning, detection, search, alerting, summarization) and operate deployed stacks for video Q&A, archive search, summarization, report generation, and analytics. | [`vss-build-vision-ai`](skills/vss-build-vision-ai/SKILL.md), [`vss-ask-video`](skills/vss-ask-video/SKILL.md), [`vss-generate-video-report`](skills/vss-generate-video-report/SKILL.md), [`vss-generate-video-report-rag`](skills/vss-generate-video-report-rag/SKILL.md), [`vss-query-analytics`](skills/vss-query-analytics/SKILL.md), [`vss-search-archive`](skills/vss-search-archive/SKILL.md), [`vss-summarize-video`](skills/vss-summarize-video/SKILL.md) |
| **Warp** | GPU-accelerated simulation, robotics, and machine learning — evaluate Warp candidates, optimize compile times, and debug gradients. | [`warp-compile-time-optimizer`](skills/warp-compile-time-optimizer/SKILL.md), [`warp-debug-gradients`](skills/warp-debug-gradients/SKILL.md), [`warp-eval`](skills/warp-eval/SKILL.md) |
<!-- skills-table-end -->

---

## Plugin Catalog

Plugins bundle a product's skills, plus a local MCP server where the product needs one, into a single install. Each plugin is maintained in its product team's repo, signed there, and mirrored here, and each one meets the bar described in [Verifying Plugins](#verifying-plugins). Install any of them with the commands in the [Quickstart](#quickstart); the **Plugin** column is the install name. This table is regenerated automatically whenever a plugin is added or updated.

The `nvidia-skills` discovery plugin is the one exception: it is built in this repo from [`plugins.d/`](plugins.d/) rather than mirrored. See [`plugins/README.md`](plugins/README.md).

<!-- plugins-table-start -->
| Plugin | Description | Version | Skills | Source |
|--------|-------------|---------|--------|--------|
| `nvidia-bionemo` | NVIDIA BioNeMo skills for biomolecular research: structure prediction, docking, generative chemistry, genomics, protein design, and workflow validation. | `0.2.8` | 43 | [BioNeMo](https://github.com/NVIDIA-BioNeMo/bionemo-agent-toolkit) |
| `nvidia-doca` | NVIDIA DOCA skills for developing, deploying, operating, and debugging applications on BlueField DPUs and ConnectX networking devices. | `1.0.2` | 53 | [DOCA](https://github.com/NVIDIA-DOCA/doca-skills) |
| `nvidia-nvflare` | NVIDIA FLARE skills for federated learning conversion, job diagnosis, federated statistics, and Auto-FL optimization and reporting. | `1.0.3` | 9 | [NVIDIA FLARE](https://github.com/NVIDIA/NVFlare) |
| `nvidia-skills` | Find the right NVIDIA skill for GPU acceleration, CUDA, AI agents, data loading, training, inference, robotics, Physical AI, Omniverse, simulation, and other NVIDIA-powered workflows. | `2.0.2` | 1 | This repo (built from `plugins.d/`) |
| `nvidia-tao-toolkit` | NVIDIA TAO skill bank with generated capability discovery for model training, data processing, application workflows, AutoML, and platform execution. | `0.1.22` | 82 | [TAO Toolkit](https://github.com/NVIDIA-TAO/tao-skill-bank) |
<!-- plugins-table-end -->

---

## Getting Help & Contributing

**Where to file an issue depends on what's broken:**

- **Skill content issues** (a specific skill has a bug, missing functionality, or incorrect content) — file in the **source repo** for that product, using the per-product table below.
- **Plugin issues** (a Verified Plugin misbehaves, is missing a skill, or its bundled MCP server fails) — file with the **owning product team**. The plugin's **Source** link in the [Plugin Catalog](#plugin-catalog) points to that team's repo, and its row in the table below has the team's issue and security links.
- **Catalog issues** (catalog README errors, sync workflow problems, plugin packaging and marketplace listings, distribution channels, signing/verification flow, docs in this repo) — file [here](../../issues/new/choose) using the catalog issue templates: **Bug Report**, **Feature Request**, or **Documentation Request or Correction**.
- **Questions or general discussion** — use [Discussions](../../discussions). The issue tracker is reserved for bug reports, feature proposals with a design, and documentation issues.
- **Security vulnerabilities** — follow the disclosure process in [SECURITY.md](SECURITY.md); do not open a public issue.

Per-product source repo links for skills:

<!-- help-table-start -->
| Product | Issues | Discussions | Contributing | Security |
|---------|--------|-------------|--------------|----------|
| **Aerial CUDA-Accelerated RAN** | [Issues](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/issues) | [Discussions](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/discussions) | [Contributing](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/SECURITY.md) |
| **AISim** | [Issues](https://github.com/ai-dynamo/aisim/issues) | — | [Contributing](https://github.com/ai-dynamo/aisim/blob/main/CONTRIBUTING.md) | [Security](https://github.com/ai-dynamo/aisim/blob/main/SECURITY.md) |
| **ALCHEMI Toolkit** | [Issues](https://github.com/NVIDIA/nvalchemi-toolkit/issues) | [Discussions](https://github.com/NVIDIA/nvalchemi-toolkit/discussions) | [Contributing](https://github.com/NVIDIA/nvalchemi-toolkit/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/nvalchemi-toolkit/blob/main/SECURITY.md) |
| **Audio Effects (AFX) SDK** | [Issues](https://github.com/NVIDIA-Maxine/AFX-SDK-Samples/issues) | — | [Contributing](https://github.com/NVIDIA-Maxine/AFX-SDK-Samples/blob/3.1.0/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA-Maxine/AFX-SDK-Samples/blob/3.1.0/SECURITY.md) |
| **Augmented Reality (AR) SDK** | [Issues](https://github.com/NVIDIA-Maxine/AR-SDK-Samples/issues) | — | [Contributing](https://github.com/NVIDIA-Maxine/AR-SDK-Samples/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA-Maxine/AR-SDK-Samples/blob/main/SECURITY.md) |
| **Auto Ontology** | [Issues](https://github.com/NVIDIA/auto-ontology/issues) | — | [Contributing](https://github.com/NVIDIA/auto-ontology/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/auto-ontology/blob/main/SECURITY.md) |
| **BioNeMo Libraries** | [Issues](https://github.com/NVIDIA-BioNeMo/bionemo-agent-toolkit/issues) | — | [Contributing](https://github.com/NVIDIA-BioNeMo/bionemo-agent-toolkit/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA-BioNeMo/bionemo-agent-toolkit/blob/main/SECURITY.md) |
| **BioNeMo NIMs** | [Issues](https://github.com/NVIDIA-BioNeMo/bionemo-agent-toolkit/issues) | — | [Contributing](https://github.com/NVIDIA-BioNeMo/bionemo-agent-toolkit/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA-BioNeMo/bionemo-agent-toolkit/blob/main/SECURITY.md) |
| **BioNeMo Open Models** | [Issues](https://github.com/NVIDIA-BioNeMo/CodonFM/issues) | — | [Contributing](https://github.com/NVIDIA-BioNeMo/CodonFM/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA-BioNeMo/CodonFM/blob/main/SECURITY.md) |
| **CCCL** | [Issues](https://github.com/NVIDIA/cccl/issues) | [Discussions](https://github.com/NVIDIA/cccl/discussions) | [Contributing](https://github.com/NVIDIA/cccl/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/cccl/blob/main/SECURITY.md) |
| **CDF AnomalyGen** | [Issues](https://github.com/NVIDIA/cdf-anomalygen/issues) | — | [Contributing](https://github.com/NVIDIA/cdf-anomalygen/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/cdf-anomalygen/blob/main/SECURITY.md) |
| **CDF Augmentation** | [Issues](https://github.com/NVIDIA/cdf-augmentation/issues) | — | [Contributing](https://github.com/NVIDIA/cdf-augmentation/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/cdf-augmentation/blob/main/SECURITY.md) |
| **CDF Auto-Labeling** | [Issues](https://github.com/NVIDIA/cdf-auto-labeling/issues) | — | [Contributing](https://github.com/NVIDIA/cdf-auto-labeling/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/cdf-auto-labeling/blob/main/SECURITY.md) |
| **CDF Curation and Retrieval** | [Issues](https://github.com/NVIDIA/cdf-curation-and-retrieval/issues) | — | [Contributing](https://github.com/NVIDIA/cdf-curation-and-retrieval/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/cdf-curation-and-retrieval/blob/main/SECURITY.md) |
| **CDF Simulation** | [Issues](https://github.com/NVIDIA/cdf-simulation/issues) | — | [Contributing](https://github.com/NVIDIA/cdf-simulation/blob/main/CONTRIBUTING.md) | — |
| **CompileIQ** | [Issues](https://github.com/NVIDIA/CompileIQ/issues) | — | [Contributing](https://github.com/NVIDIA/CompileIQ/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/CompileIQ/blob/main/SECURITY.md) |
| **Cosmos Data Factory Orchestration** | [Issues](https://github.com/NVIDIA/cdf-orchestration/issues) | — | [Contributing](https://github.com/NVIDIA/cdf-orchestration/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/cdf-orchestration/blob/main/SECURITY.md) |
| **CUDA Python** | [Issues](https://github.com/NVIDIA/cuda-python/issues) | [Discussions](https://github.com/NVIDIA/cuda-python/discussions) | [Contributing](https://github.com/NVIDIA/cuda-python/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/cuda-python/blob/main/SECURITY.md) |
| **CUDA-Q** | [Issues](https://github.com/NVIDIA/cuda-quantum/issues) | [Discussions](https://github.com/NVIDIA/cuda-quantum/discussions) | [Contributing](https://github.com/NVIDIA/cuda-quantum/blob/main/Contributing.md) | [Security](https://github.com/NVIDIA/cuda-quantum/blob/main/SECURITY.md) |
| **CUDA-Q Algorithms** | [Issues](https://github.com/NVIDIA/cudaq-algorithms/issues) | — | [Contributing](https://github.com/NVIDIA/cudaq-algorithms/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/cudaq-algorithms/blob/main/SECURITY.md) |
| **cuDF** | [Issues](https://github.com/rapidsai/cudf/issues) | [Discussions](https://github.com/rapidsai/cudf/discussions) | [Contributing](https://github.com/rapidsai/cudf/blob/main/CONTRIBUTING.md) | [Security](https://github.com/rapidsai/cudf/blob/main/SECURITY.md) |
| **cuDNN Frontend** | [Issues](https://github.com/NVIDIA/cudnn-frontend/issues) | [Discussions](https://github.com/NVIDIA/cudnn-frontend/discussions) | [Contributing](https://github.com/NVIDIA/cudnn-frontend/blob/develop/CONTRIBUTING.md) | — |
| **cuGraph** | [Issues](https://github.com/rapidsai/cugraph/issues) | — | [Contributing](https://github.com/rapidsai/cugraph/blob/main/readme_pages/CONTRIBUTING.md) | [Security](https://github.com/rapidsai/cugraph/blob/main/SECURITY.md) |
| **cuML** | [Issues](https://github.com/NVIDIA/cuml/issues) | — | [Contributing](https://github.com/NVIDIA/cuml/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/cuml/blob/main/SECURITY.md) |
| **cuOpt** | [Issues](https://github.com/NVIDIA/cuopt/issues) | [Discussions](https://github.com/NVIDIA/cuopt/discussions) | [Contributing](https://github.com/NVIDIA/cuopt/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/cuopt/blob/main/SECURITY.md) |
| **cuPhoton** | [Issues](https://github.com/NVIDIA/cuPhoton/issues) | — | [Contributing](https://github.com/NVIDIA/cuPhoton/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/cuPhoton/blob/main/SECURITY.md) |
| **CUTLASS** | [Issues](https://github.com/NVIDIA/cutlass/issues) | [Discussions](https://github.com/NVIDIA/cutlass/discussions) | [Contributing](https://github.com/NVIDIA/cutlass/blob/main/README.md) | — |
| **DALI** | [Issues](https://github.com/NVIDIA/DALI/issues) | — | [Contributing](https://github.com/NVIDIA/DALI/blob/main/CONTRIBUTING.md) | — |
| **DAQIRI** | [Issues](https://github.com/NVIDIA/daqiri/issues) | [Discussions](https://github.com/NVIDIA/daqiri/discussions) | [Contributing](https://github.com/NVIDIA/daqiri/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/daqiri/blob/main/SECURITY.md) |
| **DeepStream** | [Issues](https://github.com/NVIDIA/DeepStream/issues) | — | [Contributing](https://github.com/NVIDIA/DeepStream/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/DeepStream/blob/main/SECURITY.md) |
| **DGX Spark Skills** | [Issues](https://github.com/NVIDIA/dgx-spark-skills/issues) | — | [Contributing](https://github.com/NVIDIA/dgx-spark-skills/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/dgx-spark-skills/blob/main/SECURITY.md) |
| **Digital Health** | [Issues](https://github.com/NVIDIA/digital-health-examples/issues) | — | [Contributing](https://github.com/NVIDIA/digital-health-examples/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/digital-health-examples/blob/main/SECURITY.md) |
| **DOCA** | [Issues](https://github.com/NVIDIA-DOCA/doca-skills/issues) | — | [Contributing](https://github.com/NVIDIA-DOCA/doca-skills/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA-DOCA/doca-skills/blob/main/SECURITY.md) |
| **Dynamo** | [Issues](https://github.com/ai-dynamo/dynamo/issues) | [Discussions](https://github.com/ai-dynamo/dynamo/discussions) | [Contributing](https://github.com/ai-dynamo/dynamo/blob/main/CONTRIBUTING.md) | [Security](https://github.com/ai-dynamo/dynamo/blob/main/SECURITY.md) |
| **Earth2Studio** | [Issues](https://github.com/NVIDIA/earth2studio/issues) | [Discussions](https://github.com/NVIDIA/earth2studio/discussions) | [Contributing](https://github.com/NVIDIA/earth2studio/blob/main/CONTRIBUTING.md) | — |
| **ETHOS.md** | [Issues](https://github.com/NVIDIA-NeMo/eval-author/issues) | — | [Contributing](https://github.com/NVIDIA-NeMo/eval-author/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA-NeMo/eval-author/blob/main/SECURITY.md) |
| **FastGen** | [Issues](https://github.com/NVlabs/FastGen/issues) | — | [Contributing](https://github.com/NVlabs/FastGen/blob/main/CONTRIBUTING.md) | — |
| **FoundationPose Perception Pipeline** | [Issues](https://github.com/nvidia-isaac/foundationpose_perception_pipeline/issues) | — | [Contributing](https://github.com/nvidia-isaac/foundationpose_perception_pipeline/blob/main/CONTRIBUTING.md) | [Security](https://github.com/nvidia-isaac/foundationpose_perception_pipeline/blob/main/SECURITY.md) |
| **G-Assist** | [Issues](https://github.com/NVIDIA/G-Assist/issues) | [Discussions](https://github.com/NVIDIA/G-Assist/discussions) | [Contributing](https://github.com/NVIDIA/G-Assist/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/G-Assist/blob/main/SECURITY.md) |
| **HoloHub** | [Issues](https://github.com/nvidia-holoscan/holoscan-applications/issues) | — | [Contributing](https://github.com/nvidia-holoscan/holoscan-applications/blob/main/CONTRIBUTING.md) | [Security](https://github.com/nvidia-holoscan/holoscan-applications/blob/main/SECURITY.md) |
| **Holoscan SDK** | [Issues](https://github.com/nvidia-holoscan/holoscan-sdk/issues) | — | [Contributing](https://github.com/nvidia-holoscan/holoscan-sdk/blob/main/CONTRIBUTING.md) | [Security](https://github.com/nvidia-holoscan/holoscan-sdk/blob/main/SECURITY.md) |
| **Holoscan Sensor Bridge** | [Issues](https://github.com/nvidia-holoscan/holoscan-sensor-bridge/issues) | — | [Contributing](https://github.com/nvidia-holoscan/holoscan-sensor-bridge/blob/main/CONTRIBUTING.md) | — |
| **Isaac for Healthcare Workflows** | [Issues](https://github.com/isaac-for-healthcare/i4h-workflows/issues) | — | [Contributing](https://github.com/isaac-for-healthcare/i4h-workflows/blob/main/CONTRIBUTING.md) | [Security](https://github.com/isaac-for-healthcare/i4h-workflows/blob/main/SECURITY.md) |
| **Ising** | [Issues](https://github.com/NVIDIA/Ising/issues) | [Discussions](https://github.com/NVIDIA/Ising/discussions) | [Contributing](https://github.com/NVIDIA/Ising/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/Ising/blob/main/SECURITY.md) |
| **Jetson BSP** | [Issues](https://github.com/NVIDIA-AI-IOT/jetson-bsp-skills/issues) | — | [Contributing](https://github.com/NVIDIA-AI-IOT/jetson-bsp-skills/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA-AI-IOT/jetson-bsp-skills/blob/main/SECURITY.md) |
| **Jetson Device** | [Issues](https://github.com/NVIDIA-AI-IOT/jetson-device-skills/issues) | — | [Contributing](https://github.com/NVIDIA-AI-IOT/jetson-device-skills/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA-AI-IOT/jetson-device-skills/blob/main/SECURITY.md) |
| **Kumo Engine** | [Issues](https://github.com/NVIDIA/kumo-engine/issues) | [Discussions](https://github.com/NVIDIA/kumo-engine/discussions) | [Contributing](https://github.com/NVIDIA/kumo-engine/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/kumo-engine/blob/main/SECURITY.md) |
| **Medical AI Skills** | [Issues](https://github.com/NVIDIA-Medtech/medical-AI-skills/issues) | — | [Contributing](https://github.com/NVIDIA-Medtech/medical-AI-skills/blob/dev/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA-Medtech/medical-AI-skills/blob/dev/SECURITY.md) |
| **Megatron-Core** | [Issues](https://github.com/NVIDIA/Megatron-LM/issues) | [Discussions](https://github.com/NVIDIA/Megatron-LM/discussions) | [Contributing](https://github.com/NVIDIA/Megatron-LM/blob/main/CONTRIBUTING.md) | — |
| **Model Optimizer** | [Issues](https://github.com/NVIDIA/Model-Optimizer/issues) | [Discussions](https://github.com/NVIDIA/Model-Optimizer/discussions) | [Contributing](https://github.com/NVIDIA/Model-Optimizer/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/Model-Optimizer/blob/main/SECURITY.md) |
| **NCCL** | [Issues](https://github.com/NVIDIA/nccl/issues) | [Discussions](https://github.com/NVIDIA/nccl/discussions) | [Contributing](https://github.com/NVIDIA/nccl/blob/dev/CONTRIBUTING.md) | — |
| **NeMo AutoModel** | [Issues](https://github.com/NVIDIA-NeMo/Automodel/issues) | [Discussions](https://github.com/NVIDIA-NeMo/Automodel/discussions) | [Contributing](https://github.com/NVIDIA-NeMo/Automodel/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA-NeMo/Automodel/blob/main/SECURITY.md) |
| **NeMo Data Designer** | [Issues](https://github.com/NVIDIA-NeMo/DataDesigner/issues) | [Discussions](https://github.com/NVIDIA-NeMo/DataDesigner/discussions) | [Contributing](https://github.com/NVIDIA-NeMo/DataDesigner/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA-NeMo/DataDesigner/blob/main/SECURITY.md) |
| **NeMo Fabric** | [Issues](https://github.com/NVIDIA/NeMo-Fabric/issues) | — | [Contributing](https://github.com/NVIDIA/NeMo-Fabric/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/NeMo-Fabric/blob/main/SECURITY.md) |
| **NeMo Gym** | [Issues](https://github.com/NVIDIA-NeMo/Gym/issues) | — | [Contributing](https://github.com/NVIDIA-NeMo/Gym/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA-NeMo/Gym/blob/main/SECURITY.md) |
| **NeMo MBridge** | [Issues](https://github.com/NVIDIA-NeMo/Megatron-Bridge/issues) | [Discussions](https://github.com/NVIDIA-NeMo/Megatron-Bridge/discussions) | [Contributing](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/main/SECURITY.md) |
| **NeMo Relay** | [Issues](https://github.com/NVIDIA/NeMo-Relay/issues) | [Discussions](https://github.com/NVIDIA/NeMo-Relay/discussions) | [Contributing](https://github.com/NVIDIA/NeMo-Relay/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/NeMo-Relay/blob/main/SECURITY.md) |
| **NeMo Retriever** | [Issues](https://github.com/NVIDIA/NeMo-Retriever/issues) | [Discussions](https://github.com/NVIDIA/NeMo-Retriever/discussions) | [Contributing](https://github.com/NVIDIA/NeMo-Retriever/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/NeMo-Retriever/blob/main/SECURITY.md) |
| **NeMo-RL** | [Issues](https://github.com/NVIDIA-NeMo/RL/issues) | [Discussions](https://github.com/NVIDIA-NeMo/RL/discussions) | [Contributing](https://github.com/NVIDIA-NeMo/RL/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA-NeMo/RL/blob/main/SECURITY.md) |
| **NemoClaw** | [Issues](https://github.com/NVIDIA/NemoClaw/issues) | [Discussions](https://github.com/NVIDIA/NemoClaw/discussions) | [Contributing](https://github.com/NVIDIA/NemoClaw/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/NemoClaw/blob/main/SECURITY.md) |
| **Nemotron** | [Issues](https://github.com/NVIDIA-NeMo/Nemotron/issues) | [Discussions](https://github.com/NVIDIA-NeMo/Nemotron/discussions) | [Contributing](https://github.com/NVIDIA-NeMo/Nemotron/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA-NeMo/Nemotron/blob/main/SECURITY.md) |
| **Nemotron Speech** | [Issues](https://github.com/nvidia-riva/Nemotron-speech-skills/issues) | — | [Contributing](https://github.com/nvidia-riva/Nemotron-speech-skills/blob/main/CONTRIBUTING.md) | [Security](https://github.com/nvidia-riva/Nemotron-speech-skills/blob/main/SECURITY.md) |
| **Nemotron Voice Agent** | [Issues](https://github.com/NVIDIA-AI-Blueprints/nemotron-voice-agent/issues) | — | [Contributing](https://github.com/NVIDIA-AI-Blueprints/nemotron-voice-agent/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA-AI-Blueprints/nemotron-voice-agent/blob/main/SECURITY.md) |
| **Newton** | [Issues](https://github.com/NVIDIA/newton-skills/issues) | — | [Contributing](https://github.com/NVIDIA/newton-skills/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/newton-skills/blob/main/SECURITY.md) |
| **NIM** | — | — | — | — |
| **NIXL** | [Issues](https://github.com/ai-dynamo/nixl/issues) | — | [Contributing](https://github.com/ai-dynamo/nixl/blob/main/CONTRIBUTING.md) | [Security](https://github.com/ai-dynamo/nixl/blob/main/SECURITY.md) |
| **Nsight** | [Issues](https://github.com/NVIDIA/nsight/issues) | — | [Contributing](https://github.com/NVIDIA/nsight/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/nsight/blob/main/SECURITY.md) |
| **NVIDIA App** | [Issues](https://github.com/NVIDIA/nvidia-app-skills/issues) | — | [Contributing](https://github.com/NVIDIA/nvidia-app-skills/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/nvidia-app-skills/blob/main/SECURITY.md) |
| **NVIDIA Attestation SDK** | [Issues](https://github.com/NVIDIA/attestation-sdk/issues) | [Discussions](https://github.com/NVIDIA/attestation-sdk/discussions) | [Contributing](https://github.com/NVIDIA/attestation-sdk/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/attestation-sdk/blob/main/SECURITY.md) |
| **NVIDIA Broadcast** | [Issues](https://github.com/NVIDIA/Broadcast-Skills/issues) | [Discussions](https://github.com/NVIDIA/Broadcast-Skills/discussions) | [Contributing](https://github.com/NVIDIA/Broadcast-Skills/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/Broadcast-Skills/blob/main/SECURITY.md) |
| **NVIDIA FLARE** | [Issues](https://github.com/NVIDIA/NVFlare/issues) | [Discussions](https://github.com/NVIDIA/NVFlare/discussions) | [Contributing](https://github.com/NVIDIA/NVFlare/blob/2.9/CONTRIBUTING.md) | — |
| **NVSHMEM** | [Issues](https://github.com/NVIDIA/nvshmem/issues) | [Discussions](https://github.com/NVIDIA/nvshmem/discussions) | [Contributing](https://github.com/NVIDIA/nvshmem/blob/devel/CONTRIBUTING.md) | — |
| **ovannotators** | [Issues](https://github.com/NVIDIA-Omniverse/ovannotators/issues) | — | [Contributing](https://github.com/NVIDIA-Omniverse/ovannotators/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA-Omniverse/ovannotators/blob/main/SECURITY.md) |
| **ovnewton** | [Issues](https://github.com/NVIDIA-Omniverse/ovnewton/issues) | — | [Contributing](https://github.com/NVIDIA-Omniverse/ovnewton/blob/main/README.md#contributing) | [Security](https://github.com/NVIDIA-Omniverse/ovnewton/blob/main/SECURITY.md) |
| **Physical AI** | [Issues](https://github.com/NVIDIA/physical-ai-data-factory/issues) | — | [Contributing](https://github.com/NVIDIA/physical-ai-data-factory/blob/paidf-26.10/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/physical-ai-data-factory/blob/paidf-26.10/SECURITY.md) |
| **PhysicsNeMo** | [Issues](https://github.com/NVIDIA/physicsnemo/issues) | [Discussions](https://github.com/NVIDIA/physicsnemo/discussions) | [Contributing](https://github.com/NVIDIA/physicsnemo/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/physicsnemo/blob/main/SECURITY.md) |
| **Portfolio Optimization** | [Issues](https://github.com/NVIDIA-AI-Blueprints/portfolio-optimization/issues) | [Discussions](https://github.com/NVIDIA-AI-Blueprints/portfolio-optimization/discussions) | [Contributing](https://github.com/NVIDIA-AI-Blueprints/portfolio-optimization/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA-AI-Blueprints/portfolio-optimization/blob/main/SECURITY.md) |
| **PVA SDK** | — | — | — | — |
| **RAG Blueprint** | [Issues](https://github.com/NVIDIA-AI-Blueprints/rag/issues) | [Discussions](https://github.com/NVIDIA-AI-Blueprints/rag/discussions) | [Contributing](https://github.com/NVIDIA-AI-Blueprints/rag/blob/develop/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA-AI-Blueprints/rag/blob/develop/SECURITY.md) |
| **RTX Remix** | [Issues](https://github.com/NVIDIAGameWorks/toolkit-remix/issues) | — | [Contributing](https://github.com/NVIDIAGameWorks/toolkit-remix/blob/main/docs/contributing/contributing-overview.md) | [Security](https://github.com/NVIDIAGameWorks/toolkit-remix/blob/main/SECURITY.md) |
| **Run:ai** | [Issues](https://github.com/dsx-ai-factory/run-ai/issues) | [Discussions](https://github.com/dsx-ai-factory/run-ai/discussions) | [Contributing](https://github.com/dsx-ai-factory/run-ai/blob/main/CONTRIBUTING.md) | [Security](https://github.com/dsx-ai-factory/run-ai/blob/main/SECURITY.md) |
| **Sionna** | [Issues](https://github.com/NVlabs/sionna/issues) | [Discussions](https://github.com/NVlabs/sionna/discussions) | [Contributing](https://github.com/NVlabs/sionna/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVlabs/sionna/blob/main/SECURITY.md) |
| **Sionna Bench** | [Issues](https://github.com/NVlabs/sionna-bench/issues) | [Discussions](https://github.com/NVlabs/sionna-bench/discussions) | [Contributing](https://github.com/NVlabs/sionna-bench/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVlabs/sionna-bench/blob/main/SECURITY.md) |
| **Sionna RT** | [Issues](https://github.com/NVlabs/sionna-rt/issues) | [Discussions](https://github.com/NVlabs/sionna-rt/discussions) | [Contributing](https://github.com/NVlabs/sionna-rt/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVlabs/sionna-rt/blob/main/SECURITY.md) |
| **Skill Card Generator** | [Issues](https://github.com/NVIDIA/Trustworthy-AI/issues) | — | [Contributing](https://github.com/NVIDIA/Trustworthy-AI/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/Trustworthy-AI/blob/main/SECURITY.md) |
| **SkillEvaluator** | [Issues](https://github.com/NVIDIA/SkillEvaluator/issues) | [Discussions](https://github.com/NVIDIA/SkillEvaluator/discussions) | [Contributing](https://github.com/NVIDIA/SkillEvaluator/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/SkillEvaluator/blob/main/SECURITY.md) |
| **Structured Data Models** | [Issues](https://github.com/NVIDIA/structured-data-models/issues) | — | [Contributing](https://github.com/NVIDIA/structured-data-models/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/structured-data-models/blob/main/SECURITY.md) |
| **TAO Toolkit** | [Issues](https://github.com/NVIDIA-TAO/tao-skill-bank/issues) | [Discussions](https://github.com/NVIDIA-TAO/tao-skill-bank/discussions) | [Contributing](https://github.com/NVIDIA-TAO/tao-skill-bank/blob/release/latest/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA-TAO/tao-skill-bank/blob/release/latest/SECURITY.md) |
| **TensorRT Edge-LLM** | [Issues](https://github.com/NVIDIA/TensorRT-Edge-LLM/issues) | [Discussions](https://github.com/NVIDIA/TensorRT-Edge-LLM/discussions) | [Contributing](https://github.com/NVIDIA/TensorRT-Edge-LLM/blob/release/0.12.1/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/TensorRT-Edge-LLM/blob/release/0.12.1/SECURITY.md) |
| **TensorRT-LLM** | [Issues](https://github.com/NVIDIA/TensorRT-LLM/issues) | [Discussions](https://github.com/NVIDIA/TensorRT-LLM/discussions) | [Contributing](https://github.com/NVIDIA/TensorRT-LLM/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/TensorRT-LLM/blob/main/SECURITY.md) |
| **TileGym** | [Issues](https://github.com/NVIDIA/TileGym/issues) | — | [Contributing](https://github.com/NVIDIA/TileGym/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/TileGym/blob/main/SECURITY.md) |
| **Transformer Engine** | [Issues](https://github.com/NVIDIA/TransformerEngine/issues) | [Discussions](https://github.com/NVIDIA/TransformerEngine/discussions) | [Contributing](https://github.com/NVIDIA/TransformerEngine/blob/main/CONTRIBUTING.rst) | [Security](https://github.com/NVIDIA/TransformerEngine/blob/main/SECURITY.md) |
| **Triton Inference Server** | [Issues](https://github.com/triton-inference-server/server/issues) | [Discussions](https://github.com/triton-inference-server/server/discussions) | [Contributing](https://github.com/triton-inference-server/server/blob/main/CONTRIBUTING.md) | [Security](https://github.com/triton-inference-server/server/blob/main/SECURITY.md) |
| **Unreal Engine** | — | — | — | — |
| **Video Effects (VFX) SDK** | [Issues](https://github.com/NVIDIA-Maxine/VFX-SDK-Samples/issues) | — | [Contributing](https://github.com/NVIDIA-Maxine/VFX-SDK-Samples/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA-Maxine/VFX-SDK-Samples/blob/main/SECURITY.md) |
| **Video Search and Summarization** | [Issues](https://github.com/NVIDIA-AI-Blueprints/video-search-and-summarization/issues) | [Discussions](https://github.com/NVIDIA-AI-Blueprints/video-search-and-summarization/discussions) | [Contributing](https://github.com/NVIDIA-AI-Blueprints/video-search-and-summarization/blob/release/3.3.0/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA-AI-Blueprints/video-search-and-summarization/blob/release/3.3.0/SECURITY.md) |
| **Warp** | [Issues](https://github.com/NVIDIA/warp/issues) | [Discussions](https://github.com/NVIDIA/warp/discussions) | [Contributing](https://github.com/NVIDIA/warp/blob/main/CONTRIBUTING.md) | [Security](https://github.com/NVIDIA/warp/blob/main/SECURITY.md) |
<!-- help-table-end -->

For issues with **this catalog repo itself** (README, structure, listing a new product or plugin): [open an issue here](../../issues).

---

## Verifying Skills

Every published skill ships with a detached OMS signature (`skill.oms.sig`). The sync pipeline drops any skill missing the required artifacts before publishing, so every skill in the catalog carries:

- `SKILL.md` — the skill instructions consumed by the agent
- `skill-card.md` — skill identity and governance card
- `skill.oms.sig` — detached OMS signature (verifiable against `nv-agent-root-cert.pem`)
- A Tier-3 evaluation dataset — accepted at `evals/evals.json`, `evals/*.json`, `eval/*.json`, or `benchmark/evals.json`
- `BENCHMARK.md` — generated benchmark report capturing verifiable uplift data

Verify a skill against the NVIDIA trust anchor [`nv-agent-root-cert.pem`](nv-agent-root-cert.pem):

```bash
pip install model-signing pyopenssl certifi
model_signing verify certificate SKILL_DIR \
  --signature SKILL_DIR/skill.oms.sig \
  --certificate_chain nv-agent-root-cert.pem \
  --ignore_unsigned_files
```

A successful verification confirms that the skill contents have not been modified since signing by NVIDIA.

See [Verify Signed Agent Skills](docs/signing-agent-skills.mdx) for signature layout, the trust pipeline, and policy options.

---

## Verifying Plugins

NVIDIA Verified Plugins carry the catalog's trust guarantees at the bundle level:

| Guarantee | What it means |
|-----------|---------------|
| **Signed** | A detached NVIDIA signature covers the plugin's contents, including its bundled skills. |
| **Verified** | NVSkills CI checks the plugin's files and evaluation results before signing it, and the catalog sync drops any plugin whose signature does not match its files. |
| **Evaluated** | Each plugin publishes its evaluation results in a signed `BENCHMARK.md`, generated from its eval data. |
| **Plugin Card** | A machine-readable card covers identity, provenance, contents, evaluation results, and behavioral boundaries. |
| **Owned** | Each plugin is maintained in its NVIDIA product team's repo, and issues route there. |

Every Verified Plugin under `plugins/<plugin>/` ships with:

- Per-agent manifests (`.claude-plugin/`, `.codex-plugin/`, `.cursor-plugin/`) and a portable `plugin.json`
- `skills/` — the bundled skills, covered by `plugin.oms.sig`
- `plugin-card.md` — plugin identity and governance card
- `plugin.oms.sig` — detached signature over the whole plugin bundle
- `BENCHMARK.md` — evaluation results, generated by NVSkills CI from the eval data (`evals.json`) and covered by `plugin.oms.sig`

Verify a plugin against the same NVIDIA trust anchor:

```bash
pip install model-signing pyopenssl certifi
model_signing verify certificate plugins/<plugin> \
  --signature plugins/<plugin>/plugin.oms.sig \
  --certificate_chain nv-agent-root-cert.pem \
  --ignore_unsigned_files
```

A successful verification confirms that no file in the plugin, including its bundled skills and any local MCP server, has been modified since NVIDIA signed it. A bundled skill that carries its own `skill.oms.sig` can also be verified on its own, as described in [Verifying Skills](#verifying-skills).

**What "Verified" requires.** A plugin earns the Verified mark when NVSkills CI has signed it, its evaluation results are published in a signed `BENCHMARK.md`, and its Plugin Card is complete. A bundled MCP server must run locally (stdio); remote MCP servers are not supported yet. The plugin sync mirrors a plugin only when its signature matches its files, and every sync is reviewed before it merges.

---

## Roadmap

- ✅ Public skills catalog with NVIDIA-verified skills across multiple products
- ✅ Automated sync pipeline with skills mirrored from product repos daily
- ✅ Security scanning for all published skills covering instruction safety and supply-chain integrity
- ✅ Skills signing so every published skill carries a verifiable NVIDIA signature
- ✅ Skills universal evaluation criteria and task-specific criteria
- ✅ Skill Card with machine-readable metadata for identity, provenance, quality, and behavioral boundaries
- ✅ Sync-time compliance gates — signature drift detection and missing-artifact enforcement
- ✅ Syndication to external marketplaces — Skills.sh, Codex plugin, Claude Code plugin, ClawHub, Hermes Hub
- ✅ NVIDIA Verified Plugins — signed, evaluated, product-owned plugin bundles with Plugin Cards for Claude Code, Codex, Cursor, OpenClaw, and Hermes
- 🔲 Syndication to additional MCP hubs and partner channels

---

## Repository Structure

```
NVIDIA/skills/
├── skills/                      # NVIDIA-verified skills, synced daily from product repos
│   ├── README.md                 # Browser-facing install guidance
│   ├── <product-prefix>-*/       # Flat layout: one dir per skill, product-prefixed
│   │                             # (e.g. tao-*, doca-*, bionemo-*, nvflare-*, cuopt-*)
│   ├── omniverse-*/              # Physical AI — manually staged (see manual-components.yml)
│   └── physical-ai-*/            # Physical AI — manually staged
├── components.d/                # Skill registry: one YAML per product; teams onboard here
│   ├── README.md                 # Schema and onboarding instructions
│   └── <product>.yml
├── plugins/                     # Plugin bundles: mirrored from product repos, or built from plugins.d/ (do not edit)
│   ├── README.md
│   ├── nvidia-skills/            # Discovery plugin, built from plugins.d/: finds skills, recommends Verified Plugins
│   └── <plugin>/                 # One folder per Verified Plugin, mirrored from its product repo
│       ├── .claude-plugin/        # Claude Code manifest
│       ├── .codex-plugin/         # Codex manifest
│       ├── .cursor-plugin/        # Cursor manifest
│       ├── plugin.json            # Portable Agent Plugins manifest (Hermes and others)
│       ├── skills/                # Bundled skills, signed in the product repo
│       ├── plugin-card.md         # Plugin identity and governance card
│       ├── plugin.oms.sig         # Detached signature over the whole bundle
│       ├── BENCHMARK.md           # Signed evaluation results, generated by NVSkills CI
│       └── assets/                # Logo and marketplace images
├── plugins.d/                   # Catalog-built plugins (nvidia-skills), read by build-plugins.py
│   ├── README.md                 # Authoring workflow
│   ├── _defaults.yml             # Shared defaults for every plugin
│   └── <plugin>.yml
├── .claude-plugin/              # Claude Code marketplace (lists every plugin)
│   └── marketplace.json
├── .agents/plugins/             # Codex marketplace (lists every plugin)
│   └── marketplace.json
├── .cursor-plugin/              # Cursor marketplace (lists every plugin)
│   └── marketplace.json
├── docs/                        # Long-form documentation (published via Fern)
│   ├── README.md                 # How to build the docs locally
│   ├── index.mdx
│   ├── advanced-install.mdx
│   ├── agent-skill-trust-pipeline.mdx
│   ├── evaluating-agent-skills.mdx
│   ├── scanning-agent-skills.mdx
│   ├── signing-agent-skills.mdx
│   ├── skill-cards.mdx
│   └── release-checklist.mdx
├── fern/                        # Fern docs site configuration
├── .github/
│   ├── workflows/                # Skill and plugin syncs, plugin validation, content integrity,
│   │                             # ClawHub publishing, DCO and author checks
│   └── scripts/                  # regenerate-readme.sh (skill tables),
│                                 # regenerate-plugins-readme.sh (plugin table),
│                                 # build-plugins.py, version-plugins.py,
│                                 # verify_content_integrity.py, prune-orphans.sh,
│                                 # manual-components.yml (manually staged skills)
├── benchmarks.json              # Aggregated evaluation results for catalog skills
├── versions.json                # Skill and plugin versions
├── skills.sh.json               # Skills.sh marketplace grouping config
├── catalog-exceptions.yml       # skills/ dirs allowed without a components.d entry
├── nv-agent-root-cert.pem       # Trust anchor for skill and plugin signature verification
├── CHANGELOG.md
├── CONTRIBUTING.md              # Contribution guidelines
├── SECURITY.md                  # Security reporting policy
├── CODE_OF_CONDUCT.md           # Community code of conduct
├── LICENSE-APACHE               # Apache 2.0 (source code)
└── LICENSE-CC-BY-4.0            # CC BY 4.0 (documentation/skills)
```

**Skills** are maintained in their respective product repos (see the [Skill Catalog](#skill-catalog)) and synced to this repo daily. Products only appear under `skills/` after the sync pipeline confirms each skill carries:

- `skill.oms.sig` — detached OMS-format signature (verifiable against `nv-agent-root-cert.pem`)
- `skill-card.md` — skill identity and governance card
- A Tier-3 evaluation dataset — accepted at `evals/evals.json`, `evals/*.json`, `eval/*.json`, or `benchmark/evals.json`

When evaluation runs produce a `BENCHMARK.md`, it ships alongside the skill so consumers can see verifiable benchmark uplift data.

**Plugins** are maintained in their product teams' repos and registered under `plugins:` in that product's `components.d/<product>.yml`. An hourly plugin sync mirrors each one into `plugins/<name>/`, applies the same signature and compliance gates as the skills sync, and regenerates the marketplace registries and the [Plugin Catalog](#plugin-catalog). Catalog-built plugins such as `nvidia-skills` are defined in `plugins.d/` instead. See [`components.d/README.md`](components.d/README.md) for registering a plugin, [`plugins.d/README.md`](plugins.d/README.md) for catalog-built plugins, and [Verifying Plugins](#verifying-plugins) for what each plugin must carry before it is published.

---

## Standards & Compatibility

This repository adheres to the [Agent Skills specification](https://agentskills.io/specification):

- Skills are portable directories with a `SKILL.md` file at their root.
- Metadata uses YAML frontmatter with required `name` and `description` fields.
- Skills follow a progressive disclosure model — lightweight metadata loads at startup, full instructions load on activation.
- Validate your skill using the [`skills-ref`](https://github.com/agentskills/agentskills/tree/main/skills-ref) reference library.

Plugins follow the [Agent Plugins specification](https://agent-plugins.org) and each agent's native plugin format, such as the [Claude Code plugins reference](https://code.claude.com/docs/en/plugins-reference), so they install the same way as any other plugin for that agent:

- Each plugin ships a Claude Code manifest (`.claude-plugin/plugin.json`), a Codex manifest (`.codex-plugin/plugin.json`), and a Cursor manifest (`.cursor-plugin/plugin.json`), plus a portable [Agent Plugins](https://agent-plugins.org/schemas/1.0.0/plugin.schema.json) manifest (`plugin.json`) for compatible clients such as Hermes.
- Self-hosted marketplace registries for Claude Code, Codex, and Cursor live at the repo root and list every plugin.
- Skills inside a plugin are copies of catalog skills and follow the same Agent Skills specification, so every bundled skill can also be installed on its own.

---

## License

Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

This code is dual-licensed with documentation/skills under the CC-BY-4.0 AND source code under Apache-2.0 license terms. The full license texts can be found in [LICENSE-APACHE](LICENSE-APACHE) and [LICENSE-CC-BY-4.0](LICENSE-CC-BY-4.0) respectively.

## External Materials

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials.  Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses.  You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.
