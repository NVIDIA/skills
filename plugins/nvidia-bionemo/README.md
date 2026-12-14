# NVIDIA BioNeMo Agent Toolkit

Install name: `nvidia-bionemo`. Plugin version: `0.2.8`.

This plugin contains 43 life-science skills for structure prediction,
molecular docking, generative chemistry, genomics, protein design, simulation,
and biomarker workflows. It bundles instructions, scripts and supporting resources.
Scientific tools can require separate API credentials, dependencies, datasets,
model weights or GPU compute. Configure those resources for the workflow you
choose; installing the plugin does not create an NVIDIA service connection.

[Documentation](https://github.com/NVIDIA-BioNeMo/bionemo-agent-toolkit/blob/main/verified-plugins/nvidia-bionemo/README.md)
| [Support](https://github.com/NVIDIA/skills/issues)
| [NVIDIA privacy policy](https://www.nvidia.com/en-us/about-nvidia/privacy-center/)
| [NVIDIA developer terms](https://developer.nvidia.com/legal/terms)

## Release scope

The local RFD4 open-model skills and the complete Studio integration are deferred.
This package contains no Studio MCP server, frontend, WebAssembly, model runtime
recipe or model checkpoints. The separate `rfd4-proteina-nim` service client is
included; it uses Python's standard library to communicate with an existing NIM.
ClawHub is outside this release's distribution scope.

## Agent support

All targets share the same `skills/` content. The entrypoints and execution
requirements are:

| Target | Manifest | Execution requirements |
| --- | --- | --- |
| Claude Code | `.claude-plugin/plugin.json` | Run in a configured project environment with the tools the selected skill needs. |
| Claude chat and Cowork | `.claude-plugin/plugin.json` | Skills can load on these surfaces. Scientific execution also needs suitable Python, network access, credentials and, for local models, access to the required compute. These workflows still need validation on each advertised surface. |
| Codex | `plugin.json`, with `.codex-plugin/plugin.json` for native compatibility | The OpenAI metadata declares `requires_local_executor: true` because this bundle includes workflows that call local programs and GPU environments. OpenAI directory availability follows its desktop-only review process. |
| Open Agent Plugins and Cursor | `plugin.json` | Configure the scientific environment required by the selected skill. Native loading and user workflows require separate checks. |

This is a skills bundle. It declares no MCP server, automatic startup hooks or
background service. Existing Claude Science credentials and connections are
not imported. A hosted NVIDIA request can run only where the execution
environment allows that request and provides the appropriate credential.

Repository marketplaces retain the `bionemo-agent-toolkit` marketplace name;
the plugin entry is `nvidia-bionemo`. Registration in NVIDIA/skills and marketplace
publication require verification and release approval. Users of the previous
`bionemo-agent-toolkit` plugin entry should select `nvidia-bionemo` when upgrading.

## Get started

1. Install `nvidia-bionemo` from its approved listing when available. For a
   one-session Claude Code preview of a local package, run
   `claude --plugin-dir /absolute/path/to/nvidia-bionemo` from your project.
2. Choose a workflow from the included skills and ask the assistant to check
   its inputs, dependencies, credentials and compute before running it. Use a
   fresh output directory in a writable project or session workspace.
3. Choose **hosted NVIDIA API** or **local NIM/model execution** explicitly.
   Hosted inference does not require a GPU on your computer. Local inference
   needs the documented software, model weights and compatible compute.
4. Start with a request preview or an offline input check. Ask for submission,
   package installation, model downloads or service startup when you want those
   actions performed.

### Hosted NVIDIA credentials

Create a key for the required service through [NVIDIA Build](https://build.nvidia.com)
and confirm that the key has access to the selected model. Follow that skill's
documented variable name. Most hosted NIM examples use `NGC_API_KEY`;
`rfd4-proteina-nim` prefers `NVIDIA_API_KEY`, with `NGC_API_KEY` as a fallback.
Support for a fallback varies by client.

Use the approved secret facility of the execution environment. For a local
Bash terminal, this example reads the value without echoing it or putting it
in shell history; launch the coding assistant from that terminal afterwards:

```bash
read -r -s -p 'NVIDIA service API key: ' NGC_API_KEY
export NGC_API_KEY
printf '\n'
```

Keep the key out of prompts, screenshots, command arguments, repository files
and logs. Diagnose authentication by checking whether the required variable is
set, without printing its value. Some upstream workflows explicitly use a
project `.env` file; configure it only in the project you selected, keep it
outside version control, and do not search unrelated credential files.

The current skills use environment-based credentials. This package does not
provide an OAuth sign-in or a cross-surface secret-entry interface. For Claude
chat or Cowork, confirm an approved way to supply the service credential before
claiming that hosted inference works there. If one is unavailable, prepare the
request and report the setup requirement. Do not paste a secret into chat to
work around a missing secret facility.

### Local NIMs and scientific repositories

For local NIM execution, follow the selected skill's exact image version,
cache mounts, startup flags and readiness check. Docker with NVIDIA GPU access
and enough VRAM/disk may be required. An NVIDIA credential can still be needed
for registry access, entitlement checks or first-run model downloads. Local
inference authentication depends on the service; follow its documented mode.
`localhost` refers to the machine or sandbox executing the request, which may
differ from your computer.

Some skills operate on a separate scientific source checkout. Install that
project and run its source-relative commands from its root:

| Skill family | Required checkout or environment | Files to check before execution |
| --- | --- | --- |
| CodonFM setup, embedding, scoring and fine-tuning | [NVIDIA-BioNeMo/CodonFM](https://github.com/NVIDIA-BioNeMo/CodonFM), public v1 code matching the selected skill | `src/runner.py`, `src/config.py`, `Dockerfile`, `run_dev.sh`, `requirements.txt`; fine-tuning examples can also need the documented notebook/data. |
| Complexa setup, design, evaluation, sweep and target selection | [Proteina-Complexa release 1.0.0](https://github.com/NVIDIA-BioNeMo/Proteina-Complexa/tree/abf53e953640d574ccfd687967513676f6ea7197), its CLI, scientific dependencies and model weights | Each execution skill bundles `scripts/preflight.sh` and `scripts/write_manifest.py`; the five skills include their own `reference/hardware.md`. Follow the selected skill's local paths. |
| KERMT training and inference | The KERMT checkout and container environment documented by the selected skill | The selected training/inference entrypoint, model/checkpoint, dataset and GPU requirements. |
| cuEquivariance, cuPotential, nvMolKit and Parabricks | The library or container environment documented by the selected skill | Supported Python/CUDA versions, required packages and input files. |

CodonFM's source-relative Markdown links refer to the CodonFM checkout, not to
files shipped at this plugin's root. For Complexa, set `SKILL_DIR` to the absolute
installed directory of the selected skill, as its instructions describe. Run
the bundled helpers by that path while working in the scientific checkout.
The helper scripts and hardware references resolve inside the installed skill.
The preflight helper requires Bash 4 or later and Python 3; the manifest helper
requires Python 3.10 or later.
Check the scientific checkout and its version before executing, and keep an
input-only check distinct from a completed model run.

Use a prepared environment for vendored Complexa science helpers. Their
upstream references include `uv run` examples without a committed lockfile.
Do not append `--locked` or `--frozen` unless the corresponding project supplies
a valid lockfile; verify the dependency setup or invoke the helper with the
prepared Python interpreter. Check that the prepared environment supports the
selected helper before execution.

## Example workflows

These prompts describe reviewer and user workflows. They do not represent
completed live NIM tests. Use public or authored sample data
and a new output directory for the initial checks.

| Prompt | Prerequisites | Expected behavior |
| --- | --- | --- |
| "Use boltz2-nim to prepare a hosted folding request for MTEYKLVVVGACGVGKSALTIQLIQNHFVDEYDPT. Check the payload and required credentials, then stop before submission." | Plugin resources; no API call is requested. | Select Boltz2, prepare the documented payload, identify the hosted endpoint and required key, and distinguish preparation from a completed prediction. |
| "Use proteinmpnn-nim with the bundled evals/files/1R42.pdb sample to design two sequences in hosted mode. Save all results under a new run folder and report the FASTA paths." | An entitled NVIDIA key, Python/client dependencies and access to the hosted endpoint. Resolve the sample relative to the proteinmpnn-nim skill. | Validate the PDB and options, submit the requested design, preserve its request/response and FASTA outputs, and report actual completion or a useful error. |
| "Use codonfm-embed to inspect my supplied CSV for embedding extraction. Check required columns, selected splits, sequence validity and truncation without downloading a model." | A CSV with the documented id, ref_seq, value and split columns; Python 3 for the bundled validator. | Report per-row findings and selected/excluded rows. Preserve the input and make no claim of generated embeddings. |

For an initial credential-free executable check, use the bundled RFD4 NIM
client's offline mode. Set `BIONEMO_PLUGIN` to the installed package directory
and choose a new writable `--output-dir`:

```bash
python3 "$BIONEMO_PLUGIN/skills/rfd4-proteina-nim/scripts/design.py" \
  --request "$BIONEMO_PLUGIN/skills/rfd4-proteina-nim/assets/requests/16_ppi_binder.json" \
  --output-dir ./bionemo-rfd4-request-preview \
  --dry-run
```

This saves and validates a request without contacting a service or running a
model. Omit `--dry-run` only when a live submission is intended and configured.

## Data handling and external access

The selected workflow determines what is read, written, downloaded or sent.
Scientific input can include protein/DNA sequences, structures, molecular
representations, alignments, variants and user-selected datasets.

| Destination or operation | Data and purpose |
| --- | --- |
| Hosted NIM endpoints at `health.api.nvidia.com` | The selected model's request payload, such as sequences, PDB/mmCIF structures, SMILES or alignments, plus the NVIDIA API key in the authorization header. |
| A local or explicitly configured NIM endpoint | The scientific request payload. A configured remote endpoint receives the input at that destination; confirm it before submitting. Follow the client's documented authentication behavior. |
| `nvcr.io`, `api.ngc.nvidia.com` and associated NVIDIA downloads | Container images, assets or weights; registry/model access may use an NVIDIA credential. |
| `api.colabfold.com` | Some Complexa MSA workflows submit protein sequences to the public ColabFold service. Check the selected workflow before enabling that step. |
| `files.rcsb.org`, `alphafold.ebi.ac.uk`, `rest.uniprot.org`, `sparql.uniprot.org` | Structure, sequence and metadata retrieval. Requests can disclose identifiers or search queries to the selected database. |
| GitHub/raw GitHub, Hugging Face, package registries, PyTorch downloads and model-weight hosting such as `storage.googleapis.com` | Source code, optional tools, libraries or weights used by the selected setup workflow. These downloads can introduce separately licensed code that the workflow later runs. |
| User-selected project, session, cache and output directories | Helpers can write scientific inputs and outputs, request/response JSON, FASTA/structure files, manifests, logs, downloaded weights and caches. Several clients intentionally retain raw responses for diagnosis. |

Review each skill's endpoint and payload before sending unpublished or
sensitive research inputs. Keep credentials and authorization headers out of
saved requests and logs. Existing clients can deliberately read an API key
from the environment or a project-specific file for the requested service.
Supply credentials only through the mechanism documented by that skill and
only for the service you requested.

The plugin ships no telemetry service or managed data-storage backend. Local
and session files follow the storage and deletion controls of the environment
that runs the workflow; several outputs persist until you or that environment
remove them. Hosted providers and external databases apply their own privacy,
retention and usage terms. This package does not establish a service-wide
retention period or a zero-retention guarantee. The NVIDIA privacy policy and
developer terms are linked above; review the applicable third-party terms when
selecting those services.

## Troubleshooting

| Symptom | Next step |
| --- | --- |
| Missing key, HTTP 401 or 403 | Check the required variable's presence and the key's model entitlement in the execution environment. Keep the value private. |
| Cannot reach a hosted endpoint | Check the selected destination and the execution environment's network permissions. Prepare the request without claiming successful inference if access is unavailable. |
| Local NIM connection refused | Confirm where the client runs, the configured service URL and its readiness. Service startup is a separate action. |
| Missing source helper or notebook | Select the matching CodonFM/Complexa checkout and working directory described above. |
| Missing GPU, model weights or package | Report the exact prerequisite and use a suitable configured environment for the chosen workflow. |
| Output directory already exists | Choose a fresh run directory to preserve earlier results. |

Report reproducible issues through [NVIDIA Skills support](https://github.com/NVIDIA/skills/issues).
Include the plugin version, skill, runtime surface and a redacted error. Remove
credentials and confidential input data before sharing logs.

## Evaluation and verification

The root `evals/evals.json` defines 26 representative offline tasks for Codex and
Claude, each with plugin and baseline variants. Bundled member suites remain
available; the root suite replaces automatic member-suite fallback.

NVIDIA Skills supplies the generated [benchmark](BENCHMARK.md),
[Plugin Card](plugin-card.md) and package signature (`plugin.oms.sig`). Match the
reported version and signed content to the installed release before using
these artifacts as verification evidence. The benchmark records evaluation
results and coverage; the signature authenticates the packaged content.
See [the evaluation scope](evals/README.md) for coverage and limitations.

## Licenses and notices

See [LICENSE](LICENSE), [Apache 2.0](LICENSE-APACHE-2.0),
[CC BY 4.0](LICENSE-CC-BY-4.0), and the path-specific exceptions in [NOTICE](NOTICE).
Nested skill and vendor declarations remain applicable. The cuPotential skills
intentionally retain their inherited Apache-2.0 documentation declarations.
The CodonFM preprocessing sample is authored synthetic data; its labels are
not biological measurements. External software, services, weights and data
retain their own terms.

## External materials

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials.  Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses.  You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

## Included skills

- [boltz2-nim](skills/boltz2-nim/SKILL.md)
- [codonfm-embed](skills/codonfm-embed/SKILL.md)
- [codonfm-finetune](skills/codonfm-finetune/SKILL.md)
- [codonfm-score](skills/codonfm-score/SKILL.md)
- [codonfm-setup](skills/codonfm-setup/SKILL.md)
- [complexa-binder-design](skills/complexa-binder-design/SKILL.md)
- [complexa-design](skills/complexa-design/SKILL.md)
- [complexa-evaluate-pdbs](skills/complexa-evaluate-pdbs/SKILL.md)
- [complexa-setup](skills/complexa-setup/SKILL.md)
- [complexa-sweep](skills/complexa-sweep/SKILL.md)
- [complexa-target](skills/complexa-target/SKILL.md)
- [cuequivariance](skills/cuequivariance/SKILL.md)
- [cuequivariance-jax](skills/cuequivariance-jax/SKILL.md)
- [cuequivariance-torch](skills/cuequivariance-torch/SKILL.md)
- [cupotential-benchmark](skills/cupotential-benchmark/SKILL.md)
- [cupotential-custom-potentials](skills/cupotential-custom-potentials/SKILL.md)
- [cupotential-install](skills/cupotential-install/SKILL.md)
- [cupotential-openmm](skills/cupotential-openmm/SKILL.md)
- [cupotential-validate](skills/cupotential-validate/SKILL.md)
- [diffdock-nim](skills/diffdock-nim/SKILL.md)
- [drug-discovery-pipeline](skills/drug-discovery-pipeline/SKILL.md)
- [evo2-nim](skills/evo2-nim/SKILL.md)
- [genmol-nim](skills/genmol-nim/SKILL.md)
- [genomics-workflow-acceleration](skills/genomics-workflow-acceleration/SKILL.md)
- [kermt-add-cmim-pretrain](skills/kermt-add-cmim-pretrain/SKILL.md)
- [kermt-continue-pretrain](skills/kermt-continue-pretrain/SKILL.md)
- [kermt-embed](skills/kermt-embed/SKILL.md)
- [kermt-finetune](skills/kermt-finetune/SKILL.md)
- [kermt-infer](skills/kermt-infer/SKILL.md)
- [kermt-monitor](skills/kermt-monitor/SKILL.md)
- [kermt-pretrain-scratch](skills/kermt-pretrain-scratch/SKILL.md)
- [kermt-setup](skills/kermt-setup/SKILL.md)
- [molmim-nim](skills/molmim-nim/SKILL.md)
- [msa-search-nim](skills/msa-search-nim/SKILL.md)
- [msa-structure-prediction-pipeline](skills/msa-structure-prediction-pipeline/SKILL.md)
- [nvmolkit-usage](skills/nvmolkit-usage/SKILL.md)
- [openfold2-nim](skills/openfold2-nim/SKILL.md)
- [openfold3-nim](skills/openfold3-nim/SKILL.md)
- [parabricks](skills/parabricks/SKILL.md)
- [protein-binder-design](skills/protein-binder-design/SKILL.md)
- [proteinmpnn-nim](skills/proteinmpnn-nim/SKILL.md)
- [rfd4-proteina-nim](skills/rfd4-proteina-nim/SKILL.md)
- [rfdiffusion-nim](skills/rfdiffusion-nim/SKILL.md)
