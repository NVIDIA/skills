# NVIDIA TAO Toolkit plugin (`nvidia-tao-toolkit`)

Agent skills for NVIDIA TAO: train, fine-tune, evaluate, export and deploy
vision and multimodal models, prepare and generate training data, run AutoML
and application workflows, and launch the jobs on Docker, Kubernetes, SLURM or
Brev. The plugin works in Claude Code, Codex and Cursor.

An agent uses a skill by reading its `SKILL.md` and then running the commands
that file documents, in most skills a TAO container started with `docker run`.
Nothing in this folder is a service, and nothing here runs until an agent or
a user starts it.

## What is in this folder

| Path | Content |
|---|---|
| `skills/<skill>/` | One folder per skill: its `SKILL.md` and the references, scripts, schemas and templates that the skill uses. |
| `scripts/` | Helper scripts that skills call: the listings of models and capabilities, the resolvers for container images, models and `versions.yaml` keys, the launch preflight, the job record, the secret lint, the multi-node probe, and `tao_agent_identity.py`. |
| `versions.yaml` | The container image tags and Python wheel pins that skills and the resolvers read. |
| `catalog/` | `skill-layers.json`, which records the layer of every skill (applications, core, data, models or platform), and the manifests that describe a whole layer. |
| `templates/` | Job templates for Kubernetes and SLURM. |
| `assets/` | The NVIDIA logo, `nvidia.png`, that the Codex and Cursor manifests name as the icon of the plugin. The Claude manifest names a copy of it, `.claude-plugin/icon.png`. |
| `AGENTS.md` | The agent guidance: the TAO agent identity and its discovery flow. `scripts/tao_agent_identity.py` adds it to a project. |
| `evals/evals.json` | The task file that NVIDIA's plugin verification evaluates the plugin with. It is not a Claude Code eval suite. |
| `plugin.json` and the `.<host>-plugin/` folders | The plugin manifests: Agent Plugins 1.0.0 at the root, and one folder for each host: `.claude-plugin/`, `.cursor-plugin/` and, unless the build left it out, `.codex-plugin/`. |
| `LICENSE` | The dual licence: the Apache License 2.0 and CC-BY-4.0. |

This folder is generated from the repository
https://github.com/NVIDIA-TAO/tao-skill-bank and is not edited by hand.

## Requirements

- `bash` for the command blocks of the skills.
- Python 3.10 or later for the helper scripts.
- PyYAML for the helper scripts that read YAML:
  `python3 -m pip install pyyaml`.
- Docker with the NVIDIA Container Toolkit, an NVIDIA GPU and its driver, only
  to run jobs on this machine: most skills run training, evaluation, inference
  and data generation in TAO containers. Reading a skill, planning and the
  listings need none of this. The `tao-setup-nvidia-gpu-host` skill checks a
  host and, after the user's approval, installs what is missing.
- What one skill needs beyond this, such as `kubectl`, a login to a SLURM
  cluster or further Python packages, is in the `compatibility` line of its
  `SKILL.md`.

## How each host uses the plugin

In Claude Code and Codex, install the plugin with the host's plugin commands
from the marketplace or catalog that lists it. The Cursor CLI was tested with
this folder loaded directly: `cursor-agent --plugin-dir <this folder>`. The
skills are the same in the three hosts, and the plugin has no session-start
hook, so no host adds anything to a session before it opens a skill.

| | Claude Code | Codex | Cursor |
|---|---|---|---|
| A skill is listed as | `nvidia-tao-toolkit:<skill>` | `nvidia-tao-toolkit:<skill>` | `<skill>` |
| Agent identity (`AGENTS.md`) | not added | not added; optional block in the project's `AGENTS.md` | not added; optional block in the project's `AGENTS.md` |
| `TAO_SKILL_BANK_PATH` | not set | not set | not set |

A session in any of the three hosts therefore starts without the identity and
without `TAO_SKILL_BANK_PATH`. Start from the `tao-setup` skill; the setup and
preflight blocks of the skills set the variable to this folder, which is two
levels above a skill's own folder.

Codex and Cursor read the `AGENTS.md` at the root of the project a session
works in, not the one in this folder. To give such a session the identity, run
this in the project, with the user's approval:

```bash
python3 <this folder>/scripts/tao_agent_identity.py add
```

It adds the identity to the project's `AGENTS.md` as a block between two
marker lines, or creates that file, and leaves the user's own text as it is;
`status` reports the block and `remove` deletes it. The `tao-setup` skill
describes the same step. Claude Code does not read `AGENTS.md`; there, the
`tao-setup` skill gives the discovery flow.

## What runs at session start

Nothing. The plugin registers no hook, so no host runs a command from this
folder when a session starts. To begin, ask the agent to run the `tao-setup`
skill, which checks the host and the credential variables below and gives the
discovery flow, and run `python3 <this folder>/scripts/list_tao_capabilities.py`
for the models, actions and platforms of the packaged skills.

## Credentials

Skills read credentials from environment variables. Export what a workflow
needs before the agent starts, or keep the values in an env file of your own
that the agent sources with your approval. `AGENTS.md` and the `tao-setup`
skill tell the agent never to ask for a value in chat and never to print one,
and the check in `tao-setup` reports names only.

| Variable | Read for |
|---|---|
| `NGC_KEY` | pulling TAO container images from `nvcr.io` |
| `HF_TOKEN` | gated Hugging Face models and datasets |
| `BREV_API_TOKEN` | the Brev platform skill, `tao-run-on-brev` |
| `ACCESS_KEY`, `SECRET_KEY`, `S3_BUCKET_NAME`, `S3_ENDPOINT_URL` | S3-compatible object storage |
| `WANDB_API_KEY` | experiment logging to Weights & Biases |

## Licence

The plugin is dual-licensed: documentation, skills and assets under CC-BY-4.0, and source code under
the Apache License 2.0. Both texts are in `LICENSE`.
Each skill states its licence in the `license` field of its `SKILL.md`.

## Reporting issues

Report a problem at https://github.com/NVIDIA-TAO/tao-skill-bank/issues.
Report a security vulnerability the way
https://github.com/NVIDIA-TAO/tao-skill-bank/blob/main/SECURITY.md describes,
not in a public issue.
