# NVIDIA Skills (`nvidia-skills`)

Find the right NVIDIA skill for GPU acceleration, CUDA, AI agents, data loading, training, inference, robotics, Physical AI, Omniverse, simulation, and other NVIDIA-powered workflows.
The bundled `nvidia-skill-finder` skill checks NVIDIA's live skills catalog when you ask, recommends the best match, and gives an install command and a useful first prompt.
Skill Finder checks each prompt you send to Claude Code, Codex, Cursor or Hermes Agent against a pinned copy of the [NVIDIA skills catalog](https://github.com/NVIDIA/skills), and when a skill fits, it adds a short note for the agent; when nothing fits, the turn is left unchanged.
On Cursor the note is not yet confirmed: the Cursor agent CLI never runs the prompt hook, and the desktop app is untested for this release.
You decide whether to install any skill it suggests.

[Install](#install) · [Try it](#try-it) · [Install and use guide](docs/install.md) · [How it works](docs/how-it-works.md) · [Security](SECURITY.md)

![Skill Finder adds the right NVIDIA skill to your agent's context, locally: a prompt such as "speed up my pandas joins and groupbys with cuDF" gets a note naming accelerated-computing-cudf with a pinned link. It makes no network call and runs no language model for each prompt, suggests at most three skills, and you decide whether to install one.](docs/figures/skill-finder-share-card.png)

## Notice and disclaimer

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials.  Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses.  You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

## Install

The plugin is listed as `nvidia-skills` in the `nvidia-official` marketplace of [NVIDIA/skills](https://github.com/NVIDIA/skills).
It needs `python3` 3.9 or later on macOS or Linux, and no GPU; WSL 2 on Windows is not yet tested.

Claude Code (2.1.292 or later):

```bash
claude plugin install nvidia-skills --marketplace NVIDIA/skills
```

Codex CLI:

```bash
codex plugin marketplace add NVIDIA/skills
codex plugin add nvidia-skills@nvidia-official
```

Then start a new session in your project.
Codex asks you to review the plugin's hooks before they run; choose **Review hooks** and trust the three from `nvidia-skills`.
In the ChatGPT desktop app (Codex), install it from the **Plugins** tab instead (not yet confirmed for this release); the Codex IDE extension does not support plugins.

Claude desktop app: a plugin installed with the Claude Code command above also appears in the app's **Code** tab, or click **+** next to the prompt box and choose **Add plugins**.
In local sessions on macOS with the app's bundled Claude Code 2.1.331, all three of the plugin's hooks ran; the app's documentation does not promise this, so check it with the prompt in [Try it](#try-it) ([desktop app limits](docs/install.md#claude-desktop-app-limits)).

Hermes Agent:

```bash
hermes plugins install NVIDIA/skills/plugins/nvidia-skills --enable
```

This Hermes command has not yet been run end to end for this release; the [Hermes guide](docs/install.md#hermes-agent) also gives a linked install.

Cursor loads only a local copy, which you make by copying the plugin folder that Claude Code or Codex installed.
To check any host, run `python3 <plugin copy>/scripts/doctor.py`: it reports what is installed, enabled and trusted, runs the prompt hook once, and prints the one command that fixes each problem.
The [install and use guide](docs/install.md) has the full flow for each host: install, why and how to trust the hooks, how to check it works, and how to turn it off or remove it.

| Host | Trust step for the hooks | Guide |
|---|---|---|
| Claude Code CLI and desktop app (Code tab; hooks tested in local sessions on macOS) | None beyond installing; read the hooks with `/hooks` | [Claude Code](docs/install.md#claude-code) |
| Codex CLI and desktop app (desktop app not yet confirmed) | Review and trust them in Codex, or run `doctor.py --fix` when headless | [Codex](docs/install.md#codex) |
| Cursor desktop app (not yet confirmed for this release) | None beyond copying the folder; the Cursor agent CLI shows no note | [Cursor](docs/install.md#cursor) |
| Hermes Agent | None beyond `--enable` (or `hermes plugins enable`) | [Hermes Agent](docs/install.md#hermes-agent) |

## Try it

| Prompt | What you should see |
|---|---|
| `speed up this pandas groupby on my GPU` | A note listing `accelerated-computing-cudf` |
| `write a haiku about autumn` | No note |

To ask the bundled finder skill directly, try one of the starter prompts that Codex also shows for this plugin:

- `Which NVIDIA skills can help with simulation and robotics?`
- `How can I turn real-world driving footage into a 3D neural scene for simulation?`
- `Help me deploy a secure OpenClaw agent.`

Each prompt takes the four local steps below, and any step can end early so the prompt continues as you typed it.

![One prompt passes through four local steps: the hook, a check for NVIDIA work, a lookup of up to three skills, and a note the agent reads. Any step can end early, and then the prompt continues as typed.](docs/figures/skill-finder-per-prompt.png)

The note goes to the model rather than to your screen, so ask the agent `Quote the NVIDIA Skill Finder note you received for my last prompt.` to see it.
It looks like this, with up to three skills:

```text
NVIDIA Skill Finder: these NVIDIA skills may be relevant to this prompt (ranked by match):
1. accelerated-computing-cudf: Official NVIDIA-authored guidance for NVIDIA cuDF GPU DataFrames, ... https://github.com/NVIDIA/skills/tree/<pinned commit>/skills/accelerated-computing-cudf
These are recommendations only; installing one needs the user's explicit approval.
To install: npx skills@1.9.0 add NVIDIA/skills@<pinned commit> --skill <name> -a claude-code -y
```

The plugin's hooks never run the install line, and the note states that installing a skill needs your explicit approval.
If your agent uses the bundled Finder skill, the skill tells it to show the command, ask whether to run it, and run it only after you say yes.
The Codex hook note also gives the agent the approval question that belongs immediately after the command in its reply.
Review the linked skill first; `-y` skips the terminal confirmation, so your answer in the conversation is the only confirmation.
When every listed skill is already installed, the note omits the approval and install guidance.

## What it does on your machine

![Skill Finder in one picture: the NVIDIA skills catalog is indexed once before release, the plugin is installed once per agent, and each prompt then takes a quick local lookup that ends in a note or in no change.](docs/figures/skill-finder-overview.png)

- **Local only.** Every hook runs Python standard-library code on your machine, with no network request and no telemetry.
  The catalog's skill names, descriptions and tags, the pinned commit and the prebuilt indexes ship inside the plugin; no `SKILL.md` body does.
- **Current prompt only.** The prompt hook reads the prompt of the current turn from the host, never a transcript or chat history.
- **Model context only.** The note reaches the model as context for that turn; no hook shows a message on your screen or sets `systemMessage`.
- **Recommends only.** No hook installs, copies or downloads a skill, runs the install line, grants tool permission or writes into your project or any skills folder.
- **Minimal state.** The plugin keeps a small data folder (mode 0700) with options and per-session state; with the optional decision log off, which is the default, the only prompt-derived data are the names of skills it suggested in the current session.
  [Files it keeps](docs/how-it-works.md#files-it-keeps) lists every file and how long it stays.
- **Fails open.** On any error the hook prints `{}`, so a fault never blocks a prompt or a tool call.
- **Small cost.** On an Apple M4 Pro Mac, the median hook run was 132 ms for a matching prompt ([measurement](docs/how-it-works.md#hooks)).
- **Bundled Finder skill.** `skills/nvidia-skill-finder/` is a byte-identical copy of the same skill in `NVIDIA/skills`.
  When your agent invokes it, it can look up the live catalog, recommends `npx skills add` install commands that are not pinned to the plugin's catalog commit, and asks before installing anything. <!-- rename: keep (bundled skill) -->
- **Validation material.** The plugin's own [`evals/`](evals/) and the Finder skill's [`evals/`](skills/nvidia-skill-finder/evals/) and [`BENCHMARK.md`](skills/nvidia-skill-finder/BENCHMARK.md) ship so you can verify it; no hook reads them. <!-- rename: keep (bundled skill) -->
- **Excluded skills.** Catalog skills whose license is not Apache-2.0 or CC-BY-4.0 are left out when the plugin is built.

Options such as `per_prompt_pick` (turn the note off), `stage_log` (local decision log) and the opt-in GPU guard `gpu_guard_mode` are described in [Options](docs/how-it-works.md#options).

## Status and support

- This is an early release, so options and note wording may change between releases; [CHANGELOG.md](CHANGELOG.md) lists each change.
- Supported hosts are Claude Code, Codex, Cursor and Hermes Agent on macOS and Linux.
  This release was tested on the Claude Code, Codex and Hermes command-line hosts and in local sessions of the Claude desktop app on macOS; whether the ChatGPT desktop app (Codex) and the Cursor desktop app run the plugin's hooks is not yet confirmed.
- Claude Code, Codex, ChatGPT, Cursor, Hermes Agent and other product names mentioned here are trademarks of their owners; this plugin is not affiliated with or endorsed by them.
- Issues and pull requests from outside NVIDIA are not reviewed or merged at this time, as [CONTRIBUTING.md](CONTRIBUTING.md) explains.
- Report a security problem privately as described in [SECURITY.md](SECURITY.md), not in a public issue.

## For skill authors

To check whether your skill surfaces, give the router a prompt your users would write, from the plugin folder:

```bash
python3 scripts/selftest.py --prompt "Convert my PyTorch training loop to federated learning" --host codex
```

It prints the exact note that host would receive, or `No note: ...`, offline and without touching your plugin data.
`--host` accepts `claude-code` (the default), `codex`, `cursor` or `hermes`.
Only skills in the pinned catalog can appear, and the note's one-line description is the first sentence of your skill's catalog description, so a precise first sentence helps both ranking and readers.

## More

- [Install and use](docs/install.md): the full flow per host, the offline self-test and troubleshooting.
- [How it works](docs/how-it-works.md): the hook path, per-host delivery, options and files.
- [SECURITY.md](SECURITY.md): the security model and how to report a vulnerability.
- [CHANGELOG.md](CHANGELOG.md): release notes.

## License

The plugin ships text and code, so it uses the NVIDIA dual license, `CC-BY-4.0 AND Apache-2.0`: the top-level [`LICENSE`](LICENSE) holds the NVIDIA dual-license preamble, the full CC-BY-4.0 text and the full Apache-2.0 text, and all five manifests declare the same two licenses: the three `plugin.json` files (Claude Code, Codex and Cursor) write `Apache-2.0 AND CC-BY-4.0`, and the two YAML files (`plugin.yaml` and `hermes/plugin.yaml`) write the same expression in the other order.
Each Compass Python file carries the SPDX header `Apache-2.0`; the JSON hooks files cannot hold a comment and are covered by the top-level `LICENSE`.
Compass documentation files carry no header, as OSRB section 5.5 allows, and are covered by `CC-BY-4.0 AND Apache-2.0` from the top-level `LICENSE`.
Bundled third-party and NVIDIA components keep their own licenses, listed below; [`NOTICE`](NOTICE) summarizes them with the NOTICE AND DISCLAIMER, and [`scripts/third_party/NOTICE.md`](scripts/third_party/NOTICE.md) describes what each one contributes.

### Licensing by component

| Component | Path and attributed files | License expression | License file | Approval reference |
|---|---|---|---|---|
| Compass code | [`scripts/`](scripts/), [`scripts/lib/`](scripts/lib/), [`hooks/`](hooks/), [`hermes/__init__.py`](hermes/__init__.py), [`__init__.py`](__init__.py) | Apache-2.0 | [`LICENSE`](LICENSE) | NVBug 7128523 |
| Compass documentation | [`README.md`](README.md), [`SECURITY.md`](SECURITY.md), [`CONTRIBUTING.md`](CONTRIBUTING.md), [`CHANGELOG.md`](CHANGELOG.md), [`docs/`](docs/), [`evals/`](evals/), [`assets/skill-finder-flow.svg`](assets/skill-finder-flow.svg), [`NOTICE`](NOTICE), [`cursor/commands/`](cursor/commands/), [`scripts/lib/compass/adapters/README.md`](scripts/lib/compass/adapters/README.md), [`scripts/lib/compass/routers/wsp/README.md`](scripts/lib/compass/routers/wsp/README.md) | CC-BY-4.0 AND Apache-2.0 | [`LICENSE`](LICENSE) | NVBug 7128523 |
| Compass configuration, pins and router weights | [`scripts/data/`](scripts/data/) (all files except `corpus.json.gz` and `gate-index.json.gz`), [`scripts/lib/compass/adapters/capabilities.json`](scripts/lib/compass/adapters/capabilities.json), [`scripts/lib/compass/routers/wsp/weights/`](scripts/lib/compass/routers/wsp/weights/) | CC-BY-4.0 AND Apache-2.0 (assets under CC-BY-4.0) | [`LICENSE`](LICENSE) | NVBug 7128523 |
| Bundled NVIDIA Skill Finder | [`skills/nvidia-skill-finder/`](skills/nvidia-skill-finder/) <!-- rename: keep (bundled skill) --> (copied unchanged from `NVIDIA/skills`) | CC-BY-4.0 AND Apache-2.0 | [`scripts/third_party/nvidia-skills/LICENSE-CC-BY-4.0`](scripts/third_party/nvidia-skills/LICENSE-CC-BY-4.0), [`scripts/third_party/nvidia-skills/LICENSE-APACHE`](scripts/third_party/nvidia-skills/LICENSE-APACHE) | NVBug 6010580 (approved) |
| NVIDIA Agent Skills catalog text | [`scripts/third_party/nvidia-skills/`](scripts/third_party/nvidia-skills/); attributed files [`scripts/data/corpus.json.gz`](scripts/data/corpus.json.gz) (skill names, descriptions and tags, no `SKILL.md` body) and [`scripts/data/gate-index.json.gz`](scripts/data/gate-index.json.gz) (keyword index, words and counts only) | CC-BY-4.0 AND Apache-2.0 | [`scripts/third_party/nvidia-skills/LICENSE-CC-BY-4.0`](scripts/third_party/nvidia-skills/LICENSE-CC-BY-4.0), [`scripts/third_party/nvidia-skills/LICENSE-APACHE`](scripts/third_party/nvidia-skills/LICENSE-APACHE) | NVBug 6010580 (approved) |
| potion-base-8M (model-derived embedding table) | [`scripts/third_party/potion-base-8M/`](scripts/third_party/potion-base-8M/); attributed files [`scripts/lib/compass/routers/embed/table.dat`](scripts/lib/compass/routers/embed/table.dat), [`scripts/lib/compass/routers/embed/vocab.dat`](scripts/lib/compass/routers/embed/vocab.dat) | MIT | [`scripts/third_party/potion-base-8M/LICENSE`](scripts/third_party/potion-base-8M/LICENSE) | NVBug 7128523 |
| bge-base-en-v1.5 (WordPiece vocabulary) | [`scripts/third_party/bge-base-en-v1.5/`](scripts/third_party/bge-base-en-v1.5/); attributed file [`scripts/lib/compass/routers/embed/vocab.dat`](scripts/lib/compass/routers/embed/vocab.dat) | MIT | [`scripts/third_party/bge-base-en-v1.5/LICENSE`](scripts/third_party/bge-base-en-v1.5/LICENSE) | NVBug 7128523 |
| Skill embeddings and router index | [`scripts/lib/compass/routers/embed/skills.dat`](scripts/lib/compass/routers/embed/skills.dat), [`scripts/lib/compass/routers/embed/skills.json`](scripts/lib/compass/routers/embed/skills.json), [`scripts/lib/compass/routers/wsp/index.dat`](scripts/lib/compass/routers/wsp/index.dat); built from the potion-base-8M table and the NVIDIA Agent Skills text | Inputs: MIT, and CC-BY-4.0 AND Apache-2.0 | [`scripts/third_party/potion-base-8M/LICENSE`](scripts/third_party/potion-base-8M/LICENSE), [`scripts/third_party/nvidia-skills/`](scripts/third_party/nvidia-skills/) | NVBug 7128523 |
| Marketplace packaging | [`.claude-plugin/plugin.json`](.claude-plugin/plugin.json), [`.codex-plugin/plugin.json`](.codex-plugin/plugin.json), [`.cursor-plugin/plugin.json`](.cursor-plugin/plugin.json), [`plugin.yaml`](plugin.yaml), [`hermes/plugin.yaml`](hermes/plugin.yaml) | `Apache-2.0 AND CC-BY-4.0`, declared in each manifest (the YAML files write `CC-BY-4.0 AND Apache-2.0`, the same expression in the other order) | [`LICENSE`](LICENSE) | NVBug 7058823 |
| NVIDIA logo and banner | [`assets/nvidia.png`](assets/nvidia.png), [`assets/banner.png`](assets/banner.png) | NVIDIA trademarks; not licensed under CC-BY-4.0 or Apache-2.0 | None | None |

The skills the note links to are not distributed with the plugin and are governed by their own terms (see the notice above).

## Contributing

This project is currently not accepting contributions.
See [`CONTRIBUTING.md`](CONTRIBUTING.md).

<!-- generated by tools/prepare_public_pr.py: folder layout -->
## How this folder is built in NVIDIA/skills

`.github/scripts/build-plugins.sh` regenerates `.claude-plugin/plugin.json`, `.codex-plugin/plugin.json`,
`.cursor-plugin/plugin.json` and `skills/nvidia-skill-finder/` from `plugins.d/nvidia-skills.yml` and the canonical `skills/nvidia-skill-finder/`.
This plugin has no root `plugin.json` (`agent_plugin: false`), because Codex loads no plugin hooks when one is present.
Every other file here (hooks, scripts, docs, `hermes/`, `cursor/`, this README) is maintained in the plugin's release
repository and copied in with each release.
`evals/config.json`, the evaluation run configuration, is kept in this repository.
`plugin-card.md`, `plugin.oms.sig` and `BENCHMARK.md` are attached by NVSkills CI.
