# NVIDIA Skills

The `nvidia-skills` plugin helps coding agents discover and use the right NVIDIA skill for a developer's request, with little run-time overhead and without an additional LLM call or an external service for routing.

As the NVIDIA skills ecosystem continues to grow, we have designed Skill Finder to improve skill discovery and invocation across coding agents while minimizing runtime overhead and context consumption.
Skill Finder leverages a lightweight combination of semantic and keyword-based retrieval to proactively recommend relevant skills, with the routing happening entirely on the user's machine without additional LLM inference or network calls.

[Install](#install) · [Try it](#try-it) · [How it works](docs/how-it-works.md) · [Security](SECURITY.md)

## Notice and disclaimer

> NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials.  Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses.  You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

## Install

Choose the guide for your agent to install `nvidia-skills`, open a new local session, and check the first recommendation.

| Host | Where to start |
| --- | --- |
| Claude Code and Claude Desktop | Install from the NVIDIA marketplace in Claude Code or through the plugin browser in a local Claude Desktop Code session. [Claude setup](docs/install.md#claude-code) |
| Codex CLI and Codex Desktop | Add the NVIDIA marketplace and review the plugin's hooks before using them in a local project. [Codex setup](docs/install.md#codex) |
| Cursor Desktop | Add the NVIDIA marketplace in Cursor and install NVIDIA Skills, or import the Claude Code installation if your account permits it. [Cursor setup](docs/install.md#cursor) |
| Hermes Agent | Install the GitHub package in the active Hermes profile and review the scanner result. [Hermes setup](docs/install.md#hermes-agent) |

## Try it

- In a new local session, ask `How can I speed up this pandas groupby on my GPU?` and look for the `accelerated-computing-cudf` recommendation.
- In another new session, ask for a haiku about autumn, which should produce no Skill Finder recommendation.
- In Cursor, ask Agent to read a project file in the same message as each test prompt, because the recommendation is attached to the turn's first tool result.

Your agent receives the note as context and may leave it out of the reply, so ask what NVIDIA Skill Finder suggested on the previous turn if you do not see it. [Check the recommendation](docs/install.md#use-it)

### Starter prompts in Codex

Codex also shows these optional starters, and automatic recommendations depend on the prompt and the bundled catalog.
To invoke the Finder directly, select `nvidia-skill-finder` from your agent's skills.

- `Which NVIDIA skills can help with simulation and robotics?`
- `How can I turn real-world driving footage into a 3D neural scene for simulation?`
- `Help me deploy a secure OpenClaw agent.`

## How it works

- **Automatic suggestions.** The hook uses the current prompt and bundled catalog to find relevant skills, then adds their names and pinned links to the agent's context.
- **Direct discovery.** When you invoke the bundled Finder skill, it can look up the live catalog and show you how to install a skill after you have reviewed it.
- **Local settings.** The plugin stores its options and per-session state in the host's plugin data directory. [Files and settings](docs/how-it-works.md#files-it-keeps)

![Skill Finder checks a prompt against a bundled catalog and returns a recommendation when a skill matches.](docs/figures/skill-finder-per-prompt.png)

## Tested hosts

The following checks used the published 2.0.0 package, whose runtime and bundled skill are carried forward in 2.0.1.
Each routing check used a GPU pandas prompt and an unrelated prompt to verify that the hook could both recommend cuDF and leave a turn alone.

| Host | Version tested | Checks completed |
| --- | --- | --- |
| Claude Code CLI on macOS and Ubuntu 24.04 ARM64 | 2.1.333 and 2.1.332 | Public marketplace install, routing, and removal. |
| Claude Desktop on macOS | 7.37095.0 | In-app marketplace install and routing in signed-in local Code sessions. |
| Codex CLI on macOS and Ubuntu 24.04 ARM64 | 0.171.0 | Public marketplace install, hook trust, routing, and removal. |
| Codex Desktop on macOS | 26.1106.51428 | Hook trust and routing in a signed-in local project. |
| Cursor Desktop on macOS | 3.29.15 | Claude Code import and delivery through the first tool result in native Agent. |
| Hermes Agent on macOS | 0.23.5 | GitHub install after interactive scanner review, linked install, routing, and disable. |

## Support

See the [release notes](CHANGELOG.md) for changes, the [install guide](docs/install.md) for setup and troubleshooting, and the [security policy](SECURITY.md) to report a vulnerability privately.
Claude Code, Codex, ChatGPT, Cursor, Hermes Agent and other product names are trademarks of their respective owners.

## License

The plugin ships text and code, so it uses the NVIDIA dual license, `CC-BY-4.0 AND Apache-2.0`: the top-level [`LICENSE`](LICENSE) holds the NVIDIA dual-license preamble, the full CC-BY-4.0 text and the full Apache-2.0 text, and all five manifests declare the same two licenses: the three `plugin.json` files (Claude Code, Codex and Cursor) write `Apache-2.0 AND CC-BY-4.0`, and the two YAML files (`plugin.yaml` and `hermes/plugin.yaml`) write the same expression in the other order.
Each Compass Python file carries the SPDX header `Apache-2.0`; the JSON hooks files cannot hold a comment and are covered by the top-level `LICENSE`.
The top-level [license](LICENSE) covers the plugin documentation under `CC-BY-4.0 AND Apache-2.0`.
Bundled third-party and NVIDIA components keep their own licenses, listed below; [`NOTICE`](NOTICE) summarizes them with the NOTICE AND DISCLAIMER, and [`scripts/third_party/NOTICE.md`](scripts/third_party/NOTICE.md) describes what each one contributes.

### Licensing by component

| Component | Path and attributed files | License expression | License file |
|---|---|---|---|
| Compass code | [`scripts/`](scripts/), [`scripts/lib/`](scripts/lib/), [`hooks/`](hooks/), [`hermes/__init__.py`](hermes/__init__.py), [`__init__.py`](__init__.py) | Apache-2.0 | [`LICENSE`](LICENSE) |
| Compass documentation | [`README.md`](README.md), [`SECURITY.md`](SECURITY.md), [`CHANGELOG.md`](CHANGELOG.md), [`docs/`](docs/), [`evals/`](evals/), [`assets/skill-finder-flow.svg`](assets/skill-finder-flow.svg), [`NOTICE`](NOTICE), [`cursor/commands/`](cursor/commands/), [`scripts/lib/compass/adapters/README.md`](scripts/lib/compass/adapters/README.md), [`scripts/lib/compass/routers/wsp/README.md`](scripts/lib/compass/routers/wsp/README.md) | CC-BY-4.0 AND Apache-2.0 | [`LICENSE`](LICENSE) |
| Compass configuration, pins and router weights | [`scripts/data/`](scripts/data/) (all files except `corpus.json.gz` and `gate-index.json.gz`), [`scripts/lib/compass/adapters/capabilities.json`](scripts/lib/compass/adapters/capabilities.json), [`scripts/lib/compass/routers/wsp/weights/`](scripts/lib/compass/routers/wsp/weights/) | CC-BY-4.0 AND Apache-2.0 (assets under CC-BY-4.0) | [`LICENSE`](LICENSE) |
| Bundled NVIDIA Skill Finder | [`skills/nvidia-skill-finder/`](skills/nvidia-skill-finder/) (copied unchanged from `NVIDIA/skills`) | CC-BY-4.0 AND Apache-2.0 | [`scripts/third_party/nvidia-skills/LICENSE-CC-BY-4.0`](scripts/third_party/nvidia-skills/LICENSE-CC-BY-4.0), [`scripts/third_party/nvidia-skills/LICENSE-APACHE`](scripts/third_party/nvidia-skills/LICENSE-APACHE) |
| NVIDIA Agent Skills catalog text | [`scripts/third_party/nvidia-skills/`](scripts/third_party/nvidia-skills/); attributed files [`scripts/data/corpus.json.gz`](scripts/data/corpus.json.gz) (skill names, descriptions and tags, no `SKILL.md` body) and [`scripts/data/gate-index.json.gz`](scripts/data/gate-index.json.gz) (keyword index, words and counts only) | CC-BY-4.0 AND Apache-2.0 | [`scripts/third_party/nvidia-skills/LICENSE-CC-BY-4.0`](scripts/third_party/nvidia-skills/LICENSE-CC-BY-4.0), [`scripts/third_party/nvidia-skills/LICENSE-APACHE`](scripts/third_party/nvidia-skills/LICENSE-APACHE) |
| potion-base-8M (model-derived embedding table) | [`scripts/third_party/potion-base-8M/`](scripts/third_party/potion-base-8M/); attributed files [`scripts/lib/compass/routers/embed/table.dat`](scripts/lib/compass/routers/embed/table.dat), [`scripts/lib/compass/routers/embed/vocab.dat`](scripts/lib/compass/routers/embed/vocab.dat) | MIT | [`scripts/third_party/potion-base-8M/LICENSE`](scripts/third_party/potion-base-8M/LICENSE) |
| bge-base-en-v1.5 (WordPiece vocabulary) | [`scripts/third_party/bge-base-en-v1.5/`](scripts/third_party/bge-base-en-v1.5/); attributed file [`scripts/lib/compass/routers/embed/vocab.dat`](scripts/lib/compass/routers/embed/vocab.dat) | MIT | [`scripts/third_party/bge-base-en-v1.5/LICENSE`](scripts/third_party/bge-base-en-v1.5/LICENSE) |
| Skill embeddings and router index | [`scripts/lib/compass/routers/embed/skills.dat`](scripts/lib/compass/routers/embed/skills.dat), [`scripts/lib/compass/routers/embed/skills.json`](scripts/lib/compass/routers/embed/skills.json), [`scripts/lib/compass/routers/wsp/index.dat`](scripts/lib/compass/routers/wsp/index.dat); built from the potion-base-8M table and the NVIDIA Agent Skills text | Inputs: MIT, and CC-BY-4.0 AND Apache-2.0 | [`scripts/third_party/potion-base-8M/LICENSE`](scripts/third_party/potion-base-8M/LICENSE), [`scripts/third_party/nvidia-skills/`](scripts/third_party/nvidia-skills/) |
| Marketplace packaging | [`.claude-plugin/plugin.json`](.claude-plugin/plugin.json), [`.codex-plugin/plugin.json`](.codex-plugin/plugin.json), [`.cursor-plugin/plugin.json`](.cursor-plugin/plugin.json), [`plugin.yaml`](plugin.yaml), [`hermes/plugin.yaml`](hermes/plugin.yaml) | `Apache-2.0 AND CC-BY-4.0`, declared in each manifest (the YAML files write `CC-BY-4.0 AND Apache-2.0`, the same expression in the other order) | [`LICENSE`](LICENSE) |
| NVIDIA logo and banner | [`assets/nvidia.png`](assets/nvidia.png), [`assets/banner.png`](assets/banner.png) | NVIDIA trademarks; not licensed under CC-BY-4.0 or Apache-2.0 | None |

The skills the note links to are not distributed with the plugin and are governed by their own terms (see the notice above).

## Contributing

This project is currently not accepting contributions.
