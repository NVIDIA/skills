---
name: i4h-workflow
description: Orient users to the i4h IsaacLab-Arena workflows and route them to the correct stage skill. Use for architecture, support, or where-to-start questions; do not use to execute a known stage.
compatibility: Read-only. Reads files in an existing i4h-workflows checkout; it does not clone, install, or run repository scripts or tests, and routes a missing checkout to i4h-workflow-setup.
license: Apache-2.0
metadata:
  author: "Isaac for Healthcare Team <isaac-for-healthcare-support@nvidia.com>"
  version: "0.8.0"
  verification-request: "2026-09-15"
  tags:
    - isaac-for-healthcare
    - i4h
    - robotics
    - onboarding
---

# i4h Workflows

## Purpose

Orient the user from live repository facts, then hand execution to the narrowest stage skill.

## Instructions

1. Locate an existing checkout; if there is none, route to `i4h-workflow-setup` and stop.
2. Read `AGENTS.md`, `DESIGN.md`, the live workflow tables in `docs/workflows/`, and the declarations in `workflows/`.
3. Use only current architecture facts in the answer.
4. Use the narrowest stage skill for execution.

## Locate the checkout

```bash
ROOT="${I4H_WORKFLOWS:-$(git rev-parse --show-toplevel 2>/dev/null)}"
if [ -z "${I4H_WORKFLOWS:-}" ] && [ ! -d "$ROOT/arena/i4h_arena/scenes/manifest" ]; then
  I4H_REPO_DIR_NAME="${I4H_WORKFLOWS_REPO_URL:-https://github.com/isaac-for-healthcare/i4h-workflows}"
  I4H_REPO_DIR_NAME="${I4H_REPO_DIR_NAME%/}"
  I4H_REPO_DIR_NAME="${I4H_REPO_DIR_NAME##*/}"
  I4H_REPO_DIR_NAME="${I4H_REPO_DIR_NAME##*:}"
  ROOT="$HOME/${I4H_REPO_DIR_NAME%.git}"
fi
[ -d "$ROOT/arena/i4h_arena/scenes/manifest" ] || { echo "No i4h-workflows checkout at $ROOT: route to i4h-workflow-setup" >&2; exit 2; }
echo "$ROOT"
```

This router only reads files under `$ROOT`. A hosted copy may run outside the base repository, so never assume the current directory contains `arena/i4h_arena/scenes/manifest`. When no checkout is found, do not clone one: `i4h-workflow-setup` resolves or clones the repository and installs its environments.

## Inspect before answering

Read `$ROOT/AGENTS.md` and `$ROOT/DESIGN.md` for architecture and `skills/i4h-workflow/references/repo-map.md` for ownership. Discover current support from the files instead of copying a static table:

```bash
ls "$ROOT"/docs/workflows "$ROOT"/workflows/*/*.yaml
```

Each `workflows/<specialty>/<workflow>.yaml` is a workflow id, such as `scissor_pick_and_place`; its `scene:` key names the scene, such as `soarm_scissors`, and its `modes:` keys the declared modes. Every workflow also supports the built-in `idle`, `live`, and `replay` modes: `Workflow.mode_names()` in `$ROOT/scripts/run_workflow.py` adds them to `./run.sh list`. Read that source when checking built-in support; do not execute it. The Workflows table of each `docs/workflows/<specialty>.md` page adds the environment class, such as `SoarmScissors`, and describes the policies and teleoperation devices. Map a natural-language name to the workflow id first, then to its mode.

Reading these files needs no component environment. If `arena/.venv` is missing, report that running a workflow needs setup and route to `i4h-workflow-setup`.

## Explain the design

Keep the summary precise:

- A scene owns the simulated world (assets, cameras, randomization, reset events), its embodiment, and its task, whose success termination is the workflow's success criterion. `arena/i4h_arena/environments.py` exposes every scene manifest as an IsaacLab-Arena external environment under its CamelCase name (`soarm_scissors` → `SoarmScissors`).
- The scene manifest declares the scene's capabilities and the step budget its workflows were validated with; episodes end on the success termination or time out at that budget.
- A workflow id is the user-facing name for one environment plus its modes, declared as data in `workflows/<specialty>/<workflow>.yaml`: per mode, the Arena policy, the policy server, or the teleoperation devices. `./run.sh <workflow> --<mode>` runs the Arena or Isaac Lab tool for it, and `./run.sh show` prints the command; there is no workflow engine or workflow module.
- Policies are IsaacLab-Arena `PolicyBase` classes. Rule-based controllers and remote-policy clients live in `arena/i4h_arena/policies/`; Arena also provides its own, such as `zero_action`, `rsl_rl`, and its GR00T client. Arena's policy runner steps the environment and writes per-episode results.
- Foundation-model checkpoints run out of process, each in its policy stack's own environment under `tasks/<stack>/`, behind a server that an Arena client policy connects to. The simulator environment never imports a policy stack.
- Teleoperation devices are Isaac Lab `DeviceBase` classes that a scene declares in `env_cfg.teleop_devices`. Isaac Lab's `record_demos.py` and `replay_demos.py` record and replay through Arena's registration callback, and recordings use Isaac Lab's recorder and HDF5 dataset format.
- Online RL in `rl/` is a separate training lifecycle: it owns vectorized stepping and hands a checkpoint back for evaluation under the policy runner.
- Offline tools in `tools/` (mimic, dataset conversion, annotation, Cosmos, patient twin) remain independent of the simulator.
- Python owns behavior. Scene, embodiment, and task manifests carry facts across dependency boundaries.

Do not describe the retired i4h runtime (Workflow modules, TaskGraphs, the Engine, its own runner and recorder, or Zenoh). `run.sh` and `stop.sh` remain as thin launchers over Arena's and Isaac Lab's tools; options of the earlier launcher with no equivalent, such as `--attempts` or `--record-failures`, are rejected with what replaces them.

## Route the next action

| Goal | Skill |
|---|---|
| Install, sync, or repair dependencies | `i4h-workflow-setup` |
| Create a new blank workflow scene | `i4h-workflow-create` |
| Edit an existing scene, camera, policy, task, or success rule | `i4h-workflow-scene-edit` |
| Record demonstrations | `i4h-workflow-dataset-teleop` |
| Replay HDF5 | `i4h-workflow-dataset-replay` |
| Augment HDF5 | `i4h-workflow-dataset-mimic` |
| Grade/filter HDF5 with a VLM | `i4h-workflow-dataset-annotate` |
| Convert HDF5 to LeRobot | `i4h-workflow-dataset-convert` |
| Inspect LeRobot in a browser | `i4h-lerobot-viz` |
| Fine-tune a manifest-backed policy task | `i4h-workflow-finetune` |
| RL post-train a supported policy in simulation | `i4h-workflow-train-rl` |
| Run policy or rule-based rollouts | `i4h-workflow-validate` |
| Profile step time with Nsight Systems and optimize it | `i4h-workflow-profile` |
| Run the maintained complete pipeline | `i4h-workflow-e2e` |

`Stop all` is not a routing question and needs no stage skill: follow the stop rules in `AGENTS.md`. From the repository root, stop the runs this agent started: interrupt a foreground run with Ctrl+C and stop a background one with `./stop.sh <workflow>`, which stops its simulator and policy server, and a background trainer with `./stop.sh rl-<workflow>`; `stop.sh` stops only processes still recorded by this checkout. Stop each live scene session that has a `<scene>.pid` file in `.run/local-agent-bridge/` with `./local-agent/bridge.sh stop <scene>`, and anything else this agent started by its recorded PID. Never stop processes by tool or module name, because other sessions run the same tools. Report what was stopped.

## Troubleshooting

If no checkout is found, route to `i4h-workflow-setup`. Check the workflow declarations, `docs/workflows/` pages, and built-in modes in `$ROOT/scripts/run_workflow.py` before reporting a workflow, mode, or device as unsupported.

## Prerequisites

Require a readable i4h-workflows checkout; `i4h-workflow-setup` creates one.

## Limitations

This router only reads files. It does not clone, install, author, simulate, process data, train, or evaluate, and it does not run `run.sh` or tests; the stage skills do.

## Examples

- `What does the i4h workflow include, and where should I start?` → inspect the live workflow tables and scene manifests, summarize the architecture, and recommend one stage skill.

## Completion gate

Before the final reply, check it against every item below: give each one, or say why it does not apply.

Answer with the live workflow list (workflow id → environment), a short architecture summary, and one concrete next skill. If the requested workflow, policy, or device is absent from the `docs/workflows/` pages and scene manifests, say it is unsupported instead of inventing a command.
