---
name: i4h-workflow-create
description: Create a blank i4h workflow, a ground-and-light scene that runs as an IsaacLab-Arena environment, listed under its specialty. Use for fast new workflow scaffolding; not to edit an existing scene.
compatibility: Needs an existing i4h-workflows checkout and does not clone one; i4h-workflow-setup does. Runs scripts/create_blank_environment.py, which writes a new scene and workflow declaration, and the repository's pytest checks; needs the common and arena environments.
license: Apache-2.0
metadata:
  author: "Isaac for Healthcare Team <isaac-for-healthcare-support@nvidia.com>"
  version: "0.8.0"
  verification-request: "2026-09-15"
  tags:
    - isaac-for-healthcare
    - i4h
    - isaac-sim
    - workflow-authoring
---

# Create a Blank i4h Workflow

## Purpose

Create a complete, runnable blank workflow without searching for an existing workflow or booting Isaac Sim. The scene is an IsaacLab-Arena environment as soon as its manifest exists, and its declaration under the specialty makes `./run.sh list` list it.

The core command, run only after the steps below resolve its inputs:

```bash
./scripts/create_blank_environment.py <scene_id> --specialty <specialty>
```

## Instructions

1. Use an explicit `I4H_WORKFLOWS` or fail if it lacks `arena/i4h_arena/scenes/manifest`. Otherwise try the current git root, then `$HOME/<repository-name>` derived from `I4H_WORKFLOWS_REPO_URL` (default `i4h-workflows`, stripping `.git`). If absent, use `i4h-workflow-setup`; this skill does not clone.
2. Use the requested workflow name as a lowercase snake_case scene id; it is also the workflow id.
3. Select exactly one approved specialty: `laparoscopic-robotics`, `ultrasound-robotics`, `endoluminal-robotics`, or `hospital-automation-robotics`.
4. Check that the id is neither an existing scene nor an existing workflow id.
5. Generate the blank workflow and run the static validation below.

If the request does not name a specialty, ask the user to choose one; do not infer it from the workflow name. Do not add the blank workflow to a `docs/workflows/` page.

Check the id before generating:

```bash
ls arena/i4h_arena/scenes/manifest
./run.sh list
```

The generator also rejects an existing scene id and an existing workflow id in any specialty. A workflow id usually runs a differently named scene: `ultrasound_liver_scan` runs `panda_phantom`. If either check finds the id, stop before writing files, report the existing workflow and its environment, and ask whether to edit that scene or choose a different id.

Run:

```bash
./scripts/create_blank_environment.py <scene_id> --specialty <specialty>
```

This is the only authoring utility that generates scene-specific source. It writes the fixed blank templates that establish the design boundary; later scene, policy, and task code is written by the coding agent. Use `--dry-run` to preview its output, `--description TEXT` to customize the scene-manifest description, and `--validate` to run the focused static checks after creation. Do not combine `--dry-run` and `--validate`.

The script refuses to overwrite files and creates only:

```text
./
├── arena/i4h_arena/assets/<scene_id>.py
├── arena/i4h_arena/scenes/<scene_id>.py
├── arena/i4h_arena/scenes/manifest/<scene_id>.yaml
├── workflows/<specialty>/<scene_id>.yaml
└── tests/test_<scene_id>_contract.py
```

The result contains a ground plane and a dome light; no embodiment (`embodiment: none`, `dof: 0`, `robots: []`); no task, so no success termination and episodes end at the manifest's `max_steps`; and no objects or cameras. The workflow declaration names the scene and no modes, so `./run.sh list` lists the workflow with the built-in `idle`, `live`, and `replay` modes.

`i4h_arena.environments` exposes it as `i4h_arena.environments:<CamelCase>` with scene name `<scene_id>`; for example, `my_workflow` becomes `MyWorkflow`. Its contract test verifies durable manifest invariants rather than asserting that the scene stays blank, so adding an embodiment, objects, cameras, policies, or devices later does not require rewriting the test. Do not inspect robot assets, choose a policy, create task manifests, load upstream Isaac Sim skills, or launch the simulator during blank creation.

## Utility

| Command | Purpose | Arguments |
|---|---|---|
| `./scripts/create_blank_environment.py` | Create the complete overwrite-safe blank workflow | `<scene_id> --specialty <specialty> [--description TEXT] [--dry-run \| --validate]` |

## Validate

Run only fast static checks:

```bash
./scripts/create_blank_environment.py <scene_id> --specialty <specialty> --validate
```

When the workflow already exists because it was created without `--validate`, run the equivalent checks directly:

```bash
cd "${I4H_WORKFLOWS:-$(git rev-parse --show-toplevel)}"
common/.venv/bin/python -m pytest tests/test_<scene_id>_contract.py -q
arena/.venv/bin/python -m pytest arena/tests/test_scene.py -q
common/.venv/bin/python -m pytest tests/test_run_workflow.py -q -k <scene_id>
```

`--validate` requires the `common` and `arena` environments; run `./setup.sh` first if either is missing. It verifies the generated manifest contract, that every scene, including the new one, is an Arena environment named after it, that a zero-DOF scene opens no sensor panels, and that the declaration names an existing scene and composes `run.sh` commands for its modes, without launching Isaac Sim. If a component virtual environment is elsewhere, use that component's Python for its direct test command.

Do not run visible or dynamic validation unless the user explicitly requests it. With no mode, `run.sh` runs `HoldPolicy` under Arena's policy runner, which sends a blank scene an empty action, until Ctrl+C or the window closes:

```bash
./run.sh <scene_id>
```

Once the scene has a robot and a rule-based policy, add the workflow's modes to `workflows/<specialty>/<scene_id>.yaml` so `./run.sh <scene_id> --rule-based` runs it.

## Troubleshooting

- If the checkout cannot be resolved, set `I4H_WORKFLOWS` to the existing repository root or use `i4h-workflow-setup`.
- If the id check or the generator reports an existing scene or workflow, report its manifest, declaration, or `docs/workflows/` page and ask whether to edit it or use a different id; never overwrite, relocate, or duplicate it.
- If the generator reports a missing or invalid `--specialty`, ask the user to choose one of the four specialties.
- If `--validate` reports a missing component environment, run `./setup.sh` and repeat the same validation.

## Prerequisites

Require a writable root-level i4h-workflows checkout and Python 3.11 or newer. Static `--validate` also requires the `common` and `arena` component environments.

## Limitations

This skill creates only the five-file blank workflow. It does not add an embodiment, success termination, policy, teleoperation device, cameras, or task-specific assets, and it does not visibly validate the scene.

## Continue

Treat creation as the first stage of an incremental workflow:

1. Create the blank workflow with this skill: ground, light, scene manifest, workflow declaration, and contract test.
2. Use `i4h-workflow-scene-edit` to add and visibly verify assets, robots, cameras, layout, and physics live; bake the confirmed scene only when the user asks to bake, save, or persist it.
3. Define behavior only after the user provides a concrete goal and success condition: a rule-based Arena policy under `arena/i4h_arena/policies/` and the success termination in the scene's task. Reuse a compatible policy; create a focused one only when the behavior is new. Do not create an empty placeholder policy.
4. Add teleoperation devices, a recording path, or a remote policy with its task manifest only when requested and only when their action contracts are runnable.
5. Validate every new way to run the workflow with the owning stage skill.

The blank scene is intentionally useful before behavior exists: Arena's zero-action policy and the live-edit bridge already open it for authoring, so a blank policy or task manifest would add no capability.

## Examples

- `Create a blank hospital-automation-robotics workflow named my_workflow.` → check the id, generate the blank `my_workflow` workflow (`MyWorkflow`) with `--specialty hospital-automation-robotics`, and run static validation.
- `Make a new laparoscopic-robotics workflow called training_sandbox as fast as possible. Start blank.` → generate the same five-file blank workflow as `training_sandbox` (`TrainingSandbox`) under `laparoscopic-robotics`.
- `Create a blank i4h workflow named recovery_room.` → ask which of the four specialties lists it before generating anything.

## Completion gate

Before the final reply, check it against every item below: give each one, or say why it does not apply.

Report the created scene id and environment class, the specialty, the five files, that `./run.sh list` lists the workflow, that the scene is blank (no embodiment or success termination), and the static validation results. Do not commit unless explicitly asked.
