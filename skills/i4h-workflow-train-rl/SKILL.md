---
name: i4h-workflow-train-rl
description: Train, evaluate, and export workflow policies with online RSL-RL or RLinf. Use for online RL and its checkpoint handoff; do not use for supervised LeRobot fine-tuning or plain checkpoint rollout.
compatibility: Needs an existing i4h-workflows checkout and does not clone one; i4h-workflow-setup does. Runs ./train.sh rl and ./run.sh rollouts, which launch Isaac Sim training and evaluation on an NVIDIA GPU, and writes checkpoints under runs/.
license: Apache-2.0
metadata:
  author: "Isaac for Healthcare Team <isaac-for-healthcare-support@nvidia.com>"
  version: "0.8.0"
  verification-request: "2026-09-21"
  tags:
    - isaac-for-healthcare
    - i4h
    - reinforcement-learning
    - rsl-rl
    - rlinf
---

# Train a Workflow Policy with RL

## Purpose

Resolve a maintained online-RL profile, verify its scene/objective/model contracts, run the selected vectorized trainer, evaluate and export its artifact, and hand that artifact to policy validation under IsaacLab-Arena's policy runner.

The core command, run only after the steps below resolve its inputs:

```bash
./train.sh rl <workflow> --num-envs <N> --epochs <N>
./train.sh rl export <workflow> --checkpoint <checkpoint> --output-dir <new-export-dir>
```

## Requirements

- Run the setup skill first so the uv environments and pinned third-party checkouts are available.
- Use a CUDA-capable Isaac Lab/Arena runtime for the RSL-RL workflow.
- For Trocar, provide a local GR00T N1.5 3B Trocar SFT or compatible RL checkpoint with `new_embodiment` modality and normalization metadata and two visible local GPUs for the isolated controller and simulator runtimes. A compatible checkpoint is a complete local Hugging Face directory that the pinned GR00T N1.5/RLinf loader accepts without conversion; it must retain the N1.5 3B architecture and support the maintained three-camera plus 28-joint observation mapping and 28-D policy action head. Reject another model family, an inference-only export, or a checkpoint whose config changes those interfaces.
- For endoluminal navigation, provide a local GR00T N1.7 catheter SFT checkpoint and a patient-twin manifest; see `docs/workflows/endoluminal-robotics.md`.

## Instructions

1. Resolve the checkout, confirm setup is complete, and select training, evaluation, or export from the request. Evaluation/export with an existing checkpoint skips training; never start a new training run to satisfy those requests.
2. For a maintained profile, proceed directly to profile and contract checks. Only a request to author a new RL-backed workflow takes the authoring branch below; return to these checks after adding its profile.
3. Confirm the scene, observations, actions, rewards, resets, termination, trainer, and runtime policy contracts, then dry-run training or evaluation with its exact checkpoint and options. Export uses profile/contract checks and has no dry-run mode.
4. For training, preflight the selected trainer runtime and train in the foreground. For evaluation/export, go directly to the matching commands below using the supplied checkpoint or run bundle.
5. Evaluate before export and validate the result as a policy under Arena's policy runner when those stages are in scope. Report any required validation that could not be completed.

## Locate the checkout

Check an existing checkout's origin and working-tree changes before executing its scripts. Honor any requested revision and preserve local changes.

```bash
ROOT="${I4H_WORKFLOWS:-$(git rev-parse --show-toplevel 2>/dev/null)}"
if [ -z "${I4H_WORKFLOWS:-}" ] && [ ! -d "$ROOT/arena/i4h_arena/scenes/manifest" ]; then
  I4H_REPO_DIR_NAME="${I4H_WORKFLOWS_REPO_URL:-https://github.com/isaac-for-healthcare/i4h-workflows}"
  I4H_REPO_DIR_NAME="${I4H_REPO_DIR_NAME%/}"
  I4H_REPO_DIR_NAME="${I4H_REPO_DIR_NAME##*/}"
  I4H_REPO_DIR_NAME="${I4H_REPO_DIR_NAME##*:}"
  ROOT="$HOME/${I4H_REPO_DIR_NAME%.git}"
fi
[ -d "$ROOT/arena/i4h_arena/scenes/manifest" ] || { echo "No i4h-workflows checkout at $ROOT: run i4h-workflow-setup first" >&2; exit 2; }
[ -x "$ROOT/setup.sh" ] || { echo "Incomplete workflow checkout: $ROOT" >&2; exit 2; }
export I4H_WORKFLOWS="$ROOT"
cd "$ROOT" || exit 2
```

Honor an explicit `I4H_WORKFLOWS`; never fall back if it is invalid. Otherwise try the current git root, then the URL-derived directory under `$HOME`. Missing checkout: use `i4h-workflow-setup`; this skill does not clone or install.

## Resolve the profile and contracts

```bash
./train.sh rl list
./train.sh rl show <workflow>
```

Read the profile under `./rl/profiles/`, its declarative trainer config under `./rl/config/`, the scene manifest `arena/i4h_arena/scenes/manifest/<scene>.yaml` and implementation under `arena/i4h_arena/scenes/`, the objective config under `arena/i4h_arena/envcfg/`, the embodiment manifest under `arena/i4h_arena/embodiments/manifest/`, the adapter under `./rl/i4h_rl/adapters/`, and, for a foundation-policy profile, the task manifest under `tasks/<stack>/i4h_tasks/<stack>/manifest/` before a long run.

Select the maintained path from the profile:

| Workflow | Trainer | Starting artifact | Training observations/actions | Export and validation |
| --- | --- | --- | --- | --- |
| `ultrasound_probe_reach` | RSL-RL PPO | None; train from scratch | 34-D joint/probe/target state → 6-D relative EE pose | Native `model_<N>.pt` with `params/agent.yaml` → Arena's `rsl_rl` policy in `UltrasoundProbeReach` with `--rl_observations`; optional TorchScript `policy.pt` export for deployment |
| `assemble_trocar` | RLinf PPO actor/critic | Local GR00T N1.5 Trocar SFT/compatible RL checkpoint | Three cameras + 28 arm/hand joints → 28 policy actions padded to the 43-D scene action | Native RLinf run bundle → GR00T export → `i4h_tasks.gr00t_n15.serve assemble_trocar --model-path` → `Gr00tN15RemotePolicy` in `G1Trocar` |
| `endoluminal_navigation`, `endoluminal_navigation_arm` | RLinf PPO actor/critic in the GR00T N1.7 runtime | Local GR00T N1.7 catheter SFT checkpoint plus `--patient-twin` | Fluoroscopy + 9 of the 15 state values → 4 velocity channels | Native RLinf run bundle → GR00T export → `i4h_tasks.gr00t_n17.serve catheter_navigation --model-path` → `Gr00tN17RemotePolicy --embodiment catheter` with `--presets newton` and `--patient_twin` |
| `liver_reach_retract` | RSL-RL PPO (`MinimalLiverPPO` for the example) | BC actor from reference demonstrations | 57 liver features → 1 mm xyz step + grip | `./train.sh rl export` → `./run.sh liver_reach_retract --policy --checkpoint <export dir>` |

For `ultrasound_probe_reach`, require the target to be sampled from verified upper-torso surface points, the table and phantom to remain fixed, success to require both position and orientation tolerance for consecutive steps, and the validation run to select the same flat observations as training (`--rl_observations`).

For `assemble_trocar`, require Unitree G1 with Dex3 hands, `front` and both wrist cameras, the current 87-value body state (29 positions + 29 velocities + 29 torques), 14 Dex3 joint positions, the 28-D GR00T arm/hand mapping, the 15-value body-action prefix, and the maintained `g1_trocar` reward/termination contract. Do not copy another Trocar environment into the training tree.

For `liver_reach_retract`, follow `docs/workflows/liver_rl_minimal.md` and run `python3 scripts/liver_rl_minimal.py --headless`. Use the public physics checkout pinned in `third_party/setup.sh`. The driver uses fixed LR `1e-5`, frozen BC-reference weight `0.1`, and 20 separate development starts to select a checkpoint before held-out evaluation. Resume verifies stage commands/output hashes and preserves the original BC reference. Report BC/PPO counts separately. Plain `./train.sh rl liver_reach_retract` retains `GuardedPPO` and requires qualification artifacts.

For the endoluminal profiles, follow the IL-to-RL sequence, reward, monitoring, and checkpoint-validation guidance in `docs/workflows/endoluminal-robotics.md`. One `--patient-twin` applies per run; the defaults place the model on GPU 0 and the simulator on GPU 1, and `I4H_RL_SIM_GPU=0` shares one GPU.

## Author a new RL-backed workflow

When the workflow has no profile under `./rl/profiles/`, follow `references/author-rl-workflow.md`: the scene first, then the profile, trainer config, and optional adapter, then the contract checks before any launch.

## Dry-run

RSL-RL from scratch:

```bash
./train.sh rl ultrasound_probe_reach \
  --num-envs 128 \
  --epochs 400 \
  --dry-run
```

RLinf foundation-policy post-training:

```bash
./train.sh rl assemble_trocar \
  --model-path /absolute/path/to/gr00t-sft-checkpoint \
  --num-envs 64 \
  --epochs 1000 \
  --dry-run
```

These examples are training dry-runs. For evaluation use `--eval --checkpoint <path> --dry-run`; export rejects `--dry-run`, so check the profile with `show` and inspect the checkpoint and output destination before using the export command below. Inspect the resolved scene, trainer, task IDs, observation/action dimensions, environment count, iteration/epoch count, config path, starting model when required, and explicit overrides. Keep user-requested resource values exact.

## Preflight and train

The lightweight `rl` uv project owns profile resolution and command orchestration. Its trainer configs are YAML and do not import Isaac Lab. RSL-RL backend integration runs in the Arena environment because its trainer and simulator dependencies are compatible. Set its runtime explicitly only when the prepared Arena environment is not appropriate:

```bash
export I4H_RL_PYTHON=/absolute/path/to/arena-rsl-runtime-python
```

Train the compact RSL-RL example:

```bash
./train.sh rl ultrasound_probe_reach \
  --num-envs 128 \
  --epochs 400
```

Resolve `TRAIN_RUN` from the `run dir:` path printed by the training command. Do not guess or select a run by recency. A completed run copies its last checkpoint to `model_final.pt` and records every `model_<N>.pt` in `run.json` under `checkpoints`; each lives in a timestamped Isaac Lab log directory beside `params/agent.yaml`.

RLinf profiles run two isolated processes on one host because GR00T/RLinf and the current Isaac Sim/Arena runtime need different Python environments. The model controller defaults to the profile's `model_runtime` (`tasks/gr00t_n15/.venv/bin/python` for Trocar, `tasks/gr00t_n17/.venv/bin/python` for the endoluminal profiles) on physical GPU 0, the simulator defaults to `arena/.venv/bin/python` on physical GPU 1, and observations/actions cross a local Unix-socket data bridge. Override those runtimes when needed:

```bash
export I4H_RL_PYTHON=/absolute/path/to/gr00t-rlinf-python
export I4H_RL_SIM_PYTHON=/absolute/path/to/isaac-sim-arena-python
```

Train the GR00T/RLinf Trocar profile only with a compatible local starting checkpoint, the pinned RLinf checkout, and two visible GPUs:

```bash
./train.sh rl assemble_trocar \
  --model-path /absolute/path/to/gr00t-sft-checkpoint \
  --num-envs 64 \
  --epochs 1000
```

Keep training in the foreground. Preserve the run directory and exact command on failure. Do not silently lower environment counts or epochs. The current RSL-RL launcher does not expose resume or distributed multi-GPU training; a second GPU is not used automatically. RLinf's two GPUs isolate the model and simulator processes rather than distributing one trainer across both GPUs.

## Evaluate, export, and hand off

For an evaluation/export-only request, set `TRAIN_RUN` or the checkpoint argument from the user-supplied artifact; the timestamped paths below are examples, not instructions to pick the newest run. Evaluate the RSL-RL checkpoint over independent randomized episodes:

```bash
TRAIN_RUN="$PWD/runs/ultrasound_probe_reach/YYYYMMDD_HHMMSS"

./train.sh rl ultrasound_probe_reach \
  --eval \
  --checkpoint "$TRAIN_RUN/model_final.pt" \
  --episodes 20
```

Validate the checkpoint as a policy in the environment with `./run.sh`, whose policy mode runs Arena's `rsl_rl` policy on the training observations under Arena's policy runner. That policy reads `params/agent.yaml` beside a native `model_<N>.pt`; `run.sh` runs the training run directory, its `model_final.pt`, or `exported/policy.pt` as the last checkpoint in `run.json`, prints which one, and rejects a checkpoint without `params/agent.yaml` before launch:

```bash
EVAL_RUN="$PWD/runs/ultrasound_probe_reach/$(date +%Y%m%d_%H%M%S)"
./run.sh ultrasound_probe_reach --policy --checkpoint "$TRAIN_RUN" --episodes 20 --run-dir "$EVAL_RUN"
```

Read each episode's `success` from `$EVAL_RUN/outputs/<time>/episode_results_rank0.jsonl`. When an export is requested, write a TorchScript actor for deployment:

```bash
./train.sh rl export ultrasound_probe_reach \
  --checkpoint "$TRAIN_RUN/model_final.pt" \
  --output-dir "$TRAIN_RUN/exported"
```

Export writes `policy.pt`, `policy.json`, and a one-episode `evaluation.json`. No i4h runtime loads `policy.pt`; validation uses the native checkpoint above.

Successful RLinf training writes `checkpoint.json` in the run directory. It points to the native FSDP checkpoint and records the starting GR00T model, so evaluation accepts the run bundle directly without repeating `--model-path`. A successful evaluation must write `evaluation.json` with non-empty TensorBoard metrics and at least one trajectory; `--episodes` does not control RLinf's evaluation volume. Export also discovers the resolved RLinf training config stored in that run bundle:

```bash
TRAIN_RUN="$PWD/runs/assemble_trocar/YYYYMMDD_HHMMSS"

./train.sh rl assemble_trocar \
  --eval \
  --checkpoint "$TRAIN_RUN" \
  --video

./train.sh rl export assemble_trocar \
  --checkpoint "$TRAIN_RUN" \
  --output-dir "$TRAIN_RUN/exported"
```

Hand `$TRAIN_RUN/exported` to `i4h-workflow-validate`, or validate it here with `./run.sh assemble_trocar --policy --checkpoint "$TRAIN_RUN/exported" --episodes <N>`, which serves it with `i4h_tasks.gr00t_n15.serve assemble_trocar`, rolls out `Gr00tN15RemotePolicy` in `G1Trocar` (`g1_trocar`) once the server listens, and stops the server. The endoluminal export runs with `./run.sh endoluminal_navigation_arm --mode policy_n17 --checkpoint <export> --patient-twin <twin>`, as in `docs/workflows/endoluminal-robotics.md`.

Across RLinf profiles, optional training and periodic evaluation recordings warn on encoder or writer-close failures. Standalone evaluation requires a decodable video when requested with `--video` or effective `env.eval.video_cfg.save_video=true`; video failures return nonzero with a video diagnostic. `--set` uses Hydra 1.3.2 in both dry-run preflight and launch, including `+` additions and `++` forced overrides.

Treat the native trainer checkpoint as the training result and evaluate it before export. The GR00T inference export is runtime packaging for the served policy, not a substitute for checkpoint evaluation. Require exit status 0, requested evaluation episodes when the trainer exposes them, non-empty metrics, expected checkpoint/export artifacts, and per-episode success under Arena's policy runner. Never claim success from loss curves or training exit alone.

## Troubleshooting

Report the first missing runtime dependency, checkpoint path, registration failure, observation/action mismatch, non-finite loss, CUDA memory error, distributed/Ray/FSDP error, environment construction failure, or missing success artifact. Preserve the failed run directory and exact command. Retry once with the same configuration only after a diagnosed transient or missing-dependency failure has been resolved within the task. If it persists, or the failure is a contract mismatch, non-finite loss, or resource exhaustion, stop and report the blocker and preserved artifacts. Do not change the scene objective or resource settings without user direction.
Stop a foreground trainer with Ctrl+C and a background one with `./stop.sh rl-<workflow>`, and a policy server by the PID you started it with. Ctrl+Z suspends only `train.sh`'s tracker, not the trainer, which runs in its own session.

## Limitations

`./train.sh rl list` lists maintained profiles; use the liver driver for the unqualified example. RSL-RL resume, RSL-RL evaluation video, and distributed multi-GPU launch are not yet exposed. Trocar requires two visible local GPUs, and the Unix-socket simulator bridge is single-host; a distributed simulator/controller deployment is not exposed. This skill does not perform supervised LeRobot fine-tuning or make unsupported workflows trainable.

## Examples

- `Train the ultrasound probe reach policy with PPO and evaluate 20 episodes.` → dry-run the RSL-RL profile, train from scratch, evaluate randomized episodes, and validate the checkpoint with Arena's `rsl_rl` policy.
- `RL post-train the Trocar policy from my local GR00T checkpoint.` → dry-run the RLinf profile, verify the G1/camera/action mapping, train, export a loadable GR00T checkpoint, and validate it behind its server.

## Completion gate

Before the final reply, check it against every item below: give each one, or say why it does not apply.

Report the workflow and scene, trainer/profile/config, starting checkpoint when applicable, observation/action/reward/reset/termination contract, requested and completed resources, run directory, evaluation metrics, checkpoint and export artifacts, exact policy-runner validation command and success rate, exit status, and any remaining runtime or hardware limitation.
