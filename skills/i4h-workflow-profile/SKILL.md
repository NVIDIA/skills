---
name: i4h-workflow-profile
description: Profile a workflow with Nsight Systems and apply a measured step-time optimization. Use for slow steps or nsys reports; do not use for rollout success or policy accuracy.
compatibility: Needs an existing i4h-workflows checkout and does not clone one; i4h-workflow-setup does. Runs ./run.sh under Nsight Systems (nsys) on an NVIDIA GPU and scripts/nsys_step_table.py, then edits scene or policy code only for a measured optimization.
license: Apache-2.0
metadata:
  author: "Isaac for Healthcare Team <isaac-for-healthcare-support@nvidia.com>"
  version: "0.8.0"
  tags:
    - isaac-for-healthcare
    - i4h
    - simulation
    - profiling
    - nsight
---

# Profile and Optimize a Workflow

## Purpose

Capture a Nsight Systems report of a workflow's steady-state steps, attribute per-step time to the phase that owns it, and, when asked to optimize, change the owning code and prove the change with a second capture and an unchanged rollout outcome.

The core command, run only after the steps below resolve its inputs:

```bash
nsys profile --output "$RUN_DIR/profile" --trace=cuda,nvtx \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  ./run.sh <workflow> --<mode> --episodes 1 --run-dir "$RUN_DIR" --nsys-range
```

## Instructions

1. Resolve the base checkout. When the user supplies an existing `.nsys-rep`, skip to step 3 and do not launch the simulator.
2. Resolve the workflow and a live run mode, and capture a baseline report of warm steps only.
3. Summarize per-phase cost and classify each heavy phase.
4. Map the dominant phase to its owning code. Stop here, after reporting, unless the user asked for an optimization.
5. Propose the smallest change that targets the dominant phase. After the user accepts it, apply it, re-capture with the same workload settings in a fresh run directory, and compare.
6. Confirm the rollout outcome is unchanged with `i4h-workflow-validate`.

## Analyze an existing report

For a report the user supplies, set `RUN_DIR` to its directory and run the exports in [references/nsys-analysis.md](references/nsys-analysis.md) against it, writing them to a new `nsys/` directory beside it. Answer from the exported CSVs, then map phases to owners.

Read `profile.json` beside the report for the workflow, mode and requested `warmup_steps`; the launcher writes it for `--nsys-range` even without `--record`. For older reports, use accompanying console logs or a supplied capture command when available; mark missing facts as unknown and do not infer them from the report directory name. Requested warmup alone does not prove that the capture opened. Do not start a run, a comparison capture, or a rollout check unless the user then asks for an optimization.

## Resolve live support

Use an existing checkout; when none is found, stop and use `i4h-workflow-setup`. Honor requested revisions and preserve local changes.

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
[ -d "$ROOT/arena/i4h_arena/scenes/manifest" ] && [ -x "$ROOT/run.sh" ] || { echo "Incomplete workflow checkout: $ROOT" >&2; exit 2; }
export I4H_WORKFLOWS="$ROOT"
cd "$ROOT" || exit 2
git remote get-url origin || exit 2
git status --short || exit 2
./run.sh list
```

Check that the reported origin is the intended source and review local changes before executing repository scripts. Choose only a workflow and mode shown by `./run.sh list`. In the commands below, `--<mode>` stands for that mode's flag: `--rule-based` or `--policy`, or `--mode <name>` for any other declared mode. Require `./run.sh --help` to list `--nsys-range`; if it does not, this checkout predates the capture range, so stop and report that rather than profiling the whole run. Require `nsys` on `PATH` and record `nsys --version`.

## Capture a baseline

Keep the profiled `run.sh` as this agent's foreground tool call, as in `i4h-workflow-validate`. Fix every input that changes per-step cost and reuse it unchanged for the comparison capture: workflow, mode, checkpoint, device, `--headless` or visible, episode count, step cap, and warmup. Use a fresh `RUN_DIR` for every capture, including retries; update both `--run-dir` and `nsys --output` to that directory. The launcher refuses an existing `profile.json` to preserve the earlier capture's metadata. A visible viewport renders every step, so never compare a visible capture with a headless one.

`--nsys-range` runs IsaacLab-Arena's policy runner through `i4h_arena.profiling`, which opens the capture with `cudaProfilerStart` after `--nsys-warmup` completed steps, counted across episodes, and closes it when the rollout ends. It applies to every mode the policy runner runs; teleop and replay run Isaac Lab's `record_demos.py` and `replay_demos.py`, and `run.sh` rejects the flag for them. Bound the capture with the episode count and, if needed, a lower `--episode-steps`. Choose the run directory first so the report lands beside the launcher's logs:

```bash
RUN_DIR="$PWD/runs/<workflow>/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_DIR"
nsys profile --output "$RUN_DIR/profile" --force-overwrite=true \
  --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  ./run.sh <workflow> --<mode> --episodes 1 \
  --run-dir "$RUN_DIR" --nsys-range --nsys-warmup=20
```

The default warmup is 20 steps. Raise it when the first policy requests or the first sensor renders are still slow after that. Use the `--nsys-warmup=N` form so the value stays attached to the flag. Require `$RUN_DIR/profile.nsys-rep` and the `[i4h] nsys capture range opened` and `[i4h] nsys capture range closed` lines in the run's output. `--capture-range-end=stop` keeps the run alive after the capture closes; without it nsys stops the application at `cudaProfilerStop`, before Arena writes its evaluation report. Add `osrt` to `--trace` only when a CPU-bound phase needs OS-runtime evidence, because it enlarges the report.

## Summarize

Run the exports in [references/nsys-analysis.md](references/nsys-analysis.md), then print the per-step table:

```bash
python3 "$I4H_WORKFLOWS/scripts/nsys_step_table.py" "$RUN_DIR"
```

It divides each phase's `Total Time (ns)` by the `:env.step` instance count, the number of captured steps (so `record`, several instances per step, comes out per step), subtracts `record` from `env.step`, adds GPU-projected time, and writes `nsys/step_table.json`. It exits 3 with an `insufficient capture` line below 20 steps: recapture as Troubleshooting says. Quote its table, not a division of your own. Then read the exports in this order:

1. `nvtx_pushpop_sum`: wall time per phase, as the table gives it per step, with nested ranges such as a sensor's under `other ranges`; treat the largest phase as the target.
2. `nvtx_gpu_proj_sum`: GPU time each range launched. Range time far above projected GPU time means that phase is CPU-bound or waiting.
3. `cuda_gpu_kern_sum`, `cuda_gpu_mem_time_sum`, `cuda_gpu_mem_size_sum`: which kernels and copies the GPU time goes to.
4. `cuda_api_sum` and the `nsys analyze` rules: synchronizing calls and GPU idle gaps.
5. The per-process query: how GPU time splits between the simulator and any backend process.

Report the script's per-step table with a classification added to each phase, and its captured step count. Quote numbers from it and the CSVs; do not estimate them from the timeline.

## Map phases to owners

| NVTX range | Covers | Owning code |
|---|---|---|
| `tick` | the policy's `get_action`, including inference and any remote policy round trip | the `--policy_type` printed by `./run.sh show`: a policy under `arena/i4h_arena/policies/`, or the stack under `tasks/<stack>/` that serves it |
| `env.step` | physics sub-steps, sensor updates such as fluoroscopy, the renders between them, and the recorder | the Scene under `arena/i4h_arena/scenes/`, its manifest and config under `arena/i4h_arena/envcfg/`, and sensors under `arena/i4h_arena/sensors/` |
| `record` | Isaac Lab's recorder hooks inside `env.step` and its resets, including reading camera frames back to the host and exporting HDF5 episodes | the recorder terms the environment declares, under `arena/i4h_arena/environments.py`, `arena/i4h_arena/envcfg/` and `arena/i4h_arena/medical/` |

Time between ranges inside a step belongs to IsaacLab-Arena's rollout loop: policy resets, the progress bar, and episode counting. Find it as step-to-step time not covered by `tick` and `env.step`; it is not code this repository owns.

`nsys` wraps the whole launcher, so a remote policy backend started by `run.sh` is inside the capture as its own process. Its GPU work appears in the per-process query, not under the simulator's ranges, and the simulator's wait for it appears as CPU time inside `tick`. Attribute that to the backend and its `server.log`.

Ranges from Kit or other libraries can appear beside these. Name them, but optimize only code this repository owns.

## Optimize

Do this and the verification below only when the user asked for an optimization. Propose one change per iteration, aimed at the dominant phase, with the expected effect stated in milliseconds per step. Get the user's acceptance before editing. Common findings and their usual fixes are listed in the reference.

These changes alter what the workflow means, not only how fast it runs. Treat them as out of scope unless the user explicitly asks, and never apply them silently:

- Raising the Scene manifest's step cap, or changing a success rule.
- Changing the physics time step, decimation, solver iterations, or a camera resolution, rate, or observation that a trained policy consumes.
- Dropping recorded fields or cameras from the HDF5 contract in `common/i4h_common/episode.py`.

Follow the repository change discipline: a Task reads `ctx.scene` and writes `ctx.act` and never calls `env.step`, and policy packages stay out of arena. Add or update CPU tests for any changed Task or graph behavior. When a phase needs finer attribution, wrap the suspect call in a `phase(...)` range from `i4h_arena.profiling` while investigating, and keep it only behind a disabled-by-default switch.

## Verify

Re-capture in a fresh `RUN_DIR`, changing only the output paths (`--run-dir` and `nsys --output`) while keeping the workload settings unchanged. Preserve both captures and their `profile.json` files, and export each capture's analysis into its own `nsys/` directory. Compare per-step phase costs with `python3 "$I4H_WORKFLOWS/scripts/nsys_step_table.py" <baseline-run-dir> --compare <new-run-dir>`, which covers the other ranges, such as a sensor's sub-phase, by name. Report a change as an improvement only when the target phase drops by more than its run-to-run spread. If the result is unclear, take one more capture of each version, each in a new run directory.

Then run the same workload without `nsys`, `--nsys-range` or `--nsys-warmup`, using another fresh run directory, through `i4h-workflow-validate`, and require the same episode success as before the change. For a Scene or sensor change, also perform the visible simulator check that the repository requires.

## Troubleshooting

- **Empty report:** the run ended before warmup did. Lower `--nsys-warmup` or raise `--episodes`.
- **Few captured steps:** `nvtx_pushpop_sum` shows fewer than about 20 `:env.step` instances, so the episode ended soon after warmup. Raise `--episodes` or lower `--nsys-warmup` and capture again.
- **`--nsys-range needs a CUDA device`:** the simulator has no CUDA device; select one with `--device`.
- **`--nsys-range captures Arena's policy runner`:** teleop and replay cannot be captured; profile a policy or rule-based mode.
- **The whole run is captured:** `--capture-range=cudaProfilerApi` is missing from the `nsys` command.
- **`KeyboardInterrupt` in `cudaProfilerStop`, no `capture range closed` line or no evaluation report:** `--capture-range-end=stop` is missing, so nsys stopped the application when the capture closed.
- **A report too large to open:** lower the episode count or `--episode-steps` instead of dropping traces.

## Prerequisites

Require Nsight Systems 2024.5 or newer with `nsys` on `PATH`, a checkout whose `run.sh` lists `--nsys-range`, synced simulator assets, a CUDA device, and any backend or checkpoint the selected run mode declares.

## Limitations

The capture covers processes `run.sh` starts. A backend reached through `--policy-endpoint` runs elsewhere and appears only as wait time inside `tick`. Data conversion and training are out of scope.

## Examples

- `Profile scissor_pick_and_place in rule-based mode and tell me where the step time goes.` → capture warm steps, then report the per-phase table and its classification.
- `Endoluminal navigation is slow; optimize it.` → capture, find the dominant phase, propose one owned change, re-capture, compare, and confirm the rollout with `i4h-workflow-validate`.
- `Why is the GPU idle so much in runs/assemble_trocar/<stamp>/profile.nsys-rep?` → export and analyze the supplied report without launching a run.

## Completion gate

Before the final reply, check it against every item below: give each one, or say why it does not apply.

For every request, report the workflow, mode, device, headless or visible, `nsys` version, warmup, captured step count, report path, the per-phase table, and any phase left unexplained; mark facts an existing report does not record as unknown. For an optimization, also report both capture paths, the before-and-after per-phase table, the change made with its owning file, the measured improvement in milliseconds per step, and the validation outcome.
