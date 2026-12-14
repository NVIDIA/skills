---
name: i4h-workflow-dataset-annotate
description: Grade or filter Isaac Lab HDF5 episodes of i4h workflows with an OpenAI-compatible vision model. Use for visual success labels; do not use for replay, policy evaluation, or recordings without frames.
compatibility: Needs an existing i4h-workflows checkout and does not clone one; i4h-workflow-setup does. Runs the tools/annotator CLI with uv against a caller-provided OpenAI-compatible vision endpoint, or starts the local vLLM server with tools/annotator/scripts/vllm.sh; writes labels only with --write.
license: Apache-2.0
metadata:
  author: "Isaac for Healthcare Team <isaac-for-healthcare-support@nvidia.com>"
  version: "0.8.0"
  verification-request: "2026-09-15"
  tags:
    - isaac-for-healthcare
    - i4h
    - dataset
    - annotation
    - vlm
---

# Annotate Workflow Recordings

## Purpose

Grade sampled camera frames of recorded episodes against a natural-language success criterion with `tools/annotator`, keeping VLM labels separate from simulator success.

The core command, run only after the steps below resolve its inputs:

```bash
# Grade each episode's camera frames with the OpenAI-compatible vision model
uv run --project tools/annotator i4h-annotator --task "<success criterion>" "${VLM_ARGS[@]}" \
  offline /absolute/path/to/recording.hdf5 --write
```

## Instructions

1. Locate the checkout (or use `i4h-workflow-setup` first) and select one HDF5 and one criterion.
2. Test camera sampling and the vision endpoint.
3. Run grading and optional filtering on every selected episode.
4. Compare verdict and output counts.

## Resolve input and criterion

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
export I4H_WORKFLOWS="$ROOT"
cd "$ROOT" || exit 2
find runs -name '*.hdf5' -type f -printf '%T@ %p\n' | sort -nr | head
```

Honor an explicit `I4H_WORKFLOWS`; never fall back if it is invalid. Otherwise try the current git root, then the URL-derived directory under `$HOME`. Missing checkout: use `i4h-workflow-setup`; this skill does not clone or install.

Use the explicit or current-chain HDF5. "All recorded episodes" means every episode in that selected file, not every historical run. Inspect it with `uv run --project tools/dataset i4h-dataset inspect <file>`, which lists each demo's cameras (`obs/<camera>` frames). Identify its scene from the conversation or the run directory; `record_demos.py` recordings also name it as `env_name` in the `data` group's `env_args` attribute.

Use the user's explicit success criterion when supplied. Otherwise read the scene manifest `arena/i4h_arena/scenes/manifest/<scene>.yaml`: its `annotate:` block, when present, gives the `criterion`, `cameras`, `judge`, `frames`, `state`, and `min_fraction` for every recording of that scene, and `scripts/e2e/run.sh` passes exactly those.

Pass `--scene <scene or workflow>` in place of `--task` to grade with that block; any grading flag given as well overrides its field. `./run.sh show <workflow>` prints the block and the command. Without an `annotate:` block, use the `prompt` (or `summary`) of the workflow's policy task manifest, `tasks/<stack>/i4h_tasks/<stack>/manifest/<task>.yaml` (usually named after the workflow), as `scripts/e2e/run.sh` does, or the visible success condition on the workflow's `docs/workflows/<specialty>.md` page. Phrase placement success as the object reaching and remaining at its target, not as the robot continuing to hold it.

Choose `--judge terminal` (the default) when success is a state the final frames show, such as an object in a tray. Choose `--judge trajectory` when success is a motion, such as a probe sweep, whose end looks much like its start. Repeat `--camera`, or pass a comma-separated list, when no single camera shows the task; without it the annotator grades only the first camera by name.

When success needs a state to last, such as a probe on a phantom for most of a scan, pass it as `--state`: the annotator asks a yes/no question about it at `--state-samples` evenly spaced instants from the first frame to the last (default 8, at least 4) and fails an episode where it holds at fewer than `--min-fraction` of them (default 0.5) before asking the whole-attempt question.

## Resolve the endpoint

Use a caller-provided OpenAI-compatible vision endpoint/model first. Local Agent exposes that configuration as `I4H_AGENT_VL_BASE_URL`, `I4H_AGENT_VL_MODEL`, and `I4H_AGENT_VL_API_KEY_FILE`: under the Local Agent the key is only in that file, which is passed as `--api-key-file`. Elsewhere the key comes from `I4H_AGENT_VL_API_KEY` or `I4H_AGENT_API_KEY`. Map those generic agent variables to the annotator without printing the credential:

```bash
VLM_ARGS=()
if [ -n "${I4H_AGENT_VL_BASE_URL:-}" ] && [ -n "${I4H_AGENT_VL_MODEL:-}" ]; then
  I4H_VLM_URL="${I4H_AGENT_VL_BASE_URL%/}"
  case "$I4H_VLM_URL" in */v1) ;; *) I4H_VLM_URL="$I4H_VLM_URL/v1" ;; esac
  export I4H_VLM_URL
  VLM_ARGS=(--model "$I4H_AGENT_VL_MODEL")
  if [ -n "${I4H_AGENT_VL_API_KEY_FILE:-}" ]; then
    VLM_ARGS+=(--api-key-file "$I4H_AGENT_VL_API_KEY_FILE")   # Local Agent: pass the path, never the value
  else
    export OPENAI_API_KEY="${I4H_AGENT_VL_API_KEY:-${I4H_AGENT_API_KEY:-EMPTY}}"
  fi
fi
```

`EMPTY` is only the placeholder key that keyless endpoints accept. If the endpoint rejects it as unauthorized, stop and ask the user for the endpoint's key; do not retry with guessed values.

If no caller-provided endpoint/model is available, start the repository's local service:

```bash
tools/annotator/scripts/vllm.sh ensure
```

If it warns that a cache path is not writable, report the printed `sudo chown` command to the user; do not run sudo yourself.

Record whether this invocation started it. Do not hard-code a model name in the skill; use the CLI/service defaults unless the user supplies one.

## Dry-run sampling when needed

```bash
uv run --project tools/annotator i4h-annotator \
  --task "<success criterion>" \
  --dry-run \
  offline /absolute/path/to/recording.hdf5
```

Use this to verify cameras and sampled frames without transmitting images.

## Grade and filter

```bash
RUN_DIR="$(pwd)/runs/<workflow>/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_DIR"
uv run --project tools/annotator i4h-annotator \
  --task "<success criterion>" \
  "${VLM_ARGS[@]}" \
  offline /absolute/path/to/recording.hdf5 \
  --write
```

For a scene with an `annotate:` block, replace `--task "<success criterion>"` with `--scene <scene>`.

Global options go before `offline`: add `--base-url`, `--model`, `--camera`, `--judge`, `--frames`, `--state`, `--min-fraction`, or `--state-samples` only when selected. `offline` takes `--write`, `--filter`, and `--node`. `--write` stores `vlm_success` and `vlm_success_reason` on each demo, and `vlm_success_state_fraction` with `--state`. Add `--filter "$RUN_DIR/filtered.hdf5"` only when filtering was requested; a summarize-only prompt must grade all episodes without requiring at least one success. `--node` grades one node's frames and works only for recordings that carry per-node `segments`, which only the earlier `run.sh` launcher wrote; Isaac Lab recordings have none. Keep credentials in environment variables or key files; never print or cat them.

Stop the local VLM only if this invocation started it:

```bash
tools/annotator/scripts/vllm.sh stop
```

## Verify

Inspect the annotator summary. If filtering was requested, also inspect the filtered file:

```bash
uv run --project tools/dataset i4h-dataset inspect "$RUN_DIR/filtered.hdf5"
```

Require a verdict for every selected episode and reconcile pass/fail counts plus filtered counts when applicable. Episodes with identical sampled frames, such as `tools/mimic` variants of one source demo, receive one verdict; the summary line counts graded and reused verdicts separately, and `--write` records the episode it came from in `vlm_success_from` (`--filter` rewrites it to the renumbered name). The filtered file keeps the source's `format_version` and `env_args`, so it still replays and converts. Treat endpoint errors, absent cameras, partial writes, and unexplained zero-episode output as failure. An all-failure verdict set is a valid completed grading run for summarize-only prompts; it is not a valid filtered dataset.

The annotator warns about demos that predate `recording_version` 1 only in recordings from the earlier `run.sh` launcher, whose final frame may show the next episode; re-record those rather than grade their final frames. Isaac Lab's recorder writes an episode before resetting it.

## Troubleshooting

Check camera sampling before endpoint/authentication errors. Never accept partial writes or a filtered file with an unexplained zero count. When simulator-successful episodes all fail, dump the sampled frames from each camera before changing the criterion: a tiny or occluded subject calls for another `--camera`, and a motion task graded on its end state calls for `--judge trajectory`. When the reasons say the state held at k/N sampled instants, under the required fraction, check the `state` wording against those instants' frames, when the recordings reach the state (a slower approach leaves fewer instants), and `--min-fraction` before changing the criterion. A camera scene recorded without `--enable_cameras` has no frames to grade; endoluminal recordings keep `obs/fluoroscopy` either way.

## Prerequisites

Require a readable HDF5 recording with camera frames and, unless dry-running, a reachable OpenAI-compatible vision endpoint.

## Limitations

Visual grading cannot recover missing frames or prove simulator state that is not visible. The annotator grades recorded files only; it has no live mode.

## Examples

- `Run annotation on all recorded episodes and summarize.` → select the current HDF5, take the criterion from its scene's `annotate:` block or task prompt, grade every episode with `--write`, and report pass/fail counts.

## Completion gate

Before the final reply, check it against every item below: give each one, or say why it does not apply.

Report source HDF5, selected criterion and its origin, camera, judge, model, endpoint origin, graded and reused pass/fail counts, filtered path/count when requested, dry-run result if used, and local-service cleanup.
