---
name: i4h-lerobot-viz
description: Serve and visually inspect a converted LeRobot dataset in the browser. Use for videos and state/action timelines; do not use for raw HDF5 recordings or incomplete conversion output.
compatibility: Needs an existing i4h-workflows checkout and does not clone one; i4h-workflow-setup does. Runs tools/dataset/scripts/viz.sh, which serves a local browser viewer for a converted LeRobot dataset.
license: Apache-2.0
metadata:
  author: "Isaac for Healthcare Team <isaac-for-healthcare-support@nvidia.com>"
  version: "0.8.0"
  verification-request: "2026-09-15"
  tags:
    - isaac-for-healthcare
    - i4h
    - dataset
    - lerobot
    - visualization
---

# Visualize a LeRobot Dataset

## Purpose

Serve one completed local dataset and verify its episode videos and timelines in a browser.

The core command, run only after the steps below resolve its inputs:

```bash
tools/dataset/scripts/viz.sh "$DATASET_DIR" --state-dir "$STATE_DIR"
```

## Instructions

1. Resolve the base checkout and one completed LeRobot dataset.
2. Launch its managed local server.
3. Open the printed URL.
4. Inspect videos, timelines, episode count, and cleanup state.

## Resolve the dataset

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
find runs "${HF_LEROBOT_HOME:-$HOME/.cache/huggingface/lerobot}" \
  -name info.json -path '*/meta/*' -printf '%T@ %h\n' 2>/dev/null \
  | sort -nr | head | sed 's#/meta$##'
```

Honor an explicit `I4H_WORKFLOWS`; never fall back if it is invalid. Otherwise try the current git root, then the URL-derived directory under `$HOME`. Missing checkout: use `i4h-workflow-setup`; this skill does not clone or install.

Use the explicit/current-chain converted directory. Otherwise select the newest candidate and state the choice. Require `<dataset>/meta/info.json`; route raw HDF5 to `i4h-workflow-dataset-convert`.

## Serve

Pass an absolute local path:

```bash
DATASET_DIR=/absolute/path/to/lerobot/dataset
STATE_DIR=/absolute/path/to/run/viz-state
tools/dataset/scripts/viz.sh "$DATASET_DIR" --state-dir "$STATE_DIR"
```

The script selects a free local port in 9090-9099 (`--port N` chooses one), serves only the listed episodes with `--episodes "0 2 5"`, waits for HTTP readiness, and prints the URL, PID, state files, log, and exact stop command. Keep it running only while the user wants access. Stop it with that printed `viz.sh --stop --port <port> --state-dir <dir>` command, which stops the recorded PID and refuses to kill one that is no longer that port's visualizer; never stop it by process or tool name. `--track NAME` also records the server for `./stop.sh NAME` and `./stop.sh all`, as the e2e driver does with the workflow's name.

The reported repo id comes from `meta/info.json` `repo_id` when the converter recorded one, otherwise from the path. The dataset directory is served with `--root` (shown as `root:`), and no `<parent>/local/<name>` symlink is created. `viz.sh <dir> --dry-run` prints the resolved repo id, root and command without starting a server.

## Verify visually

Open the printed URL. Confirm:

- the requested episode list loads
- every expected camera video renders
- state and action timelines render with plausible dimensions and motion
- episode count and task text match `meta/info.json`
- no blank page, missing video, or wrong dataset is being served

Reuse a live server only when its target dataset matches. Otherwise stop it using its printed state directory and port, then start the requested dataset.

## Troubleshooting

If startup or the page fails, inspect `meta/info.json`, videos, the printed server log, and port ownership before restarting.

## Prerequisites

Require `tools/dataset/.venv` from `./setup.sh` and a completed LeRobot dataset with `meta/info.json`.

## Limitations

The visualizer does not accept raw HDF5 recordings or repair incomplete metadata/videos.

## Examples

- `Open the latest converted LeRobot dataset for inspection.` → choose the newest verified dataset, serve it, and report the observed videos/timelines plus cleanup command.

## Completion gate

Before the final reply, check it against every item below: give each one, or say why it does not apply.

Report dataset path, repo id, local URL, episode/camera/timeline observations, PID/state directory, and exact cleanup command.
