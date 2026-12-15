---
name: i4h-workflow-setup
description: Clone i4h-workflows if missing and set up its component environments and third-party checkouts. Use for installation, missing environments, or third-party failures; not for rollouts.
compatibility: Uses an existing i4h-workflows checkout, or clones github.com/isaac-for-healthcare/i4h-workflows over the network when none is found; any other source needs the user's confirmation. Runs ./setup.sh, which installs the component environments with uv and clones the pinned third-party repositories, then the repository's CPU tests; checks git, uv, nvidia-smi, and disk space.
license: Apache-2.0
metadata:
  author: "Isaac for Healthcare Team <isaac-for-healthcare-support@nvidia.com>"
  version: "0.8.0"
  verification-request: "2026-09-15"
  tags:
    - isaac-for-healthcare
    - i4h
    - setup
    - dependencies
---

# i4h Workflow Setup

## Purpose

Prepare every component environment, then prove that the scenes and their IsaacLab-Arena environments are discoverable without launching Isaac Sim.

The core command, run only after the steps below resolve its inputs:

```bash
./setup.sh  # in the checkout the resolver below finds or clones
```

## Instructions

1. Resolve the base checkout.
2. Run every host preflight check.
3. Run default full setup.
4. Verify the component environments, scene discovery, and the CPU contract checks.

## Resolve the checkout

```bash
export I4H_WORKFLOWS_REPO_URL="${I4H_WORKFLOWS_REPO_URL:-https://github.com/isaac-for-healthcare/i4h-workflows}"
I4H_REPO_DIR_NAME="${I4H_WORKFLOWS_REPO_URL%/}"
I4H_REPO_DIR_NAME="${I4H_REPO_DIR_NAME##*/}"
I4H_REPO_DIR_NAME="${I4H_REPO_DIR_NAME##*:}"
I4H_REPO_DIR_NAME="${I4H_REPO_DIR_NAME%.git}"
[ -n "$I4H_REPO_DIR_NAME" ] || { echo "Cannot derive a checkout name from I4H_WORKFLOWS_REPO_URL" >&2; exit 2; }
ROOT="${I4H_WORKFLOWS:-$(git rev-parse --show-toplevel 2>/dev/null)}"
if [ ! -d "$ROOT/arena/i4h_arena/scenes/manifest" ]; then
  ROOT="${I4H_WORKFLOWS:-$HOME/$I4H_REPO_DIR_NAME}"
  [ -d "$ROOT/arena/i4h_arena/scenes/manifest" ] || {
    case "${I4H_WORKFLOWS_REPO_URL%/}" in
      https://github.com/isaac-for-healthcare/i4h-workflows|https://github.com/isaac-for-healthcare/i4h-workflows.git) ;;
      *) [ "${I4H_WORKFLOWS_REPO_URL_TRUSTED:-}" = "${I4H_WORKFLOWS_REPO_URL%/}" ] || { echo "Untrusted workflows source $I4H_WORKFLOWS_REPO_URL: ask the user to confirm it, then set I4H_WORKFLOWS_REPO_URL_TRUSTED to the same URL" >&2; exit 2; } ;;
    esac
    git clone "$I4H_WORKFLOWS_REPO_URL" "$ROOT" || exit 2
  }
fi
export I4H_WORKFLOWS="$ROOT"
cd "$ROOT"
```

Treat this resolver as part of the skill contract: a hosted copy may run outside the base repository, so never assume the current checkout contains the scene manifests in `arena/i4h_arena/scenes/manifest`. `I4H_WORKFLOWS_REPO_URL` selects the clone source. When `I4H_WORKFLOWS` is unset, derive the fallback directory from that URL; set `I4H_WORKFLOWS` only to reuse or choose a specific destination. Never replace an existing checkout. The resolver clones only the maintained URL: any other `I4H_WORKFLOWS_REPO_URL` stops it until the user has confirmed that source and `I4H_WORKFLOWS_REPO_URL_TRUSTED` is set to the same URL.

## Preflight

```bash
uname -srm
command -v uv
command -v git
nvidia-smi
df -h .
./setup.sh --help
```

Require supported Linux on `x86_64` or `aarch64`, `uv`, Git, network access for missing packages/assets, sufficient disk and model-cache space, and an NVIDIA driver compatible with the repository's Isaac Sim version. Read the exact current requirements from `./README.md`; do not rely on remembered version numbers. Require Docker only when the requested local VLM or Cosmos service needs it.

## Sync

Arena uses the public `i4h-physics-simulation` checkout at the revision pinned in `third_party/setup.sh`, including its neutral `i4h-host` package. Warp installs from the package index; no local patched wheel or fixed native-library hash is required. The upstream captured-HashGrid defect is tracked by [Warp #2426](https://github.com/NVIDIA/warp/issues/2426); its regression tests are opt-in in the physics checkout, not ordinary setup or CPU CI gates. Preserve failures when running those explicit diagnostics.

Arena installs its GR00T N1.6 client from a pinned Git source, so a fresh locked sync needs GitHub network access. Only the isolated N1.6 policy-service target needs the local GR00T checkout. Asset verification resolves the active numerical directory from `arena/pyproject.toml`; never substitute a historical checkout.

Run the default full setup:

```bash
./setup.sh
```

The explicit equivalent is:

```bash
./setup.sh all
```

Setup syncs every uv project, each with its own lock and `.venv`: the light projects `common` and `rl`; the policy stacks `tasks/gr00t_n15`, `tasks/gr00t_n16`, `tasks/gr00t_n17`, and `tasks/openpi_pi0`; the tools `tools/mimic`, `tools/dataset`, `tools/cosmos`, `tools/annotator`, and `tools/patient_twin`; and `arena`, the IsaacLab-Arena simulator environment. Set `I4H_SETUP_PROJECTS` to a space-separated subset only when the user asks for specific components or a specialized container needs them; ordinary host setup leaves it unset.

Use `./setup.sh links` only to restore project `.venv` links when `I4H_VENV_ROOT` keeps the environments outside the checkout. Use `./setup.sh clean` only when the user explicitly requests a full rebuild or cleanup because it deletes generated caches, component environments, and third-party checkouts. Setup is idempotent; do not clean as a generic repair. The setup script restores the pinned third-party sources (Isaac Lab, IsaacLab-Arena, GR00T, openpi, and the others) and the upstream Isaac Sim skill catalog; do not copy that catalog into `skills/`.

## Verify

```bash
ls arena/i4h_arena/scenes/manifest
for project in common rl tasks/gr00t_n15 tasks/gr00t_n16 tasks/gr00t_n17 tasks/openpi_pi0 \
  tools/mimic tools/dataset tools/cosmos tools/annotator tools/patient_twin arena; do
  [ -x "$project/.venv/bin/python" ] && echo "ok $project" || echo "missing $project"
done
ISAACSIM_SKILLS_DIR="$(sed -n 's/^ISAACSIM_SKILLS_DIR="\(.*\)"$/\1/p' third_party/setup.sh)"
test -n "$ISAACSIM_SKILLS_DIR" && test -f "./third_party/$ISAACSIM_SKILLS_DIR/skills/SKILLS.md"
python3 scripts/run_tests.py --suite light
arena/.venv/bin/python -m pytest arena/tests/test_scene.py -q
```

The light suite checks contracts, manifests, and layering; `arena/tests/test_scene.py` checks that every scene is an IsaacLab-Arena environment named after it. Neither launches Isaac Sim. When the user named a workflow, find its environment and commands in its `docs/workflows/<specialty>.md` page. Use `i4h-workflow-validate` for an actual rollout.

## Troubleshooting

On failure, report the first host, network, checkout, or uv-sync error and rerun full setup only after correcting that cause. Setup prints `failed: <projects>` for the projects whose sync failed; report each one.

## Prerequisites

Require supported Linux, network access, `uv`, Git, disk space, and a compatible NVIDIA GPU/driver for simulator use.

## Limitations

Setup does not download every optional checkpoint or prove any rollout succeeds. `clean` is destructive to generated environments and third-party checkouts.

## Examples

- `Set up the i4h workflow on this machine and tell me if any host requirements are missing.` → preflight, run default full setup, then verify the component environments, scene discovery, the light suite, and the Arena scene test.

## Completion gate

Before the final reply, check it against every item below: give each one, or say why it does not apply.

Report every host check, synced project, first failing component if any, the scene list and CPU check results, and the smallest next smoke command, such as the `HoldPolicy` `coupled_poke` run in `AGENTS.md`. Do not claim simulator or policy success from setup alone.
