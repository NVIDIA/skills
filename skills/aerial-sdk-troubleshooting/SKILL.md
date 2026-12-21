---
name: aerial-sdk-troubleshooting
description: Diagnose and fix Aerial SDK (cuBB) build, deploy, and run failures. Use when the user reports build errors such as nvcc out of memory or "could not find preset", runtime errors such as pyaerial ImportError (libcuphy.so), nvIPC attach failures, cell configuration errors, YAML version mismatch, container start failures, missing test vectors, or host setup problems such as hugepages, PTP sync, or CUDA install issues. Not for performance regression triage, merge request review, or new feature design; defer to a dedicated skill for those tasks when one is available.
license: CC-BY-4.0 AND Apache-2.0
metadata:
  author: "Aerial Agent Skills <aerial-agent-skills@nvidia.com>"
  tags: [aerial, cubb, troubleshooting, build, deploy, run]
---

# Aerial SDK Troubleshooting

Diagnose and fix Aerial SDK (cuBB) build, deploy, and run failures. Content
matches release **26-3** of the public repository. Commands and file paths are
relative to the repository root.


## Purpose

Give an agent focused Aerial troubleshooting guidance and source pointers.
Check that the documented scenario matches the user's environment before applying a fix.

## Prerequisites

- A checkout of the Aerial SDK repository, release 26-3.
- Docker and the NVIDIA Container Toolkit for the container commands.

## Rules

1. Identify the symptom first. Use the Symptom Router below.
2. Read the reference file for that symptom before you run any command.
3. Follow the fix steps in order. Do not skip steps.
4. Preserve `sudo -E` where the documented workflow requires it. Determine
   whether the host or container shell expands variables; `sudo -E` does not
   change shell expansion or override sudo policy.
5. Do not edit source files to work around a failure. Apply the documented
   fix.
6. If the symptom is not in this skill, say so. Do not invent a fix.

## Symptom Router

Match the user's symptom to a reference file.

| Symptom (keywords) | Reference file |
|---|---|
| nvcc out of memory, build killed, `-j32`, CMake error, "could not find preset", preset list, worktree mount | `references/build.md` |
| apt "not valid yet", disk full, LVM, hugepages, CUDA driver install, PTP `send sync failed`, GDRCopy, nvidia-container-toolkit, `nvidia-peermem`, MIG, MPS | `references/environment-host-os.md` |
| `run_aerial.sh` fails, container exits, image pull or download fails | `references/deploy-container.md` |
| pyaerial `ImportError` `libcuphy.so`, E2E start order, cuphycontroller start, cell lifecycle (`CONFIG`/`START`/`SLOT.response`), YAML version mismatch, `nvIPC attach`, IPC buffer pool full, `F08` error, 100% CPU, log locations, nvlog | `references/run-runtime.md` |
| test vector missing, TV generation, 5GModel, MATLAB, `aerial_mcore`, Data Lake, stale table, force_drop_table | `references/test-vectors.md` |

## Instructions

1. Ask for the exact error text if the user did not provide it. Match it to a
   row in the Symptom Router.
2. Open the matched reference file. Find the section for that symptom.
3. Check the listed cause against the user's environment (GPU count, RAM,
   disk space, OS version).
4. Apply the fix steps. Verify with the check that the section gives.
5. If the fix does not work, collect the log file that the section names and
   report the matching error line.

## Examples

- "My build dies with nvcc out of memory." Start at `references/build.md`.
- "pyaerial fails with ImportError: libcuphy.so." Start at
  `references/run-runtime.md`.
- "The image pull failed with a no-space error." Start at
  `references/deploy-container.md`.

## Limitations and scope

- This skill does not cover performance regression analysis. If a dedicated
  performance skill is available, use it.
- This skill does not review merge requests or design new features.
- This skill does not replace the installation guide. It covers failures and
  their fixes, not first-time setup from a clean machine.
