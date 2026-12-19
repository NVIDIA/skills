---
name: ai4m-vfx-sdk-troubleshoot
description: "Use when diagnosing errors, crashes, wrong output or slow performance in the NVIDIA Video Effects (VFX) SDK or its samples. Not for install (ai4m-vfx-sdk-setup), runs (ai4m-vfx-sdk-run) or code (ai4m-vfx-sdk-dev)."
license: CC-BY-4.0 AND Apache-2.0
metadata:
  version: "1.3.1"
  author: "NVIDIA Video Effects SDK team"
  tags:
    - vfx-sdk
    - troubleshooting
    - diagnostics
    - errors
    - support
---

# NVIDIA Video Effects (VFX) SDK Troubleshooting

## Purpose

Turn a failure ("CMake skipped my app", "NVCV_ERR_…", "the output is black", "it's slow") into a confirmed cause, a
small approved fix, and a re-run of the step that failed. If it can't be fixed, say so and write a sanitized support
report.

## Requirements

- Something already failed or looks wrong, at any stage from download to the user's own code.
- Read-only checks first; anything that changes the system needs approval (Instruction 3: Plan).
- Diagnosis needs no NGC key; only re-downloading features or models does, and that belongs to ai4m-vfx-sdk-setup.
  Never ask for, accept, repeat or store an API key or other secret; only check that the variable is set
  (Instruction 1: Ask). If one is pasted anyway, don't use it, and suggest regenerating it.
- Hand-offs: installing anything or bringing up a server → ai4m-vfx-sdk-setup; processing media when nothing failed →
  ai4m-vfx-sdk-run; writing or restructuring code → ai4m-vfx-sdk-dev (this skill explains the cause, dev writes the code).
- When a step hands off to another skill that is not available here, do not do that skill's job from
  memory. Stop, name the skill that covers it, tell the user what is needed and why, and point them to the
  public documentation for that task: the VFX SDK documentation
  (`https://docs.nvidia.com/maxine/vfx/index.html`) or the samples README.
- Tools, if present: `nvidia-smi`, `cmake`, `git`, `git lfs`, a media probe (`ffprobe`, or Python with OpenCV). Say
  when one is missing; never guess its output.

## Inputs

Start from what the user said, detect the rest read-only, and ask only for what can't be detected. Collect only the
rows the failing stage needs.

| Evidence | Required | How to get it (read-only) |
|---|---|---|
| Exact command, working folder, shell | Yes | The user, shell history, or the wrapper they ran |
| Exit code | Yes | bash `echo $?`; PowerShell `$LASTEXITCODE`; cmd `echo %ERRORLEVEL%` |
| Output tail | Yes | Last ~50 lines, with every `[E]` line and the `Error:` line; for CMake, the whole configure output |
| Logs | If the tail doesn't name the cause | The app's log options (`--help`); `CMakeCache.txt` |
| What changed | If it used to work | Ask: driver, SDK or feature version, samples checkout, moved folders, machine |
| OS and CPU architecture | Install, GPU or driver problems; support report | `uname -a`, `/etc/os-release`; `winver`, `[System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture` |
| GPU, driver, compute capability | Install, GPU or driver problems; support report | `nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader` |
| SDK, feature and samples versions; SDK folder | Install, build or load problems; support report | `references/sources-of-truth.md` |

## Instructions

### 1. Ask: collect sanitized evidence

- Check a key without revealing it: bash `[ -n "$NGC_CLI_API_KEY" ] && echo set || echo unset`; PowerShell
  `[bool]$env:NGC_CLI_API_KEY`. Never dump whole environments (`env`, `set`, `Get-ChildItem env:`) or read
  shell profiles such as `~/.bashrc`; check a variable by name instead.
- Quote evidence with placeholders for user names, home folders, host names, IP addresses and install folders:
  `<HOME>`, `<HOST>`, `<VFXSDK_ROOT>`, `<SAMPLES>`.
- If the user can't say what failed, ask them to re-run it and paste the tail, or offer to re-run it yourself if it is
  read-only or writes only to a folder they agree to.

### 2. Diagnose: classify, then confirm

1. **Name the stage**, exactly one of: download/install, configure/build, app start-up, effect create/load,
   processing, output, Triton, performance, own code. Write it at the top of the diagnosis.
2. Search `references/common-pitfalls.md` (own code: `references/integration-pitfalls.md`) for the most distinctive text
   of the error, then the status-code name, then the behavior. A row is a possible cause, not a diagnosis.
3. **Key the diagnosis by the message and the status-code name (such as `NVCV_ERR_FILE`), never by a number.** Turn
   numbers into names with the installed status header; it wins over this skill.
4. **Read every version, pin, option, path and requirement from `references/sources-of-truth.md`, never from
   memory.** If the README, `--help` and the source disagree, the argument parser decides.
5. List **Observed** (quoted evidence only) and **Suspected cause** (each with the read-only check that would confirm
   it).
6. Run the checks cheapest first, each once, and stop once a cause is confirmed. If one check confirms several, fix
   the earliest-stage one first (same stage: the cheapest to undo). Never present a suspected cause as confirmed.
   A check or source you can't reach (no SDK here, a folder outside your workspace, no network in your
   sandbox) confirms nothing: try it once, say what blocked it, give the user the read-only command, and keep
   the cause suspected; never report the block as a fault on their machine.
7. Nothing matches: turn on the most verbose SDK logging (`--help`), re-run once (as in Instruction 1: only
   if read-only or writing to a folder the user agreed to; otherwise ask them to), and re-classify. Still
   unknown: go to Instruction 6 (Report).

### 3. Plan: smallest fix, with approval

Propose one fix: what changes, where, and how to undo it.

Never install, update or roll back GPU drivers or CUDA yourself: say what is needed and let the user do it from
NVIDIA's official downloads. The SDK, features and models go to ai4m-vfx-sdk-setup.

Get explicit approval before:
- installing or downloading a tool or content the fix needs (for example Git LFS content or FFmpeg);
- editing PATH or environment variables beyond one command or process;
- changing PowerShell execution policy (process scope only), or using admin rights or `sudo`;
- starting or stopping containers or background jobs;
- deleting or moving files, editing sample sources or CMake files, or overwriting a user file.

A process-scoped step that changes nothing persistent needs only a one-line heads-up. Re-run a generated wrapper only
if it is the user's exact failing step and not a webcam or preview mode (those wait for a key); otherwise call the
executable with the wrapper's environment.

Hand-offs (if the skill isn't available, use the fallback under Requirements):
- not installed, reinstall, or a server to start, stop or reconfigure → ai4m-vfx-sdk-setup or the user; then go to
  Instruction 5 (Verify);
- code to write or restructure → ai4m-vfx-sdk-dev, after explaining the cause;
- failure gone and the user wants to process media → ai4m-vfx-sdk-run.

### 4. Execute

- One change at a time; record each command, exit code and output. Stop at the first failing step.
- When a fixed command is retried, tell the user what changed; retry once, then hand off or report.
- Long steps (downloads, installs, builds, long videos) can outlast a time limit and leave files that look complete:
  run them in the user's terminal or the background, and confirm completion from the tool's success message or the
  content, not the file size.
- Clean up only what this session created or started; write nothing into this skill's folder.

### 5. Verify

Re-run the failed step (same folder and inputs, and the same command unless the approved fix changed it; record any
change), also after a hand-off. For a webcam or preview wrapper, test the executable with the wrapper's environment
and a file input, then ask the user to re-run the wrapper.
- **Fixed:** the error is gone, the step succeeds, and the artifact exists: the executables for a build; for media,
  the ai4m-vfx-sdk-run output checks, or else non-empty, newer than the run, and decodes at the expected size and frame
  count ("decode not verified" if no probe). Exit code 0 alone is never enough.
- **Partly fixed:** a new error appears; tell the user and go back to Instruction 2 (Diagnose). After two such
  rounds, ask the user whether to go on or to stop with a report (Instruction 6).
- **Not fixed:** say so plainly.
- A check that could not be run means "not fully validated", never "passed"; list the skipped checks.

Never claim success from an unrecorded change of command, an older output, or a step that wasn't re-run.

### 6. Report

- **Fixed:** the evidence, the confirmed cause, what changed and how to undo it, the verification, anything still
  running.
- **Not fixed or unknown:** say so, list what was tried with results, and fill in `references/support-report.md`
  (run its sanitization check). Ask before saving it; never post it for the user.

## Examples

**CMake skips apps after a feature update.** Observed: `REQUIRED FEATURE: <name> VERSION: <x> is not available.` with
the feature installed. Confirmed by reading the pin and the installed header: samples and SDK are different releases.
Fix, with approval: the matching samples release, or the required feature via ai4m-vfx-sdk-setup. Verify: the same
configure prints no `Skipping` line.

**A sample prints an `[E]` line, then `Error: <status description>`.** Turn the description into a status name with
the installed header, search `references/common-pitfalls.md` for the `[E]` text and the name, run the read-only checks,
then propose a fix.

## Troubleshooting

| Situation | Next step |
|---|---|
| A diagnostic tool is missing | Say which one and what it would show; give the user the command |
| The user declines a change | Stop; report what is known and the fix not applied |
| The failure doesn't reproduce | Confirm the exact command, folder and inputs; otherwise report "not reproduced" |
| Nothing in `references/` matches | Instruction 2 (Diagnose), step 7; then a support report |

## Limitations

- Rows in `references/` are possible causes seen on recent releases; confirm each on the user's release.
- SDK defects can't be fixed here: give a workaround if one exists, then a support report.

## References

Open these by path from `references/` in this skill's folder when the question comes up; a search can miss
a linked folder, so open a file before reporting it missing.

| File | Open it for |
|---|---|
| `references/sources-of-truth.md` | Where each version, option, path, status code and requirement lives |
| `references/common-pitfalls.md` | Symptom, possible cause and suggested fix, by stage |
| `references/integration-pitfalls.md` | SDK errors and wrong output in the user's own code |
| `references/support-report.md` | The report for unresolved problems, and its sanitization check |
