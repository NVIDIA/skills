---
name: ai4m-afx-sdk-troubleshoot
description: "Use to diagnose NVIDIA AFX setup, loader, API, audio and performance failures; chat-only hypotheses, user-run checks and retry/verification plans."
license: CC-BY-4.0 AND Apache-2.0
metadata:
  version: "3.1.0"
  author: "Vishal Bhaskar Chiluka <vchiluka@nvidia.com>"
  tags:
    - afx-sdk
    - audio-effects
    - troubleshoot
---

# NVIDIA Audio Effects (AFX) SDK Troubleshooting

## Purpose

Locate the first failing AFX stage using its `NvAFX_Status` and sample/config, then try the
smallest supported repair. Distinguish silent audio, model-load errors and missing libraries.

## Requirements

- Use available session tools; a supplied path does not establish filesystem access. Without SDK
  machine access, use supplied files/references for explanations, review or proposed commands and
  label unperformed checks. This skill supplies neither the SDK, a shell nor a GPU.
- Read the SDK release from the selected package's `version.h`; if it is absent, use package
  version records and report uncertainty. The [AFX guide](https://docs.nvidia.com/maxine/afx/3.0.0/index.html)
  documents the 3.0 baseline; its URL and this skill's metadata are not installed-version evidence.
  Use the command, config, log and selected public headers. A proposed check is not an observed
  result; a status without its failing function/selector is incomplete evidence.
- Windows and Linux differ in API signatures, config keys and feature support. The public guide
  lists [stream-count batching as Linux-only](https://docs.nvidia.com/maxine/afx/3.0.0/UseAFXInApps/SetParametersOfAnEffect.html).
  Check the selected release and effect limits; Windows `.bat` launchers do not establish batching support.
- Inspect before changing Core, feature libraries, models, code or runtime paths. Keep audio and
  logs. Driver changes, reinstalls, cache deletion or library replacement require a confirmed
  relevant cause and authorization for that specific change; they are not diagnostic probes.
- Work within authorization. Diagnosis-only requests stay read-only. Ask about a change outside
  scope or a source/document conflict. Never request credentials or upload private audio.
- Open only the bundled reference needed for the failing stage. If a reference or a named setup/dev
  skill is unavailable, continue checks supported by evidence in hand and return the specific
  missing contract or repair handoff; do not assume access or silently perform another skill's work.

## Inputs

| Evidence | Required | How to get it (read-only) |
|---|---|---|
| Command, working folder, shell and config | Yes | From the invocation, matching launcher and actual `-c` file |
| First failing call/status and process exit | When available | Sample log and error propagation at its call site |
| Core, feature, model and sample identity | Build/load failures | SDK `version.h`, package records and sample revision |
| OS, architecture, GPU and driver | Platform/load failures | Target inspection; label user reports when access is absent |
| Actual WAV format/output | Audio failures | Decode rate, channels, encoding, frames, finite samples and duration |
| Recent relevant change | Required if it used to work; optional otherwise | Ask about package/model, code, input, path or target changes |

## Instructions

Use Ask → Diagnose → Plan → Execute → Verify → Report for one diagnosis/repair. Diagnosis-only
work ends after the requested read-only Diagnose checks and Report. Missing evidence blocks only
dependent checks; missing change authorization blocks repairs, not requested read-only diagnosis.
If Execute or Verify fails, retain the failure and Report without restarting. Already authorized
restoration records recovery, not another repair. A later resumed request starts at Ask with its
checkpoint. Inspect symptoms, audio and settings in Diagnose; repeat applicable checks in Verify.
Classify planned checks as **independent** (evidence in hand) or **dependent** (missing observation,
file or contract). Record dependencies and leave affected checks unperformed until available.
Inspect named files/variables and relevant log excerpts; avoid broad repository, environment or
home-directory exploration.

### 1. Ask: collect sanitized evidence

For a general error-code question, explain its documented meaning first. Ask for the failing call
and selector before claiming a cause or proposing a repair.

Read supplied evidence first. Ask one question that decides the next check, such as "Which
`NvAFX_*` call returned this status, and which model path did the config select?" Request a short
log around that call, not a whole environment dump. For a known failing stage in chat-only mode,
include a conditional plan with the evidence request: candidate causes, a specific user-run
read-only command or source check that distinguishes them, and how to retry the original step
and verify an eventual authorized correction. Label causes unconfirmed and checks unperformed;
wait for the requested evidence before selecting or executing a repair. If evidence cannot be
supplied, name the checks left unperformed rather than assuming their outcome.

### 2. Diagnose: classify, then confirm

Follow the actual failure order: extraction/build, runtime-library loading, effect creation,
parameter setup, model load, Run, then output checks. Check cache errors where model load uses the
cache; assess performance after successful processing. Use the table row for that first failure
before downstream symptoms. Do not debug output quality after model load failed.

| Symptom or status | AFX-specific check |
|---|---|
| Feature missing after extraction/build | Confirm Core plus feature header/library/model; inspect discovery and `features.gen.h`. CMake configure alone does not prove the effect was compiled. |
| Windows DLL failure before `NvAFX_CreateEffect` | Compare x64/ARM64 executable and runtime; inspect the matching generated `run_effects_demo.bat` and its runtime `PATH`. |
| Linux shared library missing/wrong version | For untrusted binaries, first use non-executing `readelf -d` or `objdump -p` dependency inspection. Use `ldd` only on a trusted build. Compare the actual feature `.so`, packaged libraries, resolved `LD_LIBRARY_PATH`/rpath and bundled TensorRT/CUDA dependencies. |
| `NVAFX_STATUS_EFFECT_NOT_AVAILABLE` | Check effect selector, feature header/library and whether the sample built it. |
| `NVAFX_STATUS_INVALID_HANDLE` | Trace successful creation, ownership and lifetime; check for use after destroy. |
| `NVAFX_STATUS_IMMUTABLE_PARAM` | Check whether this selector must be set before load; do not keep retrying the same late setter. |
| `NVAFX_STATUS_INSUFFICIENT_DATA` | Compare supplied samples and final-frame handling with the queried frame size; do not guess a larger buffer. |
| `NVAFX_STATUS_INVALID_OPERATION` or `NVAFX_STATUS_CUDA_ERROR` | Keep the failing call and prior SDK/CUDA error evidence; check the documented lifecycle/device path before proposing a repair. |
| `NVAFX_STATUS_INVALID_PARAM` | Identify setter/getter/run call; check selector type, supported rate, frame/channel count, capacity and companion inputs. Do not assume every invalid parameter is a GPU problem. |
| `NVAFX_STATUS_MODEL_LOAD_FAILED` or `NVAFX_STATUS_INCOMPATIBLE_MODEL` | Inspect resolved `.trtpkg`, Core/feature release, GPU variant and x64/ARM64/Linux runtime. Preserve mismatched files for diagnosis. |
| `NVAFX_STATUS_MODEL_NOT_LOADED` | Read the earlier `NvAFX_Load` result; create/configure success does not establish a loaded model. |
| `NVAFX_STATUS_GPU_UNSUPPORTED` or `NVAFX_STATUS_NO_SUPPORTED_GPU_FOUND` | Read GPU and driver version with `nvidia-smi --query-gpu=name,driver_version --format=csv,noheader` or OS driver properties, then compare with the selected package/model requirements. Inspect Linux forward compatibility through documentation and version checks only. Any required driver/runtime change is a separately authorized repair, never a diagnostic probe. |
| `NVAFX_STATUS_WRONG_GPU` | Compare load/run device and context; check automatic GPU selection was not combined with `NVAFX_PARAM_USER_CUDA_CONTEXT`. |
| `NVAFX_STATUS_OUTPUT_BUFFER_TOO_SMALL` | Distinguish an expected null-buffer sizing probe from a failed populated query or scalar getter. Check function, selector, capacity and returned count. |
| Large Linux batch reports "Open file limit reached" | Compare `ulimit -Sn`, `ulimit -Hn`, open descriptors, stream/file counts and effect limits before blaming the WAVs. |
| Slow processing with successful API calls | Ask for the latency or throughput target. Inspect `real_time` (1 deliberately paces audio), GPU, frame/chunk size and stream count. Separate model-load/cache work, steady-state `NvAFX_Run` time and whole-process time including I/O. |

Use [acquisition](references/acquisition-and-environment.md),
[platform checks](references/platform-and-audio.md), [API contracts](references/public-api-lifecycle.md)
or [effect selection](references/effect-selection.md) for the failing row. These are hypotheses until
the actual package/log confirms one.

**Wrong, empty or silent audio.** Compare the decoded WAV rate with config and loaded model.
Windows uses `input_sample_rate`/`output_sample_rate`; Linux uses `sample_rate`, and wrapper
`-s 16` means 16000 Hz. Relabeling metadata is not resampling. Check input samples, frame counts,
per-channel buffers, model, intensity and VAD. `intensity_ratio 0.0` is passthrough; VAD can produce
valid silence on no-speech input.

For superres, compare input and output samples-per-frame queries with allocations and output
duration. For Studio Voice HQ, inspect its large chunk size/effect latency rather than assuming
10-ms input. For package-specific ENA, an empty returned diagnostic list means decisions are
unavailable for that audio block, not no-speech. Keep the SDK's already gated audio unchanged; do not mute or
apply another VAD gate based on those diagnostics.

**N1X cache failure.** Only when the selected header exposes `NVAFX_MODEL_CACHE_DIRECTORY` and
`NVAFX_MODEL_CACHE_MODE` under `ENABLE_TRT_RTX`, inspect resolved location and write access.
The inspected modes are 0=Auto, 1=Disabled and 2=ForceRegenerate. A read-only model folder may need
an authorized writable cache path set before load; do not delete caches or force regeneration by
default.
If those public declarations are absent, do not invent cache controls or assume a setting from
another package applies. Stop the cache-changing path and report the missing supported contract;
continue only independent diagnosis. Do not silently disable TRT-RTX or change the requested mode.

### 3. Plan: smallest fix, with approval

Tie one change to the evidence: matching feature/model in a separate location, a corrected config
rate, the generated launcher or a session-only runtime path, or a supported writable cache path.
A 16-kHz input with a 48-kHz model needs a compatible 16-kHz model or an agreed conversion into a
separate file.

Name changed files/settings and needed permission. Missing components go to **ai4m-afx-sdk-setup**;
source repair goes to **ai4m-afx-sdk-dev**. Do not force lower concurrency or silently drop a requested
mode merely to obtain a successful run. If authorization is declined or limited, report the
blocked proposal and continue only work independent of it; apply an approved subset only when
its dependencies are satisfied. For each subset, list required config, model, binary and permission
evidence, verify each prerequisite and retain that dependency status in the handoff. An incompatible mode stops with its supporting package/header
evidence; report a supported alternative for the user to select rather than silently substituting it.
An agreed smaller batch may isolate a diagnostic cause; label it temporary and keep the original
requested workload as the repair target. A reduced diagnostic run does not establish that target passed.

On resume, read the handoff. Missing, unreadable, unknown-schema or skill-version-mismatched
records start at Ask with current evidence; do not reuse their observations. Otherwise inspect
command/config, retained changes and prior evidence before repeating probes or repairs. Re-read
`version.h` or package records and compare each observation's dependencies with the checkpoint:
package, binary, model, target, input, paths, file-byte SHA-256 and config/effective options.
Reuse only unchanged, checkable identities; repeat only observations affected by mismatched or
uncheckable dependencies. Retain existing failure/stop rules. Keep performance tests within the
user's runtime, storage and workload limits.

Before a performance fix, record the current model-load/cache, steady-state `NvAFX_Run` and
whole-process timings with the workload used for the recheck. If a baseline run is unavailable or
outside scope, report that limit and leave improvement unverified.

### 4. Execute

Apply only the agreed correction. Before editing, preserve the original and record each affected
file's SHA-256 (or absence); record the resulting SHA-256/absence after each write, even if the
repair is partial. Keep original SDK headers, audio and diagnostics. Record command,
working folder and result. If the repair itself fails, keep its error/partial state instead of an
automatic rollback or another speculative patch. Restore preserved originals only when that
restoration is covered by the agreed plan or separately authorized. First compare current
bytes/absence with the recorded post-repair state; only an exact match permits a recovery action.
A target already matching its original state needs no restoration.

- **Original file existed:** also require the preserved copy's SHA-256 to match the recorded
  pre-edit hash before copying it back.
- **Original file was absent:** restore absence only by removing that exact newly created file,
  when removal is covered by the authorized restoration and its current bytes still match the
  recorded post-repair hash. Do not remove directories or unrelated files.
- **A target/copy check fails or cannot run:** leave the target untouched and go to Report with
  restoration blocked, the specific reason, current target state and a manual-recovery handoff.
  Do not retry restoration or bypass a hash check.

Record restored files and recheck the affected stage, then Report the actual result. A failed
restoration goes directly to Report with its error and remaining state. The original failed repair
still needs to be reported.

### 5. Verify

Recheck the original failed stage, apply only the audio/performance checks relevant to that case,
then continue to Report. For build/load/config cases, report the verified stage result without
adding unrelated audio checks.

Repeat the original failed step with the same input and working folder, recording agreed command
or config changes. For sizing, require success from the populated query. For model-load failures,
require successful load before processing. If the populated query fails or a new error appears,
record its call/status/selector, stop this repair and report it unresolved; retain the evidence
for a subsequent user-requested diagnosis rather than starting another repair cycle.

For audio, check required SDK results and decode fresh output with
[WAV validation](references/release-evidence-checklist.md#wav-inspection-and-output-contract).
Check rate, channels, finite nonempty samples and expected padding/latency. Call it fixed only when
the original symptom is gone. A new error is still a failure. If checks cannot run, report the
supported diagnosis/proposal and unperformed test.

For performance, record both configurations and the intentional change, such as model, frame
size or pacing. Keep the input and other workload/settings fixed for comparison; list any other
differences and the limits they impose on attributing improvement. Keep cold startup separate
from warm processing; leave unmeasured improvement unverified. The [Windows measurement guide](https://docs.nvidia.com/maxine/afx/3.0.0/WindowsAFXSDK/ReleaseReadiness.html)
explains timing scopes; its reference results are not universal targets.

### 6. Report

State failed stage/call, confirmed or suspected cause, exact correction made/proposed, recheck result
and next supported check or proposed repair. A failed repair remains unresolved; proposing another
does not authorize execution. If a repair left partial changes, list files/settings still changed, their current
state and the location of any preserved originals. When unresolved, include relevant `NvAFX_Status`,
the command, the local log path and a sanitized excerpt around the failing call.
Before sharing commands or logs, replace usernames with `<user>`, private directories with
`<path>`, and credential values with `<redacted>`, including password/token/key arguments.
Keep private audio and unrelated machine data out of shared output.
For diagnosis-only/chat-only work, give the confirmed cause and evidence, or ranked hypotheses
with one focused read-only distinguishing check and a conditional correction/retry/verification
plan. Report completed checks accurately; label proposed/unavailable checks unperformed. Wait
for missing evidence before selecting a repair; do not claim SDK execution or a fix.

When work pauses, return a JSON handoff with `schema_version: 1`, skill name/version, environment/
component identities, failure evidence, correction/partial file state, recheck outcomes and next
action. Include paths and SHA-256 digests for config, model, binary and other files each retained
observation depends on, plus package versions, target and effective options. If local writes are
authorized and available, save UTF-8 `afx-troubleshoot-handoff-<unique-id>.json` in the working
folder without overwriting another record; otherwise return it in the response as not saved.
Give the path or JSON to the next session. Resume only after checking current identities; an
uncheckable identity cannot support reuse.
Use [handoff contract](references/handoff-contract.md) for field names, types and compatibility.

## Examples

**"`NvAFX_Load` fails after copying x64 models to N1X."** Check status, model path and native
ARM64 runtime/model requirements. Propose the matching package; do not convert model binaries.

**"Superres crashes with an input-sized output buffer."** Compare
`NVAFX_PARAM_NUM_SAMPLES_PER_INPUT_FRAME` and `NVAFX_PARAM_NUM_SAMPLES_PER_OUTPUT_FRAME` with
the actual allocation and `NvAFX_Run` arguments before changing code.

**"The output is silent, so denoising worked."** Check input data, SDK results, output frames, VAD
and intensity. Silence alone proves neither successful denoising nor a broken model.

## Troubleshooting

Missing evidence: request the specific call/status/config excerpt. If the correction fails or no
supported repair is known, stop with evidence and the next check. Browser microphone permissions
and non-AFX failures belong to their own workflows; do not reinstall AFX.

## Limitations

A status narrows the problem; it does not uniquely identify the cause. A readable WAV does not
prove inference or audio-quality improvement. Do not invent private API workarounds or successful
runs when SDK/GPU/input evidence is missing.

## References

Open the reference for the failing stage.

| File | Open it for |
|---|---|
| `references/acquisition-and-environment.md` | Download, extraction, discovery and batch file limits |
| `references/platform-and-audio.md` | Architecture, libraries and WAV/model compatibility |
| `references/public-api-lifecycle.md` | Status/sizing queries, reset, GPU, cache and logging |
| `references/effect-selection.md` | Modes, chains, VAD and Studio Voice restrictions |
| `references/release-evidence-checklist.md` | Rechecking SDK execution and actual output |
