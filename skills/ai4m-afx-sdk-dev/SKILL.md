---
name: ai4m-afx-sdk-dev
description: "Use for NVIDIA Audio Effects (AFX) C/C++ integration, code review or fixes: NvAFX_* lifecycle, buffers, streams and sample I/O."
license: CC-BY-4.0 AND Apache-2.0
metadata:
  version: "3.1.0"
  author: "Vishal Bhaskar Chiluka <vchiluka@nvidia.com>"
  tags:
    - afx-sdk
    - audio-effects
    - dev
---

# NVIDIA Audio Effects (AFX) SDK Development

## Purpose

Write, fix or review C/C++ that calls `NvAFX_*`: configure a real effect, process correctly sized
float buffers and release its state. Use `effects_demo.cpp` as the working AFX example, with the
selected public Core and feature headers. Keep WAV decoding/encoding outside the SDK adapter.

## Requirements

- Use the tools available in this assistant session. A path in a prompt does not establish
  filesystem access. If the SDK machine is inaccessible, use supplied files and bundled references
  for explanations, source review or proposed commands; identify checks not performed. Installing
  this skill does not install the SDK or provide a shell or GPU.
- Core `nvAudioEffects.h`, requested feature header and matching sample. For example, denoising
  uses `nvAFXDenoiser.h` and `NVAFX_EFFECT_DENOISER`. A grounded source patch can proceed without
  GPU assets, but a native build/run cannot be claimed without its prerequisites.
- Build with matching sample CMake and genuine libraries. Windows sets `AFX_SDK_ROOT` in the
  environment and uses the sample's `NVAudioEffects` library target. Linux has its own sample
  build and `.so` layout. Missing setup goes to **ai4m-afx-sdk-setup**.
- Read the SDK release from the selected package's `version.h`; if it is absent, use package
  version records and report uncertainty. The [AFX guide](https://docs.nvidia.com/maxine/afx/3.0.0/index.html)
  documents the 3.0 baseline; its URL and this skill's metadata are not installed-version evidence.
  Confirm optional declarations in the supplied public header/sample; do not assume every 3.0
  package exposes them. Ask about a source/document conflict.
- Windows and Linux differ in API signatures, config keys and feature support. The public guide
  lists [stream-count batching as Linux-only](https://docs.nvidia.com/maxine/afx/3.0.0/UseAFXInApps/SetParametersOfAnEffect.html).
  Check the selected release and effect limits; Windows `.bat` launchers do not establish batching support.
- Edit the requested application within scope. Preserve SDK headers, source notices and original
  audio. Use separate build/output locations. Do not invent SDK declarations, link stubs as native
  proof or silently add dependencies.

## Inputs

- **Required for each changed path:** requested change, relevant application, Core/feature headers,
  matching sample and build files that path depends on, locally or as excerpts. Explanation/review requests
  need only the sources relevant to the question.
- **Optional:** build system, target, input format, concurrent streams, independent clips and test
  WAV. Read these from supplied code before asking about unresolved choices.

## Instructions

### 0. Check scope first

New integration, I/O customization and fixing/reviewing supplied `NvAFX_*` code belong here. Use
**ai4m-afx-sdk-run** for unchanged sample runs, **ai4m-afx-sdk-setup** for acquiring/building SDK samples,
and **ai4m-afx-sdk-troubleshoot** for diagnosis without a code change. A NumPy audio task does not
require AFX integration.

### 1. Ask

For an API explanation or source review, use the supplied declarations and guide; missing GPU
assets block a native test, not the explanation.

Resolve effect/order, audio rate/channel/layout at the application boundary, concurrent streams
versus unrelated clips, and target platform/build system from the request, code and build files.
Ask only what those do not settle. If a required choice remains unresolved, stop only the dependent
code path and report the missing choice. List functions calling the unresolved declaration and
initialization, buffer or processing changes needing the unresolved rate/channel/layout or lifecycle.
Mark those paths blocked. Header/signature, cleanup and build-file review can continue only where
it uses established evidence and needs none of those choices. List blocked functions/files and
their missing choice separately from completed independent work in the plan and handoff.
For example, "Are these four recordings concurrent streams or consecutive clips?" changes reset
and batching behavior.

### 2. Plan

1. Read Core and the feature headers. Search the effect selector in `effects_demo.cpp`, then read
   its initialization, per-frame loop and cleanup.
2. Read build discovery and generated `features.gen.h`. Preserve exact feature guards: the inspected
   Windows sample uses `#if EFFECT_NVAFXSTUDIOVOICELOWLATENCY`; Linux uses
   `#ifdef ENABLE_STUDIO_VOICE_LOW_LATENCY`. Do not force-enable absent definitions.
3. Establish model/settings before load, input/output geometry, channel-pointer layout, state/reset
   and companion inputs. Show files, ownership and verification limits in a short plan. Block only
   the calls and data layout that require a missing declaration, as defined in Step 1.
4. Inspect callers, configuration readers and build consumers before changing shared behavior.
   Identify affected interfaces and compatibility checks; preserve unrelated application work.

When continuing an interrupted change, inspect the current diff and earlier build/run records
before applying another patch. Reuse completed checks only for the same relevant source,
headers, libraries, build configuration and runtime inputs. Rebuild changed code and repeat
affected checks when those dependencies change; retain prior results under their original
revision rather than presenting them as validation of the new code.

### 3. Execute

#### 3.1 Rules for every file you write

Before editing, retain a comparable pre-edit build log when available. If a build is requested
and the actual toolchain is available, use the existing project build command on the unmodified
source to obtain that baseline. If it cannot run, record the missing baseline and leave error
origins unverified; this does not block independent source review.

Decode/encode audio in a separate I/O adapter. The SDK consumes 32-bit float samples; the Windows
public `NvAFX_Run` contract describes normalized input in [-1, +1]. An interleaved stereo WAV is
not automatically the per-channel pointer array the API expects. Check the WAV's actual rate
against configuration and loaded-model rates before processing.

Find every SDK symbol in the selected public declarations. Check each required SDK result: on
failure, stop dependent calls, release each created handle exactly once and return failure with the
failing call/status. Successful processing also releases each handle exactly once. An observed
failure stops that processing attempt; retain diagnostics for Step 5. Check destruction results
without retrying a failed destroy; preserve the original error and report any cleanup failure.
Clear the owning handle before calling `NvAFX_DestroyEffect`, so a failure return or exception
cannot make a catch block, scope guard, or destructor destroy it again. A non-success teardown
status does not establish that the handle is still live. Scope ownership immediately after
successful creation so configuration, load, processing, and I/O failures all release it.
Review complete changed functions and the final diff.

#### 3.2 SDK code

For a standalone effect, follow the selected sample's sequence:

| Stage | AFX calls and settings |
|---|---|
| Create | `NvAFX_CreateEffect(NVAFX_EFFECT_DENOISER, &handle)` for a declared denoiser feature |
| Model | `NvAFX_SetString(handle, NVAFX_PARAM_MODEL_PATH, modelPath)` |
| Configure | `NvAFX_SetU32` for `NVAFX_PARAM_INPUT_SAMPLE_RATE` and supported output rate/version/VAD settings; `NvAFX_SetFloat` for `NVAFX_PARAM_INTENSITY_RATIO` where supported |
| Frame negotiation | If required, query `NVAFX_PARAM_SUPPORTED_NUM_SAMPLES_PER_FRAME` with `NvAFX_GetU32List`, then set `NVAFX_PARAM_NUM_SAMPLES_PER_INPUT_FRAME` to a supported size before load, as in the Linux sample |
| Load | `NvAFX_Load(handle)`; no processing after a failed load |
| Query | `NvAFX_GetU32` for both sample rates, `NVAFX_PARAM_NUM_INPUT_CHANNELS`, `NVAFX_PARAM_NUM_OUTPUT_CHANNELS`, `NVAFX_PARAM_NUM_SAMPLES_PER_INPUT_FRAME` and `NVAFX_PARAM_NUM_SAMPLES_PER_OUTPUT_FRAME` |
| Process | `NvAFX_Run(handle, inputPointers, outputPointers, inputSamplesPerFrame, inputChannels)` with the platform/sample's buffer layout |
| Release | `NvAFX_DestroyEffect(handle)` after the last use, including on failure |

Allocate input/output buffers separately from those queried sizes. For 16-to-48-kHz superres the
frame lengths differ; do not size output from input length or blindly follow an equal-size comment
from another API path. Pad/trim only as the sample/effect requires. Channel count is different from
`NVAFX_PARAM_NUM_STREAMS`.

For a built-in chain, use `NvAFX_CreateChainedEffect` with a selector present in the selected
header, such as `NVAFX_CHAINED_EFFECT_DENOISER_16k_SUPERRES_16k_TO_48k`. Follow that platform's
per-stage model/rate lists and query chain geometry. Do not invent a selector for an unsupported
pair. For the combined feature, use the selected header's `NVAFX_EFFECT_DEREVERB_DENOISER`
(`dereverb_denoiser` in the sample), only when that declaration is present.

**State across recordings.** Windows reset is `NvAFX_Reset(handle)`. Linux reset is
`NvAFX_Reset(handle, bitmap, length)`: bitmap entries select streams crossing a clip boundary,
and `length` is the element count. Before processing independent clips, make this decision:

1. **Compare sources.** Read the public reset contract, feature-header comments, matching sample's
   per-clip handling and effect-specific guide for the same release, effect and platform. Use
   available file search to locate `NvAFX_Reset`, the effect selector and clip-boundary calls;
   read their surrounding contracts, not just search hits. Fill this checklist with locations and
   explicit statements; use **supported**, **forbidden**, **not stated** or **unavailable** in each
   policy column. Silence is not permission.

   | Source | File/section or URL | Reset permission | Independent-handle recreation | Evidence |
   |---|---|---|---|---|
   | Public reset contract | Selected Core header | Record | Record | Quote relevant contract |
   | Feature contract | Selected feature header | Record | Record | Quote relevant contract |
   | Per-clip implementation | Matching sample | Record | Record | Record actual boundary handling |
   | Effect guide | Same release/platform | Record | Record | Quote relevant policy |

   Apply the [policy acceptance rule](references/public-api-lifecycle.md#clip-boundary-policy-evidence) to the completed checklist.
   No matching effect guide counts as unavailable: record it, follow blocked item 2 and never
   substitute another release's guide for permission.

2. **If policy is unproven or explicit statements conflict, block independent-clip processing.**
   Cite the missing/conflicting locations and statements and name the unresolved lifecycle choice.
   An unavailable source or a comparison that cannot be completed in this session takes this path;
   record `lifecycle_policy_unresolved` in the handoff with the missing sources and affected clips.
   Request an official SDK-maintainer clarification or corrected official release documentation
   that explicitly resolves it for this release, effect and platform. If unavailable, remain
   blocked and report the limitation. Do not choose a source by assumption, test a disputed
   lifecycle or infer recreation support from create/destroy APIs alone.
3. **Otherwise, evidence is explicit and consistent:** choose the documented path below.

- **Reset supported:** reset the affected stream(s), check success, then process the next clip.
  If reset fails, clean up and stop; do not continue with retained state.
- **Reset forbidden, independent-handle recreation documented:** release the previous handle and
  create, configure and load a fresh handle per clip using that lifecycle. Check every result and
  clean up on failure. Do not call the forbidden reset or reuse state across unrelated clips.
- **Neither supported reset nor documented recreation:** stop independent-clip processing and
  report the feature limitation. Do not invent an equivalent API or assume recreation is safe.

Any evidence combination not covered by a supported branch takes the blocked path in item 2;
do not fill an unstated reset/recreation policy by assumption.

**GPU and sizing.** Keep load/run on the intended device. `NVAFX_PARAM_USE_DEFAULT_GPU` and
`NVAFX_PARAM_USER_CUDA_CONTEXT` are incompatible. Windows `NvAFX_GetSupportedDevices` needs the
model path first and does not support chained handles. Its null-array sizing call returns
`NVAFX_STATUS_OUTPUT_BUFFER_TOO_SMALL`; allocate the returned count and require success from the
populated call. Do not ignore `NVAFX_STATUS_OUTPUT_BUFFER_TOO_SMALL` on arbitrary getters.

**Optional Studio Voice settings.** When exposed, the sample sets
`NVAFX_PARAM_MIC_PROFILE_MODEL` before load and `NVAFX_PARAM_MIC_PROFILE_ID` after load.
Package-specific ENA uses `NVAFX_PARAM_ENABLE_ENA_VAD` and `NVAFX_PARAM_ENA_VAD_MODEL` before
load; follow its microphone/reference pointer layout. Query `NVAFX_PARAM_ENA_VAD_RESULTS` with
`NvAFX_GetBoolList` after a successful run for diagnostics only. Before each call, set the caller's
`list_size` to the allocated buffer's element capacity; the returned count is not the next call's
capacity. Follow that header/sample's sizing contract. An empty list is unavailable coverage, not
no speech. Its returned audio is already gated.

Use [API details](references/public-api-lifecycle.md) for exact sizing, cache and logger signatures.
Windows logging targets are one enum value; Linux permits combinations and has a different callback
signature. Do not copy one platform's logger or reset call into the other.

#### 3.3 Build and runtime

Reuse sample include paths, feature discovery and real library targets. Set `AFX_SDK_ROOT` for the
Windows build; keep x64/ARM64 build directories separate. Linux needs its package's runtime-library
paths; loading an unrelated system TensorRT library does not validate the packaged SDK. See
[platform setup](references/platform-and-audio.md).

### 4. Verify

1. Check symbols and signatures against public declarations. Review cleanup, channel layout,
   final-frame handling and required input validation. For explanation-only or source-review work,
   proceed to Step 5 without building/running unless those checks were requested. Report an
   unperformed build as **not built** and execution as **not run**, not as failures.
2. Build with the real toolchain/libraries. A missing compiler/library means not built; a failed
   build remains failed. Follow the bounded compile-fix path in Troubleshooting; if the build
   still cannot complete, go to Step 5 with execution **not run**.
   For a build-only request, also go to Step 5 with execution **not run** after the build succeeds.
   Continue with Verify items 3 and 4 only when execution is within the requested scope.
3. For changed code, use a binary built from those changes. If it is not built or the build fails,
   report execution of the change as **not run**; label an unchanged-sample run separately.
   Check genuine GPU/model/WAV prerequisites before execution. If any are missing, name them
   and proceed to Step 5 with execution **not run**.
4. When those checks pass, run the requested workload; for smoke-test-only work, use one small
   representative input set with required companions. A separate preflight never replaces a
   requested full workload. Check required API results, fresh output
   rate/channels/sample data/duration and relevant clip-boundary behavior using
   [WAV checks](references/release-evidence-checklist.md#wav-inspection-and-output-contract).
   A required SDK, cleanup or output-check failure is **run failed**, including invalid audio
   geometry or clip-state leakage. A required check that could not be performed, including unknown
   padding/duration behavior, is **run unverified**.

Source inspection and buffer arithmetic do not prove native execution or audio quality. Do not
claim an error path was exercised unless it actually was.

### 5. Report

Name changed files or review findings and the selected header/sample. Report the build as
**not built**, **build failed** or **compiles**, and execution as **not run**, **run failed**,
**run unverified** or **tested**; tested requires all required execution/output checks to pass.
Code that was only generated is **generated only**. Include actual commands and
input/output when used; name the missing prerequisite for each unperformed check.
For source-only work, deliver the grounded patch or review and concrete user-run build/runtime
checks. If a required declaration is absent, identify it and request that excerpt instead of
inventing code. For blocked builds/runs, name each missing tool/library/model/input and the stage
it blocks, with the setup action needed. Do not describe that blocked stage as completed.

For unfinished work, follow the [development handoff contract](references/release-evidence-checklist.md#development-handoff)
for JSON fields, saving and resuming. Return its path or unsaved JSON to the user.

## Examples

- "Add `-i`/`-o` to Windows effects_demo": patch the argument/config layer, preserve SDK processing
  and add validation/cleanup. These are new application flags, not existing executable options.
- "Superres overwrites memory": inspect loaded frame geometry; allocate each output channel from
  `NVAFX_PARAM_NUM_SAMPLES_PER_OUTPUT_FRAME`.
- "Reset consecutive Linux clips": first complete Step 3.2's source comparison and confirm reset
  is supported for this release/effect/platform. Then use the bitmap reset call at clip boundaries,
  check its status and cleanup, and verify independence when runtime inputs are available.

## Troubleshooting

Use an available build record of the same unmodified source and toolchain to distinguish existing
errors from new ones. Without a comparable baseline, report the error's origin as unverified.
Correct the compile errors confirmed to be introduced by this change, then rebuild once in total
for that change, not once per error or file. If any error persists or another stage fails, stop
with diagnostics and recommend **ai4m-afx-sdk-troubleshoot**. Pre-existing compile errors or link failures take that diagnostic path without speculative retries. Always complete
Step 5 with the actual statuses: a failed build leaves execution **not run**; only an attempted
execution can be **run failed**. Do not edit SDK headers to make the application compile. Missing
runtime assets do not justify invented processing results.

## Limitations

Public headers and the matching sample determine implementable capabilities. File I/O and live
capture remain application work. Optional declarations in one supplied header are not universal
AFX 3.0 support. No shared-handle thread-safety or concurrent-call guarantee is established by
these sources; ask for the relevant contract before designing that use.

## References

Open the reference for the API path being changed.

| File | Open it when | It answers |
|---|---|---|
| `public-api-lifecycle.md` | Before SDK calls/review | Feature guards, status, geometry, reset, GPU and logging |
| `platform-and-audio.md` | Platform/build and I/O work | Native paths, input layout and companion models |
| `effect-selection.md` | Effect/chain selection | Modes, order, profiles and constraints |
| `release-evidence-checklist.md` | Verification | Sources, smoke tests and decoded WAV checks |
