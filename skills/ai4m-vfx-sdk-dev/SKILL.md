---
name: ai4m-vfx-sdk-dev
description: "Use when writing, fixing, reviewing or porting C or C++ code that calls the NVIDIA Video Effects (VFX) SDK (NvVFX_* and NvCVImage_* functions): a new app, an effect added to an existing pipeline, or a CMake integration. Produces code checked against the installed headers and samples. Do not use for installing (ai4m-vfx-sdk-setup), diagnosing errors or wrong output (ai4m-vfx-sdk-troubleshoot) or running the sample apps without code (ai4m-vfx-sdk-run)."
license: CC-BY-4.0 AND Apache-2.0
metadata:
  version: "1.3.1"
  author: "NVIDIA Video Effects SDK team"
  tags:
    - vfx-sdk
    - videofx-sdk
    - cpp
    - api-integration
    - cmake
    - cuda
---

# NVIDIA Video Effects (VFX) SDK Development

## Purpose

Turn a request to add, fix, review or port NVIDIA Video Effects (VFX) SDK processing in C or C++ into code
that builds against the SDK installed on the user's machine and follows the API lifecycle. Many mistakes,
such as a selector the effect does not accept, the wrong pixel format or the wrong call order, still
compile and only fail at runtime, so this skill reads ground truth first — the installed headers and the
sample that already uses the same effect — and never writes an SDK call from memory. Frame input and
output stay separate from SDK logic, and the report says exactly how far the code was verified.

## Requirements

- **The user approves a plan before any code is written, built or run** (Plan step 5), unless the user
  explicitly says, in the request or later in the conversation, not to wait for approval (for example "don't
  wait for my approval"); the plan is shown either way. A request to write code, such as "write me an app
  that…", asks for that plan first; it is neither approval nor a waiver. Plan steps 1 to 4 (discovery) are
  read-only.
- SDK Core is installed, plus the feature for every effect the user wants (and its models, for effects
  that use model files). This skill does not install, download or repair anything. If the SDK or a feature
  header is missing, stop and hand off to the **ai4m-vfx-sdk-setup** skill; missing models only block running
  the code.
- A C++ toolchain and CMake at the versions the samples README asks for (on Windows, Visual Studio with
  the C++ desktop workload). The CUDA Toolkit is needed only if the user's own code calls CUDA.
- A checkout of the public VFX SDK samples whose version matches the installed SDK. SDK code is written
  only from the installed headers together with the matching sample (the sample app that uses the
  requested effect): if there is no checkout, or no sample uses the requested effect, stop and say so
  (ai4m-vfx-sdk-setup can get the samples).
- Hand off to these skills by name; do not copy their content:
  - what an `NvCV_Status` code or exit code means, why the SDK, its libraries or its models fail to load,
    or why the output is wrong → **ai4m-vfx-sdk-troubleshoot**;
  - running the built sample apps on media without writing code → **ai4m-vfx-sdk-run**;
  - installing SDK Core, features or models, or building the samples for the first time →
    **ai4m-vfx-sdk-setup**.
- When a step hands off to another skill that is not available here, do not do that skill's job from
  memory. Stop, name the skill that covers it, tell the user what is needed and why, and point them to the
  public documentation for that task: the VFX SDK documentation
  (`https://docs.nvidia.com/maxine/vfx/index.html`) or the samples README.

## Inputs

- **Required:** the user's request, the installed SDK Core and feature headers, and a samples checkout
  that matches the installed SDK.
- **Optional:** the target codebase, frame format and memory, CUDA stream and build system. If one is
  not given, state the default in the plan (Ask step).

## Instructions

### 0. Check scope first

Do this before searching for headers or samples:

1. **Not about the VFX SDK:** decline.
2. **No code change wanted:** the user only wants to run the sample apps, install something, or have an
   error or wrong output diagnosed. Write no code; say what this skill covers and hand off now to the
   matching skill listed under Requirements.
3. **Writing, fixing, reviewing or porting VFX SDK code,** including supplied code that produces wrong
   output: continue with Ask.

### 1. Ask

Read what the user already gave you (files, error text, the codebase) before asking.

**Settle these four** before writing code. Use what the user or their code already says; otherwise record
your assumption in the plan, where the user confirms it with the rest of the plan (Plan step 5):

- **Effects and order:** which effects, and in what order when chained.
- **Frame format and memory:** what frames look like where they enter and leave the SDK (format, bit
  depth, layout, CPU or GPU, pitch), and whether the resolution is fixed or varies.
- **Streams:** an existing CUDA stream or a new one; how many video streams are processed at once; and
  whether consecutive frames come from the same video.
- **Build system:** CMake or whatever the codebase uses, and where the code goes.

Ask about anything else only when it changes the code: the goal (new app, add to a pipeline, fix, review,
port), the error-handling convention (exceptions or status codes), threads, and frame input and output.
For frame input and output, offer OpenCV, as the samples use it, or the user's own decode and encode;
never add a library without the user's approval. For the rest, choose a default and state it in one line
in the plan.

### 2. Plan

1. **Detect the installed SDK and its features**, never assuming a version or a header path:
   [references/finding-ground-truth.md](references/finding-ground-truth.md) — *where are the headers,
   which versions are installed, and which sample shows this effect?*
2. **Find and read the matching sample for each effect.** Take the effect selector from the installed
   feature header, search the samples' apps folder for it, and read that app's setup, per-frame loop and
   teardown.
3. **Answer the effect questions.** [references/sdk-usage.md](references/sdk-usage.md), "Before coding" —
   *what are this effect's inputs and outputs, state, order, calls per frame, extra inputs, output validity
   and limits?* Answer each from the header and the sample, and put the answers in the plan.
4. **Check for version skew.** If the installed SDK or feature versions differ from what the samples or
   docs were written for, say so and prefer the installed headers. Do not upgrade anything here; if an
   upgrade is needed, say so and hand off to ai4m-vfx-sdk-setup.
5. **Present the plan and wait.** Before writing any code, show the user:
   - the four items from Ask (effects and order, frame format and memory, streams, build system), each
     marked as given by the user or as your assumption to confirm;
   - the SDK and feature versions found, any version skew, and the answers to the effect questions
     (steps 1, 3 and 4);
   - files to add or change, and where the SDK boundary sits (one adapter that owns effect handles,
     buffers and the CUDA stream; decode, encode and display outside it);
   - the buffer plan: format, component type, layout and memory space at each stage, and the staging
     buffer;
   - the CUDA stream, state-object and batching plan;
   - build changes ([references/project-setup.md](references/project-setup.md) — *how do I build it,
     find libraries and models at runtime, structure the code, and what must be disclosed?*);
   - every new dependency with its license; it is added to the project only after the user approves, and
     this skill never installs or downloads it;
   - how the result will be verified.

   Then wait for the user's approval or changes, unless the user explicitly said not to wait for approval
   (for example "don't wait for my approval").

### 3. Execute

Only after the plan is approved, or the user explicitly waived the wait, write code in the
user's workspace, never in this skill's folder.

#### 3.1 Rules for every file you write

- **Symbols:** every selector, enum value, range and signature you write must be found by searching the
  installed headers or the sample; if it is in neither, do not use it.
- **Synchronization:** synchronize with `NvVFX_CudaStreamSynchronize` before the host reads a
  transferred image (`references/sdk-usage.md`, "Reading on the host").
- **I/O isolation:** keep frame input and output behind a small interface so the SDK adapter can be
  reused with other decoders and encoders.
- **Existing files:** ask before overwriting a file in the user's workspace.

#### 3.2 SDK code

- Follow the lifecycle (create, set, load, run per frame, destroy) in the exact call order the matching
  sample uses.
- Check every call that returns `NvCV_Status`; what a status code means belongs to ai4m-vfx-sdk-troubleshoot.
- For what must be set before `Load`, and how state objects, batching, images, the `NvCVImage_Transfer`
  scale and CUDA streams work, see [references/sdk-usage.md](references/sdk-usage.md).

#### 3.3 Build and runtime

Reuse the samples' find module, and make the SDK and feature libraries and the models findable at
runtime, as in [references/project-setup.md](references/project-setup.md).

### 4. Verify

Before each step, confirm its inputs exist: headers found, a feature header for every effect, and models
present for effects that use model files. Stop at the first failure.

1. **Static check:** search the installed headers for every SDK symbol in the new code, list any that
   were not found, and fix them before building.
2. **Build:** configure and build as in `references/project-setup.md`. On failure, report the exact
   command, exit code and the last lines of output. Then:
   - compile errors in code this skill created or changed in this task: fix them and rebuild;
   - compile errors in the user's existing code, even if this skill's changes exposed them: report them
     and let the user decide;
   - after three failed rebuilds, or any other failure (for example a CMake configuration error or a
     missing library): stop and hand off as in Verify step 4 (On failure).
3. **Run:** use a representative input the user agrees to (a still image or a short clip), with file
   input and output only; never run webcam or display modes unless the user is present and asks for it.
   Success means all of:
   - exit code 0, and every SDK call returned success;
   - the output exists, is nonempty, is newer than the start of the run, and has the expected dimensions
     and format;
   - you or the user inspected the output and found no black, sheared or color-swapped frames.

   Running the matching sample on the same input (with the ai4m-vfx-sdk-run skill) gives a reference output
   to compare against.
4. **On failure:** record the failing call, its numeric status, the `NvCV_GetErrorStringFromCode` string
   and the SDK log if enabled, and hand off to ai4m-vfx-sdk-troubleshoot. Keep intermediates and logs for the
   hand-off; remove only other temporary files this run created.

### 5. Report

End with this report, every item included:

- Files written or changed, and the agreed architecture in two lines.
- Verification level, exactly one of: **generated only** (not compiled), **compiles** (built, not run),
  **run failed** (built, ran, checks failed) or **tested** (ran on a named input, exit code 0 captured,
  output path given, checks passed). Never claim more than happened.
- SDK and feature versions detected, and the header and sample files the code was checked against.
- Dependencies added or relied on, with their licenses.
- Anything unverified, unsupported or left unfinished, and the next step or hand-off.
- For a suspected SDK bug or an unsupported use case: first rule out integration mistakes
  (`references/sdk-usage.md`), and for a suspected bug check whether the matching sample fails the same
  way (ai4m-vfx-sdk-run). Then point the user to a public channel: the NVIDIA Developer Forums for questions
  and suspected SDK bugs, NVIDIA Enterprise Support if they have a support entitlement or the details are
  confidential, or a GitHub issue on the samples repository for problems in the samples themselves. Draft
  the post for the user; never post it for them. For a sanitized environment report, use the
  ai4m-vfx-sdk-troubleshoot skill.

## Examples

- "Add an effect to our pipeline; frames are NV12 on our CUDA stream": detect versions, answer the effect
  questions from the headers and samples for the new effect and any effect it is chained with, plan it on
  the existing CUDA stream with no new video library, get approval, implement, build, verify and report
  the verification level.
- "Review our VFX integration before we ship": find the installed headers and the matching sample first
  (Plan steps 1 and 2), check every SDK call against them, and check the transfer and run code against
  the "Always" rules in `references/sdk-usage.md` (`scale`, channel order, synchronization); list the
  findings, then fix them with approval.
- "Port our integration to the installed SDK": compare the user's calls with the installed headers and
  the matching sample, list what changed, then edit with approval.

## Troubleshooting

This skill does not diagnose failures. Apart from compile errors in the code it wrote (Verify step 2),
record the evidence as in Verify step 4 and hand off as listed under Requirements.

## Limitations

- Writes SDK code only for effects that a sample in the matching samples checkout already uses.
- Has no built-in list of effects or parameters: it follows the installed SDK release, so new effects and
  parameters are covered once their headers are installed and the matching samples checkout has a sample
  for them.

## References

Open these from `references/` in this skill's folder when the question comes up.

| File | Open it when | It answers |
|---|---|---|
| `finding-ground-truth.md` | Plan, before writing any SDK call | Where the headers are, which SDK and feature versions are installed, and which sample uses this effect |
| `sdk-usage.md` | Plan (effect questions), Execute (SDK code) and when reviewing SDK code | The seven questions to answer for each effect, the rules that always apply (lifecycle, status checks, images, `NvCVImage_Transfer` scale), and the cases that only apply to some integrations (batching, chaining and async, multiple GPUs or threads, YUV, Triton) |
| `project-setup.md` | Plan (dependencies) and Execute (build and runtime) | How to build with the samples' find module, find libraries and models at runtime, structure the code, and disclose dependencies and their licenses |
