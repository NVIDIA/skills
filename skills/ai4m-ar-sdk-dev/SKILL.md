---
name: ai4m-ar-sdk-dev
description: "Use when writing or reviewing C or C++ code calling the NVIDIA Augmented Reality (AR) SDK. Not for install (ai4m-ar-sdk-setup), sample runs (ai4m-ar-sdk-run) or errors (ai4m-ar-sdk-troubleshoot)."
license: CC-BY-4.0 AND Apache-2.0
metadata:
  version: "1.2.1"
  author: "NVIDIA Augmented Reality SDK team"
  tags:
    - ar-sdk
    - cpp
    - api-integration
    - cmake
    - cuda
---

# NVIDIA Augmented Reality (AR) SDK Development

## Purpose

Turn a request to add, fix, review or port NVIDIA Augmented Reality (AR) SDK processing in C or C++ into code
that builds against the SDK installed on the user's machine and follows the API lifecycle. Many mistakes,
such as a misspelled property key or one the feature does not accept, the wrong pixel format or the wrong
call order, still compile and only fail at runtime, so this skill reads ground truth first — the installed
headers and the sample that already uses the same feature — and never writes an SDK call or a property key
from memory. Frame input and output stay separate from SDK logic, and the report says exactly how far the
code was verified.

## Requirements

- **The user approves a plan before any code is written, built or run** (Plan step 5), unless the user
  explicitly says, in the request or later in the conversation, not to wait for approval (for example "don't
  wait for my approval"); the plan is shown either way. A request to write code, such as "write me an app
  that…", asks for that plan first; it is neither approval nor a waiver. Plan steps 1 to 4 (discovery) are
  read-only.
- SDK Core is installed, plus every feature the user wants and its models. This skill does not install,
  download or repair anything. If the SDK or a feature header is missing, stop and hand off to the
  **ai4m-ar-sdk-setup** skill; missing models only block running the code.
- A C++ toolchain and CMake at the versions the samples README asks for (on Windows, Visual Studio with
  the C++ desktop workload). The CUDA Toolkit is needed only if the user's own code calls CUDA.
- A checkout of the public AR SDK samples whose version matches the installed SDK. SDK code is written
  only from the installed headers together with the matching sample (the sample app that uses the
  requested feature): if there is no checkout, or no sample uses the requested feature, stop and say so
  (ai4m-ar-sdk-setup can get the samples).
- Hand off to these skills by name; do not copy their content:
  - what an `NvCV_Status` code or exit code means, why the SDK, its libraries or its models fail to load,
    or why the output is wrong → **ai4m-ar-sdk-troubleshoot**;
  - running the built sample apps on media without writing code → **ai4m-ar-sdk-run**;
  - installing SDK Core, features or models, or building the samples for the first time →
    **ai4m-ar-sdk-setup**.
- Secrets: never ask for, accept, repeat or store an API key or other secret, even when the user offers
  one. Downloading features or models needs a key, so that belongs to ai4m-ar-sdk-setup, with the key set in
  the user's own environment. If a key is pasted anyway, do not use it, and suggest that the user regenerate
  it. Do not print or copy whole environments into code, logs or the report.
- When a step hands off to another skill that is not available here, do not do that skill's job from
  memory. Stop, name the skill that covers it, tell the user what is needed and why, and point them to the
  public documentation for that task: the AR SDK documentation
  (`https://docs.nvidia.com/maxine/ar/index.html`) or the samples README.

## Inputs

| Input | Required | Where it comes from, or the default |
|---|---|---|
| The user's request | Required | The user |
| The installed SDK Core and feature headers | Required | Discovered read-only (Plan step 1) |
| A samples checkout that matches the installed SDK | Required | Discovered read-only; ask only if it cannot be found |
| The target codebase and build system | Optional | The user's workspace; otherwise a new CMake project |
| Frame format and memory | Optional | The user's code; otherwise the matching sample's format |
| CUDA stream | Optional | The user's code; otherwise one new stream |
| Permission to proceed without waiting | Optional | Only an explicit statement from the user; the default is to wait |

Precedence: what the request states comes first, then answers already given in the conversation, then what
the user's code shows, then what discovery finds on the machine. If an optional input is not given, state
the default in the plan (Ask step).

## Instructions

### 0. Check scope first

Do this before searching for headers or samples:

1. **Not about the AR SDK:** decline.
2. **No code change wanted:** the user only wants to run the sample apps, install something, or have an
   error or wrong output diagnosed. Write no code; say what this skill covers and hand off now to the
   matching skill listed under Requirements.
3. **Writing, fixing, reviewing or porting AR SDK code,** including supplied code that produces wrong
   output: continue with Ask. A review also runs Plan steps 1 to 4 before writing any finding. Before
   saying that the SDK or the samples are missing, search the places `references/finding-ground-truth.md`
   lists, and name them in the reply.

### 1. Ask

Read what the user already gave you (files, error text, the codebase) before asking.

**Settle these four** before writing code. Use what the user or their code already says; otherwise record
your assumption in the plan, where the user confirms it with the rest of the plan (Plan step 5):

- **Features and order:** which features, and in what order when chained (for example boxes or landmarks
  from one feature as the input of the next).
- **Frame format and memory:** what frames look like where they enter and leave the SDK (format, bit
  depth, layout, CPU or GPU, pitch), whether the resolution is fixed or varies, and any non-image input the
  feature needs (audio, camera parameters, boxes from the user's own tracker).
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
   which versions are installed, where do property keys come from, and which sample shows this feature?*
2. **Find and read the matching sample for each feature.** Take the feature ID from the installed
   feature header, search the samples' apps folder for it, and read that app's setup, per-frame loop and
   teardown, including the helper source files the app is built from.
3. **Answer the feature questions.** [references/sdk-usage.md](references/sdk-usage.md), "Before coding" —
   *what are this feature's inputs and outputs, state, order, calls per frame, extra inputs, output validity
   and limits?* Answer each from the header and the sample, and put the answers in the plan.
4. **Check for version skew.** If the installed SDK or feature versions differ from what the samples or
   docs were written for, say so and prefer the installed headers. Do not upgrade anything here; if an
   upgrade is needed, say so and hand off to ai4m-ar-sdk-setup.
5. **Present the plan and wait.** Before writing any code, show the user:
   - the four items from Ask (features and order, frame format and memory, streams, build system), each
     marked as given by the user or as your assumption to confirm;
   - the SDK and feature versions found, any version skew, and the answers to the feature questions
     (steps 1, 3 and 4);
   - files to add or change, and where the SDK boundary sits (one adapter that owns feature handles,
     buffers and any CUDA stream it creates, while a stream the caller passes in stays the caller's;
     decode, encode and display outside it);
   - the buffer plan: format, component type, layout and memory space at each stage, the staging
     buffer, and how each output array is sized;
   - every property key the code will set or read, with the sample file or documentation page it came from;
   - the CUDA stream, temporal-state and batching plan;
   - build changes ([references/project-setup.md](references/project-setup.md) — *how do I build it,
     find libraries and models at runtime, structure the code, and what must be disclosed?*);
   - every new dependency with its license; it is added to the project only after the user approves, and
     this skill never installs or downloads it;
   - how the result will be verified.

   Then wait for the user's approval or changes, unless the user explicitly said not to wait for approval
   (for example "don't wait for my approval").

   Even with a waiver, each of these still needs the user's explicit approval at the step that needs it:
   overwriting a file, adding a dependency, and elevated privileges. If the user declines, stop and report.

### 3. Execute

Only after the plan is approved, or the user explicitly waived the wait, write code, build folders and
outputs in the user's workspace, never in the samples checkout, the SDK folder or this skill's folder.
Build and run from the workspace, and read the SDK and the samples by absolute path rather than changing
into their folders: a compiler creates temporary files in its working directory.

#### 3.1 Rules for every file you write

- **Symbols:** every function, feature ID, enum value and signature you write must be found by searching
  the installed headers or the sample, and every property key, with the accessor used for it, in the
  matching sample or the feature's properties page in the AR SDK documentation; if it is in neither, do not
  use it. The key macros accept any name, so a misspelled key compiles.
- **Buffer lifetime:** the feature reads and writes the images, structures and arrays you bind through the
  pointers you passed; keep each one allocated and in place until the last `NvAR_Run` that uses it
  (`references/sdk-usage.md`).
- **Synchronization:** synchronize with `NvAR_CudaStreamSynchronize` before the host reads results or a
  transferred image (`references/sdk-usage.md`, "Reading on the host").
- **I/O isolation:** keep frame input and output behind a small interface so the SDK adapter can be
  reused with other decoders and encoders.
- **Existing files:** ask before overwriting a file in the user's workspace.
- **Known flaws:** never deliver code you know is wrong; fix it first, or leave that part out and say so.

#### 3.2 SDK code

- Follow the lifecycle (create, set, load, run per frame, destroy) in the exact call order the matching
  sample uses, except teardown, which follows `references/sdk-usage.md` (samples differ in teardown order).
- Check every call that returns `NvCV_Status`; what a status code means belongs to ai4m-ar-sdk-troubleshoot.
- For what must be set before `Load`, and how output arrays, delayed outputs, batching, images, the
  `NvCVImage_Transfer` scale and CUDA streams work, see [references/sdk-usage.md](references/sdk-usage.md).

#### 3.3 Build and runtime

Reuse the samples' find module, and make the SDK and feature libraries and the models findable at
runtime, as in [references/project-setup.md](references/project-setup.md).

### 4. Verify

Before each step, confirm its inputs exist: headers found, and a feature header and models for every
feature. Stop at the first one that is missing.

1. **Static check:** search the installed headers for every SDK symbol in the new code, and the matching
   sample or documentation page for every property key; list any that were not found. Then check the new
   code against every "Always" rule in `references/sdk-usage.md`, as a review would: a run may not reveal
   a wrong element size, teardown order or channel order. Fix what you find before building. A symbol or
   key that is in none of these sources is not used; if the approved plan needs it, stop and tell the user
   (a missing feature goes to ai4m-ar-sdk-setup).
2. **Build:** configure and build as in `references/project-setup.md`. On failure, report the exact
   command, exit code and the last lines of output. Then:
   - compile or link errors in code or build files this skill created or changed in this task: fix them and
     rebuild;
   - compile errors in the user's existing code, even if this skill's changes exposed them: report them,
     leave that code and your own changes as they are, and let the user decide;
   - never work around a failure by changing the approved plan (another generator, a build folder
     outside the workspace, a drive mapping, an environment or system setting), even with a waiver:
     report the failure, the change you propose and why, and wait for the user's approval;
   - after three failed rebuilds, or any other failure (for example a CMake configuration error, a link error
     your build files do not explain or a missing library): stop and hand off as in Verify step 4 (On
     failure).
3. **Run:** use a representative input the user agrees to (a still image or a short clip, and audio when
   the feature needs it), with file input and output only; never run webcam or display modes unless the
   user is present and asks for it. Read exit codes in PowerShell or cmd on Windows; POSIX shells such as
   Git Bash can misreport them. Success means all of:
   - exit code 0, and every SDK call returned success;
   - the output exists, is nonempty, is newer than the start of the run, and has the expected dimensions
     and format;
   - you or the user inspected the output and found the expected number of results (boxes, points,
     angles, coefficients), valid by the plan's "Output validity" answer and consistent with the input,
     and no black, sheared or color-swapped frames in output images. No detections on an input without a
     face or person proves the lifecycle, not the feature.

   Running the matching sample on the same input (with the ai4m-ar-sdk-run skill) gives a reference output
   to compare against.
4. **On failure:** record the failing call, its numeric status, the `NvCV_GetErrorStringFromCode` string
   and the SDK log if enabled, and hand off to ai4m-ar-sdk-troubleshoot. Keep intermediates and logs for the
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
  way (ai4m-ar-sdk-run). Then point the user to a public channel: the NVIDIA Developer Forums for questions
  and suspected SDK bugs, NVIDIA Enterprise Support if they have a support entitlement or the details are
  confidential, or a GitHub issue on the samples repository for problems in the samples themselves. Draft
  the post for the user; never post it for them. For a sanitized environment report, use the
  ai4m-ar-sdk-troubleshoot skill.

## Examples

- "Add a feature to our pipeline; frames are NV12 on our CUDA stream": detect versions, answer the feature
  questions from the headers and samples for the new feature and any feature it is chained with, plan it on
  the existing CUDA stream with no new video library, get approval, implement, build, verify and report
  the verification level.
- "Review our AR integration before we ship": find the installed headers and the matching sample first
  (Plan steps 1 to 4), check every SDK call and property key against them, and check the binding, transfer
  and run code against the "Always" rules in `references/sdk-usage.md` (element sizes, buffer lifetime,
  channel order, synchronization); list the findings, then fix them with approval.
- "Port our integration to the installed SDK": compare the user's calls and property keys with the
  installed headers and the matching sample, list what changed, then edit with approval.

## Troubleshooting

This skill does not diagnose failures. Apart from compile errors in the code it wrote (Verify step 2),
record the evidence as in Verify step 4 and hand off as listed under Requirements.

## Limitations

- Writes SDK code only for features that a sample in the matching samples checkout already uses.
- Has no built-in list of features or properties: it follows the installed SDK release, so new features
  and properties are covered once their headers are installed and the matching samples checkout has a
  sample for them.
- Writes code only against the headers of the platform it will build on; some functions are declared for
  one platform only.

## References

Open these from `references/` in this skill's folder when the question comes up.

| File | Open it when | It answers |
|---|---|---|
| `finding-ground-truth.md` | Plan, before writing any SDK call or property key | Where the headers are, which SDK and feature versions are installed, where property keys come from, and which sample uses this feature |
| `sdk-usage.md` | Plan (feature questions), Execute (SDK code) and when reviewing SDK code | The seven questions to answer for each feature, the rules that always apply (lifecycle, property keys, element sizes, buffer lifetime, status checks, images, `NvCVImage_Transfer` scale), and the cases that only apply to some integrations (batching, chaining and async, delayed outputs, multiple GPUs or threads, YUV, Triton) |
| `project-setup.md` | Plan (dependencies) and Execute (build and runtime) | How to build with the samples' find module and the SDK's proxy sources, find libraries and models at runtime, structure the code, and disclose dependencies and their licenses |
