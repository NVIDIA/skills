---
name: ai4m-ar-sdk-run
description: "Use when running NVIDIA Augmented Reality (AR) SDK sample apps on videos without code. Not for install (ai4m-ar-sdk-setup), code (ai4m-ar-sdk-dev) or errors (ai4m-ar-sdk-troubleshoot)."
license: CC-BY-4.0 AND Apache-2.0
metadata:
  version: "1.2.1"
  author: "NVIDIA Augmented Reality SDK team"
  tags:
    - ar-sdk
    - run
    - sample-apps
    - video
    - media-processing
---

# NVIDIA Augmented Reality (AR) SDK: Run the Sample Apps on Your Media

## Purpose

Turn a plain-English media request into validated output files (a processed video, tracking data, or both).
The skill finds out which AR-SDK-Samples apps are built on this machine, reads what each one can do from its
README and `--help` output (and its argument parser when needed), picks the app and options (or a chain of
apps), runs them on the user's files, checks that every output has the requested properties, and reports
where the outputs are and how to reproduce them. It keeps no list of apps, options or versions; it discovers
them from the checkout, the build and the installed SDK every time.

## Requirements

- A checkout of the public samples (`https://github.com/NVIDIA-Maxine/AR-SDK-Samples`) built per its
  README, on the host or into a container image with the samples' Docker scripts, with the SDK Core and the
  needed features installed. If the SDK, a feature, a model or a built app is missing, stop and use the
  **ai4m-ar-sdk-setup** skill.
- An NVIDIA GPU visible to the system. A display or webcam is **not** required; this skill runs file-in,
  file-out, unless the user is present and explicitly asks for a live window.
- A media probe for validation: `ffprobe` on `PATH` or in the samples or SDK, otherwise the fallbacks in
  `references/output-validation.md`. Say which one was used. Do not install one; use what is present.
- A parser for data outputs already on the machine; say which one was used, and do not install one.
- `ffmpeg`, only if the plan needs a conversion or finishing stage. If a planned stage needs it and it is
  not installed, say so in the plan, with what cannot be done without it, and ask whether to proceed
  without those stages or install it first with ai4m-ar-sdk-setup. This skill does not install it. If the user
  goes ahead without it, report the affected properties as not met or not fully validated.
- This skill does **not**: install or build anything (ai4m-ar-sdk-setup), write or review integration code
  (ai4m-ar-sdk-dev), or diagnose failures, status codes or performance (ai4m-ar-sdk-troubleshoot). It never starts
  or stops a service, edits the samples source, or writes into the skill folder or the samples checkout.
- Secrets: never ask for, accept, repeat or store an API key or other secret, even when the user offers
  one. Downloading features or models needs a key, so that belongs to ai4m-ar-sdk-setup, with the key set in
  the user's own environment; carry on with the rest of the request. If a key is pasted anyway, do not use
  it, and suggest that the user regenerate it. Do not print or copy whole environments (`env`, `set`,
  `Get-ChildItem env:`) into logs, stage scripts or the report; copy only the variables the wrapper sets.
- When a step hands off to another skill that is not available here, do not do that skill's job from
  memory. Stop, name the skill that covers it, tell the user what is needed and why, and point them to the
  public documentation for that task: the AR SDK documentation
  (`https://docs.nvidia.com/maxine/ar/index.html`) or the samples README.

## Inputs

| Input | Required | Where it comes from, or the default |
|---|---|---|
| Media file(s) or folder | Required | The request; for a demo, the sample media that ships with the samples checkout |
| Audio or side files | Optional | The request, when the app's README needs them; never made up |
| Effect(s) and their order | Required | The request; ask if the goal is vague |
| Output requirements (size, frame rate, format, audio) | Optional | The request; otherwise the input's own properties |
| Output location | Optional | The request; otherwise a new `ar-runs/<timestamp>/` run folder (Ask step) |
| Priority when two apps fit (quality, speed, look) | Optional | The request; otherwise asked during planning |
| Samples build or container image | Optional | Discovered from the machine; ask only if it cannot be found |
| Permission to run without waiting for approval | Optional | Only an explicit statement from the user; the default is to wait (Plan step 9) |

Precedence: values stated in the request come first, then answers already given in the conversation, then
what discovery finds on the machine. Ask only for what is still missing, and never for something that can be
measured.

## Instructions

### 1. Ask

Extract from the request, and ask only for what cannot be defaulted. Never ask for something you can
measure (resolution, frame rate, duration): probe it, or read it from the file header or the app's output.

- **Input:** the file(s) or folder. Resolve each path and confirm it exists and is nonempty. If the user
  wants a demo ("show me what it does") or has no media of their own, use the sample media that ships with
  the samples checkout for that app (its wrapper names the file) and say so; otherwise ask for an input.
  Live camera input needs the user present; ask before planning it.
- **Audio and side files:** some apps also need audio tracks or another app's data file (the README says
  which); confirm each exists and ask for any that is missing.
- **Effect(s) and order:** what should change. If the goal is vague ("make it look better"), ask which
  outcome they want before choosing, offering a few concrete options that the built apps can deliver.
- **Data or video:** a data file, a video, or both.
- **Output requirements:** format, resolution, frame rate, and whether audio must be kept. Default to the
  input's properties for anything not stated.
- **Output location:** if the user names an output file or folder, use it as given, unless it is inside
  the samples checkout, the SDK folder or this skill's folder; then say why and propose the run folder.
  Otherwise create a new
  run folder, `ar-runs/<timestamp>/`, in the folder the session started in (not wherever the shell has
  moved to during discovery); if that folder is inside the samples checkout or the SDK folder, create it
  next to the first input file instead, and if that is also inside one of them, ask. The run folder holds
  intermediates, logs and stage scripts, and the outputs unless the user named another place. Default
  output names are `<input-stem>_<effect>.<ext>`; if a name exists, add a numeric suffix. Overwriting an
  existing file needs the user's explicit approval. Never write into the samples checkout, the SDK folder
  or this skill's folder. The plan shows every output path before anything runs.

### 2. Plan

Do the discovery read-only and only as deep as the request needs, then present one plan. Read-only means
reading files, listing folders and running `--help`; never run a wrapper script, or an app on real input,
before the plan is approved. Run each check once and reuse its result. Stop at the first blocker that rules
out the request (for example no samples checkout, or no built app or container image for it): report what
was checked and what is missing, hand off, and skip the remaining steps.

1. **Platform.** Detect OS and CPU architecture, and check that an NVIDIA GPU is visible. If none is,
   stop and hand off to ai4m-ar-sdk-troubleshoot with what the check printed.
2. **Find the built apps.** Locate the samples checkout (in the folders the user named, the session folder and
   its parents, and the home folder; ask rather than search anywhere else (never `find /`) or read shell
   profiles such as `~/.bashrc`, which can hold keys), then the build output.
   Derive the location from the build itself, not from memory or README examples: on Windows, the build
   folder is the one whose `CMakeCache.txt` points at the checkout; on Linux, read `build_samples.sh` for
   its install-directory option and default. Search for executables, not folders: a folder without an
   executable means the app was skipped, and one folder may hold several executables
   (`references/running-apps.md`). Note
   `<ARSDK_ROOT>` (the `ARSDK_ROOT` entry in `CMakeCache.txt`) and the SDK version from its version
   header, for the report. If no host build is found, check whether the samples were built into a
   container image (the checkout's Docker scripts, the local image list, or the user saying so) before
   handing off to ai4m-ar-sdk-setup; to run in a container, follow `references/running-apps.md`.
3. **Find the candidates.** Open `references/choosing-an-app.md` and use its table to turn the request into
   effect names. Then search the full text of every built app's README for those names, not just the app
   names and headlines: an app can offer an effect as one of its modes, so more than one app may match.
   Read the READMEs that match. If the app the request needs has no executable, compare the
   installed features and their versions with what the app's `CMakeLists.txt` requires (the way
   `cmake/FindARSDK.cmake` reads them), then stop and hand off to **ai4m-ar-sdk-setup** with what is missing.
   Check a built app the same way: installed features can change after the build.
4. **Choose the app.** When more than one built app could do the job and the choice changes what the user
   gets (quality vs speed, the look, a workaround), let the user choose: list the options with a one-line
   trade-off each and say which you recommend. Skip the question if the user already stated a priority or
   asked you to pick. Make purely technical choices yourself (which app reads the input, an option an app
   ignores) and state them in the plan.
5. **Read the chosen app's options.** Run its `--help` with the wrapper's environment; the README is the
   cross-check. Read the argument parser in the app's source (the flag-parsing function and the checks in
   `main`) only when the two disagree or a value you need is unclear; the parser then decides. Record
   required options, defaults and limits from these sources, not from this skill, and turn the request into
   option values (`references/choosing-an-app.md`).

   Read the `--help` text even when it exits nonzero, and record the options for file input, closed windows
   and output names. Apps often ignore unknown options silently: use only names the parser accepts.
6. **Probe the input** (codec, resolution, frame rate, frame count, bit depth, audio) and check it against
   the app's constraints. Plan a conversion stage if the app cannot read it
   (`references/output-validation.md`).

   Probe audio tracks and side files too, and check that each input is a kind the app reads.
7. **Design the chain** if more than one stage is needed: order, intermediate files in the run folder,
   format conversions, disk space (`references/chaining.md`). Whenever you describe the stages, including in
   a report that stops early, give the reason for their order in one sentence.
8. **Server-based clients:** if the user wants inference on a Triton server, plan the readiness check in
   `references/triton-clients.md`. Never start, stop or reconfigure a server. These clients do not run in
   the samples' container: with only a container build, say a host build is needed (ai4m-ar-sdk-setup) or offer
   the local app if it fits. If a readiness check fails, stop, report it and offer the local app.
9. **Present the plan and wait.** Before running anything, show a short plan in plain words: first any
   choice the user must make, then one line per stage (app, key settings, expected output), the output
   folder, and anything unusual (overwrites, lossy transcodes, large intermediates, long runs,
   intermediates to delete). Show full commands and the list of checks only if the user asks. Then wait
   for the user's go-ahead or changes. Proceed without waiting only if the user explicitly says, in the
   request or later in the conversation, not to wait for approval (for example "don't wait for my
   approval, just run it"); the plan is shown either way. A request to process a file, such as "track the
   face in this clip", asks for this plan first; it is neither approval nor a waiver.

   Even with a waiver, each of these still needs the user's explicit approval at the step that needs it:
   overwriting a file, elevated privileges, and an execution-policy bypass. If the user declines, stop and
   report.

### 3. Execute

Only after the plan is approved, run stage by stage. For each stage:

1. **Before:** every path the app reads (the input, a model folder) exists and is nonempty; the output path is
   free (or overwrite was approved); there is room for the expected output; note the start time.
2. **Run the executable with the wrapper's environment, not the wrapper itself.** The generated wrapper
   scripts are demos: they hard-code sample inputs and may open a window or a camera. Write a small stage
   script into the run folder that copies the wrapper's environment setup and calls the app with the
   user's arguments and absolute paths (`references/running-apps.md`). Never pass camera or on-screen
   display options in an unattended run.

   Create the output folder first, and pass the file-input and output options explicitly: some apps fall
   back to a camera or a window without them.
3. **Capture** the exit code and the full output into a log in the run folder. Read exit codes in a shell
   that reports them faithfully (see `references/running-apps.md`).
4. **Success** means all of: exit code zero; no usage text and no "flag ignored" message in the output;
   every expected output file exists, is nonempty and is newer than the start time. A zero exit code alone
   is not success.

   Find the outputs by listing the output folder (names can gain suffixes); an empty file is a failure
   unless the selected mode is documented not to produce it.
5. **On failure, stop**, apart from the single retry the Troubleshooting table allows for that failure.
   Do not run dependent stages. Keep intermediates and logs. Record the exact command,
   the exit code and the output tail (the last few dozen lines) for the report.

### 4. Verify

For every final output, and each intermediate before the next stage reads it, check that:

- it exists, is nonempty and was written by this run;
- it decodes from start to end (a file that exists but cannot be decoded is a failure);
- its properties match the plan: resolution, frame rate, frame count, duration, codec and pixel format,
  bit depth and HDR tags where relevant, and any companion files the app writes;
- a data file parses from the first record to the last, has the expected record count, and holds plausible
  values;
- the effect actually happened: check the app's output for the mode it used; an output identical to the
  input is suspect, not proof of failure;
- audio is present, if the user required it.

Derive the expected values and run the checks as described in `references/output-validation.md`. A mismatch
is reported as a failed check with the measured and expected values; the request is not complete unless the
user accepts the difference. If a check cannot be run (for example no available tool can decode the
file), report the output as **not fully validated**, never as passed: list the checks that could not be run
and why, and let the user decide whether to accept it. Until they do, the request is not complete and
intermediates are kept.

Tracking accuracy is beyond these checks: always report it as not validated, and offer frames to review.

### 5. Report

On success, give a short summary: the output path, whether every check passed (or which did not),
anything the user should look at, and where the stage scripts and logs are. Give measured values, commands
and the SDK version if the user asks.

On failure or partial success, report which stage failed, the exact command, the exit code, the output
tail, what was produced and what was not run, and state clearly that the request is **not** complete. Then
hand off: a missing SDK, feature, model, build or server goes to **ai4m-ar-sdk-setup**; anything else (an SDK
status, a crash, a server that is up but failing) goes to **ai4m-ar-sdk-troubleshoot** with the command, exit
code and output tail. End each hand-off with a question, so a later "go ahead" is not read as approval for
another skill.

Cleanup: after the final output validates, and only if the approved plan said so, delete the files this
run created under `<run folder>/intermediate/`; keep the logs and stage scripts, which the report points
to. Never delete or modify the user's inputs or any file this run did not create.

## Examples

These show the shape of the work; apps and options always come from discovery.

- **"Give me the dancer's joints in this clip as data."** Find the built app whose README writes that data
  from a file, plan one stage writing `ar-runs/<timestamp>/clip_pose.jsonl`, run it through a stage script,
  and verify one parsed record per input frame.
- **"Make the person in talk.mp4 say what is in speech.wav, and keep the sound."** Convert, run the app,
  re-attach the driving audio (`references/chaining.md`).
- **"Make me look at the camera," but no app for it is built.** Stop after discovery, name what is missing,
  and hand off to ai4m-ar-sdk-setup.

## Troubleshooting

This skill does not diagnose. When a stage fails, it stops and hands off with evidence:

| Situation | Next step |
|---|---|
| App not built, feature or model missing, no server installed | Hand off to ai4m-ar-sdk-setup |
| Usage text, an ignored-option message, or a bad path or format | Fix the command from `--help` and the parser, tell the user what changed, retry once, then hand off to ai4m-ar-sdk-troubleshoot |
| A camera or window opened | Stop it, add the file-input and display options, tell the user, retry once |
| The app exits at once with no output | Compare the stage script's environment with the wrapper's, fix it, retry once, then hand off to ai4m-ar-sdk-troubleshoot |
| Any other error, a crash, or a server that is up but failing | Hand off to ai4m-ar-sdk-troubleshoot with the command, exit code and output tail |
| Exit code zero but the output is missing, empty, does not decode or shows no effect | Report the stage as failed; hand off to ai4m-ar-sdk-troubleshoot |

## Limitations

- The sample apps are demonstrations, not transcoders. Expect to add separate steps for audio, container
  metadata, bit depth or file size when the user cares about them; `references/output-validation.md` says
  how to check what the installed apps preserve.
- Live camera and on-screen modes need a person at the keyboard to quit them; run them only when the user
  is present and asks.
- Anything the built apps cannot do is reported as unsupported. Custom processing belongs to ai4m-ar-sdk-dev.

## References

Open these from `references/` in this skill's folder when the question comes up.

| File | Open it when you need to know |
|---|---|
| `choosing-an-app.md` | Which effect the user's words mean, which app fits when several could, and how to turn the request into option values |
| `running-apps.md` | How to find built apps, run one on the user's files with its wrapper's environment or inside the samples' container image, and decide what to do after the run |
| `output-validation.md` | How to probe inputs and validate outputs with or without `ffprobe`, and how to derive the expected properties |
| `chaining.md` | How to order multi-step requests, handle intermediates and conversions, and stop safely |
| `triton-clients.md` | How to confirm a Triton server and its models are ready before running a server-based client |
