---
name: ai4m-vfx-sdk-setup
description: "Use when installing or setting up the NVIDIA Video Effects (VFX) SDK: SDK Core, features and models from NGC, building the VFX SDK samples, Triton client setup, and a first smoke test. Not for running samples on the user's own media (ai4m-vfx-sdk-run), diagnosing errors after setup (ai4m-vfx-sdk-troubleshoot) or writing code (ai4m-vfx-sdk-dev)."
license: CC-BY-4.0 AND Apache-2.0
metadata:
  version: "1.3.1"
  author: "NVIDIA Video Effects SDK team"
  tags:
    - vfx-sdk
    - videofx-sdk
    - setup
    - install
---

# NVIDIA Video Effects (VFX) SDK Setup

Use only to install, complete or check a VFX SDK setup. For running the samples on the user's media,
diagnosing errors or writing code, use ai4m-vfx-sdk-run, ai4m-vfx-sdk-troubleshoot or ai4m-vfx-sdk-dev instead.

## Purpose

Take a machine from nothing, or from a partial install, to a working NVIDIA Video Effects (VFX) SDK: SDK
Core installed, the features and models the user needs, the public samples built, and one sample app run on
sample media to prove it works. Install steps change between releases, so this skill reads the current
documentation, the SDK's own install script and the samples README every time instead of keeping commands,
flags or versions of its own. It changes the system only after the user approves a plan, and it never
handles the user's NGC API key.
The SDK uses 'feature' and 'effect' interchangeably.

## Requirements

- **The user approves a plan before anything is downloaded, installed, built or started** (Plan step 3),
  unless the user explicitly says, in the request or later in the conversation, not to wait for approval
  (for example "don't wait for my approval"); the plan is shown either way. A request such as "set up the
  SDK for me" asks for that plan first; it is neither approval nor a waiver. Plan steps 1 and 2 (discovery)
  are read-only.
- An NVIDIA GPU and driver that the current VFX SDK documentation supports. This skill reports the GPU and
  driver it finds; it never installs or upgrades a driver or the CUDA Toolkit.
- An NGC API key that can download the VFX SDK, set by the user in their own environment as `NGC_CLI_API_KEY`
  or in their NGC CLI configuration. Never ask for, accept, repeat or store the key, even when the user offers
  it; if it is pasted anyway, do not use it, and suggest that the user regenerate it. If only `NGC_API_KEY` is
  set, offer to pass that variable, never its value, as `NGC_CLI_API_KEY` for the install command.
- Git, Git LFS, CMake and the platform build tools at the versions the samples README lists, plus FFmpeg
  (it provides `ffprobe`, which ai4m-vfx-sdk-run uses to check outputs) and any dependency the target app's
  README lists. If one is missing, say so in the plan; install it only if the user approves.
- Hand off to these skills by name; do not copy their content:
  - running the built sample apps on the user's own media → **ai4m-vfx-sdk-run**;
  - an error, crash or status code that completing the installation does not explain, or a sample that
    builds but fails → **ai4m-vfx-sdk-troubleshoot**;
  - writing, fixing or porting code that calls the SDK → **ai4m-vfx-sdk-dev**.
- When a step hands off to another skill that is not available here, do not do that skill's job from
  memory. Stop, name the skill that covers it, tell the user what is needed and why, and point them to the
  public documentation for that task: the VFX SDK documentation
  (`https://docs.nvidia.com/maxine/vfx/index.html`) or the samples README.

## Inputs

- **Required:** the user's request: a target effect, a sample app, or a setup to complete or check.
- **Optional:** the features (otherwise derived from the target app, or all for a general setup), whether
  Triton clients are needed, and an existing SDK or samples checkout to reuse. If one is not given, state the
  default in the plan.

## Instructions

### 0. Check scope first

Do this before inspecting the machine:

1. **Not about the VFX SDK** (for example choosing a CUDA version for another project): do not use this
   skill.
2. **Something else on the VFX SDK** (running the samples on the user's media, diagnosing an error, or
   writing code): **hand off now** to the matching skill listed under Requirements.
3. **Installing, completing or checking a VFX SDK setup**: **continue with Ask**.

### 1. Ask

Read what the user already gave you (OS, GPU, paths, error text) and do not ask for it again. Ask only for
what cannot be detected and changes the plan: whether Triton clients are needed, and which app, if the user
wants only one but names none. For a general setup (no effect or app named), don't ask for one: plan all
features and say the user can narrow them to one app's. Otherwise derive the features from the target app (its
README and its CMake file list the features it requires); never ask the user for feature package names. If the
user asks to check without changing anything, run only Plan steps 1 and 2 and report.

### 2. Plan

1. **Inspect the machine, read-only:** OS and CPU architecture (on Windows on Arm, read it from the OS, not
   the shell, which can report x64; run scripts in an ARM64 shell); GPU and driver (`nvidia-smi`); Git, Git
   LFS, CMake, FFmpeg and the build tools (on Windows, find Visual Studio with its installer's locator,
   `vswhere`, not `PATH`). If GPUs differ in architecture, ask which to target. Check for the NGC CLI and an
   NGC key (`NGC_CLI_API_KEY`, its configuration or `NGC_API_KEY`) without reading any value. Find an existing
   samples checkout and SDK, with its version and features: in the folders the user named, the session folder
   and its parents, the home folder, a samples build's CMake cache and the documented defaults (never search
   whole drives or read shell profiles such as `~/.bashrc`, which can hold keys). If none is found, ask before
   planning a new install.
2. **Read the current sources** for this release: the install pages of the VFX SDK documentation, the
   samples README (`https://github.com/NVIDIA-Maxine/VFX-SDK-Samples`) and the target app's README, and,
   once SDK Core is present, the feature install script's help and the features README in the SDK. For
   Triton, read the Triton-enabled SDK documentation (`https://docs.nvidia.com/maxine/triton/index.html`).
   Take commands, flags, accepted GPU values, install locations and version requirements (including any
   CUDA runtime the samples expect on this platform) from these sources, not from this skill. If a source
   cannot be read (for example no network), say so, give the order of steps (SDK Core, NGC access,
   features, samples with Git LFS, build, smoke test) and list the details still to confirm in the
   documentation. Mark them unconfirmed in the plan; run no step that depends on one.
3. **Present the plan, in two parts only, and wait.** Lead with what the user must do or decide: install the
   NGC CLI if missing (if it has no build for this platform, the user downloads SDK Core from its NGC page)
   and set up their NGC key with `ngc config set` in their own terminal, or as `NGC_CLI_API_KEY` where there
   is no CLI or this platform's feature installer needs it (never ask for the key; to create one, see
   `https://docs.nvidia.com/ngc/gpu-cloud/ngc-user-guide/index.html#generating-personal-api-key`), which GPUs
   to target, and whether to reuse an existing SDK (reuse it if current and complete; otherwise offer reuse or
   a fresh install, with a recommendation; a fresh install goes to the documented default, and replacing needs
   explicit approval). Then one line per step that changes the system (downloads, locations, the features,
   elevated rights, overwrites), the build and the smoke test. Put any finding in the step it changes, never
   in a summary or table.

   Warn if the downloads may not fit on the free disk (features bring models of several gigabytes per GPU
   architecture).

   Then wait for the user's approval or changes, unless the user waived the wait (Requirements).

### 3. Execute

Only after the plan is approved, run the steps the plan includes, in this order. Stop at the first one that
fails: a missing prerequisite goes back into the plan for the user to approve; anything else is handed off
as under Troubleshooting.

1. **SDK Core:** if the plan reuses an existing SDK, use its location and go to the next step. If the NGC CLI
   is missing and has a build for this platform, the user installs it with the Download CLI button on
   `https://org.ngc.nvidia.com/setup/installers/cli`, then runs `ngc config set` in their own terminal.
   Confirm the user's NGC key is set, then download SDK Core from NGC as the documentation describes and
   install it to the approved location. If the location already has files, inspect them first and never
   overwrite without approval. SDK Core contains no feature libraries or models.
2. **Features and models:** run the SDK's feature install script from its features folder with the approved
   features. Let the script detect the GPU; pass a GPU value only from the script's help. For GPUs of
   different architectures, install for each one the user targets (see the script's help). Use its list option
   when a feature name is uncertain. If script execution is blocked, ask before applying the process-scoped
   execution policy that the features README gives.
3. **Samples:** reuse the checkout the plan names, or clone the public samples repository; then run
   `git lfs install` and `git lfs pull`, since the sample media is stored with Git LFS.
4. **Build:** configure and build as the samples README says, passing the SDK location as `VFXSDK_ROOT`, and
   enable the Triton clients only if they are in the plan. On Linux, the samples' build script may install
   system packages: read the script and ask before it installs them (the SDK bundles the CUDA, TensorRT and
   cuDNN it checks for). CMake skips an app whose required features are missing; treat that as a missing
   feature, not a build failure. For a container build, build the image as the samples' Docker README says
   instead. Check Docker with `docker info`, not by probing its socket or searching the disk; if `docker` is
   missing or cannot reach its daemon, say so in the plan and point to the README's prerequisites.
5. **Triton server,** only if it is in the plan: install and start it as the Triton-enabled SDK
   documentation says, in a separate terminal or service, and record how it was started for the report.

### 4. Verify

Run one smoke test: the app the user named, otherwise a built app whose features are installed, on sample
media from the samples checkout, with file input and output only, writing the output outside the samples
checkout and the SDK folder. Read the app's options from its `--help` and README, use the environment its
generated wrapper script sets up, and never run webcam or display modes unless the user is present and asks
for it. For a Triton client, confirm that the server is reachable first. For GPUs of different architectures,
test each one installed, selecting it with `CUDA_VISIBLE_DEVICES`. Success means exit code 0, no SDK error in
the app's output, and an output file that is newer than the start of the run and decodes completely with the
expected size and frame count. If the smoke test fails, stop, record the command, exit code and the last lines
of output, and hand off to ai4m-vfx-sdk-troubleshoot.

### 5. Report

End with this report, every item included:

- what was installed, where, and which versions (SDK Core, features, samples commit);
- the samples build result, including any app CMake skipped and why;
- the smoke test: app, command, input, output path and result;
- how a Triton server was started, if one was;
- what the user still has to do, and the next skill to use (ai4m-vfx-sdk-run to process their own media,
  ai4m-vfx-sdk-dev to write code).

## Examples

- "Set up the VFX SDK so I can try background blur on Linux": inspect the machine, read the current
  documentation and the background blur app's README, plan SDK Core plus only the features that app needs,
  get approval, install, build, run the app on sample media, and report.
- "CMake skipped several apps": read which features each skipped app requires, plan installing only the
  missing ones, rebuild after approval, and run one of the newly built apps.
- "Check my setup but don't change anything": run discovery only, and report what is installed, what is
  missing and the smallest next step.

## Troubleshooting

This skill does not diagnose. If a step fails for a reason other than a missing prerequisite in the plan (a
download or authentication error, a build error, a crash, a status code), stop, record the exact command,
exit code and the last lines of output, and hand off to ai4m-vfx-sdk-troubleshoot.

## Limitations

- SDK Core contains no features or models; they come from the feature install script.
- The skill never installs or upgrades GPU drivers, the CUDA Toolkit, Docker or the NVIDIA Container
  Toolkit, and treats their versions as information.
- Anything the current documentation does not support on this machine (GPU, OS, driver) is reported as
  unsupported, not worked around.
