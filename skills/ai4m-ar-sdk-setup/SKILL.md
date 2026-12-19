---
name: ai4m-ar-sdk-setup
description: "Use when installing the NVIDIA Augmented Reality (AR) SDK, features and models, or building samples. Not for runs (ai4m-ar-sdk-run), code (ai4m-ar-sdk-dev) or errors (ai4m-ar-sdk-troubleshoot)."
license: CC-BY-4.0 AND Apache-2.0
metadata:
  version: "1.2.1"
  author: "NVIDIA Augmented Reality SDK team"
  tags:
    - ar-sdk
    - augmented-reality-sdk
    - setup
    - install
---

# NVIDIA Augmented Reality (AR) SDK Setup

Use only to install, complete or check an AR SDK setup. For running the samples on the user's media,
diagnosing errors or writing code, use ai4m-ar-sdk-run, ai4m-ar-sdk-troubleshoot or ai4m-ar-sdk-dev instead.

## Purpose

Take a machine from nothing, or from a partial install, to a working NVIDIA Augmented Reality (AR) SDK: SDK
Core installed, the features and models the user needs, the public samples built, and one sample app run on
sample media to prove it works. Install steps change between releases, so this skill reads the current
documentation, the SDK's own install script and the samples README every time instead of keeping commands,
flags or versions of its own. It changes the system only after the user approves a plan, and it never
handles the user's NGC API key.
The SDK uses 'feature' and 'effect' interchangeably.

## Requirements

- **The user approves a plan before anything is downloaded, installed, configured, built or started** (Plan
  step 3), unless the user explicitly says, in the request or later in the conversation, not to wait for
  approval (for example "don't wait for my approval"); the plan is shown either way. A request such as "set up
  the SDK for me" asks for that plan first; it is neither approval nor a waiver. Plan steps 1 and 2
  (discovery) are read-only.
- An NVIDIA GPU and driver that the current AR SDK documentation supports. This skill reports the GPU and
  driver it finds; it never installs or upgrades a driver or the CUDA Toolkit.
- An NGC API key that can download the AR SDK, set by the user in their own environment as `NGC_CLI_API_KEY`
  or, where this platform's feature installer reads it, in their NGC CLI configuration. Never ask for, accept,
  repeat or store the key, even when the user offers it; if it is pasted anyway, do not use it, and suggest
  that the user regenerate it. If only `NGC_API_KEY` is set, offer to pass that variable, never its value, as
  `NGC_CLI_API_KEY` for the install command.
- Check only whether the key is set, never its value (PowerShell `[bool]$env:NGC_CLI_API_KEY`; bash
  `[ -n "${NGC_CLI_API_KEY:-}" ] && echo set`). Never put the value on a command line, in a script or log, and
  never print or copy whole environments (`env`, `set`, `Get-ChildItem env:`).
- Git, Git LFS, CMake and the platform build tools at the versions the samples README lists, plus FFmpeg
  (it provides `ffprobe`, which ai4m-ar-sdk-run uses to check outputs) and any dependency the target app's
  README lists. If one is missing, say so in the plan; install it only if the user approves.
- Never install a system-wide tool or package silently: name what is missing, the step that needs it and
  where it comes from (the samples README link or the OS package manager), in one plan approved once. If the
  session cannot answer a password or elevation prompt, give the user the command to run.
- Hand off to these skills by name; do not copy their content:
  - running the built sample apps on the user's own media → **ai4m-ar-sdk-run**;
  - an error, crash or status code that completing the installation does not explain, or a sample that
    builds but fails → **ai4m-ar-sdk-troubleshoot**;
  - writing, fixing or porting code that calls the SDK → **ai4m-ar-sdk-dev**.
- When a step hands off to another skill that is not available here, do not do that skill's job from
  memory. Stop, name the skill that covers it, tell the user what is needed and why, and point them to the
  public documentation for that task: the AR SDK documentation
  (`https://docs.nvidia.com/maxine/ar/index.html`) or the samples README.

## Inputs

| Input | Required | Where it comes from, or the default |
|---|---|---|
| The user's request: a target effect, a sample app, or a setup to complete or check | Required | The request |
| Install location | Optional | An existing SDK if found; otherwise the documented default |
| Features | Optional | Derived from the target app; all features for a general setup |
| Triton clients or the samples' container image | Optional | The request; Linux only |
| An existing SDK or samples checkout to reuse | Optional | Discovery (Plan step 1) |

If one is not given, state the default in the plan. Values stated in the request come first, then answers
already given in the conversation, then what discovery finds.

## Instructions

### 0. Check scope first

Do this before inspecting the machine:

1. **Not about the AR SDK** (for example choosing a CUDA version for another project): do not use this
   skill.
2. **Something else on the AR SDK** (running the samples on the user's media, diagnosing an error, or
   writing code): **hand off now** to the matching skill listed under Requirements.
3. **Installing, completing or checking an AR SDK setup** (including an app CMake skipped for a missing
   feature): **continue with Ask**.

### 1. Ask

Read what the user already gave you (OS, GPU, paths, error text) and do not ask for it again. Ask only for
what cannot be detected and changes the plan: whether Triton clients are needed, and which app, if the user
wants only one but names none. For a general setup (no effect or app named), don't ask for one: plan all
features and say the user can narrow them to one app's. Otherwise derive the features from the target app (its
README and its CMake file list the features it requires); take feature package names from there, not from the
user. If the user asks to check without changing anything, run only Plan steps 1 and 2 and report.

If the user describes their own machine (OS, GPU, an installed SDK or checkout) and discovery here does not
match it (for example no GPU is visible), say so, then plan from their report as for another machine: plan
only, and list the checks they must run there. If discovery contradicts a message they report, show the
evidence and the possible causes, and offer both a reconfigure to check it and the install it calls for.

### 2. Plan

Run each check once. A check that times out or fails before answering has not run: rerun it alone with more
time; if it fails again, report it as not checked, never as missing. If a check rules out the request on
this machine (for example no NVIDIA GPU is visible and the user described no other machine), stop: report
what was checked, what is missing and the next step.

1. **Inspect the machine, read-only:** OS and CPU architecture (on Windows on Arm, read it from the OS, not the
   shell, which can report x64; run scripts in an ARM64 shell); GPU and driver (`nvidia-smi`); Git, Git
   LFS, CMake, FFmpeg and the build tools (on Windows, find Visual Studio with its installer's locator,
   `vswhere`, not `PATH`). If GPUs differ in architecture, ask which to target. Check for the NGC CLI and an
   NGC key (`NGC_CLI_API_KEY`, its configuration or `NGC_API_KEY`) without reading any value. Find an existing
   samples checkout and SDK, with its version and features: in the folders the user named, the session folder
   and its parents, the home folder, a samples build's CMake cache and the documented defaults (never search
   whole drives or read shell profiles such as `~/.bashrc`, which can hold keys). If none is found, ask before
   planning a new install.

   Also check the free disk space (features bring models of several gigabytes per GPU architecture). List
   installed features from the folders under the SDK's `features` folder; each has a header that defines
   its version. For a samples checkout, note its release tag or commit and whether its Git LFS files are
   still pointers.
2. **Read the current sources** for this release: the install pages of the AR SDK documentation, the
   samples README (`https://github.com/NVIDIA-Maxine/AR-SDK-Samples`) and the target app's README, and,
   once SDK Core is present, the feature install script's help and the features README in the SDK. For
   Triton, read the Triton-enabled SDK documentation (`https://docs.nvidia.com/maxine/triton/index.html`).
   Take commands, flags, accepted GPU values, install locations and version requirements (including any
   CUDA runtime the samples expect on this platform) from these sources, not from this skill. If a source
   cannot be read (for example no network), say so, give the order of steps (SDK Core, NGC access,
   features, samples with Git LFS, build, smoke test) and list the details still to confirm in the
   documentation. Mark them unconfirmed in the plan; run no step that depends on one.

   Read the online documentation; the offline copy inside the SDK package can be older. For a container
   image, read the samples' Docker README and scripts. Check that the SDK, its features and the samples are
   one release (`cmake/VersionCheck.cmake` and the versions each app's `CMakeLists.txt` requires); if not,
   offer the samples tag that matches the SDK or the SDK that matches the samples, with a one-line
   trade-off each and your recommendation.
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

   Also warn if the downloads may not fit on the free disk, and show any feature that needs extra access on
   NGC (a restricted access program, as its NGC page says) and any container image with its name and tag from
   the samples' Docker configuration.

   Then wait for the user's approval or changes, unless the user waived the wait (Requirements).

### 3. Execute

Only after the plan is approved, run the steps the plan includes, in this order. Even with a waiver, each of
these still needs the user's explicit approval at the step that needs it: `sudo` or administrator rights,
replacing an existing SDK, and overwriting files. If the user declines, stop and report. Stop at the first
one that fails: a missing prerequisite goes back into the plan for the user to approve; anything else is
handed off as under Troubleshooting, after at most one retry with a fixed command (never changing what the
plan approved; tell the user what changed).

1. **SDK Core:** if the plan reuses an existing SDK, use its location and go to the next step. If the NGC CLI
   is missing and has a build for this platform, the user installs it with the Download CLI button on
   `https://org.ngc.nvidia.com/setup/installers/cli`, then runs `ngc config set` in their own terminal.
   Confirm the user's NGC key is set, then download SDK Core from NGC as the documentation describes and
   install it to the approved location. If the location already has files, inspect them first and never
   overwrite without approval. SDK Core contains no feature libraries or models.

   On Windows, SDK Core is a zip; extracted to a folder the user owns, it needs no administrator rights. The
   SDK root is the extracted folder that holds the version header. With captured output, the NGC CLI on
   Windows can stop with `'charmap' codec can't encode character`; its JSON output format avoids that.
2. **Features and models:** run the SDK's feature install script from its features folder with the approved
   features. Let the script detect the GPU; pass a GPU value only from the script's help. For GPUs of
   different architectures, install for each one the user targets (see the script's help). Use its list option
   when a feature name is uncertain. If script execution is blocked, ask before applying the process-scoped
   execution policy that the features README gives.

   Run it with the features folder as the current folder (from Git Bash, write its path with forward
   slashes), and always name the features: by default it installs all of them. Take the list from each
   app's CMake file, not from a feature's declared dependencies. A script from a browser download can also be
   blocked: with approval, unblock that file.

   Judge the result by listing the installed features and versions afterwards, never by the exit code: it
   can report success while a feature failed. A planned feature that is missing or at another version means
   this step failed. When it cannot find or download a feature, it can print the same text for three causes:
   no access to that feature, a wrong or expired key, or a misspelled name. Tell the user all three; never
   ask for the key. On Windows a reinstall downloads the feature again. Allow for long runs in command
   timeouts.
3. **Samples:** reuse the checkout the plan names, or clone the public samples repository; then run
   `git lfs install` and `git lfs pull`, since the sample media is stored with Git LFS.

   Clone with the HTTPS URL (the README's SSH URL needs a GitHub SSH key), at the planned release. Git LFS
   also holds libraries the apps need to start: confirm afterwards that no file is still a pointer.
   `git lfs install` changes the user's Git configuration; say so in the plan.
4. **Build:** configure and build as the samples README says, passing the SDK location as `ARSDK_ROOT`, and
   enable the Triton clients only if they are in the plan. On Linux, the samples' build script may install
   system packages: read the script and ask before it installs them. CMake skips an app whose required
   features are missing; treat that as a missing feature, not a build failure.

   Pass the SDK root as an absolute CMake cache variable (`-DARSDK_ROOT=<ARSDK_ROOT>`); an environment
   variable is ignored. Check the root and version configure prints: the samples folder as root, or no
   version, means the SDK was not found. To point a build at another SDK, use a new build folder or, if this
   CMake has it (`cmake --help`), `cmake --fresh`: a plain reconfigure keeps the old SDK.

   Configure succeeds even when every app is skipped, and some apps are left out with no message (the Triton
   clients on Windows), so compare the app folders under `apps/` with the executables built.

   On Linux, also take from the build script: the distributions it accepts (it can refuse some the
   documentation lists); which of its packages are missing (it must not run as root and installs them with
   `sudo`); and where it looks for the SDK (which bundles CUDA, TensorRT and cuDNN) and where it builds. If
   the SDK is elsewhere, offer both: put it where the script looks, or configure with CMake directly, passing
   `ARSDK_ROOT`, in the script's environment.
5. **Triton server,** only if it is in the plan: install and start it as the Triton-enabled SDK
   documentation says, in a separate terminal the user can see and stop, and record how it was started for
   the report.

   Triton is Linux only. The server runs in a container: its start script pulls a large image and uses
   `sudo`, and needs Docker and the NVIDIA Container Toolkit, which this skill never installs or starts.
   List these in the plan.
6. **Container image,** only if it is in the plan: build it with the samples' Docker scripts as their README
   describes, on a host that README supports. The build script needs the SDK and its models installed where
   it reads them, and uses `sudo`: ask before it. Never install or start Docker. Check it with `docker info`,
   not by probing its socket or searching the disk; if `docker` is missing or cannot reach its daemon, say
   so in the plan and point to the README's prerequisites.

### 4. Verify

Run one smoke test: the app the user named, otherwise a built app whose features are installed, on sample
media from the samples checkout, with file input and output only, writing the output outside the samples
checkout and the SDK folder. Read the app's options from its `--help` and README, use the environment its
generated wrapper script sets up, and never run webcam or display modes unless the user is present and asks
for it. For a Triton client, confirm that the server is reachable first. For GPUs of different architectures,
test each one installed, selecting it with `CUDA_VISIBLE_DEVICES`. Success means exit code 0, no SDK error in
the app's output, and an output file that is newer than the start of the run and decodes completely with the
expected size and frame count. If the smoke test fails, hand off as under Troubleshooting.

Do not run the wrapper script: read it as text, and write a stage script into a new `ar-runs/<timestamp>/`
folder in the session folder (the home folder if that is inside the samples checkout or the SDK) that sets the
wrapper's environment as is and runs the app with explicit input, model-folder and output arguments, writing
the output and a log there (Windows: a `.ps1` run with `powershell -NoProfile -File`; ask before adding
`-ExecutionPolicy Bypass`. Linux: from the app's folder, sourcing the environment script the wrapper sources).
A library folder the wrapper lists that does not exist means a missing feature: back into the plan. Read exit
codes in PowerShell or `cmd` on Windows. Also check for usage text and for every file the app writes (some add
suffixes to the given name). A check that cannot be run means "not fully validated", never "passed".

### 5. Report

End with this report, every item included:

- what was installed, where, and which versions (SDK Core, features, samples commit);
- the samples build result, including any app CMake skipped and why;
- the smoke test: app, command, input, output path and result;
- how a Triton server was started, if one was;
- any container image built, with its name and tag;
- what the user still has to do, and the next skill to use (ai4m-ar-sdk-run to process their own media,
  ai4m-ar-sdk-dev to write code).

## Examples

- "Set up the AR SDK so I can track faces in a video on Linux": inspect the machine, read the current
  documentation and the README of the app that tracks faces, plan SDK Core plus only the features that app
  needs, get approval, install, build, run the app on sample media, and report.
- "CMake skipped several apps": read which features each skipped app requires, plan installing only the
  missing ones, rebuild after approval, and run one of the newly built apps.
- "Check my setup but don't change anything": run discovery only, and report what is installed, what is
  missing and the smallest next step.

## Troubleshooting

This skill does not diagnose. If a step fails for a reason other than a missing prerequisite in the plan (a
download or authentication error, a build error, a crash, a status code) and the one retry has not fixed it,
stop, record the exact command, exit code and the last lines of output, and hand off to ai4m-ar-sdk-troubleshoot.

## Limitations

- SDK Core contains no features or models; they come from the feature install script.
- The skill never installs or upgrades GPU drivers, the CUDA Toolkit, Docker or the NVIDIA Container
  Toolkit, and treats their versions as information.
- Anything the current documentation does not support on this machine (GPU, OS, driver) is reported as
  unsupported, not worked around.
