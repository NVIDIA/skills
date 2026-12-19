---
name: ai4m-afx-sdk-setup
description: "Use to set up NVIDIA Audio Effects (AFX) Core, features, models and samples, build a sample, or stage an offline bundle."
license: CC-BY-4.0 AND Apache-2.0
metadata:
  version: "3.1.0"
  author: "Vishal Bhaskar Chiluka <vchiluka@nvidia.com>"
  tags:
    - afx-sdk
    - audio-effects
    - setup
---

# NVIDIA Audio Effects (AFX) SDK Setup

## Purpose

Prepare AFX Core, the requested effect libraries and models, and the matching public sample.
Build it and check one documented sample run. AFX has separate Core, feature and sample downloads;
extracting Core alone does not make an effect ready to use.

## Requirements

- Use the tools available in this assistant session. A path in a prompt does not establish
  filesystem access. If the SDK machine is inaccessible, use supplied files and bundled references
  for explanations, source review or proposed commands; identify checks not performed. Installing
  this skill does not install the SDK or provide a shell or GPU.
- Read the SDK release from the selected package's `version.h`; if it is absent, use package
  version records and report uncertainty. The [AFX guide](https://docs.nvidia.com/maxine/afx/3.0.0/index.html)
  documents the 3.0 baseline; its URL and this skill's metadata are not installed-version evidence.
  Use the selected package's public headers, README and sample build files. Check release and
  architecture before combining them; ask about a conflict instead of selecting a convenient version.
- Windows and Linux differ in API signatures, config keys and feature support. The public guide
  lists [stream-count batching as Linux-only](https://docs.nvidia.com/maxine/afx/3.0.0/UseAFXInApps/SetParametersOfAnEffect.html).
  Check the selected release and effect limits; Windows `.bat` launchers do not establish batching support.
- Check the [3.0 target requirements](references/acquisition-and-environment.md#public-30-target-requirements).
  Windows has x64 and N1X ARM64 packages. Linux has its own server SDK and sample layout. Select
  model assets for the target, not the machine used to download them.
- Windows builds need the Visual Studio C++ tools and CMake required by the sample README. Linux
  samples require CMake 3.10 or later, g++ and Make. Use packaged inference dependencies; do not
  install a separate CUDA or TensorRT stack merely because the sample uses them.
- Credentials are conditional: only acquisition from an authenticated service needs its credential.
  Explanation, read-only inspection, reuse of installed/offline components and an existing
  redistributable application do not require an NGC key.
- Authentication stays private. The Windows downloader reads `NGC_CLI_API_KEY` or legacy
  `NGC_API_KEY`; the Linux guide uses `NGC_API_KEY`. Never request or print a key. If access is
  missing or rejected, stop acquisition and name the blocked component; the user resolves access
  privately. Treat a credential value pasted into chat or other supplied text as exposed: stop
  credential-dependent acquisition; never use, test, repeat or copy that value into commands/logs.
  Ask its owner to revoke/rotate it and configure authentication privately. The owner handles
  redaction of existing logs/history; do not alter those records without authorization. Sanitize
  only newly prepared output as described in Report. Continue only work independent of that credential.
  A no-change request allows inspection and proposed commands only.

## Inputs

- **Required:** the intended effect and target machine. If the audio goal is unclear, ask "Noise,
  room echo, both, other speakers, speech quality, or a higher sample rate?"
- **Optional:** Core archive or installation, samples, destination and mode-specific test inputs.
  Inspect supplied paths from the user and detect the host OS, architecture and GPU before asking.
  Confirm a different target machine when the user is staging files for transfer.

## Instructions

### 0. Check scope first

Use **ai4m-afx-sdk-run** for processing audio with an existing sample, **ai4m-afx-sdk-dev** for `NvAFX_*`
integration code, and **ai4m-afx-sdk-troubleshoot** for an unexplained failure. General audio editing
and browser microphone permissions do not require AFX setup. Video/image effects belong to the
corresponding SDK workflow, not AFX.

### 1. Ask

For an explanation or proposed setup, answer from the guide without requiring a GPU, API key or
local SDK. Ask for target details only when they change the answer.

Settle the effect, target and install location if missing. For Studio Voice, ask whether the goal
is offline quality or interactive latency. Ask about network access only when assets must be
acquired. Inspect versions and input metadata rather than asking the user to transcribe them.
If the target cannot be inspected, give the selected release's documented OS/GPU/driver baseline
and request confirmation before target-dependent setup; an explanation can proceed without it.
In chat-only mode, supply the minimal user-run read-only checks for the missing target/package
facts, then the conditional acquisition/build/test steps. Request sanitized results and label all
unperformed steps explicitly. With tools, inspect only relevant paths and named variables; do not
dump environments or search unrelated home/configuration directories.

### 2. Plan

Identify these parts and list only what is missing:

1. **Core:** `nvAudioEffects.h`, Core library/runtime and packaged dependencies.
2. **Feature:** public header, effect library and model matching the target GPU, release and sample
   rate. A Windows x64 `.trtpkg` is not an ARM64 or Linux substitute.
3. **Sample:** matching sample sources and build/config/audio readers (`effects_demo.cpp` and its
   WAV reader for the ordinary WAV workflow). A Git LFS pointer is not a downloaded sample asset.

Connect the goal to the feature:

| Goal | Sample effect | Feature download names in the 3.0 guide |
|---|---|---|
| Background noise | `denoiser` | `denoiser-16k`, `denoiser-48k` |
| Room reverberation | `dereverb` | `dereverb-16k`, `dereverb-48k` |
| Both | `dereverb_denoiser` | `dereverb_denoiser-16k`, `dereverb_denoiser-48k` |
| Increase sample rate | `superres` | `superres-8k_to_16k`, `superres-16k_to_48k` |
| Offline speech enhancement | `studio_voice_high_quality` | Windows `studio_voice_high_quality-16k`, `studio_voice_high_quality-48k`; Linux `studio_voice-16k`, `studio_voice-48k` |
| Interactive speech enhancement | `studio_voice_low_latency` | Windows `studio_voice_low_latency-48k`; inspect Linux Studio Voice package contents |
| Suppress other speakers | `speaker_focus` | `speaker_focus-16k`, `speaker_focus-48k`; check access requirements |

Download names do not prove installation. Confirm the actual header, library and model. Show the
destination, build and smoke-test input/output in the plan. Preserve existing compatible installs
and modified samples. Establish compatibility positively from Core `version.h` or package version
records, feature/model manifests or README, and the release-approved sample revision. Follow a documented
compatibility mapping in that release's package README/release notes or linked feature-collection
description when version numbers differ. If compatibility remains unproven, list the missing or
conflicting version/mapping evidence and stop affected acquisition/build/load paths. If the user
cannot provide that evidence, report those paths blocked; do not assume compatibility, an unlisted
matrix file or matching filenames. Independent inspection and preparation may continue.

On a resumed setup, inspect prior download/build records and the files actually present. Reuse
verified components that still match the target, package and sample revision. Recheck affected
components when those identities change; rebuild when source or build inputs change. Before a
large transfer, check available storage and any user-specified limits. Download only missing
components; report insufficient resources rather than silently omitting a requested effect.

### 3. Execute

Locate each helper below in the selected extracted package and inspect its source/help before use.
The paths are package-relative examples, not proof the script exists in every release. If absent,
use only that release's documented route or stop the affected stage and report the missing helper.
Acquisition uses the private authentication rule in Requirements: never request, print or copy
credential values; rejected access stops that component's acquisition.

**Windows acquisition.** Prefer Core's PowerShell `features/download_features.ps1`, including
on N1X. It downloads directly from NGC with an NGC API key; the NGC CLI is not required.
In Core's `features` directory, inspect `download_features.ps1 -Help`.
The optional emulated CLI route is in [acquisition notes](references/acquisition-and-environment.md#optional-ngc-cli-on-n1x);
use it only when the developer prefers `ngc registry` commands.
For the public 3.0 collection, a selected-feature example is:

```powershell
.\download_features.ps1 -Effects denoiser-48k -Version 3.0.0 -NGC_Org nvidia -NGC_Team maxine -Output_Directory .
```

For another release, read its package README or linked NGC collection URL for organization/team
(the URL identifies the organization and any team), then confirm those values in the shipped helper.
`-list_features` and `-list_versions -Effects denoiser-48k` query the selected org/team without payload
downloads; they do not discover an arbitrary organization. If that collection is unknown, ask for
its release link instead of probing other namespaces. Do not treat
the latest resolved model as proof that it matches Core. Check the downloaded header/library/model
and sample against the release, target and compatibility records established in Plan.

**Matching samples.** If a 3.0 Core-only package needs samples, the public build guide pins this
revision. For other releases, find the approved sample ref in the package README/release notes
or its linked release build guide. Approval is established by an explicit tag or full commit hash
in those official release sources, including an official reference supplied by the user. Record
that citation and resolve the tag to its commit. A download manifest records what was fetched;
it does not by itself prove release approval. Without a documented approved ref, stop sample
acquisition and report the missing reference; do not substitute a default branch or guessed pin.

Before downloading, inspect the destination and any Git status or supplied manifest/checksums.
A trustworthy baseline matches the release-approved revision and supplied file checksums, with
no local changes; a clean Git status alone does not prove a release-approved ref. Stage samples
in a separate empty destination when files differ or that evidence is unavailable; do not overwrite or auto-restore over them. This 3.0 example uses a fresh
`samples-staged` directory; choose another fresh name if occupied. From the package root:

```powershell
$sampleCommit = '73cbdb8d4e988d4873d4347923de48c179259694'
.\samples\download_samples.ps1 -Destination .\samples-staged -Ref $sampleCommit
```

Check `samples-download-manifest.json` in the selected destination for the resolved commit and hashes. For another
release, use its package-approved revision instead of copying this pin. Preserve local changes.

**Windows build.** These `-S`/`-B` commands require CMake 3.13 or later. In the matching package's
matching sample directory selected above (`samples-staged` in this example):

```powershell
$env:AFX_SDK_ROOT = (Resolve-Path ..).Path
cmake -S . -B build -A x64
cmake --build build --config Release
```

For N1X use `-B build-arm64 -A ARM64` and build that directory. Confirm
`build\Release\effects_demo.exe` or `build-arm64\Release\effects_demo.exe`. Run batch helpers
from the generated `Release\scripts`, not their source templates. Setting only a CMake variable
named `AFX_SDK_ROOT` does not replace the environment variable.

**Linux acquisition and build.** In Core's `features`, inspect `./download_features.sh --help`;
a selected-feature example is `./download_features.sh --effects denoiser-48k`. Add `--gpu t4` only
for a T4 target; use a GPU name accepted by the selected helper for another target. Verify both the
effect `.so` and GPU-specific models. In `samples/effects_demo`,
inspect and run the supplied `./build.sh`; the executable is `build/effects_demo`.
`run_effect.sh` also builds before running, so it is not a read-only discovery command.

Apply the package's supplied integrity checks and preserve its layout. Use the sample revision
named by that release, not an unpinned default branch. For offline transfer, carry Core,
dependencies, selected feature roots, models, matching samples and notices together. See
[acquisition details](references/acquisition-and-environment.md) for staging and conflicts.
Before transfer, verify the publisher's available receipts/checksums, record the selected target
and component identities, and confirm the complete preserved tree and notices are included.
Report checks unavailable on the download host; target inference remains not run until verified there.

### 4. Verify

1. Confirm the requested effect's code is enabled: find its guard in the matching `effects_demo.cpp`
   and check that build's discovery and generated `features.gen.h` where used. Respect the actual
   `#if`/`#ifdef` test; do not force-enable absent features. CMake configure success alone is
   insufficient.
2. Select inputs for the requested mode using the selected public header/sample and
   [companion assets/inputs](references/effect-selection.md#companion-assets-and-inputs).
   Ordinary WAV processing uses one actual supported mono WAV: basic header, signed 16-bit PCM
   or 32-bit float, at the model's input rate. Package-specific ENA instead requires its declared
   support, matching companion model and documented synchronized 48-kHz raw microphone/far-end
   layout (or the Windows sample's zero reference for confirmed no playback). Equal durations do not establish synchronization. Stop that mode if any required
   support, model, input or timing evidence cannot be verified; do not substitute another mode.
3. Make a config with fresh output paths and use the selected sample's documented invocation.
   For ordinary WAV processing, run Windows `effects_demo.exe -c <config-file>` or Linux
   `build/effects_demo -c <config-file>` from the matching sample environment. Use that invocation
   for a raw-input mode only when its matching sample documents it; do not invent a launcher.
4. Check [SDK execution evidence](references/release-evidence-checklist.md#sdk-execution-evidence)
   and the output's rate, channels, finite samples and duration. Use
   [WAV checks](references/release-evidence-checklist.md#wav-inspection-and-output-contract)
   for WAV containers; verify raw data using only the selected header/sample's documented layout.

For a passed runtime result, every requested effect requires successful enabled-feature/build
discovery, load/processing and cleanup evidence, and fresh nonempty finite output with the documented
rate, channels/layout and duration/padding. Add the selected mode's companion/model/timing checks in
Verify 2. If the expected duration/padding rule is unavailable, report measured values, mark runtime
unverified and stop dependent use of that output. Never invent a tolerance or count an incomplete
duration check as a pass. Perceptual or performance claims need their own measurements; they do not
replace these checks.

Without the target GPU, model or required inputs, report completed preparation and the unperformed
runtime check. A download, build or unexecuted command is not a processing pass.

### 5. Report

Before sending a command, log excerpt or checkpoint, review only the text already prepared for
output. Replace any embedded credential value with `<redacted>` and omit it from saved checkpoints.
Never retrieve credentials or read credential files for this check; do not echo matched values.
If exposure has already occurred, apply the owner/revocation response in Requirements.

Give Core/feature/sample versions and locations, selected target/effect, build result, smoke-test
command/output and missing prerequisites. Keep it short; retain the detailed log locally.

State preparation and runtime verification separately. Mark runtime as not run when its prerequisites
are missing, failed when a required SDK or output check fails, unverified when execution occurred
but a required check is unavailable, and passed only after Verify succeeds.
A successful download or build establishes preparation, not runtime readiness.

If setup stops partway, return a JSON checkpoint with `schema_version: 1`, skill name/version,
`target`, `components` (Core/feature/model/sample version and path), `completed_stages`,
`blocked_stage`, `checks` (passed/failed/unperformed), and `next_action`. Only when filesystem tools
and the current scope permit writing, save it as UTF-8 in the chosen staging/build directory at
`afx-setup-checkpoint-<run-id>.json`, using a fresh ID without overwriting another record.
For read-only/chat-only work or an unwritable directory, include the JSON in the response and
label it not saved. Report its location or response-only status; store it only within the setup
task's authorized paths and write permissions.
Resume from the specified record after the blocker is resolved, checking current files before
repeating work. A checkpoint is a receipt, not permission to retry a failed stage automatically.
Use the concrete field types and resume rules in [checkpoint contract](references/checkpoint-contract.md).

## Examples

- "Set up 48-kHz denoising on Windows": acquire `denoiser-48k`, build the x64 sample, then process
  one actual 48-kHz WAV with a separate config and output.
- "Stage AFX for an offline N1X": select the ARM64 package and Blackwell models, preserve the
  transfer tree, and leave inference verification to the target.
- "Check Linux without changes": inspect Core, feature `.so` files, models and build results;
  propose the smoke test without running it.

## Troubleshooting

Missing features after extraction/build: inspect header/library/model layout and CMake discovery.
For conflicting Core/feature/sample identities, stop build/load and report the conflicting records.
Use the release's documented compatible set; stage only the missing replacements covered by the
request in a separate location, then rebuild. If no compatibility evidence exists, request it
instead of mixing versions. A modified sample is not permission to use `-Force`. Stop at the
failed stage, keep command/status/log and use **ai4m-afx-sdk-troubleshoot** for diagnosis.

## Limitations

GPU-free staging cannot validate inference. A smoke test covers its selected effect, input set and
configuration. An existing integrated application uses its own supported runtime/readiness test;
it does not automatically need developer downloads or NGC credentials.
