---
name: ai4m-afx-sdk-run
description: "Use for NVIDIA Audio Effects (AFX) WAV sample runs, effect or chain selection, and Windows or Linux sample configuration."
license: CC-BY-4.0 AND Apache-2.0
metadata:
  version: "3.1.0"
  author: "Vishal Bhaskar Chiluka <vchiluka@nvidia.com>"
  tags:
    - afx-sdk
    - audio-effects
    - run
---

# NVIDIA Audio Effects (AFX) SDK: Run the Sample Apps on Your Audio

## Purpose

Apply an installed AFX effect to WAV audio with `effects_demo`, then check the SDK result and actual
output. Use a config to control custom input/output paths; keep the original recording.

## Requirements

- Use the tools available in this assistant session. A path in a prompt does not establish
  filesystem access. If the SDK machine is inaccessible, use supplied files and bundled references
  for explanations, source review or proposed commands; identify checks not performed. Installing
  this skill does not install the SDK or provide a shell or GPU.
- Compatible Core runtime, requested feature library/model, built sample and supported GPU. Missing
  assets or a first build go to **ai4m-afx-sdk-setup**. Processing requires read access to the package,
  sample, models and outputs on the SDK machine. Explanations need no GPU.
- Read the SDK release from the selected package's `version.h`; if it is absent, use package
  version records and report uncertainty. The [AFX guide](https://docs.nvidia.com/maxine/afx/3.0.0/index.html)
  documents the 3.0 baseline; its URL and this skill's metadata are not installed-version evidence.
  Use the matching sample/parser; another release must expose the same options before these
  examples are used. Apply this release check to guide-derived selectors, chunk sizes and feature
  limits too. Ask about a source/document conflict rather than guessing.
- Windows and Linux differ in API signatures, config keys and feature support. The public guide
  lists [stream-count batching as Linux-only](https://docs.nvidia.com/maxine/afx/3.0.0/UseAFXInApps/SetParametersOfAnEffect.html).
  Check the selected release and effect limits; Windows `.bat` launchers do not establish batching support.
- The sample accepts basic-header mono WAV containing signed 16-bit PCM or 32-bit float. Inspect
  encoding, rate and channels: a file named `48k.wav` may contain 16-kHz audio.
- Use fresh outputs outside the SDK, sample inputs and original recordings. Check path collisions
  and links. If a destination is occupied or aliases another file, choose a fresh path before running.
  Do not convert, resample, downmix or upload audio without the user's agreement.

## Inputs

| Input | Required | Where it comes from, or the default |
|---|---|---|
| WAV files or folder | Yes for processing | Supplied paths; inspect actual audio format |
| Effect or desired result | Yes | Noise, room echo, both, other speakers, Studio Voice, or supported rate increase |
| Chain order | When chaining | User goal plus an installed declared chain |
| Output location | Optional | User path or a proposed fresh run folder |
| Quality or latency priority | When it changes the effect | Ask for offline quality versus interactive latency |
| SDK, feature model and built sample | Yes for processing | Inspect supplied package/build paths |

## Instructions

### 1. Ask

For effect-choice or config questions, explain the answer without requiring a WAV or local SDK.
Require those inputs only for processing; label example paths and unexecuted commands.

Read the request and files first. If the result is unclear, ask "Noise, room echo, both, other
speakers, speech quality, or a higher sample rate?" Ask for missing input/output choices; inspect
rate, channels and installed versions instead of asking for them. Preserve explicit VAD and
microphone-profile choices.

### 2. Plan

Select the AFX sample effect, then confirm its model and rate. If the input format or rate does
not match the selected sample/model, stop the incompatible run and offer a supported model or an
agreed conversion. If conversion is agreed, use an available suitable audio tool and a separate
fresh file, record the conversion/settings, then re-inspect the result before AFX processing.
Do not silently install a tool or relabel WAV metadata:

| Result | Effect | Rate and mode check |
|---|---|---|
| Remove background noise | `denoiser` | Match 16- or 48-kHz model and denoiser version |
| Reduce room reverberation | `dereverb` | Match 16- or 48-kHz model |
| Do both | `dereverb_denoiser` | Use the combined effect, not an assumed arbitrary chain |
| Isolate the main speaker | `speaker_focus` | Early Access in 3.0; mono, up to four speakers, 16 or 48 kHz |
| Enhance speech offline | `studio_voice_high_quality` | 16 or 48 kHz; large chunks and single-stream restrictions |
| Enhance speech interactively | `studio_voice_low_latency` | 48 kHz; its name does not mean faster whole-file processing |
| Increase sample rate | `superres` | Documented 8-to-16 or 16-to-48-kHz transition |

For a chain, inspect its declared selector/order, both models and intermediate rate. Denoise then
super-resolution needs a 16-kHz first-stage output and 16-to-48-kHz second stage. Do not invent
another order or carry standalone VAD settings into a chain without support. Stop a requested
batch/delayed-stream mode when the selected effect forbids it; report the restriction without
silently reducing the requested workload.
Use the matching sample's selector and handle/launch path to distinguish one built-in chained
handle from separate invocations that write and read intermediate outputs.

**ENA VAD prerequisites.** For a processing run that requests ENA, check all three before execution:

1. Identify the public ENA declarations and their use in the matching sample's enable/load/run path.
2. Resolve the sample-selected ENA model and verify its documented package and target compatibility.
3. Check the selected sample's 48-kHz microphone/reference layout:
   - Playback exists: require its synchronized reference and file-bound timing evidence; equal durations alone are insufficient.
   - Playback is confirmed absent: use the supported zero-reference path below; no playback file or synchronization record is required.
   - Playback status is unknown: ask; if it remains unknown, stop ENA and report this missing prerequisite. Do not assume silence or invent offsets.

Follow [ENA prerequisite evidence](references/platform-and-audio.md#ena-prerequisite-evidence) to
record the declarations, model compatibility and timing evidence for these checks.

Run ENA only after all three checks pass. If any check fails or cannot be verified, stop that mode
and report the missing prerequisite. Do not silently substitute ordinary VAD or a microphone profile.

The 3.0 guide describes six-second chunks for Studio Voice HQ. Linux config `frame_size 6000`
means 6000 milliseconds (6 seconds), not 6000 samples. Both Studio Voice variants restrict
multiple batches and delayed streams; sequential recordings in a supported stream differ from
simultaneous streams.

Show effect/model, command, working folder, outputs, checks and the fresh local
[run-record path](references/run-record.md). See
[effect selection](references/effect-selection.md) for modes and
[platform differences](references/platform-and-audio.md) for layouts.

On resume, read the saved [run record](references/run-record.md), config, logs and output files.
Reuse a completed result only if current file-byte SHA-256 digests, file roles, target, effect and
effective options match that record and its successful verification. A missing/incomplete record
or a changed dependency blocks reuse. A dependency is unconfirmed when its file, role, digest or
runtime identity cannot be checked against the record; this also blocks reuse. Perform the affected run/checks with fresh
output instead. Retain the original run identity and log for reused results. A failed SDK or output
check stops later separately invoked stages and
batch inputs in that run, as Verify requires. Preserve completed verified outputs and their
records; identify completed, failed and unprocessed inputs separately. Keep the failure evidence
and use Troubleshooting; do not skip it or overwrite completed outputs.
Honor requested runtime, storage and workload limits; report a limit instead of reducing the
input set, effects or concurrency without agreement.

### 3. Execute

**Custom WAV on Windows.** Create a separate config. Replace every `<...>` with an inspected path.
This example selects denoiser version 1 and its matching 48-kHz model:

```text
effect denoiser
effect_version 1
input_sample_rate 48000
output_sample_rate 48000
model <absolute-path-to-matching-48k-denoiser-model>
input_wav <absolute-path-to-input.wav>
output_wav <fresh-absolute-path-to-output.wav>
intensity_ratio 1.0
real_time 0
enable_vad 0
```

Before launch, check the config for duplicate keys and unresolved placeholders. Each key must
appear once; the inspected Windows reader keeps the first value. Stop on duplicates; write a fresh
config with one agreed/parser-supported value per key before launch. Ask if intended values conflict.
Run the built `effects_demo.exe -c "<absolute-config-path>"` with runtime paths from its matching
generated launcher. Do not add `-i`/`-o` to the executable: input/output paths are config entries,
not Windows executable options. `intensity_ratio` is 0.0 to 1.0 for noise/reverb suppression;
0.0 is passthrough, not a successful noise-removal measurement.

**Windows ENA with known silent playback.** Use this config only after all three ENA Plan checks
pass and playback is confirmed absent. Otherwise stop ENA and report the missing prerequisite:

```text
effect studio_voice_low_latency
input_sample_rate 48000
output_sample_rate 48000
input_wav <absolute-path-to-48k-mono-mic.wav>
output_wav <fresh-absolute-path-to-output.wav>
ena_vad_model <absolute-path-to-studio_voice_ena_vad_48k.trtpkg>
enable_vad 1
mic_profile_id -1
intensity_ratio 1.0
real_time 0
```

On N1X, the base model is embedded; on x64, add `model <absolute-path-to-matching-base-model>`.
Omit `input_farend_wav` only for confirmed no playback: the Windows sample supplies zeros.
From the matching runtime environment, run `effects_demo.exe -c "<absolute-config-path>"`;
verify successful inference, output rate/count and complete final-frame output.

**Windows helpers for supplied sample inputs.** From the build-produced `Release\scripts`:

```powershell
.\run_effects_demo.bat -e denoiser -isr 16k -osr 16k -ev 2 -vad 0
```

The helper generates configs and writes sample outputs. Inspect destinations first; use a separate
config for the user's audio. On x64, `-g` overrides GPU-architecture detection. On N1X omit `-g`
and use the ARM64 package's Blackwell models.

**Custom WAV on Linux.** In `samples/effects_demo`, use its own config keys:

```text
effect denoiser
sample_rate 48000
model <absolute-path-to-matching-48k-denoiser-model>
frame_size 10
enable_vad 0
input_wav_list <absolute-path-to-input.wav>
output_wav_list <fresh-absolute-path-to-output.wav>
real_time 0
intensity_ratio 1.0
```

Here `frame_size 10` means 10 milliseconds for denoiser, not 10 samples. The 6000-ms value
above is for Studio Voice HQ; verify the selected parser's units and effect constraints before launch.
The shown `enable_vad 0` applies when the selected Linux parser/model exposes ordinary VAD.
The inspected denoiser also accepts `effect_version`; check both keys before using them and
preserve an explicitly requested VAD zero. Missing requested VAD support blocks that mode.

Run `build/effects_demo -c "<absolute-config-path>"` after the package's build/runtime setup.
The Linux helper uses `-s 48` in kHz, while `sample_rate 48000` is in Hz. Its custom-input option
is `-i`, batch size is `-b`, and `-c` names a generated config. It may build and write outputs;
inspect destinations first. The supplied Linux reader accepts double-quoted list entries with
spaces; older readers may differ. Use its exact parser, not shell escaping inside the config.

A space-separated Linux input list represents simultaneous streams, with one output entry per
stream. Semicolon-separated files within an entry are consecutive clips in that stream. Use the
config's 1-based `reset` stream IDs at unrelated clip boundaries. Preserve requested concurrency
and the complete input set. Check Studio Voice restrictions before using `-b`.

**Options that change the result.**

- Windows denoiser version 2 at 16 kHz defaults ordinary VAD on. Explicit `-vad 0` or
  `enable_vad 0` must stay zero. VAD can make no-speech frames silent.
- Studio Voice LL profiles need a companion model. Windows uses `-mp`/`mic_profile_id`:
  -1=passthrough, 0=bright, 1=vibrant, 2=flat, 3=full, 4=thin, 5=warm in the inspected sample.
  Linux `-p` accepts names such as `warm`. Check the native sample parser; Broadcast MCP is not used.
- ENA VAD is an additional package-specific capability, not ordinary VAD. Use it only after all
  ENA prerequisites in Plan pass. Keep its returned gated audio unchanged; an empty diagnostic
  list is not "no speech". Do not invent a launcher flag.

Record command, exit code and log. `real_time 1` simulates paced input; it does not capture a
microphone.

### 4. Verify

For a documented workflow that invokes stages separately, complete these SDK/output checks after
each stage, before feeding its output to the next stage. A built-in chained handle executes as
one SDK operation: check its documented statuses and final geometry/output; do not invent
intermediate outputs or decompose it into unsupported standalone stages.

Check this run's [SDK execution evidence](references/release-evidence-checklist.md#sdk-execution-evidence),
then decode its fresh output. Confirm rate, channels, finite nonempty samples and duration expected
from sample padding/latency. For Studio Voice, inspect the matching sample's loaded-handle
`NvAFX_GetU32` queries for `NVAFX_PARAM_NUM_SAMPLES_PER_INPUT_FRAME` and
`NVAFX_PARAM_NUM_SAMPLES_PER_OUTPUT_FRAME`. Use actual query/log evidence through the supported
sample interface; if unavailable, leave that check unverified. Do not invent a query CLI or assume
every effect uses 10-ms input.
Exit zero, file existence and silence alone do not prove inference.
If a required SDK or output check fails, stop the affected run and preserve its evidence. Apply
only the single argument/path correction allowed in Troubleshooting when help/parser evidence
proves that cause and this run's one retry is unused. Otherwise, or if that retry fails, use
**ai4m-afx-sdk-troubleshoot**. Do not launch later separate stages or batch inputs after a failure.
Determine expected duration from the selected sample's final-frame/padding and effect-latency
behavior, as described in the WAV reference; use its writer and loaded input/output geometry,
including superres rate scaling. If that behavior or other required evidence cannot be established,
report verification incomplete and stop dependent processing; do not guess a tolerance or a pass.
For HQ, compare parsed milliseconds converted at the input rate with queried input-frame samples.

After Verify succeeds, create the fresh local JSON [run record](references/run-record.md) with
file digests and these observed checks. Do not create a successful reuse record for a failed or
unverified run; a record alone does not establish SDK execution.

Report listening/quality measurements separately. For multiple files, name completed, failed and
unprocessed inputs instead of calling partial work complete. Use
[WAV validation](references/release-evidence-checklist.md#wav-inspection-and-output-contract) for
details and [performance](references/performance-and-deployment.md) when measurements are requested.

### 5. Report

Lead with the output and checked result. State effect/model, rates, relevant VAD/profile choice and
failed/unperformed checks and the local run-record path. Keep the exact command/log available.
User-run instructions are proposed work, not a processed file.

For partial work, keep a checkpoint in the run log or requested report: input/output mapping,
effect/model and sample identities, config/options, completed/failed/unprocessed inputs, and the
next action. Reuse retains the original successful checks after current dependency/digest
validation; it does not claim fresh execution. Changed or unconfirmed dependencies require the
affected checks again with fresh output.

## Examples

- "Remove noise from my 48-kHz WAV": inspect it, use the platform's denoiser config above with the
  actual model and fresh output, run and validate.
- "Denoise 16-kHz speech and output 48 kHz": verify the declared denoiser-to-superres chain and
  check its final rate and duration.
- "Warm Studio Voice on N1X": inspect LL and its profile model; the documented Windows helper
  uses `-e studio_voice_low_latency -isr 48k -osr 48k -mp 5` from the ARM64 build.

## Troubleshooting

Missing assets/builds go to **ai4m-afx-sdk-setup**. If help or the parser proves an argument/path error,
correct one argument value or path explicitly accepted by the selected help/config parser, then
retry once in total for that run, preserving the failed attempt's log and using a fresh output path.
Record that the retry is used before executing it. Return to Verify after a successful retry;
any retry failure ends this run at Report, without another correction or loop. This does not authorize changing sample
code, SDK libraries, drivers or system settings. Otherwise stop with command/status/log and use
**ai4m-afx-sdk-troubleshoot**. Sample source changes belong to **ai4m-afx-sdk-dev**.

## Limitations

These native AFX WAV samples do not use MCP or cover Broadcast controls, microphone capture, MP3
editing or arbitrary resampling. Only installed, documented effect/chain combinations are supported.
A smoke test alone does not establish timing or perceptual quality.

## References

Open these from `references/` for the selected effect/platform.

| File | Open it when you need to know |
|---|---|
| `effect-selection.md` | Effect, chain, Studio Voice, VAD and profile choices |
| `platform-and-audio.md` | Platform layout, companion inputs and streams |
| `release-evidence-checklist.md` | SDK results and WAV inspection |
| `performance-and-deployment.md` | Model-load time, per-call latency and whole-file throughput |
