# Platform, sample and audio checks

## Windows

Read the package's sample build files and generated launcher. The Windows sample uses the
`AFX_SDK_ROOT` environment variable. Setting only a CMake variable is not equivalent. Use separate
x64 and ARM64 build folders and the selected package's compiler and library requirements.

Use the build-produced helper beside its executable, not the source template. Inspect how it sets
runtime paths, creates the config and chooses inputs and outputs. A helper run may write files; it
is not a read-only check.

On N1X, use the native ARM64 runtime and models. Do not reuse x64 TensorRT assets or assume an x64
GPU override exists in the ARM64 helper. Read the actual package's supported architecture and model
layout.

## Linux

Read the selected sample's build files, `run_effect.sh` or chain helper, config and parser. Do not
transpose Windows flags or paths. A wrapper may accept kHz while its config uses Hz: 16 kHz is 16000
Hz. Check the generated value against the actual WAV and model.

Read stream limits and input/output list syntax. Sequential clips and simultaneous streams are
different. Preserve requested concurrency; do not infer streams from channel count. Delayed-stream
samples are optional and effect-dependent, not microphone capture.

The optional Linux delayed-stream sample demonstrates arrival scheduling, not audio capture.
Its active mask prevents inactive streams from advancing state while older frames catch up; a
one-frame backlog needs an extra supported-size Run call, not a longer frame. Speaker Focus and
Studio Voice do not support delayed streams in the 3.0 guide. Read the shipped helper before
using its all-active option: short-option examples in the guide conflict.

Containers are a separate requested route. Use the selected container instructions and check host
GPU access and mounted output paths. Do not add Triton or install a container stack for an ordinary
native run.

## Writing sample configs

Both supplied config readers use a key and value on each line, not JSON, INI sections or
`key=value`. Write keys at the start of the line. Put comments on separate `#` lines and each key
only once: the inspected readers use map insertion, so a repeated key does not replace its first
value. They do not expand shell variables in values. Resolve paths before writing the config.

The Windows reader preserves scalar values, including embedded spaces and literal quote marks.
For example, write `input_wav C:\My Audio\speech.wav` without quotes around the value; quote the
config path in the shell command `effects_demo.exe -c "C:\My Audio\run.cfg"`. Do not add shell
quoting inside every config value. Follow that release's parser for Unicode and list fields.

For Windows chaining, `effect` names one declared combined selector; it is not a comma-separated
list of standalone effects. For denoiser 16→16 followed by superres 16→48, use
`effect denoiser16k_superres16kto48k`. The per-stage fields are comma-separated: two `model`
paths, `input_sample_rate 16000,16000`, `output_sample_rate 16000,48000` and
`intensity_ratio 1.0,1.0`. Confirm the selector against the selected release's sample parser or
generated helper. Use the first stage's input rate and last stage's output rate for WAV checks.
Keep one value per stage in those fields; do not paste Linux space-separated syntax into this config.

The supplied Linux `GetConfigValueList` supports double-quoted list entries. For example:

```text
input_wav_list "/data/My Audio/one.wav" "/data/My Audio/two.wav"
output_wav_list "/data/New Output/one.wav" "/data/New Output/two.wav"
```

That is two simultaneous streams, not a stereo file. Check older package readers before copying
this quoting behavior. Shell quoting the path after `-c` is a separate step. A semicolon still
separates consecutive clips within one stream entry; it is not another concurrent stream.

The supplied sample caps the input-stream list at 1024 entries. This is a sample limit, not a
promise that every model supports 1024 streams. The selected model's maximum, effect restrictions
and actual file-descriptor limit also apply. Each stream needs a matching output entry.
`frame_size` in a Linux config is milliseconds; API samples-per-frame selectors use sample counts.
For example, 10 ms at 48 kHz is 480 samples per stream, subject to the queried supported list.

For Linux superres, use explicit helper input/output rates (`-s 8 -o 16` or `-s 16 -o 48`) when
supported by the selected helper; config `sample_rate` is the first input rate in Hz. The guide
has abbreviated conflicting examples, so inspect generated config and loaded model rates before
running. `-c` selects where the helper writes a config; it is not the direct executable's full
option set. Folder input processes top-level files in the documented helper, not a recursive tree.

## Audio inputs and outputs

1. Inspect the actual WAV's encoding, channels and rate. Check that the selected sample can read it.
2. Match the WAV rate, configured input rate and model input rate. For chains, check every
   transition. A different output rate needs a supported super-resolution model and matching queried
   geometry.
3. Use a fresh output outside original audio, SDK and samples. Check resolved paths and existing
   file identity, including links, before writing.
4. A required conversion is a separate user choice and writes a separate file. Do not relabel
   metadata or silently downmix.
5. Include all inputs the chosen sample requires. Missing companion audio blocks that mode; do not
   invent a recording.

## Studio Voice options

Use [sample options](../SKILL.md#3-execute) for flags, profile IDs and model requirements. Inspect
when the selected sample applies the setting.

## ENA prerequisite evidence

Before ENA processing, record evidence for each Plan prerequisite:

1. Search the selected package's public headers and matching sample/parser for `ENA` or
   `Echo Noise Aware`. Trace the sample's ENA enable, model-load and processing path to the actual
   public declarations; record their names and file locations. Use the release's documented names,
   not an assumed symbol prefix. An ordinary-VAD or microphone-profile option does not establish ENA
   support. If names differ, trace the sample's wrapper/alias to its declaration and record that
   mapping. If equivalence to the public API cannot be established, report the discrepancy and
   stop ENA processing; do not assume names are interchangeable.
2. Read the sample's ENA model selection and resolve the model path. Check that file against the
   package README/model inventory or acquisition record for the selected release, platform and GPU
   architecture. Check a published checksum when provided. Record the path and compatibility record;
   a similar filename alone is insufficient. Missing model or compatibility evidence blocks ENA.
3. Check the documented 48-kHz microphone/reference layout and playback condition:
   - **Confirmed no playback:** the Windows Studio Voice LL sample accepts `enable_vad 1`
     without `input_farend_wav` and supplies zeros; record that condition. No playback file
     or synchronization record is needed.
   - **Playback exists:** require a documented synchronized pair or file-bound capture/export
     record establishing common timing. Equal durations alone are insufficient; missing timing
     evidence blocks this path. Do not estimate offsets or replace audible playback with zeros.
   - **Unknown playback:** ask whether playback was present before choosing either path.

## References

- [Windows build and sample
  layout](https://docs.nvidia.com/maxine/afx/3.0.0/WindowsAFXSDK/BuildTheSampleApplication.html)
- [Linux samples](https://docs.nvidia.com/maxine/afx/3.0.0/LinuxAFXSDK/SampleApplicationsLinux.html)
- [Studio Voice input
  requirements](https://docs.nvidia.com/maxine/afx/3.0.0/AboutTheEffects/AboutStudioVoiceEffect.html)
