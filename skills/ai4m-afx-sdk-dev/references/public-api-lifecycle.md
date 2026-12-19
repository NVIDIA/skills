# Using the public AFX API

## Sample reference and feature guards

When in doubt, use the matching package's `effects_demo.cpp` as the SDK reference. Read its build
files and installed-feature discovery, including generated `features.gen.h`. Keep guards around
feature-specific includes, declarations and calls. The inspected Windows sample uses `#if
EFFECT_NVAFXSTUDIOVOICELOWLATENCY`; Linux uses `#ifdef ENABLE_STUDIO_VOICE_LOW_LATENCY`. These are
platform-specific examples, not a universal macro. Do not force-enable a feature whose definitions
are absent.

## Before coding

Answer these from the selected public headers and matching sample:

1. Which effect or declared chain implements the request, and in what order?
2. Which rates, channels, frame sizes and input/output pointer layout does it use?
3. Which settings and model paths must be supplied before load?
4. Which state belongs to a stream, and how are unrelated clips reset?
5. Does it need companion inputs or optional models?
6. What makes the output valid, including final-frame padding or latency?
7. What limits apply to streams, batching, device selection and this platform?

If a required answer is missing or conflicts with the documentation, stop that code path and ask for
the relevant declaration or sample excerpt.

## Lifecycle and buffers

Create the handle, set required parameters, negotiate a supported frame size when the effect
requires it, then load. After a successful load, query input/output rates, channel counts and
samples per input/output frame before allocating buffers. Follow the sample's float-buffer and
pointer-array layout. Super-resolution input and output sizes can differ.

Check each required call's returned status before dependent work. Run the effect on the supported
input frames. Destroy every successfully created owned handle exactly once, on errors as well as
success. Do not destroy an uncreated handle or unload its library first. Keep file I/O outside this
lifecycle.

Before destroy, move the handle out of its owner and set that owner to null. Check and report
the destroy status, but do not retry the same handle after an error. The SDK may already have
consumed it. Keep the original processing error if cleanup also fails.

## Sizing queries

For a documented list-sizing query, preserve the function, selector, pointer and capacity. The
null-buffer call may return `NVAFX_STATUS_OUTPUT_BUFFER_TOO_SMALL` and the required count. Check the
count against allocation limits, allocate, then require success from the populated call. This rule
does not apply to an arbitrary failed scalar `NvAFX_GetU32`.

`NvAFX_GetSupportedDevices` is Windows-only and unsupported on chained handles. Set the model path
first and use its documented sizing sequence. Do not invent an SDK query for the handle's creation
type; track the creation call in the application.

## Frame sizes, units and buffer layout

Set `NVAFX_PARAM_INPUT_SAMPLE_RATE` before querying
`NVAFX_PARAM_SUPPORTED_NUM_SAMPLES_PER_FRAME`. In the documented list query, start with a null
pointer and count zero; expect `NVAFX_STATUS_OUTPUT_BUFFER_TOO_SMALL` plus a positive count,
allocate that many U32 elements, then require `NVAFX_STATUS_SUCCESS` from the populated query.
Select a returned value with `NVAFX_PARAM_NUM_SAMPLES_PER_INPUT_FRAME` before load only when
the selected platform/effect documents that setter. For the N1X 3.1 denoiser, load first and
query `NVAFX_PARAM_NUM_SAMPLES_PER_INPUT_FRAME` with `NvAFX_GetU32`; do not set a guessed 240
or 480. The reviewed 48-kHz denoiser returned 480, which is an observation, not a universal size.
Use current declared selectors, not deprecated aliases copied from an old guide example.

After load, query both channel counts and both samples-per-frame counts. `NvAFX_Run` takes CPU
float buffers, with one pointer per channel. In the supplied Linux batched sample, each channel
buffer contains stream 0's frame, then stream 1's frame, and so on. For `B` streams and queried
input/output lengths `Nin`/`Nout`, allocate `B*Nin` floats per input channel and `B*Nout` per
output channel. The Run arguments remain `Nin` samples per stream and the input channel count;
do not pass `B*Nin` as its frame length. Windows uses one stream. Check allocation arithmetic
before multiplying by `sizeof(float)`.

For example, two mono streams with a supported 10-ms input at 48 kHz need 960 input floats in
one channel buffer, but `NvAFX_Run` receives 480 as its input-frame length and 1 as its channel
count. This arithmetic is illustrative, not a query result from a real model. Stereo interleaving
and GPU device pointers are not this CPU channel-buffer layout.

The SDK expects normalized float input in [-1,+1]. Decode signed PCM in the I/O adapter, preserve
buffer ownership through the call, and query output size separately for superres. Do not send an
arbitrary short final frame: use the matching sample's padding and output trimming, then check the
actual duration. API success alone does not prove a sample's tail-writing code is correct.

Ordinary `NVAFX_PARAM_ENABLE_VAD` uses `NvAFX_SetU32` with 0 or 1 in the 3.0 contract. With VAD
supported and enabled, query `NVAFX_PARAM_VAD_RESULT` through `NvAFX_GetBoolList` after Run. Do
not confuse that typed setter/result with the optional ENA declarations in a supplied feature header.

## Stream state

Use [State across recordings in SDK code](../SKILL.md#32-sdk-code) for the Windows/Linux reset
calls, clip boundaries and feature restrictions.

### Clip-boundary policy evidence

Complete the main checklist for the selected release, effect and platform. All four sources must
be available and reviewed; an unavailable source or incomplete comparison takes the blocked path.
For the chosen reset or independent-handle recreation policy, require all of the following:

- An applicable official public contract or effect guide explicitly permits that policy for the
  selected release, effect and platform.
- The selected public headers declare the required calls, and the matching sample's lifecycle
  handling does not conflict with that policy.
- None of the four reviewed sources explicitly forbids it or contradicts the required conditions.

Each source need not repeat the same permission. A **not stated** entry contributes no permission
and cannot override a restriction. If the remaining explicit evidence does not establish the
chosen policy, it is **unproven**: follow main item 2, request official clarification and keep
independent-clip processing blocked until it is resolved. General create/destroy declarations,
an experiment or the absence of a prohibition do not establish effect-specific recreation support.
Independent work still follows the dependency boundaries in Ask.

## Delayed streams on Linux

For a supported batched effect, `NVAFX_PARAM_ACTIVE_STREAMS` is a boolean list with one entry per
configured stream. Set it through `NvAFX_SetBoolList`. An inactive stream does not advance its
internal state on that Run call; feeding zero samples to an active stream is not the same operation.
The 3.0 guide excludes Speaker Focus and Studio Voice from delayed-stream support.

If streams 1 and 3 arrive one 10-ms frame late, process their older frame with only those streams
active, then mark all streams active and process the current frame. This needs two Run calls;
keep temporal order and each stream's data aligned. For a two-frame backlog, process the two older
frames before the current one. Keep each `NvAFX_Run` frame at the supported size. For late audio,
use `NVAFX_PARAM_ACTIVE_STREAMS` to preserve the AFX effect's per-stream audio-filter state; do
not call `NvAFX_Reset` merely because an audio frame arrived late. Use the matching
`effects_delayed_streams_demo` for the complete schedule, masks and config.

The delayed sample's helper options have conflicting short-form examples in the guide. Read the
shipped helper/help before choosing an all-active flag; do not assume `-a` and `-t` are interchangeable.

## GPU, cache and logging

Keep the intended device current for model load and runs. Do not combine SDK automatic GPU selection
with an incompatible user-managed context policy or switch a loaded effect to another device.

For application-controlled selection, call `cudaSetDevice` before load and keep the right device
current before each Run after other CUDA work. With SDK selection, set
`NVAFX_PARAM_USE_DEFAULT_GPU` to 1 before load, do not override its selected device, and do not
combine it with `NVAFX_PARAM_USER_CUDA_CONTEXT`. Automatic selection is not supported for chained
handles. On Linux, a chain may instead set `NVAFX_PARAM_CHAINED_EFFECT_GPU_LIST` through
`NvAFX_SetU32List` before load, with one CUDA device ID per stage; those are device IDs, not helper
architecture names. Windows supported-device results are ordered CUDA indices, with the most
preferred first.

Use cache selectors only when the selected public header exposes them. Choose an authorized writable
cache path before load when supported; do not delete models or caches as a default repair.

Copy the logger callback type and target rules from that platform's header. Windows `LoggingTarget`
is one enum value, not a bitmask. Combine Linux targets only where its header permits it. Use a
fresh log file and sanitize shared diagnostics.

For Windows CUDA graphs, `NVAFX_PARAM_DISABLE_CUDA_GRAPH` set to 1 before load disables them
where the header supports the selector. The guide contains inconsistent statements about defaults;
inspect the selected sample/settings and do not claim a universal default or apply this as every
CUDA-error fix. Windows on Arm TRT-RTX cache selectors are not x64 declarations merely because
both targets use Windows.

A file logger needs an existing parent directory and can overwrite the selected log file. Choose
a fresh local path. Copy the actual callback declaration: Windows takes user-data/message;
Linux takes severity/message/user-data. A callback signature cast does not make them equivalent.

## References

- [AFX application
  workflow](https://docs.nvidia.com/maxine/afx/3.0.0/UseAFXInApps/UseTheAFXSDKInApplications.html)
- [Public API functions](https://docs.nvidia.com/maxine/afx/3.0.0/APIReference/AFXFunctions.html)
- [Supported devices on
  Windows](https://docs.nvidia.com/maxine/afx/3.0.0/UseAFXInApps/GetSupportedDevicesOnWindows.html)
