# Integration errors: the user's own code

Open this when the user's own application (not a sample) gets an SDK status, crashes, or "succeeds" with black, white,
garbled or unchanged output. This file says what is wrong and what must change; writing the code is the ai4m-vfx-sdk-dev
skill's job.

Two sources decide every question; read them in the user's environment first:
- the installed headers: the feature header in `<VFXSDK_ROOT>/features/<feature>/include/` and the core headers in
  `<VFXSDK_ROOT>` (`nvvfx/include` or `include`): selectors and their types, accepted formats, limits;
- the matching sample for the same effect (`apps/<App>/<App>.cpp`): call order, buffer formats, transfer scales,
  streams and state.

## First steps

1. Find the first call that returned non-zero. If the code doesn't check every `NvVFX_*` and `NvCVImage_*` status, the
   reported failure may be far from the real one: have each status logged with `NvCV_GetErrorStringFromCode`
   (ai4m-vfx-sdk-dev has the pattern).
2. Turn on the SDK logger at its most verbose level and re-run.
3. Compare the user's sequence with the matching sample, call by call.

## Errors that mislead

| Symptom | Possible cause | Suggested fix |
|---|---|---|
| `NVCV_ERR_INITIALIZATION`, `NVCV_ERR_BUFFER`, `NVCV_ERR_MISSINGINPUT`, or an output buffer that never changes | What must be set before load, and which images are bound before or after it, differs by effect | Follow the matching sample's order exactly |
| `NVCV_ERR_SELECTOR` for a selector the header lists | A set or get call with the wrong data type returns this, not a parameter error | Use the type from the installed header; treat selectors a release may not support as optional |
| `NVCV_ERR_PIXELFORMAT`, `NVCV_ERR_MISMATCH`, `NVCV_ERR_RESOLUTION` or a similar format error | A bound image differs from the sample's allocation (format, component type, layout, memory) or the README's size rules | Allocate as the sample does; convert frames with `NvCVImage_Transfer` |
| Load fails only in the user's app while the sample works | The model directory isn't set before load (some effects need it), or the DLL search path differs | Set the model directory; launch with the wrapper's PATH (`common-pitfalls.md`) |
| `NVCV_ERR_MODELSUBSTITUTION` | Another model variant was used; a notification, not a failure | Log it and continue |

## Wrong output with no error: check in this order

1. **Transfer scale.** Float buffers expect 0–1: 8-bit → float needs `1/255`, float → 8-bit needs `255`. A missing
   output scale gives near-black output; a missing input scale gives white or blown-out output.
2. **Synchronization.** Reading results before the stream finishes gives black, partial or previous-frame output.
3. **Transfer back**, into the buffer that is actually saved or shown.
4. **Channel order** (BGR vs RGB) swaps colours; **layout** (planar vs chunky) gives tiles or stripes; a wrong
   **pitch** gives shear.
5. **Output type.** A single-channel mask looks black where the background is.
6. **Strength or mode.** Zero strength or a pass-through mode makes the output equal the input.
7. **State.** One state object per stream, reset at cuts and input switches; otherwise smearing after a cut.

Verify by comparing one frame with the matching sample app's output on the same input. Hand the code change to
ai4m-vfx-sdk-dev. A crash inside the SDK with valid inputs and every status checked goes into a support report.
