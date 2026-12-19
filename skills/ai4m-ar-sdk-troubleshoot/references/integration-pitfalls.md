# Integration errors: the user's own code

Open this when the user's own application (not a sample) gets an SDK status, crashes, fails to link, or "succeeds"
with black, white, garbled or unchanged output, or with empty, zero or misplaced results. This file says what is
wrong and what must change; writing the code is the ai4m-ar-sdk-dev skill's job.

Two sources decide every question; read them in the user's environment first:
- the installed headers: the feature header in `<ARSDK_ROOT>/features/<feature>/include/` and the core headers under
  `<ARSDK_ROOT>` (`nvar/include` or `include`): functions, feature IDs, structures, image formats and status codes;
  the keys and their types are built by macros, so read them on the docs'
  [properties page](https://docs.nvidia.com/maxine/ar/latest/API/Architecture/properties.html);
- the matching sample for the same feature (its sources under `apps/<App>/`, including any engine file next to the
  app's `.cpp`): call order, which keys are set before and after load, buffer formats and sizes, streams and state.

## First steps

1. Find the first call that returned non-zero. If the code doesn't check every `NvAR_*` and `NvCVImage_*` status, the
   reported failure may be far from the real one: have each status logged with `NvCV_GetErrorStringFromCode`
   (ai4m-ar-sdk-dev has the pattern).
2. Turn on the SDK logger at its most verbose level and re-run.
3. Compare the user's sequence with the matching sample, call by call.

## Errors that mislead

| Symptom | Possible cause | Suggested fix |
|---|---|---|
| `NVCV_ERR_INITIALIZATION`, `NVCV_ERR_BUFFER`, `NVCV_ERR_MISSINGINPUT`, or an output buffer that never changes | What must be set before load, and which images are bound before or after it, differs by effect | Follow the matching sample's order exactly |
| `NVCV_ERR_SELECTOR` | A misspelled or unsupported key: keys are strings, so a typo compiles | Compare the key with the properties page and the sample, character by character; treat keys a release may not support as optional |
| `NVCV_ERR_PIXELFORMAT`, `NVCV_ERR_MISMATCH`, `NVCV_ERR_RESOLUTION` or a similar format error, often with `[E] Wrong image format: ...` | A bound image differs from the sample's allocation (format, component type, layout, memory) or the README's size rules | Allocate as the sample does; convert frames with `NvCVImage_Transfer`; take the format and layout from the `[E]` line, not the memory type it names |
| Load fails only in the user's app while the sample works, often `NVCV_ERR_FILE` with `[E] loadTrtModel: model file does not exist at the path ...` | The model directory isn't set before load (the SDK then tries an environment variable or the current folder), or the DLL search path differs | Set the model directory; launch with the wrapper's PATH (`common-pitfalls.md`) |
| `NVCV_ERR_MODELSUBSTITUTION` | Another model variant was used; a notification, not a failure | Log it and continue |
| `NVCV_ERR_UNIMPLEMENTED` from a set or get call | The accessor's type doesn't match the key's type (for example a float setter on an integer key) | Use the accessor for the type the properties page gives |
| `NVCV_ERR_PARAMREADONLY` | The key is a read-only value of that feature | Read it instead; size buffers from it |
| `NVCV_ERR_INITIALIZATION` at `NvAR_Run`, with `[E] Cannot run feature since NvAR_Load() failed` | Load was never called, or failed and its status wasn't checked | Find and fix the earlier failing call |
| `NVCV_ERR_MISSINGINPUT` at `NvAR_Run` after a binding call failed | A rejected binding (for example a pixel-format status) leaves the input unbound | Report the first failing call, not the run |
| `NVCV_ERR_LIBRARY` at `NvAR_Create`, with `[E] Failed to load library: ...` in the log | That feature isn't installed in the SDK the app loads, or the feature ID is wrong | Check `<ARSDK_ROOT>/features/`; installing belongs to ai4m-ar-sdk-setup |
| The first SDK call fails with `NVCV_ERR_LIBRARY`, and the error string reads `Cannot find nvCVImage DLL or its dependencies` | The SDK proxy compiled into the app can't find the SDK libraries: their folder isn't on the process's search path and the proxy wasn't told where they are | Launch with the wrapper's PATH for that process, or set the SDK path the proxy reads before the first SDK call (`nvARProxy.cpp`; ai4m-ar-sdk-dev has the pattern) |
| Every `NvCVImage_*` call keeps failing with `NVCV_ERR_LIBRARY` while `NvAR_*` calls work (Windows) | An image call ran before any `NvAR_*` call: the image proxy tried to load its library before the SDK folder was applied, and keeps that failure for the life of the process | Make the first SDK call an `NvAR_*` call, or put the SDK folder on the process's PATH; restart the process |
| `NVCV_ERR_EFFECT` | A null or destroyed feature handle, often after a create whose status wasn't checked | Check the create status first |
| `NVCV_ERR_WRONGGPU` | The current CUDA device isn't the GPU selected for the SDK | Make the selected GPU current before allocating buffers and loading, as the [multiple-GPUs page](https://docs.nvidia.com/maxine/ar/latest/API/Architecture/gpus.html) describes |
| `unresolved external symbol` for an `NvAR_*` function the header declares (Windows) | The SDK proxy source the app compiles doesn't wrap every declared function | Check `nvARProxy.cpp` for it; avoid the function or report it (support report) |
| A configuration change has no effect, and no error | Setting a configuration key after load can return success, so the status doesn't show whether it took effect | Set configuration before load, as the sample does; reload after changing it |
| A crash inside `NvAR_Run`, or corrupted results, with every status successful | An output array or structure smaller than the feature writes (batch size times the per-item count); the size passed when binding isn't validated | Size every output from the feature's read-only counts after load, as the sample does |

## Wrong output with no error: check in this order

1. **Input image.** The format, component type and memory the sample uses, converted with `NvCVImage_Transfer`; an
   image that doesn't match may be rejected when bound, or run and find nothing.
2. **Synchronization.** Reading results before the stream finishes gives black, partial or previous-frame output.
3. **Transfer back**, into the buffer that is actually saved or shown.
4. **Channel order** (BGR vs RGB) swaps colours; **layout** (planar vs chunky) gives tiles or stripes; a wrong
   **pitch** gives shear.
5. **Counts and confidence.** Read how many items the feature filled and their confidence before using the arrays;
   unfilled entries are not detections, and a wrong input order or layout leaves them empty or misplaced.
6. **Strength or mode.** Zero strength or a pass-through mode makes the output equal the input.
7. **State.** One state object per stream, reset at cuts and input switches; otherwise smearing after a cut.
8. **Delayed outputs.** Some features return results for an earlier frame and flag when an output is ready; treating
   every output as the current frame's misaligns or empties the first frames. Follow the sample's ready and flush
   handling, and bind outputs to the buffers that are actually read.
9. **Coordinates.** Results are in the input image's pixel space; 3D results follow the coordinate systems appendix
   of the docs.

Verify by comparing one frame with the matching sample app's output on the same input. Hand the code change to
ai4m-ar-sdk-dev. A crash inside the SDK with valid inputs and every status checked goes into a support report.
