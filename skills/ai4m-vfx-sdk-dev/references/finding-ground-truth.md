# Finding ground truth: headers, versions and the matching sample

Open this to find where the headers are, which SDK and feature versions are installed, and which sample
already uses the effect. The installed files are the answer; this file only says where to look.
The SDK uses 'feature' and 'effect' interchangeably.

## Locate `<VFXSDK_ROOT>`

In order: the path the user gives; the `VFXSDK_ROOT` entry in an existing `CMakeCache.txt` (search the
user's build folders; do not assume a folder name); the paths searched by the samples'
`cmake/FindVFXSDK.cmake`.

Look nowhere else, and never read shell profiles such as `~/.bashrc`, which can hold keys; check a variable
by name instead.

## Headers and versions

Search under `<VFXSDK_ROOT>` rather than assuming a layout:

| Look for | It tells you |
|---|---|
| `nvVideoEffects.h` | The `NvVFX_*` functions with doc comments and the generic selectors (images, model directory, stream, state, batch); its folder also holds `nvCVImage.h` and `nvCVStatus.h` |
| `nvCVImage.h` | `NvCVImage` functions, pixel formats, component types, layouts and memory spaces |
| `nvCVStatus.h` | Status names and comments |
| `videofx_version.h` | The SDK version |
| One header per feature under `features/*/include/` | The effect selector (`NVVFX_FX_*`), the feature `_VERSION` and, for some effects, effect-specific selectors and values |

- Read a selector with the lines around it: a comment may give its range, default or when it must be
  set. A selector existing in a header does not mean every effect accepts it; take the `Set` or `Get`
  function to use (`SetU32`, `SetF32` and so on) from the sample.

## The matching sample

- Search the samples' `apps/` for the effect selector: several apps run effects their names do not
  mention. Read the app's setup, per-frame loop and teardown.
- Each app's `CMakeLists.txt` lists the minimum feature versions it requires, and
  `cmake/VersionCheck.cmake` states the compatibility rule; compare them with the installed headers before
  trusting the sample.
- For a pattern rather than an effect, search the samples for it: several `NvVFX_CreateEffect` calls in one
  file (chaining), the batch apps and `utils/batchUtilities.*` (batching), `NvCVImage_Init` and
  `utils/nvCVOpenCV.h` (wrapping memory), `utils/nvCVLoggerExamples.*` (logging callbacks).
- Copy from the samples: buffers allocated once outside the frame loop, one persistent staging buffer,
  values read back after `Load`. Leave behind: global command-line flags, OpenCV display and key
  handling, the `run_*` scripts, and `goto` cleanup in a codebase that uses exceptions or RAII.
