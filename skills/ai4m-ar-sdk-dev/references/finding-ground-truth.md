# Finding ground truth: headers, versions and the matching sample

Open this to find where the headers are, which SDK and feature versions are installed, where property keys
come from, and which sample already uses the feature. The installed files are the answer; this file only
says where to look.
The SDK uses 'feature' and 'effect' interchangeably.

## Locate `<ARSDK_ROOT>`

In order: the path the user gives; the `ARSDK_ROOT` entry in an existing `CMakeCache.txt` (search the
user's build folders; do not assume a folder name); the paths searched by the samples'
`cmake/FindARSDK.cmake`.

Look for the samples checkout (`<SAMPLES>`) in folders the user named, the session folder and its parents,
and the home folder; ask rather than search whole drives.

Look nowhere else (never `find /`), and never read shell profiles such as `~/.bashrc`, which can hold keys;
check a variable by name instead.

## Headers and versions

Search under `<ARSDK_ROOT>` rather than assuming a layout:

| Look for | It tells you |
|---|---|
| `nvAR.h` | The `NvAR_*` functions with doc comments (create, load, run, destroy, the typed set and get accessors, the CUDA stream wrappers, the logger); its folder also holds `nvAR_defs.h`, `nvCVImage.h` and `nvCVStatus.h` |
| `nvAR_defs.h` | The property-key macros (`NvAR_Parameter_Config`, `_Input`, `_Output`, `_InOut`), the structures that outputs are written into (boxes, points, quaternions) and shared constants such as the temporal-filter bits |
| `nvCVImage.h` | `NvCVImage` functions, pixel formats, component types, layouts and memory spaces |
| `nvCVStatus.h` | Status names and comments |
| `arsdk_version.h` (in `<ARSDK_ROOT>`, or its `share` folder on Linux) | The SDK version |
| One header per feature under `features/*/include/` | The feature ID (`NvAR_Feature_*`), the feature `_VERSION` and, for some features, feature-specific constants and structures |
| The proxy sources next to the headers (`src` folder) | Which functions an application built without import libraries can call (`references/project-setup.md`) |

- Property keys are in no header: the key macros turn whatever name they are given into a string, so a
  misspelled or invented key compiles and only fails when the set or get call runs. A key existing in the
  documentation does not mean every feature accepts it; take each key, and the set or get function to use
  with it (`NvAR_SetU32`, `NvAR_SetF32`, `NvAR_SetObject` and so on), from the sample.
- For a key the sample does not set, use the feature's properties page in the AR SDK documentation
  (`https://docs.nvidia.com/maxine/ar/index.html`, API Architecture section), which lists the keys each
  feature accepts, their types and what they mean, and say in the plan that no sample exercises it. A key
  that is in neither is not used.

## The matching sample

- Search the samples' `apps/` for the feature ID: several apps create features their names do not
  mention. Read the app's setup, per-frame loop and teardown, including the helper source files its
  `CMakeLists.txt` builds (several apps keep the SDK calls in a separate engine class).
- Each app's `CMakeLists.txt` lists the minimum feature versions it requires, and
  `cmake/VersionCheck.cmake` states the compatibility rule; compare them with the installed headers before
  trusting the sample.
- For a pattern rather than a feature, search the samples for it: several `NvAR_Create` calls in one app
  (chaining), the Triton client apps and `utils/batchUtilities.*` (batching and state objects),
  `utils/nvCVOpenCV.h` (wrapping memory), `utils/nvCVLoggerExamples.*` (logging callbacks).
- Copy from the samples: buffers allocated once outside the frame loop, one persistent staging buffer,
  values read back after `Load`. Leave behind: global command-line flags, OpenCV display and key
  handling, the `run_*` scripts, `goto` cleanup in a codebase that uses exceptions or RAII, fixed array
  sizes where a size can be read back, and calls whose status the sample ignores.

## Documentation versus headers

Some documentation snippets do not compile as printed. Take signatures from the `nvAR.h` you build with (it
differs by platform) and call order from the sample; where the documentation disagrees, follow them.
