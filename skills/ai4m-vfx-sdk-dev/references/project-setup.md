# Project setup: build, runtime, code structure and dependencies

Open this when adding the SDK to a build, structuring the code, or proposing any new library.

## Build

- Copy `cmake/FindVFXSDK.cmake` from the samples into the project, and `cmake/VersionCheck.cmake` if you
  want the samples' feature-version check. Read your copy for the targets it creates (SDK Core, the
  NvCVImage library, and one INTERFACE target per installed feature) and the properties it sets (runtime
  library folder, model folder, feature versions); do not hard-code paths it already finds.
- Pass `VFXSDK_ROOT` as a CMake variable at configure time, use the CMake minimum in the samples README,
  and record the SDK version the configure step prints.
- Fail the configure when a needed feature target is missing; by default the samples warn and skip that
  app instead.
- When the SDK has no import libraries (check its `lib` and `bin` folders), the find module builds the
  SDK's proxy sources instead, and the proxy declares `extern char* g_nvVFXSDKPath;`: **define it exactly
  once** in the application (null, or a UTF-8 folder to load the SDK libraries from), or linking fails.
  Before relying on `g_nvVFXSDKPath`, read both proxy sources in the installed SDK to see which libraries
  it covers and when it is read; otherwise put the folders on `PATH`.

## Runtime libraries and models

- **Windows**: make the SDK runtime folder and the library folder of every feature you use loadable (the
  find module reports both): on `PATH` for the process (the samples set it with `VS_DEBUGGER_ENVIRONMENT`
  and their run scripts), through `g_nvVFXSDKPath`, or by copying the libraries next to the executable
  after checking the redistribution terms in the license files listed under "Dependencies and licenses".
  Do the same for the folder of any other library you use.
- **Linux**: put the SDK library folder and the `lib` folder of every feature you use on `LD_LIBRARY_PATH`,
  as the samples' `setup_env.sh` does.
- **Models**: for effects that use model files, set the model directory before `Load`, defaulting to the
  model folder the find module reports and allowing an override; never hard-code a path from the build
  machine. Not every effect uses model files; the matching sample shows whether it sets a model directory.

## Code structure

Keep frame I/O in its own file. One SDK adapter owns the effect handle, GPU buffers, staging buffer and
CUDA stream: `init` creates, sets and loads; `process` transfers in, runs and transfers out; the
destructor tears down in reverse order of creation; it records which call failed. If frames already live
in GPU memory, give the adapter an entry point that takes GPU images directly.

## Dependencies and licenses

Prefer what is already there: the user's own I/O, or the OpenCV the samples use (included in the samples
on Windows; a system package on Linux). For every dependency the plan adds or relies on, state its name,
its license and whether it is linked or only invoked as a tool, and point to its license file rather than
interpreting it:

| Component | License file |
|---|---|
| Reused samples code (`cmake/`, `utils/`) | `LICENSE` in the samples, and each file's SPDX header |
| The SDK and each feature | The `license` folders under `<VFXSDK_ROOT>` and each `features/<feature>`, and `ThirdPartyLicenses.txt` in the SDK runtime folder |
| OpenCV used by the samples | `external/ThirdPartyLicenses.txt` in the samples for the included Windows build; otherwise the license of the OpenCV (and any FFmpeg) build actually used |
