# Project setup: build, runtime, code structure and dependencies

Open this when adding the SDK to a build, structuring the code, or proposing any new library.

## Build

- Copy `cmake/FindARSDK.cmake` from the samples into the project, and `cmake/VersionCheck.cmake` if you
  want the samples' feature-version check. Read your copy for the targets it creates (SDK Core, the
  NvCVImage library, an optional volume library, and one INTERFACE target per installed feature, named after
  the feature header) and the properties it sets (runtime library folder, model folder, feature versions);
  do not hard-code paths it already finds. Reference your copies, not the samples checkout: the project's
  CMake files must not contain an absolute path from this machine. If the project links the OpenCV build
  that the samples include on Windows, take its folder from a cache variable the user sets at configure
  time, with no default from this machine.
- Pass `ARSDK_ROOT` as a CMake variable at configure time (`-DARSDK_ROOT=...`; the find module ignores an
  environment variable of that name), use the CMake minimum in the samples README, and record the SDK path
  and version the configure step prints. Link the SDK Core target, the NvCVImage target and the target of
  every feature the code creates (its include folder provides the feature header).
- The find module caches the library and model folders it found and keeps them when the build folder is
  configured again with a different `ARSDK_ROOT`. To switch or move the SDK, configure a new build folder or
  use `cmake --fresh` (CMake 3.24 or later), and check the printed path.
- Fail the configure when a needed feature target is missing; by default the samples warn and skip that
  app instead.
- On Linux, link the dynamic-loader library as the samples do (`${CMAKE_DL_LIBS}`).
- When the SDK has no import libraries (check its `lib` and `bin` folders), the find module builds the
  SDK's proxy sources instead, and the proxy declares `extern char* g_nvARSDKPath;`: **define it exactly
  once** in the application (null, or a UTF-8 folder to load the SDK libraries from), or linking fails.
  Before relying on `g_nvARSDKPath`, read both proxy sources in the installed SDK to see which libraries
  it covers and when it is read; otherwise put the folders on `PATH`.
- Search both proxy sources for every SDK function the code calls: a function that `nvAR.h` declares but
  the proxy does not wrap fails at link time. The two proxies load their libraries at the first call and do
  not search the same way: at most one of them reads `g_nvARSDKPath`, and a failed load may not be retried
  later in the process, so make an `NvAR_*` call (such as `NvAR_ConfigureLogger`) before any
  `NvCVImage_*` call. With the proxy, a missing library does not stop the application from starting; the
  first SDK call returns a status instead, so check the very first call and report it.

## Runtime libraries and models

- **Windows**: make the SDK runtime folder and the library folder of every feature you use loadable (the
  find module reports both): on `PATH` for the process (the samples set it with `VS_DEBUGGER_ENVIRONMENT`
  and their run scripts), through `g_nvARSDKPath`, or by copying the libraries next to the executable
  after checking the redistribution terms in the license files listed under "Dependencies and licenses".
  Do the same for the folder of any other library you use.
- **Windows default folder**: unless the application sets `g_nvARSDKPath` or the variable that the AR SDK
  documentation (Environment Variables) describes for using the application folder, the Windows proxy points
  the library search at a default install folder that is searched before `PATH`, so an older SDK installed
  there could be loaded instead; read the proxy to confirm for your SDK. Set that variable only for the
  application's own process.
- **Linux**: put the SDK library folder, the `lib` folder of every feature you use, and the CUDA and
  TensorRT runtime folders on `LD_LIBRARY_PATH`, as the samples' `setup_env.sh` does.
- **Models**: set the model directory before `Load`, defaulting to the model folder the find module reports
  (the feature installer puts the models there) and allowing an override; never hard-code a path from the
  build machine. Some features also need a model variant selected by a property; the matching sample shows
  it.

## Code structure

Keep frame I/O in its own file. One SDK adapter owns the feature handles, GPU buffers, staging buffer, output
arrays and the CUDA stream if it creates one: `init` creates, sets, loads and binds; `process` transfers in,
runs, synchronizes and copies results out; the destructor tears down in the lifecycle order in
`references/sdk-usage.md` (handles before the buffers bound to them, an owned stream last); it records which
call failed. A stream the caller passes in is borrowed: use it, synchronize it, never destroy it.
Output arrays live as long as the adapter and are never resized after binding. If frames already live in GPU
memory, give the adapter an entry point that takes GPU images directly.

## Dependencies and licenses

Prefer what is already there: the user's own I/O, or the OpenCV the samples use (included in the samples
on Windows; a system package on Linux). For every dependency the plan adds or relies on, state its name,
its license and whether it is linked or only invoked as a tool, and point to its license file rather than
interpreting it:

| Component | License file |
|---|---|
| Reused samples code (`cmake/`, `utils/`) | `LICENSE` in the samples, and each file's SPDX header |
| The SDK and each feature | The `license` folders under `<ARSDK_ROOT>` and each `features/<feature>`, and `ThirdPartyLicenses.txt` in the SDK runtime folder |
| OpenCV used by the samples | `external/ThirdPartyLicenses.txt` in the samples for the included Windows build; otherwise the license of the OpenCV (and any FFmpeg) build actually used |
| Other libraries included in the samples (`external/`) | `external/ThirdPartyLicenses.txt`, and the license file in that library's folder under `external/` where there is one |
