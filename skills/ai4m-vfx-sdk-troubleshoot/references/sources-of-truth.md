# Sources of truth: where each release-specific fact lives

Every release-specific fact lives on the user's machine or in the public documentation. Read it there; never quote a
version, option, path, status number or requirement from memory.
The SDK uses 'feature' and 'effect' interchangeably.

## Everywhere

- **Status codes:** the `NvCV_Status` enum in `nvCVStatus.h` under `<VFXSDK_ROOT>` (`nvvfx/include` or `include`). The `Error: <text>` line an
  app prints is what `NvCV_GetErrorStringFromCode` returns: the same words as the comment next to the code in the
  header. Search the header for the text, or for the number. Codes can be added between releases.
- **The SDK logger:** the `[E]` lines above `Error:`. For more detail, the app's log options (`--help`), or the logger
  call in the core header for the user's own code.
- **App options:** `--help` first, the app README as a cross-check, and the argument parser in the app's `.cpp` (the
  flag-parsing function and the checks in `main`) when they disagree. The parser decides.
- **Versions:** the SDK Core version in `videofx_version.h` under `<VFXSDK_ROOT>` (on Linux also under `share/`); each
  feature's version define in `<VFXSDK_ROOT>/features/<feature>/include/*.h`; the samples release from
  `git describe --tags --always` and `git log -1 --oneline` in the checkout.
- **`<VFXSDK_ROOT>`** (the SDK Core folder): the `VFXSDK_ROOT:PATH=` line in the build folder's `CMakeCache.txt`;
  otherwise the default that the samples' `build_samples.sh` and `cmake/FindVFXSDK.cmake` search; otherwise ask.

## Download and install

- Supported GPUs, OS versions, deployments and driver minimums: the requirements page of the **installed** release
  ([Windows](https://docs.nvidia.com/maxine/vfx/latest/WindowsVFXSDK/GetStartedonWindows.html),
  [Linux](https://docs.nvidia.com/maxine/vfx/latest/LinuxVFXSDK/GetStartedonLinux.html)), plus the effect's docs page
  and the app README, which can raise the driver minimum.
- Which features the installed SDK offers, and the accepted GPU values: the feature install script's list and help
  options, run in `<VFXSDK_ROOT>/features`.
- Which features are installed: the folders under `<VFXSDK_ROOT>/features/`.
- The GPU's compute capability: `nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader`, or
  [developer.nvidia.com/cuda-gpus](https://developer.nvidia.com/cuda-gpus).

## Configure and build

- How the samples find the SDK and decide whether a feature version is acceptable: `cmake/FindVFXSDK.cmake` and
  `cmake/VersionCheck.cmake` in the checkout.
- Build options (such as making skips fatal, or building the Triton clients): `apps/CMakeLists.txt`.
- Which features each app needs, and at which version: the pins in that app's `CMakeLists.txt`, not its README.
- What was built: the executables actually present in the build or install folder. A build's exit code and the
  documented output paths don't show which apps were built.
- Platform-specific steps (the Linux build script, Windows on Arm, OpenCV): the samples README and
  `external/README.md`.

## Start-up and model load

- What an app needs at run time: the generated wrapper script next to the executable. Read it as text: the PATH it
  sets (Windows), the environment script it sources (Linux), and the model folder it passes.
- On Linux, the runtime versions, folders and variables the samples expect: the samples' `setup_env.sh`.

## Arguments, inputs and outputs

- Input rules (formats, sizes, minimums, scaling ratios, batch rules) and app-specific helpers (codec backends,
  packaging scripts): the app README, and each helper script's own header for its exit codes.

## The user's own code

- The installed headers and the matching sample `apps/<App>/<App>.cpp` (`integration-pitfalls.md`).

## Triton

- Server install, start-up and model repository: the [Triton guide](https://docs.nvidia.com/maxine/triton/index.html)
  and its [install page](https://docs.nvidia.com/maxine/triton/latest/GetStarted/InstallServerandSDK.html) for the
  installed release.
- The client's address, transport and effect options: its `--help`.

## Containers

- The samples' `docker/` README and scripts: the image, its mounts, and what does not run inside a container.
