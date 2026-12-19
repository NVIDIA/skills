# Sources of truth: where each release-specific fact lives

Every release-specific fact lives on the user's machine or in the public documentation. Read it there; never quote a
version, option, path, status number or requirement from memory.
The SDK uses 'feature' and 'effect' interchangeably.

## Everywhere

- **Status codes:** the `NvCV_Status` enum in `nvCVStatus.h` under `<ARSDK_ROOT>` (`nvar/include` or `include`). The
  status description an app prints (`ERROR: <text>, line <n>` or `Error: <text>`) is what
  `NvCV_GetErrorStringFromCode` returns: the same words as the comment next to the code in the header. Search the
  header for the text, or for the number. Codes can be added between releases; the public
  [return codes page](https://docs.nvidia.com/maxine/ar/latest/API/Reference/return-codes.html) lists names and
  meanings but no numbers, and can lag the installed header.
- **The SDK logger:** the `[E]` lines, on stderr by default. For more detail, the app's log options (`--help`), or the
  logger call in the core header for the user's own code.
- **App options:** `--help` first, the app README as a cross-check, and the argument parser in the app's `.cpp` (the
  flag-parsing function and the checks in `main`) when they disagree. The parser decides.
- **App exit codes:** the app's own error table and `main` in its `.cpp`. Samples return their own codes, argument
  errors or an SDK status, differently per app, so the number alone names nothing.
- **Versions:** the SDK Core version in `arsdk_version.h` under `<ARSDK_ROOT>` (on Linux also under `share/`); each
  feature's version define in `<ARSDK_ROOT>/features/<feature>/include/*.h`; the samples release from
  `git describe --tags --always` and `git log -1 --oneline` in the checkout.
- **`<ARSDK_ROOT>`** (the SDK Core folder): the `ARSDK_ROOT:PATH=` line in the build folder's `CMakeCache.txt`;
  otherwise the default that the samples' `build_samples.sh` and `cmake/FindARSDK.cmake` search; otherwise ask.
- **Documentation:** the online docs, not the offline copy inside the SDK package, which can be older than the SDK it
  ships with.

## Download and install

- Supported GPUs, OS versions, deployments and driver minimums: the requirements page of the **installed** release
  ([Windows](https://docs.nvidia.com/maxine/ar/latest/WindowsARSDK/Windows.html),
  [Linux](https://docs.nvidia.com/maxine/ar/latest/LinuxARSDK/Linux.html)); older releases are under the docs'
  version switcher.
- Which features the installed SDK offers, and the accepted GPU values: the feature install script's list and help
  options, run in `<ARSDK_ROOT>/features`.
- Which features are installed: the folders under `<ARSDK_ROOT>/features/`.
- The GPU's compute capability: `nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader`, or
  [developer.nvidia.com/cuda-gpus](https://developer.nvidia.com/cuda-gpus).
- Install steps and where the script finds the key: the install page
  ([Windows](https://docs.nvidia.com/maxine/ar/latest/WindowsARSDK/InstalltheARSDK.html),
  [Linux](https://docs.nvidia.com/maxine/ar/latest/LinuxARSDK/InstalltheARSDK.html)) and the README and script in
  `<ARSDK_ROOT>/features`.
- Environment variables the SDK reads (model folder, DLL search): the
  [Environment Variables page](https://docs.nvidia.com/maxine/ar/latest/WindowsARSDK/EnvironmentVariables.html).

## Configure and build

- How the samples find the SDK and decide whether a feature version is acceptable: `cmake/FindARSDK.cmake` and
  `cmake/VersionCheck.cmake` in the checkout.
- Which bundled media must be real files rather than Git LFS pointers: `cmake/VerifySampleResources.cmake`.
- Build options (such as making skips fatal, or building the Triton clients): `apps/CMakeLists.txt`.
- The CUDA, TensorRT and cuDNN versions the Linux samples expect: `apps/CMakeLists.txt` and `build_samples.sh`.
- Which features each app needs, and at which version: the pins in that app's `CMakeLists.txt`, not its README.
- What was built: the executables actually present in the build or install folder. A build's exit code and the
  documented output paths don't show which apps were built.
- Platform-specific steps (the Linux build script, Windows on Arm, OpenCV): the samples README and each app's README.

## Start-up and model load

- What an app needs at run time: the generated wrapper script next to the executable. Read it as text: the PATH it
  sets (Windows), the environment script it sources (Linux), and the model folder it passes.
- On Linux, the runtime versions, folders and variables the samples expect: the samples' `setup_env.sh`.
- How the SDK library itself is located on Windows: `nvARProxy.cpp` in `<ARSDK_ROOT>/nvar/src` (the samples compile
  it in) and the Environment Variables page above.

## Arguments, inputs and outputs

- Input rules (formats, sizes, audio formats, companion files) and app-specific helpers (codec backends, packaging
  scripts): the app README, and each helper script's own text.

## The user's own code

- The installed headers and the matching sample's sources under `apps/<App>/` (`integration-pitfalls.md`).
- The API pages: [functions](https://docs.nvidia.com/maxine/ar/latest/API/Reference/functions.html),
  [properties](https://docs.nvidia.com/maxine/ar/latest/API/Architecture/properties.html),
  [multiple GPUs](https://docs.nvidia.com/maxine/ar/latest/API/Architecture/gpus.html).

## Triton

- Server install, start-up and model repository: the [Triton guide](https://docs.nvidia.com/maxine/triton/index.html)
  and its [install page](https://docs.nvidia.com/maxine/triton/latest/GetStarted/InstallServerandSDK.html) for the
  installed release.
- The client's address, transport and effect options: its `--help`.

## Containers

- The samples' `docker/` README and scripts: the image, its mounts, and what does not run inside a container.
- The [Run SDK in a Container](https://docs.nvidia.com/maxine/ar/latest/LinuxARSDK/RunSDKinaContainer.html) page.
- GPU access from Docker: the
  [NVIDIA Container Toolkit install guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
