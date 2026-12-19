# Packages, offline transfer and environment

## Choose the route

Use the selected package's instructions and the public [Windows
installation](https://docs.nvidia.com/maxine/afx/3.0.0/WindowsAFXSDK/InstallTheAFXSDK.html) or
[Linux installation](https://docs.nvidia.com/maxine/afx/3.0.0/LinuxAFXSDK/InstallTheAFXSDK.html)
guide. The developer workflow has a core SDK, selected feature packages and matching samples. An
existing integrated application uses its own supported runtime; it does not automatically need
developer headers or NGC credentials.

Reuse supplied compatible archives and installations. Download only missing components through a
documented route. Never ask for a key in chat; the user sets up authentication privately. Read which
credential names the shipped helper accepts without printing their values.

## Public 3.0 target requirements

| Target | Documented baseline |
|---|---|
| Windows x64 | Local Windows 10/11, NVIDIA Tensor Core GPU, driver 572.61 or newer |
| Windows ARM64 | NVIDIA N1X, native ARM64 package, driver 616.41 or newer |
| Windows sample build | Visual Studio 2017 C++ tools or newer; CMake 3.13 or newer for the Windows `-S`/`-B` workflow |
| Linux | Server/datacenter/cloud use, at least 10 GB RAM, NVIDIA Tensor Core GPU; Ubuntu 18.04, RHEL 8, CentOS 8 or Debian 10+ as listed in the guide |
| Linux driver/build | Driver 570.26 or newer; CMake 3.10+, g++ and Make |

The CMake command requirement is distinct from the historical 3.0 requirements below.
These are [Windows](https://docs.nvidia.com/maxine/afx/3.0.0/WindowsAFXSDK/GetStartedOnWindows.html)
and [Linux](https://docs.nvidia.com/maxine/afx/3.0.0/LinuxAFXSDK/GetStartedOnLinux.html) 3.0
requirements, not a promise for unlisted targets. Use the selected package's requirements for a
newer release. Linux driver branches 470/535/550 require checking the release's documented
[CUDA forward-compatibility route](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html)
and eligible GPU/driver combinations. This route runs applications built with newer CUDA on an
older supported Linux driver; it is not unconditional driver support. Inspect first and propose
a compatibility-package or runtime-path change only when needed and authorized.

Linux bundles CUDA 12.8.1, TensorRT 10.9.0.34 and cuDNN 9.7.1. Prefer its packaged runtime paths;
separately installed libraries can shadow them. The download host does not need those inference
requirements. Do not infer runtime support from a successful download or compiler configure.

## Before running a helper

Read its source and help for the selected platform: target architecture, feature names, version
selection, destination, overwrite behavior and credential logging. A Linux shell helper and a
Windows PowerShell helper do not share flags. Choose the script actually present, not a remembered
filename.

Use a separate destination when local files already exist. Preserve modifications and notices. Do
not use a force option, disable certificate checks or change execution policy to get past an
unexplained failure. Apply the publisher's supplied integrity checks and report which checks
actually ran; presence and size are not proof of verification.

For samples, use the release-compatible revision named by the package. Check required LFS payloads
when the checkout uses LFS; a pointer file is not the asset. Do not replace a documented revision
with the default branch simply because it is newer.

## Offline transfer

The download machine does not need the inference GPU. Select the target architecture and required
effects explicitly when auto-detection cannot identify the target. Transfer the complete package
layout with core, runtime libraries, feature headers, libraries, models, matching samples and
notices. Preserve receipts or manifests supplied by the package.

The target still needs the supported native runtime, GPU and driver. Do not mix x64 model/runtime
assets with an ARM64 package. Inspect Linux model and library paths rather than copying Windows
layout assumptions.

## Build and runtime

Read build-tool requirements separately from bundled runtime dependencies. Do not install a CUDA or
TensorRT stack merely because a packaged sample uses GPU inference. Explain a missing prerequisite
and the stage it blocks.

Build the selected sample with its real package configuration. Check actual feature discovery and
executable output, not only CMake's return code. Diagnose missing files, wrong extraction layout and
missing runtime search paths separately.

For a requested container route, read the matching container instructions, host GPU requirements and
volume mapping. Keep outputs accessible on the host. Do not install or start Docker, change global
limits or enable MIG as an automatic fix.

The [3.0 container example](https://docs.nvidia.com/maxine/afx/3.0.0/LinuxAFXSDK/UseSDKInContainers.html)
uses `samples/container` with Docker, NVIDIA Container Toolkit and host drivers already available.
It pre-downloads target-GPU features, builds with `./build_container_image.sh`, and maps a host
output folder with `./run_container_image.sh -m out`. The example's host mount is `/host` inside
the container; confirm the actual mount before writing/copying outputs. Use those commands only
when the selected package contains these scripts and the user requested container work. A built
image does not prove host GPU access or successful AFX processing.

If the user already uses MIG, the Linux guide requires a defined GPU instance and compute instance,
even when targeting the whole GPU. Inspect that existing setup; do not enable or repartition MIG
as a routine SDK fix.

## Failure evidence

When a feature is missing after extraction, inspect the archive listing and extractor errors.
Check free space and access at the selected extraction destination without changing permissions.
Compare the extracted headers, libraries and models with the archive layout, then check the selected
helper/build discovery rules. Keep incomplete extraction separate from a search-path failure;
propose a separate staging or path correction only when these checks support it.

Keep the exact command, working folder, status and relevant output. Do not expose credentials,
download random libraries or replace the whole installation. On a large Linux batch, check
stream/model limits, configured file counts and file descriptors before blaming every WAV. Propose a
scoped fix supported by those observations.
