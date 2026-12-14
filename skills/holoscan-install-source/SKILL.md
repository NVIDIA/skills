---
name: holoscan-install-source
description: "Build Holoscan SDK 5.x or compatible Camera and Multimedia companion modules from explicit source refs using each repository's build instructions."
license: Apache-2.0
metadata:
  author: "Holoscan Team <holoscan-team@nvidia.com>"
  version: "2.1.0"
  github-url: "https://github.com/nvidia-holoscan/holoscan-sdk"
  tags:
    - holoscan
    - installation
    - source
---

# Build Holoscan 5.x from Source

## Select the repository

Distinguish an SDK build from a companion-module build. The commands below
`Choose the source and prerequisites` build the SDK itself. Camera and
Multimedia are separate repositories with their own release versions and
wrappers; their 1.x versions are not SDK refs and do not need a `VERSION`
starting with 5. Use an existing compatible SDK development installation
when available instead of rebuilding the SDK solely to add a module.

Read the requested companion release's README and DEVELOPER.md, check its SDK
compatibility, and resolve the selected module ref to its full commit. Inspect
an existing checkout and preserve its changes, as for the SDK workflow below.
Confirm the source repository and ref are accessible before proposing a clone;
if a public release is not published, report the publication gap or use a
checkout the user supplied. Do not invent a public URL or substitute SDK sources.

### Camera

Use the selected
[Camera source release](https://github.com/nvidia-holoscan/holoscan-camera)
and its build guide. Camera 1.1 requires SDK 5.1 with Core and Sensor I/O;
Python builds additionally need matching SDK Python support. SDK wheels alone
do not provide the native SDK headers/CMake files needed to build Camera.
For a Python-only installation with published compatible Camera wheels, use
`holoscan-install-wheel` instead. Choose V4L2, SIPL, or Argus from the release's
platform/BSP matrix; source compilation does not establish support for an
unsupported hardware/backend combination. Follow the module's
`./holoscan_camera` commands rather than the SDK's `./run` commands.

### Multimedia

[Holoscan Multimedia](https://github.com/nvidia-holoscan/holoscan-multimedia)
is source-only for SDK 5.1 and provides C++ codec operators and examples. Use
the selected release's README and DEVELOPER.md; do not offer a `holoscan-multimedia` pip
install or assume the SDK metapackage/container includes it. Verify the SDK
Core/Sensor I/O development installation, CUDA, NVIDIA driver codec libraries,
and the device's NVDEC/NVENC capability before claiming codec support.

From the selected Multimedia checkout, the documented C++ decoder build is:

```bash
./holoscan_multimedia build h264_decode_example --language cpp
```

For a source-built SDK, the module guide selects its install prefix with
`HOLOSCAN_SDK_INSTALL_DIR` and a compatible development image with
`HOLOSCAN_CLI_BASE_IMAGE`. A sibling SDK checkout is not selected automatically.
Confirm the image/tag is published before using it; planned GA tags are not
available build inputs. Use the module's tests and inspect skips separately
from actual decoding/encoding. Follow its encoder/transcode guide when NVENC
is requested; a decoder build or driver installation alone proves neither
encoder availability nor codec execution. The SDK smoke tests below do not
qualify the Multimedia module.

## Choose the source and prerequisites

Use source for unpublished Early Access features, SDK changes, custom components,
or debug builds. This workflow uses the checkout's build container with Ubuntu
24.04 and CUDA 13. Select x86_64, SBSA, or an explicitly supported Jetson/IGX
platform from the requested release's matrix; SDK 5.1 supports qualified
integrated-GPU configurations with matching JetPack/IGX runtime. Check Linux, disk capacity,
GPU/driver, Git, Docker, buildx, and NVIDIA Container Toolkit availability.
Explain the container download and build cost before starting.

Select the explicit **5.x source ref** from the release notes or the user's
requested development branch. Inspect an existing checkout before reusing it;
keep its branch and local changes intact. Resolve the requested ref to its full
commit, using the intended remote's ref for a remote branch and fetching that
ref if necessary. From the existing repository root, compare its HEAD with the
resolved ref before building:

```bash
git status --short
git rev-parse HEAD
git rev-parse --verify "${SDK_REF}^{commit}"
```

`SDK_REF` must identify the selected tag, commit, or remote-qualified branch.
If the ref cannot be resolved or the commits differ, stop and report the
mismatch. Preserve the existing branch and working tree; offer a separate
checkout at the requested ref. Report any local changes even when HEAD matches,
and preserve them when the user requested building their modified checkout.

For a new public checkout:

```bash
# SDK_REF is a confirmed published 5.x tag or development branch.
git ls-remote --heads --tags https://github.com/nvidia-holoscan/holoscan-sdk.git
mkdir -p ~/holoscan
git clone --branch "$SDK_REF" https://github.com/nvidia-holoscan/holoscan-sdk.git ~/holoscan/holoscan-sdk-5x
cd ~/holoscan/holoscan-sdk-5x
cat VERSION
./run --help
./run build --help
```

Verify `VERSION` is 5.x. Read this checkout's `AGENTS.md`, `DEVELOP.md`, and
`docs/sdk_installation.mdx`; these govern an unreleased branch. In an internal
checkout the exported source root is the directory containing `VERSION` and
`run`; run the commands from that directory. Never assume the repository's
default branch or a 4.x example is the requested 5.x source.

## Build

```bash
./run check_system_deps
./run build --dryrun
./run build
```

The wrapper builds, configures, compiles, and installs. It enables Python,
examples, operator testing, and optional modules by default. Useful choices:

| Option | Meaning |
| --- | --- |
| `--type debug` / `--type rel-debug` | Debug / release with debug information |
| `--arch arm64` | ARM64 target; consult the checkout's cross-compilation prerequisites |
| `--buildpath build-custom` | Explicit build directory |
| `--installprefix install-custom` | Explicit install prefix |
| `--build-python false` | C++-only build |
| `--config "-DHOLOSCAN_BUILD_VISION=OFF"` | Disable an optional component when supported by the checkout |

Use the same target selection for build, directory queries, and launch. The
standard trees are `build-<arch>` and `install-<arch>`; use `./run get_build_dir`
and `./run get_install_dir` rather than the 4.x `build-cu<N>-<arch>` naming.
Custom paths must be passed explicitly. Start with `--reconfigure` for stale
configuration; inspect what a cleanup command removes before using it.

## Verify

For the default build directory:

```bash
./run test --name 'EXAMPLE_CPP_HELLO_WORLD_TEST|EXAMPLE_CPP_HELLO_CORE_TEST|EXAMPLE_PYTHON_FIRST_PIPELINE_TEST'
```

Confirm the selected tests were found and executed, rather than treating zero
tests as success. A C++-only build omits the Python case. For a custom directory:

```bash
./run launch build-custom --run-cmd "ctest -N"
./run launch build-custom --run-cmd "ctest -R 'EXAMPLE_CPP_HELLO_WORLD_TEST|EXAMPLE_CPP_HELLO_CORE_TEST|EXAMPLE_PYTHON_FIRST_PIPELINE_TEST' --output-on-failure"
```

These cover greeting, bounded C++ Core execution, and the 5.x Python pipeline.
Run additional module/GPU tests appropriate to the selected components; state
what remains untested. Cross-compilation does not qualify execution on the
target architecture.

Use the absolute install prefix as `CMAKE_PREFIX_PATH` for consumer projects
using `find_package(holoscan)` and `holoscan::core`. Report the source commit,
build options, build/install directories, and test results. For GPU passthrough
or buildx failures, report the failing command and diagnostic output, then
resolve the prerequisite identified by the checkout's checks. If the cause
remains unknown, stop before building and request the missing host information
instead of retrying indefinitely or changing unrelated system settings.
