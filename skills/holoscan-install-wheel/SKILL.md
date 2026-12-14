---
name: holoscan-install-wheel
description: "Install Holoscan SDK 5.x or compatible Holoscan Camera CUDA 13 Python wheels in an isolated environment, selecting published versions and supported backends."
license: Apache-2.0
metadata:
  author: "Holoscan Team <holoscan-team@nvidia.com>"
  version: "2.1.0"
  github-url: "https://github.com/nvidia-holoscan/holoscan-sdk"
  tags:
    - holoscan
    - installation
    - wheel
---

# Holoscan 5.x Python Wheel Installation

## Release and platform checks

This skill targets **Holoscan SDK 5.x**. Select the requested 5.x release before
choosing artifacts. Read its release notes and the matching
[SDK installation guide](https://docs.nvidia.com/holoscan/sdk-user-guide/setup/sdk-installation).
Select the 5.x documentation version; an unversioned page may describe 4.x.
For an unreleased checkout, use its `docs/sdk_installation.mdx` and `DEVELOP.md`.
Early Access binary commands describe planned artifacts, so confirm publication
for the exact release before installing. If unavailable, explain that status
and offer `holoscan-install-source`; keep the requested 5.x version.

The 5.0 artifact set targets CUDA 13 and dGPU systems on x86_64 or arm64.
Native packages use Ubuntu 24.04; wheels use glibc 2.39 and regular CPython
3.12–3.14. Check the selected release for changes to that matrix. There is no
CUDA 12 variant or separate Tegra/iGPU artifact in this set. A driver reporting
CUDA 12 support needs a compatibility assessment or driver upgrade before a
CUDA 13 installation; the `nvidia-smi` CUDA field is a driver capability, not
the installed toolkit version. Never infer compatibility from that field alone.

## Choose a distribution

Wheels contain Python bindings, typing information, and native runtime libraries.
C++ headers, CMake files, examples, and sample data are separate. For native
C++ development use Debian packages or a source build.

| Goal | Distribution |
| --- | --- |
| Full stack | `holoscan` (selects `holoscan-cu13`) |
| Core only | `holoscan-core-cu13` |
| SDK optional modules | `holoscan-vision-cu13`, `holoscan-visualization-cu13`, `holoscan-inference-cu13` |
| Camera companion | `holoscan-camera` selects `holoscan-camera-cu13`; use its own release version and declared Core dependency |

Inspect the host, `python3 --version`, and `getconf GNU_LIBC_VERSION`. Confirm
regular CPython 3.12–3.14, glibc 2.39 or newer, a compatible Linux architecture,
and the CUDA 13 driver/runtime prerequisites. An active Conda environment does
not imply a supported Conda package. Prefer a separate venv for this workflow.
If these prerequisites are unmet, report the failed check and stop before
installation. Compare the driver version against the selected release's
documented CUDA 13 driver requirement; a toolkit version alone is insufficient.

Confirm the exact published 5.x distribution version on PyPI or the selected
release's documented index; reserved package names are not installable SDKs.
If absent, offer source instead of resolving an unpinned package to 4.x.
Keep Core, Vision, Visualization, and Inference on the same SDK version.
Camera has an independent version: select its release for the requested SDK
and inspect its package dependency rather than assigning it `SDK_VERSION`.
The full `holoscan` metapackage does not imply Camera is installed.
Holoscan Multimedia is source-only for SDK 5.1; route it to
`holoscan-install-source` or the selected module's source-build instructions
instead of proposing a Multimedia wheel.

## Install and verify

If an installation or verification command fails, stop and report the failing
command and output. Do not continue to the example or report success after a
failed prerequisite, package-index, dry-run, install, dependency, or import check.

Choose a fresh venv path, or reuse an environment the user selected after
checking its contents. Explain the chosen packages before installing. For
Camera-only requests, use the Camera selection below without installing the
full SDK metapackage. For the SDK stack:

```bash
python3 -m venv ~/holoscan/venv-5x
source ~/holoscan/venv-5x/bin/activate
# SDK_VERSION is the exact published Python distribution version for 5.x.
python -m pip index versions holoscan
python -m pip install --dry-run "holoscan==${SDK_VERSION}"
python -m pip install "holoscan==${SDK_VERSION}"
python -m pip check
python -m pip list --format=freeze
python -c 'import holoscan as hs; print(hs.__version__); print(hs.RealtimeClock); print(len(hs.registry.operators()))'
```

For Core-only use `holoscan-core-cu13` in the index, dry-run, and install
commands. Add optional component wheels at the exact matching SDK version.
Vision resolves CV-CUDA and NPP Python dependencies. The host supplies the
driver and CUDA 13 runtime; Inference expects TensorRT 10 in the application
environment. Verify optional providers separately when selected:
`holoscan_vision`, `holoscan_visualization`, and `holoscan_inference`.

## Camera companion wheels

Read the selected release's
[Camera README](https://github.com/nvidia-holoscan/holoscan-camera#python-wheel-support)
and [Python guide](https://github.com/nvidia-holoscan/holoscan-camera/blob/main/python/README.md).
For example, Camera 1.1.0's native CUDA 13 wheel declares
`holoscan-core-cu13==5.1.0`; Camera and Core version numbers are not equal.
Confirm publication, Python/platform tags, and the dependency for the chosen
Camera release before installation. Pin both in one resolver transaction so
an incompatible Camera request does not silently change the requested SDK:

```bash
# CAMERA_VERSION and SDK_VERSION are independently selected, compatible versions.
python -m pip index versions holoscan-camera
python -m pip install --dry-run "holoscan-camera==${CAMERA_VERSION}" "holoscan-core-cu13==${SDK_VERSION}"
python -m pip install "holoscan-camera==${CAMERA_VERSION}" "holoscan-core-cu13==${SDK_VERSION}"
python -m pip check
python -c 'import importlib.metadata as m; import holoscan_camera as camera; print(m.version("holoscan-camera")); print(camera.__file__)'
```

An incompatible dependency result is a version-selection problem, not a reason
to remove pins or bypass dependency resolution. Camera-only V4L2 use needs
Core, not the full SDK stack; add other SDK modules only for the chosen graph.
Camera wheels provide Python/native runtime support, not the SDK's C++
headers and CMake development package.

For Camera 1.1, x86_64 wheels provide V4L2. ARM64 wheels also contain separate
SIPL and Argus extensions, loaded only when requested; their presence does
not establish backend support on every ARM64 host. SIPL capture is supported
on Jetson AGX Thor and Argus on Jetson Orin with the release's matching
JetPack/BSP runtime. Consult the release matrix before importing or testing
an optional backend. A portable V4L2 install on SBSA or DGX Spark does not
qualify SIPL or Argus. Verify the requested backend separately, and distinguish
package import/catalog discovery from live capture with a camera and driver.

## Execution and report

For execution coverage, obtain `examples/first_pipeline/python/first_pipeline.py`
from the source ref corresponding to this release. Inspect it before execution
and run it in the venv; it is bounded and needs no RacerX data or display.
Prefer an existing matching checkout. Do not construct a Git tag from a Python
version string: Early Access packaging versions and source refs can differ.
The 4.x `hello_world.py`, `tensor_interop`, and `video_replayer` smoke sequence
does not describe the 5.x Python examples.

Report the Python, SDK, and component versions; import, dependency, and graph
checks; and any skipped module tests. An import check alone is not full runtime
qualification. Missing runtime libraries should be traced to the selected
component's prerequisites before changing unrelated system paths.
