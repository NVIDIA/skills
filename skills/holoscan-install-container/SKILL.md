---
name: holoscan-install-container
description: "Install and verify the Holoscan SDK 5.x CUDA 13 development container after checking release availability and host compatibility."
license: Apache-2.0
metadata:
  author: "Holoscan Team <holoscan-team@nvidia.com>"
  version: "2.1.0"
  github-url: "https://github.com/nvidia-holoscan/holoscan-sdk"
  tags:
    - holoscan
    - installation
    - container
---

# Holoscan 5.x Development Container

## 1. Check the release and platform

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

For SDK 5.1, consult its expanded platform matrix: supported Jetson systems
use JetPack 7 and supported IGX systems use IGX OS 2 or later. The single
CUDA 13 container serves supported integrated and discrete GPUs. Match the
specific device and BSP release; ARM64 architecture alone is insufficient.

## 2. Select and pull the image

Inspect Linux architecture, GPU model, driver, Docker, and NVIDIA Container
Toolkit. The image is a multi-architecture amd64/arm64 development image:
`nvcr.io/nvidia/clara-holoscan/holoscan:v<SDK_VERSION>-cuda13`.
Check the [NGC catalog](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/clara-holoscan/containers/holoscan)
and release notes for the exact published tag and supported host. There are no
`cuda12-dgpu` or `cuda12-igpu` tags for this 5.x workflow. GPU passthrough tests
may pull an image; explain the download before running one if needed.

Use the exact published tag within the installation scope the user authorized.
When the method and release are already selected, proceed with that choice.
Ask only when a missing release or host fact prevents safe selection.
For a plan-only request, return the commands without pulling or running images:

```bash
# SDK_VERSION is the exact published 5.x tag version from the release notes.
IMAGE="nvcr.io/nvidia/clara-holoscan/holoscan:v${SDK_VERSION}-cuda13"
docker pull "$IMAGE"
docker image inspect --format 'ID={{.Id}} RepoDigests={{json .RepoDigests}}' "$IMAGE"
docker run --rm --gpus all "$IMAGE" nvidia-smi
```

Record the image ID and repository digests from inspection for the final report.
If no repository digest is available, report the image ID and that limitation.

The development image contains the installed C++ and Python SDK under `/usr`,
all three optional modules, examples, and RacerX data. It is distinct from the
source-build container managed by `./run`.

### SDK 5.1 companion contents

The 5.1 development container also provides Camera's **C++ V4L2** path under
`/usr`. CMake consumers use `find_package(holoscan-camera CONFIG REQUIRED)`
and link `holoscan::v4l2_capture_op`; `holoscan_camera_v4l2` is on `PATH`.
The bundled path does not establish Camera Python support, and SIPL/Argus
capture is not included. Route those requests to the selected Camera release's
installation guidance. For live V4L2 capture, verify the host camera and driver
and follow the platform-specific instructions for the selected Camera release.
[Camera releases](https://github.com/nvidia-holoscan/holoscan-camera/releases)

Sensor Bridge 3.0.0 is under `/opt/nvidia/hololink` for supported discrete-GPU
systems with ConnectX SmartNICs. The image extends `CMAKE_PREFIX_PATH`,
`PYTHONPATH`, and `PATH` for `find_package(Hololink)` (after Holoscan),
`import hololink`, and tools such as `hololink-enumerate`. Successful import or
package discovery does not qualify capture, RDMA, or a connected sensor.

Confirm these contents against the selected release and actual image digest.
Multimedia remains a separate C++ source module for SDK 5.1; use
`holoscan-install-source` rather than assuming it is installed in this image.

## 3. Verify the installed SDK

Use a bounded Core example and Python API discovery first. Locate the examples
instead of assuming the 4.x `/opt/nvidia/holoscan` layout or a fixed multiarch
library directory:

```bash
docker run --rm --gpus all "$IMAGE" bash -eu -c '
  example=$(find /usr/lib -type f -path "*/holoscan/examples/hello_world/cpp/hello_world" -print -quit)
  test -n "$example"
  "$example"
  python3 -c "import holoscan as hs; print(hs.__version__); print(hs.RealtimeClock); print(len(hs.registry.operators()))"
'
```

Expect `Hello Holoscan!`, the requested 5.x version, and successful API access.
Run the installed `first_pipeline/python/first_pipeline.py` example when present
for graph execution coverage. Check the release's installed example tree and
README before adding module/GPU tests; a Core import alone does not qualify
Vision, Visualization, Inference, graphics, or camera support.

## 4. Report results and reuse the image

```bash
docker run --rm -it --gpus all "$IMAGE" bash
```

Add mounts for the user's project or devices as the application needs them.
For GUI workloads follow the selected release's display/graphics instructions;
keep initial verification independent of display and datasets.

- GPU passthrough failure: check the host driver and Container Toolkit setup.
- Missing tag: report publication status and offer source; keep the 5.x target.
- Missing examples or Python components: inspect the pulled image tag/digest;
  verify it is the development image for the selected release.

Report the image tag/digest, architecture, SDK version, tests run, and skipped
hardware or module checks.
