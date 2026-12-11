# Public dependency baseline

Checked against public package metadata on November 12, 2026. Install the
versions selected by `../../upstream-versions.lock.json`; do not upgrade a
shared OpenUSD environment in place. The CAD baseline was updated and checked
against the released 0.4.0 wheel on November 20, 2026.

| Component | Public version | Workflow use |
| --- | --- | --- |
| [usd-convert-cad](https://pypi.org/project/usd-convert-cad/) | 0.4.0 | Isolated CAD conversion runtime; textures, repeated-part prototypes and Contact collisions. Contains its own OpenUSD runtime. |
| [usd-convert-asset](https://pypi.org/project/usd-convert-asset/) | 2.0.0 | Isolated general asset conversion runtime; already current. |
| [usd-convert-gsplat](https://pypi.org/project/usd-convert-gsplat/) | 0.2.1 | Gaussian splat conversion; already current. |
| [simready-validate](https://pypi.org/project/simready-validate/) | 2026.8.0 | Exact locked SimReady validation runtime; already current. |
| [simready-foundation-tier-core](https://pypi.org/project/simready-foundation-tier-core/) | 2026.8.0 | Installed Foundation profiles and rules; already current. |
| [usd-exchange](https://pypi.org/project/usd-exchange/) | 3.0.1 | Local authoring and validation runtime. This is the Python distribution for OpenUSD Exchange SDK. |
| [usd-validation-nvidia](https://pypi.org/project/usd-validation-nvidia/) | 1.23.0 | Exact locked Asset Validator runtime. |
| [usd-profiles-nvidia](https://pypi.org/project/usd-profiles-nvidia/) | 1.23.0 | Exact locked validation requirement catalog. |
| [urdf-usd-converter](https://pypi.org/project/urdf-usd-converter/) | 0.4.0 | Development environment conversion dependency, resolved in the root `uv.lock`. |
| [mujoco-usd-converter](https://pypi.org/project/mujoco-usd-converter/) | 0.9.0 | Development environment conversion dependency, resolved in the root `uv.lock`. |
| [simready-benchmark](https://pypi.org/project/simready-benchmark/) | 2026.8.0.post1 | Not installed or invoked by this workflow's current preflight. Benchmark integration needs its own runtime and qualification. |
| [usd-optimize](https://pypi.org/project/usd-optimize/) | 1.4.0 | Not installed or invoked by this workflow's current preflight. Use the upstream optimization skill when optimization is requested. |
| [ovrtx](https://pypi.org/project/ovrtx/) | 0.6.0.1791947691 | Final rendering is delegated to the separately prepared Content Agents runtime; see the compatibility constraint below. The PyPI entry fetches the platform wheel from NVIDIA's public package index. |

## Foundation source and package publication

Foundation has a newer public source tag,
[v2026.08.0-post1](https://github.com/NVIDIA/simready-foundation/tree/v2026.08.0-post1),
with material-semantic, texture-encoding and authored-mass-unit fixes. At this
check, public PyPI lists only Core 2026.8.0; the Core 2026.8.0.post1 version
endpoint returns 404. The workflow therefore retains its installable Core
2026.8.0 baseline and does not claim those source-only fixes are present in the
installed validator. Qualify and refresh the Foundation lock when the matching
public package is available, or explicitly review a source-built runtime.

## Content Agents compatibility

[Content Agents v0.6.2](https://github.com/nvidia-omniverse/content-agents/blob/v0.6.2/pyproject.toml)
is the latest public Content Agents release at this check. Its own environment
requires `usd-exchange>=2.3,<3` and declares `ovrtx==0.4.1.364340` for its
renderer extra. Keep that environment separate from this workflow's SDK 3.0.1
authoring/validation environments. Do not install SDK 3 or OVRTX 0.6 over the
upstream's declared pins and report that as supported.

Moving final rendering to OVRTX 0.6 requires an upstream-compatible Content
Agents release or a separately qualified integration. Continue to require the
upstream OVRTX render probe and final-output evidence; a package inventory is
not end-to-end qualification.

The historical October 26 acceptance recorded in the lock predates these local
runtime changes. Re-run the selected conversion, full-profile validation,
assignment, and final-render checks on the exact candidate before release.
