# Convert Asset to USD

## When to Use

Use this reference for FBX, OBJ, glTF/GLB, STL, and PLY files that do not
contain Gaussian-splat data. Route Gaussian-splat PLY files through
`usd-convert-gsplat`.

This installed reference is only a router/wrapper contract. Do not duplicate upstream usage instructions here. The source of truth is:

- Upstream repo: `https://github.com/NVIDIA-Omniverse/usd-convert-asset`
- Upstream skill: `https://github.com/NVIDIA-Omniverse/usd-convert-asset/blob/v2.0.0/skills/omniverse-asset-to-usd/SKILL.md`

The tested upstream ref and package version are pinned in
`../../../../upstream-versions.lock.json`.

If the upstream repository or raw file is inaccessible through a browser, use
an authenticated local clone and read
`skills/omniverse-asset-to-usd/SKILL.md`
from that checkout. Prefer `$USD_CONVERT_ASSET_ROOT`,
`$PHYSICAL_AI_SKILL_HUB_UPSTREAM_ROOT/usd-convert-asset`, or
`$HOME/.physical-ai-skill-hub/upstreams/usd-convert-asset`.

## Scope

Route source formats supported by upstream `usd-convert-asset`. The wrapper
carries the tested input list so routing works before an upstream
checkout exists, and refreshes that list from the checkout when available.
This is a reproducible integration baseline, not a maximum supported package version.

The pinned standalone inputs are FBX, OBJ, glTF/GLB, STL, and PLY files without
Gaussian-splat properties. Route PLY files containing Gaussian-splat data to
`usd-convert-gsplat`.

Do not use a local mesh conversion fallback when the upstream converter is unavailable.

## Dependency Check

Require the manifest-pinned `usd-convert-asset` CLI from a dedicated Python
3.12 environment. Prefer `USD_CONVERT_ASSET_PYTHON`; `PATH` remains a fallback.
The dependency check and conversion both inspect the selected CLI environment's
wheel metadata. If the version is missing, ambiguous or outside the supported
range, rerun preflight and select the provisioned interpreter before retrying.

If the CLI is missing, stop with a blocked conversion report that points to the upstream repository and skill. Do not reimplement converter behavior locally, and do not make Visual Studio/MSVC availability the workflow blocker. Missing MSVC only means the optional local source-build path is unavailable.

## Installation

Install the package version listed in `upstream-versions.lock.json` in a
dedicated Python 3.12 environment because its bundled OpenUSD runtime can
conflict with other `pxr` installations. If the CLI is missing, report the
dependency as blocked and point to the upstream skill. Do not duplicate upstream
build, wheel, native-binding, or converter flag instructions here. Attempt a
source build only when the package is unavailable for the target environment or
when the user explicitly asks for installation/building, and then follow the
upstream skill from the checkout.

## Instructions

1. Confirm the source asset exists.
2. Confirm the upstream capability probe reports support for the source.
3. Confirm `usd-convert-asset` is available.
4. Run this installed reference's portable script, which delegates to the upstream CLI.
5. Preserve the conversion report.
6. Hand the generated USD path to `validate-usd-minimum`.

## Workflow Integration

From usd-convert-asset 2.0, every conversion authors UsdPreviewSurface
materials, with spec-typed inputs such as `color3f` for `inputs:diffuseColor`.
That output passes `omni-asset-validate`, so plain convert-and-validate and
CAD-to-SimReady requests use the same default route with no material flag.

The 1.x MDL route failed that gate. 1.x referenced `gltf/pbr.mdl`, which does
not resolve outside an Omniverse MDL search path. `MissingReferenceChecker` and
`MaterialPathChecker` therefore report it as an unresolvable dependency. The
1.x `--preview-surface` output also failed `MaterialUsdPreviewSurfaceChecker`,
because textured `diffuseColor` was authored as `float3`.

2.0 removed `--preview-surface`. This wrapper drops that flag and records a
warning. 2.0 also removed `--import-gltf-mdl-extension`; that flag is still
forwarded, and the upstream CLI rejects it. See the
[upstream asset-conversion skill](https://github.com/NVIDIA-Omniverse/usd-convert-asset/blob/v2.0.0/skills/omniverse-asset-to-usd/omniverse-asset-to-usd-asset-conversion/SKILL.md)
for converter usage and material behavior.

## Command Pattern

Like the CAD wrapper, this wrapper maps a source file and output directory to
the upstream CLI's `-i <source> -o <output_dir>/<stem>.usd` arguments (or the
extension selected by `--output-extension`). The wrapper rejects additional
input or output paths, including abbreviations of `--input` and `--output`.
It forwards converter options to the upstream CLI for validation.
Use the upstream skill or the installed converter's `--help` for option
definitions.

Prefer the installed reference-local script:

```bash
python3 scripts/run.py asset.obj output_dir --report conversion-report.json
```

When running from outside the reference directory, use the installed reference path:

```bash
python3 /path/to/skills/omniverse-cad-to-simready/references/convert-to-usd/references/usd-convert-asset/scripts/run.py asset.obj output_dir --report conversion-report.json
```

Check dependencies with:

```bash
python3 scripts/check_dependencies.py --report dependency-check.json
```

## Output Format

Reports use the shared conversion contract and include:

- `source_asset_path`
- `source_format`
- `converter_skill: usd-convert-asset`
- `converter_tool: usd-convert-asset`
- `converter_command`
- `output_directory`
- `output_usd_path`
- `generated_files`
- `warnings`
- `errors`
- `next_step: validate-usd-minimum`

## Pass/Fail Policy

Fail or block when:

- the input file is missing or unsupported by the local router
- `usd-convert-asset` is unavailable
- the upstream converter exits non-zero
- the expected USD output is not produced

Warnings may include the upstream skill URL so callers know where authoritative converter usage lives. Missing MSVC, Windows SDK, or FBX SDK is a blocked optional install/build path, not a separate conversion blocker when the CLI itself is absent; report it as diagnostic detail under the missing `usd-convert-asset` dependency.

## Next Steps

Run `validate-usd-minimum` on successful output, followed by Asset Validator, geometry, physics, and SimReady profile gates as needed.
