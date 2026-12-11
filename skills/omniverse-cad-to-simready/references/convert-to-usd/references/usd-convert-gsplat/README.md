# Convert Gaussian Splat to USD

## When to Use

Use this reference for installed Gaussian splat routing, command execution, conversion reports, and validation handoff. It is for Gaussian splat source assets, not general polygon mesh assets.

The generated USD should be handed to `validate-usd-minimum` before any deeper validation.

## Upstream Reference

Use the upstream NVIDIA Omniverse `usd-convert-gsplat` skill as the authoritative reference for converter behavior, supported Gaussian splat fields, schema mapping, and converter-specific CLI/API options:

- Upstream skill: `https://github.com/NVIDIA-Omniverse/usd-convert-gsplat/blob/v0.2.1/skills/omniverse-gaussian-splat-to-usd/SKILL.md`
- Upstream repository: `https://github.com/NVIDIA-Omniverse/usd-convert-gsplat`
- NVIDIA Omniverse gsplat-converter docs: `https://docs.omniverse.nvidia.com/kit/docs/gsplat-converter`

Access note: Browser or raw-file fetches of the upstream skill URL can fail when the repo requires GitHub credentials. If that happens, use an authenticated local clone of `https://github.com/NVIDIA-Omniverse/usd-convert-gsplat` checked out to the exact ref in `upstream-versions.lock.json` (currently `v0.2.1`) and read `skills/omniverse-gaussian-splat-to-usd/SKILL.md` from that checkout. Prefer `$USD_CONVERT_GSPLAT_ROOT` or `$PHYSICAL_AI_SKILL_HUB_UPSTREAM_ROOT/usd-convert-gsplat`.

Do not copy or reinterpret upstream conversion internals here. Keep this reference limited to this repo's wrapper contract, dependency check, report shape, and `validate-usd-minimum` handoff.

## Inputs

Supported source inputs are Gaussian splat `.ply` and `.spz` files. Supported outputs are `.usd`, `.usda`, `.usdc`, and `.usdz`; the repo wrapper defaults to `.usda`.

Do not route arbitrary mesh PLY files here unless the user says it is a Gaussian splat asset or the file carries Gaussian splat properties.

For automatic routing, the `--probe` check requires all four property names
`scale_0`, `rot_0`, `opacity`, and `f_dc_0` in the PLY header, matching the
asset converter's splat exclusion check. Ordinary mesh/point-cloud PLY files
are left to `usd-convert-asset`; `.spz` still uses the upstream suffix check.
This header signature is a routing heuristic, not full file validation.
Nonstandard or incomplete splat PLYs may need explicit converter selection;
direct invocation and the upstream generation flags remain available.

## Dependency Check

Require:

- public `usd-convert-gsplat==0.2.1` wheel
- `usd-convert-gsplat` CLI and `usd_convert_gsplat` Python module
- a compatible OpenUSD runtime that provides `pxr`

The dependency is declared in this repo as the public `usd-convert-gsplat==0.2.1` package. The upstream checkout remains the capability and skill-guidance source.

## Conversion Workflow

1. Confirm the source file exists.
2. Confirm the source suffix is `.ply` or `.spz` and the user intent is Gaussian splat conversion.
3. Choose an output directory and output extension. Default to `.usda`.
4. Run this installed reference's portable script.
5. Preserve the conversion report.
6. Confirm the expected USD file exists.
7. Hand off the output USD to `validate-usd-minimum`.

## CLI Pattern

Default conversion:

```bash
python3 scripts/run.py scene.ply output_dir --report output_dir/conversion.json
```

Useful options:

```bash
python3 scripts/run.py scene.spz output_dir \
  --output-extension .usdz \
  --name MyScene \
  --up-axis Z \
  --rotate-x 180 \
  --sorting-mode-hint cameraDistance \
  --half-precision \
  --report output_dir/conversion.json
```

The wrapper also exposes `--max-splats-per-prim`. Its default value is `8000000`, and `0` disables automatic partitioning.

RGB-to-SH conversion is automatic. The deprecated upstream `--generateSh` option is not exposed.

Use `--generate-scales` only for PLY input without scale channels. The option requires SciPy and has no effect for SPZ input.

For converter-specific flag semantics, defer to the public upstream skill.

When running from outside the reference directory, use the installed reference path:

```bash
python3 /path/to/skills/omniverse-cad-to-simready/references/convert-to-usd/references/usd-convert-gsplat/scripts/run.py scene.ply output_dir --report output_dir/conversion.json
```

Check dependencies with:

```bash
python3 scripts/check_dependencies.py --report dependency-check.json
```

## Output Format

Reports follow the shared conversion report contract and include:

- `source_asset_path`
- `source_format: gsplat`
- `converter_skill: usd-convert-gsplat`
- `converter_tool: usd-convert-gsplat`
- `converter_command`
- `output_directory`
- `output_usd_path`
- `generated_files`
- `warnings`
- `errors`
- `next_step: validate-usd-minimum`

## Known Caveats

- `.ply` is also used by polygon mesh workflows; require Gaussian splat intent or 3DGS property evidence before selecting this reference.
- `ParticleField3DGaussianSplat` schema support depends on the installed USD/OpenUSD schema environment.
- Half-precision output omits the float array variants and can lose position precision in scenes with very large extents.
- Scenes above 8,000,000 splats are partitioned by default for renderer compatibility.
- USDZ uses ZIP32. Use USDA or USDC when one member or the complete archive can exceed 4 GiB.
- The output is visual/splat USD data; simulation readiness still requires separate profile decisions and validation.
